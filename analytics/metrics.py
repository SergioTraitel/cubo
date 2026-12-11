"""Post-session analytics and PPG signal processing.

Reads a recorded (or simulated) match log and reduces the GPS track to the
numbers a coach actually looks at — how far the player ran, how fast they got,
and how many separate sprint efforts they produced.

Also holds the FFT motion-artifact cancellation used for heart rate, both
live (run_pipeline.py calls hr_motion_compensated every second) and offline
(summarize() / simulation/test_fft.py). Everything here is plain numpy/pandas,
so it runs on the laptop without any sensor hardware.
"""

import os
import sys

import numpy as np
import pandas as pd

# --- Constants -------------------------------------------------------------
EARTH_RADIUS_M = 6_371_000.0   # mean Earth radius, the usual Haversine value

SPRINT_THRESHOLD_MS = 5.5      # speed above which an effort counts as a sprint
MIN_SPRINT_DURATION_S = 0.5    # reject sub-half-second threshold flickers

# --- Heart rate / motion-artifact cancellation -------------------------------
HR_BAND_HZ = (0.7, 3.5)        # 42-210 BPM: where the pulse can be
MOTION_BAND_HZ = (0.5, 5.0)    # where cadence / arm swing can be
HR_WINDOW_S = 8.0              # spectral window, live and offline
HR_STEP_S = 2.0                # hop between offline windows
NFFT = 4096                    # zero-padded FFT length -> ~1.5 BPM bins at 100 Hz
MOTION_STD_G = 0.05            # accel magnitude std below this = standing still
MOTION_PEAK_REL = 0.3          # 2nd motion peak must be >= 30 % of the 1st
MOTION_PEAK_SNR = 6.0          # motion peak must be >= 6x the band's median (not noise)
MAX_MOTION_PEAKS = 2           # cadence + arm swing (stride) at most
NOTCH_SEARCH_HZ = 0.15         # look this far around a motion freq for the PPG artifact peak
NOTCH_MAX_HALF_WIDTH_HZ = 0.4  # never notch wider than +/- 24 BPM
HR_TRACK_BPM = 20.0            # peaks this close to the last HR are preferred
NO_FINGER_IR = 50_000          # MAX30102 IR DC below this = sensor not on skin


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two points on the Earth.

    The Haversine formula treats the Earth as a sphere and solves the
    great-circle arc between two lat/lon pairs:

        a = sin²(Δlat/2) + cos(lat1)·cos(lat2)·sin²(Δlon/2)
        c = 2·atan2(√a, √(1-a))
        d = R·c

    `a` is the square of half the straight-line (chord) distance between the
    points; `c` converts that chord back into the angle subtended at the
    Earth's centre; multiplying by the radius turns the angle into metres.
    atan2 is used rather than asin because it stays numerically stable for the
    very small angles produced by consecutive 100 Hz GPS samples.

    Accepts scalars or numpy arrays — passing arrays applies the identical
    formula to every consecutive pair at once.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    return EARTH_RADIUS_M * c


def total_distance(latitude, longitude):
    """Sum the point-to-point Haversine distance along the whole track.

    Each sample is paired with the one before it (the arrays are sliced
    [1:] against [:-1]), giving N-1 step distances that add up to the total
    path length. Summing per-step distances rather than measuring start-to-end
    is what captures turns and direction changes.
    """
    steps = haversine(latitude[:-1], longitude[:-1], latitude[1:], longitude[1:])
    return steps.sum(), steps


def detect_sprints(timestamps, speed):
    """Group contiguous above-threshold samples into distinct sprint efforts.

    A boolean mask marks every frame over the threshold. np.diff on that mask
    gives +1 where a sprint starts and -1 where it ends, so each contiguous
    run collapses to exactly one (start, end) pair — a 3-second sprint counts
    once, not 300 times. Padding the mask with False at both ends makes an
    effort that is already underway at the first sample, or still running at
    the last, close properly instead of being dropped.

    Runs shorter than MIN_SPRINT_DURATION_S are discarded: a lone frame over
    the line is GPS noise, not an effort.
    """
    above = speed > SPRINT_THRESHOLD_MS

    padded = np.concatenate(([False], above, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1    # inclusive last index of the run

    sprints = []
    for start, end in zip(starts, ends):
        duration = timestamps[end] - timestamps[start]
        if duration >= MIN_SPRINT_DURATION_S:
            sprints.append({
                "start_s": timestamps[start],
                "end_s": timestamps[end],
                "duration_s": duration,
                "peak_speed_ms": speed[start:end + 1].max(),
            })

    return sprints


# =============================================================================
# FFT motion-artifact cancellation
# =============================================================================

def _spectrum(x, fs, nfft=NFFT):
    """Magnitude spectrum of one window after removing DC/drift and tapering.

    A straight-line fit is subtracted (kills the large PPG DC level and the
    1 g gravity offset on the accelerometer, plus slow drift), then a Hann
    window limits spectral leakage between the closely spaced pulse and
    cadence peaks.
    """
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    x = x * np.hanning(len(x))
    nfft = max(nfft, len(x))
    return np.fft.rfftfreq(nfft, d=1.0 / fs), np.abs(np.fft.rfft(x, nfft))


def _local_peaks(mags):
    """Indices of local maxima, strongest first."""
    if len(mags) < 3:
        return np.array([], dtype=int)
    idx = np.flatnonzero((mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:])) + 1
    return idx[np.argsort(mags[idx])[::-1]]


def motion_frequencies(accel_mag, fs):
    """Dominant movement frequencies (Hz) in an accelerometer window.

    Returns [] when the player is essentially still (accel std below
    MOTION_STD_G), so a resting heart rate is never notched away by noise.
    Otherwise returns up to MAX_MOTION_PEAKS frequencies, strongest first:
    typically the step cadence and, on the wrist, the arm-swing (stride) rate.
    """
    a = np.asarray(accel_mag, dtype=float)
    if len(a) < 4 or not np.all(np.isfinite(a)) or np.std(a) < MOTION_STD_G:
        return []

    freqs, mags = _spectrum(a, fs)
    band = (freqs >= MOTION_BAND_HZ[0]) & (freqs <= MOTION_BAND_HZ[1])
    f_band, m_band = freqs[band], mags[band]
    peaks = _local_peaks(m_band)
    if len(peaks) == 0:
        return []

    top = m_band[peaks[0]]
    floor = MOTION_PEAK_SNR * np.median(m_band)
    return [float(f_band[i]) for i in peaks[:MAX_MOTION_PEAKS]
            if m_band[i] >= MOTION_PEAK_REL * top and m_band[i] >= floor]


def _notch_lobe(freqs, mags, f):
    """Zero the whole spectral lobe of the PPG peak sitting at/near f (in place).

    A fixed-width notch is not enough: a strong artifact's Hann main lobe is
    +/- 2/T wide (+/- 15 BPM for 8 s) and its shoulders would survive as a
    false "pulse" peak. So find the PPG peak within NOTCH_SEARCH_HZ of f, then
    walk outward while the magnitude keeps falling, capped at
    NOTCH_MAX_HALF_WIDTH_HZ.
    """
    near = np.flatnonzero(np.abs(freqs - f) <= NOTCH_SEARCH_HZ)
    if len(near) == 0:
        return
    centre = near[np.argmax(mags[near])]
    df = freqs[1] - freqs[0]
    max_bins = int(NOTCH_MAX_HALF_WIDTH_HZ / df)

    lo = centre
    while lo > 0 and centre - lo < max_bins and mags[lo - 1] <= mags[lo]:
        lo -= 1
    hi = centre
    while hi < len(mags) - 1 and hi - centre < max_bins and mags[hi + 1] <= mags[hi]:
        hi += 1
    mags[lo:hi + 1] = 0.0


def hr_motion_compensated(ppg, accel_mag, fs, prev_bpm=None):
    """Heart rate from one PPG window, with accelerometer-guided artifact removal.

    1. FFT the PPG window (detrended, Hann-tapered, zero-padded).
    2. FFT the matching accelerometer-magnitude window and find the movement
       frequencies (cadence / arm swing). The accelerometer sees the foot
       strikes but no blood flow, so whatever it shows is artifact.
    3. Zero the PPG spectral lobe at each movement frequency and its 2nd
       harmonic (see _notch_lobe).
    4. The strongest surviving peak in HR_BAND_HZ is the pulse. If prev_bpm is
       given, peaks within HR_TRACK_BPM of it get a 2x preference so the
       estimate doesn't jump to a residual harmonic between windows.

    accel_mag may be None (no IMU): then no notching happens and hr_bpm equals
    hr_bpm_raw. Known limit: if the true heart rate sits exactly on the
    cadence (e.g. 170 BPM at 170 SPM) it is notched too; then the tracked
    previous value is held.

    Returns dict(hr_bpm, hr_bpm_raw, cadence_spm, motion_hz). hr_bpm_raw is
    the uncompensated strongest in-band peak, kept for comparison/logging.
    cadence_spm is the strongest movement frequency x 60 (None when still).
    """
    freqs, mags = _spectrum(ppg, fs)
    band = (freqs >= HR_BAND_HZ[0]) & (freqs <= HR_BAND_HZ[1])
    raw_bpm = 60.0 * float(freqs[band][np.argmax(mags[band])])

    motion = motion_frequencies(accel_mag, fs) if accel_mag is not None else []
    result = {"hr_bpm": raw_bpm, "hr_bpm_raw": raw_bpm,
              "cadence_spm": 60.0 * motion[0] if motion else None,
              "motion_hz": motion}
    if not motion and prev_bpm is None:
        return result

    clean = mags.copy()
    for f in motion:
        for harmonic in (f, 2.0 * f):
            _notch_lobe(freqs, clean, harmonic)

    f_band, m_band = freqs[band], clean[band]
    peaks = _local_peaks(m_band)
    peaks = peaks[m_band[peaks] > 0]
    if len(peaks) == 0:
        result["hr_bpm"] = prev_bpm          # everything notched: hold
        return result

    scores = m_band[peaks].copy()
    if prev_bpm is not None:
        near = np.abs(60.0 * f_band[peaks] - prev_bpm) <= HR_TRACK_BPM
        scores[near] *= 2.0
    result["hr_bpm"] = 60.0 * float(f_band[peaks[np.argmax(scores)]])
    return result


def accel_magnitude(df):
    """Orientation-independent acceleration (g) from a log, or None.

    Live logs carry accel_x/y/z; the simulated log only has accel_z.
    """
    if {"accel_x", "accel_y", "accel_z"} <= set(df.columns):
        return np.sqrt(df["accel_x"] ** 2 + df["accel_y"] ** 2 + df["accel_z"] ** 2).values
    if "accel_z" in df.columns:
        return df["accel_z"].values
    return None


def session_heart_rate(ppg, accel_mag, fs, window_s=HR_WINDOW_S, step_s=HR_STEP_S,
                       min_dc=None):
    """Run hr_motion_compensated over sliding windows of a whole session.

    Windows containing missing accel samples are processed without IMU help.
    With min_dc set (raw MAX30102 IR counts), windows whose mean is below it
    -- sensor not on skin -- are skipped and break the HR tracking.
    Returns a DataFrame with columns t_s (window centre), hr_bpm, hr_bpm_raw,
    cadence_spm.
    """
    n = int(window_s * fs)
    step = int(step_s * fs)
    rows, prev = [], None
    for start in range(0, len(ppg) - n + 1, step):
        p = ppg[start:start + n]
        if not np.all(np.isfinite(p)) or (min_dc is not None and p.mean() < min_dc):
            prev = None
            continue
        a = None
        if accel_mag is not None:
            a = accel_mag[start:start + n]
            if not np.all(np.isfinite(a)):
                a = None
        r = hr_motion_compensated(p, a, fs, prev)
        prev = r["hr_bpm"]
        rows.append({"t_s": (start + n / 2) / fs, "hr_bpm": r["hr_bpm"],
                     "hr_bpm_raw": r["hr_bpm_raw"], "cadence_spm": r["cadence_spm"]})
    return pd.DataFrame(rows, columns=["t_s", "hr_bpm", "hr_bpm_raw", "cadence_spm"])


def report_heart_rate(hr):
    """Print the heart-rate / cadence part of the session summary."""
    print(f"\n  HEART RATE (motion-compensated, {HR_WINDOW_S:.0f} s windows)")
    print("-" * 52)
    valid = hr["hr_bpm"].dropna()
    if valid.empty:
        print("  No usable heart-rate windows.")
        return
    print(f"  Average HR ...............  {valid.mean():8.1f} BPM")
    print(f"  Peak HR ..................  {valid.max():8.1f} BPM")
    cad = hr["cadence_spm"].dropna()
    if not cad.empty:
        print(f"  Average cadence (moving) .  {cad.mean():8.1f} SPM")
        print(f"  Windows with motion ......  {len(cad):5d} / {len(hr)}")
        changed = (hr["hr_bpm"] - hr["hr_bpm_raw"]).abs() > 3.0
        print(f"  Windows corrected ........  {int(changed.sum()):5d} "
              f"(raw peak was motion, not pulse)")
    print("=" * 52)


def report(df, distance_m, sprints):
    """Print the session summary."""
    timestamps = df["timestamp"].values
    speed = df["speed_ms"].values

    session_time = timestamps[-1] - timestamps[0]
    max_speed = speed.max()

    # Integrating the logged speed is an independent estimate of distance; a
    # close match means the GPS track and the speed channel agree.
    dt = float(np.median(np.diff(timestamps)))
    distance_from_speed = speed.sum() * dt

    print("=" * 52)
    print("  SESSION SUMMARY")
    print("=" * 52)
    print(f"  Total Session Time .......  {session_time:8.2f} s")
    print(f"  Total Distance Covered ...  {distance_m:8.2f} m")
    print(f"  Maximum Speed Reached ....  {max_speed:8.2f} m/s")
    print(f"  Total Sprints Counted ....  {len(sprints):8d}")
    print("-" * 52)
    print(f"  (cross-check: speed integral {distance_from_speed:.2f} m, "
          f"delta {abs(distance_m - distance_from_speed):.2f} m)")

    if sprints:
        print(f"\n  Sprint detail (threshold {SPRINT_THRESHOLD_MS} m/s):")
        for i, s in enumerate(sprints, start=1):
            print(f"    #{i}  {s['start_s']:6.2f}s -> {s['end_s']:6.2f}s  "
                  f"({s['duration_s']:5.2f}s, peak {s['peak_speed_ms']:.2f} m/s)")
    print("=" * 52)


def summarize(csv_path):
    """Load a session log and print its summary. Returns (distance_m, sprints).

    Works on both the simulated log and a live run_pipeline.py log. Live logs
    leave lat/lon/speed blank until the GPS has a fix; those rows are dropped
    for the GPS metrics only. If the log has ppg_raw, heart rate is recomputed
    over the whole session with motion-artifact cancellation (using the
    accelerometer columns when present, i.e. old IMU-less logs still work).
    Returns None if fewer than two fixed samples remain.
    """
    full = pd.read_csv(csv_path)
    df = (full[["timestamp", "latitude", "longitude", "speed_ms"]]
          .dropna().reset_index(drop=True))
    print(f"Loaded {len(full)} samples from {csv_path} ({len(df)} with a GPS fix)\n")

    result = None
    if len(df) >= 2:
        distance_m, _ = total_distance(df["latitude"].values, df["longitude"].values)
        sprints = detect_sprints(df["timestamp"].values, df["speed_ms"].values)
        report(df, distance_m, sprints)
        result = (distance_m, sprints)
    else:
        print("Not enough GPS-fixed samples to compute distance or sprints.")

    if "ppg_raw" in full.columns and len(full) >= 2:
        fs = 1.0 / float(np.median(np.diff(full["timestamp"].values)))
        live = "ppg_red" in full.columns          # raw MAX30102 counts
        hr = session_heart_rate(full["ppg_raw"].values.astype(float),
                                accel_magnitude(full), fs,
                                min_dc=NO_FINGER_IR if live else None)
        report_heart_rate(hr)

    return result


def main():
    # Optional CLI argument: path to a session log. Defaults to the simulated
    # match, resolved relative to the project root (the parent of analytics/)
    # so the script runs from any working directory.
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(project_root, "simulation", "simulated_match.csv")

    summarize(csv_path)


if __name__ == "__main__":
    main()
