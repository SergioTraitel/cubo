"""Live acquisition pipeline: MAX30102 heart rate + LSM6DS3 IMU (I2C) + Ultimate GPS (UART).

Records a session on the Raspberry Pi and writes one CSV row per PPG sample
(100 Hz). Each row carries the IMU reading interpolated to that sample's time
and the most recent GPS fix. Every second the live heart rate is estimated
with FFT motion-artifact cancellation (analytics.metrics.hr_motion_compensated):
the accelerometer's cadence is notched out of the PPG spectrum before the
pulse peak is picked. When the recording stops (duration reached or Ctrl+C)
the log is handed to analytics.metrics for the session summary.

    python run_pipeline.py                 # record until Ctrl+C
    python run_pipeline.py --duration 600  # record 10 minutes
    python run_pipeline.py --no-imu        # skip the IMU (no artifact cancellation)

Hardware:
    * MAX30102 pulse oximeter  -- I2C bus 1, address 0x57          (required)
    * LSM6DS3 IMU              -- I2C bus 1, address 0x6B          (optional)
    * Adafruit Ultimate GPS    -- UART /dev/serial0, 9600 baud     (optional)
  If the IMU or GPS fails to start, the pipeline warns and keeps logging the
  rest; without the IMU the HR estimate is uncompensated, as before.

Pi dependencies (inside the venv):
    pip install pyserial pynmea2 smbus2 numpy pandas adafruit-blinka adafruit-circuitpython-lsm6ds
"""

import argparse
import collections
import csv
import importlib
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from analytics.metrics import NO_FINGER_IR, hr_motion_compensated  # noqa: E402

# --- GPS (Adafruit Ultimate GPS, MTK3339) ------------------------------------
GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600                 # module's factory default
KNOTS_TO_MS = 0.514444
GPS_STALE_S = 3.0               # no valid sentence for this long -> treat as no fix

# PMTK314: emit only RMC (position, speed, validity) and GGA (fix quality,
# satellites). Cuts the UART traffic to the two sentences we actually parse.
PMTK_RMC_GGA_ONLY = "PMTK314,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"

# --- Heart rate (MAX30102) ---------------------------------------------------
I2C_BUS = 1
MAX30102_ADDR = 0x57
MAX30102_PART_ID = 0x15
PPG_FS = 100.0                  # must match SPO2_CONFIG below

HR_WINDOW_S = 8.0               # spectral window for the live BPM estimate

# --- IMU (LSM6DS3 breakout) --------------------------------------------------
IMU_ADDR = 0x6B                 # SDO/SA0 high; the Adafruit library defaults to 0x6A
IMU_POLL_HZ = 104.0             # matches the sensor's 104 Hz output data rate
IMU_BUFFER_S = 2.0              # history kept for interpolation onto PPG times
IMU_STALE_S = 0.5               # no IMU sample for this long -> log blanks
IMU_MAX_CONSECUTIVE_ERRORS = 50 # ~0.5 s of failed reads -> give up on the IMU
STANDARD_GRAVITY = 9.80665      # m/s^2 per g
RAD_TO_DEG = 57.29577951308232

LOG_DIR = os.path.join(PROJECT_ROOT, "logger", "sessions")
LOG_COLUMNS = [
    "timestamp", "ppg_raw", "ppg_red",
    "accel_x", "accel_y", "accel_z",       # g
    "gyro_x", "gyro_y", "gyro_z",          # deg/s
    "latitude", "longitude", "speed_ms", "gps_fix", "gps_sats",
    "hr_bpm", "hr_bpm_raw", "cadence_spm",
]


# =============================================================================
# GPS
# =============================================================================

def nmea_command(body):
    """Wrap a PMTK body in '$...*CS\\r\\n' with the XOR checksum NMEA requires."""
    checksum = 0
    for ch in body:
        checksum ^= ord(ch)
    return f"${body}*{checksum:02X}\r\n".encode("ascii")


@dataclass
class GPSFix:
    valid: bool = False
    latitude: float = None
    longitude: float = None
    speed_ms: float = None
    sats: int = None
    updated_at: float = 0.0     # time.monotonic() of the last valid RMC


class GPSReader(threading.Thread):
    """Background thread: reads NMEA from the UART and keeps the latest fix.

    Runs as a daemon with a 1 s serial timeout, so a silent or unplugged GPS
    never blocks the heart-rate loop. If the port can't be opened, `error` is
    set and the thread exits; the pipeline keeps logging heart rate.
    """

    def __init__(self, port=GPS_PORT, baud=GPS_BAUD):
        super().__init__(name="gps-reader", daemon=True)
        self.port = port
        self.baud = baud
        self.error = None
        self._fix = GPSFix()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def snapshot(self):
        """Copy of the latest fix; marked invalid if it has gone stale."""
        with self._lock:
            fix = replace(self._fix)
        if fix.valid and time.monotonic() - fix.updated_at > GPS_STALE_S:
            fix.valid = False
        return fix

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            import pynmea2
            import serial
        except ImportError as exc:
            self.error = f"{exc} (pip install pyserial pynmea2)"
            return

        try:
            ser = serial.Serial(self.port, self.baud, timeout=1.0)
        except serial.SerialException as exc:
            self.error = str(exc)
            return

        with ser:
            ser.write(nmea_command(PMTK_RMC_GGA_ONLY))
            while not self._stop_event.is_set():
                try:
                    raw = ser.readline()
                except serial.SerialException as exc:
                    self.error = str(exc)
                    return
                line = raw.decode("ascii", errors="replace").strip()
                if not line.startswith("$"):
                    continue
                try:
                    self._handle(pynmea2.parse(line))
                except (pynmea2.ParseError, ValueError, TypeError, AttributeError):
                    continue   # garbled / partial sentence -- skip it

    def _handle(self, msg):
        kind = msg.sentence_type
        if kind == "RMC":
            with self._lock:
                if msg.status != "A":          # 'V' = receiver has no fix
                    self._fix.valid = False
                    return
                knots = msg.spd_over_grnd
                self._fix.valid = True
                self._fix.latitude = msg.latitude
                self._fix.longitude = msg.longitude
                self._fix.speed_ms = float(knots) * KNOTS_TO_MS if knots is not None else 0.0
                self._fix.updated_at = time.monotonic()
        elif kind == "GGA":
            with self._lock:
                self._fix.sats = int(msg.num_sats) if msg.num_sats else None


# =============================================================================
# MAX30102
# =============================================================================

class MAX30102:
    """Minimal MAX30102 driver: SpO2 mode (red + IR), 100 Hz, 18-bit samples."""

    REG_INTR_ENABLE_1 = 0x02
    REG_INTR_ENABLE_2 = 0x03
    REG_FIFO_WR_PTR = 0x04
    REG_OVF_COUNTER = 0x05
    REG_FIFO_RD_PTR = 0x06
    REG_FIFO_DATA = 0x07
    REG_FIFO_CONFIG = 0x08
    REG_MODE_CONFIG = 0x09
    REG_SPO2_CONFIG = 0x0A
    REG_LED1_PA = 0x0C          # red
    REG_LED2_PA = 0x0D          # IR
    REG_PART_ID = 0xFF

    BYTES_PER_SAMPLE = 6        # 3 bytes red + 3 bytes IR
    MAX_SAMPLES_PER_READ = 5    # 30 bytes, inside SMBus's 32-byte block limit

    def __init__(self, bus=I2C_BUS, address=MAX30102_ADDR):
        try:
            from smbus2 import SMBus
        except ModuleNotFoundError as exc:
            if exc.name == "fcntl":
                # smbus2 needs Linux's fcntl/ioctl: it imports fine on the Pi
                # but not on Windows/macOS, where there is no I2C bus anyway.
                raise RuntimeError(
                    "I2C is not available on this machine (no fcntl). "
                    "run_pipeline.py must run on the Raspberry Pi; on a PC, "
                    "use analytics/metrics.py or simulation/test_fft.py with "
                    "the simulated data instead.") from exc
            raise RuntimeError(
                f"Python package '{exc.name}' is not installed for "
                f"{sys.executable}. On Raspberry Pi OS install it with "
                f"'sudo apt install python3-smbus2 python3-serial python3-nmea2', "
                f"or in a virtualenv with 'pip install smbus2 pyserial pynmea2'."
            ) from exc

        self.address = address
        try:
            self.bus = SMBus(bus)
        except PermissionError as exc:
            raise RuntimeError(
                f"Permission denied on /dev/i2c-{bus} ({exc}). Add your user "
                f"to the i2c group: 'sudo usermod -aG i2c $USER', then log out "
                f"and back in (or reboot).") from exc
        except OSError as exc:
            raise RuntimeError(
                f"Cannot open I2C bus {bus} ({exc}). Enable I2C with "
                f"'sudo raspi-config' -> Interface Options -> I2C, then "
                f"reboot.") from exc

        try:
            part = self._read(self.REG_PART_ID)
        except OSError as exc:
            self.bus.close()
            raise RuntimeError(
                f"No response from MAX30102 at 0x{address:02x} ({exc}). "
                f"Check wiring; 'i2cdetect -y {bus}' should list 57.") from exc
        if part != MAX30102_PART_ID:
            self.bus.close()
            raise RuntimeError(f"MAX30102 not found at 0x{address:02x} "
                               f"(part id 0x{part:02x}, expected 0x{MAX30102_PART_ID:02x})")
        self._configure()

    def _read(self, reg):
        return self.bus.read_byte_data(self.address, reg)

    def _write(self, reg, value):
        self.bus.write_byte_data(self.address, reg, value)

    def _configure(self):
        self._write(self.REG_MODE_CONFIG, 0x40)            # soft reset
        deadline = time.monotonic() + 1.0
        while self._read(self.REG_MODE_CONFIG) & 0x40:
            if time.monotonic() > deadline:
                raise RuntimeError("MAX30102 reset did not complete")
            time.sleep(0.01)

        self._write(self.REG_INTR_ENABLE_1, 0x00)          # polled, no interrupts
        self._write(self.REG_INTR_ENABLE_2, 0x00)
        self._write(self.REG_FIFO_WR_PTR, 0x00)
        self._write(self.REG_OVF_COUNTER, 0x00)
        self._write(self.REG_FIFO_RD_PTR, 0x00)
        self._write(self.REG_FIFO_CONFIG, 0x1F)            # no averaging, rollover on
        # ADC range 4096 nA | 100 samples/s | 411 us pulse (18-bit)
        self._write(self.REG_SPO2_CONFIG, 0b0_01_001_11)
        self._write(self.REG_LED1_PA, 0x24)                # ~7 mA
        self._write(self.REG_LED2_PA, 0x24)
        self._write(self.REG_MODE_CONFIG, 0x03)            # SpO2 mode: red + IR

    def read_fifo(self):
        """Drain the FIFO. Returns ([(red, ir), ...], samples_lost_to_overflow)."""
        wr = self._read(self.REG_FIFO_WR_PTR) & 0x1F
        rd = self._read(self.REG_FIFO_RD_PTR) & 0x1F
        lost = self._read(self.REG_OVF_COUNTER) & 0x1F
        available = (wr - rd) & 0x1F
        if available == 0 and lost:
            available = 32     # pointers equal because the FIFO is full, not empty

        samples = []
        while available > 0:
            k = min(available, self.MAX_SAMPLES_PER_READ)
            data = self.bus.read_i2c_block_data(self.address, self.REG_FIFO_DATA,
                                                k * self.BYTES_PER_SAMPLE)
            for i in range(k):
                b = data[i * 6:(i + 1) * 6]
                red = ((b[0] << 16) | (b[1] << 8) | b[2]) & 0x3FFFF
                ir = ((b[3] << 16) | (b[4] << 8) | b[5]) & 0x3FFFF
                samples.append((red, ir))
            available -= k
        return samples, lost

    def close(self):
        try:
            self._write(self.REG_MODE_CONFIG, 0x80)        # shutdown, LEDs off
        finally:
            self.bus.close()


# =============================================================================
# LSM6DS3 IMU (adafruit-circuitpython-lsm6ds via Blinka)
# =============================================================================

# Tried in order. LSM6DS33 and LSM6DS3 both report WHO_AM_I 0x69; many cheap
# "LSM6DS3" breakouts actually carry the LSM6DS3TR-C (WHO_AM_I 0x6A), which
# the LSM6DS33 class rejects -- so fall back to the matching driver.
IMU_DRIVERS = [
    ("LSM6DS33", "adafruit_lsm6ds.lsm6ds33", "LSM6DS33"),
    ("LSM6DS3", "adafruit_lsm6ds.lsm6ds3", "LSM6DS3"),
    ("LSM6DS3TR-C", "adafruit_lsm6ds.lsm6ds3trc", "LSM6DS3TRC"),
]


def open_imu(address=IMU_ADDR):
    """Open and configure the IMU. Returns (sensor, chip_name, i2c).

    Imports happen here, not at module level, so this file still loads on a
    laptop. Every failure becomes a RuntimeError with a hint, which the
    pipeline catches to carry on without the IMU.
    """
    try:
        import board
    except Exception as exc:   # Blinka raises various errors off-Pi
        raise RuntimeError(
            f"Blinka 'board' unavailable ({exc}). Run on the Pi with "
            f"'pip install adafruit-blinka' inside the venv.") from exc
    try:
        from adafruit_lsm6ds import AccelRange, GyroRange, Rate
    except ImportError as exc:
        raise RuntimeError(
            f"{exc}. Install with 'pip install adafruit-circuitpython-lsm6ds' "
            f"inside the venv.") from exc

    try:
        i2c = board.I2C()
    except Exception as exc:
        raise RuntimeError(f"Cannot open I2C for the IMU ({exc}).") from exc

    errors = []
    for chip, module, cls in IMU_DRIVERS:
        try:
            driver = getattr(importlib.import_module(module), cls)
        except (ImportError, AttributeError):
            continue           # older library without this chip's module
        try:
            sensor = driver(i2c, address=address)
        except (RuntimeError, OSError, ValueError) as exc:
            errors.append(f"{chip}: {exc}")
            continue

        # +/-8 g keeps foot-strike peaks unclipped; 104 Hz matches our 100 Hz PPG.
        sensor.accelerometer_range = AccelRange.RANGE_8G
        sensor.gyro_range = GyroRange.RANGE_1000_DPS
        sensor.accelerometer_data_rate = Rate.RATE_104_HZ
        sensor.gyro_data_rate = Rate.RATE_104_HZ
        return sensor, chip, i2c

    try:
        i2c.deinit()
    except Exception:
        pass
    raise RuntimeError(
        f"No LSM6DS3-family IMU at 0x{address:02x} ({'; '.join(errors) or 'no driver'}). "
        f"'i2cdetect -y 1' should list {address:02x}; "
        f"'i2cget -y 1 0x{address:02x} 0x0f' gives WHO_AM_I "
        f"(0x69 = LSM6DS3/DS33, 0x6a = LSM6DS3TR-C).")


class IMUReader(threading.Thread):
    """Background thread: polls the IMU at ~104 Hz into a timestamped buffer.

    The library has no FIFO access, and the main loop only wakes every 20 ms,
    so the IMU gets its own thread. Samples are stored with time.monotonic()
    and later interpolated onto each PPG sample's time. Transient I2C errors
    are skipped; after IMU_MAX_CONSECUTIVE_ERRORS in a row the thread sets
    `error` and stops, and the pipeline continues without the IMU.
    """

    def __init__(self, sensor, chip, i2c):
        super().__init__(name="imu-reader", daemon=True)
        self.sensor = sensor
        self.chip = chip
        self.i2c = i2c
        self.error = None
        self.read_errors = 0
        self._buf = collections.deque(maxlen=int(IMU_BUFFER_S * IMU_POLL_HZ) + 8)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        period = 1.0 / IMU_POLL_HZ
        next_t = time.monotonic()
        consecutive = 0
        while not self._stop_event.is_set():
            try:
                ax, ay, az = self.sensor.acceleration      # m/s^2
                gx, gy, gz = self.sensor.gyro              # rad/s
            except (OSError, RuntimeError) as exc:
                consecutive += 1
                self.read_errors += 1
                if consecutive >= IMU_MAX_CONSECUTIVE_ERRORS:
                    self.error = f"{consecutive} consecutive read failures ({exc})"
                    return
            else:
                consecutive = 0
                sample = (time.monotonic(),
                          ax / STANDARD_GRAVITY, ay / STANDARD_GRAVITY, az / STANDARD_GRAVITY,
                          gx * RAD_TO_DEG, gy * RAD_TO_DEG, gz * RAD_TO_DEG)
                with self._lock:
                    self._buf.append(sample)

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                next_t = time.monotonic()      # fell behind: resync, don't burst

    def interpolate(self, times):
        """IMU values at the given monotonic times, shape (len(times), 6).

        Columns: accel x/y/z (g), gyro x/y/z (deg/s). Returns None if there is
        no recent data (IMU stalled or failed).
        """
        with self._lock:
            if len(self._buf) < 2:
                return None
            data = np.array(self._buf)
        if times[-1] - data[-1, 0] > IMU_STALE_S:
            return None
        return np.column_stack([np.interp(times, data[:, 0], data[:, c])
                                for c in range(1, 7)])

    def close(self):
        try:
            from adafruit_lsm6ds import Rate
            self.sensor.accelerometer_data_rate = Rate.RATE_SHUTDOWN
            self.sensor.gyro_data_rate = Rate.RATE_SHUTDOWN
        except Exception:
            pass               # best effort -- never mask the real exit path
        try:
            self.i2c.deinit()
        except Exception:
            pass


# =============================================================================
# Live heart-rate estimate (FFT motion-artifact cancellation)
# =============================================================================

def estimate_hr(ir_window, accel_window, prev_bpm):
    """Live HR from the last HR_WINDOW_S of IR + accelerometer magnitude.

    Returns analytics.metrics.hr_motion_compensated's dict, or None while the
    window is filling or the sensor is off skin. If any accel sample in the
    window is missing (IMU absent/stalled), the estimate falls back to the
    uncompensated strongest peak.
    """
    n = len(ir_window)
    if n < HR_WINDOW_S * PPG_FS:
        return None
    x = np.asarray(ir_window, dtype=float)
    if x.mean() < NO_FINGER_IR:
        return None
    a = np.asarray(accel_window, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        a = None
    return hr_motion_compensated(x, a, PPG_FS, prev_bpm)


# =============================================================================
# Pipeline
# =============================================================================

def _fmt(value, spec):
    return "" if value is None else format(value, spec)


def record(out_path, duration_s=None, gps_port=GPS_PORT, gps_baud=GPS_BAUD,
           use_imu=True, imu_addr=IMU_ADDR):
    """Log PPG + IMU + GPS until `duration_s` elapses or Ctrl+C. Returns rows written."""
    sensor = MAX30102()
    gps = GPSReader(gps_port, gps_baud)
    imu = None

    window_len = int(HR_WINDOW_S * PPG_FS)
    ir_window = collections.deque(maxlen=window_len)
    accel_window = collections.deque(maxlen=window_len)   # |a| in g, NaN if no IMU
    sample_index = 0          # sensor-clock sample count -> uniform timestamps
    rows = 0
    hr_bpm = hr_raw = cadence = None
    gps_error_reported = imu_error_reported = False

    try:
        if use_imu:
            try:
                imu = IMUReader(*open_imu(imu_addr))
                imu.start()
                print(f"IMU: {imu.chip} at 0x{imu_addr:02x}")
            except RuntimeError as exc:
                print(f"  ! IMU unavailable ({exc}); logging without "
                      f"motion-artifact cancellation")
        gps.start()

        print(f"Recording to {out_path}  (Ctrl+C to stop)")
        t_start = time.monotonic()
        next_status = t_start + 1.0

        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(LOG_COLUMNS)

            try:
                while duration_s is None or time.monotonic() - t_start < duration_s:
                    samples, lost = sensor.read_fifo()
                    t_read = time.monotonic()
                    if lost:
                        print(f"  ! PPG FIFO overflow: {lost} sample(s) dropped")
                        sample_index += lost       # keep timestamps on the sensor clock

                    fix = gps.snapshot()
                    lat = fix.latitude if fix.valid else None
                    lon = fix.longitude if fix.valid else None
                    spd = fix.speed_ms if fix.valid else None

                    # The newest FIFO sample is ~now; earlier ones are 10 ms
                    # apart. Interpolate the IMU onto exactly those instants.
                    imu_vals = None
                    if imu is not None and samples:
                        k = len(samples)
                        imu_vals = imu.interpolate(t_read - np.arange(k - 1, -1, -1) / PPG_FS)

                    for i, (red, ir) in enumerate(samples):
                        ir_window.append(ir)
                        if imu_vals is not None:
                            ax, ay, az, gx, gy, gz = imu_vals[i]
                            accel_window.append(math.sqrt(ax * ax + ay * ay + az * az))
                            imu_cells = [f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}",
                                         f"{gx:.2f}", f"{gy:.2f}", f"{gz:.2f}"]
                        else:
                            accel_window.append(math.nan)
                            imu_cells = [""] * 6
                        writer.writerow([
                            f"{sample_index / PPG_FS:.2f}", ir, red,
                            *imu_cells,
                            _fmt(lat, ".7f"), _fmt(lon, ".7f"), _fmt(spd, ".3f"),
                            int(fix.valid), _fmt(fix.sats, "d"),
                            _fmt(hr_bpm, ".1f"), _fmt(hr_raw, ".1f"), _fmt(cadence, ".1f"),
                        ])
                        sample_index += 1
                        rows += 1

                    now = time.monotonic()
                    if now >= next_status:
                        next_status += 1.0
                        est = estimate_hr(ir_window, accel_window, hr_bpm)
                        if est is None:
                            hr_bpm = hr_raw = cadence = None
                        else:
                            hr_bpm, hr_raw, cadence = (est["hr_bpm"], est["hr_bpm_raw"],
                                                       est["cadence_spm"])
                        f.flush()

                        if gps.error and not gps_error_reported:
                            print(f"  ! GPS unavailable ({gps.error}); "
                                  f"logging without position")
                            gps_error_reported = True
                        if imu is not None and imu.error and not imu_error_reported:
                            print(f"  ! IMU stopped ({imu.error}); continuing "
                                  f"without motion-artifact cancellation")
                            imu_error_reported = True

                        gps_txt = (f"{fix.latitude:.6f},{fix.longitude:.6f} "
                                   f"{fix.speed_ms:4.1f} m/s sats={fix.sats}"
                                   if fix.valid else "no fix")
                        hr_txt = f"{hr_bpm:5.1f} BPM" if hr_bpm else "  --- BPM"
                        if hr_raw is not None and hr_bpm is not None and abs(hr_raw - hr_bpm) > 3:
                            hr_txt += f" (raw {hr_raw:5.1f})"
                        if imu is None or imu_vals is None:
                            imu_txt = "IMU --"
                        else:
                            a = accel_window[-1]
                            cad_txt = f"{cadence:3.0f} SPM" if cadence else "still"
                            imu_txt = f"|a|={a:4.2f} g {cad_txt}"
                        print(f"  t={now - t_start:7.1f}s  {hr_txt}  {imu_txt}  GPS {gps_txt}")

                    time.sleep(0.02)   # FIFO holds 32 samples = 320 ms of headroom
            except KeyboardInterrupt:
                print("\nStopped by user.")
    finally:
        gps.stop()
        if imu is not None:
            imu.stop()
            imu.join(timeout=1.0)
            imu.close()
        sensor.close()
        if gps.ident is not None:          # join() raises if never started
            gps.join(timeout=2.0)

    if imu is not None and imu.read_errors:
        print(f"IMU: {imu.read_errors} transient I2C read error(s) skipped")

    print(f"Wrote {rows} samples ({rows / PPG_FS:.1f} s) to {out_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", type=float, default=None,
                        help="seconds to record (default: until Ctrl+C)")
    parser.add_argument("--out", default=None,
                        help="CSV path (default: logger/sessions/session_<time>.csv)")
    parser.add_argument("--gps-port", default=GPS_PORT)
    parser.add_argument("--gps-baud", type=int, default=GPS_BAUD)
    parser.add_argument("--imu-addr", type=lambda s: int(s, 0), default=IMU_ADDR,
                        help="IMU I2C address (default 0x6B)")
    parser.add_argument("--no-imu", action="store_true",
                        help="don't use the IMU (no motion-artifact cancellation)")
    args = parser.parse_args()

    out_path = args.out
    if out_path is None:
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(LOG_DIR, f"session_{stamp}.csv")

    try:
        rows = record(out_path, args.duration, args.gps_port, args.gps_baud,
                      use_imu=not args.no_imu, imu_addr=args.imu_addr)
    except RuntimeError as exc:
        sys.exit(f"Heart-rate sensor unavailable: {exc}")

    if rows:
        from analytics.metrics import summarize
        print()
        summarize(out_path)


if __name__ == "__main__":
    main()
