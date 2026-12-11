"""Standalone check for the LSM6DS3 IMU on I2C bus 1.

Uses the exact open/configure code from run_pipeline.py, then prints live
accelerometer (g) and gyro (deg/s) readings at 5 Hz, plus the achieved raw
poll rate. Lying flat and still, |a| should read ~1.00 g and gyro ~0 deg/s.

    python sensors/test_accelerometer.py              # 0x6B, 10 s
    python sensors/test_accelerometer.py --addr 0x6A --duration 30

Needs (inside the venv): pip install adafruit-blinka adafruit-circuitpython-lsm6ds
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_pipeline import IMU_ADDR, RAD_TO_DEG, STANDARD_GRAVITY, open_imu  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--addr", type=lambda s: int(s, 0), default=IMU_ADDR)
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    try:
        sensor, chip, i2c = open_imu(args.addr)
    except RuntimeError as exc:
        sys.exit(f"IMU not available: {exc}")
    print(f"Found {chip} at 0x{args.addr:02x}  (Ctrl+C to stop)\n")

    reads = errors = 0
    t0 = time.monotonic()
    next_print = t0
    try:
        while time.monotonic() - t0 < args.duration:
            try:
                ax, ay, az = (v / STANDARD_GRAVITY for v in sensor.acceleration)
                gx, gy, gz = (v * RAD_TO_DEG for v in sensor.gyro)
            except OSError as exc:
                errors += 1
                print(f"  ! read error: {exc}")
                time.sleep(0.05)
                continue
            reads += 1
            now = time.monotonic()
            if now >= next_print:
                next_print += 0.2
                mag = math.sqrt(ax * ax + ay * ay + az * az)
                print(f"  accel g  x={ax:+6.3f} y={ay:+6.3f} z={az:+6.3f}  |a|={mag:5.3f}"
                      f"   gyro dps  x={gx:+7.1f} y={gy:+7.1f} z={gz:+7.1f}")
    except KeyboardInterrupt:
        pass
    finally:
        try:
            i2c.deinit()
        except Exception:
            pass

    elapsed = time.monotonic() - t0
    print(f"\n{reads} reads in {elapsed:.1f} s = {reads / elapsed:.0f} reads/s "
          f"(pipeline needs >= ~100), {errors} error(s)")


if __name__ == "__main__":
    main()
