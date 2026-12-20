"""Check everything that has to be true before a flight, and say what is not.

Run this before each session. Every failure it catches is one you would
otherwise find with a drone in the air or a class waiting.

    python preflight.py --camera 0 --checkpoint policy_25ep.pt --group 1

Skip the radio checks when the drone is not to hand:

    python preflight.py --camera 0 --checkpoint policy_25ep.pt

Exit status is 0 when nothing failed, 1 otherwise, so it can gate a script.
"""

import argparse
import time
from math import isfinite
from pathlib import Path

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"

RECEIVER_SIZE = (640, 480)       # what the Skydroid receiver delivers
# Thresholds measured, not guessed. Across 160 frames sampled from 40 trials in
# il_dataset the lowest real saturation was 31.7 and the 1st percentile 33.1,
# while the static the receiver showed on 19 December -- grey noise, no lock --
# read 14.5. A floor of 10 passed that static as a mere warning, which is the
# gap this closes. 22 sits clear of both: 1.5x above the static and 1.4x below
# the dimmest real frame on record.
#
# Saturation, not brightness, is the discriminator. It is close to
# scale-invariant: dimming a real frame to 8% of its brightness left saturation
# at 91 while brightness fell to 10.5. So a genuinely dark course still reads as
# a picture, and failing on brightness would block the reduced-lighting flights
# the pilot deliberately practises. Brightness is reported, and warns, but never
# fails on its own.
SATURATION_FLOOR = 22.0   # below this the receiver is showing static, not a picture
SATURATION_LOW = 35.0     # a real but washed-out picture; the course reads about 75
BRIGHTNESS_LOW = 60.0     # recorded flights run 98-150; below this, check the lighting
DATASET_CROP = 110               # every trial in il_dataset was recorded at this
LATENCY_BUDGET_MS = 35.0         # of the 50 ms control period, leaving room for capture + radio
BATTERY_GOOD = 3.8               # volts; a Crazyflie flies poorly below this
BATTERY_FLOOR = 3.6


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, name, detail=""):
        self.rows.append((status, name, detail))
        mark = {PASS: "  ok  ", FAIL: " FAIL ", WARN: " warn ", SKIP: " skip "}[status]
        print(f"[{mark}] {name}" + (f"\n           {detail}" if detail else ""), flush=True)
        return status

    @property
    def failed(self):
        return any(status == FAIL for status, _, _ in self.rows)

    def summary(self):
        counts = {s: 0 for s in (PASS, FAIL, WARN, SKIP)}
        for status, _, _ in self.rows:
            counts[status] += 1
        print("\n" + "-" * 60)
        print(f"{counts[PASS]} passed, {counts[FAIL]} failed, "
              f"{counts[WARN]} warnings, {counts[SKIP]} skipped")
        if self.failed:
            print("\nNOT READY TO FLY -- fix the failures above.")
            return 1
        if counts[PASS] == 0:
            print("\nNOTHING WAS CHECKED. Pass --camera, --checkpoint and --group.")
            return 1
        if counts[SKIP]:
            skipped = ", ".join(name for status, name, _ in self.rows if status == SKIP)
            print(f"\nNot checked: {skipped}")
        if counts[WARN]:
            print("\nReady to fly, but read the warnings.")
        else:
            print("\nReady to fly.")
        return 0


def check_camera(report, index):
    """The Mac renumbers cameras, so the built-in one often steals index 0."""
    try:
        import cv2
    except ImportError:
        return report.add(FAIL, "Camera", "opencv is not installed in this environment")

    capture = cv2.VideoCapture(index)
    try:
        if not capture.isOpened():
            return report.add(
                FAIL, f"Camera {index} opens",
                "Nothing on that index. Either the receiver is unplugged, the index is "
                "wrong (re-run the scan in camera_test.ipynb), or macOS has not granted "
                "this terminal camera access -- check System Settings > Privacy & "
                "Security > Camera.")
        ok, frame = capture.read()
        if not ok or frame is None:
            return report.add(FAIL, f"Camera {index} delivers frames",
                              "Opened but gave no frame -- is the receiver plugged in and on?")
        height, width = frame.shape[:2]
        if (width, height) != RECEIVER_SIZE:
            return report.add(
                FAIL, f"Camera {index} is the receiver",
                f"Gives {width}x{height}, receiver gives {RECEIVER_SIZE[0]}x{RECEIVER_SIZE[1]}. "
                f"This is probably the Mac's built-in camera; pass the right --camera.")
        report.add(PASS, f"Camera {index} is the receiver", f"{width}x{height}")

        # An unlocked analog receiver shows grey static: it is neither frozen nor
        # uniform, so a liveness check alone passes it. Seven flights on
        # 16 December were flown on static because this check only asked whether
        # frames were arriving. Colour saturation is the discriminator -- static
        # has none, the course has plenty.
        import numpy as np
        first = frame.copy()
        time.sleep(0.3)
        frames = [first]
        for _ in range(4):
            ok, extra = capture.read()
            if ok and extra is not None:
                frames.append(extra)

        if len(frames) > 1 and np.array_equal(frames[0], frames[-1]):
            return report.add(FAIL, "Video is live",
                              "Two frames 0.3 s apart are identical -- the picture is frozen. "
                              "Check the drone's camera is powered.")

        saturation = float(np.mean([
            cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 1].mean() for f in frames]))
        brightness = float(np.mean([f.mean() for f in frames]))
        detail = f"saturation {saturation:.0f}, brightness {brightness:.0f}"

        if saturation < SATURATION_FLOOR:
            return report.add(
                FAIL, "Receiver is showing a picture",
                f"{detail}. Saturation near zero means grey noise, not an image -- the "
                f"receiver is not locked to a transmitter. Check the camera on the drone "
                f"is powered, the channels match, and both antennas are on. "
                f"The course reads about 70; recorded demos run 97-150 brightness.")
        if saturation < SATURATION_LOW:
            report.add(WARN, "Receiver is showing a picture",
                       f"{detail}. Low for this course -- the dimmest frame in "
                       f"il_dataset reads 32 and the median 75, so check the picture "
                       f"looks right before flying.")
        elif brightness < BRIGHTNESS_LOW:
            report.add(WARN, "Receiver is showing a picture",
                       f"{detail}. The picture is real -- saturation is well above the "
                       f"static floor -- but dark: recorded flights run 98-150. Fine for "
                       f"a reduced-lighting run, worth a look otherwise. Note the "
                       f"receiver's auto-gain keeps brightening for several seconds "
                       f"after it first sees the course, so give it time or pass "
                       f"--settle to fly_dagger.py.")
        elif float(np.mean([f.std() for f in frames])) < 5.0:
            report.add(WARN, "Receiver is showing a picture",
                       f"{detail}, but nearly uniform -- lens cap on?")
        else:
            report.add(PASS, "Receiver is showing a picture", detail)
        return PASS
    finally:
        capture.release()


def check_checkpoint(report, path):
    """Load it the way fly_policy.py will, and report what it expects to see."""
    if not Path(path).exists():
        report.add(FAIL, "Checkpoint exists", f"No such file: {path}")
        return None
    try:
        import torch
        from train_policy import restore_policy
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = restore_policy(saved).eval()
    except Exception as error:
        report.add(FAIL, "Checkpoint loads", f"{type(error).__name__}: {error}")
        return None

    stats = saved["stats"]
    crop = int(stats["crop_top"])
    size = tuple(stats["image_size"])
    actions = [tuple(a) for a in stats["action_set"]]
    report.add(PASS, "Checkpoint loads",
               f"{saved.get('architecture', 'unknown')}, {len(actions)} commands, "
               f"{size[0]}x{size[1]} input")

    if crop != DATASET_CROP:
        report.add(WARN, "Crop matches the dataset",
                   f"Checkpoint crops {crop} rows, every trial in il_dataset uses "
                   f"{DATASET_CROP}. Recording against this policy will not match.")
    else:
        report.add(PASS, "Crop matches the dataset", f"crop_top = {crop}")

    hover = [a for a in actions if not any(a)]
    if hover:
        report.add(PASS, "Hover will be masked in flight",
                   f"{hover[0]} is in the action set; fly_policy.py blocks it by default")

    bad = [a for a in actions
           if len(a) != 4 or not all(isfinite(v) for v in a) or any(a[2:])
           or abs(a[0]) > 0.2 or abs(a[1]) > 0.2]
    if bad:
        report.add(FAIL, "Commands are within course limits", f"Out of range: {bad}")
    else:
        report.add(PASS, "Commands are within course limits", "all horizontal, |v| <= 0.2 m/s")

    metrics = saved.get("metrics") or {}
    if "balanced_accuracy" in metrics:
        report.add(PASS, "Checkpoint carries its scores",
                   f"best epoch {metrics.get('epoch', '?')}, "
                   f"accuracy {metrics['accuracy']:.3f}, "
                   f"balanced {metrics['balanced_accuracy']:.3f}")
    return model, stats


def check_latency(report, model, stats, runs=60):
    """The loop runs at 20 Hz, so inference has to leave room for everything else."""
    import torch
    torch.set_num_threads(2)   # fly_policy.py does the same; otherwise this is not a flight number
    height, width = tuple(stats["image_size"])
    channels = 3 * len(stats.get("frame_offsets", (0,))) if "frame_offsets" in stats else 3
    sample = torch.randn(1, channels, height, width)
    try:
        with torch.inference_mode():
            for _ in range(10):
                model(sample)
            times = []
            for _ in range(runs):
                start = time.perf_counter()
                model(sample)
                times.append((time.perf_counter() - start) * 1000.0)
    except Exception as error:
        return report.add(FAIL, "Inference runs on CPU", f"{type(error).__name__}: {error}")

    times.sort()
    median = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    detail = f"median {median:.1f} ms, p95 {p95:.1f} ms (budget {LATENCY_BUDGET_MS:.0f} ms)"
    if p95 > LATENCY_BUDGET_MS:
        load = ""
        try:
            import os
            one_minute = os.getloadavg()[0]
            if one_minute > 2.0:
                load = (f"\n           Load average is {one_minute:.1f}: something else is using "
                        f"the CPU (training? a backup?). Close it and re-run before believing this.")
        except (AttributeError, OSError):
            pass
        return report.add(FAIL, "Inference fits the control period", detail + load)
    if median > LATENCY_BUDGET_MS * 0.8:
        return report.add(WARN, "Inference fits the control period", detail + " -- close to budget")
    return report.add(PASS, "Inference fits the control period", detail)


def check_radio(report, group, timeout=10.0):
    """Connect, read the battery, disconnect. Never arms, never spins a motor."""
    try:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    except ImportError:
        report.add(FAIL, "cflib is installed", "pip install cflib")
        return

    uri = f"radio://0/{group}/2M"
    try:
        cflib.crtp.init_drivers(enable_debug_driver=False)
    except Exception as error:
        report.add(FAIL, "Radio drivers start", f"{type(error).__name__}: {error}")
        return

    try:
        with SyncCrazyflie(uri, cf=Crazyflie()) as connection:
            report.add(PASS, f"Drone answers on group {group}", uri)

            readings = {}

            def on_log(_timestamp, data, _config):
                readings.update(data)

            log = LogConfig(name="preflight", period_in_ms=100)
            log.add_variable("pm.vbat", "float")
            log.add_variable("stateEstimate.z", "float")
            connection.cf.log.add_config(log)
            log.data_received_cb.add_callback(on_log)
            log.start()
            deadline = time.monotonic() + timeout
            while "pm.vbat" not in readings and time.monotonic() < deadline:
                time.sleep(0.05)
            log.stop()

            volts = readings.get("pm.vbat")
            if volts is None:
                report.add(FAIL, "Battery readable", f"No pm.vbat within {timeout:.0f} s")
            elif volts < BATTERY_FLOOR:
                report.add(FAIL, "Battery charged",
                           f"{volts:.2f} V -- too low to fly, swap or charge it")
            elif volts < BATTERY_GOOD:
                report.add(WARN, "Battery charged",
                           f"{volts:.2f} V -- enough for a short flight, "
                           f"swap before a scored run")
            else:
                report.add(PASS, "Battery charged", f"{volts:.2f} V")
    except Exception as error:
        report.add(FAIL, f"Drone answers on group {group}",
                   f"{type(error).__name__}: {error}\n           "
                   f"Is it switched on, and is the dongle plugged in?")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, help="Receiver index (skipped if omitted)")
    parser.add_argument("--checkpoint", type=Path, help="Policy to check (skipped if omitted)")
    parser.add_argument("--group", type=int, help="Radio channel (skipped if omitted)")
    args = parser.parse_args()

    if args.group is not None and not 0 <= args.group <= 125:
        parser.error("--group must be between 0 and 125")

    print("Pre-flight check\n" + "-" * 60)
    report = Report()

    if args.camera is None:
        report.add(SKIP, "Camera", "pass --camera to check the receiver")
    else:
        check_camera(report, args.camera)

    loaded = None
    if args.checkpoint is None:
        report.add(SKIP, "Checkpoint", "pass --checkpoint to check the policy")
    else:
        loaded = check_checkpoint(report, args.checkpoint)

    if loaded is None:
        report.add(SKIP, "Inference latency", "needs a checkpoint that loads")
    else:
        check_latency(report, *loaded)

    if args.group is None:
        report.add(SKIP, "Radio and battery", "pass --group to check the drone")
    else:
        check_radio(report, args.group)

    raise SystemExit(report.summary())


if __name__ == "__main__":
    main()
