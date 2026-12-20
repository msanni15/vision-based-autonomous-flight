"""Fly the policy and record corrections: a DAgger round.

Behavior cloning only ever sees the states the pilot visited. The moment the
drone drifts somewhere the demonstrations never went, the policy is guessing --
that is the distribution shift the 87-flight dataset cannot fix on its own.
DAgger closes the loop: let the policy fly, take over whenever it is about to
get something wrong, and record the pilot's command against the frame the
policy was actually looking at. Retraining on those frames teaches the policy
what to do in the states it puts itself in.

Every frame is recorded, in the same layout keyboard_control_IL.py writes, so
the result drops straight into il_dataset/ and train_policy.py reads it with no
changes. Frames where the pilot held a key are labeled with the pilot's command
and flagged `intervention: true`. Frames where the pilot stayed off the keys are
labeled with the policy's own command -- silence counts as agreement. The flag
lets you train on corrections only if you prefer.

Preview first, without the drone:

    python fly_dagger.py --camera 0 --checkpoint policy_25ep.pt

Then with the drone:

    python fly_dagger.py --camera 0 --checkpoint policy_25ep.pt \\
        --fly --group 1 --min-forward 0.5 --max-forward 3.0
"""

import argparse
import json
import shutil
import time
from collections import deque
from math import isfinite
from pathlib import Path
from threading import Lock, Thread

import cv2
import numpy as np
from pynput import keyboard

from fly_policy import (CameraFeed, FRAME_EXPIRY, PERIOD, Policy, RAW_SHAPE,
                        SIGNAL_TIMEOUT, STOP)
from landing_marker import GOAL_CROP_TOP, LandingMarker, find_goal_box

MAX_TRIAL = 99
STATE_KEYS = ("x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw")


class Override:
    """Watch the keyboard; while a movement key is held the pilot is in charge.

    Mapping matches keyboard_control_IL.py exactly, so muscle memory from
    recording demos carries over: w/s forward/back, a/d left/right, space/c
    up/down, q/e yaw. Holding w+d is a forward-right diagonal, the same command
    the policy would pick.
    """

    MOVEMENT = frozenset("wsadqec") | {"space"}

    def __init__(self, velocity):
        self.velocity = velocity
        self.pressed = set()
        self.quit = None          # "save", "discard" or "emergency"
        self._lock = Lock()
        self._listener = None

    def _on_press(self, key):
        char = getattr(key, "char", None)
        with self._lock:
            if key == keyboard.Key.space:
                self.pressed.add("space")
            elif key == keyboard.Key.esc:
                self.quit = "emergency"
                return False
            elif char == "l":
                self.quit = "save"
                return False
            elif char == "n":
                self.quit = "discard"
                return False
            elif char in self.MOVEMENT:
                self.pressed.add(char)

    def _on_release(self, key):
        char = getattr(key, "char", None)
        with self._lock:
            if key == keyboard.Key.space:
                self.pressed.discard("space")
            elif char is not None:
                self.pressed.discard(char)

    def __enter__(self):
        self._listener = keyboard.Listener(on_press=self._on_press,
                                           on_release=self._on_release)
        self._listener.start()
        return self

    def __exit__(self, *exc):
        if self._listener is not None:
            self._listener.stop()

    def command(self):
        """Return the pilot's command, or None when no movement key is held."""
        with self._lock:
            held = set(self.pressed)
        if not held:
            return None
        vx = vy = vz = 0.0
        yaw = 0.0
        if "w" in held:
            vx = self.velocity
        if "s" in held:
            vx = -self.velocity
        if "a" in held:
            vy = self.velocity
        if "d" in held:
            vy = -self.velocity
        if "space" in held:
            vz = self.velocity
        if "c" in held:
            vz = -self.velocity
        if "q" in held:
            yaw = 45.0
        if "e" in held:
            yaw = -45.0
        return (vx, vy, vz, yaw)


class Recorder:
    """Write a trial in keyboard_control_IL.py's layout.

    Unlike that script's collector, this one does not own a camera. The control
    loop hands it the frame it already pulled for the policy, so the recorded
    image is exactly the one the decision was made from -- which is the whole
    point of a DAgger round, and would not hold if two VideoCapture handles
    were fighting over the receiver.
    """

    def __init__(self, directory, trial, crop_top, camera_index, rate_hz,
                 settings=None):
        self.dir = Path(directory) / f"trial_{trial:02d}"
        self.trial = trial
        self.crop_top = crop_top
        self.camera_index = camera_index
        self.rate_hz = rate_hz
        # Which model and flags flew this trial. Without it a recording cannot be
        # attributed to the policy that produced it, and comparing two flights
        # becomes guesswork.
        self.settings = dict(settings or {})
        self.log = []
        self.count = 0
        self.start = None
        self.image_shape = None
        self.interventions = 0

    def begin(self):
        if self.dir.exists():
            raise RuntimeError(f"{self.dir} already exists; pick another --trial")
        (self.dir / "images").mkdir(parents=True)
        self.start = time.time()
        print(f"Recording to {self.dir}", flush=True)

    def add(self, raw_frame, state, action, intervention, policy_action):
        now = time.time()
        frame = raw_frame[self.crop_top:, :, :] if raw_frame.shape[0] > self.crop_top else raw_frame
        self.image_shape = list(frame.shape)
        name = f"frame_{self.count:06d}.jpg"
        cv2.imwrite(str(self.dir / "images" / name), frame)
        self.log.append({
            "timestep": self.count,
            "timestamp": now - self.start,
            "image_path": f"images/{name}",
            "state": {key: float(state.get(key, 0.0)) for key in STATE_KEYS},
            "action": [float(v) for v in action],
            # Extra keys, ignored by dataloader.py and audit_demonstrations.py.
            # Keep them: they are what makes this a DAgger round rather than
            # just more demos, and they let you train on corrections alone.
            "intervention": bool(intervention),
            "policy_action": [float(v) for v in policy_action],
        })
        self.count += 1
        if intervention:
            self.interventions += 1
        if self.count % 50 == 0:
            share = self.interventions / self.count
            print(f"  {self.count} frames, {self.interventions} corrections ({share:.0%})",
                  flush=True)

    def save(self):
        if not self.log:
            print("Nothing recorded, nothing saved.", flush=True)
            return None
        duration = time.time() - self.start
        json.dump(self.log, open(self.dir / "data_log.json", "w"), indent=2)
        json.dump({
            "session_name": self.dir.name,
            "trial_number": self.trial,
            "total_timesteps": self.count,
            "duration": duration,
            "collection_rate_hz": self.rate_hz,
            "camera_index": self.camera_index,
            "crop_top": self.crop_top,
            "image_shape": self.image_shape,
            "state_variables": list(STATE_KEYS),
            "action_format": ["vx", "vy", "vz", "yaw_rate"],
            "data_format": "Each entry contains synchronized state, action, and observation "
                           "(image) at a fixed timestep",
            # DAgger-only fields
            "source": "fly_dagger.py",
            "interventions": self.interventions,
            "intervention_share": self.interventions / self.count,
            "policy": self.settings,
        }, open(self.dir / "metadata.json", "w"), indent=2)
        share = self.interventions / self.count
        print(f"\nSaved {self.dir}", flush=True)
        print(f"  {self.count} frames over {duration:.1f}s "
              f"({self.count / duration:.1f} Hz)", flush=True)
        print(f"  {self.interventions} corrections ({share:.0%})", flush=True)
        if self.interventions == 0:
            print("  No corrections: this round adds nothing a demo would not. "
                  "Either the policy flew it, or the keys were not reaching the script.",
                  flush=True)
        return self.dir

    def discard(self):
        if self.dir.exists():
            shutil.rmtree(self.dir)
            print(f"Deleted {self.dir} ({self.count} frames)", flush=True)


def dagger_loop(camera, policy, override, recorder, send_motion, seconds,
                read_state, progress=None, min_forward=0.0, max_forward=None):
    """One round. Returns why it ended."""
    marker = LandingMarker()
    history = deque(maxlen=max(policy.offsets) + 1)
    start = time.monotonic()
    frame_seen = None
    reason = "flight time limit"
    announced = None

    while (now := time.monotonic()) - start < seconds:
        if override.quit is not None:
            return {"save": "pilot landed (save)", "discard": "pilot landed (discard)",
                    "emergency": "EMERGENCY STOP"}[override.quit]

        traveled = progress(now) if progress is not None else None
        if progress is not None and traveled is None:
            reason = "position estimate lost"
            break
        if max_forward is not None and traveled >= max_forward:
            reason = "forward travel limit"
            break

        latest = camera.latest
        age = now - (latest[0] if latest is not None else start)
        if camera.error or age > SIGNAL_TIMEOUT:
            reason = camera.error or "receiver frames lost"
            break

        if latest is None or age > FRAME_EXPIRY:
            send_motion(STOP)
            history.clear()
            policy.reset()
        elif latest[0] != frame_seen:
            frame_seen, raw = latest
            if traveled is None or traveled >= min_forward:
                if marker.update(find_goal_box(raw[GOAL_CROP_TOP:]), frame_seen):
                    reason = "white floor square confirmed"
                    break

            history.append(raw)
            policy_action = policy.command(history)
            pilot_action = override.command()
            action = pilot_action if pilot_action is not None else policy_action

            stale = time.monotonic() - frame_seen > FRAME_EXPIRY
            send_motion(action if not stale else STOP)
            recorder.add(raw, read_state(), action,
                         intervention=pilot_action is not None,
                         policy_action=policy_action)

            label = "PILOT  " if pilot_action is not None else "policy "
            line = f"{label}{action}"
            if pilot_action is not None and pilot_action != policy_action:
                line += f"   (policy wanted {policy_action})"
            if line != announced:
                print(line, flush=True)
                announced = line

        time.sleep(max(0.0, PERIOD - (time.monotonic() - now)))

    send_motion(STOP)
    return reason


def fly(camera, policy, override, recorder, args):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander

    from keyboard_control_IL import TAKEOFF_HEIGHT, VELOCITY, set_PID_controller

    if any(len(a) != 4 or not all(isfinite(v) for v in a)
           or abs(a[0]) > VELOCITY or abs(a[1]) > VELOCITY or any(a[2:])
           for a in policy.actions):
        raise ValueError("Checkpoint commands must be horizontal and within the course speeds")

    state = {key: 0.0 for key in STATE_KEYS}
    current_x = None

    cflib.crtp.init_drivers(enable_debug_driver=False)
    with SyncCrazyflie(f"radio://0/{args.group}/2M", cf=Crazyflie()) as connection:
        set_PID_controller(connection)
        cf = connection.cf

        def on_log(_timestamp, data, _config):
            nonlocal current_x
            for key, value in data.items():
                state[key.split(".")[-1]] = value
            current_x = (time.monotonic(), data["stateEstimate.x"])

        log = LogConfig(name="DAgger state", period_in_ms=50)
        for name in ("x", "y", "z", "vx", "vy", "vz"):
            log.add_variable(f"stateEstimate.{name}", "float")
        cf.log.add_config(log)
        log.data_received_cb.add_callback(on_log)
        log.start()

        commander = MotionCommander(connection)
        try:
            camera.wait_ready()
            cf.platform.send_arming_request(True)
            try:
                time.sleep(1.0)
                commander.take_off(TAKEOFF_HEIGHT, velocity=VELOCITY)
                # The receiver's auto-gain is still converging for the first
                # seconds after the camera sees the course: mean frame brightness
                # rises by about 10 (sometimes 20) between the first and last ten
                # frames of almost every recorded flight. Those opening frames are
                # therefore darker than anything in the training set, and they are
                # exactly the frames that decide the poles nearest the start.
                # Hovering longer lets the gain settle before the policy acts.
                # Note this does nothing for the policy itself: with
                # frame_offsets=(0,) it has no memory and builds no understanding
                # of the course while it waits.
                print(f"Hovering {args.settle:g} s to stabilise...", flush=True)
                time.sleep(args.settle)
                origin = current_x
                if origin is None or not isfinite(origin[1]) or time.monotonic() - origin[0] > 0.5:
                    raise RuntimeError("No fresh forward position after takeoff")

                def progress(now):
                    latest = current_x
                    if latest is None or now - latest[0] > 0.5 or not isfinite(latest[1]):
                        return None
                    return latest[1] - origin[1]

                recorder.begin()
                reason = dagger_loop(
                    camera, policy, override, recorder,
                    lambda a: commander.start_linear_motion(*a),
                    args.seconds, lambda: state, progress,
                    args.min_forward, args.max_forward,
                )
                print(f"Ended: {reason}", flush=True)
            finally:
                if override.quit == "emergency":
                    # Disarm first: a disarmed drone ignores leftover setpoints.
                    cf.platform.send_arming_request(False)
                    cf.commander.send_stop_setpoint()
                    if commander._thread is not None:
                        commander._thread.stop()
                        commander._thread = None
                    commander._is_flying = False
                else:
                    commander.land()
                    cf.platform.send_arming_request(False)
        finally:
            log.stop()


def next_trial(directory):
    directory = Path(directory)
    used = set()
    if directory.exists():
        for child in directory.iterdir():
            name = child.name
            if child.is_dir() and name.startswith("trial_"):
                try:
                    used.add(int(name.split("_", 1)[1]))
                except ValueError:
                    pass
    for number in range(1, MAX_TRIAL + 1):
        if number not in used:
            return number
    raise RuntimeError(f"No free trial number under {MAX_TRIAL} in {directory}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("dagger_data"),
                        help="Folder for the recorded trials (default dagger_data)")
    parser.add_argument("--trial", type=int, help="Trial number (default: next free one)")
    parser.add_argument("--crop", type=int,
                        help="Rows cropped off the top (default: the checkpoint's own crop_top, "
                             "which is what keeps these frames compatible with il_dataset)")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--allow-hover", action="store_true")
    parser.add_argument("--forward-penalty", type=float, default=0.0)
    parser.add_argument("--smooth", type=int, default=1)
    parser.add_argument("--fly", action="store_true", help="Arm and fly the Crazyflie")
    parser.add_argument("--group", type=int, help="Crazyflie radio channel")
    parser.add_argument("--min-forward", type=float)
    parser.add_argument("--max-forward", type=float)
    parser.add_argument("--settle", type=float, default=3.0,
                        help="Seconds to hover after takeoff before the policy "
                             "starts flying (default 3). The receiver's auto-gain "
                             "is still converging for the first seconds on the "
                             "course, so the opening frames are darker than the "
                             "training data -- and they are the frames that decide "
                             "the poles nearest the start. A longer settle gives "
                             "the camera time to adapt. It does NOT help the policy "
                             "understand the course: with frame_offsets=(0,) it has "
                             "no memory and learns nothing while hovering.")
    args = parser.parse_args()

    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.smooth < 1:
        parser.error("--smooth must be at least 1")
    if not isfinite(args.settle) or not 0 <= args.settle <= 30:
        parser.error("--settle must be between 0 and 30 seconds")

    if not isfinite(args.forward_penalty) or args.forward_penalty < 0:
        parser.error("--forward-penalty must be finite and not negative")
    if args.trial is not None and not 1 <= args.trial <= MAX_TRIAL:
        parser.error(f"--trial must be between 1 and {MAX_TRIAL}")
    if args.fly and (
        args.group is None or not 0 <= args.group <= 125
        or any(v is None or not isfinite(v) for v in (args.min_forward, args.max_forward))
        or not 0 <= args.min_forward < args.max_forward
    ):
        parser.error("--fly requires a radio group and measured limits "
                     "0 <= min-forward < max-forward")

    import torch
    torch.set_num_threads(2)
    policy = Policy(args.checkpoint, allow_hover=args.allow_hover,
                    forward_penalty=args.forward_penalty, smooth=args.smooth)

    crop = args.crop if args.crop is not None else int(policy.stats["crop_top"])
    if crop != int(policy.stats["crop_top"]):
        print(f"WARNING: recording at crop {crop} but the policy sees crop "
              f"{policy.stats['crop_top']}. The saved frames will not match what the "
              f"policy looked at, which defeats the point of a DAgger round.", flush=True)

    from keyboard_control_IL import VELOCITY
    trial = args.trial if args.trial is not None else next_trial(args.out)
    recorder = Recorder(args.out, trial, crop, args.camera, 1.0 / PERIOD,
                        settings={"checkpoint": str(args.checkpoint),
                                  "forward_penalty": args.forward_penalty,
                                  "smooth": args.smooth,
                                  "allow_hover": args.allow_hover,
                                  "seconds": args.seconds,
                                  "min_forward": args.min_forward,
                                  "max_forward": args.max_forward,
                                  "settle": args.settle,
                                  "flew": args.fly})

    print("\n=== Controls ===")
    print("hold w/s/a/d (+space/c, q/e): take over from the policy")
    print("l: stop and SAVE      n: stop and DISCARD      esc: EMERGENCY STOP")
    print("================\n")

    with CameraFeed(args.camera) as camera, Override(VELOCITY) as override:
        camera.wait_ready()
        if args.fly:
            fly(camera, policy, override, recorder, args)
        else:
            print("Preview: no radio connection, nothing will fly.", flush=True)
            print("Recording is live, so you can check the output format.\n", flush=True)
            recorder.begin()
            state = {key: 0.0 for key in STATE_KEYS}
            reason = dagger_loop(camera, policy, override, recorder,
                                 lambda a: None, args.seconds, lambda: state)
            print(f"Would end: {reason}", flush=True)

    if override.quit == "discard":
        recorder.discard()
    else:
        saved = recorder.save()
        if saved is not None:
            print(f"\nTo use it, copy it into il_dataset/ as the next free trial number "
                  f"and retrain:\n  python train_policy.py --trials 1-{88} --trim-preroll "
                  f"--pretrained ...", flush=True)


if __name__ == "__main__":
    main()
