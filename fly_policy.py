"""Preview a Crazyflie policy and its white-marker landing signal, or fly it."""

import argparse
from collections import Counter, deque
from math import isfinite
from pathlib import Path
from threading import Event, Thread
import time

import cv2
import numpy as np
import torch

from dataloader import preprocess_frame
from landing_marker import GOAL_CROP_TOP, LandingMarker, find_goal_box
from train_policy import restore_policy


RAW_SHAPE = (480, 640, 3)
STOP = (0.0, 0.0, 0.0, 0.0)
PERIOD = 0.05
FRAME_EXPIRY = 0.25
SIGNAL_TIMEOUT = 0.8


class CameraFeed:
    """Keep blocking receiver reads off the control loop."""

    def __init__(self, index):
        self.latest = None
        self.error = None
        self._closed = Event()
        self._thread = Thread(target=self._capture, args=(index,), daemon=True)

    def _capture(self, index):
        capture = cv2.VideoCapture(index)
        try:
            if not capture.isOpened():
                self.error = f"Could not open camera {index}"
                return
            last_frame = None
            while not self._closed.is_set():
                ok, frame = capture.read()
                if not ok:
                    self._closed.wait(PERIOD)
                    continue
                if frame.shape != RAW_SHAPE:
                    self.error = f"Camera {index} gave {frame.shape}; expected {RAW_SHAPE}"
                    return
                if last_frame is None or not np.array_equal(frame, last_frame):
                    self.latest = (time.monotonic(), frame)
                    last_frame = frame
        finally:
            capture.release()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._closed.set()
        self._thread.join(timeout=1.0)

    def wait_ready(self):
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if self.error:
                raise RuntimeError(self.error)
            latest = self.latest
            if latest is not None and time.monotonic() - latest[0] <= FRAME_EXPIRY:
                return
            time.sleep(PERIOD)
        raise RuntimeError("No fresh receiver frames")


class Policy:
    def __init__(self, path, allow_hover=False, forward_penalty=0.0, smooth=1,
                 max_sideways=0):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.stats = saved["stats"]
        self.offsets = saved.get("frame_offsets", (0,))
        self.model = restore_policy(saved)
        self.actions = [tuple(action) for action in self.stats["action_set"]]
        # Evaluation scores how far along X we get before a collision, so hovering
        # earns nothing: never let the policy choose it. The class stays in the
        # model (it is in the training labels); it is only removed at decision time.
        self.blocked = () if allow_hover else tuple(
            i for i, action in enumerate(self.actions) if not any(action))
        if self.blocked:
            print(f"Hover is blocked: {[self.actions[i] for i in self.blocked]}", flush=True)

        # Going straight is the majority class, so the model under-steers. Taking
        # the forward logits down trades a higher false-steer rate for catching
        # more real turns; a missed turn ends the run, an extra one usually does
        # not. tools/recall_tools.py sweeps this offline to pick a value.
        self.forward_penalty = float(forward_penalty)
        self.forward = tuple(i for i, a in enumerate(self.actions) if a[0] != 0 and a[1] == 0)
        if self.forward_penalty and self.forward:
            print(f"Forward penalty {self.forward_penalty} on "
                  f"{[self.actions[i] for i in self.forward]}", flush=True)
        elif self.forward_penalty:
            print("Forward penalty set but this checkpoint has no straight-ahead command",
                  flush=True)

        # One frame per 50 ms means a borderline view can flip the choice every
        # frame. A majority vote over the last N decisions stops the drone
        # flickering left-right without adding much lag.
        self.smooth = max(1, int(smooth))
        self.recent = deque(maxlen=self.smooth)
        if self.smooth > 1:
            print(f"Smoothing over the last {self.smooth} decisions "
                  f"({self.smooth * PERIOD:.2f} s)", flush=True)
        # Sliding sideways without advancing is a real manoeuvre -- the pilot
        # does it to stop short of a pole -- so the class is worth keeping. What
        # is not worth keeping is sliding forever: trial_33 of our own recordings
        # ran 15.7 s and covered 0.00 m, which in evaluation scores nothing. This
        # allows the stop, then forces a forward component once it has gone on
        # too long, by swapping in the diagonal with the same lateral direction.
        self.max_sideways = max(0, int(max_sideways))
        self.diagonal = {}
        for i, a in enumerate(self.actions):
            if a[0] == 0 and a[1] != 0:
                match = next((j for j, b in enumerate(self.actions)
                              if b[0] > 0 and b[1] == a[1]), None)
                if match is not None:
                    self.diagonal[i] = match
        if self.max_sideways and self.diagonal:
            print(f"Sideways is capped at {self.max_sideways} frames "
                  f"({self.max_sideways * PERIOD:.2f} s), then forced to a diagonal",
                  flush=True)
        elif self.max_sideways:
            print("Sideways cap set but this checkpoint has no pure-sideways command "
                  "to cap (already merged?)", flush=True)
        self._sideways_run = 0

        self.last_raw = None        # argmax with no penalty and no smoothing
        self.last_adjusted = None   # after the penalty, before smoothing
        self.last_forced = False    # True when the sideways cap changed the command

    def reset(self):
        """Drop the smoothing history; call this whenever the video cuts out."""
        self.recent.clear()
        self._sideways_run = 0

    def _vote(self):
        """Most frequent of the recent choices, breaking ties toward the newest."""
        counts = Counter(self.recent)
        best = max(counts.values())
        for index in reversed(self.recent):
            if counts[index] == best:
                return index
        return self.recent[-1]

    @torch.inference_mode()
    def command(self, history):
        frames = [history[max(0, len(history) - offset - 1)] for offset in self.offsets]
        inputs = [preprocess_frame(frame, self.stats["crop_top"], tuple(self.stats["image_size"]))
                  for frame in frames]
        logits = self.model(torch.cat(inputs, dim=1))
        for index in self.blocked:
            logits[:, index] = float("-inf")
        self.last_raw = self.actions[logits.argmax(dim=1).item()]

        if self.forward_penalty:
            for index in self.forward:
                logits[:, index] -= self.forward_penalty
        adjusted = logits.argmax(dim=1).item()
        self.last_adjusted = self.actions[adjusted]

        self.recent.append(adjusted)
        choice = self._vote()

        self.last_forced = False
        if choice in self.diagonal:
            self._sideways_run += 1
            if self.max_sideways and self._sideways_run > self.max_sideways:
                choice = self.diagonal[choice]
                self.last_forced = True
        else:
            self._sideways_run = 0
        return self.actions[choice]


def navigate(camera, policy, seconds, send_motion, progress=None, min_forward=0.0, max_forward=None):
    """Return the landing reason and zero the command before returning."""
    marker = LandingMarker()
    history = deque(maxlen=max(policy.offsets) + 1)
    start = time.monotonic()
    frame_seen = None
    reason = "flight time limit"
    while (now := time.monotonic()) - start < seconds:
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
            action = policy.command(history)
            send_motion(action if time.monotonic() - frame_seen <= FRAME_EXPIRY else STOP)
        time.sleep(max(0.0, PERIOD - (time.monotonic() - now)))
    send_motion(STOP)
    return reason


def fly(camera, policy, args):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander

    from keyboard_control_IL import TAKEOFF_HEIGHT, VELOCITY, set_PID_controller

    if any(len(action) != 4 or not all(isfinite(v) for v in action)
           or abs(action[0]) > VELOCITY or abs(action[1]) > VELOCITY or any(action[2:])
           for action in policy.actions):
        raise ValueError("Checkpoint commands must be horizontal and within the course speeds")

    cflib.crtp.init_drivers(enable_debug_driver=False)
    uri = f"radio://0/{args.group}/2M"
    with SyncCrazyflie(uri, cf=Crazyflie()) as connection:
        set_PID_controller(connection)
        cf = connection.cf
        current_x = None

        def record_x(_timestamp, data, _config):
            nonlocal current_x
            current_x = (time.monotonic(), data["stateEstimate.x"])

        log = LogConfig(name="Goal progress", period_in_ms=50)
        log.add_variable("stateEstimate.x", "float")
        cf.log.add_config(log)
        log.data_received_cb.add_callback(record_x)
        log.start()
        commander = MotionCommander(connection)
        try:
            camera.wait_ready()
            cf.platform.send_arming_request(True)
            try:
                time.sleep(1.0)
                commander.take_off(TAKEOFF_HEIGHT, velocity=VELOCITY)
                time.sleep(3.0)
                origin = current_x
                if origin is None or not isfinite(origin[1]) or time.monotonic() - origin[0] > 0.5:
                    raise RuntimeError("No fresh forward position after takeoff")

                def progress(now):
                    latest = current_x
                    if latest is None or now - latest[0] > 0.5 or not isfinite(latest[1]):
                        return None
                    return latest[1] - origin[1]

                reason = navigate(
                    camera, policy, args.seconds, lambda action: commander.start_linear_motion(*action),
                    progress, args.min_forward, args.max_forward,
                )
                print(f"Landing: {reason}", flush=True)
            finally:
                commander.land()
                cf.platform.send_arming_request(False)
        finally:
            log.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("staff_policy.pt"))
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--allow-hover", action="store_true",
                        help="Let the policy command hover (scores zero progress; off by default)")
    parser.add_argument("--forward-penalty", type=float, default=0.0,
                        help="Subtract this from the straight-ahead logits so the policy steers "
                             "more readily; sweep it offline with tools/recall_tools.py (default 0)")
    parser.add_argument("--smooth", type=int, default=1,
                        help="Majority vote over the last N decisions, to stop left/right "
                             "flickering (default 1, meaning no smoothing)")
    parser.add_argument("--max-sideways", type=int, default=0,
                        help="Allow at most N consecutive frames of sliding sideways without "
                             "advancing, then force the matching forward diagonal. Lets the "
                             "policy stop short of a pole without stalling at zero progress "
                             "(default 0, meaning no cap)")
    parser.add_argument("--fly", action="store_true", help="Arm and fly the Crazyflie")
    parser.add_argument("--group", type=int, help="Crazyflie radio channel")
    parser.add_argument("--min-forward", type=float, help="Measured travel before accepting the goal")
    parser.add_argument("--max-forward", type=float, help="Measured travel limit that triggers landing")
    args = parser.parse_args()
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if not isfinite(args.forward_penalty) or args.forward_penalty < 0:
        parser.error("--forward-penalty must be finite and not negative")
    if args.smooth < 1:
        parser.error("--smooth must be at least 1")
    if args.max_sideways < 0:
        parser.error("--max-sideways must not be negative")
    if args.fly and (
        args.group is None or not 0 <= args.group <= 125
        or any(value is None or not isfinite(value) for value in (args.min_forward, args.max_forward))
        or not 0 <= args.min_forward < args.max_forward
    ):
        parser.error("--fly requires a radio group and measured limits 0 <= min-forward < max-forward")

    torch.set_num_threads(2)
    policy = Policy(args.checkpoint, allow_hover=args.allow_hover,
                    forward_penalty=args.forward_penalty, smooth=args.smooth,
                    max_sideways=args.max_sideways)
    with CameraFeed(args.camera) as camera:
        camera.wait_ready()
        if args.fly:
            fly(camera, policy, args)
        else:
            print("Camera preview. No radio connection.", flush=True)
            last_line = None

            def preview(action):
                nonlocal last_line
                # raw = plain argmax; adjusted = after the forward penalty;
                # action = what the smoothing vote actually settled on.
                line = f"raw {policy.last_raw}"
                if policy.forward_penalty:
                    line += f"  ->  penalised {policy.last_adjusted}"
                if policy.smooth > 1:
                    line += f"  ->  smoothed {action}"
                if policy.last_forced:
                    line += "  ->  SIDEWAYS CAP: forced forward"
                if not policy.forward_penalty and policy.smooth == 1 and not policy.last_forced:
                    line = f"command {action}"
                else:
                    line += f"   SENDING {action}"
                if line != last_line:
                    print(line, flush=True)
                    last_line = line

            reason = navigate(camera, policy, args.seconds, preview)
            print(f"Would land: {reason}", flush=True)


if __name__ == "__main__":
    main()
