"""Replay an image-region pole alert through whole recorded original flights."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import cv2

from color_pole_replay import detect
from corridor_replay import confirmed_alerts, corridor_check


def read_windows(path):
    by_trial = defaultdict(list)
    for window in json.loads(path.read_text()):
        trial = window["trial"]
        first, last = window["first_frame"], window["last_frame"]
        if type(trial) is not int or type(first) is not int or type(last) is not int:
            raise ValueError("Trial and frame numbers must be integers")
        if trial < 1 or first < 0 or last < first or window["review"] not in ("blocked", "clear"):
            raise ValueError(f"Invalid reviewed window for trial {trial}")
        by_trial[trial].append(window)
    if not by_trial:
        raise ValueError("Provide at least one reviewed window")
    for trial, windows in by_trial.items():
        windows.sort(key=lambda window: window["first_frame"])
        for previous, current in zip(windows, windows[1:]):
            if previous["last_frame"] >= current["first_frame"]:
                raise ValueError(f"Reviewed windows overlap in trial {trial}")
    return by_trial


def replay_flight(folder, windows, detector):
    log = json.loads((folder / "data_log.json").read_text())
    if not log:
        raise ValueError(f"No camera frames logged in {folder}")

    observations = []
    frame_ids = []
    timings = []
    for row in log:
        path = folder / row["image_path"]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        frame_ids.append(int(path.stem.rsplit("_", 1)[-1]))
        start = perf_counter()
        proposals, mask = detector(image)
        mask.fill(0)
        for proposal in proposals:
            x, y, w, h = proposal["bbox"]
            mask[y:y+h, x:x+w] = 1
        hit, _, _, _ = corridor_check(mask, [1])
        timings.append(1000 * (perf_counter() - start))
        observations.append((row["timestamp"], hit))

    confirmed = confirmed_alerts(observations)
    reviewed = []
    for window in windows:
        indices = [i for i, frame in enumerate(frame_ids)
                   if window["first_frame"] <= frame <= window["last_frame"]]
        if not indices:
            raise ValueError(f"No recorded frames in reviewed window {window}")
        alerts = [i for i in indices if confirmed[i]]
        lead_ms = (round(1000 * (observations[indices[-1]][0] - observations[alerts[0]][0]))
                   if alerts else None)
        reviewed.append({**window, "sample_count": len(indices), "alert_frames": len(alerts),
                         "first_alert_frame": frame_ids[alerts[0]] if alerts else None,
                         "lead_to_window_end_ms": lead_ms, "alert_at_end": confirmed[indices[-1]]})

    return {
        "trial": windows[0]["trial"],
        "sample_count": len(log),
        "alert_frames": sum(confirmed),
        "windows": reviewed,
    }, timings


def replay(args):
    windows = read_windows(args.windows)
    detector = detect
    if args.checkpoint is not None:
        import torch
        from image_pole_detector import load_detector

        torch.set_num_threads(2)
        detector = load_detector(args.checkpoint, args.score_threshold)

    flights, timings = [], []
    for trial, reviewed in sorted(windows.items()):
        flight, times = replay_flight(args.data / f"trial_{trial:02d}", reviewed, detector)
        flights.append(flight)
        timings.extend(times)

    window_counts = Counter()
    for flight in flights:
        for window in flight["windows"]:
            result = "alert" if window["alert_frames"] else "no_alert"
            window_counts[f"{window['review']}_{result}"] += 1
    p95 = quantiles(timings, n=20)[18] if len(timings) > 1 else timings[0]
    summary = {
        "detector": str(args.checkpoint) if args.checkpoint is not None else "blue_red",
        "score_threshold": args.score_threshold if args.checkpoint is not None else None,
        "frames_replayed": len(timings),
        "window_counts": dict(window_counts),
        "processing_p95_ms": round(p95, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**summary, "flights": flights}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--windows", type=Path, required=True, help="JSON of reviewed frame ranges")
    parser.add_argument("--checkpoint", type=Path, help="Use a CNN checkpoint instead of blue/red masks")
    parser.add_argument("--score-threshold", type=float, default=.25)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report")
    args = parser.parse_args()
    if not 0 < args.score_threshold < 1:
        parser.error("--score-threshold must be between zero and one")
    replay(args)
