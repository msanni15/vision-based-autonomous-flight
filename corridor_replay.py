"""Test a forward-path alert on reviewed original footage without a radio connection."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_avoidance import read_action_review
from segmentation_replay import load_segformer, segment


LOOKBACK_SECONDS = 1.0
MAX_CONFIRMATION_GAP = 0.15
MIN_COMPONENT_FRACTION = 0.02


def corridor_check(labels, pole_ids):
    """Check a fixed lower-center image region for connected pole pixels."""
    h, w = labels.shape
    x1, x2 = round(0.38 * w), round(0.62 * w)
    y1, y2 = round(0.70 * h), round(0.95 * h)
    pole_mask = np.isin(labels, pole_ids)
    roi = pole_mask[y1:y2, x1:x2].astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(roi)
    component_area = max(stats[1:, cv2.CC_STAT_AREA], default=0)
    fraction = float(component_area / roi.size)
    return fraction >= MIN_COMPONENT_FRACTION, fraction, pole_mask, (x1, y1, x2, y2)


def confirmed_alerts(observations):
    """Require two successive hits close enough in recorded time."""
    previous_hit = None
    confirmed = []
    for ts, hit in observations:
        confirmed.append(hit and previous_hit is not None and 0 < ts - previous_hit <= MAX_CONFIRMATION_GAP)
        previous_hit = ts if hit else None
    return confirmed


def replay(args):
    reviews = read_action_review(args.worksheet)
    processor, model = load_segformer(args.model_dir)
    pole_ids = [model.config.label2id[label] for label in ("pole", "column")]
    size = dict(zip(("height", "width"), args.size))
    args.out.mkdir(parents=True, exist_ok=True)
    logs = {}
    rows = []
    for (trial, image), (acceptable, blocked) in reviews.items():
        folder = args.data / f"trial_{trial:02d}"
        if trial not in logs:
            logs[trial] = json.loads((folder / "data_log.json").read_text())
        log = logs[trial]
        match = next((i for i, entry in enumerate(log) if entry["image_path"] == image), None)
        if match is None:
            raise ValueError(f"Missing worksheet frame in {folder}: {image}")
        ts = log[match]["timestamp"]
        observations = []
        for entry in log[:match + 1]:
            if entry["timestamp"] < ts - LOOKBACK_SECONDS:
                continue
            frame = cv2.imread(str(folder / entry["image_path"]))
            if frame is None:
                raise ValueError(f"Missing frame: {folder / entry['image_path']}")
            labels = segment(frame, processor, model, size)
            hit, fraction, pole_mask, bounds = corridor_check(labels, pole_ids)
            observations.append((entry["timestamp"], hit))
        alerts = confirmed_alerts(observations)
        first_alert = next((sample_ts for (sample_ts, _), alert in zip(observations, alerts) if alert), None)
        label = "blocked" if "forward" in blocked else "acceptable" if "forward" in acceptable else "unknown"
        x1, y1, x2, y2 = bounds
        frame[pole_mask] = (0.55 * frame[pole_mask] + 0.45 * np.array([30, 45, 255])).astype(np.uint8)
        color = (0, 0, 255) if alerts[-1] else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        path = args.out / f"trial_{trial:02d}_{Path(image).name}"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"Could not write {path}")
        rows.append({
            "trial": trial, "image": image, "forward_label": label, "frames": len(observations),
            "alert_at_review": alerts[-1],
            "first_alert_lead_ms": round((ts - first_alert) * 1000) if first_alert is not None else None,
            "component_percent_at_review": round(100 * fraction, 2), "overlay": str(path),
        })
    summary = Counter((row["forward_label"], row["alert_at_review"]) for row in rows)
    report = {
        "input_size": list(args.size),
        "blocked_anchors": summary["blocked", True] + summary["blocked", False],
        "blocked_detected": summary["blocked", True],
        "acceptable_anchors": summary["acceptable", True] + summary["acceptable", False],
        "false_alerts": summary["acceptable", True],
        "rows": rows,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--worksheet", type=Path, default=Path("staff_action_replay_worksheet.csv"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=(192, 320), metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    if min(args.size) < 32:
        parser.error("each input dimension must be at least 32")
    replay(args)
