"""Test color-based pole proposals and short ground tracks on recorded clips."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import cv2
import numpy as np

from clearance_replay import classify, ground_boxes
from corridor_replay import confirmed_alerts, corridor_check
from floor_calibration import FloorProjection, rotate_at_yaw

# OpenCV hue uses 0–179. Pink/magenta is included with red.
PALETTE = {"blue": ((90, 145),), "red": ((0, 12), (148, 179)), "green": ((36, 89),)}


def hue_mask(hsv, color):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in PALETTE[color]:
        mask |= cv2.inRange(hsv, (low, 72, 55), (high, 255, 255))
    return mask


def detect(image, colors=("blue", "red")):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    proposals = []
    mask = np.zeros((h, w), np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 19))
    for color in colors:
        colored = hue_mask(hsv, color)
        joined = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
        for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
            if bh < 0.16 * h or bw < 7 or bh < 1.6 * bw or area < 0.0015 * h * w:
                continue
            component = labels == i
            mask[component] = 1
            bottom = min(h - 1, y + bh - 1)
            base = None
            if bottom < 0.97 * h and x > 1 and x + bw < w - 1:
                _, columns = np.where(component[max(y, bottom - 5):bottom + 1])
                base = (int(np.median(columns)), int(bottom))
            proposals.append({"bbox": [int(x), int(y), int(bw), int(bh)], "base": base})
    return proposals, mask


def position(state):
    return np.array([state["x"], state["y"]])


class PoleTracks:
    """Keep recent static-position estimates from two or more observations."""

    def __init__(self):
        self.active = []

    def update(self, timestamp, state, ground_ranges):
        self.active = [track for track in self.active if 0 < timestamp - track[-1][0] <= 1.5]
        for low, high in ground_ranges:
            middle = (np.array(low) + high) / 2
            world = position(state) + rotate_at_yaw(middle, state["yaw"])
            candidates = [(float(np.linalg.norm(world - track[-1][1])), track)
                          for track in self.active if timestamp > track[-1][0]]
            distance, track = min(candidates, key=lambda item: item[0], default=(float("inf"), None))
            if distance <= 0.15:
                track.append((timestamp, world))
            else:
                self.active.append([(timestamp, world)])
        boxes = []
        for track in self.active:
            recent = [point for t, point in track if timestamp - t <= 1.5]
            if len(recent) < 2:
                continue
            local = np.array([rotate_at_yaw(point - position(state), state["yaw"]) for point in recent])
            # Transfer lag and projection error make a track less certain than a fresh base.
            boxes.append(((local.min(axis=0) - .04).tolist(), (local.max(axis=0) + .04).tolist()))
        return boxes


def overlap(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    intersection = max(0, min(x+w, xx+ww)-max(x, xx)) * max(0, min(y+h, yy+hh)-max(y, yy))
    return intersection / (w*h + ww*hh - intersection)


def recolor(image, boxes, hue=60):
    """Change the hue of saturated blue/red pixels inside reviewed boxes."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (hue_mask(hsv, "red") | hue_mask(hsv, "blue")) > 0
    inside = np.zeros(mask.shape, dtype=bool)
    for x, y, w, h in boxes:
        inside[y:y+h, x:x+w] = True
    hsv[:, :, 0][mask & inside] = hue
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def score_boxes(data, labels, detector=None):
    control = json.loads(labels.read_text())
    result = {}
    settings = (("staff_blue_red", ("blue", "red")), ("green_shift_blue_red_only", ("blue", "red")),
                ("green_shift_green_enabled", ("blue", "red", "green")))
    if detector is not None:
        settings = (("original", ()), ("green_shift", ()))
    for name, colors in settings:
        matched = total = extra = 0
        for item in control["images"]:
            source = cv2.imread(str(data / item["file_name"]))
            truth = [a["bbox"] for a in control["annotations"] if a["image_id"] == item["id"]]
            if name.startswith("green_shift"):
                source = recolor(source, truth)
            proposals, _ = detect(source, colors) if detector is None else detector(source)
            remaining = truth.copy()
            total += len(truth)
            for p in proposals:
                best = max(remaining, key=lambda box: overlap(p["bbox"], box), default=None)
                if best is not None and overlap(p["bbox"], best) >= .30:
                    remaining.remove(best)
                    matched += 1
                else:
                    extra += 1
        result[name] = {"matched_boxes": matched, "reviewed_boxes": total, "unmatched_proposals": extra}
    return result


def replay(args, detector=None):
    cases = json.loads(args.cases.read_text())
    if not cases:
        raise ValueError("Provide at least one reviewed clip")
    timings = []
    rows = []
    for case in cases:
        trial, frame_id = case["trial"], case["frame"]
        folder = args.data / f"trial_{trial:02d}"
        log = json.loads((folder / "data_log.json").read_text())
        anchor = next(row for row in log if Path(row["image_path"]).stem.endswith(f"{frame_id:06d}"))
        path = args.calibrations / folder.name / "report.json"
        fits = []
        if path.is_file():
            calibration = json.loads(path.read_text())
            fits = [FloorProjection(**calibration[key]) for key in
                    ("estimate_from_early_frames", "estimate_from_all_frames")]
        tracks = PoleTracks()
        hits = {"image_alert": [], "ground_alert": [], "tracked_alert": []}
        for row in log:
            ts = row["timestamp"]
            if not anchor["timestamp"] - 2 <= ts <= anchor["timestamp"]:
                continue
            frame = cv2.imread(str(folder / row["image_path"]))
            start = perf_counter()
            proposals, mask = detect(frame) if detector is None else detector(frame)
            if args.box_alert:
                mask.fill(0)
                for p in proposals:
                    x, y, w, h = p["bbox"]
                    mask[y:y+h, x:x+w] = 1
            hits["image_alert"].append((ts, corridor_check(mask, [1])[0]))
            bases = [p["base"] for p in proposals if p["base"] is not None]
            boxes, _ = ground_boxes(fits, bases) if fits else ([], False)
            historical = tracks.update(ts, row["state"], boxes) if fits else []
            # A missed or clipped proposal is insufficient evidence of clearance.
            status = classify(boxes, False, .15)
            tracked = classify(boxes + historical, False, .15)
            hits["ground_alert"].append((ts, status == "blocked"))
            hits["tracked_alert"].append((ts, tracked == "blocked"))
            timings.append((perf_counter() - start) * 1000)
        results = {name: confirmed_alerts(obs)[-1] for name, obs in hits.items()}
        for p in proposals:
            x, y, w, h = p["bbox"]
            cv2.rectangle(frame, (x,y), (x+w-1,y+h-1), (0,200,255), 2)
            if p["base"] is not None:
                cv2.circle(frame, p["base"], 5, (50,255,40), -1)
        output = args.out / f"{folder.name}_{frame_id:06d}.jpg"
        if not cv2.imwrite(str(output), frame):
            raise OSError(f"Could not write {output}")
        rows.append({
            "trial": trial, "frame": frame_id, "review": case["review"], "calibrated": bool(fits),
            "proposals": len(proposals), "bases": len(bases), **results, "overlay": str(output),
        })

    summary = {}
    for name in ("image_alert", "ground_alert", "tracked_alert"):
        eligible = [row for row in rows if name == "image_alert" or row["calibrated"]]
        summary[name] = dict(Counter(f"{row['review']}_{'alert' if row[name] else 'no_alert'}"
                                     for row in eligible))
    p95 = quantiles(timings, n=20)[18] if len(timings) > 1 else timings[0]
    report = {"boxes": score_boxes(args.data, args.labels, detector), "replay": summary,
              "score_threshold": args.score_threshold if detector is not None else None,
              "processing_p95_ms": round(p95, 2), "rows": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--calibrations", type=Path, default=Path("il_dataset/floor_calibration"))
    parser.add_argument("--labels", type=Path, default=Path("pole_labels/validation.json"))
    parser.add_argument("--out", type=Path, required=True)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--image-checkpoint", type=Path)
    checkpoint.add_argument("--ssd-checkpoint", type=Path)
    parser.add_argument("--score-threshold", type=float, default=.25,
                        help="Minimum learned-detector confidence")
    parser.add_argument("--box-alert", action="store_true",
                        help="Use proposal rectangles for the same image-alert test on both methods")
    args = parser.parse_args()
    if not 0 < args.score_threshold < 1:
        parser.error("--score-threshold must be between zero and one")
    args.out.mkdir(parents=True, exist_ok=True)
    model = None
    if args.image_checkpoint or args.ssd_checkpoint:
        import torch

        torch.set_num_threads(2)
        if args.ssd_checkpoint:
            from pretrained_pole_detector import load_detector
        else:
            from image_pole_detector import load_detector
        model = load_detector(args.ssd_checkpoint or args.image_checkpoint, args.score_threshold)
    replay(args, model)
