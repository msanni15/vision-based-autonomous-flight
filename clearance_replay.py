"""Compare a fixed image region and two floor fits on reviewed original clips."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from corridor_replay import LOOKBACK_SECONDS, confirmed_alerts, corridor_check
from floor_calibration import FloorProjection, track_pole
from segmentation_replay import load_segformer, segment

WIDTHS = (0.10, 0.15, 0.20)
NEAR, FAR = 0.35, 1.75


def classify(boxes, complete, width):
    """Classify pole position ranges across both fits in forward/right metres."""
    uncertain = not complete
    for low, high in boxes:
        forward_min, right_min = low
        forward_max, right_max = high
        if (NEAR <= forward_min <= forward_max <= FAR
                and -width <= right_min <= right_max <= width):
            return "blocked"
        if (forward_max >= NEAR and forward_min <= FAR
                and right_max >= -width and right_min <= width):
            uncertain = True
    return "unknown" if uncertain else "clear"


def ground_boxes(fits, bases, tracks=()):
    boxes = []
    complete = True
    for u, v in bases:
        try:
            points = np.array([fit.ground_from_pixel(u, v) for fit in fits])
        except ValueError:
            complete = False
            continue
        boxes.append((points.min(axis=0).tolist(), points.max(axis=0).tolist()))
    for track in tracks:
        boxes.append((np.min([t["min_forward_right_m"] for t in track], axis=0).tolist(),
                      np.max([t["max_forward_right_m"] for t in track], axis=0).tolist()))
    return boxes, complete


def detected_bases(labels, pole_ids, floor_ids):
    """Return visible-bottom proxies and an indication of missing evidence."""
    h, w = labels.shape
    pole_mask = np.isin(labels, pole_ids).astype(np.uint8)
    _, components, stats, _ = cv2.connectedComponentsWithStats(pole_mask)
    floor = np.isin(labels[round(.67*h):round(.95*h), round(.30*w):round(.70*w)], floor_ids)
    complete = float(floor.mean()) >= 0.60
    bases = []
    for i, (_, y, _, height, area) in enumerate(stats[1:], start=1):
        if height < 0.12 * h or area < 0.002 * w * h:
            continue
        bottom = y + height - 1
        if bottom >= 0.97 * h:
            complete = False
            continue
        # A partial semantic mask may end on the pole body. Require nearby floor.
        _, columns = np.where(components[max(y, bottom-5):bottom+1] == i)
        u = int(np.median(columns))
        below = labels[bottom+1:min(h, bottom+8), max(0,u-5):u+6]
        if below.size == 0 or not np.isin(below, floor_ids).any():
            complete = False
            continue
        bases.append((u, bottom))
    return bases, complete


def first_alert_lead(timestamp, observations, flags):
    return next((round(1000 * (timestamp - time))
                 for (time, _), flag in zip(observations, flags) if flag), None)


def overlay(frame, fits, manual, detected):
    for fit, color in zip(fits, ((50, 220, 50), (240, 185, 30))):
        try:
            projected = np.array([fit.pixel_from_ground(x, y) for x, y in
                                  [(NEAR,-.15),(FAR,-.15),(FAR,.15),(NEAR,.15)]])
        except ValueError:
            continue
        cv2.polylines(frame, [np.rint(projected).astype(np.int32)], True, color, 2)
    for points, color in ((manual, (30, 200, 255)), (detected, (40, 40, 255))):
        for u, v in points:
            cv2.circle(frame, (int(u), int(v)), 6, color, -1)
    return frame


def run(args):
    cases = json.loads(args.cases.read_text())
    if not cases:
        raise ValueError("Provide at least one reviewed case")
    args.out.mkdir(parents=True, exist_ok=True)
    processor, model = load_segformer(args.model_dir)
    ids = model.config.label2id
    pole_ids = [ids["pole"], ids["column"]]
    floor_ids = [ids["floor"], ids["grass"]]
    size = {"height": 192, "width": 320}
    report = []
    cache = {}
    for case in cases:
        trial, frame = case["trial"], case["frame"]
        folder = args.data / f"trial_{trial:02d}"
        log = json.loads((folder / "data_log.json").read_text())
        by_id = {int(Path(row["image_path"]).stem[-6:]): row for row in log}
        calibration = args.calibrations / folder.name / "report.json"
        fits = []
        if calibration.is_file():
            fit_data = json.loads(calibration.read_text())
            fits = [FloorProjection(**fit_data[key]) for key in
                    ("estimate_from_early_frames", "estimate_from_all_frames")]
        tracks = [
            [track_pole(fit, by_id, args.cases.parent / name, frame) for fit in fits]
            for name in case.get("tracks", []) if fits
        ]
        manual = case.get("bases", [])
        manual_boxes, manual_valid = ground_boxes(fits, manual, tracks) if fits else ([], False)
        manual_results = {str(w): classify(manual_boxes, manual_valid and case["complete"], w)
                          for w in WIDTHS}
        ts = by_id[frame]["timestamp"]
        fixed_hits = []
        detected_hits = {str(width): [] for width in WIDTHS}
        for current, row in by_id.items():
            time = row["timestamp"]
            if current > frame or time < ts - LOOKBACK_SECONDS:
                continue
            image = cv2.imread(str(folder / row["image_path"]))
            if image is None:
                raise ValueError(f"Could not read {folder / row['image_path']}")
            key = trial, current
            if key not in cache:
                cache[key] = segment(image, processor, model, size)
            mask = cache[key]
            fixed_hits.append((time, corridor_check(mask, pole_ids)[0]))
            points, visible = detected_bases(mask, pole_ids, floor_ids)
            boxes, valid = ground_boxes(fits, points) if fits else ([], False)
            results = {str(w): classify(boxes, visible and valid, w) for w in WIDTHS}
            for width, result in results.items():
                detected_hits[width].append((time, result == "blocked"))
        fixed_flags = confirmed_alerts(fixed_hits)
        detector_flags = {width: confirmed_alerts(hits) for width, hits in detected_hits.items()}
        for width, flags in detector_flags.items():
            if results[width] == "blocked" and not flags[-1]:
                results[width] = "unknown"
        overlay_path = args.out / f"{folder.name}_{frame:06d}.jpg"
        if not cv2.imwrite(str(overlay_path), overlay(image, fits, manual, points)):
            raise OSError(f"Could not write {overlay_path}")
        report.append({
            "trial": trial, "frame": frame, "review": case["review"], "notes": case.get("notes", ""),
            "calibrated": bool(fits),
            "fixed": "blocked" if fixed_flags[-1] else "clear",
            "manual": manual_results, "detected": results,
            "manual_ground_ranges": manual_boxes, "detected_ground_ranges": boxes,
            "fixed_lead_ms": first_alert_lead(ts, fixed_hits, fixed_flags),
            "detected_lead_ms": first_alert_lead(ts, detected_hits["0.15"], detector_flags["0.15"]),
            "overlay": str(overlay_path),
        })
    summary = {}
    for subset, rows in (("all", report), ("calibrated", [row for row in report if row["calibrated"]])):
        summary[subset] = {}
        for method in ("fixed", "manual", "detected"):
            counts = Counter()
            for row in rows:
                prediction = row[method] if method == "fixed" else row[method]["0.15"]
                counts[f"{row['review']}_as_{prediction}"] += 1
            summary[subset][method] = dict(counts)
    result = {"summary": summary, "rows": report}
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--calibrations", type=Path, default=Path("il_dataset/floor_calibration"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
