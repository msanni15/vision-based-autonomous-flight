"""Score a pole detector on the held-out labels in pole_labels/validation.json.

Reports how many labelled poles were matched, how many detections were spurious,
and the same again on hue-shifted images -- the evaluation flight that changes
pole colour is the one a detector is most likely to fail.

    python tools/eval_detector.py pole_detector_1600.pt pole_detector_recolor_1600.pt
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from color_pole_replay import overlap          # noqa: E402
from image_pole_detector import load_detector  # noqa: E402

IOU = 0.35


def shift_hue(image, degrees):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + degrees // 2) % 180      # OpenCV hue is 0-179
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def score(detect, data, labels, hue=0):
    by_image = {}
    for ann in labels["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann["bbox"])
    matched = total = spurious = 0
    for item in labels["images"]:
        path = os.path.join(data, item["file_name"])
        image = cv2.imread(path)
        if image is None:
            continue
        if hue:
            image = shift_hue(image, hue)
        found, _ = detect(image)
        truth = by_image.get(item["id"], [])
        total += len(truth)
        used = set()
        for box in truth:
            best, best_iou = None, IOU
            for i, p in enumerate(found):
                if i in used:
                    continue
                value = overlap(p["bbox"], box)
                if value > best_iou:
                    best, best_iou = i, value
            if best is not None:
                used.add(best)
                matched += 1
        spurious += len(found) - len(used)
    return matched, total, spurious


def main(paths):
    data = os.environ.get("IL_DATASET", os.path.join(ROOT, "il_dataset"))
    labels = json.load(open(os.path.join(ROOT, "pole_labels", "validation.json")))
    print(f"{len(labels['images'])} held-out images, "
          f"{len(labels['annotations'])} labelled poles\n")
    print(f"{'detector':34} {'normal':>14} {'hue +60':>14} {'hue +120':>14}")
    for path in paths:
        detect = load_detector(path)
        cells = []
        for hue in (0, 60, 120):
            matched, total, spurious = score(detect, data, labels, hue)
            cells.append(f"{matched}/{total} (+{spurious})")
        print(f"  {os.path.basename(path):32}" + "".join(f"{c:>14}" for c in cells))
    print("\n  matched/labelled (+spurious detections)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["pole_detector_1600.pt"])
