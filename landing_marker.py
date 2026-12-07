"""Find the white floor-tape goal and confirm it over several camera frames."""

import argparse
from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np


GOAL_CROP_TOP = 110
_TAPE_GAP_KERNEL = np.ones((5, 5), dtype=np.uint8)


def find_goal_box(frame):
    """Return the goal's normalized (x, y, width, height) in a cropped BGR frame."""
    shape = _find_goal_shape(frame)
    return shape[0] if shape is not None else None


def find_goal_outline(frame):
    """Return four tape corners in the cropped image's pixel coordinates."""
    shape = _find_goal_shape(frame)
    if shape is None:
        return None
    _, polygon, mask_shape = shape
    h, w = frame.shape[:2]
    mask_h, mask_w = mask_shape
    return polygon.reshape(4, 2).astype(float) * (w / mask_w, h / mask_h)


def _find_goal_shape(frame):
    height, width = frame.shape[:2]
    small = cv2.resize(frame, (320, round(320 * height / width)),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    tape = cv2.inRange(hsv, (0, 0, 145), (179, 110, 255))
    tape[:int(h * 0.52)] = 0
    tape = cv2.morphologyEx(tape, cv2.MORPH_CLOSE, _TAPE_GAP_KERNEL)
    contours, hierarchy = cv2.findContours(tape, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None

    turf = cv2.inRange(hsv, (20, 35, 20), (100, 255, 255))
    best_shape = None
    best_area = 0.0
    for contour, node in zip(contours, hierarchy[0]):
        # A hole in the white mask represents the inside of a closed tape outline.
        if node[3] < 0:
            continue
        area = cv2.contourArea(contour)
        if not max(best_area, 0.018 * w * h) < area < 0.20 * w * h:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (0.23 < (x + bw / 2) / w < 0.77 and (y + bh / 2) / h > 0.62):
            continue
        if not (0.18 < bh / bw < 1.5 and bw > 0.08 * w and bh > 0.08 * h and y + bh < h - 2):
            continue
        hull = cv2.convexHull(contour)
        if area < 0.83 * cv2.contourArea(hull):
            continue
        outline = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
        if len(outline) != 4:
            continue
        enclosed = np.zeros_like(tape)
        cv2.drawContours(enclosed, [contour], 0, 255, -1)
        if cv2.countNonZero(cv2.bitwise_and(enclosed, turf)) < 0.45 * cv2.countNonZero(enclosed):
            continue
        best_shape = ((x / w, y / h, bw / w, bh / h), outline, (h, w))
        best_area = area
    return best_shape


def _overlap(box, other):
    x, y, w, h = box
    xx, yy, ww, hh = other
    shared_width = max(0.0, min(x + w, xx + ww) - max(x, xx))
    shared_height = max(0.0, min(y + h, yy + hh) - max(y, yy))
    shared_area = shared_width * shared_height
    return shared_area / (w * h + ww * hh - shared_area)


class LandingMarker:
    """Confirm the same tape outline in three recent, fresh observations."""

    def __init__(self):
        self._recent = deque(maxlen=6)
        self._last_timestamp = None

    def update(self, box, timestamp):
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return False
        self._last_timestamp = timestamp
        if box is None:
            return False
        self._recent.append((timestamp, box))
        return sum(ts >= timestamp - 0.45 and _overlap(box, past) >= 0.35
                   for ts, past in self._recent) >= 3


def replay_trial(folder):
    with (folder / "metadata.json").open() as file:
        crop = json.load(file)["crop_top"]
    if crop > GOAL_CROP_TOP:
        raise ValueError(f"{folder} image crop is larger than {GOAL_CROP_TOP}")
    with (folder / "data_log.json").open() as file:
        entries = json.load(file)

    detector = LandingMarker()
    for entry in entries:
        image = cv2.imread(str(folder / entry["image_path"]))
        if image is None:
            raise ValueError(f"Could not read {folder / entry['image_path']}")
        box = find_goal_box(image[GOAL_CROP_TOP - crop:])
        if detector.update(box, entry["timestamp"]):
            return {
                "trial": folder.name, "image": entry["image_path"],
                "seconds": round(entry["timestamp"], 2),
                "seconds_before_recording_ended": round(entries[-1]["timestamp"] - entry["timestamp"], 2),
            }
    return {"trial": folder.name, "image": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    for trial in parser.parse_args().trials:
        print(json.dumps(replay_trial(trial)), flush=True)
