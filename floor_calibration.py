"""Estimate a local floor projection from a straight recorded Crazyflie approach."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from landing_marker import find_goal_outline


@dataclass(frozen=True)
class FloorProjection:
    horizon_y: float
    forward_vanishing_x: float
    depth_scale: float
    height_m: float
    focal_px: float
    tilt: float

    def ground_from_pixel(self, u, v):
        gap = v - self.horizon_y
        if gap <= 0:
            raise ValueError("The ground point must be below the estimated horizon")
        forward = self.depth_scale / gap - self.height_m * self.tilt
        right = (u - self.forward_vanishing_x) * self.height_m * np.hypot(1, self.tilt) / gap
        return np.array([forward, right], dtype=float)

    def pixel_from_ground(self, forward, right):
        camera_depth = forward + self.height_m * self.tilt
        if camera_depth <= 0:
            raise ValueError("The ground point is behind the camera plane")
        gap = self.depth_scale / camera_depth
        u = self.forward_vanishing_x + right * gap / (self.height_m * np.hypot(1, self.tilt))
        return np.array([u, self.horizon_y + gap])


def read_observations(trial, entries, start, end):
    observations = []
    shape = None
    for row in entries:
        frame_id = int(Path(row["image_path"]).stem.split("_")[-1])
        state = row["state"]
        if not start <= frame_id <= end or row["action"][:2] != [0.2, 0.0]:
            continue
        if max(abs(state["roll"]), abs(state["pitch"])) > 2:
            continue
        frame = cv2.imread(str(trial / row["image_path"]))
        if frame is None:
            raise ValueError(f"Missing frame: {row['image_path']}")
        if shape is not None and frame.shape[:2] != shape:
            raise ValueError("Calibration frames must have the same resolution")
        shape = frame.shape[:2]
        corners = find_goal_outline(frame)
        if corners is None:
            continue
        # On a near-head-on approach, the two highest corners form the far edge.
        edges = corners[np.argsort(corners[:, 1])].reshape(2, 2, 2)
        edges = np.stack([edge[np.argsort(edge[:, 0])] for edge in edges])
        if np.min(np.diff(edges[:, :, 0])) < 20 or np.max(np.abs(np.diff(edges[:, :, 1]))) > 28:
            continue
        observations.append((frame_id, row, edges))
    return observations, shape


def fit_floor(observations, principal_y):
    corners = np.stack([edges for _, _, edges in observations])
    edge_rows = corners[:, :, :, 1].mean(axis=2)
    widths = corners[:, :, 1, 0] - corners[:, :, 0, 0]
    slope, intercept = np.polyfit(edge_rows.ravel(), widths.ravel(), 1)
    if slope <= 0:
        raise ValueError("The tape should widen on lower image rows")
    horizon = -intercept / slope
    if np.min(edge_rows) <= horizon:
        raise ValueError("The estimated horizon is outside the usable floor fit")

    # A ground point below the horizon has depth proportional to 1/(v - horizon).
    # The advancing camera gives the metric slope. Each tape edge is stationary.
    reciprocal_row = (1 / (edge_rows - horizon)).ravel()
    positions = np.array([row["state"]["x"] for _, row, _ in observations])
    design = np.column_stack((reciprocal_row, np.tile(np.eye(2), (len(observations), 1))))
    change, far_edge, near_edge = np.linalg.lstsq(design, np.repeat(positions, 2), rcond=None)[0]
    scale = -change
    height = float(np.median([row["state"]["z"] for _, row, _ in observations]))
    if scale <= 0 or height <= 0:
        raise ValueError("The fit requires positive forward motion and height")
    f_plus = scale / height
    discriminant = f_plus ** 2 - 4 * (principal_y - horizon) ** 2
    if discriminant <= 0:
        raise ValueError("The selected frames did not produce a consistent focal-length estimate")
    focal = (f_plus + np.sqrt(discriminant)) / 2
    tilt = (principal_y - horizon) / focal

    # Each corner traces a line toward the forward vanishing point during translation.
    corner_gap = (corners[:, :, :, 1] - horizon).ravel()
    columns = corners[:, :, :, 0].ravel()
    rays = np.tile(np.eye(4), (len(observations), 1)) * corner_gap[:, None]
    forward_x = np.linalg.lstsq(np.column_stack((np.ones(len(columns)), rays)), columns,
                               rcond=None)[0][0]
    return FloorProjection(horizon, forward_x, scale, height, focal, tilt), np.array([far_edge, near_edge])


def translation_errors(observations, projection, edge_positions):
    errors = []
    for _, row, corners in observations:
        rows = corners[:, :, 1].mean(axis=1)
        if np.any(rows <= projection.horizon_y):
            raise ValueError("A held-out tape edge is above the estimated horizon")
        positions = edge_positions - projection.depth_scale / (rows - projection.horizon_y)
        errors.extend(abs(positions - row["state"]["x"]))
    return np.array(errors)


def rotate_at_yaw(point, yaw_deg):
    """Convert between forward/right and world x/y using the logged heading."""
    radians = np.deg2rad(yaw_deg)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    return np.array([[cosine, sine], [sine, -cosine]]) @ point


def track_pole(projection, entries_by_id, track_path, target):
    samples = json.loads(track_path.read_text())
    if len(samples) < 2:
        raise ValueError("Provide at least two views of the same stationary pole base")
    target_state = entries_by_id[target]["state"]
    positions = []
    for sample in samples:
        frame_id = sample["frame"]
        if frame_id >= target:
            raise ValueError("Pole tracking observations must precede the target frame")
        state = entries_by_id[frame_id]["state"]
        world = np.array([state["x"], state["y"]]) + rotate_at_yaw(
            projection.ground_from_pixel(*sample["ground_pixel"]), state["yaw"],
        )
        positions.append(rotate_at_yaw(
            world - np.array([target_state["x"], target_state["y"]]), target_state["yaw"],
        ))
    bounds = np.array(positions)
    return {
        "target_frame": target,
        "from_frames": [sample["frame"] for sample in samples],
        "median_forward_right_m": np.median(bounds, axis=0).round(3).tolist(),
        "min_forward_right_m": bounds.min(axis=0).round(3).tolist(),
        "max_forward_right_m": bounds.max(axis=0).round(3).tolist(),
    }


def draw_reference(trial, reference, projection, half_width, out):
    _, entry, edges = reference
    frame = cv2.imread(str(trial / entry["image_path"]))
    cv2.polylines(frame, [edges.reshape(4, 2)[[0, 1, 3, 2]].astype(np.int32)],
                  True, (255, 200, 25), 2)
    if 0 <= projection.horizon_y < frame.shape[0]:
        cv2.circle(frame, (round(projection.forward_vanishing_x), round(projection.horizon_y)),
                   5, (40, 240, 255), -1)
    corridor = [(0.35, -half_width), (1.75, -half_width),
                (1.75, half_width), (0.35, half_width)]
    if corridor[0][0] + projection.height_m * projection.tilt > 0:
        outline = np.array([projection.pixel_from_ground(*point) for point in corridor])
        cv2.polylines(frame, [np.rint(outline).astype(np.int32)], True, (30, 215, 30), 2)
    if not cv2.imwrite(str(out), frame):
        raise OSError(f"Could not write {out}")


def run(args):
    entries = json.loads((args.trial / "data_log.json").read_text())
    metadata = json.loads((args.trial / "metadata.json").read_text())
    rows, shape = read_observations(args.trial, entries, *args.frames)
    if len(rows) < 8 or rows[-1][1]["state"]["x"] - rows[0][1]["state"]["x"] < 0.15:
        raise ValueError("Choose a longer straight approach with a visible tape outline")
    if np.ptp([r["state"]["y"] for _, r, _ in rows]) > 0.10:
        raise ValueError("The selected flight drifts too far sideways for a straight-approach fit")
    yaw = np.rad2deg(np.unwrap(np.deg2rad([r["state"]["yaw"] for _, r, _ in rows])))
    if np.ptp(yaw) > 5:
        raise ValueError("The selected flight turns too far for a straight-approach fit")

    principal_y = (shape[0] - metadata["crop_top"] - 1) / 2
    split = len(rows) * 3 // 4
    early, edge_positions = fit_floor(rows[:split], principal_y)
    errors = translation_errors(rows[split:], early, edge_positions)
    projection, _ = fit_floor(rows, principal_y)
    reference = next((row for row in rows if row[0] == args.reference_frame), rows[len(rows) // 2])
    if args.reference_frame is not None and reference[0] != args.reference_frame:
        raise ValueError("The requested reference frame did not have a usable tape outline")

    args.out.mkdir(parents=True, exist_ok=True)
    draw_reference(args.trial, reference, projection, args.half_width, args.out / "reference.jpg")
    report = {
        "reference_frame": reference[0], "observations": len(rows), "held_out_frames": len(rows) - split,
        "held_out_mean_position_disagreement_m": round(float(errors.mean()), 3),
        "held_out_max_position_disagreement_m": round(float(errors.max()), 3),
        "estimate_from_early_frames": asdict(early), "estimate_from_all_frames": asdict(projection),
    }
    if args.pole_track:
        by_id = {int(Path(row["image_path"]).stem.split("_")[-1]): row for row in entries}
        report["tracked_pole"] = {
            "early_calibration": track_pole(early, by_id, args.pole_track, args.target_frame),
            "all_frame_calibration": track_pole(projection, by_id, args.pole_track, args.target_frame),
        }
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--frames", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference-frame", type=int)
    parser.add_argument("--half-width", type=float, default=0.15, help="Illustrative corridor half-width in metres")
    parser.add_argument("--pole-track", type=Path, help="JSON list of frame and ground_pixel observations")
    parser.add_argument("--target-frame", type=int, help="Later frame at which to estimate the same pole's location")
    args = parser.parse_args()
    if not np.isfinite(args.half_width) or args.half_width <= 0:
        parser.error("--half-width must be finite and positive")
    if args.frames[0] < 0 or args.frames[0] >= args.frames[1]:
        parser.error("--frames requires increasing nonnegative frame numbers")
    if bool(args.pole_track) != (args.target_frame is not None):
        parser.error("--pole-track and --target-frame must be supplied together")
    run(args)
