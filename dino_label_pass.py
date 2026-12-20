"""Propose and review new COCO pole labels from local original training frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from grounded_pole_review import load_grounded_detector


STAGES = (("approach", .16), ("maneuver", .50), ("exit", .86))


def frame_number(image_path):
    return int(Path(image_path).stem.split("_")[-1])


def sample_frames(data, trials, seed):
    for trial in trials:
        prefix = Path(f"trial_{trial:02d}")
        directory = data / prefix
        log = json.loads((directory / "data_log.json").read_text())
        motion = [i for i, row in enumerate(log) if any(row["action"])]
        if not motion:
            raise ValueError(f"No moving frames in {directory}")
        active = log[motion[0]:motion[-1] + 1]
        existing = [frame_number(name) for name in seed if Path(name).parts[0] == prefix.name]
        for stage, fraction in STAGES:
            target = round(fraction * (len(active) - 1))
            # Leave a small buffer around the original seed images.
            candidates = [i for i in range(max(0, target - 20), min(len(active), target + 21))
                          if all(abs(frame_number(active[i]["image_path"]) - f) > 8 for f in existing)]
            if not candidates:
                raise ValueError(f"No separated candidate for {prefix.name} {stage}")
            selected = active[min(candidates, key=lambda i: abs(i-target))]
            image_path = prefix / selected["image_path"]
            existing.append(frame_number(image_path))
            yield stage, image_path


def write_sheet(batch, path, data):
    thumb_w, thumb_h, caption = 320, 185, 22
    sheet = np.zeros(((thumb_h + caption) * 4, thumb_w * 2, 3), dtype=np.uint8)
    for i, row in enumerate(batch):
        frame = cv2.imread(str(data / row["file_name"]))
        if frame is None:
            raise ValueError(f"Cannot read {row['file_name']}")
        thumb = cv2.resize(frame, (thumb_w, thumb_h))
        scale = np.array([thumb_w / row["width"], thumb_h / row["height"]])
        for j, proposal in enumerate(row["proposals"], 1):
            x, y, w, h = proposal["bbox"]
            left = tuple(np.rint(scale * (x, y)).astype(int))
            right = tuple(np.rint(scale * (x+w, y+h)).astype(int))
            color = ((30,220,255), (110,255,55), (255,155,85), (230,95,240))[int(j-1) % 4]
            cv2.rectangle(thumb, left, right, color, 2)
            cv2.putText(thumb, str(j), (left[0] + 2, max(left[1] + 13, 13)),
                        cv2.FONT_HERSHEY_SIMPLEX, .53, color, 2)
        y, x = divmod(i, 2)
        y *= thumb_h + caption
        x *= thumb_w
        sheet[y+caption:y+caption+thumb_h, x:x+thumb_w] = thumb
        cv2.putText(sheet, f"{row['case']:02d} {row['file_name'].replace('/images/', '/')} {row['stage']}",
                    (x+4, y+16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not write {path}")


def propose(args):
    split = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if len(args.trials) != len(set(args.trials)) or not set(args.trials) <= set(split["train_trials"]):
        raise ValueError("Use distinct trials from the checkpoint's training split")
    if set(args.trials) & set(split["val_trials"]):
        raise ValueError("Validation trials must stay out of the labeling pass")
    seed = {row["file_name"] for row in json.loads(args.seed_labels.read_text())["images"]}
    detect = load_grounded_detector(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for stage, path in sample_frames(args.data, sorted(args.trials), seed):
        frame = cv2.imread(str(args.data / path))
        if frame is None:
            raise ValueError(f"Could not read {path}")
        proposals, _ = detect(frame)
        h, w = frame.shape[:2]
        rows.append({"case": len(rows)+1, "stage": stage, "file_name": path.as_posix(),
                     "height": h, "width": w, "proposals": proposals})
        if len(rows) % 8 == 0:
            write_sheet(rows[-8:], args.out / f"sheet_{len(rows)//8:02d}.jpg", args.data)
            print(f"Proposed boxes for {len(rows)} frames", flush=True)
    if len(rows) % 8:
        write_sheet(rows[-(len(rows) % 8):], args.out / f"sheet_{len(rows)//8+1:02d}.jpg", args.data)
    (args.out / "proposals.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"{len(rows)} frames, {sum(len(row['proposals']) for row in rows)} proposals", flush=True)


def export(args):
    seed = json.loads(args.seed_labels.read_text())
    proposals = {str(row["case"]): row for row in json.loads(args.proposals.read_text())}
    reviews = json.loads(args.review.read_text())
    train_trials = set(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["train_trials"])
    existing = {row["file_name"] for row in seed["images"]}
    next_id = max((row["id"] for row in seed["annotations"]), default=0) + 1
    counts = {"accepted": 0, "discarded": 0, "added": 0, "bases": 0,
              "frames": 0, "negative_frames": 0, "skipped": 0}
    for key, review in reviews.items():
        row = proposals[key]
        if review is None:
            counts["skipped"] += 1
            continue
        path = Path(row["file_name"])
        trial = int(path.parts[0].removeprefix("trial_"))
        if trial not in train_trials or row["file_name"] in existing:
            raise ValueError(f"Incorrect split or duplicate frame in case {key}")
        image_id = trial * 1000000 + frame_number(path)
        existing.add(row["file_name"])
        seed["images"].append({"id": image_id, "file_name": row["file_name"],
                               "width": row["width"], "height": row["height"]})
        kept = set()
        boxes = []
        for item in review["keep"]:
            index, *base = item if isinstance(item, list) else [item]
            if index in kept or not 1 <= index <= len(row["proposals"]):
                raise ValueError(f"Invalid proposal index in case {key}")
            kept.add(index)
            boxes.append((row["proposals"][index-1]["bbox"], base))
        added = [(item["bbox"], item.get("base", [])) for item in review.get("add", [])]
        counts["accepted"] += len(kept)
        counts["discarded"] += len(row["proposals"]) - len(kept)
        counts["added"] += len(added)
        counts["frames"] += 1
        counts["negative_frames"] += int(not boxes and not added)
        for box, base in boxes + added:
            x, y, w, h = box
            if not (0 <= x < x+w <= row["width"] and 0 <= y < y+h <= row["height"]):
                raise ValueError(f"Box outside image in case {key}")
            if base:
                u, v = base
                if not (0 <= u < row["width"] and 0 <= v < row["height"]):
                    raise ValueError(f"Base outside image in case {key}")
                left, top = min(x, u), min(y, v)
                w, h = max(x+w, u+1)-left, max(y+h, v+1)-top
                x, y = left, top
                counts["bases"] += 1
            seed["annotations"].append({
                "id": next_id, "image_id": image_id, "category_id": 1, "bbox": [x,y,w,h],
                "area": w*h, "iscrowd": 0, "keypoints": base + [2] if base else [0,0,0],
                "num_keypoints": int(bool(base)),
            })
            next_id += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(seed, indent=2) + "\n")
    counts["unreviewed"] = len(proposals.keys() - reviews.keys())
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    proposal = commands.add_parser("propose")
    proposal.add_argument("--data", type=Path, default=Path("il_dataset"))
    proposal.add_argument("--checkpoint", type=Path, default=Path("staff_policy.pt"))
    proposal.add_argument("--seed-labels", type=Path, default=Path("pole_labels/train.json"))
    proposal.add_argument("--model-dir", type=Path, required=True)
    proposal.add_argument("--trials", type=int, nargs="+", required=True)
    proposal.add_argument("--out", type=Path, required=True)
    reviewed = commands.add_parser("export")
    reviewed.add_argument("--proposals", type=Path, required=True)
    reviewed.add_argument("--review", type=Path, required=True)
    reviewed.add_argument("--output", type=Path, required=True)
    reviewed.add_argument("--checkpoint", type=Path, default=Path("staff_policy.pt"))
    reviewed.add_argument("--seed-labels", type=Path, default=Path("pole_labels/train.json"))
    args = parser.parse_args()
    if args.command == "propose":
        propose(args)
    else:
        export(args)
