"""Replay held-out staff frames and measure early steering decisions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import torch
from torch.utils.data import DataLoader

from dataloader import CrazyflieILDataset
from frame_history import with_frame_history
from train_policy import CameraPolicy, direction_first_actions, steering_groups, steering_onsets


def first_steering_summary(events):
    first_choices = Counter(event["first_steer"] for event in events)
    same_side = [event for event in events if event["first_steer"] == "same"]
    return {
        "first_same": first_choices["same"],
        "first_opposite": first_choices["opposite"],
        "no_steering": first_choices["none"],
        "maneuvers_with_reversal": sum(event["reversed"] for event in events),
        "median_correct_first_delay_frames": (
            median(event["first_steer_delay_frames"] for event in same_side)
            if same_side else None
        ),
        "median_correct_first_delay_ms": (
            median(event["first_steer_delay_ms"] for event in same_side) if same_side else None
        ),
    }


@torch.inference_mode()
def replay(path, data_dir, reviewed_scenes, decode="command"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    stats = checkpoint["stats"]
    actions = stats["action_set"]
    data = CrazyflieILDataset(
        data_dir, trial_numbers=checkpoint["val_trials"],
        stats=stats, image_size=tuple(stats["image_size"]), verbose=False,
    )
    frame_offsets = checkpoint.get("frame_offsets", (0,))
    model = CameraPolicy(len(actions), num_frames=len(frame_offsets))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    groups = steering_groups(actions) if decode == "direction-first" else None

    predictions = []
    confusion = torch.zeros((len(actions), len(actions)), dtype=torch.long)
    loader = with_frame_history(DataLoader(data, batch_size=64), frame_offsets)
    for batch in loader:
        labels = batch["action_class"]
        logits = model(batch["observation"])
        predicted = logits.argmax(dim=1) if groups is None else direction_first_actions(logits, groups)
        predictions.extend(predicted.tolist())
        confusion += torch.bincount(
            labels * len(actions) + predicted, minlength=len(actions) ** 2
        ).reshape_as(confusion)
    support = confusion.sum(dim=1)
    observed = support > 0

    onsets = Counter()
    steady_forward = Counter()
    events = []
    offset = 0
    for trial in data.trials:
        entries = trial["data_log"][trial["start"]:trial["end"]]
        lateral = [entry["action"][1] for entry in entries]
        # Include a maneuver already in progress at the beginning of a trial.
        for i in steering_onsets(lateral):
            command = lateral[i]
            onsets["maneuvers"] += 1
            matched = False
            opposite = 0
            steering = []
            for j in range(i, min(i + 5, len(lateral))):
                if lateral[j] * command <= 0:
                    break
                vx, vy, _, _ = actions[predictions[offset + j]]
                if vy:
                    steering.append((j, "same" if vy * command > 0 else "opposite"))
                if vy * command > 0:
                    matched = True
                    onsets["same_side_frames"] += 1
                elif vy * command < 0:
                    onsets["opposite_side_frames"] += 1
                    opposite += 1
                elif vx > 0:
                    onsets["forward_frames"] += 1
                else:
                    onsets["hover_or_other_frames"] += 1
                onsets["frames"] += 1
            onsets["maneuvers_with_same_side_prediction"] += int(matched)
            first_index, first_steer = steering[0] if steering else (None, "none")
            events.append({
                "trial": trial["trial_number"],
                "image": entries[i]["image_path"],
                "timestamp": entries[i]["timestamp"],
                "command": entries[i]["action"],
                "same_side_prediction": matched,
                "opposite_side_frames": opposite,
                "first_steer": first_steer,
                "first_steer_delay_frames": first_index - i if steering else None,
                "first_steer_delay_ms": (
                    (entries[first_index]["timestamp"] - entries[i]["timestamp"]) * 1000
                    if steering else None
                ),
                "reversed": any(side != first_steer for _, side in steering),
            })
        # Evaluate centers of 11-frame forward windows as a proxy for segments
        # where the pilot wanted no lateral motion. Visibility is not labeled.
        for i in range(5, len(entries) - 5):
            if all(row["action"][0] > 0 and not any(row["action"][1:])
                   for row in entries[i - 5:i + 6]):
                steady_forward["frames"] += 1
                if actions[predictions[offset + i]][1]:
                    steady_forward["steering_predictions"] += 1
        offset += len(entries)

    scenes = {}
    if reviewed_scenes is not None:
        event_keys = {(event["trial"], event["image"]) for event in events}
        if event_keys != reviewed_scenes.keys():
            raise ValueError("Reviewed scenes must match the checkpoint's replay onsets")
        scene_events = {}
        for event in events:
            scene = reviewed_scenes[(event["trial"], event["image"])]
            scene_events.setdefault(scene, []).append(event)
            counts = scenes.setdefault(scene, Counter())
            counts["maneuvers"] += 1
            counts["same_side_maneuvers"] += int(event["same_side_prediction"])
            counts["opposite_side_frames"] += event["opposite_side_frames"]
        for scene, group in scene_events.items():
            scenes[scene] = {**scenes[scene], **first_steering_summary(group)}

    print(json.dumps({
        "checkpoint": str(path),
        "decode": decode,
        "image_size": stats["image_size"],
        "frame_offsets": frame_offsets,
        "loss": checkpoint.get("loss", "weighted"),
        "direction_loss_weight": checkpoint.get("direction_loss_weight", 0.0),
        "accuracy": float(confusion.diag().sum() / support.sum()),
        "balanced_accuracy": float((confusion.diag()[observed] / support[observed]).mean()),
        "actions": actions,
        "confusion_matrix": confusion.tolist(),
        "onset_replay": dict(onsets),
        "first_steering": first_steering_summary(events),
        "steady_forward_replay": dict(steady_forward),
        "onset_events": events,
        "reviewed_scenes": scenes,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--review", type=Path, help="CSV with trial, image, and scene columns")
    parser.add_argument("--decode", choices=("command", "direction-first"), default="command",
                        help="Select the single top command or the top direction first")
    args = parser.parse_args()
    reviewed_scenes = None
    if args.review:
        with args.review.open(newline="") as source:
            rows = list(csv.DictReader(source))
        reviewed_scenes = {(int(row["trial"]), row["image"]): row["scene"] for row in rows}
        if len(rows) != len(reviewed_scenes):
            parser.error("review CSV contains duplicate trial and image pairs")
    torch.set_num_threads(2)
    for checkpoint_path in args.checkpoints:
        replay(checkpoint_path, args.data, reviewed_scenes, args.decode)
