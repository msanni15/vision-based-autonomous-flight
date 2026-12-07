"""Replay held-out staff frames and measure early steering decisions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloader import CrazyflieILDataset
from train_policy import CameraPolicy, steering_onsets


@torch.inference_mode()
def replay(path, data_dir, reviewed_scenes):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    stats = checkpoint["stats"]
    actions = stats["action_set"]
    data = CrazyflieILDataset(
        data_dir, trial_numbers=checkpoint["val_trials"],
        stats=stats, image_size=tuple(stats["image_size"]), verbose=False,
    )
    model = CameraPolicy(len(actions))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    predictions = []
    confusion = torch.zeros((len(actions), len(actions)), dtype=torch.long)
    for batch in DataLoader(data, batch_size=64):
        labels = batch["action_class"]
        predicted = model(batch["observation"]).argmax(dim=1)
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
            for j in range(i, min(i + 5, len(lateral))):
                if lateral[j] * command <= 0:
                    break
                vx, vy, _, _ = actions[predictions[offset + j]]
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
            events.append({
                "trial": trial["trial_number"],
                "image": entries[i]["image_path"],
                "timestamp": entries[i]["timestamp"],
                "command": entries[i]["action"],
                "same_side_prediction": matched,
                "opposite_side_frames": opposite,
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
        for event in events:
            scene = reviewed_scenes[(event["trial"], event["image"])]
            counts = scenes.setdefault(scene, Counter())
            counts["maneuvers"] += 1
            counts["same_side_maneuvers"] += int(event["same_side_prediction"])
            counts["opposite_side_frames"] += event["opposite_side_frames"]

    print(json.dumps({
        "checkpoint": str(path),
        "image_size": stats["image_size"],
        "loss": checkpoint.get("loss", "weighted"),
        "accuracy": float(confusion.diag().sum() / support.sum()),
        "balanced_accuracy": float((confusion.diag()[observed] / support[observed]).mean()),
        "actions": actions,
        "confusion_matrix": confusion.tolist(),
        "onset_replay": dict(onsets),
        "steady_forward_replay": dict(steady_forward),
        "onset_events": events,
        "reviewed_scenes": scenes,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--review", type=Path, help="CSV with trial, image, and scene columns")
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
        replay(checkpoint_path, args.data, reviewed_scenes)
