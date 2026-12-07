"""Replay held-out staff frames and measure early steering decisions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloader import CrazyflieILDataset
from train_policy import CameraPolicy


@torch.inference_mode()
def replay(path, data_dir):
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
    offset = 0
    for trial in data.trials:
        entries = trial["data_log"][trial["start"]:trial["end"]]
        lateral = [entry["action"][1] for entry in entries]
        # Include a maneuver already in progress at the beginning of a trial.
        for i, command in enumerate(lateral):
            if not command or (i and lateral[i - 1] * command > 0):
                continue
            onsets["maneuvers"] += 1
            matched = False
            for j in range(i, min(i + 5, len(lateral))):
                if lateral[j] * command <= 0:
                    break
                vx, vy, _, _ = actions[predictions[offset + j]]
                if vy * command > 0:
                    matched = True
                    onsets["same_side_frames"] += 1
                elif vy * command < 0:
                    onsets["opposite_side_frames"] += 1
                elif vx > 0:
                    onsets["forward_frames"] += 1
                else:
                    onsets["hover_or_other_frames"] += 1
                onsets["frames"] += 1
            onsets["maneuvers_with_same_side_prediction"] += int(matched)
        offset += len(entries)

    print(json.dumps({
        "checkpoint": str(path),
        "image_size": stats["image_size"],
        "loss": checkpoint.get("loss", "weighted"),
        "accuracy": float(confusion.diag().sum() / support.sum()),
        "balanced_accuracy": float((confusion.diag()[observed] / support[observed]).mean()),
        "actions": actions,
        "confusion_matrix": confusion.tolist(),
        "onset_replay": dict(onsets),
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for checkpoint_path in args.checkpoints:
        replay(checkpoint_path, args.data)
