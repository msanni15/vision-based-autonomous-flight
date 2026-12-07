"""Train a camera-only Crazyflie policy on the 38 staff demonstrations."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from dataloader import create_dataloaders
from frame_history import with_frame_history

IMAGE_SIZE = (72, 128)
ARCHITECTURES = ("small-cnn", "mobilenet-v3-small")


class CameraPolicy(nn.Sequential):
    """Predict one command from one or more normalized RGB frames."""

    def __init__(self, num_actions, num_frames=1):
        super().__init__(
            nn.Conv2d(3 * num_frames, 16, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(48 * 3 * 5, num_actions),
        )


def build_policy(architecture, num_actions, num_frames=1, pretrained=False):
    if architecture == "small-cnn" and not pretrained:
        return CameraPolicy(num_actions, num_frames=num_frames)
    if architecture != "mobilenet-v3-small" or num_frames != 1:
        raise ValueError(f"Unsupported policy configuration: {architecture}, {num_frames} frames")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_actions)
    return model


def restore_policy(checkpoint):
    """Build a checkpoint's architecture locally and restore its trained weights."""
    model = build_policy(
        checkpoint.get("architecture", "small-cnn"),
        len(checkpoint["stats"]["action_set"]),
        num_frames=len(checkpoint.get("frame_offsets", (0,))),
    )
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def steering_groups(action_set):
    """Return the command masks for left, no lateral motion, and right."""
    # Positive vy is left, zero is no lateral motion, negative is right.
    directions = 1 - torch.tensor([action[1] for action in action_set]).sign().long()
    groups = directions.unsqueeze(0) == torch.arange(3).unsqueeze(1)
    if not groups.any(dim=1).all():
        raise ValueError("Steering groups require left, no lateral motion, and right commands")
    return groups


def grouped_steering_logits(logits, groups):
    return logits.unsqueeze(1).masked_fill(~groups, -torch.inf).logsumexp(dim=2)


def direction_first_actions(logits, groups):
    """Choose a direction by total probability, then a command in that direction."""
    direction = grouped_steering_logits(logits, groups).argmax(dim=1)
    return logits.masked_fill(~groups[direction], -torch.inf).argmax(dim=1)


class SteeringDirectionLoss(nn.Module):
    """Cross-entropy on the probability assigned to each lateral direction."""

    def __init__(self, action_set):
        super().__init__()
        groups = steering_groups(action_set)
        self.register_buffer("directions", groups.long().argmax(dim=0))
        self.register_buffer("groups", groups)

    def forward(self, logits, labels):
        grouped_logits = grouped_steering_logits(logits, self.groups)
        return nn.functional.cross_entropy(grouped_logits, self.directions[labels])


def steering_onsets(lateral):
    """Yield the start of each continuous run in a lateral direction."""
    for index, command in enumerate(lateral):
        if command and (index == 0 or lateral[index - 1] * command <= 0):
            yield index


def onset_weighted_loader(loader, multiplier, seed):
    dataset = loader.dataset
    weights = torch.ones(len(dataset), dtype=torch.double)
    offset = 0
    for trial in dataset.trials:
        entries = trial["data_log"][trial["start"]:trial["end"]]
        lateral = [entry["action"][1] for entry in entries]
        for start in steering_onsets(lateral):
            for index in range(start, min(start + 5, len(lateral))):
                if lateral[index] * lateral[start] <= 0:
                    break
                weights[offset + index] = multiplier
        offset += len(lateral)
    sampler = WeightedRandomSampler(
        weights, len(dataset), generator=torch.Generator().manual_seed(seed)
    )
    print(f"Onset sampling: {(weights > 1).sum().item()} boosted frames, weight {multiplier:g}",
          flush=True)
    return DataLoader(
        dataset, batch_size=loader.batch_size, sampler=sampler,
        num_workers=loader.num_workers, pin_memory=loader.pin_memory,
        persistent_workers=loader.persistent_workers,
    )


@torch.inference_mode()
def evaluate(model, loader, device, num_actions):
    model.eval()
    confusion = torch.zeros((num_actions, num_actions), dtype=torch.long)
    for batch in loader:
        labels = batch["action_class"]
        predicted = model(batch["observation"].to(device)).argmax(dim=1).cpu()
        confusion += torch.bincount(labels * num_actions + predicted,
                                    minlength=num_actions ** 2).reshape(num_actions, num_actions)
    support = confusion.sum(dim=1)
    observed = support > 0
    recall = confusion.diag()[observed] / support[observed]
    return {
        "accuracy": float(confusion.diag().sum() / confusion.sum()),
        "balanced_accuracy": float(recall.mean()),
        "majority_accuracy": float(support.max() / support.sum()),
        "recall": [
            float(confusion[i, i] / count) if count else None
            for i, count in enumerate(support)
        ],
        "confusion_matrix": confusion.tolist(),
    }


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    staff = list(range(1, 39))
    missing = [n for n in staff if any(
        not (args.data / f"trial_{n:02d}" / name).is_file()
        for name in ("data_log.json", "metadata.json")
    )]
    if missing:
        raise SystemExit(f"Staff trials missing logs or metadata: {missing}")

    shuffled = staff.copy()
    random.Random(args.seed).shuffle(shuffled)
    train_trials, val_trials = sorted(shuffled[8:]), sorted(shuffled[:8])
    train_loader, val_loader = create_dataloaders(
        args.data, train_trials=train_trials, val_trials=val_trials,
        batch_size=args.batch_size, image_size=tuple(args.image_size), num_workers=args.workers,
        normalize_states=False,
    )
    if args.onset_weight > 1:
        train_loader = onset_weighted_loader(train_loader, args.onset_weight, args.seed)
    stats = train_loader.dataset.get_stats()
    num_actions = len(stats["action_set"])
    frame_offsets = (4, 2, 0) if args.frame_history else (0,)
    model = build_policy(
        args.architecture, num_actions, num_frames=len(frame_offsets), pretrained=args.pretrained,
    ).to(device)
    if args.pretrained:
        model.requires_grad_(False)
        model.classifier[-1].requires_grad_(True)
        optimizer = torch.optim.AdamW(model.classifier[-1].parameters(), lr=0.001)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Account for the loader's random left-right mirroring when estimating
    # class frequencies. Square-root weighting tempers the rare hover class.
    counts = train_loader.dataset.action_counts()
    effective_counts = torch.tensor([
        (counts[tuple(a)] + counts[(a[0], -a[1], a[2], -a[3])]) / 2
        for a in stats["action_set"]
    ])
    weights = effective_counts.clamp_min(1).rsqrt()
    class_weights = (weights / weights.mean()).to(device) if args.loss == "weighted" else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    direction_criterion = (
        SteeringDirectionLoss(stats["action_set"]).to(device)
        if args.direction_loss_weight else None
    )
    train_loader = with_frame_history(train_loader, frame_offsets)
    val_loader = with_frame_history(val_loader, frame_offsets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    print(json.dumps({"train_trials": train_trials, "val_trials": val_trials,
                      "action_set": stats["action_set"], "frame_offsets": frame_offsets,
                      "architecture": args.architecture, "pretrained": args.pretrained,
                      "freeze_epochs": args.freeze_epochs,
                      "direction_loss_weight": args.direction_loss_weight}), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.pretrained:
            if epoch == args.freeze_epochs + 1:
                tail = model.features[-3:]
                tail.requires_grad_(True)
                optimizer.add_param_group({"params": tail.parameters(), "lr": 0.0001})
            if epoch <= args.freeze_epochs:
                model.features.eval()
            else:
                model.features[:-3].eval()
        total_action_loss = 0.0
        total_weight = 0.0
        total_direction_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            labels = batch["action_class"].to(device)
            logits = model(batch["observation"].to(device))
            action_loss = criterion(logits, labels)
            loss = action_loss
            if direction_criterion is not None:
                direction_loss = direction_criterion(logits, labels)
                loss = action_loss + args.direction_loss_weight * direction_loss
                total_direction_loss += float(direction_loss.detach()) * labels.numel()
                total_samples += labels.numel()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_weight = float(class_weights[labels].sum()) if class_weights is not None else labels.numel()
            total_action_loss += float(action_loss.detach()) * batch_weight
            total_weight += batch_weight

        metrics = evaluate(model, val_loader, device, num_actions)
        mean_action_loss = total_action_loss / total_weight
        metrics.update(epoch=epoch, train_loss=mean_action_loss)
        if direction_criterion is not None:
            mean_direction_loss = total_direction_loss / total_samples
            metrics.update(
                train_action_loss=mean_action_loss, train_direction_loss=mean_direction_loss,
                train_loss=mean_action_loss + args.direction_loss_weight * mean_direction_loss,
            )
        print(json.dumps(metrics), flush=True)
        if metrics["balanced_accuracy"] > best:
            best = metrics["balanced_accuracy"]
            temp_path = args.output.with_suffix(".tmp")
            torch.save({
                "model": model.state_dict(), "stats": stats, "metrics": metrics,
                "train_trials": train_trials, "val_trials": val_trials,
                "seed": args.seed, "loss": args.loss, "onset_weight": args.onset_weight,
                "frame_offsets": frame_offsets,
                "direction_loss_weight": args.direction_loss_weight,
                "architecture": args.architecture, "pretrained": args.pretrained,
                "freeze_epochs": args.freeze_epochs,
            }, temp_path)
            temp_path.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="small-cnn")
    parser.add_argument("--pretrained", action="store_true",
                        help="Initialize MobileNetV3-Small with ImageNet weights")
    parser.add_argument("--freeze-epochs", type=int,
                        help="Train only the new command layer for this many epochs (default 1 with pretraining)")
    parser.add_argument("--image-size", nargs=2, type=int, default=IMAGE_SIZE, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--loss", choices=("weighted", "plain"), default="weighted")
    parser.add_argument("--onset-weight", type=float, default=1.0)
    parser.add_argument("--frame-history", action="store_true",
                        help="Stack the current frame and frames two and four samples earlier")
    parser.add_argument("--direction-loss-weight", type=float, default=0.0,
                        help="Weight of the optional left/no lateral motion/right loss")
    args = parser.parse_args()
    if args.architecture == "mobilenet-v3-small" and args.frame_history:
        parser.error("MobileNetV3-Small takes a single RGB frame")
    if args.pretrained and args.architecture != "mobilenet-v3-small":
        parser.error("--pretrained requires --architecture mobilenet-v3-small")
    if args.freeze_epochs is None:
        args.freeze_epochs = 1 if args.pretrained else 0
    if not 0 <= args.freeze_epochs <= args.epochs or (args.freeze_epochs and not args.pretrained):
        parser.error("--freeze-epochs requires pretraining and must be between zero and --epochs")
    if not np.isfinite(args.direction_loss_weight) or args.direction_loss_weight < 0:
        parser.error("direction loss weight must be finite and nonnegative")
    if not np.isfinite(args.onset_weight) or args.onset_weight < 1:
        parser.error("onset weight must be finite and at least 1")
    if min(args.epochs, args.batch_size, args.threads, *args.image_size) < 1 or args.workers < 0:
        parser.error("epochs, batch size and threads must be positive, and workers nonnegative")
    if args.output is None:
        args.output = Path({
            "small-cnn": "staff_policy.pt",
            "mobilenet-v3-small": "staff_policy_mobilenet.pt",
        }[args.architecture])
    if args.output.suffix != ".pt":
        parser.error("output must have a .pt extension")
    main(args)
