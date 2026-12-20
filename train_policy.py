"""Train a camera-only Crazyflie policy on the original demonstrations and our own."""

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
ARCHITECTURES = ("small-cnn", "mobilenet-v3-small", "mobilenet-v3-small-spatial")
# Trials 1-38 are the original recordings; anything above is ours.
LAST_STAFF_TRIAL = 38
# The eight original flights held out by every run recorded in TRAINING.md, so a
# original-set run still reproduces those numbers.
STAFF_VAL_TRIALS = (1, 13, 14, 23, 24, 29, 36, 38)
OUR_VAL_FRACTION = 0.2


def parse_trials(spec):
    """'1-38,41,50-55' -> [1, ..., 38, 41, 50, ..., 55]."""
    numbers = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            low, high = part.split("-", 1)
            numbers.update(range(int(low), int(high) + 1))
        else:
            numbers.add(int(part))
    return sorted(numbers)


def available_trials(data_dir):
    """Trial numbers under data_dir that have both logs."""
    found = []
    for path in sorted(Path(data_dir).iterdir()):
        if not (path.is_dir() and path.name.startswith("trial_")):
            continue
        if all((path / name).is_file() for name in ("data_log.json", "metadata.json")):
            found.append(int(path.name.split("_")[1]))
    return found


def choose_split(data_dir, trials_spec, val_spec, seed):
    """Pick the training and validation trials, holding out whole flights."""
    found = available_trials(data_dir)
    if not found:
        raise SystemExit(f"No trials with data_log.json and metadata.json in {data_dir}")
    trials = parse_trials(trials_spec) if trials_spec else found
    missing = sorted(set(trials) - set(found))
    if missing:
        raise SystemExit(f"Requested trials are not in {data_dir}: {missing}")
    trials = sorted(set(trials))

    if val_spec:
        val_trials = sorted(set(parse_trials(val_spec)) & set(trials))
        if not val_trials:
            raise SystemExit(f"None of --val-trials {val_spec} are in the selected trials")
    else:
        val_trials = [n for n in trials if n in STAFF_VAL_TRIALS]
        ours = [n for n in trials if n > LAST_STAFF_TRIAL]
        if ours:
            count = max(1, round(OUR_VAL_FRACTION * len(ours)))
            val_trials += sorted(random.Random(seed).sample(ours, count))
        val_trials = sorted(val_trials)
    train_trials = sorted(set(trials) - set(val_trials))
    if not train_trials or not val_trials:
        raise SystemExit(f"Empty split: train={train_trials}, val={val_trials}")
    return train_trials, val_trials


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


class ColumnHead(nn.Module):
    """Keep WHERE the obstacle is.

    MobileNet ends with AdaptiveAvgPool2d(1): the 576x5x8 feature map becomes one
    vector per channel, so the head knows what is in view but not where. Steering
    is a question about position. This averages over image ROWS only, so each
    horizontal position keeps its own features, then reads a left-to-right
    profile of the scene.
    """

    def __init__(self, channels, num_actions, width=64, columns=8):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv1d(channels, width, 3, padding=1), nn.Hardswish())
        self.pool = nn.AdaptiveAvgPool1d(columns)     # fixed size for any input width
        self.out = nn.Linear(width * columns, num_actions)

    def forward(self, features):                      # [B, C, H, W]
        profile = features.mean(dim=2)                # average rows -> [B, C, W]
        return self.out(self.pool(self.reduce(profile)).flatten(1))


class ColumnPolicy(nn.Module):
    """MobileNetV3-Small features + a spatially aware steering head.

    Exposes .features and .classifier so the existing freeze/fine-tune schedule
    in main() works unchanged.
    """

    def __init__(self, num_actions, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.classifier = nn.Sequential(
            ColumnHead(backbone.classifier[0].in_features, num_actions))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_policy(architecture, num_actions, num_frames=1, pretrained=False):
    if architecture == "small-cnn" and not pretrained:
        return CameraPolicy(num_actions, num_frames=num_frames)
    if architecture == "mobilenet-v3-small-spatial" and num_frames == 1:
        return ColumnPolicy(num_actions, pretrained=pretrained)
    if architecture != "mobilenet-v3-small":
        raise ValueError(f"Unsupported policy configuration: {architecture}, {num_frames} frames")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_actions)
    if num_frames > 1:
        widen_stem(model, num_frames)
    return model


def widen_stem(model, num_frames):
    """Let MobileNetV3's first convolution take `num_frames` stacked RGB frames.

    The ImageNet kernel is tiled across the stack and divided by `num_frames`, so
    the stem's response to a still scene is what it was for one frame and the
    pretrained features stay usable. That initialization is the temporal MEAN of
    the stack, which carries no motion at all, so the widened stem is a new layer
    and must be trained: left frozen it would hand the rest of the network a
    motion-blurred average and the frame history would be worthless.
    """
    stem = model.features[0][0]
    wide = nn.Conv2d(stem.in_channels * num_frames, stem.out_channels,
                     kernel_size=stem.kernel_size, stride=stem.stride,
                     padding=stem.padding, dilation=stem.dilation,
                     groups=stem.groups, bias=stem.bias is not None)
    with torch.no_grad():
        wide.weight.copy_(stem.weight.repeat(1, num_frames, 1, 1) / num_frames)
        if stem.bias is not None:
            wide.bias.copy_(stem.bias)
    model.features[0][0] = wide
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
    train_trials, val_trials = choose_split(args.data, args.trials, args.val_trials, args.seed)
    print(f"Training on {len(train_trials)} trials {train_trials}")
    print(f"Validating on {len(val_trials)} whole trials {val_trials}")
    train_loader, val_loader = create_dataloaders(
        args.data, train_trials=train_trials, val_trials=val_trials,
        batch_size=args.batch_size, image_size=tuple(args.image_size), num_workers=args.workers,
        normalize_states=False, color_aug=args.color_aug, trim_preroll=args.trim_preroll,
        merge_sideways=args.merge_sideways, frame_stride=args.frame_stride,
        label_shift=args.label_shift, drop_hover=args.drop_hover,
        drop_yaw=args.drop_yaw,
    )
    if args.onset_weight > 1:
        train_loader = onset_weighted_loader(train_loader, args.onset_weight, args.seed)
    stats = train_loader.dataset.get_stats()
    num_actions = len(stats["action_set"])
    frame_offsets = (4, 2, 0) if args.frame_history else (0,)
    model = build_policy(
        args.architecture, num_actions, num_frames=len(frame_offsets), pretrained=args.pretrained,
    ).to(device)
    # A stacked-frame stem is a new layer, not a pretrained one: freeze it and the
    # stack collapses to its temporal average (see widen_stem), so it trains from
    # the first epoch alongside the new command layer.
    new_stem = (args.pretrained and len(frame_offsets) > 1
                and args.architecture == "mobilenet-v3-small")
    if args.pretrained:
        model.requires_grad_(False)
        model.classifier[-1].requires_grad_(True)
        head = list(model.classifier[-1].parameters())
        if new_stem:
            model.features[0].requires_grad_(True)
            head += list(model.features[0].parameters())
            print("Stacked-frame stem is trained from epoch 1", flush=True)
        optimizer = torch.optim.AdamW(head, lr=0.001)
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
            if new_stem:
                model.features[0].train()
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
                "data_options": {"color_aug": args.color_aug,
                                 "merge_sideways": args.merge_sideways,
                                 "trim_preroll": args.trim_preroll,
                                 "frame_stride": args.frame_stride,
                                 "label_shift": args.label_shift,
                                 "drop_hover": args.drop_hover,
                                 "drop_yaw": args.drop_yaw},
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
    parser.add_argument("--trials", help="Trials to use, e.g. 1-65 or 1-38,45 (default: every trial in --data)")
    parser.add_argument("--val-trials", help="Whole trials to hold out, e.g. 39-65 "
                                             "(default: the eight original holdouts plus 20%% of ours)")
    parser.add_argument("--color-aug", choices=("course", "strong", "pole-recolor"),
                        default="course",
                        help="Training-only colour augmentation. 'strong' widens the jitter and "
                             "adds random grayscale for the colour and lighting flights. "
                             "'pole-recolor' repaints just the poles a random colour and leaves "
                             "the rest of the room alone")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Train on every Nth frame. At 20 Hz neighbouring frames are near "
                             "duplicates, so N=2 roughly halves epoch time")
    parser.add_argument("--label-shift", type=int, default=0,
                        help="Label each training frame with the command N frames later, to "
                             "cover the pilot's reaction time. Validation labels are never "
                             "shifted. Try 2, 4 or 6 (0.1-0.3 s at 20 Hz)")
    parser.add_argument("--merge-sideways", action="store_true",
                        help="Relabel pure sideways slides as forward diagonals: a slide makes "
                             "no progress along X, which is what evaluation scores")
    parser.add_argument("--trim-preroll", action="store_true",
                        help="Drop the pure-sideways line-up run at the start of a demo")
    parser.add_argument("--drop-hover", action="store_true",
                        help="Drop every hover frame, so hover is not a class. fly_policy.py "
                             "masks hover to -inf anyway, so any probability the model puts "
                             "there is wasted exactly when it is least certain")
    parser.add_argument("--drop-yaw", action="store_true",
                        help="Drop every frame whose command has a nonzero vertical or yaw-rate "
                             "component. fly_policy.py refuses a checkpoint whose action set is "
                             "not purely horizontal, so a few yaw frames make the model unflyable")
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
    if args.pretrained and not args.architecture.startswith("mobilenet-v3-small"):
        parser.error("--pretrained requires a mobilenet-v3-small architecture")
    if args.freeze_epochs is None:
        args.freeze_epochs = 1 if args.pretrained else 0
    if not 0 <= args.freeze_epochs <= args.epochs or (args.freeze_epochs and not args.pretrained):
        parser.error("--freeze-epochs requires pretraining and must be between zero and --epochs")
    if not np.isfinite(args.direction_loss_weight) or args.direction_loss_weight < 0:
        parser.error("direction loss weight must be finite and nonnegative")
    if not np.isfinite(args.onset_weight) or args.onset_weight < 1:
        parser.error("onset weight must be finite and at least 1")
    if (args.drop_hover or args.drop_yaw) and args.onset_weight > 1:
        # onset_weighted_loader walks each trial's frames in order and assumes
        # every one of them is a sample; dropping hover frames breaks that
        # alignment and would boost the wrong frames.
        parser.error("--drop-hover / --drop-yaw cannot be combined with --onset-weight")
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
