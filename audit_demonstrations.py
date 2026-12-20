"""Summarize Crazyflie demonstration logs without modifying the dataset."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import dist
from pathlib import Path
from statistics import median


STAFF_ACTION_NAMES = {
    (0, 0, 0, 0): "Hover",
    (0.2, 0, 0, 0): "Forward",
    (0, 0.2, 0, 0): "Left",
    (0, -0.2, 0, 0): "Right",
    (0.2, 0.2, 0, 0): "Forward-left",
    (0.2, -0.2, 0, 0): "Forward-right",
}


def share(count, total):
    return f"{count / total:.1%}" if total else "n/a"


def summarize(values):
    return f"{min(values):.2f} / {median(values):.2f} / {max(values):.2f}"


def main(data_dir):
    counts = Counter()
    transitions = Counter()
    episodes = defaultdict(list)
    collectors = defaultdict(Counter)
    trials = []
    crops = Counter()
    raw_count = missing_images = gaps = pairs = 0

    for folder in sorted(data_dir.glob("trial_*")):
        log_path = folder / "data_log.json"
        metadata_path = folder / "metadata.json"
        if not log_path.is_file() or not metadata_path.is_file():
            print(f"Skipping {folder.name}: missing log or metadata")
            continue
        log = json.loads(log_path.read_text())
        metadata = json.loads(metadata_path.read_text())
        raw_count += len(log)
        moving = [i for i, row in enumerate(log) if any(row["action"])]
        if not moving:
            print(f"Skipping {folder.name}: no movement commands")
            continue
        # Match the project loader: keep mid-trial hover, trim only the ends.
        log = log[moving[0]:moving[-1] + 1]
        actions = [tuple(round(value, 3) for value in row["action"]) for row in log]
        trial_counts = Counter(actions)
        counts.update(trial_counts)
        collectors[metadata.get("collector", "unknown")].update(trial_counts)
        crops[metadata.get("crop_top")] += 1
        transitions.update(zip(actions, actions[1:]))
        for action, run in groupby(actions):
            episodes[action].append(sum(1 for _ in run))
        timestamps = [row["timestamp"] for row in log]
        intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
        gaps += sum(dt > 0.1 for dt in intervals)
        pairs += len(intervals)
        xy = [(row["state"]["x"], row["state"]["y"]) for row in log]
        missing_images += sum(not (folder / row["image_path"]).is_file() for row in log)
        trials.append({
            "name": folder.name,
            "collector": metadata.get("collector", "unknown"),
            "frames": len(log),
            "seconds": timestamps[-1] - timestamps[0],
            "forward": xy[-1][0] - xy[0][0],
            "path": sum(dist(a, b) for a, b in zip(xy, xy[1:])),
            "counts": trial_counts,
        })

    if not trials:
        raise SystemExit(f"No moving demonstrations in {data_dir}")

    total = sum(counts.values())
    print(f"{len(trials)} trials, {total:,} retained frames, {raw_count - total:,} trimmed")
    print(f"Crops (rows: trials): {dict(crops)}")
    print(f"Missing retained image paths: {missing_images}")
    print(f"Timestamp gaps over 100 ms: {gaps:,}/{pairs:,}")
    print("Trial minimum / median / maximum")
    for key in ("frames", "seconds", "forward", "path"):
        print(f"  {key}: {summarize([trial[key] for trial in trials])}")

    print("\nAction | command | frames | share | trials | median run (frames)")
    for action, count in counts.most_common():
        coverage = sum(action in trial["counts"] for trial in trials)
        name = STAFF_ACTION_NAMES.get(action, "Other")
        print(f"{name} | {action} | {count:,} | {share(count, total)} | "
              f"{coverage} | {median(episodes[action]):g}")

    changed = Counter({pair: count for pair, count in transitions.items() if pair[0] != pair[1]})
    print(f"\nWithin-trial command changes: {sum(changed.values()):,}/{pairs:,} "
          f"({share(sum(changed.values()), pairs)})")
    for (before, after), count in changed.most_common():
        print(f"  {STAFF_ACTION_NAMES.get(before, before)} -> "
              f"{STAFF_ACTION_NAMES.get(after, after)}: {count}")

    lateral = ((0, 0.2, 0, 0), (0, -0.2, 0, 0))
    diagonal = ((0.2, 0.2, 0, 0), (0.2, -0.2, 0, 0))
    hover = (0, 0, 0, 0)

    print("\nCollector | trials | frames | hover | sideways | diagonal")
    for collector, commands in sorted(collectors.items()):
        num_trials = sum(t["collector"] == collector for t in trials)
        num_frames = sum(commands.values())
        print(f"{collector} | {num_trials} | {num_frames} | "
              f"{share(commands[hover], num_frames)} | "
              f"{share(sum(commands[a] for a in lateral), num_frames)} | "
              f"{share(sum(commands[a] for a in diagonal), num_frames)}")

    print("\nTrial | collector | frames | s | forward m | XY path m | hover | sideways | diagonal")
    for trial in trials:
        commands = trial["counts"]
        n = trial["frames"]
        print(f"{trial['name']} | {trial['collector']} | {n} | {trial['seconds']:.2f} | "
              f"{trial['forward']:.2f} | {trial['path']:.2f} | {share(commands[hover], n)} | "
              f"{share(sum(commands[a] for a in lateral), n)} | "
              f"{share(sum(commands[a] for a in diagonal), n)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "il_dataset")
    main(parser.parse_args().data_dir)
