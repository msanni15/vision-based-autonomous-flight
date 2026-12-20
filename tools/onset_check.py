"""Did the policy turn the right way on each pole approach, and when?

Frame recall is the wrong yardstick for a policy meant to steer *earlier* than
the pilot did. It compares against the pilot's exact timing, so a model that
commits to the turn half a second sooner is scored as wrong twice: once for
steering when the label says forward, and again for going straight when the
label has caught up. `evaluate_avoidance.py` has the same blind spot -- it only
looks forward from each onset, so earliness earns nothing.

This scores the thing evaluation actually rewards: for each steering manoeuvre
the pilot made, did the policy steer the same way anywhere near it, and how
early or late. Turning early is credited, not punished.

    python tools/onset_check.py policy_25ep_merged.pt shift4.pt

Validation flights come from each checkpoint's own `val_trials`, and labels are
never shifted here, so models trained with different --label-shift values stay
comparable.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dataloader import CrazyflieILDataset          # noqa: E402
from torch.utils.data import DataLoader            # noqa: E402
from train_policy import restore_policy, steering_onsets  # noqa: E402

EARLY, LATE = 10, 15    # frames before / after the pilot's onset that count
# LATE is deliberately generous. At 5 frames (0.25 s) a model that turns 0.4 s
# after the pilot scored the same as one that never turned at all, which hides
# the difference between "late" and "never" -- and in the air a late turn may
# still clear the pole.
MIN_RUN = 3             # consecutive same-direction frames that count as a committed turn


def predict(path, data_dir):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    stats = saved["stats"]
    actions = [tuple(a) for a in stats["action_set"]]
    opts = saved.get("data_options") or {}
    # Rebuild the TRUE timeline: never shift validation labels, whatever the
    # model was trained with, or the comparison is against its own assumption.
    data = CrazyflieILDataset(
        data_dir, trial_numbers=saved["val_trials"], stats=stats,
        image_size=tuple(stats["image_size"]),
        merge_sideways=opts.get("merge_sideways", False),
        trim_preroll=opts.get("trim_preroll", True),
        label_shift=0, verbose=False)
    model = restore_policy(saved).eval()
    hover = [i for i, a in enumerate(actions) if not any(a)]

    out = []
    with torch.inference_mode():
        for batch in DataLoader(data, batch_size=128):
            logits = model(batch["observation"])
            logits[:, hover] = float("-inf")       # blocked in flight
            out.extend(logits.argmax(1).tolist())
    return saved, data, actions, out


def check(path, data_dir, shuffle=False):
    saved, data, actions, pred = predict(path, data_dir)
    if shuffle:
        # Rotate each flight's predictions by a random offset. This keeps the
        # model's real steering rate AND its natural streaks -- only the
        # alignment to the pilot's turns is destroyed. A full shuffle breaks
        # the streaks apart, and since a match needs MIN_RUN consecutive
        # frames, that understates how often chance alone would score.
        rng = np.random.default_rng(0)
        rotated, at = [], 0
        for trial in data.trials:
            n = len(trial["data_log"][trial["start"]:trial["end"]])
            block = pred[at:at + n]
            k = int(rng.integers(1, n)) if n > 1 else 0
            rotated.extend(block[k:] + block[:k])
            at += n
        pred = rotated
    hit = early = late = total = wrong = 0
    leads = []
    offset = 0
    for trial in data.trials:
        entries = trial["data_log"][trial["start"]:trial["end"]]
        lateral = [e["action"][1] for e in entries]
        n = len(lateral)
        for i in steering_onsets(lateral):
            total += 1
            want = lateral[i]
            best = None
            # A single frame pointing the right way proves nothing: at a 25%
            # false-steer rate, a 16-frame window catches one by chance about
            # three times in four. Require a sustained turn instead.
            run = 0
            for j in range(max(0, i - EARLY), min(n, i + LATE + 1)):
                vy = actions[pred[offset + j]][1]
                if vy * want > 0:
                    run += 1
                    if run >= MIN_RUN:
                        best = (j - MIN_RUN + 1) - i
                        break
                else:
                    run = 0
            if best is None:
                opposite = 0
                for j in range(i, min(n, i + LATE + 1)):
                    if actions[pred[offset + j]][1] * want < 0:
                        opposite += 1
                if opposite >= MIN_RUN:
                    wrong += 1
            if best is not None:
                hit += 1
                leads.append(best)
                if best < 0:
                    early += 1
                elif best > 0:
                    late += 1
        offset += n

    leads.sort()
    median = leads[len(leads) // 2] if leads else None
    return dict(name=os.path.basename(path) + (" [ROTATED=chance]" if shuffle else ""),
                total=total, hit=hit, early=early,
                late=late, wrong=wrong, median=median)


def main(paths):
    data_dir = os.environ.get("IL_DATASET", os.path.join(ROOT, "il_dataset"))
    print(f"Window: {EARLY} frames before to {LATE} after each onset "
          f"({EARLY * 0.05:.2f}s / {LATE * 0.05:.2f}s), "
          f"needing {MIN_RUN} consecutive frames\n")
    print(f"{'checkpoint':30}{'matched':>12}{'early':>8}{'on time':>9}"
          f"{'late':>7}{'wrong way':>11}{'median lead':>13}")
    # Every model needs its OWN control: a model that steers more often scores
    # higher by chance, so one shared baseline would flatter the twitchier one.
    rows = []
    for path in paths:
        rows.append(check(path, data_dir))
        rows.append(check(path, data_dir, shuffle=True))
    for r in rows:
        on_time = r["hit"] - r["early"] - r["late"]
        lead = "-" if r["median"] is None else f"{-r['median']:+d} frames"
        print(f"  {r['name']:28}{r['hit']}/{r['total']:<7}"
              f"{r['early']:>8}{on_time:>9}{r['late']:>7}{r['wrong']:>11}{lead:>13}")
    print("\n  matched = held the pilot's direction for "
          f"{MIN_RUN}+ consecutive frames inside the window")
    print("  median lead: positive means it committed earlier than the pilot")
    print("  rotated control = same model, same streaks, alignment destroyed: that is chance")
    print("  read the GAP between each model and its own control, not the raw match count")


if __name__ == "__main__":
    main(sys.argv[1:] or ["policy_25ep_merged.pt"])
