"""Score a checkpoint on held-out flights: per-class recall, direction-level
accuracy (comparable across different class sets), and a sweep of the forward
logit penalty that trades steering recall against false steers."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch, numpy as np
from collections import Counter
from dataloader import create_dataloaders
from train_policy import restore_policy

def direction(action):
    """left-ish / straight / right-ish from the action tuple -> -1, 0, +1"""
    vy = action[1]
    return 1 if vy > 0 else (-1 if vy < 0 else 0)

def evaluate(ckpt_path, data=None,
             penalties=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)):
    data = data or os.environ.get("IL_DATASET", os.path.join(ROOT, "il_dataset"))
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stats = saved["stats"]
    actions = [tuple(a) for a in stats["action_set"]]
    fwd_idx = [i for i, a in enumerate(actions) if a[0] != 0 and a[1] == 0]
    hover_idx = [i for i, a in enumerate(actions) if not any(a)]
    model = restore_policy(saved).eval()
    val_trials = saved["val_trials"]; train_trials = saved["train_trials"]

    # The validation loader has to build the SAME class set the checkpoint was
    # trained on, or its label indices will not line up with stats["action_set"].
    opts = saved.get("data_options")
    if opts is None:
        # Older checkpoints did not record this. --merge-sideways is the only
        # option that changes the class set, and it is visible in the result:
        # it removes every pure-sideways command.
        merge = not any(a[0] == 0 and a[1] != 0 for a in actions)
        opts = {"merge_sideways": merge, "trim_preroll": True}
        print(f"  (no data_options in checkpoint; inferring merge_sideways={merge})")
    # A --drop-hover checkpoint has no hover class, so the validation loader must
    # drop those frames too or its label indices will not line up with the
    # model's outputs.
    drop_hover = opts.get("drop_hover", not hover_idx)

    # frame_stride stays at 1 here whatever training used, so every model is
    # scored on all of the held-out frames and the numbers stay comparable.
    _, val = create_dataloaders(data, train_trials=train_trials, val_trials=val_trials,
                                batch_size=128, image_size=tuple(stats["image_size"]),
                                num_workers=2, normalize_states=False,
                                merge_sideways=opts["merge_sideways"],
                                trim_preroll=opts["trim_preroll"],
                                drop_hover=drop_hover)
    L, P = [], []
    with torch.inference_mode():
        for batch in val:
            logits = model(batch["observation"])
            logits[:, hover_idx] = float("-inf")          # hover is blocked in flight
            L.append(batch["action_class"]); P.append(logits)
    y = torch.cat(L).numpy(); logits = torch.cat(P)
    print(f"\n=== {ckpt_path}   val trials {val_trials}   {len(y)} frames ===")
    print(f"classes: {actions}")
    print(f"\n{'fwd penalty':>11} {'accuracy':>9} {'bal.acc':>8} "
          f"{'dir.acc':>8} {'steer recall':>13} {'false steer':>12}")
    for pen in penalties:
        adj = logits.clone()
        for i in fwd_idx: adj[:, i] -= pen
        pred = adj.argmax(1).numpy()
        acc = (pred == y).mean()
        recalls = [ (pred[y==c]==c).mean() for c in range(len(actions)) if (y==c).sum() ]
        bal = float(np.mean(recalls))
        dy = np.array([direction(actions[c]) for c in y])
        dp = np.array([direction(actions[c]) for c in pred])
        dacc = (dy == dp).mean()
        steering = dy != 0
        steer_recall = (dp[steering] == dy[steering]).mean() if steering.sum() else float("nan")
        false_steer = (dp[~steering] != 0).mean() if (~steering).sum() else float("nan")
        print(f"{pen:11.2f} {acc:9.3f} {bal:8.3f} {dacc:8.3f} {steer_recall:13.3f} {false_steer:12.3f}")
    print("\nper-class recall at penalty 0:")
    pred = logits.argmax(1).numpy()
    for c, a in enumerate(actions):
        n = (y == c).sum()
        if n: print(f"   {str(a):26} n={n:5d}  recall {(pred[y==c]==c).mean():.3f}")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        evaluate(p)
