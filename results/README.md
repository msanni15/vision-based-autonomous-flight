# Raw training logs

The per-epoch output behind the tables in [TRAINING.md](../TRAINING.md). Kept
because a checkpoint only stores its single best epoch -- these show the whole
curve, which is how the overfitting at epoch 4-6 was spotted.

| File | What produced it |
| --- | --- |
| `training_25epoch.log` | `policy_25ep.pt` and `policy_25ep_merged.pt`, 25 epochs on all frames, plus the forward-penalty sweeps |
| `comparison_10epoch.log` | The corrected colour test, and the baseline / merged comparison at 10 epochs with `--frame-stride 2` |
| `comparison_spatial.log` | The spatial-head run and the three-way evaluation on matched validation sets |
| `pole_detector.log` | Both pole detectors rebuilt from `pole_labels/train.json` |
| `label_shift.log` | The four `--label-shift` models and their comparison. A negative result: no effect. |

Each epoch line is JSON: accuracy, balanced accuracy, majority-class accuracy,
per-class recall, and the confusion matrix.
