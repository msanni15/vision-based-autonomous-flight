# Staff-only camera baseline

From the repository root, in the course's `mae345-il` environment:

```sh
python train_policy.py
```

The script uses trials 01–38 from `il_dataset/`. The default seed holds out eight complete trials (01, 13, 14, 23, 24, 29, 36, 38), leaving 30 for training. The input is a single RGB frame resized to 72 × 128 after the course crop. The CNN predicts one of the loader's six commands. Training uses the loader's augmentation and inverse-square-root class weights with cross-entropy to reduce the effect of the forward-command majority.

Each epoch prints accuracy, mean per-class recall (balanced accuracy), per-class recall, and a confusion matrix with true classes on rows. The printed action set gives the class order. The best validation balanced accuracy selects the `staff_policy.pt` checkpoint. The checkpoint includes the model weights, preprocessing settings, command mapping, split, and validation metrics. Staff recordings and checkpoint files are kept locally by the existing Git ignore rules.

Validation measures imitation on held-out staff footage. It does not measure closed-loop flight, and the same validation split is used to select the checkpoint. For hardware evaluation, first verify live preprocessing and prediction timing with motor commands disabled.

## First run

Five CPU epochs with seed 0. The selected checkpoint was epoch 5, with 56.2% accuracy and 33.9% balanced accuracy on 2,821 validation frames. Always predicting forward gives 63.6% accuracy and 16.7% balanced accuracy on this split. Training loss decreased from 1.469 to 1.171.

| Command | Validation frames | Recall |
| --- | ---: | ---: |
| Right | 342 | 18.1% |
| Hover | 4 | 0.0% |
| Left | 180 | 28.3% |
| Forward-right | 300 | 29.0% |
| Forward | 1,794 | 70.8% |
| Forward-left | 201 | 57.2% |

The largest steering error was predicting forward on 203 of 342 pure-right frames. For the next staff-only experiment, compare image resolution and pretrained features on the same split, and review what the camera sees at the onset of missed evasive commands. These offline results do not establish flight readiness.

Reloading the selected checkpoint reproduced the validation metrics. Flight-time preprocessing matched the validation tensors on 113 reconstructed raw frames. Offline preprocessing and CPU inference took 0.80 ms median and 0.93 ms at the 95th percentile, excluding camera capture and radio communication.

## Resolution and loss comparison

All models used the same three-layer CNN, five CPU epochs, seed 0, augmentation, and 30 training and eight validation trials. Each checkpoint was selected by validation balanced accuracy. The weighted resolution comparison selected 72 × 128 for the plain cross-entropy run.

```sh
python train_policy.py --image-size 144 256 --output staff_policy_144_weighted.pt
python train_policy.py --image-size 72 128 --loss plain --output staff_policy_72_plain.pt
python evaluate_avoidance.py staff_policy.pt staff_policy_144_weighted.pt staff_policy_72_plain.pt
```

| Resolution | Loss | Epoch | Accuracy | Mean class recall | Same-side prediction at onset | Straight at onset | Opposite side at onset |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 × 128 | Weighted | 5 | 56.2% | 33.9% | 21/45 | 115/214 | 17/214 |
| 144 × 256 | Weighted | 4 | 56.5% | 32.1% | 20/45 | 120/214 | 18/214 |
| 72 × 128 | Plain | 5 | 65.5% | 27.3% | 9/45 | 171/214 | 7/214 |

Replay checks the first five frames of each logged lateral maneuver, stopping when the demonstrated direction ends or changes. Either a slide or a diagonal toward the demonstrated side counts as a match. The metric shows whether the policy steers early on expert footage. It does not measure clearance or recovery after the drone takes a different path.
