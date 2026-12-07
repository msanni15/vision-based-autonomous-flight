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

## Sampling the start of a steering maneuver

```sh
python train_policy.py --onset-weight 3 --output staff_policy_onset.pt
python evaluate_avoidance.py staff_policy.pt staff_policy_onset.pt
```

The sampler draws with replacement and keeps the same number of training examples per epoch. It triples the sampling weight of 693 of 10,078 training frames in the first five frames of a lateral maneuver. The model, split, loss weights, resolution, augmentation, and training budget follow the original baseline. The sampling change also changes which ordinary frames repeat within an epoch.

For unintended steering, replay counts lateral predictions at the centers of 11 consecutive straight-forward commands. This measures disagreement with the pilot during steady forward motion. The logs do not label obstacle clearance.

A spot check of six missed onsets showed several situations grouped by the same metric:

- Trial 13, frame 000006 shows a near-center pole and strong camera color distortion when the pilot begins sliding left.
- Trial 24, frame 000026 starts forward-right and changes to pure right two frames later. Both commands steer toward the same side.
- Trial 29, frame 000257 shows the goal region and a three-frame diagonal correction, with no pole visible ahead.
- Trial 36, frame 000264 shows a close pole near the center-right of the frame. Trial 36, frame 000425 and trial 38, frame 000476 show the boundary net with no pole ahead.

These examples suggest separating pole avoidance from goal and boundary corrections in future replay review. They do not establish a consistent timing offset.

| Validation measure | Original checkpoint (epoch 5) | Onset sampler (epoch 4) |
| --- | ---: | ---: |
| Frame accuracy | 56.2% | 36.4% |
| Mean class recall | 33.9% | 37.0% |
| Maneuvers with early same-side steering | 21/45 | 34/45 |
| Opening frames with opposite-side steering | 17/214 | 51/214 |
| Steering during steady-forward windows | 354/1,391 (25.4%) | 947/1,391 (68.1%) |

The onset-sampled checkpoint increases early same-side steering and substantially increases opposite-side and steady-forward steering. Keep the original checkpoint as the offline baseline. This comparison uses one seed and the same validation trials for checkpoint selection and replay.

## Replay by scene

```sh
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt staff_policy_onset.pt
```

The accompanying CSV records a manual review of all 45 opening frames. A pole visibly ahead on the approach was marked as pole ahead. Scenes dominated by the goal markings or boundary net with no pole ahead were marked as goal or boundary. Peripheral poles, mixed cues, and frames with enough interference to obscure the scene were marked ambiguous. The labels describe the visible scene and do not establish pilot intent or clearance. These are exploratory groups within the existing validation split.

| Scene | Onsets | Early same-side, original | Early same-side, sampled | Opposite-side frames, original | Opposite-side frames, sampled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pole ahead | 14 | 8 | 11 | 5 | 15 |
| Goal or boundary | 15 | 6 | 10 | 8 | 25 |
| Ambiguous | 16 | 7 | 13 | 4 | 11 |

Even in scenes with a pole ahead, sampling brought more early matches and more opposite-side predictions. Either can occur during the same maneuver. Keep the original checkpoint for offline comparison. For a follow-up model experiment, a brief frame history at the same 72 × 128 resolution would test whether motion cues help distinguish a committed maneuver from a transient correction.

## Three-frame policy

```sh
python train_policy.py --frame-history --output staff_policy_history.pt
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt staff_policy_history.pt
```

The input stacks the frames four samples back, two samples back, and the current frame, in that order. The first retained frame pads any missing history at a trial start. Within each stack, all three frames use the same mirror, affine, and color augmentation, with mirroring applied to the current action label. The first convolution now takes nine input channels. The remaining layers, six commands, loss weights, resolution, trial split, and five-epoch training budget match the baseline. The comparison uses the original shuffled sampling.

Replay records the first lateral prediction in the existing five-frame window. Delay is measured from the logged pilot onset for events where the first prediction matches the pilot's side. A reversal means the model predicted both lateral directions within the same window, even if they were separated by forward predictions. Delay uses logged frame timestamps.

### Recorded timing review

I reviewed frames approximately 0.22 seconds before through 0.22 seconds after the six pole-ahead onsets where the baseline's first steering was absent or opposite. Several sequences show nearly the same obstacle geometry just before and at the command change. Trials 13 and 24 show strong interference in parts of those windows. Trial 24 also shows a three-frame diagonal command followed by straight forward. These examples do not support a common label shift.

The median gap immediately before a logged onset was 55 ms. Six of the 45 gaps exceeded 100 ms and the longest was 660 ms. The median span back four logged samples was 222 ms, with a maximum of 1.16 seconds before trial-start padding. The course recorder timestamps the loop before reading the camera and copies the command after saving the image. The recordings do not contain independent camera-exposure or radio-send timestamps, so they cannot establish actual camera-to-command latency.

### Five-epoch result

| Validation measure | Single frame | Three frames |
| --- | ---: | ---: |
| Frame accuracy | 56.2% | 53.5% |
| Mean class recall | 33.9% | 37.2% |
| First steering matches on all reviewed onsets | 20/45 | 18/45 |
| First steering opposite on all reviewed onsets | 5/45 | 8/45 |
| Pole-ahead first steering matches | 8/14 | 9/14 |
| Pole-ahead first steering opposite | 1/14 | 3/14 |
| Pole-ahead onsets without a lateral prediction | 5/14 | 2/14 |
| Pole-ahead onsets with a reversal | 0/14 | 1/14 |
| Median first-choice delay on matched pole-ahead onsets | 0 frames | 0 frames |
| Lateral predictions in steady-forward windows | 354/1,391 (25.4%) | 484/1,391 (34.8%) |

Epoch 5 selected the three-frame checkpoint. Pure-right recall rose from 18.1% to 31.9% and pure-left recall rose from 28.3% to 46.1%. The extra pole-ahead matches came with more opposite first choices and more lateral predictions in steady-forward windows. Keep the one-frame checkpoint as the offline baseline.

Reloaded checkpoint replay reproduced the saved confusion matrix, and the stacked preprocessing matched independent raw-frame preprocessing on 54 examples, including trial starts. These results use the same validation split for selection and replay, with one seed per configuration.

## Steering-direction loss

```sh
python train_policy.py --direction-loss-weight 0.25 --output staff_policy_direction.pt
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt staff_policy_direction.pt
```

The six command logits feed both the original weighted command cross-entropy and an auxiliary left, no lateral motion, or right cross-entropy. The auxiliary loss sums the model probabilities of commands sharing the sign of lateral velocity and is unweighted. The exact-command loss retains the baseline class weights. The run uses a coefficient of 0.25 for the auxiliary term, chosen before training. There are no extra model parameters, and inference still takes the highest-scoring of the six commands. The single-frame input, resolution, seed, trials, augmentation, and five-epoch budget follow the baseline.

### Five-epoch result

| Held-out replay measure | Original | Added direction loss |
| --- | ---: | ---: |
| Exact command accuracy | 56.2% | 59.5% |
| Mean command recall | 33.9% | 32.7% |
| Frame-level lateral direction accuracy | 59.4% | 62.7% |
| First steer matches the pilot with a pole ahead | 8/14 | 8/14 |
| First steer opposes the pilot with a pole ahead | 1/14 | 2/14 |
| Pole-ahead onset without a lateral prediction | 5/14 | 4/14 |
| Median first-choice delay on matched pole-ahead onsets | 0 frames | 0 frames |
| Lateral predictions in steady-forward windows | 354/1,391 (25.4%) | 249/1,391 (17.9%) |

Epoch 5 selected both checkpoints. The new loss removed 105 lateral predictions from steady-forward windows. The pool of eight correctly handled pole onsets stayed the same. The only pole-ahead first-choice change was trial 13, frame 000006, where the original gave no lateral command and the new model steered opposite the pilot. That frame shows interference. Pure-right command recall fell from 18.1% to 9.1%.

Keep the original checkpoint as the offline baseline. The next low-cost replay would choose a direction by the combined probability of its commands, then choose the highest-scoring command within that direction. Compare it with direct command selection using both existing checkpoints. If the pilot-side matches and wrong-side counts support the change, re-train the candidates with a fresh whole-trial holdout and review pole onsets there. The current results use one seed and the same validation split for checkpoint selection and replay. The recordings do not establish flight clearance.

Both saved checkpoints reloaded and reproduced their confusion matrices. The direction loss was verified against an explicit sum of command probabilities within each target direction.

## Direction-first command selection

```sh
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt staff_policy_direction.pt
python evaluate_avoidance.py --decode direction-first --review staff_onset_review.csv staff_policy.pt staff_policy_direction.pt
```

Direction-first selection uses the same lateral groups as the auxiliary loss. It adds the probabilities of commands in each group, takes the best group, then selects its highest-scoring command. Both selections use the same saved model weights and input frames. The default is direct selection of the highest-scoring command.

| Checkpoint | Selection | Pole-ahead first matches | Pole-ahead first opposite | Pole-ahead no steer | Steady-forward lateral predictions |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Direct | 8/14 | 1/14 | 5/14 | 354/1,391 (25.4%) |
| Original | Direction first | 9/14 | 2/14 | 3/14 | 451/1,391 (32.4%) |
| Direction loss | Direct | 8/14 | 2/14 | 4/14 | 249/1,391 (17.9%) |
| Direction loss | Direction first | 8/14 | 3/14 | 3/14 | 313/1,391 (22.5%) |

The median delay on matched pole-ahead first choices was zero logged frames in all four comparisons. Direction-first selection produced more lateral predictions during steady forward and more opposite first choices for both checkpoints. The original checkpoint with direct selection remains the offline baseline. The criterion for a fresh-split rerun was an increase in matched first choices with no increase in opposite first choices. Neither comparison met it. This replay measures agreement with pilots and uses the same validation footage as the earlier work.

## ImageNet transfer learning

```sh
python train_policy.py --architecture mobilenet-v3-small --pretrained --image-size 144 256 --epochs 5 --output staff_policy_mobilenet.pt
python evaluate_avoidance.py --review staff_onset_review.csv --action-review staff_action_replay_worksheet.csv staff_policy_144_weighted.pt staff_policy_mobilenet.pt
```

The MobileNetV3-Small run starts from Torchvision's ImageNet-1K weights and uses the existing staff split, weighted cross-entropy, and course preprocessing. The first epoch trains only the new six-command output layer at a learning rate of 0.001. The last three feature modules then fine-tune at 0.0001 while the output layer continues to train. The input stays wide at 144 × 256. Train and flight use the same camera crop, resize, and normalization.

The checkpoint stores the architecture and image size for both replay and the camera-only preview in `fly_policy.py`. Existing checkpoints default to the original CNN. The ImageNet download is used when starting pretrained training. Replay and preview load the trained checkpoint locally.

The action worksheet scores the predicted command as acceptable, blocked, or unknown. A command missing from both label cells is unknown, including all predictions on the row flagged as glitchy. The scorer also reports how often the model chooses straight forward when forward is explicitly blocked. This worksheet covers eight frames on the existing validation split.

### Five-epoch MobileNet result

Training used the Mac GPU with `--device mps --workers 2`. Epoch 5 selected MobileNet, and the comparison CNN uses its saved epoch 4 checkpoint from its five-epoch run. Both checkpoints use the same 144 × 256 input and eight validation flights.

| Measure | Small CNN | ImageNet MobileNetV3-Small |
| --- | ---: | ---: |
| Exact command accuracy | 56.5% | 59.2% |
| Mean command recall | 32.1% | 36.9% |
| First steer matches pilot on pole-ahead clips | 8/14 | 10/14 |
| First steer opposes pilot on pole-ahead clips | 1/14 | 2/14 |
| Explicitly acceptable worksheet predictions | 5/8 | 1/8 |
| Explicitly blocked worksheet predictions | 1/8 | 1/8 |
| Unknown worksheet predictions | 2/8 | 6/8 |
| Went forward where forward was labeled blocked | 1/3 | 1/3 |
| CPU preprocessing, marker check, and inference, p95 | 2.1 ms | 22.3 ms |

MobileNet made more first steering matches and one extra opposite first choice. On the worksheet it still went forward on the same blocked row, trial 13 frame 154. Six MobileNet choices were outside the manually marked command sets. Leave these unknown until the clips establish whether the alternatives have clearance. The small CNN remains the comparison for flight-preview work.

Training loss fell from 1.370 to 0.839, and the final epoch had the strongest mean recall of the run. A longer fine-tune is worth comparing on a fresh whole-flight validation split, with a larger action review focused on blocked approaches. Both models reloaded on CPU and reproduced their saved confusion matrices. The timing used reconstructed receiver frames and excludes live camera capture and radio communication.
