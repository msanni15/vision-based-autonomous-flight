# Original-set camera baseline

From the repository root, in the `crazyflie-il` environment:

```sh
python train_policy.py
```

The script uses trials 01–38 from `il_dataset/`. The default seed holds out eight complete trials (01, 13, 14, 23, 24, 29, 36, 38), leaving 30 for training. The input is a single RGB frame resized to 72 × 128 after the project crop. The CNN predicts one of the loader's six commands. Training uses the loader's augmentation and inverse-square-root class weights with cross-entropy to reduce the effect of the forward-command majority.

Each epoch prints accuracy, mean per-class recall (balanced accuracy), per-class recall, and a confusion matrix with true classes on rows. The printed action set gives the class order. The best validation balanced accuracy selects the `staff_policy.pt` checkpoint. The checkpoint includes the model weights, preprocessing settings, command mapping, split, and validation metrics. Original recordings and checkpoint files are kept locally by the existing Git ignore rules.

Validation measures imitation on held-out original footage. It does not measure closed-loop flight, and the same validation split is used to select the checkpoint. For hardware evaluation, first verify live preprocessing and prediction timing with motor commands disabled.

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

The largest steering error was predicting forward on 203 of 342 pure-right frames. For the next original-set experiment, compare image resolution and pretrained features on the same split, and review what the camera sees at the onset of missed evasive commands. These offline results do not establish flight readiness.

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

The median gap immediately before a logged onset was 55 ms. Six of the 45 gaps exceeded 100 ms and the longest was 660 ms. The median span back four logged samples was 222 ms, with a maximum of 1.16 seconds before trial-start padding. The project recorder timestamps the loop before reading the camera and copies the command after saving the image. The recordings do not contain independent camera-exposure or radio-send timestamps, so they cannot establish actual camera-to-command latency.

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

The MobileNetV3-Small run starts from Torchvision's ImageNet-1K weights and uses the existing original split, weighted cross-entropy, and project preprocessing. The first epoch trains only the new six-command output layer at a learning rate of 0.001. The last three feature modules then fine-tune at 0.0001 while the output layer continues to train. The input stays wide at 144 × 256. Train and flight use the same camera crop, resize, and normalization.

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

---

# Our own demonstrations and the 87-flight dataset

Everything above this line was measured on the 38 original flights with eight held out. Everything below uses the dataset after our own flights were added, and a different, harder validation split. Numbers across the line are not comparable.

## Our own demonstrations

The dataset grew from the 38 original flights to **87 flights** by adding our own recordings. Trials 39–65 are the first 27 we flew, on a pink pole layout. Trials 66–87 are 22 of the next 23, on a layout that mixes pink and blue poles in the same course. One recording was dropped: `trial_33` of the raw folder ran 288 frames over 15.7 s with a forward extent of 0.00 m, so it carries no steering information at all. `tools/dud.py` finds flights like it.

Both batches record at `crop_top=110`, matching every original flight, and `audit_demonstrations.py` reports no missing images. The second batch is noticeably cleaner than the first, because we fixed a habit between them:

| Measure | Original 1–38 | Ours 39–65 | Ours 66–87 |
| --- | ---: | ---: | ---: |
| Pre-roll frames (sideways before any forward command) | 2.0% | 4.4% | 0.7% |
| Pure sideways frames | — | 8.9% | 1.1% |
| Forward extent, median | 3.09 m | 2.77 m | 2.97 m |
| Hover frames | — | 1.0% | 2.8% |
| Timing gaps over 100 ms | 44 | — | 2 |

Pre-roll is the first second or two of some flights where the pilot slides sideways to line up before pressing forward. Those frames teach the policy to answer a centered view with a sideways command, which is exactly the behavior we do not want in the air. Rather than delete the flights, `train_policy.py --trim-preroll` drops the leading pure-sideways frames at load time, so the rest of each flight still counts.

### What the demonstrations still do not cover

`tools/coverage.py` measures where the demonstrations actually went:

| Measure | Original 1–38 | Ours 39–65 | Ours 66–87 | All 87 |
| --- | ---: | ---: | ---: | ---: |
| Lateral position, 5th–95th percentile | −0.69 to +0.53 m | −0.69 to +0.63 m | −0.79 to +0.34 m | −0.70 to +0.50 m |
| Frames beyond \|y\| > 0.6 m | 11.4% | 13.4% | 9.0% | 11.4% |
| Start offset, median | 0.06 m | 0.05 m | 0.09 m | 0.06 m |
| Flights starting off-center by over 0.3 m | 2/38 | 5/27 | 0/22 | **7/87** |
| Centerline crossings, median | 0 | 0 | 1 | **0** |
| Flights that never cross the centerline | 22/38 | 14/27 | 11/22 | **47/87** |
| Forward extent, median | 3.09 m | 2.77 m | 2.97 m | 2.98 m |

A crossing counts only when the drone commits past ±0.08 m on the far side, so jitter around the centerline is not counted.

The last two rows are the important ones. **47 of 87 flights never cross the centerline at all**, and only 7 of 87 start off-center by more than 0.3 m. Over half the dataset picks a side at the start and holds it to the end. Nobody threads a gap between two poles, and almost nobody begins from an off-center position. That is a **data coverage** gap, not a labeling problem: the policy cannot learn a maneuver that appears nowhere in the demonstrations, and the first time the drone finds itself off-center it will be in a state the training data never showed it. That is **distribution shift** in its plainest form.

The fix is new demonstrations rather than new code: layouts that force a pass through the middle, and starts deliberately offset to the left and right of the course.

### Where the steering actually comes from

`tools/strategy.py` cross-references `staff_onset_review.csv`, which labels what was visible at each moment the pilot began steering:

| Scene at steering onset | Count |
| --- | ---: |
| Ambiguous | 16 |
| Goal or boundary | 15 |
| Pole ahead | 14 |

Only about a third of all steering is obstacle avoidance. Another third is the pilot aiming at the goal or pulling away from the edge of the room — behavior that `landing_marker.py` already handles geometrically, without the network. This argues for scoring the policy on avoidance and letting the geometric code own the goal, instead of asking one network to learn both from the same six labels.

### Pilot and hardware bias

Antonia reported pressing right repeatedly to stop the drone drifting left. `tools/drift.py` and `tools/taps.py` checked whether that left a mark in the data:

| Measure | Original | Ours |
| --- | ---: | ---: |
| Mean lateral velocity achieved by a right command | −0.146 m/s | −0.115 m/s |
| Mean lateral velocity achieved by a left command | +0.137 m/s | +0.126 m/s |
| Mean lateral velocity during steady forward flight | — | −0.005 m/s |
| Left / right command share | — | 52.7 / 47.3 |
| Steer ratio | 0.81 | 0.98 |
| Single-frame right taps | 12 (0.24%) | 36 (1.25%) |

There is no net drift to correct: lateral velocity during steady forward flight is −0.005 m/s, effectively zero. The 36 short right taps follow motion already heading the same way, so they are the pilot re-pressing a key rather than fighting a pull. `tools/tilt.py` found roll of −0.07° and pitch of −0.16°, and `tools/camtilt.py` estimated camera-mount tilt at 0.0° median from the images themselves, against +1.0° for the original flights. Our demonstrations are better balanced than the original's, and nothing here needs correcting in software. If the drone does pull left in the air, that is a bench problem — trim and propellers — not a dataset problem.

### A relabel we measured and rejected

One proposal was to relabel frames where the pilot released forward for a frame or two mid-maneuver, filling the gap so the sequence reads as continuous forward motion. `tools/gapmeasure.py` measured the reach first: at a gap of 2 frames it would rewrite 25 labels (0.32% of the dataset) and at 3 frames, 73 (0.94%). Too small to move any metric, so the patch was dropped. Measuring the blast radius before writing the code took less time than the code would have.

## Changes to the training code

### Trial selection is no longer hardcoded

`train_policy.py` used to contain a hardcoded list of trials 1–38 and raised `SystemExit` if any of them was missing. It also silently ignored every trial numbered above 38, so adding our own flights to `il_dataset/` had no effect at all. That block is gone. The script now scans the dataset for what is actually present and accepts:

```sh
--trials 1-87          # which flights to use
--val-trials 39-87     # which to hold out, as whole flights
```

Validation splits by whole flight, never by frame. Frames 50 ms apart are nearly identical, so a frame-level split lets the model see almost every validation image during training and reports an accuracy that means nothing.

### Hover is masked at flight time

The dataset contains an all-zero command, hover. A policy that predicts hover in the air simply stops, which scores zero course coverage. `fly_policy.py` now finds every all-zero entry in the checkpoint's action set, sets its logit to `-inf` before the argmax, and prints a notice at startup so the masking is never silent. `--allow-hover` turns it off for debugging.

### Stronger color augmentation

Evaluation includes one flight with a different pole color, so the policy must not key on hue. `--color-aug strong` replaces the project jitter with `ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5)` plus `RandomGrayscale(p=0.2)`. A full hue rotation makes pole color meaningless and forces the network onto shape and position.

It costs about **5× the training time per epoch** — roughly 70 s against 15 s on this laptop at `--frame-stride 2`. The cost is CPU-side image transformation, not GPU work.

### Frame stride

`--frame-stride N` keeps every Nth frame. At 20 Hz, consecutive frames are nearly duplicates, so `--frame-stride 2` halves the epoch time while losing little information. Use it for comparisons and drop it for the final model.

### Merging the sideways commands

`tools/coverage.py` found 2,682 frames across the 87 flights, **9.9% of all flight time**, where the command was pure sideways with no forward component. That is about 26.8 m of travel the drone never made, and in evaluation coverage along X is the score.

The share falls sharply across the three batches — 14.9% of original frames, 8.9% of trials 39–65, and 1.0% of trials 66–87 — because we stopped sidestepping between batches. The merge therefore matters most for the original flights, which are still 47% of the dataset.

`--merge-sideways` relabels `[0, ±0.2]` as `[0.2, ±0.2]`, turning six classes into four. Sidestepping becomes a diagonal, so the drone keeps moving down the course while avoiding. The diagonal classes grow from 13.1% to 18.5% and 11.7% to 16.4%, which also makes the class weighting less extreme.

### A spatial head

This is the one architectural change. MobileNetV3-Small ends with global average pooling, which collapses the whole feature map to one number per channel. That throws away **where** in the image something is — and for steering, position is the entire signal. A pole on the left and a pole on the right produce nearly the same pooled vector but demand opposite commands.

`--architecture mobilenet-v3-small-spatial` keeps the horizontal axis:

```python
class ColumnHead(nn.Module):
    def __init__(self, channels, num_actions, width=64, columns=8):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv1d(channels, width, 3, padding=1), nn.Hardswish())
        self.pool = nn.AdaptiveAvgPool1d(columns)
        self.out = nn.Linear(width * columns, num_actions)

    def forward(self, features):          # [B, C, H, W]
        profile = features.mean(dim=2)    # average rows only -> [B, C, W]
        return self.out(self.pool(self.reduce(profile)).flatten(1))
```

It averages over image rows but not columns, leaving a horizontal profile of the scene, then pools that to 8 columns and reads off a command. The network sees obstacle-on-the-left as a different input from obstacle-on-the-right. It exposes `.features` and `.classifier` so the existing freeze-then-finetune schedule and optimizer work unchanged.

### A bug that voided the first color test

The first course-versus-strong comparison returned **byte-identical** metrics for both runs: accuracy 0.509, balanced accuracy 0.337, same best epoch. The cause was in `dataloader.py`, where the dataset built its transform as `_image_transform(self.image_size, augment)` and dropped the `color_aug` argument, so every run used the project jitter regardless of the flag.

Two consequences are worth recording. The first comparison was void, and its "strong wins" conclusion meant nothing. And `policy_all.pt` was trained with **course** augmentation despite its label.

The fix passes the argument through, and four checks confirm it:

- course and strong now differ under the same seed, mean absolute pixel difference 0.8482
- course and course are identical under the same seed
- the no-augment validation path is identical whichever flag is set

The lesson is the one worth keeping: when an A/B test returns identical numbers, suspect the harness before believing the result.

## Whole-flight comparison on 87 trials

All runs below use ImageNet MobileNetV3-Small at 144 × 256, `--trim-preroll`, `--frame-stride 2`, 10 epochs, with 18 whole flights held out. The held-out set mixes original blue flights with our pink and mixed-color ones, so it is considerably harder than the eight original flights used for every earlier number in this file. Figures from different splits are not comparable.

### Choosing the color augmentation

Trained on original flights 1–38 and validated on all 49 of ours, this isolates transfer from blue poles to pink and mixed ones.

| Augmentation | Accuracy | Balanced accuracy | Seconds per epoch |
| --- | ---: | ---: | ---: |
| course | 0.505 | **0.283** | 15 |
| strong | 0.505 | 0.234 | 70 |

Default (`course`) augmentation wins, and the margin is not small. A full hue rotation destroys pole color, which turns out to carry real signal rather than being a shortcut to suppress, and it costs about five times the training time to do it. All later runs use course augmentation.

This reverses the earlier result in this repo's history. That earlier comparison was invalid: a dropped argument meant both arms ran course augmentation, so the two runs returned identical metrics and the "strong wins" reading was noise.

### The three candidates

Direction accuracy — did the policy pick left, straight, or right correctly — is the column to read. Plain accuracy and balanced accuracy both depend on the class count, so they cannot compare a six-class model against a four-class one. Figures at forward penalty 0.

| Model | Classes | Accuracy | Balanced acc. | **Direction acc.** | Steer recall | False steer | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cmp_baseline.pt` | 6 | 0.605 | 0.373 | **0.649** | 0.515 | 0.277 | 9 |
| `cmp_merged.pt` | 4 | 0.633 | 0.416 | 0.642 | 0.464 | 0.259 | 7 |
| `cmp_spatial.pt` | 6 | 0.577 | 0.364 | 0.623 | 0.549 | 0.336 | 3 |

**Always flying straight scores 0.643 on this split** — 3,730 of 5,798 held-out frames carry no lateral command. Read against that line, the honest summary is that none of the three policies has learned to steer. The baseline beats a brick by 0.006, the merged model ties it, and the spatial head loses to it.

### The spatial head did not work

The reasoning behind it still looks right: MobileNet's global average pooling collapses the feature map to one number per channel, discarding where in the frame an obstacle sits, which is the whole signal for steering. The measurement does not support it.

| Class | Baseline | Spatial head |
| --- | ---: | ---: |
| forward-right | 0.470 | **0.548** |
| forward-left | 0.502 | **0.570** |
| forward | **0.725** | 0.668 |
| slide-right | **0.324** | 0.247 |
| slide-left | **0.216** | 0.153 |

The two diagonal classes improved by exactly the predicted mechanism, and everything else got worse. The fair comparison holds the false-steer rate fixed, because the penalty sweep can buy steering recall at will: at a false-steer rate of about 0.337, the baseline reaches 0.563 steering recall against the spatial head's 0.549. The baseline is better at equal cost.

One detail argues against discarding the idea. The spatial head peaked at **epoch 3** and degraded over the remaining seven, while the baseline was still improving at epoch 10. The head adds a `Linear(512, 6)` over 8 columns on roughly 20,000 training frames, so overfitting is the more likely explanation than a wrong inductive bias. If it is revisited, fewer columns, dropout before the output, or weight decay on the head are the things to try — not a larger head.

### What this says about where to work

Architecture is not the bottleneck. Three different heads all land within 0.03 of flying straight, which is the signature of a dataset that does not contain the behavior being asked for. `tools/coverage.py` locates it precisely: across all 87 flights the median number of centerline crossings is **zero**, and almost no flight starts off-center. The policy is being asked to learn gap-threading and recovery from demonstrations that contain neither.

The ranked next steps are therefore about data, not models:

1. **Record forced-middle layouts.** Place poles so the only route through is between them. This is the single missing behavior.
2. **Record off-center starts**, deliberately offset left and right, so the policy has seen the states it will actually drift into — the direct remedy for distribution shift.
3. **Train the winner for longer.** Every model here stopped at 10 epochs with `--frame-stride 2`, and the baseline was still improving when it ran out. Drop the stride and give it 25–30 epochs before judging it.
4. **Then DAgger.** Fly the policy, record the pilot's corrections in the states it actually reaches, and retrain. This is the textbook fix for the coverage gap, and it needs the drone flying first.

### Inference latency

Measured on CPU, single frame, 60 runs after warmup. The control loop runs at 20 Hz, so the budget is 50 ms.

| Model | Median | p95 |
| --- | ---: | ---: |
| `policy_all.pt` | 28.2 ms | 31.2 ms |
| `cmp_baseline.pt` | 28.2 ms | 28.4 ms |
| `cmp_merged.pt` | 27.9 ms | 28.5 ms |
| `cmp_spatial.pt` | 27.3 ms | 27.5 ms |

All four fit, with room for capture and radio. The spatial head is marginally the fastest, since it replaces the pooled classifier with a narrower one. Latency is not a reason to choose between them.

## Longer training does not help

The 10-epoch comparison above used `--frame-stride 2`, and the baseline's best
epoch was 9 of 10, which looked like a model still improving. It was not. Re-run
on every frame with a 25-epoch budget:

| Model | Epochs | Frames | Best epoch | Accuracy | Balanced acc. |
| --- | ---: | --- | ---: | ---: | ---: |
| 6-class | 10 | every 2nd | 9 | 0.593 | 0.409 |
| 6-class | 25 | all | **6** | 0.600 | 0.391 |
| merged | 10 | every 2nd | 7 | 0.621 | 0.470 |
| merged | 25 | all | **4** | 0.641 | **0.486** |

Both peak at epoch 4–6 and overfit for the remaining twenty. The two settings
agree once you count gradient steps instead of epochs: halving the frames per
epoch halves the steps per epoch, so 10 strided epochs is about 5 full ones, and
that is where both peak. The apparent "still improving at epoch 10" was an
artifact of the stride.

**Train for about 6 epochs on full frames.** Anything beyond that is spent
memorising. `train_policy.py` only writes the checkpoint when balanced accuracy
sets a new best, so a longer run wastes time but never produces a worse file.

## Recovering the pole detector

The trained detector weights were gitignored and lost with the machine that made
them. They were rebuilt from `pole_labels/train.json`, which was committed --
28 annotations over 11 images:

```sh
python image_pole_detector.py --steps 1600 --output pole_detector_1600.pt
python tools/eval_detector.py pole_detector_1600.pt
```

Scored on the 5 held-out images in `pole_labels/validation.json`:

| Detector | Normal | Hue +60° | Hue +120° |
| --- | ---: | ---: | ---: |
| `pole_detector_1600.pt` | **10/14 (+3)** | 10/14 (+4) | 10/14 (+5) |
| `pole_detector_recolor_1600.pt` | 11/14 (+8) | 10/14 (+9) | 10/14 (+7) |

Matched labelled poles, with spurious detections in brackets. This reproduces
the 11-of-14 figure in [CLEARANCE_RESULTS.md](CLEARANCE_RESULTS.md), so the
recovery is faithful.

Use the plain one. It matches one fewer pole but raises a third as many false
alarms, and for a proximity gate a false pole means stopping for nothing.

`--recolor-aug` turned out to be pointless here, which is worth recording so
nobody tries it again: the plain detector scores 10/14 at every hue shift,
completely flat, because it converts to grayscale before doing anything. It is
already colour-blind. Varying the hue and then discarding colour only adds noise
to training. The evaluation flight with differently coloured poles needs no
special handling for this detector.

This says nothing about the policy. `policy_25ep_merged.pt` takes colour input
and has only ever seen blue poles (original trials) and pink ones (ours). A green
or orange course in evaluation is genuinely new input to it, and the grayscale
result above does not transfer. The fix is demonstrations, not augmentation:
wrap a few poles in coloured paper and record about ten.

## Choosing the command at flight time

Three options in `fly_policy.py`, all off by default, none of which change the
network. They change what is done with its output.

| Flag | What it does |
| --- | --- |
| `--forward-penalty P` | Subtracts P from the straight-ahead logits. Going straight is the majority class so the model under-steers; this trades a higher false-steer rate for catching more real turns. Sweep it with `tools/recall_tools.py` and read the value off the table. |
| `--smooth N` | Majority vote over the last N decisions, breaking ties toward the newest. Stops the command flickering left/right on a borderline view. At N=5 a sustained turn takes 3 frames (0.15 s) to win the vote, about 3 cm of travel. |
| `--max-sideways N` | Allows at most N consecutive frames of sliding sideways without advancing, then forces the matching forward diagonal. Keeps the policy able to stop short of a pole without letting it stall at zero progress, which is a real failure: `trial_33` of our own recordings ran 15.7 s and covered 0.00 m. |

The smoothing window and the sideways counter both reset whenever the video
drops out, so stale votes from before a signal gap cannot decide the first
command after it.

### Sliding sideways is not pole avoidance

`--max-sideways` was built on the assumption that a pure sideways command means
the pilot stopping short of a pole. Cross-referencing `staff_onset_review.csv`,
which labels what was visible at each steering onset, says otherwise:

| Scene at onset | Onsets | A pure slide appears within 1 s |
| --- | ---: | ---: |
| `goal_or_boundary` | 15 | **107%** |
| `pole_ahead` | 14 | 57% |
| `ambiguous` | 16 | 50% |

Sliding is most associated with the goal and the room's edges -- lining up --
and least with a pole ahead. Over 100% means more than one slide per onset.

So the sideways class mostly encodes goal-seeking, which `landing_marker.py`
already handles geometrically without the network. The argument that six classes
are worth keeping because they let the policy stop before a pole is much weaker
than it looks. The sample is small (45 onsets, and onsets rather than every
slide), but it is the only evidence available.

The better lever for not colliding is steering *earlier*, not stopping later,
which is what `--forward-penalty` buys.

## The two candidates to fly

Both trained on all 87 trials, all frames, course augmentation, `--trim-preroll`,
scored on the same 18 held-out whole flights. At forward penalty 0:

| Model | Classes | Accuracy | **Direction acc.** | Steer recall | False steer |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy_25ep.pt` | 6 | 0.614 | 0.656 | 0.487 | 0.250 |
| `policy_25ep_merged.pt` | 4 (3 in flight) | **0.650** | **0.660** | **0.497** | 0.250 |

Always flying straight scores **0.643**. Both beat it, by 0.013 and 0.017.

The merged model is now better on every measure, where at 10 epochs the two were
tied. It is the one to fly. In the air it has exactly three commands, because
hover is masked: forward-left, forward, forward-right. Every one of them
advances, so it cannot stall.

### Picking the forward penalty

`tools/recall_tools.py` sweeps it. For `policy_25ep_merged.pt`:

| Penalty | Direction acc. | Steer recall | False steer |
| ---: | ---: | ---: | ---: |
| 0.00 | **0.660** | 0.497 | 0.250 |
| 0.25 | 0.642 | 0.546 | 0.305 |
| 0.50 | 0.615 | 0.580 | 0.366 |
| 1.00 | 0.547 | 0.634 | 0.501 |

Direction accuracy falls as the penalty rises, so on the offline score, zero
wins. That is not the right reading for evaluation. The score is distance along X
before a collision, with no time limit, so the two errors cost very differently:
a missed turn ends the run, while an extra turn on a merged model is still a
forward diagonal that keeps making progress.

Start at **0.25**: it catches 55% of real turns against 50%, and its extra
steers all still advance. Raise it if the drone clips poles, lower it if it
wanders. This is a dial to tune in flight, not from this table.

### The ceiling is still the data

Three heads, two class sets, two training budgets, and everything lands within
0.02 of flying straight. Nothing in the modelling has moved it. 47 of 87
flights never cross the centreline and only 7 start off-centre, so the policy is
being asked for a manoeuvre its training data does not contain. Forced-middle
layouts, off-centre starts, and DAgger rounds with `fly_dagger.py` are where the
next real gain is.

## First flights, 16 December

The drone flew the course under policy control for the first time. Twenty
flights were recorded and are now `il_dataset/trial_88` through `trial_107`.
Seven earlier flights that evening were flown blind.

### Seven flights on analog static

The Skydroid receiver was delivering frames, at 640x480, at a good rate, with
no video signal in them -- the black-and-white noise an analog receiver shows
when it is not locked to a transmitter. Nobody noticed for seven flights,
because everything *looked* right: the drone took off, flew, and landed near
the goal.

What gave it away was colour saturation in the recorded frames:

| | brightness | saturation |
| --- | ---: | ---: |
| `trial_01` .. `trial_08` (blind) | 27 - 37 | **0.0** |
| a real frame of the course | 136 | 69 |

Saturation 0.0 means every pixel is grey. There was no image.

It explained everything that had been puzzling us. Across those flights the
policy chose forward-right 338 times and forward-left once, which looked like a
left/right bias or a mirrored feed; it is simply what a network outputs when
every input is the same meaningless noise. It explained why the drone passed
close to obstacles, and why the white-square landing marker never fired.

**`preflight.py` passed it.** The check verified that frames were *arriving*,
never that they contained a picture. That is a real hole, it cost most of a
session, and it is the most useful thing we learned all evening: a green check
that cannot fail for the reason you care about is worse than no check.

**Now fixed.** `preflight.py` measures colour saturation over five frames and
fails below 10. Static reads 0.0; the course reads 55-64 on recorded frames
from both pilot demos and DAgger flights, so the margin is wide. The old
liveness test could not catch this -- static is neither frozen nor uniform, it
is noisy and changes every frame, so it passed both checks.

`fly_dagger.py` now also records the checkpoint, forward penalty, smoothing and
limits into each trial's `metadata.json` under `policy`. Trials 88-107 were
recorded before this, so which model flew them is not recoverable.

### Two other things were wrong at the same time

**macOS Low Power Mode** was throttling inference to 31.8 ms, and the control
loop was running at **15.7 Hz instead of the designed 20**. Every command was
held 64 ms instead of 50, so every decision landed a quarter-second late. With
Low Power Mode off and the laptop on mains, inference is **20.8 ms** and the
loop runs at 20 Hz.

**`pynput` was receiving no keys**, because the terminal lacked macOS Input
Monitoring permission. It fails silently. This meant there was no working
emergency stop and no way to take over, which is why the first flights all
record `0 corrections`.

### It reads the scene

The clearest evidence is the left/right balance, before and after:

| | forward-left | forward-right |
| --- | ---: | ---: |
| 7 flights on static | **0** | 338 |
| 12 flights with video | **923** | 872 |

A model emitting a fixed bias cannot produce different left/right ratios on
different flights. With a picture it does, and the ratio tracks where the poles
actually are.

### The penalty that flew best was not the one the sweep picked

`tools/recall_tools.py` picked `--forward-penalty 0.25` from recorded footage.
In the air, **0.35** flew better. Worth remembering when quoting offline sweeps.

### The trajectory oscillates

From `trial_24`, using the drone's own logged position:

```
 0.0s  x 0.07  y -0.09     2.0s  x 0.48  y -0.17   holding right
 3.5s  x 0.82  y +0.01     4.5s  x 1.04  y +0.17   crossed, peak left
 7.0s  x 1.59  y -0.03     8.0s  x 1.81  y -0.18   crossed, peak right
 9.0s  x 2.03  y +0.03    14.5s  x 3.11  y +0.43   crossed again
```

**Four centreline crossings in 15 seconds**, amplitude about +/-0.2 m, period
roughly 4 seconds. It dodges, overshoots, dodges back, overshoots again.

`--smooth` cannot fix this. The majority vote spans 3 frames -- **0.15 s** --
against a **4-second** oscillation. It operates 27x faster than the problem and
is invisible to it. The levers are the forward penalty and the demonstrations,
not smoothing.

### Pilot corrections: what the keys actually do

`Override.command()` **replaces** the command rather than adding to it. Holding
only `a` gives `(0.0, 0.2, 0, 0)` -- forward velocity drops to zero. The drone
does not stop dead, because it coasts: measured over 55 correction frames in
`trial_19`, commanded `vx` was 0 on all of them while actual `vx` was
**+0.111 m/s**, against +0.178 under policy control.

So a correction intended as "forward *and* left" was commanded as "stop and
left" and flown as "half speed and left". `--merge-sideways` relabels it
forward-left, which is closer to both the intent and the physics than the raw
label -- so merging is right for this data, not wrong.

**Hold `w` together with `a` or `d`.** That records what you mean.

## Retraining on the 20 new flights: four runs

Validation for all four is the original 18 held-out flights **plus 4 of the new
ones** (89, 93, 101, 106), so the metric can see the new behaviour. These
numbers are therefore **not** comparable to the 0.660 figures elsewhere in this
document, which use the 18-flight split.

| Run | What it tested | acc | bal | straight | fwd-R | fwd-L |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OLD | pre-flight-session model, 18-trial split | 0.641 | 0.486 | 0.734 | 0.492 | 0.488 |
| **A** | control, all 107 trials | **0.668** | 0.520 | 0.752 | 0.531 | 0.553 |
| **B2** | only the 9 flights with corrections | 0.619 | **0.393** | 0.850 | **0.307** | **0.184** |
| **C** | `--onset-weight 3` | 0.640 | **0.524** | 0.673 | **0.630** | 0.562 |
| | *always-straight on this split* | *0.615* | | | | |

### Two predictions that did not survive

**"The new data is 97.6% the policy imitating itself, so dropping the flights
with no corrections will help."** It did the opposite. **B2 is the worst model
of the five**, with forward-left recall collapsing to 0.184, and it peaked at
epoch 2 -- what a model does when it runs out of data. Those flights are real
images of the course under current conditions, and the model needs them
whatever the labels came from. **Train on all the DAgger flights, not just the
corrected ones.**

**"`--onset-weight 3` is the biggest movement we have seen."** Overstated: that
compared A's epoch 4 against C's epoch 3 rather than the saved checkpoints. On
the checkpoints, balanced accuracy is effectively tied (0.520 vs 0.524). C's
real advantage is **forward-right recall, 0.630 against 0.531** -- which is a
genuine gain on catching turns, and the reason to prefer it for pole avoidance,
but not a transformation.

### The onset weighting bought nothing the penalty dial does not

Sweeping both models over the forward penalty makes the comparison clear:

| penalty | A dir.acc | A recall | A false | C dir.acc | C recall | C false |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | **0.683** | 0.542 | **0.233** | 0.650 | 0.600 | 0.320 |
| 0.25 | 0.668 | 0.571 | 0.274 | 0.634 | 0.651 | 0.376 |
| 0.50 | 0.648 | 0.599 | 0.322 | 0.603 | 0.687 | 0.447 |
| 1.00 | 0.595 | 0.647 | 0.437 | 0.528 | 0.736 | 0.596 |

Read it at matched false-steer rather than down the columns:

- **A at penalty 0.50**: dir 0.648, steer recall 0.599, false steer 0.322
- **C at penalty 0.00**: dir 0.650, steer recall 0.600, false steer 0.320

They are the same point. `--onset-weight 3` did not make a better model -- it
made **the same model pre-shifted along the same trade-off curve**, which is
precisely what `--forward-penalty` already does with a flag at flight time.

A is the better choice because it covers more of the curve. It can reach a
false-steer rate of 0.233 at dir.acc 0.683; C cannot get below 0.320 at any
penalty, because the onset weighting is baked into the weights and cannot be
dialled back without retraining.

**Fly `run_a_control.pt` and tune `--forward-penalty` in the air.** That is one
flag between flights instead of a six-minute retrain.

### `--frame-history` could not be tested

`train_policy.py: error: MobileNetV3-Small takes a single RGB frame`. Frame
stacking requires `--architecture small-cnn`, which has no ImageNet
pretraining, so a frame-history model is not comparable to anything here.
Testing it properly needs two runs -- `small-cnn` with and without history --
to separate the effect from the architecture change.


## Shifting the labels to cover reaction time: tried, no effect

The idea: a pilot cannot press a key until after seeing the pole, so the frames
just before each turn already show the obstacle while still carrying a
`forward` label. The policy is taught "pole ahead -> go straight" at exactly the
moment it should steer. Label each frame with the command from N frames later
and it should learn to turn when the pole appears.

The premise holds. Running `pole_detector_1600.pt` backwards from each steering
onset in the held-out original flights, a tall pole was already visible a median of
**12 frames (0.60 s)** before the key press, with 22 of 29 onsets having 8 or
more frames of lead. (Visible is not the same as needing avoidance -- a pole can
sit in view well before it must be dodged -- so this argues for a small shift,
not a large one.)

`--label-shift N` is in `dataloader.py` and `train_policy.py`. Validation labels
are never shifted, whatever the model was trained with; scoring a model against
its own assumption would make every shift look like a win.

Four models, merged classes, 6 epochs each:

| Shift | Direction acc. | Steer recall | False steer | Onsets matched |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.660 | 0.497 | 0.250 | 57/106 |
| 2 | **0.669** | 0.459 | **0.214** | 52/106 |
| 4 | 0.659 | 0.477 | 0.240 | 55/106 |
| 6 | 0.652 | 0.444 | 0.233 | 48/106 |

**No effect.** 57, 55, 52 and 48 out of 106 are all within about ±5 of each
other, which is ordinary variation at this sample size; the right reading is
"the shift does not help", not "shift 0 wins". The mechanism does work -- the
median lead over the pilot rises cleanly with the shift, +6, +7, +9, +10 -- it
simply buys nothing. Keep `policy_25ep_merged.pt`.

`--label-shift` stays in the code so the idea is recorded as tested rather than
untried.

### The measurement was harder to get right than the experiment

Three versions of `tools/onset_check.py` were needed, and the first two would
have produced confident nonsense. Worth recording, because the same trap caught
the colour-augmentation test earlier in this file.

**Version 1** counted a match if any single frame in the window pointed the
pilot's way. At a 25% false-steer rate, a 16-frame window catches one by chance
roughly three times in four -- and it scored 76/106, almost exactly chance. It
was measuring coincidence. Fixed by requiring 3 consecutive frames.

**Version 2** added a shuffled control, which reported chance at 9/106 and made
the model look six times better than noise. But a full permutation breaks up the
prediction streaks, and since a match needs 3 consecutive frames, that
understates chance badly. Fixed by rotating each flight's predictions by a
random offset instead, which keeps the model's real steering rate *and* its
streaks and destroys only the alignment to the pilot's turns.

**Version 3** gives every model its own control, because a model that steers
more often scores higher by chance and one shared baseline flatters the
twitchier one.

With the honest control, at a window of 10 frames before to 15 after:

| Model | Matched | Its own chance | Gap |
| --- | ---: | ---: | ---: |
| `policy_25ep_merged.pt` | 66/106 | 46/106 | +20 |
| `shift_4.pt` | 62/106 | 40/106 | +22 |

On raw counts the unshifted model looks better; on the gap above its own chance
level the shifted one is marginally ahead. Both differences are noise, but the
reversal is the reason per-model controls matter.

**What this costs in confidence.** Chance scores 43% here, so the metric is far
blunter than it first appeared. It separates a real model from noise, but it
cannot reliably rank models a few points apart -- which is what it was built
for. An earlier claim in this project, that the policy already commits a median
of 6 frames before the pilot, does **not** survive: the rotated control shows
the same +7 lead, so that figure was an artifact of the window.

Two further limits on the onset numbers, both measured:

- The window now extends 15 frames (0.75 s) past the onset. At the original 5
  frames a model turning 0.3 s late scored the same as one that never turned,
  which hid the difference between *late* and *never*.
- **Not every onset is a pole.** Of the 45 validation onsets carrying a scene
  label in `staff_onset_review.csv`, only **14 are `pole_ahead`** (31%); the
  rest are goal-or-boundary or ambiguous. Missing those does not cause a
  collision, so the count of dangerous misses is roughly a third of the raw
  miss count. 59% of validation onsets come from our own flights, which have no
  scene labels at all -- labelling those is the obvious way to sharpen this.


## 20 December: red poles, and the model that cannot remember

### 23 red-pole trials added

`il_dataset` grew from 129 to **152 trials** (`trial_130`-`trial_152`, 6,695
frames), raising it to 45,906 samples after preroll trimming. All 23 validated
before merging: `crop_top` 110, `image_shape` [370, 640, 3], `data_log.json`
entry count equal to the image count, and no first-frame checksum matching any
existing trial. Their original numbering (69-91) collided with trials already in
the dataset, which is why they were renumbered.

The point of them was the colour balance of the dominant (nearest, largest)
pole, sampled across every trial:

| | before | after |
|---|---|---|
| blue | 68.3% | 58.4% |
| red | 14.2% | 21.3% |
| pink | 16.8% | 19.4% |

### A few yaw frames make a checkpoint unflyable

Trials 130-152 contain **212 frames with a nonzero yaw rate** -- mostly
`(0.2, 0, 0, 45)` x102 and `(0.2, 0, 0, -45)` x64. Trials 1-129 contain **zero**.

Trained naively the action set grows from 4 classes to 10 and carries yaw, and
`fly_policy.py` then refuses the checkpoint at takeoff:

```python
if any(... or any(action[2:]) for action in policy.actions):
    raise ValueError("Checkpoint commands must be horizontal and within the course speeds")
```

The model is not merely worse, it cannot fly at all. `--drop-yaw` now drops
those frames; at 0.5% of the dataset the cost is nothing. **Any future batch
recorded with q/e needs the same treatment** -- check for it before training,
because the failure appears only when you arm the drone.

### The red-pole weakness is real, and pole-recolour is what helps

Accuracy by dominant pole colour on `run_a_control.pt`'s stored 22-trial split,
2,595 frames sampled every third frame, `--forward-penalty 0.1`:

| model | blue n=1179 | red n=273 | pink n=340 |
|---|---|---|---|
| `run_a_control` | 0.651 | 0.495 | 0.588 |
| `policy_25ep_merged` | 0.668 | 0.520 | 0.553 |
| `run_f_colorpoles` | 0.657 | **0.553** | 0.582 |

Every model is **~15 points worse on red than blue**, which matches what the
pilot reported in the air. `run_f_colorpoles` is the best on red by 5.8 points
over the control -- the first evidence that the pole-recolour augmentation buys
anything. Measured only on blue-dominant frames it ties everything else, which
is why earlier rounds found it worthless. **For any course whose poles are not
blue, fly `run_f_colorpoles`.**

Two hypotheses died on the way to this, both worth not repeating:

- *The HSV pole mask misses red poles, so they were never recoloured.* False.
  `pole_mask` catches **89.1%** of red pole pixels against 76.2% of blue and
  74.7% of pink.
- *Red is nearly absent from the data.* False, and an artifact of sampling. The
  first measurement used `val_trials[:8]` -- trials 1, 13, 14, 23, 24, 29, 36,
  38, which are all original flights on the blue course -- and found 11 red frames
  in 1,019. Across all trials red is 14.2%. **Never sample the low-numbered
  trials and call it the dataset:** 1-38 are original, blue; 39-65 are ours and
  heavily red and pink.

Caveat on the blue-vs-red gap itself: red and blue frames come from different
trials, so some of the 15 points may be trial difficulty rather than colour. The
model-vs-model comparison on identical red frames is unaffected.

### Commitment, not confidence, is what separates the models in the air

Replaying flights through their own checkpoints (trials 34-37, penalty 0.1,
smooth 3) to recover the per-frame decisions:

| trial | model | confidence | <0.5 | switches/s | reversals/s | frames steering |
|---|---|---|---|---|---|---|
| 34 | `run_a_control` | 0.741 | 7.9% | 3.04 | 0.66 | 45.7% |
| 36 | `run_a_control` | 0.714 | 15.1% | 3.21 | 0.96 | 45.8% |
| 35 | `policy_25ep_merged` | 0.724 | 14.5% | **2.03** | 0.46 | **28.4%** |
| 37 | `run_f_colorpoles` | 0.743 | 7.9% | 2.22 | 0.95 | 38.4% |

The pilot read `policy_25ep_merged` as "more sure of what it is doing". It is
not more confident -- it is marginally *less* confident than the control, with
nearly twice the low-confidence frames. What it does is **change its mind half
as often** and steer on 28% of frames rather than 46%. "Decisive" here is a
behavioural property, not a calibration one, and confidence is the wrong number
to look at for it.

Control-loop period was identical across all four flights (53.6-54.3 ms median,
~18.5 Hz against a 20 Hz target), so none of this is a timing difference.

### The policy has no memory at all, and it shows in flight

Every checkpoint ever flown in this project has `frame_offsets=(0,)`: one frame,
no history, nothing carried between ticks.

The pilot described the resulting failure precisely before anyone looked at the
code -- the drone starts around a pole, then "almost like forgets it's there"
and clips its **side or back**, rarely its front, and it is worst for the poles
nearest the start. That is what a memoryless policy must do: the pole leaves the
field of view mid-manoeuvre, the current frame shows clear space, the command
reverts to straight, and the drone straightens into the obstacle it was already
avoiding. Close poles subtend a larger angle and exit the frame soonest, so they
fail first.

Partial corroboration without retraining: the smoothing vote is the only memory
in the system, and raising `--smooth` from 3 to 7 (0.15 s to 0.38 s of held
command) cut pilot corrections from a mean of **16.9 per flight over 10 flights
to 2.2 over 5**. It helps because it extends commitment -- but the network still
cannot see the pole, which is why it is a partial fix.

### `--frame-history` is no longer blocked

Superseding "`--frame-history` could not be tested" above. The flag refused to
run on MobileNetV3-Small, which is why it had never been used. Rather than fall
back to `small-cnn` and lose ImageNet pretraining (and with it comparability to
every other run here), the stem was widened to 9 input channels by tiling the
pretrained kernel across the three frames and dividing by three -- verified to
give a bit-identical stem response on a still scene, at a cost of 864
parameters.

The freeze schedule needed changing too. It only ever unfreezes `features[-3:]`,
so a frozen widened stem would have handed the network the temporal **average**
of the three frames and the history would have carried exactly zero motion
information -- a silent null result that would have looked like "frame history
does not help".

Latency, measured on the flight machine at batch 1, 144x256, including
preprocessing, 300 interleaved samples per model:

| | median | p95 | p99 | max |
|---|---|---|---|---|
| 1 frame | 26.2 ms | 28.0 | 28.3 | 28.8 |
| 3 frames | 29.7 ms | 31.1 | 36.0 | 39.7 |

**+3.5 ms**, essentially all of it the two extra `preprocess_frame` calls at
~1.0 ms each; the widened stem is free (23.5 ms vs 25.2 ms for the network
forward alone, equal within noise). An earlier figure of +14 ms at p95 came from
a 40-sample measurement on a loaded machine and was noise -- **do not measure
tails off 40 samples here.**

An obvious optimisation, flagged and not implemented: `Policy.command()`
re-preprocesses all three frames every tick, though frames t-4 and t-2 were each
already preprocessed when they were current. Caching the preprocessed tensors by
frame timestamp would recover ~2 ms of the 3.5. The raw frames must stay in the
deque regardless, because the goal-box detector reads them.

### The camera is still adapting during the first seconds of every flight

Mean frame brightness rises from the first ten frames to the last ten in nearly
every recorded flight -- around +10, occasionally +20 (trial_42: 98.2 to 120.0).
Never the reverse. That is the receiver's auto-gain converging on the course.

So the opening frames of a flight are measurably darker than anything in the
training set, and they are exactly the frames that decide the poles nearest the
start -- the same poles the memory problem hits hardest. The two compound.

`fly_dagger.py` gained `--settle` (hover seconds before the policy starts,
default 3.0, so behaviour is unchanged unless passed). It helps the camera, not
the model: with `frame_offsets=(0,)` the policy builds no understanding of the
course while it waits, however long it hovers.

### Dead end: scaling the forward speed

The pilot's hypothesis was that Control A's turns felt abrupt because it was
moving too fast for its decision rate. Scaling `vx` and `vy` together at flight
time, 0.2 to 0.14 m/s, keeps the path identical and simply traces it more slowly
-- twice the decisions per metre. It flew **much worse** and was reverted;
`fly_dagger.py` has no speed flag. Whatever makes Control A feel abrupt, it is
not forward speed. The switching rate above is the better explanation.

### DAgger corrections, trials 49-63

Flown on `run_f_colorpoles`, not yet folded into any training set. **152 of 180
corrections are LEFT**, concentrated on red poles to the drone's right -- the
pilot pressing `a` to pull it away from something it was not avoiding. LEFT is
also already the rarer class in the dataset at 13.4% against RIGHT's 15.1%.

Note for whoever retrains on these: 180 correction frames against 45,906 is
0.4%. The previous round had 310 (0.7%) and tied the control on every metric.
Appending corrections has never moved anything in this repo -- they need
upweighting, and the `intervention: true` flag is recorded on every one.
