# Crazyflie project handoff

**Start here if you are picking this up: [NEXT_STEPS.md](NEXT_STEPS.md).**

## Where we are

The goal is to fly the Crazyflie through the indoor pole course using its forward camera to steer, then land at the white tape square. Either side of a pole is acceptable when there is enough room to pass. The vision code runs on the laptop, which sends movement commands over the radio.

**It flies.** On 16 December the drone flew the course under policy control for the first time, repeatedly, and 20 flights were recorded. Seven earlier flights that evening were flown blind — the receiver was showing analog static and nobody noticed, because the pre-flight check verified that frames were arriving but not that they contained a picture. See [the flight session](TRAINING.md#first-flights-16-december) for what that cost and what it taught us.

### The dataset

`il_dataset/` holds **87 flights**: staff trials 1–38 on blue poles, our trials 39–65 on pink, and our trials 66–87 on a layout mixing both colors. About 27,100 frames once idle time at each end is trimmed — 26,500 as the training loader counts them, which trims slightly more aggressively. All recorded at `crop_top=110`, no missing images. `audit_demonstrations.py` regenerates [DATASET_REPORT.md](DATASET_REPORT.md).

### Getting the dataset

**The trained models are in this repo** — about 6 MB each, so cloning gets you a
flyable policy with no training. The demonstration images are not: 2.9 GB is far
past what GitHub accepts, so `il_dataset/` stays in `.gitignore`.

To get the images:

| Trials | Size | Where from |
| --- | ---: | --- |
| 1–38 | 1192 MB | The course staff dataset. Download it again from the course materials. |
| 39–87 | 1902 MB | Ours. Ask Antonia — shared by Drive or a USB drive. |

Unpack both into `il_dataset/` as `trial_01` … `trial_87`. Check it with
`python audit_demonstrations.py`, which should report 87 trials and 0 missing
images.

You only need the images to **train** or to **audit**. To fly an existing
checkpoint, the repo alone is enough.

This split is deliberate, and it is the lesson from losing a machine earlier in
this project. Anything small and hand-made is committed — the policy and
detector weights, `pole_labels/*.json`, `staff_onset_review.csv`. Anything large
is regenerable from those. And every measured result is written into these
documents rather than living only inside a checkpoint, so a wiped laptop costs
training time, not knowledge.

### Where the policy stands

The best models reach about **0.65 direction accuracy** — did they choose left, straight, or right correctly — on 18 held-out whole flights. Always flying straight scores **0.643** on that same split.

That gap is the honest summary of the project: the policy is barely better than a brick. It is not an architecture problem. A plain MobileNet head, a four-class merged head, and a spatial column head all land within 0.03 of each other and of the straight-line baseline. [Full comparison](TRAINING.md#the-three-candidates)

The reason is visible in the demonstrations. **47 of 87 flights never cross the centerline at all**, and only 7 of 87 start off-center by more than 0.3 m: over half the dataset picks a side at the start and holds it to the end. Nobody ever threads a gap between two poles, and almost nobody starts off-center. The policy is being asked for a maneuver that appears nowhere in its training data, and the first time the drone drifts off-center it is in a state no demonstration covers. That is **distribution shift**, and no amount of network design fixes it. [Coverage measurements](TRAINING.md#what-the-demonstrations-still-do-not-cover)

### What we have done so far

Everything in this list was measured, and the numbers are written up in
[TRAINING.md](TRAINING.md).

**Data.** Grew the dataset from the 38 staff flights to 87 by flying 49 of our
own — trials 39–87, across two pole colours. Audited all 87 for missing images,
crop size, brightness and command mix. Measured what the demonstrations cover
and, more usefully, what they do not.

**Training code.** `train_policy.py` and `dataloader.py` gained `--trials` and
`--val-trials` (validation splits by whole flight, never by frame),
`--trim-preroll`, `--merge-sideways`, `--color-aug`, `--frame-stride` and
`--label-shift`. Checkpoints now record which of those options built them, so a
model can no longer be scored against a mismatched label set.

**What worked.** Merging the pure-sideways commands into diagonals — six
classes to four — so the drone keeps advancing while it avoids. Masking hover at
flight time. `course` colour augmentation. Training for about six epochs.

**What did not, each rejected on a measurement.** Strong colour augmentation:
worse than `course`, and five times slower per epoch. The spatial column head:
worse than the plain head, overfits by epoch 3. Twenty-five epochs: both models
peak at 4–6. Shifting labels forward to cover the pilot's reaction time: no
effect, even though the premise held — a pole is visible a median of 12 frames
before the key press. [The full list](TRAINING.md#the-spatial-head-did-not-work)

We also had to retract one claim. Pure-sideways frames are **not** the pilot
stopping for a pole; measured against `staff_onset_review.csv` they follow goal
and boundary adjustments far more often than poles ahead.
[Why](TRAINING.md#sliding-sideways-is-not-pole-avoidance)

**Perception.** Rebuilt the pole detector from the committed labels after its
weights were lost, reproducing the original 11 of 14. Found the `--recolor-aug`
version is worse, not better: the detector converts to grayscale before doing
anything, so it was already colour-blind and the augmentation only added false
alarms.

**Flight tools — written and tested offline, never flown.** `preflight.py`
checks camera, checkpoint, inference latency, radio and battery before you trust
a flight result. `fly_policy.py` gained `--forward-penalty`, `--smooth` and
`--max-sideways`. `fly_dagger.py` flies the policy while recording the pilot's
corrections.

### What to do next, in order

The first two are the whole job now. Offline work has stopped paying: three
heads, two class sets and two training budgets all land within 0.02 of flying
straight, which is what you would expect when the limit is the data rather than
the network.

1. **Train by flying.** Get the drone in the air under policy control, then make
   every flight after the first a DAgger flight. `fly_dagger.py` runs the policy
   and records the pilot's corrections *in the states the drone actually
   reaches* — not the states a careful pilot chose to put it in. That is the
   direct fix for the distribution shift described above, and the only way to
   collect data about the drone's own mistakes. Work up in three stages:
   `preflight.py`, then a hand-carried preview with the motors off, then a real
   flight. [Commands](NEXT_STEPS.md#1-fly-it-today-if-possible)

   One catch to know going in: DAgger labels frames where you pressed nothing
   with the policy's own command, so silence counts as agreement — including in
   the half second before you react to a mistake. When retraining, prefer the
   frames marked `"intervention": true` over the whole trial.

2. **Record the demos the dataset is missing.** Four batches of about ten, each
   closing a gap the tools measured or covering a demo-day condition:
   forced-middle layouts (nothing in the dataset threads between two poles),
   off-centre starts (only 7 of 87), lights partly off (no dim flight exists at
   all), and a third pole colour — the policy has only ever seen blue and pink,
   and one scored flight changes the colour. Then retrain for about **6
   epochs**, not 25. [Sizes and reasoning](NEXT_STEPS.md#4-record-the-demos-the-dataset-is-missing)
   · [Why 6](TRAINING.md#longer-training-does-not-help)

3. **Fly "always forward" once, as the real floor.** The offline gap is 0.660
   against 0.643, so the honest question is whether the policy beats a brick *in
   the air*. It is also the most convincing single number available for the
   slides.

4. **Bench-check the drone.** The pilot reported a leftward pull;
   `tools/drift.py` found no net drift in the data (−0.005 m/s during steady
   forward flight), so if the pull is real it is trim or propellers, not
   something the policy learned.

5. **Rehearse the 20-minute slot**, then four or five slides.

Scoring on demo day is the percentage of the course covered along X before a
collision, averaged over the best three of four flights — two nominal, one with
changed lighting, one with a different pole colour. Coverage along X is why
`--merge-sideways` exists: `tools/coverage.py` found 2,682 frames across the 87
flights, 9.9% of all flight time, where the pilot sidestepped without advancing.
That is about 26.8 m of course never travelled.

## Get the baseline running

1. Follow the environment and dataset setup in the [course README](README.md). Put the extracted staff data at `il_dataset/trial_01` through `il_dataset/trial_38` in this repository. Each trial contains `images/`, `data_log.json`, and `metadata.json`.
2. From the repository root, activate the `mae345-il` environment and run the commands below. Skip training if you already have the original `staff_policy.pt` checkpoint. The staff images and weights are local files, so a GitHub checkout needs the course dataset and either a copy of the checkpoint or a training run.

```sh
conda activate mae345-il
python train_policy.py --output staff_policy.pt
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt
```

This replay command gives the existing pilot-agreement metrics and uses the older scene-only CSV. For course concepts and demo-day scoring, see [COURSE_REFERENCES.md](COURSE_REFERENCES.md).

### Training on the full 87-flight dataset

`train_policy.py` no longer hardcodes trials 1–38; it scans `il_dataset/` for what is present. To reproduce the current best model and score it:

```sh
conda activate mae345-il
python train_policy.py --trials 1-87 --trim-preroll --pretrained \
    --architecture mobilenet-v3-small --image-size 144 256 \
    --color-aug course --device mps --workers 4 --epochs 8 \
    --output policy.pt
python tools/recall_tools.py policy.pt
```

Useful flags, all documented in [TRAINING.md](TRAINING.md#changes-to-the-training-code):

| Flag | What it does |
| --- | --- |
| `--trials 1-87` / `--val-trials 39-87` | Which flights to train and hold out. Validation always splits by whole flight, never by frame — frames 50 ms apart are near-duplicates, so a frame-level split reports a meaningless accuracy. |
| `--trim-preroll` | Drops the leading sideways frames where the pilot lined up before pressing forward. Use it always. |
| `--merge-sideways` | Relabels pure sideways as a diagonal, six classes to four, so the drone keeps advancing while it avoids. |
| `--color-aug strong` | Heavier jitter plus random grayscale. **Measured worse** than `course` and five times slower per epoch; kept for the record, not recommended. |
| `--frame-stride 2` | Keeps every other frame, roughly halving epoch time. For quick comparisons only — drop it for a final model. |
| `--architecture mobilenet-v3-small-spatial` | Column-pooling head that preserves horizontal position. **Measured worse** than the plain head and overfits by epoch 3. |

`fly_policy.py` masks the hover command at flight time, since a policy that predicts hover simply stops and scores zero coverage. It prints a notice at startup so the masking is never silent; `--allow-hover` disables it for debugging.

## Reproduce the DINO label comparison

1. **Get the reviewed DINO labels.** The labeling pass sampled 48 frames from 16 training flights. Review kept 42 frames, including 12 without visible poles. The merged file `il_dataset/dino_label_pass/reviewed_train.json` has **53 images and 128 boxes** including the original seed, plus 57 new approximate pole-base marks. The merged file, review sheets, and staff images are local. For a fresh checkout, follow the proposal, review, and export instructions. [DINO labeling workflow](CLEARANCE_RESULTS.md#dino-assisted-training-labels)
2. **Train the same lightweight detector on the seed and expanded sets.** These commands reproduce the completed 400-step comparison. The checkpoints stay local.

   ```sh
   python image_pole_detector.py --labels pole_labels/train.json --steps 400 \
     --output staff_pole_detector_seed.pt
   python image_pole_detector.py --labels il_dataset/dino_label_pass/reviewed_train.json --steps 400 \
     --output staff_pole_detector_dino.pt
   ```

3. **Compare the two checkpoints offline.** Run the same replay for both. Compare box matches and unmatched proposals on the five held-out frames, including their simulated green variants. Inspect base placement in the overlays. Count blocked approaches caught, alerts on clear approaches, and the 95th-percentile processing time. The local clearance manifest includes some training clips, so use its alert counts for diagnosis and reserve fresh whole flights for a performance estimate. If you lack the manifest, create a JSON list of reviewed clips with integer `trial` and `frame` fields and `review` set to `blocked`, `clear`, or `unknown`. Use the same list for both checkpoints. [Replay setup and existing results](CLEARANCE_RESULTS.md)

   ```sh
   for variant in seed dino; do
     python color_pole_replay.py --box-alert --score-threshold 0.25 \
       --image-checkpoint "staff_pole_detector_${variant}.pt" \
       --cases il_dataset/clearance_review/cases.json \
       --out "il_dataset/pole_compare/${variant}"
   done
   ```

At 400 steps and a 0.25 cutoff, the seed model matched 6/14 original poles and the expanded model matched 0/14. Both improved at 1,600 steps. On the full diagnostic replay, they both alerted on 2/4 blocked clips. The seed alerted on 1/7 clear clips and the expanded run alerted on 0/7. Neither alerted at the missed trial 13 frame. Lowering the 400-step expanded model's cutoff to 0.10 triggered there on background clutter. [Training and replay results](CLEARANCE_RESULTS.md#seed-versus-expanded-detector-training)

## Whole-flight replay and next step

The approach labeling pass added 24 reviewed frames, bringing the CNN training set to 77 images. `pole_flight_replay.py` reads a local list of reviewed windows, replays each flight in order, and reports which windows had a confirmed alert. On four pole-detector holdout flights, all candidates alerted in 5/5 visually blocked windows. The approach model gave alerts in 2/6 clear windows, compared with 1/6 for the earlier models and the color cue. Trial 13 frame 154 remained a miss. The focused labels, checkpoints, and replay window list are local. [Results and replay commands](CLEARANCE_RESULTS.md#focused-approach-training-and-whole-flight-replay)

The next offline test is whether estimated pole bases and a short track distinguish a pole in the forward path from a side pole whose box overlaps it. Use the reviewed clear gaps in trials 32 and 38 and the clipped-base approach in trial 13 for diagnosis. Before choosing a revised alert for camera preview, test it on additional reviewed footage. Once the receiver is available, use preview to measure the full loop timing before testing powered flight.

## Action worksheet reference

The [filled replay worksheet](staff_action_replay_worksheet.csv) covers eight frames from validation flights. Add `--action-review staff_action_replay_worksheet.csv` to the baseline replay command to score predictions as acceptable, blocked, or unknown. The six commands are `forward`, `forward_left`, `forward_right`, `left`, `right`, and `hover`. `left` and `right` are sideways slides. Use `|` between commands in one cell. For example, mark `forward_left|forward_right` acceptable and `forward` blocked when both sides are open. Leave unclear commands out of both cells and put finish cues such as `land here` in `notes`. The [practice worksheet](staff_action_label_worksheet.csv) uses training flights.

## White square and landing

The camera policy steers during the approach. [landing_marker.py](landing_marker.py) looks for a closed white tape outline on the floor and requires three recent detections of the same rectangle. [fly_policy.py](fly_policy.py) stops horizontal commands when the marker confirms in the allowed finish region and commands a vertical landing. The square does not provide a calibrated touchdown position. Calibrate the finish gate to avoid descending while the square is still far ahead or laterally offset.

```sh
python landing_marker.py il_dataset/trial_01 il_dataset/trial_29 il_dataset/trial_34
python fly_policy.py --camera RECEIVER_INDEX --checkpoint staff_policy.pt
```

The first command replays recorded frames and reports the first confirmation. The second opens the receiver and prints what the policy would do, including when it would land. It leaves the radio disconnected. For a supervised run, the explicit `--fly` option also requires the radio `--group`, a measured `--min-forward` distance before the marker may trigger, and a measured `--max-forward` travel limit. Distances are in metres from stabilized hover. The loop also stops on stale receiver data, lost position updates, or timeout. Ctrl-C exits through the landing routine while flying.

Offline, the detector confirmed the taped square in 33 of 38 staff recordings. Several confirmations occurred well before the pilot stopped. It gave no candidate on the interference frame flagged in [the replay worksheet](staff_action_replay_worksheet.csv). These checks use the original recorded camera and turf. The marker behavior, live latency, and touchdown position still need verification with our equipment.

The ground-plane estimate comes from tape corners and telemetry in staff footage. Recheck it with our camera and course before using projected pole positions to steer. For the earlier geometric comparison, `clearance_replay.py` also needs a `complete` flag on each case to indicate whether the review accounts for all relevant bases. Optional `bases` points use cropped image coordinates, and `tracks` lists relative paths to earlier observations. [Clearance notes](CLEARANCE_RESULTS.md) · [Partner CNN and hardware review](CNN_REVIEW.md)
