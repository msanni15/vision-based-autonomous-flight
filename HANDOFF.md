# Crazyflie project handoff

## Where we are

The goal is to fly the Crazyflie through the indoor pole course using its forward camera to steer, then land at the white tape square. Either side is acceptable when there is enough room to pass. The vision code runs on the laptop, which sends movement commands over the radio.

We have a working offline training and replay pipeline. The baseline is a small three-layer CNN trained by behavior cloning on 30 staff flights, with eight more reserved for validation. It takes one 72 × 128 RGB frame and predicts one of six commands. It uses weighted cross-entropy and the course loader's preprocessing and augmentation. We plan to collect our own demos later.

The original CNN matches the pilot's exact command on **56.2%** of validation frames. On the filled eight-row action worksheet, the larger CNN made five explicitly acceptable choices and the ImageNet MobileNet made one. Both went straight on the same approach where forward was marked blocked, trial 13 frame 154. The pole base is clipped in that frame, so earlier frames matter when estimating clearance. The worksheet measures whether a particular command had room. [Training and worksheet results](TRAINING.md#imagenet-transfer-learning) · [Clearance replay](CLEARANCE_RESULTS.md)

The current work is an offline comparison of pole detectors. Blue/red masks matched **11 of 14** labeled poles, and Grounding DINO Tiny matched **12 of 14** on both original frames and simulated green variants. DINO took about **1.26 seconds per image** at the median on this laptop. We used it to propose boxes for review. The steering and marker code supports camera preview, and powered flight and landing still need live verification. [Detector comparison](CLEARANCE_RESULTS.md#pretrained-object-detectors)

## Get the baseline running

1. Follow the environment and dataset setup in the [course README](README.md). Put the extracted staff data at `il_dataset/trial_01` through `il_dataset/trial_38` in this repository. Each trial contains `images/`, `data_log.json`, and `metadata.json`.
2. From the repository root, activate the `mae345-il` environment and run the commands below. Skip training if you already have the original `staff_policy.pt` checkpoint. The staff images and weights are local files, so a GitHub checkout needs the course dataset and either a copy of the checkpoint or a training run.

```sh
conda activate mae345-il
python train_policy.py --output staff_policy.pt
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt
```

This replay command gives the existing pilot-agreement metrics and uses the older scene-only CSV. For course concepts and demo-day scoring, see [COURSE_REFERENCES.md](COURSE_REFERENCES.md).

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
