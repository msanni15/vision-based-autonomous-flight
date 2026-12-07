# Crazyflie project handoff

## Where we are

The goal is to fly the Crazyflie through the indoor pole course using its forward camera to steer, then stop at the finish. A pass on either side counts when that route has enough clearance. The main milestone is collision-free progress through the course and a controlled stop.

We have a working offline training and replay pipeline. The baseline is a small three-layer CNN trained by behavior cloning on 30 staff flights, with eight more reserved for validation. It takes one 72 × 128 RGB frame and predicts one of six commands. It uses weighted cross-entropy and the course loader's preprocessing and augmentation. We plan to collect our own demos later.

The baseline matches the pilot's exact command on **56.2%** of validation frames. In 14 reviewed pole approaches, the first lateral prediction matched the pilot eight times, went opposite once, and gave no lateral command five times. Those results measure agreement with the pilot. The new worksheets are meant to measure whether the proposed command was acceptable given the scene. The larger input, extra sampling near turns, frame history, auxiliary direction loss, and direction-first decoding are documented in [TRAINING.md](TRAINING.md). Keep the original checkpoint as the comparison. The white-marker landing rule now has an offline replay and a live preview. Powered flight and live landing still need testing. Startup scanning remains a separate design task.

## Get the baseline running

1. Follow the environment and dataset setup in the [course README](README.md). Put the extracted staff data at `il_dataset/trial_01` through `il_dataset/trial_38` in this repository. Each trial contains `images/`, `data_log.json`, and `metadata.json`.
2. From the repository root, activate the `mae345-il` environment and run the commands below. Skip training if you already have the original `staff_policy.pt` checkpoint. The staff images and weights are local files, so a GitHub checkout needs the course dataset and either a copy of the checkpoint or a training run.

```sh
conda activate mae345-il
python train_policy.py --output staff_policy.pt
python evaluate_avoidance.py --review staff_onset_review.csv staff_policy.pt
```

This replay command gives the existing pilot-agreement metrics and uses the older scene-only CSV. For course concepts and demo-day scoring, see [COURSE_REFERENCES.md](COURSE_REFERENCES.md).

## Pick up here

1. **Finish the [eight-row replay worksheet](staff_action_replay_worksheet.csv).** The trial, image path, time, and pilot command are already filled in. Open each image locally and look at neighboring frames. Add commands to `acceptable` or `blocked` only when you can judge the clearance. Commands omitted from both columns stay unknown. The [practice worksheet](staff_action_label_worksheet.csv) has initial labels and notes from training flights. Keep those examples separate from replay results.
2. **Use the six existing command names.** They are `forward`, `forward_left`, `forward_right`, `left`, `right`, and `hover`. Left and right are sideways slides. Separate multiple entries with `|`. For example, `acceptable=forward_left|forward_right` and `blocked=forward` describes a pole ahead with room on both sides. If only forward is clearly blocked, fill that cell and leave `acceptable` blank. Use `notes` for unclear gaps, camera interference, or a finish cue such as `land here`.
3. **Score the worksheet offline.** Add `--action-review staff_action_replay_worksheet.csv` to the replay command above. The evaluator matches by trial and image and reports acceptable, blocked, and unknown predictions, including how often the model chooses forward when forward is labeled blocked. Use these eight rows to debug the rubric and a fresh whole-flight holdout for a performance claim. The [ImageNet section in TRAINING.md](TRAINING.md#imagenet-transfer-learning) shows how to train and compare the MobileNet candidate.

The next diagnosis depends on those replay results. Frequent forward predictions on blocked approaches point to obstacle detection and recovery examples. Steering into a labeled blocked gap points to route choice. For finish behavior, use annotated finish cues to check a separate controller rule. The staff logs stop before descent. The course starter suggests measuring progress with the onboard forward-position estimate, so verify the threshold on the actual course before using it to land.

## White square and landing

The camera policy steers during the approach. [landing_marker.py](landing_marker.py) looks for a closed white tape outline on the floor and requires three recent detections of the same rectangle. [fly_policy.py](fly_policy.py) stops horizontal commands when the marker confirms in the allowed finish region and commands a vertical landing. The square does not provide a calibrated touchdown position. Calibrate the finish gate to avoid descending while the square is still far ahead or laterally offset.

```sh
python landing_marker.py il_dataset/trial_01 il_dataset/trial_29 il_dataset/trial_34
python fly_policy.py --camera RECEIVER_INDEX --checkpoint staff_policy.pt
```

The first command replays recorded frames and reports the first confirmation. The second opens the receiver and prints what the policy would do, including when it would land. It leaves the radio disconnected. For a supervised run, the explicit `--fly` option also requires the radio `--group`, a measured `--min-forward` distance before the marker may trigger, and a measured `--max-forward` travel limit. Distances are in metres from stabilized hover. The loop also stops on stale receiver data, lost position updates, or timeout. Ctrl-C exits through the landing routine while flying.

Offline, the detector confirmed the taped square in 33 of 38 staff recordings. Several confirmations occurred well before the pilot stopped. It gave no candidate on the interference frame flagged in [the replay worksheet](staff_action_replay_worksheet.csv). These checks use the original recorded camera and turf. The marker behavior, live latency, and touchdown position still need verification with our equipment.

See [CNN_REVIEW.md](CNN_REVIEW.md) for the partner's backbone, augmentation, and hardware review.

The optional [segmentation replay tool](segmentation_replay.py) runs a local ADE20K SegFormer checkpoint on worksheet frames and writes local overlay images. It requires Transformers in the evaluation environment and the model files from NVIDIA's public checkpoint. The vision loop stays on the laptop and sends commands to the Crazyflie over the radio.

Use [corridor_replay.py](corridor_replay.py) with the same local SegFormer files to test a lower-center forward-path alert against the worksheet. It reads the preceding second of recorded frames and reports matches at each reviewed frame. Run it offline with `--model-dir` and `--out`; it does not issue movement commands.

Use [floor_calibration.py](floor_calibration.py) to estimate a provisional ground plane from recorded tape corners and forward telemetry. Trial 05 frames 175–210 provide a near-head-on example. The overlay uses a camera-specific estimate and an illustrative corridor width. The live controller still uses the existing policy and marker landing rule.

The offline `clearance_replay.py` comparison reads a JSON list of reviewed frames and local calibration reports. Each case has a trial, numeric frame, review (blocked, clear, or unknown), and a complete flag indicating whether the manual review accounts for relevant pole bases. Include optional cropped-image `bases` points, relative `tracks` paths for prior observations, and notes. Pass `--cases`, `--model-dir` and `--out` to generate the fixed, manual and detected comparisons plus local overlays.
