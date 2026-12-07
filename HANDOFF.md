# Crazyflie project handoff

## Where we are

The goal is to fly the Crazyflie through the indoor pole course using its forward camera to steer, then stop at the finish. A pass on either side counts when that route has enough clearance. The main milestone is collision-free progress through the course and a controlled stop.

We have a working offline training and replay pipeline. The baseline is a small three-layer CNN trained by behavior cloning on 30 staff flights, with eight more reserved for validation. It takes one 72 × 128 RGB frame and predicts one of six commands. It uses weighted cross-entropy and the course loader's preprocessing and augmentation. We plan to collect our own demos later.

The baseline matches the pilot's exact command on **56.2%** of validation frames. In 14 reviewed pole approaches, the first lateral prediction matched the pilot eight times, went opposite once, and gave no lateral command five times. Those results measure agreement with the pilot. The new worksheets are meant to measure whether the proposed command was acceptable given the scene. The larger input, extra sampling near turns, frame history, auxiliary direction loss, and direction-first decoding are documented in [TRAINING.md](TRAINING.md). Keep the original checkpoint as the comparison. Autonomous flight, scanning, and landing logic still need implementation and testing.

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
3. **Add the worksheet scoring to offline replay.** Extend [evaluate_avoidance.py](evaluate_avoidance.py) to match each worksheet row to its trial and image. Score the predicted command as acceptable, blocked, or unknown. Keep unknowns visible and report how often the baseline chooses forward when forward is labeled blocked. The new worksheet is ready for annotation and the current evaluator still needs this scoring path. Use these eight rows to debug the rubric and use a fresh whole-flight holdout for a performance claim.

The next diagnosis depends on those replay results. Frequent forward predictions on blocked approaches point to obstacle detection and recovery examples. Steering into a labeled blocked gap points to route choice. For finish behavior, use annotated finish cues to check a separate controller rule. The staff logs stop before descent. The course starter suggests measuring progress with the onboard forward-position estimate, so verify the threshold on the actual course before using it to land.
