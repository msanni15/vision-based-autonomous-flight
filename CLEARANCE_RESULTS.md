# Offline forward-clearance comparison

The comparison replayed 14 frames from the action worksheet and added scene reviews. Seven frames had recorded fits for their own trial. Six of those had a blocked or clear review label. The remaining calibrated frame, and several uncalibrated frames, had uncertain clearance. The table uses the six comparable frames and an illustrative 15 cm half-width.

| Method | Blocked found (2) | Blocked with no alert | Blocked judged unknown | Clear confirmed (4) | False alerts | Clear judged unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed image region | 1 | 1 | 0 | 4 | 0 | 0 |
| Calibrated, manual pole bases | 1 | 0 | 1 | 4 | 0 | 0 |
| Calibrated, SegFormer base estimates | 0 | 0 | 2 | 3 | 0 | 1 |

A fixed-region result of clear means its image-based alert stayed off. The calibrated methods report unknown when available evidence cannot resolve clearance. The probe keeps the 0.35–1.75 m forward range fixed and checks 10, 15, and 20 cm lateral half-widths. The detected method requires two successive alerts no more than 150 ms apart. The manual method evaluates the marked anchor and gives no lead-time estimate.

The manual geometry recovered the previously missed obstacle at 15 and 20 cm. At 10 cm, the two fits and tracked positions do not agree on whether the pole lies inside the corridor. On the other blocked clip the pole base is out of view. The fixed region gave an alert about 0.94 seconds before the reviewed frame, while both calibrated methods reported unknown there. The placeholder width and the retrospective, trial-specific fits are offline tools for comparing the methods.

Overall, the calibrated method did not find more of the reviewed blocked scenes. Keep worked examples in replay. Next, test whether a lightweight course detector can recover usable pole positions before their bases leave the frame, including a short history of past detections. Expand the independent review before deciding whether the geometry is useful in camera preview.

Run the comparison with `clearance_replay.py`. The case manifest, complete report, and generated overlays are local to the original dataset workspace.

## Color cue experiment

Run `python color_pole_replay.py --cases il_dataset/clearance_review/cases.json --out il_dataset/color_pole_review` to replay blue and red masks. The detector looks for tall connected regions and uses their visible bottoms as candidate bases. The offline tracker uses recorded poses to keep estimates that agree across recent frames.

| Test on the five box-labeled validation frames | Pole boxes matched |
| --- | ---: |
| Original frames, blue/red detector | 11/14 |
| Simulated green poles, blue/red detector | 0/14 |
| Simulated green poles, green detection enabled | 1/14 |

A match required at least 30% box overlap by intersection over union, with one proposal per reviewed box. The green test changes the hue of saturated blue/red pixels inside the reviewed boxes. It measures sensitivity to a synthetic color shift.

Processing took about 2 ms at the 95th percentile on CPU, excluding playback file reads and live capture or radio. The color-based image alert caught 3/4 blocked cases and triggered on 1/7 clear cases across all reviewed clips, matching the old region's counts. On the two calibrated blocked clips, the color bases and short tracks gave no confirmed ground alert. The color mask found both poles in the key miss but their bases were unavailable by the reviewed frame. The glitch clip produced seven proposals and no confirmed image alert.

Use color as a candidate cue. The green stress test and clearance results leave a need for a detector that learns pole shape and identifies the base across colors.

## Color versus a learned image detector

The grayscale CNN learned pole boxes and optional visible-base points from 11 original training frames (28 boxes) for 400 CPU steps. The second run used the same training budget and added synthetic appearance variation by recoloring labeled poles before grayscale conversion. Both used the original five box-labeled validation frames and the same 14 clearance clips as the color method. The region alert uses filled proposal rectangles for both methods in this comparison.

```sh
python image_pole_detector.py --output staff_pole_detector.pt
python image_pole_detector.py --recolor-aug --output staff_pole_detector_augmented.pt
python color_pole_replay.py --box-alert --cases il_dataset/clearance_review/cases.json \
  --out il_dataset/pole_compare/color
python color_pole_replay.py --box-alert --image-checkpoint staff_pole_detector.pt \
  --cases il_dataset/clearance_review/cases.json --out il_dataset/pole_compare/image
```

| Method | Original boxes matched | Simulated green boxes matched | Blocked clips with an image alert | Clear clips with an image alert | CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blue/red masks | 11/14 | 0/14 | 3/4 | 1/7 | 2.05 ms |
| Grayscale CNN, threshold 0.25 | 6/14 | 0/14 | 0/4 | 0/7 | 4.24 ms |
| Grayscale CNN, threshold 0.15 | 9/14 | 6/14 | 1/4 | 5/7 | 4.30 ms |
| Grayscale CNN with recoloring, threshold 0.25 | 0/14 | 0/14 | 0/4 | 0/7 | 4.41 ms |

The matching threshold is 0.30 box IoU. The original grayscale detector had three unmatched proposals on the original frames, compared with one for color. No method gave a confirmed calibrated ground alert on either of the two comparable blocked clips. Replay processing timing excludes camera and radio.

The color detector is stronger on these original frames. The grayscale model avoids using hue directly, but recoloring changes the grayscale contrast and the proposed score distribution. This comparison uses a small seed dataset and simulated green poles. More labels across different layouts, colors and lighting are needed to compare the approaches under those changes.

The 0.15 threshold is an exploratory replay setting. It recovered six simulated green boxes but gave 11 unmatched proposals on that test, and it triggered on five of the seven forward-acceptable clips in the original footage. The 0.25 setting remains the comparison default.

## Pretrained object detectors

The previous ImageNet run trained a steering classifier. This experiment uses two pretrained object detectors that predict boxes directly. [Torchvision SSDLite](https://docs.pytorch.org/vision/stable/models/ssdlite.html) uses MobileNetV3-Large and COCO detection weights. The COCO labels omit course poles, so this run added a pole class and fine-tuned the detection heads for 150 CPU updates on the 11 labeled training frames, with a frozen backbone and pole recoloring during training. [Grounding DINO Tiny](https://github.com/IDEA-Research/GroundingDINO) takes a text prompt. It used `pole. padded column.` and the published weights with no course training. [Cityscapes](https://www.cityscapes-dataset.com/dataset-overview/) is an additional dataset with street-pole masks. Its outdoor footage differs from the indoor foam-pole course.

```sh
python pretrained_pole_detector.py --output staff_pole_ssdlite.pt
python color_pole_replay.py --box-alert --ssd-checkpoint staff_pole_ssdlite.pt \
  --cases il_dataset/clearance_review/cases.json --out il_dataset/pole_compare/ssdlite
python grounded_pole_review.py --model-dir /path/to/grounding-dino-tiny \
  --output il_dataset/pole_compare/grounding_dino/report.json
```

The Grounding DINO script uses Transformers and a local download of the model, image-processor config, and tokenizer from the [published checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/main). All inference used the same five original validation frames and their synthetic green variants. Box matching used the previous 0.30 IoU threshold. Both pretrained detectors used a 0.25 score threshold.

| Detector | Original poles matched | Unmatched original proposals | Simulated green poles matched | Unmatched green proposals |
| --- | ---: | ---: | ---: | ---: |
| Blue/red color masks | 11/14 | 1 | 0/14 | 0 |
| COCO-pretrained MobileNet SSDLite, fine-tuned | 7/14 | 7 | 5/14 | 7 |
| Grounding DINO Tiny, text prompt | 12/14 | 4 | 12/14 | 6 |

The MobileNet image-region alert triggered on 3 of 4 blocked clips and 1 of 7 clear clips, matching the color method's totals. Its tracked ground alert caught one of the two calibrated blocked clips. It caught the clip with a pole close to the center and still missed the pole on the right in the other calibrated approach. Its base is a box-bottom estimate. Grounding DINO was scored on pole boxes only.

On this laptop, SSDLite replay processing was about 49–62 ms at the 95th percentile across two runs. Grounding DINO took about 1.26 seconds per image at the median. The times exclude frame capture and radio work. Both are offline experiments, and the 20 Hz flight loop has a 50 ms budget for the entire cycle. Grounding DINO is the strongest candidate here for proposing labels to review on more original frames. Its unmatched proposals need human review. Keep the blue/red detector as a cheap cue while expanding the labels for a small flight detector.

## DINO-assisted training labels

Sampled 48 frames across 16 original training flights. Each flight contributed an approach, middle, and exit frame. Sampling avoided the original seed frames and their immediate neighbors. DINO generated 153 proposals with the same prompt and score threshold used in the pretrained comparison. The existing validation flights stayed out of this batch.

| Review outcome | Count |
| --- | ---: |
| Frames retained after visual review | 42 |
| Retained frames with no visible pole | 12 |
| Frames skipped for interference or unclear boxes | 6 |
| DINO boxes retained | 91 |
| DINO boxes dropped on retained frames | 46 |
| Additional pole boxes drawn manually | 9 |
| New boxes with an approximate visible base point | 57 |

The expanded COCO file has **53 training images and 128 boxes**, including the original seed. Both the lightweight image detector and MobileNet SSDLite loaders can read it. The new boxes and ground points are approximate and have had one review pass. Original images, review decisions, generated sheets, and the expanded label file stay local.

```sh
python dino_label_pass.py propose --model-dir /path/to/grounding-dino-tiny \
  --trials 2 5 8 9 11 12 15 19 20 22 25 27 31 34 35 37 \
  --out il_dataset/dino_label_pass

python dino_label_pass.py export --proposals il_dataset/dino_label_pass/proposals.json \
  --review il_dataset/dino_label_pass/review.json \
  --output il_dataset/dino_label_pass/reviewed_train.json
```

To review, use the numbered proposal sheets. In the review JSON, each case key maps to `{"keep": [1, [2, 300, 200]]}` for kept box indices and optional cropped-image base coordinates. Set the case to `null` when it is unclear and use an empty keep list for a verified pole-free frame. Add missing or replacement objects under `add` using COCO `bbox` and optional `base`. The export adds only reviewed frames to the seed file.

## Seed versus expanded detector training

Trained the same grayscale CNN on the original 11 images and on the expanded 53 images for 400 optimizer steps each, with seed 0, eight samples per step, no recoloring augmentation, and a 0.25 score threshold. Both runs used the same five held-out validation frames. The separate clearance replay uses 14 reviewed clips, including some training flights. Its alert counts are diagnostic.

| Training labels | Original boxes matched | Simulated green boxes matched | Blocked clips with an image alert | Clear clips with an image alert | Replay CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed, 400 steps | 6/14 | 0/14 | 0/4 | 0/7 | 4.07 ms |
| Expanded, 400 steps | 0/14 | 0/14 | 0/4 | 0/7 | 5.37 ms |

At 0.25 the seed model made three unmatched proposals on the original validation frames. The expanded model made zero proposals on either set of frames. Neither checkpoint had a confirmed ground or tracked alert in either calibrated blocked clip. Timing excludes frame capture and radio work.

An exploratory threshold sweep on the same clips showed the trade-off. At 0.15 the expanded model matched 7/14 original boxes and flagged 1/4 blocked clips and 0/7 clear clips. It missed trial 13 frame 154. At 0.10 it matched 10/14 original and 5/14 green boxes, with 23 and 29 unmatched proposals respectively. The replay flagged 2/4 blocked and 5/7 clear clips. These settings were inspected on the replay clips and need an independent check before use.

The trial 13 audit replayed the three seconds before frame 154. Both 400-step checkpoints at 0.25 went the entire window without a confirmed alert. At 0.10 the expanded checkpoint raised an image alert at frame 154 from proposals on background structures in the center. The actual blocking pole was farther right, with its base clipped. Of the four earlier manual ground marks, one had a corresponding box with a predicted base about 49 pixels from the mark. The tracked alert was inactive at frame 154.

### Longer training check

The expanded set averages about 60 sampled appearances per image at 400 steps, compared with about 291 for the seed. A follow-up trained both sets for 1,600 steps with the same settings and 0.25 threshold. To reproduce it, change `--steps` to `1600` in both training commands and use separate output names. [Training commands](HANDOFF.md#reproduce-the-dino-label-comparison)

| Training labels | Original boxes matched | Simulated green boxes matched | Blocked clips with an image alert | Clear clips with an image alert | Replay CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed, 1,600 steps | 11/14 | 7/14 | 2/4 | 1/7 | 3.91 ms |
| Expanded, 1,600 steps | 9/14 | 2/14 | 2/4 | 0/7 | 4.66 ms |

On the held-out flights alone, both runs alerted on one of three blocked clips. The seed run alerted on one of four clear clips, and the expanded run alerted on zero. The expanded checkpoint also gave a confirmed ground alert on the calibrated blocker in trial 05, a training flight. Neither checkpoint had a confirmed alert at trial 13 frame 154. The expanded checkpoint did not alert in the preceding three seconds. The seed checkpoint gave transient alerts early in the approach, and none of the four manually marked bases had a corresponding predicted base.

On the original held-out frames, the expanded checkpoint predicted a base for all seven matched boxes with a visible ground-contact label. The median error for those seven points was 18 pixels on the 640 × 370 frames. The seed checkpoint predicted one base among nine such matches. The expanded labels helped the model return more base points at this training budget. The original labels still gave more box matches, especially on the simulated green poles.

Both checkpoints remain replay experiments. The following comparison added labels from approaches with visible pole bases and used a separate set of reviewed flights. [Whole-flight results](#focused-approach-training-and-whole-flight-replay)

## Focused approach training and whole-flight replay

Reviewed three frames before the first sustained steering segment in each of six training flights, plus one exit frame from each flight. The approach frames were approximately 0.85, 0.45, and 0.05 seconds before the steering segment. The exit frames contain netting, guards, and video interference. Grounding DINO proposed 93 boxes. Review kept 70 and added three missed poles, with 46 approximate base marks and five verified pole-free frames. The merged training set has **77 images, 201 boxes, and 120 base marks**. The original images, review decisions, labels, and evaluation windows are local under `il_dataset/approach_review/`.

Trained the same grayscale CNN for 1,600 steps at the same settings and a 0.25 replay cutoff. Replayed all 1,454 frames in trials 04, 26, 32, and 38, which were all held out from pole-detector training. The first three were in the imitation policy's original training split. Marked five visually blocked windows and six visually clear windows before looking at detector output. The 352 reviewed frames include clear gaps with visible side poles as well as pole-free finishes. The replay processes the whole stream and scores only those windows. A confirmed alert requires two consecutive image-region hits within 150 ms.

| Candidate | Blocked windows with an alert | Blocked windows still alerting at the end | Clear windows with an alert | Replay CPU p95 |
| --- | ---: | ---: | ---: | ---: |
| Blue/red masks | 5/5 | 4/5 | 1/6 | 1.82 ms |
| Seed CNN, 11 training images | 5/5 | 4/5 | 1/6 | 4.09 ms |
| Expanded CNN, 53 training images | 5/5 | 3/5 | 1/6 | 3.96 ms |
| Approach CNN, 77 training images | 5/5 | 4/5 | 2/6 | 3.74 ms |

The approach CNN first alerted 616 ms before the end of the blocked trial 38 window. The seed alerted 108 ms before the end and the 53-image checkpoint alerted on the final frame. The blue/red cue alerted 670 ms before the end. Every candidate also alerted briefly in a visually open gap in trial 32, where a side pole and video interference overlap the image region. The approach CNN's extra clear-window alert in trial 38 came from the tall box around a pole to the right of the gap grazing the center region. The review measures visual alerts and their timing relative to each window's end. Physical clearance and flight success require separate tests.

On the older diagnostic set, the approach CNN improved from 9/14 to 10/14 original box matches and from 2/14 to 4/14 simulated green matches versus the 53-image checkpoint. Image alerts improved from 2/4 to 3/4 blocked clips and increased from 0/7 to 1/7 clear clips. Trial 13 frame 154 remained a miss. The approach CNN boxed the blocker in three of four earlier manually marked frames, but returned no base for those boxes. Its early alerts dropped out before the reviewed frame. A box touching the image corridor is too coarse to decide whether a pole sits in the forward path.

Use a base-aware forward alert as the next offline comparison. Check the trial 32 and trial 38 clear-gap failures alongside trial 13. Use the fixed image cue as a reference and validate any revised alert on additional independently reviewed footage before using it for steering.

Run the full-flight replay with a local reviewed window list. Each row specifies integer `trial`, `first_frame`, and `last_frame` values, and `review` of `blocked` or `clear`. Review windows must be disjoint within a flight. Run without `--checkpoint` for blue/red masks and supply a checkpoint for a CNN. Reports include sampled and alerting frame counts, the first alert in each reviewed window, and whether the alert persists through its last recorded frame.

```sh
python image_pole_detector.py --labels il_dataset/approach_review/reviewed_train.json \
  --steps 1600 --output staff_pole_detector_approach_1600.pt
python pole_flight_replay.py --windows il_dataset/approach_review/holdout_windows.json \
  --checkpoint staff_pole_detector_approach_1600.pt \
  --out il_dataset/approach_review/holdout_approach.json
```
