# CNN review and next steps

Review of `train_policy.py` and the results in `TRAINING.md`, `HANDOFF.md` and `DATASET_REPORT.md`, with a suggested plan before Demo Day.

## How the current CNN works

The policy is behavior cloning set up as classification (Lecture 16; Lecture 20, slides 33–36).

| Part | Current choice |
| --- | --- |
| Input | One RGB frame at 72 × 128 (half the course default of 144 × 256). Optional 3-frame stack (`--frame-history`) |
| Network | `CameraPolicy`: 3 conv layers (16 → 32 → 48 filters, stride 2 each) with ReLU, adaptive average pool to 3 × 5, one linear layer to 6 outputs. About 24,000 parameters, trained from scratch |
| Output | One of 6 commands: forward, forward-left, forward-right, left, right, hover |
| Loss | Cross-entropy with inverse-square-root class weights, so the 64% forward majority doesn't dominate |
| Training | AdamW, lr 1e-3, batch 64, 5 epochs on CPU. 30 staff trials train, 8 validation (seed 0). Checkpoint chosen by validation balanced accuracy |
| Experiments | Larger input, onset sampling, 3-frame history, auxiliary direction loss, direction-first decoding. `TRAINING.md` keeps the plain baseline in every comparison |

## What works well

- **Classification with cross-entropy is the right call.** The staff pilots steer differently around the same kind of obstacle: AH mostly curves diagonally, JG mostly slides sideways (`DATASET_REPORT.md`). This is the multimodality issue from Lecture 20, slide 36. Regression with MSE would average "left" and "right" into "straight", which flies into the pole.
- **Evaluation is careful.** Whole-trial splits, per-class recall, confusion matrices and onset replay, with the limitations stated.
- **Inference is fast.** About 0.8 ms on CPU, so there's a lot of room for a bigger model.

## Main issue: the model is underfit

- Validation accuracy is **56.2%**, while always predicting forward gets **63.6%** on the same split.
- Training loss was still falling at the last epoch (1.469 → 1.171), and almost every run selected epoch 4 or 5 as best.

The network is too small and trained too briefly to learn the task. All the later experiments were measured on this unfinished baseline, so their results can't show whether the ideas help. They're worth re-running on a stronger base model.

## Suggested changes, in priority order

### 1. Pre-trained backbone, GPU, more epochs

- Swap `CameraPolicy` for a small ImageNet-pretrained network (ResNet-18 or MobileNetV3-Small from `torchvision`) and replace its final layer with 6 outputs. The course loader already normalizes with ImageNet mean and std, so no extra preprocessing is needed. See Lecture 20, slide 35: "Pre-trained features (on ImageNet) can help".
- Train on Colab's free GPU (Lecture 20, slide 37) for 20–30 epochs at the course default of 144 × 256, and plot train and validation loss every epoch.
- Keep weighted cross-entropy and balanced-accuracy checkpoint selection.
- Measure camera-to-command time on the flight laptop. It has to stay well under 50 ms for the 20 Hz loop.

### 2. Prepare for the generalization flights

Two of the four Demo Day flights change lighting or obstacle color (Lecture 20, slide 29).

- The current augmentation uses `hue=0.05`, so training only ever shows blue poles. On the color flight the poles will be a color the model has never seen.
- Strengthen the training-only augmentation in `dataloader.py` (`_image_transform`, `augment=True` branch only): hue jitter up to 0.5, `RandomGrayscale`, and wider brightness and contrast ranges for the lights-off flight. That pushes the model to use pole shape rather than color.
- Don't change `preprocess_frame`. Flight-time preprocessing has to stay identical to validation preprocessing.

### 3. Write the flight script now

`HANDOFF.md` notes that autonomous flight and landing aren't implemented yet. Demo Day scores real flights (forward progress along X before a collision, average of the best 3 of 4), not validation accuracy.

- Follow the control-loop structure in `keyboard_control_IL.py`, with the model in place of the keyboard, and `preprocess_frame` with the saved `stats`.
- **Never send hover.** Mask the hover class at inference: hovering earns no forward progress.
- **Landing rule:** land once `stateEstimate.x` shows the drone has gone about as far forward as the demos. That's a median of about 3 m in `DATASET_REPORT.md`, but check it on the real course.
- **Safety:** an instant-land key (Ctrl-C → `mc.land()`), a loop time limit, and handling for missing or stale frames.
- Test in stages: run the model live with motors disabled, then hover only, then a supervised course run.

### 4. Then collect our own demos

- Use one consistent style: diagonal curves (`w`+`a` / `w`+`d`), as the course README recommends. Include varied pole layouts.
- Add recovery demos that start slightly off-center or close to a pole. These target distribution shift (Lecture 20, slides 4–6).
- Consider DAgger once a policy flies: label the states it actually visits (Lecture 20, slides 7–12).

### Optional experiments after 1–3

- Merging pure left and right into the diagonals (a 3-class policy: forward, forward-left, forward-right) to remove the style conflict between pilots. This only makes sense if diagonals give enough clearance for close poles.
- Smoothing predictions over the last few frames (for example, a majority vote) to cut one-frame flickers.
- Re-trying frame history and the direction loss on the pre-trained model.

## Deprioritize for now

The worksheet annotation and replay scoring in `HANDOFF.md` are careful work, but they measure agreement with pilots on recorded footage. With Demo Day close, steps 1–3 above matter more for the score.
