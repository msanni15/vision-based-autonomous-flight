# Staff-only camera baseline

From the repository root, in the course's `mae345-il` environment:

```sh
python train_policy.py
```

The script uses trials 01–38 from `il_dataset/`. The default seed holds out eight complete trials (01, 13, 14, 23, 24, 29, 36, 38), leaving 30 for training. The input is a single RGB frame resized to 72 × 128 after the course crop. The CNN predicts one of the loader's six commands. Training uses the loader's augmentation and inverse-square-root class weights with cross-entropy to reduce the effect of the forward-command majority.

Each epoch prints accuracy, mean per-class recall (balanced accuracy), per-class recall, and a confusion matrix with true classes on rows. The printed action set gives the class order. The best validation balanced accuracy selects the `staff_policy.pt` checkpoint. The checkpoint includes the model weights, preprocessing settings, command mapping, split, and validation metrics. Staff recordings and checkpoint files are kept locally by the existing Git ignore rules.

Validation measures imitation on held-out staff footage. It does not measure closed-loop flight, and the same validation split is used to select the checkpoint. For hardware evaluation, first verify live preprocessing and prediction timing with motor commands disabled.
