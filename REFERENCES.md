# Design references

The ideas behind each part of the project, and how they apply here.

| Topic | How it applies |
| --- | --- |
| Behavior cloning and loss | Pair observations with expert actions. A camera-only classifier with cross-entropy is a straightforward first baseline for the six logged commands. Averaging across valid left and right maneuvers can produce a poor command, which is why we classify instead of regressing. |
| Augmentation and model choice | The loader applies color jitter, affine transforms, and action-aware mirroring. Inference latency matters when choosing the model. The first training run used the 38 original demonstrations. |
| Distribution shift and later data collection | Errors accumulate once the drone leaves the states a pilot visited. DAgger collects recovery data there once a working policy exists. |
| Hover and state estimation | Feedback control holds the hover, and optical flow supports localization. The Crazyflie firmware and `cflib` handle flight control; camera frames are the policy input. |
| Evaluation scoring | Four flights cover nominal conditions, changed lighting, and changed obstacle color. Scoring uses forward progress along X before collision and averages the best three flights. |
| Optional follow-up on action models | Flow matching is an option to revisit after establishing the classifier baseline. |

See the [README](README.md) for camera setup, the dataloader, and flight-time preprocessing, and [the dataset report](DATASET_REPORT.md) for the measured class balance and piloting styles.
