# Course references for the Crazyflie project

Use the filenames and page numbers below in the course materials. Share the official course folder with teammates who have access.

| What you're working on | Where to look | How it applies |
| --- | --- | --- |
| Behavior cloning and loss | `Lecture16_notes.pdf`, pp. 1–3, and `Lecture16_slides.pdf`, slides 5–6 and 13–14 | Pair observations with expert actions. A camera-only classifier with cross-entropy is a straightforward first baseline for the six logged commands. The notes explain why averaging across valid left and right maneuvers can produce a poor command. |
| Augmentation and model choice | `Lecture20.pdf`, slides 22–24 and 33–36 | Compare the course loader's color jitter, affine transforms, and action-aware mirroring with the lecture examples. Consider inference latency when choosing the model. Slides mention 40 planned demonstrations. The downloaded dataset has 38, which we will use for the first run. |
| Distribution shift and later data collection | `Lecture20.pdf`, slides 4–20 | Review error accumulation and DAgger when planning recovery data once we have a working policy. The first training run uses the fixed staff dataset. |
| Hover and state estimation | `Lecture7_slides.pdf`, slides 5–7, and `Lecture9_slides.pdf`, slides 3–4 | Review feedback for hovering and the role of optical flow in localization. Use the course Crazyflie infrastructure for flight control and camera frames for policy input. |
| Demo-day scoring | `Lecture20.pdf`, slides 29–30 | Four flights cover nominal, changed lighting, and changed obstacle color. Scoring uses forward progress along X before collision and averages the best three flights. |
| Optional follow-up on action models | `Lecture17_slides.pdf` and `Lecture17_notes.pdf` | Flow matching is an option to revisit after establishing the classifier baseline. |

The [course starter README](https://raw.githubusercontent.com/Princeton-Introduction-to-Robotics/F2026/main/FinalProject/README.md) is the reference for camera setup, the dataloader, and flight-time preprocessing. See [the dataset report](DATASET_REPORT.md) for the measured class balance and piloting styles.
