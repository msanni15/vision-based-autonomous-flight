# Crazyflie demonstration audit

The local Git repository already points at the project's GitHub repository. Run the audit from the repository root with `python3 audit_demonstrations.py`. The script uses the standard library and reads the original logs and metadata. It matches the loader's leading and trailing hover trim, keeps hover within trials, and counts transitions only between adjacent retained frames of the same trial.

## Dataset and trajectories

The 38 demonstrations contain 13,733 logged frames. Trimming 834 leaves **12,899**. All retained image paths exist and all trials were recorded with a 110-row crop. The audit checks path existence. Video review is still needed to assess static, overlays, and demonstration quality.

| Per-trial measure | Min | Median | Max |
| --- | ---: | ---: | ---: |
| Retained frames | 240 | 337 | 522 |
| Retained duration (s) | 13.24 | 18.76 | 30.75 |
| Net forward displacement (m) | 2.03 | 3.07 | 3.36 |
| Horizontal path length (m) | 2.54 | 3.79 | 5.43 |

Duration spans the first through last retained timestamp. Distances use the onboard position estimates. Horizontal path length sums the XY displacement between consecutive samples and can include estimator noise. Trial 19 had the most frames and the longest horizontal path. Trial 38 had the longest duration, the least forward progress, and spent 50.1% of its frames moving purely sideways. Review trial 38's video and goal outcome before deciding whether to use it.

## Commands and transitions

| Command | Frames | Share | Trials with command | Median consecutive frames |
| --- | ---: | ---: | ---: | ---: |
| Forward | 8,284 | 64.2% | 38 | 29 |
| Forward-right | 1,338 | 10.4% | 35 | 5 |
| Forward-left | 1,292 | 10.0% | 33 | 8 |
| Right | 1,177 | 9.1% | 24 | 15.5 |
| Left | 750 | 5.8% | 18 | 16 |
| Hover | 58 | 0.4% | 11 | 1 |

The six classes contain five movement commands and hover. The horizontal command components are zero or ±0.2 m/s, with zero vertical velocity and yaw rate throughout. Individual class shares are rounded.

Only 461 of 12,861 adjacent pairs changed commands (3.6%). The most common changes were forward → forward-left (70), forward-right → forward (68), forward → forward-right (66), and forward-left → forward (61). Same-side changes between diagonal and purely sideways commands also occurred. Short diagonal runs and one-frame hover runs are worth inspecting around key changes. A timing offset could shift the labels of short maneuvers, and 44 sampling intervals exceeded 100 ms.

## Piloting styles

| Collector | Trials | Frames | Purely sideways | Diagonal |
| --- | ---: | ---: | ---: | ---: |
| AH | 20 | 5,945 | 3.9% | 35.4% |
| JG | 13 | 5,071 | 26.0% | 1.1% |
| KO | 5 | 1,883 | 20.0% | 25.1% |

AH mostly steered around obstacles while continuing forward. JG used more purely lateral maneuvers, including 40.8% sideways in trial 19. KO used both styles, with diagonal motion ranging from 7.0% to 44.8% across trials. The recorded collector differences may also reflect course layouts or session conditions. Without comparing matched scenes, the logs alone cannot establish that two pilots chose different actions from the same view.

## Recommendations

- **Evaluate obstacle avoidance explicitly.** Always predicting forward gets 64.2% on the pooled original frames and gives no avoidance behavior. Report per-class recall and a confusion matrix, and inspect predictions around the first evasive command. Keep whole trials together and hold out entire layouts or sessions when you can identify them. Use a collector holdout as an additional test for changes in steering style.
- **Collect consistent demonstrations and recovery examples.** Use one steering convention on varied pole layouts, including runs from slightly off-center positions and clean corrections. Review footage for delayed or accidental key changes. Compare performance with and without mixed-style trials before discarding them. The logs cover piloted trajectories, while the deployed policy may drift into views rarely visited by a pilot.
- **Check changes in appearance.** The loader already offers label-aware mirroring and mild geometric and color augmentation. Test separately under changed lighting and obstacle colors. Check that the receiver overlay stays outside the crop and the camera angle resembles the original setup.
- **Verify the control loop in stages.** Use the project notebook to identify the receiver and verify live 640×480 frames. Then use the project keyboard controller to check radio connection, estimator convergence, hover, movement directions, and landing. When a policy exists, reuse the saved crop, image size, and action mapping, and measure how long camera capture through inference takes with command output disabled. Before a supervised course flight, verify operator landing, a timeout, and handling for stale or missing frames. Set the goal and landing condition from the physical course because the demonstrations stop before descent and their endpoints vary.
