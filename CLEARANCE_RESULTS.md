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

Run the comparison with `clearance_replay.py`. The case manifest, complete report, and generated overlays are local to the staff dataset workspace.

## Color cue experiment

Run `python color_pole_replay.py --cases il_dataset/clearance_review/cases.json --out il_dataset/color_pole_review` to replay blue and red masks. The detector looks for tall connected regions and uses their visible bottoms as candidate bases. The offline tracker uses recorded poses to keep estimates that agree across recent frames.

| Test on the five box-labeled validation frames | Pole boxes matched |
| --- | ---: |
| Original staff frames, blue/red detector | 11/14 |
| Simulated green poles, blue/red detector | 0/14 |
| Simulated green poles, green detection enabled | 1/14 |

A match required at least 30% box overlap by intersection over union, with one proposal per reviewed box. The green test changes the hue of saturated blue/red pixels inside the reviewed boxes. It measures sensitivity to a synthetic color shift.

Processing took about 2 ms at the 95th percentile on CPU, excluding playback file reads and live capture or radio. The color-based image alert caught 3/4 blocked cases and triggered on 1/7 clear cases across all reviewed clips, matching the old region's counts. On the two calibrated blocked clips, the color bases and short tracks gave no confirmed ground alert. The color mask found both poles in the key miss but their bases were unavailable by the reviewed frame. The glitch clip produced seven proposals and no confirmed image alert.

Use color as a candidate cue. The green stress test and clearance results leave a need for a detector that learns pole shape and identifies the base across colors.
