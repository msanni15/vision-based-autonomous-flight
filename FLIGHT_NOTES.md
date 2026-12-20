# Flight notes — model comparison

Arrangement is NOT recorded in any log file. It has to be written down here.
All flights at `--forward-penalty 0.1 --smooth 3` unless noted.
Course length along X is 2.89 m.

## Arrangement A — two diagonal lines, 5 poles

| Trial | Model | Frames | Duration | Interv. | Max X | Pilot impression |
|---|---|---|---|---|---|---|
| 34 | run_a_control | 280 | 18.7 s | 0 | 3.07 m | (repeat of 36) |
| 35 | policy_25ep_merged | 282 | 18.9 s | 0 | 3.11 m | more decisive; maybe too committed near close obstacles |
| 36 | run_a_control | 271 | 18.3 s | 0 | 3.22 m | unsure on turns; keeps turning L/R very close to the obstacle while deciding |
| 37 | run_f_colorpoles | 292 | 19.4 s | 0 | 3.10 m | also decides late, but more sure than run_a_control |

All four completed the full course with zero pilot corrections.

## Arrangement B — X, 5 poles

| Trial | Model | Frames | Duration | Interv. | Max X | Pilot impression |
|---|---|---|---|---|---|---|
| 38 | (see below) | | | | | |
| 39 | run_f_colorpoles | 290 | 19.2 s | 0 | 3.10 m | |
| 40 | run_f_colorpoles | 305 | 20.0 s | 0 | 3.11 m | |
| 41 | policy_25ep_merged | 309 | 20.3 s | 0 | 3.13 m | |
| 42 | run_a_control | 303 | 20.0 s | 0 | 3.15 m | **medium-tight gaps: did very well** |

NOTE: exact trial -> arrangement mapping for 38-42 still needs confirming.
Colour model is poor at avoiding RED poles, good at BLUE (pilot observation,
arrangement B). Untested hypothesis: the HSV pole mask may not detect red/pink
poles, so only blue poles were ever recoloured during training.

## Arrangement C — tight gaps, 5 poles

| Trial | Model | Frames | Duration | Interv. | Max X | Pilot impression |
|---|---|---|---|---|---|---|
| | | | | | | |

## Earlier flights, Dec 19 — arrangement UNKNOWN

Open question: were any of trials 30-33 flown with paper on the poles?

| Trial | Model | Penalty | Frames | Max X | Note |
|---|---|---|---|---|---|
| 28 | run_a_control | 0.1 | 203 | — | crashed; z sank 0.52 -> 0.07, Flow deck lost tracking |
| 29 | — | — | 172 | — | no data_log.json, unusable |
| 30 | ? | ? | 132 | | |
| 31 | run_a_control | 0.1 | 314 | | |
| 32 | policy_25ep_merged | 0.35 | 102 | 0.25 m | penalty experiment |
| 33 | run_a_control | 0.21 | 141 | 1.36 m | penalty experiment |

## What can be measured from the logs

Directly available per frame: `policy_action`, flown `action`, `intervention`,
full state (x,y,z,vx,vy,vz,roll,pitch,yaw), `image_path`.

Recoverable by replaying saved frames through the checkpoint: top-1 probability,
margin between first and second choice, fraction of low-confidence frames.

Not recorded anywhere: pole arrangement, whether paper was on the poles.

## Dead end: slowing the forward speed

Tried scaling vx and vy together at flight time (0.2 -> 0.14 m/s) to make Control A's
turns less abrupt. Flew much WORSE. Reverted; `fly_dagger.py` is back to the
committed version and has no --speed-scale flag.

Do not retry this. Whatever makes Control A feel abrupt, it is not the forward speed.

## CONFIRMED: red-pole weakness is real

Accuracy by dominant (nearest, largest) pole colour, run_a_control's full 22-trial
validation split, 2595 frames sampled every 3rd frame, penalty 0.1:

| model | blue n=1179 | red n=273 | pink n=340 |
|---|---|---|---|
| run_a_control      | 0.651 | 0.495 | 0.588 |
| policy_25ep_merged | 0.668 | 0.520 | 0.553 |
| run_f_colorpoles   | 0.657 | **0.553** | 0.582 |

- All models are ~15 points worse on red than blue. The pilot's in-flight
  observation was correct.
- run_f_colorpoles is the BEST on red, +5.8 points over run_a_control. First real
  evidence the pole-recolour augmentation does something useful.
- => For any flight where the poles are not blue, fly run_f_colorpoles.

NOT a data coverage problem: across all 129 trials the dominant pole is
blue 68.3%, pink 16.8%, red 14.2%. 32 of 128 trials are red/pink dominant
(mostly trials 39-65, the pilot's own demos).

NOT a mask problem: pole_mask catches 89% of red pole pixels vs 76% of blue.

Caveat: red and blue frames come from different trials, so part of the 15-point
blue-vs-red gap may be trial difficulty rather than colour. The model-vs-model
comparison on identical red frames is unaffected.
