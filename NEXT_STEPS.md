# Next steps

Where the project stands, and what to do in what order. Measured results and
their reasoning are in [TRAINING.md](TRAINING.md); the project overview is in
[HANDOFF.md](HANDOFF.md).

## Where things stand

The model to fly is **`policy_25ep_merged.pt`**, committed to this repo. Scored
on 18 held-out whole flights:

| | Value | For comparison |
| --- | ---: | --- |
| Direction accuracy | 0.660 | always flying straight: 0.643 |
| Steer recall | 0.497 | |
| False steer | 0.250 | |
| Forward recall | 0.750 | |
| Forward-left / forward-right recall | 0.496 / 0.497 | |

Three things are settled:

- **Training length.** Both models peak at epoch 4–6 and overfit after. Train
  for about 6 epochs on full frames, not 25.
- **The data is the limit, not the model.** Four architectures, two class sets
  and two training budgets all land within 0.02 of flying straight.
- **The flight tools are ready.** `fly_policy.py` has `--forward-penalty`,
  `--smooth` and `--max-sideways`; `fly_dagger.py` records corrections;
  `preflight.py` checks camera, checkpoint, latency, radio and battery.

**The one big gap: nothing has flown under policy control.** Every number above
comes from recorded footage. Demo day scores real flights.

## 1. Fly it. Today if possible

This is worth more than any further offline work. Go in three stages.

**a) Check the hardware.** Use your receiver's camera index for `N`.

```sh
python preflight.py --camera N --checkpoint policy_25ep_merged.pt --group 1
```

Run it on an otherwise idle laptop. Training or a backup in the background will
fail the latency check for reasons that have nothing to do with the policy; it
prints the load average when that happens.

**b) Preview with the motors off.** Carry the drone through the course by hand
and watch the printed commands.

```sh
python fly_policy.py --camera N --checkpoint policy_25ep_merged.pt \
    --forward-penalty 0.25 --smooth 3
```

You are checking that it says *left* near a pole on the right, and *right* near
a pole on the left. If it does not, stop here — flying will not fix it.

**c) Fly.** Measure the course from the start line to the goal box first.

```sh
python fly_policy.py --camera N --checkpoint policy_25ep_merged.pt \
    --forward-penalty 0.25 --smooth 3 \
    --fly --group 1 --seconds 60 --min-forward A --max-forward B
```

- `A` (`--min-forward`): about 85% of the measured distance, so the white-tape
  detector cannot land you early.
- `B` (`--max-forward`): slightly past the goal.
- `--seconds 60`: the 30 s default can cut a slow flight short. There is no time
  limit in the scoring, but there is one in this script.

Keys during flight: `l` lands and saves, `n` lands and discards, `esc` cuts the
motors.

## 2. Fly "always forward" once, as a baseline

A drone that never steers, on the same course. This gives the real floor score
and shows whether the policy beats it **in the air** rather than on a
validation set. It is also the single most convincing number for the slides: the
offline gap is only 0.660 against 0.643, so the honest question is whether that
survives contact with a real course.

## 3. Make every later test flight a DAgger flight

Once basic flight works, switch to `fly_dagger.py`. Fly the policy, take over
whenever it is about to get something wrong.

```sh
python fly_dagger.py --camera N --checkpoint policy_25ep_merged.pt \
    --fly --group 1 --min-forward A --max-forward B --seconds 60
```

**One thing to watch.** It labels frames where you pressed nothing with the
policy's own command — silence counts as agreement. That is wrong in the half
second before you react to a mistake, where the policy was already going astray
and you had not caught it yet. Those frames teach the policy to repeat the
error.

So when retraining, prefer the frames marked `"intervention": true` in
`data_log.json`, added to the existing 87 flights, rather than the whole DAgger
trial.

## 4. Record the demos the dataset is missing

Each batch closes a gap that the tools in [tools/](tools/) actually measured, or
covers a demo-day condition.

| Batch | Size | Why |
| --- | ---: | --- |
| Forced-middle layouts | ~10 | 47 of 87 flights never cross the centreline. No demo threads between two poles. |
| Off-centre starts | ~10 | Only 7 of 87 start off-centre by more than 0.3 m. This is the state the drone will drift into. |
| Lights partly off | ~10 | Covers the changed-lighting flight. Brightness across the 87 trials runs 97–150 (median 133), which is ordinary variation — there is no dim flight in the data. |
| A third pole colour | ~10 | See the warning below. |

Then retrain for **6 epochs**, not 25:

```sh
python train_policy.py --trials 1-107 --trim-preroll --pretrained --merge-sideways \
    --architecture mobilenet-v3-small --image-size 144 256 \
    --color-aug course --device mps --workers 4 --epochs 6 \
    --output policy_next.pt
python tools/recall_tools.py policy_next.pt
```

### Warning: the changed-colour flight is not covered

[TRAINING.md](TRAINING.md#recovering-the-pole-detector) reports that the **pole
detector** needs no special handling for a colour change. That is true, and it
is only true of the detector, which converts to grayscale before doing anything.

**The policy is a colour network, and it has only ever seen blue and pink
poles.** If demo day uses green or orange, that is genuinely new input. Wrapping
a few poles in coloured paper and recording ~10 demos is the cheap fix.

Best-3-of-4 scoring is also a safety net: if one flight has to be dropped, the
colour flight is the natural candidate.

## 5. Rehearse the demo-day run

Four flights in a 20-minute slot. The slot is the only real time pressure in the
scoring, so practise the turnaround:

- A fresh battery per flight, charged in advance
- Spare propellers, and a known-good spare drone if there is one
- The exact commands saved in a text file, ready to paste — not retyped
- Decide in advance who flies, who watches the laptop, who resets the course

## 6. Slides

Four or five. [TRAINING.md](TRAINING.md) already has the narrative, and the
honest results are the interesting ones:

1. The task, and behaviour cloning as six (then three) discrete commands
2. The coverage gap — 47 of 87 flights never cross the centreline — as the
   reason the policy plateaus just above flying straight
3. What did not work and why: strong colour augmentation, the spatial head,
   longer training. Each was measured and rejected.
4. What did: merging the sideways commands, masking hover, the forward penalty
5. Flight results, against the always-forward baseline from step 2

## Housekeeping

- **Back up `il_dataset/` trials 39–87 to Drive.** 1.9 GB, and they exist on one
  laptop. The staff trials 1–38 can be re-downloaded; these cannot be reflown.
- **Watch disk space.** Around 2.2 GB free as of 12 December, and the existing
  87 trials take 2.9 GB. Another session that size will not fit.
