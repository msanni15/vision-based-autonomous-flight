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
- **The data is the limit, not the model.** Three heads, two class sets and two
  training budgets all land within 0.02 of flying straight.
- **The flight tools are ready.** `fly_policy.py` has `--forward-penalty`,
  `--smooth` and `--max-sideways`; `fly_dagger.py` records corrections;
  `preflight.py` checks camera, checkpoint, latency, radio and battery.

**Superseded on 16 December: it has now flown.** See
[the flight session](TRAINING.md#first-flights-16-december). The numbers above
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

## Possible idea, parked: let it pause after passing a pole

**Not a decision.** This is an idea from the flight line on 16 December,
written down so it is not lost. Revisit it after the first retraining —
the retrained model may not have the problem, in which case none of this
is needed.

**The observation, 16 December**, from the first flights with a working camera.
The drone clears one pole, carries on forward, and only *then* starts deciding
about the next one. By the time it commits, it is already close, so the turn
comes late or comes too large, and it ends up heading at the obstacle rather
than around it. The suggestion from the flight line: make it pause briefly after
clearing a pole, look, then move — take the course in steps instead of one
continuous run.

### We trained it not to do this

Two deliberate choices removed every form of "wait" from the model.

**`--merge-sideways`** relabels each pure-sideways frame — the pilot sliding
across without advancing, which is precisely stop-and-reassess — as a forward
diagonal. From `dataloader.py`:

> A pure sideways slide makes NO forward progress, and demo day scores progress
> along X. Relabel 'slide left/right' as 'forward-left/right': same steering
> decision, but the drone keeps advancing while it dodges.

**Hover is masked at flight time** in `fly_policy.py`, because hovering scores
zero coverage. The model would not pick it anyway — hover recall is 0.000.

So `policy_25ep_merged.pt` has no command meaning "wait". Every action in its
set moves forward at 0.2 m/s. The behaviour being asked for is not missing by
accident; it was traded away.

### What the trade was worth

`tools/coverage.py` measured the frames `--merge-sideways` converts: **2,682
across the 87 flights, 9.9% of all flight time, about 26.8 m of course never
travelled.** That is what pausing costs, against a score that is distance along
X. The trade may still be right. It is worth making knowingly.

### Before changing the model, re-check the lag

The flights that produced this observation ran at **15.7 Hz, not the designed
20 Hz**, because macOS Low Power Mode was throttling inference to 31.8 ms. Each
command was held 64 ms instead of 50, so every decision landed about a quarter
of a second late. With Low Power Mode off, inference is 20.8 ms and the loop
runs near 20 Hz.

Some of "it commits too late" may simply have been that lag. Fly it again at
20 Hz and see how much of the problem survives before retraining anything.

### First observation, 16 December

Three flights in a row on the same course: **the first two hit an obstacle, the
third flew it correctly.** One clean run in three. Too few flights to read much
from, and we have no record of which checkpoint flew them — `fly_dagger.py`
does not store the checkpoint name in `metadata.json`, which is worth fixing
before any more comparisons.

### If we come back to it, in order of cost

1. **Fly `policy_25ep.pt`, the six-class model.** It already exists, already
   trained, and keeps the pure-sideways commands — so it *can* stop and slide.
   Direction accuracy 0.656 against the merged model's 0.660, which is noise.
   Costs one flight and no training. Do this first.
2. **`--max-sideways N` in `fly_policy.py`.** The middle ground: allow a pause
   of N frames, then force the matching forward diagonal so it cannot stall at
   zero progress. Written and verified offline, never flown. Note it is **not**
   implemented in `fly_dagger.py`, so a flight testing it is not a DAgger flight.
3. **Record demonstrations that contain the pause.** Approach a pole, stop,
   look, then go around. Behavior cloning reproduces what is in the data, so if
   we want a pause the pilot has to fly pauses. Train without
   `--merge-sideways`.

### Related, already tried

`--label-shift` attacked the same symptom from the other end — labelling each
frame with the command from N frames later, to cover the pilot's reaction time.
Measured, no effect.
[Write-up](TRAINING.md#shifting-the-labels-to-cover-reaction-time-tried-no-effect)

### Decide after retraining

Leave this parked until the DAgger corrections and the missing demo batches have
been folded in and a new model trained. If the retrained policy still commits
too late, come back to this list. If it does not, the idea costs nothing to have
written down.

## Open problem: two poles at the same distance, one each side

**The case.** Demo day may put two obstacles at the same X from the start, one
left and one right, so the only route is between them. We should assume it
will.

**We have never trained for it and never flown it.** `tools/coverage.py` over
all 87 demonstrations: **47 of 87 flights never cross the centreline**, only
7 of 87 start off-centre by more than 0.3 m, and **no demonstration threads a
gap between two poles.** This is the single clearest hole in the dataset, and
a gap in the middle is the exact manoeuvre it leaves uncovered.

### Why it is hard, in the course's terms

The correct action is usually **forward** — straight down the middle. But the
policy does not reason about a gap; it reacts to what it sees. A pole on the
left argues for forward-right, a pole on the right argues for forward-left, and
both are visible at once.

That is **multimodality**: two valid-looking answers for one view. Cross-entropy
handles it in one of two ways, and only one is safe.

- **Averaging to straight** — correct here, by luck rather than understanding.
- **Flip-flopping** — steer left on one frame, right on the next, zig-zag into
  one of the poles. This is the failure to fear, and it is what the
  `--forward-penalty` makes *more* likely, because the penalty exists
  specifically to stop the model answering "straight".

So the flag that helps on single poles works against us on a centre gap.

### Ideas, cheapest first

**1. Raise `--smooth` for this case.** A majority vote over 5 or 7 frames damps
left-right oscillation. Costs nothing, no retraining, and is a single flag.
Downside is lag: at `--smooth 7` a genuine turn takes 0.35 s to win. Try first,
because it is free.

**2. Detect the conflict and force straight.** The signature of poles on both
sides is that forward-left and forward-right both score highly and score close
to each other. A rule in `Policy.command`:

```
if min(left, right) > forward - margin and abs(left - right) < tie_band:
    choose forward        # poles both sides: thread the gap
```

This also suspends the forward penalty exactly when the penalty is harmful. No
retraining, and it can be swept offline on recorded frames before any flight.
Two parameters to tune, `margin` and `tie_band`.

**3. Use the pole detector as a second opinion.** `pole_detector_1600.pt` finds
pole bases and already scores 10 of 14 on the held-out frames. If it reports two
bases straddling the image centre, command forward and ignore the policy's
steer. Inference now runs at 20.8 ms against a 35 ms budget, so there may be
room for both — **measure it, do not assume**. More work than 1 or 2, and the
most likely to actually be right.

**4. Record forced-middle demonstrations.** The fundamental fix, already
batch one in the list above: about ten flights where the only way through is
between two poles. Behavior cloning cannot produce a manoeuvre absent from its
data, and no amount of decision-rule tuning substitutes for having flown it.

**5. Frame stacking.** `frame_offsets` already exists in the loader and the
checkpoint format. Giving the policy two or three frames of history may let it
commit earlier instead of reacting at the last moment. Untested.

### Suggested order

Try 1, then 2 — both are flags or a small decision rule, testable offline and in
one flight each. Record batch 4 regardless, since it helps every other case too.
Keep 3 in reserve for if 1 and 2 are not enough, and only after measuring the
combined latency.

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
