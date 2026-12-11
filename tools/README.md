# Analysis tools

Scripts used to audit the demonstration dataset and to score trained policies.
They are read-only: none of them modifies `il_dataset/` or any checkpoint.

Run them from the repo root with the project environment:

```bash
conda activate mae345-il
python tools/coverage.py
```

Every script finds the dataset at `./il_dataset` by default. To point one at a
different folder (for example a fresh recording session that has not been merged
into the dataset yet), set `IL_DATASET`:

```bash
IL_DATASET=~/Downloads/F2026-main-6/FinalProject/imitation_data python tools/style.py
```

## Scoring a policy

| Script | What it reports |
| --- | --- |
| `recall_tools.py CHECKPOINT.pt` | Per-class recall on the checkpoint's own held-out flights, **direction accuracy** (left / straight / right, so models with different class sets stay comparable), the always-straight baseline to beat, and a sweep of the forward-logit penalty that trades steering recall against false steers. |

Direction accuracy is the number that matters. Plain accuracy is dominated by the
forward class, which is ~60% of all frames, so a model that always flies straight
already scores about 0.62 there.

## Auditing coverage and labels

| Script | What it reports |
| --- | --- |
| `coverage.py` | Lateral spread, start offsets, centreline crossings, forward extent. This is the script that showed the dataset has almost no gap-threading: median 0 crossings. |
| `strategy.py` | Cross-references `staff_onset_review.csv` to split steering onsets into obstacle avoidance vs goal-seeking vs ambiguous. |
| `gapmeasure.py` | How many frames a gap-filling relabel would actually touch, at each gap width. |
| `dud.py` | Flights with no forward progress (finds `trial_33`, 288 frames, dX = 0.00 m). |
| `newdemos.py` | Compares a new recording batch against the existing dataset on every quality axis. |

## Checking pilot and hardware bias

| Script | What it reports |
| --- | --- |
| `tilt.py` | Roll and pitch during steady forward flight, per collector. |
| `camtilt.py` | Camera-mount tilt estimated from the image itself (Canny + Hough on floor lines). |
| `drift.py` | Achieved lateral velocity per command, to separate a drone that pulls to one side from a pilot who steers to one side. |
| `taps.py` | Short single-frame command taps, and whether they follow motion in the same direction (key re-presses) or the opposite (drift corrections). |
| `preroll.py` | Flights that begin with pure sideways motion before any forward command. |
| `style.py` | Per-collector command shares and steer ratios. |
| `audit_red.py` | Frame counts, crop sizes, missing images and timing gaps for a raw recording folder. |

The repo's own `audit_demonstrations.py` is the authoritative dataset audit and
regenerates `DATASET_REPORT.md`; the scripts here answer narrower questions it
does not cover.
