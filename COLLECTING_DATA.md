# Collecting flight data -- instructions for Ethan

Thanks for doing this. These are instructions for recording demonstration
flights for our vision-based Crazyflie project. They assume you can fly a
Crazyflie but have never used this repository.

You will record **25 keepable flights**. Each takes about two minutes; one
battery covers two or three. Budget two lab sessions.

Everything here is written for **Windows**.

**Use drone #1.** The drone number is its radio channel, so drone #1 means
`--group 1` in every command below. If you end up on a different drone, that
number changes everywhere and you should tell us.

## What you are actually doing

A neural network called `run_a_control.pt` flies the drone down a course of
poles using nothing but the camera feed. It is not very good yet. You fly with
your hands on two keys, and **whenever it is about to hit a pole, you take
over**. Those moments -- your corrections -- are the data. Each recording stores
both what the policy wanted and what you did instead.

So: a flight where you never touch the keys is nearly worthless, and a flight
where you corrected constantly is valuable even if it looked ugly.

---

## Part 1 -- Setup, once, before the lab

Please do this at home. It takes about 30 minutes and includes a driver install
you do not want to be attempting while a lab slot runs down.

### 1.1 Get the code

Use **Anaconda Prompt**, not PowerShell or cmd. (`conda activate` fails in a
plain PowerShell window unless conda has been initialised there, which is a
confusing error to debug. Anaconda Prompt avoids it entirely.)

```bat
git clone https://github.com/msanni15/vision-based-autonomous-flight.git
cd vision-based-autonomous-flight

conda create -n crazyflie-il python=3.11 -y
conda activate crazyflie-il
pip install torch torchvision opencv-python numpy cflib pynput Pillow
pip install jupyterlab matplotlib
```

The clone is about 76 MB and already includes `run_a_control.pt`, the model you
will fly. It does **not** include the demo images -- too large for GitHub.
That matters in Part 7.

Versions known to work, if pip gives you something that breaks:

```
torch 2.15.0   torchvision 0.29.2   opencv-python 5.1.0.95
numpy 2.4.6    cflib 0.1.34         pynput 1.8.2
```

You do **not** need a GPU. The flight scripts run the network on the CPU --
about 21 ms per frame, against a 50 ms budget. Part 3 measures this on your
machine.

### 1.2 Install the Crazyradio driver with Zadig

Without this, Python cannot see the dongle at all and nothing will fly.

1. Plug in the Crazyradio dongle.
2. Download Zadig from <https://zadig.akeo.ie> and run it as administrator.
3. **Options -> List All Devices.**
4. In the dropdown, select **Crazyradio PA USB Dongle**.
5. Set the driver box on the right to **libusb-win32**.
6. Click **Replace Driver**.

> **It must be `libusb-win32`, not WinUSB.** Zadig offers both and WinUSB is
> often the default suggestion, but on Windows `cflib` asks specifically for a
> `libusb0` backend, which only libusb-win32 provides. With WinUSB the dongle
> installs cleanly, Device Manager looks perfectly healthy, and Python still
> reports no dongle found.

> **Read the dropdown before clicking Replace Driver.** Zadig rewrites the
> driver for whatever device is selected. Pointed at your keyboard, trackpad or
> wifi adapter, it will break that device until you roll the driver back in
> Device Manager. Confirm it says Crazyradio.

Check it worked, with the dongle plugged in:

```bat
python -c "from cflib.drivers.crazyradio import _find_devices; print(_find_devices())"
```

- A list containing a `DEVICE` entry -- success.
- `[]` (empty list) -- the driver did not take. Replug the dongle and redo
  Zadig, making sure you chose libusb-win32.

This test checks the dongle only; the drone does not need to be switched on.
**Please send us the output of this one command before the lab session** -- if
it works, most of the rest is just following steps.

### 1.3 The keyboard

The scripts read keys with `pynput`, which needs no configuration on Windows.
Two notes:

- **Keep the terminal window focused while flying.**
- **Do not run the flight scripts as administrator.** An elevated terminal may
  not receive keys from non-elevated windows. Use a normal Anaconda Prompt.

This matters more than it sounds: if keys do not arrive you cannot correct the
drone **and cannot press `l` to save the flight**. The failure is silent. It has
already cost this project seven flights. Part 3 verifies it before you fly.

### 1.4 Stop Windows throttling the laptop

A throttled laptop drops the control loop from 20 Hz to about 15 Hz, which makes
the drone react a third of a second late. It flies visibly worse.

- **Keep the laptop plugged in for every flight.**
- Settings -> System -> Power & battery -> Power mode -> **Best performance**.

---

## Part 2 -- Check the camera with the test notebook

**The camera is usually index 0, but please confirm it rather than assuming.**
The repository has a notebook for exactly this.

```bat
conda activate crazyflie-il
cd %USERPROFILE%\vision-based-autonomous-flight
jupyter lab
```

That opens in your browser. Open **`camera_test.ipynb`**.

The notebook was written for the earlier teleop script and mentions the `crazyflie`
environment and `keyboard_control_IL.py`. Ignore those bits -- you only need
Parts 1, 2 and 3, and you should run them in `crazyflie-il`.

### Part 1 of the notebook -- find the index

**Plug the video receiver in first**, then run the scan cell. It tries indices
0 to 4 and shows one frame from each with its resolution.

- The receiver is the **640x480** one.
- Your built-in webcam is the 1920x1080 one. That is not it.

Note the receiver's index. **It is usually 0**, and every command below assumes
`--camera 0`. If the scan gives you a different number, substitute it
everywhere.

**If only the built-in camera appears:** unplug the receiver and plug it back in
**directly, not through a hub or dock**, close anything else that uses a camera
(Zoom, Teams, OBS, the Camera app), and run the cell again.

**If no index works at all, or opening takes many seconds** -- OpenCV on Windows
defaults to a video backend that often fails on USB capture devices. Close
Jupyter, and in Anaconda Prompt run this before retrying:

```bat
set OPENCV_VIDEOIO_PRIORITY_MSMF=0
```

You must set it again in every new terminal window. If you need it, **tell us**
-- it means we should fix it in the code rather than work around it.

### Part 2 of the notebook -- live view, and locking the receiver

Set `camera` to your index, then run the live-view cell. A window opens.

> **This is the step that matters most in the whole setup.** The receiver does
> not automatically lock onto the drone's camera. With the live window open and
> the drone powered on, **hold the receiver's left button** for a few seconds so
> it scans and locks on. Then wave your hand in front of the drone's camera and
> check the picture is actually yours.

If you skip this you get grey static that looks like a working video feed. We
once recorded seven whole flights on static before noticing. Press `q` to close
the window.

### Part 3 of the notebook -- crop check

The receiver draws a signal-strength overlay along the top of the picture, which
must not end up in the training images. The cell draws a red line at row 80 and
shows what would be saved.

**We record at 110 rows, not the notebook's default of 80.** All 107 of our
existing flights use 110, and so does the model. Set `CROP_SIZE = 110` in that
cell and confirm the overlay text sits above the red line. You do not need to
pass a crop flag to the flight script -- it reads 110 from the model
automatically -- but it is worth seeing that it is correct.

### Then close the notebook

> **Shut the notebook's kernel down before flying.** A running kernel keeps the
> camera open, and the flight script will fail with `No fresh receiver frames`
> while everything looks fine. In Jupyter: Kernel -> Shut Down All Kernels, then
> close the browser tab and stop `jupyter lab` in the terminal with Ctrl-C.

---

## Part 3 -- Test your keyboard without risking the drone

Do this once, on the ground, after the notebook is closed.

```bat
python fly_dagger.py --camera 0 --checkpoint run_a_control.pt ^
    --out helper_data --forward-penalty 0.25 --smooth 3 --seconds 10
```

There is no `--fly`, so nothing takes off. Hold the drone so its camera points
at the course. Lines will scroll past reading `policy [...]`. Now **hold the
`a` key**. They should change to:

```
PILOT  [0.2, 0.2, 0.0, 0.0]   (policy wanted [0.2, 0.0, 0.0, 0.0])
```

If you never see `PILOT`, go back to 1.3 -- the keys are not arriving, and that
must be fixed before flying.

This writes a junk recording. **Press `n` to discard it.**

---

## Part 4 -- Preflight, before every battery

```bat
python preflight.py --camera 0 --checkpoint run_a_control.pt --group 1
```

Expect 9 or 10 passes. Three lines matter.

**`Receiver is showing a picture -- saturation NN, brightness NN`**

| Reading | What to do |
|---|---|
| saturation 55-90 | Good. Fly. |
| saturation 10-25 | Warning. Look at the picture; if the course is visible, fly. |
| **saturation below 10** | **Stop.** The receiver is showing grey static, not video. Hold the receiver's left button again to re-lock it (Part 2), check the drone's camera has power, and check both antennas are attached. |

This check exists because of those seven static flights. **Saturation near zero
is the one reading that must stop you.**

In dim light -- the lights-off batch in Part 6 -- expect **saturation to stay
near 85 while brightness falls**, as low as brightness 10. That is normal, and
you should fly. Saturation is what detects a dead video link, not brightness.

**`Inference fits the control period`** -- the median should be comfortably
under 50 ms. If it fails, close Chrome and anything heavy, confirm 1.4, and
rerun. If it still fails, **tell us before flying** -- the data would be
recorded at the wrong rate.

**Battery voltage** -- fly only at **3.8 V or above**. Below that the drone is
sluggish and the flight is not worth recording.

---

## Part 5 -- The flight command

```bat
python fly_dagger.py --camera 0 --checkpoint run_a_control.pt ^
    --out helper_data --group 1 --fly ^
    --forward-penalty 0.25 --smooth 3 ^
    --seconds 30 --min-forward 2.45 --max-forward 3.10
```

(The `^` continues the line in Anaconda Prompt. You can also paste it as one
long line with the `^` characters removed.)

It arms, takes off, hovers three seconds to settle, then flies itself.

### Controls -- only two flying keys

**Use `a` and `d` only.** The drone is already flying forward on its own, so a
correction is only ever "go left" or "go right".

| Key | Effect |
|---|---|
| **`a`** | steer **left** -- hold it, release to hand control back |
| **`d`** | steer **right** -- hold it, release to hand control back |
| **`l`** | stop, **SAVE**, land |
| **`n`** | stop, **DISCARD**, land |
| `esc` | emergency stop, cuts motors -- the drone drops |

> The script also accepts `w`, `s`, `space`, `c`, `q` and `e`. **Please do not
> use them.** Pressing `w` or `s` overrides forward speed, `q`/`e` yaw the drone
> and break the straight-ahead camera view the model depends on. Every
> correction in our existing data is pure `a` or `d`, and mixing in other keys
> would make this batch inconsistent with it.

Use `esc` only if the drone is heading for a person.

### How a flight ends

By itself, on `white floor square confirmed`, `forward travel limit` (3.10 m),
or `flight time limit` (30 s). **All three are fine.** The drone does not need
to reach the white square -- please do not fly it into a pole trying to get
there.

Then press `l` to save. It prints:

```
Recording to helper_data/trial_04
...
Saved helper_data/trial_04
  612 frames over 30.6s
  82 corrections (13%)
```

### Keeping track of flights

**You do not have to pick trial numbers.** Unlike the older teleop script,
`fly_dagger.py` does not prompt you -- it chooses the next free number by itself
and prints it on the `Recording to ...` line at the start and the
`Saved ...` line at the end.

Just **copy that trial number into a log**, along with the correction
percentage. Something like this, in a notebook or a text file:

| Trial | Batch | Penalty | Corrections | Notes |
|---|---|---|---|---|
| 04 | plain | 0.25 | 13% | clean run |
| 05 | plain | 0.25 | 31% | clipped the second pole |
| 06 | plain | 0.40 | 18% | better, turns earlier |

This log is genuinely important -- a flight we cannot match to a course setup
and a penalty value is much harder to learn from.

### Save or discard?

- **`l` (save)** -- it flew the course, corrections or not, and did not crash.
- **`n` (discard)** -- it crashed, never really took off, was on the wrong
  settings, or something about the run was broken.

When in doubt, discard and refly. A discarded flight costs two minutes, and
discarding frees the trial number again.

---

## Part 6 -- What to record

25 keepers, in this order. The order is deliberate -- it gets harder as you go,
so you learn the controls on the easy runs.

| Flights | Batch | Course setup | Notes |
|---|---|---|---|
| 1-3 | **Warm-up and penalty tuning** | Course as-is | **Press `n` on all three.** These are for you, not for the dataset. Use them to settle on a forward-penalty -- see below. |
| 4-11 | **Plain course** (8) | Course as-is | Move two or three poles between flights so this is not eight copies of one run. |
| 12-18 | **Forced-middle gates** (7) | **Two poles the same distance from the start, one left and one right.** Two or three such gates per flight. | The most valuable batch. We have *no* data for this and the drone has no idea what to do. It must fly **between** them -- correct it toward the middle, do not steer it around the pair. |
| 19-22 | **Tight spaces** (4) | Narrower gaps, poles closer together, tighter turns | Where the model struggles most today. |
| 23-27 | **Lights off** (5) | Overhead lights off or half off, blinds changed | **Do these last.** The model has never seen this lighting and will fly badly. That is the point -- your corrections are the data. Expect high correction percentages and do not be alarmed. |

That is 25 saved flights plus 3 discarded warm-ups.

### Finding the right forward-penalty

`--forward-penalty` is the one dial worth touching. It trades off how readily the
drone commits to a turn: low means it prefers going straight, high means it
steers sooner and more often.

**Use the three warm-up flights to find a value that looks right.** Start at
`0.25`, then:

| What you see | Try |
|---|---|
| Hugs poles, turns too late, you are constantly rescuing it | **raise** it -- `0.40`, then `0.50` |
| Weaves about, will not commit to going straight | **lower** it -- `0.15`, then `0.10` |
| Looks roughly sensible | leave it and start recording |

Then **keep watching it across the 25 demos and adjust as you go.** This is not a
set-and-forget number -- the right value may differ between the plain course and
the tight-spaces batch.

> **Judge it over several flights, not one.** A single bad demo is usually the
> course or a gust, not the penalty. Change the value when you have seen the
> *same* problem three or four flights running. Changing it after every bad
> flight means we cannot tell which value produced which data.

Whenever you do change it, **write the new value in the log from that trial
number onward**. The value is also saved automatically into each flight's
`metadata.json`, so nothing is lost if you forget -- but the log is much easier
for us to read.

Leave `--smooth 3` alone unless the printed command flickers rapidly frame to
frame, in which case try `--smooth 5`.

### What a good flight looks like

Not a clean one. A good flight is one where the drone tried something wrong and
you stopped it. If you are getting 0% corrections run after run, either move the
poles somewhere harder or tell us -- flights the policy already handles teach it
nothing.

---

## Part 7 -- When it is not working

### It drifts slowly side to side down the course

**Leave it.** This is a known slow wobble, roughly a four-second cycle. No flag
fixes it, and it is not your fault or a sign you have the penalty wrong.

### It flies into poles and you are fighting it the whole way

This is the point to change scripts. The rule, using the percentage printed at
the end of each flight:

> **If three flights in a row report corrections above 50%, stop using
> `fly_dagger.py` for that batch and switch to `keyboard_control_IL.py`.**

Above 50% the policy is not contributing anything, so there is no reason to
accept the crash risk. Instead you fly the whole demonstration yourself:

```bat
python keyboard_control_IL.py --camera 0 --group 1 --out helper_demos --crop 110
```

**`--crop 110` is not optional here.** This script defaults to `--crop 80`, and
the crop is applied before images are written to disk. At the default it would
save 400-row images, while every one of our 107 existing trials -- and the model
itself -- uses 370 rows. Flights recorded at the wrong crop cannot be used.

Unlike the flight script, **this one does prompt you for a trial number** -- type
the next free one it suggests, and log it as before. Then:

| Key | Effect |
|---|---|
| **`u`** | take off (recording starts after the 3 s hover) |
| **`a` / `d`** | steer left / right -- still the only flying keys we want |
| `l` | save and land |
| `n` | discard and land |

Here you are flying the whole thing, so you will need `w` to move forward as
well. That is the one case where `w` is expected.

Note this saves to `helper_demos/`, a different folder. Tell us which batches
ended up there. This is most likely to be needed in the lights-off batch.

### Nothing flies at all

These are setup problems, not script problems.

| Message | Cause and fix |
|---|---|
| `Cannot find a Crazyradio Dongle` | Dongle not plugged in, plugged in after the script started, or 1.2 did not take -- check you chose libusb-win32 and not WinUSB. Replug, rerun. |
| Preflight hangs on the radio check | The drone is off, flat, or out of range. Ctrl-C, check the battery, confirm it is drone #1 and you passed `--group 1`, replug the dongle. |
| `No fresh receiver frames` | Something else holds the camera. **Most often it is a still-running `camera_test.ipynb` kernel** -- shut it down (Part 2). Otherwise replug the receiver and close Zoom, Teams, OBS and the Camera app. |
| Picture is grey static, or preflight says saturation below 10 | The receiver is not locked on. Hold its **left button** for a few seconds with the drone powered on. |
| `RuntimeError` mentioning the checkpoint | Wrong `--checkpoint` path, or you are not in the repository folder. |
| Motors never spin | Stop and contact us. Please do not try to work around this. |

### Anything else

Press `n`, land, and write down what happened. Please do not debug an airborne
drone.

---

## Part 8 -- Getting the data back to us

**Do this before you leave the room.** This is the step that is easiest to skip
and worst to lose: 25 flights is roughly 2-3 GB of images that exist nowhere
else.

`helper_data/` is deliberately excluded from git. **`git push` will not send
it.** The folder has to be handed over directly.

In Anaconda Prompt:

```bat
cd %USERPROFILE%\vision-based-autonomous-flight
powershell -command "Compress-Archive -Path helper_data -DestinationPath helper_data.zip"
```

If you also used `keyboard_control_IL.py`, zip `helper_demos` the same way.

Send the zip by USB drive, Google Drive or Dropbox -- **not email**, it is far
too large.

Along with the zip, please send **your flight log** -- trial number, batch,
penalty, correction percentage, and notes -- plus anything that went wrong,
however small. The log is worth nearly as much as the images.

---

## One-page summary

```bat
:: once, at home, in Anaconda Prompt
git clone https://github.com/msanni15/vision-based-autonomous-flight.git
cd vision-based-autonomous-flight
conda create -n crazyflie-il python=3.11 -y
conda activate crazyflie-il
pip install torch torchvision opencv-python numpy cflib pynput Pillow
pip install jupyterlab matplotlib
:: then: Zadig with libusb-win32 (1.2), power mode (1.4)

:: check the camera, then SHUT THE KERNEL DOWN
jupyter lab          :: open camera_test.ipynb, Parts 1-3, set CROP_SIZE = 110
                     :: hold the receiver's LEFT BUTTON to lock the picture

:: every battery
python preflight.py --camera 0 --checkpoint run_a_control.pt --group 1

:: every flight -- drone #1, so --group 1
python fly_dagger.py --camera 0 --checkpoint run_a_control.pt --out helper_data --group 1 --fly --forward-penalty 0.25 --smooth 3 --seconds 30 --min-forward 2.45 --max-forward 3.10

:: before leaving the room
powershell -command "Compress-Archive -Path helper_data -DestinationPath helper_data.zip"
```

**`a` and `d` only.** `l` saves, `n` discards, `esc` is the emergency stop.
Log the trial number, the penalty and the correction percentage after every
flight.
