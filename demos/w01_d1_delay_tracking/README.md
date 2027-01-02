<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Week 1, Demo 1: tracking a moving target through a delay

A simulated SO-101 arm turns its base joint to stay pointed at a target that swings back and forth.
The controller never sees the target as it is now. It sees it a few control periods late. The demo
lets you turn three knobs (the delay, the target's speed, the reading noise) and flip one switch:
use the late reading as it is, or push it forward with a constant-velocity forecast.

It goes with slides 14 to 18 of week 1.

## What you need

- Python 3.11 or later, `mujoco` and `numpy`. No GPU. The physics runs several hundred times faster than real time on a laptop CPU.
- The arm model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), folder `robotstudio_so101` (Apache-2.0), at the commit in `demo_config.toml`. `python demo.py fetch` gets it.
- The live window uses MuJoCo's passive viewer. On macOS, run it with `mjpython` (installed with the `mujoco` package) instead of `python`.
- Tested on macOS 27 (Apple silicon) and on Linux, both with `mujoco` 4.2.0. `record` (off-screen rendering) has been tried on Linux only.

## Run it

```bash
python demo.py fetch            # once: the arm model
python demo.py test             # seven checks, no window
python demo.py rehearse         # every setting, and the order used in class -> runs/rehearsal/
python demo.py show             # the live demo (macOS: mjpython demo.py show)
python demo.py show --no-viewer # the same loop and numbers in the terminal only
```

`present.sh` wraps the same commands for the course's shared environment (`../setup.sh` builds it with `uv`).

Keys, typed in the terminal (not in the MuJoCo window):

| key | |
|---|---|
| `1` to `5` | delay 0, 40, 100, 200, 300 ms |
| `s` | target slow or fast (RMS speed 0.56 or 1.11 rad/s) |
| `n` | reading noise on or off (0.01 rad) |
| `p` | prediction off, or constant velocity pushed ahead by exactly the delay |
| `space`, `q` | pause, quit |

After each change the number takes about five seconds to appear: one second to settle, then an RMS over whole swings of the target.

## What you see

Three hands above the arm: red is where the target is now, white is the command the controller sends, blue is where the arm points. Top left: the tracking error (RMS) and, for comparison, the target's RMS speed times the delay. Nothing is fitted. Right: the error over the last twelve seconds, and the tracking error against delay for every setting you have visited.

Everything on screen is computed while you watch. Nothing is replayed.

## What to look for

1. No prediction. Turn the delay up. Then double the speed. How does the gap change each time?
2. Switch the prediction on. What happens to the gap?
3. Slow the target down and switch the reading noise on. Compare prediction off and on. Look at the white hand as well as the number.
4. Set the delay to 40 ms with the noise still on. Compare the *command* error with and without prediction.

## Expected output

`python demo.py rehearse` prints the tables. With `mujoco` 4.2.0, on macOS and on Linux alike, tracking error in rad (RMS), no prediction, no noise:

| delay | 0 ms | 40 ms | 100 ms | 200 ms | 300 ms |
|---|---|---|---|---|---|
| target slow | 0.007 | 0.030 | 0.063 | 0.118 | 0.172 |
| target fast | 0.015 | 0.060 | 0.126 | 0.233 | 0.335 |
| speed × delay, slow | 0.000 | 0.022 | 0.056 | 0.111 | 0.167 |
| speed × delay, fast | 0.000 | 0.044 | 0.111 | 0.222 | 0.333 |

Settings without reading noise reproduce to the last digit. Settings with reading noise can differ by a few percent from one machine to the next, and a short live reading of them wanders: the table printed by `rehearse` shows by how much.

## Files

| file | |
|---|---|
| `tracking.py` | the arm, one step of the closed loop, the live readout. `mujoco` and `numpy` only |
| `demo.py` | the commands, the terminal tables, the window, the rehearsal |
| `demo_config.toml` | the model, the knob settings, the readout window, the order of keys used in class, the camera |
| `present.sh` | entry point for the course's shared environment |
| `runs/rehearsal/` | the recorded rehearsal: `table.json`, `trace.json`, `curves.svg` |
