<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Week 1, Demo 2: three signals, three shapes of e(h)

How does a forecast error grow as you look further ahead? It depends on the signal. This demo puts
three signals side by side:

| signal | forecaster | what the error does |
|---|---|---|
| a joint of a simulated arm repeating a motion every 2 s | seasonal naive (the value one period ago) | stays near the floor |
| a motor warming up | a straight line fitted to the first two minutes | keeps climbing |
| a double pendulum, started twice from almost the same position | none: we watch the gap between the two runs | grows exponentially |

Only the double pendulum is computed while you watch. The other two are curves computed by
`rehearse` and displayed by `show`.

**The motor is a simulation with invented parameters** (a first-order thermal model: 25 °C rising
towards 60 °C with a time constant of 240 s, one reading every 2 s, reading noise 0.15 °C). There
is no recording of a real motor here.

It goes with slides 52 to 55 of week 1.

## What you need

- Python 3.11 or later, `mujoco` and `numpy`. No GPU.
- For the repeating joint only: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), folder `robotstudio_so101` (Apache-2.0), at the commit in `demo_config.toml`. `python demo.py fetch` gets it. The pendulum needs no model file.
- The live window uses MuJoCo's passive viewer. On macOS, run it with `mjpython` (installed with the `mujoco` package) instead of `python`.
- Tested on macOS 27 (Apple silicon) and on Linux, both with `mujoco` 4.2.0. `snapshot` (off-screen rendering) has been tried on Linux only.

## Run it

```bash
python demo.py fetch            # once: the arm model
python demo.py test             # eight checks, no window
python demo.py rehearse         # the two curves, the pendulum from every starting gap -> runs/rehearsal/
python demo.py show             # the live demo (macOS: mjpython demo.py show)
python demo.py show --no-viewer # the same loop and numbers in the terminal only
```

`present.sh` wraps the same commands for the course's shared environment (`../setup.sh` builds it with `uv`).

Keys, typed in the terminal (not in the MuJoCo window):

| key | |
|---|---|
| `c` | the page of curves, or the pendulum |
| `space` | release the pendulums, or pause |
| `r` | back to the start |
| `,` and `.` | make the starting gap ten times smaller, or ten times larger |
| `2` to `6` | set the starting gap to 10⁻ⁿ rad |
| `[` and `]` | tolerance 0.1, 0.3 or 1.0 rad |
| `q` | quit |

## What you see

Two runs of the same double pendulum: two links of 0.5 m, no friction, no motor, nothing random.
Run A is blue. Run B is orange and starts a tiny angle further along the first joint (0.0001 rad
unless you change it). While the two runs agree, the orange one is hidden behind the blue one.

Top right: the angle of the lower link in both runs. Bottom right: the gap between the two runs
against time. The vertical axis of that plot is a power of ten (−4 means 10⁻⁴ rad), so a straight
line there means the gap is multiplied by the same factor every second. The red line is the
tolerance; the green line is a straight line fitted to the gap before it got close to the tolerance.

The gap is the root of the summed squared differences of the two joint angles.

## What to look for

1. Before you press `space`: both runs obey the same equations with the same time step, and there is no noise anywhere. When will they stop agreeing?
2. Read the slope of the green line. How long does the gap take to double?
3. Press `,` to make the starting gap ten times smaller, then `space`. Before it finishes: how much longer will the two runs agree? Ten times longer?
4. Press `c` and look at the two curves computed in advance. Which of the three signals would you rather forecast ten seconds ahead?

## Expected output

`python demo.py rehearse` prints the tables. With `mujoco` 4.2.0, on macOS and on Linux alike, from the start in
`demo_config.toml`, tolerance 0.3 rad:

| starting gap | growth rate | the gap doubles every | the gap passes 0.3 rad at |
|---|---|---|---|
| 1e-4 rad | 1.85 per s | 0.37 s | 4.06 s |
| 1e-5 rad | 1.90 per s | 0.37 s | 5.26 s |
| 1e-6 rad | 1.98 per s | 0.35 s | 6.31 s |

One pair of runs gives a bumpy curve, so these numbers move with the start you pick. `rehearse`
also repeats the experiment from 40 other starts: the median gain for a ten times smaller starting
gap is 1.10 s there.

Nothing in this demo is random, so the tables should reproduce to the digits shown.

## Files

| file | |
|---|---|
| `signals.py` | the three signals: the pendulum and the fit of its growth rate, the thermal model, the arm's repeating motion. `mujoco` and `numpy` only |
| `demo.py` | the commands, the terminal tables, the window, the rehearsal |
| `demo_config.toml` | the pendulum's start, the starting gaps, the tolerance, the thermal parameters, the camera |
| `present.sh` | entry point for the course's shared environment |
| `runs/rehearsal/` | the recorded rehearsal: `table.json`, `curves.json`, `gap.json`, `three_signals.svg` |
