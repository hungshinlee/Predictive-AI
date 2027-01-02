<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Classroom demos — code and rehearsal records

These are the programs the instructor runs live in class, at most one in each half of a lecture. **You are not required to run anything here.** Your own hands-on work is the lab project (the notebooks under `labs/`); these demos are published so that you can read them, re-run them, and change them. Every number the slides quote from a demo comes from the rehearsal record checked in with it (`runs/rehearsal/` in each folder).

Each week's page on the course site has a *Demos* section that says what each demo shows and links to its folder here. Each folder has its own `README.md` with requirements, commands, keys, and what you should see.

Some results on the slides are labelled as charts computed before class rather than demos. Those have no folder here.

## Layout

```
demos/
  setup.sh                  builds the shared .venv with uv (Python 3.12) and pins versions
  versions.lock             the pinned versions: Python, mujoco, NumPy, matplotlib
  requirements.lock.txt     full `pip freeze` of the instructor's environment, for reference
  wNN_dK_<name>/            one demo per folder: week NN, demo K (the "Demo K" in the slide footers)
    demo.py                 the program: inspect, fetch, test, rehearse, check, show, replay
    present.sh              entry point for the shared environment
    demo_config.toml        parameters: change these, not the code
    runs/rehearsal/         the instructor's rehearsal record: the numbers on the slides
    README.md               what it shows, requirements, how to run, what to expect
```

## Running one

You need Python 3.11 or later with `mujoco` and `numpy`; no GPU. Either install those two yourself and call `python demo.py <command>`, or build the shared environment:

```bash
cd demos
./setup.sh                  # needs uv
cd w01_d1_delay_tracking
./present.sh test           # checks that need no screen
./present.sh show           # the live window; keys are typed in the terminal
```

The live window is MuJoCo's passive viewer. On macOS it has to be started with `mjpython`, which is installed with the `mujoco` package; `present.sh show` does that for you.

The arm model is not in this repository. `python demo.py fetch` (or `setup.sh`) gets it from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`, Apache-2.0) at the commit pinned in each `demo_config.toml`.

## What has been tested

One machine: an Apple M5 Max (macOS 27, Python 3.12) with the versions in `versions.lock`, plus a Linux container with the same `mujoco`. Where a simulation uses no random numbers the two give the same numbers; each folder's README says so where it applies.
