<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

## Platforms and Toolchain

**Hands-on work is optional and counts as bonus credit.** Every week has a short exercise in layers, and the lowest layer, **T0**, is always there: a laptop is enough for every week's exercise and for the term project.

| Layer | What you need | What it lets you do |
|:----|:--------------------------|:--------------------------|
| **T0** | A laptop (macOS / Linux / Windows), MuJoCo, and public data — arm datasets on the LeRobot Hub, public time-series benchmarks, public speech corpora | The baseline version of every week; enough for the whole project |
| **T1** | Your phone's IMU and microphone, or a sensor costing a few hundred NT dollars | A time series of your own: the data for W1–W5, and the recordings in the sound weeks |
| **T2** | One SO-101 arm (leader and follower) and a USB camera — **reserved: the course has no physical arm at present** | Your own robot's proprioception as a time series |
| **T3** | One 16 GB CUDA GPU (the planning baseline for projects) | Training deep forecasters, fine-tuning foundation models, small world models |

**The course robot is simulated.** Demos, exercises and projects use the SO-101 model in MuJoCo and public SO-101 datasets; anything that needs a physical arm is marked as reserved. In a LeRobot-format dataset the `observation.state` and `action` columns are already a 10–50 Hz multivariate time series, so you can forecast without touching images. There is no accepted benchmark for robot proprioceptive forecasting; cutting one from these datasets without leaking the future is itself part of W4.

**Demos run live on the lecturer's machine**, a MacBook Pro M5 Max (64 GB, no CUDA). CUDA-only tools such as Isaac Sim and Isaac Lab cannot run there, and that limit is part of the material. According to their documentation, MuJoCo, MuJoCo Playground (on the CPU), PyTorch's MPS backend and the CPU time-series libraries all run on Apple silicon; none of them has been tested on the demo machine yet.

**Pin your versions.** LeRobot had breaking changes in every minor release during 2026. Exercise instructions name the versions they were tested with; the course fixes them when the first demo is built.

| Library | Used for |
|:----------------------|:--------------------------|
| `statsforecast` | Naive baselines and classical models (W1, W2) |
| `neuralforecast` | Deep forecasting architectures (W7) |
| `utilsforecast`, `mlforecast` | Evaluation and splitting (W4) |
| `chronos-forecasting`, `timesfm`, `tirex-ts` | Time-series foundation models (W7) — **check each model's licence**: several 2026 releases ship non-commercial weights |
| `lerobot` | Arm datasets and policies |
| `mujoco` | Simulation |
| NumPy / SciPy, `silero-vad`, `torch` / `transformers` | The sound weeks (W6, W10, W12) |
