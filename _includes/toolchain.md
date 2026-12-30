<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

## Platforms and Toolchain

**Hands-on work is optional and not graded** (any bonus is announced in class), except that W2 is a lab session in class. The exercises form one lab project that grows through the semester: one simulated SO-101 arm, one codebase, six milestones — record data and beat the naive baselines (W2), a Kalman filter with delay compensation (W4), probabilistic forecasts and conformal bands (W5–W6), a learned dynamics model and its rollout error (W9), MPPI on the learned model (W10), and a failure monitor (W14). Exercises come in layers, and the lowest layer, **T0**, is always there: a browser is enough for every milestone, and for the midterm report and the final paper. The notebooks are on the [Lab Project](labs.qmd) page.

| Layer | What you need | What it lets you do |
|:----|:--------------------------|:--------------------------|
| **T0** | A browser and a school Google account — the lab notebooks run on Google Colab, with no GPU — or, optionally, your own laptop with MuJoCo; and public data: arm datasets on the LeRobot Hub, public time-series benchmarks, public speech corpora | The baseline version of every week; enough for the whole project |
| **T1** | Your phone's IMU and microphone, or a sensor costing a few hundred NT dollars | A time series of your own: the data for W1–W6, and the recordings for W13 |
| **T2** | One SO-101 arm (leader and follower) and a USB camera — **reserved: the course has no physical arm at present** | Your own robot's proprioception as a time series |
| **T3** | One 16 GB CUDA GPU (the planning baseline for projects) | Training deep forecasters, fine-tuning foundation models, small world models |

**The course robot is simulated.** Demos, exercises and projects use the SO-101 model in MuJoCo and public SO-101 datasets; anything that needs a physical arm is marked as reserved. In a LeRobot-format dataset the `observation.state` and `action` columns are already a 10–50 Hz multivariate time series, so you can forecast without touching images. There is no accepted benchmark for robot proprioceptive forecasting; cutting one from these datasets without leaking the future is itself part of W5.

**Demos run live on the lecturer's machine**, a MacBook Pro M5 Max (64 GB, no CUDA). CUDA-only tools such as Isaac Sim and Isaac Lab cannot run there, and that limit is part of the material. Each half of a lecture has at most one live demo; the other results are shown as figures and tables computed before class, and you still predict first and see the answer afterwards. According to their documentation, MuJoCo, MuJoCo Playground (on the CPU), PyTorch's MPS backend and the CPU time-series libraries all run on Apple silicon; none of them has been tested on the demo machine yet.

**The lab stands on the slowest-moving layer.** Your code depends only on the core MuJoCo interface (a model, a state, and a step function) plus NumPy, pandas and PyTorch. LeRobot is used as a data format — its Parquet files are read directly — and faster-moving frameworks appear only in the lecturer's demos. What carries over to other simulators and other jobs is the method: recording data properly, system identification, rollout error, model-predictive control, calibration.

**Pin your versions.** LeRobot had breaking changes in every minor release during 2026. Exercise instructions name the versions they were tested with; the course fixes them when the first demo is built.

| Library | Used for |
|:----------------------|:--------------------------|
| `statsforecast` | Naive baselines and classical models (W1, W3) |
| `neuralforecast` | Deep forecasting architectures (W7) |
| `utilsforecast`, `mlforecast` | Evaluation and splitting (W5) |
| `chronos-forecasting`, `timesfm`, `tirex-ts` | Time-series foundation models (W8) — **check each model's licence**: several 2026 releases ship non-commercial weights |
| `lerobot` | Arm datasets (the lab reads their Parquet files directly) and, in demos, policies |
| `mujoco` | Simulation — the only simulator the lab depends on (W2 onwards) |
| NumPy / SciPy, `silero-vad`, `torch` / `transformers` | W13, and the speech examples in W3, W4 and W11 |
