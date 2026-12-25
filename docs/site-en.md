<!--
網站英文片段的來源檔（手寫）。scripts/build_weeks.py 依 `<!-- file: X -->` 切段，
寫成 _includes/X，供 syllabus.qmd 與 resources.qmd 引用。

中文原文在教師端的 private repo（不在這裡、不上網站）；兩邊各自維護。
改了大綱的對應區塊（預測帳本、主要教科書、附錄 A、平台與實作與附錄 C）記得回來同步這裡。
大綱裡還沒查證完的條目不寫進這裡，與每週頁的過濾規則一致。
-->

<!-- file: ledger.md -->
## The Forecast Ledger: The Course's Shared Coordinate System

Week 1 hands out the table below, and every later week fills in one row. It is where any discussion of a forecasting method comes back down to numbers.

**The seven cells of one forecast**

| # | Cell | What goes in it |
|:--|:-------------|:----------------------------------------|
| 1 | What is predicted | an observation $\mathbf{y}$, a state $\mathbf{x}$, a latent $\mathbf{z}$, another agent's behaviour, the probability of a failure |
| 2 | Conditioning | the past $L$ steps, and whether there are *known future inputs* — the actions the robot has already planned, $\mathbf{u}_{t:t+H-1}$ |
| 3 | Time | sampling interval $\Delta t$; horizon $H$ (physical time $H \cdot \Delta t$); decision period $T_c$; time to compute one forecast $T_f$; delay $T_d$ |
| 4 | Output | point / quantiles / distribution / set / samples |
| 5 | How the error grows | stationary → levels off; random walk → $\sqrt{h}$; drift → $h$; unstable or chaotic → $e^{\lambda h}$ |
| 6 | Beats whom | skill against persistence, seasonal naive or constant velocity |
| 7 | Who uses it | which decision consumes it, and what over- and under-prediction each cost |

**Two inequalities checked every week**

- *In time:* $T_f < T_c$ — a forecast has to be computed within one decision period, or it is stale when it arrives.
- *Far enough:* $H \cdot \Delta t \ge T_d + T_c$ — the horizon has to cover the delay plus one decision period.

**One quantity estimated every week:** the usable horizon $h^\ast = \max\{h : e(h) \le \varepsilon\}$, where $\varepsilon$ is the error the downstream decision can tolerate. For a chaotic system $h^\ast \approx \frac{1}{\lambda}\ln(\varepsilon / e_0)$: a sensor ten times more accurate buys only a fixed number of extra steps.

The times in the ledger are measured, not assumed: every demo reports at least one $T_f$, together with the hardware it ran on.

<!-- file: textbooks.md -->
## Core Textbooks

| Short name | Book | Used in |
|:-------|:----------------------------------------|:--------------------|
| **FPPPY** | Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler & Olivares, *Forecasting: Principles and Practice, the Pythonic Way* (OTexts, free online: <https://otexts.com/fpppy/>) | **The main reading** (Python, on the Nixtla libraries): W1, W3, W5, W7, W8, W16 |
| **FPP3** | Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. (OTexts, free online: <https://otexts.com/fpp3/>) | The same material in R: W1, W3, W5; one section each in W7, W15, W16 |
| **SARKKA** | Särkkä & Svensson, *Bayesian Filtering and Smoothing*, 2nd ed., Cambridge University Press, 2023 (free PDF on the author's site) | W4: Kalman filter, EKF, UKF, particle filter; W15: the innovation |
| **BARFOOT** | Barfoot, *State Estimation for Robotics*, 2nd ed., Cambridge University Press, 2024 (PDF on the author's site) | W4, the robotics version |
| **PR** | Thrun, Burgard & Fox, *Probabilistic Robotics*, MIT Press, 2005 | W4, the classic reference |
| **DK** | Durbin & Koopman, *Time Series Analysis by State Space Methods*, 2nd ed., Oxford University Press, 2012 | W3–W4: where classical models meet state space |
| **AB** | Angelopoulos & Bates, *Conformal Prediction: A Gentle Introduction*, Foundations and Trends in Machine Learning 16(4), 2023 (arXiv:2107.07511) | W6; alarm thresholds in W15 |
| **FTP** | Petropoulos et al., *Forecasting: theory and practice*, International Journal of Forecasting 38(3), 2022 (open access) | An encyclopaedic entry point to every sub-topic (W3, W16) |
| **PML2** | Murphy, *Probabilistic Machine Learning: Advanced Topics* (free PDF: <https://probml.github.io/pml-book/book2.html>) | Background for W4, W5, W11: state-space models, scoring rules, VAEs |
| **RLT** | Capuano et al., *Robot Learning: A Tutorial*, arXiv:2510.12403, 2025 — a tutorial written alongside the LeRobot code, **not a peer-reviewed paper** | The shared robotics reading: W1, W2, W9–W12 |
| **HAH** | Huang, Acero & Hon, *Spoken Language Processing*, Prentice Hall, 2001 | W3: the linear-prediction example from speech |

No single book covers the second half of Part II or Part III; from W9 on, each week's references are mostly papers. The topic of W14, timing in spoken interaction, is taught in full depth in the sister course [Speech Processing and Human-Machine Interaction](https://hungshinlee.github.io/Speech-AI/).

<!-- file: reading-table.md -->
## If You Read Only One Paper a Week

| Week | Topic | Paper |
|:----|:---------------|:-------------------------------------------------|
| W1 | Anatomy of a forecast | Makridakis, Spiliotis & Assimakopoulos, **Statistical and Machine Learning forecasting methods: Concerns and ways forward**, PLOS ONE 13(3), 2018 — where "beat naive first" comes from |
| W2 | Platform lab | No required reading. For what the simulator computes: Todorov, Erez & Tassa, **MuJoCo: A physics engine for model-based control**, IROS 2012 |
| W3 | Classical models | Makridakis, Spiliotis & Assimakopoulos, **The M4 Competition: 100,000 time series and 61 forecasting methods**, International Journal of Forecasting 36(1), 2020 |
| W4 | State space and the Kalman filter | Kalman, **A New Approach to Linear Filtering and Prediction Problems**, Journal of Basic Engineering 82(1), 1960 — "prediction" is in the title |
| W5 | Probabilistic forecasts and honest evaluation | Hewamalage, Ackermann & Bergmeir, **Forecast evaluation for data scientists: common pitfalls and best practices**, Data Mining and Knowledge Discovery 37, 2023 (arXiv:2203.10716) |
| W6 | Conformal prediction | Gibbs & Candès, **Adaptive Conformal Inference Under Distribution Shift**, NeurIPS 2021 (arXiv:2106.00170) |
| W7 | Deep forecasting architectures | Zeng et al., **Are Transformers Effective for Time Series Forecasting?**, AAAI 2023 (arXiv:2205.13504) |
| W8 | Foundation models for forecasting (TSFMs and LLMs) | Meyer et al., **Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges**, arXiv:2510.13654 — a preprint, not peer reviewed |
| W9 | Learned dynamics | Lambert et al., **Investigating Compounding Prediction Errors in Learned Dynamics Models**, arXiv:2203.09637, 2022 — a preprint |
| W10 | Deciding with forecasts | Lambert et al., **Objective Mismatch in Model-based Reinforcement Learning**, arXiv:2002.04523, 2020 |
| W11 | Predicting in representation space | Hansen et al., **TD-MPC2: Scalable, Robust World Models for Continuous Control**, ICLR 2024 (arXiv:2310.16828) |
| W12 | Video world models as forecasters | Kang et al., **How Far is Video Generation from World Model: A Physical Law Perspective**, ICML 2025 (arXiv:2411.02385) |
| W13 | Forecasting other agents | Schöller et al., **What the Constant Velocity Model Can Teach Us About Pedestrian Motion Prediction**, RA-L / ICRA 2020 (arXiv:1903.07933) |
| W14 | Forecasting the conversational partner | Skantze, **Turn-taking in Conversational Systems and Human-Robot Interaction: A Review**, Computer Speech & Language 67, 2021 |
| W15 | Forecasting failure | Wu & Keogh, **Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress**, IEEE TKDE (arXiv:2009.13807) |
| W16 | Limits and integration | Lorenz, **Deterministic Nonperiodic Flow**, Journal of the Atmospheric Sciences 20(2), 1963 |

<!-- file: toolchain.md -->
## Platforms and Toolchain

**Hands-on work is optional and counts as bonus credit**, except that W2 is a lab session in class. The exercises form one lab project that grows through the semester: one simulated SO-101 arm, one codebase, six milestones — record data and beat the naive baselines (W2), a Kalman filter with delay compensation (W4), probabilistic forecasts and conformal bands (W5–W6), a learned dynamics model and its rollout error (W9), MPPI on the learned model (W10), and a failure monitor (W15). Exercises come in layers, and the lowest layer, **T0**, is always there: a browser is enough for every milestone and for the term project. The notebooks are on the [Lab Project](labs.qmd) page.

| Layer | What you need | What it lets you do |
|:----|:--------------------------|:--------------------------|
| **T0** | A browser and a school Google account — the lab notebooks run on Google Colab, with no GPU — or, optionally, your own laptop with MuJoCo; and public data: arm datasets on the LeRobot Hub, public time-series benchmarks, public speech corpora | The baseline version of every week; enough for the whole project |
| **T1** | Your phone's IMU and microphone, or a sensor costing a few hundred NT dollars | A time series of your own: the data for W1–W6, and the recordings for W14 |
| **T2** | One SO-101 arm (leader and follower) and a USB camera — **reserved: the course has no physical arm at present** | Your own robot's proprioception as a time series |
| **T3** | One 16 GB CUDA GPU (the planning baseline for projects) | Training deep forecasters, fine-tuning foundation models, small world models |

**The course robot is simulated.** Demos, exercises and projects use the SO-101 model in MuJoCo and public SO-101 datasets; anything that needs a physical arm is marked as reserved. In a LeRobot-format dataset the `observation.state` and `action` columns are already a 10–50 Hz multivariate time series, so you can forecast without touching images. There is no accepted benchmark for robot proprioceptive forecasting; cutting one from these datasets without leaking the future is itself part of W5.

**Demos run live on the lecturer's machine**, a MacBook Pro M5 Max (64 GB, no CUDA). CUDA-only tools such as Isaac Sim and Isaac Lab cannot run there, and that limit is part of the material. According to their documentation, MuJoCo, MuJoCo Playground (on the CPU), PyTorch's MPS backend and the CPU time-series libraries all run on Apple silicon; none of them has been tested on the demo machine yet.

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
| NumPy / SciPy, `silero-vad`, `torch` / `transformers` | W14, and the speech examples in W3, W4 and W11 |
