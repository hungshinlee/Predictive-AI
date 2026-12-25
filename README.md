# Predictive-AI — Predictive AI: Principles and Practice of Forecasting

**預測式 AI：時序預測的原理與實作**

A graduate course (Master's / PhD): 16 weeks × 3 hours in Mandarin (15 lectures and one hands-on lab), with an optional lab project that grows through the semester; slides and the course site are in English. Assessment is a midterm report (40%) and a final paper (60%); the lab project counts as bonus credit.

**Course site:** <https://hungshinlee.github.io/Predictive-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Spring 2027 (115 學年度第 2 學期)

This repository holds the *public* side of the course: the website source, and — as each week opens — the slides and the classroom demo code. The teaching materials it is generated from (the full course outline and the speaker notes) are kept in a private repository and are not published.

## The course in one paragraph

The course is built around one question: **what does a robot have to predict in order to act — how far ahead, how confidently, and who pays when the prediction is wrong?** The principles of time-series forecasting are general; the robot gives each one a decision to serve. Every method has to beat a naive baseline first, and every week fills in one row of the **forecast ledger** — what is predicted, from what, how far ahead, in what form, how the error grows, what it beats, and who uses it. Three weeks (W6, W10, W12) apply the same principles to sound.

## Course map

| Part I — Foundations of Forecasting | Part II — Learned Forecasters and Decisions | Part III — The World and Others | Part IV — Failure and Limits |
|---|---|---|---|
| W1 Anatomy of a Forecast: Why a Robot Must Predict | W7 Deep Forecasting Architectures and the DLinear Lesson | W11 Predicting in Representation Space: From CPC to JEPA and Latent World Models | W15 Forecasting Failure: Anomaly Detection, Runtime Monitors, and Predictive Maintenance |
| W2 ⚙ Platform Lab: Recording Your First Time Series in Simulation | W8 Time-Series Foundation Models: Zero-Shot, In-Context, and What They Cannot See | W12 Video World Models as Forecasters: Are the Predictions Right? | W16 Limits and Integration: Predictability, Distribution Shift, Closed-Loop Evaluation, and Open Problems |
| W3 Structure and Classical Models: Autocorrelation, ETS, and ARIMA | W9 Learning Dynamics and Compounding Error | W13 Forecasting Other Agents: Trajectories, Multimodality, Interaction |  |
| W4 State-Space Models and the Kalman Filter: Predict, Update, and Delay Compensation | W10 Deciding with Forecasts: MPC, MPPI, and Model-Based RL | W14 ♪ Forecasting the Conversational Partner: Turn-Taking, Endpointing, and Timing in Human–Robot Interaction |  |
| W5 Probabilistic Forecasts and Honest Evaluation |  |  |  |
| W6 Conformal Prediction and Online Calibration |  |  |  |

⚙ marks the hands-on lab week; ♪ marks the week on spoken interaction.

## What is published

The site has its skeleton — home, syllabus, resources — and **no week is open yet**. The first notebook of the lab project is in `labs/` and opens directly in Google Colab from the [Lab Project](https://hungshinlee.github.io/Predictive-AI/labs.html) page. Week pages open one at a time once each week's English version is ready; until a week opens, its page does not exist in this repository at all.

## Repository layout

Files marked ⚙︎ are generated and are overwritten on the next publish; do not edit them by hand.

| Path | What it is |
|---|---|
| `_quarto.yml` | Site configuration: navbar, sidebar, and the render list (which weeks are open) |
| `index.qmd`, `syllabus.qmd`, `resources.qmd`, `labs.qmd` | The site's own pages |
| `labs/` ⚙︎ | The lab notebooks and `labkit.py`, the helper module they share; copied from the lecturer's repository |
| `slides.qmd` ⚙︎ | The slide index |
| `weeks/wNN.qmd` ⚙︎ | One page per **open** week, filtered from the course outline |
| `_includes/*.md` ⚙︎ | Fragments included by the pages: course map, weekly schedule, ledger, textbooks, reading table, toolchain |
| `docs/site-en.md` | The hand-written English source of the course-level fragments |
| `scripts/build_weeks.py`, `scripts/visibility.py` | The build and the visibility filter (deny by default) |
| `styles.scss`, `_present-mode.html` | Styling; presentation mode (press `z`) |
| `.github/workflows/publish.yml` | Leak check, `quarto render`, deploy to GitHub Pages |

## Building locally

```bash
quarto preview
```

The weekly pages are regenerated from the private outline by the lecturer's publishing script; they cannot be rebuilt from this repository alone.
