# Predictive-AI — Predictive AI: Principles and Practice of Forecasting

**預測式 AI：時序預測的原理與實作**

A graduate course (Master's / PhD): 14 weeks × 3 hours of lectures in Mandarin, with an optional hands-on exercise every week; slides and the course site are in English. Assessment is a midterm report (40%) and a final paper (60%); the weekly exercises count as bonus credit.

**Course site:** <https://hungshinlee.github.io/Predictive-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Spring 2027 (115 學年度第 2 學期)

This repository holds the *public* side of the course: the website source, and — as each week opens — the slides and the classroom demo code. The teaching materials it is generated from (the full course outline and the speaker notes) are kept in a private repository and are not published.

## The course in one paragraph

The course is built around one question: **what does a robot have to predict in order to act — how far ahead, how confidently, and who pays when the prediction is wrong?** The principles of time-series forecasting are general; the robot gives each one a decision to serve. Every method has to beat a naive baseline first, and every week fills in one row of the **forecast ledger** — what is predicted, from what, how far ahead, in what form, how the error grows, what it beats, and who uses it. Three weeks (W6, W10, W12) apply the same principles to sound.

## Course map

| Part I — Foundations of Forecasting | Part II — Learned Forecasters and Decisions | Part III — The World, Others, and Failure |
|---|---|---|
| W1 Anatomy of a Forecast: Why a Robot Must Predict | W7 Learned Forecasters: Deep Architectures, Foundation Models, and How to Read Their Benchmarks | W11 World Models as Forecasters: Latent and Video — Are the Predictions Right? |
| W2 Structure and Classical Models: Autocorrelation, ETS, and ARIMA | W8 Learning Dynamics and Compounding Error | W12 ♪ Forecasting the Conversational Partner: Turn-Taking, Endpointing, and Timing in Human–Robot Interaction |
| W3 State-Space Models and the Kalman Filter: Predict, Update, and Delay Compensation | W9 Deciding with Forecasts: MPC, MPPI, and Model-Based RL | W13 Forecasting Failure: Anomaly Detection, Runtime Monitors, and Predictive Maintenance |
| W4 Probabilistic Forecasts and Honest Evaluation | W10 ♪ Prediction as a Training Signal: CPC, APC, Masked Prediction, and the Sounds of Contact | W14 Limits and Integration: Predictability, Distribution Shift, Closed-Loop Evaluation, and Open Problems |
| W5 Conformal Prediction and Online Calibration | | |
| W6 ♪ The Robot's Ears: Linear Prediction, Self-Generated Sound, and Packet Loss Concealment | | |

♪ marks the three sound weeks.

## What is published

The site has its skeleton — home, syllabus, resources — and **no week is open yet**. Week pages open one at a time once each week's English version is ready; until a week opens, its page does not exist in this repository at all.

## Repository layout

Files marked ⚙︎ are generated and are overwritten on the next publish; do not edit them by hand.

| Path | What it is |
|---|---|
| `_quarto.yml` | Site configuration: navbar, sidebar, and the render list (which weeks are open) |
| `index.qmd`, `syllabus.qmd`, `resources.qmd` | The site's own pages |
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
