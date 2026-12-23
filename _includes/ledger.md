<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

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
