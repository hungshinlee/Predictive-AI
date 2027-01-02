# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""Three signals, three ways a forecast error grows with the lead h.

    a repeating joint     seasonal naive stays near the floor
    a motor warming up    a straight line fitted to the warm-up keeps climbing away from the truth
    a double pendulum     two runs from almost the same start drift apart exponentially

Only mujoco and NumPy. Nothing here draws anything: `demo.py` does the window and the files.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np

# ------------------------------------------------------------------ the double pendulum
# Two 0.5 m links, no damping, no actuator, nothing random. The colours do not enter the physics.
PENDULUM_XML = """<mujoco model="double_pendulum">
  <option timestep="{dt}" integrator="RK4" gravity="0 0 -9.81"><flag contact="disable"/></option>
  <visual>
    <global orthographic="true" fovy="45" offwidth="1600" offheight="1000"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
    <rgba haze="0.08 0.09 0.11 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.08 0.09 0.11" rgb2="0.08 0.09 0.11" width="32" height="32"/>
  </asset>
  <worldbody>
    <geom name="pivot" type="sphere" pos="0 0 2" size="0.018" rgba="0.7 0.7 0.7 1" mass="0" contype="0" conaffinity="0"/>
    <body name="l1" pos="0 0 2">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0"/>
      <geom name="rod1" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.01" mass="0.05" rgba="{rgba}"/>
      <geom name="bob1" type="sphere" pos="0 0 -0.5" size="0.03" mass="0.3" rgba="{rgba}"/>
      <body name="l2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0"/>
        <geom name="rod2" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.01" mass="0.05" rgba="{rgba}"/>
        <geom name="bob2" type="sphere" pos="0 0 -0.5" size="0.03" mass="0.3" rgba="{rgba}"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

RGBA_A = (0.25, 0.52, 0.96, 1.0)      # the first run (drawn by MuJoCo)
RGBA_B = (0.98, 0.58, 0.15, 1.0)      # the second run (drawn on top of the scene)


def pendulum_model(timestep: float = 0.001):
    rgba = " ".join("%g" % c for c in RGBA_A)
    return mujoco.MjModel.from_xml_string(PENDULUM_XML.format(dt=timestep, rgba=rgba))


def wrap(a):
    """An angle difference, brought back into (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def gap_of(qa, qb) -> float:
    """How far apart two pendulums are: root of the summed squared differences of the two joint angles."""
    return float(np.sqrt(np.sum(wrap(np.asarray(qa) - np.asarray(qb)) ** 2)))


class Pair:
    """The same pendulum started twice. Run B starts `e0` radians further along the first joint."""

    def __init__(self, model, start, e0: float, record_every: float = 0.01):
        self.m = model
        self.a = mujoco.MjData(model)
        self.b = mujoco.MjData(model)
        self.start = np.asarray(start, dtype=float)
        self.rec = record_every
        self.n_sub = int(round(record_every / model.opt.timestep))
        self.reset(e0)

    def reset(self, e0: float | None = None):
        if e0 is not None:
            self.e0 = float(e0)
        for d, shift in ((self.a, 0.0), (self.b, self.e0)):
            mujoco.mj_resetData(self.m, d)
            d.qpos[:] = self.start + np.array([shift, 0.0])
            mujoco.mj_forward(self.m, d)
        self.k = 0
        self.t = [0.0]
        self.gap = [gap_of(self.a.qpos, self.b.qpos)]
        self.qa = [self.a.qpos.copy()]
        self.qb = [self.b.qpos.copy()]

    def step(self):
        """One recording interval: the same number of physics steps for both runs. No input, no noise."""
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.a)
            mujoco.mj_step(self.m, self.b)
        self.k += 1
        self.t.append(self.k * self.rec)
        self.gap.append(gap_of(self.a.qpos, self.b.qpos))
        self.qa.append(self.a.qpos.copy())
        self.qb.append(self.b.qpos.copy())

    def run(self, seconds: float):
        for _ in range(int(round(seconds / self.rec)) - self.k):
            self.step()
        return np.array(self.t), np.array(self.gap)


def first_over(t, gap, level: float):
    """The first recorded time at which the gap is above `level`; None if it never is."""
    idx = np.nonzero(np.asarray(gap) > level)[0]
    return float(np.asarray(t)[idx[0]]) if len(idx) else None


def fit_growth(t, gap, eps: float, fit_below: float = 1 / 3, min_points: int = 20):
    """Fit log(gap) = log(g0) + lambda * t on the stretch before the gap first passes eps * fit_below.

    Above that the gap is no longer small next to the swing itself and stops growing exponentially.
    Returns None until the gap has got that far.
    """
    t, gap = np.asarray(t), np.asarray(gap)
    idx = np.nonzero(gap > eps * fit_below)[0]
    if not len(idx) or idx[0] < min_points:
        return None
    sel = slice(0, idx[0])
    lam, log_g0 = np.polyfit(t[sel], np.log(np.maximum(gap[sel], 1e-300)), 1)
    return SimpleNamespace(lam=float(lam), log_g0=float(log_g0), fit_until=float(t[idx[0]]))


def horizon_formula(lam: float, eps: float, e0: float) -> float:
    """h* = (1 / lambda) * ln(eps / e0), in seconds."""
    return math.log(eps / e0) / lam


def summarize(t, gap, e0: float, eps: float):
    """One row of the table: growth rate, doubling time, when the gap passed the tolerance."""
    fit = fit_growth(t, gap, eps)
    over = first_over(t, gap, eps)
    if fit is None:
        return dict(e0=e0, eps=eps, lam=None, doubling_s=None, measured_s=over, formula_s=None, fit_until_s=None)
    return dict(e0=e0, eps=eps, lam=fit.lam, doubling_s=math.log(2) / fit.lam, measured_s=over,
                formula_s=horizon_formula(fit.lam, eps, e0), fit_until_s=fit.fit_until, log_g0=fit.log_g0)


def many_starts(model, n: int, seed: int, lo: float, hi: float, e0s, eps: float, seconds: float, rec: float = 0.01):
    """The same experiment from `n` other starts (both angles drawn between lo and hi, at rest).

    Returns the growth rate fitted to the mean of log(gap) for the smallest e0, and for each e0 the
    time at which each pair passed eps.
    """
    rng = np.random.default_rng(seed)
    starts = [np.array([rng.uniform(lo, hi), rng.uniform(lo, hi)]) for _ in range(n)]
    out = {}
    logs = None
    for e0 in e0s:
        hs, rows = [], []
        for s in starts:
            t, g = Pair(model, s, e0, rec).run(seconds)
            h = first_over(t, g, eps)
            hs.append(math.inf if h is None else h)
            rows.append(np.log(g + 1e-300))
        out[e0] = np.array(hs)
        if e0 == min(e0s):
            logs = np.mean(rows, axis=0)
    band = (logs > math.log(min(e0s) * 100)) & (logs < math.log(1e-2))
    sel = np.nonzero(band)[0]
    lam = float(np.polyfit(t[sel], logs[sel], 1)[0])
    return SimpleNamespace(starts=starts, h=out, lam=lam, fitted_between=(float(t[sel[0]]), float(t[sel[-1]])))


# ------------------------------------------------------------------ the motor warming up (simulated)
def thermal_truth(p: dict, n: int):
    """First-order heating: T[k+1] = T[k] + (dt / tau) * (T_amb + dT_ss - T[k]). Invented parameters."""
    T = np.empty(n)
    T[0] = p["T_amb"]
    for k in range(n - 1):
        T[k + 1] = T[k] + p["dt_s"] / p["tau_s"] * (p["T_amb"] + p["dT_ss"] - T[k])
    return T


def thermal_errors(p: dict):
    """e(h) of a straight line fitted to the first `seen_s` seconds, and of persistence, from that point on.

    Root mean square over `seeds` draws of the reading noise. The forecast is scored against the true
    temperature (the simulation knows it).
    """
    dt = p["dt_s"]
    n_seen = int(round(p["seen_s"] / dt)) + 1
    n_ahead = int(round(p["ahead_s"] / dt))
    truth = thermal_truth(p, n_seen + n_ahead)
    t = np.arange(n_seen + n_ahead) * dt
    rng = np.random.default_rng(p["seed"])
    lead = np.arange(1, n_ahead + 1)
    se_line, se_pers, slopes, example = np.zeros(n_ahead), np.zeros(n_ahead), [], None
    for _ in range(p["seeds"]):
        y = truth[:n_seen] + rng.normal(0.0, p["sensor_sigma"], n_seen)
        slope, icept = np.polyfit(t[:n_seen], y, 1)
        slopes.append(slope)
        if example is None:                                       # the first draw, to show what one fit looks like
            example = dict(readings=y.tolist(), intercept=float(icept), slope=float(slope))
        future = truth[n_seen - 1 + lead]
        se_line += (icept + slope * t[n_seen - 1 + lead] - future) ** 2
        se_pers += (y[-1] - future) ** 2
    slope_true_end = (p["T_amb"] + p["dT_ss"] - truth[n_seen - 1]) / p["tau_s"]      # the true slope where the fit ends
    return dict(lead_s=(lead * dt).tolist(), line=np.sqrt(se_line / p["seeds"]).tolist(),
                persistence=np.sqrt(se_pers / p["seeds"]).tolist(), truth=truth.tolist(), t=t.tolist(),
                n_seen=n_seen, example=example, fitted_slope_mean=float(np.mean(slopes)), true_slope_at_end_of_fit=float(slope_true_end),
                true_slope_at_start=float(p["dT_ss"] / p["tau_s"]))


# ------------------------------------------------------------------ the repeating joint (simulated SO-101)
def load_arm(scene_xml):
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    jid = [m.actuator_trnid[i, 0] for i in range(m.nu)]
    arm = SimpleNamespace(m=m, d=d, nu=m.nu, names=[m.joint(j).name for j in jid],
                          qadr=[int(m.jnt_qposadr[j]) for j in jid], vadr=[int(m.jnt_dofadr[j]) for j in jid],
                          lo=m.actuator_ctrlrange[:, 0].copy(), hi=m.actuator_ctrlrange[:, 1].copy())
    home = m.key_qpos[0][arm.qadr].copy() if m.nkey > 0 else m.qpos0[arm.qadr].copy()
    span = arm.hi - arm.lo
    arm.home = np.clip(home, arm.lo + 0.15 * span, arm.hi - 0.15 * span)
    return arm


def record_repeating(arm, seed: int, seconds: float, f0: float, T_C: float):
    """The repeating half of one lab episode: every joint follows its own sine wave at f0 Hz.

    The random numbers are drawn in the same order as in the lab's `record_episode`, so seed s
    gives the first half of lab episode s.
    """
    m, d = arm.m, arm.d
    r = np.random.default_rng(seed)
    K_full = int(round(12.0 / T_C))                               # the lab episode is 12 s long
    hold = int(round(1.0 / T_C))
    span = (arm.hi - arm.lo) / 2
    amp = r.uniform(0.10, 0.20, arm.nu) * span
    phase = r.uniform(0, 2 * np.pi, arm.nu)
    r.uniform(-0.2, 0.2, (K_full // hold + 1, arm.nu))            # the targets of the other half: drawn, not used
    q0 = arm.home + r.normal(0, 0.03, arm.nu)
    n_sub = int(round(T_C / m.opt.timestep))
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = q0
    mujoco.mj_forward(m, d)
    K = int(round(seconds / T_C))
    q = np.zeros((K, arm.nu))
    for k in range(K):
        u = np.clip(arm.home + amp * np.sin(2 * np.pi * f0 * k * T_C + phase), arm.lo, arm.hi)
        q[k] = d.qpos[arm.qadr]                                   # record first, then act
        d.ctrl[:] = u
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
    return q


def naive_error(Y, kind: str, h: int, m_season: int, start: int) -> float:
    """RMS error at lead h over all joints; forecasts are made from step `start` of each stretch on."""
    err = []
    for y in Y:
        t = np.arange(start, len(y) - h)
        if len(t) == 0:
            continue
        if kind == "persistence":
            yhat = y[t]
        elif kind == "seasonal":
            yhat = y[t + h - m_season * int(np.ceil(h / m_season))]
        else:
            raise ValueError(kind)
        err.append((y[t + h] - yhat) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(err))))


def repeating_errors(scene_xml, p: dict):
    arm = load_arm(scene_xml)
    T_C, f0 = p["T_C"], p["f0"]
    m_season = int(round(1 / (f0 * T_C)))
    Y = [record_repeating(arm, s, p["seconds"], f0, T_C) for s in range(p["episodes"])]
    start = m_season + int(round(p["skip_after_first_period_s"] / T_C))
    leads = list(range(1, int(round(p["max_lead_s"] / T_C)) + 1))
    out = dict(lead_s=[h * T_C for h in leads], m_season=m_season, scored_from_step=start,
               seasonal=[naive_error(Y, "seasonal", h, m_season, start) for h in leads],
               persistence=[naive_error(Y, "persistence", h, m_season, start) for h in leads],
               seasonal_from_first_period=[naive_error(Y, "seasonal", h, m_season, m_season) for h in leads],
               sd_of_series=float(np.sqrt(np.mean([np.var(y, axis=0).mean() for y in Y]))),
               joints=arm.names, trace_joint=arm.names[p["show_joint"]],
               trace=Y[0][:, p["show_joint"]].tolist(), trace_dt=T_C)
    return out
