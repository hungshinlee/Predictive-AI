# Copied from the lecturer's private repository by bin/publish_labs.py. Do not edit this copy; changes are overwritten on the next publish.
"""labkit: shared helpers for the lab project of *Predictive AI: Principles and Practice of Forecasting*.

Milestone 1 builds these functions one by one in the notebook. From milestone 2 on, each
notebook loads this file instead of repeating them. It depends only on mujoco, numpy and pandas.

An *episode* is a dict with keys
    t        (K,)     time stamps in seconds
    q        (K, nu)  joint angles reported by the simulator, in radians   -> observation.state
    qd       (K, nu)  joint velocities, in radians per second
    u        (K, nu)  position targets sent to the actuators, in radians   -> action
    segment  (K,)     "periodic" or "random"
"""
from types import SimpleNamespace

import mujoco
import numpy as np
import pandas as pd

# --- [load_arm]
def load_arm(scene_xml):
    """Load an MJCF scene and collect what the lab needs to know about the arm."""
    m = mujoco.MjModel.from_xml_path(scene_xml)      # what does not change: bodies, joints, actuators
    d = mujoco.MjData(m)                             # what changes: qpos, qvel, ctrl, time
    jid = [m.actuator_trnid[i, 0] for i in range(m.nu)]           # the joint each actuator drives
    arm = SimpleNamespace(
        m=m, d=d, nu=m.nu,
        names=[m.joint(j).name for j in jid],
        qadr=[int(m.jnt_qposadr[j]) for j in jid],                # where each joint sits in qpos
        vadr=[int(m.jnt_dofadr[j]) for j in jid],                 # ... and in qvel
        lo=m.actuator_ctrlrange[:, 0].copy(),
        hi=m.actuator_ctrlrange[:, 1].copy(),
    )
    home = m.key_qpos[0][arm.qadr].copy() if m.nkey > 0 else m.qpos0[arm.qadr].copy()
    span = arm.hi - arm.lo
    arm.home = np.clip(home, arm.lo + 0.15 * span, arm.hi - 0.15 * span)   # keep clear of the joint limits
    return arm

# --- [simulate]
def simulate(arm, u_fn, seconds, q0=None, T_C=0.02):
    """Run the arm for `seconds`. `u_fn(k)` returns the command for control period k.

    Three time scales are involved: the physics timestep (arm.m.opt.timestep), the control
    period T_C (one new command every n_sub physics steps), and the recording interval,
    which here equals T_C. Returns t, q, qd, u.
    """
    m, d = arm.m, arm.d
    n_sub = int(round(T_C / m.opt.timestep))
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = arm.home if q0 is None else q0
    mujoco.mj_forward(m, d)
    K = int(round(seconds / T_C))
    q, qd, u = np.zeros((K, arm.nu)), np.zeros((K, arm.nu)), np.zeros((K, arm.nu))
    for k in range(K):
        u[k] = np.clip(u_fn(k), arm.lo, arm.hi)
        q[k], qd[k] = d.qpos[arm.qadr], d.qvel[arm.vadr]          # record first, then act
        d.ctrl[:] = u[k]
        for _ in range(n_sub):
            mujoco.mj_step(m, d)                                  # x_{t+1} = f(x_t, u_t)
    return np.arange(K) * T_C, q, qd, u

# --- [record_episode]
def record_episode(arm, seed, seconds=12.0, f0=0.5, T_C=0.02):
    """One episode: a periodic motion in the first half, random targets in the second half.

    The start pose, amplitudes, phases and targets all depend on `seed`, so two episodes
    are never the same recording.
    """
    r = np.random.default_rng(seed)
    K = int(round(seconds / T_C))
    half = K // 2
    hold = int(round(1.0 / T_C))                                  # a new random target every second
    span = (arm.hi - arm.lo) / 2
    amp = r.uniform(0.10, 0.20, arm.nu) * span
    phase = r.uniform(0, 2 * np.pi, arm.nu)
    goals = arm.home + r.uniform(-0.2, 0.2, (K // hold + 1, arm.nu)) * span

    def u_fn(k):
        if k < half:
            return arm.home + amp * np.sin(2 * np.pi * f0 * k * T_C + phase)
        return goals[(k - half) // hold]

    t, q, qd, u = simulate(arm, u_fn, seconds, q0=arm.home + r.normal(0, 0.03, arm.nu), T_C=T_C)
    segment = np.where(np.arange(K) < half, "periodic", "random")
    return dict(t=t, q=q, qd=qd, u=u, segment=segment)

# --- [to_table]
def to_table(episodes):
    """One row per time step. Column names follow the LeRobotDataset convention."""
    rows = []
    for e, ep in enumerate(episodes):
        for k in range(len(ep["t"])):
            rows.append({
                "episode_index": e, "frame_index": k, "timestamp": float(ep["t"][k]),
                "observation.state": ep["q"][k].tolist(),         # what the robot reports
                "action": ep["u"][k].tolist(),                    # what it was told to do
                "segment": str(ep["segment"][k]),
            })
    return pd.DataFrame(rows)

# --- [e_h]
def e_h(Y, kind, h, m_season):
    """Root-mean-square error at lead h of a naive forecaster, in radians.

    Y is a list of arrays of shape (T, nu), each one an unbroken stretch of recording.
    Errors are only computed inside a stretch, never across two of them.
    kind: "persistence", "seasonal" or "cv" (constant velocity).
    """
    err = []
    for y in Y:
        t = np.arange(m_season, len(y) - h)
        if len(t) == 0:
            continue
        if kind == "persistence":
            yhat = y[t]
        elif kind == "cv":
            yhat = y[t] + h * (y[t] - y[t - 1])
        elif kind == "seasonal":
            yhat = y[t + h - m_season * int(np.ceil(h / m_season))]
        else:
            raise ValueError(kind)
        err.append((y[t + h] - yhat) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(err))))

# --- [segments]
def segments(episodes, which, noise=0.0, seed=123):
    """The joint angles of one kind of segment from every episode, with optional sensor noise."""
    r = np.random.default_rng(seed)
    out = []
    for ep in episodes:
        y = ep["q"][ep["segment"] == which]
        out.append(y + r.normal(0, noise, y.shape))
    return out
# --- [end]
