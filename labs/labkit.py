# Copied from the lecturer's private repository by bin/publish_labs.py. Do not edit this copy; changes are overwritten on the next publish.
"""labkit: shared helpers for the lab project of *Predictive AI: Principles and Practice of Forecasting*.

Milestone 1 builds these functions one by one in the notebook. From milestone 2 on, each
notebook loads this file instead of repeating them. It depends only on mujoco, numpy and pandas
(and the Python standard library).

An *episode* is a dict with keys
    t        (K,)     time stamps in seconds
    q        (K, nu)  joint angles reported by the simulator, in radians   -> observation.state
    qd       (K, nu)  joint velocities, in radians per second
    u        (K, nu)  position targets sent to the actuators, in radians   -> action
    segment  (K,)     "periodic" or "random"
"""
import time
import urllib.request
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
def record_episode(arm, seed, seconds=12.0, f0=0.5, T_C=0.02, sim=simulate):
    """One episode: a periodic motion in the first half, random targets in the second half.

    The start pose, amplitudes, phases and targets all depend on `seed`, so two episodes
    are never the same recording. `sim` is the loop that does the recording.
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

    t, q, qd, u = sim(arm, u_fn, seconds, q0=arm.home + r.normal(0, 0.03, arm.nu), T_C=T_C)
    segment = np.where(np.arange(len(t)) < half * (len(t) // K), "periodic", "random")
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
def e_h(Y, kind, h, m_season, start=None, U=None, lead=None):
    """Root-mean-square error at lead h of a naive forecaster, in the units of Y.

    Y is a list of arrays of shape (T, nu), each one an unbroken stretch of recording.
    Errors are only computed inside a stretch, never across two of them.
    kind: "persistence", "seasonal", "cv" (constant velocity), "mean" (the mean so far) or
    "command" (a command already sent). "command" also needs U, the commands of the same
    stretches, and `lead`, the number of steps by which the command leads the report, per joint.
    Forecasts are made from step `start` of each stretch on. The default is m_season, the
    first step at which seasonal naive has a value one period back.
    """
    start = m_season if start is None else start
    first = {"cv": 1, "seasonal": m_season, "command": 0 if lead is None else max(lead)}.get(kind, 0)
    if start < first:
        raise ValueError("start = %d: this forecaster would look back past the beginning of the stretch" % start)
    err = []
    for i, y in enumerate(Y):
        t = np.arange(start, len(y) - h)
        if len(t) == 0:
            continue
        if kind == "persistence":
            yhat = y[t]
        elif kind == "cv":
            yhat = y[t] + h * (y[t] - y[t - 1])
        elif kind == "seasonal":
            yhat = y[t + h - m_season * int(np.ceil(h / m_season))]
        elif kind == "mean":
            yhat = np.cumsum(y, axis=0)[t] / (t + 1)[:, None]     # rows 0..t only: nothing after the forecast is made
        elif kind == "command":
            # the command that takes effect at t + h, if it has been sent by step t; otherwise the newest one
            yhat = np.column_stack([U[i][t + h - L if h <= L else t, j] for j, L in enumerate(lead)])
        else:
            raise ValueError(kind)
        err.append((y[t + h] - yhat) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(err))))

# --- [segments]
def segments(episodes, which, noise=0.0, seed=123, key="q", every=1):
    """One kind of segment from every episode: the joint angles (key="q") or the commands (key="u").

    `noise` adds white sensor noise to every sample; `every` keeps one sample in `every`.
    """
    r = np.random.default_rng(seed)
    out = []
    for ep in episodes:
        y = ep[key][ep["segment"] == which][::every]
        out.append(y + r.normal(0, noise, y.shape))
    return out

# --- [command_lead]
def command_lead(U, Y, max_lead=30):
    """By how many steps the command leads the report, joint by joint.

    U and Y are lists of stretches (commands and reports), as in e_h. For each candidate
    lead L the command is slid L steps later and correlated with the report; the lead with
    the highest correlation, averaged over the stretches, is returned.
    """
    def corr(j, L):
        c = [np.corrcoef(u[:len(u) - L, j], y[L:, j])[0, 1] for u, y in zip(U, Y) if np.std(u[:, j]) > 0 and np.std(y[:, j]) > 0]
        return float(np.mean(c))
    return [int(max(range(max_lead), key=lambda L: corr(j, L))) for j in range(Y[0].shape[1])]

# --- [simulate_dense]
def simulate_dense(arm, u_fn, seconds, q0=None, T_C=0.02):
    """The same loop as `simulate`, but a sample is stored at every physics step.

    The command still changes once per control period. Only the recording interval is
    different: it is now the physics timestep. Returns t, q, qd, u.
    """
    m, d = arm.m, arm.d
    n_sub = int(round(T_C / m.opt.timestep))
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = arm.home if q0 is None else q0
    mujoco.mj_forward(m, d)
    K = int(round(seconds / T_C))
    q, qd, u = np.zeros((K * n_sub, arm.nu)), np.zeros((K * n_sub, arm.nu)), np.zeros((K * n_sub, arm.nu))
    for k in range(K):
        d.ctrl[:] = np.clip(u_fn(k), arm.lo, arm.hi)
        for s in range(n_sub):
            i = k * n_sub + s
            q[i], qd[i], u[i] = d.qpos[arm.qadr], d.qvel[arm.vadr], d.ctrl     # record first, then step
            mujoco.mj_step(m, d)
    return np.arange(K * n_sub) * m.opt.timestep, q, qd, u

# --- [add_sensor]
def add_sensor(q, sigma=0.0, delay=0, seed=0):
    """What a sensor reports: the true value `delay` steps late, plus white noise.

    y[t] = q[t - delay] + noise. The first `delay` samples repeat the first value.
    """
    r = np.random.default_rng(seed)
    idx = np.maximum(np.arange(len(q)) - delay, 0)
    return q[idx] + r.normal(0, sigma, np.shape(q))

# --- [cv_model]
def cv_model(dt, q_a, sigma):
    """Constant-velocity model of one joint. State x = [angle, angular velocity].

    The angle moves on at the current velocity; the velocity is pushed around by an
    unknown acceleration with variance q_a. Only the angle is measured, with noise sigma.
    """
    A = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q_a * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    C = np.array([[1.0, 0.0]])
    R = np.array([[sigma ** 2]])
    return A, Q, C, R

# --- [kf]
def kf_predict(x, P, A, Q, B=None, u=None):
    """Predict: move the estimate one step ahead and let its uncertainty grow."""
    x = A @ x if B is None else A @ x + B @ u
    return x, A @ P @ A.T + Q

def kf_update(x, P, y, C, R):
    """Update: pull the prediction towards the measurement y, by the gain K."""
    innovation = y - C @ x                       # what the measurement says that the prediction did not
    S = C @ P @ C.T + R                          # how large the innovation should be
    K = P @ C.T @ np.linalg.inv(S)
    return x + K @ innovation, (np.eye(len(x)) - K @ C) @ P, innovation, S

def run_kf(y, A, Q, C, R, B=None, U=None, x0=None, P0=None):
    """Filter a whole series. Returns the estimates X (T, n), the normalised innovation
    squared NIS (T,), and the covariances P (T, n, n).

    A reading that is missing (NaN) is skipped: that step predicts and does not update,
    and its NIS is NaN.
    """
    n = A.shape[0]
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    P = np.eye(n) if P0 is None else np.array(P0, dtype=float)
    X, NIS, Ps = np.zeros((len(y), n)), np.full(len(y), np.nan), np.zeros((len(y), n, n))
    for t in range(len(y)):
        if t > 0:
            x, P = kf_predict(x, P, A, Q, B, None if U is None else U[t - 1])
        if np.all(np.isfinite(y[t])):                # no reading, no update
            x, P, innovation, S = kf_update(x, P, np.atleast_1d(y[t]), C, R)
            NIS[t] = float(innovation @ np.linalg.inv(S) @ innovation)
        X[t], Ps[t] = x, P
    return X, NIS, Ps

# --- [forecast_ahead]
def forecast_ahead(X, A, C, d, B=None, U=None):
    """From each filtered state X[s], predict the measured quantity d steps ahead.

    Returns yhat with yhat[s] = the forecast of step s + d made at step s. With an input
    model, the commands U[s], ..., U[s + d - 1] are used: the robot already knows them.
    """
    T = len(X) - d
    x = X[:T].copy()
    for j in range(d):
        x = x @ A.T if B is None else x @ A.T + U[j:j + T] @ B.T
    return (x @ C.T)[:, 0]

# --- [fit_arx]
def fit_arx(series, commands):
    """Fit y[t+1] = a1*y[t] + a2*y[t-1] + b*u[t] + c by least squares, over a list of series.

    Returns the model in state-space form, with state x = [y[t], y[t-1]] and input [u[t], 1],
    and the variance of the one-step residual.
    """
    rows, target = [], []
    for y, u in zip(series, commands):
        rows.append(np.column_stack([y[1:-1], y[:-2], u[1:-1], np.ones(len(y) - 2)]))
        target.append(y[2:])
    rows, target = np.concatenate(rows), np.concatenate(target)
    (a1, a2, b, c), *_ = np.linalg.lstsq(rows, target, rcond=None)
    A = np.array([[a1, a2], [1.0, 0.0]])
    B = np.array([[b, c], [0.0, 0.0]])
    C = np.array([[1.0, 0.0]])
    return A, B, C, float(np.var(target - rows @ np.array([a1, a2, b, c])))

# --- [fit_lagged]
def fit_lagged(series, commands, lags, p=2):
    """Fit y[t+1] = a_1*y[t] + ... + a_p*y[t-p+1] + sum over k in lags of b_k*u[t-k] + c.

    `lags` says which commands enter the model: k = 0 is the command sent at step t,
    k = 3 the one sent three steps before. Returns the coefficients, in the order
    (a_1, ..., a_p, b_k for each k in lags, c), and the standard deviation of the
    one-step residual.
    """
    rows, target = [], []
    k0 = max(max(lags), p - 1)
    for y, u in zip(series, commands):
        t = np.arange(k0, len(y) - 1)
        rows.append(np.column_stack([y[t - i] for i in range(p)] + [u[t - k] for k in lags] + [np.ones(len(t))]))
        target.append(y[t + 1])
    rows, target = np.concatenate(rows), np.concatenate(target)
    coef = np.linalg.lstsq(rows, target, rcond=None)[0]
    return coef, float(np.std(target - rows @ coef))

def lagged_forecast(y, u, d, coef, lags, p=2):
    """Forecast y[s + d] from every step s with a model from fit_lagged.

    Only commands sent up to step s are used. Where the model asks for a later one,
    it gets the latest command that has been sent, u[s].
    """
    s = np.arange(len(y) - d)
    hist = [y[np.maximum(s - i, 0)].copy() for i in range(p)]      # y[s], y[s-1], ...
    for j in range(d):                                             # step j predicts y[s + j + 1]
        nxt = sum(coef[i] * hist[i] for i in range(p)) + coef[-1]
        for n, k in enumerate(lags):
            nxt = nxt + coef[p + n] * u[np.clip(np.minimum(s + j - k, s), 0, None)]
        hist = [nxt] + hist[:-1]
    return hist[0]

# --- [load_lerobot_episodes]
def load_lerobot_episodes(parquet):
    """Read a LeRobotDataset parquet file (a path or a URL) into a list of episodes.

    Each episode has t, q (observation.state) and u (action), in the units of the dataset.
    """
    df = pd.read_parquet(parquet)
    out = []
    for _, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        out.append(dict(t=g["timestamp"].to_numpy(dtype=float),
                        q=np.stack(g["observation.state"].to_numpy()).astype(float),
                        u=np.stack(g["action"].to_numpy()).astype(float)))
    return out

# --- [fetch]
def fetch(url, path, tries=3):
    """Download a file. The server sometimes answers "too many requests", so wait and try again."""
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, path)
            return True
        except Exception as err:
            print("download failed (%s), attempt %d of %d" % (err, k + 1, tries))
            time.sleep(5 * (k + 1))
    return False
# --- [end]
