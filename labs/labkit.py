# Copied from the lecturer's private repository by bin/publish_labs.py. Do not edit this copy; changes are overwritten on the next publish.
"""labkit: shared helpers for the lab project of *Predictive AI: Principles and Practice of Forecasting*.

Milestone 1 builds these functions one by one in the notebook. From milestone 2 on, each
notebook loads this file instead of repeating them. It depends only on mujoco, numpy and pandas
(and the Python standard library). Milestones 4 and 5 add the functions from `transitions` on,
milestone 6 those from `remember_model` on.

An *episode* is a dict with keys
    t        (K,)     time stamps in seconds
    q        (K, nu)  joint angles reported by the simulator, in radians   -> observation.state
    qd       (K, nu)  joint velocities, in radians per second
    u        (K, nu)  position targets sent to the actuators, in radians   -> action
    segment  (K,)     "periodic" or "random"
"""
import math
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

# --- [scores]
def pinball(y, q, tau):
    """Pinball loss of reporting q as the tau-quantile when y happens.

    Each unit by which y ends up above q costs tau; each unit below costs 1 - tau.
    """
    diff = np.asarray(y, dtype=float) - q
    return np.where(diff >= 0, tau * diff, (tau - 1) * diff)

def interval_score(lo, hi, y, alpha=0.1):
    """Score of an interval meant to hold y with probability 1 - alpha (lower is better):
    its width, plus 2 / alpha times the distance by which y falls outside it."""
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)

_erf = np.vectorize(math.erf, otypes=[float])

def norm_cdf(z):
    """Distribution function of the standard normal."""
    return 0.5 * (1 + _erf(np.asarray(z, dtype=float) / math.sqrt(2)))

def crps_gauss(mu, sd, y):
    """CRPS of the forecast N(mu, sd^2) when y happens (a closed form)."""
    z = (y - mu) / sd
    pdf = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    return sd * (z * (2 * norm_cdf(z) - 1) + 2 * pdf - 1 / math.sqrt(math.pi))

def crps_errors(e, errors):
    """CRPS of the forecast "my point forecast plus one of my past errors, each equally likely".

    e = y - point for the cases to be scored; `errors` are the past errors. The CRPS equals
    E|X - y| - E|X - X'| / 2, where X and X' are two independent draws from the forecast;
    both means are computed exactly from the sorted errors.
    """
    r = np.sort(np.asarray(errors, dtype=float))
    N = len(r)
    cs = np.r_[0.0, np.cumsum(r)]
    k = np.searchsorted(r, e)                                      # how many past errors lie below e
    first = (e * k - cs[k] + (cs[N] - cs[k]) - e * (N - k)) / N    # E|X - y|
    i = np.arange(1, N + 1)
    return first - np.sum((2 * i - N - 1) * r) / N ** 2            # minus E|X - X'| / 2

# --- [run_filters]
def run_filters(ep, joint, y, cv, arx):
    """Run the two Kalman filters of milestone 2 over the readings y of one joint of one episode.

    cv = cv_model(...) is the constant-velocity model; arx = fit_arx(...) is the model that
    has the command as an input. Returns what `late_forecasts` needs.
    """
    A, Q, C, R = cv
    A2, B2, C2, resid_var = arx
    u = ep["u"][:, joint]
    X, _, P = run_kf(y, A, Q, C, R, x0=[y[0], 0.0], P0=np.diag([R[0, 0], 1.0]))
    U = np.column_stack([u, np.ones(len(u))])                      # inputs of the second model: the command and a constant
    Q2 = np.diag([resid_var, 0.0])
    X2, _, P2 = run_kf(y, A2, Q2, C2, R, B=B2, U=U, x0=[y[0], y[0]], P0=np.eye(2) * R[0, 0])
    return dict(q=ep["q"][:, joint], qd=ep["qd"][:, joint], u=u, y=y, segment=ep["segment"],
                cv=(X, P, A, Q, C), cmd=(X2, P2, A2, Q2, C2, B2, U))

# --- [late_forecasts]
def late_forecasts(F, d, lead, skip=50, jump=0.05, window=15):
    """Readings arrive d steps late. For every step s: what four forecasters say about the true
    angle at step s + d ("now"), each using only what is known at that moment.

      stale   the latest reading, taken as if it were current
      sent    the command sent lead[segment] steps before now: no reading, no model
      cv      the constant-velocity filter, pushed d steps ahead; cv_sd is the sd it claims
      cmd     the filter with the command, pushed d steps ahead with the commands already sent;
              cmd_sd is the sd it claims

    F comes from `run_filters`. Returns {segment: columns}; a row is kept when steps s and s + d
    both lie in that segment and s >= skip. `target` is the true angle now. Three more columns
    describe the moment: `speed` (the true speed at step s), `since_jump` (steps since the
    command last jumped by more than `jump`) and `feat` (the largest change among the last
    `window` commands sent).
    """
    q, u, y, seg = F["q"], F["u"], F["y"], F["segment"]
    T = len(q) - d
    s = np.arange(T)
    X, P, A, Q, C = F["cv"]
    X2, P2, A2, Q2, C2, B2, U = F["cmd"]

    def claimed_sd(P, A, Q):                                       # the predict step, d times, for the variance
        for _ in range(d):
            P = A @ P @ A.T + Q
        return np.sqrt(P[:T, 0, 0])

    du = np.abs(np.diff(u, prepend=u[0]))                          # how much each command differs from the one before
    since = np.empty(len(u))
    last = -10 ** 6
    for k in range(len(u)):
        if du[k] > jump:
            last = k
        since[k] = k - last
    out = dict(
        target=q[s + d],
        stale=y[:T],
        sent=np.where(seg[s] == "periodic", u[np.maximum(s + d - lead["periodic"], 0)],
                      u[np.maximum(s + d - lead["random"], 0)]),
        cv=forecast_ahead(X, A, C, d) if d else X[:, 0],
        cv_sd=claimed_sd(P, A, Q),
        cmd=forecast_ahead(X2, A2, C2, d, B=B2, U=U) if d else X2[:, 0],
        cmd_sd=claimed_sd(P2, A2, Q2),
        speed=np.abs(F["qd"][:T]),
        since_jump=since[s + d],
        feat=np.maximum.reduce([du[np.maximum(s + d - k, 0)] for k in range(window)]),
    )
    keep = {name: (seg[s] == name) & (seg[s + d] == name) & (s >= skip) for name in ("periodic", "random")}
    return {name: {k: v[m] for k, v in out.items()} for name, m in keep.items()}

# --- [windows]
def windows(series, L, h, skip=0):
    """Cut every series into pairs (the latest L values, the value h steps later).

    Returns W with W[:, k] = y[t - k], the targets y[t + h], and `where` with one row
    (index of the series, t) per window. Windows start at t = max(skip, L - 1).
    """
    Ws, targets, where = [], [], []
    for j, y in enumerate(series):
        t = np.arange(max(skip, L - 1), len(y) - h)
        Ws.append(np.stack([y[t - k] for k in range(L)], axis=1))
        targets.append(y[t + h])
        where.append(np.column_stack([np.full(len(t), j), t]))
    return np.concatenate(Ws), np.concatenate(targets), np.concatenate(where)

# --- [knn_forecast]
def knn_forecast(X_train, y_train, X_test, k=5):
    """Nearest neighbours: for each row of X_test, the mean of y_train over the k most similar rows of X_train."""
    out = np.empty(len(X_test))
    sq = np.sum(X_train ** 2, axis=1)
    for start in range(0, len(X_test), 2000):                      # in blocks, to keep the distance table small
        Z = X_test[start:start + 2000]
        dist2 = sq[None, :] - 2 * Z @ X_train.T                    # squared distance, up to a term that is the same for every candidate
        nearest = np.argpartition(dist2, k - 1, axis=1)[:, :k]
        out[start:start + 2000] = y_train[nearest].mean(axis=1)
    return out

# --- [conformal_quantile]
def conformal_quantile(scores, alpha=0.1):
    """The threshold of split conformal prediction: the k-th smallest of the n calibration
    scores, with k = ceil((n + 1)(1 - alpha)). With too few scores (k > n) it is infinite."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)                   # the tiny number guards against rounding in (n + 1)(1 - alpha)
    return float("inf") if k > n else float(np.partition(scores, k - 1)[k - 1])

# --- [quantile_tracking]
def quantile_tracking(scores, eta, q0, delay=0, alpha=0.1):
    """Online calibration. q[t] is the threshold in use at step t. Whenever an answer arrives,
    the threshold moves up by eta * (1 - alpha) if that step was a miss, and down by eta * alpha
    if it was not.

    The answer for step t exists only `delay` steps later, so step t can use the outcomes up
    to step t - delay. With delay=0 the outcome of a step is used the moment the forecast is
    made, which a system that forecasts `delay` steps ahead cannot do.
    """
    T = len(scores)
    q = np.empty(T)
    cur = q0
    for t in range(T):
        q[t] = cur
        j = t - delay                                              # the newest step whose answer has arrived
        if j >= 0:
            cur = cur + eta * (float(scores[j] > q[j]) - alpha)
    return q

# --- [set_payload]
def set_payload(arm, kg, body="gripper"):
    """Add `kg` to the mass of one body of the model; kg = 0 restores the model as it was loaded."""
    if not hasattr(arm, "mass0"):
        arm.mass0 = arm.m.body_mass.copy()
    arm.m.body_mass[:] = arm.mass0
    arm.m.body_mass[mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_BODY, body)] += kg
    mujoco.mj_setConst(arm.m, arm.d)                               # recompute the constants that depend on the masses
# --- [transitions]
def transitions(episodes):
    """Arrange episodes as rows (x[t], u[t]) -> x[t+1]. The state is x = [q, qd]: angles, then velocities."""
    X, U, X_next = [], [], []
    for ep in episodes:
        x = np.column_stack([ep["q"], ep["qd"]])
        X.append(x[:-1]); U.append(ep["u"][:-1]); X_next.append(x[1:])
    return np.concatenate(X), np.concatenate(U), np.concatenate(X_next)

# --- [fit_linear_dynamics]
def fit_linear_dynamics(X, U, X_next):
    """Least squares for x[t+1] = A x[t] + B u[t] + c.

    Returns W with [x, u, 1] @ W = x[t+1]: the first nx rows are A transposed, the next nu
    rows are B transposed, the last row is c.
    """
    Z = np.column_stack([X, U, np.ones(len(X))])
    return np.linalg.lstsq(Z, X_next, rcond=None)[0]

# --- [rollout_linear]
def rollout_linear(W, x0, U):
    """Feed the linear model its own output. x0 is (N, nx), U is (N, H, nu); returns the states, (N, H, nx)."""
    x = x0
    out = np.zeros((len(x0), U.shape[1], x0.shape[1]))
    one = np.ones((len(x0), 1))
    for h in range(U.shape[1]):
        x = np.hstack([x, U[:, h], one]) @ W
        out[:, h] = x
    return out

# --- [rollout_origins]
def rollout_origins(episodes, segment, H=50, every=5, skip=50):
    """Forecast origins for a rollout of H steps, one every `every` steps, inside one kind of segment.

    An origin is kept only if the H steps after it stay in the same segment. Returns a dict:
    x0 (N, nx) the state at the origin, prev (N, nx) the state one step earlier,
    U (N, H, nu) the commands sent from the origin on, target (N, H, nu) the angles that followed,
    ep and t (which episode, which step).
    """
    out = dict(x0=[], prev=[], U=[], target=[], ep=[], t=[])
    for j, ep in enumerate(episodes):
        x = np.column_stack([ep["q"], ep["qd"]])
        nu = ep["q"].shape[1]
        for t in range(skip, len(x) - H, every):
            if ep["segment"][t] != segment or ep["segment"][t + H] != segment:
                continue
            out["x0"].append(x[t]); out["prev"].append(x[t - 1]); out["U"].append(ep["u"][t:t + H])
            out["target"].append(x[t + 1:t + 1 + H, :nu]); out["ep"].append(j); out["t"].append(t)
    return {k: np.array(v) for k, v in out.items()}

# --- [arx_rollout]
def arx_rollout(y, u, t, coef, lags, p=2, H=30, plan=True):
    """Roll a model from fit_lagged forward H steps from every origin in `t` (an array of step numbers).

    plan=True: the commands after the origin are known (the recorded ones; past the end of the
    series the last one is repeated). plan=False: the last command sent, u[t], is held.
    Returns an array (len(t), H); column h-1 is the forecast of y[t + h].
    """
    n = len(y)
    hist = [y[t - i].copy() for i in range(p)]
    out = np.empty((len(t), H))
    for j in range(H):                                             # step j predicts y[t + j + 1]
        nxt = sum(coef[i] * hist[i] for i in range(p)) + coef[-1]
        for m, k in enumerate(lags):
            idx = np.minimum(t + j - k, n - 1) if plan else np.minimum(t + j - k, t)
            nxt = nxt + coef[p + m] * u[idx]
        out[:, j] = nxt
        hist = [nxt] + hist[:-1]
    return out

# --- [ArmSim]
class ArmSim:
    """The arm as a controller meets it: read an observation, send a command, one control period passes.

    It has its own MjData, so several can exist side by side. On a real arm the same three
    lines would talk to the motors instead of to the simulator.
    """
    def __init__(self, arm, q0, qd0=None, T_C=0.02):
        self.arm, self.m, self.d = arm, arm.m, mujoco.MjData(arm.m)
        self.n_sub = int(round(T_C / arm.m.opt.timestep))
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[arm.qadr] = q0
        if qd0 is not None:
            self.d.qvel[arm.vadr] = qd0
        mujoco.mj_forward(self.m, self.d)

    def observe(self):
        """The state the controller sees: joint angles, then joint velocities."""
        return np.concatenate([self.d.qpos[self.arm.qadr], self.d.qvel[self.arm.vadr]])

    def send(self, u):
        """Send a position command and let one control period pass."""
        self.d.ctrl[:] = np.clip(u, self.arm.lo, self.arm.hi)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)

# --- [plan_noise]
def plan_noise(rng, N, H, nu, sigma, shape="shared"):
    """Random changes to a plan of H commands, for N candidates: an array (N, H, nu).

    shape="iid":    every step of every candidate gets its own draw;
    shape="shared": one draw per candidate, the same at all H steps (the whole plan is shifted);
    shape="knots":  draws at 4 points along the plan, straight lines in between.
    """
    if shape == "iid":
        return rng.normal(0, sigma, (N, H, nu))
    if shape == "shared":
        return np.repeat(rng.normal(0, sigma, (N, 1, nu)), H, 1)
    knots = rng.normal(0, sigma, (N, 4, nu))
    tk = np.linspace(0, H - 1, 4)
    h = np.arange(H)
    i0 = np.clip(np.searchsorted(tk, h, side="right") - 1, 0, 2)
    w1 = (h - tk[i0]) / (tk[i0 + 1] - tk[i0])
    return knots[:, i0, :] * (1 - w1)[None, :, None] + knots[:, i0 + 1, :] * w1[None, :, None]

# --- [mppi_step]
def mppi_step(rollout, step_cost, x, plan, rng, lo, hi, N=256, sigma=0.1, eta=0.1, shape="shared", smooth=0.01):
    """One MPPI update of a plan (H, nu), from the state x.

    rollout(x0, U) is the model: states (N, H, nx) for N candidate plans U (N, H, nu).
    step_cost(Q, U) returns the cost of every step, (N, H), from the angles Q and the commands U.
    Draw N candidates around the plan, roll each one out in the model, add up its cost, and
    return the average of the candidates, weighted by exp(-cost / eta) with the costs standardized.
    Also returns the effective number of candidates, 1 / sum(w^2).
    """
    H, nu = plan.shape
    eps = plan_noise(rng, N, H, nu, sigma, shape)
    eps[0] = 0                                                     # candidate 0 is the plan itself
    U = np.clip(plan[None] + eps * (hi - lo) / 2, lo, hi)
    Q = rollout(np.tile(x, (N, 1)), U)[:, :, :nu]
    c = step_cost(Q, U).sum(1) + smooth * (np.diff(U, axis=1) ** 2).sum((1, 2))
    z = (c - c.min()) / (c.std() + 1e-12)
    w = np.exp(-z / eta)
    w /= w.sum()
    return (w[:, None, None] * U).sum(0), float(1.0 / np.sum(w ** 2))
# --- [MPPIPolicy]
class MPPIPolicy:
    """A controller of the shape `policy(obs) -> action` that plans with a model.

    Every k steps it improves its plan with `updates` MPPI updates from the observed state,
    commits to it, and then sends the next k commands of that plan one by one.
    k = 1 is receding-horizon control: replan at every step, send only the first command.
    """
    def __init__(self, rollout, step_cost, first_command, lo, hi, seed=0, N=256, H=20,
                 shape="shared", sigma=0.1, eta=0.1, k=1, updates=1):
        self.rollout, self.step_cost, self.lo, self.hi = rollout, step_cost, lo, hi
        self.N, self.H, self.shape, self.sigma, self.eta, self.k, self.updates = N, H, shape, sigma, eta, k, updates
        self.rng = np.random.default_rng(seed)
        self.plan = np.tile(first_command, (H, 1))                 # start by planning to hold the first command
        self.t, self.t_plan, self.committed, self.seconds = 0, 0, None, []

    def __call__(self, obs):
        if self.t % self.k == 0:                                   # time to replan
            t0 = time.perf_counter()
            for _ in range(self.updates):
                self.plan, self.n_eff = mppi_step(self.rollout, self.step_cost, obs, self.plan, self.rng, self.lo, self.hi,
                                                  N=self.N, sigma=self.sigma, eta=self.eta, shape=self.shape)
            self.seconds.append((time.perf_counter() - t0) / self.updates)
            self.committed, self.t_plan = self.plan.copy(), self.t
            # the next plan starts from this one, moved k steps earlier; its end repeats the last command
            self.plan = np.vstack([self.plan[self.k:], np.tile(self.plan[-1], (min(self.k, self.H), 1))])[:self.H]
        u = self.committed[min(self.t - self.t_plan, self.H - 1)]
        self.t += 1
        return u

# --- [plan_audit]
def plan_audit(arm, rollout, step_cost, x, plan, T_C=0.02):
    """The cost of one plan twice: as the model predicts it, and as the arm delivers it (open loop, from state x)."""
    nu = arm.nu
    said = float(step_cost(rollout(x[None], plan[None])[:, :, :nu], plan[None]).sum())
    sim = ArmSim(arm, x[:nu], x[nu:], T_C=T_C)
    q = []
    for u in plan:
        sim.send(u); q.append(sim.observe()[:nu])
    return said, float(step_cost(np.array(q)[None], plan[None]).sum())

# --- [control_loop]
def control_loop(sim, policy, step_cost, steps, T_C=0.02, audit_every=0):
    """Read the observation, compute, send the command; `steps` times.

    Returns the cost actually paid (the step costs times T_C, added up), the angles visited,
    and, if audit_every > 0 and the policy plans, audits of its plan every `audit_every` steps.
    """
    nu = sim.arm.nu
    cost, Q, audits = 0.0, [], []
    for t in range(steps):
        obs = sim.observe()
        Q.append(obs[:nu].copy())
        u = policy(obs)
        if audit_every and t % audit_every == 0 and getattr(policy, "t_plan", None) == t:
            audits.append(plan_audit(sim.arm, policy.rollout, step_cost, obs, policy.committed, T_C=T_C))
        sim.send(u)
        cost += float(step_cost(sim.observe()[:nu][None, None], np.asarray(u)[None, None])[0, 0]) * T_C
    Q.append(sim.observe()[:nu].copy())
    return dict(cost=cost, Q=np.array(Q), audits=np.array(audits))
# --- [fault_tools]
def remember_model(arm):
    """Keep a copy of the model parameters that a fault may change (once, the first time it is called)."""
    if not hasattr(arm, "base"):
        m = arm.m
        arm.base = dict(mass=m.body_mass.copy(), damping=m.dof_damping.copy(), friction=m.dof_frictionloss.copy(),
                        gain=m.actuator_gainprm.copy(), bias=m.actuator_biasprm.copy())

def restore_model(arm):
    """Put the model back as it was loaded."""
    m, b = arm.m, arm.base
    m.body_mass[:] = b["mass"]; m.dof_damping[:] = b["damping"]; m.dof_frictionloss[:] = b["friction"]
    m.actuator_gainprm[:] = b["gain"]; m.actuator_biasprm[:] = b["bias"]
    mujoco.mj_setConst(m, arm.d)

def add_mass_now(arm, kg, body="gripper"):
    """Add `kg` to one body while the arm is moving.

    mj_setConst recomputes the constants that depend on the masses and uses the data to do it,
    so the state is saved before and put back after.
    """
    m, d = arm.m, arm.d
    qpos, qvel, act, now = d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.time
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    m.body_mass[i] = arm.base["mass"][i] + kg
    mujoco.mj_setConst(m, d)
    d.qpos[:], d.qvel[:], d.time = qpos, qvel, now
    if len(act):
        d.act[:] = act
    mujoco.mj_forward(m, d)

# --- [record_fault_episode]
def record_fault_episode(arm, seed, fault=None, k_fault=None, size=None, joint=1, seconds=12.0, f0=0.5, T_C=0.02):
    """An episode of record_episode (same seed, same commands), with a fault that starts at control step k_fault.

    fault: None       no fault: the recording equals record_episode(arm, seed)
           "payload"  `size` kg appear in the gripper
           "stuck"    the joint seizes (a very large dry friction)
           "friction" the joint's friction and damping grow to `size` times their value over 4 s, then stay
           "weak"     the joint's motor keeps only the fraction `size` of its position gain
    Besides the keys of an episode it returns k_fault and new_target, which is True at the steps
    where the command jumps to a new random target.
    """
    m, d = arm.m, arm.d
    remember_model(arm)
    r = np.random.default_rng(seed)
    K = int(round(seconds / T_C))
    half, hold = K // 2, int(round(1.0 / T_C))
    span = (arm.hi - arm.lo) / 2
    amp = r.uniform(0.10, 0.20, arm.nu) * span
    phase = r.uniform(0, 2 * np.pi, arm.nu)
    goals = arm.home + r.uniform(-0.2, 0.2, (K // hold + 1, arm.nu)) * span
    q0 = arm.home + r.normal(0, 0.03, arm.nu)
    n_sub = int(round(T_C / m.opt.timestep))
    dof = arm.vadr[joint]
    restore_model(arm)
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = q0
    mujoco.mj_forward(m, d)
    q, qd, u = np.zeros((K, arm.nu)), np.zeros((K, arm.nu)), np.zeros((K, arm.nu))
    for k in range(K):
        cmd = arm.home + amp * np.sin(2 * np.pi * f0 * k * T_C + phase) if k < half else goals[(k - half) // hold]
        u[k] = np.clip(cmd, arm.lo, arm.hi)
        q[k], qd[k] = d.qpos[arm.qadr], d.qvel[arm.vadr]          # record first, then act
        if fault is not None and k >= k_fault:
            if fault == "payload" and k == k_fault:
                add_mass_now(arm, size)
            elif fault == "stuck" and k == k_fault:
                m.dof_frictionloss[dof] = 50.0
            elif fault == "weak" and k == k_fault:
                m.actuator_gainprm[joint, 0] = arm.base["gain"][joint, 0] * size
                m.actuator_biasprm[joint, 1] = arm.base["bias"][joint, 1] * size
            elif fault == "friction":
                f = 1 + (size - 1) * min(1.0, (k - k_fault) * T_C / 4.0)
                m.dof_frictionloss[dof] = arm.base["friction"][dof] * f
                m.dof_damping[dof] = arm.base["damping"][dof] * f
        d.ctrl[:] = u[k]
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
    restore_model(arm)
    new_target = np.zeros(K, bool)
    new_target[half::hold] = True
    return dict(t=np.arange(K) * T_C, q=q, qd=qd, u=u, segment=np.where(np.arange(K) < half, "periodic", "random"),
                k_fault=k_fault, new_target=new_target)

# --- [moving_mean]
def moving_mean(x, w):
    """The mean of the last w values at every step; NaN for the first w - 1 steps."""
    c = np.cumsum(np.concatenate([[0.0], x]))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out

# --- [first_alarm]
def first_alarm(score, threshold, start=0):
    """The first step from `start` on at which the score is above the threshold, or None."""
    idx = np.nonzero(np.asarray(score)[start:] > threshold)[0]
    return int(idx[0]) + start if len(idx) else None

# --- [held_for]
def held_for(x, steps):
    """The smallest of the last `steps` values at every step.

    `held_for(x, steps) > tol` is True exactly where x has been above tol for `steps` steps in a row.
    """
    padded = np.concatenate([np.full(steps - 1, np.inf), x])
    return np.lib.stride_tricks.sliding_window_view(padded, steps).min(axis=1)

# --- [signed_cusum]
def signed_cusum(z, c=0.5, skip=0):
    """Two running sums of a standardised residual z, one for each sign; the larger of the two at every step.

    Each step adds z - c to the first sum and -z - c to the second, and neither goes below zero.
    A residual that hovers around zero keeps both near zero. A residual that sits on one side
    by more than c keeps adding.
    """
    up = down = 0.0
    G = np.zeros(len(z))
    for t in range(skip, len(z)):
        v = 0.0 if np.isnan(z[t]) else z[t]
        up, down = max(0.0, up + v - c), max(0.0, down - v - c)
        G[t] = max(up, down)
    return G

# --- [alarm_precision]
def alarm_precision(tpr, fpr, base_rate):
    """Of the episodes in which the alarm rings, the share that really have a fault (Bayes' rule)."""
    return tpr * base_rate / (tpr * base_rate + fpr * (1 - base_rate))

# --- [end]
