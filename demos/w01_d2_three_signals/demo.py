#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W1 Demo 2: three signals, three shapes of e(h). Only the double pendulum is computed live.

    demo.py inspect              versions, the pendulum, is there a rehearsal, is the window available
    demo.py fetch                get the arm model (MuJoCo Menagerie, pinned commit) if it is not here
    demo.py test                 a few checks that need no screen
    demo.py rehearse             compute the two curves, run the pendulum ladder and the walk-through;
                                 write runs/rehearsal/
    demo.py check                compare the rehearsal with the numbers written on the slides
    demo.py show                 the live demo: a MuJoCo window, keys typed in this terminal
    demo.py show --no-viewer     the same loop and the same numbers, terminal only
    demo.py replay               step through the rehearsal with Enter (if the live demo fails)
    demo.py snapshot OUT.png     draw the window off screen (to check the layout; needs pillow)

Two of the three signals are curves computed by `rehearse` and only displayed by `show`:
a joint repeating a task (simulated SO-101) and a motor warming up (a thermal model with invented
parameters: there is no recording of a real motor). The double pendulum is stepped while you watch.

On macOS the live window needs `mjpython` (it ships with the mujoco package); `present.sh` picks it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import select
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
BLUE, AMBER, RED, GREEN, GREY = "\033[34m", "\033[33m", "\033[31m", "\033[32m", "\033[90m"

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
REHEARSAL = HERE / "runs" / "rehearsal"
SLIDE_NUMBERS = HERE / "slide_numbers.json"

KEYS_HELP = ("space release / pause   r back to the start   , gap ten times smaller   . ten times larger   "
             "2-6 gap 10^-n   [ ] tolerance   c curves / pendulum   x clear table   q quit")


def sig(x, n=4):
    """Round to n significant digits (so that the files do not change from one machine to the next)."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, (list, tuple)):
        return [sig(v, n) for v in x]
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return float("%.*g" % (n, x))


def fmt_gap(e0: float) -> str:
    return ("%.0e" % e0).replace("e-0", "e-") + " rad"


# ------------------------------------------------------------------ the arm model (for one of the two curves)
def find_scene(explicit: str | None = None, must: bool = True):
    cands = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    if os.environ.get("SO101_SCENE"):
        cands.append(Path(os.environ["SO101_SCENE"]).expanduser())
    for root in CFG["joint"]["search"]:
        root = Path(root).expanduser()
        if not root.is_absolute():
            root = HERE / root
        cands.append(root / CFG["joint"]["scene"])
    for c in cands:
        if c.is_file():
            return c.resolve()
    if not must:
        return None
    sys.exit("Cannot find the arm model. Looked in:\n  " + "\n  ".join(str(c) for c in cands)
             + "\nRun `./present.sh fetch`, or set SO101_SCENE to the path of scene.xml.")


def model_commit(scene) -> str:
    try:
        out = subprocess.run(["git", "-C", str(Path(scene).parent), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def env_info(scene=None) -> dict:
    import mujoco
    import numpy as np
    info = dict(date=dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), python=sys.version.split()[0],
                platform=platform.platform(), machine=platform.machine(), mujoco=mujoco.__version__,
                numpy=np.__version__)
    if scene is not None:
        info.update(model_commit=model_commit(scene), model_scene=CFG["joint"]["scene"])
    return info


# ------------------------------------------------------------------ the two curves computed before class
def compute_curves(scene) -> dict:
    import signals
    jp = CFG["joint"]
    joint = signals.repeating_errors(scene, dict(T_C=jp["T_C"], f0=jp["f0"], seconds=jp["seconds"],
                                                 episodes=jp["episodes"], show_joint=jp["show_joint"],
                                                 skip_after_first_period_s=jp["skip_after_first_period_s"],
                                                 max_lead_s=jp["max_lead_s"]))
    motor = signals.thermal_errors(CFG["motor"])
    return dict(joint={k: sig(v) for k, v in joint.items()}, motor={k: (sig(v) if k != "example" else
                {a: sig(b) for a, b in v.items()}) for k, v in motor.items()})


def at_lead(curve: dict, name: str, seconds: float) -> float:
    i = min(range(len(curve["lead_s"])), key=lambda j: abs(curve["lead_s"][j] - seconds))
    return curve[name][i]


def curves_summary(cv: dict) -> dict:
    j, m = cv["joint"], cv["motor"]
    better = [i for i, (a, b) in enumerate(zip(m["line"], m["persistence"])) if a <= b]      # where the line still wins
    cross = m["lead_s"][better[-1] + 1] if better and better[-1] + 1 < len(m["lead_s"]) else None
    return dict(
        joint=dict(unit="rad", lead_s=[0.02, 0.2, 0.5, 1.0, 2.0],
                   seasonal=[at_lead(j, "seasonal", s) for s in (0.02, 0.2, 0.5, 1.0, 2.0)],
                   persistence=[at_lead(j, "persistence", s) for s in (0.02, 0.2, 0.5, 1.0, 2.0)],
                   seasonal_max=max(j["seasonal"]), persistence_max=max(j["persistence"]),
                   seasonal_from_first_period_at_0p2s=at_lead(j, "seasonal_from_first_period", 0.2),
                   sd_of_series=j["sd_of_series"]),
        motor=dict(unit="deg C", lead_s=[10, 30, 60, 120, 240, 480],
                   line=[at_lead(m, "line", s) for s in (10, 30, 60, 120, 240, 480)],
                   persistence=[at_lead(m, "persistence", s) for s in (10, 30, 60, 120, 240, 480)],
                   line_worse_than_persistence_from_s=cross,
                   fitted_slope=m["fitted_slope_mean"], true_slope_at_end_of_fit=m["true_slope_at_end_of_fit"],
                   true_slope_at_start=m["true_slope_at_start"],
                   T_at_end_of_fit=m["truth"][m["n_seen"] - 1], T_at_the_end=m["truth"][-1],
                   T_settles_at=CFG["motor"]["T_amb"] + CFG["motor"]["dT_ss"]))


def load_curves():
    p = REHEARSAL / "curves.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ------------------------------------------------------------------ one sitting: keys, readout, table
class Session:
    """The pair of pendulums plus what the person at the keyboard can do to them."""

    def __init__(self, curves=None, page="curves"):
        import signals
        self.signals = signals
        pc = CFG["pendulum"]
        self.model = signals.pendulum_model(pc["timestep"])
        self.exps = list(pc["gap_exponents"])
        self.exp = pc["start_gap_exponent"]
        self.tols = list(pc["tolerances"])
        self.eps = pc["tolerance"]
        self.pair = signals.Pair(self.model, pc["start"], 10.0 ** -self.exp, pc["record_every"])
        self.per_frame = max(1, int(round(pc["frame_s"] / pc["record_every"])))
        self.curves = curves
        self.page = page if curves else "pendulum"
        self.running = False
        self.quit = False
        self.rows = {}               # (gap exponent, tolerance) -> one row of the table
        self.past = []               # earlier runs: (gap exponent, t, gap), for the grey lines
        self.stop_at = None
        self.events = []             # (simulated time of the current run, key)

    # ---- state
    @property
    def t(self) -> float:
        return self.pair.t[-1]

    @property
    def gap(self) -> float:
        return self.pair.gap[-1]

    def key(self):
        return (self.exp, self.eps)

    def row(self):
        return self.rows.get(self.key())

    def finished(self) -> bool:
        return self.t >= CFG["pendulum"]["max_seconds"] - 1e-9

    def status(self) -> str:
        if self.running:
            return "running"
        if self.pair.k == 0:
            return "at the start: press space"
        return "finished" if self.finished() else "paused"

    def live_fit(self):
        """The growth rate so far, before the run has a row in the table."""
        t, g = self.pair.t, self.pair.gap
        if len(t) < 100:
            return None
        import numpy as np
        g = np.asarray(g)
        stop = np.nonzero(g > self.eps / 3)[0]
        n = stop[0] if len(stop) else len(g)
        if n < 100:
            return None
        return float(np.polyfit(np.asarray(t)[:n], np.log(np.maximum(g[:n], 1e-300)), 1)[0])

    # ---- keys
    def _archive(self):
        if self.pair.k > 50:
            self.past.append((self.exp, list(self.pair.t), list(self.pair.gap)))
            del self.past[:-4]

    def _restart(self, exp=None):
        self._archive()
        if exp is not None:
            self.exp = exp
        self.pair.reset(10.0 ** -self.exp)
        self.running = False
        self.stop_at = None

    def _summarize(self):
        r = self.signals.summarize(self.pair.t, self.pair.gap, self.pair.e0, self.eps)
        if r["measured_s"] is not None and r["lam"] is not None:
            self.rows[self.key()] = r
            return r
        return None

    def press(self, ch: str):
        if ch == "space":
            ch = " "
        self.events.append((round(self.t, 2), ch))
        if ch == "q":
            self.quit = True
        elif ch == "c" and self.curves:
            self.page = "pendulum" if self.page == "curves" else "curves"
            self.running = False
        elif ch == " ":
            if self.page != "pendulum":
                self.page = "pendulum"
            elif not self.finished():
                self.running = not self.running
        elif ch == "r":
            self._restart()
        elif ch == "," and self.exp < max(self.exps):
            self._restart(self.exp + 1)
        elif ch == "." and self.exp > min(self.exps):
            self._restart(self.exp - 1)
        elif ch.isdigit() and int(ch) in self.exps:
            self._restart(int(ch))
        elif ch in "[]":
            i = self.tols.index(self.eps) + (1 if ch == "]" else -1)
            if 0 <= i < len(self.tols):
                self.eps = self.tols[i]
                if self.row() is None:
                    self._summarize()
        elif ch == "x":
            self.rows.clear()
            self.past.clear()

    # ---- time
    def step(self):
        """One screen update. Returns True if the pendulums moved."""
        if not self.running or self.page != "pendulum":
            return False
        for _ in range(self.per_frame):
            self.pair.step()
        if self.row() is None and self.gap > self.eps:
            if self._summarize():
                self.stop_at = self.t + CFG["pendulum"]["stop_after_s"]
        if self.stop_at is not None and self.t >= self.stop_at - 1e-9:
            self.running, self.stop_at = False, None
        if self.finished():
            self.running = False
        return True

    def run_until_pause(self):
        """For scripts and the rehearsal: step until the run pauses by itself."""
        self.running = True
        while self.running:
            self.step()

    # ---- what the terminal shows
    def table_lines(self, color=True):
        B, D, R = (BOLD, DIM, RESET) if color else ("", "", "")
        out = [B + "  %-14s%-12s%-16s%-22s%-24s" % ("starting gap", "tolerance", "growth rate", "gap doubles every",
                                                  "gap passed the tolerance") + R]
        for (exp, eps), r in sorted(self.rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            out.append("  %-14s%-12s%-16s%-22s%-24s%s" % (
                fmt_gap(r["e0"]), "%.1f rad" % eps, "%.2f per s" % r["lam"], "%.2f s" % r["doubling_s"],
                "at %.2f s" % r["measured_s"], D + "formula %.2f s" % r["formula_s"] + R))
        if len(out) == 1:
            out.append(D + "  (a row appears when the gap passes the tolerance)" + R)
        return out

    def gain_line(self):
        rows = sorted((k[0], r) for k, r in self.rows.items() if k[1] == self.eps)
        if len(rows) < 2:
            return None
        (n0, a), (n1, b) = rows[-2], rows[-1]
        lam = 0.5 * (a["lam"] + b["lam"])
        return "a starting gap %s smaller bought %.2f s   (ln %d / growth rate = %.2f s)" % (
            "ten times" if n1 - n0 == 1 else "10^%d times" % (n1 - n0), b["measured_s"] - a["measured_s"],
            10 ** (n1 - n0), (n1 - n0) * math.log(10) / lam)

    def curve_lines(self, color=True):
        B, D, R = (BOLD, DIM, RESET) if color else ("", "", "")
        if not self.curves:
            return [D + "No curves: run `./present.sh rehearse` first." + R]
        s = curves_summary(self.curves)
        j, m = s["joint"], s["motor"]
        out = [B + "Computed before class — a joint repeating a task (simulated arm): error in rad" + R,
               "  %-22s%s" % ("lead", "".join("%10s" % ("%g s" % x) for x in j["lead_s"])),
               "  %-22s%s" % ("seasonal naive", "".join("%10.4f" % x for x in j["seasonal"])),
               D + "  %-22s%s" % ("persistence", "".join("%10.4f" % x for x in j["persistence"])) + R, "",
               B + "Computed before class — a motor warming up (SIMULATED, invented parameters): error in deg C" + R,
               "  %-22s%s" % ("lead", "".join("%10s" % ("%g s" % x) for x in m["lead_s"])),
               "  %-22s%s" % ("straight line", "".join("%10.2f" % x for x in m["line"])),
               D + "  %-22s%s" % ("persistence", "".join("%10.2f" % x for x in m["persistence"])) + R]
        return out

    def lines(self, color=True):
        B, D, R, G = (BOLD, DIM, RESET, GREEN) if color else ("", "", "", "")
        out = [B + "Demo 2 · three signals, three shapes" + R + D
               + "  ·  the pendulum is computed live; the two curves were computed before class" + R, ""]
        if self.page == "curves":
            out += self.curve_lines(color)
            out += ["", D + "press c or space for the pendulum" + R]
        else:
            out.append(B + "Two runs of the same double pendulum. Run B starts %s further along the first joint."
                       % fmt_gap(self.pair.e0) + R)
            out.append(D + "  no noise, no input, the same equations and the same time step for both" + R)
            out.append("  time %s%5.2f s%s    gap now %s%-12s%s tolerance %.1f rad    [%s]" % (
                B, self.t, R, B + G, "%.3g rad" % self.gap, R, self.eps, self.status()))
            r, lam = self.row(), self.live_fit()
            if r:
                out.append("  growth rate %.2f per s: the gap doubles every %.2f s; it passed %.1f rad at %s%.2f s%s" % (
                    r["lam"], r["doubling_s"], self.eps, B, r["measured_s"], R))
            elif lam:
                out.append("  growth rate so far %.2f per s: the gap doubles every %.2f s" % (lam, math.log(2) / lam))
            else:
                out.append(D + "  growth rate …" + R)
            out.append("")
            out += self.table_lines(color)
            g = self.gain_line()
            out.append(("  " + g) if g else "")
        out += ["", D + KEYS_HELP + R]
        return out


class Terminal:
    def __init__(self, script=None):
        self.script = list(script or [])          # [(wall-clock seconds since the start, key)], instead of the keyboard
        self.tty = sys.stdin.isatty() and not self.script
        self.old = None
        self.fd = None
        if self.tty:
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        sys.stdout.write("\033[?25l\033[2J")

    def keys(self, clock: float):
        out = []
        while self.script and self.script[0][0] <= clock:
            out.append(self.script.pop(0)[1])
        if self.tty:
            while select.select([self.fd], [], [], 0)[0]:
                b = os.read(self.fd, 1)
                if not b:
                    break
                out.append(b.decode("utf-8", "ignore"))
        return out

    def draw(self, lines):
        sys.stdout.write("\033[H" + "".join(ln + "\033[K\n" for ln in lines) + "\033[J")
        sys.stdout.flush()

    def close(self):
        if self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        sys.stdout.write("\033[?25h\n")
        sys.stdout.flush()


# ------------------------------------------------------------------ what is drawn (window and snapshot share this)
RGB_A = (0.25, 0.52, 0.96)
RGB_B = (0.98, 0.58, 0.15)
RGB_OK = (0.3, 0.85, 0.45)
RGB_GREY = (0.6, 0.6, 0.6)
RGB_RED = (0.95, 0.3, 0.3)
LN10 = math.log(10)


def camera_forward():
    az, el = math.radians(CFG["view"]["azimuth"]), math.radians(CFG["view"]["elevation"])
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def draw_run_b(scn, session, start=0):
    """Run B as two rods and two bobs, a little behind run A: while the two agree you see one pendulum."""
    import mujoco
    import numpy as np
    m, b = session.model, session.pair.b
    back = 0.05 * np.array(camera_forward())
    p0 = b.xanchor[0] + back
    p1 = b.xanchor[1] + back
    p2 = b.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "bob2")] + back
    rgba = np.array(RGB_B + (1.0,), dtype=np.float32)
    eye = np.eye(3).flatten()
    i = start
    for a, c in ((p0, p1), (p1, p2)):
        mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, rgba)
        mujoco.mjv_connector(scn.geoms[i], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.01, a, c)
        mujoco.mjv_initGeom(scn.geoms[i + 1], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.03, 0, 0]), c, eye, rgba)
        i += 2
    return i


class Screen:
    """The plots and the text laid over the scene. Knows nothing about windows."""

    def __init__(self, session):
        import mujoco
        self.mujoco = mujoco
        self.s = session
        self.figs = {}

    def _fig(self, name, title, xlabel, legend=True):
        mujoco = self.mujoco
        f = self.figs.get(name)
        if f is None:
            f = mujoco.MjvFigure()
            mujoco.mjv_defaultFigure(f)
            f.flg_ticklabel[:] = (1, 1)
            f.flg_extend = 0
            f.linewidth = 2.5
            f.gridsize[:] = (6, 6)
            f.figurergba[:] = (0.08, 0.09, 0.11, 0.92)
            f.legendrgba[:] = (0.08, 0.09, 0.11, 0.6)
            self.figs[name] = f
        f.title, f.xlabel = title, xlabel
        f.flg_legend = 1 if legend else 0
        f.figurergba[3] = 1.0 if self.s.page == "curves" else 0.92   # the curves page hides the pendulum behind it
        self._n = 0
        self._f = f
        return f

    def _line(self, name, rgb, xs, ys):
        f, i = self._f, self._n
        n = len(xs)
        step = max(1, -(-n // 1000))                                # at most 1000 points a line
        xs, ys = xs[::step], ys[::step]
        f.linename[i] = name
        f.linergb[i, :] = rgb
        f.linepnt[i] = len(xs)
        for j, (x, y) in enumerate(zip(xs, ys)):
            f.linedata[i, 2 * j], f.linedata[i, 2 * j + 1] = x, y
        self._n += 1

    def _done(self, xr, yr):
        f = self._f
        for j in range(self._n, 100):
            f.linepnt[j] = 0
            f.linename[j] = ""
        f.range[0][:] = xr
        f.range[1][:] = yr

    # ---- the pendulum page
    def pendulum_figs(self):
        s, v = self.s, CFG["view"]
        t, g = s.pair.t, s.pair.gap
        x_max = max([8.0, math.ceil(s.t + 1.0)] + [math.ceil(p[1][-1]) for p in s.past])
        lo, hi = v["log_floor"], v["log_top"]
        log = lambda arr: [max(lo, math.log10(max(x, 1e-300))) for x in arr]
        # the gap, as a power of ten
        f1 = self._fig("gap", "gap between the two runs (rad), as a power of ten", "seconds")
        f1.yformat = "%.0f"
        self._line("tolerance %.1f rad" % s.eps, RGB_RED, [0.0, x_max], [math.log10(s.eps)] * 2)
        for exp, pt, pg in s.past:
            self._line("", RGB_GREY, pt, log(pg))
        self._line("start %s" % fmt_gap(s.pair.e0).replace(" rad", ""), RGB_B, t, log(g))
        r = s.row()
        if r:
            t1 = r["measured_s"]
            self._line("fit: %.2f per s" % r["lam"], RGB_OK, [0.0, t1],
                       [(r["log_g0"]) / LN10, (r["log_g0"] + r["lam"] * t1) / LN10])
        f1.gridsize[:] = (int(x_max) + 1 if x_max <= 14 else 8, int(round(hi - lo)) + 1)
        self._done((0.0, x_max), (lo + 0.01, hi - 0.01))            # not exactly ten decades: MuJoCo would round that to -10..10
        # the lower link of both runs
        f2 = self._fig("angle", "angle of the lower link, both runs (rad)", "seconds")
        qa = [q[1] for q in s.pair.qa]
        qb = [q[1] for q in s.pair.qb]
        self._line("run A", RGB_A, t, qa)
        self._line("run B", RGB_B, t, qb)
        ys = qa + qb
        pad = 0.1 * (max(ys) - min(ys)) + 0.2
        f2.gridsize[:] = (int(x_max) + 1 if x_max <= 14 else 8, 5)
        self._done((0.0, x_max), (min(ys) - pad, max(ys) + pad))
        return [("top", f2), ("bottom", f1)]

    def pendulum_texts(self):
        mujoco, s = self.mujoco, self.s
        r, lam = s.row(), s.live_fit()
        big = ("time\ngap now", "%.2f s\n%.3g rad" % (s.t, s.gap))
        left = ["blue, orange", "noise", "tolerance", ""]
        right = ["run A, run B (starts %s further)" % fmt_gap(s.pair.e0), "none: same equations, same time step",
                 "%.1f rad" % s.eps, ""]
        if r:
            left += ["growth rate", "gap doubles every", "gap passed tolerance"]
            right += ["%.2f per s" % r["lam"], "%.2f s" % r["doubling_s"], "at %.2f s" % r["measured_s"]]
        elif lam:
            left += ["growth rate so far", "gap doubles every", ""]
            right += ["%.2f per s" % lam, "%.2f s" % (math.log(2) / lam), ""]
        for (exp, eps), row in sorted(s.rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if (exp, eps) != s.key():
                left.append("earlier: start %s" % fmt_gap(row["e0"]))
                right.append("passed %.1f rad at %.2f s" % (eps, row["measured_s"]))
        g = s.gain_line()
        if g:
            left.append("")
            right.append(g.split("   ")[0])
        left.append("[%s]" % s.status())
        right.append("")
        return [(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, big[0], big[1]),
                (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "\n".join(left), "\n".join(right))]

    # ---- the curves page
    def curves_figs(self):
        cv = self.s.curves
        j, m = cv["joint"], cv["motor"]
        f1 = self._fig("joint_e", "a joint repeating a task (simulated arm): error (rad) against lead", "lead (seconds)")
        f1.xformat, f1.yformat = "%.1f", "%.1f"
        f1.gridsize[:] = (5, 7)
        self._line("seasonal naive", RGB_OK, j["lead_s"], j["seasonal"])
        self._line("persistence", RGB_GREY, j["lead_s"], j["persistence"])
        self._done((0.0, j["lead_s"][-1]), (-0.1, 0.5))
        f2 = self._fig("motor_e", "a motor warming up (SIMULATED): error (deg C) against lead", "lead (seconds)")
        f2.yformat = "%.0f"
        f2.gridsize[:] = (5, 6)
        self._line("straight line fitted to the warm-up", RGB_B, m["lead_s"], m["line"])
        self._line("persistence", RGB_GREY, m["lead_s"], m["persistence"])
        self._done((0.0, m["lead_s"][-1]), (-10.0, 40.0))
        f3 = self._fig("joint_y", "what the joint does: %s, one episode (rad)" % j["trace_joint"], "seconds", legend=False)
        f3.yformat = "%.2f"
        f3.gridsize[:] = (7, 7)
        ts = [k * j["trace_dt"] for k in range(len(j["trace"]))]
        self._line("", RGB_A, ts, j["trace"])
        self._done((0.0, round(ts[-1] + j["trace_dt"], 6)), (-0.45, 0.45))
        f4 = self._fig("motor_y", "what the motor does (SIMULATED, invented parameters): temperature (deg C)", "seconds")
        f4.yformat = "%.0f"
        f4.gridsize[:] = (6, 5)
        n, ex = m["n_seen"], m["example"]
        self._line("true temperature", RGB_A, m["t"], m["truth"])
        self._line("readings seen", (0.9, 0.9, 0.9), m["t"][:n], ex["readings"])
        self._line("straight line", RGB_B, [0.0, m["t"][-1]], [ex["intercept"], ex["intercept"] + ex["slope"] * m["t"][-1]])
        self._done((0.0, m["t"][-1]), (20.0, 100.0))
        return [("tl", f1), ("tr", f2), ("bl", f3), ("br", f4)]

    def curves_texts(self):
        mujoco = self.mujoco
        return [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "computed before class; nothing on this page is live", "")]

    # ---- layout
    def layout(self, left, bottom, width, height):
        """[(x, y, w, h, figure)] in pixels, and the texts, for the current page."""
        if self.s.page == "curves":
            figs, texts = self.curves_figs(), self.curves_texts()
            w, h, pad = width // 2, (height - 30) // 2, 30
            where = dict(tl=(left, bottom + pad + h), tr=(left + w, bottom + pad + h), bl=(left, bottom + pad),
                         br=(left + w, bottom + pad))
            return [(where[k][0], where[k][1], w, h, f) for k, f in figs], texts
        figs, texts = self.pendulum_figs(), self.pendulum_texts()
        w = int(CFG["view"]["figure_share"] * width)
        h_top = int(0.38 * height)
        x0 = left + width - w
        where = dict(top=(x0, bottom + height - h_top, w, h_top), bottom=(x0, bottom, w, height - h_top))
        return [where[k] + (f,) for k, f in figs], texts

    def lookat(self, width, height):
        """Shift the view so that the pendulum sits in the part of the window the plots leave free."""
        v = CFG["view"]
        extent_h = 2 * v["distance"] * math.tan(math.radians(self.s.model.vis.global_.fovy) / 2)   # metres, top to bottom
        extent_w = extent_h * width / max(1, height)
        fx, fy, _ = camera_forward()
        right = (fy, -fx, 0.0)                                                  # forward x up
        shift = 0.5 * v["figure_share"] * extent_w
        return [v["lookat"][0] + shift * right[0], v["lookat"][1] + shift * right[1], v["lookat"][2]]


class Window:
    """The passive MuJoCo viewer with run B, the plots and the numbers drawn on top."""

    def __init__(self, session):
        import mujoco
        import mujoco.viewer
        self.mujoco = mujoco
        self.s = session
        self.screen = Screen(session)
        self.v = mujoco.viewer.launch_passive(session.model, session.pair.a, show_left_ui=False, show_right_ui=False)
        vw = CFG["view"]
        with self.v.lock():
            self.v.cam.azimuth, self.v.cam.elevation = vw["azimuth"], vw["elevation"]
            self.v.cam.distance = vw["distance"]
            self.v.cam.lookat[:] = vw["lookat"]
            if hasattr(self.v.cam, "orthographic"):
                self.v.cam.orthographic = 1
        self.n = 0

    def running(self) -> bool:
        return self.v.is_running()

    def update(self):
        mujoco = self.mujoco
        self.n += 1
        vp = self.v.viewport
        with self.v.lock():
            scn = self.v.user_scn
            scn.ngeom = draw_run_b(scn, self.s) if self.s.page == "pendulum" else 0
            if vp is not None and vp.width > 0 and self.n % 25 == 1:
                self.v.cam.lookat[:] = self.screen.lookat(vp.width, vp.height)
        if self.n % 3 == 1 and vp is not None and vp.width > 0:
            figs, texts = self.screen.layout(vp.left, vp.bottom, vp.width, vp.height)
            self.v.set_figures([(mujoco.MjrRect(int(x), int(y), int(w), int(h)), f) for x, y, w, h, f in figs])
            self.v.set_texts(texts)
        self.v.sync()

    def close(self):
        try:
            self.v.close()
            time.sleep(0.5)                                         # let the window's own thread finish
        except Exception:
            pass


# ------------------------------------------------------------------ commands
def parse_script(text: str):
    """"space@2 ,@12 space@14 q@25": press the space bar 2 s after the start, and so on (wall-clock seconds)."""
    out = []
    for tok in text.split():
        key, _, at = tok.rpartition("@")
        out.append((float(at), " " if key == "space" else key))
    return sorted(out)


def cmd_show(args):
    curves = load_curves()
    session = Session(curves)
    script = parse_script(args.script) if args.script else None
    if not script and not sys.stdin.isatty():
        sys.exit("`show` reads keys from the terminal. Run it in a terminal, or pass --script.")
    if curves is None:
        print("No rehearsal on this machine, so there are no curves to show: only the pendulum. "
              "Run `./present.sh rehearse` first.")
        time.sleep(2.0)
    window = None
    if not args.no_viewer:
        try:
            window = Window(session)
        except Exception as err:
            print("The MuJoCo window did not open (%s).\nOn macOS run this through mjpython "
                  "(`./present.sh show` does). Carrying on in the terminal only." % err)
            time.sleep(2.0)
    term = Terminal(script)
    frame = CFG["pendulum"]["frame_s"]
    tick = time.perf_counter()
    clock = 0.0
    n = 0
    try:
        while not session.quit and (window is None or window.running()):
            for ch in term.keys(clock):
                session.press(ch)
            session.step()
            if window is not None:
                window.update()
            if n % 5 == 0:
                term.draw(session.lines())
            n += 1
            clock += frame
            if args.fast:
                continue
            tick += frame
            wait = tick - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.25:                                      # fell behind: do not try to catch up
                tick = time.perf_counter()
    finally:
        term.close()
        if window is not None:
            window.close()
    live = HERE / "runs" / "live"
    live.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rec = dict(env=env_info(), events=session.events, table=[{k: sig(v) for k, v in r.items()} for r in session.rows.values()])
    (live / (stamp + ".json")).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("\n".join(session.table_lines(color=False)))
    print(session.gain_line() or "")
    print("\nsaved runs/live/%s.json" % stamp)


def run_ladder():
    """Every starting gap from the same start, no window: the rows the live table can show."""
    import signals
    pc = CFG["pendulum"]
    model = signals.pendulum_model(pc["timestep"])
    rows, traces = [], {}
    for n in pc["ladder_exponents"]:
        e0 = 10.0 ** -n
        t, g = signals.Pair(model, pc["start"], e0, pc["record_every"]).run(pc["max_seconds"])
        by_tol = {("%g" % eps): signals.summarize(t, g, e0, eps) for eps in pc["tolerances"]}
        rows.append(dict(gap_exponent=n, by_tolerance={k: {a: sig(b) for a, b in r.items()} for k, r in by_tol.items()}))
        traces[str(n)] = dict(t=[round(float(x), 2) for x in t[::2]], gap=[sig(float(x)) for x in g[::2]])
    return rows, traces


def run_walk(curves):
    """The keys of the class, in order. "wait" lets the run go on until it pauses by itself."""
    session = Session(curves, page="pendulum")
    steps = []
    for part in ("keys", "optional"):
        for key in CFG["walk"][part]:
            if key == "wait":
                session.run_until_pause()
                r = session.row()
                steps.append(dict(part=part, starting_gap=session.pair.e0, tolerance=session.eps,
                                  paused_at_s=round(session.t, 2), **{k: sig(v) for k, v in r.items() if k not in ("e0", "eps")}))
            else:
                session.press(key)
    return steps, session


def run_other_starts():
    import numpy as np
    import signals
    sc, pc = CFG["starts"], CFG["pendulum"]
    model = signals.pendulum_model(pc["timestep"])
    ms = signals.many_starts(model, sc["n"], sc["seed"], sc["lo"], sc["hi"], sc["gaps"], pc["tolerance"], sc["seconds"],
                             pc["record_every"])
    out = dict(n=sc["n"], angles_between=[sc["lo"], sc["hi"]], tolerance=pc["tolerance"], growth_rate=sig(ms.lam),
               doubling_s=sig(math.log(2) / ms.lam), seconds_per_tenfold=sig(math.log(10) / ms.lam),
               fitted_between_s=[round(x, 2) for x in ms.fitted_between], passed_tolerance_s={})
    for e0, h in ms.h.items():
        fin = h[np.isfinite(h)]
        out["passed_tolerance_s"]["%g" % e0] = dict(median=sig(float(np.median(h))), p10=sig(float(np.percentile(h, 10))),
                                                   p90=sig(float(np.percentile(h, 90))), never=int(len(h) - len(fin)))
    med = [out["passed_tolerance_s"]["%g" % e]["median"] for e in sc["gaps"]]
    exps = [-math.log10(e) for e in sc["gaps"]]
    out["median_gain_per_tenfold_s"] = sig((med[-1] - med[0]) / (exps[-1] - exps[0]))
    # a start that barely swings
    t, g = signals.Pair(model, sc["low_energy"], 10.0 ** -pc["start_gap_exponent"], pc["record_every"]).run(sc["seconds"])
    out["low_energy_start"] = dict(angles=sc["low_energy"], starting_gap=10.0 ** -pc["start_gap_exponent"],
                                   largest_gap_in_run=sig(float(np.max(g))), seconds=sc["seconds"])
    return out


# ---- the three panels as a plain SVG (the fallback picture; no plotting library)
def three_svg(curves, traces, ladder, path):
    W, H = 1290, 470
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="system-ui, sans-serif" font-size="15">' % (W, H),
           '<rect width="%d" height="%d" fill="#fff"/>' % (W, H)]

    def panel(x0, title, sub, xmax, ymin, ymax, xlabel, yticks, xticks, yfmt="%g"):
        L, R, T, B = x0 + 62, x0 + 410, 74, H - 62
        X = lambda x: L + (R - L) * x / xmax
        Y = lambda y: B - (B - T) * (y - ymin) / (ymax - ymin)
        out.append('<text x="%d" y="28" font-size="18" font-weight="600">%s</text>' % (x0 + 12, title))
        out.append('<text x="%d" y="50" fill="#555">%s</text>' % (x0 + 12, sub))
        out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#999"/>' % (L, T, R - L, B - T))
        for v in yticks:
            out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e5e5"/>' % (L, Y(v), R, Y(v)))
            out.append('<text x="%d" y="%.1f" text-anchor="end" fill="#555">%s</text>' % (L - 6, Y(v) + 5, yfmt % v))
        for v in xticks:
            out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#555">%g</text>' % (X(v), B + 20, v))
        out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#333">%s</text>' % ((L + R) / 2, B + 44, xlabel))

        def curve(xs, ys, color, width=2.2, dash=""):
            pts = " ".join("%.1f,%.1f" % (X(x), Y(min(max(y, ymin), ymax))) for x, y in zip(xs, ys))
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="%s"%s/>' % (
                pts, color, width, ' stroke-dasharray="%s"' % dash if dash else ""))

        def label(x, y, text, color, anchor="start"):
            out.append('<text x="%.1f" y="%.1f" fill="%s" text-anchor="%s" font-weight="600">%s</text>' % (X(x), Y(y), color, anchor, text))
        return curve, label

    j, m = curves["joint"], curves["motor"]
    top = 0.45
    curve, label = panel(0, "A joint repeating a task", "simulated arm · error (rad) against lead", 2.0, 0.0, top,
                         "lead (s)", [0, 0.1, 0.2, 0.3, 0.4], [0, 0.5, 1, 1.5, 2])
    curve(j["lead_s"], j["persistence"], "#9ca3af")
    curve(j["lead_s"], j["seasonal"], "#15803d", 2.8)
    label(0.62, 0.36, "persistence", "#6b7280")
    label(0.5, 0.02, "seasonal naive: at most %.4f rad" % max(j["seasonal"]), "#15803d")
    top = 40.0
    curve, label = panel(430, "A motor warming up — simulated", "invented parameters · error (°C) against lead", 480.0, 0.0, top,
                         "lead (s)", [0, 10, 20, 30, 40], [0, 120, 240, 360, 480])
    curve(m["lead_s"], m["persistence"], "#9ca3af")
    curve(m["lead_s"], m["line"], "#c2410c", 2.8)
    label(300, 22.5, "a straight line fitted", "#c2410c", "end")
    label(300, 19.8, "to the first two minutes", "#c2410c", "end")
    label(470, 14.5, "persistence", "#6b7280", "end")
    lo, hi = -8.0, 1.0
    curve, label = panel(860, "A double pendulum, started twice", "gap between the two runs (rad) against time", 10.0, lo, hi,
                         "seconds since the release", [-8, -6, -4, -2, 0], [0, 2, 4, 6, 8, 10], yfmt="1e%d")
    eps = CFG["pendulum"]["tolerance"]
    curve([0, 10], [math.log10(eps)] * 2, "#dc2626", 1.4, "6 4")
    label(9.8, math.log10(eps) - 0.75, "tolerance %.1f rad" % eps, "#dc2626", "end")
    for n in sorted(traces, key=int):
        if int(n) > 8:
            continue
        tr = traces[n]
        curve(tr["t"], [math.log10(max(g, 1e-300)) for g in tr["gap"]], "#1d4ed8" if int(n) % 2 == 0 else "#60a5fa", 1.8)
    out.append("</svg>")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def cmd_rehearse(args):
    scene = find_scene(args.mjcf)
    t0 = time.perf_counter()
    curves = compute_curves(scene)
    ladder, traces = run_ladder()
    steps, _ = run_walk(curves)
    print(DIM + "the same experiment from %d other starts (about a minute) …" % CFG["starts"]["n"] + RESET, flush=True)
    others = run_other_starts()
    out = Path(args.out) if args.out else REHEARSAL
    out.mkdir(parents=True, exist_ok=True)
    pc = CFG["pendulum"]
    rec = dict(env=env_info(scene),
               setup=dict(pendulum="two 0.5 m links, no damping, RK4, physics step %g ms, gap recorded every %g ms" % (
                              1000 * pc["timestep"], 1000 * pc["record_every"]),
                          start_rad=pc["start"], perturbation="run B starts 10^-n rad further along the first joint",
                          gap="root of the summed squared differences of the two joint angles (wrapped)",
                          fit="log(gap) against time, up to the moment the gap first passes one third of the tolerance",
                          tolerance_rad=pc["tolerance"], motor=CFG["motor"],
                          joint={k: v for k, v in CFG["joint"].items() if k not in ("repo", "search")}),
               curves=curves_summary(curves), ladder=ladder, walk=steps, other_starts=others,
               seconds=round(time.perf_counter() - t0, 1))
    (out / "table.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    (out / "curves.json").write_text(json.dumps(curves) + "\n", encoding="utf-8")
    (out / "gap.json").write_text(json.dumps(traces) + "\n", encoding="utf-8")
    three_svg(curves, traces, ladder, out / "three_signals.svg")
    print_tables(rec)
    print("\nwrote %s/table.json, curves.json, gap.json, three_signals.svg  (%.1f s)" % (out, rec["seconds"]))


def print_tables(rec):
    c = rec["curves"]
    j, m = c["joint"], c["motor"]
    print(BOLD + "\nA joint repeating a task (simulated arm) — error in rad" + RESET)
    print("  %-22s%s" % ("lead", "".join("%10s" % ("%g s" % x) for x in j["lead_s"])))
    print("  %-22s%s" % ("seasonal naive", "".join("%10.4f" % x for x in j["seasonal"])))
    print(DIM + "  %-22s%s" % ("persistence", "".join("%10.4f" % x for x in j["persistence"])) + RESET)
    print(DIM + "  largest over all leads: seasonal naive %.4f, persistence %.4f; the signal itself varies by %.2f (SD)" % (
        j["seasonal_max"], j["persistence_max"], j["sd_of_series"]) + RESET)
    print(BOLD + "\nA motor warming up (SIMULATED, invented parameters) — error in deg C" + RESET)
    print("  %-22s%s" % ("lead", "".join("%10s" % ("%g s" % x) for x in m["lead_s"])))
    print("  %-22s%s" % ("straight line", "".join("%10.2f" % x for x in m["line"])))
    print(DIM + "  %-22s%s" % ("persistence", "".join("%10.2f" % x for x in m["persistence"])) + RESET)
    print(DIM + "  slope of the fitted line %.3f deg C/s; the true slope where the fit ends %.3f, and falling. "
          "The line is worse than persistence from %s s on." % (m["fitted_slope"], m["true_slope_at_end_of_fit"],
                                                               m["line_worse_than_persistence_from_s"]) + RESET)
    tol = "%g" % rec["setup"]["tolerance_rad"]
    print(BOLD + "\nThe double pendulum from the start used in class — tolerance %s rad" % tol + RESET)
    print("  %-14s%-16s%-20s%-22s%s" % ("starting gap", "growth rate", "gap doubles every", "passed the tolerance", "formula"))
    prev = None
    for row in rec["ladder"]:
        r = row["by_tolerance"][tol]
        gain = "" if prev is None or r["measured_s"] is None else "   (+%.2f s)" % (r["measured_s"] - prev)
        print("  %-14s%-16s%-20s%-22s%s" % (fmt_gap(r["e0"]), "%.2f per s" % r["lam"], "%.2f s" % r["doubling_s"],
                                           "at %.2f s%s" % (r["measured_s"], gain), "%.2f s" % r["formula_s"]))
        prev = r["measured_s"]
    o = rec["other_starts"]
    print(BOLD + "\nThe same from %d other starts" % o["n"] + RESET)
    print("  growth rate %.2f per s (fitted to the mean of log gap): doubles every %.2f s, ten times smaller buys %.2f s" % (
        o["growth_rate"], o["doubling_s"], o["seconds_per_tenfold"]))
    for e0, h in o["passed_tolerance_s"].items():
        print("  starting gap %-8s passed %s rad at  median %.2f s   (10%% to 90%% of starts: %.2f to %.2f s)" % (
            e0, tol, h["median"], h["p10"], h["p90"]))
    print("  median gain per tenfold: %.2f s" % o["median_gain_per_tenfold_s"])
    le = o["low_energy_start"]
    print(DIM + "  a start that barely swings %s: the gap never exceeds %.2g rad in %g s (it started at %g)" % (
        le["angles"], le["largest_gap_in_run"], le["seconds"], le["starting_gap"]) + RESET)
    print(BOLD + "\nThe walk-through (what the live table will say)" + RESET)
    for st in rec["walk"]:
        print("  %-9s start %-9s growth rate %.2f per s   doubles every %.2f s   passed %.1f rad at %.2f s   formula %.2f s" % (
            st["part"], fmt_gap(st["starting_gap"]), st["lam"], st["doubling_s"], st["tolerance"], st["measured_s"], st["formula_s"]))


def load_rehearsal():
    p = REHEARSAL / "table.json"
    if not p.is_file():
        sys.exit("No rehearsal yet: run `./present.sh rehearse` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_replay(args):
    rec = load_rehearsal()
    print(DIM + "Replay of the rehearsal of %s (%s, mujoco %s). Nothing is computed now." % (
        rec["env"]["date"], rec["env"]["platform"], rec["env"]["mujoco"]) + RESET)

    def wait():
        if not args.all:
            try:
                input()
            except EOFError:
                pass

    wait()
    c = rec["curves"]
    print(BOLD + "A joint repeating a task: seasonal naive is never off by more than %.4f rad; persistence by up to %.2f."
          % (c["joint"]["seasonal_max"], c["joint"]["persistence_max"]) + RESET)
    wait()
    print(BOLD + "A motor warming up (simulated): a straight line is off by %.1f deg C after 1 minute, %.1f after 4, %.1f after 8."
          % (c["motor"]["line"][2], c["motor"]["line"][4], c["motor"]["line"][5]) + RESET)
    for st in rec["walk"]:
        wait()
        print("  two pendulums, %s apart at the start: the gap doubles every %s%.2f s%s and passes %.1f rad at %s%.2f s%s" % (
            fmt_gap(st["starting_gap"]), BOLD, st["doubling_s"], RESET, st["tolerance"], BOLD + GREEN, st["measured_s"], RESET))
    wait()
    print_tables(rec)
    print("\npicture: open runs/rehearsal/three_signals.svg")


def slide_numbers(rec) -> dict:
    """The numbers of the rehearsal that the slides quote, rounded the way the slides show them."""
    w = rec["walk"]
    a, b = w[0], w[1]
    c = rec["curves"]
    return dict(
        growth_rate_per_s=round(a["lam"], 2), doubling_s=round(a["doubling_s"], 2),
        starting_gap=a["starting_gap"], tolerance_rad=a["tolerance"], passed_tolerance_s=round(a["measured_s"], 2),
        starting_gap_10x_smaller=b["starting_gap"], passed_tolerance_10x_smaller_s=round(b["measured_s"], 2),
        bought_s=round(b["measured_s"] - a["measured_s"], 2),
        ln10_over_growth_rate_s=round(math.log(10) / a["lam"], 2),
        joint_seasonal_max_rad=round(c["joint"]["seasonal_max"], 4), joint_persistence_max_rad=round(c["joint"]["persistence_max"], 2),
        motor_line_error_at_60_240_480_s=[round(x, 1) for x in (c["motor"]["line"][2], c["motor"]["line"][4], c["motor"]["line"][5])],
        other_starts_growth_rate_per_s=round(rec["other_starts"]["growth_rate"], 2),
        other_starts_median_gain_per_tenfold_s=round(rec["other_starts"]["median_gain_per_tenfold_s"], 2))


def cmd_check(args):
    """The rehearsal against slide_numbers.json: the numbers that were copied onto the slides by hand."""
    rec = load_rehearsal()
    now = slide_numbers(rec)
    if args.write:
        SLIDE_NUMBERS.write_text(json.dumps(dict(source="runs/rehearsal/table.json of %s (%s)" % (
            rec["env"]["date"], rec["env"]["platform"]), numbers=now), indent=1) + "\n", encoding="utf-8")
        print("wrote %s" % SLIDE_NUMBERS.name)
        return
    if not SLIDE_NUMBERS.is_file():
        sys.exit("No slide_numbers.json yet: the slides have not been filled in from a rehearsal.")
    ref = json.loads(SLIDE_NUMBERS.read_text(encoding="utf-8"))
    bad = 0
    for k, v in ref["numbers"].items():
        ok = now.get(k) == v
        bad += not ok
        if not ok or args.verbose:
            print("%s  %-44s rehearsal %s   slides %s" % (GREEN + "same" + RESET if ok else RED + "DIFF" + RESET, k, now.get(k), v))
    print("%d numbers compared with slide_numbers.json (%s): %s" % (
        len(ref["numbers"]), ref["source"], GREEN + "all agree" + RESET if bad == 0 else RED + "%d differ" % bad + RESET))
    print(DIM + "Nothing here is random, so the numbers should agree to the digits shown on any machine with the same "
          "mujoco. If they do not, say so before class: the slides quote them." + RESET)
    sys.exit(1 if bad else 0)


def cmd_inspect(args):
    import mujoco
    import numpy as np
    import signals
    env = env_info()
    pc = CFG["pendulum"]
    print("python %s   mujoco %s   numpy %s   %s" % (env["python"], env["mujoco"], env["numpy"], env["platform"]))
    m = signals.pendulum_model(pc["timestep"])
    print("pendulum  2 hinge joints, links 0.5 m, total mass %.2f kg, no damping, %s, physics step %g ms" % (
        float(np.sum(m.body_mass)), "RK4" if m.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4 else "not RK4",
        1000 * m.opt.timestep))
    print("          start %s rad from hanging, at rest; run B starts %s further along the first joint; tolerance %.1f rad" % (
        pc["start"], fmt_gap(10.0 ** -pc["start_gap_exponent"]), pc["tolerance"]))
    pair = signals.Pair(m, pc["start"], 10.0 ** -pc["start_gap_exponent"], pc["record_every"])
    t0 = time.perf_counter()
    pair.run(5.0)
    el = time.perf_counter() - t0
    print("speed     5 s of both runs in %.2f s: %.0f× real time" % (el, 5.0 / el))
    scene = find_scene(args.mjcf, must=False)
    if scene is None:
        print("arm model not found (only `rehearse` needs it: run `./present.sh fetch`)")
    else:
        pinned = CFG["joint"]["commit"]
        commit = model_commit(scene)
        print("arm model %s\n          commit %s %s" % (scene, commit, "(the pinned one)" if commit == pinned else "(pinned: %s)" % pinned[:12]))
    p = REHEARSAL / "table.json"
    if p.is_file():
        rec = json.loads(p.read_text(encoding="utf-8"))
        print("rehearsal %s on %s, mujoco %s: `show` will display its two curves" % (
            rec["env"]["date"], rec["env"]["platform"], rec["env"]["mujoco"]))
    else:
        print("rehearsal none yet: `show` would have no curves. Run `./present.sh rehearse`.")
    try:
        import mujoco.viewer as mv
        under = isinstance(getattr(mv, "_MJPYTHON", None), getattr(mv, "_MjPythonBase", ()))
    except Exception:
        under = False
    print("window    %s" % ("running under mjpython" if under else
                            "not under mjpython%s" % (" — on macOS the live window needs it" if sys.platform == "darwin" else "")))


def cmd_fetch(args):
    m = CFG["joint"]
    for root in m["search"]:
        root = Path(root).expanduser()
        root = root if root.is_absolute() else HERE / root
        if (root / m["scene"]).is_file():
            print("already here: %s (commit %s)" % (root, model_commit(root / m["scene"])[:12]))
            return
    root = Path(m["search"][0]).expanduser()
    root = root if root.is_absolute() else HERE / root
    root.parent.mkdir(parents=True, exist_ok=True)
    folder = m["scene"].split("/")[0]
    run = lambda *a, **k: subprocess.run(a, check=True, **k)
    run("git", "clone", "-q", "--filter=blob:none", "--sparse", m["repo"], str(root))
    run("git", "-C", str(root), "sparse-checkout", "set", folder)
    run("git", "-C", str(root), "checkout", "-q", m["commit"])
    print("fetched %s at %s" % (root, m["commit"][:12]))


def cmd_test(args):
    """Checks that need no screen. Each prints one line."""
    import mujoco
    import numpy as np
    import signals
    pc, sc = CFG["pendulum"], CFG["starts"]
    m = signals.pendulum_model(pc["timestep"])
    eps = pc["tolerance"]
    ok_all = True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        print("%s  %s  %s" % (GREEN + "ok  " + RESET if ok else RED + "FAIL" + RESET, name, DIM + detail + RESET))

    t, g = signals.Pair(m, pc["start"], 0.0, pc["record_every"]).run(8.0)
    report("(1) the same start twice gives the same run: nothing here is random", float(np.max(g)) == 0.0,
           "largest gap in 8 s: %g rad" % float(np.max(g)))
    m2 = signals.pendulum_model(pc["timestep"])
    m2.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    d = mujoco.MjData(m2)
    d.qpos[:] = pc["start"]
    mujoco.mj_forward(m2, d)
    e_start = float(d.energy[0] + d.energy[1])
    for _ in range(int(round(10.0 / pc["timestep"]))):
        mujoco.mj_step(m2, d)
    drift = abs(float(d.energy[0] + d.energy[1]) - e_start)
    report("(2) the integrator keeps the energy: the gap is not numerical error", drift < 1e-6,
           "energy drift in 10 s: %.1e J" % drift)
    rows = {}
    for n in (4, 5):
        t, g = signals.Pair(m, pc["start"], 10.0 ** -n, pc["record_every"]).run(pc["max_seconds"])
        rows[n] = signals.summarize(t, g, 10.0 ** -n, eps)
    a, b = rows[4], rows[5]
    report("(3) a gap of 1e-4 rad passes the tolerance within seconds", a["measured_s"] is not None and 2.0 < a["measured_s"] < 8.0
           and 1.0 < a["lam"] < 3.0, "at %.2f s; growth rate %.2f per s" % (a["measured_s"], a["lam"]))
    bought, promised = b["measured_s"] - a["measured_s"], math.log(10) / a["lam"]
    report("(4) ten times smaller buys about ln 10 / growth rate, not ten times longer", abs(bought / promised - 1) < 0.35,
           "bought %.2f s; ln 10 / growth rate = %.2f s; ten times longer would be %.1f s" % (bought, promised, 10 * a["measured_s"]))
    t, g = signals.Pair(m, sc["low_energy"], 1e-4, pc["record_every"]).run(10.0)
    report("(5) from a start that barely swings the gap does not grow", float(np.max(g)) < 1e-3,
           "largest gap in 10 s: %.1e rad" % float(np.max(g)))
    th = signals.thermal_errors(CFG["motor"])
    i60, i480 = int(round(60 / CFG["motor"]["dt_s"])) - 1, int(round(480 / CFG["motor"]["dt_s"])) - 1
    report("(6) the motor: the straight line keeps climbing away", th["line"][i480] > 5 * th["line"][i60]
           and th["fitted_slope_mean"] > th["true_slope_at_end_of_fit"],
           "error %.1f deg C at 60 s, %.1f at 480 s; fitted slope %.3f, true slope at the end of the fit %.3f" % (
               th["line"][i60], th["line"][i480], th["fitted_slope_mean"], th["true_slope_at_end_of_fit"]))
    scene = find_scene(args.mjcf, must=False)
    if scene is None:
        print(AMBER + "skip" + RESET + "  (7) the repeating joint  " + DIM + "arm model not found: run `./present.sh fetch`" + RESET)
    else:
        jp = CFG["joint"]
        r = signals.repeating_errors(scene, dict(T_C=jp["T_C"], f0=jp["f0"], seconds=jp["seconds"], episodes=3,
                                                 show_joint=jp["show_joint"],
                                                 skip_after_first_period_s=jp["skip_after_first_period_s"],
                                                 max_lead_s=jp["max_lead_s"]))
        report("(7) the repeating joint: seasonal naive stays near the floor, persistence does not",
               max(r["seasonal"]) < 1e-3 and max(r["persistence"]) > 0.1,
               "largest error over leads up to %g s: seasonal naive %.5f rad, persistence %.3f rad" % (
                   jp["max_lead_s"], max(r["seasonal"]), max(r["persistence"])))
    s = Session(None, page="pendulum")
    s.press("space")
    while s.running:
        s.step()
    r = s.row()
    report("(8) the live loop writes the same row as the direct computation", r is not None and r["measured_s"] == a["measured_s"]
           and abs(r["lam"] - a["lam"]) < 1e-12 and abs(s.t - (a["measured_s"] + pc["stop_after_s"])) < 0.011,
           "passed at %.2f s, paused by itself at %.2f s" % (r["measured_s"], s.t))
    sys.exit(0 if ok_all else 1)


def cmd_snapshot(args):
    """Draw what the window would show, off screen. Keys are pressed in order; "wait" runs to the next pause;
    a number runs that many seconds."""
    import mujoco
    import numpy as np
    from PIL import Image
    session = Session(load_curves())
    for key in (args.keys or "").split():
        if key == "wait":
            session.run_until_pause()
        elif key.replace(".", "", 1).isdigit() and len(key) > 1:
            session.running = True
            until = session.t + float(key)
            while session.running and session.t < until - 1e-9:
                session.step()
            session.running = False
        else:
            session.press(key)
    W, H = args.width, args.height
    m = session.model
    ctx = mujoco.GLContext(W, H)
    ctx.make_current()
    con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
    scn = mujoco.MjvScene(m, maxgeom=200)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    vw = CFG["view"]
    cam.azimuth, cam.elevation, cam.distance = vw["azimuth"], vw["elevation"], vw["distance"]
    screen = Screen(session)
    cam.lookat[:] = screen.lookat(W, H)
    mujoco.mjv_updateScene(m, session.pair.a, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    if session.page == "pendulum":
        scn.ngeom = draw_run_b(scn, session, start=scn.ngeom)
    vp = mujoco.MjrRect(0, 0, W, H)
    mujoco.mjr_render(vp, scn, con)
    figs, texts = screen.layout(0, 0, W, H)
    for x, y, w, h, f in figs:
        mujoco.mjr_figure(mujoco.MjrRect(int(x), int(y), int(w), int(h)), f, con)
    for font, pos, a, b in texts:
        mujoco.mjr_overlay(font, pos, vp, a, b, con)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb, None, vp, con)
    Image.fromarray(np.flipud(rgb)).save(args.out)
    print("wrote %s  (page: %s, t = %.2f s)" % (args.out, session.page, session.t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mjcf", help="path to the arm's scene.xml (otherwise: SO101_SCENE, then demo_config.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    sub.add_parser("fetch")
    sub.add_parser("test")
    p = sub.add_parser("rehearse")
    p.add_argument("--out", help="write here instead of runs/rehearsal")
    p = sub.add_parser("check")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--write", action="store_true", help="write slide_numbers.json from this rehearsal")
    p = sub.add_parser("show")
    p.add_argument("--no-viewer", action="store_true", help="terminal only")
    p.add_argument("--script", help='keys at wall-clock times, e.g. "space@2 ,@12 space@14 q@25"')
    p.add_argument("--fast", action="store_true", help="do not wait for real time (for tests)")
    p = sub.add_parser("replay")
    p.add_argument("--all", action="store_true", help="print everything without waiting for Enter")
    p = sub.add_parser("snapshot")
    p.add_argument("out")
    p.add_argument("--keys", help='e.g. "space wait , space 3.0"')
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--height", type=int, default=1000)
    args = ap.parse_args()
    {"inspect": cmd_inspect, "fetch": cmd_fetch, "test": cmd_test, "rehearse": cmd_rehearse, "check": cmd_check,
     "show": cmd_show, "replay": cmd_replay, "snapshot": cmd_snapshot}[args.cmd](args)


if __name__ == "__main__":
    main()
