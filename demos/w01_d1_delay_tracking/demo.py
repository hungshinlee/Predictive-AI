#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W1 Demo 1: tracking a moving target through a delay (simulated SO-101, base joint only).

    demo.py inspect              versions, which model file, what the loop looks like
    demo.py fetch                get the arm model (MuJoCo Menagerie, pinned commit) if it is not here
    demo.py test                 a few checks that need no screen
    demo.py rehearse             run every setting and the walk-through; write runs/rehearsal/
    demo.py check                compare the rehearsal with the numbers on the slides
    demo.py show                 the live demo: a MuJoCo window, keys typed in this terminal
    demo.py show --no-viewer     the same loop and the same numbers, terminal only
    demo.py replay               step through the rehearsal with Enter (if the live demo fails)
    demo.py record               render two short videos of the walk-through (needs ffmpeg)

On macOS the live window needs `mjpython` (it ships with the mujoco package); `present.sh` picks it.
Everything is computed while you watch: nothing in `show` is replayed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import select
import shutil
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
SLIDE_DATA = HERE / ".." / ".." / "slides" / "assets" / "w01" / "w01-data.json"

KEYS_HELP = ("1-5 delay 0/40/100/200/300 ms   - = delay one period   s speed   n noise   "
             "p prediction   , . extra lead   r clear table   space pause   q quit")


# ------------------------------------------------------------------ the model file
def find_scene(explicit: str | None = None) -> Path:
    cands = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    if os.environ.get("SO101_SCENE"):
        cands.append(Path(os.environ["SO101_SCENE"]).expanduser())
    for root in CFG["model"]["search"]:
        root = Path(root).expanduser()
        if not root.is_absolute():
            root = HERE / root
        cands.append(root / CFG["model"]["scene"])
    for c in cands:
        if c.is_file():
            return c.resolve()
    sys.exit("Cannot find the arm model. Looked in:\n  " + "\n  ".join(str(c) for c in cands)
             + "\nRun `./present.sh fetch`, or set SO101_SCENE to the path of scene.xml.")


def model_commit(scene: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(scene.parent), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def make_tracker(scene: Path):
    import tracking
    arm = tracking.load_arm(scene, CFG["model"]["joint"], CFG["model"]["tip_site"])
    lp = CFG["loop"]
    return tracking.Tracker(arm, T_C=lp["T_C"], amplitude=lp["amplitude"], seed=lp["seed"])


def env_info(scene: Path) -> dict:
    import mujoco
    import numpy as np
    return dict(date=dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), python=sys.version.split()[0],
                platform=platform.platform(), machine=platform.machine(), mujoco=mujoco.__version__,
                numpy=np.__version__, model_commit=model_commit(scene), model_scene=CFG["model"]["scene"])


# ------------------------------------------------------------------ one sitting: knobs, readout, table
class Session:
    """The loop plus what the person at the keyboard can do to it."""

    def __init__(self, tracker):
        import tracking
        self.tr = tracker
        kn = CFG["knobs"]
        self.speeds = dict(kn["speeds"])
        self.presets = [int(round(ms / 1000 / tracker.T_C)) for ms in kn["delays_ms"]]
        self.d_max = int(round(kn["max_delay_ms"] / 1000 / tracker.T_C))
        st = kn["start"]
        self.speed = st["speed"]
        tracker.freq = self.speeds[self.speed]
        tracker.d = int(round(st["delay_ms"] / 1000 / tracker.T_C))
        tracker.noise = kn["noise_rad"] if st["noise"] else 0.0
        tracker.predict = bool(st["predict"])
        tracker.reset()
        ro = CFG["readout"]
        self.readout = tracking.Readout(tracker, ro["settle_s"], ro["min_window_s"])
        self.table = {}              # (speed, predict, noise on, delay in periods, lead) -> (track, command)
        self.paused = False
        self.quit = False
        self.history = []            # (t, tracking error, command error), for the plot
        self.events = []             # (t, key)

    # the current setting, as a table key and as text
    def key(self):
        tr = self.tr
        return (self.speed, tr.predict, tr.noise > 0, tr.d, tr.lead)

    def delay_ms(self) -> int:
        return int(round(1000 * self.tr.d * self.tr.T_C))

    def describe(self) -> str:
        tr = self.tr
        lead = "" if tr.lead == 0 else "  lead %+d" % tr.lead
        return "delay %3d ms   target %s (%.2f rad/s)   reading noise %s   prediction %s%s" % (
            self.delay_ms(), self.speed, tr.v_rms(), ("%.2f rad" % tr.noise) if tr.noise > 0 else "off",
            "constant velocity" if tr.predict else "off", lead)

    def press(self, ch: str):
        tr = self.tr
        changed = True
        if ch in "12345" and int(ch) <= len(self.presets):
            tr.d = self.presets[int(ch) - 1]
        elif ch == "-":
            tr.d = max(0, tr.d - 1)
        elif ch in "=+":
            tr.d = min(self.d_max, tr.d + 1)
        elif ch == "s":
            names = list(self.speeds)
            self.speed = names[(names.index(self.speed) + 1) % len(names)]
            tr.set_speed(self.speeds[self.speed])
        elif ch == "n":
            tr.noise = 0.0 if tr.noise > 0 else CFG["knobs"]["noise_rad"]
        elif ch == "p":
            tr.predict = not tr.predict
        elif ch == ",":
            tr.lead -= 1
        elif ch == ".":
            tr.lead += 1
        elif ch == "r":
            self.table.clear()
        elif ch == " ":
            self.paused = not self.paused
            changed = False
        elif ch in ("q", "\x03", "\x04"):
            self.quit = True
            changed = False
        else:
            return
        self.events.append((tr.k * tr.T_C, ch))
        if changed:
            self.readout.changed()

    def step(self):
        s = self.tr.step()
        self.readout.add(s)
        self.history.append((s.t, s.track_err, s.command_err))
        if len(self.history) > 6000:
            del self.history[:1000]
        if self.readout.ready:
            self.table[self.key()] = self.readout.rms()
        return s

    # ---- the two tables that are also on the slides
    def _cell(self, key, which=0, both=False):
        v = self.table.get(key)
        if v is None:
            return "  …  "
        if both:
            return "%.3f (%.3f)" % (v[0], v[1])
        return "%.3f" % v[which]

    def lines(self, color=True):
        tr = self.tr
        B, D, R, G, A = (BOLD, DIM, RESET, GREEN, AMBER) if color else ("", "", "", "", "")
        out = []
        out.append(B + "Demo 1 · tracking through a delay" + R + D
                   + "  ·  simulated SO-101, base joint  ·  computed live" + R)
        out.append("")
        out.append(B + self.describe() + R + ("   [paused]" if self.paused else ""))
        rms = self.readout.rms()
        bar_n = int(round(20 * self.readout.progress))
        bar = "█" * bar_n + "░" * (20 - bar_n)
        if rms is None:
            out.append("  tracking error (RMS)      …       %s settling, then averaging over whole swings%s" % (D, R))
            out.append("  command error  (RMS)      …       %s%s%s" % (D, bar, R))
        else:
            out.append("  tracking error (RMS)   %s%.3f rad%s   arm minus target" % (B + G, rms[0], R))
            out.append("  command error  (RMS)   %.3f rad   command minus target" % rms[1])
        out.append("  speed × delay          %.3f rad   nothing fitted" % tr.speed_times_delay())
        out.append("")
        # first half: no prediction, by delay
        noise = tr.noise > 0
        ds = sorted(set(self.presets) | {k[3] for k in self.table if not k[1] and k[2] == noise and k[4] == 0})
        head = "".join("%9s" % ("%d ms" % round(1000 * d * tr.T_C)) for d in ds)
        out.append(B + "No prediction%s — tracking error (rad)" % (", noisy readings" if noise else "") + R)
        out.append("  %-18s%s" % ("delay", head))
        for name in self.speeds:
            out.append("  %-18s%s" % ("target " + name, "".join("%9s" % self._cell((name, False, noise, d, 0)) for d in ds)))
        for name, f in self.speeds.items():
            v = tr.A * 2 * math.pi * f / math.sqrt(2)
            out.append(D + "  %-18s%s" % ("speed×delay " + name, "".join("%9.3f" % (v * d * tr.T_C) for d in ds)) + R)
        out.append("")
        # second half: at the current delay
        out.append(B + "At delay %d ms — tracking error, (command error) in brackets" % self.delay_ms() + R)
        out.append("  %-26s%-18s%-18s" % ("", "no prediction", "constant velocity"))
        for name in reversed(list(self.speeds)):
            for nz in (False, True):
                a = (name, False, nz, tr.d, 0)
                b = (name, True, nz, tr.d, tr.lead)
                if nz and a not in self.table and b not in self.table and not (noise and name == self.speed):
                    continue
                label = "target %s, %s" % (name, "noise %.2f" % CFG["knobs"]["noise_rad"] if nz else "no noise")
                out.append("  %-26s%-18s%-18s" % (label, self._cell(a, both=True), self._cell(b, both=True)))
        out.append("")
        out.append(D + KEYS_HELP + R)
        return out


# ------------------------------------------------------------------ the terminal
class Terminal:
    def __init__(self, script=None):
        self.script = list(script or [])          # [(sim time, key)], used instead of the keyboard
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

    def keys(self, sim_t: float):
        out = []
        while self.script and self.script[0][0] <= sim_t:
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


# ------------------------------------------------------------------ the MuJoCo window
RGBA_TARGET = (0.86, 0.15, 0.15, 1.0)     # where the target is now
RGBA_COMMAND = (0.96, 0.96, 0.96, 1.0)    # what the controller asks for
RGBA_ARM = (0.15, 0.39, 0.92, 1.0)        # where the arm points
# (angle of, colour, half-width, how far out, how far above the arm): longest and highest last to be hidden
HANDS = (("target", RGBA_TARGET, 0.005, 1.20, 0.075), ("command", RGBA_COMMAND, 0.004, 1.10, 0.060),
         ("arm", RGBA_ARM, 0.004, 1.00, 0.045))


def hand_points(arm, angle_from_now: float, lift: float, reach: float):
    """Two points of a clock hand: on the joint axis, and where the tip would be after turning."""
    import numpy as np
    d = arm.d
    a = d.xanchor[arm.joint_id].copy()
    n = d.xaxis[arm.joint_id].copy()
    rel = d.site_xpos[arm.tip_site] - a
    along = n * float(rel @ n)
    radial = rel - along
    c, s = math.cos(angle_from_now), math.sin(angle_from_now)
    turned = radial * c + np.cross(n, radial) * s            # Rodrigues, for a vector at right angles to n
    up = np.array([0.0, 0.0, lift])
    return a + along + up, a + along + reach * turned + up


def draw_hands(scn, arm, sample, start=0):
    """Three hands above the arm: the target now (red), the command (white), the arm (blue)."""
    import mujoco
    import numpy as np
    q_now = float(arm.d.qpos[arm.qadr[arm.J]])
    angles = dict(target=sample.target, command=sample.command, arm=q_now)
    i = start
    eye = np.eye(3).flatten()
    for name, rgba, width, reach, lift in HANDS:
        p0, p1 = hand_points(arm, angles[name] - q_now, lift, reach)
        rgba = np.array(rgba, dtype=np.float32)
        mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, rgba)
        mujoco.mjv_connector(scn.geoms[i], mujoco.mjtGeom.mjGEOM_CAPSULE, width, p0, p1)
        mujoco.mjv_initGeom(scn.geoms[i + 1], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([3.0 * width, 0, 0]), p1, eye, rgba)
        i += 2
    return i


class Window:
    """The passive MuJoCo viewer with the hands, two plots and the numbers drawn on top."""

    def __init__(self, session):
        import mujoco
        import mujoco.viewer
        self.mujoco = mujoco
        self.s = session
        arm = session.tr.arm
        self.v = mujoco.viewer.launch_passive(arm.m, arm.d, show_left_ui=False, show_right_ui=False)
        vw = CFG["view"]
        with self.v.lock():
            self.v.cam.azimuth, self.v.cam.elevation = vw["azimuth"], vw["elevation"]
            self.v.cam.distance = vw["distance"]
            self.v.cam.lookat[:] = vw["lookat"]
        self.fig_t = self._figure("error over time (rad)", "seconds ago")
        self.fig_d = self._figure("tracking error (RMS, rad) against delay (ms)", "delay (ms)")
        self.n = 0

    def _figure(self, title, xlabel):
        f = self.mujoco.MjvFigure()
        self.mujoco.mjv_defaultFigure(f)
        f.title, f.xlabel = title, xlabel
        f.flg_legend, f.flg_ticklabel[:] = 1, (1, 1)
        f.flg_extend = 0
        f.linewidth = 2.5
        f.gridsize[:] = (5, 5)
        f.figurergba[:] = (0.08, 0.09, 0.11, 0.88)
        f.legendrgba[:] = (0.08, 0.09, 0.11, 0.6)
        return f

    @staticmethod
    def _line(f, i, name, rgb, pts, width_ok=True):
        f.linename[i] = name
        f.linergb[i, :] = rgb
        pts = pts[-1000:]
        f.linepnt[i] = len(pts)
        for j, (x, y) in enumerate(pts):
            f.linedata[i, 2 * j], f.linedata[i, 2 * j + 1] = x, y

    def running(self) -> bool:
        return self.v.is_running()

    def update(self, sample):
        mujoco, s, tr = self.mujoco, self.s, self.s.tr
        self.n += 1
        with self.v.lock():
            scn = self.v.user_scn
            scn.ngeom = draw_hands(scn, tr.arm, sample)
        if self.n % 3 == 1:
            self._plots()
            rms = s.readout.rms()
            big_l = "tracking error (RMS)\nspeed x delay"
            big_r = "%s\n%.3f rad" % (("%.3f rad" % rms[0]) if rms else "...", tr.speed_times_delay())
            left = "delay\ntarget\nreading noise\nprediction\n\nred\nwhite\nblue"
            right = "%d ms\n%s, %.2f rad/s\n%s\n%s\n\nthe target, now\nthe command\nthe arm" % (
                s.delay_ms(), s.speed, tr.v_rms(), ("%.2f rad" % tr.noise) if tr.noise > 0 else "off",
                "constant velocity" if tr.predict else "off")
            self.v.set_texts([
                (mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, big_l, big_r),
                (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, left, right),
            ])
        self.v.sync()

    def _plots(self):
        mujoco, s, tr = self.mujoco, self.s, self.s.tr
        span = CFG["view"]["history_s"]
        hist = s.history[-int(span / tr.T_C):]
        t_now = hist[-1][0] if hist else 0.0
        f = self.fig_t
        self._line(f, 0, "arm - target", RGBA_ARM[:3], [(t - t_now, e) for t, e, _ in hist])
        self._line(f, 1, "command - target", (0.8, 0.8, 0.8), [(t - t_now, c) for t, _, c in hist])
        top = max(0.05, 1.15 * max((max(abs(e), abs(c)) for _, e, c in hist), default=0.05))
        f.range[0][:] = (-span, 0.0)
        f.range[1][:] = (-top, top)
        # error against delay, for the current noise setting
        f = self.fig_d
        noise = tr.noise > 0
        i = 0
        x_max = 1000 * max(max(s.presets), tr.d) * tr.T_C
        colors = {"slow": (0.55, 0.75, 1.0), "fast": (1.0, 0.6, 0.35)}
        for name, fq in s.speeds.items():
            v = tr.A * 2 * math.pi * fq / math.sqrt(2)
            self._line(f, i, "speed x delay, " + name, (0.55, 0.55, 0.55), [(0.0, 0.0), (x_max, v * x_max / 1000)])
            i += 1
        y_top = max([0.05] + [v[0] for k, v in s.table.items() if k[2] == noise and k[4] == 0])
        for name in s.speeds:
            for pred in (False, True):
                pts = sorted((1000 * k[3] * tr.T_C, v[0]) for k, v in s.table.items()
                             if k[0] == name and k[1] == pred and k[2] == noise and k[4] == 0)
                rgb = colors.get(name, (0.8, 0.8, 0.8)) if not pred else (0.3, 0.85, 0.45)
                self._line(f, i, ("%s, %s" % (name, "constant velocity" if pred else "no prediction")) if pts else "",
                           rgb, pts)
                i += 1
                for x, y in pts:                                   # a small diamond at each measured point
                    if i >= 98:
                        break
                    dx, dy = 0.025 * x_max, 0.04 * max(0.12, 1.6 * y_top)
                    self._line(f, i, "", rgb, [(x - dx, y), (x, y + dy), (x + dx, y), (x, y - dy), (x - dx, y)])
                    i += 1
        for j in range(i, 100):
            f.linepnt[j] = 0
            f.linename[j] = ""
        f.range[0][:] = (-0.05 * x_max, x_max * 1.05)
        f.range[1][:] = (0.0, max(0.12, 1.6 * y_top))              # room for the legend above the points
        vp = self.v.viewport
        if vp is not None and vp.width > 0:
            w, h = int(0.40 * vp.width), int(0.36 * vp.height)
            x0 = vp.left + vp.width - w
            self.v.set_figures([(mujoco.MjrRect(x0, vp.bottom + vp.height - h, w, h), self.fig_t),
                                (mujoco.MjrRect(x0, vp.bottom, w, h), self.fig_d)])

    def close(self):
        try:
            self.v.close()
            time.sleep(0.5)                                         # let the window's own thread finish
        except Exception:
            pass


# ------------------------------------------------------------------ commands
def parse_script(text: str):
    """"3@5 s@10 q@20": press `3` at 5 s of simulated time, and so on. `space` is the space bar."""
    out = []
    for tok in text.split():
        key, _, at = tok.rpartition("@")
        out.append((float(at), " " if key == "space" else key))
    return sorted(out)


def cmd_show(args):
    scene = find_scene(args.mjcf)
    session = Session(make_tracker(scene))
    script = parse_script(args.script) if args.script else None
    if not script and not sys.stdin.isatty():
        sys.exit("`show` reads keys from the terminal. Run it in a terminal, or pass --script.")
    window = None
    if not args.no_viewer:
        try:
            window = Window(session)
        except Exception as err:
            print("The MuJoCo window did not open (%s).\nOn macOS run this through mjpython "
                  "(`./present.sh show` does). Carrying on in the terminal only." % err)
            time.sleep(2.0)
    term = Terminal(script)
    T_C = session.tr.T_C
    tick = time.perf_counter()
    n = 0
    sample = session.step()
    try:
        while not session.quit and (window is None or window.running()):
            for ch in term.keys(session.tr.k * T_C):
                session.press(ch)
            if not session.paused:
                sample = session.step()
            if window is not None:
                window.update(sample)
            if n % 10 == 0:
                term.draw(session.lines())
            n += 1
            if args.fast:
                continue
            tick += T_C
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
    rec = dict(env=env_info(scene), events=session.events,
               table=[dict(speed=k[0], predict=k[1], noise=k[2], delay_ms=round(1000 * k[3] * T_C), lead=k[4],
                           track=round(v[0], 4), command=round(v[1], 4)) for k, v in session.table.items()])
    (live / (stamp + ".json")).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("\n".join(session.lines(color=False)[6:-2]))
    print("\nsaved runs/live/%s.json" % stamp)


def tremble(values):
    """How much a signal shakes: RMS of the signal minus its own 9-sample moving average."""
    import numpy as np
    x = np.asarray(values)
    smooth = np.convolve(x, np.ones(9) / 9, "same")
    return float(np.sqrt(np.mean((x - smooth)[100:-10] ** 2)))


def window_steps(tr) -> int:
    """How many control periods the live readout averages over at the current target speed."""
    period = 1.0 / tr.freq
    return int(round(max(1, math.ceil(CFG["readout"]["min_window_s"] / period - 1e-9)) * period / tr.T_C))


def run_grid(tr):
    """Every setting from a fresh start. Scored like the numbers on the slides."""
    import numpy as np
    rh, kn = CFG["rehearse"], CFG["knobs"]
    grid = {}
    K = int(round(rh["seconds"] / tr.T_C))
    keep = np.arange(K) * tr.T_C >= rh["skip_s"]
    for name, f in kn["speeds"].items():
        rows = {}
        for ms in kn["delays_ms"]:
            row = {}
            for label, pred, noise in (("no_prediction", False, 0.0), ("cv", True, 0.0),
                                       ("no_prediction_noise", False, kn["noise_rad"]), ("cv_noise", True, kn["noise_rad"])):
                tr.freq, tr.d, tr.predict, tr.noise, tr.lead = f, int(round(ms / 1000 / tr.T_C)), pred, noise, 0
                tr.reset()
                S = [tr.step() for _ in range(K)]
                e = np.array([s.track_err for s in S])
                c = np.array([s.command_err for s in S])
                row[label] = dict(track=round(float(np.sqrt(np.mean(e[keep] ** 2))), 5),
                                  command=round(float(np.sqrt(np.mean(c[keep] ** 2))), 5),
                                  arm_tremble=round(tremble([s.q for s in S]), 4),
                                  command_tremble=round(tremble([s.command for s in S]), 4))
                if noise > 0:                                       # a noisy reading wanders: also a long run,
                    more = np.array([tr.step().track_err for _ in range(int(round(rh["long_seconds"] / tr.T_C)))])
                    n_w = window_steps(tr)                          # and how far a live window strays from it
                    wins = [float(np.sqrt(np.mean(more[j:j + n_w] ** 2))) for j in range(0, len(more) - n_w, 50)]
                    row[label].update(track_long=round(float(np.sqrt(np.mean(more ** 2))), 4),
                                      live_window_min=round(min(wins), 4), live_window_max=round(max(wins), 4))
            tr.freq = f
            row["speed_times_delay"] = round(tr.v_rms() * ms / 1000, 4)
            rows[str(ms)] = row
        tr.freq = f
        grid[name] = dict(freq_hz=f, v_rms_rad_s=round(tr.v_rms(), 4), by_delay_ms=rows)
    return grid


def run_walk(scene):
    """The keys of the class, in order, each setting held for `dwell_s`. What the screen will say."""
    session = Session(make_tracker(scene))
    T_C, dwell = session.tr.T_C, CFG["rehearse"]["dwell_s"]
    steps, trace = [], []

    def hold(half, key):
        if key:
            session.press(key)
        for _ in range(int(round(dwell / T_C))):
            s = session.step()
            trace.append((round(s.t, 2), round(s.track_err, 5), round(s.command_err, 5)))
        rms = session.readout.rms()
        tr = session.tr
        steps.append(dict(half=half, key=key or "", t_end=round(tr.k * T_C, 2), delay_ms=session.delay_ms(),
                          speed=session.speed, noise=tr.noise > 0, predict=tr.predict,
                          track=round(rms[0], 5), command=round(rms[1], 5),
                          speed_times_delay=round(tr.speed_times_delay(), 4)))

    hold("first_half", None)
    for half in ("first_half", "second_half", "optional"):
        for key in CFG["walk"][half]:
            hold(half, key)
    return steps, trace


def curves_svg(steps, trace, path):
    """The tracking error over the walk-through, as a plain SVG (no plotting library)."""
    W, H, L, R, T, B = 1280, 420, 70, 20, 40, 50
    t_end = trace[-1][0]
    top = 1.1 * max(abs(e) for _, e, _ in trace)
    X = lambda t: L + (W - L - R) * t / t_end
    Y = lambda e: T + (H - T - B) * (0.5 - e / (2 * top))
    pts = " ".join("%.1f,%.1f" % (X(t), Y(e)) for t, e, _ in trace[::2])
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="system-ui, sans-serif" font-size="16">' % (W, H),
           '<rect width="%d" height="%d" fill="#fff"/>' % (W, H),
           '<text x="%d" y="24" font-size="19" font-weight="600">Tracking error over the walk-through (arm minus target, rad)</text>' % L,
           '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#999"/>' % (L, Y(0), W - R, Y(0))]
    for v in (-top / 1.1, top / 1.1):
        out.append('<text x="%d" y="%.1f" text-anchor="end" fill="#555">%+.2f</text>' % (L - 8, Y(v) + 5, v))
    t0 = 0.0
    for st in steps:
        x0, x1 = X(t0), X(st["t_end"])
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#ccc" stroke-dasharray="4 4"/>' % (x0, T, x0, H - B))
        label = "%d ms %s%s%s" % (st["delay_ms"], st["speed"], " +CV" if st["predict"] else "", " +noise" if st["noise"] else "")
        out.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="13" fill="#333">%s</text>' % ((x0 + x1) / 2, H - B + 18, label))
        out.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="13" font-weight="600" fill="#1d4ed8">%.3f</text>' % ((x0 + x1) / 2, H - B + 36, st["track"]))
        t0 = st["t_end"]
    out.append('<polyline points="%s" fill="none" stroke="#1d4ed8" stroke-width="1.5"/>' % pts)
    out.append("</svg>")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def cmd_rehearse(args):
    scene = find_scene(args.mjcf)
    t0 = time.perf_counter()
    tr = make_tracker(scene)
    grid = run_grid(tr)
    steps, trace = run_walk(scene)
    out = Path(args.out) if args.out else REHEARSAL
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(env=env_info(scene),
               setup=dict(joint=CFG["model"]["joint"], T_C_ms=1000 * tr.T_C, amplitude_rad=tr.A,
                          noise_rad=CFG["knobs"]["noise_rad"], physics_steps_per_period=tr.n_sub,
                          grid_seconds=CFG["rehearse"]["seconds"], grid_skip_s=CFG["rehearse"]["skip_s"],
                          walk_dwell_s=CFG["rehearse"]["dwell_s"], readout=CFG["readout"]),
               grid=grid, walk=steps, seconds=round(time.perf_counter() - t0, 2))
    (out / "table.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    (out / "trace.json").write_text(json.dumps(dict(columns=["t", "track_err", "command_err"], rows=trace[::2]))
                                    + "\n", encoding="utf-8")
    curves_svg(steps, trace, out / "curves.svg")
    print_tables(rec)
    print("\nwrote %s/table.json, trace.json, curves.svg  (%.1f s)" % (out, rec["seconds"]))


def print_tables(rec):
    g = rec["grid"]
    ds = list(next(iter(g.values()))["by_delay_ms"])
    print(BOLD + "\nFirst half — no prediction, no noise: tracking error (rad, RMS)" + RESET)
    print("  %-22s%s" % ("delay", "".join("%9s" % (d + " ms") for d in ds)))
    for name in g:
        print("  %-22s%s" % ("target " + name, "".join("%9.3f" % g[name]["by_delay_ms"][d]["no_prediction"]["track"] for d in ds)))
    for name in g:
        print(DIM + "  %-22s%s" % ("speed × delay " + name, "".join("%9.3f" % g[name]["by_delay_ms"][d]["speed_times_delay"] for d in ds)) + RESET)
    print(BOLD + "\nSecond half — tracking error, (command error): no prediction | constant velocity" + RESET)
    for d in ds:
        for name in reversed(list(g)):
            r = g[name]["by_delay_ms"][d]
            for nz, a, b in ((False, "no_prediction", "cv"), (True, "no_prediction_noise", "cv_noise")):
                extra = ""
                if nz:
                    extra = "   long run %.3f | %.3f, a live reading %.3f–%.3f | %.3f–%.3f" % (
                        r[a]["track_long"], r[b]["track_long"], r[a]["live_window_min"], r[a]["live_window_max"],
                        r[b]["live_window_min"], r[b]["live_window_max"])
                print("  %4s ms  target %-5s %-11s %.3f (%.3f)  |  %.3f (%.3f)   %sarm shakes %.4f → %.4f%s%s" % (
                    d, name, "noise %.2f" % rec["setup"]["noise_rad"] if nz else "no noise",
                    r[a]["track"], r[a]["command"], r[b]["track"], r[b]["command"],
                    DIM, r[a]["arm_tremble"], r[b]["arm_tremble"], extra, RESET))
    print(BOLD + "\nThe walk-through (each setting held %.0f s; what the live screen shows)" % rec["setup"]["walk_dwell_s"] + RESET)
    for st in rec["walk"]:
        print("  %-11s key %-2s  delay %3d ms  %-4s  noise %-3s  prediction %-3s  tracking %.3f  command %.3f  speed×delay %.3f" % (
            st["half"], st["key"] or "·", st["delay_ms"], st["speed"], "on" if st["noise"] else "off",
            "on" if st["predict"] else "off", st["track"], st["command"], st["speed_times_delay"]))


def load_rehearsal():
    p = REHEARSAL / "table.json"
    if not p.is_file():
        sys.exit("No rehearsal yet: run `./present.sh rehearse` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_replay(args):
    rec = load_rehearsal()
    print(DIM + "Replay of the rehearsal of %s (%s, mujoco %s). Nothing is computed now." % (
        rec["env"]["date"], rec["env"]["platform"], rec["env"]["mujoco"]) + RESET)
    half = None
    for st in rec["walk"]:
        if st["half"] != half:
            half = st["half"]
            print(BOLD + "\n" + {"first_half": "First half: no prediction", "second_half": "Second half: push the reading forward",
                                 "optional": "One more: a small delay with noisy readings"}[half] + RESET)
        if not args.all:
            try:
                input()
            except EOFError:
                pass
        print("  delay %3d ms   target %-4s   noise %-3s   prediction %-17s  tracking error %s%.3f rad%s   command error %.3f   speed × delay %.3f" % (
            st["delay_ms"], st["speed"], "on" if st["noise"] else "off", "constant velocity" if st["predict"] else "off",
            BOLD + GREEN, st["track"], RESET, st["command"], st["speed_times_delay"]))
    if not args.all:
        try:
            input()
        except EOFError:
            pass
    print_tables(rec)
    print("\ncurves: open runs/rehearsal/curves.svg")


def cmd_check(args):
    """The rehearsal against the numbers the slides were drawn from (computed before the demo existed)."""
    rec = load_rehearsal()
    if not SLIDE_DATA.is_file():
        sys.exit("Cannot find %s" % SLIDE_DATA)
    ref = json.loads(SLIDE_DATA.read_text(encoding="utf-8"))["delay"]["rows"]
    n = bad = 0
    for name, g in rec["grid"].items():
        rows = ref.get("%.2f_Hz" % g["freq_hz"])
        if rows is None:
            continue
        for ms, row in g["by_delay_ms"].items():
            r = rows["by_delay_steps"].get(str(int(round(int(ms) / rec["setup"]["T_C_ms"]))))
            if r is None:
                continue
            for label in ("no_prediction", "cv", "no_prediction_noise", "cv_noise"):
                for what in ("track", "command"):
                    a, b = row[label][what], r[label][what]
                    noisy = label.endswith("noise")
                    ok = abs(a - b) <= (0.05 * max(b, 0.005) if noisy else 0.000051)
                    n += 1
                    if not ok or (args.verbose and abs(a - b) > 0.000051):
                        bad += not ok
                        print("%s  %s %s ms %-20s %-8s rehearsal %.5f  slides %.4f" % (
                            RED + "DIFF" + RESET if not ok else GREY + "near" + RESET, name, ms, label, what, a, b))
    print("%d numbers compared with slides/assets/w01/w01-data.json: %s" % (
        n, GREEN + "all agree" + RESET if bad == 0 else RED + "%d differ" % bad + RESET))
    print(DIM + "Noise-free cells must agree to the last digit shown. Cells with reading noise may differ by a few "
          "percent from one machine to the next: with noisy commands, tiny rounding differences grow." + RESET)
    sys.exit(1 if bad else 0)


def cmd_inspect(args):
    scene = find_scene(args.mjcf)
    env = env_info(scene)
    tr = make_tracker(scene)
    arm = tr.arm
    pinned = CFG["model"]["commit"]
    print("python %s   mujoco %s   numpy %s   %s" % (env["python"], env["mujoco"], env["numpy"], env["platform"]))
    print("model  %s" % scene)
    print("       commit %s %s" % (env["model_commit"], "(the pinned one)" if env["model_commit"] == pinned
                                   else "(pinned: %s)" % pinned[:12]))
    print("joint  %s (actuator %d of %d), home %.3f rad, range %.2f to %.2f rad" % (
        arm.names[arm.J], arm.J, arm.nu, arm.home[arm.J], arm.lo[arm.J], arm.hi[arm.J]))
    print("loop   control period %.0f ms = %d physics steps of %.0f ms; target swings by %.2f rad" % (
        1000 * tr.T_C, tr.n_sub, 1000 * arm.m.opt.timestep, tr.A))
    for name, f in CFG["knobs"]["speeds"].items():
        tr.freq = f
        print("       target %-5s %.2f Hz, RMS speed %.3f rad/s, readout window %d periods" % (
            name, f, tr.v_rms(), round(max(1, math.ceil(CFG["readout"]["min_window_s"] * f - 1e-9)))))
    t0 = time.perf_counter()
    for _ in range(2000):
        tr.step()
    el = time.perf_counter() - t0
    print("speed  2000 control periods in %.2f s: %.0f× real time" % (el, 2000 * tr.T_C / el))
    try:
        import mujoco.viewer as mv
        under = isinstance(getattr(mv, "_MJPYTHON", None), getattr(mv, "_MjPythonBase", ()))
    except Exception:
        under = False
    print("window %s" % ("running under mjpython" if under else
                         "not under mjpython%s" % (" — on macOS the live window needs it" if sys.platform == "darwin" else "")))
    print("ffmpeg %s" % (shutil.which("ffmpeg") or "not found (only `record` needs it)"))


def cmd_fetch(args):
    m = CFG["model"]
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
    import numpy as np
    import tracking
    scene = find_scene(args.mjcf)
    tr = make_tracker(scene)
    ok_all = True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        print("%s  %s  %s" % (GREEN + "ok  " + RESET if ok else RED + "FAIL" + RESET, name, DIM + detail + RESET))

    def rms_for(f, d, pred=False, noise=0.0):
        tr.freq, tr.d, tr.predict, tr.noise, tr.lead = f, d, pred, noise, 0
        return tracking.full_run(tr)

    a = rms_for(0.5, 5)
    report("(1) without prediction the command is the target, 5 periods late", abs(a[1] - 0.1106) < 5e-4,
           "command error %.4f, speed × delay %.4f" % (a[1], tr.speed_times_delay()))
    b = rms_for(0.25, 5)
    report("(2) half the speed, half the error", abs(a[0] / b[0] - 2.0) < 0.05, "%.4f / %.4f = %.2f" % (a[0], b[0], a[0] / b[0]))
    c = rms_for(0.5, 5, pred=True)
    report("(3) constant velocity removes most of it", c[0] < 0.3 * a[0], "%.4f → %.4f" % (a[0], c[0]))
    z = rms_for(0.5, 0, pred=True)
    z0 = rms_for(0.5, 0)
    report("(4) with no delay the switch changes nothing", z == z0, "%.4f and %.4f" % (z[0], z0[0]))
    e = rms_for(0.25, 2, noise=0.01)
    f = rms_for(0.25, 2, pred=True, noise=0.01)
    report("(5) small delay, noisy readings: the command gets worse", f[1] > e[1], "command error %.4f → %.4f" % (e[1], f[1]))
    # the live readout against the long run
    tr.freq, tr.d, tr.predict, tr.noise = 0.5, 5, False, 0.0
    tr.reset()
    ro = tracking.Readout(tr, CFG["readout"]["settle_s"], CFG["readout"]["min_window_s"])
    n = 0
    while not ro.ready:
        ro.add(tr.step())
        n += 1
    report("(6) the live readout agrees with the long run", abs(ro.rms()[0] - a[0]) < 2e-3,
           "%.4f after %.1f s, long run %.4f" % (ro.rms()[0], n * tr.T_C, a[0]))
    # changing speed must not make the target jump
    tr.reset()
    xs = []
    for k in range(300):
        if k == 150:
            tr.set_speed(0.5)
        xs.append(tr.step().target)
    jump = float(np.max(np.abs(np.diff(xs))))
    report("(7) changing the speed does not make the target jump", jump < 0.5 * 2 * math.pi * 0.5 * tr.T_C * 1.01,
           "largest step %.4f rad" % jump)
    sys.exit(0 if ok_all else 1)


def cmd_record(args):
    """Two short videos of the walk-through, rendered off screen. The fallback if the window fails in class."""
    import mujoco
    import numpy as np
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("`record` needs ffmpeg on the PATH.")
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        Image = None
    scene = find_scene(args.mjcf)
    session = Session(make_tracker(scene))
    arm, T_C = session.tr.arm, session.tr.T_C
    W, H, strip = 960, 720, 84
    arm.m.vis.global_.offwidth, arm.m.vis.global_.offheight = max(arm.m.vis.global_.offwidth, W), max(arm.m.vis.global_.offheight, H)
    renderer = mujoco.Renderer(arm.m, H, W)
    cam = mujoco.MjvCamera()
    vw = CFG["view"]
    cam.azimuth, cam.elevation, cam.distance = vw["azimuth"], vw["elevation"], vw["distance"]
    cam.lookat[:] = vw["lookat"]
    dwell = args.dwell
    out = Path(args.out) if args.out else REHEARSAL
    out.mkdir(parents=True, exist_ok=True)
    font = None
    if Image is not None:
        for cand in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            if os.path.isfile(cand):
                font = ImageFont.truetype(cand, 22)
                break

    def clip(name, keys):
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", "%dx%d" % (W, H + (strip if Image else 0)), "-r", "25", "-i", "-",
                                 "-pix_fmt", "yuv420p", "-crf", "28", str(out / name)], stdin=subprocess.PIPE)
        for key in keys:
            if key:
                session.press(key)
            for i in range(int(round(dwell / T_C))):
                s = session.step()
                if i % 2:
                    continue                                        # 25 frames per second
                renderer.update_scene(arm.d, cam)
                renderer.scene.ngeom = draw_hands(renderer.scene, arm, s, start=renderer.scene.ngeom)
                img = renderer.render()
                if Image is not None:
                    frame = Image.new("RGB", (W, H + strip), (20, 22, 28))
                    frame.paste(Image.fromarray(img), (0, 0))
                    rms = session.readout.rms()
                    draw = ImageDraw.Draw(frame)
                    draw.text((16, H + 10), session.describe(), fill=(235, 235, 235), font=font)
                    draw.text((16, H + 46), "tracking error (RMS) %s     speed x delay %.3f rad     red: target now, white: command, blue: arm" % (
                        ("%.3f rad" % rms[0]) if rms else "...", session.tr.speed_times_delay()), fill=(170, 200, 255), font=font)
                    img = np.asarray(frame)
                proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()
        print("wrote %s" % (out / name))

    clip("first_half.mp4", [None] + CFG["walk"]["first_half"])
    clip("second_half.mp4", CFG["walk"]["second_half"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mjcf", help="path to scene.xml (otherwise: SO101_SCENE, then demo_config.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    sub.add_parser("fetch")
    sub.add_parser("test")
    p = sub.add_parser("rehearse")
    p.add_argument("--out", help="write here instead of runs/rehearsal")
    p = sub.add_parser("check")
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("show")
    p.add_argument("--no-viewer", action="store_true", help="terminal only")
    p.add_argument("--script", help='keys at simulated times, e.g. "3@6 s@12 q@20"')
    p.add_argument("--fast", action="store_true", help="do not wait for real time (for tests)")
    p = sub.add_parser("replay")
    p.add_argument("--all", action="store_true", help="print everything without waiting for Enter")
    p = sub.add_parser("record")
    p.add_argument("--out")
    p.add_argument("--dwell", type=float, default=6.0, help="seconds per setting")
    args = ap.parse_args()
    {"inspect": cmd_inspect, "fetch": cmd_fetch, "test": cmd_test, "rehearse": cmd_rehearse, "check": cmd_check,
     "show": cmd_show, "replay": cmd_replay, "record": cmd_record}[args.cmd](args)


if __name__ == "__main__":
    main()
