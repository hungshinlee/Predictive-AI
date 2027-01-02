# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""Delay tracking on a simulated SO-101: the arm, the loop, and the readout.

One joint (the base, `shoulder_pan`) follows a target that swings back and forth.
The controller does not see the target as it is now: it sees it `d` control periods
late, plus reading noise. It then either uses that late reading as the command, or
first pushes it forward with a constant-velocity forecast.

    target_k  = home + A sin(phase_k)
    seen_k    = target_{k-d} + noise_k
    command_k = seen_k                                   (no prediction)
    command_k = seen_k + (d + lead) (seen_k - seen_{k-1})  (constant velocity)

The delay sits on the *target* side on purpose. The simulated position actuator reads the
joint's true state, so a delay on the joint reading would not show up in the closed loop.

Depends on mujoco and numpy only. Nothing here touches the screen or the keyboard.
"""
from __future__ import annotations

import math
from collections import deque
from types import SimpleNamespace

import mujoco
import numpy as np


def load_arm(scene_xml: str, joint: str = "shoulder_pan", tip_site: str = "gripperframe"):
    """Load the MJCF scene and collect what the loop needs to know about the arm."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    jid = [int(m.actuator_trnid[i, 0]) for i in range(m.nu)]       # the joint each actuator drives
    arm = SimpleNamespace(
        m=m, d=d, nu=m.nu,
        names=[m.joint(j).name for j in jid],
        qadr=[int(m.jnt_qposadr[j]) for j in jid],
        vadr=[int(m.jnt_dofadr[j]) for j in jid],
        lo=m.actuator_ctrlrange[:, 0].copy(),
        hi=m.actuator_ctrlrange[:, 1].copy(),
    )
    home = m.key_qpos[0][arm.qadr].copy() if m.nkey > 0 else m.qpos0[arm.qadr].copy()
    span = arm.hi - arm.lo
    arm.home = np.clip(home, arm.lo + 0.15 * span, arm.hi - 0.15 * span)   # keep clear of the joint limits
    arm.J = arm.names.index(joint)                                 # the one joint that moves
    arm.joint_id = jid[arm.J]
    arm.tip_site = m.site(tip_site).id
    return arm


class Tracker:
    """The closed loop, one control period per call to `step()`."""

    def __init__(self, arm, T_C: float = 0.02, amplitude: float = 0.5, seed: int = 0):
        self.arm, self.T_C, self.A = arm, T_C, amplitude
        self.n_sub = int(round(T_C / arm.m.opt.timestep))          # physics steps per control period
        self.seed = seed
        # the three knobs and the switch
        self.d = 0              # delay, in control periods
        self.freq = 0.25        # how fast the target swings, in Hz
        self.noise = 0.0        # standard deviation of the reading noise, in rad
        self.predict = False    # False: use the late reading as it is. True: constant velocity
        self.lead = 0           # extra periods to push ahead, beyond the delay
        self.reset()

    def reset(self):
        arm = self.arm
        mujoco.mj_resetData(arm.m, arm.d)
        arm.d.qpos[arm.qadr] = arm.home
        mujoco.mj_forward(arm.m, arm.d)
        self.k = 0
        self._k0, self._phase0 = 0, 0.0        # where the current target speed started
        self.rng = np.random.default_rng(self.seed)
        self.targets = deque(maxlen=512)       # past target angles, newest last
        self.draws = deque(maxlen=2)           # the last two standard-normal draws
        self.last = None

    def _seen(self, back: int) -> float:
        """The reading for period k - back: the target d periods before that, plus noise."""
        i = len(self.targets) - 1 - back - self.d
        past = self.targets[max(i, 0)]                             # before the start: the first value
        return past + self.noise * self.draws[-1 - back]

    def step(self):
        arm, J = self.arm, self.arm.J
        target = arm.home[J] + self.A * float(np.sin(self.phase()))
        self.targets.append(target)
        self.draws.append(self.rng.standard_normal())
        seen = self._seen(0)
        command = seen
        if self.predict and self.k > 0:
            command = seen + (self.d + self.lead) * (seen - self._seen(1))
        u = arm.home.copy()
        u[J] = command
        u = np.clip(u, arm.lo, arm.hi)
        q = float(arm.d.qpos[arm.qadr[J]])                          # record first, then act
        arm.d.ctrl[:] = u
        for _ in range(self.n_sub):
            mujoco.mj_step(arm.m, arm.d)
        self.last = SimpleNamespace(k=self.k, t=self.k * self.T_C, target=target, seen=seen,
                                    command=float(u[J]), q=q,
                                    track_err=q - target, command_err=float(u[J]) - target)
        self.k += 1
        return self.last

    def phase(self) -> float:
        return self._phase0 + 2 * np.pi * self.freq * ((self.k - self._k0) * self.T_C)

    def set_speed(self, freq: float):
        """Change how fast the target swings without making it jump."""
        self._phase0, self._k0 = self.phase(), self.k
        self.freq = freq

    # what the numbers on screen are compared with
    def v_rms(self) -> float:
        """RMS speed of the target, in rad/s."""
        return self.A * 2 * math.pi * self.freq / math.sqrt(2)

    def speed_times_delay(self) -> float:
        return self.v_rms() * self.d * self.T_C


def full_run(tracker: Tracker, seconds: float = 20.0, skip: float = 2.0):
    """One setting from a fresh start: RMS errors over t >= skip. Returns (track, command)."""
    tracker.reset()
    K = int(round(seconds / tracker.T_C))
    e, c = np.zeros(K), np.zeros(K)
    for k in range(K):
        s = tracker.step()
        e[k], c[k] = s.track_err, s.command_err
    keep = np.arange(K) * tracker.T_C >= skip
    return float(np.sqrt(np.mean(e[keep] ** 2))), float(np.sqrt(np.mean(c[keep] ** 2)))


class Readout:
    """RMS error over the last few whole swings of the target, once the loop has settled.

    A live reading has to be short, and it must not depend on where in the swing it starts.
    So the window is a whole number of target periods, at least `min_seconds` long, and the
    number counts only after `settle` seconds with no knob turned.
    """

    def __init__(self, tracker: Tracker, settle: float = 1.0, min_seconds: float = 4.0):
        self.tr, self.settle, self.min_seconds = tracker, settle, min_seconds
        self.changed()

    def changed(self):
        """Call whenever a knob turns: the reading starts over."""
        T_C, period = self.tr.T_C, 1.0 / self.tr.freq
        n_periods = max(1, math.ceil(self.min_seconds / period - 1e-9))
        self.window = int(round(n_periods * period / T_C))
        self.wait = int(round(self.settle / T_C))
        self.e2 = deque(maxlen=self.window)
        self.c2 = deque(maxlen=self.window)
        self.since = 0

    def add(self, sample):
        self.since += 1
        if self.since > self.wait:
            self.e2.append(sample.track_err ** 2)
            self.c2.append(sample.command_err ** 2)

    @property
    def progress(self) -> float:
        return min(1.0, self.since / (self.wait + self.window))

    @property
    def ready(self) -> bool:
        return len(self.e2) == self.window

    def rms(self):
        """(tracking error, command error), or None while the window is still filling."""
        if not self.ready:
            return None
        return math.sqrt(sum(self.e2) / self.window), math.sqrt(sum(self.c2) / self.window)
