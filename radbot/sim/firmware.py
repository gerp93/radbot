"""The fake Pico.

Consumes the same wire protocol the real firmware will, runs the same 100 Hz
control loop, and enforces the same reflex rules. When the physical Pico is
written, this module is its specification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from radbot.hal.protocol import (
    Ack,
    Command,
    Done,
    Err,
    ProtocolError,
    StopReason,
    Telemetry,
    Verb,
    parse_command,
)
from radbot.reflex.safety import ReflexGuard, SafetyLimits
from radbot.sim.fidelity import REALISTIC, FidelityProfile
from radbot.sim.physics import Physics, Pose
from radbot.sim.sensors import SensorSuite
from radbot.sim.world import World

TICK_S = 0.01
"""Control loop period. 100 Hz, same as the real firmware will run."""
TEL_PERIOD_S = 0.05
"""Telemetry is pushed unsolicited at 20 Hz."""

_JOINT_DIRS: dict[str, int] = {
    "up": 1, "down": -1,
    "open": -1, "close": 1,
    "left": -1, "right": 1,
    "stop": 0,
}


@dataclass
class _Active:
    seq: int
    verb: Verb
    left_pwm: int
    right_pwm: int
    arm: int
    grip: int
    torso: int
    started_ms: int
    deadline_ms: int


class SimFirmware:
    def __init__(
        self,
        world: World,
        start: Pose,
        fidelity: FidelityProfile = REALISTIC,
        limits: SafetyLimits | None = None,
        seed: int = 0,
    ) -> None:
        self.fidelity = fidelity
        self.physics = Physics(world, fidelity, start, seed=seed)
        self.sensors = SensorSuite(self.physics, fidelity, seed=seed + 1)
        self.guard = ReflexGuard(limits) if limits else ReflexGuard()
        self.rng = np.random.default_rng(seed + 2)

        self.t_ms = 0
        self._active: _Active | None = None
        self._inbox: deque[str] = deque()
        # (release_ms, line) so we can model link latency honestly.
        self._outbox: deque[tuple[int, str]] = deque()
        self._last_tel_ms = -10_000
        self.last_telemetry: Telemetry | None = None

    # -- transport-facing API -------------------------------------------
    def feed(self, line: str) -> None:
        self._inbox.append(line)

    def drain(self) -> list[str]:
        """Lines whose simulated transmission delay has elapsed."""
        out = []
        while self._outbox and self._outbox[0][0] <= self.t_ms:
            out.append(self._outbox.popleft()[1])
        return out

    def has_pending_output(self) -> bool:
        return bool(self._outbox) and self._outbox[0][0] <= self.t_ms

    # -- main loop -------------------------------------------------------
    def step(self, dt: float = TICK_S) -> None:
        self.t_ms += int(round(dt * 1000))
        self._process_inbox()

        a = self._active
        if a is None:
            self.physics.step(0, 0, 0, 0, 0, dt)
        else:
            self.physics.step(a.left_pwm, a.right_pwm, a.arm, a.grip, a.torso, dt)

        tel = self.sensors.read(self.t_ms)
        self.last_telemetry = tel

        if a is not None:
            veto = self.guard.check(tel, a.left_pwm, a.right_pwm)
            if veto is not None:
                self._finish(a, veto.reason)
            elif self.t_ms >= a.deadline_ms:
                self._finish(a, StopReason.COMPLETE)

        if self.t_ms - self._last_tel_ms >= TEL_PERIOD_S * 1000:
            self._last_tel_ms = self.t_ms
            self._emit(tel.encode())

    # -- internals -------------------------------------------------------
    def _process_inbox(self) -> None:
        while self._inbox:
            line = self._inbox.popleft()
            try:
                cmd = parse_command(line)
            except ProtocolError as exc:
                self._emit(Err(-1, str(exc)).encode())
                continue
            self._emit(Ack(cmd.seq).encode())
            self._dispatch(cmd)

    def _dispatch(self, cmd: Command) -> None:
        if cmd.verb is Verb.PING:
            return

        if cmd.verb is Verb.STOP:
            if self._active is not None:
                self._finish(self._active, StopReason.ESTOP)
            return

        # A new motion command supersedes whatever was running.
        if self._active is not None:
            self._finish(self._active, StopReason.ESTOP)

        self.guard.reset()
        left = right = arm = grip = torso = 0

        if cmd.verb is Verb.DRIVE:
            left, right = cmd.pwm
        elif cmd.verb is Verb.ARM:
            arm = _JOINT_DIRS[cmd.direction]
        elif cmd.verb is Verb.GRIP:
            grip = _JOINT_DIRS[cmd.direction]
        elif cmd.verb is Verb.TORSO:
            torso = _JOINT_DIRS[cmd.direction]

        self._active = _Active(
            seq=cmd.seq,
            verb=cmd.verb,
            left_pwm=left,
            right_pwm=right,
            arm=arm,
            grip=grip,
            torso=torso,
            started_ms=self.t_ms,
            deadline_ms=self.t_ms + cmd.max_ms,
        )

    def _finish(self, active: _Active, reason: StopReason) -> None:
        elapsed = self.t_ms - active.started_ms
        self._active = None
        self.physics.state.speed_l = 0.0
        self.physics.state.speed_r = 0.0
        self._emit(Done(active.seq, elapsed, reason).encode())

    def _emit(self, line: str) -> None:
        f = self.fidelity
        delay = 0
        if f.latency_ms_mean > 0 or f.latency_ms_sigma > 0:
            delay = max(0, int(self.rng.normal(f.latency_ms_mean, f.latency_ms_sigma)))
        self._outbox.append((self.t_ms + delay, line))
