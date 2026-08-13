"""The reflex layer: the rules that stop the robot regardless of what the
agent wanted.

This runs in Python today against the simulator, and gets ported to the Pico
firmware later. Same rules, two homes. Debugging "don't drive off the stairs"
with a debugger attached and a simulator you can crash a thousand times is
dramatically easier than doing it on a microcontroller next to a real
staircase -- and the ported version arrives already correct.

Design notes that matter:

* Vetoes are *directional*. An obstacle in front must not prevent reversing,
  or the robot can never free itself.
* A dropped-out front sensor is not "clear". After a few consecutive invalid
  frames while driving forward, we stop. Code that treats -1 as infinity
  drives into things.

Known blind spot, found by the fuzz suite and left in deliberately: four ToF
sensors at 0, +-35 and 180 degrees do not cover the rear quarters (roughly
+-70 to +-110 degrees). A table corner sitting there is invisible until the
bumper touches it. Closing that gap costs two more sensors and two more I2C
addresses; the bumpers already stop the motion within one 100Hz tick, so the
trade is deliberate. This is why the bumpers are load-bearing rather than a
belt-and-braces extra -- do not omit them from the build.
"""

from __future__ import annotations

from dataclasses import dataclass

from radbot.hal.protocol import StopReason, Telemetry
from radbot.sim.sensors import NO_READING


@dataclass(frozen=True)
class SafetyLimits:
    obstacle_stop_mm: int = 200
    """Hard stop distance ahead."""
    side_stop_mm: int = 120
    """Stop distance on the +-35 degree sensors. Lower than the front, because
    they are the only warning we get when approaching a wall obliquely -- but
    not so low that a doorway (~450mm on the diagonals) triggers it."""
    cliff_mm: int = 150
    """Downward ToF beyond this means there is no floor there."""
    stall_ma: int = 1200
    stall_persist_ms: int = 150
    """Current must stay high this long -- startup inrush is not a stall."""
    max_blind_frames: int = 5
    """Consecutive invalid front readings tolerated while driving forward."""


DEFAULT_LIMITS = SafetyLimits()


@dataclass(frozen=True)
class Veto:
    reason: StopReason
    detail: str


class ReflexGuard:
    """Stateful because stalls and sensor dropouts are defined over time."""

    def __init__(self, limits: SafetyLimits = DEFAULT_LIMITS) -> None:
        self.limits = limits
        self._stall_since_ms: int | None = None
        self._blind_frames = 0

    def reset(self) -> None:
        self._stall_since_ms = None
        self._blind_frames = 0

    def check(self, tel: Telemetry, left_pwm: int, right_pwm: int) -> Veto | None:
        """Return a Veto if this motion must not continue."""
        lim = self.limits
        forward = (left_pwm + right_pwm) / 2.0

        self._update_stall(tel)
        if self._stalled(tel):
            return Veto(
                StopReason.STALL,
                f"motor stall ({tel.cur_l}mA/{tel.cur_r}mA)",
            )

        if forward < 0:
            # Reversing. The forward hazards do not apply -- we must stay free
            # to back out of trouble -- but reversing is not automatically
            # safe: there is a wall behind the robot as often as in front.
            self._blind_frames = 0
            if tel.bump_rear:
                return Veto(StopReason.BUMPER, "rear bumper contact")
            if tel.tof_b != NO_READING and tel.tof_b < lim.obstacle_stop_mm:
                return Veto(StopReason.OBSTACLE, f"obstacle {tel.tof_b}mm behind")
            return None

        if forward == 0:
            # Turning in place. A circular footprint sweeps no new ground, so
            # rotation is always permitted -- it is how the robot escapes.
            self._blind_frames = 0
            return None

        if tel.bump_front:
            side = "left" if tel.bump_left else "right"
            return Veto(StopReason.BUMPER, f"{side} bumper contact")

        if tel.tof_d > lim.cliff_mm:
            return Veto(
                StopReason.CLIFF,
                f"no floor ahead (downward sensor {tel.tof_d}mm)",
            )

        if tel.tof_f == NO_READING:
            self._blind_frames += 1
            if self._blind_frames > lim.max_blind_frames:
                return Veto(
                    StopReason.OBSTACLE,
                    f"front sensor invalid for {self._blind_frames} frames",
                )
            return None

        self._blind_frames = 0
        if tel.tof_f < lim.obstacle_stop_mm:
            return Veto(StopReason.OBSTACLE, f"obstacle {tel.tof_f}mm ahead")

        # Oblique approaches: the front ray can run parallel to a wall the
        # shoulder is about to clip, so the angled sensors get their own veto.
        for side, reading in (("left", tel.tof_l), ("right", tel.tof_r)):
            if reading != NO_READING and reading < lim.side_stop_mm:
                return Veto(
                    StopReason.OBSTACLE, f"obstacle {reading}mm to the {side}"
                )

        return None

    def _update_stall(self, tel: Telemetry) -> None:
        high = max(tel.cur_l, tel.cur_r) >= self.limits.stall_ma
        if not high:
            self._stall_since_ms = None
        elif self._stall_since_ms is None:
            self._stall_since_ms = tel.t_ms

    def _stalled(self, tel: Telemetry) -> bool:
        if self._stall_since_ms is None:
            return False
        return tel.t_ms - self._stall_since_ms >= self.limits.stall_persist_ms
