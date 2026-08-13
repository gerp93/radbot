"""Shared state and formatting for every skill.

The formatting helpers matter more than they look. A tool's return string is
the only thing the model learns from an action, so "front 85cm, left 2m+,
right unknown" is a deliberate vocabulary: real numbers where we have them,
"2m+" where the sensor saturated, and "unknown" where it dropped out. Printing
a saturated reading as `2000` would teach the model that 2 metres of clearance
is a measurement rather than a floor.
"""

from __future__ import annotations

from radbot.hal.clock import Clock
from radbot.hal.link import RobotLink
from radbot.hal.protocol import TOF_MAX_MM, StopReason, Telemetry
from radbot.io.camera import VisionSource
from radbot.io.tts import TextToSpeech
from radbot.sim.sensors import NO_READING

STOP_PHRASES = {
    StopReason.COMPLETE: "finished",
    StopReason.OBSTACLE: "something is in the way",
    StopReason.CLIFF: "there is no floor ahead",
    StopReason.BUMPER: "bumped into something",
    StopReason.STALL: "a motor stalled",
    StopReason.ESTOP: "an emergency stop",
    StopReason.TIMEOUT: "the command timed out",
}


class SkillBase:
    def __init__(
        self,
        link: RobotLink,
        vision: VisionSource,
        tts: TextToSpeech,
        clock: Clock,
    ) -> None:
        self.link = link
        self.vision = vision
        self.tts = tts
        self.clock = clock

    # -- helpers ---------------------------------------------------------
    def _telemetry(self) -> Telemetry:
        return self.link.refresh()

    def _sensor_phrase(self, tel: Telemetry | None = None) -> str:
        tel = tel or self._telemetry()
        return (
            f"front {fmt_mm(tel.tof_f)}, "
            f"left {fmt_mm(tel.tof_l)}, "
            f"right {fmt_mm(tel.tof_r)}, "
            f"behind {fmt_mm(tel.tof_b)}"
        )

    def _heading(self) -> float:
        return self._telemetry().heading


def fmt_mm(mm: int) -> str:
    if mm == NO_READING:
        return "unknown"
    if mm >= TOF_MAX_MM:
        return "2m+"
    if mm < 100:
        return f"{mm}mm"
    return f"{mm / 10:.0f}cm"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def cap_note(asked: float, used: float, unit: str) -> str:
    """The phrase that tells the model it asked for more than it can have."""
    if abs(asked - used) < 1e-6:
        return ""
    return f" (capped from {asked:g}{unit})"


def wrap_deg(degrees: float) -> float:
    """Normalise to (-180, 180]."""
    return (degrees + 180.0) % 360.0 - 180.0
