"""Time.

Nothing outside `radbot.hal` and `radbot.sim` may import `time` directly --
there is a lint test enforcing it. All timing flows through an injected Clock
so that a 60-second scenario can run in a fraction of a second.
"""

from __future__ import annotations

import time as _time
from abc import ABC, abstractmethod


class Clock(ABC):
    """Monotonic time source."""

    @abstractmethod
    def now(self) -> float:
        """Seconds since an arbitrary epoch. Monotonic."""

    @abstractmethod
    def sleep(self, seconds: float) -> None:
        """Advance time by `seconds`."""

    def now_ms(self) -> int:
        return int(round(self.now() * 1000.0))


class RealClock(Clock):
    """Wall-clock time, for the physical robot."""

    def now(self) -> float:
        return _time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            _time.sleep(seconds)


class SimClock(Clock):
    """Virtual time.

    `speed` controls pacing against the wall clock:
      0.0  -> as fast as the CPU allows (tests, batch evals)
      1.0  -> realtime (watching it in the UI)
      10.0 -> ten times realtime
    """

    def __init__(self, start: float = 0.0, speed: float = 0.0) -> None:
        self._t = float(start)
        self.speed = float(speed)

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        """Move virtual time forward, pacing against wall clock if asked."""
        if seconds <= 0:
            return
        self._t += seconds
        if self.speed > 0:
            _time.sleep(seconds / self.speed)
