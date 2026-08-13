"""Byte-level links to the Pico -- simulated or real.

`SimTransport` advances the simulator lazily, driven by the consumer's demand
for data: when the Pi-side code blocks waiting for a line, the simulator runs
its control loop until there is one. That keeps the simulator honest about
ordering without needing a background thread, and it is what lets a scenario
run at 1x for the UI and at unbounded speed for a test using the same code.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque

from radbot.hal.clock import Clock, SimClock
from radbot.sim.firmware import TICK_S, SimFirmware


class Transport(ABC):
    @abstractmethod
    def write_line(self, line: str) -> None: ...

    @abstractmethod
    def read_line(self, timeout: float) -> str | None:
        """Next line, or None if `timeout` seconds elapse first."""

    def close(self) -> None:
        return None


class SimTransport(Transport):
    def __init__(self, firmware: SimFirmware, clock: SimClock) -> None:
        self.firmware = firmware
        self.clock = clock
        self._buffer: deque[str] = deque()

    def write_line(self, line: str) -> None:
        self.firmware.feed(line)

    def read_line(self, timeout: float) -> str | None:
        deadline = self.clock.now() + timeout
        while True:
            if self._buffer:
                return self._buffer.popleft()
            self._buffer.extend(self.firmware.drain())
            if self._buffer:
                continue
            if self.clock.now() >= deadline:
                return None
            self.firmware.step(TICK_S)
            self.clock.advance(TICK_S)


class SerialTransport(Transport):
    """Real hardware. Imported lazily so a desktop install needs no pyserial."""

    def __init__(self, port: str, baud: int = 115200, clock: Clock | None = None) -> None:
        import serial  # noqa: PLC0415 -- optional hardware dependency

        self._serial = serial.Serial(port, baud, timeout=0.01)
        self._pending = b""

    def write_line(self, line: str) -> None:
        self._serial.write(line.encode("ascii") + b"\n")

    def read_line(self, timeout: float) -> str | None:
        deadline = time.monotonic() + timeout
        while True:
            if b"\n" in self._pending:
                raw, self._pending = self._pending.split(b"\n", 1)
                return raw.decode("ascii", errors="replace").strip()
            chunk = self._serial.read(256)
            if chunk:
                self._pending += chunk
            elif time.monotonic() >= deadline:
                return None

    def close(self) -> None:
        self._serial.close()
