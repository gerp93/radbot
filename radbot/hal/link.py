"""RobotLink -- the single object everything above the HAL talks to.

Identical in simulation and on hardware. Everything above this line (skills,
agent, voice, UI) cannot tell the difference, which is the entire point of the
design.
"""

from __future__ import annotations

from radbot.hal.clock import Clock
from radbot.hal.protocol import (
    Ack,
    Command,
    Done,
    Err,
    ProtocolError,
    StopReason,
    Telemetry,
    Verb,
    parse_response,
)
from radbot.hal.transport import Transport


class LinkTimeout(RuntimeError):
    """The firmware did not answer. On hardware this means a dead Pico."""


class RobotLink:
    def __init__(self, transport: Transport, clock: Clock) -> None:
        self.transport = transport
        self.clock = clock
        self._seq = 0
        self.telemetry: Telemetry | None = None
        self.errors: list[Err] = []

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    # -- primitives ------------------------------------------------------
    def send(self, cmd: Command) -> int:
        self.transport.write_line(cmd.encode())
        return cmd.seq

    def poll(self, timeout: float = 0.0) -> list[object]:
        """Drain whatever is available, updating cached telemetry."""
        seen: list[object] = []
        while True:
            line = self.transport.read_line(timeout)
            if line is None:
                return seen
            msg = self._ingest(line)
            if msg is not None:
                seen.append(msg)
            timeout = 0.0

    def _ingest(self, line: str) -> object | None:
        try:
            msg = parse_response(line)
        except ProtocolError:
            # A garbled line on a real serial link is normal; drop it.
            return None
        if isinstance(msg, Telemetry):
            self.telemetry = msg
        elif isinstance(msg, Err):
            self.errors.append(msg)
        return msg

    def execute(self, cmd: Command, timeout: float = 5.0) -> Done:
        """Send a command and block until its DONE. Telemetry is absorbed."""
        self.send(cmd)
        deadline = self.clock.now() + timeout
        while self.clock.now() < deadline:
            line = self.transport.read_line(max(0.0, deadline - self.clock.now()))
            if line is None:
                break
            msg = self._ingest(line)
            if isinstance(msg, Done) and msg.seq == cmd.seq:
                return msg
        raise LinkTimeout(f"no DONE for seq {cmd.seq} ({cmd.encode()!r})")

    # -- convenience -----------------------------------------------------
    def drive(self, left: int, right: int, ms: int, timeout: float = 5.0) -> Done:
        return self.execute(Command.drive(self._next_seq(), left, right, ms), timeout)

    def joint(self, verb: Verb, direction: str, ms: int, timeout: float = 5.0) -> Done:
        return self.execute(Command.joint(self._next_seq(), verb, direction, ms), timeout)

    def halt(self) -> None:
        """Immediate all-stop. Fire and forget -- never blocks."""
        self.send(Command.stop(self._next_seq()))

    def refresh(self, timeout: float = 0.2) -> Telemetry:
        """Latest sensor frame, waiting briefly for a fresh one."""
        self.poll(timeout)
        if self.telemetry is None:
            raise LinkTimeout("no telemetry received")
        return self.telemetry


__all__ = ["RobotLink", "LinkTimeout", "StopReason", "Ack", "Done", "Err"]
