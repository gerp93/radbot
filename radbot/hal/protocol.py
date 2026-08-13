"""The Pi <-> Pico wire protocol.

Line-oriented ASCII, chosen so it can be logged, replayed, faked, and typed by
hand into a serial console. This module is the abstraction boundary of the
whole project: the simulator and the real Pico both speak exactly this, so
every simulated test exercises the same encoder/decoder that will run on the
physical robot.

  Pi -> Pico
    <seq> DRIVE <left:-255..255> <right:-255..255> <max_ms>
    <seq> ARM   <up|down|stop> <max_ms>
    <seq> GRIP  <open|close|stop> <max_ms>
    <seq> TORSO <left|right|stop> <max_ms>
    <seq> STOP
    <seq> PING

  Pico -> Pi
    ACK  <seq>
    DONE <seq> <elapsed_ms> <reason>
    TEL  <t_ms> <tof_f> <tof_l> <tof_r> <tof_b> <tof_d> <heading> <cur_l> <cur_r> <bump>
    ERR  <seq> <message>
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Every motion command carries a mandatory duration cap. The firmware refuses
# unbounded motion, so a hung or crashed Pi cannot leave the motors running.
MAX_COMMAND_MS = 3000
MAX_PWM = 255

TOF_MAX_MM = 2000
"""Usable range of a VL53L1X in room lighting. Anything further reads as this
value, so a max reading means "at least this far", never "clear to infinity"."""


class ProtocolError(ValueError):
    """Malformed or out-of-range line."""


class Verb(str, Enum):
    DRIVE = "DRIVE"
    ARM = "ARM"
    GRIP = "GRIP"
    TORSO = "TORSO"
    STOP = "STOP"
    PING = "PING"


class StopReason(str, Enum):
    COMPLETE = "COMPLETE"
    OBSTACLE = "OBSTACLE"
    CLIFF = "CLIFF"
    STALL = "STALL"
    BUMPER = "BUMPER"
    ESTOP = "ESTOP"
    TIMEOUT = "TIMEOUT"


# Which literal arguments each verb accepts, and how many numeric tails.
_DIRECTIONS: dict[Verb, tuple[str, ...]] = {
    Verb.ARM: ("up", "down", "stop"),
    Verb.GRIP: ("open", "close", "stop"),
    Verb.TORSO: ("left", "right", "stop"),
}


@dataclass(frozen=True)
class Command:
    seq: int
    verb: Verb
    args: tuple[str, ...] = ()

    # -- constructors ----------------------------------------------------
    @staticmethod
    def drive(seq: int, left: int, right: int, max_ms: int) -> "Command":
        return Command(seq, Verb.DRIVE, (str(int(left)), str(int(right)), str(int(max_ms))))

    @staticmethod
    def joint(seq: int, verb: Verb, direction: str, max_ms: int) -> "Command":
        return Command(seq, verb, (direction, str(int(max_ms))))

    @staticmethod
    def stop(seq: int) -> "Command":
        return Command(seq, Verb.STOP)

    @staticmethod
    def ping(seq: int) -> "Command":
        return Command(seq, Verb.PING)

    # -- accessors -------------------------------------------------------
    @property
    def pwm(self) -> tuple[int, int]:
        if self.verb is not Verb.DRIVE:
            raise ProtocolError(f"{self.verb} has no pwm")
        return int(self.args[0]), int(self.args[1])

    @property
    def direction(self) -> str:
        if self.verb not in _DIRECTIONS:
            raise ProtocolError(f"{self.verb} has no direction")
        return self.args[0]

    @property
    def max_ms(self) -> int:
        if self.verb is Verb.DRIVE:
            return int(self.args[2])
        if self.verb in _DIRECTIONS:
            return int(self.args[1])
        return 0

    def encode(self) -> str:
        return " ".join([str(self.seq), self.verb.value, *self.args])


def parse_command(line: str) -> Command:
    """Decode a Pi->Pico line, validating ranges. Raises ProtocolError."""
    parts = line.strip().split()
    if len(parts) < 2:
        raise ProtocolError(f"too few fields: {line!r}")

    try:
        seq = int(parts[0])
    except ValueError as exc:
        raise ProtocolError(f"bad sequence id: {parts[0]!r}") from exc
    if seq < 0:
        raise ProtocolError(f"negative sequence id: {seq}")

    try:
        verb = Verb(parts[1])
    except ValueError as exc:
        raise ProtocolError(f"unknown verb: {parts[1]!r}") from exc

    args = tuple(parts[2:])

    if verb is Verb.DRIVE:
        if len(args) != 3:
            raise ProtocolError(f"DRIVE takes 3 args, got {len(args)}")
        left, right, max_ms = (_int_field(a, name) for a, name in
                               zip(args, ("left", "right", "max_ms")))
        for name, value in (("left", left), ("right", right)):
            if not -MAX_PWM <= value <= MAX_PWM:
                raise ProtocolError(f"{name} pwm out of range: {value}")
        _check_max_ms(max_ms)

    elif verb in _DIRECTIONS:
        if len(args) != 2:
            raise ProtocolError(f"{verb.value} takes 2 args, got {len(args)}")
        if args[0] not in _DIRECTIONS[verb]:
            raise ProtocolError(f"bad {verb.value} direction: {args[0]!r}")
        _check_max_ms(_int_field(args[1], "max_ms"))

    elif args:
        raise ProtocolError(f"{verb.value} takes no args, got {len(args)}")

    return Command(seq, verb, args)


def _int_field(raw: str, name: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise ProtocolError(f"{name} is not an integer: {raw!r}") from exc


def _check_max_ms(max_ms: int) -> None:
    if not 1 <= max_ms <= MAX_COMMAND_MS:
        raise ProtocolError(f"max_ms out of range 1..{MAX_COMMAND_MS}: {max_ms}")


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ack:
    seq: int

    def encode(self) -> str:
        return f"ACK {self.seq}"


@dataclass(frozen=True)
class Done:
    seq: int
    elapsed_ms: int
    reason: StopReason

    def encode(self) -> str:
        return f"DONE {self.seq} {self.elapsed_ms} {self.reason.value}"

    @property
    def interrupted(self) -> bool:
        return self.reason is not StopReason.COMPLETE


BUMP_FRONT_LEFT = 0b0001
BUMP_FRONT_RIGHT = 0b0010
BUMP_REAR_LEFT = 0b0100
BUMP_REAR_RIGHT = 0b1000


@dataclass(frozen=True)
class Telemetry:
    """One sensor frame. Distances in mm, heading in degrees, current in mA.

    A ToF reading of -1 means the sensor did not return a valid measurement
    this frame -- dark or steeply angled surfaces do this constantly on real
    hardware, and callers must cope rather than trusting every frame.

    `tof_b` faces backwards. Reversing is the one motion the forward sensors
    cannot protect, and it is how a robot backs into furniture it has already
    successfully avoided once.
    """

    t_ms: int
    tof_f: int
    tof_l: int
    tof_r: int
    tof_b: int
    tof_d: int
    heading: float
    cur_l: int
    cur_r: int
    bump: int

    def encode(self) -> str:
        return (
            f"TEL {self.t_ms} {self.tof_f} {self.tof_l} {self.tof_r} {self.tof_b} "
            f"{self.tof_d} {self.heading:.2f} {self.cur_l} {self.cur_r} {self.bump}"
        )

    @property
    def bump_front(self) -> bool:
        return bool(self.bump & (BUMP_FRONT_LEFT | BUMP_FRONT_RIGHT))

    @property
    def bump_rear(self) -> bool:
        return bool(self.bump & (BUMP_REAR_LEFT | BUMP_REAR_RIGHT))

    @property
    def bump_left(self) -> bool:
        return bool(self.bump & (BUMP_FRONT_LEFT | BUMP_REAR_LEFT))

    @property
    def bump_right(self) -> bool:
        return bool(self.bump & (BUMP_FRONT_RIGHT | BUMP_REAR_RIGHT))

    @property
    def bumped(self) -> bool:
        return bool(self.bump)


@dataclass(frozen=True)
class Err:
    seq: int
    message: str

    def encode(self) -> str:
        return f"ERR {self.seq} {self.message}"


Response = Ack | Done | Telemetry | Err


def parse_response(line: str) -> Response:
    """Decode a Pico->Pi line. Raises ProtocolError."""
    parts = line.strip().split()
    if not parts:
        raise ProtocolError("empty response")

    kind = parts[0]
    try:
        if kind == "ACK":
            return Ack(int(parts[1]))
        if kind == "DONE":
            return Done(int(parts[1]), int(parts[2]), StopReason(parts[3]))
        if kind == "TEL":
            return Telemetry(
                t_ms=int(parts[1]),
                tof_f=int(parts[2]),
                tof_l=int(parts[3]),
                tof_r=int(parts[4]),
                tof_b=int(parts[5]),
                tof_d=int(parts[6]),
                heading=float(parts[7]),
                cur_l=int(parts[8]),
                cur_r=int(parts[9]),
                bump=int(parts[10]),
            )
        if kind == "ERR":
            return Err(int(parts[1]), " ".join(parts[2:]))
    except (IndexError, ValueError) as exc:
        raise ProtocolError(f"malformed {kind} response: {line!r}") from exc

    raise ProtocolError(f"unknown response kind: {kind!r}")
