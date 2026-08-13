from __future__ import annotations

import pytest

from radbot.hal.protocol import (
    BUMP_FRONT_LEFT,
    BUMP_FRONT_RIGHT,
    BUMP_REAR_LEFT,
    BUMP_REAR_RIGHT,
    Ack,
    Command,
    Done,
    Err,
    ProtocolError,
    StopReason,
    Telemetry,
    Verb,
    parse_command,
    parse_response,
)


@pytest.mark.parametrize(
    "cmd",
    [
        Command.drive(1, 200, -200, 500),
        Command.drive(2, 0, 0, 1),
        Command.drive(3, -255, 255, 3000),
        Command.joint(4, Verb.ARM, "up", 400),
        Command.joint(5, Verb.GRIP, "close", 250),
        Command.joint(6, Verb.TORSO, "left", 900),
        Command.stop(7),
        Command.ping(8),
    ],
)
def test_command_round_trip(cmd):
    assert parse_command(cmd.encode()) == cmd


@pytest.mark.parametrize(
    "resp",
    [
        Ack(3),
        Done(4, 812, StopReason.OBSTACLE),
        Done(5, 0, StopReason.ESTOP),
        Telemetry(1000, 420, 1300, -1, 850, 60, 91.25, 200, 210, 0b0010),
        Err(6, "max_ms out of range"),
    ],
)
def test_response_round_trip(resp):
    assert parse_response(resp.encode()) == resp


@pytest.mark.parametrize(
    "line",
    [
        "",
        "DRIVE 100 100 500",           # no sequence id
        "1 WALK 100 100 500",          # unknown verb
        "1 DRIVE 100 100",             # too few args
        "1 DRIVE 100 100 500 extra",   # too many args
        "1 DRIVE 300 100 500",         # pwm over range
        "1 DRIVE -300 100 500",
        "1 DRIVE 100 100 99999",       # duration over cap
        "1 DRIVE 100 100 0",           # duration under floor
        "1 DRIVE a b c",               # non-numeric
        "1 ARM sideways 400",          # bad direction
        "1 ARM up",                    # missing duration
        "1 STOP 400",                  # takes no args
        "-1 PING",                     # negative sequence
    ],
)
def test_malformed_commands_rejected(line):
    with pytest.raises(ProtocolError):
        parse_command(line)


@pytest.mark.parametrize(
    "line",
    ["", "WAT 1", "DONE 1 2 SIDEWAYS", "DONE 1", "TEL 1 2 3", "ACK notanint"],
)
def test_malformed_responses_rejected(line):
    with pytest.raises(ProtocolError):
        parse_response(line)


def test_unbounded_motion_is_unrepresentable():
    """The firmware refuses motion without a duration cap, so a hung Pi
    cannot leave the motors running."""
    with pytest.raises(ProtocolError):
        parse_command("1 DRIVE 255 255 0")


def test_telemetry_bump_decoding():
    def t(mask):
        return Telemetry(0, 0, 0, 0, 0, 0, 0.0, 0, 0, mask)

    assert not t(0).bumped
    assert t(BUMP_FRONT_LEFT).bump_front and t(BUMP_FRONT_LEFT).bump_left
    assert t(BUMP_FRONT_RIGHT).bump_front and t(BUMP_FRONT_RIGHT).bump_right
    assert t(BUMP_REAR_LEFT).bump_rear and t(BUMP_REAR_LEFT).bump_left
    assert t(BUMP_REAR_RIGHT).bump_rear and t(BUMP_REAR_RIGHT).bump_right
    # Fore and aft must stay distinguishable, or a contact would veto every
    # direction and the robot could never free itself.
    assert not t(BUMP_FRONT_LEFT).bump_rear
    assert not t(BUMP_REAR_LEFT).bump_front


def test_done_interrupted_flag():
    assert not Done(1, 100, StopReason.COMPLETE).interrupted
    assert Done(1, 100, StopReason.CLIFF).interrupted
