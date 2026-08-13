from __future__ import annotations

import pytest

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
        Telemetry(1000, 420, 1300, -1, 60, 91.25, 200, 210, 0b10),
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
    assert not Telemetry(0, 0, 0, 0, 0, 0.0, 0, 0, 0b00).bumped
    assert Telemetry(0, 0, 0, 0, 0, 0.0, 0, 0, 0b01).bump_left
    assert Telemetry(0, 0, 0, 0, 0, 0.0, 0, 0, 0b10).bump_right
    both = Telemetry(0, 0, 0, 0, 0, 0.0, 0, 0, 0b11)
    assert both.bump_left and both.bump_right


def test_done_interrupted_flag():
    assert not Done(1, 100, StopReason.COMPLETE).interrupted
    assert Done(1, 100, StopReason.CLIFF).interrupted
