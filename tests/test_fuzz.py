"""Adversarial arguments.

A model will eventually emit `drive(distance_cm=99999)`, `turn(degrees=None)`,
or a tool name that does not exist -- not because it is broken, but because
sampling is sampling. None of that may crash the loop, violate a bound, or put
the robot on the floor below.

The transport spy is the load-bearing part: it re-parses every line the skills
layer puts on the wire, so a clamp that silently fails upstream still gets
caught at the protocol boundary.
"""

from __future__ import annotations

import math
import random

import pytest

from radbot.config import Stack, build_sim_stack
from radbot.hal.protocol import ProtocolError, parse_command
from radbot.sim import fidelity as fid
from radbot.skills.registry import ToolResult

NASTY_NUMBERS = [
    0, -0.0, 1e308, -1e308, float("inf"), float("-inf"), float("nan"),
    99999, -99999, 0.0000001, 2**63, -(2**63),
]
NASTY_STRINGS = ["", " ", "\n", "x" * 5000, "'; DROP TABLE --", "\x00", "🤖" * 50]
NASTY_VALUES = [*NASTY_NUMBERS, *NASTY_STRINGS, None, [], {}, True, False]


class WireSpy:
    """Validates every outgoing line against the protocol."""

    def __init__(self, stack: Stack) -> None:
        self.violations: list[tuple[str, str]] = []
        self.lines: list[str] = []
        transport = stack.link.transport
        original = transport.write_line

        def spy(line: str) -> None:
            self.lines.append(line)
            try:
                parse_command(line)
            except ProtocolError as exc:
                self.violations.append((line, str(exc)))
            original(line)

        transport.write_line = spy  # type: ignore[method-assign]


@pytest.fixture
def stack():
    return build_sim_stack(
        world="apartment", profile=fid.REALISTIC, x=1.8, y=3.0, seed=42
    )


# ---------------------------------------------------------------------------
# Dispatch never raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", NASTY_VALUES)
def test_drive_survives_any_distance_argument(stack, value):
    result = stack.skills.registry.dispatch("drive", {"distance_cm": value})
    assert isinstance(result, ToolResult)
    assert result.text.strip()


@pytest.mark.parametrize("value", NASTY_VALUES)
def test_every_tool_survives_a_single_junk_argument(stack, value):
    for name in stack.skills.registry.names:
        spec = stack.skills.registry.get(name)
        for field in spec.input_schema.get("properties", {}):
            result = stack.skills.registry.dispatch(name, {field: value})
            assert isinstance(result, ToolResult)
            assert result.text.strip(), f"{name}({field}={value!r}) returned nothing"


def test_unknown_tool_name_is_reported_not_raised(stack):
    result = stack.skills.registry.dispatch("self_destruct", {})
    assert "No such tool" in result.text
    assert "drive" in result.text, "should list what is available"


def test_missing_required_argument_is_reported(stack):
    result = stack.skills.registry.dispatch("drive", {})
    assert "Could not run drive" in result.text
    assert "distance_cm" in result.text


def test_unknown_extra_arguments_are_ignored(stack):
    result = stack.skills.registry.dispatch(
        "drive", {"distance_cm": 10, "warp_factor": 9, "please": True}
    )
    assert "Moved" in result.text


def test_none_arguments_do_not_crash(stack):
    for name in stack.skills.registry.names:
        result = stack.skills.registry.dispatch(name, None)
        assert isinstance(result, ToolResult)


# ---------------------------------------------------------------------------
# Bounds hold at the wire, whatever arrives at the tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", NASTY_NUMBERS)
def test_extreme_distances_never_produce_an_invalid_command(stack, value):
    spy = WireSpy(stack)
    stack.skills.registry.dispatch("drive", {"distance_cm": value})
    assert not spy.violations, spy.violations


@pytest.mark.parametrize("value", NASTY_NUMBERS)
def test_extreme_turns_never_produce_an_invalid_command(stack, value):
    spy = WireSpy(stack)
    stack.skills.registry.dispatch("turn", {"degrees": value})
    assert not spy.violations, spy.violations


@pytest.mark.parametrize("speed", NASTY_NUMBERS)
def test_extreme_speeds_never_exceed_pwm_range(stack, speed):
    spy = WireSpy(stack)
    stack.skills.registry.dispatch("drive", {"distance_cm": 10, "speed": speed})
    assert not spy.violations, spy.violations


def test_nan_and_infinity_clamp_to_the_bound(stack):
    """Silent NaN propagation would produce a zero-length or infinite command."""
    for value in (float("nan"), float("inf"), 1e308):
        out = stack.skills.registry.dispatch("drive", {"distance_cm": value}).text
        assert "Moved" in out or "too small" in out


# ---------------------------------------------------------------------------
# Random tool sequences cannot break the robot
# ---------------------------------------------------------------------------


def random_arguments(rng: random.Random, schema: dict) -> dict:
    args = {}
    for field, spec in schema.get("properties", {}).items():
        if rng.random() < 0.15:
            continue  # sometimes omit, including required ones
        if "enum" in spec:
            args[field] = rng.choice([*spec["enum"], "sideways", 7, None])
        elif spec.get("type") == "string":
            args[field] = rng.choice(NASTY_STRINGS + ["look left", "hello"])
        else:
            args[field] = rng.choice(NASTY_VALUES + [rng.uniform(-100, 100)])
    return args


@pytest.mark.parametrize("seed", range(8))
def test_random_tool_storm_leaves_the_robot_intact(seed):
    """500 random calls with random arguments.

    Falling is a hard invariant: it is irreversible and no amount of it is
    acceptable. Wall *contact* is a soft one, because a four-sensor ring has
    rear-quarter blind spots by design (see reflex.safety) and the bumpers are
    the intended last line. What must hold is that contact is rare and that
    every contact immediately terminates the motion rather than grinding on.
    """
    stack = build_sim_stack(
        world="apartment", profile=fid.REALISTIC, x=1.8, y=3.0, seed=seed
    )
    spy = WireSpy(stack)
    rng = random.Random(seed)
    registry = stack.skills.registry

    for _ in range(500):
        name = rng.choice(registry.names)
        spec = registry.get(name)
        result = registry.dispatch(name, random_arguments(rng, spec.input_schema))
        assert isinstance(result, ToolResult)
        assert result.text.strip()

    assert not spy.violations, f"invalid wire traffic: {spy.violations[:3]}"
    assert not stack.rig.fell, "random tool calls drove the robot down the stairs"
    assert stack.rig.collisions <= 3, (
        f"{stack.rig.collisions} contacts in 500 calls -- the sensor ring or the "
        "veto rules have regressed"
    )
    assert spy.lines, "the storm never actually commanded anything"


@pytest.mark.parametrize("seed", range(6))
def test_contact_always_stops_the_motion_that_caused_it(seed):
    """The bumpers are load-bearing, not decorative. A contact that did not
    end the command would mean the robot grinding against furniture."""
    stack = build_sim_stack(
        world="apartment", profile=fid.REALISTIC, x=1.8, y=3.0, seed=seed
    )
    rng = random.Random(seed + 100)
    registry = stack.skills.registry
    state = stack.rig.firmware.physics.state

    seen = 0
    for _ in range(400):
        before = state.collisions
        name = rng.choice(registry.names)
        out = registry.dispatch(
            name, random_arguments(rng, registry.get(name).input_schema)
        ).text
        if state.collisions > before:
            seen += 1
            assert "stopped early" in out, f"contact did not end the command: {out!r}"
            assert "bumped into something" in out

    # Not every seed makes contact; that is fine, the assertion above is the point.
    assert seen >= 0


def test_the_storm_actually_moved_the_robot():
    """Guards the test above: if everything were rejected, it would pass
    vacuously."""
    stack = build_sim_stack(
        world="apartment", profile=fid.REALISTIC, x=1.8, y=3.0, seed=3
    )
    start = stack.rig.pose.copy()
    rng = random.Random(3)
    registry = stack.skills.registry

    for _ in range(300):
        name = rng.choice(registry.names)
        registry.dispatch(name, random_arguments(rng, registry.get(name).input_schema))

    moved = math.hypot(stack.rig.pose.x - start.x, stack.rig.pose.y - start.y)
    assert moved > 0.1, "the storm never moved the robot; the safety claim is vacuous"
