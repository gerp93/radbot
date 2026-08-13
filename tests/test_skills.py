"""Skills, and the three invariants that make them safe to hand to a model.

The snapshot assertions here look fussy, but a tool's return string is the
prompt for the model's next decision. A sloppy edit that drops the distance
readings, or reports a capped value as if it were honoured, degrades the
agent's behaviour with nothing else in the suite failing.
"""

from __future__ import annotations

import math

import pytest

from radbot.config import build_sim_stack
from radbot.sim import fidelity as fid
from radbot.skills.motion import MAX_DRIVE_CM


@pytest.fixture
def stack():
    return build_sim_stack(
        world="empty", profile=fid.PERFECT, x=3.0, y=2.5, heading_deg=0
    )


# ---------------------------------------------------------------------------
# Invariant 1: bounded -- and the cap is reported, not hidden
# ---------------------------------------------------------------------------


def test_drive_clamps_and_says_so(stack):
    out = stack.skills.drive(distance_cm=500)
    assert "capped from 500cm" in out
    assert "30cm" in out


def test_drive_clamps_negative(stack):
    out = stack.skills.drive(distance_cm=-999)
    assert "capped from -999cm" in out
    assert "backward" in out


def test_drive_within_range_reports_no_cap(stack):
    out = stack.skills.drive(distance_cm=20)
    assert "capped" not in out


def test_turn_clamps_beyond_half_a_circle(stack):
    out = stack.skills.turn(degrees=900)
    assert "capped from 900 degrees" in out


def test_tiny_moves_are_refused_not_attempted(stack):
    assert "too small" in stack.skills.drive(distance_cm=0.1)
    assert "too small" in stack.skills.turn(degrees=0.5)


def test_wait_is_capped(stack):
    out = stack.skills.wait(seconds=600)
    assert "capped from 600s" in out


def test_speed_out_of_range_is_clamped_not_rejected(stack):
    # 9.0 would be 2295 PWM; the protocol would reject it outright.
    out = stack.skills.drive(distance_cm=10, speed=9.0)
    assert "Moved" in out


# ---------------------------------------------------------------------------
# Invariant 2: vetoable -- the reflex layer wins, and the model is told why
# ---------------------------------------------------------------------------


def test_drive_into_a_wall_reports_the_stop_and_the_shortfall():
    stack = build_sim_stack(
        world="empty", profile=fid.PERFECT, x=5.5, y=2.5, heading_deg=0
    )
    out = stack.skills.drive(distance_cm=30)

    assert "of 30cm" in out, "must report asked-for distance alongside actual"
    assert "stopped early" in out
    assert "something is in the way" in out
    assert stack.rig.collisions == 0


def test_drive_at_a_cliff_reports_the_drop():
    # Stairwell edge is at x=1.1; the downward probe sits 14cm ahead of centre,
    # so from x=1.45 a full 30cm move would put the probe over the void.
    stack = build_sim_stack(
        world="apartment", profile=fid.PERFECT, x=1.45, y=0.65, heading_deg=180
    )
    out = stack.skills.drive(distance_cm=30)

    assert "no floor ahead" in out
    assert "of 30cm" in out, "must report how far it got before stopping"
    assert not stack.rig.fell


def test_reversing_still_works_after_being_blocked():
    stack = build_sim_stack(
        world="empty", profile=fid.PERFECT, x=5.5, y=2.5, heading_deg=0
    )
    stack.skills.drive(distance_cm=30)
    out = stack.skills.drive(distance_cm=-20)

    assert "stopped early" not in out
    assert "backward" in out


# ---------------------------------------------------------------------------
# Invariant 3: self-describing returns
# ---------------------------------------------------------------------------


def test_every_motion_return_includes_fresh_sensor_state(stack):
    for out in (
        stack.skills.drive(distance_cm=10),
        stack.skills.turn(degrees=30),
        stack.skills.wait(seconds=0.5),
    ):
        assert "front " in out, f"no sensor readings in: {out!r}"


def test_saturated_and_dropped_readings_are_not_printed_as_numbers(stack):
    out = stack.skills.scan()
    assert "2000" not in out, "a saturated reading must not look like a measurement"


def test_scan_reports_heading_distances_and_floor(stack):
    out = stack.skills.scan()
    assert "Facing" in out
    assert "Distances:" in out
    assert "Floor is normal ahead." in out


def test_scan_announces_a_drop_off():
    stack = build_sim_stack(
        world="apartment", profile=fid.PERFECT, x=1.2, y=0.65, heading_deg=180
    )
    assert "drop-off" in stack.skills.scan()


def test_check_clearance_classifies_each_direction():
    stack = build_sim_stack(
        world="empty", profile=fid.PERFECT, x=5.5, y=2.5, heading_deg=0
    )
    out = stack.skills.check_clearance()
    assert "ahead: blocked" in out or "ahead: tight" in out
    assert "left:" in out and "right:" in out


def test_turn_reports_actual_rotation_not_requested():
    """Under realistic fidelity the achieved turn differs from the request,
    and the model must be told the real number."""
    stack = build_sim_stack(
        world="empty", profile=fid.REALISTIC, x=3.0, y=2.5, heading_deg=0, seed=5
    )
    out = stack.skills.turn(degrees=90)
    assert "asked for 90" in out
    assert "Now facing" in out


def test_say_routes_through_tts(stack):
    assert stack.skills.say(text="Hello, I am RAD.") == "Spoken."
    assert stack.tts.spoken == ["Hello, I am RAD."]


def test_empty_speech_makes_no_sound(stack):
    stack.skills.say(text="   ")
    assert stack.tts.spoken == []


def test_look_describes_the_scene():
    stack = build_sim_stack(
        world="apartment", profile=fid.PERFECT, x=4.0, y=1.0, heading_deg=0
    )
    result = stack.skills.look(question="what do you see?")
    assert "red ball" in result.text, result.text


def test_look_does_not_see_through_walls():
    """The red ball is at (5.2, 1.0), behind the hall/living-room partition."""
    stack = build_sim_stack(
        world="apartment", profile=fid.PERFECT, x=1.5, y=1.0, heading_deg=0
    )
    assert "red ball" not in stack.skills.look().text


def test_arms_and_grip_report_completion(stack):
    assert "arms up" in stack.skills.arms(direction="up")
    assert "grippers close" in stack.skills.grip(action="close")
    assert "torso" in stack.skills.torso(direction="left", degrees=45).lower()


def test_arms_actually_move_the_simulated_joint(stack):
    stack.skills.arms(direction="up")
    assert stack.rig.firmware.physics.state.arm > 0.5
    stack.skills.arms(direction="down")
    assert stack.rig.firmware.physics.state.arm < 0.5


# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------


def test_registry_exposes_every_skill(stack):
    assert set(stack.skills.registry.names) == {
        "arms", "check_clearance", "drive", "grip",
        "look", "say", "scan", "torso", "turn", "wait",
    }


def test_schemas_are_valid_anthropic_tool_definitions(stack):
    for schema in stack.skills.registry.schemas():
        assert set(schema) == {"name", "description", "input_schema"}
        assert schema["description"].strip(), f"{schema['name']} has no description"
        assert schema["input_schema"]["type"] == "object"
        assert "title" not in schema["input_schema"]


def test_advertised_schema_keeps_the_bounds_the_model_needs(stack):
    drive = next(s for s in stack.skills.registry.schemas() if s["name"] == "drive")
    distance = drive["input_schema"]["properties"]["distance_cm"]
    assert distance["minimum"] == -MAX_DRIVE_CM
    assert distance["maximum"] == MAX_DRIVE_CM
    assert distance["description"]


def test_literal_arguments_become_enums(stack):
    arms = next(s for s in stack.skills.registry.schemas() if s["name"] == "arms")
    assert arms["input_schema"]["properties"]["direction"]["enum"] == ["up", "down"]


def test_required_and_optional_arguments_are_distinguished(stack):
    schemas = {s["name"]: s for s in stack.skills.registry.schemas()}
    assert schemas["drive"]["input_schema"]["required"] == ["distance_cm"]
    assert "speed" not in schemas["drive"]["input_schema"].get("required", [])
    assert not schemas["scan"]["input_schema"].get("required")


def test_schema_order_is_stable_for_prompt_caching(stack):
    first = [s["name"] for s in stack.skills.registry.schemas()]
    second = [s["name"] for s in stack.skills.registry.schemas()]
    assert first == second == sorted(first)
