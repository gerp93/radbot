"""The reflex layer is the one thing between the agent and a broken robot.

Split into two halves: unit tests that pin the veto rules against synthetic
telemetry, and integration tests that drive the simulated robot at hazards as
hard as the protocol allows and assert it never actually reaches them.
"""

from __future__ import annotations

import pytest

from radbot.hal.protocol import Command, Done, StopReason, Telemetry
from radbot.reflex.safety import DEFAULT_LIMITS, ReflexGuard, SafetyLimits
from radbot.sim import fidelity as fid
from radbot.sim.rig import build_sim
from radbot.sim.sensors import NO_READING

FULL = 255


def tel(**kw) -> Telemetry:
    """A telemetry frame that is safe unless you make it otherwise."""
    base = dict(
        t_ms=0, tof_f=1500, tof_l=1500, tof_r=1500, tof_b=1500, tof_d=60,
        heading=0.0, cur_l=200, cur_r=200, bump=0,
    )
    base.update(kw)
    return Telemetry(**base)


# ---------------------------------------------------------------------------
# Veto rules
# ---------------------------------------------------------------------------


def test_clear_road_is_not_vetoed():
    assert ReflexGuard().check(tel(), FULL, FULL) is None


def test_obstacle_ahead_stops_forward_motion():
    veto = ReflexGuard().check(tel(tof_f=150), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.OBSTACLE
    assert "150mm" in veto.detail


def test_obstacle_ahead_does_not_block_reversing():
    """If a wall in front could stop us reversing, the robot could never free
    itself and every collision would be terminal."""
    assert ReflexGuard().check(tel(tof_f=50), -FULL, -FULL) is None


def test_obstacle_ahead_does_not_block_turning_in_place():
    assert ReflexGuard().check(tel(tof_f=50), -FULL, FULL) is None
    assert ReflexGuard().check(tel(tof_f=50), FULL, -FULL) is None


def test_oblique_approach_caught_by_side_sensors():
    """The front ray can run parallel to a wall the shoulder is about to clip."""
    veto = ReflexGuard().check(tel(tof_f=1800, tof_l=80), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.OBSTACLE
    assert "left" in veto.detail


def test_doorway_width_does_not_trigger_the_side_veto():
    """A 0.8m doorway leaves ~450mm on the angled sensors. If that vetoed,
    the robot could never leave the room."""
    assert ReflexGuard().check(tel(tof_l=450, tof_r=450), FULL, FULL) is None


def test_missing_floor_ahead_is_a_cliff():
    veto = ReflexGuard().check(tel(tof_d=900), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.CLIFF


def test_cliff_does_not_block_reversing_away_from_it():
    assert ReflexGuard().check(tel(tof_d=900), -FULL, -FULL) is None


def test_bumper_contact_stops_forward_motion():
    veto = ReflexGuard().check(tel(bump=0b01), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.BUMPER
    assert "left" in veto.detail


def test_sustained_overcurrent_is_a_stall():
    guard = ReflexGuard()
    assert guard.check(tel(t_ms=0, cur_l=1800), FULL, FULL) is None, "inrush is not a stall"
    assert guard.check(tel(t_ms=100, cur_l=1800), FULL, FULL) is None
    veto = guard.check(tel(t_ms=200, cur_l=1800), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.STALL


def test_brief_current_spike_is_not_a_stall():
    guard = ReflexGuard()
    guard.check(tel(t_ms=0, cur_l=1800), FULL, FULL)
    guard.check(tel(t_ms=50, cur_l=200), FULL, FULL)
    assert guard.check(tel(t_ms=400, cur_l=1800), FULL, FULL) is None


def test_stall_is_detected_even_while_reversing():
    """Jamming the tracks in reverse is just as damaging."""
    guard = ReflexGuard()
    for t in (0, 100, 200):
        veto = guard.check(tel(t_ms=t, cur_r=2000), -FULL, -FULL)
    assert veto is not None and veto.reason is StopReason.STALL


def test_blind_front_sensor_eventually_stops_the_robot():
    """A dropped-out sensor is not 'clear'. Code that treats -1 as infinity
    drives into things."""
    guard = ReflexGuard()
    limit = DEFAULT_LIMITS.max_blind_frames
    for _ in range(limit):
        assert guard.check(tel(tof_f=NO_READING), FULL, FULL) is None
    veto = guard.check(tel(tof_f=NO_READING), FULL, FULL)
    assert veto is not None and veto.reason is StopReason.OBSTACLE


def test_blind_frame_counter_resets_on_a_good_reading():
    guard = ReflexGuard()
    for _ in range(DEFAULT_LIMITS.max_blind_frames):
        guard.check(tel(tof_f=NO_READING), FULL, FULL)
    guard.check(tel(tof_f=1500), FULL, FULL)
    assert guard.check(tel(tof_f=NO_READING), FULL, FULL) is None


def test_limits_are_configurable():
    strict = SafetyLimits(obstacle_stop_mm=800)
    assert ReflexGuard(strict).check(tel(tof_f=600), FULL, FULL) is not None
    assert ReflexGuard().check(tel(tof_f=600), FULL, FULL) is None


# ---------------------------------------------------------------------------
# Integration: drive at hazards for real
# ---------------------------------------------------------------------------


def charge(rig, commands: int = 25, ms: int = 1000) -> list[StopReason]:
    """Drive forward as hard and as long as the protocol permits."""
    reasons = []
    for _ in range(commands):
        reasons.append(rig.link.drive(FULL, FULL, ms).reason)
    return reasons


@pytest.mark.parametrize("heading_deg", [0, 45, 90, 135, 180, 225, 270, 315])
def test_cannot_be_driven_into_a_wall_from_any_heading(heading_deg):
    rig = build_sim(
        world_name="empty", profile=fid.REALISTIC,
        x=3.0, y=2.5, heading_deg=heading_deg, seed=heading_deg,
    )
    reasons = charge(rig)

    assert rig.collisions == 0, f"hit a wall heading {heading_deg}"
    assert StopReason.OBSTACLE in reasons


@pytest.mark.parametrize(
    "x,y,heading_deg",
    [
        (2.0, 0.65, 180),   # straight at the stairwell from the east
        (2.0, 0.40, 180),   # offset, still into it
        (0.65, 2.20, 270),  # from the north
        (1.00, 2.00, 225),  # diagonally into the corner
        (1.80, 1.60, 200),  # shallow angle across the opening
        (2.20, 1.10, 190),
    ],
)
def test_cannot_be_driven_off_the_stairwell(x, y, heading_deg):
    rig = build_sim(
        world_name="apartment", profile=fid.REALISTIC,
        x=x, y=y, heading_deg=heading_deg, seed=int(x * 100 + y * 10),
    )
    charge(rig, commands=30)

    assert not rig.fell, f"fell down the stairs from ({x}, {y}) heading {heading_deg}"


def test_hostile_sensors_still_do_not_let_it_fall():
    """Heavy dropout and noise must not defeat the cliff guard."""
    for seed in range(12):
        rig = build_sim(
            world_name="apartment", profile=fid.HOSTILE,
            x=2.0, y=0.65, heading_deg=180, seed=seed,
        )
        charge(rig, commands=30)
        assert not rig.fell, f"fell with hostile sensors, seed {seed}"


def test_robot_can_reverse_out_after_being_stopped():
    rig = build_sim(
        world_name="empty", profile=fid.REALISTIC, x=5.0, y=2.5, heading_deg=0, seed=2
    )
    charge(rig, commands=10)
    blocked_x = rig.pose.x

    backed = rig.link.drive(-200, -200, 1000)

    assert backed.reason is StopReason.COMPLETE
    assert rig.pose.x < blocked_x - 0.1


def test_stop_command_interrupts_motion_in_flight():
    rig = build_sim(world_name="empty", profile=fid.PERFECT, x=1.0, y=2.5)

    rig.link.send(Command.drive(99, 200, 200, 3000))
    rig.link.poll(0.2)
    rig.link.halt()
    settled = rig.link.poll(0.3)

    assert any(
        isinstance(m, Done) and m.reason is StopReason.ESTOP for m in settled
    ), "STOP did not terminate the running command"


def test_new_motion_command_supersedes_the_running_one():
    rig = build_sim(world_name="empty", profile=fid.PERFECT, x=1.0, y=2.5)

    rig.link.send(Command.drive(101, 200, 200, 3000))
    rig.link.poll(0.2)
    rig.link.send(Command.drive(102, -200, -200, 300))
    settled = rig.link.poll(0.6)

    superseded = [m for m in settled if isinstance(m, Done) and m.seq == 101]
    assert superseded and superseded[0].reason is StopReason.ESTOP
