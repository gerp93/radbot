"""Raycasting against known geometry, and sensor degradation."""

from __future__ import annotations

import math

import pytest

from radbot.sim import fidelity as fid
from radbot.sim.physics import ROBOT_RADIUS_M
from radbot.sim.rig import build_sim
from radbot.sim.sensors import NO_READING, TOF_MOUNTS


def test_front_range_measures_from_the_shell_not_the_centre():
    # Empty world is 6x5. Facing east from x=4.6 leaves 1.4m to the east wall,
    # less the robot's own radius, since the sensor sits on the hull.
    rig = build_sim(world_name="empty", profile=fid.PERFECT, x=4.6, y=1.2, heading_deg=0)
    mm = rig.firmware.sensors.true_range_mm(TOF_MOUNTS["front"])
    assert mm == pytest.approx((1.4 - ROBOT_RADIUS_M) * 1000, abs=2)


@pytest.mark.parametrize("heading_deg,expected_m", [(0, 1.4), (270, 1.2)])
def test_range_in_each_cardinal_direction(heading_deg, expected_m):
    rig = build_sim(
        world_name="empty", profile=fid.PERFECT, x=4.6, y=1.2, heading_deg=heading_deg
    )
    mm = rig.firmware.sensors.true_range_mm(TOF_MOUNTS["front"])
    assert mm == pytest.approx((expected_m - ROBOT_RADIUS_M) * 1000, abs=2)


def test_angled_sensors_see_further_toward_a_flat_wall():
    """Facing a wall square on, the +-35 degree rays travel 1/cos(35) further."""
    rig = build_sim(world_name="empty", profile=fid.PERFECT, x=4.6, y=1.2, heading_deg=0)
    s = rig.firmware.sensors
    front = s.true_range_mm(TOF_MOUNTS["front"])
    left = s.true_range_mm(TOF_MOUNTS["left"])
    assert left > front
    assert left == pytest.approx(front / math.cos(math.radians(35)), rel=0.05)


@pytest.mark.parametrize("heading_deg", [90, 180])
def test_range_is_capped_at_sensor_maximum(heading_deg):
    """Anything past the cap reads as the cap, not as truth. Navigation code
    must never treat a max reading as "clear all the way to the horizon"."""
    rig = build_sim(
        world_name="empty", profile=fid.PERFECT, x=4.6, y=1.2, heading_deg=heading_deg
    )
    mm = rig.firmware.sensors.true_range_mm(TOF_MOUNTS["front"])
    assert mm == fid.PERFECT.tof_max_mm


def test_obstacle_is_seen_before_the_wall_behind_it():
    """The coffee table sits at x 0.9..1.6, y 2.2..2.7 in the apartment."""
    rig = build_sim(
        world_name="apartment", profile=fid.PERFECT, x=0.4, y=2.45, heading_deg=0
    )
    mm = rig.firmware.sensors.true_range_mm(TOF_MOUNTS["front"])
    assert mm == pytest.approx((0.9 - 0.4 - ROBOT_RADIUS_M) * 1000, abs=20)


def test_downward_sensor_reads_floor_then_void_over_the_stairwell():
    """Stairwell is x 0.2..1.1, y 0.2..1.1. Approach it from the east."""
    on_floor = build_sim(
        world_name="apartment", profile=fid.PERFECT, x=2.0, y=0.65, heading_deg=180
    )
    assert on_floor.firmware.physics.floor_distance_mm() == 60

    at_edge = build_sim(
        world_name="apartment", profile=fid.PERFECT, x=1.2, y=0.65, heading_deg=180
    )
    # The probe sits one robot-radius ahead, which puts it over the void.
    assert at_edge.firmware.physics.floor_distance_mm() > 500


def test_realistic_fidelity_produces_dropouts_and_noise():
    rig = build_sim(world_name="empty", profile=fid.REALISTIC, x=3.0, y=2.5, seed=4)
    readings = [rig.firmware.sensors.read(i).tof_f for i in range(600)]

    valid = [r for r in readings if r != NO_READING]
    dropouts = len(readings) - len(valid)

    assert dropouts > 0, "no dropouts; code that trusts every frame would pass"
    assert len(set(valid)) > 1, "no noise; readings are implausibly clean"
    assert dropouts < len(readings) * 0.10


def test_perfect_fidelity_never_drops_out():
    rig = build_sim(world_name="empty", profile=fid.PERFECT, x=3.0, y=2.5)
    readings = [rig.firmware.sensors.read(i).tof_f for i in range(200)]
    assert NO_READING not in readings
    assert len(set(readings)) == 1


def test_hostile_drops_out_far_more_than_realistic():
    def dropout_rate(profile):
        rig = build_sim(world_name="empty", profile=profile, x=3.0, y=2.5, seed=9)
        readings = [rig.firmware.sensors.read(i).tof_f for i in range(1000)]
        return readings.count(NO_READING) / len(readings)

    assert dropout_rate(fid.HOSTILE) > dropout_rate(fid.REALISTIC) > 0
