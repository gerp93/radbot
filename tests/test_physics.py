"""Kinematics, and proof that the simulator is dishonest enough to be useful."""

from __future__ import annotations

import math

import pytest

from radbot.hal.protocol import StopReason
from radbot.sim import fidelity as fid
from radbot.sim.physics import MAX_SPEED_MS, TRACK_WIDTH_M
from radbot.sim.rig import build_sim


def test_straight_line_distance_is_right_under_perfect_fidelity():
    rig = build_sim(profile=fid.PERFECT, x=1.0, y=2.5)
    start = rig.pose.copy()

    done = rig.link.drive(255, 255, 1000)

    assert done.reason is StopReason.COMPLETE
    travelled = math.hypot(rig.pose.x - start.x, rig.pose.y - start.y)
    # One second at full speed. Motor lag does not apply under PERFECT, so
    # allow only a tick's worth of slack.
    assert travelled == pytest.approx(MAX_SPEED_MS, abs=0.01)


def test_spin_in_place_does_not_translate():
    rig = build_sim(profile=fid.PERFECT, x=3.0, y=2.5)
    start = rig.pose.copy()

    rig.link.drive(-200, 200, 800)

    moved = math.hypot(rig.pose.x - start.x, rig.pose.y - start.y)
    assert moved < 0.005
    assert abs(rig.pose.heading - start.heading) > 0.1


def test_turn_rate_matches_differential_drive_geometry():
    rig = build_sim(profile=fid.PERFECT, x=3.0, y=2.5)
    start_heading = rig.pose.heading

    rig.link.drive(-255, 255, 500)

    # omega = (vr - vl) / track_width, with vr = -vl = MAX_SPEED_MS
    expected = (2 * MAX_SPEED_MS / TRACK_WIDTH_M) * 0.5
    assert abs(rig.pose.heading - start_heading) == pytest.approx(expected, abs=0.05)


def test_driving_a_square_drifts_under_realistic_fidelity():
    """The whole point of the simulator. If this ever shows zero drift, the
    fidelity model has been broken and every navigation strategy built on top
    of it is invalid."""
    rig = build_sim(world_name="empty", profile=fid.REALISTIC, x=3.0, y=2.5, seed=7)
    start = rig.pose.copy()

    for _ in range(4):
        rig.link.drive(200, 200, 800)
        rig.link.drive(-200, 200, 660)

    position_error = math.hypot(rig.pose.x - start.x, rig.pose.y - start.y)

    assert position_error > 0.02, "simulator is too honest to be useful"
    assert position_error < 2.0, "simulator is so bad nothing could work"


def test_perfect_is_repeatable_and_realistic_varies_by_seed():
    def run(profile, seed):
        rig = build_sim(profile=profile, x=3.0, y=2.5, seed=seed)
        rig.link.drive(200, 200, 700)
        return rig.pose.x

    assert run(fid.PERFECT, 1) == run(fid.PERFECT, 2)
    assert run(fid.REALISTIC, 1) != run(fid.REALISTIC, 2)
    # Same seed must reproduce exactly, or debugging a failure is impossible.
    assert run(fid.REALISTIC, 5) == run(fid.REALISTIC, 5)


def test_imu_heading_drifts_away_from_truth():
    rig = build_sim(profile=fid.REALISTIC, x=3.0, y=2.5, seed=3)

    for _ in range(6):
        rig.link.drive(180, 180, 500)

    truth = rig.pose.heading_deg
    reported = rig.firmware.physics.state.reported_heading_deg
    error = abs((reported - truth + 180) % 360 - 180)
    assert error > 0.05, "IMU is not drifting; dead-reckoning tests are worthless"


def test_hostile_profile_is_worse_than_realistic():
    def lateral_drift(profile):
        rig = build_sim(profile=profile, x=1.0, y=2.5, seed=11)
        start = rig.pose.copy()
        rig.link.drive(200, 200, 1500)
        return abs(rig.pose.y - start.y)

    assert lateral_drift(fid.HOSTILE) > lateral_drift(fid.REALISTIC)
    assert lateral_drift(fid.REALISTIC) > lateral_drift(fid.PERFECT)
