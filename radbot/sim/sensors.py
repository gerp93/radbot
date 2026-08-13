"""Simulated sensor frame generation.

The ToF sensors are the robot's only real awareness of the world, so they get
the most abuse: additive noise, and a per-frame dropout probability that
returns -1. Dark upholstery and steeply angled walls do this constantly on
real VL53L1X hardware, and any code that assumes every frame is valid will
work perfectly in simulation and fail in a living room.
"""

from __future__ import annotations

import math

import numpy as np

from radbot.hal.protocol import Telemetry
from radbot.sim.fidelity import FidelityProfile
from radbot.sim.physics import ROBOT_RADIUS_M, Physics
from radbot.sim.world import Segment

NO_READING = -1

# Sensor mounting angles relative to the robot's forward axis, in radians.
TOF_MOUNTS = {
    "front": 0.0,
    "left": math.radians(35.0),
    "right": math.radians(-35.0),
    "back": math.pi,
}


class SensorSuite:
    def __init__(self, physics: Physics, fidelity: FidelityProfile, seed: int = 1) -> None:
        self.physics = physics
        self.fidelity = fidelity
        self.rng = np.random.default_rng(seed)

    def true_range_mm(self, mount_angle: float) -> int:
        """Ground-truth distance, before noise. Used by tests and the UI."""
        pose = self.physics.state.pose
        angle = pose.heading + mount_angle
        # Rays originate at the robot's shell, not its centre.
        ox = pose.x + math.cos(angle) * ROBOT_RADIUS_M
        oy = pose.y + math.sin(angle) * ROBOT_RADIUS_M
        max_m = self.fidelity.tof_max_mm / 1000.0
        d = raycast(ox, oy, angle, self.physics.world.walls, max_m)
        return int(round(d * 1000.0))

    def _measure(self, mount_angle: float) -> int:
        f = self.fidelity
        if f.tof_dropout_p > 0 and self.rng.random() < f.tof_dropout_p:
            return NO_READING
        mm = self.true_range_mm(mount_angle)
        if f.tof_noise_mm > 0:
            mm += int(round(self.rng.normal(0.0, f.tof_noise_mm)))
        return int(np.clip(mm, 0, f.tof_max_mm))

    def read(self, t_ms: int) -> Telemetry:
        cur_l, cur_r = self.physics.motor_current_ma()
        return Telemetry(
            t_ms=t_ms,
            tof_f=self._measure(TOF_MOUNTS["front"]),
            tof_l=self._measure(TOF_MOUNTS["left"]),
            tof_r=self._measure(TOF_MOUNTS["right"]),
            tof_b=self._measure(TOF_MOUNTS["back"]),
            tof_d=self.physics.floor_distance_mm(),
            heading=self.physics.state.reported_heading_deg,
            cur_l=cur_l,
            cur_r=cur_r,
            bump=self.physics.state.bump,
        )


def raycast(
    ox: float, oy: float, angle: float, walls: list[Segment], max_range: float
) -> float:
    """Distance from (ox, oy) along `angle` to the nearest wall, capped."""
    dx, dy = math.cos(angle), math.sin(angle)
    best = max_range
    for seg in walls:
        hit = _ray_segment(ox, oy, dx, dy, seg)
        if hit is not None and hit < best:
            best = hit
    return best


def _ray_segment(
    ox: float, oy: float, dx: float, dy: float, seg: Segment
) -> float | None:
    """Ray/segment intersection distance, or None."""
    ax, ay = seg.x1, seg.y1
    bx, by = seg.x2, seg.y2

    v1x, v1y = ox - ax, oy - ay
    v2x, v2y = bx - ax, by - ay
    # Perpendicular to the ray direction.
    v3x, v3y = -dy, dx

    denom = v2x * v3x + v2y * v3y
    if abs(denom) < 1e-12:
        return None  # parallel

    t1 = (v2x * v1y - v2y * v1x) / denom  # distance along the ray
    t2 = (v1x * v3x + v1y * v3y) / denom  # position along the segment

    if t1 >= 0.0 and 0.0 <= t2 <= 1.0:
        return t1
    return None
