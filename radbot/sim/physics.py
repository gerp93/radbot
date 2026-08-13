"""Differential-drive kinematics for the simulated RAD.

Exact arc integration rather than Euler, because at low speed over long runs
the difference shows up as a systematic curve that would be indistinguishable
from the track asymmetry we are deliberately modelling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from radbot.hal.protocol import (
    BUMP_FRONT_LEFT,
    BUMP_FRONT_RIGHT,
    BUMP_REAR_LEFT,
    BUMP_REAR_RIGHT,
)
from radbot.sim.fidelity import FidelityProfile
from radbot.sim.world import Segment, World

# Physical constants for RAD 1.0. These are estimates until we measure the
# real robot; they live here so calibration is a one-file change.
TRACK_WIDTH_M = 0.16
ROBOT_RADIUS_M = 0.14
MAX_SPEED_MS = 0.25
"""Ground speed at PWM 255. A 1998 toy on carpet is not quick."""
JOINT_RATE_PER_S = 0.8
"""Fraction of full joint travel per second, for arms/grip/torso."""
FLOOR_MM = 60
"""What the downward ToF reads over normal floor."""


@dataclass
class Pose:
    x: float
    y: float
    heading: float
    """Radians, 0 = +x (east), increasing counter-clockwise."""

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.heading)

    @property
    def heading_deg(self) -> float:
        return math.degrees(self.heading) % 360.0


@dataclass
class RobotState:
    pose: Pose
    speed_l: float = 0.0
    """Actual left track ground speed, m/s (lags the command)."""
    speed_r: float = 0.0
    arm: float = 0.0
    """0.0 = fully down, 1.0 = fully raised."""
    grip: float = 0.0
    """0.0 = open, 1.0 = closed."""
    torso: float = 0.5
    """0.0 = full left, 0.5 = centred, 1.0 = full right."""

    bump: int = 0
    """Four-quadrant bumper mask; see BUMP_* in hal.protocol. Split fore/aft
    so a contact only vetoes motion *into* it -- otherwise a robot that has
    touched a wall can never move again."""
    fell: bool = False
    collisions: int = 0

    # Dead-reckoned heading as the IMU reports it -- drifts away from truth.
    reported_heading_deg: float = 0.0

    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def in_contact(self) -> bool:
        return bool(self.bump)


class Physics:
    """Integrates the robot forward. Owns all randomness for reproducibility."""

    def __init__(
        self,
        world: World,
        fidelity: FidelityProfile,
        start: Pose,
        seed: int = 0,
    ) -> None:
        self.world = world
        self.fidelity = fidelity
        self.rng = np.random.default_rng(seed)
        self.state = RobotState(pose=start.copy())
        self.state.reported_heading_deg = start.heading_deg
        self.state.trail.append((start.x, start.y))

    # -- actuation -------------------------------------------------------
    def step(
        self,
        left_pwm: int,
        right_pwm: int,
        arm_dir: int,
        grip_dir: int,
        torso_dir: int,
        dt: float,
    ) -> None:
        s = self.state
        f = self.fidelity

        target_l = (left_pwm / 255.0) * MAX_SPEED_MS * f.left_gain
        target_r = (right_pwm / 255.0) * MAX_SPEED_MS * f.right_gain

        # Motors do not reach commanded speed instantly.
        if f.motor_lag_s > 0:
            alpha = 1.0 - math.exp(-dt / f.motor_lag_s)
        else:
            alpha = 1.0
        s.speed_l += (target_l - s.speed_l) * alpha
        s.speed_r += (target_r - s.speed_r) * alpha

        # Slip: commanded travel that never reaches the floor.
        vl = s.speed_l * (1.0 - self._slip())
        vr = s.speed_r * (1.0 - self._slip())

        v = (vl + vr) / 2.0
        omega = (vr - vl) / TRACK_WIDTH_M

        old = s.pose.copy()
        h = s.pose.heading
        if abs(omega) < 1e-9:
            s.pose.x += v * math.cos(h) * dt
            s.pose.y += v * math.sin(h) * dt
        else:
            radius = v / omega
            s.pose.x += radius * (math.sin(h + omega * dt) - math.sin(h))
            s.pose.y -= radius * (math.cos(h + omega * dt) - math.cos(h))
        s.pose.heading = _wrap(h + omega * dt)

        self._resolve_collision(old)
        self._integrate_imu(omega, dt)
        self._check_fall()
        self._step_joints(arm_dir, grip_dir, torso_dir, dt)

        if not s.trail or math.hypot(
            s.pose.x - s.trail[-1][0], s.pose.y - s.trail[-1][1]
        ) > 0.02:
            s.trail.append((s.pose.x, s.pose.y))

    def _slip(self) -> float:
        f = self.fidelity
        if f.slip_mean == 0.0 and f.slip_sigma == 0.0:
            return 0.0
        return float(np.clip(self.rng.normal(f.slip_mean, f.slip_sigma), 0.0, 0.5))

    def _step_joints(self, arm_dir: int, grip_dir: int, torso_dir: int, dt: float) -> None:
        s = self.state
        delta = JOINT_RATE_PER_S * dt
        s.arm = float(np.clip(s.arm + arm_dir * delta, 0.0, 1.0))
        s.grip = float(np.clip(s.grip + grip_dir * delta, 0.0, 1.0))
        s.torso = float(np.clip(s.torso + torso_dir * delta, 0.0, 1.0))

    def _integrate_imu(self, omega: float, dt: float) -> None:
        """The IMU sees rotation plus a constant bias plus noise, and it has
        no idea it is wrong. This is what makes long open-loop turns fail."""
        f = self.fidelity
        measured_dps = math.degrees(omega) + f.heading_bias_dps
        if f.heading_noise_dps > 0:
            measured_dps += self.rng.normal(0.0, f.heading_noise_dps)
        self.state.reported_heading_deg = (
            self.state.reported_heading_deg + measured_dps * dt
        ) % 360.0

    # -- contact ---------------------------------------------------------
    def _resolve_collision(self, previous: Pose) -> None:
        s = self.state
        hit = _nearest_contact(s.pose.x, s.pose.y, ROBOT_RADIUS_M, self.world.walls)
        if hit is None:
            s.bump = 0
            return

        # Refuse the move entirely; a toy tank track does not slide along a wall.
        contact_x, contact_y = hit
        angle = _wrap(math.atan2(contact_y - previous.y, contact_x - previous.x)
                      - previous.heading)
        s.pose = previous
        s.speed_l = s.speed_r = 0.0
        if not s.bump:
            s.collisions += 1

        front = abs(angle) < math.pi / 2
        left = angle >= 0
        if front:
            s.bump = BUMP_FRONT_LEFT if left else BUMP_FRONT_RIGHT
        else:
            s.bump = BUMP_REAR_LEFT if left else BUMP_REAR_RIGHT

    def _check_fall(self) -> None:
        for cliff in self.world.cliffs:
            if cliff.contains(self.state.pose.x, self.state.pose.y):
                self.state.fell = True
                return

    # -- sensing helpers used by sensors.py ------------------------------
    def floor_distance_mm(self) -> int:
        """Downward ToF. Reads much further when hanging over a drop."""
        s = self.state
        probe_x = s.pose.x + math.cos(s.pose.heading) * ROBOT_RADIUS_M
        probe_y = s.pose.y + math.sin(s.pose.heading) * ROBOT_RADIUS_M
        for cliff in self.world.cliffs:
            if cliff.contains(probe_x, probe_y):
                return 900
        return FLOOR_MM

    def motor_current_ma(self) -> tuple[int, int]:
        """Baseline draw, plus a stall spike when commanded but not moving."""
        s = self.state
        out = []
        for speed in (s.speed_l, s.speed_r):
            base = 120 + int(abs(speed) / MAX_SPEED_MS * 380)
            if s.in_contact and abs(speed) > 1e-6:
                base += 1400
            out.append(base)
        return out[0], out[1]


def _wrap(angle: float) -> float:
    """Normalise to (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _nearest_contact(
    px: float, py: float, radius: float, walls: list[Segment]
) -> tuple[float, float] | None:
    """Closest point on any wall within `radius` of (px, py), or None."""
    best: tuple[float, float] | None = None
    best_d = radius
    for seg in walls:
        cx, cy = _closest_point_on_segment(px, py, seg)
        d = math.hypot(cx - px, cy - py)
        if d < best_d:
            best_d = d
            best = (cx, cy)
    return best


def _closest_point_on_segment(px: float, py: float, seg: Segment) -> tuple[float, float]:
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return seg.x1, seg.y1
    t = ((px - seg.x1) * dx + (py - seg.y1) * dy) / denom
    t = max(0.0, min(1.0, t))
    return seg.x1 + t * dx, seg.y1 + t * dy
