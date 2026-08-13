"""Driving and turning.

Every motion is bounded (30cm, 180 degrees, 3 seconds of motor time) and every
return string reports what actually happened rather than what was asked. The
robot has no wheel encoders, so "actually happened" is itself an estimate from
elapsed motor time -- which is exactly what the real robot will know, and no
more.
"""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import Field

from radbot.hal.protocol import MAX_COMMAND_MS, StopReason
from radbot.sim.physics import MAX_SPEED_MS, TRACK_WIDTH_M
from radbot.skills.base import STOP_PHRASES, SkillBase, cap_note, clamp, wrap_deg
from radbot.skills.registry import tool

MAX_DRIVE_CM = 30.0
MIN_SPEED, MAX_SPEED = 0.2, 1.0
TURN_SPEED = 0.6
DEG_PER_S = math.degrees(2 * TURN_SPEED * MAX_SPEED_MS / TRACK_WIDTH_M)


class MotionSkills(SkillBase):
    @tool
    def drive(
        self,
        distance_cm: Annotated[
            float,
            Field(
                ge=-MAX_DRIVE_CM,
                le=MAX_DRIVE_CM,
                description=(
                    "Centimetres to travel. Positive is forward, negative is "
                    "backward. Capped at 30cm per call."
                ),
            ),
        ],
        speed: Annotated[
            float,
            Field(
                ge=MIN_SPEED,
                le=MAX_SPEED,
                description="Fraction of full speed, 0.2 to 1.0. Use 0.3 in tight spaces.",
            ),
        ] = 0.5,
    ) -> str:
        """Drive in a straight line, forward or backward.

        Capped at 30cm per call on purpose: issue several short moves and read
        the sensors between them rather than committing to a long one. The
        robot usually travels less than asked, because the tracks slip and
        because the safety layer stops for obstacles and drop-offs.

        Reversing is always permitted, even when something is directly ahead --
        this is how the robot frees itself after being stopped.
        """
        asked = distance_cm
        distance_cm = clamp(distance_cm, -MAX_DRIVE_CM, MAX_DRIVE_CM)
        speed = clamp(speed, MIN_SPEED, MAX_SPEED)
        note = cap_note(asked, distance_cm, "cm")

        if abs(distance_cm) < 0.5:
            return f"Asked to move {asked:g}cm, which is too small to attempt."

        ground_speed = speed * MAX_SPEED_MS
        ms = int(round(abs(distance_cm) / 100.0 / ground_speed * 1000))
        ms = max(1, min(ms, MAX_COMMAND_MS))

        sign = 1 if distance_cm > 0 else -1
        pwm = int(round(speed * 255)) * sign
        done = self.link.drive(pwm, pwm, ms)

        travelled = (done.elapsed_ms / 1000.0) * ground_speed * 100.0
        direction = "forward" if sign > 0 else "backward"

        if done.reason is StopReason.COMPLETE:
            headline = f"Moved {travelled:.0f}cm {direction}{note}."
        else:
            headline = (
                f"Moved {travelled:.0f} of {abs(distance_cm):.0f}cm {direction}"
                f"{note}, then stopped early: {STOP_PHRASES[done.reason]}."
            )
        return f"{headline} Now: {self._sensor_phrase()}."

    @tool
    def turn(
        self,
        degrees: Annotated[
            float,
            Field(
                ge=-180.0,
                le=180.0,
                description=(
                    "Degrees to rotate in place. Positive turns left "
                    "(counter-clockwise), negative turns right."
                ),
            ),
        ],
    ) -> str:
        """Turn in place without travelling.

        Open-loop and imprecise: there are no wheel encoders, the tracks slip
        differently on carpet than on hard floor, and the heading comes from a
        drifting gyro. Expect several degrees of error on every turn, and
        confirm what you are facing with `scan` or `look` instead of trusting
        the number you asked for.

        Turning is always permitted, even when something is directly ahead.
        """
        asked = degrees
        degrees = clamp(degrees, -180.0, 180.0)
        note = cap_note(asked, degrees, " degrees")

        if abs(degrees) < 2.0:
            return f"Asked to turn {asked:g} degrees, which is too small to attempt."

        ms = int(round(abs(degrees) / DEG_PER_S * 1000))
        ms = max(1, min(ms, MAX_COMMAND_MS))

        pwm = int(round(TURN_SPEED * 255))
        left, right = (-pwm, pwm) if degrees > 0 else (pwm, -pwm)

        before = self._heading()
        done = self.link.drive(left, right, ms)
        after = self._heading()

        actual = wrap_deg(after - before)
        turned = "left" if degrees > 0 else "right"

        if done.reason is StopReason.COMPLETE:
            headline = (
                f"Turned about {abs(actual):.0f} degrees {turned}{note} "
                f"(asked for {abs(degrees):.0f})."
            )
        else:
            headline = (
                f"Turned about {abs(actual):.0f} of {abs(degrees):.0f} degrees "
                f"{turned}{note}, then stopped early: {STOP_PHRASES[done.reason]}."
            )
        return f"{headline} Now facing {after:.0f} degrees. {self._sensor_phrase()}."
