"""Arms, gripper, and torso rotation.

RAD's arms run through a clutch gear, which is a genuine feature rather than a
limitation: the robot can grab something without stripping its own teeth. It
also means there is no position feedback anywhere in the upper body, so these
skills are honest about commanding *motion for a duration*, not position.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from radbot.hal.protocol import MAX_COMMAND_MS, StopReason, Verb
from radbot.skills.base import STOP_PHRASES, SkillBase, cap_note, clamp
from radbot.skills.registry import tool

JOINT_FULL_TRAVEL_S = 1.25
"""Time for a joint to move end to end at full rate."""
TORSO_FULL_TRAVEL_DEG = 180.0
MAX_TORSO_DEG = 90.0


class ManipulationSkills(SkillBase):
    @tool
    def arms(
        self,
        direction: Annotated[
            Literal["up", "down"],
            Field(description="Raise or lower both arms together."),
        ],
        amount: Annotated[
            float,
            Field(
                ge=0.1,
                le=1.0,
                description="Fraction of full travel, 0.1 to 1.0. 1.0 is end to end.",
            ),
        ] = 1.0,
    ) -> str:
        """Raise or lower both arms. They move together off one motor.

        There is no position sensor on the arms, so this commands movement for
        a duration and reports what it did, not where the arms ended up. If it
        matters where they are, look.
        """
        asked = amount
        amount = clamp(amount, 0.1, 1.0)
        ms = _travel_ms(amount)
        done = self.link.joint(Verb.ARM, direction, ms)
        return _joint_report(
            f"Moved the arms {direction}", done, cap_note(asked, amount, "")
        )

    @tool
    def grip(
        self,
        action: Annotated[
            Literal["open", "close"],
            Field(description="Open or close both hands."),
        ],
    ) -> str:
        """Open or close the grippers.

        Closing runs the motor against the clutch, which slips rather than
        crushing whatever is held -- so a closed grip is safe to leave closed.
        There is no force or position feedback: you cannot tell from here
        whether anything was actually picked up.
        """
        done = self.link.joint(Verb.GRIP, action, _travel_ms(1.0))
        return _joint_report(f"Ran the grippers {action}", done, "")

    @tool
    def torso(
        self,
        direction: Annotated[
            Literal["left", "right"],
            Field(description="Which way to rotate the upper body."),
        ],
        degrees: Annotated[
            float,
            Field(
                ge=5.0,
                le=MAX_TORSO_DEG,
                description="Degrees of rotation from the current position, 5 to 90.",
            ),
        ] = 30.0,
    ) -> str:
        """Rotate the upper body without moving the base.

        Slower than turning the whole robot, and it shifts the centre of mass,
        so prefer `turn` for anything more than a glance to the side.
        """
        asked = degrees
        degrees = clamp(degrees, 5.0, MAX_TORSO_DEG)
        ms = _travel_ms(degrees / TORSO_FULL_TRAVEL_DEG)
        done = self.link.joint(Verb.TORSO, direction, ms)
        return _joint_report(
            f"Rotated the torso {degrees:.0f} degrees {direction}",
            done,
            cap_note(asked, degrees, " degrees"),
        )


def _travel_ms(fraction: float) -> int:
    ms = int(round(JOINT_FULL_TRAVEL_S * fraction * 1000))
    return max(1, min(ms, MAX_COMMAND_MS))


def _joint_report(headline: str, done, note: str) -> str:
    if done.reason is StopReason.COMPLETE:
        return f"{headline}{note}."
    return f"{headline}{note}, but stopped early: {STOP_PHRASES[done.reason]}."
