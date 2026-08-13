"""Sensing without acting.

`scan` is deliberately cheap and `look` is deliberately not. Reading the
distance sensors costs nothing and should happen constantly; capturing a frame
and reasoning about it is the expensive operation and should be a decision.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from radbot.skills.base import SkillBase, fmt_mm
from radbot.skills.registry import ToolResult, tool


class PerceptionSkills(SkillBase):
    @tool
    def scan(self) -> str:
        """Read the distance sensors, heading and bumpers without moving.

        Instant and free. Use it liberally -- before deciding where to go,
        after any move that stopped early, and any time you are unsure what is
        around you. It does not tell you *what* anything is, only how far away
        it is; use `look` for identity.
        """
        tel = self._telemetry()
        parts = [
            f"Facing {tel.heading:.0f} degrees.",
            f"Distances: {self._sensor_phrase(tel)}.",
        ]
        parts.append(
            "No floor detected directly ahead - there is a drop-off."
            if tel.tof_d > 150
            else "Floor is normal ahead."
        )
        if tel.bumped:
            sides = [s for s, hit in (("left", tel.bump_left), ("right", tel.bump_right)) if hit]
            parts.append(f"Bumper pressed on the {' and '.join(sides)}.")
        return " ".join(parts)

    @tool
    def look(
        self,
        question: Annotated[
            str,
            Field(
                description=(
                    "What you are trying to find out, e.g. 'is anyone in this "
                    "room?' or 'what is on the floor ahead?'"
                )
            ),
        ] = "",
    ) -> ToolResult:
        """Look through the camera and describe what is visible.

        Slower and more expensive than `scan`, so use it when identity matters
        -- finding a named object, checking whether a room is occupied,
        deciding what something is. The camera faces the same way as the front
        distance sensor, so turn first if you want to see elsewhere.
        """
        return self.vision.look(question or None)

    @tool
    def check_clearance(self) -> str:
        """Report which directions are open, as a decision aid before moving.

        Convenience over `scan`: the same readings, phrased as whether each
        direction is passable for a robot 28cm wide.
        """
        tel = self._telemetry()
        verdicts = []
        for name, mm in (
            ("ahead", tel.tof_f),
            ("left", tel.tof_l),
            ("right", tel.tof_r),
            ("behind", tel.tof_b),
        ):
            if mm < 0:
                verdicts.append(f"{name}: unknown (sensor dropped out)")
            elif mm < 200:
                verdicts.append(f"{name}: blocked ({fmt_mm(mm)})")
            elif mm < 500:
                verdicts.append(f"{name}: tight ({fmt_mm(mm)})")
            else:
                verdicts.append(f"{name}: clear ({fmt_mm(mm)})")
        return "; ".join(verdicts) + "."
