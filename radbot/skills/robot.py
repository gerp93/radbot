"""The robot's complete skill set -- everything the agent is allowed to do.

Composed from mixins so each group of skills stays readable, but exposed as a
single object because they share one link and one view of the robot's state.
"""

from __future__ import annotations

from radbot.hal.clock import Clock
from radbot.hal.link import RobotLink
from radbot.io.camera import VisionSource
from radbot.io.tts import TextToSpeech
from radbot.skills.manipulate import ManipulationSkills
from radbot.skills.motion import MotionSkills
from radbot.skills.perception import PerceptionSkills
from radbot.skills.registry import ToolRegistry, build_registry
from radbot.skills.speech import SpeechSkills


class Skills(MotionSkills, ManipulationSkills, PerceptionSkills, SpeechSkills):
    """Every @tool-marked method here becomes a tool the agent can call."""

    def __init__(
        self,
        link: RobotLink,
        vision: VisionSource,
        tts: TextToSpeech,
        clock: Clock,
    ) -> None:
        super().__init__(link, vision, tts, clock)
        self.registry: ToolRegistry = build_registry(self)


def build_skills(
    link: RobotLink, vision: VisionSource, tts: TextToSpeech, clock: Clock
) -> Skills:
    return Skills(link=link, vision=vision, tts=tts, clock=clock)
