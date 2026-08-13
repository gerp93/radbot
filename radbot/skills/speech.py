"""Talking, and waiting.

`say` is the only channel the person actually hears. Text the model emits
outside a tool call goes nowhere -- it is reasoning, not speech. The system
prompt states this, and this docstring restates it, because a robot that
silently thinks its reply is the single most confusing failure mode available.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from radbot.skills.base import SkillBase, clamp
from radbot.skills.registry import tool

MAX_WAIT_S = 10.0


class SpeechSkills(SkillBase):
    @tool
    def say(
        self,
        text: Annotated[
            str,
            Field(description="What to speak aloud. One or two sentences."),
        ],
    ) -> str:
        """Speak out loud through the robot's chest speaker.

        This is the only way the person hears you. Anything you write outside
        a tool call is invisible to them. Say something before a long action so
        they know what you are doing, and again when you have an answer.

        Keep it short -- this is a toy robot speaker in a room, not an essay.
        """
        clean = text.strip()
        if not clean:
            return "Nothing to say; no sound made."
        self.tts.speak(clean)
        return "Spoken."

    @tool
    def wait(
        self,
        seconds: Annotated[
            float,
            Field(ge=0.5, le=MAX_WAIT_S, description="How long to pause, 0.5 to 10s."),
        ] = 2.0,
    ) -> str:
        """Pause without moving.

        Use after asking a question, or to let someone get out of the way.
        Capped at 10 seconds so the robot never appears to have hung.
        """
        asked = seconds
        seconds = clamp(seconds, 0.5, MAX_WAIT_S)
        self.clock.sleep(seconds)
        suffix = f" (capped from {asked:g}s)" if abs(asked - seconds) > 1e-6 else ""
        return f"Waited {seconds:g} seconds{suffix}. Now: {self._sensor_phrase()}."
