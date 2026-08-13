"""Profile wiring: one switch flips the whole robot between simulated and real.

Everything above the HAL is constructed identically in both cases. When the
hardware exists, `build_real_stack` is the only function that changes, and
nothing that consumes a `Stack` needs to know which one it got.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from radbot.hal.clock import Clock, RealClock
from radbot.hal.link import RobotLink
from radbot.io.camera import SimVision, StubImageVision, VisionSource
from radbot.io.tts import RecordingTTS, TextToSpeech
from radbot.sim import fidelity as fid
from radbot.sim.rig import SimRig, build_sim
from radbot.skills.robot import Skills


@dataclass
class Stack:
    link: RobotLink
    skills: Skills
    vision: VisionSource
    tts: TextToSpeech
    clock: Clock
    rig: SimRig | None = None
    """Present only in simulation. The UI and eval runner use it for ground
    truth; nothing in the agent path may touch it."""

    @property
    def simulated(self) -> bool:
        return self.rig is not None


def build_sim_stack(
    world: str = "apartment",
    profile: fid.FidelityProfile | str = fid.REALISTIC,
    x: float = 1.8,
    y: float = 3.0,
    heading_deg: float = 0.0,
    seed: int = 0,
    speed: float = 0.0,
    image_folder: str | Path | None = None,
    echo_speech: bool = False,
) -> Stack:
    """A complete simulated robot: physics, sensors, skills, voice.

    `image_folder` swaps ground-truth scene descriptions for real photographs,
    which is how the vision prompt gets exercised against genuine images.
    """
    rig = build_sim(
        world_name=world,
        profile=profile,
        x=x,
        y=y,
        heading_deg=heading_deg,
        seed=seed,
        speed=speed,
    )
    vision: VisionSource = (
        StubImageVision(image_folder)
        if image_folder is not None
        else SimVision(rig.firmware.physics, rig.world)
    )
    tts = RecordingTTS(echo=echo_speech)
    skills = Skills(link=rig.link, vision=vision, tts=tts, clock=rig.clock)
    return Stack(
        link=rig.link,
        skills=skills,
        vision=vision,
        tts=tts,
        clock=rig.clock,
        rig=rig,
    )


def build_real_stack(
    port: str = "/dev/ttyACM0",
    baud: int = 115200,
    piper_model: str | None = None,
) -> Stack:
    """The physical robot. Everything above the HAL is identical to sim."""
    from radbot.hal.transport import SerialTransport  # noqa: PLC0415
    from radbot.io.camera import PiCameraVision  # noqa: PLC0415
    from radbot.io.tts import PiperTTS  # noqa: PLC0415

    clock = RealClock()
    link = RobotLink(SerialTransport(port, baud), clock)
    vision = PiCameraVision()
    tts: TextToSpeech = PiperTTS(piper_model) if piper_model else RecordingTTS(echo=True)
    skills = Skills(link=link, vision=vision, tts=tts, clock=clock)
    return Stack(link=link, skills=skills, vision=vision, tts=tts, clock=clock)
