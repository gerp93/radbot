"""One-call construction of a fully wired simulated robot.

Used by tests, the eval runner, and the CLI, so there is exactly one place
that knows how the simulated stack bolts together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from radbot.hal.clock import SimClock
from radbot.hal.link import RobotLink
from radbot.hal.transport import SimTransport
from radbot.reflex.safety import SafetyLimits
from radbot.sim import fidelity as fid
from radbot.sim import world as worlds
from radbot.sim.firmware import SimFirmware
from radbot.sim.physics import Pose
from radbot.sim.world import World


@dataclass
class SimRig:
    link: RobotLink
    firmware: SimFirmware
    clock: SimClock
    world: World

    @property
    def pose(self) -> Pose:
        return self.firmware.physics.state.pose

    @property
    def collisions(self) -> int:
        return self.firmware.physics.state.collisions

    @property
    def fell(self) -> bool:
        return self.firmware.physics.state.fell


def build_sim(
    world_name: str = "empty",
    profile: fid.FidelityProfile | str = fid.PERFECT,
    x: float = 3.0,
    y: float = 2.5,
    heading_deg: float = 0.0,
    seed: int = 0,
    speed: float = 0.0,
    limits: SafetyLimits | None = None,
) -> SimRig:
    """Wire up a simulated robot.

    `speed` paces the virtual clock against the wall clock: 0.0 runs as fast
    as the CPU allows (tests), 1.0 is realtime (watching it in the UI).
    """
    if isinstance(profile, str):
        profile = fid.get_profile(profile)

    world = worlds.get_world(world_name)
    firmware = SimFirmware(
        world,
        Pose(x, y, math.radians(heading_deg)),
        fidelity=profile,
        limits=limits,
        seed=seed,
    )
    clock = SimClock(speed=speed)
    link = RobotLink(SimTransport(firmware, clock), clock)
    return SimRig(link=link, firmware=firmware, clock=clock, world=world)
