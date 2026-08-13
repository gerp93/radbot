"""What the robot can see.

Three implementations behind one interface:

* `SimVision` derives a description from world ground truth. Not an image --
  but it makes the whole agent loop meaningfully testable with no camera, no
  API key, and no cost, which is what lets navigation scenarios run in CI.
* `StubImageVision` serves real photographs from a folder, so the vision
  prompt can be exercised against genuine images. A `PhotoMapVision` that
  indexes photographs by pose drops in here later without touching callers.
* `PiCameraVision` is the hardware path, written when the camera exists.
"""

from __future__ import annotations

import base64
import math
from abc import ABC, abstractmethod
from pathlib import Path

from radbot.sim.physics import Physics
from radbot.sim.sensors import raycast
from radbot.skills.registry import ToolResult
from radbot.sim.world import World

FOV_DEG = 120.0
"""Camera Module 3 Wide. Chosen because a narrow lens means the robot has to
pan constantly just to know what is around it."""
VISION_RANGE_M = 4.0


class VisionSource(ABC):
    @abstractmethod
    def look(self, question: str | None = None) -> ToolResult: ...


class SimVision(VisionSource):
    def __init__(self, physics: Physics, world: World) -> None:
        self.physics = physics
        self.world = world

    def look(self, question: str | None = None) -> ToolResult:
        pose = self.physics.state.pose
        lines: list[str] = []

        region = self.world.region_containing(pose.x, pose.y)
        where = f"in the {region}" if region else "in an open area"
        lines.append(f"Looking from {where}, facing {_compass(pose.heading_deg)}.")

        visible = self._visible_objects()
        if visible:
            for name, distance, bearing in visible:
                lines.append(f"- {name}, {distance:.1f}m away, {_bearing_phrase(bearing)}")
        else:
            lines.append("- nothing recognisable in view")

        ahead = raycast(
            pose.x, pose.y, pose.heading, self.world.walls, VISION_RANGE_M
        )
        if ahead < VISION_RANGE_M:
            lines.append(f"- a wall or large object {ahead:.1f}m directly ahead")

        if question:
            lines.append(f"(asked: {question})")
        return ToolResult(text="\n".join(lines))

    def _visible_objects(self) -> list[tuple[str, float, float]]:
        pose = self.physics.state.pose
        found = []
        for name, (ox, oy) in self.world.objects.items():
            dx, dy = ox - pose.x, oy - pose.y
            distance = math.hypot(dx, dy)
            if distance > VISION_RANGE_M:
                continue
            bearing = math.degrees(
                (math.atan2(dy, dx) - pose.heading + math.pi) % (2 * math.pi) - math.pi
            )
            if abs(bearing) > FOV_DEG / 2:
                continue
            # Occlusion: a wall between us and it means we cannot see it.
            blocked = raycast(
                pose.x, pose.y, math.radians(pose.heading_deg + bearing),
                self.world.walls, distance,
            )
            if blocked < distance - 0.05:
                continue
            found.append((name, distance, bearing))
        return sorted(found, key=lambda f: f[1])


class StubImageVision(VisionSource):
    """Serves images from a folder, deterministically, cycling in name order."""

    def __init__(self, folder: str | Path, captions: dict[str, str] | None = None) -> None:
        self.folder = Path(folder)
        self.captions = captions or {}
        self._index = 0

    @property
    def images(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return sorted(
            p for p in self.folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

    def look(self, question: str | None = None) -> ToolResult:
        images = self.images
        if not images:
            return ToolResult(
                text=f"No camera images available (looked in {self.folder})."
            )
        path = images[self._index % len(images)]
        self._index += 1
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return ToolResult(
            text=self.captions.get(path.name, f"Camera frame: {path.name}"),
            image_b64=base64.b64encode(path.read_bytes()).decode("ascii"),
            image_media_type=media,
        )


class PiCameraVision(VisionSource):
    """Real hardware. Imported lazily so a desktop install needs no picamera2."""

    def __init__(self, resolution: tuple[int, int] = (1024, 768)) -> None:
        from picamera2 import Picamera2  # noqa: PLC0415 -- optional hardware dep

        self._cam = Picamera2()
        self._cam.configure(
            self._cam.create_still_configuration(main={"size": resolution})
        )
        self._cam.start()

    def look(self, question: str | None = None) -> ToolResult:
        import io as _io  # noqa: PLC0415

        buf = _io.BytesIO()
        self._cam.capture_file(buf, format="jpeg")
        return ToolResult(
            text=question or "Camera frame.",
            image_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
            image_media_type="image/jpeg",
        )


_COMPASS = [
    (22.5, "east"), (67.5, "north-east"), (112.5, "north"), (157.5, "north-west"),
    (202.5, "west"), (247.5, "south-west"), (292.5, "south"), (337.5, "south-east"),
]


def _compass(heading_deg: float) -> str:
    h = heading_deg % 360
    for limit, name in _COMPASS:
        if h < limit:
            return name
    return "east"


def _bearing_phrase(bearing_deg: float) -> str:
    if abs(bearing_deg) < 8:
        return "straight ahead"
    side = "left" if bearing_deg > 0 else "right"
    return f"{abs(bearing_deg):.0f} degrees to the {side}"
