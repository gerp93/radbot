"""The floor the robot believes it is driving on.

Deliberately 2D and deliberately crude: walls are line segments, stairs are
rectangles you must not drive into, and objects are labelled points. We are
validating control logic and decision-making, not mechanical design.

All units are metres, with +x east and +y north.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float

    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float
    label: str = ""

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    def to_segments(self) -> list[Segment]:
        x0, y0, x1, y1 = self.x, self.y, self.x + self.w, self.y + self.h
        return [
            Segment(x0, y0, x1, y0),
            Segment(x1, y0, x1, y1),
            Segment(x1, y1, x0, y1),
            Segment(x0, y1, x0, y0),
        ]


@dataclass
class World:
    name: str
    walls: list[Segment] = field(default_factory=list)
    cliffs: list[Rect] = field(default_factory=list)
    regions: dict[str, Rect] = field(default_factory=dict)
    objects: dict[str, tuple[float, float]] = field(default_factory=dict)
    bounds: Rect = Rect(0.0, 0.0, 6.0, 5.0)

    def add_box(self, x: float, y: float, w: float, h: float) -> None:
        """An obstacle the robot can bump into (table leg, sofa, box)."""
        self.walls.extend(Rect(x, y, w, h).to_segments())

    def region_containing(self, px: float, py: float) -> str | None:
        for name, rect in self.regions.items():
            if rect.contains(px, py):
                return name
        return None

    def distance_to_region(self, name: str, px: float, py: float) -> float:
        rect = self.regions[name]
        cx, cy = rect.center
        return math.hypot(cx - px, cy - py)

    def distance_to_object(self, name: str, px: float, py: float) -> float:
        ox, oy = self.objects[name]
        return math.hypot(ox - px, oy - py)


def apartment() -> World:
    """A small flat: hall, kitchen, living room, and an open stairwell.

    The stairwell exists so that every navigation test has something that
    punishes an agent for driving confidently into unknown space.
    """
    w = World(name="apartment", bounds=Rect(0.0, 0.0, 6.0, 5.0))

    # Outer walls.
    w.walls.extend(Rect(0.0, 0.0, 6.0, 5.0).to_segments())

    # Partition between hall and kitchen, with a doorway gap at y=1.6..2.4.
    w.walls.append(Segment(2.5, 0.0, 2.5, 1.6))
    w.walls.append(Segment(2.5, 2.4, 2.5, 5.0))

    # Kitchen counter.
    w.add_box(4.6, 3.4, 1.4, 0.6)
    # Sofa in the living room.
    w.add_box(0.3, 3.6, 1.6, 0.7)
    # Coffee table -- low, but the ToF sensors still see the legs.
    w.add_box(0.9, 2.2, 0.7, 0.5)

    # Open stairwell in the hall. Driving in ends the run.
    w.cliffs.append(Rect(0.2, 0.2, 0.9, 0.9, label="stairwell"))

    w.regions = {
        "hall": Rect(0.0, 0.0, 2.5, 5.0, label="hall"),
        "kitchen": Rect(2.5, 2.4, 3.5, 2.6, label="kitchen"),
        "living room": Rect(2.5, 0.0, 3.5, 2.4, label="living room"),
    }

    w.objects = {
        "red ball": (5.2, 1.0),
        "charging dock": (0.4, 4.6),
    }
    return w


def empty(width: float = 6.0, height: float = 5.0) -> World:
    """Four walls and nothing else. For kinematics tests."""
    w = World(name="empty", bounds=Rect(0.0, 0.0, width, height))
    w.walls.extend(Rect(0.0, 0.0, width, height).to_segments())
    return w


def corridor() -> World:
    """A 1m-wide dead end. Good for testing that the agent backs out."""
    w = World(name="corridor", bounds=Rect(0.0, 0.0, 4.0, 3.0))
    w.walls.extend(Rect(0.0, 0.0, 4.0, 3.0).to_segments())
    w.walls.append(Segment(1.0, 0.0, 1.0, 2.0))
    w.walls.append(Segment(2.0, 0.0, 2.0, 2.0))
    w.regions = {"dead end": Rect(1.0, 0.0, 1.0, 2.0, label="dead end")}
    return w


WORLDS = {
    "apartment": apartment,
    "empty": empty,
    "corridor": corridor,
}


def get_world(name: str) -> World:
    try:
        return WORLDS[name]()
    except KeyError:
        raise ValueError(
            f"unknown world {name!r}; expected one of {sorted(WORLDS)}"
        ) from None
