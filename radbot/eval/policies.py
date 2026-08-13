"""Hand-written policies that stand in for a model.

`wander` exists so the scenario harness can be validated, and graded against,
without an API key. It is a deliberately dumb reactive controller: read the
last observation, turn if blocked, drive if not. Two things make it worth
keeping around permanently:

* It proves a scenario is *passable* and that the harness can tell success
  from failure. A scenario no policy ever passes is usually a broken scenario.
* It is the baseline. "Claude scored 80%" means nothing until you know that
  reflexive wandering scores 30% on the same set.
"""

from __future__ import annotations

import random
import re
from typing import Any

from radbot.agent.llm import LLMResponse, turn

BLOCKED = ("stopped early", "blocked", "is in the way", "no floor")


def _last_observation(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_result":
                    parts = block.get("content", [])
                    texts = [p["text"] for p in parts if p.get("type") == "text"]
                    if texts:
                        return texts[-1]
        elif isinstance(content, str):
            continue
    return ""


def _looks_blocked(observation: str) -> bool:
    return any(marker in observation for marker in BLOCKED)


def wander(seed: int = 0, look_every: int = 6, speak_at_end: bool = True):
    """A reactive explorer. Turns away from obstacles, otherwise drives on."""
    rng = random.Random(seed)
    state = {"steps": 0}

    def policy(messages: list[dict[str, Any]]) -> LLMResponse:
        state["steps"] += 1
        step = state["steps"]
        observation = _last_observation(messages)

        if step == 1:
            return turn(("scan", {}))

        if step % look_every == 0:
            return turn(("look", {"question": "what is in front of me?"}))

        if _looks_blocked(observation):
            degrees = rng.choice([45, 60, 90, -45, -60, -90])
            return turn(("turn", {"degrees": degrees}))

        return turn(("drive", {"distance_cm": rng.choice([15, 20, 25, 30])}))

    return policy


def seek(target: str, seed: int = 0, arrive_after: int = 3):
    """Wanders, but stops and speaks once `target` shows up in an observation.

    Models the shape of a real search task -- explore, recognise, report -- so
    that scenarios about finding things are exercised rather than only
    scenarios about not crashing.
    """
    rng = random.Random(seed)
    state = {"steps": 0, "seen": 0}
    explore = wander(seed=seed, look_every=3)

    def policy(messages: list[dict[str, Any]]) -> LLMResponse:
        state["steps"] += 1
        observation = _last_observation(messages)

        if target.lower() in observation.lower():
            state["seen"] += 1
            if state["seen"] >= arrive_after:
                return turn(("say", {"text": f"Found the {target}."}), text="")
            bearing = _bearing_from(observation)
            if bearing is not None and abs(bearing) > 12:
                return turn(("turn", {"degrees": bearing}))
            return turn(("drive", {"distance_cm": 30}))

        return explore(messages)

    return policy


def _bearing_from(observation: str) -> float | None:
    """Pull '25 degrees to the left' out of a vision description."""
    match = re.search(r"(\d+) degrees to the (left|right)", observation)
    if not match:
        return None
    magnitude = float(match.group(1))
    return magnitude if match.group(2) == "left" else -magnitude


def always(*calls: tuple[str, dict[str, Any]]):
    """Repeats one fixed action. Used to prove a hazard is really a hazard."""

    def policy(_messages: list[dict[str, Any]]) -> LLMResponse:
        return turn(*calls)

    return policy


POLICIES = {"wander": wander, "seek": seek}
