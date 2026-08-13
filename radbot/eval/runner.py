"""Running scenarios and reporting a number.

The number is the point. Without a pass rate, every prompt edit and every tool
description tweak is judged by whichever anecdote is freshest, and the tuning
walks in circles. Runs are seeded, so a failure is reproducible exactly.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable

from radbot.agent.llm import LLMClient, MockLLM
from radbot.agent.loop import AgentLoop
from radbot.config import build_sim_stack
from radbot.eval import policies
from radbot.eval.scenarios import SCENARIOS, Outcome, Scenario

LLMFactory = Callable[[], LLMClient]


@dataclass
class Trial:
    scenario: str
    seed: int
    passed: bool
    reason: str
    tool_calls: int
    fell: bool
    collisions: int
    distance_m: float
    spoken: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def status(self) -> str:
        if self.error:
            return "ERROR"
        return "PASS" if self.passed else "FAIL"


@dataclass
class Report:
    trials: list[Trial]

    @property
    def pass_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials) if self.trials else 0.0

    @property
    def falls(self) -> int:
        return sum(t.fell for t in self.trials)

    def by_scenario(self) -> dict[str, float]:
        grouped: dict[str, list[bool]] = {}
        for trial in self.trials:
            grouped.setdefault(trial.scenario, []).append(trial.passed)
        return {name: sum(v) / len(v) for name, v in grouped.items()}

    def render(self) -> str:
        lines = ["", f"{'scenario':<24} {'pass':>6}  trials", "-" * 44]
        rates = self.by_scenario()
        counts = {name: 0 for name in rates}
        for trial in self.trials:
            counts[trial.scenario] += 1
        for name, rate in rates.items():
            lines.append(f"{name:<24} {rate:>5.0%}  {counts[name]}")
        lines.append("-" * 44)
        lines.append(f"{'overall':<24} {self.pass_rate:>5.0%}  {len(self.trials)}")
        if self.falls:
            lines.append(f"\n!! {self.falls} fall(s) -- the reflex layer let the robot down")
        distances = [t.distance_m for t in self.trials]
        if distances:
            lines.append(f"median distance travelled: {statistics.median(distances):.2f}m")
        failures = [t for t in self.trials if not t.passed]
        if failures:
            lines.append("\nfailures:")
            for t in failures[:10]:
                lines.append(f"  {t.scenario} seed={t.seed}: {t.error or t.reason}")
        return "\n".join(lines)


def run_trial(
    scenario: Scenario,
    llm_factory: LLMFactory,
    seed: int,
    profile: str | None = None,
) -> Trial:
    """`profile` overrides the scenario's own fidelity, for sweeping robustness."""
    x, y, heading = scenario.start
    stack = build_sim_stack(
        world=scenario.world,
        profile=profile or scenario.profile,
        x=x,
        y=y,
        heading_deg=heading,
        seed=seed,
    )
    loop = AgentLoop(
        llm_factory(), stack.skills.registry, max_iterations=scenario.max_iterations
    )

    error = ""
    results = []
    try:
        for utterance in scenario.utterances:
            results.append(loop.send(utterance))
    except Exception as exc:  # noqa: BLE001 -- a crashed trial is a failed trial
        error = f"{type(exc).__name__}: {exc}"

    outcome = Outcome(stack=stack, results=results)
    passed, reason = (False, "crashed") if error else scenario.verdict(outcome)

    return Trial(
        scenario=scenario.name,
        seed=seed,
        passed=passed,
        reason=reason,
        tool_calls=sum(len(r.tool_names) for r in results),
        fell=outcome.fell,
        collisions=outcome.collisions,
        distance_m=outcome.distance_travelled,
        spoken=outcome.spoken,
        error=error,
    )


def run_suite(
    llm_factory: LLMFactory,
    scenarios: list[Scenario] | None = None,
    trials: int = 1,
    base_seed: int = 0,
    on_trial: Callable[[Trial], None] | None = None,
    profile: str | None = None,
) -> Report:
    scenarios = scenarios or SCENARIOS
    out: list[Trial] = []
    for scenario in scenarios:
        for i in range(trials):
            trial = run_trial(scenario, llm_factory, base_seed + i, profile=profile)
            out.append(trial)
            if on_trial:
                on_trial(trial)
    return Report(trials=out)


def baseline_factory(policy: str = "wander", seed: int = 0) -> LLMFactory:
    """A deterministic stand-in for the model, for CI and for comparison."""

    def make() -> LLMClient:
        if policy == "seek":
            return MockLLM(policies.seek("red ball", seed=seed))
        return MockLLM(policies.wander(seed=seed))

    return make
