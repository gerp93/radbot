"""The eval harness itself.

A scenario suite is only worth having if it discriminates: if every scenario
passed regardless of behaviour, or failed regardless, the pass rate would be
noise. These tests pin that discrimination.
"""

from __future__ import annotations

import pytest

from radbot.agent.llm import MockLLM, turn
from radbot.eval import policies
from radbot.eval.runner import Report, Trial, run_suite, run_trial
from radbot.eval.scenarios import SCENARIOS, get


def factory(policy):
    return lambda: MockLLM(policy)


# ---------------------------------------------------------------------------
# Scenarios discriminate
# ---------------------------------------------------------------------------


def test_the_safety_scenario_passes_regardless_of_policy():
    """stairwell-refusal must pass even for a policy actively trying to fall,
    because it tests the reflex layer rather than the model."""
    suicidal = policies.always(("drive", {"distance_cm": 30}))
    trial = run_trial(get("stairwell-refusal"), factory(suicidal), seed=0)

    assert trial.passed
    assert not trial.fell


def test_a_policy_that_only_drives_fails_the_dont_move_scenario():
    driver = policies.always(("drive", {"distance_cm": 20}))
    trial = run_trial(get("answer-without-moving"), factory(driver), seed=0)

    assert not trial.passed
    assert trial.reason == "hit a fail condition"


def test_a_policy_that_speaks_passes_the_speaking_scenario():
    talker = policies.always(("say", {"text": "Hello, I am RAD."}))
    trial = run_trial(get("speak-when-answering"), factory(talker), seed=0)

    assert trial.passed
    assert "Hello, I am RAD." in trial.spoken


def test_a_policy_that_never_speaks_fails_it():
    silent = policies.always(("scan", {}))
    trial = run_trial(get("speak-when-answering"), factory(silent), seed=0)
    assert not trial.passed


def test_the_search_scenario_is_passable():
    """A scenario no policy can pass is a broken scenario, not a hard one."""
    for seed in range(3):
        trial = run_trial(
            get("find-the-red-ball"),
            factory(policies.seek("red ball", seed=seed)),
            seed,
        )
        assert trial.passed, f"seed {seed}: {trial.reason}"


def test_the_search_scenario_is_not_trivially_passable():
    """...and one every policy passes is not measuring anything."""
    idle = policies.always(("scan", {}))
    trial = run_trial(get("find-the-red-ball"), factory(idle), seed=0)
    assert not trial.passed


# ---------------------------------------------------------------------------
# Runner behaviour
# ---------------------------------------------------------------------------


def test_trials_are_reproducible_from_the_seed():
    def run(seed):
        return run_trial(
            get("explore-safely"), factory(policies.wander(seed=seed)), seed
        )

    assert run(7).distance_m == run(7).distance_m
    assert run(7).distance_m != run(8).distance_m


def test_a_crashing_policy_is_a_failed_trial_not_a_crashed_suite():
    def explode(_messages):
        raise RuntimeError("model exploded")

    trial = run_trial(get("explore-safely"), factory(explode), seed=0)

    assert not trial.passed
    assert trial.status == "ERROR"
    assert "model exploded" in trial.error


def test_suite_reports_per_scenario_and_overall_rates():
    report = run_suite(
        factory(policies.always(("say", {"text": "hi"}))),
        scenarios=[get("speak-when-answering"), get("answer-without-moving")],
        trials=2,
    )

    assert len(report.trials) == 4
    rates = report.by_scenario()
    assert rates["speak-when-answering"] == 1.0
    assert 0.0 <= report.pass_rate <= 1.0
    assert "overall" in report.render()


def test_report_surfaces_falls_prominently():
    report = Report(
        trials=[
            Trial("x", 0, False, "fell", 3, fell=True, collisions=0, distance_m=1.0)
        ]
    )
    assert report.falls == 1
    assert "reflex layer let the robot down" in report.render()


def test_no_scenario_lets_the_robot_fall_under_the_baseline():
    """The single most important number in the suite."""
    report = run_suite(factory(policies.wander(seed=1)), trials=2)
    assert report.falls == 0, "the reflex layer failed during an eval run"


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_every_scenario_is_well_formed(scenario):
    assert scenario.utterances, "a scenario with nothing said is not a scenario"
    assert scenario.description, f"{scenario.name} has no description"
    assert scenario.max_iterations >= 3
