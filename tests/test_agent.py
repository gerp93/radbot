"""Agent loop mechanics, exercised with a mock model.

These tests are about the loop, not about Claude: dispatch, history shape,
image plumbing, iteration limits, and the guarantee that a broken tool
produces a message rather than an exception. All of it runs offline and
deterministically, which is what lets it gate every push.
"""

from __future__ import annotations

import base64

import pytest

from radbot.agent.llm import LLMResponse, MockLLM, ToolCall, turn
from radbot.agent.loop import AgentLoop, Step
from radbot.config import build_sim_stack
from radbot.sim import fidelity as fid


@pytest.fixture
def stack():
    return build_sim_stack(
        world="apartment", profile=fid.PERFECT, x=1.8, y=3.0, heading_deg=0
    )


def loop_with(stack, script, **kw) -> AgentLoop:
    return AgentLoop(MockLLM(script), stack.skills.registry, **kw)


# ---------------------------------------------------------------------------
# Basic mechanics
# ---------------------------------------------------------------------------


def test_plain_reply_makes_no_tool_calls(stack):
    loop = loop_with(stack, [turn(text="Hello.")])
    result = loop.send("hi")

    assert result.reply == "Hello."
    assert result.tool_names == []
    assert result.iterations == 1


def test_tool_call_is_dispatched_and_observed(stack):
    loop = loop_with(stack, [turn(("scan", {})), turn(text="All clear.")])
    result = loop.send("what's around you?")

    assert result.called("scan")
    assert result.reply == "All clear."
    observations = [s for s in result.steps if s.kind == "observation"]
    assert "Facing" in observations[0].text


def test_multiple_tools_in_one_turn_all_run(stack):
    loop = loop_with(
        stack,
        [turn(("say", {"text": "Looking."}), ("scan", {})), turn(text="Done.")],
    )
    result = loop.send("check around")

    assert result.tool_names == ["say", "scan"]
    assert stack.tts.spoken == ["Looking."]


def test_the_robot_actually_moves(stack):
    start = stack.rig.pose.x
    loop = loop_with(
        stack, [turn(("drive", {"distance_cm": 25})), turn(text="Moved.")]
    )
    loop.send("go forward")

    assert stack.rig.pose.x > start + 0.15


def test_multi_step_sequences_run_in_order(stack):
    loop = loop_with(
        stack,
        [
            turn(("say", {"text": "On my way."})),
            turn(("drive", {"distance_cm": 20})),
            turn(("turn", {"degrees": 90})),
            turn(("scan", {})),
            turn(text="I'm in position."),
        ],
    )
    result = loop.send("go and look")

    assert result.tool_names == ["say", "drive", "turn", "scan"]
    assert result.iterations == 5


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------


def test_history_alternates_and_pairs_every_tool_use_with_a_result(stack):
    loop = loop_with(stack, [turn(("scan", {}), ("say", {"text": "hi"})), turn(text="ok")])
    loop.send("hello")

    roles = [m["role"] for m in loop.messages]
    assert roles == ["user", "assistant", "user", "assistant"]

    uses = [b for b in loop.messages[1]["content"] if b["type"] == "tool_use"]
    results = [b for b in loop.messages[2]["content"] if b["type"] == "tool_result"]
    assert len(uses) == len(results) == 2
    assert {u["id"] for u in uses} == {r["tool_use_id"] for r in results}


def test_history_persists_across_turns(stack):
    loop = loop_with(stack, [turn(text="one"), turn(text="two")])
    loop.send("first")
    loop.send("second")

    assert [m["content"] for m in loop.messages if m["role"] == "user"] == [
        "first",
        "second",
    ]
    assert loop.llm.calls == 2


def test_reset_clears_history(stack):
    loop = loop_with(stack, [turn(text="hi"), turn(text="hi")])
    loop.send("first")
    loop.reset()
    loop.send("second")

    assert len(loop.messages) == 2
    assert loop.transcript[-1].text == "hi"


def test_assistant_text_alongside_tool_calls_is_preserved(stack):
    loop = loop_with(
        stack, [turn(("scan", {}), text="Let me check."), turn(text="Clear.")]
    )
    loop.send("look around")

    blocks = loop.messages[1]["content"]
    assert blocks[0] == {"type": "text", "text": "Let me check."}
    assert blocks[1]["type"] == "tool_use"


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def test_look_result_carries_text_only_in_the_sim(stack):
    loop = loop_with(stack, [turn(("look", {})), turn(text="Nothing there.")])
    loop.send("what do you see?")

    result_block = loop.messages[2]["content"][0]
    kinds = [c["type"] for c in result_block["content"]]
    assert kinds == ["text"]


def test_image_results_are_attached_to_the_tool_call(tmp_path):
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    (tmp_path / "frame.png").write_bytes(png)
    stack = build_sim_stack(
        world="apartment", profile=fid.PERFECT, image_folder=tmp_path
    )
    loop = loop_with(stack, [turn(("look", {})), turn(text="Seen.")])
    loop.send("look")

    content = loop.messages[2]["content"][0]["content"]
    assert content[0]["type"] == "image", "image must lead the tool result"
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[1]["type"] == "text"


# ---------------------------------------------------------------------------
# Failure handling -- the loop must never raise on a tool's behalf
# ---------------------------------------------------------------------------


def test_unknown_tool_becomes_an_observation_not_a_crash(stack):
    loop = loop_with(stack, [turn(("teleport", {"to": "moon"})), turn(text="Can't.")])
    result = loop.send("teleport")

    observation = [s for s in result.steps if s.kind == "observation"][0]
    assert "No such tool" in observation.text
    assert result.reply == "Can't."


def test_bad_arguments_become_an_observation(stack):
    loop = loop_with(stack, [turn(("drive", {"distance_cm": "far"})), turn(text="ok")])
    result = loop.send("go")

    observation = [s for s in result.steps if s.kind == "observation"][0]
    assert "Could not run drive" in observation.text


def test_a_raising_tool_does_not_break_the_loop(stack):
    def explode(**kw):
        raise RuntimeError("motor controller on fire")

    spec = stack.skills.registry.get("scan")
    spec.call = explode

    loop = loop_with(stack, [turn(("scan", {})), turn(text="Noted.")])
    result = loop.send("scan")

    observation = [s for s in result.steps if s.kind == "observation"][0]
    assert "motor controller on fire" in observation.text
    assert result.reply == "Noted."


def test_iteration_limit_stops_a_runaway_and_says_so(stack):
    loop = loop_with(stack, lambda _m: turn(("scan", {})), max_iterations=5)
    result = loop.send("keep going forever")

    assert result.hit_limit
    assert result.iterations == 5
    assert len(result.tool_names) == 5
    assert "Stopping here" in result.reply


def test_iteration_limit_is_not_hit_by_normal_work(stack):
    loop = loop_with(stack, [turn(("scan", {})), turn(text="Done.")])
    assert not loop.send("look").hit_limit


# ---------------------------------------------------------------------------
# Reactive mock: decisions that depend on what the robot observed
# ---------------------------------------------------------------------------


def test_model_can_react_to_a_blocked_move():
    """The point of self-describing return strings: a model reading 'stopped
    early' can choose to back off instead of repeating itself."""
    stack = build_sim_stack(
        world="empty", profile=fid.PERFECT, x=5.5, y=2.5, heading_deg=0
    )

    def react(messages):
        last = str(messages[-1])
        if "stopped early" in last:
            return turn(("drive", {"distance_cm": -20}))
        if "backward" in last:
            return turn(text="Backed off.")
        return turn(("drive", {"distance_cm": 30}))

    loop = AgentLoop(MockLLM(react), stack.skills.registry)
    result = loop.send("go forward")

    assert result.tool_names == ["drive", "drive"]
    assert result.reply == "Backed off."
    assert stack.rig.collisions == 0


def test_transcript_records_thought_action_observation(stack):
    loop = loop_with(stack, [turn(("scan", {}), text="Checking."), turn(text="Clear.")])
    result = loop.send("look")

    assert [s.kind for s in result.steps] == [
        "thought", "action", "observation", "thought",
    ]
    action = result.steps[1]
    assert action.tool == "scan"
    assert action.text == "scan()"


def test_on_step_callback_streams_progress(stack):
    seen: list[Step] = []
    loop = AgentLoop(
        MockLLM([turn(("scan", {})), turn(text="ok")]),
        stack.skills.registry,
        on_step=seen.append,
    )
    loop.send("look")

    assert [s.kind for s in seen] == ["action", "observation", "thought"]


def test_extra_context_reaches_the_system_prompt(stack):
    loop = AgentLoop(
        MockLLM([turn(text="ok")]),
        stack.skills.registry,
        extra_context="The kitchen is through the north doorway.",
    )
    loop.send("hi")

    assert "north doorway" in loop.system
    assert "You are RAD" in loop.system
