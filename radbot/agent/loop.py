"""The agent loop: user speech in, tool calls out, robot moves.

The loop owns three things the model must not: the iteration cap, the
conversation history, and the guarantee that a failing tool produces a message
rather than an exception. A crashed loop leaves a robot mid-motion with nobody
driving it, so nothing in here is allowed to raise on a tool's behalf.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from radbot.agent.llm import LLMClient, LLMResponse, ToolCall
from radbot.agent.prompts import system_prompt
from radbot.skills.registry import ToolRegistry, ToolResult

MAX_ITERATIONS = 12
"""Tool-use rounds per user utterance. A robot that has taken twelve actions
without answering is stuck, and should say so rather than continue silently."""


@dataclass
class Step:
    """One entry in the visible transcript, for the UI and the eval runner."""

    kind: str  # "thought" | "action" | "observation"
    text: str
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnResult:
    reply: str
    """The model's final prose. Not spoken -- see `spoken`."""
    steps: list[Step] = field(default_factory=list)
    iterations: int = 0
    hit_limit: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [s.tool for s in self.steps if s.kind == "action"]

    def called(self, name: str) -> bool:
        return name in self.tool_names


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        extra_context: str = "",
        max_iterations: int = MAX_ITERATIONS,
        on_step: Callable[[Step], None] | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.system = system_prompt(extra_context)
        self.max_iterations = max_iterations
        self.on_step = on_step
        self.messages: list[dict[str, Any]] = []
        self.transcript: list[Step] = []

    def reset(self) -> None:
        self.messages.clear()
        self.transcript.clear()

    def send(self, user_text: str) -> TurnResult:
        """Run one user utterance to completion."""
        self.messages.append({"role": "user", "content": user_text})
        steps: list[Step] = []
        tools = self.registry.schemas()

        for iteration in range(1, self.max_iterations + 1):
            response = self.llm.respond(self.system, tools, self.messages)

            if response.text:
                self._record(Step("thought", response.text), steps)

            if not response.wants_tools:
                self.messages.append(
                    {"role": "assistant", "content": response.text or "(no reply)"}
                )
                return TurnResult(response.text, steps, iteration)

            self.messages.append(
                {"role": "assistant", "content": _assistant_blocks(response)}
            )
            results = [self._run(call, steps) for call in response.tool_calls]
            self.messages.append({"role": "user", "content": results})

        # Out of iterations. Say so rather than leaving the user with silence.
        note = (
            "I have taken several actions without finishing. Stopping here so "
            "I do not keep going on my own."
        )
        self._record(Step("thought", note), steps)
        self.messages.append({"role": "assistant", "content": note})
        return TurnResult(note, steps, self.max_iterations, hit_limit=True)

    # -- internals -------------------------------------------------------
    def _run(self, call: ToolCall, steps: list[Step]) -> dict[str, Any]:
        self._record(
            Step("action", _describe(call), tool=call.name, arguments=call.arguments),
            steps,
        )
        result = self.registry.dispatch(call.name, call.arguments)
        self._record(Step("observation", result.text, tool=call.name), steps)
        return _tool_result_block(call.id, result)

    def _record(self, step: Step, steps: list[Step]) -> None:
        steps.append(step)
        self.transcript.append(step)
        if self.on_step:
            self.on_step(step)


def _describe(call: ToolCall) -> str:
    if not call.arguments:
        return f"{call.name}()"
    args = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
    return f"{call.name}({args})"


def _assistant_blocks(response: LLMResponse) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if response.text:
        blocks.append({"type": "text", "text": response.text})
    for call in response.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.arguments,
            }
        )
    return blocks


def _tool_result_block(call_id: str, result: ToolResult) -> dict[str, Any]:
    """A tool result carries an image when the robot looked.

    Sending the frame back as the tool's result -- rather than as a fresh user
    message -- is what keeps the image attached to the action that produced it.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": result.text}]
    if result.image_b64:
        content.insert(
            0,
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": result.image_media_type,
                    "data": result.image_b64,
                },
            },
        )
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}
