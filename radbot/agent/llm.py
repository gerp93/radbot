"""The model behind the robot's decisions.

One interface, three implementations. `MockLLM` is what runs in CI: it makes
the loop mechanics -- dispatch, error handling, iteration limits, image
plumbing -- testable without an API key, without cost, and deterministically.
`ClaudeClient` is what tests whether the tool descriptions and return strings
are any good, which is a different question and cannot be answered offline.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_MODEL = "claude-sonnet-5"
"""Fast and cheap enough for a chatty robot. claude-opus-5 is worth the swap
for multi-step physical tasks; both are configurable at the CLI."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    """The model's visible prose. This is reasoning, not speech -- nothing
    here reaches the person unless the model also calls `say`."""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class LLMClient(ABC):
    @abstractmethod
    def respond(
        self,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------


def turn(
    *calls: tuple[str, dict[str, Any]], text: str = "", stop: str | None = None
) -> LLMResponse:
    """Build one scripted model turn: some tool calls, or a final answer."""
    tool_calls = [
        ToolCall(id=f"call_{i}", name=name, arguments=args)
        for i, (name, args) in enumerate(calls)
    ]
    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=stop or ("tool_use" if tool_calls else "end_turn"),
    )


class MockLLM(LLMClient):
    """Replays a script, or delegates to a function of the message history.

    The callable form is what makes reactive tests possible: a mock that reads
    the last tool result and decides what to do next exercises the loop the
    way a real model would, still without a network call.
    """

    def __init__(
        self,
        script: list[LLMResponse] | Callable[[list[dict[str, Any]]], LLMResponse],
        exhausted: str = "Done.",
    ) -> None:
        self._script = script
        self._exhausted = exhausted
        self.calls = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def respond(self, system, tools, messages) -> LLMResponse:
        self.calls += 1
        self.seen_messages.append(messages)
        if callable(self._script):
            return self._script(messages)
        if self.calls <= len(self._script):
            return self._script[self.calls - 1]
        return LLMResponse(text=self._exhausted)


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------


class ClaudeClient(LLMClient):
    """Real Messages API with tool use.

    The system prompt and tool definitions are large, static, and resent on
    every step of every turn, so both are marked for caching. Without it, a
    ten-step navigation turn pays full price for the same 2k tokens ten times.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
        api_key: str | None = None,
    ) -> None:
        import anthropic  # noqa: PLC0415 -- keeps the import off the sim path

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Use --llm mock to run without one."
            )
        self._client = anthropic.Anthropic(api_key=key)
        self.model = model
        self.max_tokens = max_tokens
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}

    def respond(self, system, tools, messages) -> LLMResponse:
        cached_tools = _with_cache_breakpoint(tools)
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=cached_tools,
            messages=messages,
        )
        self._record(response)

        text_parts, calls = [], []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                )
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=calls,
            stop_reason=response.stop_reason or "end_turn",
        )

    def _record(self, response) -> None:
        u = response.usage
        self.usage["input"] += getattr(u, "input_tokens", 0) or 0
        self.usage["output"] += getattr(u, "output_tokens", 0) or 0
        self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        self.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0


def _with_cache_breakpoint(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the end of the tool block as cacheable.

    Tools must keep a stable order for this to hit, which is why the registry
    sorts them rather than relying on definition order.
    """
    if not tools:
        return tools
    out = [dict(t) for t in tools]
    out[-1]["cache_control"] = {"type": "ephemeral"}
    return out
