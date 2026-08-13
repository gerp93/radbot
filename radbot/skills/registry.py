"""Turning Python functions into Claude tools.

Two schemas are derived from every skill, and the difference between them is
the whole philosophy of this layer:

* The **advertised** schema keeps the numeric bounds, so the model can see
  that `drive` accepts -30..30 and plan accordingly.
* The **validation** schema strips them, so an out-of-range argument is never
  an exception. The skill clamps it and says so in the return string.

Rejecting `drive(500)` teaches the model nothing. Answering "moved 30cm
(capped from 500)" teaches it the shape of its own body.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Annotated, Any, Callable, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ValidationError, create_model


@dataclass
class ToolResult:
    """What a skill hands back. Text always; an image when it looked."""

    text: str
    image_b64: str | None = None
    image_media_type: str = "image/jpeg"

    @staticmethod
    def coerce(value: "str | ToolResult") -> "ToolResult":
        return value if isinstance(value, ToolResult) else ToolResult(text=str(value))


def tool(fn: Callable) -> Callable:
    """Mark a method as a skill exposed to the agent."""
    fn._radbot_tool = True  # type: ignore[attr-defined]
    return fn


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    call: Callable[..., ToolResult]
    validator: type[BaseModel]

    def invoke(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            parsed = self.validator(**(arguments or {}))
        except ValidationError as exc:
            # Malformed arguments come back as text, never as an exception.
            # A crashed agent loop cannot recover; a model reading an error
            # message can.
            return ToolResult(text=f"Could not run {self.name}: {_brief(exc)}")
        try:
            return ToolResult.coerce(self.call(**parsed.model_dump()))
        except Exception as exc:  # noqa: BLE001 -- the loop must survive skills
            return ToolResult(text=f"{self.name} failed: {type(exc).__name__}: {exc}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def add(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """Anthropic tool definitions, stable-ordered so prompt caching hits."""
        return [
            {
                "name": s.name,
                "description": s.description,
                "input_schema": s.input_schema,
            }
            for s in sorted(self._tools.values(), key=lambda s: s.name)
        ]

    def dispatch(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                text=f"No such tool {name!r}. Available: {', '.join(self.names)}."
            )
        return spec.invoke(arguments)


def build_registry(obj: object) -> ToolRegistry:
    """Collect every @tool-marked method on `obj` into a registry."""
    registry = ToolRegistry()
    for name in dir(obj):
        if name.startswith("_"):
            continue
        member = getattr(obj, name)
        if callable(member) and getattr(member, "_radbot_tool", False):
            registry.add(_spec_for(name, member))
    return registry


def _spec_for(name: str, bound_method: Callable) -> ToolSpec:
    doc = inspect.getdoc(bound_method) or ""
    advertised, validator = _models_for(name, bound_method)
    return ToolSpec(
        name=name,
        description=doc,
        input_schema=_clean_schema(advertised.model_json_schema()),
        call=bound_method,
        validator=validator,
    )


def _models_for(name: str, fn: Callable) -> tuple[type[BaseModel], type[BaseModel]]:
    """Build the advertised (constrained) and validation (lenient) models."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn, include_extras=True)

    advertised_fields: dict[str, Any] = {}
    lenient_fields: dict[str, Any] = {}

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "return"):
            continue
        annotation = hints.get(param_name, str)
        default = ... if param.default is inspect.Parameter.empty else param.default
        advertised_fields[param_name] = (annotation, default)
        lenient_fields[param_name] = (_bare(annotation), default)

    advertised = create_model(f"{name}_args", **advertised_fields)
    lenient = create_model(f"{name}_args_lenient", **lenient_fields)
    return advertised, lenient


def _bare(annotation: Any) -> Any:
    """Strip Annotated[...] metadata, leaving the plain type.

    This is what removes the ge/le constraints from the validation model, so
    out-of-range arguments reach the skill and get clamped rather than raising.
    """
    if get_origin(annotation) is Annotated:
        return get_args(annotation)[0]
    return annotation


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's titles -- they are noise in every prompt, every turn."""
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def _brief(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err["loc"]) or "argument"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
