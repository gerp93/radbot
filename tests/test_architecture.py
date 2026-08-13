"""Structural rules that are easy to break and expensive to notice.

Each of these encodes a decision from the design rather than a behaviour, so
the failure message explains the decision -- a future edit that trips one of
these should be a deliberate choice, not a surprise.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from radbot.config import build_sim_stack

PACKAGE = Path(__file__).resolve().parent.parent / "radbot"
CLOCK_EXEMPT = {"hal", "sim"}
"""Only these subpackages may touch the wall clock. Everything else takes an
injected Clock, which is what lets a 60-second scenario run in 0.4s."""


def python_files() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _names(nodes) -> set[str]:
    found = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def imports_in(path: Path) -> set[str]:
    """Every import, at any scope."""
    return _names(ast.walk(ast.parse(path.read_text(), filename=str(path))))


def module_level_imports(path: Path) -> set[str]:
    """Only imports that run at import time.

    Lazy imports inside a function are the intended pattern for optional
    hardware dependencies, so they must not be flagged.
    """
    return _names(ast.parse(path.read_text(), filename=str(path)).body)


@pytest.mark.parametrize("path", python_files(), ids=lambda p: p.name)
def test_only_the_hal_and_sim_may_import_time(path):
    subpackage = path.relative_to(PACKAGE).parts[0]
    if subpackage in CLOCK_EXEMPT:
        return
    assert "time" not in imports_in(path), (
        f"{path.relative_to(PACKAGE)} imports `time` directly. Take a Clock "
        "instead -- a real `time.sleep` in the agent path makes every scenario "
        "run in wall-clock seconds and makes the eval suite unusable."
    )


def test_the_agent_layer_does_not_reach_into_the_simulator():
    """Anything in agent/ that imports radbot.sim would work in simulation and
    break on hardware, which is the one failure this project exists to avoid."""
    for path in (PACKAGE / "agent").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            module = getattr(node, "module", None) or ""
            if isinstance(node, ast.ImportFrom) and module.startswith("radbot.sim"):
                pytest.fail(
                    f"{path.name} imports {module}. The agent must not be able "
                    "to tell whether it is driving a simulation or a robot."
                )


def test_hardware_dependencies_are_not_imported_at_module_scope():
    """A desktop install has no pyserial or picamera2. Importing them at the
    top of a module would break `python -m radbot` on a laptop."""
    hardware = {"serial", "picamera2", "gpiozero", "lgpio", "faster_whisper"}
    for path in python_files():
        leaked = module_level_imports(path) & hardware
        assert not leaked, (
            f"{path.relative_to(PACKAGE)} imports {leaked} at module scope; "
            "move it inside the function that needs it"
        )


def test_every_exposed_tool_has_a_description():
    """The docstring is the tool description the model actually reads. An
    undocumented tool is an uncallable one."""
    stack = build_sim_stack(world="empty")
    for schema in stack.skills.registry.schemas():
        description = schema["description"]
        assert len(description) > 40, f"{schema['name']} is barely documented"
        assert "\n" in description, (
            f"{schema['name']} has a one-line description; the model needs to "
            "know the constraints and failure modes, not just the verb"
        )


def test_every_tool_argument_is_described():
    stack = build_sim_stack(world="empty")
    for schema in stack.skills.registry.schemas():
        for name, prop in schema["input_schema"].get("properties", {}).items():
            assert prop.get("description"), (
                f"{schema['name']}.{name} has no description"
            )


def test_motion_tools_advertise_their_bounds():
    """If the bounds are not in the schema, the model plans moves it cannot
    make and learns the limits only by being clamped."""
    stack = build_sim_stack(world="empty")
    schemas = {s["name"]: s for s in stack.skills.registry.schemas()}
    for tool, field in (("drive", "distance_cm"), ("turn", "degrees")):
        prop = schemas[tool]["input_schema"]["properties"][field]
        assert "minimum" in prop and "maximum" in prop, f"{tool}.{field} is unbounded"
