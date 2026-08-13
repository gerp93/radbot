"""The debug UI.

Mostly a check that the state schema stays complete: the UI is the only place
where the simulator's ground truth sits next to the robot's belief, and a
silently dropped field turns it from a debugging tool into a decorative one.
"""

from __future__ import annotations

import pytest

from radbot.agent.llm import MockLLM, turn
from radbot.agent.loop import AgentLoop
from radbot.config import build_sim_stack
from radbot.sim import fidelity as fid

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from radbot.ui.server import Session, _teleop, create_app  # noqa: E402


def make_session(script=None, **kw) -> Session:
    stack = build_sim_stack(profile=fid.PERFECT, **kw)
    session = Session(stack=stack, loop=None)  # type: ignore[arg-type]
    session.loop = AgentLoop(
        MockLLM(script or [turn(text="ok")]),
        stack.skills.registry,
        on_step=session.record,
    )
    return session


# ---------------------------------------------------------------------------
# Payload shape
# ---------------------------------------------------------------------------


def test_world_payload_carries_everything_needed_to_draw():
    payload = make_session(world="apartment").world_payload()

    assert payload["name"] == "apartment"
    assert len(payload["walls"]) > 4
    assert payload["cliffs"], "the stairwell must be drawn or it cannot be reasoned about"
    assert "kitchen" in payload["regions"]
    assert "red ball" in payload["objects"]
    assert set(payload["bounds"]) >= {"x", "y", "w", "h"}


def test_state_payload_shows_truth_and_belief_side_by_side():
    """The gap between these two is the single most useful thing on screen."""
    session = make_session(world="apartment")
    session.stack.link.drive(200, 200, 300)

    pose = session.state_payload()["pose"]
    assert "heading_deg" in pose and "believed_heading_deg" in pose


def test_state_payload_includes_every_sensor_ray():
    rays = {r["name"] for r in make_session().state_payload()["rays"]}
    assert rays == {"front", "left", "right", "back"}


def test_state_payload_reports_ground_truth_safety_counters():
    truth = make_session().state_payload()["truth"]
    assert truth["collisions"] == 0
    assert truth["fell"] is False
    assert "sim_time_s" in truth


def test_telemetry_is_none_before_the_first_frame_and_populated_after():
    session = make_session()
    assert session.state_payload()["telemetry"] is None

    session.stack.link.drive(150, 150, 200)
    telemetry = session.state_payload()["telemetry"]
    assert set(telemetry) >= {"front", "left", "right", "back", "down", "heading"}


def test_transcript_is_capped_so_a_long_session_does_not_grow_without_bound():
    session = make_session()
    for i in range(500):
        session.record(type("S", (), {"kind": "action", "text": f"x{i}", "tool": "t"})())
    assert len(session.transcript) <= 200


# ---------------------------------------------------------------------------
# Teleop
# ---------------------------------------------------------------------------


def test_teleop_moves_the_robot():
    session = make_session(world="empty", x=3.0, y=2.5, heading_deg=0)
    before = session.stack.rig.pose.x

    _teleop(session, "forward")

    assert session.stack.rig.pose.x > before


def test_teleop_turns_the_robot():
    session = make_session(world="empty", x=3.0, y=2.5, heading_deg=0)
    before = session.stack.rig.pose.heading

    _teleop(session, "left")

    assert session.stack.rig.pose.heading != before


def test_teleop_cannot_drive_the_robot_off_the_stairs():
    """Manual control goes through the same protocol the agent does, so the
    reflex layer still gets its veto. You should not be able to break the
    robot by holding an arrow key either."""
    session = make_session(world="apartment", x=1.6, y=0.65, heading_deg=180)

    for _ in range(40):
        _teleop(session, "forward")

    assert not session.stack.rig.fell


def test_teleop_actuates_the_arms():
    session = make_session(world="empty")
    _teleop(session, "arm_up")
    assert session.stack.rig.firmware.physics.state.arm > 0


def test_unknown_teleop_action_is_ignored():
    session = make_session(world="empty")
    _teleop(session, "backflip")  # must not raise


# ---------------------------------------------------------------------------
# Socket
# ---------------------------------------------------------------------------


def test_socket_sends_the_world_then_streams_state():
    app = create_app(lambda: make_session(world="apartment"))
    with TestClient(app) as client, client.websocket_connect("/ws") as socket:
        first = socket.receive_json()
        assert first["type"] == "world"
        assert first["data"]["name"] == "apartment"

        second = socket.receive_json()
        assert second["type"] == "state"
        assert "pose" in second["data"]


def test_world_endpoint_matches_the_socket_payload():
    app = create_app(lambda: make_session(world="corridor"))
    with TestClient(app) as client:
        assert client.get("/api/world").json()["name"] == "corridor"


def test_index_page_is_served():
    app = create_app(lambda: make_session())
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "<canvas" in response.text
