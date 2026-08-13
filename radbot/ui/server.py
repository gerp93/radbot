"""Debug and teleop UI.

The state schema here is deliberately the same shape whether it is fed by the
simulator or the real robot -- `world` and `truth` are simply absent on
hardware. Build the view once, use it twice: this is the panel you will have
open on a laptop while the physical robot drives around the living room.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from radbot.agent.llm import LLMClient
from radbot.agent.loop import AgentLoop, Step
from radbot.config import Stack, build_sim_stack
from radbot.hal.protocol import Verb
from radbot.sim.sensors import TOF_MOUNTS

STATIC = Path(__file__).parent / "static"
BROADCAST_HZ = 10
TELEOP_MS = 400
TELEOP_PWM = 170


@dataclass
class Session:
    """Everything the UI needs, and the lock that keeps it coherent."""

    stack: Stack
    loop: AgentLoop
    transcript: list[dict[str, Any]] = field(default_factory=list)
    busy: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def record(self, step: Step) -> None:
        self.transcript.append(
            {"kind": step.kind, "text": step.text, "tool": step.tool}
        )
        del self.transcript[:-200]

    # -- state -----------------------------------------------------------
    def world_payload(self) -> dict[str, Any]:
        world = self.stack.rig.world
        return {
            "name": world.name,
            "bounds": _rect(world.bounds),
            "walls": [[s.x1, s.y1, s.x2, s.y2] for s in world.walls],
            "cliffs": [_rect(c) for c in world.cliffs],
            "regions": {k: _rect(v) for k, v in world.regions.items()},
            "objects": world.objects,
        }

    def state_payload(self) -> dict[str, Any]:
        rig = self.stack.rig
        state = rig.firmware.physics.state
        tel = self.stack.link.telemetry
        pose = rig.pose

        return {
            "pose": {
                "x": pose.x,
                "y": pose.y,
                "heading_deg": pose.heading_deg,
                "believed_heading_deg": state.reported_heading_deg,
            },
            "trail": state.trail[-400:],
            "rays": [
                {
                    "name": name,
                    "angle_deg": math.degrees(offset),
                    "mm": rig.firmware.sensors.true_range_mm(offset),
                }
                for name, offset in TOF_MOUNTS.items()
            ],
            "telemetry": _telemetry(tel),
            "joints": {"arm": state.arm, "grip": state.grip, "torso": state.torso},
            "truth": {
                "collisions": state.collisions,
                "fell": state.fell,
                "sim_time_s": round(rig.firmware.t_ms / 1000.0, 2),
            },
            "spoken": self.stack.tts.spoken[-12:],
            "transcript": self.transcript[-60:],
            "busy": self.busy,
        }


def _rect(r) -> dict[str, Any]:
    return {"x": r.x, "y": r.y, "w": r.w, "h": r.h, "label": r.label}


def _telemetry(tel) -> dict[str, Any] | None:
    if tel is None:
        return None
    return {
        "front": tel.tof_f, "left": tel.tof_l, "right": tel.tof_r,
        "back": tel.tof_b, "down": tel.tof_d, "heading": tel.heading,
        "current_l": tel.cur_l, "current_r": tel.cur_r, "bump": tel.bump,
    }


def create_app(session_factory) -> FastAPI:
    app = FastAPI(title="radbot")
    session: Session = session_factory()

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/world")
    async def world():
        return session.world_payload()

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_json({"type": "world", "data": session.world_payload()})

        pump = asyncio.create_task(_broadcast(socket, session))
        try:
            while True:
                message = await socket.receive_json()
                await _handle(message, session, session_factory)
        except WebSocketDisconnect:
            pass
        finally:
            pump.cancel()

    async def _handle(message, sess: Session, factory) -> None:
        kind = message.get("type")
        if kind == "say" and not sess.busy:
            asyncio.create_task(_run_turn(sess, message.get("text", "")))
        elif kind == "teleop":
            await asyncio.to_thread(_teleop, sess, message.get("action", "stop"))
        elif kind == "speed":
            sess.stack.rig.clock.speed = float(message.get("value", 1.0))
        elif kind == "reset":
            fresh = factory()
            sess.stack = fresh.stack
            # Rebuild the loop against *this* session so the transcript
            # callback keeps pointing at the object the socket is reading.
            sess.loop = AgentLoop(
                fresh.loop.llm, fresh.stack.skills.registry, on_step=sess.record
            )
            sess.transcript.clear()

    app.state.session = session
    return app


async def _run_turn(session: Session, text: str) -> None:
    if not text.strip():
        return
    session.busy = True
    try:
        await asyncio.to_thread(session.loop.send, text)
    except Exception as exc:  # noqa: BLE001 -- surface it, never kill the UI
        session.record(Step("observation", f"turn failed: {exc}"))
    finally:
        session.busy = False


def _teleop(session: Session, action: str) -> None:
    """Manual control. Goes through the same protocol the agent uses, so the
    reflex layer still gets its veto -- you cannot drive it off the stairs by
    hand either."""
    link = session.stack.link
    moves = {
        "forward": (TELEOP_PWM, TELEOP_PWM),
        "back": (-TELEOP_PWM, -TELEOP_PWM),
        "left": (-TELEOP_PWM, TELEOP_PWM),
        "right": (TELEOP_PWM, -TELEOP_PWM),
    }
    if action in moves:
        left, right = moves[action]
        link.drive(left, right, TELEOP_MS)
    elif action == "stop":
        link.halt()
    elif action in ("arm_up", "arm_down"):
        link.joint(Verb.ARM, "up" if action.endswith("up") else "down", 400)
    elif action in ("grip_open", "grip_close"):
        link.joint(Verb.GRIP, "open" if action.endswith("open") else "close", 400)


async def _broadcast(socket, session: Session) -> None:
    period = 1.0 / BROADCAST_HZ
    while True:
        await socket.send_json({"type": "state", "data": session.state_payload()})
        await asyncio.sleep(period)


def serve(
    world: str = "apartment",
    fidelity: str = "realistic",
    seed: int = 0,
    llm: str = "wander",
    model: str = "",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> int:
    import uvicorn  # noqa: PLC0415

    from radbot.__main__ import make_llm  # noqa: PLC0415

    def factory() -> Session:
        stack = build_sim_stack(
            world=world, profile=fidelity, seed=seed, speed=1.0, echo_speech=False
        )
        client: LLMClient = make_llm(llm, model or "claude-sonnet-5", seed)
        session = Session(stack=stack, loop=None)  # type: ignore[arg-type]
        session.loop = AgentLoop(
            client, stack.skills.registry, on_step=session.record
        )
        return session

    app = create_app(factory)
    print(f"radbot UI on http://{host}:{port}  (world={world}, llm={llm})")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
