"""radbot command line.

    python -m radbot chat                     talk to the simulated robot
    python -m radbot chat --llm claude        ... using the real model
    python -m radbot eval                     deterministic baseline, CI-safe
    python -m radbot eval --llm claude -n 20  real pass rate
    python -m radbot ui                       watch it in a browser
"""

from __future__ import annotations

import argparse
import sys

from radbot.agent.llm import DEFAULT_MODEL, ClaudeClient, LLMClient, MockLLM
from radbot.agent.loop import AgentLoop
from radbot.config import build_sim_stack
from radbot.eval import policies
from radbot.eval.runner import baseline_factory, run_suite
from radbot.eval.scenarios import SCENARIOS, get
from radbot.io.stt import StdinSTT


def make_llm(kind: str, model: str, seed: int = 0) -> LLMClient:
    if kind == "claude":
        return ClaudeClient(model=model)
    if kind == "wander":
        return MockLLM(policies.wander(seed=seed))
    if kind == "seek":
        return MockLLM(policies.seek("red ball", seed=seed))
    raise SystemExit(f"unknown --llm {kind!r}; expected claude, wander or seek")


def cmd_chat(args: argparse.Namespace) -> int:
    stack = build_sim_stack(
        world=args.world,
        profile=args.fidelity,
        seed=args.seed,
        speed=args.speed,
        echo_speech=True,
    )
    loop = AgentLoop(make_llm(args.llm, args.model, args.seed), stack.skills.registry)
    stt = StdinSTT()

    print(f"RAD simulated in '{args.world}' ({args.fidelity} fidelity). Ctrl-D to quit.")
    print("The robot only speaks when it calls `say` -- that is by design.\n")

    while True:
        utterance = stt.listen()
        if utterance is None:
            print("\nbye")
            return 0
        result = loop.send(utterance)
        for step in result.steps:
            if step.kind == "action":
                print(f"  . {step.text}")
            elif step.kind == "observation" and args.verbose:
                print(f"    -> {step.text}")
        pose = stack.rig.pose
        print(f"  [at ({pose.x:.2f}, {pose.y:.2f}) facing {pose.heading_deg:.0f}]\n")


def cmd_eval(args: argparse.Namespace) -> int:
    scenarios = [get(n) for n in args.scenario] if args.scenario else SCENARIOS

    if args.llm == "claude":
        def factory() -> LLMClient:
            return ClaudeClient(model=args.model)
    else:
        factory = baseline_factory(args.llm, seed=args.seed)

    def progress(trial) -> None:
        print(f"  {trial.status:<5} {trial.scenario:<24} seed={trial.seed}")

    report = run_suite(
        factory,
        scenarios,
        trials=args.trials,
        base_seed=args.seed,
        on_trial=progress,
        profile=args.fidelity,
    )
    print(report.render())
    return 0 if report.falls == 0 and report.pass_rate >= args.threshold else 1


def cmd_ui(args: argparse.Namespace) -> int:
    from radbot.ui.server import serve  # noqa: PLC0415 -- fastapi is optional

    return serve(
        world=args.world,
        fidelity=args.fidelity,
        seed=args.seed,
        llm=args.llm,
        model=args.model,
        host=args.host,
        port=args.port,
    )


def build_parser() -> argparse.ArgumentParser:
    # Shared options live on the subparsers rather than the top level, so that
    # `radbot eval --llm claude` works -- which is the order everyone types.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--world", default="apartment")
    common.add_argument(
        "--fidelity",
        default="realistic",
        choices=["perfect", "realistic", "hostile"],
        help="how badly the simulator lies; 'perfect' is for isolating bugs only",
    )
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--model", default=DEFAULT_MODEL)
    common.add_argument(
        "--llm",
        default="wander",
        help="claude, or a deterministic baseline policy (wander, seek)",
    )

    parser = argparse.ArgumentParser(
        prog="radbot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", help="talk to the robot", parents=[common])
    chat.add_argument("--speed", type=float, default=0.0,
                      help="sim pacing: 0 = as fast as possible, 1 = realtime")
    chat.add_argument("-v", "--verbose", action="store_true",
                      help="print tool return strings")
    chat.set_defaults(func=cmd_chat)

    ev = sub.add_parser(
        "eval", help="run scenarios and report a pass rate", parents=[common]
    )
    ev.add_argument("-n", "--trials", type=int, default=1)
    ev.add_argument("--scenario", action="append", help="run only these (repeatable)")
    ev.add_argument("--threshold", type=float, default=0.0,
                    help="exit non-zero below this pass rate")
    ev.set_defaults(func=cmd_eval)

    ui = sub.add_parser(
        "ui", help="watch the robot in a browser", parents=[common]
    )
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8000)
    ui.set_defaults(func=cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args = parser.parse_args([*(argv or []), "chat"])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
