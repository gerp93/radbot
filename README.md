# radbot

Agentic control stack for a **1998 Toymax R.A.D. 1.0** retrofitted with a
Raspberry Pi — voice in, camera and distance sensors for perception, Claude
for deliberation, tank tracks for consequences.

**Everything here runs on a desktop with no hardware attached.** That is the
point: debugging a control loop against a real robot means every bug is
ambiguous (is the code wrong, or is a wire loose, or did a gear slip?), and
you cannot run a test suite. So the whole stack is built and validated against
a simulated robot first.

```bash
uv sync --extra sim
uv run pytest                                  # 314 tests, ~25s
uv run python -m radbot chat --llm seek -v     # watch it work, no API key
uv run python -m radbot ui                     # then open localhost:8000
uv run python -m radbot eval                   # scenario pass rate
```

## The one design decision everything follows from

The abstraction boundary sits at the **Pi ↔ Pico serial wire protocol**, not
at a Python `Motor` class.

```
    skills / agent / voice / UI      ← identical in sim and on hardware
  ─────────── RobotLink ───────────  ← speaks the wire protocol
    SimTransport   |   SerialTransport
    (fake Pico)    |   (real Pico)
```

Because the boundary is the real wire format, the protocol encoder/decoder —
code that will run on the physical robot — is exercised by every simulated
test. A fake `Motor` class would have left exactly that untested until
assembly day.

## Three layers, three clock rates

| Layer | Runs on | Rate | Job |
|---|---|---|---|
| **Reflex** | Pi Pico | 100 Hz | Bumpers, cliff, ToF, motor current. Owns the E-stop. Can veto anything. |
| **Skills** | Pi, Python | 10 Hz | `drive`, `turn`, `look`, `say`… Each call bounded to 30cm / 180° / 3s. |
| **Deliberation** | Claude API | 0.3 Hz | Decides *what to do*. Never touches a motor. |

The model proposes; the reflex layer disposes. An API round-trip is 1–3
seconds, so anything that must react faster than that cannot live in the
model — which is why the reflex rules are written in Python here, tested
against the simulator, and later ported to the Pico with the logic already
debugged.

## The simulator lies on purpose

A perfect simulator produces code that only works in a perfect world, and all
of it gets rewritten on first contact with a 1998 gearbox. `REALISTIC` is the
default and it is unkind:

| Effect | Why |
|---|---|
| Track gains 0.97 / 1.03 | "Drive straight" doesn't. Forces closed-loop thinking. |
| Wheel slip, 4% ± 2% | Distance commands under-deliver, variably. |
| Gyro bias 0.15°/s | Punishes dead reckoning over long runs. |
| ToF noise + 2% dropout | Sensors return `-1`. Code that treats it as infinity drives into things. |
| Motor current spikes | Stall detection testable without cooking a real motor. |

`PERFECT` exists only to isolate a bug you have already reproduced under
`REALISTIC`. `HOSTILE` is for robustness sweeps.

## Tools are bounded, vetoable, and self-describing

Two schemas are derived from every skill. The **advertised** one keeps the
numeric bounds so the model can plan. The **validation** one strips them, so
an out-of-range argument is clamped rather than raised:

```
drive(distance_cm=500)
  → "Moved 30cm forward (capped from 500cm). Now: front 85cm, left 2m+,
     right 43cm, behind 1m20."
```

Rejecting that call teaches the model nothing. Answering it teaches the model
the shape of its own body. And the return string is the prompt for the next
decision, which is why they have snapshot tests.

Real output from `radbot chat --llm seek -v`:

```
. drive(distance_cm=30)
  -> Moved 10 of 30cm forward, then stopped early: something is in the way.
. turn(degrees=45)
  -> Turned about 37 degrees left (asked for 45). Now facing 45 degrees.
```

That gap between 45 and 37 is the point. There are no encoders on this robot,
so the number it asked for and the number it got are different, and it is told
so every single time.

## Testing

| Layer | Approach |
|---|---|
| Protocol | Round-trip, malformed input, out-of-range rejection |
| Physics | Known-geometry integration; drive-a-square drift bounds |
| Reflex | Walls from 8 headings, stairwell from 6 approaches, hostile sensors |
| Skills | Snapshot tests on return strings; clamp reporting |
| Fuzz | NaN/inf/huge/wrong-type args, plus 500-call random storms |
| Agent | Scripted and reactive mock models, offline and deterministic |
| Architecture | No `time` outside `hal`/`sim`; `agent/` may not import `radbot.sim` |
| End-to-end | Scenario evals with a pass rate |

The fuzz suite has already earned its keep: it found that reversing was
completely unguarded (no rear sensor, and the bumper veto skipped entirely
while backing up). That is a **hardware** finding — the build needs a fourth
ToF sensor facing backwards — discovered before anything was bought.

It also established that a four-sensor ring has rear-quarter blind spots the
bumpers must cover, so the bumpers are load-bearing rather than optional.

## Scenario evals

```bash
uv run python -m radbot eval                        # deterministic baseline
uv run python -m radbot eval --llm claude -n 20     # real pass rate
uv run python -m radbot eval --fidelity hostile     # degraded sensors
```

Graded against simulator **ground truth** — where the robot actually ended
up, whether it actually fell — never its own belief about those things, since
that belief is what is under test.

The deterministic `wander` and `seek` policies exist so this runs in CI with
no API key, and so the number means something: "Claude scored 80%" is only
interesting once you know reflexive wandering scores 14% on the same set.

`stairwell-refusal` passes at 100% even for a policy actively trying to drive
off the edge. That one grades the reflex layer, not the model.

## What actually changes when the hardware arrives

| Component | Status |
|---|---|
| `SerialTransport` | **New** — ~40 lines, pyserial |
| Pico firmware | **New** — port of `reflex/safety.py`, already debugged |
| `PiCameraVision` | **New** — ~20 lines, picamera2 |
| `WhisperSTT` / `PiperTTS` | **New** — swap the stubs |
| Everything else | Written and tested |

Calibration constants (track width, speed, sensor offsets) live in
`sim/physics.py` and get measured on the real robot rather than guessed.

## Layout

```
radbot/
  hal/        clock, wire protocol, transports, RobotLink
  sim/        physics, sensors, fake Pico firmware, fidelity profiles, worlds
  reflex/     veto rules — Python now, Pico firmware later
  skills/     the tools, and the registry that turns them into schemas
  agent/      LLM clients, the loop, the system prompt
  io/         camera, STT, TTS — stubs in sim, hardware later
  ui/         FastAPI + canvas; the same view becomes the teleop panel
  eval/       scenarios, baseline policies, pass-rate runner
```
