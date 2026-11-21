"""Replay the trained camera-environment agents for the defense deck.

Re-runs the stored ``ch6_perception`` policies on the figure episode (shared initial
state, same seed streams as the thesis) for the full test length, clean and under
selected noise cells, and records what the deck needs to replay them:

* the true position at every plant step and the state at every agent step,
* the 256 thruster commands of every agent step (int8, base64),
* the noisy camera frames the agent actually saw (uint8, base64), for measurement noise,
* whether and when the mass left the view.

The first agent steps are compared against the stored ``x_traj`` of the same run.
Also writes reference frames of ``SceneRenderer`` so the JS port can be checked.

Run from anywhere::

    PYENV_VERSION=bachelor-thesis python presentation/tools/export_camera.py
"""

import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DECK = HERE.parent
CODE = DECK.parent / "code"
OUT = DECK / "data" / "camera"

os.chdir(CODE)
sys.path.insert(0, str(CODE))

import settings  # noqa: E402
from experiments.ch6_noise import pixel_policy  # noqa: E402
from experiments.evaluate import shared_initial_state  # noqa: E402
from experiments.noise_builder import build_noise  # noqa: E402
from experiments.problem import make_problem  # noqa: E402
from experiments.registry import _agent_steps, _pixel_env, _pixel_setup  # noqa: E402
from experiments.store import load_run_index  # noqa: E402
from reinforcement_learning.pixel_render import SceneRenderer, SceneSpec  # noqa: E402

SOURCE = "ch6_perception"
SEED = min(settings.SEEDS)
SOLVERS = ("ppo_pixel_fc", "ppo_pixel_ortho", "ppo_pixel_estimator", "ppo_pixel_posvel")
LABELS = {"oracle_coarse": "Oracle", "ppo_pixel_fc": "FcE", "ppo_pixel_ortho": "OrB",
          "ppo_pixel_estimator": "ScE", "ppo_pixel_posvel": "PVE"}
CELLS = (
    ("clean", "none"),
    ("measurement", "standard"),
    ("measurement", "divergent"),
    ("control", "divergent"),
    ("parametric", "divergent"),
    ("disturbance", "divergent"),
)


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def rollout(record, K, channel: str, level: str) -> dict:
    """One replay of the figure episode under one noise cell."""
    channels = () if channel == "clean" else (channel,)
    noise = None if channel == "clean" else build_noise(
        channels, level, {c: settings.CH6_NOISE_STD[c][level] for c in channels},
    )
    steps = _agent_steps(settings.TEST_HORIZON)

    env = _pixel_env(SEED, "figure", steps, noise)
    env.lqr.resample_initial_state = False
    env.lqr.x_0 = shared_initial_state(make_problem(SEED))
    policy = pixel_policy(record, K)(env)

    # Record the true position at every plant step.
    positions = []
    apply_control = env.lqr.apply_control

    def recorded(u):
        result = apply_control(u)
        positions.append(float(env.lqr.x[0]))
        return result

    env.lqr.apply_control = recorded

    observation, info = env.reset()
    states = [info["state"].copy()]
    positions.append(float(info["state"][0]))
    frames = [observation[-1].copy()]
    thrust, controls = [], []
    exit_step = None

    for step in range(steps):
        observation, _, terminated, truncated, info = env.step(policy(observation, info))
        states.append(info["state"].copy())
        frames.append(observation[-1].copy())
        thrust.append(np.clip(np.rint(np.asarray(info["thrust"]) * 127), -127, 127).astype(np.int8))
        controls.append(info["u"])
        if info["off_screen"]:
            exit_step = step + 1
        if terminated or truncated:
            break

    states = np.asarray(states)
    payload = {
        "solver": record.solver if record else "oracle_coarse",
        "channel": channel, "level": level, "seed": SEED,
        "steps": len(thrust), "exit_step": exit_step,
        "x": [[round(float(p), 5), round(float(v), 5)] for p, v in states],
        "p_fine": [round(p, 4) for p in positions],
        "u": [round(float(u), 4) for u in controls],
        "thrust": [b64(t) for t in thrust],
    }
    if channel == "measurement":
        payload["frames"] = [b64(f.astype(np.uint8)) for f in frames]
    return payload


def verify(record, payload: dict) -> float:
    """Largest deviation from the stored clean figure trajectory."""
    stored = record.arrays.get("x_traj")
    n = min(len(stored), len(payload["x"]))
    return float(np.max(np.abs(np.asarray(payload["x"][:n]) - stored[:n])))


def render_checks() -> dict:
    """Reference frames and RGB checksums of the Python renderer."""
    from reinforcement_learning.pixel_env import build_pixel_env

    renderer = SceneRenderer(SceneSpec())
    env = build_pixel_env(np.random.SeedSequence(0), horizon=1)
    angles = np.asarray(env.config.thruster_angles, dtype=float)

    # Half-pixel columns test round-half-to-even, the rest the edges and the centre.
    xs = [0.0, 0.1, -3.8095, 5.37, -11.9, 11.9, 12.4, -12.4, 13.0]
    xs += [(k + 0.5) / 4.0 - 12.0 for k in (0, 1, 46, 47, 94, 95)]
    frames = []
    for x in xs:
        frame = renderer.frame(x)
        rows, cols = np.nonzero(frame)
        frames.append({"x": x, "visible": renderer.is_visible(x),
                       "pixels": [[int(r), int(c)] for r, c in zip(rows, cols)]})

    rng = np.random.default_rng(1)
    rgbs = []
    for x, v in ((-3.8095, 0.657), (2.25, -1.4), (11.6, 0.3)):
        thrust = rng.uniform(-1.2, 1.2, angles.size)
        rgb = renderer.rgb(x, velocity=v, thrust=thrust, angles=angles)
        weights = (np.arange(rgb.size) % 9973 + 1).astype(np.int64)
        rgbs.append({
            "x": x, "v": v, "thrust": [round(float(t), 6) for t in thrust],
            "checksum": int(np.sum(rgb.ravel().astype(np.int64) * weights)),
            "sum": int(rgb.astype(np.int64).sum()),
        })
    return {"angles": [float(a) for a in angles], "frames": frames, "rgb": rgbs}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    K, _, _, _ = _pixel_setup(None)

    index = load_run_index(SOURCE)
    records = {solver: rec for (solver, seed, _), rec in index.items() if seed == SEED}

    manifest = {"seed": SEED, "labels": LABELS, "runs": []}

    def emit(name, payload):
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(payload, separators=(",", ":")))
        manifest["runs"].append({
            "file": f"{name}.json", "solver": payload["solver"],
            "channel": payload["channel"], "level": payload["level"],
            "steps": payload["steps"], "exit_step": payload["exit_step"],
        })
        exited = f"exit after {payload['exit_step']} steps" if payload["exit_step"] else "stays in view"
        print(f"  {name}: {payload['steps']} agent steps, {exited}, "
              f"{path.stat().st_size / 1024:.0f} KB")

    payload = rollout(records["oracle_coarse"], K, "clean", "none")
    print(f"  oracle deviation from stored x_traj: {verify(records['oracle_coarse'], payload):.2e}")
    emit("oracle_coarse__clean", payload)

    worst = 0.0
    for solver in SOLVERS:
        for channel, level in CELLS:
            payload = rollout(records[solver], K, channel, level)
            if channel == "clean":
                deviation = verify(records[solver], payload)
                worst = max(worst, deviation)
                print(f"  {solver} deviation from stored x_traj: {deviation:.2e}")
            emit(f"{solver}__{channel}-{level}", payload)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (OUT / "render_check.json").write_text(json.dumps(render_checks(), separators=(",", ":")))
    print("  wrote manifest.json and render_check.json")

    if worst > 1e-4:
        print(f"MISMATCH: replay deviates from the stored trajectory by {worst:.2e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
