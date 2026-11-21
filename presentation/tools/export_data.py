"""Export the results shown in the defense deck as compact JSON.

Reads ``code/experiment_results/`` through the same aggregation and filters as the
thesis figures (``experiments/figures/aggregate.py``, ``tables.py::usable``) and
writes one JSON file per topic to ``presentation/data/``. Every exported headline
number is compared against the tables in ``thesis/generated/``; the script exits
non-zero on a mismatch.

Run from anywhere::

    PYENV_VERSION=bachelor-thesis python presentation/tools/export_data.py
"""

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DECK = HERE.parent
REPO = DECK.parent
CODE = REPO / "code"
GENERATED = REPO / "thesis" / "generated"
OUT = DECK / "data"

os.chdir(CODE)
sys.path.insert(0, str(CODE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.cbook import boxplot_stats  # noqa: E402

import settings  # noqa: E402
from evaluation.records import RunRecord  # noqa: E402
from experiments.figures.aggregate import (  # noqa: E402
    SOLVER_LABELS,
    aggregate,
    clip_roundoff,
    curve_band,
    latest_per_experiment,
    tidy,
    with_degradation,
    with_suboptimality,
)
from experiments.figures.style import SOLVER_COLORS  # noqa: E402
from experiments.figures.tables import usable  # noqa: E402

NAVY = "#0B2A3F"
MAX_FLIERS = 120
CURVE_POINTS = 120

CHANNELS = tuple(settings.NOISE_CHANNELS)
LEVELS = tuple(settings.NOISE_LEVELS)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(experiment: str, skip=("K_final",)) -> list[RunRecord]:
    """Every run of one experiment, newest per setting, without the large gain arrays."""
    records = []
    for path in sorted((Path(settings.EXPERIMENT_ROOT) / experiment).glob("*/record.json")):
        payload = json.loads(path.read_text())
        arrays = {}
        npz = path.parent / "arrays.npz"
        if npz.exists():
            with np.load(npz, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files if k not in skip}
        records.append(RunRecord(
            experiment=payload["experiment"],
            solver=payload.get("solver"),
            seed=payload["seed"],
            condition=payload.get("condition") or {},
            config={},
            summary=payload["summary"],
            arrays=arrays,
            policy=payload.get("policy") or {},
            schema_version=payload["schema_version"],
            timestamp=payload["timestamp"],
            run_id=payload["run_id"],
        ))
    records.sort(key=lambda r: r.timestamp)
    return latest_per_experiment(records)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def sig(value, digits: int = 4):
    """Round to significant digits; non-finite values become None."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    return float(f"{value:.{digits}g}")


def arr(values, digits: int = 4):
    return [sig(v, digits) for v in np.asarray(values, dtype=float).ravel()]


def solver_meta(solvers) -> list[dict]:
    meta = []
    for solver in solvers:
        color = SOLVER_COLORS.get(solver, "#000000")
        meta.append({
            "key": solver,
            "label": "Oracle" if solver == "oracle_coarse" else SOLVER_LABELS.get(solver, solver),
            "color": NAVY if color.lower() == "#000000" else color,
        })
    return meta


def box(values) -> dict | None:
    """Box statistics as in the thesis: IQR box, median, 5th-95th percentile whiskers."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    stats = boxplot_stats(values, whis=(5, 95))[0]
    fliers = np.sort(np.asarray(stats["fliers"], dtype=float))
    if fliers.size > MAX_FLIERS:
        # Keep the extremes and an even spread in between.
        index = np.unique(np.linspace(0, fliers.size - 1, MAX_FLIERS).round().astype(int))
        fliers = fliers[index]
    return {
        "q1": sig(stats["q1"]), "med": sig(stats["med"]), "q3": sig(stats["q3"]),
        "lo": sig(stats["whislo"]), "hi": sig(stats["whishi"]),
        "mean": sig(np.mean(values)), "n": int(values.size),
        "fliers": arr(fliers, 3),
    }


def cell(stats: dict | None, rows: list[dict] | None = None) -> dict | None:
    """One box of a chart with its counts."""
    if stats is None:
        return None
    out = {
        "box": box(stats["values"]),
        "mean": sig(stats["mean"]), "std": sig(stats["std"]),
        "median": sig(stats["median"]),
        "n_diverged": stats["n_diverged"], "n_episodes": stats["n_episodes"],
    }
    if rows is not None:
        out["stable"] = sum(1 for r in rows if usable(r))
        out["runs"] = len(rows)
    return out


def stable_counts(rows, by) -> dict:
    counts = {}
    for row in rows:
        key = tuple(row.get(k) for k in by)
        good, total = counts.get(key, (0, 0))
        counts[key] = (good + int(usable(row)), total + 1)
    return counts


def curves(records, solvers, x="env_steps", y="cost", normalize=True, by="solver") -> dict:
    """Median and min-max band over seeds, as in ``panels.learning_bands``."""
    bands = curve_band(records, by, x=x, y=y, points=CURVE_POINTS)
    j_star = next(
        (float(r.summary["J_star"]) for r in records if r.summary.get("J_star") is not None),
        None,
    )

    def scale(values):
        values = np.asarray(values, dtype=float)
        if normalize and j_star:
            return clip_roundoff((values - j_star) / j_star)
        return values

    out = {}
    for solver in solvers:
        band = bands.get((solver,))
        if band is None:
            continue
        if band["flat"]:
            out[solver] = {
                "flat": True,
                "median": sig(float(scale(band["median"]))),
                "low": sig(float(scale(band["low"]))),
                "high": sig(float(scale(band["high"]))),
                "seeds": band["n_seeds"],
            }
            continue
        out[solver] = {
            "flat": False,
            "x": arr(band["x"]),
            "median": arr(scale(band["median"])),
            "low": arr(scale(band["low"])),
            "high": arr(scale(band["high"])),
            "seeds": band["n_seeds"],
        }
    return out


def per_solver(rows, solvers, metric, extra_by=()):
    """Box cells of one metric, grouped by solver (and optional extra keys)."""
    by = ("solver",) + tuple(extra_by)
    good = [r for r in rows if usable(r)]
    stats = aggregate(good, by, metric)
    counts = stable_counts(rows, by)
    out = {}
    for key, value in stats.items():
        if key[0] not in solvers:
            continue
        entry = cell(value)
        entry["stable"], entry["runs"] = counts.get(key, (0, 0))
        out["|".join(str(k) for k in key)] = entry
    # Cells where every run was unusable still need their counts.
    for key, (good_n, total) in counts.items():
        name = "|".join(str(k) for k in key)
        if key[0] in solvers and name not in out:
            out[name] = {"box": None, "stable": good_n, "runs": total}
    return out


def mean_of(rows, solver, metric, **condition):
    values = [
        r.get(metric) for r in rows
        if r["solver"] == solver and usable(r)
        and all(r.get(k) == v for k, v in condition.items())
    ]
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def write(name: str, payload: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    print(f"  wrote {path.relative_to(REPO)} ({path.stat().st_size / 1024:.0f} KB)")


# ---------------------------------------------------------------------------
# Cross-check against thesis/generated tables
# ---------------------------------------------------------------------------

NUMBER = re.compile(r"\$\+?(-?[\d.]+)(?:\s*\\times\s*10\^\{(-?\d+)\})?|\$10\^\{(-?\d+)\}")
CHECKS: list[tuple] = []


def _parse(cell_text: str):
    match = NUMBER.search(cell_text.replace("\\,", ""))
    if not match:
        return None
    if match.group(3) is not None:
        return 10.0 ** int(match.group(3)), "1"
    mantissa, exponent = match.group(1), match.group(2)
    value = float(mantissa) * (10.0 ** int(exponent) if exponent else 1.0)
    return value, mantissa


def read_table(relative: str) -> dict:
    """``{(row label, column label): (value, printed mantissa)}`` of a generated table."""
    text = (GENERATED / relative).read_text()
    header, out = None, {}
    for line in text.splitlines():
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\"):
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        if header is None and cells[0] in ("Solver", "") and "$" not in line:
            header = cells
            continue
        if header is None:
            continue
        for column, text_cell in zip(header[1:], cells[1:]):
            parsed = _parse(text_cell)
            if parsed is not None:
                out.setdefault((cells[0], column), parsed)
    return out


def read_rows(relative: str) -> dict:
    """``{row label: [(value, mantissa), ...]}`` for tables with repeated headers."""
    out = {}
    for line in (GENERATED / relative).read_text().splitlines():
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\") or "$" not in line:
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        out[cells[0]] = [_parse(c) for c in cells[1:]]
    return out


def check(name: str, got, expected):
    """Compare to the printed table value, within one unit of its last digit."""
    if expected is None:
        CHECKS.append((name, got, None, False))
        return
    value, mantissa = expected
    digits = len(mantissa.lstrip("-").replace(".", "").lstrip("0")) or 1
    if value == 0 or got is None:
        # A printed zero covers everything that rounds to it.
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        ok = got is not None and abs(got) <= 0.5 * 10 ** -decimals
    else:
        tol = 10 ** (math.floor(math.log10(abs(value))) - digits + 1)
        ok = abs(got - value) <= 1.01 * tol
    CHECKS.append((name, got, value, ok))


# ---------------------------------------------------------------------------
# Chapter 3 (code ch4): LQR solvers
# ---------------------------------------------------------------------------

def lqr_track(experiment: str, solvers, name: str, table_prefix: str):
    records = load(experiment)
    rows = with_suboptimality(tidy(records), by=("seed", "size"))
    learned = [r for r in rows if r["solver"] != "baseline"]
    sizes = tuple(settings.CH4_INFLATION_SIZES)
    learned_solvers = [s for s in solvers if s != "baseline"]

    payload = {
        "solvers": solver_meta(solvers),
        "sizes": list(sizes),
        "subopt": per_solver(learned, learned_solvers, "subopt", extra_by=("size",)),
        "table": {},
    }
    for size in sizes:
        for solver in solvers:
            payload["table"][f"{solver}|{size}"] = {
                metric: sig(mean_of(rows, solver, metric, size=size))
                for metric in ("policy_complexity", "rank_final", "iterations",
                               "training_subopt_final", "subopt")
            }

    large = [r for r in records if r.condition.get("size") == "large" and r.solver != "baseline"]
    payload["curves"] = curves(large, learned_solvers, x="iteration")
    payload["rank_curves"] = curves(large, learned_solvers, x="iteration", y="rank", normalize=False)

    # Trajectories of the smallest seed under large inflation (thesis Fig. 3.9).
    seed = min(settings.SEEDS)
    trajectories = {}
    for record in records:
        if record.condition.get("size") == "large" and record.seed == seed:
            x, u = record.arrays.get("x_traj"), record.arrays.get("u_traj")
            if x is not None:
                trajectories[record.solver] = {
                    "p": arr(x[::2, 0]), "v": arr(x[::2, 1]), "u": arr(u[::2, 0]),
                }
    payload["trajectories"] = {"dt": 0.02, "seed": seed, "runs": trajectories}

    # Final effective gains under base inflation, for the sandbox.
    gains = {}
    for record in records:
        if record.condition.get("size") == "base" and record.seed == seed:
            k = record.arrays.get("K_eff_final")
            if k is not None:
                gains[record.solver] = arr(k.ravel(), 6)
    payload["base_gains"] = gains

    for size in sizes:
        table = read_table(f"{experiment}/tables/{table_prefix}_{size}.tex")
        for solver in learned_solvers:
            label = SOLVER_LABELS[solver]
            check(f"{name} S {label} {size}",
                  payload["subopt"][f"{solver}|{size}"]["mean"],
                  table.get(("Suboptimality $S$", label)))
            check(f"{name} |K| {label} {size}",
                  payload["table"][f"{solver}|{size}"]["policy_complexity"],
                  table.get(("Policy parameters", label)))
    write(name, payload)


def noise_track(experiment, solvers, name, table, size=None, reference_cost=None,
                terminated=False):
    """Relative and absolute degradation per channel, intensity and solver."""
    records = load(experiment)
    if size is not None:
        records = [r for r in records if r.condition.get("size") == size]
    rows = tidy(records)
    rows = (with_degradation(rows, reference_cost=reference_cost)
            if reference_cost is not None else with_degradation(rows))

    cells = {}
    channel_list = CHANNELS + ("all",)
    for channel in ("clean",) + channel_list:
        for level in (("none",) if channel == "clean" else LEVELS[1:]):
            subset = [r for r in rows if r.get("channel") == channel and r.get("level") == level]
            if not subset:
                continue
            entry = {}
            for metric, short in (("relative_degradation", "rel"),
                                  ("absolute_degradation", "abs")) + (
                    (("terminated_rate", "term"),) if terminated else ()):
                entry[short] = per_solver(subset, solvers, metric)
            cells[f"{channel}|{level}"] = entry

    # Pooled curves over the intensities (thesis degradation_curves).
    pooled_curves = {}
    j_ref = next((r["reference_cost"] for r in rows if r.get("reference_cost")), None)
    for channel in channel_list:
        subset = [r for r in rows if r.get("channel") in (channel, "clean")]
        stats = aggregate([r for r in subset if usable(r)], ("solver", "level"), "test_cost_mean")
        pooled_curves[channel] = {}
        for solver in solvers:
            costs = np.array([stats.get((solver, lv), {}).get("mean", np.nan) for lv in LEVELS])
            clean = stats.get((solver, "none"), {}).get("mean", np.nan)
            pooled_curves[channel][solver] = {
                "rel": arr(costs / clean),
                "abs": arr((costs - clean) / j_ref) if j_ref else None,
            }

    payload = {
        "solvers": solver_meta(solvers),
        "channels": list(channel_list),
        "levels": list(LEVELS),
        "kappa_targets": settings.NOISE_COST_TARGETS,
        "reference_cost": sig(j_ref),
        "cells": cells,
        "curves": pooled_curves,
    }

    # Cross-check the divergent table: kappa and absolute degradation, mean over seeds.
    if table:
        parsed = read_rows(table)
        for solver in solvers:
            label = SOLVER_LABELS[solver]
            values = parsed.get(label)
            if values is None:
                continue
            for i, channel in enumerate(("clean",) + channel_list):
                level = "none" if channel == "clean" else "divergent"
                if channel == "clean":
                    continue
                rel = cells[f"{channel}|{level}"]["rel"].get(solver, {}).get("mean")
                ab = cells[f"{channel}|{level}"]["abs"].get(solver, {}).get("mean")
                check(f"{name} kappa {label} {channel}", rel, values[i])
                check(f"{name} abs {label} {channel}", ab, values[i + 1 + len(channel_list)])
    write(name, payload)
    return payload


def frozen_gain() -> list[dict]:
    """The frozen-gain table (thesis tab:app-frozen-gain), taken as printed."""
    out = []
    model = None
    for line in (GENERATED / "ch4_noise/tables/ch4_noise_frozen_gain.tex").read_text().splitlines():
        if "&" not in line or "$" not in line:
            continue
        cells = [c.strip() for c in line.strip()[:-2].split("&")]
        if cells[1] == "Solver":
            continue
        model = cells[0] or model
        values = [_parse(c)[0] for c in cells[2:]]
        out.append({"model": model, "solver": cells[1], "perp": values[0],
                    "added": values[1], "measured": values[2]})
    return out


# ---------------------------------------------------------------------------
# Chapter 4 (code ch5): reinforcement learning
# ---------------------------------------------------------------------------

def rl_sizes():
    experiment = "ch5_inflation_sizes"
    solvers = tuple(settings.CH5_SOLVERS)
    learned_solvers = [s for s in solvers if s != "baseline"]
    sizes = tuple(settings.CH5_INFLATION_SIZES)
    records = load(experiment)
    rows = with_suboptimality(tidy(records), by=("seed", "size"))
    learned = [r for r in rows if r["solver"] != "baseline"]

    params = {}
    for size in sizes:
        for solver in learned_solvers:
            total = mean_of(learned, solver, "policy_complexity", size=size)
            frozen = mean_of(learned, solver, "policy_complexity_frozen", size=size) or 0.0
            params[f"{solver}|{size}"] = {"total": sig(total, 7), "frozen": sig(frozen, 7)}

    runaway = {}
    for row in learned:
        key = f"{row['solver']}|{row['size']}"
        runaway[key] = runaway.get(key, 0) + int(row.get("runaway_episodes") or 0)

    large = [r for r in records if r.condition.get("size") == "large" and r.solver != "baseline"]
    payload = {
        "solvers": solver_meta(solvers),
        "sizes": list(sizes),
        "subopt": per_solver(learned, learned_solvers, "subopt", extra_by=("size",)),
        "params": params,
        "runaway": runaway,
        "curves": curves(large, learned_solvers, x="env_steps"),
    }

    stability = read_rows(f"{experiment}/tables/ch5_inflation_stability.tex")
    parameters = read_rows(f"{experiment}/tables/ch5_inflation_parameters.tex")
    for solver in learned_solvers:
        label = SOLVER_LABELS[solver]
        cell_large = payload["subopt"][f"{solver}|large"]
        printed = stability.get(label)
        if printed:
            # "k/10" is parsed as k.
            check(f"rl stable {label} large", cell_large["stable"], printed[4])
        check(f"rl params {label} large", params[f"{solver}|large"]["total"],
              (parameters[label][8][0], parameters[label][8][1]) if label in parameters else None)
        table = read_table(f"{experiment}/tables/ch5_inflation_large.tex")
        check(f"rl S {label} large", cell_large.get("mean"), table.get(("Suboptimality $S$", label)))
    write("rl_sizes", payload)


# ---------------------------------------------------------------------------
# Chapter 5 (code ch6): perception
# ---------------------------------------------------------------------------

def pixel_solvers():
    solvers = tuple(settings.CH6_COMPARISON_SOLVERS)
    learned_solvers = [s for s in solvers if s != "baseline"]
    records = load("ch6_solver_comparison")
    rows = with_suboptimality(tidy(records), by=("seed",))
    learned = [r for r in rows if r["solver"] != "baseline"]

    large_records = [r for r in load("ch5_inflation_sizes") if r.condition.get("size") == "large"]
    large_rows = with_suboptimality(tidy(large_records), by=("seed", "size"))
    large_learned = [r for r in large_rows if r["solver"] in learned_solvers]

    payload = {
        "solvers": solver_meta(solvers),
        "pixel": per_solver(learned, learned_solvers, "subopt"),
        "large": per_solver(large_learned, learned_solvers, "subopt"),
        "curves": curves([r for r in records if r.solver != "baseline"], learned_solvers),
    }
    table = read_table("ch6_solver_comparison/tables/ch6_solvers.tex")
    for solver in learned_solvers:
        label = SOLVER_LABELS[solver]
        check(f"pixel S {label}", payload["pixel"][solver]["mean"],
              table.get(("Suboptimality $S$", label)))
    write("pixel_solvers", payload)


def oracle_clean_cost(records) -> float:
    episodes = np.concatenate([
        np.asarray(r.arrays["test_costs"], dtype=float)
        for r in records if r.solver == "oracle_coarse"
    ])
    return float(np.mean(episodes[np.isfinite(episodes)]))


def perception():
    solvers = tuple(settings.CH6_SOLVERS)
    learned_solvers = [s for s in solvers if s != "oracle_coarse"]
    records = load("ch6_perception")
    rows = with_suboptimality(tidy(records), reference="oracle_coarse", by=("seed",))
    learned = [r for r in rows if r["solver"] != "oracle_coarse"]

    payload = {"solvers": solver_meta(solvers)}
    for metric in ("subopt", "r2_position", "r2_velocity", "r2_control",
                   "terminated_rate", "null_waste_mean"):
        payload[metric] = per_solver(learned, learned_solvers, metric)
    payload["params"] = {
        solver: {
            "total": sig(mean_of(learned, solver, "policy_complexity"), 8),
            "frozen": sig(mean_of(learned, solver, "policy_complexity_frozen") or 0.0, 8),
            "latent": sig(mean_of(learned, solver, "latent_dim")),
        }
        for solver in learned_solvers
    }
    payload["curves"] = curves([r for r in records if r.solver != "oracle_coarse"], learned_solvers)
    payload["oracle_clean_cost"] = sig(oracle_clean_cost(records), 6)

    table = read_table("ch6_perception/tables/ch6_perception.tex")
    for solver in learned_solvers:
        label = SOLVER_LABELS[solver]
        for metric, row in (("subopt", "Suboptimality $S$"),
                            ("r2_position", "Probe $R^2$, position"),
                            ("r2_velocity", "Probe $R^2$, velocity"),
                            ("terminated_rate", "Episodes exiting the screen")):
            check(f"perception {metric} {label}", payload[metric][solver]["mean"],
                  table.get((row, label)))
    write("perception", payload)
    return payload["oracle_clean_cost"]


def perception_noise(reference_cost):
    solvers = tuple(settings.CH6_NOISE_SOLVERS)
    payload = noise_track(
        "ch6_noise", solvers, "perception_noise",
        "ch6_noise/tables/channels/ch6_noise_channels_divergent.tex",
        reference_cost=reference_cost, terminated=True,
    )
    # Terminated rates against tab:perc-noise-terminated (percent, mean over seeds).
    lines = (GENERATED / "ch6_noise/tables/ch6_noise_terminated.tex").read_text().splitlines()
    channel = None
    for line in lines:
        if "&" not in line or "$" not in line:
            continue
        cells = [c.strip() for c in line.strip()[:-2].split("&")]
        channel = cells[0].lower() or channel
        label = cells[1]
        solver = next(s["key"] for s in payload["solvers"] if s["label"] == label)
        for level, text in zip(LEVELS, cells[2:]):
            key = "clean|none" if level == "none" else f"{channel}|{level}"
            got = payload["cells"][key]["term"].get(solver, {}).get("mean")
            value, mantissa = _parse(text)
            check(f"terminated % {label} {channel} {level}",
                  None if got is None else 100 * got, (value, mantissa))


# ---------------------------------------------------------------------------
# Constants for the sandbox, loop diagram and camera
# ---------------------------------------------------------------------------

def constants(base_gains):
    from scipy.linalg import solve_discrete_are

    h = 0.01
    a = np.array([[1.0, h], [0.0, 1.0]])
    b = np.array([[h * h / 2], [h]])
    q, r = np.eye(2), np.eye(1)
    p = solve_discrete_are(a, b, q, r)
    k_star = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    sigma0 = np.diag([100 / 3, 1 / 3])

    payload = {
        "h": h, "A": a.tolist(), "B": b.ravel().tolist(),
        "K_star": arr(k_star.ravel(), 6), "K0": [0.1, 0.5],
        "J_star": sig(float(np.trace(p @ sigma0)), 6),
        "x0_box": [10.0, 1.0], "T": settings.TEST_HORIZON,
        "sigma": {ch: {lv: v for lv, v in settings.NOISE_STD[ch].items()} for ch in CHANNELS},
        "sigma_camera": {ch: dict(v) for ch, v in settings.CH6_NOISE_STD.items()},
        "kappa_targets": settings.NOISE_COST_TARGETS,
        "sizes": {k: list(v) for k, v in settings.INFLATION_SIZES.items()},
        "base_gains": base_gains,
    }
    write("constants", payload)


def main():
    print("Chapter 3 (LQR)")
    lqr_track("ch4_true_model", tuple(settings.CH4_TRUE_SOLVERS), "lqr_true", "ch4_true")
    lqr_track("ch4_identified_model", tuple(settings.CH4_IDENTIFIED_SOLVERS),
              "lqr_identified", "ch4_identified")
    noise_track("ch4_true_model_noise", tuple(settings.CH4_TRUE_SOLVERS), "lqr_true_noise",
                "ch4_true_model_noise/tables/channels/ch4_true_model_noise_large_channels_divergent.tex",
                size="large")
    payload = noise_track("ch4_noise", tuple(settings.CH4_IDENTIFIED_SOLVERS), "lqr_noise",
                          "ch4_noise/tables/channels/ch4_noise_large_channels_divergent.tex",
                          size="large")
    payload["frozen_gain"] = frozen_gain()
    write("lqr_noise", payload)

    print("Chapter 4 (RL)")
    rl_sizes()
    noise_track("ch5_noise", tuple(settings.CH5_SOLVERS), "rl_noise",
                "ch5_noise/tables/channels/ch5_noise_large_channels_divergent.tex")

    print("Chapter 5 (perception)")
    pixel_solvers()
    reference = perception()
    perception_noise(reference)

    gains = {}
    for name in ("lqr_true", "lqr_identified"):
        gains.update(json.loads((OUT / f"{name}.json").read_text())["base_gains"])
    constants(gains)

    failed = [c for c in CHECKS if not c[3]]
    print(f"\nCross-check against thesis/generated: {len(CHECKS) - len(failed)}/{len(CHECKS)} ok")
    for name, got, expected, _ in failed:
        print(f"  MISMATCH {name}: exported {got}, thesis {expected}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
