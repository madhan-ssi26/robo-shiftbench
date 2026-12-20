"""Aggregate evaluation results into tables and figures: `python -m shiftbench.report`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro

from shiftbench.envs.shifts import SHIFTS, family_of

OBJECTIVES = ("act", "diffusion", "flow")
LABELS = {"act": "ACT (L1 + CVAE)", "diffusion": "Diffusion (DDIM)", "flow": "Flow matching"}
COLORS = {"act": "#4c72b0", "diffusion": "#dd8452", "flow": "#55a868"}
FAMILIES = ("visual", "physical", "spatial", "control")


@dataclass
class ReportArgs:
    runs_dir: Path = Path("runs")
    out_dir: Path = Path("results")
    bootstrap: int = 2000


def load_runs(runs_dir: Path) -> dict[tuple[str, str], dict[int, dict[str, np.ndarray]]]:
    """{(task, objective): {seed: {shift: bool successes}}}, complete evaluations only."""
    runs: dict = {}
    for path in sorted(runs_dir.glob("*/*/eval.json")):
        data = json.loads(path.read_text())
        if not all(s in data["shifts"] for s in SHIFTS):
            continue
        shifts = {s: np.array(r["successes"], dtype=bool) for s, r in data["shifts"].items()}
        runs.setdefault((data["task"], data["objective"]), {})[data["seed"]] = shifts
    return runs


def balanced(runs: dict) -> tuple[dict, list[str], list[int]]:
    """Keep the training seeds that are complete for every task and objective, so that all
    comparisons (across objectives and across tasks) are paired and equally weighted."""
    tasks = sorted({t for t, _ in runs if all(runs.get((t, o)) for o in OBJECTIVES)})
    if not tasks:
        return {}, [], []
    common = set.intersection(*(set(runs[(t, o)]) for t in tasks for o in OBJECTIVES))
    kept = {(t, o): {s: runs[(t, o)][s] for s in sorted(common)} for t in tasks for o in OBJECTIVES}
    return kept, (tasks if common else []), sorted(common)


def success_matrix(seeds: dict[int, dict[str, np.ndarray]], shifts: list[str]) -> np.ndarray:
    """(n_seeds, n_shifts, n_episodes) booleans."""
    return np.stack([np.stack([seeds[s][shift] for shift in shifts]) for s in sorted(seeds)])


def bootstrap_ci(x: np.ndarray, stat, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile CI resampling training seeds and evaluation episodes (both with replacement).
    x has shape (n_seeds, ..., n_episodes); episode resampling is shared across seeds and across
    the middle axes because all policies are evaluated on the same initial scenes."""
    n_seeds, n_eps = x.shape[0], x.shape[-1]
    values = np.empty(n)
    for i in range(n):
        seeds = rng.integers(n_seeds, size=n_seeds)
        eps = rng.integers(n_eps, size=n_eps)
        values[i] = stat(x[seeds][..., eps])
    return tuple(np.percentile(values, [2.5, 97.5]))


def fmt(mean: float, ci: tuple[float, float]) -> str:
    return f"{100 * mean:.0f} [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"


def main(args: ReportArgs) -> None:
    runs, tasks, seeds = balanced(load_runs(args.runs_dir))
    if not tasks:
        raise SystemExit("no task has a complete evaluation for all objectives yet")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    shifts = list(SHIFTS)
    shifted = [s for s in shifts if s != "nominal"]
    mats = {key: success_matrix(v, shifts) for key, v in runs.items()}  # (seed, shift, episode)
    n_eps = next(iter(mats.values())).shape[-1]
    lines = [
        "# Results",
        "",
        (
            f"Tasks: {', '.join(tasks)}. Training seeds per cell: "
            f"{', '.join(str(len(runs[(t, OBJECTIVES[0])])) for t in tasks)}. "
            f"{n_eps} evaluation episodes per policy and condition. "
            "Values are success rates in percent with 95% bootstrap intervals over training seeds "
            "and evaluation episodes."
        ),
        "",
    ]
    summary: dict = {"tasks": tasks, "seeds": seeds, "episodes": n_eps, "cells": {}}

    # ---- table 1: nominal and mean shifted success ------------------------------------------
    lines += [
        "## Nominal and shifted success",
        "",
        "| Task | Objective | Nominal | Mean over 16 shifts | Retained |",
        "|---|---|---|---|---|",
    ]
    nominal_idx = shifts.index("nominal")
    shifted_idx = [shifts.index(s) for s in shifted]
    for task in tasks:
        for obj in OBJECTIVES:
            m = mats[(task, obj)]

            def nom(x: np.ndarray) -> float:
                return x[:, nominal_idx].mean()

            def shf(x: np.ndarray) -> float:
                return x[:, shifted_idx].mean()

            def ret(x: np.ndarray) -> float:
                return x[:, shifted_idx].mean() / max(x[:, nominal_idx].mean(), 1e-9)

            cell = {
                "nominal": (nom(m), bootstrap_ci(m, nom, args.bootstrap, rng)),
                "shifted": (shf(m), bootstrap_ci(m, shf, args.bootstrap, rng)),
                "retained": (ret(m), bootstrap_ci(m, ret, args.bootstrap, rng)),
                "per_seed_nominal": m[:, nominal_idx].mean(-1).tolist(),
            }
            summary["cells"][f"{task}/{obj}"] = cell
            lines.append(
                f"| {task} | {LABELS[obj]} | {fmt(*cell['nominal'])} | {fmt(*cell['shifted'])} | "
                f"{fmt(*cell['retained'])} |"
            )
    lines.append("")

    # ---- table 2: paired differences ---------------------------------------------------------
    lines += [
        "## Paired differences (percentage points, pooled over tasks)",
        "",
        "Policies are compared on identical scenes, so the interval is on the paired difference.",
        "",
        "| Comparison | Nominal | Mean over shifts |",
        "|---|---|---|",
    ]
    pooled = {o: np.concatenate([mats[(t, o)] for t in tasks], axis=1) for o in OBJECTIVES}
    n_shift = len(shifts)
    nom_cols = [i * n_shift + nominal_idx for i in range(len(tasks))]
    shf_cols = [i * n_shift + j for i in range(len(tasks)) for j in shifted_idx]
    for a, b in (("flow", "diffusion"), ("flow", "act"), ("diffusion", "act")):
        if pooled[a].shape != pooled[b].shape:
            continue
        diff = pooled[a].astype(float) - pooled[b].astype(float)
        cells = []
        for cols in (nom_cols, shf_cols):
            stat = lambda x, cols=cols: x[:, cols].mean()
            lo, hi = bootstrap_ci(diff, stat, args.bootstrap, rng)
            cells.append(f"{100 * stat(diff):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        lines.append(f"| {LABELS[a]} minus {LABELS[b]} | {cells[0]} | {cells[1]} |")
    lines.append("")

    # ---- table 3: per-shift success pooled over tasks ----------------------------------------
    lines += [
        "## Success by condition (pooled over tasks)",
        "",
        "| Family | Condition | " + " | ".join(LABELS[o] for o in OBJECTIVES) + " |",
        "|---|---|" + "---|" * len(OBJECTIVES),
    ]
    per_shift = {
        o: np.stack([mats[(t, o)].mean((0, 2)) for t in tasks]).mean(0) for o in OBJECTIVES
    }
    for shift in shifts:
        i = shifts.index(shift)
        row = " | ".join(f"{100 * per_shift[o][i]:.0f}" for o in OBJECTIVES)
        lines.append(f"| {family_of(shift)} | {shift} | {row} |")
    lines.append("")
    summary["per_shift"] = {o: dict(zip(shifts, per_shift[o].tolist())) for o in OBJECTIVES}

    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- figure 1: per-shift success ---------------------------------------------------------
    order = ["nominal"] + [s for f in FAMILIES for s in shifted if family_of(s) == f]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    width = 0.27
    xs = np.arange(len(order))
    for k, obj in enumerate(OBJECTIVES):
        vals = [100 * per_shift[obj][shifts.index(s)] for s in order]
        ax.bar(xs + (k - 1) * width, vals, width, label=LABELS[obj], color=COLORS[obj])
    bounds = np.cumsum([1] + [sum(family_of(s) == f for s in shifted) for f in FAMILIES])
    for b, fam in zip(bounds[:-1], FAMILIES):
        ax.axvline(b - 0.5, color="0.6", lw=0.8, ls="--")
        ax.text(b - 0.4, 103, fam, fontsize=9, color="0.3")
    ax.set_xticks(xs, order, rotation=40, ha="right")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=3, frameon=False)
    ax.set_title(f"Success under distribution shift (mean over {', '.join(tasks)})")
    fig.tight_layout()
    fig.savefig(args.out_dir / "shift_success.png", dpi=160)
    plt.close(fig)

    # ---- figure 2: nominal success per task with per-seed points ----------------------------
    fig, ax = plt.subplots(figsize=(1.6 + 2.2 * len(tasks), 3.6))
    for k, obj in enumerate(OBJECTIVES):
        for j, task in enumerate(tasks):
            cell = summary["cells"][f"{task}/{obj}"]
            x = j + (k - 1) * width
            ax.bar(
                x,
                100 * cell["nominal"][0],
                width,
                color=COLORS[obj],
                label=LABELS[obj] if j == 0 else None,
            )
            ax.scatter(
                [x] * len(cell["per_seed_nominal"]),
                100 * np.array(cell["per_seed_nominal"]),
                color="k",
                s=12,
                zorder=3,
            )
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_ylabel("nominal success rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("In-distribution success (dots: training seeds)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "nominal_success.png", dpi=160)
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main(tyro.cli(ReportArgs))
