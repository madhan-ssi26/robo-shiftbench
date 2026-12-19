"""Resumable queue for the full benchmark: train and evaluate every (seed, task, objective).

Runs are ordered seed-first so that a partially finished queue is still a complete, balanced
benchmark over fewer seeds. Finished stages are skipped, so the script can be re-run after a crash.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import tyro

from shiftbench.envs.shifts import SHIFTS


@dataclass
class Args:
    tasks: list[str] = field(default_factory=lambda: ["pick_place", "two_bin", "stack"])
    objectives: list[str] = field(default_factory=lambda: ["flow", "diffusion", "act"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    steps: int = 12_000
    episodes: int = 50
    out_dir: Path = Path("runs")
    log_dir: Path = Path("logs")


def run(cmd: list[str], log: Path) -> None:
    with log.open("a") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if code != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed with exit code {code}; see {log}")


def eval_done(path: Path, episodes: int) -> bool:
    if not path.exists():
        return False
    shifts = json.loads(path.read_text()).get("shifts", {})
    return all(len(shifts.get(s, {}).get("successes", [])) >= episodes for s in SHIFTS)


def main(args: Args) -> None:
    args.log_dir.mkdir(exist_ok=True)
    py = [sys.executable, "-u", "-m"]
    for seed in args.seeds:
        for task in args.tasks:
            for objective in args.objectives:
                run_dir = args.out_dir / task / f"{objective}_s{seed}"
                log = args.log_dir / f"{task}_{objective}_s{seed}.log"
                start = time.time()
                if not (run_dir / "policy.pt").exists():
                    run([*py, "shiftbench.train", "--task", task, "--objective", objective,
                         "--seed", str(seed), "--steps", str(args.steps),
                         "--out-dir", str(args.out_dir)], log)  # fmt: skip
                if not eval_done(run_dir / "eval.json", args.episodes):
                    run([*py, "shiftbench.evaluate", "--checkpoint", str(run_dir / "policy.pt"),
                         "--episodes", str(args.episodes)], log)  # fmt: skip
                nominal = json.loads((run_dir / "eval.json").read_text())["shifts"]["nominal"]
                rate = sum(nominal["successes"]) / len(nominal["successes"])
                print(f"{time.strftime('%H:%M')} {task:>10s} {objective:>9s} seed {seed}: "
                      f"nominal {rate:.2f} ({(time.time() - start) / 60:.0f} min)", flush=True)  # fmt: skip


if __name__ == "__main__":
    main(tyro.cli(Args))
