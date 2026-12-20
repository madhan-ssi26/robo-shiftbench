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


def kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.call(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        subprocess.call(["pkill", "-KILL", "-P", str(pid)])


def run(cmd: list[str], log: Path, attempts: int = 60, stall_s: int = 300) -> None:
    """Runs a stage, retrying failures (the GPU is shared, so out-of-memory and CUDA errors from
    other jobs do happen). A stage whose log stops growing for `stall_s` seconds is treated as hung
    and killed; training resumes from its last checkpoint on the next attempt."""
    for attempt in range(1, attempts + 1):
        with log.open("a") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            last_size, last_change = -1, time.time()
            while proc.poll() is None:
                time.sleep(10)
                size = log.stat().st_size
                if size != last_size:
                    last_size, last_change = size, time.time()
                elif time.time() - last_change > stall_s:
                    kill_tree(proc.pid)
                    proc.wait()
                    break
        if proc.returncode == 0:
            return
        print(f"{time.strftime('%H:%M')} attempt {attempt}/{attempts} failed "
              f"(exit {proc.returncode}): {' '.join(cmd[3:8])}", flush=True)  # fmt: skip
        time.sleep(120)
    raise RuntimeError(f"{' '.join(cmd)} failed {attempts} times; see {log}")


def eval_done(path: Path, episodes: int) -> bool:
    if not path.exists():
        return False
    shifts = json.loads(path.read_text()).get("shifts", {})
    return all(len(shifts.get(s, {}).get("successes", [])) >= episodes for s in SHIFTS)


def main(args: Args) -> None:
    args.log_dir.mkdir(exist_ok=True)
    if sys.platform == "win32":  # keep the machine awake while the queue runs
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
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
