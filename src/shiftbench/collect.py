"""Collect scripted-expert demonstrations into a single compressed .npz per task."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from tqdm import tqdm

from shiftbench.envs.env import CAMERAS

DEMO_SEED_OFFSET = 0  # demos use seeds [0, n); evaluation uses seeds >= 100_000


def rollout_expert(args: tuple[str, int, int]) -> dict | None:
    from shiftbench.envs.env import TabletopEnv

    task, seed, image_size = args
    global _ENV
    if "_ENV" not in globals() or _ENV.task.name != task:
        _ENV = TabletopEnv(task, image_size=image_size)
    env = _ENV
    obs = env.reset(seed)
    expert = env.task.expert(env, env.rng)
    episode = {k: [] for k in (*CAMERAS, "state", "action")}
    done = success = False
    while not done:
        action = expert.act()
        for k in (*CAMERAS, "state"):
            episode[k].append(obs[k])
        episode["action"].append(action)
        obs, success, done = env.step(action)
    if not success:
        return None
    return {k: np.stack(v) for k, v in episode.items()}


@dataclass
class Args:
    task: str = "pick_place"
    episodes: int = 200
    image_size: int = 96
    out_dir: Path = Path("data")
    workers: int = 12


def main(args: Args) -> Path:
    jobs = [(args.task, DEMO_SEED_OFFSET + i, args.image_size) for i in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        episodes = list(tqdm(pool.imap(rollout_expert, jobs), total=len(jobs), desc=args.task))
    kept = [e for e in episodes if e is not None]
    out = {k: np.concatenate([e[k] for e in kept]) for k in kept[0]}
    out["episode_ends"] = np.cumsum([len(e["action"]) for e in kept])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.task}.npz"
    np.savez_compressed(path, **out)
    print(
        f"{path}: {len(kept)}/{len(episodes)} successful episodes, {len(out['action'])} frames, "
        f"mean length {len(out['action']) / len(kept):.1f}"
    )
    return path


if __name__ == "__main__":
    main(tyro.cli(Args))
