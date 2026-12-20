"""Roll out a trained policy under named distribution shifts.

`python -m shiftbench.evaluate --checkpoint runs/pick_place/flow_s0/policy.pt --shifts nominal`

Every policy sees the same initial scenes (seeds 100_000 + i, disjoint from demonstration seeds)
and, for the stochastic samplers, the same initial noise, so comparisons are paired.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tyro

from shiftbench.envs.shifts import SHIFTS
from shiftbench.envs.vec import VecEnv

# Environment workers are spawned processes that re-import this module. PyTorch is therefore
# imported inside the functions that need it, so that a worker costs tens of megabytes, not a
# gigabyte.
if TYPE_CHECKING:
    import torch

    from shiftbench.policy import ChunkPolicy

EVAL_SEED_OFFSET = 100_000


@dataclass
class EvalArgs:
    checkpoint: Path
    shifts: list[str] = field(default_factory=lambda: list(SHIFTS))
    episodes: int = 50
    n_envs: int = 8
    max_steps: int = 150
    sample_steps: int | None = None  # override the number of denoising / integration steps
    n_action_steps: int | None = None  # override how many actions of each chunk are executed
    out: Path | None = None  # defaults to <checkpoint dir>/eval.json
    video_dir: Path | None = None  # if set, saves the first episode of every shift
    device: str = "cuda"
    overwrite: bool = False


def obs_to_batch(
    policy: ChunkPolicy, obs: list[dict], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    images = np.stack([np.stack([o[c] for c in policy.cfg.cameras]) for o in obs])
    images = torch.from_numpy(images).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
    state = torch.from_numpy(np.stack([o["state"] for o in obs])).to(device)
    return policy.center_crop(images), state


def chunk_noise(policy: ChunkPolicy, seeds: list[int], replan: int, device: str) -> torch.Tensor:
    import torch

    cfg = policy.cfg
    out = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed * 1000 + replan)
        out.append(torch.randn(cfg.horizon, cfg.action_dim, generator=gen))
    return torch.stack(out).to(device)


def run_shift(
    policy: ChunkPolicy, envs: VecEnv, shift: str, args: EvalArgs, video: Path | None = None
) -> dict:
    n_exec = args.n_action_steps or policy.cfg.n_action_steps
    successes, lengths = [], []
    for wave_start in range(0, args.episodes, len(envs)):
        seeds = [
            EVAL_SEED_OFFSET + i
            for i in range(wave_start, min(args.episodes, wave_start + len(envs)))
        ]
        ids = list(range(len(seeds)))
        obs = dict(zip(ids, envs.reset(ids, seeds, shift)))
        result = {i: (False, args.max_steps) for i in ids}
        active = list(ids)
        frames = []
        for replan in range(-(-args.max_steps // n_exec)):
            if not active:
                break
            images, state = obs_to_batch(policy, [obs[i] for i in active], args.device)
            noise = chunk_noise(policy, [seeds[i] for i in active], replan, args.device)
            chunks = (
                policy.sample(images, state, noise=noise, steps=args.sample_steps).cpu().numpy()
            )
            plan = dict(zip(active, chunks))
            for k in range(n_exec):
                if not active:
                    break
                out = envs.step(active, [plan[i][k] for i in active])
                if video is not None and wave_start == 0 and 0 in active:
                    frames.append(envs.frame(0, "overview", 320))
                still = []
                for i, (o, success, done) in zip(active, out):
                    obs[i] = o
                    if done:
                        result[i] = (success, replan * n_exec + k + 1)
                    else:
                        still.append(i)
                active = still
        if video is not None and frames:
            video.parent.mkdir(parents=True, exist_ok=True)
            import imageio

            imageio.mimsave(video, frames, fps=10, macro_block_size=1)
        successes += [bool(result[i][0]) for i in ids]
        lengths += [int(result[i][1]) for i in ids]
    return {"successes": successes, "lengths": lengths}


def evaluate(args: EvalArgs) -> dict:
    import torch

    from shiftbench.policy import load_policy

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = ckpt["task"]
    policy = load_policy(args.checkpoint, args.device)
    out_path = args.out or args.checkpoint.parent / "eval.json"
    results = json.loads(out_path.read_text()) if out_path.exists() and not args.overwrite else {}
    results.update(task=task, objective=policy.cfg.objective, seed=ckpt["seed"])
    results.setdefault("shifts", {})
    todo = [s for s in args.shifts if s not in results["shifts"]]
    if not todo:
        return results
    with VecEnv(task, args.n_envs, policy.cfg.image_size, args.max_steps) as envs:
        for shift in todo:
            video = args.video_dir / f"{shift}.mp4" if args.video_dir else None
            res = run_shift(policy, envs, shift, args, video)
            results["shifts"][shift] = res
            out_path.write_text(json.dumps(results))
            print(f"{args.checkpoint.parent.name:>16s} {task:>10s} {shift:<16s} "
                  f"{np.mean(res['successes']):.2f} ({sum(res['successes'])}/{len(res['successes'])})", flush=True)  # fmt: skip
    return results


if __name__ == "__main__":
    evaluate(tyro.cli(EvalArgs))
