"""Two follow-up analyses on trained policies (run after `run_benchmark.py`):

1. sampler steps: nominal success of the diffusion and flow policies when the number of
   denoising / integration steps is reduced, with the inference time per action chunk
2. mode choice: on `two_bin`, where demonstrations place the cube on either of two pads at random,
   which pad each policy chooses

Writes results/extra.json.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

from shiftbench.envs.env import TabletopEnv
from shiftbench.envs.vec import VecEnv
from shiftbench.evaluate import EVAL_SEED_OFFSET, EvalArgs, chunk_noise, obs_to_batch, run_shift

# PyTorch is imported inside functions: the environment workers re-import this script.

OBJECTIVES = ("act", "diffusion", "flow")


@dataclass
class Args:
    runs_dir: Path = Path("runs")
    out: Path = Path("results/extra.json")
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    steps: list[int] = field(default_factory=lambda: [1, 2, 5, 10])
    episodes: int = 50
    device: str = "cuda"


def chunk_latency_ms(policy, device: str, steps: int | None) -> float:
    import torch

    cfg = policy.cfg
    images = torch.rand(1, len(cfg.cameras), 3, cfg.crop, cfg.crop, device=device)
    state = torch.zeros(1, cfg.state_dim, device=device)
    for _ in range(10):
        policy.sample(images, state, steps=steps)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        policy.sample(images, state, steps=steps)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 50 * 1000


def sampler_steps(args: Args) -> dict:
    from shiftbench.policy import load_policy

    out: dict = {}
    with VecEnv("pick_place", 8) as envs:
        for objective in ("diffusion", "flow"):
            for seed in args.seeds:
                ckpt = args.runs_dir / "pick_place" / f"{objective}_s{seed}" / "policy.pt"
                policy = load_policy(ckpt, args.device)
                for steps in args.steps:
                    eval_args = EvalArgs(
                        ckpt, episodes=args.episodes, sample_steps=steps, device=args.device
                    )
                    res = run_shift(policy, envs, "nominal", eval_args)
                    cell = out.setdefault(objective, {}).setdefault(
                        str(steps), {"success": [], "latency_ms": []}
                    )
                    cell["success"].append(float(np.mean(res["successes"])))
                    cell["latency_ms"].append(chunk_latency_ms(policy, args.device, steps))
                    print(f"{objective} seed {seed} steps {steps}: {cell['success'][-1]:.2f} "
                          f"{cell['latency_ms'][-1]:.1f} ms", flush=True)  # fmt: skip
    policy = load_policy(
        args.runs_dir / "pick_place" / f"act_s{args.seeds[0]}" / "policy.pt", args.device
    )
    out["act"] = {"latency_ms": chunk_latency_ms(policy, args.device, None)}
    return out


def mode_choice(args: Args) -> dict:
    """Side of the pad the cube ends on (-1 = right pad at y < 0, +1 = left pad), per episode."""
    from shiftbench.policy import load_policy

    env = TabletopEnv("two_bin")
    out: dict = {}
    for objective in OBJECTIVES:
        for seed in args.seeds:
            policy = load_policy(
                args.runs_dir / "two_bin" / f"{objective}_s{seed}" / "policy.pt", args.device
            )
            sides = []
            for episode in range(args.episodes):
                ep_seed = EVAL_SEED_OFFSET + episode
                obs = env.reset(ep_seed)
                done = success = False
                replan = 0
                while not done:
                    images, state = obs_to_batch(policy, [obs], args.device)
                    noise = chunk_noise(policy, [ep_seed], replan, args.device)
                    chunk = policy.sample(images, state, noise=noise)[0].cpu().numpy()
                    replan += 1
                    for action in chunk[: policy.cfg.n_action_steps]:
                        obs, success, done = env.step(action)
                        if done:
                            break
                if success:
                    sides.append(int(np.sign(env.body_pos("cube")[1])))
            left = float(np.mean([s > 0 for s in sides])) if sides else float("nan")
            out.setdefault(objective, []).append(
                {"seed": seed, "successes": len(sides), "left_fraction": left}
            )
            print(
                f"two_bin {objective} seed {seed}: {len(sides)} successes, {100 * left:.0f}% on the left pad",
                flush=True,
            )
    env.close()
    return out


def demo_side_fraction() -> float:
    """Fraction of demonstrations that go to the left pad (the expert picks at random)."""
    data = np.load("data/two_bin.npz")
    ends = data["episode_ends"]
    final_y = data["action"][ends - 1, 1]
    return float(np.mean(final_y > 0))


def main(args: Args) -> None:
    result = {"sampler_steps": sampler_steps(args), "mode_choice": mode_choice(args)}
    result["mode_choice"]["demonstrations_left_fraction"] = demo_side_fraction()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
