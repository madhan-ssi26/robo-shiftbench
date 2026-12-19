"""Train one policy: `python -m shiftbench.train --task pick_place --objective flow --seed 0`."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro

from shiftbench.dataset import ChunkDataset, photometric_augment, random_crop
from shiftbench.policy import ChunkPolicy, Objective, PolicyConfig, save_policy


@dataclass
class TrainArgs:
    task: str = "pick_place"
    objective: Objective = "flow"
    seed: int = 0
    steps: int = 20_000
    batch_size: int = 64
    lr: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    augment: bool = False  # photometric augmentation (robustness ablation)
    episodes: int | None = None  # use only the first N demonstrations
    data_dir: Path = Path("data")
    out_dir: Path = Path("runs")
    name: str | None = None
    device: str = "cuda"
    amp: bool = True
    log_every: int = 100
    pretrained_backbone: bool = True


def lr_scale(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


def train(args: TrainArgs) -> Path:
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    cfg = PolicyConfig(objective=args.objective, pretrained_backbone=args.pretrained_backbone)
    data = ChunkDataset(
        args.data_dir / f"{args.task}.npz", cfg.cameras, cfg.horizon, args.device, args.episodes
    )
    policy = ChunkPolicy(cfg).to(args.device)
    policy.set_stats(data.stats())
    ema = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.param_groups(args.lr, args.lr_backbone, args.weight_decay))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_scale(s, args.warmup_steps, args.steps)
    )

    run = args.name or f"{args.objective}_s{args.seed}"
    out = args.out_dir / args.task / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(asdict(args), default=str, indent=2))
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"{run}: {n_params / 1e6:.1f}M trainable params, {len(data)} frames, {data.n_episodes} episodes")

    # Guard against silent no-op training: a probe weight must move once the optimizer steps.
    probe = policy.decoder.head.weight
    probe_before = probe.detach().clone()

    log = (out / "train_log.jsonl").open("w")
    policy.train()
    start = time.time()
    use_amp = args.amp and args.device.startswith("cuda")
    for step in range(args.steps):
        images, state, actions = data.sample(args.batch_size, gen)
        images = random_crop(images, cfg.crop, gen).float() / 255.0
        if args.augment:
            images = photometric_augment(images, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, metrics = policy.compute_loss(images, state, actions)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        ema_update(ema, policy, min(args.ema_decay, (1 + step) / (10 + step)))
        if step == 10 and torch.equal(probe.detach(), probe_before):
            raise RuntimeError("weights did not change after 10 optimizer steps")
        if step % args.log_every == 0 or step == args.steps - 1:
            rec = {
                "step": step, "loss": loss.item(), "grad_norm": grad_norm.item(),
                "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - start, **metrics,
            }  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % (args.log_every * 10) == 0:
                print(f"  step {step:6d} loss {loss.item():.4f} ({(step + 1) / (time.time() - start):.1f} it/s)")
    log.close()
    path = out / "policy.pt"
    save_policy(ema, path, {"task": args.task, "seed": args.seed, "steps": args.steps})
    print(f"saved {path} after {(time.time() - start) / 60:.1f} min")
    return path


if __name__ == "__main__":
    train(tyro.cli(TrainArgs))
