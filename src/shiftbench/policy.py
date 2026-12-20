"""One action-chunking architecture, three training objectives.

The observation encoder and the chunk decoder are identical for every objective, so differences in
the benchmark come from the objective and its sampler, not from capacity or perception:

* ``act``        L1 regression with a CVAE latent, as in ACT (Zhao et al., 2023).
* ``diffusion``  epsilon-prediction DDPM training with DDIM sampling (Chi et al., 2023).
* ``flow``       conditional flow matching on straight noise-to-data paths with Euler sampling
                 (Lipman et al., 2023; the action head used by pi0 and SmolVLA).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn
from torchvision.ops import FrozenBatchNorm2d

Objective = Literal["act", "diffusion", "flow"]


@dataclass
class PolicyConfig:
    objective: Objective = "flow"
    horizon: int = 16
    n_action_steps: int = 8
    state_dim: int = 4
    action_dim: int = 4
    cameras: tuple[str, ...] = ("front", "wrist")
    image_size: int = 96
    crop: int = 88
    d_model: int = 256
    n_heads: int = 4
    enc_layers: int = 4
    dec_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    pretrained_backbone: bool = True
    # act
    latent_dim: int = 32
    kl_weight: float = 10.0
    # diffusion / flow
    train_timesteps: int = 100
    sample_steps: int = 10


def sinusoidal_embedding(t: Tensor, dim: int) -> Tensor:
    """t in [0, 1], shape (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=t.device) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class ObservationEncoder(nn.Module):
    """ResNet-18 (stride 16) feature tokens for every camera plus a state token -> transformer."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        weights = (
            torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained_backbone else None
        )
        resnet = torchvision.models.resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3,
        )  # fmt: skip
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        side = math.ceil(cfg.crop / 16)
        self.proj = nn.Conv2d(256, cfg.d_model, 1)
        self.pos = nn.Parameter(torch.randn(len(cfg.cameras), side * side, cfg.d_model) * 0.02)
        self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.dim_feedforward, cfg.dropout,
            batch_first=True, norm_first=True,
        )  # fmt: skip
        self.encoder = nn.TransformerEncoder(layer, cfg.enc_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, images: Tensor, state: Tensor, extra: Tensor | None = None) -> Tensor:
        """images: (B, n_cam, 3, H, W) in [0, 1]; state: (B, state_dim) normalised."""
        b, n_cam = images.shape[:2]
        x = (images.flatten(0, 1) - self.mean) / self.std
        feats = self.proj(self.backbone(x)).flatten(2).transpose(1, 2)  # (B*n_cam, hw, d)
        feats = feats.view(b, n_cam, -1, feats.shape[-1]) + self.pos[None]
        tokens = [feats.flatten(1, 2), self.state_proj(state)[:, None]]
        if extra is not None:
            tokens.append(extra[:, None])
        return self.norm(self.encoder(torch.cat(tokens, dim=1)))


class ChunkDecoder(nn.Module):
    """Transformer decoder over `horizon` action tokens with cross-attention to the observation."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.query_pos = nn.Parameter(torch.randn(cfg.horizon, cfg.d_model) * 0.02)
        if cfg.objective != "act":  # ACT decodes from learned queries only
            self.action_in = nn.Linear(cfg.action_dim, cfg.d_model)
            self.time_mlp = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model)
            )
        layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.n_heads, cfg.dim_feedforward, cfg.dropout,
            batch_first=True, norm_first=True,
        )  # fmt: skip
        self.decoder = nn.TransformerDecoder(layer, cfg.dec_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.action_dim)
        self.d_model = cfg.d_model

    def forward(
        self, memory: Tensor, noisy: Tensor | None = None, t: Tensor | None = None
    ) -> Tensor:
        queries = self.query_pos[None].expand(memory.shape[0], -1, -1)
        if noisy is not None:
            time = self.time_mlp(sinusoidal_embedding(t, self.d_model))
            queries = queries + self.action_in(noisy) + time[:, None]
        return self.head(self.norm(self.decoder(queries, memory)))


class LatentEncoder(nn.Module):
    """ACT's CVAE posterior q(z | state, action chunk)."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(cfg.horizon + 2, cfg.d_model) * 0.02)
        self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.action_proj = nn.Linear(cfg.action_dim, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.dim_feedforward, cfg.dropout,
            batch_first=True, norm_first=True,
        )  # fmt: skip
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(cfg.d_model, 2 * cfg.latent_dim)

    def forward(self, state: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        tokens = torch.cat(
            [
                self.cls.expand(len(state), -1, -1),
                self.state_proj(state)[:, None],
                self.action_proj(actions),
            ],
            dim=1,
        )
        mu, logvar = self.out(self.encoder(tokens + self.pos[None])[:, 0]).chunk(2, dim=-1)
        return mu, logvar


class ChunkPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_encoder = ObservationEncoder(cfg)
        self.decoder = ChunkDecoder(cfg)
        if cfg.objective == "act":
            self.latent_encoder = LatentEncoder(cfg)
            self.latent_proj = nn.Linear(cfg.latent_dim, cfg.d_model)
        if cfg.objective == "diffusion":
            # squared-cosine schedule (Nichol & Dhariwal, 2021)
            steps = torch.arange(cfg.train_timesteps + 1) / cfg.train_timesteps
            f = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
            self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, dim=0))
        for name, dim in (("state", cfg.state_dim), ("action", cfg.action_dim)):
            self.register_buffer(f"{name}_min", torch.zeros(dim))
            self.register_buffer(f"{name}_max", torch.ones(dim))

    # ---- normalisation ---------------------------------------------------------------------
    def set_stats(self, stats: dict[str, Tensor]) -> None:
        for key in ("state_min", "state_max", "action_min", "action_max"):
            getattr(self, key).copy_(stats[key])

    def normalize(self, x: Tensor, kind: str) -> Tensor:
        lo, hi = getattr(self, f"{kind}_min"), getattr(self, f"{kind}_max")
        return 2 * (x - lo) / (hi - lo).clamp(min=1e-6) - 1

    def unnormalize(self, x: Tensor, kind: str) -> Tensor:
        lo, hi = getattr(self, f"{kind}_min"), getattr(self, f"{kind}_max")
        return (x + 1) / 2 * (hi - lo) + lo

    def center_crop(self, images: Tensor) -> Tensor:
        off = (images.shape[-1] - self.cfg.crop) // 2
        return images[..., off : off + self.cfg.crop, off : off + self.cfg.crop]

    # ---- training --------------------------------------------------------------------------
    def compute_loss(self, images: Tensor, state: Tensor, actions: Tensor) -> tuple[Tensor, dict]:
        """images: (B, n_cam, 3, crop, crop) in [0, 1]; state and actions in raw units."""
        cfg = self.cfg
        state, actions = self.normalize(state, "state"), self.normalize(actions, "action")
        if cfg.objective == "act":
            mu, logvar = self.latent_encoder(state, actions)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            memory = self.obs_encoder(images, state, self.latent_proj(z))
            l1 = F.l1_loss(self.decoder(memory), actions)
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
            return l1 + cfg.kl_weight * kl, {"l1": l1.item(), "kl": kl.item()}
        memory = self.obs_encoder(images, state)
        noise = torch.randn_like(actions)
        if cfg.objective == "diffusion":
            k = torch.randint(0, cfg.train_timesteps, (len(actions),), device=actions.device)
            ab = self.alphas_cumprod[k].view(-1, 1, 1)
            noisy = ab.sqrt() * actions + (1 - ab).sqrt() * noise
            pred = self.decoder(memory, noisy, k / cfg.train_timesteps)
            loss = F.mse_loss(pred, noise)
        else:
            t = torch.rand(len(actions), device=actions.device)
            tt = t.view(-1, 1, 1)
            noisy = (1 - tt) * noise + tt * actions
            pred = self.decoder(memory, noisy, t)
            loss = F.mse_loss(pred, actions - noise)
        return loss, {"mse": loss.item()}

    # ---- inference -------------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self, images: Tensor, state: Tensor, noise: Tensor | None = None, steps: int | None = None
    ) -> Tensor:
        """Returns an action chunk (B, horizon, action_dim) in raw units.

        images: (B, n_cam, 3, crop, crop) in [0, 1]; state in raw units. `noise` fixes the initial
        sample for diffusion/flow so evaluations are reproducible.
        """
        cfg = self.cfg
        state = self.normalize(state, "state")
        b = len(state)
        if cfg.objective == "act":
            z = torch.zeros(b, cfg.latent_dim, device=state.device)
            memory = self.obs_encoder(images, state, self.latent_proj(z))
            return self.unnormalize(self.decoder(memory), "action")
        memory = self.obs_encoder(images, state)
        steps = steps or cfg.sample_steps
        x = (
            noise
            if noise is not None
            else torch.randn(b, cfg.horizon, cfg.action_dim, device=state.device)
        )
        if cfg.objective == "flow":
            for i in range(steps):
                t = torch.full((b,), i / steps, device=x.device)
                x = x + self.decoder(memory, x, t) / steps
        else:
            ks = torch.linspace(cfg.train_timesteps - 1, 0, steps, device=x.device).round().long()
            for i, k in enumerate(ks):
                ab = self.alphas_cumprod[k]
                ab_prev = self.alphas_cumprod[ks[i + 1]] if i + 1 < steps else torch.ones_like(ab)
                eps = self.decoder(memory, x, (k / cfg.train_timesteps).expand(b))
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return self.unnormalize(x.clamp(-1, 1), "action")

    def param_groups(self, lr: float, lr_backbone: float, weight_decay: float) -> list[dict]:
        backbone = [p for p in self.obs_encoder.backbone.parameters() if p.requires_grad]
        ids = {id(p) for p in backbone}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [
            {"params": rest, "lr": lr, "weight_decay": weight_decay},
            {"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay},
        ]


def save_policy(policy: ChunkPolicy, path, extra: dict | None = None) -> None:
    torch.save(
        {"config": asdict(policy.cfg), "state_dict": policy.state_dict(), **(extra or {})}, path
    )


def load_policy(path, device: str | torch.device = "cpu") -> ChunkPolicy:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = PolicyConfig(**{**ckpt["config"], "pretrained_backbone": False})
    cfg.cameras = tuple(cfg.cameras)
    policy = ChunkPolicy(cfg)
    policy.load_state_dict(ckpt["state_dict"])
    return policy.to(device).eval()
