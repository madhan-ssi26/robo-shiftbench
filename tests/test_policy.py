import numpy as np
import pytest
import torch

from shiftbench.dataset import ChunkDataset, photometric_augment, random_crop
from shiftbench.policy import ChunkPolicy, PolicyConfig, load_policy, save_policy
from shiftbench.train import lr_scale

OBJECTIVES = ["act", "diffusion", "flow"]


def tiny_cfg(objective):
    return PolicyConfig(
        objective=objective, d_model=64, n_heads=2, enc_layers=1, dec_layers=1,
        dim_feedforward=128, pretrained_backbone=False, dropout=0.0,
    )  # fmt: skip


def batch(cfg, b=4):
    g = torch.Generator().manual_seed(0)
    images = torch.rand(b, len(cfg.cameras), 3, cfg.crop, cfg.crop, generator=g)
    state = torch.rand(b, cfg.state_dim, generator=g)
    actions = torch.rand(b, cfg.horizon, cfg.action_dim, generator=g)
    return images, state, actions


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_loss_and_sample_shapes(objective):
    cfg = tiny_cfg(objective)
    policy = ChunkPolicy(cfg)
    images, state, actions = batch(cfg)
    loss, metrics = policy.compute_loss(images, state, actions)
    assert loss.ndim == 0 and torch.isfinite(loss) and metrics
    chunk = policy.eval().sample(images, state)
    assert chunk.shape == (4, cfg.horizon, cfg.action_dim) and torch.isfinite(chunk).all()


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_every_trainable_parameter_receives_gradient(objective):
    cfg = tiny_cfg(objective)
    policy = ChunkPolicy(cfg)
    policy.compute_loss(*batch(cfg))[0].backward()
    missing = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


@pytest.mark.slow
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_overfits_a_single_batch(objective):
    """Two observations, two distinct smooth chunks: sampling must reproduce the right one."""
    torch.manual_seed(0)
    torch.set_num_threads(4)
    cfg = tiny_cfg(objective)
    cfg.kl_weight = 1.0
    policy = ChunkPolicy(cfg)
    images, state, _ = batch(cfg, b=2)
    ramp = torch.linspace(0, 1, cfg.horizon)[None, :, None].expand(2, -1, cfg.action_dim)
    actions = torch.stack([0.2 + 0.3 * ramp[0], 0.9 - 0.5 * ramp[1]])
    opt = torch.optim.Adam(policy.parameters(), 1e-3)
    for _ in range(3000 if objective == "diffusion" else 1000):  # epsilon-prediction fits slowest
        loss, _ = policy.compute_loss(images, state, actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
    policy.eval()
    error = (policy.sample(images, state, steps=20) - actions).abs().mean()
    assert error < 0.05


@pytest.mark.parametrize("objective", ["diffusion", "flow"])
def test_sampling_is_deterministic_given_noise(objective):
    cfg = tiny_cfg(objective)
    policy = ChunkPolicy(cfg).eval()
    images, state, _ = batch(cfg)
    noise = torch.randn(4, cfg.horizon, cfg.action_dim)
    a, b = policy.sample(images, state, noise=noise), policy.sample(images, state, noise=noise)
    assert torch.equal(a, b)
    assert not torch.equal(a, policy.sample(images, state, noise=torch.randn_like(noise)))


def test_normalisation_round_trip():
    policy = ChunkPolicy(tiny_cfg("flow"))
    lo, hi = torch.tensor([-1.0, 0.0, 2.0, 0.0]), torch.tensor([1.0, 0.5, 4.0, 1.0])
    policy.set_stats({"state_min": lo, "state_max": hi, "action_min": lo, "action_max": hi})
    x = lo + torch.rand(8, 4) * (hi - lo)
    normed = policy.normalize(x, "action")
    assert normed.min() >= -1 and normed.max() <= 1
    assert torch.allclose(policy.unnormalize(normed, "action"), x, atol=1e-6)


def test_checkpoint_round_trip(tmp_path):
    cfg = tiny_cfg("flow")
    policy = ChunkPolicy(cfg).eval()
    save_policy(policy, tmp_path / "p.pt", {"task": "pick_place", "seed": 0})
    loaded = load_policy(tmp_path / "p.pt")
    images, state, _ = batch(cfg)
    noise = torch.randn(4, cfg.horizon, cfg.action_dim)
    assert torch.allclose(
        policy.sample(images, state, noise=noise), loaded.sample(images, state, noise=noise)
    )


def test_param_groups_cover_all_parameters_once():
    policy = ChunkPolicy(tiny_cfg("act"))
    groups = policy.param_groups(1e-4, 1e-5, 0.0)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(p.requires_grad for p in policy.parameters())


@pytest.fixture
def demo_file(tmp_path):
    rng = np.random.default_rng(0)
    n, ends = 30, np.array([10, 30])
    np.savez(
        tmp_path / "demo.npz",
        front=rng.integers(0, 255, (n, 16, 16, 3), dtype=np.uint8),
        wrist=rng.integers(0, 255, (n, 16, 16, 3), dtype=np.uint8),
        state=rng.random((n, 4), dtype=np.float32),
        action=np.arange(n, dtype=np.float32)[:, None].repeat(4, 1),
        episode_ends=ends,
    )
    return tmp_path / "demo.npz"


def test_chunks_never_cross_episode_boundaries(demo_file):
    data = ChunkDataset(demo_file, ("front", "wrist"), horizon=8, device="cpu")
    gen = torch.Generator().manual_seed(0)
    images, _, actions = data.sample(256, gen)
    assert images.shape == (256, 2, 3, 16, 16) and images.dtype == torch.uint8
    first, last = actions[:, 0, 0], actions[:, -1, 0]
    in_first_episode = first < 10
    assert (last[in_first_episode] <= 9).all()
    assert (last[~in_first_episode] <= 29).all()
    assert (actions[:, 1:, 0] >= actions[:, :-1, 0]).all()


def test_episode_subset(demo_file):
    data = ChunkDataset(demo_file, ("front",), horizon=4, device="cpu", episodes=1)
    assert len(data) == 10 and data.n_episodes == 1


def test_random_crop_matches_source_pixels():
    gen = torch.Generator().manual_seed(0)
    images = torch.arange(2 * 1 * 1 * 6 * 6).view(2, 1, 1, 6, 6)
    out = random_crop(images, 4, gen)
    assert out.shape == (2, 1, 1, 4, 4)
    for b in range(2):
        y0, x0 = divmod(int(out[b, 0, 0, 0, 0] - images[b, 0, 0, 0, 0]), 6)
        assert torch.equal(out[b, 0, 0], images[b, 0, 0, y0 : y0 + 4, x0 : x0 + 4])


def test_photometric_augment_stays_in_range():
    gen = torch.Generator().manual_seed(0)
    images = torch.rand(4, 2, 3, 8, 8)
    out = photometric_augment(images, gen)
    assert out.shape == images.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out, images)


def test_lr_schedule():
    assert lr_scale(0, 100, 1000) == pytest.approx(0.01)
    assert lr_scale(100, 100, 1000) == pytest.approx(1.0)
    assert lr_scale(1000, 100, 1000) == pytest.approx(0.0, abs=1e-9)
