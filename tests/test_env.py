import numpy as np
import pytest

from shiftbench.envs.env import ACTION_DIM, CAMERAS, STATE_DIM, TabletopEnv
from shiftbench.envs.shifts import SHIFTS, get_shift
from shiftbench.envs.tasks import OOD_BOX, TASKS, TRAIN_BOX, sample_xy


@pytest.fixture(scope="module")
def env():
    env = TabletopEnv("pick_place", image_size=64)
    yield env
    env.close()


def run_expert(env, seed, shift="nominal"):
    env.reset(seed, get_shift(shift))
    expert = env.task.expert(env, env.rng)
    done = success = False
    while not done:
        _, success, done = env.step(expert.act())
    return success


def test_observation_shapes(env):
    obs = env.reset(0)
    assert obs["state"].shape == (STATE_DIM,) and obs["state"].dtype == np.float32
    for cam in CAMERAS:
        assert obs[cam].shape == (64, 64, 3) and obs[cam].dtype == np.uint8
    assert env.task.expert(env, env.rng).act().shape == (ACTION_DIM,)


def test_reset_is_deterministic(env):
    a = env.reset(7)
    cube_a = env.body_pos("cube")
    env.step(np.array([0.5, 0.0, 0.2, 0.0]))
    b = env.reset(7)
    assert np.allclose(cube_a, env.body_pos("cube"))
    assert np.allclose(a["state"], b["state"], atol=1e-6)
    shifted = env.reset(7, get_shift("distractors"))
    assert np.allclose(a["state"], shifted["state"], atol=1e-6)
    assert np.array_equal(a["front"], b["front"])


def test_shift_does_not_leak_into_next_episode(env):
    nominal = env.reset(3)
    env.reset(3, get_shift("table_dark"))
    env.reset(3, get_shift("cube_large"))
    again = env.reset(3)
    assert np.array_equal(nominal["front"], again["front"])
    assert env.cube_half == pytest.approx(0.02)


@pytest.mark.parametrize(
    "shift", ["light_dim", "table_dark", "cube_orange", "distractors", "camera_8cm"]
)
def test_visual_shifts_change_the_image_not_the_scene(env, shift):
    nominal = env.reset(5)
    cube = env.body_pos("cube")
    shifted = env.reset(5, get_shift(shift))
    assert np.allclose(cube, env.body_pos("cube"), atol=1e-4)
    assert np.abs(nominal["front"].astype(int) - shifted["front"].astype(int)).max() > 30


def test_position_ood_samples_outside_training_box():
    rng = np.random.default_rng(0)
    for _ in range(200):
        xy = sample_xy(rng, ood=True)
        assert np.any(xy < TRAIN_BOX[0]) or np.any(xy > TRAIN_BOX[1])
        assert np.all(xy >= OOD_BOX[0]) and np.all(xy <= OOD_BOX[1])
        inside = sample_xy(rng, ood=False)
        assert np.all(inside >= TRAIN_BOX[0]) and np.all(inside <= TRAIN_BOX[1])


def test_idle_policy_fails(env):
    env.reset(0)
    hold = np.append(env.tcp_pos, 0.0)
    done = success = False
    while not done:
        _, success, done = env.step(hold)
    assert not success and env.t == env.max_steps


@pytest.mark.slow
@pytest.mark.parametrize("task", list(TASKS))
def test_expert_solves_task(task):
    env = TabletopEnv(task, render=False)
    assert all(run_expert(env, seed) for seed in range(5))
    env.close()


@pytest.mark.slow
@pytest.mark.parametrize("shift", ["cube_large", "cube_heavy", "slippery", "action_delay_2"])
def test_shifted_scenes_remain_solvable(shift):
    """A shift is only a fair test if the task is still physically achievable under it."""
    env = TabletopEnv("pick_place", render=False)
    assert sum(run_expert(env, 500 + seed, shift) for seed in range(5)) >= 4
    env.close()


def test_two_bin_expert_is_bimodal():
    env = TabletopEnv("two_bin", render=False)
    sides = set()
    for seed in range(12):
        env.reset(seed)
        expert = env.task.expert(env, env.rng)
        sides.add(float(np.sign(expert.waypoints[-1][0][1])))
    env.close()
    assert sides == {-1.0, 1.0}


def test_all_shifts_are_registered_with_a_family():
    assert "nominal" in SHIFTS
    assert {family for family, _ in SHIFTS.values()} == {
        "nominal",
        "visual",
        "physical",
        "spatial",
        "control",
    }
