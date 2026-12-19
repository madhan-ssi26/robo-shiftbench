"""Task definitions: initial-state sampling, success predicates and scripted experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from shiftbench.envs.env import TabletopEnv

TRAIN_BOX = (np.array([0.40, -0.22]), np.array([0.62, 0.22]))
OOD_BOX = (np.array([0.34, -0.30]), np.array([0.68, 0.30]))


def sample_xy(rng: np.random.Generator, ood: bool, box=TRAIN_BOX, outer=OOD_BOX) -> np.ndarray:
    """Uniform in the training box, or (ood) uniform in the ring between it and the outer box."""
    if not ood:
        return rng.uniform(*box)
    while True:
        xy = rng.uniform(*outer)
        if np.any(xy < box[0]) or np.any(xy > box[1]):
            return xy


def sample_apart(rng, ood: bool, n: int, min_dist: float) -> list[np.ndarray]:
    while True:
        pts = [sample_xy(rng, ood) for _ in range(n)]
        if all(np.linalg.norm(a - b) >= min_dist for i, a in enumerate(pts) for b in pts[:i]):
            return pts


class WaypointExpert:
    """Follows (position, gripper, dwell_steps) waypoints with a per-episode speed limit."""

    def __init__(self, env: TabletopEnv, waypoints: list, rng: np.random.Generator):
        self.env = env
        self.waypoints = waypoints
        self.speed = rng.uniform(0.028, 0.04)  # metres per control step
        self.cmd = env.tcp_pos
        self.i = 0
        self.dwell = 0

    def act(self) -> np.ndarray:
        pos, grip, dwell = self.waypoints[min(self.i, len(self.waypoints) - 1)]
        delta = pos - self.cmd
        dist = np.linalg.norm(delta)
        self.cmd = self.cmd + delta * min(1.0, self.speed / max(dist, 1e-9))
        if self.i < len(self.waypoints) and np.linalg.norm(self.env.tcp_pos - pos) < 0.01:
            self.dwell += 1
            if self.dwell > dwell:
                self.i += 1
                self.dwell = 0
        return np.append(self.cmd, grip).astype(np.float32)


def pick_and_place_waypoints(env: TabletopEnv, pick_xy, place_xy, place_z, rng) -> list:
    hover = rng.uniform(0.11, 0.15)
    grasp_z = max(env.cube_half, 0.014) + 0.002
    pick = np.array([*pick_xy, grasp_z])
    place = np.array([*place_xy, place_z + grasp_z + 0.004])
    up = np.array([0, 0, hover])
    return [
        (pick + up, 0.0, 0),
        (pick, 0.0, 1),
        (pick, 1.0, 4),
        (pick + up, 1.0, 0),
        (place + up, 1.0, 0),
        (place, 1.0, 1),
        (place, 0.0, 3),
        (place + up, 0.0, 100),
    ]


class Task:
    name: str

    def reset(self, env: TabletopEnv, rng: np.random.Generator, ood: bool) -> None: ...
    def success(self, env: TabletopEnv) -> bool: ...
    def expert(self, env: TabletopEnv, rng: np.random.Generator) -> WaypointExpert: ...

    @staticmethod
    def released(env: TabletopEnv) -> bool:
        return env.tcp_pos[2] > env.body_pos("cube")[2] + 0.05 and env.body_speed("cube") < 0.02


class PickPlace(Task):
    """Place the red cube on the green pad."""

    name = "pick_place"

    def reset(self, env, rng, ood):
        cube, self.goal = sample_apart(rng, ood, 2, 0.10)
        env.set_body_pose("cube", [*cube, env.cube_half], rng.uniform(0, np.pi / 2))
        env.set_pad(0, self.goal)

    def success(self, env):
        cube = env.body_pos("cube")
        return bool(np.linalg.norm(cube[:2] - self.goal) < 0.03 and self.released(env))

    def expert(self, env, rng):
        cube = env.body_pos("cube")[:2]
        return WaypointExpert(env, pick_and_place_waypoints(env, cube, self.goal, 0.0, rng), rng)


class TwoBin(Task):
    """Place the cube on either of two identical pads. Demonstrations choose a side at random,
    so the action distribution is bimodal given the observation."""

    name = "two_bin"

    def reset(self, env, rng, ood):
        pad_x, cube_x = sample_xy(rng, ood)[0], sample_xy(rng, ood)[0]
        pad_y = 0.27 if ood else 0.21
        self.goals = [np.array([pad_x, -pad_y]), np.array([pad_x, pad_y])]
        cube = [cube_x, rng.uniform(-0.05, 0.05), env.cube_half]
        env.set_body_pose("cube", cube, rng.uniform(0, np.pi / 2))
        for i, g in enumerate(self.goals):
            env.set_pad(i, g)

    def success(self, env):
        cube = env.body_pos("cube")
        on_pad = min(np.linalg.norm(cube[:2] - g) for g in self.goals) < 0.03
        return bool(on_pad and self.released(env))

    def expert(self, env, rng):
        goal = self.goals[rng.integers(2)]
        cube = env.body_pos("cube")[:2]
        return WaypointExpert(env, pick_and_place_waypoints(env, cube, goal, 0.0, rng), rng)


class Stack(Task):
    """Stack the red cube on the blue cube."""

    name = "stack"

    def reset(self, env, rng, ood):
        cube, base = sample_apart(rng, ood, 2, 0.11)
        self.base_half = float(env.model.geom("base_cube_geom").size[0])
        env.set_body_pose("cube", [*cube, env.cube_half], rng.uniform(0, np.pi / 2))
        env.set_body_pose("base_cube", [*base, self.base_half], 0.0)

    def success(self, env):
        cube, base = env.body_pos("cube"), env.body_pos("base_cube")
        aligned = np.linalg.norm(cube[:2] - base[:2]) < 0.02
        on_top = abs(cube[2] - (base[2] + self.base_half + env.cube_half)) < 0.008
        return bool(aligned and on_top and self.released(env))

    def expert(self, env, rng):
        cube, base = env.body_pos("cube")[:2], env.body_pos("base_cube")[:2]
        wps = pick_and_place_waypoints(env, cube, base, 2 * self.base_half, rng)
        return WaypointExpert(env, wps, rng)


TASKS: dict[str, type[Task]] = {t.name: t for t in (PickPlace, TwoBin, Stack)}
