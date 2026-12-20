"""Tabletop manipulation environment: Franka Panda, top-down grasps, absolute end-effector actions.

Observation: two RGB cameras (`front`, `wrist`) and a 4-D state (TCP position, finger opening).
Action: 4-D absolute TCP target position in metres plus a gripper command (>0.5 closes).
The policy runs at 10 Hz; an inner differential-IK loop tracks the target at 100 Hz.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from shiftbench.envs.scene import CUBE_HALF, N_DISTRACTORS, PARKED, build_model
from shiftbench.envs.shifts import NOMINAL, Shift
from shiftbench.envs.tasks import TASKS, Task

HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
WORKSPACE_LOW = np.array([0.25, -0.40, 0.012])
WORKSPACE_HIGH = np.array([0.75, 0.40, 0.45])
CONTROL_DT = 0.1
IK_EVERY = 5
CAMERAS = ("front", "wrist")
STATE_DIM = 4
ACTION_DIM = 4
_SHIFTABLE = (
    "light_diffuse",
    "light_dir",
    "cam_pos",
    "geom_rgba",
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "geom_friction",
    "body_mass",
    "body_inertia",
)


class TabletopEnv:
    def __init__(self, task: str, image_size: int = 96, max_steps: int = 150, render: bool = True):
        self.task: Task = TASKS[task]()
        self.image_size = image_size
        self.max_steps = max_steps
        self.model = build_model(image_size)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, image_size, image_size) if render else None
        self._big: mujoco.Renderer | None = None
        self.n_substeps = round(CONTROL_DT / self.model.opt.timestep)
        m = self.model
        self._tcp = m.site("tcp").id
        self._kp = m.actuator_gainprm[:7, 0].copy()
        self._nominal = {key: getattr(m, key).copy() for key in _SHIFTABLE}
        self._nominal["head_ambient"] = m.vis.headlight.ambient.copy()
        self._nominal["head_diffuse"] = m.vis.headlight.diffuse.copy()
        self._jac_p = np.zeros((3, m.nv))
        self._jac_r = np.zeros((3, m.nv))
        self.shift = NOMINAL
        self.rng = np.random.default_rng(0)
        self.cube_half = CUBE_HALF

    # ---- scene helpers used by tasks -------------------------------------------------------
    def set_body_pose(self, name: str, pos, yaw: float = 0.0) -> None:
        adr = self.model.joint(f"{name}_joint").qposadr[0]
        self.data.qpos[adr : adr + 3] = pos
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def body_speed(self, name: str) -> float:
        adr = self.model.joint(f"{name}_joint").dofadr[0]
        return float(np.linalg.norm(self.data.qvel[adr : adr + 3]))

    def set_pad(self, i: int, xy) -> None:
        self.data.mocap_pos[i] = [xy[0], xy[1], 0.001]

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp].copy()

    @property
    def finger_opening(self) -> float:
        return float(self.data.qpos[7] + self.data.qpos[8])

    # ---- shifts ----------------------------------------------------------------------------
    def _apply_shift(self, shift: Shift) -> None:
        m, nom = self.model, self._nominal
        for key in _SHIFTABLE:
            getattr(m, key)[:] = nom[key]
        # training-time nuisance variation: +-10% light so policies never see one exact exposure
        scale = shift.light_scale * self.rng.uniform(0.9, 1.1)
        # separate stream: randomness consumed by a shift never alters the sampled scene
        self.shift_rng = np.random.default_rng([self.seed, 1])
        m.light_diffuse[:] = nom["light_diffuse"] * scale
        m.vis.headlight.ambient[:] = nom["head_ambient"] * scale
        m.vis.headlight.diffuse[:] = nom["head_diffuse"] * scale
        if shift.light_yaw_deg:
            a = np.deg2rad(shift.light_yaw_deg)
            rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            m.light_dir[:] = nom["light_dir"] @ rot.T
        if shift.camera_jitter:
            v = self.shift_rng.normal(size=3)
            m.cam_pos[m.camera("front").id] += shift.camera_jitter * v / np.linalg.norm(v)
        if shift.floor_rgba is not None:
            m.geom_rgba[m.geom("floor").id] = shift.floor_rgba
        cube = m.geom("cube_geom").id
        if shift.cube_rgba is not None:
            m.geom_rgba[cube] = shift.cube_rgba
        if shift.cube_scale != 1.0:
            m.geom_size[cube] *= shift.cube_scale
            m.geom_rbound[cube] *= shift.cube_scale
            m.geom_aabb[cube, 3:] *= shift.cube_scale
        self.cube_half = CUBE_HALF * shift.cube_scale
        body = m.body("cube").id
        m.body_mass[body] *= shift.cube_mass_scale
        m.body_inertia[body] *= shift.cube_mass_scale
        m.geom_friction[cube, 0] *= shift.friction_scale
        # derived constants (inverse weights) depend on mass and size; stale values destabilise contacts
        mujoco.mj_setConst(m, self.data)

    def _place_distractors(self, n: int) -> None:
        occupied = [self.body_pos(b)[:2] for b in ("cube", "base_cube")]
        occupied += [self.data.mocap_pos[i][:2].copy() for i in range(2)]
        for i in range(N_DISTRACTORS):
            if i >= n:
                self.set_body_pose(f"distractor{i}", PARKED + [0.3 * (i + 2), 0, 0])
                continue
            for _ in range(200):
                xy = self.shift_rng.uniform([0.36, -0.28], [0.66, 0.28])
                if all(np.linalg.norm(xy - o) > 0.09 for o in occupied):
                    break
            occupied.append(xy)
            half = self.model.geom(f"distractor{i}_geom").size[0]
            self.set_body_pose(f"distractor{i}", [*xy, half], self.shift_rng.uniform(0, np.pi))

    # ---- core API --------------------------------------------------------------------------
    def reset(self, seed: int, shift: Shift = NOMINAL) -> dict:
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.shift = shift
        m, d = self.model, self.data
        self._apply_shift(shift)
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = HOME_Q
        d.qpos[7:9] = 0.04
        d.ctrl[:7] = HOME_Q
        d.ctrl[7] = 255
        self.set_body_pose("cube", PARKED)
        self.set_body_pose("base_cube", PARKED + [0.3, 0, 0])
        d.mocap_pos[:] = PARKED
        mujoco.mj_forward(m, d)
        self._rot_des = d.site_xmat[self._tcp].reshape(3, 3).copy()
        self.task.reset(self, self.rng, shift.position_ood)
        mujoco.mj_forward(m, d)
        self._place_distractors(shift.n_distractors)
        self._q_cmd = HOME_Q.copy()
        start = np.append(self.tcp_pos + self.rng.uniform(-0.03, 0.03, size=3), 0.0)
        self._delay = deque([start] * shift.action_delay)
        for _ in range(5):
            self._execute(start)
        self.t = 0
        self._success_streak = 0
        return self.observe()

    def _ik_step(self, target: np.ndarray) -> None:
        m, d = self.model, self.data
        mujoco.mj_jacSite(m, d, self._jac_p, self._jac_r, self._tcp)
        jac = np.vstack([self._jac_p[:, :7], self._jac_r[:, :7]])
        err_p = target - d.site_xpos[self._tcp]
        norm = np.linalg.norm(err_p)
        if norm > 0.02:
            err_p *= 0.02 / norm
        rot = d.site_xmat[self._tcp].reshape(3, 3)
        err_r = 0.5 * sum(np.cross(rot[:, i], self._rot_des[:, i]) for i in range(3))
        err = np.concatenate([err_p, err_r])
        jjt = jac @ jac.T + 1e-4 * np.eye(6)
        dq = jac.T @ np.linalg.solve(jjt, err)
        null = np.eye(7) - jac.T @ np.linalg.solve(jjt, jac)
        dq += null @ (0.05 * (HOME_Q - d.qpos[:7]))
        self._q_cmd = np.clip(d.qpos[:7] + dq, m.jnt_range[:7, 0] + 0.01, m.jnt_range[:7, 1] - 0.01)

    def _execute(self, action: np.ndarray) -> None:
        target = np.clip(action[:3], WORKSPACE_LOW, WORKSPACE_HIGH)
        self.data.ctrl[7] = 0 if action[3] > 0.5 else 255
        for i in range(self.n_substeps):
            if i % IK_EVERY == 0:
                self._ik_step(target)
                # gravity feed-forward: without it the position servos sag by several mm
                self.data.ctrl[:7] = self._q_cmd + self.data.qfrc_bias[:7] / self._kp
            mujoco.mj_step(self.model, self.data)

    def step(self, action: np.ndarray) -> tuple[dict, bool, bool]:
        """Returns (observation, success, done)."""
        action = np.asarray(action, dtype=np.float64)
        if self.shift.action_delay:
            self._delay.append(action)
            action = self._delay.popleft()
        self._execute(action)
        self.t += 1
        self._success_streak = self._success_streak + 1 if self.task.success(self) else 0
        success = self._success_streak >= 5
        return self.observe(), success, success or self.t >= self.max_steps

    def state(self) -> np.ndarray:
        return np.append(self.tcp_pos, self.finger_opening).astype(np.float32)

    def render(self, camera: str, size: int | None = None) -> np.ndarray:
        renderer = self.renderer
        if size is not None and size != self.image_size:
            if self._big is None or self._big.height != size:
                self._big = mujoco.Renderer(self.model, size, size)
            renderer = self._big
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def observe(self) -> dict:
        obs = {"state": self.state()}
        if self.shift.state_noise:
            obs["state"][:3] += self.shift_rng.normal(0, self.shift.state_noise, 3).astype(
                np.float32
            )
        if self.renderer is not None:
            for cam in CAMERAS:
                img = self.render(cam)
                if self.shift.image_noise:
                    noisy = img + self.shift_rng.normal(0, self.shift.image_noise, img.shape)
                    img = np.clip(noisy, 0, 255).astype(np.uint8)
                obs[cam] = img
        return obs

    def close(self) -> None:
        for r in (self.renderer, self._big):
            if r is not None:
                r.close()
