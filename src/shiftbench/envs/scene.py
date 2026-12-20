"""Builds the tabletop MuJoCo scene around the MuJoCo Menagerie Franka Panda."""

from __future__ import annotations

import mujoco
import numpy as np

CUBE_HALF = 0.02
PAD_RADIUS = 0.045
N_DISTRACTORS = 3
PARKED = np.array([0.0, -3.0, 0.05])
TCP_OFFSET = (0.0, 0.0, 0.1034)

DISTRACTOR_RGBA = [(0.95, 0.8, 0.1, 1), (0.1, 0.75, 0.8, 1), (0.6, 0.2, 0.75, 1)]


def panda_xml_path() -> str:
    from robot_descriptions import panda_mj_description

    return panda_mj_description.MJCF_PATH


def _free_box(spec: mujoco.MjSpec, name: str, half: float, rgba, mass: float = 0.05):
    body = spec.worldbody.add_body(name=name, pos=PARKED)
    body.add_freejoint(name=f"{name}_joint")
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        rgba=rgba,
        mass=mass,
        friction=[1.0, 0.01, 0.001],
        condim=4,
        solref=[0.005, 1.0],
    )
    return body


def build_model(image_size: int = 96) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(panda_xml_path())
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = max(image_size, 640)
    spec.visual.global_.offheight = max(image_size, 480)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0, 0, 0]

    world = spec.worldbody
    world.add_light(
        name="key", pos=[0.4, -0.4, 1.6], dir=[0.1, 0.3, -1], diffuse=[0.55, 0.55, 0.55]
    )
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.78, 0.72, 0.62, 1],
        friction=[1.0, 0.01, 0.001],
    )

    _free_box(spec, "cube", CUBE_HALF, (0.85, 0.12, 0.1, 1))
    _free_box(spec, "base_cube", CUBE_HALF * 1.25, (0.1, 0.25, 0.85, 1), mass=0.2)
    for i in range(N_DISTRACTORS):
        _free_box(spec, f"distractor{i}", 0.018 + 0.004 * i, DISTRACTOR_RGBA[i])

    for i in range(2):
        pad = world.add_body(name=f"pad{i}", pos=PARKED, mocap=True)
        pad.add_geom(
            name=f"pad{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[PAD_RADIUS, 0.001, 0],
            rgba=[0.1, 0.7, 0.25, 1],
            contype=0,
            conaffinity=0,
        )

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=TCP_OFFSET, size=[0.005, 0.005, 0.005], rgba=[0, 0, 0, 0])
    wrist = hand.add_camera(name="wrist", pos=[0.075, 0, 0.0], fovy=70)
    wrist.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    wrist.alt.xyaxes = [0, 1, 0, 0.97, 0, 0.25]
    world.add_camera(
        name="front",
        pos=[1.25, 0.0, 0.62],
        fovy=42,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="front_target",
    )
    world.add_body(name="front_target", pos=[0.45, 0, 0.1])
    world.add_camera(
        name="overview",
        pos=[1.3, -0.75, 0.9],
        fovy=42,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="front_target",
    )
    return spec.compile()
