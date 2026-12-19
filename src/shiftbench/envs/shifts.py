"""Distribution shifts applied at evaluation time.

Every shift is a pure description (`Shift`) that the environment applies on reset, so the
same seed gives the same initial scene for every policy and only the named factor changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Shift:
    light_scale: float = 1.0  # multiplies key light and headlight intensity
    light_yaw_deg: float = 0.0  # rotates the key light direction about the vertical axis
    camera_jitter: float = 0.0  # metres; front camera is displaced by a vector of this length
    floor_rgba: tuple[float, float, float, float] | None = None
    cube_rgba: tuple[float, float, float, float] | None = None
    n_distractors: int = 0
    cube_scale: float = 1.0
    cube_mass_scale: float = 1.0
    friction_scale: float = 1.0
    position_ood: bool = False  # sample object positions from the ring outside the training box
    action_delay: int = 0  # control steps of latency between policy output and execution
    image_noise: float = 0.0  # std of additive Gaussian pixel noise, in [0, 255] units
    state_noise: float = 0.0  # std of additive Gaussian noise on proprioception, metres



NOMINAL = Shift()

# name -> (family, shift). Families group conditions in the report.
SHIFTS: dict[str, tuple[str, Shift]] = {
    "nominal": ("nominal", NOMINAL),
    "light_dim": ("visual", replace(NOMINAL, light_scale=0.45)),
    "light_bright": ("visual", replace(NOMINAL, light_scale=1.6)),
    "light_direction": ("visual", replace(NOMINAL, light_yaw_deg=120.0)),
    "camera_3cm": ("visual", replace(NOMINAL, camera_jitter=0.03)),
    "camera_8cm": ("visual", replace(NOMINAL, camera_jitter=0.08)),
    "table_dark": ("visual", replace(NOMINAL, floor_rgba=(0.25, 0.27, 0.32, 1.0))),
    "cube_orange": ("visual", replace(NOMINAL, cube_rgba=(0.95, 0.55, 0.1, 1.0))),
    "distractors": ("visual", replace(NOMINAL, n_distractors=3)),
    "image_noise": ("visual", replace(NOMINAL, image_noise=12.0)),
    "cube_small": ("physical", replace(NOMINAL, cube_scale=0.75)),
    "cube_large": ("physical", replace(NOMINAL, cube_scale=1.25)),
    "cube_heavy": ("physical", replace(NOMINAL, cube_mass_scale=2.0)),
    "slippery": ("physical", replace(NOMINAL, friction_scale=0.3)),
    "position_ood": ("spatial", replace(NOMINAL, position_ood=True)),
    "action_delay_2": ("control", replace(NOMINAL, action_delay=2)),
    "state_noise": ("control", replace(NOMINAL, state_noise=0.01)),
}


def get_shift(name: str) -> Shift:
    return SHIFTS[name][1]


def family_of(name: str) -> str:
    return SHIFTS[name][0]
