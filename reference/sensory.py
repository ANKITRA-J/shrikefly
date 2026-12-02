"""Deterministic integer sensory drivers shared across compiler, reference, and firmware."""

from __future__ import annotations

import math
from dataclasses import dataclass

from reference.fixed_point import round_away_div

SENSORY_CONFIG_VERSION = 1

INPUT_TONIC = 0
INPUT_LANDMARK = 1
INPUT_ANGULAR_VEL = 2
INPUT_LOOMING = 3
INPUT_GOAL = 4
VALID_INPUT_KINDS = {
    INPUT_TONIC,
    INPUT_LANDMARK,
    INPUT_ANGULAR_VEL,
    INPUT_LOOMING,
    INPUT_GOAL,
}

# Documented sensory flags
FLAG_NONE = 0x00
FLAG_VEL_POSITIVE_CW = 0x01
FLAG_VEL_NEGATIVE_CCW = 0x02
FLAG_ANGULAR_WIDE = 0x04
VALID_FLAGS_MASK = FLAG_VEL_POSITIVE_CW | FLAG_VEL_NEGATIVE_CCW | FLAG_ANGULAR_WIDE

ABSENT_ANGLE_CDEG = -32768
VEL_FULL_SCALE_CDEG_S = 36000  # 360 deg/s maps to +-4096 driver units

# 91-entry integer cosine LUT for 0..90 degrees scaled to Q12 (4096 = 1.0)
COS_Q12_LUT: tuple[int, ...] = tuple(
    int(math.floor(4096.0 * math.cos(math.radians(deg)) + 0.5)) for deg in range(91)
)


@dataclass(frozen=True)
class SensoryEntry:
    input_kind: int
    flags: int
    preferred_angle_cdeg: int
    gain: int
    bias: int


@dataclass(frozen=True)
class SensoryInput:
    landmark_cdeg: int = ABSENT_ANGLE_CDEG
    angular_vel_cdeg_s: int = 0
    loom_u16: int = 0
    goal_cdeg: int = ABSENT_ANGLE_CDEG


def wrap_angle_cdeg(angle_cdeg: int) -> int:
    """Wrap angle in centidegrees to [-18000, 17999]."""
    return ((int(angle_cdeg) + 18000) % 36000) - 18000


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to [-180.0, 180.0)."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def angular_driver_q12(target_cdeg: int, preferred_cdeg: int, wide: bool = False) -> int:
    """Deterministic integer cosine tuning in [0, 4096] matching C++ LUT."""
    if target_cdeg == ABSENT_ANGLE_CDEG:
        return 0
    diff = wrap_angle_cdeg(target_cdeg - preferred_cdeg)
    abs_d = abs(diff)
    if wide:
        # Cosine lobe across [-90 deg, +90 deg]
        if abs_d >= 9000:
            return 0
        deg_idx = round_away_div(abs_d, 100)
    else:
        # Sharper lobe across [-45 deg, +45 deg]
        if abs_d >= 4500:
            return 0
        deg_idx = round_away_div(abs_d, 50)
    deg_idx = max(0, min(90, deg_idx))
    return COS_Q12_LUT[deg_idx]


def compute_driver(entry: SensoryEntry, state: SensoryInput) -> int:
    """Compute bounded fixed-point driver in [-4096, 4096] or [0, 4096]."""
    if entry.flags & ~VALID_FLAGS_MASK:
        raise ValueError(f"Undocumented sensory flags: 0x{entry.flags:02x}")

    kind = entry.input_kind
    if kind == INPUT_TONIC:
        return 0
    if kind == INPUT_LANDMARK:
        return angular_driver_q12(
            state.landmark_cdeg,
            entry.preferred_angle_cdeg,
            wide=bool(entry.flags & FLAG_ANGULAR_WIDE),
        )
    if kind == INPUT_ANGULAR_VEL:
        scaled = round_away_div(int(state.angular_vel_cdeg_s) * 4096, VEL_FULL_SCALE_CDEG_S)
        scaled = max(-4096, min(4096, scaled))
        if (entry.flags & FLAG_VEL_POSITIVE_CW) and (entry.flags & FLAG_VEL_NEGATIVE_CCW):
            raise ValueError("Cannot set both CW and CCW rectification flags")
        if entry.flags & FLAG_VEL_POSITIVE_CW:
            return max(0, scaled)
        if entry.flags & FLAG_VEL_NEGATIVE_CCW:
            return max(0, -scaled)
        return scaled
    if kind == INPUT_LOOMING:
        loom = max(0, min(65535, int(state.loom_u16)))
        return round_away_div(loom * 4096, 65535)
    if kind == INPUT_GOAL:
        return angular_driver_q12(
            state.goal_cdeg,
            entry.preferred_angle_cdeg,
            wide=bool(entry.flags & FLAG_ANGULAR_WIDE),
        )
    raise ValueError(f"Unsupported sensory input_kind={kind}")


def compute_i_ext(entry: SensoryEntry, state: SensoryInput) -> int:
    """Spec 13.1 external current: I_ext = bias + round_away(gain * driver / 4096)."""
    driver = compute_driver(entry, state)
    return int(entry.bias) + round_away_div(int(entry.gain) * int(driver), 4096)


def compute_looming_intensity(
    radius: float,
    distance: float,
    prev_theta_rad: float | None,
    dt_s: float,
) -> tuple[int, float]:
    """Compute monotone angular-expansion looming intensity in [0, 65535].

    Approaching objects expand rapidly (positive dtheta/dt * size gating),
    whereas static or receding objects produce near-zero expansion drive.
    """
    if radius <= 0.0:
        return 0, 0.0
    d = max(float(distance), 0.05)
    theta = 2.0 * math.atan2(float(radius), d)
    if prev_theta_rad is None or dt_s <= 0.0:
        return 0, theta
    dtheta_dt = max(0.0, (theta - prev_theta_rad) / dt_s)
    # Combine expansion rate (rad/s) with current angular subtense (rad)
    # Typical looming expansion hits 2..12 rad/s during rapid approach.
    score = (dtheta_dt * 0.16) * (0.4 + 1.2 * min(theta, 1.5))
    u16 = int(round(max(0.0, min(1.0, score)) * 65535.0))
    return u16, theta
