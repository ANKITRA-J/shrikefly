"""Deterministic integer heading, motor, and escape decoders matching C++ firmware."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from reference.fixed_point import round_away_div
from reference.model_format import ClusterMeta
from reference.sensory import ABSENT_ANGLE_CDEG, COS_Q12_LUT, wrap_angle_cdeg

ROLE_OTHER = 0
ROLE_EPG = 1
ROLE_PEN = 2
ROLE_DELTA7 = 3
ROLE_PFL_L = 4
ROLE_PFL_R = 5
ROLE_LPLC2 = 6
ROLE_GF = 7

# 101-entry atan(k/100) table in centidegrees [0..4500] for bit-exact integer atan2
ATAN_Q100_CDEG_LUT: tuple[int, ...] = tuple(
    int(math.floor(math.degrees(math.atan(k / 100.0)) * 100.0 + 0.5)) for k in range(101)
)


def cos_q12_cdeg(angle_cdeg: int) -> int:
    """Exact integer cosine in [-4096, 4096] for angle in centidegrees."""
    a = abs(wrap_angle_cdeg(angle_cdeg))
    deg = round_away_div(a, 100)
    if deg <= 90:
        return COS_Q12_LUT[deg]
    return -COS_Q12_LUT[180 - deg]


def sin_q12_cdeg(angle_cdeg: int) -> int:
    """Exact integer sine in [-4096, 4096] for angle in centidegrees."""
    return cos_q12_cdeg(wrap_angle_cdeg(angle_cdeg - 9000))


def atan2_cdeg(y: int, x: int) -> int:
    """Deterministic integer atan2 returning centidegrees in [-18000, 17999]."""
    if x == 0 and y == 0:
        return 0
    ax = abs(x)
    ay = abs(y)
    if ax >= ay:
        idx = round_away_div(ay * 100, ax)
        base = ATAN_Q100_CDEG_LUT[max(0, min(100, idx))]
    else:
        idx = round_away_div(ax * 100, ay)
        base = 9000 - ATAN_Q100_CDEG_LUT[max(0, min(100, idx))]

    if x >= 0 and y >= 0:
        ang = base
    elif x < 0 and y >= 0:
        ang = 18000 - base
    elif x < 0 and y < 0:
        ang = -18000 + base
    else:
        ang = -base
    return wrap_angle_cdeg(ang)


def decode_heading_pva(
    cluster_counts: Sequence[int],
    cluster_meta: Sequence[ClusterMeta],
    min_total_spikes: int = 4,
    min_confidence_pct: int = 25,
) -> Tuple[int, float]:
    """Compute circular population vector heading in centidegrees and confidence in [0, 1].

    Uses deterministic integer arithmetic matching the ESP32-S3 firmware.
    Returns (ABSENT_ANGLE_CDEG, 0.0) when activity is too low or ambiguous.
    """
    vx = 0
    vy = 0
    total = 0
    for cnt, meta in zip(cluster_counts, cluster_meta):
        if meta.role != ROLE_EPG or cnt <= 0:
            continue
        vx += int(cnt) * cos_q12_cdeg(meta.preferred_angle_cdeg)
        vy += int(cnt) * sin_q12_cdeg(meta.preferred_angle_cdeg)
        total += int(cnt)

    if total < min_total_spikes:
        return ABSENT_ANGLE_CDEG, 0.0

    mag_sq = vx * vx + vy * vy
    # Scale total by 4096 (Q12) to compare against Q12 vector magnitude
    denom_q12 = total * 4096
    conf = math.sqrt(mag_sq) / float(denom_q12)
    # Integer confidence threshold check: (mag_sq * 10000) >= (min_confidence_pct^2 * denom_q12^2)
    if mag_sq * 10000 < (min_confidence_pct * min_confidence_pct) * (denom_q12 * denom_q12):
        return ABSENT_ANGLE_CDEG, conf

    cdeg = atan2_cdeg(vy, vx)
    return cdeg, conf


def decode_outputs(
    cluster_counts: Sequence[int],
    cluster_meta: Sequence[ClusterMeta],
    window_ticks: int,
) -> Tuple[int, int, int, float]:
    """Decode heading_cdeg, motor_left, motor_right, confidence from cluster counts."""
    heading_cdeg, conf = decode_heading_pva(cluster_counts, cluster_meta)
    pfl_l = 0
    pfl_r = 0
    for cnt, meta in zip(cluster_counts, cluster_meta):
        if meta.role == ROLE_PFL_L:
            pfl_l += int(cnt)
        elif meta.role == ROLE_PFL_R:
            pfl_r += int(cnt)
    scale = max(1, window_ticks)
    motor_l = min(32767, int((pfl_l * 100) // scale))
    motor_r = min(32767, int((pfl_r * 100) // scale))
    return heading_cdeg, motor_l, motor_r, conf
