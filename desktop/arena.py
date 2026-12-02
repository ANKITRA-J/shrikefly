"""
desktop/arena.py
================
3D virtual fruit fly behavioral arena (Ursina):
  - Polar compass floor disc with radial angle ticks (N/E/S/W & 45 deg spokes)
  - Visual landmark sun orb + floor directional cue ray (hidden cleanly in darkness)
  - Approaching looming predator orb + ripple ring along fly heading
  - Articulated Drosophila figure with oval translucent wings, striped abdomen, jointed legs,
    floor drop-shadow, SNN-driven PFL free-walking & steering, and GF escape jump
  - SNN-decoded EPG heading pointer tracking the fly across the arena
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from panda3d.core import TransparencyAttrib
from ursina import Entity, Mesh, Vec3, color

from reference.sensory import ABSENT_ANGLE_CDEG, compute_looming_intensity


def _circle_line_mesh(radius: float, segments: int = 64, thickness: float = 2.0) -> Mesh:
    verts = [
        (radius * math.sin(2.0 * math.pi * i / segments), 0.0, radius * math.cos(2.0 * math.pi * i / segments))
        for i in range(segments + 1)
    ]
    return Mesh(vertices=verts, mode="line", thickness=thickness)


class FlyArena3D(Entity):
    """Left-stage virtual arena centered nicely inside left viewport half."""

    ARENA_RADIUS = 2.05

    def __init__(self, origin: Vec3 = Vec3(-3.7, 0.25, 0.0)):
        super().__init__(position=origin)

        # Polar arena disc and crisp wireframe rings
        self.floor = Entity(
            parent=self,
            model="circle",
            rotation_x=90,
            scale=self.ARENA_RADIUS * 2.0,
            color=color.rgb(20, 28, 44),
            position=(0, -0.55, 0),
        )
        self.outer_ring = Entity(
            parent=self,
            model=_circle_line_mesh(self.ARENA_RADIUS * 1.01, segments=72, thickness=2.0),
            color=color.rgb(80, 150, 225),
            position=(0, -0.54, 0),
        )
        self.inner_ring = Entity(
            parent=self,
            model=_circle_line_mesh(self.ARENA_RADIUS * 0.56, segments=64, thickness=1.5),
            color=color.rgb(45, 72, 108),
            position=(0, -0.538, 0),
        )

        # 8 compass spokes for immediate spatial bearing calibration
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            tick_len = 0.28 if (deg % 90 == 0) else 0.16
            mid = self.ARENA_RADIUS - tick_len * 0.5 - 0.04
            c = color.rgb(125, 195, 255) if deg == 0 else color.rgb(55, 80, 115)
            Entity(
                parent=self,
                model="cube",
                scale=(0.028 if deg % 90 == 0 else 0.018, 0.01, tick_len),
                position=(mid * math.sin(r), -0.535, mid * math.cos(r)),
                rotation_y=deg,
                color=c,
            )

        # Soft ground shadow tracking fly (x, z) and height
        self.shadow = Entity(
            parent=self,
            model="circle",
            rotation_x=90,
            scale=0.58,
            position=(0, -0.532, 0),
            color=color.rgba(4, 8, 14, 150),
        )
        self.shadow.setTransparency(TransparencyAttrib.MAlpha)

        # Articulated Drosophila melanogaster rig
        self.fly_root = Entity(parent=self, position=(0, -0.25, 0))
        self.thorax = Entity(
            parent=self.fly_root,
            model="sphere",
            scale=(0.28, 0.23, 0.38),
            position=(0, 0.02, 0.04),
            color=color.rgb(198, 140, 76),
        )
        # Tapered striped abdomen
        self.abdomen = Entity(
            parent=self.fly_root,
            model="sphere",
            scale=(0.30, 0.24, 0.50),
            position=(0, -0.02, -0.34),
            color=color.rgb(168, 114, 56),
        )
        for z_off, sx, sy in ((-0.26, 0.29, 0.23), (-0.36, 0.27, 0.21), (-0.46, 0.22, 0.18), (-0.54, 0.16, 0.14)):
            Entity(
                parent=self.fly_root,
                model="sphere",
                scale=(sx, sy, 0.075),
                position=(0, -0.01, z_off),
                color=color.rgb(48, 30, 18),
            )

        # Sculpted head, ruby compound eyes & antennae
        self.head = Entity(
            parent=self.fly_root,
            model="sphere",
            scale=(0.24, 0.22, 0.20),
            position=(0, 0.05, 0.27),
            color=color.rgb(174, 120, 68),
        )
        self._wings: List[Tuple[Entity, int]] = []
        self._legs: List[Tuple[Entity, int, float]] = []
        for side in (-1, 1):
            Entity(
                parent=self.head,
                model="sphere",
                scale=(0.48, 0.56, 0.52),
                position=(side * 0.44, 0.06, 0.12),
                color=color.rgb(225, 42, 42),
            )
            Entity(
                parent=self.head,
                model="cube",
                scale=(0.05, 0.05, 0.26),
                position=(side * 0.18, 0.16, 0.46),
                rotation=(-24, side * 18, 0),
                color=color.rgb(65, 42, 26),
            )
            # Rounded translucent oval teardrop wings
            wing = Entity(
                parent=self.fly_root,
                model="circle",
                rotation=(82, side * -22, side * 10),
                scale=(0.24, 0.56, 1.0),
                position=(side * 0.18, 0.16, -0.22),
                color=color.rgba(215, 240, 255, 115),
                double_sided=True,
            )
            wing.setTransparency(TransparencyAttrib.MAlpha)
            self._wings.append((wing, side))

            # Three pairs of jointed legs (alternating tripod phase)
            for idx_leg, (lz, yaw_deg) in enumerate(((0.12, 34), (-0.04, 0), (-0.20, -34))):
                phase = 0.0 if ((idx_leg + (0 if side < 0 else 1)) % 2 == 0) else math.pi
                hip = Entity(parent=self.fly_root, position=(side * 0.13, -0.07, lz))
                Entity(
                    parent=hip,
                    model="cube",
                    scale=(0.026, 0.16, 0.026),
                    position=(side * 0.07, -0.07, 0.0),
                    rotation=(0, side * yaw_deg, side * -48),
                    color=color.rgb(75, 48, 28),
                )
                Entity(
                    parent=hip,
                    model="cube",
                    scale=(0.020, 0.15, 0.020),
                    position=(side * 0.14, -0.17, 0.02 * (1 if idx_leg == 0 else -1)),
                    rotation=(0, side * yaw_deg, side * -14),
                    color=color.rgb(58, 36, 20),
                )
                self._legs.append((hip, side, phase))

        # Visual landmark sun orb & soft halo + floor directional cue indicator
        self.sun_orb = Entity(
            parent=self,
            model="sphere",
            scale=0.34,
            color=color.rgb(255, 224, 84),
            position=(0, 0.72, 1.9),
        )
        self.sun_halo = Entity(
            parent=self.sun_orb,
            model="sphere",
            scale=1.55,
            color=color.rgba(255, 210, 65, 55),
        )
        self.sun_halo.setTransparency(TransparencyAttrib.MAlpha)

        # SNN-decoded EPG heading needle centered on fly position
        self.epg_pointer = Entity(parent=self, position=(0, -0.50, 0))
        Entity(
            parent=self.epg_pointer,
            model="cube",
            scale=(0.055, 0.028, 0.85),
            position=(0, 0, 0.72),
            color=color.cyan,
        )
        Entity(
            parent=self.epg_pointer,
            model="sphere",
            scale=(0.14, 0.05, 0.16),
            position=(0, 0, 1.18),
            color=color.rgb(125, 255, 255),
        )

        # Looming predator orb + danger halo
        self.loom_sphere = Entity(
            parent=self,
            model="sphere",
            scale=0.55,
            color=color.rgb(255, 58, 58),
            enabled=False,
        )
        self.loom_ring = Entity(
            parent=self.loom_sphere,
            model=_circle_line_mesh(0.70, segments=48, thickness=1.5),
            rotation_x=90,
            color=color.rgba(255, 130, 90, 210),
        )

        # Physical/virtual trial state
        self.sun_angle_deg: float = 0.0
        self.darkness: bool = False
        self.angular_vel_deg_s: float = 0.0
        self.walk_enabled: bool = True
        self.auto_loom: bool = False
        self._auto_loom_timer: float = 0.0
        self.fly_yaw_deg: float = 0.0
        self.fly_x: float = 0.0
        self.fly_z: float = 0.0
        self._gait_phase: float = 0.0

        self.loom_active: bool = False
        self.loom_dist: float = 4.2
        self.loom_radius: float = 0.5
        self.loom_speed: float = 5.5
        self._prev_theta: Optional[float] = None
        self.current_loom_u16: int = 0
        self.jump_timer: float = 0.0

    def reset_pose(self) -> None:
        self.fly_x = 0.0
        self.fly_z = 0.0
        self.fly_yaw_deg = 0.0
        self.jump_timer = 0.0
        self.loom_active = False
        self.loom_sphere.enabled = False
        self.current_loom_u16 = 0

    def trigger_looming(self, radius: float = 0.5, speed: float = 5.5) -> None:
        self.loom_radius = radius
        self.loom_speed = speed
        self.loom_dist = 4.2
        self._prev_theta = None
        self.loom_active = True
        self.loom_sphere.enabled = True

    def trigger_gf_jump(self) -> None:
        """Called strictly when a real GF spike occurs in the SNN/hardware backend."""
        self.jump_timer = 0.45

    def step_physics(
        self,
        dt_s: float,
        heading_cdeg: int,
        heading_conf: float,
        motor_left: int = 0,
        motor_right: int = 0,
    ) -> None:
        if self.auto_loom and not self.loom_active:
            self._auto_loom_timer += dt_s
            if self._auto_loom_timer >= 4.5:
                self._auto_loom_timer = 0.0
                self.trigger_looming(0.5, 5.5)

        # Closed-loop steering + forward walk driven by real PFL left/right motors
        motor_sum = max(0, int(motor_left) + int(motor_right))
        motor_diff = int(motor_right) - int(motor_left)
        snn_turn_dps = (motor_diff * 0.08) if self.walk_enabled else 0.0

        # Smooth arena-boundary turn back toward center if approaching outer rim
        r_cur = math.hypot(self.fly_x, self.fly_z)
        boundary_turn = 0.0
        if self.walk_enabled and r_cur > 1.40:
            to_center_deg = math.degrees(math.atan2(-self.fly_x, -self.fly_z))
            err = ((to_center_deg - self.fly_yaw_deg + 180.0) % 360.0) - 180.0
            boundary_turn = max(-140.0, min(140.0, err * 2.2))

        self.fly_yaw_deg = ((self.fly_yaw_deg + (self.angular_vel_deg_s + snn_turn_dps + boundary_turn) * dt_s + 180.0) % 360.0) - 180.0

        walk_speed = 0.0
        if self.walk_enabled and self.jump_timer <= 0.0:
            walk_speed = 0.16 + min(0.55, motor_sum * 0.00028)
            yaw_rad = math.radians(self.fly_yaw_deg)
            self.fly_x += walk_speed * math.sin(yaw_rad) * dt_s
            self.fly_z += walk_speed * math.cos(yaw_rad) * dt_s
            r_new = math.hypot(self.fly_x, self.fly_z)
            if r_new > 1.68:
                scale = 1.68 / r_new
                self.fly_x *= scale
                self.fly_z *= scale
            self._gait_phase += dt_s * (10.0 + walk_speed * 20.0)

        # Place sun landmark along arena rim
        self.sun_orb.enabled = not self.darkness
        if not self.darkness:
            rad = math.radians(self.sun_angle_deg)
            orbit_r = self.ARENA_RADIUS - 0.15
            self.sun_orb.position = (orbit_r * math.sin(rad), 0.72, orbit_r * math.cos(rad))

        # Looming predator always approaches toward the fly's front visual field
        if self.loom_active:
            u16, self._prev_theta = compute_looming_intensity(
                self.loom_radius, self.loom_dist, self._prev_theta, max(dt_s, 0.001)
            )
            self.current_loom_u16 = u16
            self.loom_dist = max(0.25, self.loom_dist - self.loom_speed * dt_s)
            self.loom_sphere.scale = max(0.26, min(1.75, (1.5 * self.loom_radius / self.loom_dist)))
            yaw_rad = math.radians(self.fly_yaw_deg)
            d_vis = min(2.4, self.loom_dist * 0.55)
            self.loom_sphere.position = (
                self.fly_x + d_vis * math.sin(yaw_rad),
                0.30,
                self.fly_z + d_vis * math.cos(yaw_rad),
            )
            if self.loom_dist <= 0.35:
                self.loom_active = False
                self.loom_sphere.enabled = False
                self.current_loom_u16 = 0
                self._prev_theta = None
        else:
            self.current_loom_u16 = 0
            self.loom_sphere.enabled = False

        # GF escape jump height driven exclusively by real GF spikes
        if self.jump_timer > 0.0:
            self.jump_timer = max(0.0, self.jump_timer - dt_s)
            jump_y = math.sin((self.jump_timer / 0.45) * math.pi) * 1.55
        else:
            jump_y = 0.0

        self.fly_root.position = (self.fly_x, -0.25 + jump_y, self.fly_z)
        self.fly_root.rotation_y = self.fly_yaw_deg

        shadow_s = max(0.22, 0.58 - jump_y * 0.22)
        self.shadow.position = (self.fly_x, -0.532, self.fly_z)
        self.shadow.scale = shadow_s

        # Animate tripod leg stride and escape wing flare
        stride_amp = 16.0 if walk_speed > 0.05 else 0.0
        for hip, _, phase in self._legs:
            hip.rotation_x = math.sin(self._gait_phase + phase) * stride_amp

        flare = 28.0 if jump_y > 0.05 else (math.sin(self._gait_phase * 2.5) * 4.0 if walk_speed > 0.05 else 0.0)
        for wing, side in self._wings:
            wing.rotation = (82 - flare * 0.35, side * (-22 - flare), side * 10)

        # Decoded EPG compass arrow tracks centered over fly
        if heading_cdeg != ABSENT_ANGLE_CDEG and heading_conf >= 0.25:
            self.epg_pointer.enabled = True
            self.epg_pointer.position = (self.fly_x, -0.50, self.fly_z)
            self.epg_pointer.rotation_y = heading_cdeg / 100.0
        else:
            self.epg_pointer.enabled = False
