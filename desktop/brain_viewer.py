"""
desktop/brain_viewer.py
=======================
3D GPU-batched holographic Drosophila brain viewer (Ursina + Panda3D).
Renders all 4,800 FlyWire v783 neurons in two fast depth-layered point-sprite meshes:
  1. Translucent structural silhouette (`ROLE_OTHER`, dim dark-glass resting, vivid cyan on spike)
  2. High-contrast active subcircuit nodes (`EPG`, `PEN`, `Delta7`, `PFL`, `LPLC2`, `GF`)
Supports true 4,800-neuron per-cell spike fluorescence decay (from CPU spikes or ESP32 TRACE).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from panda3d.core import (
    GeomVertexWriter,
    PNMImage,
    TexGenAttrib,
    Texture,
    TextureStage,
    TransparencyAttrib,
)
from ursina import Entity, Mesh, Vec3, color

from reference.decoder import (
    ROLE_DELTA7,
    ROLE_EPG,
    ROLE_GF,
    ROLE_LPLC2,
    ROLE_OTHER,
    ROLE_PEN,
    ROLE_PFL_L,
    ROLE_PFL_R,
)

ROLE_BASE_COLORS: Dict[int, np.ndarray] = {
    ROLE_EPG:    np.array([0.06, 0.36, 0.62, 0.42], dtype=np.float32),
    ROLE_PEN:    np.array([0.10, 0.42, 0.28, 0.38], dtype=np.float32),
    ROLE_DELTA7: np.array([0.42, 0.16, 0.60, 0.38], dtype=np.float32),
    ROLE_PFL_L:  np.array([0.55, 0.34, 0.08, 0.42], dtype=np.float32),
    ROLE_PFL_R:  np.array([0.58, 0.46, 0.10, 0.42], dtype=np.float32),
    ROLE_LPLC2:  np.array([0.58, 0.20, 0.12, 0.42], dtype=np.float32),
    ROLE_GF:     np.array([0.85, 0.14, 0.52, 0.78], dtype=np.float32),
    ROLE_OTHER:  np.array([0.14, 0.24, 0.38, 0.09], dtype=np.float32),
}

ROLE_ACTIVE_COLORS: Dict[int, np.ndarray] = {
    ROLE_EPG:    np.array([0.22, 1.00, 1.00, 1.00], dtype=np.float32),
    ROLE_PEN:    np.array([0.32, 1.00, 0.55, 1.00], dtype=np.float32),
    ROLE_DELTA7: np.array([1.00, 0.45, 1.00, 1.00], dtype=np.float32),
    ROLE_PFL_L:  np.array([1.00, 0.78, 0.16, 1.00], dtype=np.float32),
    ROLE_PFL_R:  np.array([1.00, 0.96, 0.25, 1.00], dtype=np.float32),
    ROLE_LPLC2:  np.array([1.00, 0.44, 0.12, 1.00], dtype=np.float32),
    ROLE_GF:     np.array([1.00, 1.00, 1.00, 1.00], dtype=np.float32),
    ROLE_OTHER:  np.array([0.38, 0.92, 1.00, 0.92], dtype=np.float32),
}


def _build_radial_glow_texture(size: int = 32) -> Texture:
    """Create a smooth circular point-sprite alpha disc."""
    img = PNMImage(size, size, 4)
    half = (size - 1) * 0.5
    for y in range(size):
        for x in range(size):
            dx = (x - half) / half
            dy = (y - half) / half
            r2 = dx * dx + dy * dy
            if r2 >= 1.0:
                alpha = 0.0
                core = 0.0
            else:
                alpha = (1.0 - r2) ** 1.65
                core = 0.72 + 0.28 * max(0.0, 1.0 - r2 * 2.5)
            img.setXelA(x, y, core, core, core, alpha)
    tex = Texture("sf_neuron_disc")
    tex.load(img)
    tex.setMinfilter(Texture.FTLinear)
    tex.setMagfilter(Texture.FTLinear)
    return tex


class _NeuronCloudLayer:
    """One GPU-batched translucent point-sprite layer with zero-rebuild color streaming."""

    def __init__(
        self,
        parent: Entity,
        verts: List[tuple],
        neuron_indices: np.ndarray,
        cids: np.ndarray,
        base_rgba: np.ndarray,
        active_rgba: np.ndarray,
        thickness: float,
        sprite_tex: Texture,
        sort_bin_order: int,
    ):
        self.neuron_indices = neuron_indices
        self.cids = cids
        self.base_rgba = base_rgba
        self.active_rgba = active_rgba
        self.mesh: Optional[Mesh] = None
        self.entity: Optional[Entity] = None

        if not verts:
            return

        self.mesh = Mesh(
            vertices=verts,
            colors=[tuple(row.tolist()) for row in base_rgba],
            static=False,
            mode="point",
            thickness=thickness,
            render_points_in_3d=False,
        )
        self.entity = Entity(parent=parent, model=self.mesh)
        self.entity.setTexture(sprite_tex)
        self.entity.setTexGen(TextureStage.getDefault(), TexGenAttrib.MPointSprite)
        self.entity.setTransparency(TransparencyAttrib.MAlpha)
        self.entity.setDepthWrite(False)
        self.entity.setBin("transparent", sort_bin_order)
        self.entity.setLightOff()

    def update_colors(self, neuron_glow: np.ndarray) -> None:
        if self.mesh is None or len(self.neuron_indices) == 0:
            return
        a = neuron_glow[self.neuron_indices][:, None]
        rgba = self.base_rgba * (1.0 - a) + self.active_rgba * a

        vdata = self.mesh.geomNode.modifyGeom(0).modifyVertexData()
        writer = GeomVertexWriter(vdata, "color")
        for r, g, b, al in rgba.tolist():
            writer.setData4f(r, g, b, al)


class HolographicBrain3D(Entity):
    """Right-stage two-layer holographic 3D connectome viewer with calcium glow dynamics."""

    def __init__(self, json_path: Path, origin: Vec3 = Vec3(3.8, 0.45, 0.0)):
        super().__init__(position=origin)
        self.provenance_mode: str = "unknown"
        self.coord_provenance: str = "unknown"
        self.n_neurons: int = 0
        self.auto_orbit: bool = True
        self._sprite_tex = _build_radial_glow_texture(32)
        self._layers: List[_NeuronCloudLayer] = []
        self._frame = Entity(parent=self)
        self._cids = np.zeros(0, dtype=np.int32)
        self._glow = np.zeros(0, dtype=np.float32)

        # Subtle wireframe equatorial reference ring around the brain center
        ring_verts = [
            (2.28 * math.sin(2.0 * math.pi * i / 72), 0.0, 2.28 * math.cos(2.0 * math.pi * i / 72))
            for i in range(73)
        ]
        self.orbit_ring = Entity(
            parent=self,
            model=Mesh(vertices=ring_verts, mode="line", thickness=1.5),
            position=(0, -1.60, 0),
            color=color.rgba(70, 125, 195, 115),
        )
        self.orbit_ring.setTransparency(TransparencyAttrib.MAlpha)
        self.load_json(json_path)

    def load_json(self, json_path: Path) -> None:
        raw = json.loads(json_path.read_text())
        if isinstance(raw, dict):
            self.provenance_mode = raw.get("provenance_mode", "unknown")
            self.coord_provenance = raw.get("coordinate_provenance", "unknown")
            pts_list: List[dict] = raw["neurons"]
        else:
            self.provenance_mode = "legacy"
            self.coord_provenance = "legacy"
            pts_list = raw

        self.n_neurons = len(pts_list)
        self._glow = np.zeros(self.n_neurons, dtype=np.float32)
        self._cids = np.array([int(p["c"]) for p in pts_list], dtype=np.int32)

        raw_xyz = np.array([[p["x"], p["y"], p["z"]] for p in pts_list], dtype=np.float32)
        if len(raw_xyz) > 0:
            center = np.median(raw_xyz, axis=0)
            centered = raw_xyz - center
            span = max(float(np.percentile(np.abs(centered), 99)), 1e-3)
            scaled = (centered / span) * 2.25
        else:
            scaled = raw_xyz

        bg_verts, fg_verts = [], []
        bg_idx, fg_idx = [], []
        bg_cids, fg_cids = [], []
        bg_base, bg_act = [], []
        fg_base, fg_act = [], []

        for i, p in enumerate(pts_list):
            v = (float(scaled[i, 0]), float(scaled[i, 1]), float(scaled[i, 2]))
            c = int(p["c"])
            role = int(p.get("role", ROLE_OTHER))
            bcol = ROLE_BASE_COLORS.get(role, ROLE_BASE_COLORS[ROLE_OTHER])
            acol = ROLE_ACTIVE_COLORS.get(role, ROLE_ACTIVE_COLORS[ROLE_OTHER])
            if role == ROLE_OTHER:
                bg_verts.append(v)
                bg_idx.append(i)
                bg_cids.append(c)
                bg_base.append(bcol)
                bg_act.append(acol)
            else:
                fg_verts.append(v)
                fg_idx.append(i)
                fg_cids.append(c)
                fg_base.append(bcol)
                fg_act.append(acol)

        for layer in self._layers:
            if layer.entity is not None:
                layer.entity.disable()
        self._layers.clear()

        if bg_verts:
            self._layers.append(
                _NeuronCloudLayer(
                    self._frame,
                    bg_verts,
                    np.asarray(bg_idx, dtype=np.int32),
                    np.asarray(bg_cids, dtype=np.int32),
                    np.asarray(bg_base, dtype=np.float32),
                    np.asarray(bg_act, dtype=np.float32),
                    thickness=5.0,
                    sprite_tex=self._sprite_tex,
                    sort_bin_order=10,
                )
            )
        if fg_verts:
            self._layers.append(
                _NeuronCloudLayer(
                    self._frame,
                    fg_verts,
                    np.asarray(fg_idx, dtype=np.int32),
                    np.asarray(fg_cids, dtype=np.int32),
                    np.asarray(fg_base, dtype=np.float32),
                    np.asarray(fg_act, dtype=np.float32),
                    thickness=9.5,
                    sprite_tex=self._sprite_tex,
                    sort_bin_order=20,
                )
            )

    def rotate_view(self, dyaw: float, dpitch: float = 0.0) -> None:
        self._frame.rotation_y += dyaw
        self._frame.rotation_x = max(-55.0, min(55.0, self._frame.rotation_x + dpitch))

    def update_activity(
        self,
        cluster_rates: np.ndarray,
        dt_s: float,
        neuron_activity: Optional[np.ndarray] = None,
    ) -> None:
        if self.auto_orbit:
            self._frame.rotation_y += 14.0 * dt_s
        if self.n_neurons == 0:
            return

        # Smooth calcium-indicator fluorescence decay (~220 ms GCaMP6f half-life)
        decay = math.exp(-max(0.0, dt_s) / 0.22)
        self._glow *= decay

        if neuron_activity is not None and len(neuron_activity) >= self.n_neurons:
            self._glow = np.maximum(self._glow, neuron_activity[: self.n_neurons].astype(np.float32))
        elif len(cluster_rates) > 0:
            clipped_cids = np.clip(self._cids, 0, len(cluster_rates) - 1)
            boosted = np.clip(np.sqrt(np.maximum(0.0, cluster_rates[clipped_cids])), 0.0, 1.0)
            self._glow = np.maximum(self._glow, boosted)

        for layer in self._layers:
            layer.update_colors(self._glow)
