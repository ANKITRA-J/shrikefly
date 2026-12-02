"""Floating-point (FP32) reference SNN engine on identical graph topology and sensory interface."""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from reference.decoder import ROLE_GF, decode_outputs
from reference.fixed_snn import StepTrace
from reference.model_format import CompiledModel
from reference.sensory import SensoryInput, compute_driver


class FloatSNN:
    """FP32 continuous reference SNN using calibrated float weights in normalized voltage units."""

    def __init__(
        self,
        model: CompiledModel,
        float_weights: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.n = model.n_neurons
        self.m = model.n_edges

        self.row_ptr = model.row_ptr.astype(np.int64)
        self.col_idx = model.col_idx.astype(np.int32)
        v_scale = 64.0 if model.voltage_bits == 8 else 4096.0
        if float_weights is not None:
            if len(float_weights) != self.m:
                raise ValueError("float_weights length mismatch")
            self.weights = np.asarray(float_weights, dtype=np.float32)
        else:
            # Dequantize weights back to normalized voltage units
            self.weights = (
                model.weights.astype(np.float32) * (float(model.weight_unit) / v_scale)
            )

        self.cluster_ids = model.cluster_ids.astype(np.int32)
        self.param_class_ids = model.param_class_ids.astype(np.int32)

        self.alpha = np.array(
            [float(p.alpha_q15) / 32768.0 for p in model.param_records], dtype=np.float32
        )[self.param_class_ids]
        self.threshold = np.array(
            [float(p.threshold) / v_scale for p in model.param_records], dtype=np.float32
        )[self.param_class_ids]
        self.lower_bound = np.array(
            [float(p.lower_bound) / v_scale for p in model.param_records], dtype=np.float32
        )[self.param_class_ids]
        self._v_scale = np.float32(v_scale)
        self.refrac_steps = np.array(
            [p.refractory_steps for p in model.param_records], dtype=np.uint8
        )[self.param_class_ids]

        self.gf_mask = np.zeros(self.n, dtype=bool)
        for cid, meta in enumerate(model.cluster_meta):
            if meta.role == ROLE_GF:
                self.gf_mask |= (self.cluster_ids == cid)

        self.reset()

    def reset(self) -> None:
        self.tick = 0
        self.v = np.zeros(self.n, dtype=np.float32)
        self.accum = np.zeros(self.n, dtype=np.float32)
        self.refractory = np.zeros(self.n, dtype=np.uint8)
        self.spikes_prev = np.zeros(self.n, dtype=np.uint8)
        self.spikes_next = np.zeros(self.n, dtype=np.uint8)
        self.ablated = np.zeros(self.n, dtype=bool)
        self.escape_event_count = 0

    def ablate_group(self, group_id: int) -> None:
        if group_id not in self.model.group_masks:
            raise KeyError(f"Unknown group_id={group_id}")
        mask = self.model.group_masks[group_id] != 0
        self.ablated |= mask
        self.v[mask] = 0.0
        self.refractory[mask] = 0
        self.spikes_prev[mask] = 0

    def restore_group(self, group_id: int) -> None:
        if group_id not in self.model.group_masks:
            raise KeyError(f"Unknown group_id={group_id}")
        mask = self.model.group_masks[group_id] != 0
        self.ablated &= ~mask
        self.v[mask] = 0.0
        self.refractory[mask] = 0

    def restore_all(self) -> None:
        self.ablated[:] = False

    def seed_spikes(self, neuron_indices: np.ndarray) -> None:
        idx = np.asarray(neuron_indices, dtype=np.int32)
        valid = idx[~self.ablated[idx]]
        self.spikes_prev[valid] = 1

    def _compute_i_ext_vector(self, sensory: SensoryInput) -> np.ndarray:
        i_ext = np.zeros(self.n, dtype=np.float32)
        if self.model.sensory_table:
            v_scale = float(self._v_scale)
            entry_vals = np.array(
                [
                    (float(e.bias) + float(e.gain) * (float(compute_driver(e, sensory)) / 4096.0))
                    / v_scale
                    for e in self.model.sensory_table
                ],
                dtype=np.float32,
            )
            has_s = self.model.sensory_ids != 255
            i_ext[has_s] = entry_vals[self.model.sensory_ids[has_s]]
        return i_ext

    def step(
        self,
        sensory: Optional[SensoryInput] = None,
        extra_i_ext_norm: Optional[np.ndarray] = None,
    ) -> StepTrace:
        if sensory is None:
            sensory = SensoryInput()

        self.accum[:] = 0.0
        active_sources = np.flatnonzero((self.spikes_prev != 0) & (~self.ablated))
        for u in active_sources:
            s = int(self.row_ptr[u])
            e = int(self.row_ptr[u + 1])
            if s < e:
                dst = self.col_idx[s:e]
                w = self.weights[s:e]
                not_abl = ~self.ablated[dst]
                if np.any(not_abl):
                    np.add.at(self.accum, dst[not_abl], w[not_abl])

        i_ext = self._compute_i_ext_vector(sensory)
        if extra_i_ext_norm is not None:
            i_ext = i_ext + np.asarray(extra_i_ext_norm, dtype=np.float32)

        self.spikes_next[:] = 0
        if np.any(self.ablated):
            self.v[self.ablated] = 0.0
            self.refractory[self.ablated] = 0

        # Snapshot mutually exclusive refractory vs active masks BEFORE decrementing (Spec 5.2)
        in_refrac = (~self.ablated) & (self.refractory > 0)
        upd = (~self.ablated) & (~in_refrac)

        if np.any(in_refrac):
            self.v[in_refrac] = 0.0
            self.refractory[in_refrac] -= 1
        if np.any(upd):
            candidate = self.v[upd] * self.alpha[upd] + self.accum[upd] + i_ext[upd]
            thresh = self.threshold[upd]
            lb = self.lower_bound[upd]
            fired = candidate >= thresh

            upd_idx = np.flatnonzero(upd)
            fired_idx = upd_idx[fired]
            sub_idx = upd_idx[~fired]

            if len(fired_idx) > 0:
                self.spikes_next[fired_idx] = 1
                self.v[fired_idx] = 0.0
                self.refractory[fired_idx] = self.refrac_steps[fired_idx]

            if len(sub_idx) > 0:
                self.v[sub_idx] = np.clip(candidate[~fired], lb[~fired], np.nextafter(thresh[~fired], -math.inf))

        self.spikes_prev[:] = self.spikes_next
        self.tick += 1

        cluster_counts = np.bincount(
            self.cluster_ids,
            weights=self.spikes_prev,
            minlength=self.model.cluster_count,
        ).astype(np.int32)

        gf_spikes = int(np.sum(self.spikes_prev[self.gf_mask])) if np.any(self.gf_mask) else 0
        if gf_spikes > 0:
            self.escape_event_count += 1

        heading_cdeg, heading_conf, motor_l, motor_r = (0, 0.0, 0, 0)
        if self.model.cluster_meta:
            heading_cdeg, motor_l, motor_r, heading_conf = decode_outputs(
                cluster_counts, self.model.cluster_meta, window_ticks=1
            )

        return StepTrace(
            tick=self.tick,
            spikes=self.spikes_prev.copy(),
            cluster_counts=cluster_counts,
            escape_events_delta=1 if gf_spikes > 0 else 0,
            heading_cdeg=heading_cdeg,
            heading_conf=heading_conf,
            motor_left=motor_l,
            motor_right=motor_r,
        )
