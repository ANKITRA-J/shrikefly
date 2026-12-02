"""Exact Python integer reference SNN engine matching Spec 5.2 and C++ kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from reference.decoder import ROLE_GF, decode_outputs
from reference.fixed_point import round_away_div_array
from reference.model_format import CompiledModel
from reference.sensory import SensoryInput, compute_i_ext


@dataclass
class StepTrace:
    tick: int
    spikes: np.ndarray
    cluster_counts: np.ndarray
    escape_events_delta: int
    heading_cdeg: int
    heading_conf: float
    motor_left: int
    motor_right: int


class FixedPointSNN:
    """Bit-exact discrete-time fixed-point LIF reference (Q8V16, Q4V16, Q8V8, Q2)."""

    def __init__(self, model: CompiledModel):
        self.model = model
        self.n = model.n_neurons
        self.m = model.n_edges
        self.v_dtype = np.int8 if model.voltage_bits == 8 else np.int16

        self.row_ptr = model.row_ptr.astype(np.int64)
        self.col_idx = model.col_idx.astype(np.int32)
        self.weights = model.weights.astype(np.int32)
        self.cluster_ids = model.cluster_ids.astype(np.int32)
        self.param_class_ids = model.param_class_ids.astype(np.int32)

        self.alpha_q15 = np.array(
            [p.alpha_q15 for p in model.param_records], dtype=np.int64
        )[self.param_class_ids]
        self.threshold = np.array(
            [p.threshold for p in model.param_records], dtype=np.int64
        )[self.param_class_ids]
        self.lower_bound = np.array(
            [p.lower_bound for p in model.param_records], dtype=np.int64
        )[self.param_class_ids]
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
        self.v = np.zeros(self.n, dtype=self.v_dtype)
        self.accum = np.zeros(self.n, dtype=np.int32)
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
        self.v[mask] = 0
        self.refractory[mask] = 0
        self.spikes_prev[mask] = 0

    def restore_group(self, group_id: int) -> None:
        if group_id not in self.model.group_masks:
            raise KeyError(f"Unknown group_id={group_id}")
        mask = self.model.group_masks[group_id] != 0
        self.ablated &= ~mask
        self.v[mask] = 0
        self.refractory[mask] = 0

    def restore_all(self) -> None:
        self.ablated[:] = False

    def seed_spikes(self, neuron_indices: np.ndarray) -> None:
        """Explicitly inject initial spikes at tick 0 (or boundary) for cue/init tests."""
        idx = np.asarray(neuron_indices, dtype=np.int32)
        valid = idx[~self.ablated[idx]]
        self.spikes_prev[valid] = 1

    def _compute_i_ext_vector(self, sensory: SensoryInput) -> np.ndarray:
        i_ext = np.zeros(self.n, dtype=np.int64)
        # Compute per sensory-table entry once (<=255 entries) then scatter via sensory_ids
        if self.model.sensory_table:
            entry_vals = np.array(
                [compute_i_ext(entry, sensory) for entry in self.model.sensory_table],
                dtype=np.int64,
            )
            has_s = self.model.sensory_ids != 255
            i_ext[has_s] = entry_vals[self.model.sensory_ids[has_s]]
        return i_ext

    def step(
        self,
        sensory: Optional[SensoryInput] = None,
        extra_i_ext: Optional[np.ndarray] = None,
    ) -> StepTrace:
        if sensory is None:
            sensory = SensoryInput()

        # 1. Clear accumulators & accumulate outgoing weights from non-ablated active spikes_prev
        self.accum[:] = 0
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

        # 2. Compute deterministic integer external input
        i_ext = self._compute_i_ext_vector(sensory)
        if extra_i_ext is not None:
            i_ext = i_ext + np.asarray(extra_i_ext, dtype=np.int64)

        # 3. Fixed-point LIF update (Spec 5.2 exact order)
        self.spikes_next[:] = 0

        # Ablated neurons
        if np.any(self.ablated):
            self.v[self.ablated] = 0
            self.refractory[self.ablated] = 0

        # Snapshot mutually exclusive refractory vs active masks BEFORE decrementing (Spec 5.2)
        in_refrac = (~self.ablated) & (self.refractory > 0)
        upd = (~self.ablated) & (~in_refrac)

        # Refractory neurons (held at 0 and continue)
        if np.any(in_refrac):
            self.v[in_refrac] = 0
            self.refractory[in_refrac] -= 1

        # Active update neurons
        if np.any(upd):
            v_upd = self.v[upd].astype(np.int64)
            leak = round_away_div_array(v_upd * self.alpha_q15[upd], 32768)
            candidate = (
                leak
                + self.accum[upd].astype(np.int64) * int(self.model.weight_unit)
                + i_ext[upd]
            )
            thresh = self.threshold[upd]
            lb = self.lower_bound[upd]
            fired = candidate >= thresh

            upd_idx = np.flatnonzero(upd)
            fired_idx = upd_idx[fired]
            sub_idx = upd_idx[~fired]

            if len(fired_idx) > 0:
                self.spikes_next[fired_idx] = 1
                self.v[fired_idx] = 0
                self.refractory[fired_idx] = self.refrac_steps[fired_idx]

            if len(sub_idx) > 0:
                clamped = np.clip(candidate[~fired], lb[~fired], thresh[~fired] - 1)
                self.v[sub_idx] = clamped.astype(self.v_dtype)

        # 4. Commit spikes and decode outputs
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
