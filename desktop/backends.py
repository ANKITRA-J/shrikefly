"""
desktop/backends.py
===================
Clean execution backends for ShrikeFly 3D Neuroscience Lab (Spec Section 10.2):
  - ReferenceBackend : Exact Python/C++ SNN simulation (Q8V16 / Q4V16 / FP32)
  - HardwareBackend  : Live ESP32-S3 via SerialBoardLink (freezes on disconnect, never fakes)
  - ReplayBackend    : Deterministic playback of saved JSONL traces
  - PreviewBackend   : Explicitly labeled synthetic UI-preview wave (never claims SNN results)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from desktop.serial_link import SerialBoardLink
from reference.decoder import (
    ROLE_EPG,
    ROLE_GF,
    ROLE_PFL_L,
    ROLE_PFL_R,
    decode_heading_pva,
)
from reference.fixed_snn import FixedPointSNN
from reference.float_snn import FloatSNN
from reference.model_format import CompiledModel, parse_sfly
from reference.protocol import (
    CTRL_ABLATE_GROUP,
    CTRL_PAUSE,
    CTRL_RESET,
    CTRL_RESTORE_ALL,
    CTRL_RESTORE_GROUP,
    CTRL_RESUME,
)
from reference.sensory import ABSENT_ANGLE_CDEG, SensoryInput


@dataclass
class BackendSnapshot:
    mode_label: str
    tick: int
    paused: bool
    stale_or_fault: bool
    fault_message: str
    heading_cdeg: int
    heading_conf: float
    motor_left: int
    motor_right: int
    escape_event_count: int
    escape_delta: int
    cluster_rates: np.ndarray  # normalized [0..1] per cluster
    latest_tick_us: float
    p99_tick_us: float
    missed_deadlines: int
    free_heap_bytes: int
    n_neurons: int
    n_edges: int
    model_sha256: str
    neuron_activity: Optional[np.ndarray] = None  # optional per-neuron spike drive [0..1]


class ReferenceBackend:
    """Runs authentic compiled SNN model via C++ host kernel (or FP32 FloatSNN)."""

    def __init__(self, sfly_path: Path, manifest_path: Optional[Path] = None, use_cpp: bool = True):
        data = sfly_path.read_bytes()
        import hashlib
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.model: CompiledModel = parse_sfly(data)
        self.manifest = json.loads(manifest_path.read_text()) if (manifest_path and manifest_path.exists()) else {}
        self.ablation_groups: Dict[str, int] = self.manifest.get("ablation_groups", {})
        self.active_ablations: set[str] = set()
        self.paused = False

        if use_cpp:
            try:
                from reference.cpp_kernel import CppKernelSNN
                self.engine = CppKernelSNN(self.model)
                self.impl_name = f"CPU REF (C++ Q{self.model.weight_bits}V{self.model.voltage_bits})"
            except FileNotFoundError:
                self.engine = FixedPointSNN(self.model)
                self.impl_name = f"CPU REF (Py Q{self.model.weight_bits}V{self.model.voltage_bits})"
        else:
            self.engine = FloatSNN(self.model)
            self.impl_name = "CPU REF (FP32)"

        self.cluster_counts_window = np.zeros(self.model.cluster_count, dtype=np.int64)
        self.cluster_sizes = np.array([max(1, m.neuron_count) for m in self.model.cluster_meta], dtype=np.float32)
        self.last_spikes_window = np.zeros(self.model.n_neurons, dtype=np.float32)
        self.last_esc = 0
        self.last_lat_us = 0.0
        self.lat_hist: List[float] = []

    def close(self) -> None:
        if hasattr(self.engine, "close"):
            self.engine.close()

    def reset(self) -> None:
        self.engine.reset()
        self.active_ablations.clear()
        self.cluster_counts_window[:] = 0
        self.last_spikes_window[:] = 0.0
        self.last_esc = 0
        self.lat_hist.clear()

    def toggle_ablation(self, group_name: str) -> None:
        if group_name not in self.ablation_groups:
            return
        gid = self.ablation_groups[group_name]
        if group_name in self.active_ablations:
            self.engine.restore_group(gid)
            self.active_ablations.remove(group_name)
        else:
            self.engine.ablate_group(gid)
            self.active_ablations.add(group_name)

    def restore_all(self) -> None:
        self.engine.restore_all()
        self.active_ablations.clear()

    def step(self, sensory: SensoryInput, n_substeps: int = 30, single_step: bool = False) -> BackendSnapshot:
        steps = 1 if single_step else (0 if self.paused else n_substeps)
        win = np.zeros(self.model.cluster_count, dtype=np.int64)
        spk_acc = np.zeros(self.model.n_neurons, dtype=np.float32)
        t0 = time.perf_counter()
        if steps > 0:
            for _ in range(steps):
                tr = self.engine.step(sensory)
                win += tr.cluster_counts
                spk_acc += tr.spikes
            dt_us = ((time.perf_counter() - t0) * 1e6) / steps
            self.last_lat_us = dt_us
            self.lat_hist.append(dt_us)
            if len(self.lat_hist) > 200:
                self.lat_hist.pop(0)
            self.cluster_counts_window = win
            # Nonlinear fluorescence proxy so single-spike active neurons stand out vividly
            self.last_spikes_window = np.clip(np.sqrt(spk_acc / max(1.0, steps * 0.12)), 0.0, 1.0)
        else:
            steps = max(1, len(self.cluster_counts_window))
            self.last_spikes_window = np.zeros(self.model.n_neurons, dtype=np.float32)

        h, conf = decode_heading_pva(self.cluster_counts_window, self.model.cluster_meta)
        ml = sum(int(self.cluster_counts_window[i]) for i, m in enumerate(self.model.cluster_meta) if m.role == ROLE_PFL_L)
        mr = sum(int(self.cluster_counts_window[i]) for i, m in enumerate(self.model.cluster_meta) if m.role == ROLE_PFL_R)
        scale = max(1, steps)
        # Normalized firing rate [0..1] (saturates around 250 Hz = 0.25 spikes/ms/neuron)
        rates = np.clip(self.cluster_counts_window / (self.cluster_sizes * scale * 0.20), 0.0, 1.0)
        p99 = float(np.percentile(self.lat_hist, 99)) if self.lat_hist else 0.0
        esc_total = self.engine.escape_event_count
        esc_delta = esc_total - self.last_esc
        self.last_esc = esc_total

        return BackendSnapshot(
            mode_label=self.impl_name,
            tick=self.engine.tick,
            paused=self.paused,
            stale_or_fault=False,
            fault_message="",
            heading_cdeg=h,
            heading_conf=conf,
            motor_left=min(32767, (ml * 100) // scale),
            motor_right=min(32767, (mr * 100) // scale),
            escape_event_count=esc_total,
            escape_delta=esc_delta,
            cluster_rates=rates,
            latest_tick_us=round(self.last_lat_us, 1),
            p99_tick_us=round(p99, 1),
            missed_deadlines=0,
            free_heap_bytes=0,
            n_neurons=self.model.n_neurons,
            n_edges=self.model.n_edges,
            model_sha256=self.sha256,
            neuron_activity=self.last_spikes_window,
        )


class HardwareBackend:
    """Streams live telemetry from Vicharak Shrike-Fi ESP32-S3; freezes on fault, never fakes."""

    def __init__(self, port: str, sfly_path: Path, manifest_path: Optional[Path] = None):
        import hashlib
        data = sfly_path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.model = parse_sfly(data)
        self.manifest = json.loads(manifest_path.read_text()) if (manifest_path and manifest_path.exists()) else {}
        self.ablation_groups: Dict[str, int] = self.manifest.get("ablation_groups", {})
        self.active_ablations: set[str] = set()
        self.link = SerialBoardLink(port, expected_sha256_hex=self.sha256)
        self.hello = self.link.connect(timeout_s=3.0)
        self.cluster_sizes = np.array([max(1, m.neuron_count) for m in self.model.cluster_meta], dtype=np.float32)
        self.last_esc = 0
        self.paused = False
        self._last_tx_t = 0.0
        self._last_tx_sig = None
        self._last_seen_session = self.hello.session
        self._last_trace_seq = 0
        self._trace_interval = 25 if "usbmodem" in port.lower() else 40
        self.link.enable_trace(self._trace_interval)
        # Wait briefly (up to 0.25s) for the initial 30ms TELEMETRY frame so frame 0 isn't blank
        t_wait = time.monotonic() + 0.25
        while time.monotonic() < t_wait and self.link.latest_telemetry is None:
            time.sleep(0.01)

    def close(self) -> None:
        try:
            self.link.disable_trace()
        except Exception:
            pass
        self.link.close()

    def reset(self) -> None:
        prev_sess = self.link.hello.session if self.link.hello else self.hello.session
        self.link.send_control(CTRL_RESET)
        self.active_ablations.clear()
        self.last_esc = 0
        self.paused = False
        self._last_tx_sig = None
        # Wait briefly for rotated HELLO, then re-enable live TRACE spikes
        t_wait = time.monotonic() + 0.25
        while time.monotonic() < t_wait:
            if self.link.hello and self.link.hello.session != prev_sess:
                self.hello = self.link.hello
                self._last_seen_session = self.hello.session
                break
            time.sleep(0.01)
        self.link.enable_trace(self._trace_interval)

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self.link.send_control(CTRL_PAUSE if self.paused else CTRL_RESUME)

    def toggle_ablation(self, group_name: str) -> None:
        if group_name not in self.ablation_groups:
            return
        gid = self.ablation_groups[group_name]
        if group_name in self.active_ablations:
            self.link.send_control(4, gid)  # CTRL_RESTORE_GROUP
            self.active_ablations.remove(group_name)
        else:
            self.link.send_control(CTRL_ABLATE_GROUP, gid)
            self.active_ablations.add(group_name)

    def restore_all(self) -> None:
        self.link.send_control(CTRL_RESTORE_ALL)
        self.active_ablations.clear()

    def step(self, sensory: SensoryInput, n_substeps: int = 30, single_step: bool = False) -> BackendSnapshot:
        _ = (n_substeps, single_step)
        now = time.monotonic()
        if self.link.hello and self.link.hello.session != self._last_seen_session:
            # Board rebooted or rotated session cleanly: force immediate sensory + trace re-enable
            self.hello = self.link.hello
            self._last_seen_session = self.hello.session
            self._last_tx_sig = None
            self.last_esc = 0
            self.link.enable_trace(self._trace_interval)

        sig = (sensory.landmark_cdeg, sensory.angular_vel_cdeg_s, sensory.loom_u16, sensory.goal_cdeg)
        if self.link.connected and not self.paused:
            if (sig != self._last_tx_sig and (now - self._last_tx_t) >= 0.015) or (now - self._last_tx_t) >= 0.05:
                self.link.send_sensory(*sig)
                self._last_tx_t = now
                self._last_tx_sig = sig
        t = self.link.latest_telemetry
        m = self.link.latest_metrics
        stale = (not self.link.connected) or (self.link.stats.last_rx_time == 0.0) or ((time.monotonic() - self.link.stats.last_rx_time) > 1.5)
        fault_msg = self.link.stats.last_error
        if self.link.sha_mismatch:
            stale = True
            fault_msg = "MODEL SHA-256 MISMATCH"
        elif stale and not fault_msg:
            fault_msg = "STALE TELEMETRY / DISCONNECTED"

        if t is None:
            return BackendSnapshot(
                mode_label=f"LIVE ESP32 ({self.link.port})",
                tick=0, paused=self.paused, stale_or_fault=stale, fault_message=fault_msg,
                heading_cdeg=ABSENT_ANGLE_CDEG, heading_conf=0.0, motor_left=0, motor_right=0,
                escape_event_count=0, escape_delta=0,
                cluster_rates=np.zeros(self.model.cluster_count, dtype=np.float32),
                latest_tick_us=0.0, p99_tick_us=0.0, missed_deadlines=0, free_heap_bytes=0,
                n_neurons=self.hello.n_neurons, n_edges=self.hello.n_edges,
                model_sha256=self.hello.model_sha256.hex(),
            )

        counts = np.array(t.cluster_counts[: self.model.cluster_count], dtype=np.float32)
        wt = max(1, int(t.window_ticks))
        rates = np.clip(counts / (self.cluster_sizes[: len(counts)] * wt * 0.20), 0.0, 1.0)
        esc_delta = max(0, t.escape_event_count - self.last_esc)
        self.last_esc = t.escape_event_count
        _, conf = decode_heading_pva(t.cluster_counts, self.model.cluster_meta)

        neuron_act = None
        if self.link.latest_trace_vec is not None and self.link.latest_trace_seq != self._last_trace_seq:
            self._last_trace_seq = self.link.latest_trace_seq
            neuron_act = self.link.latest_trace_vec

        return BackendSnapshot(
            mode_label=f"LIVE ESP32 [{self.link.port}]",
            tick=t.tick,
            paused=self.paused,
            stale_or_fault=stale,
            fault_message=fault_msg,
            heading_cdeg=t.decoded_heading_cdeg,
            heading_conf=conf,
            motor_left=t.motor_left,
            motor_right=t.motor_right,
            escape_event_count=t.escape_event_count,
            escape_delta=esc_delta,
            cluster_rates=rates,
            latest_tick_us=float(t.latest_tick_us),
            p99_tick_us=float(m.p99_us) if m else 0.0,
            missed_deadlines=t.missed_deadlines,
            free_heap_bytes=m.free_internal_heap if m else 0,
            n_neurons=self.hello.n_neurons,
            n_edges=self.hello.n_edges,
            model_sha256=self.hello.model_sha256.hex(),
            neuron_activity=neuron_act,
        )


class PreviewBackend:
    """Explicitly labeled synthetic UI animation preview (Spec 10.2: NOT an SNN)."""

    def __init__(self, cluster_count: int = 37):
        self.c = cluster_count
        self.tick = 0
        self.paused = False

    def close(self) -> None: pass
    def reset(self) -> None: self.tick = 0
    def toggle_ablation(self, group_name: str) -> None: pass
    def restore_all(self) -> None: pass

    def step(self, sensory: SensoryInput, n_substeps: int = 30, single_step: bool = False) -> BackendSnapshot:
        if not self.paused or single_step:
            self.tick += (1 if single_step else n_substeps)
        t = self.tick / 1000.0
        rates = np.clip(0.5 + 0.45 * np.sin(t * 4.0 + np.arange(self.c) * 0.4), 0.0, 1.0).astype(np.float32)
        return BackendSnapshot(
            mode_label="PREVIEW — NOT AN SNN",
            tick=self.tick, paused=self.paused, stale_or_fault=False, fault_message="",
            heading_cdeg=sensory.landmark_cdeg, heading_conf=1.0 if sensory.landmark_cdeg != ABSENT_ANGLE_CDEG else 0.0,
            motor_left=0, motor_right=0, escape_event_count=0, escape_delta=0,
            cluster_rates=rates, latest_tick_us=0.0, p99_tick_us=0.0, missed_deadlines=0, free_heap_bytes=0,
            n_neurons=0, n_edges=0, model_sha256="preview-synthetic",
        )


class ReplayBackend:
    """Plays back saved JSONL telemetry trace deterministically (Spec 10.2)."""

    def __init__(self, jsonl_path: Path):
        self.source = jsonl_path.name
        self.frames = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
        self.idx = 0
        self.paused = False

    def close(self) -> None: pass
    def reset(self) -> None: self.idx = 0
    def toggle_ablation(self, group_name: str) -> None: pass
    def restore_all(self) -> None: pass

    def step(self, sensory: SensoryInput, n_substeps: int = 30, single_step: bool = False) -> BackendSnapshot:
        _ = (sensory, n_substeps)
        if not self.frames:
            return BackendSnapshot(
                mode_label=f"REPLAY ({self.source}) EMPTY", tick=0, paused=True, stale_or_fault=True,
                fault_message="Empty trace", heading_cdeg=ABSENT_ANGLE_CDEG, heading_conf=0.0,
                motor_left=0, motor_right=0, escape_event_count=0, escape_delta=0,
                cluster_rates=np.zeros(1, dtype=np.float32), latest_tick_us=0.0, p99_tick_us=0.0,
                missed_deadlines=0, free_heap_bytes=0, n_neurons=0, n_edges=0, model_sha256="replay",
            )
        rec = self.frames[self.idx % len(self.frames)]
        if not self.paused or single_step:
            self.idx = (self.idx + 1) % len(self.frames)
        return BackendSnapshot(
            mode_label=f"REPLAY + {self.source}",
            tick=int(rec["tick"]),
            paused=self.paused,
            stale_or_fault=False,
            fault_message="",
            heading_cdeg=int(rec["heading_cdeg"]),
            heading_conf=float(rec.get("heading_conf", 0.0)),
            motor_left=int(rec.get("motor_left", 0)),
            motor_right=int(rec.get("motor_right", 0)),
            escape_event_count=int(rec.get("escape_event_count", 0)),
            escape_delta=int(rec.get("escape_delta", 0)),
            cluster_rates=np.array(rec["cluster_rates"], dtype=np.float32),
            latest_tick_us=float(rec.get("latest_tick_us", 0.0)),
            p99_tick_us=float(rec.get("p99_tick_us", 0.0)),
            missed_deadlines=int(rec.get("missed_deadlines", 0)),
            free_heap_bytes=int(rec.get("free_heap_bytes", 0)),
            n_neurons=int(rec.get("n_neurons", 0)),
            n_edges=int(rec.get("n_edges", 0)),
            model_sha256=str(rec.get("model_sha256", "replay")),
        )


class ExperimentRecorder:
    """Writes frame-level experiment telemetry to JSONL for offline Replay & auditing."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self._fp = None
        self.path: Optional[Path] = None

    def start(self, label: str = "session") -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = self.out_dir / f"trace_{label}_{ts}.jsonl"
        self._fp = open(self.path, "w")
        return self.path

    def log(self, sensory: SensoryInput, snap: BackendSnapshot) -> None:
        if not self._fp:
            return
        rec = {
            "tick": snap.tick,
            "sensory": {
                "landmark_cdeg": sensory.landmark_cdeg,
                "angular_vel_cdeg_s": sensory.angular_vel_cdeg_s,
                "loom_u16": sensory.loom_u16,
            },
            "heading_cdeg": snap.heading_cdeg,
            "heading_conf": round(snap.heading_conf, 4),
            "motor_left": snap.motor_left,
            "motor_right": snap.motor_right,
            "escape_event_count": snap.escape_event_count,
            "escape_delta": snap.escape_delta,
            "cluster_rates": [round(float(x), 4) for x in snap.cluster_rates.tolist()],
            "latest_tick_us": snap.latest_tick_us,
            "p99_tick_us": snap.p99_tick_us,
            "missed_deadlines": snap.missed_deadlines,
            "free_heap_bytes": snap.free_heap_bytes,
            "n_neurons": snap.n_neurons,
            "n_edges": snap.n_edges,
            "model_sha256": snap.model_sha256,
        }
        self._fp.write(json.dumps(rec) + "\n")

    def stop(self) -> Optional[Path]:
        if self._fp:
            self._fp.close()
            self._fp = None
        return self.path
