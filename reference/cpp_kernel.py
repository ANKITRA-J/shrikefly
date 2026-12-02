"""Host-compiled C++ kernel wrapper for bit-exact parity testing against FixedPointSNN."""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Optional

import numpy as np

from reference.decoder import decode_heading_pva
from reference.fixed_snn import StepTrace
from reference.model_format import CompiledModel, serialize_sfly
from reference.sensory import SensoryInput


def _default_lib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return Path(__file__).resolve().parent.parent / "build" / f"libshrikefly_host.{ext}"


def load_host_library(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path else _default_lib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Host C++ shared library not found at {path}. Build it via `make -C firmware/host_tests`."
        )
    lib = ctypes.CDLL(str(path))

    lib.sf_host_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.sf_host_create.restype = ctypes.c_void_p

    lib.sf_host_destroy.argtypes = [ctypes.c_void_p]
    lib.sf_host_destroy.restype = None

    lib.sf_host_reset.argtypes = [ctypes.c_void_p]
    lib.sf_host_reset.restype = None

    lib.sf_host_step.argtypes = [ctypes.c_void_p, ctypes.c_int16, ctypes.c_int16, ctypes.c_uint16, ctypes.c_int16]
    lib.sf_host_step.restype = ctypes.c_bool

    lib.sf_host_seed_spike.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sf_host_seed_spike.restype = None

    lib.sf_host_ablate_group.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.sf_host_ablate_group.restype = ctypes.c_bool

    lib.sf_host_restore_group.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.sf_host_restore_group.restype = ctypes.c_bool

    lib.sf_host_restore_all.argtypes = [ctypes.c_void_p]
    lib.sf_host_restore_all.restype = None

    lib.sf_host_clear_window_counts.argtypes = [ctypes.c_void_p]
    lib.sf_host_clear_window_counts.restype = None

    lib.sf_host_get_tick.argtypes = [ctypes.c_void_p]
    lib.sf_host_get_tick.restype = ctypes.c_uint32

    lib.sf_host_get_escape_count.argtypes = [ctypes.c_void_p]
    lib.sf_host_get_escape_count.restype = ctypes.c_uint32

    lib.sf_host_get_n_neurons.argtypes = [ctypes.c_void_p]
    lib.sf_host_get_n_neurons.restype = ctypes.c_uint32

    lib.sf_host_get_cluster_count.argtypes = [ctypes.c_void_p]
    lib.sf_host_get_cluster_count.restype = ctypes.c_uint16

    lib.sf_host_get_sha256.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sf_host_get_sha256.restype = None

    lib.sf_host_get_spikes.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sf_host_get_spikes.restype = None

    lib.sf_host_get_voltages_i32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.sf_host_get_voltages_i32.restype = None

    lib.sf_host_get_accum_i32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.sf_host_get_accum_i32.restype = None

    lib.sf_host_get_refractory_u8.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sf_host_get_refractory_u8.restype = None

    lib.sf_host_get_cluster_counts.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16)]
    lib.sf_host_get_cluster_counts.restype = None

    lib.sf_host_decode_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
    ]
    lib.sf_host_decode_step.restype = None

    lib.sf_host_build_metrics.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16,
        ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint8, ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sf_host_build_metrics.restype = ctypes.c_size_t

    lib.sf_host_encode_frame.argtypes = [
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
    ]
    lib.sf_host_encode_frame.restype = ctypes.c_size_t

    lib.sf_host_decode_stream.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sf_host_decode_stream.restype = ctypes.c_bool

    return lib


class CppKernelSNN:
    """Wrapper around firmware C++ kernel compiled natively for bit-exact parity testing."""

    def __init__(self, model: CompiledModel, lib_path: Optional[Path] = None):
        self.lib = load_host_library(lib_path)
        self.model = model
        sfly_bytes, self.expected_sha256 = serialize_sfly(model)
        err_buf = ctypes.create_string_buffer(256)
        self._handle = self.lib.sf_host_create(sfly_bytes, len(sfly_bytes), err_buf, 256)
        if not self._handle:
            raise RuntimeError(f"C++ sf_load_sfly_from_buffer failed: {err_buf.value.decode('utf-8', 'replace')}")
        self.n = int(self.lib.sf_host_get_n_neurons(self._handle))
        self.c = int(self.lib.sf_host_get_cluster_count(self._handle))
        self._last_escape_total = 0

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.sf_host_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    @property
    def sha256_hex(self) -> str:
        buf = np.zeros(32, dtype=np.uint8)
        self.lib.sf_host_get_sha256(self._handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return bytes(buf.tolist()).hex()

    @property
    def tick(self) -> int:
        return int(self.lib.sf_host_get_tick(self._handle))

    @property
    def escape_event_count(self) -> int:
        return int(self.lib.sf_host_get_escape_count(self._handle))

    @property
    def spikes_prev(self) -> np.ndarray:
        arr = np.zeros(self.n, dtype=np.uint8)
        self.lib.sf_host_get_spikes(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return arr

    @property
    def v(self) -> np.ndarray:
        arr = np.zeros(self.n, dtype=np.int32)
        self.lib.sf_host_get_voltages_i32(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        return arr

    @property
    def accum(self) -> np.ndarray:
        arr = np.zeros(self.n, dtype=np.int32)
        self.lib.sf_host_get_accum_i32(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        return arr

    @property
    def refractory(self) -> np.ndarray:
        arr = np.zeros(self.n, dtype=np.uint8)
        self.lib.sf_host_get_refractory_u8(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return arr

    def reset(self) -> None:
        self.lib.sf_host_reset(self._handle)
        self._last_escape_total = 0

    def seed_spikes(self, neuron_indices: np.ndarray) -> None:
        for idx in np.asarray(neuron_indices, dtype=np.uint32):
            self.lib.sf_host_seed_spike(self._handle, int(idx))

    def ablate_group(self, group_id: int) -> None:
        if not self.lib.sf_host_ablate_group(self._handle, int(group_id)):
            raise KeyError(f"Unknown group_id={group_id}")

    def restore_group(self, group_id: int) -> None:
        if not self.lib.sf_host_restore_group(self._handle, int(group_id)):
            raise KeyError(f"Unknown group_id={group_id}")

    def restore_all(self) -> None:
        self.lib.sf_host_restore_all(self._handle)

    def step(self, sensory: Optional[SensoryInput] = None) -> StepTrace:
        if sensory is None:
            sensory = SensoryInput()
        # Single-step semantics match FixedPointSNN: clear window counts each tick
        self.lib.sf_host_clear_window_counts(self._handle)
        ok = self.lib.sf_host_step(
            self._handle,
            int(sensory.landmark_cdeg),
            int(sensory.angular_vel_cdeg_s),
            int(sensory.loom_u16),
            int(sensory.goal_cdeg),
        )
        if not ok:
            raise RuntimeError("C++ sf_sim_step returned false")

        counts = np.zeros(self.c, dtype=np.uint16)
        self.lib.sf_host_get_cluster_counts(
            self._handle, counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        )
        h = ctypes.c_int16(0)
        ml = ctypes.c_int16(0)
        mr = ctypes.c_int16(0)
        self.lib.sf_host_decode_step(self._handle, ctypes.byref(h), ctypes.byref(ml), ctypes.byref(mr))
        _, conf = (0, 0.0)
        if self.model.cluster_meta:
            _, conf = decode_heading_pva(counts, self.model.cluster_meta)

        esc_total = self.escape_event_count
        esc_delta = esc_total - self._last_escape_total
        self._last_escape_total = esc_total

        return StepTrace(
            tick=self.tick,
            spikes=self.spikes_prev,
            cluster_counts=counts.astype(np.int32),
            escape_events_delta=esc_delta,
            heading_cdeg=int(h.value),
            heading_conf=conf,
            motor_left=int(ml.value),
            motor_right=int(mr.value),
        )
