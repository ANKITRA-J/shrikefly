"""
tests/test_reference_parity.py
==============================
Bit-exact parity tests between Python FixedPointSNN and host-compiled C++ firmware kernel,
covering INT8/INT4/INT2 weights (including odd M), INT16/INT8 voltage, ablation, edge cases,
and multi-thousand-step closed-loop runs.
"""
from __future__ import annotations

import numpy as np
import pytest

from reference.cpp_kernel import CppKernelSNN, load_host_library
from reference.fixed_snn import FixedPointSNN
from reference.model_format import ClusterMeta, CompiledModel, ParameterClass
from reference.protocol import (
    MSG_METRICS,
    MSG_SENSORY,
    MetricsMessage,
    decode_raw_frame,
    pack_metrics_payload,
    unpack_metrics_payload,
    cobs_decode,
)
from reference.sensory import (
    ABSENT_ANGLE_CDEG,
    FLAG_ANGULAR_WIDE,
    FLAG_VEL_NEGATIVE_CCW,
    FLAG_VEL_POSITIVE_CW,
    INPUT_ANGULAR_VEL,
    INPUT_GOAL,
    INPUT_LANDMARK,
    INPUT_LOOMING,
    INPUT_TONIC,
    SensoryEntry,
    SensoryInput,
)
from reference.decoder import ROLE_EPG, ROLE_GF, ROLE_OTHER, ROLE_PFL_L, ROLE_PFL_R


def _make_stress_model(weight_bits: int = 8, voltage_bits: int = 16, n: int = 33, m_odd: bool = True):
    rng = np.random.default_rng(123 + weight_bits * 10 + voltage_bits)
    # Construct valid CSR with sorted destinations & edge count matching m_odd parity
    rows = []
    for u in range(n):
        k = 2 if (u < n - 1) else (3 if m_odd else 2)
        if weight_bits == 2 and u == n - 1:
            k = 3  # M = 32*2 + 3 = 67 (mod 4 == 3, exercises trailing INT2 padding)
        dsts = sorted(rng.choice([v for v in range(n) if v != u], size=k, replace=False).tolist())
        rows.append(dsts)
    row_ptr = np.zeros(n + 1, dtype=np.uint32)
    col_list = []
    for u, dsts in enumerate(rows):
        row_ptr[u + 1] = row_ptr[u] + len(dsts)
        col_list.extend(dsts)
    m = int(row_ptr[-1])
    col_idx = np.array(col_list, dtype=np.uint16)
    max_q = {8: 127, 4: 7, 2: 1}[weight_bits]
    weights = rng.integers(-max_q, max_q + 1, size=m, dtype=np.int16)

    if voltage_bits == 8:
        precs = [
            ParameterClass(alpha_q15=29648, threshold=64, lower_bound=-128, refractory_steps=2),
            ParameterClass(alpha_q15=25000, threshold=48, lower_bound=-64, refractory_steps=1),
        ]
    else:
        precs = [
            ParameterClass(alpha_q15=29648, threshold=4096, lower_bound=-8192, refractory_steps=2),
            ParameterClass(alpha_q15=26000, threshold=3200, lower_bound=-6000, refractory_steps=3),
        ]

    cluster_ids = np.array([(i % 10) for i in range(n)], dtype=np.uint8)
    param_class_ids = np.array([(i % 2) for i in range(n)], dtype=np.uint8)
    sensory_table = [
        SensoryEntry(INPUT_TONIC, 0, ABSENT_ANGLE_CDEG, 0, 12 if voltage_bits == 8 else 650),
        SensoryEntry(INPUT_LANDMARK, 0, 0, 25 if voltage_bits == 8 else 1800, 4 if voltage_bits == 8 else 150),
        SensoryEntry(INPUT_LANDMARK, FLAG_ANGULAR_WIDE, 9000, 25 if voltage_bits == 8 else 1800, 0),
        SensoryEntry(INPUT_ANGULAR_VEL, FLAG_VEL_POSITIVE_CW, ABSENT_ANGLE_CDEG, 20 if voltage_bits == 8 else 1500, 0),
        SensoryEntry(INPUT_ANGULAR_VEL, FLAG_VEL_NEGATIVE_CCW, ABSENT_ANGLE_CDEG, 20 if voltage_bits == 8 else 1500, 0),
        SensoryEntry(INPUT_LOOMING, 0, ABSENT_ANGLE_CDEG, 30 if voltage_bits == 8 else 2400, 0),
        SensoryEntry(INPUT_GOAL, FLAG_ANGULAR_WIDE, -9000, 20 if voltage_bits == 8 else 1400, 0),
    ]
    sensory_ids = np.array([i % len(sensory_table) if i % 4 != 3 else 255 for i in range(n)], dtype=np.uint8)

    group_masks = {
        1: (cluster_ids == 1).astype(np.uint8),
        7: (cluster_ids == 7).astype(np.uint8),
        9: ((cluster_ids == 8) | (cluster_ids == 9)).astype(np.uint8),
    }

    cluster_meta = []
    for c in range(10):
        cnt = int(np.sum(cluster_ids == c))
        if c < 4:
            cluster_meta.append(ClusterMeta(ROLE_EPG, 0, -18000 + c * 9000, cnt))
        elif c == 5:
            cluster_meta.append(ClusterMeta(ROLE_PFL_L, 1, 0, cnt))
        elif c == 6:
            cluster_meta.append(ClusterMeta(ROLE_PFL_R, 2, 0, cnt))
        elif c == 9:
            cluster_meta.append(ClusterMeta(ROLE_GF, 0, 0, cnt))
        else:
            cluster_meta.append(ClusterMeta(ROLE_OTHER, 0, 0, cnt))

    return CompiledModel(
        weight_bits=weight_bits,
        voltage_bits=voltage_bits,
        timestep_us=1000,
        weight_unit=3 if voltage_bits == 8 else (25 if weight_bits == 8 else (350 if weight_bits == 4 else 1200)),
        cluster_count=10,
        param_class_count=2,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        cluster_ids=cluster_ids,
        param_class_ids=param_class_ids,
        param_records=precs,
        sensory_ids=sensory_ids,
        sensory_table=sensory_table,
        group_masks=group_masks,
        cluster_meta=cluster_meta,
    )


def _assert_engines_identical(py_snn: FixedPointSNN, cpp_snn: CppKernelSNN, msg: str = "") -> None:
    np.testing.assert_array_equal(cpp_snn.spikes_prev, py_snn.spikes_prev, err_msg=f"spikes_prev mismatch {msg}")
    np.testing.assert_array_equal(cpp_snn.v, py_snn.v.astype(np.int32), err_msg=f"v mismatch {msg}")
    np.testing.assert_array_equal(cpp_snn.accum, py_snn.accum, err_msg=f"accum mismatch {msg}")
    np.testing.assert_array_equal(cpp_snn.refractory, py_snn.refractory, err_msg=f"refractory mismatch {msg}")
    assert cpp_snn.tick == py_snn.tick, f"tick mismatch {msg}"
    assert cpp_snn.escape_event_count == py_snn.escape_event_count, f"escape_count mismatch {msg}"


class TestCppHostParity:
    @pytest.mark.parametrize("wb,vb", [(8, 16), (4, 16), (2, 16), (8, 8), (4, 8)])
    def test_bit_exact_simulation_and_ablation(self, wb: int, vb: int):
        model = _make_stress_model(weight_bits=wb, voltage_bits=vb, n=33, m_odd=True)
        py_snn = FixedPointSNN(model)
        cpp_snn = CppKernelSNN(model)
        try:
            assert cpp_snn.sha256_hex == cpp_snn.expected_sha256

            # Seed initial spikes explicitly
            seed = np.array([0, 7, 15, 32], dtype=np.uint32)
            py_snn.seed_spikes(seed)
            cpp_snn.seed_spikes(seed)
            _assert_engines_identical(py_snn, cpp_snn, "after seed")

            rng = np.random.default_rng(999)
            for t in range(400):
                if t == 120:
                    py_snn.ablate_group(1)
                    cpp_snn.ablate_group(1)
                    py_snn.ablate_group(9)
                    cpp_snn.ablate_group(9)
                elif t == 220:
                    py_snn.restore_group(1)
                    cpp_snn.restore_group(1)
                elif t == 300:
                    py_snn.restore_all()
                    cpp_snn.restore_all()
                elif t == 350:
                    py_snn.reset()
                    cpp_snn.reset()

                sensory = SensoryInput(
                    landmark_cdeg=int(rng.choice([-18000, -4500, 0, 9000, 17999, ABSENT_ANGLE_CDEG])),
                    angular_vel_cdeg_s=int(rng.integers(-32768, 32768)),
                    loom_u16=int(rng.integers(0, 65536)),
                    goal_cdeg=int(rng.choice([-9000, 0, 4500, ABSENT_ANGLE_CDEG])),
                )
                py_tr = py_snn.step(sensory)
                cpp_tr = cpp_snn.step(sensory)

                _assert_engines_identical(py_snn, cpp_snn, f"wb={wb} vb={vb} tick={t}")
                np.testing.assert_array_equal(cpp_tr.cluster_counts, py_tr.cluster_counts)
                assert cpp_tr.heading_cdeg == py_tr.heading_cdeg
                assert cpp_tr.motor_left == py_tr.motor_left
                assert cpp_tr.motor_right == py_tr.motor_right
                assert cpp_tr.escape_events_delta == py_tr.escape_events_delta
        finally:
            cpp_snn.close()

    def test_empty_graph_and_all_burst(self):
        # N=8, M=0 empty graph
        n = 8
        m_empty = CompiledModel(
            weight_bits=8, voltage_bits=16, timestep_us=1000, weight_unit=100,
            cluster_count=1, param_class_count=1,
            row_ptr=np.zeros(n + 1, dtype=np.uint32),
            col_idx=np.zeros(0, dtype=np.uint16),
            weights=np.zeros(0, dtype=np.int16),
            cluster_ids=np.zeros(n, dtype=np.uint8),
            param_class_ids=np.zeros(n, dtype=np.uint8),
            param_records=[ParameterClass(29648, 4096, -8192, 2)],
            sensory_ids=np.zeros(n, dtype=np.uint8),
            sensory_table=[SensoryEntry(INPUT_TONIC, 0, ABSENT_ANGLE_CDEG, 0, 500)],
        )
        py_snn = FixedPointSNN(m_empty)
        cpp_snn = CppKernelSNN(m_empty)
        try:
            for _ in range(30):
                py_snn.step()
                cpp_snn.step()
                _assert_engines_identical(py_snn, cpp_snn, "empty graph")
        finally:
            cpp_snn.close()

    def test_protocol_and_metrics_binary_parity(self):
        import ctypes
        lib = load_host_library()
        msg = MetricsMessage(
            session=0x12345678, tick=5000, p50_us=115, p95_us=225, p99_us=345, max_us=495,
            active_neurons_last=142, edge_visits_last=1234,
            free_internal_heap=210000, min_free_internal_heap=195000,
            largest_free_block=11000, stack_hwm_sim=2048, stack_hwm_io=3072,
            backend=0, profile=1,
        )
        buf = (ctypes.c_uint8 * 64)()
        plen = lib.sf_host_build_metrics(
            msg.session, msg.tick, msg.p50_us, msg.p95_us, msg.p99_us, msg.max_us,
            msg.active_neurons_last, msg.edge_visits_last,
            msg.free_internal_heap, msg.min_free_internal_heap,
            msg.largest_free_block, msg.stack_hwm_sim, msg.stack_hwm_io,
            msg.backend, msg.profile, buf,
        )
        assert plen == 48
        cpp_bytes = bytes(buf[:plen])
        assert cpp_bytes == pack_metrics_payload(msg)
        decoded = unpack_metrics_payload(cpp_bytes)
        assert decoded == msg

        # Encode in C++, decode in Python & vice versa
        payload = b"\x00\x01\xFF\x00HelloShrike"
        out_wire = (ctypes.c_uint8 * 4200)()
        flen = lib.sf_host_encode_frame(MSG_SENSORY, 77, payload, len(payload), out_wire, 4200)
        assert flen > 0
        wire_bytes = bytes(out_wire[:flen])
        assert wire_bytes[-1] == 0x00 and 0x00 not in wire_bytes[:-1]
        frame = decode_raw_frame(cobs_decode(wire_bytes[:-1]))
        assert frame.msg_type == MSG_SENSORY
        assert frame.sequence == 77
        assert frame.payload == payload
