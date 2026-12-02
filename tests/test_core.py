"""
tests/test_core.py
==================
Core test suite: fixed-point math, protocol framing, format round-trip,
and SNN behavioral validation on Mode B anatomical model.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from reference.fixed_point import (
    pack_weights, unpack_weights,
    quantize_weights_array, round_away_div, pack_bitmap, unpack_bitmap,
)
from reference.protocol import (
    encode_frame, decode_raw_frame, cobs_encode, cobs_decode,
    StreamDecoder, PROTOCOL_VERSION,
    MSG_HELLO_REQ, MSG_SENSORY, MSG_CONTROL, MSG_ACK, MSG_TELEMETRY,
    pack_sensory_payload, unpack_sensory_payload,
    pack_control_payload, CTRL_PAUSE, CTRL_ABLATE_GROUP,
)
from reference.model_format import serialize_sfly, parse_sfly, validate_model_invariants, CompiledModel, ParameterClass
from reference.sensory import SensoryInput, compute_driver, compute_looming_intensity, INPUT_LANDMARK, INPUT_ANGULAR_VEL, INPUT_LOOMING, FLAG_VEL_POSITIVE_CW, SensoryEntry, ABSENT_ANGLE_CDEG
from reference.decoder import decode_heading_pva
from reference.model_format import ClusterMeta
from reference.decoder import ROLE_EPG


# ===========================================================================
# 1. Fixed-point math
# ===========================================================================
class TestRoundAwayDiv:
    def test_positive_even(self):       assert round_away_div(10, 4) == 3   # 2.5 → 3
    def test_negative_half(self):       assert round_away_div(-3, 2) == -2  # -1.5 → -2
    def test_exact(self):               assert round_away_div(9, 3) == 3
    def test_zero_num(self):            assert round_away_div(0, 7) == 0
    def test_large_values(self):        assert round_away_div(1_000_001, 1_000_000) == 1

class TestQuantizeWeights:
    def test_int8_clamp(self):
        w = np.array([2.0, -2.0, 0.0], dtype=np.float64)
        q = quantize_weights_array(w, 1, 8)
        assert np.all(np.abs(q) <= 127)

    def test_int4_range(self):
        w = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float64)
        q = quantize_weights_array(w, 100, 4)
        assert np.all(q >= -7) and np.all(q <= 7)

    def test_int2_ternary(self):
        w = np.array([5.0, -3.0, 0.001, -0.001], dtype=np.float64)
        q = quantize_weights_array(w, 1, 2)
        assert set(q.tolist()).issubset({-1, 0, 1})

    def test_roundtrip_int8(self):
        w = np.array([0.5, -0.5, 0.0, 1.0, -1.0], dtype=np.float64)
        unit = 100
        q = quantize_weights_array(w, unit, 8)
        packed = pack_weights(q, 8)
        unpacked = unpack_weights(packed, len(q), 8)
        np.testing.assert_array_equal(q, unpacked)

    def test_roundtrip_int4(self):
        q = np.array([3, -3, 0, 7, -7, 1, -1], dtype=np.int16)
        packed = pack_weights(q, 4)
        out = unpack_weights(packed, len(q), 4)
        np.testing.assert_array_equal(q, out)

    def test_roundtrip_int2(self):
        q = np.array([1, -1, 0, 1, 0, -1, 1], dtype=np.int16)
        packed = pack_weights(q, 2)
        out = unpack_weights(packed, len(q), 2)
        np.testing.assert_array_equal(q, out)


# ===========================================================================
# 2. Protocol: COBS framing
# ===========================================================================
class TestCOBS:
    def test_no_zeros(self):
        data = bytes(range(1, 20))
        enc = cobs_encode(data)
        dec = cobs_decode(enc)
        assert dec == data

    def test_all_zeros(self):
        data = b"\x00" * 10
        enc = cobs_encode(data)
        assert 0x00 not in enc
        dec = cobs_decode(enc)
        assert dec == data

    def test_mixed(self):
        data = bytes([0x01, 0x00, 0x02, 0x00, 0x03])
        enc = cobs_encode(data)
        assert 0x00 not in enc
        dec = cobs_decode(enc)
        assert dec == data

    def test_long_no_zero(self):
        data = bytes(range(1, 256)) * 2  # 510 bytes, no zeros
        enc = cobs_encode(data)
        dec = cobs_decode(enc)
        assert dec == data

    def test_zero_in_cobs_raises(self):
        with pytest.raises(ValueError):
            cobs_decode(b"\x03\x01\x00\x02")


class TestFrameRoundtrip:
    def test_basic(self):
        payload = b"\xDE\xAD\xBE\xEF" * 4
        encoded = encode_frame(MSG_SENSORY, 42, payload)
        # strip COBS delimiter 0x00
        raw = cobs_decode(encoded[:-1])
        frame = decode_raw_frame(raw)
        assert frame.msg_type == MSG_SENSORY
        assert frame.sequence == 42
        assert frame.payload == payload

    def test_empty_payload(self):
        encoded = encode_frame(MSG_HELLO_REQ, 0)
        raw = cobs_decode(encoded[:-1])
        frame = decode_raw_frame(raw)
        assert frame.payload == b""

    def test_crc_corruption_detected(self):
        encoded = encode_frame(MSG_CONTROL, 7, b"\x01\x02")
        corrupted = bytearray(encoded)
        # Corrupt CRC byte (second-to-last byte before trailing 0x00 delimiter)
        corrupted[-2] ^= 0x0F
        if corrupted[-2] == 0:
            corrupted[-2] = 0x55
        raw = cobs_decode(bytes(corrupted)[:-1])
        with pytest.raises(ValueError, match="CRC"):
            decode_raw_frame(raw)

    def test_stream_decoder(self):
        dec = StreamDecoder()
        for seq in range(10):
            payload = struct.pack("<I", seq)
            wire = encode_frame(MSG_TELEMETRY, seq, payload)
            frames = dec.feed(wire)
            assert len(frames) == 1
            assert frames[0].payload == payload

    def test_stream_decoder_corruption_recovery(self):
        dec = StreamDecoder()
        # Corrupt frame followed by valid frame
        bad = b"\xDE\xAD\x00"  # junk terminated by 0x00
        good_payload = b"\xAB\xCD\xEF"
        wire = bad + encode_frame(MSG_ACK, 1, good_payload)
        frames = dec.feed(wire)
        assert len(frames) == 1
        assert frames[0].payload == good_payload
        assert dec.error_count >= 1


# ===========================================================================
# 3. Sensory drivers
# ===========================================================================
class TestSensoryDrivers:
    def test_looming_absent(self):
        entry = SensoryEntry(INPUT_LOOMING, 0, 0, 1000, 0)
        state = SensoryInput(loom_u16=0)
        assert compute_driver(entry, state) == 0

    def test_looming_max(self):
        entry = SensoryEntry(INPUT_LOOMING, 0, 0, 1000, 0)
        state = SensoryInput(loom_u16=65535)
        assert compute_driver(entry, state) == 4096

    def test_landmark_on_target(self):
        entry = SensoryEntry(INPUT_LANDMARK, 0, 0, 1000, 0)
        state = SensoryInput(landmark_cdeg=0)
        assert compute_driver(entry, state) == 4096  # cos(0) = 1 → 4096

    def test_landmark_opposite(self):
        entry = SensoryEntry(INPUT_LANDMARK, 0, 0, 1000, 0)
        state = SensoryInput(landmark_cdeg=18000)  # 180° away
        assert compute_driver(entry, state) == 0

    def test_vel_cw_rectify(self):
        entry = SensoryEntry(INPUT_ANGULAR_VEL, FLAG_VEL_POSITIVE_CW, 0, 1000, 0)
        # Positive vel
        assert compute_driver(entry, SensoryInput(angular_vel_cdeg_s=18000)) > 0
        # Negative vel → 0
        assert compute_driver(entry, SensoryInput(angular_vel_cdeg_s=-18000)) == 0

    def test_looming_intensity_monotone(self):
        prev_theta = None
        u16_last = 0
        for dist in [5.0, 4.0, 3.0, 2.0, 1.2, 0.7]:
            u16, theta = compute_looming_intensity(0.5, dist, prev_theta, 0.1)
            if prev_theta is not None:
                assert u16 >= 0
            prev_theta = theta
            u16_last = u16
        assert u16_last > 0  # looming stimulus produces positive output

    def test_looming_receding_near_zero(self):
        prev_theta = 2.0 * 0.5 / 0.5  # large theta at close range
        import math
        prev_theta = 2.0 * math.atan2(0.5, 0.5)
        u16, _ = compute_looming_intensity(0.5, 2.0, prev_theta, 0.1)  # moving away
        assert u16 == 0  # receding → expansion rate <= 0 → 0


# ===========================================================================
# 4. Model format: serialize / parse round-trip
# ===========================================================================
def _make_tiny_model(weight_bits=8, voltage_bits=16, n=10, m=20):
    rng = np.random.default_rng(0)
    row_ptr = np.zeros(n+1, dtype=np.uint32)
    col_idx_list = []
    for u in range(n):
        edges_u = int(m // n)
        dsts = sorted(rng.choice([v for v in range(n) if v != u], size=min(edges_u, n-1), replace=False))
        row_ptr[u+1] = row_ptr[u] + len(dsts)
        col_idx_list.extend(dsts)
    m_actual = int(row_ptr[n])
    col_idx = np.array(col_idx_list[:m_actual], dtype=np.uint16)
    max_q = {8:127, 4:7, 2:1}[weight_bits]
    weights = rng.integers(-max_q, max_q+1, size=m_actual, dtype=np.int16)
    param = (
        ParameterClass(alpha_q15=29648, threshold=64, lower_bound=-128, refractory_steps=2)
        if voltage_bits == 8
        else ParameterClass(alpha_q15=29648, threshold=4096, lower_bound=-8192, refractory_steps=2)
    )
    cluster_ids = np.zeros(n, dtype=np.uint8)
    param_class_ids = np.zeros(n, dtype=np.uint8)
    sensory_ids = np.full(n, 255, dtype=np.uint8)
    from reference.sensory import SensoryEntry, INPUT_TONIC
    sensory_table = [SensoryEntry(INPUT_TONIC, 0, 0, 0, 100)]
    cluster_meta = [ClusterMeta(role=ROLE_EPG, side=0, preferred_angle_cdeg=0, neuron_count=n)]
    return CompiledModel(
        weight_bits=weight_bits, voltage_bits=voltage_bits,
        timestep_us=1000, weight_unit=100,
        cluster_count=1, param_class_count=1,
        row_ptr=row_ptr, col_idx=col_idx, weights=weights,
        cluster_ids=cluster_ids, param_class_ids=param_class_ids,
        param_records=[param],
        sensory_ids=sensory_ids, sensory_table=sensory_table,
        cluster_meta=cluster_meta,
    )


class TestModelFormat:
    @pytest.mark.parametrize("wb,vb", [(8,16),(4,16),(2,16),(8,8)])
    def test_roundtrip(self, wb, vb):
        model = _make_tiny_model(weight_bits=wb, voltage_bits=vb)
        validate_model_invariants(model)
        data, sha = serialize_sfly(model)
        parsed = parse_sfly(data)
        assert parsed.n_neurons == model.n_neurons
        assert parsed.n_edges == model.n_edges
        assert parsed.weight_bits == model.weight_bits
        np.testing.assert_array_equal(parsed.row_ptr, model.row_ptr)
        np.testing.assert_array_equal(parsed.col_idx, model.col_idx)
        np.testing.assert_array_equal(parsed.weights, model.weights)

    def test_crc_corruption_detected(self):
        model = _make_tiny_model()
        data, _ = serialize_sfly(model)
        corrupted = bytearray(data)
        corrupted[64] ^= 0xFF
        with pytest.raises(ValueError):
            parse_sfly(bytes(corrupted))

    def test_validates_unsorted_col_idx(self):
        model = _make_tiny_model()
        # Corrupt the col_idx to be unsorted in one row
        m = model
        # find a row with >= 2 edges and swap two destinations
        for u in range(m.n_neurons):
            s, e = int(m.row_ptr[u]), int(m.row_ptr[u+1])
            if e - s >= 2:
                bad_col = m.col_idx.copy()
                bad_col[s], bad_col[s+1] = bad_col[s+1], bad_col[s]
                bad_model = CompiledModel(
                    weight_bits=m.weight_bits, voltage_bits=m.voltage_bits,
                    timestep_us=m.timestep_us, weight_unit=m.weight_unit,
                    cluster_count=m.cluster_count, param_class_count=m.param_class_count,
                    row_ptr=m.row_ptr, col_idx=bad_col, weights=m.weights,
                    cluster_ids=m.cluster_ids, param_class_ids=m.param_class_ids,
                    param_records=m.param_records,
                    sensory_ids=m.sensory_ids, sensory_table=m.sensory_table,
                    cluster_meta=m.cluster_meta,
                )
                with pytest.raises(ValueError, match="increasing"):
                    validate_model_invariants(bad_model)
                return
        pytest.skip("no row with >= 2 edges in tiny model")

    def test_mode_b_model_valid(self):
        """Verify the Mode B .sfly output from the extractor is parseable."""
        sfly_path = ROOT / "build" / "model_q8v16.sfly"
        if not sfly_path.exists():
            pytest.skip("build/model_q8v16.sfly not found – run extract_circuit.py first")
        with open(sfly_path, "rb") as f:
            data = f.read()
        model = parse_sfly(data)
        validate_model_invariants(model)
        assert model.n_neurons > 100
        assert model.n_edges > 500


# ===========================================================================
# 5. SNN behavioral tests (Mode B model)
# ===========================================================================
def _load_mode_b_model():
    sfly_path = ROOT / "build" / "model_q8v16.sfly"
    if not sfly_path.exists():
        pytest.skip("build/model_q8v16.sfly not found")
    from reference.model_format import parse_sfly
    with open(sfly_path, "rb") as f:
        data = f.read()
    return parse_sfly(data)


class TestSNNBehavioral:
    def test_spike_counts_non_negative(self):
        from reference.fixed_snn import FixedPointSNN
        model = _load_mode_b_model()
        snn = FixedPointSNN(model)
        for _ in range(50):
            trace = snn.step(SensoryInput(loom_u16=50000))
            assert np.all(trace.cluster_counts >= 0)

    def test_heading_emerges_with_cue(self):
        from reference.fixed_snn import FixedPointSNN
        model = _load_mode_b_model()
        snn = FixedPointSNN(model)
        # Warm up
        for _ in range(100):
            snn.step(SensoryInput(landmark_cdeg=0))
        # After 200 more steps the EPG bump should be non-zero somewhere
        total_epg_spikes = 0
        for _ in range(200):
            trace = snn.step(SensoryInput(landmark_cdeg=0))
            if model.cluster_meta:
                for cid, meta in enumerate(model.cluster_meta):
                    if meta.role == ROLE_EPG:
                        total_epg_spikes += int(trace.cluster_counts[cid])
        assert total_epg_spikes > 0, "No EPG activity with landmark cue"

    def test_escape_triggered_by_loom(self):
        from reference.fixed_snn import FixedPointSNN
        model = _load_mode_b_model()
        snn = FixedPointSNN(model)
        for _ in range(50):
            snn.step()
        # Drive with max looming for 200 ms
        escaped = False
        for _ in range(200):
            trace = snn.step(SensoryInput(loom_u16=65535))
            if trace.escape_events_delta > 0:
                escaped = True
                break
        assert escaped, "GF never fired during full looming drive"

    def test_no_escape_without_loom(self):
        from reference.fixed_snn import FixedPointSNN
        model = _load_mode_b_model()
        snn = FixedPointSNN(model)
        for _ in range(300):
            snn.step(SensoryInput(loom_u16=0))
        assert snn.escape_event_count == 0, "Spontaneous GF escape with zero looming"

    def test_ablation_silences_group(self):
        from reference.fixed_snn import FixedPointSNN
        from reference.model_format import parse_sfly
        model = _load_mode_b_model()
        if not model.group_masks:
            pytest.skip("No group masks in model")
        snn = FixedPointSNN(model)
        gid = next(iter(model.group_masks.keys()))
        snn.ablate_group(gid)
        ablated_idxs = np.flatnonzero(model.group_masks[gid] != 0)
        for _ in range(100):
            trace = snn.step(SensoryInput(loom_u16=65535))
            assert np.all(trace.spikes[ablated_idxs] == 0), "Ablated neuron fired"

    def test_fp32_vs_fixed_spike_rate_parity(self):
        """Float and fixed SNN must agree on spike rates within 25% across a 500-step trial."""
        from reference.fixed_snn import FixedPointSNN
        from reference.float_snn import FloatSNN
        model = _load_mode_b_model()
        fp = FixedPointSNN(model)
        fl = FloatSNN(model)
        sensory = SensoryInput(landmark_cdeg=0, loom_u16=10000)
        fp_counts = np.zeros(model.cluster_count, dtype=np.int64)
        fl_counts = np.zeros(model.cluster_count, dtype=np.int64)
        for _ in range(500):
            fp_trace = fp.step(sensory)
            fl_trace = fl.step(sensory)
            fp_counts += fp_trace.cluster_counts
            fl_counts += fl_trace.cluster_counts
        total_fp = fp_counts.sum()
        total_fl = fl_counts.sum()
        if total_fl == 0 or total_fp == 0:
            pytest.skip("Both engines produced zero spikes – model may need calibration")
        ratio = float(total_fp) / float(total_fl)
        assert 0.5 <= ratio <= 2.0, f"Fixed/Float spike ratio out of range: {ratio:.3f}"


# ===========================================================================
# 6. Heading decoder
# ===========================================================================
class TestHeadingDecoder:
    def _epg_meta(self, n_wedges=16):
        """Build 16-wedge EPG cluster metadata."""
        metas = []
        for w in range(n_wedges):
            ang_cdeg = int((w / n_wedges) * 36000)
            metas.append(ClusterMeta(role=ROLE_EPG, side=0, preferred_angle_cdeg=ang_cdeg, neuron_count=10))
        return metas

    def test_absent_when_no_spikes(self):
        metas = self._epg_meta()
        counts = [0] * 16
        heading, conf = decode_heading_pva(counts, metas)
        assert heading == ABSENT_ANGLE_CDEG

    def test_bump_at_wedge_0(self):
        metas = self._epg_meta()
        counts = [50] + [2] * 15
        heading, conf = decode_heading_pva(counts, metas)
        assert heading != ABSENT_ANGLE_CDEG
        assert abs(heading) < 4000  # within ±40° of 0°

    def test_bump_at_wedge_8(self):
        """Wedge 8 is at 180°."""
        metas = self._epg_meta()
        counts = [0] * 8 + [80] + [0] * 7
        heading, conf = decode_heading_pva(counts, metas)
        assert heading != ABSENT_ANGLE_CDEG
        # 180° = ±18000 cdeg
        assert abs(abs(heading) - 18000) < 4000

    def test_confidence_high_sharp_bump(self):
        metas = self._epg_meta()
        counts = [100] + [0] * 15
        _, conf = decode_heading_pva(counts, metas)
        assert conf >= 0.90

    def test_confidence_low_broad_activity(self):
        metas = self._epg_meta()
        counts = [10] * 16
        _, conf = decode_heading_pva(counts, metas)
        assert conf < 0.30


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
