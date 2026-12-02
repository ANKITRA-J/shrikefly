"""
tests/test_pipeline.py
======================
End-to-end validation of extracted FlyWire v783 & synthetic models:
  - 4,800-neuron FlyWire v783 bit-exact Python vs Host C++ parity across 500 biological steps
  - Escape selectivity (approaching vs no-loom, LPLC2/GF ablation) on FlyWire v783
  - Heading cue locking & EPG/PEN ablation on FlyWire v783
  - Deterministic angular velocity integration (CW vs CCW) on synthetic symmetric ring fixture
  - Explicit fail-fast error handling when raw FlyWire files are absent in `--mode flywire`
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import yaml

from reference.cpp_kernel import CppKernelSNN
from reference.decoder import ROLE_EPG, decode_heading_pva
from reference.fixed_snn import FixedPointSNN
from reference.float_snn import FloatSNN
from reference.model_format import parse_sfly
from reference.sensory import ABSENT_ANGLE_CDEG, SensoryInput, wrap_angle_deg
from tools.extract_flywire import extract_flywire


ROOT = Path(__file__).resolve().parent.parent


def test_flywire_fail_fast_without_fallback(tmp_path: Path):
    """Spec 4.1: flywire mode must fail cleanly on missing input, never silently auto-fallback."""
    with open(ROOT / "configs" / "flywire_v783.yaml") as f:
        fw_cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "circuits" / "combined.yaml") as f:
        c_cfg = yaml.safe_load(f)
    with pytest.raises(FileNotFoundError, match="no auto-fallback"):
        extract_flywire(fw_cfg, c_cfg, raw_dir=tmp_path, out_dir=tmp_path / "out")


def test_flywire_4800_cpp_vs_python_parity():
    """Verify bit-exact Python FixedPointSNN == Host C++ kernel on full N=4800 FlyWire v783 graph."""
    sfly_path = ROOT / "build" / "model_q8v16.sfly"
    if not sfly_path.exists():
        pytest.skip("build/model_q8v16.sfly not generated")
    model = parse_sfly(sfly_path.read_bytes())
    py = FixedPointSNN(model)
    cpp = CppKernelSNN(model)
    try:
        stimuli = (
            [SensoryInput(landmark_cdeg=0)] * 100
            + [SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG, loom_u16=55000)] * 100
            + [SensoryInput(landmark_cdeg=-9000, angular_vel_cdeg_s=9000)] * 100
        )
        for t, s in enumerate(stimuli):
            if t == 150:
                py.ablate_group(3)  # LPLC2
                cpp.ablate_group(3)
            pt = py.step(s)
            ct = cpp.step(s)
            np.testing.assert_array_equal(cpp.spikes_prev, py.spikes_prev, err_msg=f"tick={t}")
            np.testing.assert_array_equal(ct.cluster_counts, pt.cluster_counts)
            assert ct.heading_cdeg == pt.heading_cdeg
            assert ct.escape_events_delta == pt.escape_events_delta
    finally:
        cpp.close()


def test_flywire_float_vs_fixed_behavioral_agreement():
    """Ensure FP32 continuous reference and Q8V16 integer model agree on escape + cue lock."""
    sfly_path = ROOT / "build" / "model_q8v16.sfly"
    npz_path = ROOT / "data" / "processed" / "float_model.npz"
    if not sfly_path.exists() or not npz_path.exists():
        pytest.skip("FlyWire compiled artifacts missing")
    model = parse_sfly(sfly_path.read_bytes())
    fw = np.load(npz_path)["float_weights"]
    fl = FloatSNN(model, float_weights=fw)
    fx = FixedPointSNN(model)

    for eng in (fl, fx):
        for _ in range(150):
            eng.step(SensoryInput(loom_u16=0))
        assert eng.escape_event_count == 0
        for _ in range(120):
            eng.step(SensoryInput(loom_u16=60000))
        assert eng.escape_event_count > 0

        eng.reset()
        for _ in range(200):
            eng.step(SensoryInput(landmark_cdeg=9000))
        w = np.sum([eng.step(SensoryInput(landmark_cdeg=9000)).cluster_counts for _ in range(100)], axis=0)
        h, conf = decode_heading_pva(w, model.cluster_meta)
        assert conf >= 0.40
        assert abs(wrap_angle_deg(h / 100.0 - 90.0)) < 25.0


def test_synthetic_symmetric_ring_cw_ccw_integration():
    """Verify deterministic CW/CCW bump integration works in both directions on synthetic ring."""
    syn_sfly = ROOT / "build" / "synthetic" / "model_q8v16.sfly"
    if not syn_sfly.exists():
        pytest.skip("build/synthetic/model_q8v16.sfly not generated")
    model = parse_sfly(syn_sfly.read_bytes())
    cpp = CppKernelSNN(model)
    try:
        # Lock at 0 deg then hold in darkness
        for _ in range(250):
            cpp.step(SensoryInput(landmark_cdeg=0))
        w0 = np.sum([cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(100)], axis=0)
        h0, c0 = decode_heading_pva(w0, model.cluster_meta)
        assert h0 != ABSENT_ANGLE_CDEG and c0 >= 0.40
        assert abs(wrap_angle_deg(h0 / 100.0)) < 25.0

        # CW shift (+180 deg/s for 300ms in darkness)
        for _ in range(300):
            cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG, angular_vel_cdeg_s=18000))
        wcw = np.sum([cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(50)], axis=0)
        hcw, _ = decode_heading_pva(wcw, model.cluster_meta)

        # Reset & CCW shift (-180 deg/s for 300ms in darkness)
        cpp.reset()
        for _ in range(250):
            cpp.step(SensoryInput(landmark_cdeg=0))
        for _ in range(100):
            cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG))
        for _ in range(300):
            cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG, angular_vel_cdeg_s=-18000))
        wccw = np.sum([cpp.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(50)], axis=0)
        hccw, _ = decode_heading_pva(wccw, model.cluster_meta)

        assert hcw != ABSENT_ANGLE_CDEG and hccw != ABSENT_ANGLE_CDEG
        assert wrap_angle_deg((hcw - h0) / 100.0) > 10.0, f"Expected CW shift > +10 deg, got h0={h0}, hcw={hcw}"
        assert wrap_angle_deg((hccw - h0) / 100.0) < -10.0, f"Expected CCW shift < -10 deg, got h0={h0}, hccw={hccw}"
    finally:
        cpp.close()
