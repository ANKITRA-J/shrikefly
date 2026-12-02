"""
reference/experiments.py
========================
Validation experiments matching Spec Sections 11.2 (Escape) and 11.3 (Heading):
  - Calibration vs held-out splits (configs/experiments/escape.yaml, heading.yaml)
  - Approaching vs receding/static/no-stimulus controls + LPLC2 direct stim positive control
  - Cue lock across multiple angles, darkness memory persistence (drift & confidence),
    angular velocity CW/CCW integration in darkness
  - Ablation experiments (LPLC2, GF, EPG, PEN, Delta7) & degree-preserving/shuffled negative controls
  - Parity against both FloatSNN, FixedPointSNN, and CppKernelSNN

Usage:
    .venv/bin/python -m reference.experiments --config configs/experiments/escape.yaml --profile float
    .venv/bin/python -m reference.experiments --config configs/experiments/heading.yaml --profile q8v16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.decoder import (
    ROLE_DELTA7,
    ROLE_EPG,
    ROLE_GF,
    ROLE_LPLC2,
    ROLE_PEN,
    decode_heading_pva,
)
from reference.fixed_snn import FixedPointSNN
from reference.float_snn import FloatSNN
from reference.model_format import CompiledModel, parse_sfly
from reference.sensory import (
    ABSENT_ANGLE_CDEG,
    SensoryInput,
    compute_looming_intensity,
    wrap_angle_cdeg,
    wrap_angle_deg,
)


def _make_engine(model: CompiledModel, profile: str, npz_path: Optional[Path] = None):
    if profile == "float":
        fw = None
        if npz_path and npz_path.exists():
            z = np.load(npz_path)
            if len(z["float_weights"]) == model.n_edges:
                fw = z["float_weights"]
        return FloatSNN(model, float_weights=fw)
    if profile == "cpp":
        from reference.cpp_kernel import CppKernelSNN
        return CppKernelSNN(model)
    return FixedPointSNN(model)


def run_escape_trial(
    engine,
    radius: float,
    initial_dist: float,
    speed: float,
    duration_ms: int,
    dt_ms: float = 1.0,
) -> dict:
    """Run one single looming/control object trajectory trial."""
    engine.reset()
    dist = float(initial_dist)
    prev_theta: Optional[float] = None
    first_gf_ms: Optional[float] = None
    gf_spikes = 0
    lplc_spikes = 0

    cmeta = engine.model.cluster_meta
    lplc_cids = [i for i, m in enumerate(cmeta) if m.role == ROLE_LPLC2]

    steps = int(round(duration_ms / dt_ms))
    for step_idx in range(steps):
        u16, prev_theta = compute_looming_intensity(radius, dist, prev_theta, dt_ms / 1000.0)
        tr = engine.step(SensoryInput(loom_u16=u16))
        if tr.escape_events_delta > 0:
            gf_spikes += tr.escape_events_delta
            if first_gf_ms is None:
                first_gf_ms = (step_idx + 1) * dt_ms
        if lplc_cids:
            lplc_spikes += int(sum(int(tr.cluster_counts[c]) for c in lplc_cids))
        dist = max(0.08, dist - speed * (dt_ms / 1000.0))

    return {
        "escaped": gf_spikes > 0,
        "gf_event_ticks": gf_spikes,
        "first_gf_ms": first_gf_ms,
        "lplc_spikes": lplc_spikes,
        "final_dist": round(dist, 3),
    }


def _shuffled_degree_preserving(model: CompiledModel, seed: int = 1234) -> CompiledModel:
    """Shuffle edge destination columns randomly to destroy biological ring/escape specificity."""
    rng = np.random.default_rng(seed)
    n = model.n_neurons
    shuffled_edges = []
    for u in range(n):
        s, e = int(model.row_ptr[u]), int(model.row_ptr[u + 1])
        deg = e - s
        if deg == 0:
            continue
        dsts = sorted(rng.choice([v for v in range(n) if v != u], size=min(deg, n - 1), replace=False).tolist())
        ws = model.weights[s : s + len(dsts)].copy()
        rng.shuffle(ws)
        for d, w in zip(dsts, ws):
            shuffled_edges.append((u, int(d), int(w)))
    rp = np.zeros(n + 1, dtype=np.uint32)
    for u, _, _ in shuffled_edges:
        rp[u + 1] += 1
    rp = np.cumsum(rp).astype(np.uint32)
    ci = np.array([d for _, d, _ in shuffled_edges], dtype=np.uint16)
    ww = np.array([w for _, _, w in shuffled_edges], dtype=np.int16)
    return CompiledModel(
        weight_bits=model.weight_bits,
        voltage_bits=model.voltage_bits,
        timestep_us=model.timestep_us,
        weight_unit=model.weight_unit,
        cluster_count=model.cluster_count,
        param_class_count=model.param_class_count,
        row_ptr=rp,
        col_idx=ci,
        weights=ww,
        cluster_ids=model.cluster_ids,
        param_class_ids=model.param_class_ids,
        param_records=model.param_records,
        sensory_ids=model.sensory_ids,
        sensory_table=model.sensory_table,
        group_masks=model.group_masks,
        cluster_meta=model.cluster_meta,
    )


def run_escape_suite(
    model: CompiledModel,
    exp_cfg: dict,
    profile: str,
    ablation_map: Dict[str, int],
    npz_path: Optional[Path] = None,
) -> dict:
    engine = _make_engine(model, profile, npz_path)
    results = {"profile": profile, "splits": {}, "controls": {}, "ablations": {}}

    try:
        for split in ("calibration", "held_out"):
            scfg = exp_cfg.get(split, {})
            app_res = []
            for t in scfg.get("approaching_trials", []):
                r = run_escape_trial(engine, t["radius"], t["initial_dist"], t["speed"], t["duration_ms"])
                r["name"] = t["name"]
                app_res.append(r)
            ctrl_res = []
            for t in scfg.get("controls", []):
                r = run_escape_trial(engine, t["radius"], t["initial_dist"], t["speed"], t["duration_ms"])
                r["name"] = t["name"]
                ctrl_res.append(r)
            det_rate = sum(1 for r in app_res if r["escaped"]) / max(1, len(app_res))
            fp_rate = sum(1 for r in ctrl_res if r["escaped"]) / max(1, len(ctrl_res))
            latencies = [r["first_gf_ms"] for r in app_res if r["first_gf_ms"] is not None]
            results["splits"][split] = {
                "detection_rate": det_rate,
                "false_positive_rate": fp_rate,
                "median_latency_ms": float(np.median(latencies)) if latencies else None,
                "approaching": app_res,
                "controls": ctrl_res,
            }

        # Direct LPLC2 stimulation positive control (step loom=65535 for 200ms)
        engine.reset()
        pos_escaped = False
        for _ in range(200):
            if engine.step(SensoryInput(loom_u16=65535)).escape_events_delta > 0:
                pos_escaped = True
                break
        results["controls"]["direct_lplc2_positive"] = pos_escaped

        # Shuffled negative control on fast looming
        shuf_model = _shuffled_degree_preserving(model)
        shuf_eng = _make_engine(shuf_model, "fixed" if profile == "cpp" else profile, None)
        t0 = exp_cfg["calibration"]["approaching_trials"][0]
        shuf_r = run_escape_trial(shuf_eng, t0["radius"], t0["initial_dist"], t0["speed"], t0["duration_ms"])
        results["controls"]["shuffled_fast_loom_escaped"] = shuf_r["escaped"]
        if hasattr(shuf_eng, "close"):
            shuf_eng.close()

        # Ablation controls (LPLC2, GF)
        for gname in exp_cfg.get("held_out", {}).get("ablations", ["LPLC2", "GF"]):
            if gname not in ablation_map:
                continue
            gid = ablation_map[gname]
            t_fast = exp_cfg["held_out"]["approaching_trials"][0]
            engine.reset()
            engine.ablate_group(gid)
            # Note: need reset NOT to clear ablation? Wait: reset() clears ablated mask, so ablate AFTER reset!
            # Wait: run_escape_trial calls reset(), so run custom loop after ablate_group!
            dist = float(t_fast["initial_dist"])
            prev_th = None
            gf_ev = 0
            for _ in range(t_fast["duration_ms"]):
                u16, prev_th = compute_looming_intensity(t_fast["radius"], dist, prev_th, 0.001)
                tr = engine.step(SensoryInput(loom_u16=u16))
                gf_ev += tr.escape_events_delta
                dist = max(0.08, dist - t_fast["speed"] * 0.001)
            results["ablations"][gname] = {"escaped": gf_ev > 0, "gf_events": gf_ev}
    finally:
        if hasattr(engine, "close"):
            engine.close()
    return results


def _circ_err_deg(a_cdeg: int, b_cdeg: int) -> float:
    return abs(wrap_angle_deg((a_cdeg - b_cdeg) / 100.0))


def run_heading_suite(
    model: CompiledModel,
    exp_cfg: dict,
    profile: str,
    ablation_map: Dict[str, int],
    npz_path: Optional[Path] = None,
) -> dict:
    engine = _make_engine(model, profile, npz_path)
    cmeta = model.cluster_meta
    epg_cids = [i for i, m in enumerate(cmeta) if m.role == ROLE_EPG]
    results = {"profile": profile, "splits": {}, "controls": {}, "ablations": {}}

    try:
        cue_ms = min(600, int(exp_cfg.get("cue_ms", 600)))
        dark_ms = min(1500, int(exp_cfg.get("darkness_ms", 1500)))
        rot_ms = min(600, int(exp_cfg.get("rotation_ms", 600)))

        for split in ("calibration", "held_out"):
            scfg = exp_cfg.get(split, {})
            cue_errs = []
            dark_drifts = []
            dark_valid_fracs = []
            dark_confs = []
            cue_trials = []
            for ang_deg in scfg.get("cue_angles_deg", [0.0]):
                ang_cdeg = wrap_angle_cdeg(int(round(ang_deg * 100.0)))
                engine.reset()
                for _ in range(cue_ms - 100):
                    engine.step(SensoryInput(landmark_cdeg=ang_cdeg))
                cue_win = np.sum(
                    [engine.step(SensoryInput(landmark_cdeg=ang_cdeg)).cluster_counts for _ in range(100)], axis=0
                )
                h_cue, conf_cue = decode_heading_pva(cue_win, cmeta)
                err_cue = _circ_err_deg(h_cue, ang_cdeg) if h_cue != ABSENT_ANGLE_CDEG else 180.0
                cue_errs.append(err_cue)

                # Darkness persistence across 100ms chunks
                valid_chunks = 0
                total_chunks = max(1, dark_ms // 100)
                first_dark_h = h_cue
                last_dark_h = ABSENT_ANGLE_CDEG
                d_confs = []
                for chk in range(total_chunks):
                    dw = np.sum(
                        [engine.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(100)],
                        axis=0,
                    )
                    dh, dc = decode_heading_pva(dw, cmeta)
                    d_confs.append(dc)
                    if dh != ABSENT_ANGLE_CDEG:
                        valid_chunks += 1
                        if chk == 0 and first_dark_h == ABSENT_ANGLE_CDEG:
                            first_dark_h = dh
                        last_dark_h = dh
                vf = valid_chunks / float(total_chunks)
                dark_valid_fracs.append(vf)
                dark_confs.append(float(np.mean(d_confs)))
                drift_deg = _circ_err_deg(last_dark_h, first_dark_h) if (last_dark_h != ABSENT_ANGLE_CDEG and first_dark_h != ABSENT_ANGLE_CDEG) else 180.0
                drift_rate = drift_deg / (dark_ms / 1000.0)
                dark_drifts.append(drift_rate)
                cue_trials.append({
                    "target_deg": ang_deg,
                    "cue_decoded_deg": None if h_cue == ABSENT_ANGLE_CDEG else round(h_cue / 100.0, 2),
                    "cue_conf": round(conf_cue, 3),
                    "cue_err_deg": round(err_cue, 2),
                    "dark_valid_frac": round(vf, 3),
                    "dark_mean_conf": round(float(np.mean(d_confs)), 3),
                    "dark_end_deg": None if last_dark_h == ABSENT_ANGLE_CDEG else round(last_dark_h / 100.0, 2),
                    "dark_drift_deg_s": round(drift_rate, 2),
                })

            # Angular integration in darkness
            rot_trials = []
            rot_errs = []
            for vel_deg_s in scfg.get("rotation_speeds_deg_s", [45.0, -45.0]):
                engine.reset()
                for _ in range(300):
                    engine.step(SensoryInput(landmark_cdeg=0))
                w0 = np.sum([engine.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(100)], axis=0)
                h0, _ = decode_heading_pva(w0, cmeta)
                vel_cdeg_s = int(round(vel_deg_s * 100.0))
                for _ in range(rot_ms):
                    engine.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG, angular_vel_cdeg_s=vel_cdeg_s))
                w1 = np.sum([engine.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(100)], axis=0)
                h1, c1 = decode_heading_pva(w1, cmeta)
                expected_deg = wrap_angle_deg(((0 if h0 == ABSENT_ANGLE_CDEG else h0 / 100.0) + vel_deg_s * (rot_ms / 1000.0)))
                actual_deg = None if h1 == ABSENT_ANGLE_CDEG else h1 / 100.0
                err_r = 180.0 if actual_deg is None else abs(wrap_angle_deg(actual_deg - expected_deg))
                rot_errs.append(err_r)
                rot_trials.append({
                    "vel_deg_s": vel_deg_s,
                    "start_deg": None if h0 == ABSENT_ANGLE_CDEG else round(h0 / 100.0, 2),
                    "expected_deg": round(expected_deg, 2),
                    "actual_deg": None if actual_deg is None else round(actual_deg, 2),
                    "conf": round(c1, 3),
                    "error_deg": round(err_r, 2),
                })

            results["splits"][split] = {
                "cue_mae_deg": round(float(np.mean(cue_errs)), 2),
                "dark_valid_frac": round(float(np.mean(dark_valid_fracs)), 3),
                "dark_mean_conf": round(float(np.mean(dark_confs)), 3),
                "dark_mean_drift_deg_s": round(float(np.mean(dark_drifts)), 2),
                "rotation_mae_deg": round(float(np.mean(rot_errs)), 2),
                "cue_trials": cue_trials,
                "rotation_trials": rot_trials,
            }

        # Ablation controls (EPG, PEN, Delta7)
        for gname in ("EPG", "PEN", "Delta7"):
            if gname not in ablation_map:
                continue
            gid = ablation_map[gname]
            engine.reset()
            engine.ablate_group(gid)
            for _ in range(250):
                engine.step(SensoryInput(landmark_cdeg=0))
            w_ab = np.sum([engine.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(200)], axis=0)
            h_ab, c_ab = decode_heading_pva(w_ab, cmeta)
            epg_spk = int(sum(int(w_ab[c]) for c in epg_cids))
            results["ablations"][gname] = {
                "heading_valid": h_ab != ABSENT_ANGLE_CDEG,
                "conf": round(c_ab, 3),
                "epg_spikes_200ms": epg_spk,
            }

        # Negative control: shuffled connectome
        shuf_m = _shuffled_degree_preserving(model)
        shuf_eng = _make_engine(shuf_m, "fixed" if profile == "cpp" else profile, None)
        for _ in range(300):
            shuf_eng.step(SensoryInput(landmark_cdeg=0))
        w_sh = np.sum([shuf_eng.step(SensoryInput(landmark_cdeg=ABSENT_ANGLE_CDEG)).cluster_counts for _ in range(300)], axis=0)
        h_sh, c_sh = decode_heading_pva(w_sh, cmeta)
        results["controls"]["shuffled_dark_valid"] = h_sh != ABSENT_ANGLE_CDEG
        results["controls"]["shuffled_dark_conf"] = round(c_sh, 3)
        if hasattr(shuf_eng, "close"):
            shuf_eng.close()
    finally:
        if hasattr(engine, "close"):
            engine.close()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ShrikeFly escape or heading validation suite")
    ap.add_argument("--config", required=True)
    ap.add_argument("--sfly", default="build/model_q8v16.sfly")
    ap.add_argument("--manifest", default="data/processed/manifest.json")
    ap.add_argument("--profile", choices=["float", "fixed", "cpp"], default="fixed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        exp_cfg = yaml.safe_load(f)
    with open(args.manifest) as f:
        manifest = json.load(f)

    model = parse_sfly(Path(args.sfly).read_bytes())
    npz_path = Path(args.manifest).parent / "float_model.npz"
    ablation_map = manifest.get("ablation_groups", {})

    if "escape" in exp_cfg["name"]:
        res = run_escape_suite(model, exp_cfg, args.profile, ablation_map, npz_path=npz_path)
    else:
        res = run_heading_suite(model, exp_cfg, args.profile, ablation_map, npz_path=npz_path)

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
