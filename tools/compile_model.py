"""
tools/compile_model.py
======================
Compile extracted intermediate connectome (neurons.parquet + edges_raw.parquet)
into float_model.npz, .sfly embedded binary image, and manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from reference.fixed_point import quantize_weights_array
from reference.model_format import (
    ClusterMeta,
    CompiledModel,
    ParameterClass,
    serialize_sfly,
    validate_model_invariants,
)
from reference.sensory import (
    ABSENT_ANGLE_CDEG,
    FLAG_VEL_NEGATIVE_CCW,
    FLAG_VEL_POSITIVE_CW,
    INPUT_ANGULAR_VEL,
    INPUT_LANDMARK,
    INPUT_LOOMING,
    INPUT_TONIC,
    SensoryEntry,
)

# Canonical ablation group IDs shared between manifest, UI, and ESP32 firmware
ABLATION_GROUPS: Dict[str, Tuple[int, set]] = {
    "EPG":    (0, {"EPG"}),
    "PEN":    (1, {"PEN1", "PEN2"}),
    "Delta7": (2, {"Delta7"}),
    "LPLC2":  (3, {"LPLC2", "LPLC1", "LC4"}),
    "GF":     (4, {"GF"}),
    "PFL":    (5, {"PFL1", "PFL2", "PFL3"}),
    "ER":     (6, {"ER"}),
}


def compile_from_processed(
    processed_dir: Path,
    profile_cfg: dict,
    out_sfly: Optional[Path] = None,
    min_syn: int = 10,
    preserve_core_min_syn: Optional[int] = 3,
    calibration_mode: str = "target_normalized",
    exc_target: float = 7.2,
    inh_target: float = 6.5,
    tonic_cx_frac: float = 0.091,
    tonic_pen_frac: float = 0.050,
    landmark_gain_frac: float = 0.65,
    vel_gain_frac: float = 0.16,
    loom_gain_frac: float = 0.48,
) -> dict:
    neurons_df = pl.read_parquet(processed_dir / "neurons.parquet").sort("dense_id")
    edges_df = pl.read_parquet(processed_dir / "edges_raw.parquet")
    with open(processed_dir / "extraction_report.json") as f:
        ext_report = json.load(f)

    N = len(neurons_df)
    rids = neurons_df["root_id"].to_numpy()
    canons = neurons_df["canon_type"].to_list()
    sides = neurons_df["side"].to_list()
    cluster_ids_arr = neurons_df["cluster_id"].to_numpy().astype(np.uint8)
    roles = neurons_df["cluster_role"].to_numpy().astype(np.uint8)
    prefs = neurons_df["preferred_angle_cdeg"].to_numpy().astype(np.int16)

    # Filter edges: min_syn (+ optional verified core-pathway exception down to preserve_core_min_syn)
    exceptions_applied = 0
    if preserve_core_min_syn is not None and preserve_core_min_syn < min_syn:
        exc_mask = (
            (pl.col("sign") != 0)
            & (pl.col("pre_idx") != pl.col("post_idx"))
            & (
                (pl.col("syn_count") >= min_syn)
                | (pl.col("is_core_pathway") & (pl.col("syn_count") >= preserve_core_min_syn))
            )
        )
        core_only_df = edges_df.filter(
            (pl.col("sign") != 0)
            & (pl.col("pre_idx") != pl.col("post_idx"))
            & pl.col("is_core_pathway")
            & (pl.col("syn_count") >= preserve_core_min_syn)
            & (pl.col("syn_count") < min_syn)
        )
        exceptions_applied = len(core_only_df)
    else:
        exc_mask = (
            (pl.col("sign") != 0)
            & (pl.col("pre_idx") != pl.col("post_idx"))
            & (pl.col("syn_count") >= min_syn)
        )

    filt = edges_df.filter(exc_mask).sort(["pre_idx", "post_idx"])
    M = len(filt)
    total_contacts_retained = int(filt["syn_count"].sum()) if M > 0 else 0
    total_contacts_all = int(edges_df.filter(pl.col("sign") != 0)["syn_count"].sum())

    pre_idx = filt["pre_idx"].to_numpy().astype(np.uint32)
    post_idx = filt["post_idx"].to_numpy().astype(np.uint16)
    signed_syns = (filt["syn_count"].to_numpy() * filt["sign"].to_numpy()).astype(np.float64)

    row_ptr = np.zeros(N + 1, dtype=np.uint32)
    np.add.at(row_ptr[1:], pre_idx, 1)
    row_ptr = np.cumsum(row_ptr).astype(np.uint32)

    # Compute continuous normalized FP32 weights
    float_weights = np.zeros(M, dtype=np.float32)
    if M > 0:
        if calibration_mode == "target_normalized":
            in_exc = np.zeros(N, dtype=np.float64)
            in_inh = np.zeros(N, dtype=np.float64)
            pos_m = signed_syns > 0
            neg_m = signed_syns < 0
            np.add.at(in_exc, post_idx[pos_m], signed_syns[pos_m])
            np.add.at(in_inh, post_idx[neg_m], -signed_syns[neg_m])
            denom_exc = np.maximum(in_exc[post_idx], 30.0)
            denom_inh = np.maximum(in_inh[post_idx], 30.0)
            norm = np.where(pos_m, signed_syns * (exc_target / denom_exc), signed_syns * (inh_target / denom_inh))
            float_weights = norm.astype(np.float32)
        elif calibration_mode == "global_uniform":
            in_abs = np.zeros(N, dtype=np.float64)
            np.add.at(in_abs, post_idx, np.abs(signed_syns))
            active = in_abs[in_abs > 0]
            ref = float(np.percentile(active, 90)) if len(active) > 0 else 1.0
            global_scale = exc_target / max(ref, 1.0)
            float_weights = (signed_syns * global_scale).astype(np.float32)
        else:
            raise ValueError(f"Unsupported calibration_mode={calibration_mode}")

    # Cluster metadata
    cmeta_list: List[ClusterMeta] = []
    c_count = int(ext_report["cluster_count"])
    for cid in range(c_count):
        mask = cluster_ids_arr == cid
        cnt = int(np.sum(mask))
        if cnt == 0:
            cmeta_list.append(ClusterMeta(ROLE_OTHER, 0, 0, 0))
        else:
            first = int(np.flatnonzero(mask)[0])
            side_s = sides[first].lower()
            side_code = 1 if side_s == "left" else (2 if side_s == "right" else 0)
            cmeta_list.append(ClusterMeta(int(roles[first]), side_code, int(prefs[first]), cnt))

    # Build sensory table (shared for all precision variants using profile voltage threshold)
    profile_name = profile_cfg["name"]
    is_f32 = (profile_cfg["weight_bits"] == 32)
    voltage_bits = 16 if is_f32 else int(profile_cfg["voltage_bits"])
    weight_bits = 8 if is_f32 else int(profile_cfg["weight_bits"])
    v_unit = 4096 if voltage_bits == 16 else 64
    alpha_q15 = int(round(profile_cfg["alpha_decay"] * 32768)) if is_f32 else int(profile_cfg["alpha_q15"])
    thresh_i = v_unit if is_f32 else int(profile_cfg["threshold"])
    lb_i = -2 * v_unit if is_f32 else int(profile_cfg["lower_bound"])
    refrac = int(profile_cfg["refractory_steps"])
    timestep_us = int(profile_cfg["timestep_us"])

    ton_cx_q  = int(round(tonic_cx_frac * thresh_i))
    ton_pen_q = int(round(tonic_pen_frac * thresh_i))
    lm_q      = int(round(landmark_gain_frac * thresh_i))
    vel_q     = int(round(vel_gain_frac * thresh_i))
    loom_q    = int(round(loom_gain_frac * thresh_i))

    sensory_table: List[SensoryEntry] = [SensoryEntry(INPUT_TONIC, 0, ABSENT_ANGLE_CDEG, 0, ton_cx_q)]
    sensory_ids = np.full(N, 255, dtype=np.uint8)

    for cid, cm in enumerate(cmeta_list):
        if cm.role == ROLE_EPG and cm.neuron_count > 0:
            sid = len(sensory_table)
            sensory_table.append(SensoryEntry(INPUT_LANDMARK, 0, cm.preferred_angle_cdeg, lm_q, ton_cx_q))
            sensory_ids[cluster_ids_arr == cid] = sid

    sid_pen_cw  = len(sensory_table)
    sensory_table.append(SensoryEntry(INPUT_ANGULAR_VEL, FLAG_VEL_POSITIVE_CW, ABSENT_ANGLE_CDEG, vel_q, ton_pen_q))
    sid_pen_ccw = len(sensory_table)
    sensory_table.append(SensoryEntry(INPUT_ANGULAR_VEL, FLAG_VEL_NEGATIVE_CCW, ABSENT_ANGLE_CDEG, vel_q, ton_pen_q))
    sid_loom    = len(sensory_table)
    sensory_table.append(SensoryEntry(INPUT_LOOMING, 0, ABSENT_ANGLE_CDEG, loom_q, 0))

    cx_passive = {"PEG", "Delta7", "PFL1", "PFL2", "PFL3"}
    for i in range(N):
        if sensory_ids[i] != 255:
            continue
        c = canons[i]
        s = sides[i].lower()
        if c in {"PEN1", "PEN2"}:
            sensory_ids[i] = sid_pen_cw if s == "right" else sid_pen_ccw
        elif c in {"LPLC2", "LPLC1", "LC4"}:
            sensory_ids[i] = sid_loom
        elif c in cx_passive:
            sensory_ids[i] = 0

    if len(sensory_table) > 255:
        raise RuntimeError(f"Sensory table length {len(sensory_table)} > 255")

    # Group masks for experimental ablations
    group_masks: Dict[int, np.ndarray] = {}
    group_map_report: Dict[str, int] = {}
    canon_arr = np.array(canons)
    for gname, (gid, member_set) in ABLATION_GROUPS.items():
        mask = np.isin(canon_arr, list(member_set)).astype(np.uint8)
        if np.any(mask):
            group_masks[gid] = mask
            group_map_report[gname] = gid

    # Calibrate weight_unit & quantize weights
    max_code = {8: 127, 4: 7, 2: 1}[weight_bits]
    if profile_cfg.get("weight_unit"):
        weight_unit = int(profile_cfg["weight_unit"])
    elif M > 0:
        p99 = float(np.percentile(np.abs(float_weights), 99))
        weight_unit = max(1, int(round(p99 * float(v_unit) / (0.85 * float(max_code)))))
    else:
        weight_unit = 1

    q_weights = quantize_weights_array(float_weights, weight_unit, weight_bits, voltage_unit=v_unit)

    zeroed_frac = float(np.mean(q_weights == 0)) if M > 0 else 0.0
    clipped_frac = float(np.mean(np.abs(q_weights) == max_code)) if M > 0 else 0.0
    if M > 0 and np.all(q_weights == 0):
        raise RuntimeError("All quantized weights collapsed to zero")

    model = CompiledModel(
        weight_bits=weight_bits,
        voltage_bits=voltage_bits,
        timestep_us=timestep_us,
        weight_unit=weight_unit,
        cluster_count=c_count,
        param_class_count=1,
        row_ptr=row_ptr,
        col_idx=post_idx,
        weights=q_weights,
        cluster_ids=cluster_ids_arr,
        param_class_ids=np.zeros(N, dtype=np.uint8),
        param_records=[ParameterClass(alpha_q15, thresh_i, lb_i, refrac)],
        sensory_ids=sensory_ids,
        sensory_table=sensory_table,
        group_masks=group_masks,
        cluster_meta=cmeta_list,
    )
    validate_model_invariants(model)

    # Save float_model.npz (continuous reference weights on same topology)
    npz_path = processed_dir / "float_model.npz"
    np.savez(
        npz_path,
        row_ptr=row_ptr,
        col_idx=post_idx,
        float_weights=float_weights,
        cluster_ids=cluster_ids_arr,
        sensory_ids=sensory_ids,
        root_ids=rids,
    )

    sfly_bytes, sha256_hex = serialize_sfly(model)
    out_path = out_sfly or (processed_dir / f"model_{profile_name}.sfly")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(sfly_bytes)

    # Accurate internal ESP32-S3 SRAM budget estimate (model_buf zero-copy + SfSimState arrays)
    v_bytes = 2 if voltage_bits == 16 else 1
    spike_words = (N + 31) // 32
    sim_state_bytes = (
        N * v_bytes              # v_i16 / v_i8
        + N * 4                  # accum i32
        + N * 1                  # refractory u8
        + 3 * spike_words * 4    # spikes_prev + spikes_next + ablated words
        + c_count * 2            # cluster_counts
        + len(sensory_table) * 4 # sensory_i_ext
    )
    total_sram_bytes = len(sfly_bytes) + sim_state_bytes

    manifest = {
        "provenance_mode": ext_report.get("provenance_mode"),
        "release": ext_report.get("release", "synthetic"),
        "profile": profile_name,
        "weight_bits": weight_bits,
        "voltage_bits": voltage_bits,
        "is_fp32_reference_only": is_f32,
        "model_file": str(out_path),
        "model_bytes": len(sfly_bytes),
        "sim_state_bytes": int(sim_state_bytes),
        "total_internal_sram_bytes": int(total_sram_bytes),
        "total_internal_sram_kib": round(total_sram_bytes / 1024.0, 2),
        "model_sha256": sha256_hex,
        "source_hashes": ext_report.get("source_hashes", {}),
        "n_neurons": N,
        "n_edges": M,
        "cluster_count": c_count,
        "min_syn": min_syn,
        "preserve_core_min_syn": preserve_core_min_syn,
        "core_pathway_exceptions_count": exceptions_applied,
        "raw_contacts_retained": total_contacts_retained,
        "raw_contacts_fraction": round(total_contacts_retained / max(1, total_contacts_all), 4),
        "calibration": {
            "mode": calibration_mode,
            "exc_target": exc_target,
            "inh_target": inh_target,
            "weight_unit": weight_unit,
            "voltage_unit": v_unit,
            "alpha_q15": alpha_q15,
            "threshold": thresh_i,
            "lower_bound": lb_i,
            "refractory_steps": refrac,
            "tonic_cx_frac": tonic_cx_frac,
            "tonic_pen_frac": tonic_pen_frac,
            "landmark_gain_frac": landmark_gain_frac,
            "vel_gain_frac": vel_gain_frac,
            "loom_gain_frac": loom_gain_frac,
        },
        "quantization_stats": {
            "zeroed_weight_fraction": round(zeroed_frac, 4),
            "clipped_max_code_fraction": round(clipped_frac, 4),
        },
        "ablation_groups": group_map_report,
    }
    manifest_path = out_path.parent / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    # Only update canonical processed_dir/manifest.json for direct builds (avoid sweep clobbering)
    if out_path.resolve().parent in (processed_dir.resolve(), (ROOT / "build").resolve()):
        with open(processed_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

    print(
        f"[compile:{profile_name}] N={N}, M={M}, min_syn={min_syn} (+{exceptions_applied} core) -> "
        f"{len(sfly_bytes)/1024:.1f} KiB file, {total_sram_bytes/1024:.1f} KiB est. SRAM, "
        f"zeroed={zeroed_frac*100:.1f}%, sha256={sha256_hex[:12]}"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile extracted connectome into .sfly and manifest")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--profile", default="configs/profiles/q8v16.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-syn", type=int, default=10)
    ap.add_argument("--preserve-core-min-syn", type=int, default=3)
    ap.add_argument("--calibration", choices=["target_normalized", "global_uniform"], default="target_normalized")
    args = ap.parse_args()

    prof_path = Path(args.profile)
    if not prof_path.exists():
        cand = Path("configs/profiles") / f"{args.profile}.yaml"
        if cand.exists():
            prof_path = cand
    with open(prof_path) as f:
        profile_cfg = yaml.safe_load(f)

    out_path = Path(args.out) if args.out else None
    pcore = None if args.preserve_core_min_syn <= 0 else args.preserve_core_min_syn
    compile_from_processed(
        Path(args.processed_dir),
        profile_cfg,
        out_sfly=out_path,
        min_syn=args.min_syn,
        preserve_core_min_syn=pcore,
        calibration_mode=args.calibration,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
