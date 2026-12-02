"""
tools/quantization_sweep.py
===========================
Measure the accuracy–compression–memory–speed Pareto curve across:
  1. Biological pruning thresholds min_syn in {1, 3, 5, 10} (+ 10 with core>=3)
  2. Numerical quantization profiles in {f32, q8v16, q4v16, q8v8, q4v8, q2v16}

Outputs:
  - results/quantization/quant_sweep_results.json
  - results/quantization/quant_sweep.png
  - build/quant_sweep_results.json, build/quant_sweep.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.cpp_kernel import CppKernelSNN
from reference.experiments import run_escape_suite, run_heading_suite
from reference.float_snn import FloatSNN
from reference.model_format import parse_sfly
from reference.sensory import ABSENT_ANGLE_CDEG, SensoryInput
from tools.compile_model import compile_from_processed


def _measure_throughput_and_rate(model, is_float: bool, float_npz: Path | None, ticks: int = 250) -> dict:
    if is_float:
        fw = np.load(float_npz)["float_weights"] if (float_npz and float_npz.exists()) else None
        eng = FloatSNN(model, float_weights=fw)
    else:
        eng = CppKernelSNN(model)
    total_spikes = 0
    t0 = time.perf_counter()
    try:
        for i in range(ticks):
            s = SensoryInput(landmark_cdeg=0, loom_u16=30000 if 120 <= i < 180 else 0)
            tr = eng.step(s)
            total_spikes += int(np.sum(tr.cluster_counts))
    finally:
        if hasattr(eng, "close"):
            eng.close()
    dt = time.perf_counter() - t0
    return {
        "mean_hz_per_neuron": round(total_spikes / (model.n_neurons * (ticks / 1000.0)), 2),
        "host_us_per_tick": round((dt * 1e6) / ticks, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run pruning & quantization accuracy-compression sweep")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/quantization")
    args = ap.parse_args()

    proc_dir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "build" / "sweep_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "configs" / "experiments" / "escape.yaml") as f:
        esc_cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "experiments" / "heading.yaml") as f:
        hd_cfg = yaml.safe_load(f)

    # 1. Pruning sweep (Q8V16 across min_syn = 1, 3, 5, 10, and 10+core>=3)
    with open(ROOT / "configs" / "profiles" / "q8v16.yaml") as f:
        q8_cfg = yaml.safe_load(f)

    pruning_runs = [
        ("min_syn=1", 1, None),
        ("min_syn=3", 3, None),
        ("min_syn=5", 5, None),
        ("min_syn=10", 10, None),
        ("min_syn=10_core3", 10, 3),
    ]
    pruning_results = []
    for label, ms, cms in pruning_runs:
        sfly = tmp_dir / f"prune_{label}.sfly"
        man = compile_from_processed(proc_dir, q8_cfg, out_sfly=sfly, min_syn=ms, preserve_core_min_syn=cms)
        model = parse_sfly(sfly.read_bytes())
        esc = run_escape_suite(model, esc_cfg, "cpp", man["ablation_groups"])
        hd  = run_heading_suite(model, hd_cfg, "cpp", man["ablation_groups"])
        perf = _measure_throughput_and_rate(model, False, None)
        pruning_results.append({
            "label": label,
            "min_syn": ms,
            "preserve_core_min_syn": cms,
            "n_neurons": man["n_neurons"],
            "n_edges": man["n_edges"],
            "raw_contacts_fraction": man["raw_contacts_fraction"],
            "model_kib": round(man["model_bytes"] / 1024.0, 2),
            "est_sram_kib": man["total_internal_sram_kib"],
            "escape_det_heldout": esc["splits"]["held_out"]["detection_rate"],
            "escape_fp_heldout": esc["splits"]["held_out"]["false_positive_rate"],
            "escape_latency_ms": esc["splits"]["held_out"]["median_latency_ms"],
            "heading_cue_mae_heldout": hd["splits"]["held_out"]["cue_mae_deg"],
            "dark_mean_conf_heldout": hd["splits"]["held_out"]["dark_mean_conf"],
            **perf,
        })

    # 2. Precision sweep on deployed graph (min_syn=10, core>=3)
    profiles = ["f32", "q8v16", "q4v16", "q8v8", "q4v8", "q2v16"]
    precision_results = []
    f32_rate = None
    f32_lat = None
    f32_mae = None

    for pname in profiles:
        with open(ROOT / "configs" / "profiles" / f"{pname}.yaml") as f:
            pcfg = yaml.safe_load(f)
        sfly = tmp_dir / f"model_{pname}.sfly"
        man = compile_from_processed(proc_dir, pcfg, out_sfly=sfly, min_syn=10, preserve_core_min_syn=3)
        model = parse_sfly(sfly.read_bytes())
        is_f32 = (pname == "f32")
        npz = proc_dir / "float_model.npz"
        mode = "float" if is_f32 else "cpp"
        esc = run_escape_suite(model, esc_cfg, mode, man["ablation_groups"], npz_path=npz)
        hd  = run_heading_suite(model, hd_cfg, mode, man["ablation_groups"], npz_path=npz)
        perf = _measure_throughput_and_rate(model, is_f32, npz)

        if is_f32:
            f32_rate = max(perf["mean_hz_per_neuron"], 1e-6)
            f32_lat = esc["splits"]["held_out"]["median_latency_ms"]
            f32_mae = hd["splits"]["held_out"]["cue_mae_deg"]

        lat = esc["splits"]["held_out"]["median_latency_ms"]
        mae = hd["splits"]["held_out"]["cue_mae_deg"]
        rec = {
            "profile": pname,
            "weight_bits": pcfg["weight_bits"],
            "voltage_bits": pcfg["voltage_bits"],
            "n_neurons": man["n_neurons"],
            "n_edges": man["n_edges"],
            "model_kib": round(man["model_bytes"] / 1024.0, 2) if not is_f32 else round((man["n_edges"] * 10) / 1024.0, 2),
            "est_sram_kib": man["total_internal_sram_kib"] if not is_f32 else round((man["n_edges"] * 10 + man["n_neurons"] * 16) / 1024.0, 2),
            "zeroed_frac": man["quantization_stats"]["zeroed_weight_fraction"],
            "clipped_frac": man["quantization_stats"]["clipped_max_code_fraction"],
            "spike_rate_ratio_vs_f32": round(perf["mean_hz_per_neuron"] / (f32_rate or 1.0), 3),
            "escape_det_heldout": esc["splits"]["held_out"]["detection_rate"],
            "escape_fp_heldout": esc["splits"]["held_out"]["false_positive_rate"],
            "escape_latency_ms": lat,
            "latency_diff_vs_f32_ms": round(lat - f32_lat, 1) if (lat is not None and f32_lat is not None) else None,
            "heading_cue_mae_heldout": mae,
            "heading_mae_delta_vs_f32": round(mae - f32_mae, 2) if f32_mae is not None else 0.0,
            "dark_mean_conf_heldout": hd["splits"]["held_out"]["dark_mean_conf"],
            **perf,
        }
        precision_results.append(rec)

    payload = {
        "flywire_release": "v783",
        "pruning_sweep_q8v16": pruning_results,
        "precision_sweep": precision_results,
    }
    for dest in (out_dir / "quant_sweep_results.json", ROOT / "build" / "quant_sweep_results.json"):
        with open(dest, "w") as f:
            json.dump(payload, f, indent=2)

    # Generate Pareto Figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("ShrikeFly v783 (N=4,800): Pruning & Quantization Frontier", fontsize=13, fontweight="bold")

    # Panel 1: Pruning sweep - SRAM vs Contact Retention & Cue MAE
    ax = axes[0]
    p_sram = [r["est_sram_kib"] for r in pruning_results]
    p_ret  = [r["raw_contacts_fraction"] * 100.0 for r in pruning_results]
    p_lbl  = [r["label"].replace("min_syn=", "s>=") for r in pruning_results]
    ax.plot(p_sram, p_ret, "o-", color="#1f77b4", lw=2)
    ax.axvline(260, color="red", ls="--", lw=1.2, label="ESP32 Internal Heap Gate (~260 KiB)")
    for x, y, l in zip(p_sram, p_ret, p_lbl):
        ax.annotate(l, (x, y), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax.set_xlabel("Estimated Internal SRAM (KiB)")
    ax.set_ylabel("Raw Synapses Retained (%)")
    ax.set_title("Pruning: SRAM vs Synapse Retention")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Precision variants - Estimated SRAM vs Held-out Cue MAE
    ax = axes[1]
    q_names = [r["profile"].upper() for r in precision_results]
    q_sram  = [r["est_sram_kib"] for r in precision_results]
    q_mae   = [r["heading_cue_mae_heldout"] for r in precision_results]
    colors  = ["#7f7f7f", "#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#9467bd"]
    ax.bar(q_names, q_mae, color=colors, alpha=0.88)
    ax.set_ylabel("Held-out Cue MAE (deg)")
    ax.set_title("Quantization: Heading Cue Error")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Precision variants - Escape Detection vs Estimated SRAM
    ax = axes[2]
    q_det = [r["escape_det_heldout"] * 100.0 for r in precision_results]
    q_fp  = [r["escape_fp_heldout"] * 100.0 for r in precision_results]
    x_idx = np.arange(len(q_names))
    w = 0.35
    ax.bar(x_idx - w/2, q_det, width=w, label="Detection %", color="#2ca02c")
    ax.bar(x_idx + w/2, q_fp, width=w, label="False Positive %", color="#d62728")
    ax2 = ax.twinx()
    ax2.plot(x_idx, q_sram, "ko--", lw=1.5, label="Est. SRAM (KiB)")
    ax2.set_ylabel("Est. SRAM (KiB)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(q_names, rotation=25)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Escape Selectivity & SRAM")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    for dest in (out_dir / "quant_sweep.png", ROOT / "build" / "quant_sweep.png"):
        fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[ok] Saved sweep JSON & PNG to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
