"""
tools/benchmark_report.py
=========================
Rebuilds host C++ kernel library, benchmarks N=202..4800 inference step latencies
and memory budgets, and prints a unified summary matching Spec Section 15.1.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.cpp_kernel import CppKernelSNN
from reference.model_format import parse_sfly
from reference.sensory import SensoryInput


def benchmark_model(sfly_path: Path, ticks: int = 1000) -> dict:
    model = parse_sfly(sfly_path.read_bytes())
    cpp = CppKernelSNN(model)
    latencies_us = []
    total_spikes = 0
    try:
        for t in range(ticks):
            s = SensoryInput(landmark_cdeg=0, loom_u16=50000 if (200 <= t < 350) else 0)
            t0 = time.perf_counter()
            tr = cpp.step(s)
            latencies_us.append((time.perf_counter() - t0) * 1e6)
            total_spikes += int(tr.cluster_counts.sum())
    finally:
        cpp.close()

    import numpy as np
    arr = np.array(latencies_us)
    return {
        "file": str(sfly_path),
        "n_neurons": model.n_neurons,
        "n_edges": model.n_edges,
        "weight_bits": model.weight_bits,
        "voltage_bits": model.voltage_bits,
        "model_kib": round(sfly_path.stat().st_size / 1024.0, 2),
        "host_p50_us": round(float(np.percentile(arr, 50)), 2),
        "host_p95_us": round(float(np.percentile(arr, 95)), 2),
        "host_p99_us": round(float(np.percentile(arr, 99)), 2),
        "host_max_us": round(float(np.max(arr)), 2),
        "mean_firing_hz": round(total_spikes / (model.n_neurons * (ticks / 1000.0)), 2),
    }


def main() -> int:
    rows = []
    for rel in ("build/model_q8v16.sfly", "build/synthetic/model_q8v16.sfly"):
        p = ROOT / rel
        if p.exists():
            rows.append(benchmark_model(p))
    out = ROOT / "results" / "hardware" / "host_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
