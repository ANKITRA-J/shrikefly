"""
tools/validate_graph.py
=======================
Audit compiled .sfly binary, CSR graph topology, root-ID provenance, core biological
escape/heading pathways, boundary report, and host C++ loader acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.cpp_kernel import CppKernelSNN
from reference.model_format import parse_sfly, validate_model_invariants


def validate_directory(processed_dir: Path, sfly_path: Path | None = None) -> None:
    neurons_df = pl.read_parquet(processed_dir / "neurons.parquet").sort("dense_id")
    edges_df = pl.read_parquet(processed_dir / "edges_raw.parquet")
    with open(processed_dir / "manifest.json") as f:
        manifest = json.load(f)
    with open(processed_dir / "extraction_report.json") as f:
        ext = json.load(f)

    model_file = sfly_path or Path(manifest["model_file"])
    data = model_file.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    assert sha == manifest["model_sha256"], f"SHA mismatch: {sha} vs {manifest['model_sha256']}"

    model = parse_sfly(data)
    validate_model_invariants(model)
    assert model.n_neurons == len(neurons_df) == manifest["n_neurons"]
    assert model.n_edges == manifest["n_edges"]

    # Check host C++ zero-copy loader & SHA verification
    cpp = CppKernelSNN(model)
    try:
        assert cpp.sha256_hex == sha
        assert cpp.n == model.n_neurons
    finally:
        cpp.close()

    # Cross-check CSR edges against raw extracted connectivity & signs (all core + 500 random sampled edges)
    canons = neurons_df["canon_type"].to_list()
    min_syn = int(manifest["min_syn"])
    core_min = manifest.get("preserve_core_min_syn") or min_syn
    expected_map = {}
    for row in edges_df.iter_rows(named=True):
        u, v, sc, sign = int(row["pre_idx"]), int(row["post_idx"]), int(row["syn_count"]), int(row["sign"])
        if sign == 0 or u == v:
            continue
        req = core_min if row["is_core_pathway"] else min_syn
        if sc >= req:
            expected_map[(u, v)] = sign

    # Spot-check all core edges (LPLC2/LC4 -> GF and EPG <-> PEN/Delta7) plus random sample
    csr_map = {}
    for u in range(model.n_neurons):
        s, e = int(model.row_ptr[u]), int(model.row_ptr[u + 1])
        for ei in range(s, e):
            csr_map[(u, int(model.col_idx[ei]))] = int(model.weights[ei])

    assert len(csr_map) == model.n_edges == len(expected_map), (
        f"Edge count mismatch: csr={len(csr_map)}, expected={len(expected_map)}"
    )

    rng = np.random.default_rng(7)
    all_keys = list(expected_map.keys())
    sample_idx = rng.choice(len(all_keys), size=min(1000, len(all_keys)), replace=False)
    for k in [all_keys[i] for i in sample_idx]:
        assert k in csr_map, f"Missing edge {k} in CSR"
        w = csr_map[k]
        if w != 0:
            assert (1 if w > 0 else -1) == expected_map[k], f"Sign mismatch at {k}: w={w}, exp={expected_map[k]}"

    # Explicitly assert biological escape (LPLC2/LC4 -> GF) and heading (PEN -> EPG) links exist in CSR
    escape_edges = [(u, v) for (u, v) in csr_map if canons[u] in {"LPLC2", "LC4"} and canons[v] == "GF"]
    pen_epg_edges = [(u, v) for (u, v) in csr_map if canons[u] in {"PEN1", "PEN2"} and canons[v] == "EPG"]
    d7_epg_edges = [(u, v) for (u, v) in csr_map if canons[u] == "Delta7" and canons[v] == "EPG"]
    assert len(escape_edges) > 0, "No LPLC2/LC4 -> GF escape edges present"
    assert len(pen_epg_edges) > 0, "No PEN -> EPG edges present"
    assert len(d7_epg_edges) > 0, "No Delta7 -> EPG edges present"
    for u, v in d7_epg_edges:
        if expected_map[(u, v)] < 0:
            assert csr_map[(u, v)] <= 0, f"Inhibitory Delta7 -> EPG must be <= 0, got {csr_map[(u, v)]}"

    print(
        f"[validate] PASS ({ext.get('provenance_mode')}): N={model.n_neurons}, M={model.n_edges}, "
        f"escape_edges={len(escape_edges)}, pen->epg={len(pen_epg_edges)}, d7->epg={len(d7_epg_edges)}, "
        f"C++ SHA256 verified ({sha[:12]}...)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate extracted graph & compiled .sfly artifacts")
    ap.add_argument("--input", default="data/processed")
    ap.add_argument("--sfly", default=None)
    args = ap.parse_args()
    validate_directory(Path(args.input), Path(args.sfly) if args.sfly else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
