"""
tools/extract_circuit.py
========================
Unified convenience CLI wrapping tools/extract_flywire.py and tools/compile_model.py.
Supports explicit mode 'A' (FlyWire v783), 'B' (synthetic), or 'auto' (legacy alias).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.compile_model import compile_from_processed
from tools.extract_flywire import extract_flywire, extract_synthetic


def main() -> int:
    ap = argparse.ArgumentParser(description="ShrikeFly v783 circuit extractor & compiler")
    ap.add_argument("--config", default="configs/flywire_v783.yaml")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--circuit", default="configs/circuits/combined.yaml")
    ap.add_argument("--profile", default="configs/profiles/q8v16.yaml")
    ap.add_argument("--out", default="build/model_q8v16.sfly")
    ap.add_argument("--json", default="build/brain_3d.json")
    ap.add_argument("--min-syn", type=int, default=10)
    ap.add_argument("--preserve-core-min-syn", type=int, default=3)
    ap.add_argument("--mode", choices=["A", "B", "flywire", "synthetic", "auto"], default="auto")
    args = ap.parse_args()

    with open(args.config) as f:
        fw_cfg = yaml.safe_load(f)
    with open(args.circuit) as f:
        circuit_cfg = yaml.safe_load(f)
    with open(args.profile) as f:
        profile_cfg = yaml.safe_load(f)

    raw_dir = Path(args.raw_dir)
    proc_dir = Path(args.processed_dir)
    ann_ok = (raw_dir / fw_cfg["sources"]["annotations"]["filename"]).exists()
    conn_ok = (raw_dir / "connections.parquet").exists() or (raw_dir / fw_cfg["sources"]["connections"]["filename"]).exists()

    if args.mode in ("A", "flywire"):
        use_fw = True
    elif args.mode in ("B", "synthetic"):
        use_fw = False
    else:
        use_fw = ann_ok and conn_ok

    if use_fw:
        extract_flywire(fw_cfg, circuit_cfg, raw_dir, proc_dir)
    else:
        extract_synthetic(circuit_cfg, proc_dir)

    compile_from_processed(
        proc_dir,
        profile_cfg,
        out_sfly=Path(args.out),
        min_syn=args.min_syn,
        preserve_core_min_syn=(None if args.preserve_core_min_syn <= 0 else args.preserve_core_min_syn),
    )

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(proc_dir / "brain_3d.json", args.json)
        print(f"[ok] Copied {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
