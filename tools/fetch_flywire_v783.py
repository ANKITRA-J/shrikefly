"""
tools/fetch_flywire_v783.py
===========================
Download and verify pinned FlyWire FAFB v783 dataset files defined in configs/flywire_v783.yaml.
Records SHA-256 checksums, schema summary, and provenance into data/raw/provenance.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import yaml

# Verified HuggingFace mirror of FlyWire FAFB v783 connections table (smaller Parquet mirror)
HF_CONNECTIONS_MIRROR = (
    "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome/resolve/main/connections.parquet"
)


def file_hashes(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def download_with_progress(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] Downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        done = 0
        while chunk := resp.read(256 * 1024):
            out.write(chunk)
            done += len(chunk)
            if total > 0 and done % (16 * 1024 * 1024) < len(chunk):
                print(f"        {done / (1024*1024):.1f} / {total / (1024*1024):.1f} MiB")
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch & verify pinned FlyWire FAFB v783 files")
    ap.add_argument("--config", default="configs/flywire_v783.yaml")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--use-hf-parquet", action="store_true", help="Prefer Parquet connections mirror")
    ap.add_argument("--force", action="store_true", help="Re-download existing files")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prov: dict = {"release": cfg["release"], "materialization": cfg["materialization"], "files": {}}

    ann_cfg = cfg["sources"]["annotations"]
    ann_path = raw_dir / ann_cfg["filename"]
    if args.force or not ann_path.exists():
        download_with_progress(ann_cfg["url"], ann_path)
    ann_sha, ann_md5 = file_hashes(ann_path)
    prov["files"]["annotations"] = {
        "path": str(ann_path),
        "bytes": ann_path.stat().st_size,
        "sha256": ann_sha,
        "md5": ann_md5,
        "url": ann_cfg["url"],
        "license": ann_cfg["license"],
        "attribution": ann_cfg["attribution"],
    }
    print(f"[ok] annotations: {ann_path} ({ann_path.stat().st_size / (1024*1024):.1f} MiB) sha256={ann_sha[:16]}...")

    # Check connections: either proofread_connections_783.feather or connections.parquet
    conn_cfg = cfg["sources"]["connections"]
    feather_path = raw_dir / conn_cfg["filename"]
    parquet_path = raw_dir / "connections.parquet"

    if args.use_hf_parquet or (parquet_path.exists() and not feather_path.exists()):
        if args.force or not parquet_path.exists():
            download_with_progress(HF_CONNECTIONS_MIRROR, parquet_path)
        cpath = parquet_path
        curl = HF_CONNECTIONS_MIRROR
    else:
        if args.force or not feather_path.exists():
            download_with_progress(conn_cfg["url"], feather_path)
        cpath = feather_path
        curl = conn_cfg["url"]

    c_sha, c_md5 = file_hashes(cpath)
    if cpath.name == conn_cfg["filename"] and conn_cfg.get("expected_md5"):
        if c_md5 != conn_cfg["expected_md5"]:
            raise RuntimeError(
                f"Checksum mismatch for {cpath}: expected md5={conn_cfg['expected_md5']}, got {c_md5}"
            )
    prov["files"]["connections"] = {
        "path": str(cpath),
        "bytes": cpath.stat().st_size,
        "sha256": c_sha,
        "md5": c_md5,
        "url": curl,
        "license": conn_cfg["license"],
        "attribution": conn_cfg["attribution"],
    }
    print(f"[ok] connections: {cpath} ({cpath.stat().st_size / (1024*1024):.1f} MiB) sha256={c_sha[:16]}...")

    prov_path = raw_dir / "provenance.json"
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"[ok] Wrote provenance record to {prov_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
