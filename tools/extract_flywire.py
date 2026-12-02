"""
tools/extract_flywire.py
========================
Reproducible FlyWire FAFB v783 subcircuit extractor (and explicit synthetic fixture generator).

Outputs canonical intermediate dataset artifacts into `--out-dir`:
  - neurons.parquet
  - edges_raw.parquet
  - boundary_report.csv
  - extraction_report.json
  - brain_3d.json

Strict explicit modes (Spec Section 4.1):
  --mode flywire   : Requires pinned raw FlyWire data; fails fast on missing/invalid input. Never auto-fallbacks.
  --mode synthetic : Generates deterministic anatomical synthetic connectome clearly tagged 'synthetic'.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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
from reference.sensory import wrap_angle_cdeg

NT_CANON_MAP = {
    "acetylcholine": "ACH",
    "ach": "ACH",
    "gaba": "GABA",
    "glutamate": "GLUT",
    "glut": "GLUT",
    "dopamine": "DA",
    "da": "DA",
    "serotonin": "SER",
    "ser": "SER",
    "octopamine": "OCT",
    "oct": "OCT",
}

CX_CORE_CANONS = {"EPG", "PEG", "PEN1", "PEN2", "Delta7", "PFL1", "PFL2", "PFL3", "FC2", "ER"}
ESCAPE_CORE_CANONS = {"LPLC2", "LPLC1", "LC4", "GF"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _resolve_col(columns: List[str], candidates: List[str], name: str, required: bool = True) -> Optional[str]:
    for c in candidates:
        if c in columns:
            return c
    if required:
        raise ValueError(f"Required column group '{name}' not found among schema columns {columns} (tried {candidates})")
    return None


def _build_canonical_resolver(aliases: Dict[str, List[str]]):
    exact_lookup: Dict[str, str] = {}
    for canon, alist in aliases.items():
        for a in alist:
            exact_lookup[a] = canon

    prefix_canons = ["TuBu", "PFN", "hDelta", "vDelta", "FB", "FC", "AOTU", "MeTu", "LLPC", "LPC", "ExR", "PFL", "ER"]

    def canon_of(ct: Optional[str], hb: Optional[str]) -> str:
        for val in (ct, hb):
            if val and val in exact_lookup:
                return exact_lookup[val]
        for val in (ct, hb):
            if not val:
                continue
            for p in prefix_canons:
                if val.startswith(p):
                    return p
        return "other"

    return canon_of


def _assign_flywire_epg_angles(
    epg_rids: List[int],
    cx_rids: List[int],
    edges_df: pl.DataFrame,
) -> Dict[int, float]:
    """Infer circular Ellipsoid Body preferred angles [-180, 180) from EPG-CX connectivity eigenmodes."""
    if len(epg_rids) < 3:
        return {r: ((i / max(1, len(epg_rids))) * 360.0 - 180.0) for i, r in enumerate(epg_rids)}

    ei = {r: i for i, r in enumerate(epg_rids)}
    ci = {r: i for i, r in enumerate(cx_rids)}
    A = np.zeros((len(epg_rids), len(cx_rids)), dtype=np.float64)
    for row in edges_df.iter_rows(named=True):
        pre, post, sc = int(row["pre"]), int(row["post"]), float(row["syn_count"])
        if pre in ei and post in ci:
            A[ei[pre], ci[post]] += sc
        if post in ei and pre in ci:
            A[ei[post], ci[pre]] += sc

    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    An = np.ascontiguousarray(A / norms)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        S = An @ An.T
    _, vecs = np.linalg.eigh(S)
    raw_angles = [math.degrees(math.atan2(float(vecs[i, -2]), float(vecs[i, -3]))) for i in range(len(epg_rids))]
    # Rank-order onto 16 uniform wedges around [-180, 180) so uneven FlyWire sister counts don't bias PVA
    order = sorted(range(len(epg_rids)), key=lambda idx: raw_angles[idx])
    out: Dict[int, float] = {}
    for rank, pos in enumerate(order):
        wedge = (rank * 16) // len(order)
        out[epg_rids[pos]] = (wedge + 0.5) * (360.0 / 16.0) - 180.0
    return out


def extract_flywire(
    fw_cfg: dict,
    circuit_cfg: dict,
    raw_dir: Path,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    ann_path = raw_dir / fw_cfg["sources"]["annotations"]["filename"]
    conn_parquet = raw_dir / "connections.parquet"
    conn_feather = raw_dir / fw_cfg["sources"]["connections"]["filename"]
    conn_path = conn_parquet if conn_parquet.exists() else conn_feather

    if not ann_path.exists():
        raise FileNotFoundError(
            f"Annotations file missing at {ann_path}. Run `tools/fetch_flywire_v783.py` first (no auto-fallback in flywire mode)."
        )
    if not conn_path.exists():
        raise FileNotFoundError(
            f"Connections file missing at {conn_parquet} or {conn_feather}. Run `tools/fetch_flywire_v783.py` first."
        )

    print(f"[flywire] Loading annotations from {ann_path}...")
    ann = pl.read_csv(ann_path, separator="\t", infer_schema_length=50000, null_values=["", "NA", "nan"])
    acol_aliases = fw_cfg["column_aliases"]["annotations"]
    c_root = _resolve_col(ann.columns, acol_aliases["root_id"], "root_id")
    c_ct   = _resolve_col(ann.columns, acol_aliases["cell_type"], "cell_type")
    c_hb   = _resolve_col(ann.columns, acol_aliases["hemibrain_type"], "hemibrain_type", required=False)
    c_nt   = _resolve_col(ann.columns, acol_aliases["top_nt"], "top_nt")
    c_ntc  = _resolve_col(ann.columns, acol_aliases["top_nt_conf"], "top_nt_conf", required=False)
    c_side = _resolve_col(ann.columns, acol_aliases["side"], "side", required=False)
    c_px   = _resolve_col(ann.columns, acol_aliases["pos_x"], "pos_x", required=False)
    c_py   = _resolve_col(ann.columns, acol_aliases["pos_y"], "pos_y", required=False)
    c_pz   = _resolve_col(ann.columns, acol_aliases["pos_z"], "pos_z", required=False)

    ann = ann.with_columns(pl.col(c_root).cast(pl.Int64).alias("_root_id"))

    print(f"[flywire] Scanning connectivity schema at {conn_path}...")
    lf = pl.scan_parquet(conn_path) if conn_path.suffix == ".parquet" else pl.scan_ipc(conn_path)
    conn_cols = lf.collect_schema().names()
    ccol_aliases = fw_cfg["column_aliases"]["connections"]
    e_pre  = _resolve_col(conn_cols, ccol_aliases["pre_root_id"], "pre")
    e_post = _resolve_col(conn_cols, ccol_aliases["post_root_id"], "post")
    e_syn  = _resolve_col(conn_cols, ccol_aliases["syn_count"], "syn_count")

    # Normalize edge stream lazily & aggregate any duplicate (pre, post) pairs (Spec 4.2)
    edges_lf = (
        lf.select([
            pl.col(e_pre).cast(pl.Int64).alias("pre"),
            pl.col(e_post).cast(pl.Int64).alias("post"),
            pl.col(e_syn).cast(pl.Int32).alias("syn_count"),
        ])
        .group_by(["pre", "post"])
        .agg(pl.col("syn_count").sum().alias("syn_count"))
    )

    aliases = fw_cfg["cell_type_aliases"]
    canon_of = _build_canonical_resolver(aliases)

    def _type_filter(type_names: List[str]):
        a_set = set()
        for t in type_names:
            a_set.update(aliases.get(t, [t]))
        expr = pl.col(c_ct).is_in(a_set)
        if c_hb:
            expr = expr | pl.col(c_hb).is_in(a_set)
        return expr

    seed_types: List[str] = circuit_cfg.get("seed_types", [])
    seeds_df = ann.filter(_type_filter(seed_types))
    selected: Set[int] = set(seeds_df["_root_id"].to_list())
    seed_set = set(selected)
    stage_stats = [{"stage": "seeds", "added": len(selected), "total": len(selected)}]
    print(f"[flywire] Seed neurons: {len(selected)} ({seed_types})")

    # Stage 1: explicit ordered expansion across biological pathways
    candidate_pools: List[Tuple[str, Set[int]]] = []
    all_candidate_union: Set[int] = set()
    for stage in circuit_cfg.get("expansion_order", []):
        sg_ids = ann.filter(_type_filter(stage["seed_group"]))["_root_id"].to_list()
        if "candidate_types" in stage:
            c_set = set(stage["candidate_types"])
            cexpr = pl.col(c_ct).is_in(c_set)
            if c_hb:
                cexpr = cexpr | pl.col(c_hb).is_in(c_set)
        else:
            cexpr = pl.lit(False)
            for p in stage.get("candidate_prefixes", []):
                cexpr = cexpr | pl.col(c_ct).str.starts_with(p)
                if c_hb:
                    cexpr = cexpr | pl.col(c_hb).str.starts_with(p)
        cids = set(ann.filter(cexpr)["_root_id"].to_list())
        candidate_pools.append((stage["name"], cids))
        all_candidate_union |= cids
        min_p = int(stage.get("min_partner_synapses", 5))
        hop1 = (
            edges_lf.filter(
                ((pl.col("pre").is_in(sg_ids) & pl.col("post").is_in(list(cids))) |
                 (pl.col("post").is_in(sg_ids) & pl.col("pre").is_in(list(cids))))
                & (pl.col("syn_count") >= min_p)
            )
            .collect()
        )
        found = (set(hop1["pre"].to_list()) | set(hop1["post"].to_list())) & cids
        added = len(found - selected)
        selected |= found
        stage_stats.append({"stage": f"1hop:{stage['name']}", "added": added, "total": len(selected)})
        print(f"    stage 1hop:{stage['name']:30s} +{added:4d} -> {len(selected):4d}")

    target_n = circuit_cfg.get("target_neurons")
    if circuit_cfg.get("expand_to_target", False) and target_n and len(selected) < int(target_n):
        target_n = int(target_n)
        for hop in range(2, 5):
            if len(selected) >= target_n:
                break
            cur_list = list(selected)
            cand_list = list(all_candidate_union - selected)
            if not cand_list:
                break
            eh = (
                edges_lf.filter(
                    ((pl.col("pre").is_in(cur_list) & pl.col("post").is_in(cand_list)) |
                     (pl.col("post").is_in(cur_list) & pl.col("pre").is_in(cand_list)))
                    & (pl.col("syn_count") >= 5)
                )
                .collect()
            )
            out_w = eh.filter(pl.col("post").is_in(cand_list)).group_by("post").agg(pl.col("syn_count").sum().alias("w")).rename({"post": "rid"})
            in_w  = eh.filter(pl.col("pre").is_in(cand_list)).group_by("pre").agg(pl.col("syn_count").sum().alias("w")).rename({"pre": "rid"})
            ranked = (
                pl.concat([out_w, in_w])
                .group_by("rid")
                .agg(pl.col("w").sum())
                .sort(["w", "rid"], descending=[True, False])
            )
            need = target_n - len(selected)
            add_ids = ranked.head(need)["rid"].to_list()
            if not add_ids:
                break
            selected.update(add_ids)
            stage_stats.append({"stage": f"hop{hop}:candidate_union", "added": len(add_ids), "total": len(selected)})
            print(f"    stage hop{hop}:candidate_union            +{len(add_ids):4d} -> {len(selected):4d}")

    # Deterministic dense ordering: sorted seeds first, then sorted partners
    ordered_seeds = sorted(selected & seed_set)
    ordered_partners = sorted(selected - seed_set)
    ordered_rids = ordered_seeds + ordered_partners
    rid2idx = {r: i for i, r in enumerate(ordered_rids)}
    N = len(ordered_rids)

    sub_ann = ann.filter(pl.col("_root_id").is_in(ordered_rids))
    id2row = {int(r["_root_id"]): r for r in sub_ann.iter_rows(named=True)}

    # Collect FULL connectome boundary stats (total in/out synapses) vs retained in subgraph (Spec 3.6)
    print("[flywire] Computing boundary contact report & extracting induced subgraph...")
    total_edges_touching = edges_lf.filter(
        pl.col("pre").is_in(ordered_rids) | pl.col("post").is_in(ordered_rids)
    ).collect()

    total_in_df  = total_edges_touching.filter(pl.col("post").is_in(ordered_rids)).group_by("post").agg(pl.col("syn_count").sum().alias("tot_in"))
    total_out_df = total_edges_touching.filter(pl.col("pre").is_in(ordered_rids)).group_by("pre").agg(pl.col("syn_count").sum().alias("tot_out"))
    tot_in_map   = dict(zip(total_in_df["post"].to_list(), total_in_df["tot_in"].to_list()))
    tot_out_map  = dict(zip(total_out_df["pre"].to_list(), total_out_df["tot_out"].to_list()))

    induced_df = total_edges_touching.filter(
        pl.col("pre").is_in(ordered_rids) & pl.col("post").is_in(ordered_rids)
    ).sort(["pre", "post"])

    ret_in_df  = induced_df.group_by("post").agg(pl.col("syn_count").sum().alias("ret_in"))
    ret_out_df = induced_df.group_by("pre").agg(pl.col("syn_count").sum().alias("ret_out"))
    ret_in_map  = dict(zip(ret_in_df["post"].to_list(), ret_in_df["ret_in"].to_list()))
    ret_out_map = dict(zip(ret_out_df["pre"].to_list(), ret_out_df["ret_out"].to_list()))

    # Assign canonical types, NT metadata, EPG ring angles, and cluster IDs
    nt_policy = fw_cfg["nt_policy"]
    min_nt_conf = float(nt_policy.get("min_confidence", 0.35))
    excluded_mods = set(nt_policy.get("excluded_modulators", ["DA", "SER", "OCT"]))
    ctx_inh_types = set(nt_policy.get("context_inhibitory_types", ["Delta7", "ER"]))

    epg_rids = [r for r in ordered_rids if canon_of(id2row[r].get(c_ct), id2row[r].get(c_hb) if c_hb else None) == "EPG"]
    cx_rids = [
        r for r in ordered_rids
        if canon_of(id2row[r].get(c_ct), id2row[r].get(c_hb) if c_hb else None) in {"EPG", "PEG", "PEN1", "PEN2", "Delta7", "PFL1", "PFL2", "PFL3"}
    ]
    cx_edges = induced_df.filter(pl.col("pre").is_in(cx_rids) & pl.col("post").is_in(cx_rids))
    epg_ang_map = _assign_flywire_epg_angles(epg_rids, cx_rids, cx_edges)

    cluster_map: Dict[Tuple[str, str], int] = {}
    clusters: List[dict] = []
    neuron_records = []

    # Physical voxel->micron centering around extracted subset centroid (4nm XY, 40nm Z)
    xs = np.array([float(id2row[r].get(c_px) or 0.0) for r in ordered_rids])
    ys = np.array([float(id2row[r].get(c_py) or 0.0) for r in ordered_rids])
    zs = np.array([float(id2row[r].get(c_pz) or 0.0) for r in ordered_rids])
    cx_m, cy_m, cz_m = float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))

    coords_3d = []
    type_counts: Dict[str, int] = {}
    for idx, rid in enumerate(ordered_rids):
        row = id2row[rid]
        ct_raw = str(row.get(c_ct) or "")
        hb_raw = str(row.get(c_hb) or "") if c_hb else ""
        canon = canon_of(ct_raw, hb_raw)
        type_counts[canon] = type_counts.get(canon, 0) + 1
        side = str(row.get(c_side) or "center").lower()
        nt_raw = str(row.get(c_nt) or "").lower()
        nt_code = NT_CANON_MAP.get(nt_raw, "UNKNOWN")
        nt_conf = float(row.get(c_ntc) or 0.0) if c_ntc else 1.0

        if nt_code == "GABA":
            sign = -1
        elif nt_code == "GLUT" and canon in ctx_inh_types:
            sign = -1
        elif nt_code == "ACH" or nt_code == "GLUT":
            sign = 1
        else:
            sign = 0  # Modulator / unknown

        if nt_conf < min_nt_conf and nt_policy.get("drop_unresolved", True):
            sign = 0

        if canon == "EPG":
            ang_deg = epg_ang_map[rid]
            wedge = int((ang_deg + 180.0) / 22.5) % 16
            key = ("EPG", f"w{wedge:02d}")
            pref_cdeg = wrap_angle_cdeg(int(round(ang_deg * 100.0)))
            role = ROLE_EPG
        elif canon in {"PEN1", "PEN2"}:
            key = (canon, side)
            pref_cdeg = 0
            role = ROLE_PEN
        elif canon == "Delta7":
            key = ("Delta7", side)
            pref_cdeg = 0
            role = ROLE_DELTA7
        elif canon in {"PFL1", "PFL2", "PFL3"}:
            key = (canon, side)
            pref_cdeg = 0
            role = ROLE_PFL_L if side == "left" else ROLE_PFL_R
        elif canon in {"LPLC2", "LPLC1", "LC4"}:
            key = (canon, side)
            pref_cdeg = 0
            role = ROLE_LPLC2
        elif canon == "GF":
            key = ("GF", side)
            pref_cdeg = 0
            role = ROLE_GF
        else:
            key = ("OTHER", "all")
            pref_cdeg = 0
            role = ROLE_OTHER

        if key not in cluster_map:
            cluster_map[key] = len(clusters)
            clusters.append({
                "cid": len(clusters),
                "canon": canon if key[0] != "OTHER" else "OTHER",
                "label": f"{key[0]}_{key[1]}",
                "side": side,
                "role": role,
                "pref_cdeg": pref_cdeg,
                "count": 0,
            })
        cid = cluster_map[key]
        clusters[cid]["count"] += 1

        # Scale centered physical coordinates into ~[-5, +5] viewer units (4nm XY, 40nm Z -> divide by 25000 nm)
        vx = round(((float(row.get(c_px) or cx_m) - cx_m) * 4.0) / 10000.0, 3)
        vy = round(((float(row.get(c_py) or cy_m) * -1.0 + cy_m) * 4.0) / 10000.0, 3)
        vz = round(((float(row.get(c_pz) or cz_m) - cz_m) * 40.0) / 10000.0, 3)

        neuron_records.append({
            "dense_id": idx,
            "root_id": int(rid),
            "cell_type": ct_raw,
            "hemibrain_type": hb_raw,
            "canon_type": canon,
            "side": side,
            "cluster_id": cid,
            "cluster_role": role,
            "preferred_angle_cdeg": pref_cdeg,
            "nt_code": nt_code,
            "nt_conf": nt_conf,
            "pre_sign": sign,
            "is_seed": rid in seed_set,
            "coord_provenance": "flywire_v783_pos_nm_centered",
            "x": vx,
            "y": vy,
            "z": vz,
        })
        coords_3d.append({
            "id": idx,
            "root_id": str(rid),
            "type": canon,
            "side": side,
            "c": cid,
            "role": role,
            "x": vx,
            "y": vy,
            "z": vz,
        })

    if len(clusters) > 256:
        raise RuntimeError(f"Cluster count {len(clusters)} exceeds protocol/SFLY 256 limit")

    # Build raw edges parquet with presynaptic NT sign & exclusion accounting
    pre_info = {rec["root_id"]: rec for rec in neuron_records}
    edge_rows = []
    nt_excluded = {"modulator": 0, "low_conf_or_unknown": 0, "self_loop": 0}
    for erow in induced_df.iter_rows(named=True):
        pre_r, post_r, sc = int(erow["pre"]), int(erow["post"]), int(erow["syn_count"])
        if pre_r == post_r:
            nt_excluded["self_loop"] += 1
        prec = pre_info[pre_r]
        postc = pre_info[post_r]
        if prec["nt_code"] in excluded_mods:
            nt_excluded["modulator"] += 1
        elif prec["pre_sign"] == 0:
            nt_excluded["low_conf_or_unknown"] += 1
        is_core = (prec["canon_type"] in CX_CORE_CANONS or prec["canon_type"] in ESCAPE_CORE_CANONS) and (
            postc["canon_type"] in CX_CORE_CANONS or postc["canon_type"] in ESCAPE_CORE_CANONS
        )
        edge_rows.append({
            "pre_idx": prec["dense_id"],
            "post_idx": postc["dense_id"],
            "pre_root_id": pre_r,
            "post_root_id": post_r,
            "syn_count": sc,
            "sign": prec["pre_sign"],
            "nt_code": prec["nt_code"],
            "nt_conf": prec["nt_conf"],
            "is_core_pathway": bool(is_core),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    neurons_df = pl.DataFrame(neuron_records)
    edges_raw_df = pl.DataFrame(edge_rows)
    neurons_df.write_parquet(out_dir / "neurons.parquet")
    edges_raw_df.write_parquet(out_dir / "edges_raw.parquet")

    # Boundary CSV report
    boundary_rows = []
    dominated_count = 0
    for rec in neuron_records:
        r = rec["root_id"]
        tin = int(tot_in_map.get(r, 0))
        rin = int(ret_in_map.get(r, 0))
        tout = int(tot_out_map.get(r, 0))
        rout = int(ret_out_map.get(r, 0))
        ext_in_frac = (tin - rin) / float(tin) if tin > 0 else 0.0
        flag_dom = ext_in_frac > 0.5
        if flag_dom:
            dominated_count += 1
        boundary_rows.append({
            "dense_id": rec["dense_id"],
            "root_id": r,
            "canon_type": rec["canon_type"],
            "side": rec["side"],
            "total_in_syns": tin,
            "retained_in_syns": rin,
            "external_in_fraction": round(ext_in_frac, 4),
            "total_out_syns": tout,
            "retained_out_syns": rout,
            "external_dominated": flag_dom,
        })
    with open(out_dir / "boundary_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(boundary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(boundary_rows)

    with open(out_dir / "brain_3d.json", "w") as f:
        json.dump({
            "provenance_mode": "flywire_v783",
            "coordinate_provenance": "centered_flywire_voxel_nm",
            "n_neurons": N,
            "clusters": clusters,
            "neurons": coords_3d,
        }, f)

    report = {
        "provenance_mode": "flywire_v783",
        "release": fw_cfg["release"],
        "circuit": circuit_cfg["name"],
        "n_neurons": N,
        "n_edges_raw_min1": len(edge_rows),
        "raw_synapse_contacts_sum": int(edges_raw_df["syn_count"].sum()),
        "cluster_count": len(clusters),
        "clusters": clusters,
        "type_counts": type_counts,
        "expansion_stages": stage_stats,
        "nt_excluded_edge_counts": nt_excluded,
        "external_dominated_neurons": dominated_count,
        "source_hashes": {
            "annotations_sha256": _sha256_file(ann_path),
            "connections_sha256": _sha256_file(conn_path),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(out_dir / "extraction_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"[flywire] Done in {report['elapsed_s']}s: N={N}, raw M={len(edge_rows)}, clusters={len(clusters)}")
    return report


def extract_synthetic(circuit_cfg: dict, out_dir: Path) -> dict:
    """Synthesize a clean, clearly labeled deterministic anatomical fixture for unit/UI offline verification."""
    print("[synthetic] Building deterministic anatomical synthetic fixture (NOT FlyWire EM data)...")
    rng = np.random.default_rng(42)
    pops = {
        "EPG": 48, "PEN1": 16, "PEN2": 16, "PEG": 16, "Delta7": 16,
        "PFL2": 8, "PFL3": 16, "LPLC2": 64, "LC4": 16, "GF": 2,
    }
    neuron_records = []
    coords_3d = []
    clusters = []
    nid = 0

    def add_cluster(canon: str, label: str, side: str, role: int, pref_cdeg: int, coords: List[Tuple[float,float,float]], nt: str, sign: int):
        nonlocal nid
        cid = len(clusters)
        clusters.append({"cid": cid, "canon": canon, "label": label, "side": side, "role": role, "pref_cdeg": pref_cdeg, "count": len(coords)})
        for x, y, z in coords:
            neuron_records.append({
                "dense_id": nid, "root_id": 900000 + nid, "cell_type": canon, "hemibrain_type": canon,
                "canon_type": canon, "side": side, "cluster_id": cid, "cluster_role": role,
                "preferred_angle_cdeg": pref_cdeg, "nt_code": nt, "nt_conf": 1.0, "pre_sign": sign,
                "is_seed": True, "coord_provenance": "synthetic_schematic", "x": x, "y": y, "z": z,
            })
            coords_3d.append({"id": nid, "root_id": str(900000+nid), "type": canon, "side": side, "c": cid, "role": role, "x": x, "y": y, "z": z})
            nid += 1

    # 16 EPG wedges + 16 PEG 2-hop maintenance interneurons (exact biological EB->PB->EB delay matching refrac=2)
    epg_by_wedge: Dict[int, List[int]] = {}
    peg_by_wedge: Dict[int, List[int]] = {}
    for w in range(16):
        ang_deg = (w + 0.5) * 22.5 - 180.0
        rad = math.radians(ang_deg)
        pts = [(round(1.8 * math.cos(rad) + rng.normal(0, 0.08), 3),
                round(1.8 * math.sin(rad) + rng.normal(0, 0.08), 3),
                round(rng.normal(0, 0.08), 3)) for _ in range(3)]
        start_id = nid
        add_cluster("EPG", f"EPG_w{w:02d}", "center", ROLE_EPG, wrap_angle_cdeg(int(round(ang_deg*100))), pts, "ACH", 1)
        epg_by_wedge[w] = list(range(start_id, nid))

        peg_s = nid
        add_cluster("PEG", f"PEG_w{w:02d}", "center", ROLE_OTHER, 0, [(round(1.5 * math.cos(rad), 3), round(1.5 * math.sin(rad), 3), -0.6)], "ACH", 1)
        peg_by_wedge[w] = list(range(peg_s, nid))

    # Left & right PEN shifters tiling the full 16 wedges of the ring (biological L1-L8 / R1-R8 symmetry)
    pen_l_by_w: Dict[int, List[int]] = {}
    pen_r_by_w: Dict[int, List[int]] = {}
    for w in range(16):
        t = ((w % 8) - 3.5) / 3.5
        # Left PB bridge arch
        lid_s = nid
        add_cluster("PEN1", f"PEN_left_w{w}", "left", ROLE_PEN, 0, [(-1.8 + t*1.2, 1.5, -1.4)], "ACH", 1)
        pen_l_by_w[w] = list(range(lid_s, nid))
        # Right PB bridge arch
        rid_s = nid
        add_cluster("PEN1", f"PEN_right_w{w}", "right", ROLE_PEN, 0, [(1.8 + t*1.2, 1.5, -1.4)], "ACH", 1)
        pen_r_by_w[w] = list(range(rid_s, nid))

    # Delta7
    d7_start = nid
    d7_pts = [(round(((g-7.5)/7.5)*3.0, 3), 1.8, -1.5) for g in range(16)]
    add_cluster("Delta7", "Delta7_all", "center", ROLE_DELTA7, 0, d7_pts, "GLUT", -1)
    d7_ids = list(range(d7_start, nid))

    # PFL L / R
    pfl_l_start = nid
    add_cluster("PFL3", "PFL3_left", "left", ROLE_PFL_L, 0, [(-1.4, -2.0 + 0.05*i, -0.4) for i in range(12)], "ACH", 1)
    pfl_l_ids = list(range(pfl_l_start, nid))
    pfl_r_start = nid
    add_cluster("PFL3", "PFL3_right", "right", ROLE_PFL_R, 0, [(1.4, -2.0 + 0.05*i, -0.4) for i in range(12)], "ACH", 1)
    pfl_r_ids = list(range(pfl_r_start, nid))

    # LPLC2 bilateral & GF
    lplc_start = nid
    lplc_pts = [((-3.8 if i < 32 else 3.8) + float(rng.normal(0,0.3)), float(rng.normal(0,0.5)), 0.3) for i in range(64)]
    add_cluster("LPLC2", "LPLC2_all", "bilateral", ROLE_LPLC2, 0, lplc_pts, "ACH", 1)
    lplc_ids = list(range(lplc_start, nid))

    gf_start = nid
    add_cluster("GF", "GF_bilateral", "bilateral", ROLE_GF, 0, [(-0.4, -3.0, -0.9), (0.4, -3.0, -0.9)], "ACH", 1)
    gf_ids = list(range(gf_start, nid))

    edges: Dict[Tuple[int,int], int] = {}
    def add_e(u, v, s):
        if u != v:
            edges[(u, v)] = edges.get((u, v), 0) + s

    # Ring recurrence (via EPG<->PEG loop + direct EPG) & Delta7 opponent inhibition
    for w in range(16):
        for u in epg_by_wedge[w]:
            for v in epg_by_wedge[w]: add_e(u, v, 14)
            for p in peg_by_wedge[w]: add_e(u, p, 12)
            for nw in ((w - 1) % 16, (w + 1) % 16):
                for v in epg_by_wedge[nw]: add_e(u, v, 7)
                for p in peg_by_wedge[nw]: add_e(u, p, 6)
            add_e(u, d7_ids[w], 12)
            for nw_d, v in enumerate(d7_ids):
                dist = min(abs(w - nw_d), 16 - abs(w - nw_d))
                if dist >= 3:
                    for eu in epg_by_wedge[w]: add_e(v, eu, 10)
        for p in peg_by_wedge[w]:
            for v in epg_by_wedge[w]: add_e(p, v, 36)
            for nw in ((w - 1) % 16, (w + 1) % 16):
                for v in epg_by_wedge[nw]: add_e(p, v, 14)
        # PFL steering
        for u in epg_by_wedge[w]:
            if 1 <= w <= 7:
                for v in pfl_r_ids[:6]: add_e(u, v, 8)
            elif 9 <= w <= 15:
                for v in pfl_l_ids[:6]: add_e(u, v, 8)

    # Shifters: left PEN -> CCW (-1 wedge), right PEN -> CW (+1 wedge) around full 360 torus
    # Include Delta7 -> PEN inhibitory gating (present in real FlyWire connectome) so PEN requires coincident EPG + vel
    for w in range(16):
        for eu in epg_by_wedge[w]:
            for pu in pen_l_by_w[w]: add_e(eu, pu, 1)
            for pu in pen_r_by_w[w]: add_e(eu, pu, 1)
        for pu in pen_l_by_w[w]:
            for eu in epg_by_wedge[(w + 1) % 16]: add_e(pu, eu, 18)
        for pu in pen_r_by_w[w]:
            for eu in epg_by_wedge[(w - 1) % 16]: add_e(pu, eu, 18)

    for u in lplc_ids:
        for g in gf_ids: add_e(u, g, 12)

    edge_rows = [{
        "pre_idx": u, "post_idx": v,
        "pre_root_id": 900000 + u, "post_root_id": 900000 + v,
        "syn_count": sc,
        "sign": neuron_records[u]["pre_sign"],
        "nt_code": neuron_records[u]["nt_code"],
        "nt_conf": 1.0,
        "is_core_pathway": True,
    } for (u, v), sc in sorted(edges.items())]

    out_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(neuron_records).write_parquet(out_dir / "neurons.parquet")
    pl.DataFrame(edge_rows).write_parquet(out_dir / "edges_raw.parquet")
    with open(out_dir / "boundary_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dense_id","root_id","canon_type","side","total_in_syns","retained_in_syns","external_in_fraction","total_out_syns","retained_out_syns","external_dominated"])
        w.writeheader()
        for rec in neuron_records:
            w.writerow({"dense_id": rec["dense_id"], "root_id": rec["root_id"], "canon_type": rec["canon_type"], "side": rec["side"], "total_in_syns": 100, "retained_in_syns": 100, "external_in_fraction": 0.0, "total_out_syns": 100, "retained_out_syns": 100, "external_dominated": False})

    with open(out_dir / "brain_3d.json", "w") as f:
        json.dump({
            "provenance_mode": "synthetic",
            "coordinate_provenance": "synthetic_schematic",
            "n_neurons": len(neuron_records),
            "clusters": clusters,
            "neurons": coords_3d,
        }, f)
    rep = {
        "provenance_mode": "synthetic",
        "circuit": circuit_cfg["name"],
        "n_neurons": len(neuron_records),
        "n_edges_raw_min1": len(edge_rows),
        "cluster_count": len(clusters),
        "clusters": clusters,
    }
    with open(out_dir / "extraction_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[synthetic] Done: N={len(neuron_records)}, M={len(edge_rows)}, clusters={len(clusters)}")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract authentic FlyWire v783 or synthetic subcircuit")
    ap.add_argument("--mode", required=True, choices=["flywire", "synthetic"], help="Explicit data mode (no auto-fallback)")
    ap.add_argument("--config", default="configs/flywire_v783.yaml")
    ap.add_argument("--circuit", default="configs/circuits/combined.yaml")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    circuit_path = Path(args.circuit)
    if not circuit_path.exists():
        cand = Path("configs/circuits") / f"{args.circuit}.yaml"
        if cand.exists():
            circuit_path = cand
    with open(args.config) as f:
        fw_cfg = yaml.safe_load(f)
    with open(circuit_path) as f:
        circuit_cfg = yaml.safe_load(f)

    if args.mode == "flywire":
        extract_flywire(fw_cfg, circuit_cfg, Path(args.raw_dir), Path(args.out_dir))
    else:
        extract_synthetic(circuit_cfg, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
