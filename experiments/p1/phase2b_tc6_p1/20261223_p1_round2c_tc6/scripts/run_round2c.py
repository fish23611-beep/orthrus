#!/usr/bin/env python3
"""Round 2C: 10-Config x 6-Dataset x 5-Seed Pure-CPU Replay & Diagnostics on TC6 R10-M.

STRICT ISOLATION & GUARDRAILS:
  - Read-only inputs:
      experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/
      experiments/p1/phase2b_tc6_p1/20261222_p1_round2b_backend/
      experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/
  - All new scripts, TMPDIR, logs, checkpoints, kernels, and deliverables written ONLY inside:
      experiments/p1/phase2b_tc6_p1/20261223_p1_round2c_tc6/
  - Pure CPU (CUDA_VISIBLE_DEVICES=""), 4 threads, zero GPU touch, zero retraining, zero path assembly.
  - Base `C` = Round 2B `B/H w/o V1` (reconciled bit-for-bit on EVERY cell against r2b_cells.csv).
  - 10 fixed configs:
      Main 4 (pre-specified T3): C, N_sym, C+T3, N_sym+T3
      Diag 6:                    N_frz, C+T0, C+T1, C+T2, D, C+R
  - Mandated dataset order: CLEARSCOPE_E3 -> CADETS_E5 -> THEIA_E3 -> THEIA_E5 -> CLEARSCOPE_E5 -> CADETS_E3.
  - Builds TRAIN stats ONCE per dataset and reuses across S0..S4.
  - Freezes ALL predictions BEFORE loading GT on every cell; releases large arrays after every cell.
  - Hard disk redline check via shutil.disk_usage before EVERY cell (. < 15 GiB or / < 3 GiB).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import datetime
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

# Force pure-CPU + isolated temp BEFORE importing numpy / common_p1_tc6
BASE_P1 = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1")
R2C_ROOT = BASE_P1 / "20261223_p1_round2c_tc6"
R2C_SCRIPTS = R2C_ROOT / "scripts"
R2C_LOGS = R2C_ROOT / "logs"
R2C_CKPTS = R2C_ROOT / "checkpoints"
R2C_KERNELS = R2C_ROOT / "kernels"
R2C_TMP = R2C_ROOT / "tmp"
R2C_NF_META = R2C_ROOT / "netflow_meta_cache"

for _d in (R2C_ROOT, R2C_SCRIPTS, R2C_LOGS, R2C_CKPTS, R2C_KERNELS, R2C_TMP, R2C_NF_META):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TMPDIR"] = str(R2C_TMP)
os.environ["TEMP"] = str(R2C_TMP)
os.environ["TMP"] = str(R2C_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Read-only input roots
SRC_ROOT = BASE_P1 / "20261222_p1_vs_9g"
R2B_ROOT = BASE_P1 / "20261222_p1_round2b_backend"
ABL_ROOT = BASE_P1 / "20261222_p1_cpu_ablation"

sys.path.insert(0, str(R2C_SCRIPTS))
sys.path.insert(0, str(SRC_ROOT / "scripts"))
import round2c_v2 as r2c  # noqa: E402
import common_p1_tc6 as cp1  # noqa: E402

# Copy compiled C kernels read-only into R2C_KERNELS so zero writes ever touch SRC_ROOT
for _kf in (SRC_ROOT / "kernels").iterdir():
    if _kf.is_file():
        _dst = R2C_KERNELS / _kf.name
        if not _dst.exists() or _dst.stat().st_size != _kf.stat().st_size:
            shutil.copyfile(_kf, _dst)

cp1.OUT_ROOT = R2C_ROOT
cp1.SCRIPTS_DIR = R2C_SCRIPTS
cp1.KERNELS_DIR = R2C_KERNELS
cp1.LOGS_DIR = R2C_LOGS
cp1.TMP_ROOT = R2C_TMP
cp1.set_isolated_tmp_env()

import eval_stream_cell as esc  # noqa: E402
import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
from paper2.schema import INFLOW_TO_SUBJECT_RELS as INF_RELS  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

SRC_CACHE_ROOT = SRC_ROOT / "cache"
SRC_MODELS_ROOT = SRC_ROOT / "models"
ABL_G3_CACHE = ABL_ROOT / "g3_cache"
R2B_CELLS_CSV = R2B_ROOT / "r2b_cells.csv"

# Mandated Round 2C execution order
EXEC_DS_ORDER: tuple[str, ...] = (
    "CLEARSCOPE_E3",
    "CADETS_E5",
    "THEIA_E3",
    "THEIA_E5",
    "CLEARSCOPE_E5",
    "CADETS_E3",
)
CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)
ALL_30_CELLS: tuple[tuple[str, int], ...] = tuple(
    (ds, s) for ds in EXEC_DS_ORDER for s in SEEDS_5
)

MAIN_CONFIGS_4: tuple[str, ...] = ("C", "N_sym", "C+T3", "N_sym+T3")
DIAG_CONFIGS_6: tuple[str, ...] = ("N_frz", "C+T0", "C+T1", "C+T2", "D", "C+R")
CONFIGS_10: tuple[str, ...] = MAIN_CONFIGS_4 + DIAG_CONFIGS_6
BASE_CONFIGS_4: tuple[str, ...] = ("C", "N_frz", "N_sym", "D")
AUX_BRANCHES_5: tuple[str, ...] = ("T0", "T1", "T2", "T3", "R")
CFG_AUX_BRANCH: dict[str, str] = {
    "C": "none",
    "N_sym": "none",
    "N_frz": "none",
    "D": "none",
    "C+T0": "T0",
    "C+T1": "T1",
    "C+T2": "T2",
    "C+T3": "T3",
    "N_sym+T3": "T3",
    "C+R": "R",
}
NT_NAMES: dict[int, str] = {0: "Subject", 1: "File", 2: "Netflow"}

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0

# Bit packing constants for Netflow context key: (actor_tpl, rel, nf_key_id)
# Note: proto is globally absent from TC6 schemas -> fixed None slot; norm_dir, service_port, peer_addr
# are bijectively compressed into nf_key_id (< 2^20; max observed across TC6 is 1,224).
_CTX_SHIFT_REL = 20
_CTX_SHIFT_TPL = 24
_CTX_MAX_NF_KEY = 1 << _CTX_SHIFT_REL
_CTX_MAX_REL = 1 << (_CTX_SHIFT_TPL - _CTX_SHIFT_REL)


# =============================================================================
# 1. Disk Safety & R2B Anchor Loader
# =============================================================================

def check_disk_redline(context: str) -> tuple[bool, dict[str, float]]:
    du_root = shutil.disk_usage("/")
    du_data = shutil.disk_usage(".")
    info = {
        "root_free_gib": round(du_root.free / float(1024**3), 3),
        "data_free_gib": round(du_data.free / float(1024**3), 3),
    }
    ok = (info["data_free_gib"] >= DISK_REDLINE_DATA_GIB) and (info["root_free_gib"] >= DISK_REDLINE_ROOT_GIB)
    if not ok:
        cp1.log(
            f"[DISK_REDLINE] {context}: /={info['root_free_gib']:.2f}GiB (<{DISK_REDLINE_ROOT_GIB}) "
            f"or .={info['data_free_gib']:.2f}GiB (<{DISK_REDLINE_DATA_GIB}) -> SAFE PAUSE!"
        )
    return ok, info


def load_r2b_c_anchors() -> dict[tuple[str, int], dict[str, Any]]:
    """Load frozen Round 2B `w/o V1` rows as exact per-cell reconciliation anchor for base `C`."""
    anchors: dict[tuple[str, int], dict[str, Any]] = {}
    with R2B_CELLS_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["config"] == "w/o V1":
                anchors[(row["dataset"], int(row["seed"]))] = row
    assert len(anchors) == 30, f"Expected 30 w/o V1 rows in {R2B_CELLS_CSV}, got {len(anchors)}"
    return anchors


# =============================================================================
# 2. Compact Netflow Context Key & TRAIN Repeated-Context Builder (Once/Dataset)
# =============================================================================

def _pack_ctx_code_scalar(actor_tpl: int, rel_i: int, nf_kid: int) -> int:
    return (int(actor_tpl) << _CTX_SHIFT_TPL) | (int(rel_i) << _CTX_SHIFT_REL) | int(nf_kid)


def _pack_ctx_codes_vec(actor_tpl: np.ndarray, rel_i: np.ndarray, nf_kid: np.ndarray) -> np.ndarray:
    return (
        (actor_tpl.astype(np.uint64) << np.uint64(_CTX_SHIFT_TPL))
        | (rel_i.astype(np.uint64) << np.uint64(_CTX_SHIFT_REL))
        | nf_kid.astype(np.uint64)
    )


def _build_train_repeated_contexts(
    ds: str,
    cdir: Path,
    node_types: np.ndarray,
    node_tpl_known: np.ndarray,
    node_nf_key_id: np.ndarray,
) -> tuple[set[int], dict[str, Any]]:
    """Build TRAIN repeated Netflow context set (>= 2 distinct 900s buckets) via vectorized sort + min/max reduceat."""
    t0 = perf_counter()
    with np.load(cdir / "events_train.npz") as ztr:
        tr_src = np.asarray(ztr["src"], dtype=np.int32)
        tr_dst = np.asarray(ztr["dst"], dtype=np.int32)
        tr_rel = np.asarray(ztr["rel"], dtype=np.int8)
        tr_tf = np.asarray(ztr["t_first"], dtype=np.int64)

    nf_edge_m = ((node_types[tr_src] == 2) | (node_types[tr_dst] == 2)) & (tr_src != tr_dst)
    n_tr_nf_edges = int(nf_edge_m.sum())
    if n_tr_nf_edges == 0:
        del tr_src, tr_dst, tr_rel, tr_tf
        gc.collect()
        return set(), {
            "train_nf_edges": 0,
            "train_valid_key_edges": 0,
            "train_unique_keys": 0,
            "train_repeated_keys": 0,
            "build_sec": round(perf_counter() - t0, 3),
        }

    s_nf = tr_src[nf_edge_m]
    d_nf = tr_dst[nf_edge_m]
    r_nf = tr_rel[nf_edge_m]
    tf_nf = tr_tf[nf_edge_m]
    del tr_src, tr_dst, tr_rel, tr_tf

    inflow = INF_RELS[r_nf]
    actor = np.where(inflow, d_nf, s_nf)
    peer = np.where(inflow, s_nf, d_nf)
    valid = (
        (node_types[peer] == 2)
        & (node_types[actor] == 0)
        & (node_tpl_known[actor] >= 0)
        & (node_nf_key_id[peer] >= 0)
    )
    n_valid = int(valid.sum())
    if n_valid == 0:
        del s_nf, d_nf, r_nf, tf_nf, actor, peer
        gc.collect()
        return set(), {
            "train_nf_edges": n_tr_nf_edges,
            "train_valid_key_edges": 0,
            "train_unique_keys": 0,
            "train_repeated_keys": 0,
            "build_sec": round(perf_counter() - t0, 3),
        }

    codes = _pack_ctx_codes_vec(node_tpl_known[actor[valid]], r_nf[valid], node_nf_key_id[peer[valid]])
    buckets = (tf_nf[valid] // cp1.WINDOW_NS_15M).astype(np.int64)

    # Parity check against round2c_v2.fit_context on first 5,000 rows
    n_chk = min(5000, n_valid)
    chk_codes = codes[:n_chk]
    chk_bkts = buckets[:n_chk]
    ord_chk = np.argsort(chk_codes, kind="mergesort")
    cs_chk = chk_codes[ord_chk]
    bs_chk = chk_bkts[ord_chk]
    gs_chk = np.flatnonzero(np.r_[True, cs_chk[1:] != cs_chk[:-1]])
    rep_vec_chk = set(cs_chk[gs_chk[np.maximum.reduceat(bs_chk, gs_chk) > np.minimum.reduceat(bs_chk, gs_chk)]].tolist())
    rep_ref_chk = r2c.fit_context(zip(chk_codes.tolist(), chk_bkts.tolist()))
    assert rep_vec_chk == rep_ref_chk, f"fit_context vectorized parity failed on {ds}!"

    ord_c = np.argsort(codes, kind="mergesort")
    cs = codes[ord_c]
    bs = buckets[ord_c]
    gstarts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    min_b = np.minimum.reduceat(bs, gstarts)
    max_b = np.maximum.reduceat(bs, gstarts)
    rep_codes = cs[gstarts[max_b > min_b]]
    rep_set = set(rep_codes.tolist())

    stats = {
        "train_nf_edges": n_tr_nf_edges,
        "train_valid_key_edges": n_valid,
        "train_unique_keys": int(gstarts.size),
        "train_repeated_keys": len(rep_set),
        "build_sec": round(perf_counter() - t0, 3),
    }
    cp1.log(
        f"  [TRAIN_CTX {ds}] nf_edges={n_tr_nf_edges:,} valid_key={n_valid:,} "
        f"uniq={stats['train_unique_keys']:,} repeated(>=2 win)={len(rep_set):,} ({stats['build_sec']:.2f}s)"
    )
    del s_nf, d_nf, r_nf, tf_nf, actor, peer, codes, buckets, ord_c, cs, bs, gstarts, min_b, max_b, rep_codes
    gc.collect()
    return rep_set, stats


def load_dataset_context(ds: str) -> dict[str, Any]:
    """Load immutable dataset-level cache, TRAIN repeated contexts, VAL folds & TEST events ONCE per dataset."""
    t0 = perf_counter()
    cdir = SRC_CACHE_ROOT / ds
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)
    gamma_real.setflags(write=False)

    vocab = cp1.read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    num_tpls = len(id_to_tpl)
    assert num_tpls < (1 << 39), f"num_tpls overflow: {num_tpls}"

    tpl_is_known = np.array(
        [bool(t) and (not t.endswith(":<empty>")) and ("<unknown>" not in t.lower()) for t in id_to_tpl],
        dtype=np.bool_,
    )
    node_tpl_known = np.where(tpl_is_known[node_tpl_id], node_tpl_id, -1).astype(np.int32)

    # Load frozen TRAIN-only G3_ratio (read-only from Round 1 CPU ablation cache)
    ratio_g3_tpl = np.ascontiguousarray(np.load(ABL_G3_CACHE / f"{ds}_tpl_g3_ratio.npy"), dtype=np.float64)
    assert ratio_g3_tpl.size == num_tpls, f"G3 ratio len mismatch on {ds}: {ratio_g3_tpl.size} vs {num_tpls}"
    ratio_g3_tpl.setflags(write=False)

    # Load compact Netflow endpoint metadata (built read-only from netflow_node_table/*.parquet)
    nf_meta_p = R2C_NF_META / f"{ds}_nf_meta.npz"
    assert nf_meta_p.exists(), f"Missing Netflow metadata cache {nf_meta_p}; run build_netflow_meta_cache.py first!"
    node_nf_key_id = np.full(num_nodes, -1, dtype=np.int32)
    with np.load(nf_meta_p) as nfz:
        nf_nids = np.asarray(nfz["nf_nids"], dtype=np.int32)
        nf_kids = np.asarray(nfz["nf_key_id"], dtype=np.int32)
        assert int(nf_kids.max()) < _CTX_MAX_NF_KEY if nf_kids.size else True
        node_nf_key_id[nf_nids] = nf_kids
    node_nf_key_id.setflags(write=False)

    # Build TRAIN repeated context table ONCE for this dataset
    repeated_ctx_set, train_ctx_stats = _build_train_repeated_contexts(
        ds, cdir, node_types, node_tpl_known, node_nf_key_id
    )

    with np.load(cdir / "events_val.npz") as z:
        val_full = {k: z[k] for k in z.files}
    with np.load(cdir / "events_test.npz") as z:
        test_ev = {k: z[k] for k in z.files}

    val_uniq, _, val_deg_dense = be.compute_unique_neighbor_degrees(val_full["src"], val_full["dst"], num_nodes)
    test_uniq, _, test_deg_dense = be.compute_unique_neighbor_degrees(test_ev["src"], test_ev["dst"], num_nodes)
    val_uniq = val_uniq.astype(np.int32)
    test_uniq = test_uniq.astype(np.int32)

    hub_deg_passive, hub_deg_subject = be.fit_adaptive_hub_thresholds(
        val_uniq, val_deg_dense, node_types, quantile=99.5, passive_floor=50, subject_floor=200
    )
    val_hours = (
        max(0.25, float(int(val_full["t_last"].max()) - int(val_full["t_first"].min())) / 3.6e12)
        if val_full["t_first"].size
        else 0.0
    )
    test_hours = (
        max(0.25, float(int(test_ev["t_last"].max()) - int(test_ev["t_first"].min())) / 3.6e12)
        if test_ev["t_first"].size
        else 0.0
    )

    bundle = {
        "dataset": ds,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tpl_id": node_tpl_id,
        "node_tpl_known": node_tpl_known,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_train_tpl_count": node_train_tpl_count,
        "node_gamma": gamma_real,
        "node_nf_key_id": node_nf_key_id,
        "ratio_g3_tpl": ratio_g3_tpl,
        "val_full": val_full,
        "test": test_ev,
        "val_hours": val_hours,
        "test_hours": test_hours,
        "val_uniq": val_uniq,
        "val_deg_dense": val_deg_dense,
        "test_uniq": test_uniq,
        "test_deg_dense": test_deg_dense,
        "hub_deg_passive_val": hub_deg_passive,
        "hub_deg_subject_val": hub_deg_subject,
    }

    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz") as au:
        un[au["nids"]] = au["uuids"]

    tv_cat_seen = np.load(cdir / "tv_cat_seen.npy")
    node_seen_all = tv_cat_seen[node_cat_id]

    # Build shared 2-fold balanced diurnal VAL partition + graphs ONCE per dataset
    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [esc._make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]
    g_val_full = esc._make_itg(bundle, val_full, val_deg_dense)

    # Exact VAL bucket -> block_id map for Pairs segment boundaries
    b_min_val = int((val_full["t_first"] // cp1.WINDOW_NS_15M).min())
    b_max_val = int((val_full["t_last"] // cp1.WINDOW_NS_15M).max())
    m_slots = b_max_val - b_min_val + 1
    slot_to_blk = np.full(m_slots, -1, dtype=np.int16)
    st_s = 0
    for b_idx, g_slot in enumerate(folds2_pack["gap_slots"]):
        slot_to_blk[st_s:g_slot] = b_idx
        st_s = int(g_slot) + 1
    slot_to_blk[st_s:m_slots] = int(folds2_pack["n_blocks"]) - 1

    cp1.log(
        f"[LOAD_DS {ds}] loaded in {perf_counter() - t0:.2f}s | nodes={num_nodes:,} "
        f"val_edges={val_full['src'].size:,} test_edges={test_ev['src'].size:,} "
        f"rep_ctx={len(repeated_ctx_set):,} rss={cp1.peak_rss_mib():.0f}MiB"
    )
    return {
        "dataset": ds,
        "bundle": bundle,
        "id_to_tpl": id_to_tpl,
        "un": un,
        "node_seen_all": node_seen_all,
        "repeated_ctx_set": repeated_ctx_set,
        "train_ctx_stats": train_ctx_stats,
        "folds2": folds2,
        "g_f2": g_f2,
        "g_val_full": g_val_full,
        "val_b_min": b_min_val,
        "val_slot_to_blk": slot_to_blk,
    }


# =============================================================================
# 3. Exact Base C (B/H w/o V1) POT + M1b + Attribution + Tied Netflow Winners
# =============================================================================

def _fit_pot_params_explicit_r2c(
    cal: Any,
    x: np.ndarray,
    g: Any,
    hours: float,
    *,
    node_gamma_use: np.ndarray,
    lower: float | None,
) -> dict[str, Any]:
    """Exact mirror of run_round2b._fit_pot_params_explicit_r2b (E=1, N=1)."""
    raw_sigma = float(cal.sigma_tail_)
    if lower is not None:
        cal.sigma_tail_ = max(raw_sigma, float(lower))
    q = cal.transform(x)
    tw, k_weak = cal.hourly_threshold_on_q(q, hours, tf.R_WEAK_PRIMARY)
    w = np.flatnonzero((q >= tw) & (np.maximum(node_gamma_use[g.src], node_gamma_use[g.dst]) * q >= tw))
    kp = max(1, int(round(tf.R_PAIR_DEV * hours)))
    pairs = tf.find_directed_weak_pairs_v2(g, w, q, tw, enable_proc_bridge=False, max_proc_fanout=16)
    tp = float(pairs[kp - 1]["pair_score"]) if len(pairs) >= kp else 0.0
    return {
        "raw_sigma": raw_sigma,
        "effective_sigma": float(cal.sigma_tail_),
        "weak": float(tw),
        "k_weak": int(k_weak),
        "strong": float(cal.q_max_dev_),
        "pair": float(tp),
        "hours": float(hours),
    }


def _merge_traces_into_regions_r2c(
    graph: Any,
    traces: list[dict[str, Any]],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
    *,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_region_edges: int = 2000,
) -> list[list[int]]:
    if not traces:
        return []
    k = len(traces)
    trace_terms: list[set[int]] = []
    trace_t_min: list[int] = []
    trace_t_max: list[int] = []
    for tr in traces:
        eids = tr["edges"]
        terms: set[int] = set()
        t_lo = int(tr["t_center"])
        t_hi = int(tr["t_center"])
        for e in eids:
            tf_e = int(graph.t_first[e])
            tl_e = int(graph.t_last[e])
            if tf_e < t_lo:
                t_lo = tf_e
            if tl_e > t_hi:
                t_hi = tl_e
            if float(q_scores[e]) >= tau_weak:
                for w in (int(graph.src[e]), int(graph.dst[e])):
                    if not graph.is_hub[w] and float(node_gamma_use[w]) * float(q_scores[e]) >= tau_weak:
                        terms.add(w)
        trace_terms.append(terms)
        trace_t_min.append(t_lo)
        trace_t_max.append(t_hi)

    parent = list(range(k))
    comp_tmin = list(trace_t_min)
    comp_tmax = list(trace_t_max)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        nmin = min(comp_tmin[ra], comp_tmin[rb])
        nmax = max(comp_tmax[ra], comp_tmax[rb])
        if (nmax - nmin) > 2 * window_ns:
            return
        parent[rb] = ra
        comp_tmin[ra] = nmin
        comp_tmax[ra] = nmax

    term_to_traces: dict[int, list[int]] = {}
    for i, ts in enumerate(trace_terms):
        for w in ts:
            term_to_traces.setdefault(w, []).append(i)

    for idxs in term_to_traces.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda idx: traces[idx]["t_center"])
        for j in range(1, len(idxs)):
            if traces[idxs[j]]["t_center"] - traces[idxs[j - 1]]["t_center"] <= window_ns:
                union(idxs[j - 1], idxs[j])

    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)

    regions: list[list[int]] = []
    for member_idxs in groups.values():
        eset: set[int] = set()
        seed_set: set[int] = set()
        for idx in member_idxs:
            eset.update(traces[idx]["edges"])
            seed_set.update(traces[idx]["seed_eids"])
        if len(eset) > max_region_edges:
            rest = sorted(eset - seed_set, key=lambda e: (-float(q_scores[e]), int(graph.t_first[e])))
            keep = list(seed_set) + rest[: max(0, max_region_edges - len(seed_set))]
            eset = set(keep)
        regions.append(sorted(eset, key=lambda e: (int(graph.t_first[e]), e)))
    return regions


def _extract_region_terminals_r2c(
    graph: Any,
    region_eids: list[int],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
) -> dict[int, int]:
    term_nom_edge: dict[int, int] = {}
    term_nom_score: dict[int, float] = {}
    for eid in region_eids:
        qv = float(q_scores[eid])
        if qv < tau_weak:
            continue
        for w in (int(graph.src[eid]), int(graph.dst[eid])):
            attr_w = float(node_gamma_use[w]) * qv
            if attr_w >= tau_weak:
                prev = term_nom_score.get(w)
                if prev is None or attr_w > prev:
                    term_nom_score[w] = attr_w
                    term_nom_edge[w] = eid
    return term_nom_edge


def _compute_m1b_corroboration_r2c(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    un: np.ndarray,
    *,
    gamma_real: np.ndarray,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
    from collections import deque

    out: dict[int, dict[str, Any]] = {}
    if not reg_eids:
        return out

    fwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    bwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    nodes_in_rec: set[int] = set()
    for eid in reg_eids:
        u, v = int(graph.src[eid]), int(graph.dst[eid])
        if u == v:
            continue
        tf_e = int(graph.t_first[eid])
        tl_e = int(graph.t_last[eid])
        fwd[u].append((tf_e, tl_e, v, eid))
        bwd[v].append((tf_e, tl_e, u, eid))
        nodes_in_rec.add(u)
        nodes_in_rec.add(v)
    for u in fwd:
        fwd[u].sort(key=lambda x: x[0])
    for v in bwd:
        bwd[v].sort(key=lambda x: x[0])

    edge_base_supp: dict[int, float] = {}
    edge_pair: dict[int, tuple[int, int]] = {}
    edge_coarse: dict[int, tuple[int, int, int]] = {}
    edge_st: dict[int, int] = {}
    for eid in reg_eids:
        qv = float(q_scores[eid])
        if qv >= tau_weak:
            u, v = int(graph.src[eid]), int(graph.dst[eid])
            w_fam = math.sqrt(float(gamma_real[u]) * float(gamma_real[v]))
            edge_base_supp[eid] = w_fam * qv
        else:
            edge_base_supp[eid] = 0.0
        edge_pair[eid] = graph.edge_pair_key(eid)
        edge_coarse[eid] = graph.edge_coarse_key(eid)
        edge_st[eid] = int(graph.edge_stage[eid])

    use_iv = graph.use_interval

    for x in sorted(nodes_in_rec):
        is_terminal = x in term_nom_edge
        nom_eid = term_nom_edge.get(x, -1)
        nom_pair = edge_pair.get(nom_eid) if nom_eid >= 0 else None
        nom_coarse = edge_coarse.get(nom_eid) if nom_eid >= 0 else None
        nom_st = edge_st.get(nom_eid, -1) if nom_eid >= 0 else -1
        nom_tf = int(graph.t_first[nom_eid]) if nom_eid >= 0 else None
        nom_tl = int(graph.t_last[nom_eid]) if nom_eid >= 0 else None

        is_passive_x = int(graph.node_types[x]) in (1, 2)
        if nom_tf is not None and nom_tl is not None:
            t_anchor_lo = nom_tf - window_ns
            t_anchor_hi = nom_tl + window_ns
            nom_in = int(graph.dst[nom_eid]) == x
            nom_out = int(graph.src[nom_eid]) == x
        else:
            inc_tf = [e[0] for e in fwd.get(x, ())] + [e[0] for e in bwd.get(x, ())]
            inc_tl = [e[1] for e in fwd.get(x, ())] + [e[1] for e in bwd.get(x, ())]
            t_anchor_lo = min(inc_tf) - window_ns if inc_tf else 0
            t_anchor_hi = max(inc_tl) + window_ns if inc_tl else 0
            nom_in = False
            nom_out = False

        supp_edge_min_hop: dict[int, int] = {}

        f_lo = nom_tf if (is_passive_x and nom_tf is not None and nom_in) else t_anchor_lo
        f_best_t: dict[int, int] = {}
        fq: deque[tuple[int, int, int]] = deque()
        for tf_e, tl_e, nxt, eid in fwd.get(x, ()):
            if tl_e < f_lo or tf_e > t_anchor_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[nxt]:
                arr = max(f_lo, tf_e) if use_iv else tf_e
                pt = f_best_t.get(nxt)
                if pt is None or arr < pt:
                    f_best_t[nxt] = arr
                    fq.append((nxt, arr, 1))
        while fq:
            w, tw, hop = fq.popleft()
            if hop > max_corrob_hops or tw > f_best_t.get(w, tw):
                continue
            for tf_e, tl_e, nxt, eid in fwd.get(w, ()):
                if tl_e < tw or tf_e > t_anchor_hi:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[nxt]:
                    arr = max(tw, tf_e) if use_iv else tf_e
                    pt = f_best_t.get(nxt)
                    if pt is None or arr < pt:
                        f_best_t[nxt] = arr
                        fq.append((nxt, arr, hop + 1))

        b_hi = nom_tl if (is_passive_x and nom_tl is not None and nom_out) else t_anchor_hi
        b_best_t: dict[int, int] = {}
        bq: deque[tuple[int, int, int]] = deque()
        for tf_e, tl_e, prv, eid in bwd.get(x, ()):
            if tl_e < t_anchor_lo or tf_e > b_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[prv]:
                dep = min(b_hi, tl_e) if use_iv else tf_e
                pt = b_best_t.get(prv)
                if pt is None or dep > pt:
                    b_best_t[prv] = dep
                    bq.append((prv, dep, 1))
        while bq:
            w, tw, hop = bq.popleft()
            if hop > max_corrob_hops or tw < b_best_t.get(w, tw):
                continue
            for tf_e, tl_e, prv, eid in bwd.get(w, ()):
                if tf_e > tw or tl_e < t_anchor_lo:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[prv]:
                    dep = min(tw, tl_e) if use_iv else tf_e
                    pt = b_best_t.get(prv)
                    if pt is None or dep > pt:
                        b_best_t[prv] = dep
                        bq.append((prv, dep, hop + 1))

        gamma_x = float(gamma_real[x])
        self_q = float(q_scores[nom_eid]) if (is_terminal and nom_eid >= 0) else 0.0

        coarse_gmax: dict[tuple[int, int, int], tuple[float, int, int, int]] = {}
        for eid, dh in supp_edge_min_hop.items():
            bw = edge_base_supp.get(eid, 0.0)
            if bw <= 0.0:
                continue
            if nom_eid >= 0 and (eid == nom_eid or edge_pair[eid] == nom_pair or edge_coarse[eid] == nom_coarse):
                continue
            wd = bw * (hop_decay ** dh)
            cg = edge_coarse[eid]
            prev_c = coarse_gmax.get(cg)
            if prev_c is None or wd > prev_c[0] or (
                wd == prev_c[0] and esc._tie_edge(graph, eid, un) < esc._tie_edge(graph, prev_c[2], un)
            ):
                coarse_gmax[cg] = (wd, edge_st[eid], eid, dh)

        if not coarse_gmax:
            continue
        min_req = 1 if is_terminal else 2
        if len(coarse_gmax) < min_req:
            continue
        sts_present = {z[1] for z in coarse_gmax.values()}
        ok_st = any(st != nom_st for st in sts_present) if is_terminal else (len(sts_present) >= 2)
        if not ok_st:
            continue

        ranked = sorted(coarse_gmax.values(), key=lambda z: (-z[0], esc._tie_edge(graph, z[2], un)))[:top_m_groups]
        c_vals = [z[0] for z in ranked]
        top_eids = [int(z[2]) for z in ranked]
        top_eid = top_eids[0]

        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            sc = gamma_x * (self_q + ext)
            out[x] = {
                "corrob": sc,
                "is_terminal": True,
                "gamma_ext": gamma_x * ext,
                "top_eid": top_eid,
                "top_eids": top_eids,
            }
        else:
            k_rest = len(c_vals) - 1
            rest = (
                0.25 * (sum(c_vals[1:]) / float(k_rest)) * (1.0 + 0.5 * math.log(float(k_rest)))
                if k_rest > 0
                else 0.0
            )
            sc = gamma_x * 0.85 * (c_vals[0] + rest)
            out[x] = {
                "corrob": sc,
                "is_terminal": False,
                "gamma_ext": 0.0,
                "top_eid": top_eid,
                "top_eids": top_eids,
            }
    return out


def eval_split_m1b_and_attr_r2c(
    graph: Any,
    uniq_nodes: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    tau_strong: float,
    tau_pair: float,
    split_hours: float,
    un: np.ndarray,
    *,
    gamma_real: np.ndarray,
    max_cand_events: int = 6000,
    max_strong_seeds: int = 200,
    max_weak_pair_per_hour: float = be.PAIR_CAP_PER_HOUR,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
    """Exact base C M1b + Direct-D1 + Prop-D1 (soft) + tied highest attribution evidence for Netflows."""
    g_src = gamma_real[graph.src]
    g_dst = gamma_real[graph.dst]
    max_attr = np.maximum(g_src, g_dst) * q_scores

    cand_mask = (q_scores >= tau_weak) & (max_attr >= tau_weak)
    cand_eids = np.flatnonzero(cand_mask)
    if cand_eids.size > max_cand_events:
        top_ord = np.argpartition(q_scores[cand_eids], -max_cand_events)[-max_cand_events:]
        cand_eids = np.sort(cand_eids[top_ord])

    strong_mask = (
        (q_scores[cand_eids] > tau_strong) & (max_attr[cand_eids] > tau_strong)
        if cand_eids.size > 0
        else np.empty(0, dtype=bool)
    )
    strong_raw = cand_eids[strong_mask] if cand_eids.size > 0 else np.empty(0, dtype=np.int64)
    strong_seeds: list[int] = []
    seen_strong_grp: set[tuple[int, int, int]] = set()
    if strong_raw.size > 0:
        ord_s = strong_raw[np.argsort(-q_scores[strong_raw], kind="mergesort")]
        for e in ord_s.tolist():
            pk = graph.edge_pair_key(e)
            tb = int(graph.t_first[e]) // window_ns
            gkey = (pk[0], pk[1], tb)
            if gkey in seen_strong_grp:
                continue
            seen_strong_grp.add(gkey)
            strong_seeds.append(e)
            if len(strong_seeds) >= max_strong_seeds:
                break

    all_pairs = graph.find_directed_weak_pairs(cand_eids, q_scores, window_ns=window_ns, max_hops=max_hops)
    max_pairs = max(10, int(round(max_weak_pair_per_hour * max(split_hours, 1.0))))
    selected_pairs: list[dict[str, Any]] = []
    seen_pair_sig: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for p in all_pairs:
        if p["pair_score"] < tau_pair:
            continue
        p1 = graph.edge_pair_key(p["e1"])
        p2 = graph.edge_pair_key(p["e2"])
        sig = (p1, p2) if p1 <= p2 else (p2, p1)
        if sig in seen_pair_sig:
            continue
        seen_pair_sig.add(sig)
        selected_pairs.append(p)
        if len(selected_pairs) >= max_pairs:
            break

    all_traces: list[dict[str, Any]] = []
    for e in strong_seeds:
        tr_eids = graph.trace_local_directed(
            [e], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        all_traces.append({"seed_eids": [e], "kind": "strong", "t_center": int(graph.t_first[e]), "edges": tr_eids})
    for p in selected_pairs:
        tr_eids = graph.trace_local_directed(
            [p["e1"], p["e2"]], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        t_mid = (int(graph.t_first[p["e1"]]) + int(graph.t_first[p["e2"]])) // 2
        all_traces.append({"seed_eids": [p["e1"], p["e2"]], "kind": "weak_pair", "t_center": t_mid, "edges": tr_eids})

    regions = _merge_traces_into_regions_r2c(graph, all_traces, q_scores, tau_weak, gamma_real, window_ns=window_ns)

    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}

    # Track ALL tied highest-q incident attribution evidence edges for every Netflow node in `best`
    nf_best_corrob: dict[int, float] = {}
    nf_win_eids: dict[int, set[int]] = {}

    for reg_eids in regions:
        nom = _extract_region_terminals_r2c(graph, reg_eids, q_scores, tau_weak, gamma_real)
        cm = _compute_m1b_corroboration_r2c(
            graph, reg_eids, nom, q_scores, tau_weak, un, gamma_real=gamma_real, window_ns=window_ns
        )

        # Collect incident edges per Netflow node inside this region (only if any Netflow is in cm)
        nf_in_cm = [n for n, r in cm.items() if int(graph.node_types[n]) == 2 and float(r["corrob"]) > 0.0]
        if nf_in_cm:
            nf_set_cm = set(nf_in_cm)
            reg_nf_inc: dict[int, list[int]] = {n: [] for n in nf_in_cm}
            for e in reg_eids:
                u, v = int(graph.src[e]), int(graph.dst[e])
                if u in nf_set_cm:
                    reg_nf_inc[u].append(int(e))
                if v in nf_set_cm:
                    reg_nf_inc[v].append(int(e))
            for n in nf_in_cm:
                sc_n = float(cm[n]["corrob"])
                inc_e = reg_nf_inc[n]
                if not inc_e:
                    ties: list[int] = []
                else:
                    if n in nom:
                        mx_q = float(q_scores[nom[n]])
                    else:
                        mx_q = max(float(q_scores[e]) for e in inc_e)
                    ties = [e for e in inc_e if float(q_scores[e]) == mx_q]
                prev_sc = nf_best_corrob.get(n, -1.0)
                if sc_n > prev_sc:
                    nf_best_corrob[n] = sc_n
                    nf_win_eids[n] = set(ties)
                elif sc_n == prev_sc:
                    nf_win_eids[n].update(ties)

        for n, r in cm.items():
            prev = best.get(n)
            if prev is None or r["corrob"] > prev["corrob"] or (
                r["corrob"] == prev["corrob"]
                and esc._tie_edge(graph, r["top_eid"], un) < esc._tie_edge(graph, prev["top_eid"], un)
            ):
                best[n] = r
        for e in reg_eids:
            if float(q_scores[e]) < tau_weak:
                continue
            for n in (int(graph.src[e]), int(graph.dst[e])):
                if n not in nom or float(q_scores[e]) != float(q_scores[nom[n]]):
                    continue
                r = cm.get(n)
                strength = r["corrob"] if r else 0.0
                k = (-strength, -float(q_scores[e]) if not strength else 0.0, *esc._tie_edge(graph, e, un))
                if n not in ranks or k < ranks[n]:
                    ranks[n] = k
                    pool[n] = int(e)

    n_u = int(uniq_nodes.size)
    max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
    np.maximum.at(max_node_q, graph.src, gamma_real[graph.src] * q_scores)
    np.maximum.at(max_node_q, graph.dst, gamma_real[graph.dst] * q_scores)
    single_attr = max_node_q[uniq_nodes].astype(np.float64)

    nid_to_pos = np.full(graph.num_nodes, -1, dtype=np.int32)
    nid_to_pos[uniq_nodes] = np.arange(n_u, dtype=np.int32)
    corrob_arr = np.zeros(n_u, dtype=np.float64)
    for nid, r in best.items():
        sc = float(r["corrob"])
        if sc > 0.0:
            pos = int(nid_to_pos[nid])
            if pos >= 0:
                corrob_arr[pos] = sc

    # Base C Direct-D1 + Prop-D1 (soft 1/sqrt(m))
    edges_d1 = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys_d1 = {n: esc._coorigin_key(graph, n, e) for n, e in edges_d1.items()}
    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}

    prop_keys: dict[int, tuple[Any, ...]] = {}
    for n, r in best.items():
        if int(graph.node_types[n]) == 0 or n in edges_d1:
            continue
        mapped_actor = -1
        mapped_eid = -1
        for cand_eid in r["top_eids"]:
            act_n = int(graph.edge_actor[cand_eid])
            if int(graph.node_types[act_n]) == 0:
                mapped_actor = act_n
                mapped_eid = int(cand_eid)
                break
        if mapped_actor >= 0:
            win_b = int(graph.t_first[mapped_eid]) // cp1.WINDOW_NS_15M
            prop_keys[n] = (mapped_actor, win_b, "m1b_prop", int(graph.node_cat_id[n]))

    cnt_prop = Counter(prop_keys.values())
    ms_prop_gt1 = {n: cnt_prop[k] for n, k in prop_keys.items() if cnt_prop[k] > 1}

    co_c = esc._apply_damping(corrob_arr, uniq_nodes, "D1", ms_d1)
    if ms_prop_gt1:
        p = np.searchsorted(uniq_nodes, list(ms_prop_gt1.keys()))
        co_c[p] /= np.sqrt(np.asarray(list(ms_prop_gt1.values()), dtype=np.float64))

    return {
        "regions": regions,
        "best": best,
        "co_c": co_c,
        "single_attr": single_attr,
        "edges_d1": edges_d1,
        "prop_keys": prop_keys,
        "nf_win_eids": nf_win_eids,
    }


def _eval_netflow_familiarity(
    *,
    hz_uniq: np.ndarray,
    hz_nt: np.ndarray,
    co_c: np.ndarray,
    nf_win_eids: dict[int, set[int]],
    g_hz: Any,
    node_types: np.ndarray,
    node_tpl_known: np.ndarray,
    node_nf_key_id: np.ndarray,
    repeated_ctx_set: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (seen_ctx_mask, all_key_constructible_mask) aligned to hz_uniq."""
    n_u = int(hz_uniq.size)
    seen_ctx = np.zeros(n_u, dtype=np.bool_)
    key_ok = np.zeros(n_u, dtype=np.bool_)
    nf_pos = np.flatnonzero((hz_nt == 2) & (co_c > 0.0))
    if nf_pos.size == 0:
        return seen_ctx, key_ok

    for pos in nf_pos.tolist():
        nid = int(hz_uniq[pos])
        eids = nf_win_eids.get(nid)
        if not eids:
            continue
        nf_kid = int(node_nf_key_id[nid])
        winners_keys: list[int | None] = []
        for e in eids:
            act = int(g_hz.edge_actor[e])
            peer = int(g_hz.edge_peer[e])
            if (
                nf_kid < 0
                or peer != nid
                or act == peer
                or int(node_types[act]) != 0
                or int(node_tpl_known[act]) < 0
            ):
                winners_keys.append(None)
            else:
                winners_keys.append(
                    _pack_ctx_code_scalar(int(node_tpl_known[act]), int(g_hz.rel[e]), nf_kid)
                )
        if winners_keys and all(k is not None for k in winners_keys):
            key_ok[pos] = True
            if r2c.familiar(winners_keys, repeated_ctx_set):
                seen_ctx[pos] = True
    return seen_ctx, key_ok


# =============================================================================
# 4. Shared Single-Pass Streaming Engine for Both VAL OOF and TEST
# =============================================================================

def run_stream_r2c(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    ds_ctx: dict[str, Any],
    cal_pot: Any,
    m_pot: dict[str, Any],
    collect_null_only: bool,
    segment_fn: Any,
    oof_obj: r2c.OOF | None = None,
    cal_aux: r2c.Cal | None = None,
    oof_extra: dict[str, np.ndarray] | None = None,
    thresholds_main: tuple[float, float, float] | None = None,
    thresholds_aux: dict[str, float] | None = None,
    t_test_end_ns: int | None = None,
    record_cs3_trace: bool = False,
    tick_ns: int = cp1.WINDOW_NS_15M,
) -> dict[str, Any]:
    """Run shared single-pass closed-window streaming for VAL OOF or TEST (ZERO GT read inside)."""
    t0 = perf_counter()
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    node_seen = ds_ctx["node_seen_all"]
    repeated_ctx_set = ds_ctx["repeated_ctx_set"]

    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_tpl_known = bundle["node_tpl_known"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    gamma_real = bundle["node_gamma"]
    node_nf_key_id = bundle["node_nf_key_id"]
    ratio_g3_tpl = bundle["ratio_g3_tpl"]
    val_uniq = bundle["val_uniq"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)

    nonfinite_ratio_count = 0
    if n_e == 0:
        return {"wall_s": round(perf_counter() - t0, 4), "nonfinite_ratio_count": 0}

    if n_e > 1 and np.any(tf_all[1:] < tf_all[:-1]):
        ord_e = np.argsort(tf_all, kind="mergesort")
        ev_s = esc._slice_events(ev_stream, ord_e)
        sc_s = np.asarray(raw_edge_scores[ord_e], dtype=np.float32)
    else:
        ev_s = ev_stream
        sc_s = np.asarray(raw_edge_scores, dtype=np.float32)

    src_s = np.asarray(ev_s["src"], dtype=np.int32)
    dst_s = np.asarray(ev_s["dst"], dtype=np.int32)
    tf_s = np.asarray(ev_s["t_first"], dtype=np.int64)
    tl_s = np.asarray(ev_s["t_last"], dtype=np.int64)
    cnt_s = np.asarray(ev_s["count"], dtype=np.int32)
    rel_s = np.asarray(ev_s["rel"], dtype=np.int8)
    ewin_s = (tf_s // tick_ns).astype(np.int64)

    if t_test_end_ns is None:
        t_test_end_ns = int(tl_s.max())

    w_change = np.flatnonzero(ewin_s[1:] != ewin_s[:-1]) + 1
    w_starts = np.r_[0, w_change]
    w_ends = np.r_[w_change, n_e]
    uniq_wins = ewin_s[w_starts]
    n_closed_w = int(len(uniq_wins))

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, gamma_real)
    qp_all = cal_pot.transform(x_all)
    if not np.all(np.isfinite(qp_all)):
        raise RuntimeError("NaN/Inf detected in POT-transformed edge scores qp_all!")

    tw_cur = float(m_pot["weak"])
    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)
    # zstd=None: updates exact undirected causal degree deg_causal in C without View C overhead
    vc_streamer = cp1.CausalViewCStreamerR10M(num_nodes, node_types, num_rels=cp1.NUM_RELS_R10M, zstd=None)

    pairs = r2c.Pairs()

    # TEST-only state containers (strictly separate per config, ZERO cross-masking!)
    book: dict[str, dict[int, int]] = {}
    book_ub: dict[int, int] = {}
    emitted_detail: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in BASE_CONFIGS_4}
    aux_emit_detail: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in AUX_BRANCHES_5}
    max_co_c = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_co_n = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_si_all = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_t0_by_nid = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    corrob_seen_c: set[int] = set()
    corrob_seen_n: set[int] = set()
    c_net_first_funnel: dict[int, dict[str, Any]] = {}
    c_t2_first_audit: dict[int, dict[str, Any]] = {}
    cs3_atomic_trace: dict[int, dict[int, tuple[float, float]]] = {}
    cs3_pair_trace: list[dict[str, Any]] = []

    thr_c = thr_n = tau_c = 0.0
    if not collect_null_only:
        assert thresholds_main is not None and thresholds_aux is not None
        thr_c, thr_n, tau_c = thresholds_main

    hz_ptr = 0
    try:
        for wi in range(n_closed_w):
            t_w0 = perf_counter()
            w_cur = int(uniq_wins[wi])
            window_end_ns = (w_cur + 1) * tick_ns
            is_pre_test_end = window_end_ns <= int(t_test_end_ns)
            s0, e0 = int(w_starts[wi]), int(w_ends[wi])

            w_src = src_s[s0:e0]
            w_dst = dst_s[s0:e0]
            w_tl = tl_s[s0:e0]
            w_cnt = cnt_s[s0:e0]
            w_rel = rel_s[s0:e0]
            qp_w = qp_all[s0:e0]

            np.maximum.at(max_tl_causal, w_src, w_tl)
            np.maximum.at(max_tl_causal, w_dst, w_tl)
            vc_streamer.ingest_window(w_src, w_dst, w_cnt, w_rel, deg_causal_out=deg_causal)

            ws_s = gamma_real[w_src].astype(np.float64) * qp_w
            ws_d = gamma_real[w_dst].astype(np.float64) * qp_w
            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_s = np.searchsorted(val_uniq, w_src)
                pos_d = np.searchsorted(val_uniq, w_dst)
                z_s = np.zeros(ws_s.size, dtype=np.float64)
                oof_obj.add(pos_s, z_s, z_s, ws_s)
                oof_obj.add(pos_d, z_s, z_s, ws_d)
                np.maximum.at(oof_extra["si"], pos_s, ws_s)
                np.maximum.at(oof_extra["si"], pos_d, ws_d)
            else:
                assert max_si_all is not None
                np.maximum.at(max_si_all, w_src, ws_s)
                np.maximum.at(max_si_all, w_dst, ws_d)

            # -----------------------------------------------------------------
            # T0 / T1 / T2 / T3 on EVERY non-empty 900s atomic window (incl. quiet!)
            # -----------------------------------------------------------------
            w_inf = INF_RELS[w_rel]
            w_act = np.where(w_inf, w_dst, w_src)
            w_peer = np.where(w_inf, w_src, w_dst)
            sub_m = node_types[w_act] == 0
            if np.any(sub_m):
                cur_atom = r2c.atomic(
                    w_act[sub_m], w_peer[sub_m], node_tpl_known[w_peer[sub_m]], qp_w[sub_m]
                )
            else:
                cur_atom = {}

            seg = segment_fn(w_cur)
            pair_scores = pairs.step(seg, w_cur, cur_atom, tw_cur)
            if collect_null_only:
                assert cal_aux is not None
                if pair_scores:
                    cal_aux.add(pair_scores)
            else:
                if record_cs3_trace:
                    cs3_atomic_trace[w_cur] = cur_atom
                    if pair_scores:
                        cs3_pair_trace.append({"w_cur": w_cur, "scores": pair_scores})
                if pair_scores:
                    assert thresholds_aux is not None and max_t0_by_nid is not None
                    r2c.emit(pair_scores, thresholds_aux, window_end_ns, book)
                    for (k_b, nid_b), sc_b in pair_scores.items():
                        if k_b == "T0" and sc_b > max_t0_by_nid[nid_b]:
                            max_t0_by_nid[nid_b] = float(sc_b)
                        if sc_b > thresholds_aux.get(k_b, math.inf) and nid_b not in aux_emit_detail[k_b]:
                            aux_emit_detail[k_b][nid_b] = {
                                "nid": int(nid_b),
                                "uuid": un[nid_b].decode("ascii"),
                                "emit_win": w_cur,
                                "emit_time_ns": int(window_end_ns),
                                "score": float(sc_b),
                                "branch": k_b,
                            }

            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start = int(w_starts[hz_ptr])
            hz_end = e0

            has_weak_w = bool(np.any(qp_w >= tw_cur))
            max_subj_si_w = -1.0
            if not has_weak_w and not collect_null_only:
                sub_s_m = node_types[w_src] == 0
                sub_d_m = node_types[w_dst] == 0
                if np.any(sub_s_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_s[sub_s_m].max()))
                if np.any(sub_d_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_d[sub_d_m].max()))

            need_active = has_weak_w or (not collect_null_only and max_subj_si_w > tau_c)
            if not need_active:
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = esc._slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            # -----------------------------------------------------------------
            # R (dual-peer independent single-edge over complete lookback ev_hz, q >= tw)
            # -----------------------------------------------------------------
            if has_weak_w:
                r_idx = np.flatnonzero((qp_hz >= tw_cur) & (ev_hz["src"] != ev_hz["dst"]))
                if r_idx.size > 0:
                    u_r = ev_hz["src"][r_idx]
                    v_r = ev_hz["dst"][r_idx]
                    q_r = qp_hz[r_idx]
                    r_node = np.concatenate([u_r, v_r])
                    r_peer = np.concatenate([v_r, u_r])
                    r_si = np.concatenate([
                        gamma_real[u_r].astype(np.float64) * q_r,
                        gamma_real[v_r].astype(np.float64) * q_r,
                    ])
                    r_scores = r2c.aux_r(r_node, r_peer, r_si)
                    if r_scores:
                        if collect_null_only:
                            assert cal_aux is not None
                            cal_aux.add(r_scores)
                        else:
                            assert thresholds_aux is not None
                            r2c.emit(r_scores, thresholds_aux, window_end_ns, book)
                            for (_k_r, nid_r), sc_r in r_scores.items():
                                if sc_r > thresholds_aux.get("R", math.inf) and nid_r not in aux_emit_detail["R"]:
                                    aux_emit_detail["R"][nid_r] = {
                                        "nid": int(nid_r),
                                        "uuid": un[nid_r].decode("ascii"),
                                        "emit_win": w_cur,
                                        "emit_time_ns": int(window_end_ns),
                                        "score": float(sc_r),
                                        "branch": "R",
                                    }

            # -----------------------------------------------------------------
            # Shared M1b + Direct-D1 + Prop-D1 (soft) for C, N_frz, N_sym, D
            # -----------------------------------------------------------------
            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                gamma_real, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )
            res_m = eval_split_m1b_and_attr_r2c(
                g_hz, hz_uniq, qp_hz,
                float(m_pot["weak"]), float(m_pot["strong"]), float(m_pot["pair"]),
                hz_hours, un, gamma_real=gamma_real,
            )
            co_c = res_m["co_c"]
            si_hz = res_m["single_attr"]

            # Conditional Netflow familiarity transform N: adjust(co_c, net, seen_ctx, G3_ratio)
            net_mask = hz_nt == 2
            seen_ctx, key_ok = _eval_netflow_familiarity(
                hz_uniq=hz_uniq, hz_nt=hz_nt, co_c=co_c,
                nf_win_eids=res_m["nf_win_eids"], g_hz=g_hz,
                node_types=node_types, node_tpl_known=node_tpl_known,
                node_nf_key_id=node_nf_key_id, repeated_ctx_set=repeated_ctx_set,
            )
            ratio_hz = ratio_g3_tpl[node_tpl_id[hz_uniq]]
            nf_cand_m = net_mask & seen_ctx & (co_c > 0.0)
            if np.any(nf_cand_m):
                nonfinite_ratio_count += int(np.sum(~np.isfinite(ratio_hz[nf_cand_m])))
            co_n = r2c.adjust(co_c, net_mask, seen_ctx, ratio_hz)

            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_hz = np.searchsorted(val_uniq, hz_uniq)
                oof_obj.add(pos_hz, co_c, co_n, si_hz)
                np.maximum.at(oof_extra["co_c"], pos_hz, co_c)
                np.maximum.at(oof_extra["co_n"], pos_hz, co_n)
                np.maximum.at(oof_extra["si"], pos_hz, si_hz)
                continue

            # TEST emission & tracking (strictly independent per config!)
            assert max_co_c is not None and max_co_n is not None and max_si_all is not None
            np.maximum.at(max_co_c, hz_uniq, co_c)
            np.maximum.at(max_co_n, hz_uniq, co_n)
            np.maximum.at(max_si_all, hz_uniq, si_hz)

            pos_c_nz = np.flatnonzero(co_c > 0.0)
            if pos_c_nz.size:
                corrob_seen_c.update(hz_uniq[pos_c_nz].tolist())
            pos_n_nz = np.flatnonzero(co_n > 0.0)
            if pos_n_nz.size:
                corrob_seen_n.update(hz_uniq[pos_n_nz].tolist())

            cold_hz = hz_sub_m & (~node_seen[hz_uniq])
            a_c = (co_c > thr_c) & (co_c > 0.0)
            b_c = cold_hz & (si_hz > tau_c) & (si_hz > 0.0)

            # D inputs: independent M1b non-self support > 0 OR second distinct peer template peak >= tw in ev_hz
            indep_hz = np.zeros(hz_uniq.size, dtype=np.bool_)
            second_hz = np.full(hz_uniq.size, -np.inf, dtype=np.float64)
            t2_cands_pos = np.flatnonzero(b_c & (~a_c))
            if t2_cands_pos.size > 0:
                best_m = res_m["best"]
                t2_cand_nids = hz_uniq[t2_cands_pos]
                for p_i, nid_i in zip(t2_cands_pos.tolist(), t2_cand_nids.tolist()):
                    r_b = best_m.get(nid_i)
                    if r_b is not None:
                        if bool(r_b["is_terminal"]):
                            indep_hz[p_i] = float(r_b["gamma_ext"]) > 0.0
                        else:
                            indep_hz[p_i] = float(r_b["corrob"]) > 0.0
                # Compute exact `second` in complete lookback ev_hz via r2c.atomic (original TC6 actor role)
                hz_act = g_hz.edge_actor
                hz_peer = g_hz.edge_peer
                in_cands = np.isin(hz_act, t2_cand_nids)
                if np.any(in_cands):
                    st_d = r2c.atomic(
                        hz_act[in_cands], hz_peer[in_cands], node_tpl_known[hz_peer[in_cands]], qp_hz[in_cands]
                    )
                    for p_i, nid_i in zip(t2_cands_pos.tolist(), t2_cand_nids.tolist()):
                        rec_d = st_d.get(nid_i)
                        if rec_d is not None:
                            second_hz[p_i] = float(rec_d[1])

            masks = r2c.classify(co_c, co_n, si_hz, cold_hz, indep_hz, second_hz, tw_cur, (thr_c, thr_n, tau_c))

            # Build region max t_last map only if any config emits a new alert in this window
            any_new = False
            for cname in BASE_CONFIGS_4:
                em_d = emitted_detail[cname]
                for pos in np.flatnonzero(masks[cname]).tolist():
                    if int(hz_uniq[pos]) not in em_d:
                        any_new = True
                        break
                if any_new:
                    break

            rmap: dict[int, int] = {}
            if any_new and res_m["regions"]:
                tl_hz = ev_hz["t_last"]
                src_hz_a = ev_hz["src"]
                dst_hz_a = ev_hz["dst"]
                for reg in res_m["regions"]:
                    if not reg:
                        continue
                    r_arr = np.fromiter(reg, dtype=np.int64, count=len(reg))
                    r_tl = int(tl_hz[r_arr].max())
                    for e_id in reg:
                        u_n = int(src_hz_a[e_id])
                        v_n = int(dst_hz_a[e_id])
                        if r_tl > rmap.get(u_n, -1):
                            rmap[u_n] = r_tl
                        if r_tl > rmap.get(v_n, -1):
                            rmap[v_n] = r_tl

            if any_new:
                emit_proc_ms = (perf_counter() - t_w0) * 1000.0
                edges_p = res_m["edges_d1"]
                prop_keys = res_m["prop_keys"]
                best_m = res_m["best"]
                t1_by_cfg = {
                    "C": a_c,
                    "N_frz": (co_n > thr_c) & (co_n > 0.0),
                    "N_sym": (co_n > thr_n) & (co_n > 0.0),
                    "D": a_c,
                }
                co_by_cfg = {"C": co_c, "N_frz": co_n, "N_sym": co_n, "D": co_c}
                thr_by_cfg = {"C": thr_c, "N_frz": thr_c, "N_sym": thr_n, "D": thr_c}

                for cname in BASE_CONFIGS_4:
                    em_d = emitted_detail[cname]
                    bk_d = book.setdefault(cname, {})
                    t1_m = t1_by_cfg[cname]
                    co_arr = co_by_cfg[cname]
                    thr_v = thr_by_cfg[cname]
                    for pos in np.flatnonzero(masks[cname]).tolist():
                        nid = int(hz_uniq[pos])
                        if nid in em_d:
                            continue
                        tier_v = 1 if bool(t1_m[pos]) else 2
                        e_attr = edges_p.get(nid, -1)
                        if tier_v == 2:
                            e_attr = esc._incident_best_edge(g_hz, nid, qp_hz, un)
                        if tier_v == 1 and nid in prop_keys:
                            q1_key = prop_keys[nid]
                        else:
                            q1_key = esc._coorigin_key(g_hz, nid, e_attr)

                        if tier_v == 1 and nid in rmap:
                            ev_t_ns = int(rmap[nid])
                        elif e_attr >= 0:
                            ev_t_ns = int(g_hz.t_last[e_attr])
                        else:
                            ev_t_ns = int(max_tl_causal[nid])
                        if ev_t_ns > window_end_ns:
                            ev_t_ns = window_end_ns

                        aq_score = (
                            (1000.0 + float(co_arr[pos]) / max(thr_v, 1e-6))
                            if tier_v == 1
                            else (500.0 + float(si_hz[pos]) / max(tau_c, 1e-6))
                        )
                        em_d[nid] = {
                            "nid": nid,
                            "uuid": un[nid].decode("ascii"),
                            "emit_win": w_cur,
                            "tier": tier_v,
                            "score": float(co_arr[pos] if tier_v == 1 else si_hz[pos]),
                            "aq_score": float(aq_score),
                            "co": float(co_arr[pos]),
                            "si": float(si_hz[pos]),
                            "event_time_ns": ev_t_ns,
                            "window_end_ns": int(window_end_ns),
                            "emit_time_ns": int(window_end_ns),
                            "emitted_pre_test_end": bool(is_pre_test_end),
                            "window_close_to_emit_ms": round(emit_proc_ms, 4),
                            "q1_group_tuple": q1_key,
                        }
                        bk_d[nid] = int(window_end_ns)

                        # Capture C Netflow first-emission funnel snapshot (post-freeze split by TP/FP)
                        if cname == "C" and int(node_types[nid]) == 2:
                            rv = float(ratio_hz[pos])
                            c_net_first_funnel[nid] = {
                                "nid": nid,
                                "uuid": un[nid].decode("ascii"),
                                "first_win": w_cur,
                                "co_c": float(co_c[pos]),
                                "co_n": float(co_n[pos]),
                                "ratio": rv,
                                "ratio_lt_1": bool(math.isfinite(rv) and 0.0 <= rv < 1.0 - 1e-12),
                                "key_constructible": bool(key_ok[pos]),
                                "train_repeated": bool(seen_ctx[pos]),
                                "dropped_at_first_frz": bool(not masks["N_frz"][pos]),
                                "dropped_at_first_sym": bool(not masks["N_sym"][pos]),
                                "is_terminal": bool(best_m[nid]["is_terminal"]) if nid in best_m else False,
                            }

                        # Capture C Tier-2 first-emission snapshot for D audit
                        if cname == "C" and tier_v == 2:
                            c_t2_first_audit[nid] = {
                                "nid": nid,
                                "uuid": un[nid].decode("ascii"),
                                "first_win": w_cur,
                                "indep": bool(indep_hz[pos]),
                                "second": float(second_hz[pos]) if math.isfinite(float(second_hz[pos])) else -1.0,
                                "second_ge_tw": bool(second_hz[pos] >= tw_cur),
                                "d_passed_at_first": bool(masks["D"][pos]),
                            }

            # Low-cost unconditional Netflow G3_ratio upper bound (fixed C threshold, not in main table)
            co_ub = r2c.adjust(co_c, net_mask, np.ones(hz_uniq.size, dtype=np.bool_), ratio_hz)
            ub_mask = ((co_ub > thr_c) & (co_ub > 0.0)) | b_c
            for pos in np.flatnonzero(ub_mask).tolist():
                nid = int(hz_uniq[pos])
                if nid not in book_ub:
                    book_ub[nid] = int(window_end_ns)
    finally:
        vc_streamer.close()

    if collect_null_only:
        return {
            "wall_s": round(perf_counter() - t0, 4),
            "nonfinite_ratio_count": nonfinite_ratio_count,
        }

    return {
        "wall_s": round(perf_counter() - t0, 4),
        "nonfinite_ratio_count": nonfinite_ratio_count,
        "book": book,
        "book_ub": book_ub,
        "emitted_detail": emitted_detail,
        "aux_emit_detail": aux_emit_detail,
        "max_co_c": max_co_c,
        "max_co_n": max_co_n,
        "max_si_all": max_si_all,
        "max_t0_by_nid": max_t0_by_nid,
        "n_cand_corrob_c": len(corrob_seen_c),
        "n_cand_corrob_n": len(corrob_seen_n),
        "c_net_first_funnel": c_net_first_funnel,
        "c_t2_first_audit": c_t2_first_audit,
        "cs3_atomic_trace": cs3_atomic_trace,
        "cs3_pair_trace": cs3_pair_trace,
    }


# =============================================================================
# 5. Post-Freeze Evaluator & Weak-Set / Mechanism Audits
# =============================================================================

def _evaluate_r2c_config(
    *,
    ds: str,
    seed: int,
    cfg_name: str,
    cfg_book: dict[int, int],
    base_name: str,
    aux_branch: str,
    emitted_detail_base: dict[int, dict[str, Any]],
    aux_emit_detail_branch: dict[int, dict[str, Any]] | None,
    c_eval_map: dict[str, int],
    thr: float,
    tau: float,
    tw: float,
    aux_thr: float | None,
    aux_oof_count: int | None,
    oof_audit: dict[str, int],
    max_co_arr: np.ndarray | None,
    max_si_arr: np.ndarray | None,
    n_cand_corrob: int,
    test_uniq: np.ndarray,
    un: np.ndarray,
    node_types: np.ndarray,
    truth: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Evaluate one frozen Round 2C config on canonical TC6 truth (ADP='NA' for aux-branch configs)."""
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    in_eval_nids: list[int] = []
    outside_count = 0
    eval_time_map: dict[str, int] = {}
    for nid, t_ns in cfg_book.items():
        u = un[int(nid)].decode("ascii")
        if u in eval_uuids:
            in_eval_nids.append(int(nid))
            eval_time_map[u] = int(t_ns)
        else:
            outside_count += 1

    pred_in = set(eval_time_map.keys())
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p_gt - tp
    tn = n_univ - p_gt - fp
    assert tp + fp + fn + tn == n_univ

    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / float(p_gt)) if p_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and (prec + rec) > 0) else 0.0
    mcc = ev9.scalar_mcc(tp, fp, n_univ, p_gt)
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if bool(tp_set & ss))

    subj_tp = subj_fp = file_tp = file_fp = net_tp = net_fp = 0
    t1_tp = t1_fp = t2_tp = t2_fp = aux_tp = aux_fp = 0
    for nid in in_eval_nids:
        u = un[nid].decode("ascii")
        is_gt = u in gt_uuids
        nt = int(node_types[nid])
        if nt == 0:
            if is_gt: subj_tp += 1
            else: subj_fp += 1
        elif nt == 1:
            if is_gt: file_tp += 1
            else: file_fp += 1
        elif nt == 2:
            if is_gt: net_tp += 1
            else: net_fp += 1

        # Determine earliest source (T1 / T2 / AUX)
        b_rec = emitted_detail_base.get(nid)
        a_rec = aux_emit_detail_branch.get(nid) if aux_emit_detail_branch is not None else None
        if b_rec is not None and (a_rec is None or int(b_rec["emit_time_ns"]) <= int(a_rec["emit_time_ns"])):
            if int(b_rec["tier"]) == 1:
                if is_gt: t1_tp += 1
                else: t1_fp += 1
            else:
                if is_gt: t2_tp += 1
                else: t2_fp += 1
        else:
            if is_gt: aux_tp += 1
            else: aux_fp += 1

    assert (subj_tp + file_tp + net_tp) == tp and (subj_fp + file_fp + net_fp) == fp
    assert (t1_tp + t2_tp + aux_tp) == tp and (t1_fp + t2_fp + aux_fp) == fp

    # Delta vs C (using round2c_v2.delta)
    if cfg_name == "C":
        d_vs_c = dict(add_tp=0, add_fp=0, lost_tp=0, lost_fp=0, later=0)
        earlier = 0
    else:
        d_vs_c = r2c.delta(c_eval_map, eval_time_map, gt_uuids)
        earlier = sum(eval_time_map[u] < c_eval_map[u] for u in (c_eval_map.keys() & eval_time_map.keys()))

    # Full-period ADP only for configs without an auxiliary branch (else 'NA')
    if aux_branch == "none":
        assert max_co_arr is not None and max_si_arr is not None
        emitted_in_eval_list = [r for r in emitted_detail_base.values() if r["uuid"] in eval_uuids]
        max_co_ix = max_co_arr[test_uniq]
        max_si_ix = max_si_arr[test_uniq]
        cont_ix = np.where(max_co_ix > 0.0, 1000.0 + max_co_ix, max_si_ix)
        base_offset = float(np.max(cont_ix)) + 1000.0 if cont_ix.size else 1000.0

        aligned_sc = np.full(n_univ, np.nan, dtype=np.float64)
        cov_nodes = 0
        for nid_i, cval in zip(test_uniq.tolist(), cont_ix.tolist()):
            u = un[nid_i].decode("ascii")
            pos = u2p.get(u)
            if pos is not None:
                if math.isnan(aligned_sc[pos]):
                    cov_nodes += 1
                    aligned_sc[pos] = cval
                elif cval > aligned_sc[pos]:
                    aligned_sc[pos] = cval
        for r in emitted_in_eval_list:
            pos = u2p[r["uuid"]]
            if math.isnan(aligned_sc[pos]):
                cov_nodes += 1
            aligned_sc[pos] = base_offset + float(r["aq_score"])

        fin = aligned_sc[np.isfinite(aligned_sc)]
        fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
        aligned_sc = np.where(np.isfinite(aligned_sc), aligned_sc, fill)
        rank_m = ev9.compute_pidsmaker_adp_exact(
            aligned_sc, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
        adp_pidsmaker: Any = rank_m["adp_pidsmaker"]
        adp_tie_safe: Any = rank_m["adp_tie_safe"]
        ap_full: Any = rank_m["ap_full"]
        oracle_mcc: Any = rank_m["oracle_mcc"]
        adp_oq_q0: Any = esc._compute_online_queue_adp(emitted_in_eval_list, truth, q_mode="Q0")
        max_co_test = float(max_co_ix.max()) if max_co_ix.size else 0.0
        max_si_test = float(max_si_ix.max()) if max_si_ix.size else 0.0
    else:
        cov_nodes = sum(1 for nid_i in test_uniq.tolist() if un[nid_i].decode("ascii") in u2p)
        adp_pidsmaker = "NA"
        adp_tie_safe = "NA"
        ap_full = "NA"
        oracle_mcc = "NA"
        adp_oq_q0 = "NA"
        max_co_test = float(max_co_arr[test_uniq].max()) if (max_co_arr is not None and test_uniq.size) else 0.0
        max_si_test = float(max_si_arr[test_uniq].max()) if (max_si_arr is not None and test_uniq.size) else 0.0

    aux_silent_reason = (
        "none"
        if aux_branch == "none"
        else ("empty_val_oof_pool" if (aux_oof_count == 0 or aux_thr is None) else "active")
    )

    rec = {
        "config": cfg_name,
        "group": "main_4" if cfg_name in MAIN_CONFIGS_4 else "diag_6",
        "dataset": ds,
        "seed": int(seed),
        "eval_universe": n_univ,
        "n_gt_active": p_gt,
        "covered_eval_nodes": int(cov_nodes),
        "uuid_coverage_rate": round(cov_nodes / float(n_univ), 6),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "alerts_in_eval": tp + fp,
        "alerts_outside_eval": outside_count,
        "all_zero_pred": int((tp + fp) == 0),
        "zero_tp_run": int(tp == 0),
        "subj_TP": subj_tp,
        "subj_FP": subj_fp,
        "file_TP": file_tp,
        "file_FP": file_fp,
        "net_TP": net_tp,
        "net_FP": net_fp,
        "t1_TP": t1_tp,
        "t1_FP": t1_fp,
        "t2_TP": t2_tp,
        "t2_FP": t2_fp,
        "aux_TP": aux_tp,
        "aux_FP": aux_fp,
        "add_tp": int(d_vs_c["add_tp"]),
        "lost_tp": int(d_vs_c["lost_tp"]),
        "add_fp": int(d_vs_c["add_fp"]),
        "lost_fp": int(d_vs_c["lost_fp"]),
        "later": int(d_vs_c["later"]),
        "earlier": int(earlier),
        "Precision": "NA" if prec is None else round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "adp_pidsmaker": adp_pidsmaker,
        "adp_tie_safe": adp_tie_safe,
        "ap_full": ap_full,
        "oracle_mcc": oracle_mcc,
        "adp_online_queue_q0": adp_oq_q0,
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
        "thr": float(thr),
        "tau": float(tau),
        "tw": float(tw),
        "aux_branch": aux_branch,
        "aux_thr": "NA" if (aux_branch == "none" or aux_thr is None) else float(aux_thr),
        "aux_oof_count": "NA" if aux_branch == "none" else int(aux_oof_count or 0),
        "aux_silent_reason": aux_silent_reason,
        "oof_exceed_comb_pool": int(oof_audit["comb"]),
        "oof_exceed_co_pool": int(oof_audit["co"]),
        "oof_exceed_si_pool": int(oof_audit["si"]),
        "max_co_test": max_co_test,
        "max_si_test": max_si_test,
        "n_candidates_corrob": int(n_cand_corrob),
        "alerts_sha256": cp1.sha256_bytes("\n".join(sorted(pred_in)).encode("utf-8")),
    }
    return rec, eval_time_map


def _build_cadets_e5_subject_t0_audit(
    *,
    max_t0_by_nid: np.ndarray,
    c_eval_map: dict[str, int],
    th_t0: float | None,
    test_uniq: np.ndarray,
    un: np.ndarray,
    node_types: np.ndarray,
    truth: dict[str, Any],
) -> dict[str, Any]:
    """Post-freeze CADETS_E5 105-Subject T0 coverage & offline tie-group minimum additional FP cost."""
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]

    gt_subj_scores: list[float] = []
    gt_subj_missed_scores: list[float] = []
    gt_subj_in_c = 0
    benign_subj_extra_scores: list[float] = []
    benign_subj_all_t0_pos = 0
    n_gt_subj_total = 0

    for nid in test_uniq.tolist():
        if int(node_types[nid]) != 0:
            continue
        u = un[nid].decode("ascii")
        if u not in eval_uuids:
            continue
        sc = float(max_t0_by_nid[nid])
        if u in gt_uuids:
            n_gt_subj_total += 1
            if u in c_eval_map:
                gt_subj_in_c += 1
            gt_subj_scores.append(sc)
            if u not in c_eval_map:
                gt_subj_missed_scores.append(sc)
        else:
            if sc > 0.0:
                benign_subj_all_t0_pos += 1
                if u not in c_eval_map:
                    benign_subj_extra_scores.append(sc)

    gt_arr = np.asarray(gt_subj_scores, dtype=np.float64)
    gt_miss_arr = np.asarray(gt_subj_missed_scores, dtype=np.float64)
    ben_arr = np.sort(np.asarray(benign_subj_extra_scores, dtype=np.float64))  # ascending

    gt_t0_pos = int((gt_arr > 0.0).sum())
    gt_miss_t0_pos = int((gt_miss_arr > 0.0).sum())
    gt_online_t0 = int((gt_arr > th_t0).sum()) if th_t0 is not None else 0
    gt_miss_online_t0 = int((gt_miss_arr > th_t0).sum()) if th_t0 is not None else 0

    # Offline tie-group cost curve (inclusive threshold >= s: every benign Subject with score >= s is counted!)
    pos_miss = gt_miss_arr[gt_miss_arr > 0.0]
    uniq_s = np.unique(pos_miss)[::-1]  # descending
    tie_curve = []
    for s_val in uniq_s.tolist():
        add_tp_cov = int(np.sum(pos_miss >= s_val))
        # Number of benign non-C subjects with score >= s_val (includes full tie group at s_val!)
        idx_l = int(np.searchsorted(ben_arr, s_val, side="left"))
        add_fp_cost = int(ben_arr.size - idx_l)
        tie_curve.append({
            "score_ge": round(float(s_val), 6),
            "add_gt_subj": add_tp_cov,
            "min_add_fp_incl_ties": add_fp_cost,
            "fp_per_add_tp": round(add_fp_cost / float(add_tp_cov), 2) if add_tp_cov > 0 else None,
        })

    # Compact milestone summary: min additional FP to recover >= k new GT Subjects
    milestones = {}
    for k_target in (1, 5, 10, 20, 50, gt_miss_t0_pos):
        if k_target <= 0 or k_target > gt_miss_t0_pos:
            continue
        hits = [r for r in tie_curve if r["add_gt_subj"] >= k_target]
        if hits:
            best_row = min(hits, key=lambda r: r["min_add_fp_incl_ties"])
            milestones[f"ge_{k_target}"] = best_row

    return {
        "n_gt_subj_in_eval": n_gt_subj_total,
        "gt_subj_in_C": gt_subj_in_c,
        "gt_subj_t0_pos": gt_t0_pos,
        "gt_subj_missed_by_C": len(gt_subj_missed_scores),
        "gt_subj_missed_by_C_t0_pos": gt_miss_t0_pos,
        "gt_subj_online_t0_emit": gt_online_t0,
        "gt_subj_missed_by_C_online_t0_emit": gt_miss_online_t0,
        "benign_subj_t0_pos": benign_subj_all_t0_pos,
        "th_t0": None if th_t0 is None else round(float(th_t0), 6),
        "gt_miss_t0_max": round(float(pos_miss.max()), 6) if pos_miss.size else 0.0,
        "gt_miss_t0_median": round(float(np.median(pos_miss)), 6) if pos_miss.size else 0.0,
        "gt_miss_t0_min_pos": round(float(pos_miss.min()), 6) if pos_miss.size else 0.0,
        "milestones": milestones,
        "top_10_tie_groups": tie_curve[:10],
    }


def _build_clearscope_e3_subject_audit(
    *,
    cs3_atomic_trace: dict[int, dict[int, tuple[float, float]]],
    cs3_pair_trace: list[dict[str, Any]],
    aux_th: dict[str, float],
    aux_counts: dict[str, int],
    aux_emit_detail: dict[str, dict[int, dict[str, Any]]],
    tw_deploy: float,
    test_uniq: np.ndarray,
    un: np.ndarray,
    node_types: np.ndarray,
    node_tpl_id: np.ndarray,
    id_to_tpl: list[str],
    truth: dict[str, Any],
) -> dict[str, Any]:
    """Post-freeze trajectory of CLEARSCOPE_E3's unique attack Subject canonical UUID."""
    gt_uuids = truth["gt_uuids"]
    gt_subj_nids = [
        int(nid) for nid in test_uniq.tolist()
        if int(node_types[nid]) == 0 and un[nid].decode("ascii") in gt_uuids
    ]
    out_subjects = []
    for nid in gt_subj_nids:
        u = un[nid].decode("ascii")
        tpl = id_to_tpl[int(node_tpl_id[nid])]
        win_seq = []
        for w_cur in sorted(cs3_atomic_trace.keys()):
            rec = cs3_atomic_trace[w_cur].get(nid)
            if rec is not None:
                m_v, d_v = rec
                win_seq.append({
                    "w_cur": int(w_cur),
                    "m": round(float(m_v), 6),
                    "d": round(float(d_v), 6) if math.isfinite(float(d_v)) else None,
                    "m_ge_tw": bool(m_v >= tw_deploy),
                })

        adj_pairs = []
        for item in cs3_pair_trace:
            w_cur = int(item["w_cur"])
            sc_map = item["scores"]
            row = {"w_prev": w_cur - 1, "w_cur": w_cur}
            found = False
            for k_b in ("T0", "T1", "T2", "T3"):
                if (k_b, nid) in sc_map:
                    row[k_b] = round(float(sc_map[(k_b, nid)]), 6)
                    found = True
            if found:
                adj_pairs.append(row)

        branch_summary = {}
        for k_b in ("T0", "T1", "T2", "T3"):
            th_v = aux_th.get(k_b)
            cnt_v = int(aux_counts.get(k_b, 0))
            vals = [r[k_b] for r in adj_pairs if k_b in r]
            max_v = max(vals) if vals else None
            em = aux_emit_detail[k_b].get(nid)
            if em is not None:
                status = "EMITTED"
                reason = f"first_emit_win={em['emit_win']}, score={em['score']:.6f} > thr={th_v:.6f}"
            elif cnt_v == 0 or th_v is None:
                status = "MISSED"
                reason = "empty_val_oof_pool (branch silent)"
            elif not win_seq:
                status = "MISSED"
                reason = "no_active_subject_actor_windows"
            elif not adj_pairs:
                status = "MISSED"
                reason = "no_adjacent_900s_windows"
            elif max_v is None:
                if k_b == "T1":
                    reason = "never_both_adjacent_windows_m_ge_tw"
                elif k_b == "T2":
                    reason = "never_both_adjacent_windows_d_gt_0_with_max_m_ge_tw"
                else:
                    reason = "never_met_pair_precondition (max_m < tw)"
                status = "MISSED"
            else:
                status = "MISSED"
                reason = f"max_score={max_v:.6f} <= thr={th_v:.6f}"
            branch_summary[k_b] = {
                "status": status,
                "oof_count": cnt_v,
                "thr": None if th_v is None else round(float(th_v), 6),
                "max_pair_score": max_v,
                "first_emit_win": int(em["emit_win"]) if em is not None else None,
                "reason": reason,
            }

        out_subjects.append({
            "nid": nid,
            "uuid": u,
            "template": tpl,
            "tw_deploy": round(float(tw_deploy), 6),
            "n_active_windows": len(win_seq),
            "n_adjacent_pairs": len(adj_pairs),
            "windows": win_seq,
            "adjacent_pairs": adj_pairs,
            "branches": branch_summary,
        })
    return {"gt_subjects": out_subjects}


# =============================================================================
# 6. Single-Cell Execution Driver (Strict Predict-Freeze -> GT Association)
# =============================================================================

def _ckpt_path(ds: str, seed: int) -> Path:
    return R2C_CKPTS / f"{ds}_s{seed}.json"


def _run_one_cell(
    ds_ctx: dict[str, Any],
    seed: int,
    c_anchor: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    ds = ds_ctx["dataset"]
    ck_p = _ckpt_path(ds, seed)
    if (not force) and ck_p.exists():
        cp1.log(f"[CELL {ds} S{seed}] Checkpoint exists ({ck_p.name}), reusing.")
        return cp1.read_json(ck_p)

    ok_disk, disk_info = check_disk_redline(f"pre_cell_{ds}_S{seed}")
    if not ok_disk:
        raise cp1.DiskRedlineError(f"Disk redline hit before {ds} S{seed}: {disk_info}")

    t_cell0 = perf_counter()
    cp1.log(
        f"[CELL {ds} S{seed}] START (disk free /={disk_info['root_free_gib']:.2f}GiB "
        f".={disk_info['data_free_gib']:.2f}GiB)"
    )

    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    id_to_tpl = ds_ctx["id_to_tpl"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    gamma_real = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]
    val_b_min = int(ds_ctx["val_b_min"])
    val_slot_to_blk = ds_ctx["val_slot_to_blk"]

    mdir = SRC_MODELS_ROOT / ds / f"s{seed}"
    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
    assert va_scores.size == val_full["src"].size and te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # 1. Fit full-VAL deploy POT (exact base C: E=1, N=1)
    t_val0 = perf_counter()
    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = _fit_pot_params_explicit_r2c(
        cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None
    )
    tw_deploy = float(m_full["weak"])
    lower_val = float(cal_full.sigma_tail_)
    del x_val

    # 2. Shared 2-fold balanced diurnal VAL OOF (C, N_sym, T0, T1, T2, T3, R)
    oof_obj = r2c.OOF(len(val_uniq), dtype=np.float64)
    oof_extra = {
        "co_c": np.zeros(len(val_uniq), dtype=np.float64),
        "co_n": np.zeros(len(val_uniq), dtype=np.float64),
        "si": np.zeros(len(val_uniq), dtype=np.float64),
    }
    cal_aux = r2c.Cal()
    val_nonfin_ratio = 0

    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(
            va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma_real
        )
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = _fit_pot_params_explicit_r2c(
            c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=lower_val
        )
        del x_fit

        def _val_seg(w_cur: int, _fi: int = fi) -> tuple[int, int]:
            return (_fi, int(val_slot_to_blk[w_cur - val_b_min]))

        r_val = run_stream_r2c(
            ev_stream=f_ev["split"],
            raw_edge_scores=va_scores[f_ev["lt"]],
            ds_ctx=ds_ctx,
            cal_pot=c_f,
            m_pot=m_f,
            collect_null_only=True,
            segment_fn=_val_seg,
            oof_obj=oof_obj,
            cal_aux=cal_aux,
            oof_extra=oof_extra,
        )
        val_nonfin_ratio += int(r_val["nonfinite_ratio_count"])

    thr_c, thr_n, tau_c = oof_obj.finish()
    aux_th, aux_counts = cal_aux.finish(tw_deploy)
    val_wall_s = round(perf_counter() - t_val0, 4)

    # Hard threshold parity vs Round 2B w/o V1 AND monotonicity thr_N <= thr_C!
    assert abs(thr_c - float(c_anchor["thr"])) < 1e-6, (
        f"Base C thr mismatch on {ds} S{seed}: {thr_c} vs {c_anchor['thr']}"
    )
    assert abs(tau_c - float(c_anchor["tau"])) < 1e-6, (
        f"Base C tau mismatch on {ds} S{seed}: {tau_c} vs {c_anchor['tau']}"
    )
    assert abs(tw_deploy - float(c_anchor["tw"])) < 1e-6, (
        f"Base C tw mismatch on {ds} S{seed}: {tw_deploy} vs {c_anchor['tw']}"
    )
    assert thr_n <= thr_c + 1e-12, f"Monotonicity violated on {ds} S{seed}: thr_N={thr_n} > thr_C={thr_c}"

    oof_audit_c = {
        "comb": int(np.sum(oof_obj.c > thr_c)),
        "co": int(np.sum(oof_extra["co_c"] > thr_c)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    oof_audit_n = {
        "comb": int(np.sum(oof_obj.n > thr_n)),
        "co": int(np.sum(oof_extra["co_n"] > thr_n)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    del oof_obj, oof_extra, cal_aux

    # 3. Single-pass TEST closed-window replay for ALL 10 configs + unconditional UB
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_out = run_stream_r2c(
        ev_stream=test_ev,
        raw_edge_scores=te_scores,
        ds_ctx=ds_ctx,
        cal_pot=cal_full,
        m_pot=m_full,
        collect_null_only=False,
        segment_fn=lambda _w: "test",
        thresholds_main=(thr_c, thr_n, tau_c),
        thresholds_aux=aux_th,
        t_test_end_ns=t_test_end,
        record_cs3_trace=(ds == "CLEARSCOPE_E3"),
    )
    test_wall_s = float(test_out["wall_s"])

    # 4. FREEZE ALL 10 CONFIG PREDICTIONS BEFORE TOUCHING ANY GT!
    book = test_out["book"]
    configs_10_books = r2c.join(book)
    assert tuple(configs_10_books.keys()) == (
        "C", "N_frz", "N_sym", "D", "C+T0", "C+T1", "C+T2", "C+T3", "C+R", "N_sym+T3"
    )
    book_ub = test_out["book_ub"]

    # 5. NOW (strictly post-freeze) load canonical TC6 truth and evaluate!
    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)
    eval_uuids: set[str] = truth["eval_uuids"]
    gt_uuids: set[str] = truth["gt_uuids"]

    emitted_detail = test_out["emitted_detail"]
    aux_emit_detail = test_out["aux_emit_detail"]

    metrics_by_config: dict[str, dict[str, Any]] = {}
    eval_maps: dict[str, dict[str, int]] = {}

    # Evaluate C first so c_eval_map is available for delta(C, cfg, gt)
    m_c, c_eval_map = _evaluate_r2c_config(
        ds=ds, seed=seed, cfg_name="C", cfg_book=configs_10_books["C"],
        base_name="C", aux_branch="none",
        emitted_detail_base=emitted_detail["C"], aux_emit_detail_branch=None,
        c_eval_map={}, thr=thr_c, tau=tau_c, tw=tw_deploy,
        aux_thr=None, aux_oof_count=None, oof_audit=oof_audit_c,
        max_co_arr=test_out["max_co_c"], max_si_arr=test_out["max_si_all"],
        n_cand_corrob=test_out["n_cand_corrob_c"],
        test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
    )
    metrics_by_config["C"] = m_c
    eval_maps["C"] = c_eval_map

    # HARD BIT-FOR-BIT RECONCILIATION OF BASE C vs Round 2B `w/o V1` ON EVERY CELL!
    assert int(m_c["TP"]) == int(c_anchor["TP"]) and int(m_c["FP"]) == int(c_anchor["FP"]), (
        f"Base C TP/FP mismatch on {ds} S{seed}: {m_c['TP']}/{m_c['FP']} vs {c_anchor['TP']}/{c_anchor['FP']}"
    )
    assert str(m_c["alerts_sha256"]) == str(c_anchor["alerts_sha256"]), (
        f"Base C alerts_sha256 mismatch on {ds} S{seed}!"
    )
    assert abs(float(m_c["MCC"]) - float(c_anchor["MCC"])) < 1e-6, (
        f"Base C MCC mismatch on {ds} S{seed}: {m_c['MCC']} vs {c_anchor['MCC']}"
    )
    for _k in ("subj_TP", "subj_FP", "file_TP", "file_FP", "net_TP", "net_FP", "t1_TP", "t1_FP", "t2_TP", "t2_FP"):
        assert int(m_c[_k]) == int(c_anchor[_k]), f"Base C {_k} mismatch on {ds} S{seed}"

    # Evaluate remaining 9 configs
    for cfg_name in CONFIGS_10:
        if cfg_name == "C":
            continue
        aux_b = CFG_AUX_BRANCH[cfg_name]
        if cfg_name in ("N_sym", "N_sym+T3"):
            base_n = "N_sym"
            thr_use = thr_n
            oof_use = oof_audit_n
            mco_use = test_out["max_co_n"]
            ncand_use = test_out["n_cand_corrob_n"]
        elif cfg_name == "N_frz":
            base_n = "N_frz"
            thr_use = thr_c
            oof_use = oof_audit_c
            mco_use = test_out["max_co_n"]
            ncand_use = test_out["n_cand_corrob_n"]
        elif cfg_name == "D":
            base_n = "D"
            thr_use = thr_c
            oof_use = oof_audit_c
            mco_use = test_out["max_co_c"]
            ncand_use = test_out["n_cand_corrob_c"]
        else:
            base_n = "C"
            thr_use = thr_c
            oof_use = oof_audit_c
            mco_use = test_out["max_co_c"]
            ncand_use = test_out["n_cand_corrob_c"]

        m_cfg, emap = _evaluate_r2c_config(
            ds=ds, seed=seed, cfg_name=cfg_name, cfg_book=configs_10_books[cfg_name],
            base_name=base_n, aux_branch=aux_b,
            emitted_detail_base=emitted_detail[base_n],
            aux_emit_detail_branch=aux_emit_detail[aux_b] if aux_b != "none" else None,
            c_eval_map=c_eval_map, thr=thr_use, tau=tau_c, tw=tw_deploy,
            aux_thr=aux_th.get(aux_b) if aux_b != "none" else None,
            aux_oof_count=int(aux_counts.get(aux_b, 0)) if aux_b != "none" else None,
            oof_audit=oof_use,
            max_co_arr=mco_use, max_si_arr=test_out["max_si_all"],
            n_cand_corrob=ncand_use,
            test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
        )
        metrics_by_config[cfg_name] = m_cfg
        eval_maps[cfg_name] = emap

    # HARD SET-INCLUSION INVARIANTS!
    s_c = set(eval_maps["C"].keys())
    s_nfrz = set(eval_maps["N_frz"].keys())
    s_nsym = set(eval_maps["N_sym"].keys())
    s_d = set(eval_maps["D"].keys())
    assert s_nfrz <= s_c, f"Monotonicity violated on {ds} S{seed}: N_frz not subset of C!"
    assert s_nfrz <= s_nsym, f"Monotonicity violated on {ds} S{seed}: N_frz not subset of N_sym!"
    assert s_d <= s_c, f"Monotonicity violated on {ds} S{seed}: D not subset of C!"

    # 6. Mechanism Audits (strictly post-freeze!)

    # 6A. N monotonicity, threshold-drop added alerts (N_frz -> N_sym), funnel & theoretical upper bound
    added_frz_to_sym = []
    if thr_n < thr_c - 1e-12:
        for nid, rec in sorted(emitted_detail["N_sym"].items()):
            u = rec["uuid"]
            if u in eval_uuids and u not in eval_maps["N_frz"]:
                added_frz_to_sym.append({
                    "uuid": u,
                    "node_type": NT_NAMES[int(node_types[nid])],
                    "is_gt": bool(u in gt_uuids),
                    "tier": int(rec["tier"]),
                    "emit_win": int(rec["emit_win"]),
                    "score": round(float(rec["score"]), 6),
                    "template": id_to_tpl[int(node_tpl_id[nid])],
                })

    funnel_counts = {
        lbl: {
            "c_net_first": 0,
            "key_constructible": 0,
            "train_repeated": 0,
            "ratio_lt_1": 0,
            "dropped_at_first_frz": 0,
            "reemitted_later_frz": 0,
            "finally_vanished_frz": 0,
            "dropped_at_first_sym": 0,
            "reemitted_later_sym": 0,
            "finally_vanished_sym": 0,
            "non_terminal_c_net": 0,
        }
        for lbl in ("TP", "FP")
    }
    for nid, f_rec in test_out["c_net_first_funnel"].items():
        u = f_rec["uuid"]
        if u not in eval_uuids:
            continue
        lbl = "TP" if u in gt_uuids else "FP"
        fc = funnel_counts[lbl]
        fc["c_net_first"] += 1
        if not f_rec["is_terminal"]:
            fc["non_terminal_c_net"] += 1
        if f_rec["key_constructible"]:
            fc["key_constructible"] += 1
            if f_rec["train_repeated"]:
                fc["train_repeated"] += 1
                if f_rec["ratio_lt_1"]:
                    fc["ratio_lt_1"] += 1
                    if f_rec["dropped_at_first_frz"]:
                        fc["dropped_at_first_frz"] += 1
                        if u in eval_maps["N_frz"]:
                            fc["reemitted_later_frz"] += 1
                        else:
                            fc["finally_vanished_frz"] += 1
                    if f_rec["dropped_at_first_sym"]:
                        fc["dropped_at_first_sym"] += 1
                        if u in eval_maps["N_sym"]:
                            fc["reemitted_later_sym"] += 1
                        else:
                            fc["finally_vanished_sym"] += 1

    # Unconditional G3_ratio Netflow upper bound (fixed thr_C)
    ub_eval_uuids = {un[nid].decode("ascii") for nid in book_ub if un[nid].decode("ascii") in eval_uuids}
    c_net_tp_u = {
        r["uuid"] for nid, r in emitted_detail["C"].items()
        if int(node_types[nid]) == 2 and r["uuid"] in eval_uuids and r["uuid"] in gt_uuids
    }
    c_net_fp_u = {
        r["uuid"] for nid, r in emitted_detail["C"].items()
        if int(node_types[nid]) == 2 and r["uuid"] in eval_uuids and r["uuid"] not in gt_uuids
    }
    ub_net_audit = {
        "c_net_TP": len(c_net_tp_u),
        "c_net_FP": len(c_net_fp_u),
        "ub_vanished_net_TP": len(c_net_tp_u - ub_eval_uuids),
        "ub_vanished_net_FP": len(c_net_fp_u - ub_eval_uuids),
        "ub_remaining_net_TP": len(c_net_tp_u & ub_eval_uuids),
        "ub_remaining_net_FP": len(c_net_fp_u & ub_eval_uuids),
    }

    n_audit = {
        "thr_C": float(thr_c),
        "thr_N": float(thr_n),
        "thr_diff": round(float(thr_n - thr_c), 8),
        "thr_dropped": bool(thr_n < thr_c - 1e-12),
        "nonfinite_ratio_val": int(val_nonfin_ratio),
        "nonfinite_ratio_test": int(test_out["nonfinite_ratio_count"]),
        "monotonicity_ok": True,
        "added_frz_to_sym_count": len(added_frz_to_sym),
        "added_frz_to_sym_by_type_gt": dict(
            Counter(f"{r['node_type']}_{'TP' if r['is_gt'] else 'FP'}" for r in added_frz_to_sym)
        ),
        "added_frz_to_sym": added_frz_to_sym,
        "funnel": funnel_counts,
        "uncond_ub": ub_net_audit,
    }

    # 6B. D (cold-start Tier-2 check) audit: immediate pass, delayed T2, recovered by T1, truly lost
    d_audit = {
        lbl: {
            "c_t2_first": 0,
            "immediate_t2_pass": 0,
            "delayed_t2_later": 0,
            "recovered_by_t1_later": 0,
            "truly_lost": 0,
            "passed_via_indep_only": 0,
            "passed_via_second_only": 0,
            "passed_via_both": 0,
        }
        for lbl in ("TP", "FP")
    }
    for nid, t2r in test_out["c_t2_first_audit"].items():
        u = t2r["uuid"]
        if u not in eval_uuids:
            continue
        lbl = "TP" if u in gt_uuids else "FP"
        da = d_audit[lbl]
        da["c_t2_first"] += 1
        d_em = emitted_detail["D"].get(nid)
        if t2r["d_passed_at_first"]:
            da["immediate_t2_pass"] += 1
            if t2r["indep"] and t2r["second_ge_tw"]:
                da["passed_via_both"] += 1
            elif t2r["indep"]:
                da["passed_via_indep_only"] += 1
            else:
                da["passed_via_second_only"] += 1
        elif d_em is None:
            da["truly_lost"] += 1
        else:
            if int(d_em["tier"]) == 1:
                da["recovered_by_t1_later"] += 1
            else:
                da["delayed_t2_later"] += 1

    # 6C. Standalone auxiliary branches summary (T0, T1, T2, T3, R)
    aux_branch_audit = {}
    for k_b in AUX_BRANCHES_5:
        b_u = {un[nid].decode("ascii") for nid in book.get(k_b, {}) if un[nid].decode("ascii") in eval_uuids}
        aux_branch_audit[k_b] = {
            "oof_count": int(aux_counts.get(k_b, 0)),
            "thr": None if k_b not in aux_th else float(aux_th[k_b]),
            "silent_reason": "empty_val_oof_pool" if (k_b not in aux_th or aux_counts.get(k_b, 0) == 0) else "active",
            "standalone_TP": len(b_u & gt_uuids),
            "standalone_FP": len(b_u - gt_uuids),
            "new_over_C_TP": len((b_u - s_c) & gt_uuids),
            "new_over_C_FP": len((b_u - s_c) - gt_uuids),
        }

    # 6D. Weak-set specialized diagnostics
    cs3_subj_audit = None
    if ds == "CLEARSCOPE_E3":
        cs3_subj_audit = _build_clearscope_e3_subject_audit(
            cs3_atomic_trace=test_out["cs3_atomic_trace"],
            cs3_pair_trace=test_out["cs3_pair_trace"],
            aux_th=aux_th,
            aux_counts=aux_counts,
            aux_emit_detail=aux_emit_detail,
            tw_deploy=tw_deploy,
            test_uniq=test_uniq,
            un=un,
            node_types=node_types,
            node_tpl_id=node_tpl_id,
            id_to_tpl=id_to_tpl,
            truth=truth,
        )

    cadets_e5_t0_audit = None
    if ds == "CADETS_E5":
        cadets_e5_t0_audit = _build_cadets_e5_subject_t0_audit(
            max_t0_by_nid=test_out["max_t0_by_nid"],
            c_eval_map=c_eval_map,
            th_t0=aux_th.get("T0"),
            test_uniq=test_uniq,
            un=un,
            node_types=node_types,
            truth=truth,
        )

    cell_wall_s = round(perf_counter() - t_cell0, 4)
    rss_mib = cp1.peak_rss_mib()
    for cfg_name in CONFIGS_10:
        metrics_by_config[cfg_name]["cell_wall_s"] = cell_wall_s
        metrics_by_config[cfg_name]["peak_rss_mib"] = rss_mib

    ckpt = {
        "dataset": ds,
        "seed": int(seed),
        "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cell_wall_s": cell_wall_s,
        "val_wall_s": val_wall_s,
        "test_wall_s": test_wall_s,
        "peak_rss_mib": rss_mib,
        "train_ctx_stats": ds_ctx["train_ctx_stats"],
        "c_parity_passed": True,
        "metrics_by_config": metrics_by_config,
        "n_audit": n_audit,
        "d_audit": d_audit,
        "aux_branch_audit": aux_branch_audit,
        "cs3_subj_audit": cs3_subj_audit,
        "cadets_e5_t0_audit": cadets_e5_t0_audit,
    }
    cp1.write_json(ck_p, ckpt)

    mc = metrics_by_config
    cp1.log(
        f"[CELL {ds} S{seed}] DONE in {cell_wall_s:.1f}s (val={val_wall_s:.1f}s test={test_wall_s:.1f}s rss={rss_mib:.0f}MiB) | "
        f"C={mc['C']['TP']}/{mc['C']['FP']}({mc['C']['MCC']:.4f}) | "
        f"N_frz={mc['N_frz']['TP']}/{mc['N_frz']['FP']} | "
        f"N_sym={mc['N_sym']['TP']}/{mc['N_sym']['FP']}({mc['N_sym']['MCC']:.4f}) | "
        f"C+T3={mc['C+T3']['TP']}/{mc['C+T3']['FP']} | "
        f"N_sym+T3={mc['N_sym+T3']['TP']}/{mc['N_sym+T3']['FP']}({mc['N_sym+T3']['MCC']:.4f}) | "
        f"D={mc['D']['TP']}/{mc['D']['FP']} | "
        f"C+R={mc['C+R']['TP']}/{mc['C+R']['FP']}"
    )

    # Release per-seed large arrays immediately
    del va_scores, te_scores, cal_full, test_out, book, book_ub, configs_10_books, eval_maps
    gc.collect()
    return ckpt


# =============================================================================
# 7. State Management & Main Loop (Dataset-Grouped, Per-Cell Checkpoint Resume)
# =============================================================================

def _update_state(
    *,
    status: str,
    completed: list[str],
    current: str | None,
    t_run0: float,
    cell_walls: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> None:
    _, disk_info = check_disk_redline("state_update")
    elapsed = round(perf_counter() - t_run0, 2)
    n_done = len(completed)
    st = {
        "status": status,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "completed_count": n_done,
        "total_cells": 30,
        "current_cell": current,
        "elapsed_s": elapsed,
        "disk": disk_info,
        "completed_cells": completed,
        "cell_walls_s": cell_walls,
    }
    if extra:
        st.update(extra)
    cp1.write_json(R2C_ROOT / "state.json", st)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-run cells even if checkpoint exists")
    ap.add_argument("--cells", nargs="*", default=None, help="Optional subset e.g. CLEARSCOPE_E3:0 CADETS_E5:0")
    ap.add_argument("--skip-compile", action="store_true", help="Do not compile final deliverables at end")
    args = ap.parse_args()

    t_run0 = perf_counter()
    c_anchors = load_r2b_c_anchors()

    if args.cells:
        target_cells: list[tuple[str, int]] = []
        for tok in args.cells:
            ds_t, s_t = tok.split(":")
            target_cells.append((ds_t, int(s_t)))
    else:
        target_cells = list(ALL_30_CELLS)

    completed: list[str] = []
    cell_walls: dict[str, float] = {}
    for ds, seed in ALL_30_CELLS:
        ck_p = _ckpt_path(ds, seed)
        key = f"{ds}_s{seed}"
        if (not args.force) and ck_p.exists():
            ck = cp1.read_json(ck_p)
            completed.append(key)
            cell_walls[key] = float(ck.get("cell_wall_s", 0.0))

    _update_state(status="RUNNING", completed=completed, current=None, t_run0=t_run0, cell_walls=cell_walls)

    # Group target cells by dataset in execution order so TRAIN stats & caches load ONCE per dataset
    ds_groups: list[tuple[str, list[int]]] = []
    for ds, seed in target_cells:
        if not ds_groups or ds_groups[-1][0] != ds:
            ds_groups.append((ds, [seed]))
        else:
            ds_groups[-1][1].append(seed)

    try:
        for ds, seeds in ds_groups:
            pending_seeds = [
                s for s in seeds if args.force or (f"{ds}_s{s}" not in completed)
            ]
            if not pending_seeds:
                cp1.log(f"[DATASET {ds}] All requested seeds already checkpointed, skipping load.")
                continue

            ok_disk, disk_info = check_disk_redline(f"pre_load_{ds}")
            if not ok_disk:
                raise cp1.DiskRedlineError(f"Disk redline hit before loading {ds}: {disk_info}")

            ds_ctx = load_dataset_context(ds)
            try:
                for seed in pending_seeds:
                    key = f"{ds}_s{seed}"
                    _update_state(
                        status="RUNNING", completed=completed, current=key,
                        t_run0=t_run0, cell_walls=cell_walls,
                    )
                    ck = _run_one_cell(ds_ctx, seed, c_anchors[(ds, seed)], force=args.force)
                    if key not in completed:
                        completed.append(key)
                    cell_walls[key] = float(ck["cell_wall_s"])
                    _update_state(
                        status="RUNNING", completed=completed, current=None,
                        t_run0=t_run0, cell_walls=cell_walls,
                    )
            finally:
                # Release full dataset context before loading the next dataset
                del ds_ctx
                gc.collect()

        if len(completed) == 30 and (not args.skip_compile) and (not args.cells):
            cp1.log("[ALL 30/30 CELLS COMPLETE] Compiling r2c_cells.csv, r2c_summary.csv, R2C_REPORT_ZH.md...")
            import compile_r2c_reports as comp  # noqa: E402
            comp.compile_all()
            _update_state(
                status="DONE", completed=completed, current=None,
                t_run0=t_run0, cell_walls=cell_walls,
                extra={"reports_compiled": True},
            )
            cp1.log("[ROUND 2C COMPLETE] All 3 deliverables generated and validated!")
        else:
            _update_state(
                status="PARTIAL", completed=completed, current=None,
                t_run0=t_run0, cell_walls=cell_walls,
            )
    except cp1.DiskRedlineError as e:
        cp1.log(f"[PAUSED_DISK] {e}")
        _update_state(
            status="PAUSED_DISK", completed=completed, current=None,
            t_run0=t_run0, cell_walls=cell_walls,
            extra={"error": str(e)},
        )
        sys.exit(2)
    except Exception as e:
        import traceback
        cp1.log(f"[ERROR] {e}\n{traceback.format_exc()}")
        _update_state(
            status="ERROR", completed=completed, current=None,
            t_run0=t_run0, cell_walls=cell_walls,
            extra={"error": str(e)},
        )
        raise


if __name__ == "__main__":
    main()
