#!/usr/bin/env python3
"""Pure-CPU TC6 4-Fold Calibration 2x3 Orthogonal Ablation, D1 Decomposition,
Weak-Set Forensics (CLEARSCOPE_E3 & CADETS_E5), and Conditional G3-Only Runner.

STRICT ISOLATION:
  - Read-only input: experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/
  - All code, logs, checkpoints, TMPDIR, kernels, and deliverables written ONLY inside:
    experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/
  - Pure CPU (CUDA_VISIBLE_DEVICES=""), 4 threads, zero GPU touch, zero retraining,
    zero hyperparameter sweeps, uniform cross-dataset/cross-seed rules.
  - Hard disk redline check before every cell (. < 15 GiB or / < 3 GiB).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter
from typing import Any

# Force pure-CPU + isolated temp BEFORE importing numpy/torch/common_p1_tc6
ABL_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation")
ABL_SCRIPTS = ABL_ROOT / "scripts"
ABL_LOGS = ABL_ROOT / "logs"
ABL_CKPTS = ABL_ROOT / "checkpoints"
ABL_G3_CACHE = ABL_ROOT / "g3_cache"
ABL_KERNELS = ABL_ROOT / "kernels"
ABL_TMP = ABL_ROOT / "tmp"

for _d in (ABL_ROOT, ABL_SCRIPTS, ABL_LOGS, ABL_CKPTS, ABL_G3_CACHE, ABL_KERNELS, ABL_TMP):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TMPDIR"] = str(ABL_TMP)
os.environ["TEMP"] = str(ABL_TMP)
os.environ["TMP"] = str(ABL_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Import frozen input modules read-only and redirect writable dirs to ABL_ROOT BEFORE importing eval_stream_cell
SRC_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g")
sys.path.insert(0, str(SRC_ROOT / "scripts"))
import common_p1_tc6 as cp1  # noqa: E402

# Copy compiled C kernels read-only into ABL_KERNELS so zero writes ever happen in SRC_ROOT
for _kf in (SRC_ROOT / "kernels").iterdir():
    if _kf.is_file():
        _dst = ABL_KERNELS / _kf.name
        if not _dst.exists() or _dst.stat().st_size != _kf.stat().st_size:
            shutil.copyfile(_kf, _dst)

# Redirect all writable directories in cp1 to ABL_ROOT while preserving read-only CACHE/MODELS/EVAL!
cp1.OUT_ROOT = ABL_ROOT
cp1.SCRIPTS_DIR = ABL_SCRIPTS
cp1.KERNELS_DIR = ABL_KERNELS
cp1.LOGS_DIR = ABL_LOGS
cp1.TMP_ROOT = ABL_TMP
cp1.set_isolated_tmp_env()

import eval_stream_cell as esc  # noqa: E402
import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

SRC_CACHE_ROOT = SRC_ROOT / "cache"
SRC_MODELS_ROOT = SRC_ROOT / "models"
SRC_EVAL_ROOT = SRC_ROOT / "eval"

CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

SMOKE_CELLS: tuple[tuple[str, int], ...] = (
    ("THEIA_E5", 0),
    ("CLEARSCOPE_E5", 0),
    ("CLEARSCOPE_E3", 1),
)

# Remaining 27 cells grouped by dataset (lighter datasets first, CADETS_E5 last)
REMAINING_CELLS: tuple[tuple[str, int], ...] = (
    ("THEIA_E5", 1), ("THEIA_E5", 2), ("THEIA_E5", 3), ("THEIA_E5", 4),
    ("CLEARSCOPE_E5", 1), ("CLEARSCOPE_E5", 2), ("CLEARSCOPE_E5", 3), ("CLEARSCOPE_E5", 4),
    ("CLEARSCOPE_E3", 0), ("CLEARSCOPE_E3", 2), ("CLEARSCOPE_E3", 3), ("CLEARSCOPE_E3", 4),
    ("THEIA_E3", 0), ("THEIA_E3", 1), ("THEIA_E3", 2), ("THEIA_E3", 3), ("THEIA_E3", 4),
    ("CADETS_E3", 0), ("CADETS_E3", 1), ("CADETS_E3", 2), ("CADETS_E3", 3), ("CADETS_E3", 4),
    ("CADETS_E5", 0), ("CADETS_E5", 1), ("CADETS_E5", 2), ("CADETS_E5", 3), ("CADETS_E5", 4),
)
ALL_30_CELLS: tuple[tuple[str, int], ...] = SMOKE_CELLS + REMAINING_CELLS

WEAK_DATASETS: set[str] = {"CLEARSCOPE_E3", "CADETS_E5"}
NT_NAMES: dict[int, str] = {0: "Subject", 1: "File", 2: "Netflow"}

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0

EXPLORE_CONFIGS: tuple[str, ...] = (
    "S4_std_pooled",
    "S4_std_median_all",
    "S4_std_median_dropFB",
    "S4_rob_pooled",
    "S4_rob_median_all",
    "S4_rob_median_dropFB",
    "P1/H(frozen-P0-H-thr)",
    "P1/H+G3",
)


# =============================================================================
# 1. Disk Safety, Utilities & TC6 TRAIN-only G3_ratio Computation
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
            f"or .={info['data_free_gib']:.2f}GiB (<{DISK_REDLINE_DATA_GIB}) -> SAFE EXIT!"
        )
    return ok, info


def continuous_rank_threshold(scores: np.ndarray, r_1based: float) -> float:
    """Linear interpolation on descending order statistics at continuous 1-based rank r_1based.
    Descending order statistics: x_(1) >= x_(2) >= ... >= x_(n) (r=6 matches np.partition(x, -6)[-6]).
    """
    n = int(scores.size)
    if n == 0:
        return 0.0
    r = max(1.0, min(float(n), float(r_1based)))
    lo = int(math.floor(r))  # 1-based >= 1
    hi = int(math.ceil(r))   # 1-based <= n
    idx_lo = n - lo
    idx_hi = n - hi
    if idx_lo == idx_hi:
        return float(np.partition(scores, idx_lo)[idx_lo])
    part = np.partition(scores, (idx_hi, idx_lo))
    v_lo = float(part[idx_lo])
    v_hi = float(part[idx_hi])
    frac = r - float(lo)
    return (1.0 - frac) * v_lo + frac * v_hi


CHAR_NGRAM_BUCKETS = 2048


def _hash_ngram(s: str, buckets: int = CHAR_NGRAM_BUCKETS) -> int:
    h = hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return 1 + (int.from_bytes(h, "little") % buckets)


def _extract_parent_prefix(nt: int, tpl_str: str) -> str:
    """Exact mirror of features11b._extract_parent_prefix (generic cross-OS structural prefix)."""
    body = tpl_str.split(":", 1)[1] if ":" in tpl_str else tpl_str
    if nt == 1:
        parts = [p for p in body.split("/") if p]
        if len(parts) <= 1:
            return "file:/"
        return "file:/" + "/".join(parts[:-1][:3])
    if nt == 2:
        if "->" in body:
            a, b = body.split("->", 1)
        else:
            a, b = body, ""
        sa = a.split(":")[0] if ":" in a else a
        sb = b.split(":")[0] if ":" in b else b
        pb = b.split(":")[1] if ":" in b else ""
        pb_cls = pb if pb.startswith("port_EPHEM") else ("port_NUM" if pb.startswith("port_") else "port_NONE")
        return f"net:{sa}->{sb}:{pb_cls}"
    parts = [p for p in body.split("/") if p]
    if len(parts) <= 1:
        return "subj:" + (parts[0] if parts else "")
    return "subj:/" + "/".join(parts[:-1][:2])


def _extract_char_ngrams(tpl_str: str) -> list[str]:
    body = tpl_str.split(":", 1)[1] if ":" in tpl_str else tpl_str
    s = f"^{body}$"
    out: list[str] = []
    n = len(s)
    for k in (3, 4):
        if n >= k:
            for i in range(n - k + 1):
                out.append(s[i : i + k])
    return out


def compute_or_load_tc6_g3_tpl_ratio(ds: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute strictly TC6 TRAIN-only G3_ratio per template id (compact ~1-5MB cache in ABL_G3_CACHE).
    Exact mirror of features11b.build_semantic_tables_train_only + common11c.build_netflow_gamma_variants:
      - Subject (0) and File (1): ratio = 1.0
      - TRAIN-seen Netflow (2, tpl_tr_cnt > 0): c_eff = tpl_tr_cnt -> gamma_cont == gamma_orig -> ratio = 1.0
      - TRAIN-unseen Netflow (2, tpl_tr_cnt == 0): gamma_orig = 1.0,
        c_eff = (tpl_ng_cov ** 2) * (0.5 * parent_tr_cnt + 0.1 * tpl_cat_cnt),
        gamma_cont = float32(1 / (1 + log1p(c_eff))), ratio = gamma_cont / gamma_orig.
    """
    npy_p = ABL_G3_CACHE / f"{ds}_tpl_g3_ratio.npy"
    meta_p = ABL_G3_CACHE / f"{ds}_tpl_g3_meta.json"
    if npy_p.exists() and meta_p.exists():
        return np.load(npy_p), cp1.read_json(meta_p)

    t0 = perf_counter()
    cdir = SRC_CACHE_ROOT / ds
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.asarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.asarray(nm["node_tpl_id"], dtype=np.int32)
        node_cat_id = np.asarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.asarray(nm["node_train_tpl_count"], dtype=np.int64)
        node_gamma = np.asarray(nm["node_gamma"], dtype=np.float32)
    vocab = cp1.read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    num_tpls = len(id_to_tpl)
    num_cats = len(vocab["id_to_cat"])

    with np.load(cdir / "events_train.npz") as ztr:
        tr_src = np.asarray(ztr["src"], dtype=np.int32)
        tr_dst = np.asarray(ztr["dst"], dtype=np.int32)

    tr_ep = np.concatenate([tr_src, tr_dst])
    tpl_tr_cnt = np.bincount(node_tpl_id[tr_ep], minlength=num_tpls).astype(np.int64)
    # Parity check against frozen cache's node_train_tpl_count
    assert np.array_equal(tpl_tr_cnt[node_tpl_id], node_train_tpl_count), (
        f"G3 TRAIN tpl count mismatch on {ds}!"
    )

    tpl_nt = np.zeros(num_tpls, dtype=np.int8)
    tpl_parent: list[str] = [""] * num_tpls
    for tid, tstr in enumerate(id_to_tpl):
        if tstr.startswith("file:"):
            nt = 1
        elif tstr.startswith("netflow:"):
            nt = 2
        else:
            nt = 0
        tpl_nt[tid] = nt
        tpl_parent[tid] = _extract_parent_prefix(nt, tstr)

    parent_tr_cnt: Counter[str] = Counter()
    for tid in range(num_tpls):
        c = int(tpl_tr_cnt[tid])
        if c > 0:
            parent_tr_cnt[tpl_parent[tid]] += c

    cat_tr_cnt = np.bincount(node_cat_id[tr_ep], minlength=num_cats).astype(np.int64)
    tpl_cat_cnt = np.zeros(num_tpls, dtype=np.int64)
    np.maximum.at(tpl_cat_cnt, node_tpl_id, cat_tr_cnt[node_cat_id])

    ng_tr_seen: set[int] = set()
    for tid in range(num_tpls):
        if int(tpl_tr_cnt[tid]) <= 0:
            continue
        for ng in set(_extract_char_ngrams(id_to_tpl[tid])):
            ng_tr_seen.add(_hash_ngram(ng))

    tpl_ng_cov = np.zeros(num_tpls, dtype=np.float32)
    net_unseen_tids = np.flatnonzero((tpl_nt == 2) & (tpl_tr_cnt == 0))
    for tid in net_unseen_tids.tolist():
        raw_ngs = _extract_char_ngrams(id_to_tpl[tid])
        hids = sorted({_hash_ngram(ng) for ng in raw_ngs})
        if hids:
            tpl_ng_cov[tid] = float(sum(1 for h in hids if h in ng_tr_seen)) / float(len(hids))
        else:
            tpl_ng_cov[tid] = 0.0

    tpl_par_arr = np.zeros(num_tpls, dtype=np.float64)
    for tid in net_unseen_tids.tolist():
        tpl_par_arr[tid] = float(parent_tr_cnt.get(tpl_parent[tid], 0))

    gamma_orig_tpl = np.ones(num_tpls, dtype=np.float32)
    seen_p = ((tpl_nt == 1) | (tpl_nt == 2)) & (tpl_tr_cnt > 0)
    gamma_orig_tpl[seen_p] = (1.0 / (1.0 + np.log1p(tpl_tr_cnt[seen_p].astype(np.float64)))).astype(np.float32)
    assert np.allclose(gamma_orig_tpl[node_tpl_id], node_gamma, atol=1e-7), f"G3 gamma_orig mismatch on {ds}!"

    gamma_cont_tpl = gamma_orig_tpl.copy()
    if net_unseen_tids.size > 0:
        c_eff_u = (tpl_ng_cov[net_unseen_tids].astype(np.float64) ** 2) * (
            0.5 * tpl_par_arr[net_unseen_tids] + 0.1 * tpl_cat_cnt[net_unseen_tids].astype(np.float64)
        )
        gamma_cont_tpl[net_unseen_tids] = (1.0 / (1.0 + np.log1p(c_eff_u))).astype(np.float32)

    ratio_g3_tpl = np.ones(num_tpls, dtype=np.float64)
    net_all_m = (tpl_nt == 2)
    ratio_g3_tpl[net_all_m] = gamma_cont_tpl[net_all_m].astype(np.float64) / np.maximum(
        gamma_orig_tpl[net_all_m].astype(np.float64), 1e-12
    )

    # Sanity stats
    net_unseen_ratios = ratio_g3_tpl[net_unseen_tids]
    meta = {
        "dataset": ds,
        "num_tpls": int(num_tpls),
        "num_netflow_tpls": int(net_all_m.sum()),
        "num_netflow_unseen_tpls": int(net_unseen_tids.size),
        "num_netflow_damped_tpls": int((net_unseen_ratios < 0.999999).sum()) if net_unseen_tids.size else 0,
        "min_ratio": float(net_unseen_ratios.min()) if net_unseen_tids.size else 1.0,
        "median_unseen_ratio": float(np.median(net_unseen_ratios)) if net_unseen_tids.size else 1.0,
        "build_sec": round(perf_counter() - t0, 3),
    }
    tmp_npy = ABL_G3_CACHE / f".{ds}_tpl_g3_ratio.{os.getpid()}.npy"
    np.save(tmp_npy, ratio_g3_tpl)
    os.replace(tmp_npy, npy_p)
    cp1.write_json(meta_p, meta)
    cp1.log(
        f"  [G3 {ds}] built TRAIN-only ratio in {meta['build_sec']}s: "
        f"net_tpls={meta['num_netflow_tpls']:,} unseen={meta['num_netflow_unseen_tpls']:,} "
        f"damped={meta['num_netflow_damped_tpls']:,} med_ratio={meta['median_unseen_ratio']:.4f}"
    )
    del tr_src, tr_dst, tr_ep
    gc.collect()
    return ratio_g3_tpl, meta


# =============================================================================
# 2. Streaming Engine with G3-Only & Unlabeled Closed-Window Forensics Hooks
# =============================================================================

def run_stream_extended(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    bundle: dict[str, Any],
    node_seen: np.ndarray,
    un: np.ndarray,
    cal_pot: Any,
    m_pot: dict[str, Any],
    config_specs: dict[str, dict[str, Any]],
    ratio_g3: np.ndarray | None = None,
    vb_s_attr_by_nid: np.ndarray | None = None,
    vc_zstd: Any | None = None,
    vc_sknn: Any | None = None,
    vc_fus: Any | None = None,
    t_test_end_ns: int | None = None,
    collect_null_only: bool = False,
    track_val_m: bool = False,
    forensics_spec: dict[str, Any] | None = None,
    tick_ns: int = cp1.WINDOW_NS_15M,
) -> dict[str, Any]:
    """Exact mirror of eval_stream_cell.run_strict_causal_stream_configs with optional:
      1. per-config `use_g3=True` (symmetric Netflow attribution ratio_g3),
      2. `track_val_m=True` (records peak co_raw's co-origin cluster size `m` & key for CADETS_E3 VAL boundary audit),
      3. `forensics_spec` (strictly UNLABELED closed-window peak summary + D1 trigger/cluster stats +
         unemitted seen-subject Tier-2 candidates; ZERO GT read inside this function!).
    """
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_gamma = bundle["node_gamma"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)

    if n_e == 0:
        return {
            "configs": {
                cname: {
                    "emitted_alerts": {},
                    "max_co_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_si_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_ext_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "ever_term_by_nid": np.zeros(num_nodes, dtype=np.bool_),
                    "n_candidates_corrob": 0,
                }
                for cname in config_specs
            },
            "val_m_info": {},
            "forensics": None,
            "wall_s": round(perf_counter() - t0, 4),
        }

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

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, node_gamma)
    qp_all = cal_pot.transform(x_all)
    if not np.all(np.isfinite(qp_all)):
        raise RuntimeError("NaN/Inf detected in POT-transformed edge scores qp_all!")

    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)

    need_vc = (
        (not collect_null_only)
        and (vc_zstd is not None)
        and (vc_sknn is not None)
        and (vc_fus is not None)
        and (vb_s_attr_by_nid is not None)
    )
    vc_streamer = cp1.CausalViewCStreamerR10M(num_nodes, node_types, num_rels=cp1.NUM_RELS_R10M, zstd=vc_zstd)

    cfg_state: dict[str, dict[str, Any]] = {
        cname: {
            "emitted_alerts": {},
            "max_co_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "max_si_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "max_ext_by_nid": np.zeros(num_nodes, dtype=np.float64),
            "ever_term_by_nid": np.zeros(num_nodes, dtype=np.bool_),
            "corrob_nodes_seen": set(),
        }
        for cname in config_specs
    }

    tw_p = float(m_pot["weak"])
    st_p = float(m_pot["strong"])
    pr_p = float(m_pot["pair"])
    if not collect_null_only:
        taus_set = {round(float(spec["tau"]), 12) for spec in config_specs.values()}
        assert len(taus_set) == 1, f"Shared-horizon batch must share identical tau, got {taus_set}"
        min_tau = float(next(iter(config_specs.values()))["tau"])
    else:
        min_tau = 0.0

    # Optional VAL boundary m tracking (only records nodes with co_raw > 0)
    val_peak_co_raw: dict[int, float] = {}
    val_peak_m: dict[int, int] = {}
    val_peak_key: dict[int, tuple[Any, ...]] = {}
    val_peak_co_d1: dict[int, float] = {}

    # Optional strictly-UNLABELED closed-window forensics state on test_uniq
    f_state: dict[str, Any] | None = None
    if forensics_spec is not None:
        test_uniq = np.asarray(forensics_spec["test_uniq"], dtype=np.int32)
        n_tu = int(test_uniq.size)
        n2t = np.full(num_nodes, -1, dtype=np.int32)
        n2t[test_uniq] = np.arange(n_tu, dtype=np.int32)
        f_cfg_name = str(forensics_spec["primary_cfg"])
        f_thr_p1_h = float(forensics_spec["thr_P1_H"])
        f_thr_p0_h = float(forensics_spec["thr_P0_H"])
        f_tau_h = float(forensics_spec["tau_H"])
        f_thr_p1_hnf = float(forensics_spec["thr_P1_Hnf"])
        f_thr_p0_hnf = float(forensics_spec["thr_P0_Hnf"])
        f_tau_hnf = float(forensics_spec["tau_Hnf"])
        f_state = {
            "test_uniq": test_uniq,
            "n2t": n2t,
            "primary_cfg": f_cfg_name,
            "thr_P1_H": f_thr_p1_h,
            "thr_P0_H": f_thr_p0_h,
            "tau_H": f_tau_h,
            "thr_P1_Hnf": f_thr_p1_hnf,
            "thr_P0_Hnf": f_thr_p0_hnf,
            "tau_Hnf": f_tau_hnf,
            # Global max raw S2_mean per active node (for bare F2 ranking across test_uniq)
            "global_max_raw_s2": np.full(n_tu, -1e9, dtype=np.float32),
            # Same-window peak summary (ALL fields strictly from the SAME closed window best_win[i]!)
            # Stage encoding (strictly monotonic progression within a single closed window):
            #   0: active only (never q>=tw & attr>=tw)
            #   1: incident edge passed weak candidate (q>=tw & attr>=tw) in window, co_raw == 0
            #   2: co_raw > 0, co_raw <= thr_P1_H
            #   3: co_raw > thr_P1_H, but co_d1 <= thr_P1_H (D1 killed!)
            #   4: co_d1 > thr_P1_H (t1_pre passive), V1 vetoed (u < 0.99)
            #   5: Subject not T1, si > tau_H & si > 0, blocked ONLY by node_seen == True
            #   6: Emitted (Tier-1 or Tier-2) under primary_cfg (P1/H)
            "best_stage": np.zeros(n_tu, dtype=np.int8),
            "best_tie": np.full(n_tu, -1e9, dtype=np.float64),
            "best_win": np.full(n_tu, -1, dtype=np.int64),
            "best_raw_s2": np.full(n_tu, np.nan, dtype=np.float32),
            "best_x": np.full(n_tu, np.nan, dtype=np.float32),
            "best_q": np.full(n_tu, np.nan, dtype=np.float32),
            "best_si": np.zeros(n_tu, dtype=np.float32),
            "best_co_raw": np.zeros(n_tu, dtype=np.float32),
            "best_co_d1": np.zeros(n_tu, dtype=np.float32),
            "best_m": np.ones(n_tu, dtype=np.int32),
            "best_vc_u": np.full(n_tu, np.nan, dtype=np.float32),
            # Independent same-window seen-subject Tier-2 candidate flags (strictly same-window!)
            "seen_t2_cand_H": np.zeros(n_tu, dtype=np.bool_),
            "seen_t2_cand_Hnf": np.zeros(n_tu, dtype=np.bool_),
            "seen_t2_max_si_H": np.zeros(n_tu, dtype=np.float32),
            # D1 anatomy trackers (per-node sets & top co-origin cluster aggregates; unlabeled!)
            "d1_m_gt1_nids": set(),
            "d1_m_gt1_above_p0_H_nids": set(),
            "d1_dropped_below_p0_H_nids": set(),
            "d1_recrossed_p1_H_nids": set(),
            "d1_m_gt1_above_p0_Hnf_nids": set(),
            "d1_dropped_below_p0_Hnf_nids": set(),
            "d1_recrossed_p1_Hnf_nids": set(),
            # Co-origin cluster records keyed by co-origin tuple
            "clusters": {},
            # Unlabeled peak V1 u for any passive node that ever reached t1_pre (or near it)
            "max_co_raw_by_tu": np.zeros(n_tu, dtype=np.float32),
            "max_co_d1_by_tu": np.zeros(n_tu, dtype=np.float32),
            "max_q_by_tu": np.zeros(n_tu, dtype=np.float32),
            "vc_u_eval_by_nid": {},
        }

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
            sc_w = sc_s[s0:e0]
            x_w = x_all[s0:e0]
            qp_w = qp_all[s0:e0]

            np.maximum.at(max_tl_causal, w_src, w_tl)
            np.maximum.at(max_tl_causal, w_dst, w_tl)
            vc_streamer.ingest_window(w_src, w_dst, w_cnt, w_rel, deg_causal_out=deg_causal)

            w_si_s = node_gamma[w_src].astype(np.float64) * qp_w
            w_si_d = node_gamma[w_dst].astype(np.float64) * qp_w
            for cname, cspec in config_specs.items():
                st_d = cfg_state[cname]
                if cspec.get("use_g3") and ratio_g3 is not None:
                    np.maximum.at(st_d["max_si_by_nid"], w_src, w_si_s * ratio_g3[w_src])
                    np.maximum.at(st_d["max_si_by_nid"], w_dst, w_si_d * ratio_g3[w_dst])
                else:
                    np.maximum.at(st_d["max_si_by_nid"], w_src, w_si_s)
                    np.maximum.at(st_d["max_si_by_nid"], w_dst, w_si_d)

            # Update unlabeled forensics global_max_raw_s2 & stage 0/1/5 baseline for this closed window
            if f_state is not None:
                n2t = f_state["n2t"]
                ts_w = n2t[w_src]
                td_w = n2t[w_dst]
                # Vectorized per-window maxima on local unique nodes in window w_cur
                w_nodes = np.unique(np.concatenate([w_src, w_dst]))
                w_tu = n2t[w_nodes]
                np.maximum.at(f_state["global_max_raw_s2"], ts_w, sc_w)
                np.maximum.at(f_state["global_max_raw_s2"], td_w, sc_w)
                np.maximum.at(f_state["max_q_by_tu"], ts_w, qp_w.astype(np.float32))
                np.maximum.at(f_state["max_q_by_tu"], td_w, qp_w.astype(np.float32))

                # Fast same-window per-node peak raw_s2, x, q, si, cand_flag using local index
                n_wn = int(w_nodes.size)
                loc_s = np.searchsorted(w_nodes, w_src)
                loc_d = np.searchsorted(w_nodes, w_dst)
                w_raw_max = np.full(n_wn, -1e9, dtype=np.float32)
                w_x_max = np.full(n_wn, -1e9, dtype=np.float32)
                w_q_max = np.full(n_wn, -1e9, dtype=np.float32)
                np.maximum.at(w_raw_max, loc_s, sc_w)
                np.maximum.at(w_raw_max, loc_d, sc_w)
                np.maximum.at(w_x_max, loc_s, x_w)
                np.maximum.at(w_x_max, loc_d, x_w)
                np.maximum.at(w_q_max, loc_s, qp_w.astype(np.float32))
                np.maximum.at(w_q_max, loc_d, qp_w.astype(np.float32))
                w_si_node = (node_gamma[w_nodes].astype(np.float64) * w_q_max.astype(np.float64)).astype(np.float32)

                # Candidate edge check in w_cur: q >= tw & max(g_s, g_d)*q >= tw & endpoint gamma*q >= tw
                w_max_attr = np.maximum(w_si_s, w_si_d)
                w_cand_e = (qp_w >= tw_p) & (w_max_attr >= tw_p)
                w_cand_node = np.zeros(n_wn, dtype=np.bool_)
                if np.any(w_cand_e):
                    ce_idx = np.flatnonzero(w_cand_e)
                    w_cand_node[loc_s[ce_idx[w_si_s[ce_idx] >= tw_p]]] = True
                    w_cand_node[loc_d[ce_idx[w_si_d[ce_idx] >= tw_p]]] = True

                # Update stage 0/1 strictly for nodes whose best_stage <= 1
                st_cur = f_state["best_stage"][w_tu]
                new_st = w_cand_node.astype(np.int8)  # 0 or 1
                new_tie = np.where(w_cand_node, w_si_node.astype(np.float64), w_q_max.astype(np.float64) + 1e-4 * w_raw_max.astype(np.float64))
                upd_m = (new_st > st_cur) | ((new_st == st_cur) & (st_cur <= 1) & (new_tie > f_state["best_tie"][w_tu]))
                if np.any(upd_m):
                    ui = np.flatnonzero(upd_m)
                    tu_u = w_tu[ui]
                    f_state["best_stage"][tu_u] = new_st[ui]
                    f_state["best_tie"][tu_u] = new_tie[ui]
                    f_state["best_win"][tu_u] = w_cur
                    f_state["best_raw_s2"][tu_u] = w_raw_max[ui]
                    f_state["best_x"][tu_u] = w_x_max[ui]
                    f_state["best_q"][tu_u] = w_q_max[ui]
                    f_state["best_si"][tu_u] = w_si_node[ui]
                    f_state["best_co_raw"][tu_u] = 0.0
                    f_state["best_co_d1"][tu_u] = 0.0
                    f_state["best_m"][tu_u] = 1
                    f_state["best_vc_u"][tu_u] = np.nan

            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start = int(w_starts[hz_ptr])
            hz_end = e0

            has_cand = bool(np.any(qp_w >= tw_p))
            if not has_cand and not collect_null_only:
                sub_s_m = node_types[w_src] == 0
                sub_d_m = node_types[w_dst] == 0
                if (np.any(sub_s_m) and float(w_si_s[sub_s_m].max()) > min_tau) or (
                    np.any(sub_d_m) and float(w_si_d[sub_d_m].max()) > min_tau
                ):
                    has_cand = True
            if not has_cand:
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = esc._slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                node_gamma, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )

            evp = tf.eval_split_m1b_v2(
                g_hz, hz_uniq, qp_hz, tw_p, st_p, pr_p, hz_hours,
                enable_proc_bridge=False, max_proc_fanout=16,
            )
            best_p, edges_p, keys_p, ms_p = esc._attribution(g_hz, evp, qp_hz, tw_p, un)

            term_hz = np.zeros(hz_uniq.size, dtype=np.bool_)
            ext_hz = np.zeros(hz_uniq.size, dtype=np.float64)
            if best_p:
                pb = np.searchsorted(hz_uniq, list(best_p))
                term_hz[pb] = [v["is_terminal"] for v in best_p.values()]
                ext_hz[pb] = [v["gamma_ext"] for v in best_p.values()]

            co_raw = evp["corrob_arr"]
            si_raw = evp["single_attr"]

            # Optional VAL boundary m tracking for CADETS_E3
            if track_val_m:
                pos_nz = np.flatnonzero(co_raw > 0.0)
                if pos_nz.size > 0:
                    co_d1_tmp = esc._apply_damping(co_raw, hz_uniq, "D1", ms_p)
                    for p_i in pos_nz.tolist():
                        nid = int(hz_uniq[p_i])
                        cv = float(co_raw[p_i])
                        if cv > val_peak_co_raw.get(nid, -1.0):
                            val_peak_co_raw[nid] = cv
                            val_peak_co_d1[nid] = float(co_d1_tmp[p_i])
                            val_peak_m[nid] = int(ms_p.get(nid, 1))
                            val_peak_key[nid] = keys_p.get(nid, ("node", nid))

            reg_max_tl_by_node: dict[int, int] = {}
            if not collect_null_only and evp["regions"]:
                tl_hz = ev_hz["t_last"]
                src_hz_a = ev_hz["src"]
                dst_hz_a = ev_hz["dst"]
                for reg in evp["regions"]:
                    if not reg:
                        continue
                    r_arr = np.fromiter(reg, dtype=np.int64, count=len(reg))
                    r_tl = int(tl_hz[r_arr].max())
                    for e_id in reg:
                        u_n = int(src_hz_a[e_id])
                        v_n = int(dst_hz_a[e_id])
                        if r_tl > reg_max_tl_by_node.get(u_n, -1):
                            reg_max_tl_by_node[u_n] = r_tl
                        if r_tl > reg_max_tl_by_node.get(v_n, -1):
                            reg_max_tl_by_node[v_n] = r_tl

            vc_u_cache_win: dict[int, float] = {}
            co_cache_dm: dict[str, np.ndarray] = {}

            for cname, cspec in config_specs.items():
                st_d = cfg_state[cname]
                dm = cspec["damp_mode"]
                ug3 = bool(cspec.get("use_g3", False))
                if dm not in co_cache_dm:
                    co_cache_dm[dm] = esc._apply_damping(co_raw, hz_uniq, dm, ms_p)
                co_hz = co_cache_dm[dm]
                si_hz = si_raw
                ext_s = ext_hz
                if ug3 and ratio_g3 is not None:
                    rat_hz = ratio_g3[hz_uniq]
                    co_hz = co_hz * rat_hz
                    si_hz = si_raw * rat_hz
                    ext_s = ext_hz * rat_hz

                np.maximum.at(st_d["max_co_by_nid"], hz_uniq, co_hz)
                np.maximum.at(st_d["max_si_by_nid"], hz_uniq, si_hz)
                np.maximum.at(st_d["max_ext_by_nid"], hz_uniq, ext_s)
                if np.any(term_hz):
                    st_d["ever_term_by_nid"][hz_uniq[term_hz]] = True
                if not collect_null_only:
                    pos_co = np.flatnonzero(co_hz > 0.0)
                    if pos_co.size:
                        st_d["corrob_nodes_seen"].update(hz_uniq[pos_co].tolist())

                if collect_null_only:
                    continue

                thr_v = float(cspec["thr"])
                tau_v = float(cspec["tau"])
                t1_pre = (co_hz > thr_v) & (co_hz > 0.0)
                t2_hz = (~t1_pre) & hz_sub_m & (~node_seen[hz_uniq]) & (si_hz > tau_v) & (si_hz > 0.0)

                emitted = st_d["emitted_alerts"]
                pass_pos = [p for p in np.flatnonzero(t1_pre & (~hz_sub_m)).tolist() if int(hz_uniq[p]) not in emitted]
                veto_hz = np.ones(hz_uniq.size, dtype=np.bool_)
                if pass_pos and need_vc:
                    need_nids = [int(hz_uniq[p]) for p in pass_pos if int(hz_uniq[p]) not in vc_u_cache_win]
                    if need_nids:
                        q_arr = np.asarray(need_nids, dtype=np.int32)
                        Z_q = vc_streamer.materialize(q_arr)
                        nt_q = node_types[q_arr]
                        s_str_q = vc_sknn.score(Z_q, nt_q)
                        s_attr_q = vb_s_attr_by_nid[q_arr]
                        _, _, u_q = vc_fus.transform_u(s_attr_q, s_str_q, nt_q)
                        for nid_i, uv in zip(need_nids, u_q.tolist()):
                            vc_u_cache_win[nid_i] = float(uv)
                    for p in pass_pos:
                        veto_hz[p] = vc_u_cache_win[int(hz_uniq[p])] >= 0.99

                t1_hz = t1_pre & veto_hz
                al_hz = t1_hz | t2_hz
                new_positions = np.flatnonzero(al_hz).tolist()
                if new_positions:
                    emit_proc_ms = (perf_counter() - t_w0) * 1000.0
                    for pos in new_positions:
                        nid = int(hz_uniq[pos])
                        if nid in emitted:
                            continue
                        tier_v = 1 if bool(t1_hz[pos]) else 2
                        e_attr = edges_p.get(nid, -1)
                        if tier_v == 2:
                            e_attr = esc._incident_best_edge(g_hz, nid, qp_hz, un)
                        q1_key = esc._coorigin_key(g_hz, nid, e_attr)

                        if tier_v == 1 and nid in reg_max_tl_by_node:
                            ev_t_ns = int(reg_max_tl_by_node[nid])
                        elif e_attr >= 0:
                            ev_t_ns = int(g_hz.t_last[e_attr])
                        else:
                            ev_t_ns = int(max_tl_causal[nid])
                        if ev_t_ns > window_end_ns:
                            ev_t_ns = window_end_ns

                        if tier_v == 1:
                            aq_score = 1000.0 + float(co_hz[pos]) / max(thr_v, 1e-6)
                        else:
                            aq_score = 500.0 + float(si_hz[pos]) / max(tau_v, 1e-6)

                        emitted[nid] = {
                            "nid": nid,
                            "uuid": un[nid].decode("ascii"),
                            "emit_win": w_cur,
                            "tier": tier_v,
                            "score": float(co_hz[pos] if tier_v == 1 else si_hz[pos]),
                            "aq_score": float(aq_score),
                            "co": float(co_hz[pos]),
                            "si": float(si_hz[pos]),
                            "event_time_ns": ev_t_ns,
                            "window_end_ns": int(window_end_ns),
                            "emit_time_ns": int(window_end_ns),
                            "emitted_pre_test_end": bool(is_pre_test_end),
                            "window_close_to_emit_ms": round(emit_proc_ms, 4),
                            "q1_group_tuple": q1_key,
                        }

                # Strictly unlabeled forensics hook on primary_cfg (P1/H) inside THIS closed window
                if f_state is not None and cname == f_state["primary_cfg"]:
                    co_d1 = co_hz  # D1, G0
                    n2t = f_state["n2t"]
                    hz_tu = n2t[hz_uniq]
                    valid_hz = hz_tu >= 0
                    if np.any(valid_hz):
                        np.maximum.at(f_state["max_co_raw_by_tu"], hz_tu[valid_hz], co_raw[valid_hz].astype(np.float32))
                        np.maximum.at(f_state["max_co_d1_by_tu"], hz_tu[valid_hz], co_d1[valid_hz].astype(np.float32))
                    for nid_i, uv in vc_u_cache_win.items():
                        prev_u = f_state["vc_u_eval_by_nid"].get(nid_i)
                        if prev_u is None or uv > prev_u:
                            f_state["vc_u_eval_by_nid"][nid_i] = uv

                    # 1. D1 trigger / drop / recross & co-origin cluster tracking (unlabeled)
                    if ms_p:
                        pos_ms = np.searchsorted(hz_uniq, list(ms_p))
                        thr_p0_h = f_state["thr_P0_H"]
                        thr_p1_h = f_state["thr_P1_H"]
                        thr_p0_hnf = f_state["thr_P0_Hnf"]
                        thr_p1_hnf = f_state["thr_P1_Hnf"]
                        # Group nodes in this window by co-origin key for cluster stats
                        win_grp: dict[tuple[Any, ...], list[tuple[int, float, float]]] = defaultdict(list)
                        for p_i, (nid_m, m_val) in zip(pos_ms.tolist(), ms_p.items()):
                            cr = float(co_raw[p_i])
                            cd = float(co_d1[p_i])
                            if cr <= 0.0:
                                continue
                            f_state["d1_m_gt1_nids"].add(nid_m)
                            if cr > thr_p0_h:
                                f_state["d1_m_gt1_above_p0_H_nids"].add(nid_m)
                                if cd <= thr_p0_h:
                                    f_state["d1_dropped_below_p0_H_nids"].add(nid_m)
                                    if cd > thr_p1_h:
                                        f_state["d1_recrossed_p1_H_nids"].add(nid_m)
                            if cr > thr_p0_hnf:
                                f_state["d1_m_gt1_above_p0_Hnf_nids"].add(nid_m)
                                if cd <= thr_p0_hnf:
                                    f_state["d1_dropped_below_p0_Hnf_nids"].add(nid_m)
                                    if cd > thr_p1_hnf:
                                        f_state["d1_recrossed_p1_Hnf_nids"].add(nid_m)
                            ck = keys_p.get(nid_m)
                            if ck is not None and isinstance(ck, tuple) and len(ck) == 5:
                                win_grp[ck].append((nid_m, cr, cd))
                        for ck, members in win_grp.items():
                            above_p0 = sum(1 for _, cr, _ in members if cr > thr_p0_h)
                            if above_p0 == 0 and len(members) < 5:
                                continue
                            rec_c = f_state["clusters"].get(ck)
                            if rec_c is None:
                                rec_c = {
                                    "key": ck,
                                    "max_m": 0,
                                    "nids": set(),
                                    "nids_above_p0_H": set(),
                                    "nids_surv_d1_p1_H": set(),
                                    "max_co_raw": 0.0,
                                    "max_co_d1": 0.0,
                                }
                                f_state["clusters"][ck] = rec_c
                            if len(members) > rec_c["max_m"]:
                                rec_c["max_m"] = len(members)
                            for nid_m, cr, cd in members:
                                rec_c["nids"].add(nid_m)
                                if cr > thr_p0_h:
                                    rec_c["nids_above_p0_H"].add(nid_m)
                                if cd > thr_p1_h:
                                    rec_c["nids_surv_d1_p1_H"].add(nid_m)
                                if cr > rec_c["max_co_raw"]:
                                    rec_c["max_co_raw"] = cr
                                if cd > rec_c["max_co_d1"]:
                                    rec_c["max_co_d1"] = cd

                    # 2. Same-window seen-subject Tier-2 candidates (unlabeled; checked strictly in THIS window!)
                    seen_t2_h = (~t1_pre) & hz_sub_m & node_seen[hz_uniq] & (si_hz > f_state["tau_H"]) & (si_hz > 0.0)
                    if np.any(seen_t2_h):
                        p_st2 = np.flatnonzero(seen_t2_h)
                        tu_st2 = hz_tu[p_st2]
                        ok_t = tu_st2 >= 0
                        if np.any(ok_t):
                            tu_st2 = tu_st2[ok_t]
                            p_st2 = p_st2[ok_t]
                            f_state["seen_t2_cand_H"][tu_st2] = True
                            np.maximum.at(f_state["seen_t2_max_si_H"], tu_st2, si_hz[p_st2].astype(np.float32))
                    seen_t2_hnf = (~t1_pre) & hz_sub_m & node_seen[hz_uniq] & (si_hz > f_state["tau_Hnf"]) & (si_hz > 0.0)
                    if np.any(seen_t2_hnf):
                        tu_st2n = hz_tu[np.flatnonzero(seen_t2_hnf)]
                        tu_st2n = tu_st2n[tu_st2n >= 0]
                        if tu_st2n.size:
                            f_state["seen_t2_cand_Hnf"][tu_st2n] = True

                    # 3. Same-window deepest stage update (for nodes with co_raw > 0 OR al_hz OR seen_t2_h)
                    interesting = (co_raw > 0.0) | al_hz | seen_t2_h
                    if np.any(interesting):
                        # Compute exact same-window raw_s2, x, q on hz edges only for interesting nodes
                        int_pos = np.flatnonzero(interesting)
                        int_nids = hz_uniq[int_pos]
                        # Build fast lookup for raw_s2 / x / q in hz for these interesting nodes
                        hz_sc = sc_s[hz_start:hz_end]
                        hz_x = x_all[hz_start:hz_end]
                        int_set = set(int_nids.tolist())
                        hz_raw_map: dict[int, float] = {}
                        hz_x_map: dict[int, float] = {}
                        hz_q_map: dict[int, float] = {}
                        # Only scan edges touching interesting nodes if small, else vectorized
                        if len(int_set) > 0:
                            is_s = np.isin(ev_hz["src"], int_nids)
                            is_d = np.isin(ev_hz["dst"], int_nids)
                            e_hit = np.flatnonzero(is_s | is_d)
                            for ei in e_hit.tolist():
                                u_n = int(ev_hz["src"][ei])
                                v_n = int(ev_hz["dst"][ei])
                                sv = float(hz_sc[ei])
                                xv = float(hz_x[ei])
                                qv = float(qp_hz[ei])
                                if u_n in int_set:
                                    if sv > hz_raw_map.get(u_n, -1e9): hz_raw_map[u_n] = sv
                                    if xv > hz_x_map.get(u_n, -1e9): hz_x_map[u_n] = xv
                                    if qv > hz_q_map.get(u_n, -1e9): hz_q_map[u_n] = qv
                                if v_n in int_set:
                                    if sv > hz_raw_map.get(v_n, -1e9): hz_raw_map[v_n] = sv
                                    if xv > hz_x_map.get(v_n, -1e9): hz_x_map[v_n] = xv
                                    if qv > hz_q_map.get(v_n, -1e9): hz_q_map[v_n] = qv

                        for p_i in int_pos.tolist():
                            nid = int(hz_uniq[p_i])
                            tu = int(n2t[nid])
                            if tu < 0:
                                continue
                            cr = float(co_raw[p_i])
                            cd = float(co_d1[p_i])
                            sv_si = float(si_hz[p_i])
                            if bool(al_hz[p_i]):
                                st_new = 6
                                tie_new = cd if bool(t1_hz[p_i]) else sv_si
                            elif bool(seen_t2_h[p_i]):
                                st_new = 5
                                tie_new = sv_si
                            elif bool(t1_pre[p_i]) and (not bool(veto_hz[p_i])):
                                st_new = 4
                                tie_new = cd
                            elif cr > thr_v and cd <= thr_v:
                                st_new = 3
                                tie_new = cr
                            elif cr > 0.0:
                                st_new = 2
                                tie_new = cd
                            else:
                                continue

                            cur_st = int(f_state["best_stage"][tu])
                            if st_new > cur_st or (st_new == cur_st and tie_new > float(f_state["best_tie"][tu])):
                                f_state["best_stage"][tu] = st_new
                                f_state["best_tie"][tu] = tie_new
                                f_state["best_win"][tu] = w_cur
                                f_state["best_raw_s2"][tu] = hz_raw_map.get(nid, np.nan)
                                f_state["best_x"][tu] = hz_x_map.get(nid, np.nan)
                                f_state["best_q"][tu] = hz_q_map.get(nid, np.nan)
                                f_state["best_si"][tu] = sv_si
                                f_state["best_co_raw"][tu] = cr
                                f_state["best_co_d1"][tu] = cd
                                f_state["best_m"][tu] = int(ms_p.get(nid, 1))
                                f_state["best_vc_u"][tu] = vc_u_cache_win.get(nid, np.nan)
    finally:
        vc_streamer.close()

    for cname in cfg_state:
        cfg_state[cname]["n_candidates_corrob"] = len(cfg_state[cname].pop("corrob_nodes_seen"))

    val_m_info = {
        "peak_co_raw": val_peak_co_raw,
        "peak_co_d1": val_peak_co_d1,
        "peak_m": val_peak_m,
        "peak_key": val_peak_key,
    }
    return {
        "configs": cfg_state,
        "val_m_info": val_m_info,
        "forensics": f_state,
        "wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 3. 2x3 S4 Orthogonal Calibration + 2-Fold H/H+G3 Calibration
# =============================================================================

def _fit_s4_family(
    *,
    estimator_tag: str,  # "std" or "rob"
    blocks4: list[dict[str, Any]],
    bundle: dict[str, Any],
    va_scores: np.ndarray,
    un: np.ndarray,
) -> dict[str, Any]:
    """Run ONE 4-block chronological OOF pass for `std` or `rob` (explicit lower=None),
    producing pooled, median_all, and median_dropFB thresholds + per-block diagnostics +
    top-sample block origin + full-OOF exceedance counts.
    """
    num_nodes = int(bundle["num_nodes"])
    v_uniq = bundle["val_uniq"]
    gamma = bundle["node_gamma"]
    node_types = bundle["node_types"]
    dummy_seen = np.zeros(num_nodes, dtype=np.bool_)

    def fam(z: np.ndarray, e: dict[str, np.ndarray]) -> np.ndarray:
        return tf.familiarity_edge_score(z, e["src"], e["dst"], gamma)

    total_eval_hours = sum(float(blk["hours_eval"]) for blk in blocks4)
    pool_full = np.zeros(len(v_uniq), dtype=np.float64)
    pool_nonfb = np.zeros(len(v_uniq), dtype=np.float64)
    pool_blk = np.full(len(v_uniq), -1, dtype=np.int8)
    pool_is_co = np.zeros(len(v_uniq), dtype=np.int8)

    si_pool_full = np.zeros(len(v_uniq), dtype=np.float64)
    si_pool_blk = np.full(len(v_uniq), -1, dtype=np.int8)

    block_diags: list[dict[str, Any]] = []
    tau_pooled = 0.0
    tau_pooled_blk = -1

    for blk in blocks4:
        b_id = int(blk["block_id"])
        x_fit = fam(va_scores[blk["idx_fit"]], blk["ev_fit"])
        if estimator_tag == "std":
            c_b = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        elif estimator_tag == "rob":
            c_b = esc.RobustQuantilePOTCalibrator(p0=0.999, min_tail=50, winsor_q=0.95).fit(x_fit)
        else:
            raise ValueError(f"Unknown estimator_tag={estimator_tag!r}")

        mf = esc._fit_pot_params_explicit(
            c_b, x_fit, blk["g_fit"], blk["hours_fit"], lower=None, call_tag=f"S4_{estimator_tag}_b{b_id}"
        )
        res_null = esc.run_strict_causal_stream_configs(
            ev_stream=blk["ev_eval"],
            raw_edge_scores=va_scores[blk["idx_eval"]],
            bundle=bundle,
            node_seen=dummy_seen,
            un=un,
            cal_pot=c_b,
            m_pot=mf,
            config_specs={"P1": {"damp_mode": "D1"}},
            collect_null_only=True,
        )
        u_ev = blk["eval_uniq"]
        pos_ev = np.searchsorted(v_uniq, u_ev)
        co_ev = res_null["configs"]["P1"]["max_co_by_nid"][u_ev]
        si_ev = res_null["configs"]["P1"]["max_si_by_nid"][u_ev]
        comb_ev = np.maximum(co_ev, si_ev)

        # Continuous proportional 1-based descending rank r_b = 6 * T_b / sum_j T_j
        h_ev = float(blk["hours_eval"])
        r_b = 6.0 * (h_ev / max(total_eval_hours, 1e-12))
        thr_b = continuous_rank_threshold(comb_ev, r_b)
        tau_b = float(si_ev.max()) if si_ev.size else 0.0

        # Track pooled max & exact block origin per node
        cur_p = pool_full[pos_ev]
        better = comb_ev > cur_p
        if np.any(better):
            bp = pos_ev[better]
            pool_full[bp] = comb_ev[better]
            pool_blk[bp] = b_id
            pool_is_co[bp] = (co_ev[better] >= si_ev[better]).astype(np.int8)
        if int(mf["used_fallback"]) == 0:
            np.maximum.at(pool_nonfb, pos_ev, comb_ev)

        cur_s = si_pool_full[pos_ev]
        better_s = si_ev > cur_s
        if np.any(better_s):
            bs = pos_ev[better_s]
            si_pool_full[bs] = si_ev[better_s]
            si_pool_blk[bs] = b_id

        if tau_b > tau_pooled:
            tau_pooled = tau_b
            tau_pooled_blk = b_id

        # Record top-3 block scores for collapse forensics
        top3 = np.sort(comb_ev)[-3:][::-1].tolist() if comb_ev.size >= 3 else np.sort(comb_ev)[::-1].tolist()
        block_diags.append({
            "block": b_id,
            "n_fit": int(mf["n_edges_fit"]),
            "n_eval_edges": int(blk["idx_eval"].size),
            "n_eval_nodes": int(u_ev.size),
            "n_tail": int(mf["n_tail_exceed"]),
            "u_anchor": float(mf["u_anchor"]),
            "raw_sigma": float(mf["raw_sigma"]),
            "eff_sigma": float(mf["effective_sigma"]),
            "floor_hit": int(mf["floor_hit"]),
            "fb": int(mf["used_fallback"]),
            "hit_eps_1e3": int(float(mf["raw_sigma"]) <= 1.000001e-3),
            "hours_eval": h_ev,
            "r_b": round(r_b, 6),
            "tw_b": float(mf["weak"]),
            "thr_b": float(thr_b),
            "tau_b": float(tau_b),
            "top3_comb_b": [round(float(z), 6) for z in top3],
        })

    # Aggregate 3 modes: pooled, median_all, median_dropFB
    thr_pooled = float(np.partition(pool_full, -6)[-6]) if len(pool_full) >= 6 else (float(pool_full.max()) if len(pool_full) else 0.0)

    thr_med_all = float(np.median([b["thr_b"] for b in block_diags])) if block_diags else 0.0
    tau_med_all = float(np.median([b["tau_b"] for b in block_diags])) if block_diags else 0.0

    non_fb_blks = [b for b in block_diags if int(b["fb"]) == 0]
    n_fb = len(block_diags) - len(non_fb_blks)
    if non_fb_blks:
        thr_med_drop = float(np.median([b["thr_b"] for b in non_fb_blks]))
        tau_med_drop = float(np.median([b["tau_b"] for b in non_fb_blks]))
        drop_fallback_to_all = False
    else:
        thr_med_drop = thr_med_all
        tau_med_drop = tau_med_all
        drop_fallback_to_all = True

    # Top-10 pooled OOF samples determining thr_pooled + their block origins
    k_top = min(10, len(pool_full))
    top_pos = np.argpartition(pool_full, -k_top)[-k_top:] if k_top > 0 else np.empty(0, dtype=np.int64)
    top_pos = top_pos[np.argsort(-pool_full[top_pos], kind="mergesort")]
    top_pooled_samples = []
    top6_blk_counts: Counter[int] = Counter()
    for rk_i, p_idx in enumerate(top_pos.tolist(), start=1):
        nid = int(v_uniq[p_idx])
        bid = int(pool_blk[p_idx])
        if rk_i <= 6:
            top6_blk_counts[bid] += 1
        top_pooled_samples.append({
            "rank": rk_i,
            "score": round(float(pool_full[p_idx]), 6),
            "block": bid,
            "nid": nid,
            "node_type": NT_NAMES.get(int(node_types[nid]), str(int(node_types[nid]))),
            "source_is_co": int(pool_is_co[p_idx]),
        })

    # OOF exceedance counts on COMPLETE pooled OOF (including any fallback blocks) & non-FB pooled OOF
    agg_specs = {
        "pooled": (thr_pooled, float(tau_pooled)),
        "median_all": (thr_med_all, float(tau_med_all)),
        "median_dropFB": (thr_med_drop, float(tau_med_drop)),
    }
    oof_budget_audit: dict[str, dict[str, Any]] = {}
    for m_key, (t_v, tau_v) in agg_specs.items():
        ex_full = int(np.sum(pool_full > t_v))
        ex_nonfb = int(np.sum(pool_nonfb > t_v)) if non_fb_blks else ex_full
        ex_si_full = int(np.sum(si_pool_full > tau_v))
        oof_budget_audit[m_key] = {
            "thr": float(t_v),
            "tau": float(tau_v),
            "oof_exceed_full_pool": ex_full,
            "oof_exceed_nonfb_pool": ex_nonfb,
            "oof_si_exceed_full_pool": ex_si_full,
            "oof_budget_orig": 5,
            "oof_exceed_ratio": round(ex_full / 5.0, 4),
        }

    return {
        "estimator": estimator_tag,
        "n_blocks_used": len(block_diags),
        "n_blocks_fb": n_fb,
        "drop_fallback_to_all": drop_fallback_to_all,
        "blocks": block_diags,
        "thresholds": agg_specs,
        "top_pooled_samples": top_pooled_samples,
        "top6_block_origin_counts": {str(k): int(v) for k, v in sorted(top6_blk_counts.items())},
        "tau_pooled_block_origin": int(tau_pooled_blk),
        "oof_budget_audit": oof_budget_audit,
    }


def _fit_2fold_h_and_g3(
    *,
    ds: str,
    bundle: dict[str, Any],
    va_scores: np.ndarray,
    un: np.ndarray,
    cal_full_std: Any,
    ratio_g3: np.ndarray,
    vocab_id_to_tpl: list[str] | None = None,
    vocab_id_to_cat: list[str] | None = None,
    export_cadets_e3_boundary: bool = False,
) -> dict[str, Any]:
    """Run 2-fold diurnal OOF for H (with P0, P1, P1+G3 in ONE shared pass!) and,
    on CADETS_E3 only, also export H and H-no-floor VAL boundary samples changing thr under D1.
    """
    num_nodes = int(bundle["num_nodes"])
    val_full = bundle["val_full"]
    v_uniq = bundle["val_uniq"]
    gamma = bundle["node_gamma"]
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    dummy_seen = np.zeros(num_nodes, dtype=np.bool_)

    def fam(z: np.ndarray, e: dict[str, np.ndarray]) -> np.ndarray:
        return tf.familiarity_edge_score(z, e["src"], e["dst"], gamma)

    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [esc._make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]

    cal_keys_to_run: list[tuple[str, float | None]] = [("H", float(cal_full_std.sigma_tail_))]
    if export_cadets_e3_boundary:
        cal_keys_to_run.append(("H-no-floor", None))

    out: dict[str, Any] = {}
    for cal_key, lower_val in cal_keys_to_run:
        cfgs = (
            {"P0": {"damp_mode": "D0", "use_g3": False}, "P1": {"damp_mode": "D1", "use_g3": False}, "P1+G3": {"damp_mode": "D1", "use_g3": True}}
            if cal_key == "H"
            else {"P0": {"damp_mode": "D0", "use_g3": False}, "P1": {"damp_mode": "D1", "use_g3": False}}
        )
        pools = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in cfgs}
        pool_co = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in cfgs}
        pool_si = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in cfgs}
        pool_fold = np.full(len(v_uniq), -1, dtype=np.int8)
        taus = {k: 0.0 for k in cfgs}
        peak_m_all: dict[int, int] = {}
        peak_key_all: dict[int, tuple[Any, ...]] = {}
        peak_co_raw_all: dict[int, float] = {}
        folds_diag = []

        for i in range(2):
            f_fit = folds2[i]
            f_ev = folds2[1 - i]
            x_fit = fam(va_scores[f_fit["lt"]], f_fit["split"])
            c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
            mf = esc._fit_pot_params_explicit(
                c_f, x_fit, g_f2[i], f_fit["hours"], lower=lower_val, call_tag=f"{cal_key}_f{i}->f{1-i}"
            )
            folds_diag.append({"fold": f"f{i}->f{1-i}", **mf})
            res_null = run_stream_extended(
                ev_stream=f_ev["split"],
                raw_edge_scores=va_scores[f_ev["lt"]],
                bundle=bundle,
                node_seen=dummy_seen,
                un=un,
                cal_pot=c_f,
                m_pot=mf,
                config_specs=cfgs,
                ratio_g3=ratio_g3,
                collect_null_only=True,
                track_val_m=export_cadets_e3_boundary,
            )
            u_ev = f_ev["uniq_nodes"]
            pos_ev = np.searchsorted(v_uniq, u_ev)
            for k in cfgs:
                co_ev = res_null["configs"][k]["max_co_by_nid"][u_ev]
                si_ev = res_null["configs"][k]["max_si_by_nid"][u_ev]
                if si_ev.size:
                    taus[k] = max(taus[k], float(si_ev.max()))
                comb_ev = np.maximum(co_ev, si_ev)
                if k == "P0":
                    better = comb_ev > pools[k][pos_ev]
                    pool_fold[pos_ev[better]] = i
                np.maximum.at(pools[k], pos_ev, comb_ev)
                np.maximum.at(pool_co[k], pos_ev, co_ev)
                np.maximum.at(pool_si[k], pos_ev, si_ev)
            if export_cadets_e3_boundary:
                vmi = res_null["val_m_info"]
                for nid_v, cr_v in vmi["peak_co_raw"].items():
                    if cr_v > peak_co_raw_all.get(nid_v, -1.0):
                        peak_co_raw_all[nid_v] = cr_v
                        peak_m_all[nid_v] = vmi["peak_m"][nid_v]
                        peak_key_all[nid_v] = vmi["peak_key"][nid_v]

        thrs_k: dict[str, tuple[float, float]] = {}
        oof_ex_k: dict[str, int] = {}
        for k in cfgs:
            pl = pools[k]
            thr = float(np.partition(pl, -6)[-6]) if len(pl) >= 6 else (float(pl.max()) if len(pl) else 0.0)
            thrs_k[k] = (thr, float(taus[k]))
            oof_ex_k[k] = int(np.sum(pl > thr))

        boundary_export = None
        if export_cadets_e3_boundary:
            def _extract_top_rows(score_arr: np.ndarray, rank_col: str, k_n: int) -> list[dict[str, Any]]:
                k_top = min(k_n, len(v_uniq))
                tp = np.argpartition(score_arr, -k_top)[-k_top:]
                tp = tp[np.argsort(-score_arr[tp], kind="mergesort")]
                rows_out = []
                for rk_i, p_idx in enumerate(tp.tolist(), start=1):
                    nid = int(v_uniq[p_idx])
                    ck = peak_key_all.get(nid)
                    ck_str = ""
                    if isinstance(ck, tuple) and len(ck) == 5:
                        act_nid, w_bkt, rel_i, is_inf, cat_i = ck
                        act_tpl = vocab_id_to_tpl[int(node_tpl_id[act_nid])] if vocab_id_to_tpl else str(act_nid)
                        cat_s = vocab_id_to_cat[int(cat_i)] if vocab_id_to_cat and int(cat_i) < len(vocab_id_to_cat) else str(cat_i)
                        rel_s = cp1.REL10_ORDER[int(rel_i)] if 0 <= int(rel_i) < len(cp1.REL10_ORDER) else str(rel_i)
                        ck_str = f"actor={act_tpl}|rel={rel_s}|inflow={int(is_inf)}|cat={cat_s}|w={w_bkt}"
                    rows_out.append({
                        rank_col: rk_i,
                        "nid": nid,
                        "uuid": un[nid].decode("ascii"),
                        "node_type": NT_NAMES.get(int(node_types[nid]), str(int(node_types[nid]))),
                        "template": vocab_id_to_tpl[int(node_tpl_id[nid])] if vocab_id_to_tpl else "",
                        "pool_P0": round(float(pools["P0"][p_idx]), 6),
                        "pool_P1": round(float(pools["P1"][p_idx]), 6),
                        "co_P0": round(float(pool_co["P0"][p_idx]), 6),
                        "co_P1": round(float(pool_co["P1"][p_idx]), 6),
                        "si": round(float(pool_si["P0"][p_idx]), 6),
                        "m_coorigin": int(peak_m_all.get(nid, 1)),
                        "fold": int(pool_fold[p_idx]),
                        "coorigin_key": ck_str,
                    })
                return rows_out

            boundary_export = {
                "thr_P0": thrs_k["P0"][0],
                "thr_P1": thrs_k["P1"][0],
                "tau": thrs_k["P0"][1],
                "delta_thr": round(thrs_k["P1"][0] - thrs_k["P0"][0], 6),
                "top15_P0_oof_nodes": _extract_top_rows(pools["P0"], "rank_P0", 15),
                "top10_P1_oof_nodes": _extract_top_rows(pools["P1"], "rank_P1", 10),
            }

        out[cal_key] = {
            "thresholds": thrs_k,
            "oof_exceed": oof_ex_k,
            "folds": folds_diag,
            "boundary_export": boundary_export,
        }
    return out


# =============================================================================
# 4. Post-Freeze Weak-Set Forensics Summarizer (CLEARSCOPE_E3 & CADETS_E5)
# =============================================================================

def _summarize_weak_set_forensics_post_freeze(
    *,
    ds: str,
    seed: int,
    f_state: dict[str, Any],
    orig_preds: dict[str, list[dict[str, Any]]],
    orig_metrics: dict[str, dict[str, Any]],
    p1_h_emitted: dict[int, dict[str, Any]],
    node_types: np.ndarray,
    node_tpl_id: np.ndarray,
    node_gamma: np.ndarray,
    node_seen_all: np.ndarray,
    node_train_tpl_count: np.ndarray,
    un: np.ndarray,
    vocab: dict[str, Any],
    truth: dict[str, Any],
    tw_std: float,
) -> dict[str, Any]:
    """Associate frozen unlabeled forensics state with canonical TC6 GT (strictly POST-FREEZE!)."""
    eval_uuids: set[str] = truth["eval_uuids"]
    gt_uuids: set[str] = truth["gt_uuids"]
    scen_uuids: dict[str, set[str]] = truth["scen_uuids"]
    id_to_tpl: list[str] = vocab["id_to_tpl"]
    id_to_cat: list[str] = vocab["id_to_cat"]

    # Helper to break down a set of alert records by TP/FP x Type x Tier
    def _breakdown(recs: list[dict[str, Any]]) -> dict[str, int]:
        d = {
            "total": 0, "TP": 0, "FP": 0,
            "subj_TP": 0, "subj_FP": 0, "file_TP": 0, "file_FP": 0, "net_TP": 0, "net_FP": 0,
            "t1_TP": 0, "t1_FP": 0, "t2_TP": 0, "t2_FP": 0,
            "subj_t1_FP": 0, "subj_t2_FP": 0, "file_t1_FP": 0, "file_t2_FP": 0, "net_t1_FP": 0, "net_t2_FP": 0,
        }
        for r in recs:
            u = r["uuid"]
            if u not in eval_uuids:
                continue
            d["total"] += 1
            is_gt = u in gt_uuids
            nt = int(node_types[int(r["nid"])])
            tier = int(r["tier"])
            if is_gt:
                d["TP"] += 1
                if nt == 0: d["subj_TP"] += 1
                elif nt == 1: d["file_TP"] += 1
                else: d["net_TP"] += 1
                if tier == 1: d["t1_TP"] += 1
                else: d["t2_TP"] += 1
            else:
                d["FP"] += 1
                if nt == 0:
                    d["subj_FP"] += 1
                    if tier == 1: d["subj_t1_FP"] += 1
                    else: d["subj_t2_FP"] += 1
                elif nt == 1:
                    d["file_FP"] += 1
                    if tier == 1: d["file_t1_FP"] += 1
                    else: d["file_t2_FP"] += 1
                else:
                    d["net_FP"] += 1
                    if tier == 1: d["net_t1_FP"] += 1
                    else: d["net_t2_FP"] += 1
                if tier == 1: d["t1_FP"] += 1
                else: d["t2_FP"] += 1
        return d

    # 1. P0 vs P1 UUID diff under H and H-no-floor
    p0_vs_p1: dict[str, Any] = {}
    for cal_lbl, c0, c1 in (("H", "P0/H", "P1/H"), ("H-no-floor", "P0/H-no-floor", "P1/H-no-floor")):
        m0 = {r["uuid"]: r for r in orig_preds[c0] if r["uuid"] in eval_uuids}
        m1 = {r["uuid"]: r for r in orig_preds[c1] if r["uuid"] in eval_uuids}
        u0, u1 = set(m0.keys()), set(m1.keys())
        added = [m1[u] for u in sorted(u1 - u0)]
        dropped = [m0[u] for u in sorted(u0 - u1)]
        shared = [m1[u] for u in sorted(u0 & u1)]
        p0_vs_p1[cal_lbl] = {
            "P0_breakdown": _breakdown(list(m0.values())),
            "P1_breakdown": _breakdown(list(m1.values())),
            "added_P1_minus_P0": _breakdown(added),
            "dropped_P0_minus_P1": _breakdown(dropped),
            "shared_P0_and_P1": _breakdown(shared),
        }

    # 2. D1 trigger / drop / recross stats & top co-origin clusters
    def _gt_fp_split(nids: set[int]) -> dict[str, int]:
        tp_c = fp_c = s_fp = f_fp = n_fp = 0
        for nid in nids:
            u = un[nid].decode("ascii")
            if u not in eval_uuids:
                continue
            if u in gt_uuids:
                tp_c += 1
            else:
                fp_c += 1
                nt = int(node_types[nid])
                if nt == 0: s_fp += 1
                elif nt == 1: f_fp += 1
                else: n_fp += 1
        return {"total": tp_c + fp_c, "TP": tp_c, "FP": fp_c, "subj_FP": s_fp, "file_FP": f_fp, "net_FP": n_fp}

    d1_stats = {
        "m_gt1_corrob_nodes": _gt_fp_split(f_state["d1_m_gt1_nids"]),
        "H": {
            "m_gt1_above_thr_P0": _gt_fp_split(f_state["d1_m_gt1_above_p0_H_nids"]),
            "dropped_below_thr_P0_by_D1": _gt_fp_split(f_state["d1_dropped_below_p0_H_nids"]),
            "recrossed_thr_P1_after_refit": _gt_fp_split(f_state["d1_recrossed_p1_H_nids"]),
        },
        "H-no-floor": {
            "m_gt1_above_thr_P0": _gt_fp_split(f_state["d1_m_gt1_above_p0_Hnf_nids"]),
            "dropped_below_thr_P0_by_D1": _gt_fp_split(f_state["d1_dropped_below_p0_Hnf_nids"]),
            "recrossed_thr_P1_after_refit": _gt_fp_split(f_state["d1_recrossed_p1_Hnf_nids"]),
        },
    }

    # Top co-origin clusters (sorted by nids_above_p0_H, then max_m)
    top_clusters_raw = sorted(
        f_state["clusters"].values(),
        key=lambda c: (-len(c["nids_above_p0_H"]), -c["max_m"], -c["max_co_raw"]),
    )[:15]
    top_clusters = []
    for cl in top_clusters_raw:
        act_nid, w_bkt, rel_i, is_inf, cat_i = cl["key"]
        act_tpl = id_to_tpl[int(node_tpl_id[act_nid])]
        cat_s = id_to_cat[int(cat_i)] if int(cat_i) < len(id_to_cat) else str(cat_i)
        rel_s = cp1.REL10_ORDER[int(rel_i)] if 0 <= int(rel_i) < len(cp1.REL10_ORDER) else str(rel_i)
        n_above = cl["nids_above_p0_H"]
        n_surv = cl["nids_surv_d1_p1_H"]
        fp_above = sum(1 for n in n_above if un[n].decode("ascii") in eval_uuids and un[n].decode("ascii") not in gt_uuids)
        tp_above = sum(1 for n in n_above if un[n].decode("ascii") in gt_uuids)
        fp_surv = sum(1 for n in n_surv if un[n].decode("ascii") in eval_uuids and un[n].decode("ascii") not in gt_uuids)
        tp_surv = sum(1 for n in n_surv if un[n].decode("ascii") in gt_uuids)
        top_clusters.append({
            "actor_tpl": act_tpl,
            "rel": rel_s,
            "inflow": int(is_inf),
            "peer_cat": cat_s,
            "win_bucket": int(w_bkt),
            "max_m": int(cl["max_m"]),
            "unique_members": len(cl["nids"]),
            "above_p0_H_TP": tp_above,
            "above_p0_H_FP": fp_above,
            "surv_d1_p1_H_TP": tp_surv,
            "surv_d1_p1_H_FP": fp_surv,
            "max_co_raw": round(float(cl["max_co_raw"]), 4),
            "max_co_d1": round(float(cl["max_co_d1"]), 4),
        })

    # 3. FP UUID & Template records (for CLEARSCOPE_E3 cross-seed overlap & CADETS_E5 top FP templates)
    p1_h_fps = []
    fp_tpl_counts: Counter[str] = Counter()
    for nid, rec in sorted(p1_h_emitted.items()):
        u = rec["uuid"]
        if u in eval_uuids and u not in gt_uuids:
            nt = int(node_types[nid])
            tpl = id_to_tpl[int(node_tpl_id[nid])]
            fp_tpl_counts[f"{NT_NAMES[nt]}::{tpl}"] += 1
            p1_h_fps.append({
                "nid": int(nid),
                "uuid": u,
                "node_type": NT_NAMES[nt],
                "tier": int(rec["tier"]),
                "tpl_id": int(node_tpl_id[nid]),
                "template": tpl,
                "score": round(float(rec["score"]), 4),
            })

    # 4. Closed-window GT miss funnel (strictly from unlabeled same-window peak summary!)
    test_uniq = f_state["test_uniq"]
    n2t = f_state["n2t"]
    g_raw = f_state["global_max_raw_s2"]
    n_tu = int(test_uniq.size)
    # Compute 1-based descending rank of global_max_raw_s2 across test_uniq via argsort once
    raw_order = np.argsort(-g_raw, kind="mergesort")
    raw_rank = np.empty(n_tu, dtype=np.int32)
    raw_rank[raw_order] = np.arange(1, n_tu + 1, dtype=np.int32)

    # Map GT uuids to nids in test_uniq
    uuid_to_nid_tu: dict[str, int] = {}
    for nid in test_uniq.tolist():
        u = un[nid].decode("ascii")
        if u in gt_uuids:
            uuid_to_nid_tu[u] = nid

    stage_labels = {
        -1: "not_in_test_interval_graph",
        0: "S0_below_tw_cand (bare F2/gamma/POT < tw)",
        1: "S1_cand_ge_tw_but_no_M1b_corrob (co_raw == 0)",
        2: "S2_corrob_pos_but_co_raw_le_thr",
        3: "S3_killed_by_D1 (co_raw > thr >= co_d1)",
        4: "S4_vetoed_by_V1 (passive co_d1 > thr, u < 0.99)",
        5: "S5_blocked_by_seen_Tier2 (Subject si > tau, seen=True)",
        6: "S6_emitted_TP (Tier-1 or Tier-2)",
    }
    funnel_counts: Counter[str] = Counter()
    funnel_by_type: dict[str, Counter[str]] = {t: Counter() for t in ("Subject", "File", "Netflow", "Unknown")}
    gt_details: list[dict[str, Any]] = []
    hit_gt_uuids: list[str] = []
    miss_gt_uuids: list[str] = []

    u_to_scens: dict[str, list[str]] = defaultdict(list)
    for sn, sset in scen_uuids.items():
        for u in sset:
            u_to_scens[u].append(sn)

    for u in sorted(gt_uuids):
        nid = uuid_to_nid_tu.get(u)
        if nid is None:
            st_lbl = stage_labels[-1]
            funnel_counts[st_lbl] += 1
            funnel_by_type["Unknown"][st_lbl] += 1
            miss_gt_uuids.append(u)
            continue
        tu = int(n2t[nid])
        nt_s = NT_NAMES[int(node_types[nid])]
        st_id = int(f_state["best_stage"][tu])
        st_lbl = stage_labels[st_id]
        funnel_counts[st_lbl] += 1
        funnel_by_type[nt_s][st_lbl] += 1
        is_hit = nid in p1_h_emitted
        if is_hit:
            hit_gt_uuids.append(u)
        else:
            miss_gt_uuids.append(u)
        gt_details.append({
            "uuid": u,
            "nid": int(nid),
            "node_type": nt_s,
            "template": id_to_tpl[int(node_tpl_id[nid])],
            "scenarios": ";".join(sorted(u_to_scens.get(u, []))),
            "emitted_P1_H": int(is_hit),
            "emit_tier": int(p1_h_emitted[nid]["tier"]) if is_hit else 0,
            "stage_id": st_id,
            "stage_label": st_lbl,
            "raw_s2_max": round(float(g_raw[tu]), 5),
            "raw_s2_rank": int(raw_rank[tu]),
            "raw_s2_pct": round(100.0 * float(raw_rank[tu]) / float(max(n_tu, 1)), 4),
            "gamma": round(float(node_gamma[nid]), 5),
            "train_tpl_cnt": int(node_train_tpl_count[nid]),
            "seen_tv_cat": int(bool(node_seen_all[nid])),
            "win_raw_s2": None if math.isnan(float(f_state["best_raw_s2"][tu])) else round(float(f_state["best_raw_s2"][tu]), 5),
            "win_x_fam": None if math.isnan(float(f_state["best_x"][tu])) else round(float(f_state["best_x"][tu]), 5),
            "win_q": None if math.isnan(float(f_state["best_q"][tu])) else round(float(f_state["best_q"][tu]), 5),
            "win_si": round(float(f_state["best_si"][tu]), 5),
            "win_co_raw": round(float(f_state["best_co_raw"][tu]), 5),
            "win_co_d1": round(float(f_state["best_co_d1"][tu]), 5),
            "win_m": int(f_state["best_m"][tu]),
            "win_vc_u": None if math.isnan(float(f_state["best_vc_u"][tu])) else round(float(f_state["best_vc_u"][tu]), 5),
            "seen_t2_cand_H": int(bool(f_state["seen_t2_cand_H"][tu])),
        })

    # 5. "Unemitted seen subjects satisfying all remaining Tier-2 conditions in the same closed window"
    # Strictly exclude any node already emitted by P1/H (or P1/H-no-floor)!
    emitted_h_uuids = {r["uuid"] for r in orig_preds["P1/H"] if r["uuid"] in eval_uuids}
    emitted_hnf_uuids = {r["uuid"] for r in orig_preds["P1/H-no-floor"] if r["uuid"] in eval_uuids}

    def _eval_seen_t2_potential(cand_mask: np.ndarray, emitted_u: set[str]) -> dict[str, Any]:
        c_tu = np.flatnonzero(cand_mask)
        pot_tp = 0
        pot_fp = 0
        pot_tp_uuids: list[str] = []
        fp_tpls: Counter[str] = Counter()
        for tu_i in c_tu.tolist():
            nid = int(test_uniq[tu_i])
            u = un[nid].decode("ascii")
            if u not in eval_uuids or u in emitted_u:
                continue
            if u in gt_uuids:
                pot_tp += 1
                pot_tp_uuids.append(u)
            else:
                pot_fp += 1
                fp_tpls[id_to_tpl[int(node_tpl_id[nid])]] += 1
        return {
            "potential_new_TP": pot_tp,
            "potential_new_FP": pot_fp,
            "potential_precision": round(pot_tp / float(pot_tp + pot_fp), 4) if (pot_tp + pot_fp) > 0 else 0.0,
            "potential_TP_uuids": sorted(pot_tp_uuids),
            "top_potential_FP_templates": fp_tpls.most_common(10),
        }

    seen_t2_potential = {
        "P1/H": _eval_seen_t2_potential(f_state["seen_t2_cand_H"], emitted_h_uuids),
        "P1/H-no-floor": _eval_seen_t2_potential(f_state["seen_t2_cand_Hnf"], emitted_hnf_uuids),
    }

    # Raw F2 rank percentiles for GT nodes
    gt_ranks = [g["raw_s2_rank"] for g in gt_details]
    gt_raw_summary = {
        "n_gt_total": len(gt_uuids),
        "n_gt_in_test_uniq": len(gt_details),
        "gt_in_top100_raw_s2": sum(1 for r in gt_ranks if r <= 100),
        "gt_in_top500_raw_s2": sum(1 for r in gt_ranks if r <= 500),
        "gt_in_top2000_raw_s2": sum(1 for r in gt_ranks if r <= 2000),
        "gt_median_raw_rank": int(np.median(gt_ranks)) if gt_ranks else -1,
        "gt_min_raw_rank": int(min(gt_ranks)) if gt_ranks else -1,
        "gt_max_raw_rank": int(max(gt_ranks)) if gt_ranks else -1,
        "tw_std": round(float(tw_std), 5),
        "thr_P1_H": round(float(f_state["thr_P1_H"]), 5),
        "tau_H": round(float(f_state["tau_H"]), 5),
    }

    return {
        "dataset": ds,
        "seed": int(seed),
        "p0_vs_p1_uuid_diff": p0_vs_p1,
        "d1_trigger_stats": d1_stats,
        "top_coorigin_clusters": top_clusters,
        "p1_h_fp_count": len(p1_h_fps),
        "p1_h_fp_uuids": [x["uuid"] for x in p1_h_fps],
        "p1_h_fp_file_uuids": [x["uuid"] for x in p1_h_fps if x["node_type"] == "File"],
        "p1_h_fp_subj_uuids": [x["uuid"] for x in p1_h_fps if x["node_type"] == "Subject"],
        "p1_h_fp_net_uuids": [x["uuid"] for x in p1_h_fps if x["node_type"] == "Netflow"],
        "p1_h_fp_top_templates": fp_tpl_counts.most_common(20),
        "p1_h_fp_all_templates": dict(fp_tpl_counts),
        "gt_raw_s2_summary": gt_raw_summary,
        "gt_funnel_counts": dict(funnel_counts),
        "gt_funnel_by_type": {k: dict(v) for k, v in funnel_by_type.items() if v},
        "gt_hit_uuids_P1_H": sorted(hit_gt_uuids),
        "gt_miss_uuids_P1_H": sorted(miss_gt_uuids),
        "gt_details": gt_details,
        "seen_t2_potential": seen_t2_potential,
    }


# =============================================================================
# 5. Single-Cell Execution Driver
# =============================================================================

def _ckpt_path(ds: str, seed: int) -> Path:
    return ABL_CKPTS / f"{ds}_s{seed}.json"


def _run_one_cell(ds: str, seed: int, *, force: bool = False) -> dict[str, Any]:
    ck_p = _ckpt_path(ds, seed)
    if (not force) and ck_p.exists():
        cp1.log(f"[CELL {ds} S{seed}] Checkpoint already complete at {ck_p.name}, skipping.")
        return cp1.read_json(ck_p)

    ok_disk, disk_info = check_disk_redline(f"pre_cell_{ds}_S{seed}")
    if not ok_disk:
        raise cp1.DiskRedlineError(f"Disk redline hit before {ds} S{seed}: {disk_info}")

    t_cell0 = perf_counter()
    cp1.log(
        f"[CELL {ds} S{seed}] START (disk free /={disk_info['root_free_gib']:.2f}GiB "
        f".={disk_info['data_free_gib']:.2f}GiB)"
    )

    cdir = SRC_CACHE_ROOT / ds
    mdir = SRC_MODELS_ROOT / ds / f"s{seed}"
    orig_eval_p = SRC_EVAL_ROOT / ds / f"s{seed}" / "eval_result.json"
    orig_pred_p = SRC_EVAL_ROOT / ds / f"s{seed}" / "predictions.json"
    orig_eval = cp1.read_json(orig_eval_p)
    orig_preds = cp1.read_json(orig_pred_p)["predictions"]

    # 1. Load frozen cache + S2_mean scores (read-only!)
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        node_gamma = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)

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
    val_hours = max(0.25, float(int(val_full["t_last"].max()) - int(val_full["t_first"].min())) / 3.6e12) if val_full["t_first"].size else 0.0
    test_hours = max(0.25, float(int(test_ev["t_last"].max()) - int(test_ev["t_first"].min())) / 3.6e12) if test_ev["t_first"].size else 0.0

    bundle = {
        "dataset": ds,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tpl_id": node_tpl_id,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_train_tpl_count": node_train_tpl_count,
        "node_gamma": node_gamma,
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

    with np.load(cdir / "vb_scores.npz") as vbz:
        vb_s_attr_all = np.zeros(num_nodes, dtype=np.float64)
        vb_s_attr_all[vbz["val_uniq"]] = vbz["vb_s_attr_val"]
        vb_s_attr_all[vbz["test_uniq"]] = vbz["vb_s_attr_test"]

    with (cdir / "viewc_models.pkl").open("rb") as fh:
        vc_models = pickle.load(fh)
    vc_zstd = vc_models["zstd"]
    vc_sknn = vc_models["sknn"]

    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
    assert va_scores.size == val_full["src"].size
    assert te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # Load TC6 TRAIN-only G3 ratio (per template -> dense per node)
    ratio_g3_tpl, g3_meta = compute_or_load_tc6_g3_tpl_ratio(ds)
    ratio_g3_node = ratio_g3_tpl[node_tpl_id]

    # Load vocab ONLY if needed (CADETS_E3 boundary or weak datasets)
    vocab = cp1.read_json(cdir / "vocab.json") if (ds == "CADETS_E3" or ds in WEAK_DATASETS) else None

    # 2. Fit causal View C fusion strictly on benign VAL (exact mirror of eval_stream_cell.py)
    t_vc0 = perf_counter()
    va_ew = cp1.compute_node_first_peak_eval_windows(val_full, val_uniq, node_types, edge_score=va_scores)
    Z_va_cau = cp1.extract_causal_prefix_viewc_r10m(
        val_full["src"], val_full["dst"], val_full["t_first"], val_full["rel"], val_full["count"],
        node_types, val_uniq, va_ew, num_rels=cp1.NUM_RELS_R10M, zstd=vc_zstd,
    )
    vc_fus_sd = esc.s7b5.FastStratifiedLeftCDFFusion().fit(
        vb_s_attr_all[val_uniq], vc_sknn.score(Z_va_cau, node_types[val_uniq]), node_types[val_uniq]
    )
    del Z_va_cau
    vc_fus_wall_s = round(perf_counter() - t_vc0, 4)

    # 3. Fit full-VAL deployment calibrators (std & rob) ONCE
    t_cal0 = perf_counter()
    g_val_full = esc._make_itg(bundle, val_full, val_deg_dense)
    x_val_full = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], node_gamma)
    cal_full_std = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val_full)
    m_full_std = esc._fit_pot_params_explicit(
        cal_full_std, x_val_full, g_val_full, val_hours, lower=None, call_tag="deploy_std_fullVAL"
    )
    cal_full_rob = esc.RobustQuantilePOTCalibrator(p0=0.999, min_tail=50, winsor_q=0.95).fit(x_val_full)
    m_full_rob = esc._fit_pot_params_explicit(
        cal_full_rob, x_val_full, g_val_full, val_hours, lower=None, call_tag="deploy_rob_fullVAL"
    )
    del g_val_full, x_val_full

    # 4. Run 2-fold H (P0, P1, P1+G3) + optional CADETS_E3 H-no-floor boundary export
    h_fit = _fit_2fold_h_and_g3(
        ds=ds, bundle=bundle, va_scores=va_scores, un=un,
        cal_full_std=cal_full_std, ratio_g3=ratio_g3_node,
        vocab_id_to_tpl=vocab["id_to_tpl"] if vocab else None,
        vocab_id_to_cat=vocab["id_to_cat"] if vocab else None,
        export_cadets_e3_boundary=(ds == "CADETS_E3"),
    )

    # Parity assertion against frozen 20261222_p1_vs_9g P0/H & P1/H thresholds on EVERY cell!
    orig_p1h = orig_eval["metrics_by_config"]["P1/H"]
    orig_p0h = orig_eval["metrics_by_config"]["P0/H"]
    orig_s4r = orig_eval["metrics_by_config"]["P1/S4_robust"]
    assert abs(h_fit["H"]["thresholds"]["P1"][0] - float(orig_p1h["thr"])) < 1e-9, (
        f"P1/H thr parity failed on {ds} S{seed}: {h_fit['H']['thresholds']['P1'][0]} vs {orig_p1h['thr']}"
    )
    assert abs(h_fit["H"]["thresholds"]["P1"][1] - float(orig_p1h["tau"])) < 1e-9, (
        f"P1/H tau parity failed on {ds} S{seed}: {h_fit['H']['thresholds']['P1'][1]} vs {orig_p1h['tau']}"
    )
    assert abs(h_fit["H"]["thresholds"]["P0"][0] - float(orig_p0h["thr"])) < 1e-9, (
        f"P0/H thr parity failed on {ds} S{seed}: {h_fit['H']['thresholds']['P0'][0]} vs {orig_p0h['thr']}"
    )
    assert abs(float(m_full_std["weak"]) - float(orig_p1h["tw"])) < 1e-9, (
        f"deploy_std tw parity failed on {ds} S{seed}!"
    )

    # 5. Build 4 chronological time blocks ONCE and fit BOTH S4_std and S4_rob (each ONCE!)
    blocks4 = esc._split_val_k_time_blocks(bundle, k_blocks=4, buffer_ns=cp1.WINDOW_NS_15M)
    s4_std = _fit_s4_family(estimator_tag="std", blocks4=blocks4, bundle=bundle, va_scores=va_scores, un=un)
    s4_rob = _fit_s4_family(estimator_tag="rob", blocks4=blocks4, bundle=bundle, va_scores=va_scores, un=un)
    del blocks4
    val_cal_wall_s = round(perf_counter() - t_cal0, 4)

    # Parity assertion against frozen 20261222_p1_vs_9g P1/S4_robust thresholds on EVERY cell!
    assert abs(s4_rob["thresholds"]["pooled"][0] - float(orig_s4r["thr"])) < 1e-9, (
        f"S4_rob_pooled thr parity failed on {ds} S{seed}: {s4_rob['thresholds']['pooled'][0]} vs {orig_s4r['thr']}"
    )
    assert abs(s4_rob["thresholds"]["pooled"][1] - float(orig_s4r["tau"])) < 1e-9, (
        f"S4_rob_pooled tau parity failed on {ds} S{seed}: {s4_rob['thresholds']['pooled'][1]} vs {orig_s4r['tau']}"
    )
    assert abs(float(m_full_rob["weak"]) - float(orig_s4r["tw"])) < 1e-9, (
        f"deploy_rob tw parity failed on {ds} S{seed}!"
    )
    cp1.log(
        f"  [CAL {ds} S{seed}] Parity OK in {val_cal_wall_s:.2f}s | "
        f"S4_std(pool/med/drop)={s4_std['thresholds']['pooled'][0]:.4f}/{s4_std['thresholds']['median_all'][0]:.4f}/{s4_std['thresholds']['median_dropFB'][0]:.4f} | "
        f"S4_rob(pool/med/drop)={s4_rob['thresholds']['pooled'][0]:.4f}/{s4_rob['thresholds']['median_all'][0]:.4f}/{s4_rob['thresholds']['median_dropFB'][0]:.4f} (fb={s4_rob['n_blocks_fb']}) | "
        f"P1/H+G3 thr={h_fit['H']['thresholds']['P1+G3'][0]:.4f} tau={h_fit['H']['thresholds']['P1+G3'][1]:.4f}"
    )

    # 6. TEST Streaming Replays (deduplicating identical (estimator, damp, g3, thr, tau) configs!)
    t_str0 = perf_counter()
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    is_theia_e5_s0 = (ds == "THEIA_E5" and seed == 0)
    is_weak = ds in WEAK_DATASETS

    cfg_outputs: dict[str, dict[str, Any]] = {}
    cfg_specs_meta: dict[str, dict[str, Any]] = {}
    reused_from: dict[str, str] = {}
    replay_walls: dict[str, float] = {}

    def _same_pair(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return abs(a[0] - b[0]) < 1e-12 and abs(a[1] - b[1]) < 1e-12

    # --- 6A. S4_std family (deploy_std) ---
    std_pool_tt = s4_std["thresholds"]["pooled"]
    std_med_tt = s4_std["thresholds"]["median_all"]
    std_drop_tt = s4_std["thresholds"]["median_dropFB"]

    # Group S4_std configs by identical tau for shared-horizon batching (exact parity guaranteed!)
    std_groups: dict[int, dict[str, dict[str, Any]]] = {}
    # Always run S4_std_pooled
    cfg_specs_meta["S4_std_pooled"] = {
        "damp_mode": "D1", "use_g3": False, "thr": std_pool_tt[0], "tau": std_pool_tt[1],
        "tw": float(m_full_std["weak"]), "oof_audit": s4_std["oof_budget_audit"]["pooled"],
        "n_blocks_used": s4_std["n_blocks_used"], "n_blocks_fb": s4_std["n_blocks_fb"],
    }
    cfg_specs_meta["S4_std_median_all"] = {
        "damp_mode": "D1", "use_g3": False, "thr": std_med_tt[0], "tau": std_med_tt[1],
        "tw": float(m_full_std["weak"]), "oof_audit": s4_std["oof_budget_audit"]["median_all"],
        "n_blocks_used": s4_std["n_blocks_used"], "n_blocks_fb": s4_std["n_blocks_fb"],
    }
    cfg_specs_meta["S4_std_median_dropFB"] = {
        "damp_mode": "D1", "use_g3": False, "thr": std_drop_tt[0], "tau": std_drop_tt[1],
        "tw": float(m_full_std["weak"]), "oof_audit": s4_std["oof_budget_audit"]["median_dropFB"],
        "n_blocks_used": s4_std["n_blocks_used"], "n_blocks_fb": s4_std["n_blocks_fb"],
    }

    # Run S4_std_pooled
    out_std_pool = esc.run_strict_causal_stream_configs(
        ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
        cal_pot=cal_full_std, m_pot=m_full_std,
        config_specs={"S4_std_pooled": cfg_specs_meta["S4_std_pooled"]},
        vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
        cutoff_ns=None, t_test_end_ns=t_test_end,
    )
    cfg_outputs["S4_std_pooled"] = out_std_pool["configs"]["S4_std_pooled"]
    replay_walls["S4_std_pooled"] = out_std_pool["wall_s"]

    # Run S4_std_median_all (reuse if identical to pooled)
    if _same_pair(std_med_tt, std_pool_tt):
        cfg_outputs["S4_std_median_all"] = cfg_outputs["S4_std_pooled"]
        reused_from["S4_std_median_all"] = "S4_std_pooled"
    else:
        out_std_med = esc.run_strict_causal_stream_configs(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_std, m_pot=m_full_std,
            config_specs={"S4_std_median_all": cfg_specs_meta["S4_std_median_all"]},
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            cutoff_ns=None, t_test_end_ns=t_test_end,
        )
        cfg_outputs["S4_std_median_all"] = out_std_med["configs"]["S4_std_median_all"]
        replay_walls["S4_std_median_all"] = out_std_med["wall_s"]

    # S4_std_median_dropFB (reuse median_all if identical thr & tau!)
    if _same_pair(std_drop_tt, std_med_tt):
        cfg_outputs["S4_std_median_dropFB"] = cfg_outputs["S4_std_median_all"]
        reused_from["S4_std_median_dropFB"] = "S4_std_median_all"
    else:
        out_std_drop = esc.run_strict_causal_stream_configs(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_std, m_pot=m_full_std,
            config_specs={"S4_std_median_dropFB": cfg_specs_meta["S4_std_median_dropFB"]},
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            cutoff_ns=None, t_test_end_ns=t_test_end,
        )
        cfg_outputs["S4_std_median_dropFB"] = out_std_drop["configs"]["S4_std_median_dropFB"]
        replay_walls["S4_std_median_dropFB"] = out_std_drop["wall_s"]

    # --- 6B. S4_rob family (deploy_rob) ---
    rob_pool_tt = s4_rob["thresholds"]["pooled"]
    rob_med_tt = s4_rob["thresholds"]["median_all"]
    rob_drop_tt = s4_rob["thresholds"]["median_dropFB"]

    cfg_specs_meta["S4_rob_pooled"] = {
        "damp_mode": "D1", "use_g3": False, "thr": rob_pool_tt[0], "tau": rob_pool_tt[1],
        "tw": float(m_full_rob["weak"]), "oof_audit": s4_rob["oof_budget_audit"]["pooled"],
        "n_blocks_used": s4_rob["n_blocks_used"], "n_blocks_fb": s4_rob["n_blocks_fb"],
    }
    cfg_specs_meta["S4_rob_median_all"] = {
        "damp_mode": "D1", "use_g3": False, "thr": rob_med_tt[0], "tau": rob_med_tt[1],
        "tw": float(m_full_rob["weak"]), "oof_audit": s4_rob["oof_budget_audit"]["median_all"],
        "n_blocks_used": s4_rob["n_blocks_used"], "n_blocks_fb": s4_rob["n_blocks_fb"],
    }
    cfg_specs_meta["S4_rob_median_dropFB"] = {
        "damp_mode": "D1", "use_g3": False, "thr": rob_drop_tt[0], "tau": rob_drop_tt[1],
        "tw": float(m_full_rob["weak"]), "oof_audit": s4_rob["oof_budget_audit"]["median_dropFB"],
        "n_blocks_used": s4_rob["n_blocks_used"], "n_blocks_fb": s4_rob["n_blocks_fb"],
    }

    # On THEIA_E5 S0 we explicitly replay S4_rob_pooled to assert TP/FP & sha256 parity with P1/S4_robust!
    # On all other 29 cells we already verified exact (thr, tau, tw) parity, so reuse frozen P1/S4_robust directly.
    if is_theia_e5_s0:
        out_rob_pool = esc.run_strict_causal_stream_configs(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_rob, m_pot=m_full_rob,
            config_specs={"S4_rob_pooled": cfg_specs_meta["S4_rob_pooled"]},
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            cutoff_ns=None, t_test_end_ns=t_test_end,
        )
        cfg_outputs["S4_rob_pooled"] = out_rob_pool["configs"]["S4_rob_pooled"]
        replay_walls["S4_rob_pooled"] = out_rob_pool["wall_s"]
    else:
        reused_from["S4_rob_pooled"] = "orig:P1/S4_robust"

    # Run S4_rob_median_all
    if is_theia_e5_s0 and _same_pair(rob_med_tt, rob_pool_tt):
        cfg_outputs["S4_rob_median_all"] = cfg_outputs["S4_rob_pooled"]
        reused_from["S4_rob_median_all"] = "S4_rob_pooled"
    else:
        out_rob_med = esc.run_strict_causal_stream_configs(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_rob, m_pot=m_full_rob,
            config_specs={"S4_rob_median_all": cfg_specs_meta["S4_rob_median_all"]},
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            cutoff_ns=None, t_test_end_ns=t_test_end,
        )
        cfg_outputs["S4_rob_median_all"] = out_rob_med["configs"]["S4_rob_median_all"]
        replay_walls["S4_rob_median_all"] = out_rob_med["wall_s"]

    # Run S4_rob_median_dropFB (only differs when n_blocks_fb > 0, i.e., CLEARSCOPE_E5)
    if _same_pair(rob_drop_tt, rob_med_tt):
        cfg_outputs["S4_rob_median_dropFB"] = cfg_outputs["S4_rob_median_all"]
        reused_from["S4_rob_median_dropFB"] = "S4_rob_median_all"
    else:
        out_rob_drop = esc.run_strict_causal_stream_configs(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_rob, m_pot=m_full_rob,
            config_specs={"S4_rob_median_dropFB": cfg_specs_meta["S4_rob_median_dropFB"]},
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            cutoff_ns=None, t_test_end_ns=t_test_end,
        )
        cfg_outputs["S4_rob_median_dropFB"] = out_rob_drop["configs"]["S4_rob_median_dropFB"]
        replay_walls["S4_rob_median_dropFB"] = out_rob_drop["wall_s"]

    # --- 6C. P1/H(frozen-P0-H-thr) + P1/H parity (THEIA_E5 S0) + P1/H forensics (weak sets) + P1/H+G3 ---
    p0h_tt = h_fit["H"]["thresholds"]["P0"]
    p1h_tt = h_fit["H"]["thresholds"]["P1"]
    g3_tt = h_fit["H"]["thresholds"]["P1+G3"]

    cfg_specs_meta["P1/H(frozen-P0-H-thr)"] = {
        "damp_mode": "D1", "use_g3": False, "thr": p0h_tt[0], "tau": p0h_tt[1],
        "tw": float(m_full_std["weak"]),
        "oof_audit": {
            "thr": p0h_tt[0], "tau": p0h_tt[1],
            "oof_exceed_full_pool": h_fit["H"]["oof_exceed"]["P0"],
            "oof_exceed_nonfb_pool": h_fit["H"]["oof_exceed"]["P0"],
            "oof_si_exceed_full_pool": 0, "oof_budget_orig": 5,
            "oof_exceed_ratio": round(h_fit["H"]["oof_exceed"]["P0"] / 5.0, 4),
        },
        "n_blocks_used": 2, "n_blocks_fb": 0,
    }
    cfg_specs_meta["P1/H+G3"] = {
        "damp_mode": "D1", "use_g3": True, "thr": g3_tt[0], "tau": g3_tt[1],
        "tw": float(m_full_std["weak"]),
        "oof_audit": {
            "thr": g3_tt[0], "tau": g3_tt[1],
            "oof_exceed_full_pool": h_fit["H"]["oof_exceed"]["P1+G3"],
            "oof_exceed_nonfb_pool": h_fit["H"]["oof_exceed"]["P1+G3"],
            "oof_si_exceed_full_pool": 0, "oof_budget_orig": 5,
            "oof_exceed_ratio": round(h_fit["H"]["oof_exceed"]["P1+G3"] / 5.0, 4),
        },
        "n_blocks_used": 2, "n_blocks_fb": 0,
    }

    # Build shared-tau batch for deploy_std H configs
    h_batch_same_tau: dict[str, dict[str, Any]] = {}
    need_p1h_parity_out = False
    if is_theia_e5_s0 or is_weak:
        h_batch_same_tau["P1/H_check"] = {
            "damp_mode": "D1", "use_g3": False, "thr": p1h_tt[0], "tau": p1h_tt[1],
        }
        need_p1h_parity_out = True

    if _same_pair(p0h_tt, p1h_tt):
        reused_from["P1/H(frozen-P0-H-thr)"] = "orig:P1/H"
    else:
        # Exact same tau as P1/H (tau_P0 == tau_P1)
        assert abs(p0h_tt[1] - p1h_tt[1]) < 1e-12
        h_batch_same_tau["P1/H(frozen-P0-H-thr)"] = {
            "damp_mode": "D1", "use_g3": False, "thr": p0h_tt[0], "tau": p0h_tt[1],
        }

    # Check if P1/H+G3 shares identical tau with P1/H so it can share the exact same streaming pass!
    g3_shares_tau_with_h = abs(g3_tt[1] - p1h_tt[1]) < 1e-12
    if g3_shares_tau_with_h:
        h_batch_same_tau["P1/H+G3"] = {
            "damp_mode": "D1", "use_g3": True, "thr": g3_tt[0], "tau": g3_tt[1],
        }

    f_spec = None
    if is_weak:
        orig_p1hnf = orig_eval["metrics_by_config"]["P1/H-no-floor"]
        orig_p0hnf = orig_eval["metrics_by_config"]["P0/H-no-floor"]
        f_spec = {
            "test_uniq": test_uniq,
            "primary_cfg": "P1/H_check",
            "thr_P1_H": float(orig_p1h["thr"]),
            "thr_P0_H": float(orig_p0h["thr"]),
            "tau_H": float(orig_p1h["tau"]),
            "thr_P1_Hnf": float(orig_p1hnf["thr"]),
            "thr_P0_Hnf": float(orig_p0hnf["thr"]),
            "tau_Hnf": float(orig_p1hnf["tau"]),
        }

    f_state_raw = None
    p1h_check_out = None
    if h_batch_same_tau:
        out_h_ext = run_stream_extended(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_std, m_pot=m_full_std, config_specs=h_batch_same_tau,
            ratio_g3=ratio_g3_node,
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            t_test_end_ns=t_test_end,
            forensics_spec=f_spec,
        )
        replay_walls["H_batch_ext"] = out_h_ext["wall_s"]
        f_state_raw = out_h_ext["forensics"]
        if need_p1h_parity_out:
            p1h_check_out = out_h_ext["configs"]["P1/H_check"]
        if "P1/H(frozen-P0-H-thr)" in out_h_ext["configs"]:
            cfg_outputs["P1/H(frozen-P0-H-thr)"] = out_h_ext["configs"]["P1/H(frozen-P0-H-thr)"]
        if "P1/H+G3" in out_h_ext["configs"]:
            cfg_outputs["P1/H+G3"] = out_h_ext["configs"]["P1/H+G3"]

    if not g3_shares_tau_with_h:
        out_g3 = run_stream_extended(
            ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=cal_full_std, m_pot=m_full_std,
            config_specs={"P1/H+G3": {"damp_mode": "D1", "use_g3": True, "thr": g3_tt[0], "tau": g3_tt[1]}},
            ratio_g3=ratio_g3_node,
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
            t_test_end_ns=t_test_end,
        )
        cfg_outputs["P1/H+G3"] = out_g3["configs"]["P1/H+G3"]
        replay_walls["P1/H+G3_solo"] = out_g3["wall_s"]

    stream_eval_wall_s = round(perf_counter() - t_str0, 4)

    # 7. FREEZE PREDICTIONS TO DISK BEFORE TOUCHING ANY GT!
    # (Compact prediction hashes & alert lists for auditability)
    pred_freeze_summary: dict[str, Any] = {}
    for cname in EXPLORE_CONFIGS:
        if cname in cfg_outputs:
            em = cfg_outputs[cname]["emitted_alerts"]
            uuids_sorted = sorted(r["uuid"] for r in em.values())
            pred_freeze_summary[cname] = {
                "n_emitted_raw": len(em),
                "raw_sha256": cp1.sha256_bytes("\n".join(uuids_sorted).encode("utf-8")),
            }
        else:
            pred_freeze_summary[cname] = {"reused_from": reused_from[cname]}

    # Also save CLEARSCOPE_E3 unlabeled per-node score summary for cross-seed S0 vs S1-S4 root-cause!
    cs_e3_file_probe_saved: dict[str, Any] | None = None
    if ds == "CLEARSCOPE_E3" and f_state_raw is not None:
        # Collect ALL File UUIDs alerted by P1/H in ANY seed S0..S4 (strictly from unlabeled frozen predictions.json!)
        union_file_uuids: set[str] = set()
        for s_other in SEEDS_5:
            p_other = cp1.read_json(SRC_EVAL_ROOT / "CLEARSCOPE_E3" / f"s{s_other}" / "predictions.json")["predictions"]["P1/H"]
            for rec in p_other:
                if int(node_types[int(rec["nid"])]) == 1:
                    union_file_uuids.add(rec["uuid"])
        # Record this seed's unlabeled scores on those union File UUIDs (BEFORE reading GT!)
        n2t = f_state_raw["n2t"]
        u2nid_all = {un[nid].decode("ascii"): int(nid) for nid in test_uniq.tolist()}
        probe_rows = []
        for u in sorted(union_file_uuids):
            nid = u2nid_all.get(u)
            if nid is None:
                continue
            tu = int(n2t[nid])
            probe_rows.append({
                "uuid": u,
                "nid": nid,
                "template": vocab["id_to_tpl"][int(node_tpl_id[nid])] if vocab else "",
                "max_raw_s2": round(float(f_state_raw["global_max_raw_s2"][tu]), 5),
                "max_q": round(float(f_state_raw["max_q_by_tu"][tu]), 5),
                "max_co_raw": round(float(f_state_raw["max_co_raw_by_tu"][tu]), 5),
                "max_co_d1": round(float(f_state_raw["max_co_d1_by_tu"][tu]), 5),
                "vc_u": round(float(f_state_raw["vc_u_eval_by_nid"][nid]), 5) if nid in f_state_raw["vc_u_eval_by_nid"] else None,
                "emitted_this_seed": int(nid in p1h_check_out["emitted_alerts"]) if p1h_check_out else 0,
            })
        cs_e3_file_probe_saved = {
            "n_union_file_alerts_5seed": len(union_file_uuids),
            "thr_P1_H": float(orig_p1h["thr"]),
            "tw_std": float(m_full_std["weak"]),
            "rows": probe_rows,
        }

    # Write pre-GT freeze file atomically before loading canonical TC6 GT!
    freeze_p = ABL_CKPTS / f".{ds}_s{seed}_frozen_preds.json"
    cp1.write_json(freeze_p, {"dataset": ds, "seed": seed, "frozen": pred_freeze_summary})

    # 8. POST-FREEZE: Load canonical TC6 truth and evaluate all exploration configs + verify parity!
    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)

    # Assert bit-exact TP/FP/alerts_sha256 parity on P1/H_check (THEIA_E5 S0 + all 10 weak-set cells!)
    parity_report: dict[str, Any] = {}
    if p1h_check_out is not None:
        m_chk = esc._evaluate_one_config_on_tc6_truth(
            ds=ds, seed=seed, cfg_name="P1/H_check", cfg_out=p1h_check_out,
            thr=p1h_tt[0], tau=p1h_tt[1], tw=float(m_full_std["weak"]),
            test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
        )
        assert m_chk["TP"] == int(orig_p1h["TP"]) and m_chk["FP"] == int(orig_p1h["FP"]), (
            f"P1/H TP/FP parity FAILED on {ds} S{seed}: got {m_chk['TP']}/{m_chk['FP']} vs orig {orig_p1h['TP']}/{orig_p1h['FP']}"
        )
        assert m_chk["alerts_sha256"] == orig_p1h["alerts_sha256"], (
            f"P1/H alerts_sha256 parity FAILED on {ds} S{seed}!"
        )
        parity_report["P1/H"] = {
            "matched": True,
            "TP": m_chk["TP"], "FP": m_chk["FP"],
            "thr": m_chk["thr"], "tau": m_chk["tau"], "tw": m_chk["tw"],
            "alerts_sha256": m_chk["alerts_sha256"],
        }

    metrics_by_config: dict[str, dict[str, Any]] = {}
    for cname in EXPLORE_CONFIGS:
        sp = cfg_specs_meta[cname]
        oa = sp["oof_audit"]
        if cname in cfg_outputs:
            m = esc._evaluate_one_config_on_tc6_truth(
                ds=ds, seed=seed, cfg_name=cname, cfg_out=cfg_outputs[cname],
                thr=sp["thr"], tau=sp["tau"], tw=sp["tw"],
                test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
            )
            if cname == "S4_rob_pooled":
                assert m["TP"] == int(orig_s4r["TP"]) and m["FP"] == int(orig_s4r["FP"]), (
                    f"S4_rob_pooled TP/FP parity FAILED on {ds} S{seed}: {m['TP']}/{m['FP']} vs {orig_s4r['TP']}/{orig_s4r['FP']}"
                )
                assert m["alerts_sha256"] == orig_s4r["alerts_sha256"], (
                    f"S4_rob_pooled alerts_sha256 parity FAILED on {ds} S{seed}!"
                )
                parity_report["P1/S4_robust"] = {
                    "matched": True,
                    "TP": m["TP"], "FP": m["FP"],
                    "thr": m["thr"], "tau": m["tau"], "tw": m["tw"],
                    "alerts_sha256": m["alerts_sha256"],
                }
        else:
            src_ref = reused_from[cname]
            if src_ref == "orig:P1/S4_robust":
                m = dict(orig_s4r)
                m["config"] = cname
            elif src_ref == "orig:P1/H":
                m = dict(orig_p1h)
                m["config"] = cname
            else:
                raise RuntimeError(f"Unexpected reused_from={src_ref} for {cname}")

        m["group"] = "explore"
        m["oof_exceed_full_pool"] = int(oa["oof_exceed_full_pool"])
        m["oof_exceed_nonfb_pool"] = int(oa["oof_exceed_nonfb_pool"])
        m["oof_si_exceed_full_pool"] = int(oa["oof_si_exceed_full_pool"])
        m["oof_budget_orig"] = int(oa["oof_budget_orig"])
        m["oof_exceed_ratio"] = float(oa["oof_exceed_ratio"])
        m["n_blocks_used"] = int(sp["n_blocks_used"])
        m["n_blocks_fb"] = int(sp["n_blocks_fb"])
        m["reused_from"] = reused_from.get(cname, "")
        m["val_cal_wall_s"] = val_cal_wall_s
        m["stream_eval_wall_s"] = stream_eval_wall_s
        m["cell_wall_s"] = round(perf_counter() - t_cell0, 4)
        m["peak_rss_mib"] = cp1.peak_rss_mib()
        metrics_by_config[cname] = m

    # 9. Weak-set post-freeze forensics summary
    weak_forensics = None
    if is_weak and f_state_raw is not None and p1h_check_out is not None and vocab is not None:
        weak_forensics = _summarize_weak_set_forensics_post_freeze(
            ds=ds, seed=seed, f_state=f_state_raw,
            orig_preds=orig_preds, orig_metrics=orig_eval["metrics_by_config"],
            p1_h_emitted=p1h_check_out["emitted_alerts"],
            node_types=node_types, node_tpl_id=node_tpl_id, node_gamma=node_gamma,
            node_seen_all=node_seen_all, node_train_tpl_count=node_train_tpl_count,
            un=un, vocab=vocab, truth=truth, tw_std=float(m_full_std["weak"]),
        )
        if cs_e3_file_probe_saved is not None:
            weak_forensics["cs_e3_file_probe"] = cs_e3_file_probe_saved

    # Clean temporary freeze sentinel file
    freeze_p.unlink(missing_ok=True)

    cell_wall_s = round(perf_counter() - t_cell0, 4)
    payload = {
        "dataset": ds,
        "seed": int(seed),
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cell_wall_s": cell_wall_s,
        "vc_fus_wall_s": vc_fus_wall_s,
        "val_cal_wall_s": val_cal_wall_s,
        "stream_eval_wall_s": stream_eval_wall_s,
        "replay_walls": replay_walls,
        "peak_rss_mib": cp1.peak_rss_mib(),
        "parity_report": parity_report,
        "g3_meta": g3_meta,
        "deploy_std": m_full_std,
        "deploy_rob": m_full_rob,
        "s4_std": s4_std,
        "s4_rob": s4_rob,
        "h_2fold": {
            "H_thresholds": h_fit["H"]["thresholds"],
            "H_oof_exceed": h_fit["H"]["oof_exceed"],
            "H_folds": h_fit["H"]["folds"],
            "cadets_e3_boundary_H": h_fit["H"]["boundary_export"],
            "cadets_e3_boundary_Hnf": h_fit["H-no-floor"]["boundary_export"] if "H-no-floor" in h_fit else None,
        },
        "metrics_by_config": metrics_by_config,
        "weak_forensics": weak_forensics,
    }
    cp1.write_json(ck_p, payload)

    m_sp = metrics_by_config["S4_std_pooled"]
    m_sm = metrics_by_config["S4_std_median_all"]
    m_rm = metrics_by_config["S4_rob_median_all"]
    m_rd = metrics_by_config["S4_rob_median_dropFB"]
    m_g3 = metrics_by_config["P1/H+G3"]
    m_fr = metrics_by_config["P1/H(frozen-P0-H-thr)"]
    cp1.log(
        f"[CELL {ds} S{seed}] DONE in {cell_wall_s:.2f}s (RSS={payload['peak_rss_mib']}MiB) | "
        f"S4_std(pool/med)={m_sp['TP']}/{m_sp['FP']}({m_sp['MCC']:.4f})/{m_sm['TP']}/{m_sm['FP']}({m_sm['MCC']:.4f}) | "
        f"S4_rob(med/drop)={m_rm['TP']}/{m_rm['FP']}({m_rm['MCC']:.4f})/{m_rd['TP']}/{m_rd['FP']}({m_rd['MCC']:.4f}) | "
        f"frzP0H={m_fr['TP']}/{m_fr['FP']}({m_fr['MCC']:.4f}) | "
        f"P1/H+G3={m_g3['TP']}/{m_g3['FP']}(netFP={m_g3['net_FP']},MCC={m_g3['MCC']:.4f})"
    )

    # Explicitly release all large arrays before next cell
    del (
        node_types, node_tpl_id, node_role_id, node_cat_id, node_train_tpl_count, node_gamma,
        val_full, test_ev, val_uniq, test_uniq, val_deg_dense, test_deg_dense, bundle, un,
        tv_cat_seen, node_seen_all, vb_s_attr_all, vc_models, vc_zstd, vc_sknn, vc_fus_sd,
        va_scores, te_scores, ratio_g3_tpl, ratio_g3_node, cfg_outputs, f_state_raw, p1h_check_out,
        truth, orig_preds, vocab,
    )
    gc.collect()
    return payload


# =============================================================================
# 6. Queue Execution + Smoke ETA + Auto-Compile
# =============================================================================

def _update_state(status: str, completed: list[str], current: str | None, extra: dict[str, Any] | None = None) -> None:
    _, disk_info = check_disk_redline("state_update")
    st = {
        "updated_at_local": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "pid": os.getpid(),
        "completed_count": len(completed),
        "total_cells": len(ALL_30_CELLS),
        "current_cell": current,
        "completed_cells": completed,
        "disk": disk_info,
        "peak_rss_mib": cp1.peak_rss_mib(),
    }
    if extra:
        st.update(extra)
    cp1.write_json(ABL_ROOT / "state.json", st)


def _estimate_total_runtime_from_smoke(smoke_payloads: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """Estimate remaining 27-cell runtime from measured smoke cells + original eval_stream_cell scaling."""
    # Measured baseline wall_s per dataset S0 from frozen 20261222_p1_vs_9g/eval/*/s0/eval_result.json
    orig_s0_walls: dict[str, float] = {}
    for ds in CANONICAL_DS_ORDER:
        ev0 = cp1.read_json(SRC_EVAL_ROOT / ds / "s0" / "eval_result.json")
        orig_s0_walls[ds] = float(ev0["total_eval_wall_s"])

    ratios = []
    for (ds, sd), pl in smoke_payloads.items():
        ev_orig = cp1.read_json(SRC_EVAL_ROOT / ds / f"s{sd}" / "eval_result.json")
        r = float(pl["cell_wall_s"]) / max(float(ev_orig["total_eval_wall_s"]), 1.0)
        ratios.append(r)
    scale = float(np.mean(ratios)) if ratios else 1.25

    per_ds_est: dict[str, float] = {}
    rem_sec = 0.0
    for ds, sd in REMAINING_CELLS:
        ev_orig = cp1.read_json(SRC_EVAL_ROOT / ds / f"s{sd}" / "eval_result.json")
        est_c = float(ev_orig["total_eval_wall_s"]) * scale
        per_ds_est[ds] = per_ds_est.get(ds, 0.0) + est_c
        rem_sec += est_c

    smoke_sec = sum(float(pl["cell_wall_s"]) for pl in smoke_payloads.values())
    return {
        "smoke_wall_sec": round(smoke_sec, 2),
        "measured_scale_vs_orig_eval": round(scale, 3),
        "est_remaining_27_sec": round(rem_sec, 1),
        "est_remaining_27_min": round(rem_sec / 60.0, 1),
        "est_total_30_min": round((smoke_sec + rem_sec) / 60.0, 1),
        "per_dataset_remaining_est_sec": {k: round(v, 1) for k, v in per_ds_est.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TC6 4-fold 2x3 calibration ablation + D1/weak-set forensics + G3-only.")
    ap.add_argument("--smoke-only", action="store_true", help="Stop after 3 smoke cells (default: auto-continue all 30).")
    ap.add_argument("--force", action="store_true", help="Re-run even if checkpoint exists.")
    args = ap.parse_args()

    t_queue0 = perf_counter()
    cp1.log(
        f"=== p1_cpu_ablation START (pid={os.getpid()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
        f"OMP={os.environ.get('OMP_NUM_THREADS')}, nice={os.nice(0)}) ==="
    )

    completed: list[str] = [f"{ds}:S{sd}" for ds, sd in ALL_30_CELLS if (not args.force) and _ckpt_path(ds, sd).exists()]
    _update_state("RUNNING_SMOKE", completed, None)

    smoke_payloads: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        # Phase 1: 3 Smoke Cells (THEIA_E5 S0, CLEARSCOPE_E5 S0, CLEARSCOPE_E3 S1)
        for ds, sd in SMOKE_CELLS:
            tag = f"{ds}:S{sd}"
            _update_state("RUNNING_SMOKE", completed, tag)
            pl = _run_one_cell(ds, sd, force=args.force)
            smoke_payloads[(ds, sd)] = pl
            if tag not in completed:
                completed.append(tag)
            _update_state("RUNNING_SMOKE", completed, None)

        eta = _estimate_total_runtime_from_smoke(smoke_payloads)
        smoke_brief = {
            "completed_at_local": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "eta": eta,
            "cells": {
                f"{ds}:S{sd}": {
                    "cell_wall_s": pl["cell_wall_s"],
                    "val_cal_wall_s": pl["val_cal_wall_s"],
                    "stream_eval_wall_s": pl["stream_eval_wall_s"],
                    "peak_rss_mib": pl["peak_rss_mib"],
                    "parity_report": pl["parity_report"],
                    "metrics_summary": {
                        c: {
                            "TP": m["TP"], "FP": m["FP"], "MCC": m["MCC"],
                            "net_FP": m["net_FP"], "thr": round(float(m["thr"]), 5),
                            "tau": round(float(m["tau"]), 5),
                            "oof_ex_full": m["oof_exceed_full_pool"],
                            "oof_ex_nonfb": m["oof_exceed_nonfb_pool"],
                        }
                        for c, m in pl["metrics_by_config"].items()
                    },
                }
                for (ds, sd), pl in smoke_payloads.items()
            },
        }
        cp1.write_json(ABL_ROOT / "smoke_summary.json", smoke_brief)
        cp1.log(
            f"=== SMOKE 3/3 COMPLETE in {eta['smoke_wall_sec']:.1f}s | "
            f"Scale vs orig={eta['measured_scale_vs_orig_eval']:.2f}x | "
            f"Est remaining 27 cells: {eta['est_remaining_27_min']:.1f} min "
            f"(Total 30 cells: {eta['est_total_30_min']:.1f} min) ==="
        )
        _update_state("SMOKE_DONE_RUNNING_ALL", completed, None, extra={"smoke_eta": eta})

        if args.smoke_only:
            cp1.log("--smoke-only set; exiting after smoke 3/3.")
            return

        # Phase 2: Auto-continue remaining 27 cells without waiting!
        for ds, sd in REMAINING_CELLS:
            tag = f"{ds}:S{sd}"
            _update_state("RUNNING_REMAINING", completed, tag, extra={"smoke_eta": eta})
            _run_one_cell(ds, sd, force=args.force)
            if tag not in completed:
                completed.append(tag)
            _update_state("RUNNING_REMAINING", completed, None, extra={"smoke_eta": eta})

        # Phase 3: Compile the 3 final deliverables!
        _update_state("COMPILING_REPORTS", completed, None, extra={"smoke_eta": eta})
        sys.path.insert(0, str(ABL_SCRIPTS))
        import compile_opt_reports  # noqa: E402
        compile_opt_reports.compile_all()

        total_wall_s = round(perf_counter() - t_queue0, 2)
        _update_state(
            "ALL_DONE", completed, None,
            extra={"smoke_eta": eta, "total_wall_sec": total_wall_s, "total_wall_min": round(total_wall_s / 60.0, 2)},
        )
        cp1.log(f"=== p1_cpu_ablation ALL 30/30 CELLS + 3 DELIVERABLES COMPLETE in {total_wall_s/60.0:.2f} min! ===")

    except cp1.DiskRedlineError as exc:
        _update_state("PAUSED_DISK_REDLINE", completed, None, extra={"error": str(exc)})
        cp1.log(f"[SAFE_EXIT_DISK_REDLINE] {exc}")
        sys.exit(0)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        _update_state("ERROR", completed, None, extra={"error": str(exc), "traceback": tb[-3000:]})
        cp1.log(f"[FATAL_ERROR] {exc}\n{tb}")
        raise


if __name__ == "__main__":
    main()
