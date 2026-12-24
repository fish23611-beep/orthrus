#!/usr/bin/env python3
"""Round 2B: Full Backend Ablation Suite (12 Configs x 30 Cells = 360 Cells) Built on Locked B/H.

STRICT ISOLATION & DISCIPLINE:
  - Read-only inputs:
      experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/
      experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/
      experiments/p1/phase2b_tc6_p1/20261222_p1_round2a_m1b_d1/
  - All new code, logs, checkpoints, TMPDIR, kernels, and deliverables written ONLY inside:
      experiments/p1/phase2b_tc6_p1/20261222_p1_round2b_backend/
  - Pure CPU (CUDA_VISIBLE_DEVICES=""), 4 threads, zero GPU touch, zero retraining, zero path/GT branching.
  - Immutable read-only node_gamma arrays (write=False); explicit independent (edge_gamma, node_gamma) arguments.
  - Freezes predictions BEFORE loading TC6 GT on every cell.
  - Hard disk redline check via shutil.disk_usage before every cell (. < 15 GiB or / < 3 GiB).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import datetime
import gc
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter
from typing import Any

# Force pure-CPU + isolated temp BEFORE importing numpy/common_p1_tc6
BASE_P1 = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1")
R2B_ROOT = BASE_P1 / "20261222_p1_round2b_backend"
R2B_SCRIPTS = R2B_ROOT / "scripts"
R2B_LOGS = R2B_ROOT / "logs"
R2B_CKPTS = R2B_ROOT / "checkpoints"
R2B_KERNELS = R2B_ROOT / "kernels"
R2B_TMP = R2B_ROOT / "tmp"

for _d in (R2B_ROOT, R2B_SCRIPTS, R2B_LOGS, R2B_CKPTS, R2B_KERNELS, R2B_TMP):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TMPDIR"] = str(R2B_TMP)
os.environ["TEMP"] = str(R2B_TMP)
os.environ["TMP"] = str(R2B_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Read-only input roots
SRC_ROOT = BASE_P1 / "20261222_p1_vs_9g"
ABL_ROOT = BASE_P1 / "20261222_p1_cpu_ablation"
R2A_ROOT = BASE_P1 / "20261222_p1_round2a_m1b_d1"

sys.path.insert(0, str(SRC_ROOT / "scripts"))
import common_p1_tc6 as cp1  # noqa: E402

# Copy compiled C kernels read-only into R2B_KERNELS so zero writes ever happen in SRC_ROOT
for _kf in (SRC_ROOT / "kernels").iterdir():
    if _kf.is_file():
        _dst = R2B_KERNELS / _kf.name
        if not _dst.exists() or _dst.stat().st_size != _kf.stat().st_size:
            shutil.copyfile(_kf, _dst)

cp1.OUT_ROOT = R2B_ROOT
cp1.SCRIPTS_DIR = R2B_SCRIPTS
cp1.KERNELS_DIR = R2B_KERNELS
cp1.LOGS_DIR = R2B_LOGS
cp1.TMP_ROOT = R2B_TMP
cp1.set_isolated_tmp_env()

import eval_stream_cell as esc  # noqa: E402
import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
from paper2.schema import INFLOW_TO_SUBJECT_RELS as INF_RELS  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

SRC_CACHE_ROOT = SRC_ROOT / "cache"
SRC_MODELS_ROOT = SRC_ROOT / "models"
R2A_CKPTS = R2A_ROOT / "checkpoints"

CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

# Execution order mandated by prompt: 4 high-info smoke cells first, then remaining 26 cells (heaviest last)
SMOKE_CELLS: tuple[tuple[str, int], ...] = (
    ("CLEARSCOPE_E3", 2),
    ("THEIA_E3", 0),
    ("CADETS_E3", 2),
    ("THEIA_E5", 0),
)
REMAINING_CELLS: tuple[tuple[str, int], ...] = (
    ("CLEARSCOPE_E3", 0), ("CLEARSCOPE_E3", 1), ("CLEARSCOPE_E3", 3), ("CLEARSCOPE_E3", 4),
    ("THEIA_E3", 1), ("THEIA_E3", 2), ("THEIA_E3", 3), ("THEIA_E3", 4),
    ("CLEARSCOPE_E5", 0), ("CLEARSCOPE_E5", 1), ("CLEARSCOPE_E5", 2), ("CLEARSCOPE_E5", 3), ("CLEARSCOPE_E5", 4),
    ("CADETS_E3", 0), ("CADETS_E3", 1), ("CADETS_E3", 3), ("CADETS_E3", 4),
    ("THEIA_E5", 1), ("THEIA_E5", 2), ("THEIA_E5", 3), ("THEIA_E5", 4),
    ("CADETS_E5", 0), ("CADETS_E5", 1), ("CADETS_E5", 2), ("CADETS_E5", 3), ("CADETS_E5", 4),
)
ALL_30_CELLS: tuple[tuple[str, int], ...] = SMOKE_CELLS + REMAINING_CELLS

NEW_CONFIGS_9: tuple[str, ...] = (
    "w/o Edge Gamma",
    "w/o Node Gamma",
    "w/o Both Gamma",
    "w/o M1b",
    "w/o V1",
    "w/o Tier-2",
    "w/o Direct-D1",
    "B/H-no-floor",
    "Singleton-only",
)
NT_NAMES: dict[int, str] = {0: "Subject", 1: "File", 2: "Netflow"}

DISK_REDLINE_DATA_GIB: float = 15.0
DISK_REDLINE_ROOT_GIB: float = 3.0


# =============================================================================
# 1. Disk Safety & Parameterized M1b + Attribution with Explicit (edge_gamma, node_gamma)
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


def _fit_pot_params_explicit_r2b(
    cal: Any,
    x: np.ndarray,
    g: Any,
    hours: float,
    *,
    node_gamma_use: np.ndarray,
    lower: float | None,
    call_tag: str,
) -> dict[str, Any]:
    """Exact mirror of eval_stream_cell._fit_pot_params_explicit with explicit immutable node_gamma_use."""
    raw_sigma = float(cal.sigma_tail_)
    if lower is not None:
        cal.sigma_tail_ = max(raw_sigma, float(lower))
        floor_hit = int(float(lower) > raw_sigma)
    else:
        floor_hit = 0
    eff_sigma = float(cal.sigma_tail_)
    q = cal.transform(x)
    tw, k_weak = cal.hourly_threshold_on_q(q, hours, tf.R_WEAK_PRIMARY)
    w = np.flatnonzero((q >= tw) & (np.maximum(node_gamma_use[g.src], node_gamma_use[g.dst]) * q >= tw))
    kp = max(1, int(round(tf.R_PAIR_DEV * hours)))
    pairs = tf.find_directed_weak_pairs_v2(g, w, q, tw, enable_proc_bridge=False, max_proc_fanout=16)
    tp = float(pairs[kp - 1]["pair_score"]) if len(pairs) >= kp else 0.0
    used_fb = int(getattr(cal, "used_fallback_", False))
    rec = {
        "call_tag": call_tag,
        "lower_arg": None if lower is None else float(lower),
        "n_edges_fit": int(x.size),
        "n_tail_exceed": int(getattr(cal, "n_tail_", 0)),
        "u_anchor": float(getattr(cal, "u_anchor_", 0.0)),
        "raw_sigma": raw_sigma,
        "effective_sigma": eff_sigma,
        "floor_hit": floor_hit,
        "used_fallback": used_fb,
        "weak": float(tw),
        "k_weak": int(k_weak),
        "strong": float(cal.q_max_dev_),
        "pair": float(tp),
        "hours": float(hours),
    }
    if lower is None:
        assert floor_hit == 0 and abs(eff_sigma - raw_sigma) < 1e-12
    return rec


def _merge_traces_into_regions_r2b(
    graph: Any,
    traces: list[dict[str, Any]],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
    *,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_region_edges: int = 2000,
) -> list[list[int]]:
    """Exact mirror of paper2.backend._merge_traces_into_regions with explicit node_gamma_use (L997)."""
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


def _extract_region_terminals_r2b(
    graph: Any,
    region_eids: list[int],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
) -> dict[int, int]:
    """Exact mirror of paper2.backend._extract_region_terminals with explicit node_gamma_use (L1070)."""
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


def _compute_m1b_corroboration_r2b(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    un: np.ndarray,
    *,
    edge_gamma_use: np.ndarray,
    node_gamma_use: np.ndarray,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
    """Exact mirror of compute_m1b_corroboration + Round 2A provenance with SEPARATE (edge_gamma_use, node_gamma_use).
      - edge_gamma_use controls supporting edge weight w_fam = sqrt(edge_gamma[u] * edge_gamma[v]) (backend.py L1122)
      - node_gamma_use controls node-level multiplier gamma_x = node_gamma[x] (backend.py L1217)
    """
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
            w_fam = math.sqrt(float(edge_gamma_use[u]) * float(edge_gamma_use[v]))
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

        gamma_x = float(node_gamma_use[x])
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


def eval_split_m1b_and_attr_r2b(
    graph: Any,
    uniq_nodes: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    tau_strong: float,
    tau_pair: float,
    split_hours: float,
    un: np.ndarray,
    *,
    edge_gamma_use: np.ndarray,
    node_gamma_use: np.ndarray,
    max_cand_events: int = 6000,
    max_strong_seeds: int = 200,
    max_weak_pair_per_hour: float = be.PAIR_CAP_PER_HOUR,
    window_ns: int = cp1.WINDOW_NS_15M,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
    """Single-pass Stage A + M1b corroboration + Direct-D1 & Prop-D1 attribution with explicit (edge_gamma, node_gamma).

    Eliminates duplicate compute_m1b_corroboration calls while preserving 100% bit-for-bit parity with
    paper2.backend.eval_split_m1b + eval_stream_cell._attribution + run_round2a._attribution_r2a.
    """
    g_src = node_gamma_use[graph.src]
    g_dst = node_gamma_use[graph.dst]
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

    regions = _merge_traces_into_regions_r2b(graph, all_traces, q_scores, tau_weak, node_gamma_use, window_ns=window_ns)

    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}

    for reg_eids in regions:
        nom = _extract_region_terminals_r2b(graph, reg_eids, q_scores, tau_weak, node_gamma_use)
        cm = _compute_m1b_corroboration_r2b(
            graph, reg_eids, nom, q_scores, tau_weak, un,
            edge_gamma_use=edge_gamma_use, node_gamma_use=node_gamma_use, window_ns=window_ns,
        )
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

    # Single-edge attribution (exact float32 accumulator parity with paper2.backend.eval_split_m1b L1366)
    n_u = int(uniq_nodes.size)
    max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
    np.maximum.at(max_node_q, graph.src, node_gamma_use[graph.src] * q_scores)
    np.maximum.at(max_node_q, graph.dst, node_gamma_use[graph.dst] * q_scores)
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

    # Original Direct-D1 grouping
    edges_d1 = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys_d1 = {n: esc._coorigin_key(graph, n, e) for n, e in edges_d1.items()}
    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}

    # Prop-D1 (Variant B) grouping: strictly passive nodes in best and NOT in edges_d1
    prop_keys: dict[int, tuple[Any, ...]] = {}
    for n, r in best.items():
        if int(graph.node_types[n]) == 0:
            continue
        if n in edges_d1:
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

    return {
        "regions": regions,
        "best": best,
        "corrob_arr": corrob_arr,
        "single_attr": single_attr,
        "edges_d1": edges_d1,
        "keys_d1": keys_d1,
        "ms_d1": ms_d1,
        "prop_keys": prop_keys,
        "ms_prop_gt1": ms_prop_gt1,
    }


def _apply_damping_prop_soft(co: np.ndarray, ix: np.ndarray, ms_prop_gt1: dict[int, int]) -> np.ndarray:
    out = co.copy()
    if ms_prop_gt1:
        p = np.searchsorted(ix, list(ms_prop_gt1.keys()))
        out[p] /= np.sqrt(np.asarray(list(ms_prop_gt1.values()), dtype=np.float64))
    return out


def _apply_damping_prop_singleton(co: np.ndarray, ix: np.ndarray, ms_prop_gt1: dict[int, int]) -> np.ndarray:
    """Hard singleton rule: m==1 keeps p, m>1 sets non-terminal passive propagation score to 0.0."""
    out = co.copy()
    if ms_prop_gt1:
        p = np.searchsorted(ix, list(ms_prop_gt1.keys()))
        out[p] = 0.0
    return out


def _compute_wom1b_window(
    ev_hz: dict[str, np.ndarray],
    qp_hz: np.ndarray,
    hz_uniq: np.ndarray,
    node_types: np.ndarray,
    node_cat_id: np.ndarray,
    node_gamma_use: np.ndarray,
    tw_p: float,
    un: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, tuple[Any, ...]]]:
    """Compute w/o M1b single-edge Tier-1 score `si_hz` + Direct-D1 damped copy `co_hz` on passive direct candidates.
      - Subject: co = si
      - Passive direct candidate (incident edge with q >= tw_p and gamma*q >= tw_p): winning edge e_win -> Direct-D1 -> co = si / sqrt(m)
      - Other passive nodes (below tw_p): co = si (no propagation candidates generated).
    """
    src = ev_hz["src"]
    dst = ev_hz["dst"]
    rel = ev_hz["rel"]
    tf_e = ev_hz["t_first"]

    loc_s = np.searchsorted(hz_uniq, src)
    loc_d = np.searchsorted(hz_uniq, dst)
    si_s = node_gamma_use[src].astype(np.float64) * qp_hz
    si_d = node_gamma_use[dst].astype(np.float64) * qp_hz

    si_hz = np.zeros(hz_uniq.size, dtype=np.float64)
    np.maximum.at(si_hz, loc_s, si_s)
    np.maximum.at(si_hz, loc_d, si_d)

    # Identify passive direct candidates (q >= tw_p & gamma[n]*q >= tw_p) & winning edge
    cand_eids = np.flatnonzero(qp_hz >= tw_p)
    best_rank: dict[int, tuple[Any, ...]] = {}
    win_edge: dict[int, int] = {}

    if cand_eids.size > 0:
        for e in cand_eids.tolist():
            qv = float(qp_hz[e])
            u = int(src[e])
            v = int(dst[e])
            for n in (u, v):
                if int(node_types[n]) == 0:
                    continue
                attr_v = float(node_gamma_use[n]) * qv
                if attr_v < tw_p:
                    continue
                rk = (-qv, int(tf_e[e]), un[u], un[v], int(rel[e]), int(e))
                prev = best_rank.get(n)
                if prev is None or rk < prev:
                    best_rank[n] = rk
                    win_edge[n] = int(e)

    keys_d1: dict[int, tuple[Any, ...]] = {}
    for n, e in win_edge.items():
        r_i = int(rel[e])
        is_inf = bool(INF_RELS[r_i])
        act = int(dst[e]) if is_inf else int(src[e])
        peer = int(src[e]) if is_inf else int(dst[e])
        if peer == n and int(node_types[act]) == 0:
            keys_d1[n] = (act, int(tf_e[e]) // cp1.WINDOW_NS_15M, r_i, is_inf, int(node_cat_id[n]))
        else:
            keys_d1[n] = ("node", int(n))

    cnt_d1 = Counter(keys_d1.values())
    ms_d1 = {n: cnt_d1[k] for n, k in keys_d1.items() if cnt_d1[k] > 1}
    co_hz = si_hz.copy()
    if ms_d1:
        p = np.searchsorted(hz_uniq, list(ms_d1.keys()))
        co_hz[p] /= np.sqrt(np.asarray(list(ms_d1.values()), dtype=np.float64))
    return co_hz, si_hz, win_edge, keys_d1


# =============================================================================
# 2. Shared-Graph Streaming Engine (Supports Multiple Configs + Different Taus Safely!)
# =============================================================================

def run_stream_r2b_group(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    bundle: dict[str, Any],
    node_seen: np.ndarray,
    un: np.ndarray,
    cal_pot: Any,
    m_pot_by_nflag: dict[int, dict[str, Any]],
    edge_gamma_use: np.ndarray,
    gamma_real: np.ndarray,
    gamma_ones: np.ndarray,
    config_specs: dict[str, dict[str, Any]],
    vb_s_attr_by_nid: np.ndarray | None = None,
    vc_zstd: Any | None = None,
    vc_sknn: Any | None = None,
    vc_fus: Any | None = None,
    t_test_end_ns: int | None = None,
    collect_null_only: bool = False,
    tick_ns: int = cp1.WINDOW_NS_15M,
) -> dict[str, Any]:
    """Run 1+ configs sharing the SAME edge_gamma_use & cal_pot in ONE streaming pass.

    Supports:
      - Different node_gamma flags (N=1 vs N=0) sharing the SAME causal IntervalTemporalGraph g_hz!
      - Different `tau` thresholds across configs (each config strictly checks its OWN cfg_has_cand,
        preserving 100.0% bit-for-bit solo-run causality & emission parity!).
      - Both M1b configs (`kind='m1b'`) and `w/o M1b` (`kind='wom1b'`) sharing vc_streamer & vc_u_cache_win!
      - Independent V1 (`enable_v1`), Tier-2 (`enable_t2`), Direct-D1 (`direct_d1`), Prop-D1 (`prop_mode`).
    ZERO GT is read inside this function.
    """
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)

    def _empty_res() -> dict[str, Any]:
        return {
            "configs": {
                cname: {
                    "emitted_alerts": {},
                    "max_co_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_si_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "max_ext_by_nid": np.zeros(num_nodes, dtype=np.float64),
                    "ever_term_by_nid": np.zeros(num_nodes, dtype=np.bool_),
                    "n_candidates_corrob": 0,
                    "t2_absorbed_by_t1_nids": [],
                }
                for cname in config_specs
            },
            "wall_s": round(perf_counter() - t0, 4),
        }

    if n_e == 0:
        return _empty_res()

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

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, edge_gamma_use)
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
            "t2_absorbed_by_t1_nids": set(),
        }
        for cname in config_specs
    }

    # Determine which node_gamma flags (0 and/or 1) are needed in this batch
    nflags_used = sorted({int(spec["n_flag"]) for spec in config_specs.values()})
    ng_by_flag = {1: gamma_real, 0: gamma_ones}
    # Note: tw_p is identical across N=0 and N=1 for the same cal_pot!
    tw_shared = float(next(iter(m_pot_by_nflag.values()))["weak"])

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

            w_si_by_nf: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            max_w_si_by_nf: dict[int, float] = {}
            for nf in nflags_used:
                ngu = ng_by_flag[nf]
                ws_s = ngu[w_src].astype(np.float64) * qp_w
                ws_d = ngu[w_dst].astype(np.float64) * qp_w
                w_si_by_nf[nf] = (ws_s, ws_d)
                max_w_si_by_nf[nf] = max(float(ws_s.max()), float(ws_d.max())) if qp_w.size else 0.0

            # Always update max_si_by_nid unconditionally for every config
            for cname, cspec in config_specs.items():
                st_d = cfg_state[cname]
                ws_s, ws_d = w_si_by_nf[int(cspec["n_flag"])]
                np.maximum.at(st_d["max_si_by_nid"], w_src, ws_s)
                np.maximum.at(st_d["max_si_by_nid"], w_dst, ws_d)

            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start = int(w_starts[hz_ptr])
            hz_end = e0

            has_weak_w = bool(np.any(qp_w >= tw_shared))
            max_subj_si_w = -1.0
            if not has_weak_w and not collect_null_only:
                # Note: gamma_real[Subject] == 1.0 == gamma_ones[Subject] ALWAYS
                sub_s_m = node_types[w_src] == 0
                sub_d_m = node_types[w_dst] == 0
                ws_s0, ws_d0 = w_si_by_nf[nflags_used[0]]
                if np.any(sub_s_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_s0[sub_s_m].max()))
                if np.any(sub_d_m):
                    max_subj_si_w = max(max_subj_si_w, float(ws_d0[sub_d_m].max()))

            # Check per-config has_cand strictly (so different tau values NEVER cross-contaminate!)
            active_cfgs: list[str] = []
            for cname, cspec in config_specs.items():
                nf = int(cspec["n_flag"])
                if cspec["kind"] == "wom1b":
                    if has_weak_w or (
                        not collect_null_only
                        and (max_w_si_by_nf[nf] > float(cspec["thr"]) or max_subj_si_w > float(cspec["tau"]))
                    ):
                        active_cfgs.append(cname)
                    else:
                        # Quiet window for w/o M1b: all edges < tw_p, so co == si strictly!
                        ws_s, ws_d = w_si_by_nf[nf]
                        np.maximum.at(cfg_state[cname]["max_co_by_nid"], w_src, ws_s)
                        np.maximum.at(cfg_state[cname]["max_co_by_nid"], w_dst, ws_d)
                else:
                    if has_weak_w or (not collect_null_only and max_subj_si_w > float(cspec["tau"])):
                        active_cfgs.append(cname)

            if not active_cfgs:
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = esc._slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_pass_m = ~hz_sub_m
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            # Determine which active M1b n_flags need g_hz + M1b, and whether wom1b is active
            active_m1b_nfs = sorted({int(config_specs[c]["n_flag"]) for c in active_cfgs if config_specs[c]["kind"] == "m1b"})
            need_wom1b = any(config_specs[c]["kind"] == "wom1b" for c in active_cfgs)

            g_hz = None
            m1b_by_nf: dict[int, dict[str, Any]] = {}
            reg_max_tl_by_nf: dict[int, dict[int, int]] = {}
            co_cache_by_key: dict[tuple[int, int, str], np.ndarray] = {}

            if active_m1b_nfs:
                # IntervalTemporalGraph does NOT use node_gamma for CSR/hubs/tracing; build ONCE!
                g_hz = be.IntervalTemporalGraph(
                    ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                    gamma_real, node_train_tpl_count, deg_causal,
                    use_interval=True, hub_mode="adaptive_passive",
                    hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
                )
                for nf in active_m1b_nfs:
                    mp = m_pot_by_nflag[nf]
                    res_m = eval_split_m1b_and_attr_r2b(
                        g_hz, hz_uniq, qp_hz, float(mp["weak"]), float(mp["strong"]), float(mp["pair"]), hz_hours, un,
                        edge_gamma_use=edge_gamma_use, node_gamma_use=ng_by_flag[nf],
                    )
                    m1b_by_nf[nf] = res_m
                    if not collect_null_only and res_m["regions"]:
                        rmap: dict[int, int] = {}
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
                        reg_max_tl_by_nf[nf] = rmap
                    else:
                        reg_max_tl_by_nf[nf] = {}

            wom1b_res = None
            if need_wom1b:
                wom1b_res = _compute_wom1b_window(
                    ev_hz, qp_hz, hz_uniq, node_types, node_cat_id, gamma_real, tw_shared, un
                )

            vc_u_cache_win: dict[int, float] = {}

            for cname in active_cfgs:
                cspec = config_specs[cname]
                st_d = cfg_state[cname]
                nf = int(cspec["n_flag"])

                if cspec["kind"] == "wom1b":
                    assert wom1b_res is not None
                    co_hz, si_hz, wom1b_edges, wom1b_keys = wom1b_res
                    np.maximum.at(st_d["max_co_by_nid"], hz_uniq, co_hz)
                    np.maximum.at(st_d["max_si_by_nid"], hz_uniq, si_hz)
                    if not collect_null_only:
                        pos_co = np.flatnonzero(co_hz > 0.0)
                        if pos_co.size:
                            st_d["corrob_nodes_seen"].update(hz_uniq[pos_co].tolist())
                    if collect_null_only:
                        continue

                    thr_v = float(cspec["thr"])
                    tau_v = float(cspec["tau"])
                    t1_pre = (co_hz > thr_v) & (co_hz > 0.0)
                    t2_raw_cond = hz_sub_m & (~node_seen[hz_uniq]) & (si_hz > tau_v) & (si_hz > 0.0)
                    absorbed_pos = np.flatnonzero(t1_pre & t2_raw_cond)
                    if absorbed_pos.size:
                        st_d["t2_absorbed_by_t1_nids"].update(hz_uniq[absorbed_pos].tolist())
                    t2_hz = (~t1_pre) & t2_raw_cond

                    emitted = st_d["emitted_alerts"]
                    pass_pos = [p for p in np.flatnonzero(t1_pre & hz_pass_m).tolist() if int(hz_uniq[p]) not in emitted]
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
                            e_attr = wom1b_edges.get(nid, -1)
                            q1_key = wom1b_keys.get(nid, ("node", nid))
                            if e_attr >= 0:
                                ev_t_ns = int(ev_hz["t_last"][e_attr])
                            else:
                                ev_t_ns = int(max_tl_causal[nid])
                            if ev_t_ns > window_end_ns:
                                ev_t_ns = window_end_ns
                            aq_score = (
                                (1000.0 + float(co_hz[pos]) / max(thr_v, 1e-6))
                                if tier_v == 1
                                else (500.0 + float(si_hz[pos]) / max(tau_v, 1e-6))
                            )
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
                    continue

                # M1b-based config
                res_m = m1b_by_nf[nf]
                co_raw = res_m["corrob_arr"]
                si_hz = res_m["single_attr"]
                direct_d1 = int(cspec["direct_d1"])
                prop_mode = str(cspec["prop_mode"])  # "soft" | "singleton" | "none"
                ckey = (nf, direct_d1, prop_mode)
                if ckey not in co_cache_by_key:
                    base_co = esc._apply_damping(co_raw, hz_uniq, "D1" if direct_d1 else "D0", res_m["ms_d1"])
                    if prop_mode == "soft":
                        co_cache_by_key[ckey] = _apply_damping_prop_soft(base_co, hz_uniq, res_m["ms_prop_gt1"])
                    elif prop_mode == "singleton":
                        co_cache_by_key[ckey] = _apply_damping_prop_singleton(base_co, hz_uniq, res_m["ms_prop_gt1"])
                    elif prop_mode == "none":
                        co_cache_by_key[ckey] = base_co
                    else:
                        raise ValueError(f"Unknown prop_mode={prop_mode!r}")
                co_hz = co_cache_by_key[ckey]

                np.maximum.at(st_d["max_co_by_nid"], hz_uniq, co_hz)
                np.maximum.at(st_d["max_si_by_nid"], hz_uniq, si_hz)
                if not collect_null_only:
                    pos_co = np.flatnonzero(co_hz > 0.0)
                    if pos_co.size:
                        st_d["corrob_nodes_seen"].update(hz_uniq[pos_co].tolist())

                if collect_null_only:
                    continue

                thr_v = float(cspec["thr"])
                tau_v = float(cspec["tau"])
                enable_v1 = bool(cspec.get("enable_v1", True))
                enable_t2 = bool(cspec.get("enable_t2", True))

                t1_pre = (co_hz > thr_v) & (co_hz > 0.0)
                if enable_t2:
                    t2_hz = (~t1_pre) & hz_sub_m & (~node_seen[hz_uniq]) & (si_hz > tau_v) & (si_hz > 0.0)
                else:
                    t2_hz = np.zeros(hz_uniq.size, dtype=np.bool_)

                emitted = st_d["emitted_alerts"]
                veto_hz = np.ones(hz_uniq.size, dtype=np.bool_)
                if enable_v1 and need_vc:
                    pass_pos = [p for p in np.flatnonzero(t1_pre & hz_pass_m).tolist() if int(hz_uniq[p]) not in emitted]
                    if pass_pos:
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
                    edges_p = res_m["edges_d1"]
                    prop_keys = res_m["prop_keys"]
                    rmap = reg_max_tl_by_nf[nf]
                    for pos in new_positions:
                        nid = int(hz_uniq[pos])
                        if nid in emitted:
                            continue
                        tier_v = 1 if bool(t1_hz[pos]) else 2
                        e_attr = edges_p.get(nid, -1)
                        if tier_v == 2:
                            e_attr = esc._incident_best_edge(g_hz, nid, qp_hz, un)
                        if prop_mode in ("soft", "singleton") and tier_v == 1 and nid in prop_keys:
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
                            (1000.0 + float(co_hz[pos]) / max(thr_v, 1e-6))
                            if tier_v == 1
                            else (500.0 + float(si_hz[pos]) / max(tau_v, 1e-6))
                        )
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
    finally:
        vc_streamer.close()

    for cname in cfg_state:
        cfg_state[cname]["n_candidates_corrob"] = len(cfg_state[cname].pop("corrob_nodes_seen"))
        cfg_state[cname]["t2_absorbed_by_t1_nids"] = sorted(cfg_state[cname]["t2_absorbed_by_t1_nids"])

    return {
        "configs": cfg_state,
        "wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 3. 2-Fold H (and H-no-floor) VAL OOF Calibration by Edge-Gamma Regime
# =============================================================================

def _fit_2fold_regime(
    *,
    regime_tag: str,
    bundle: dict[str, Any],
    folds2: list[dict[str, Any]],
    g_f2: list[Any],
    va_scores: np.ndarray,
    un: np.ndarray,
    cal_full: Any,
    edge_gamma_use: np.ndarray,
    gamma_real: np.ndarray,
    gamma_ones: np.ndarray,
    oof_specs: dict[str, dict[str, Any]],
    also_fit_no_floor_for: str | None = None,
) -> dict[str, Any]:
    """Run 2-fold balanced diurnal H OOF calibration for a group of configs sharing edge_gamma_use."""
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    v_uniq = bundle["val_uniq"]
    dummy_seen = np.zeros(num_nodes, dtype=np.bool_)
    ng_by_flag = {1: gamma_real, 0: gamma_ones}
    nflags_used = sorted({int(s["n_flag"]) for s in oof_specs.values()})

    pools_comb = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in oof_specs}
    pools_co = {k: np.zeros(len(v_uniq), dtype=np.float64) for k in oof_specs}
    pools_si = {nf: np.zeros(len(v_uniq), dtype=np.float64) for nf in nflags_used}
    tau_by_nf = {nf: 0.0 for nf in nflags_used}

    if also_fit_no_floor_for is not None:
        nf_pool_comb = np.zeros(len(v_uniq), dtype=np.float64)
        nf_pool_co = np.zeros(len(v_uniq), dtype=np.float64)
        nf_pool_si = np.zeros(len(v_uniq), dtype=np.float64)
        nf_tau = 0.0
        nf_floor_hits = 0

    lower_val = float(cal_full.sigma_tail_)
    fold_diags: list[dict[str, Any]] = []

    for i in range(2):
        f_fit = folds2[i]
        f_ev = folds2[1 - i]
        x_fit = tf.familiarity_edge_score(va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], edge_gamma_use)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        raw_sig_f = float(c_f.sigma_tail_)

        m_pot_by_nf: dict[int, dict[str, Any]] = {}
        for nf in nflags_used:
            # Copy calibrator state or restore raw_sig_f? Both nflags use identical lower_val -> identical c_f!
            c_f.sigma_tail_ = raw_sig_f
            m_pot_by_nf[nf] = _fit_pot_params_explicit_r2b(
                c_f, x_fit, g_f2[i], f_fit["hours"],
                node_gamma_use=ng_by_flag[nf], lower=lower_val, call_tag=f"{regime_tag}_N{nf}_f{i}->f{1-i}",
            )
        fold_diags.append({"fold": f"f{i}->f{1-i}", **m_pot_by_nf[nflags_used[0]]})

        res_null = run_stream_r2b_group(
            ev_stream=f_ev["split"],
            raw_edge_scores=va_scores[f_ev["lt"]],
            bundle=bundle,
            node_seen=dummy_seen,
            un=un,
            cal_pot=c_f,
            m_pot_by_nflag=m_pot_by_nf,
            edge_gamma_use=edge_gamma_use,
            gamma_real=gamma_real,
            gamma_ones=gamma_ones,
            config_specs=oof_specs,
            collect_null_only=True,
        )
        u_ev = f_ev["uniq_nodes"]
        pos_ev = np.searchsorted(v_uniq, u_ev)

        # Accumulate si pools per n_flag
        for nf in nflags_used:
            rep_cfg = next(k for k, s in oof_specs.items() if int(s["n_flag"]) == nf)
            si_ev = res_null["configs"][rep_cfg]["max_si_by_nid"][u_ev]
            if si_ev.size:
                tau_by_nf[nf] = max(tau_by_nf[nf], float(si_ev.max()))
                np.maximum.at(pools_si[nf], pos_ev, si_ev)
        for k, sp in oof_specs.items():
            co_ev = res_null["configs"][k]["max_co_by_nid"][u_ev]
            si_ev = res_null["configs"][k]["max_si_by_nid"][u_ev]
            np.maximum.at(pools_co[k], pos_ev, co_ev)
            np.maximum.at(pools_comb[k], pos_ev, np.maximum(co_ev, si_ev))

        # Optional B/H-no-floor fold pass (reuses exact H fold when floor_hit == 0!)
        if also_fit_no_floor_for is not None:
            fhit = int(m_pot_by_nf[1]["floor_hit"])
            nf_floor_hits += fhit
            if fhit == 0:
                co_nf = res_null["configs"][also_fit_no_floor_for]["max_co_by_nid"][u_ev]
                si_nf = res_null["configs"][also_fit_no_floor_for]["max_si_by_nid"][u_ev]
            else:
                c_nf = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
                m_nf = _fit_pot_params_explicit_r2b(
                    c_nf, x_fit, g_f2[i], f_fit["hours"],
                    node_gamma_use=gamma_real, lower=None, call_tag=f"B_H_no_floor_f{i}->f{1-i}",
                )
                res_nf = run_stream_r2b_group(
                    ev_stream=f_ev["split"],
                    raw_edge_scores=va_scores[f_ev["lt"]],
                    bundle=bundle,
                    node_seen=dummy_seen,
                    un=un,
                    cal_pot=c_nf,
                    m_pot_by_nflag={1: m_nf},
                    edge_gamma_use=edge_gamma_use,
                    gamma_real=gamma_real,
                    gamma_ones=gamma_ones,
                    config_specs={also_fit_no_floor_for: oof_specs[also_fit_no_floor_for]},
                    collect_null_only=True,
                )
                co_nf = res_nf["configs"][also_fit_no_floor_for]["max_co_by_nid"][u_ev]
                si_nf = res_nf["configs"][also_fit_no_floor_for]["max_si_by_nid"][u_ev]
            if si_nf.size:
                nf_tau = max(nf_tau, float(si_nf.max()))
                np.maximum.at(nf_pool_si, pos_ev, si_nf)
            np.maximum.at(nf_pool_co, pos_ev, co_nf)
            np.maximum.at(nf_pool_comb, pos_ev, np.maximum(co_nf, si_nf))

    thresholds: dict[str, tuple[float, float]] = {}
    oof_audit: dict[str, dict[str, int]] = {}
    for k, sp in oof_specs.items():
        nf = int(sp["n_flag"])
        pl = pools_comb[k]
        thr = float(np.partition(pl, -6)[-6]) if len(pl) >= 6 else (float(pl.max()) if len(pl) else 0.0)
        tau_v = float(tau_by_nf[nf])
        thresholds[k] = (thr, tau_v)
        oof_audit[k] = {
            "oof_exceed_comb_pool": int(np.sum(pl > thr)),
            "oof_exceed_co_pool": int(np.sum(pools_co[k] > thr)),
            "oof_exceed_si_pool": int(np.sum(pools_si[nf] > tau_v)),
        }

    if also_fit_no_floor_for is not None:
        thr_nf = (
            float(np.partition(nf_pool_comb, -6)[-6])
            if len(nf_pool_comb) >= 6
            else (float(nf_pool_comb.max()) if len(nf_pool_comb) else 0.0)
        )
        thresholds["B/H-no-floor"] = (thr_nf, float(nf_tau))
        oof_audit["B/H-no-floor"] = {
            "oof_exceed_comb_pool": int(np.sum(nf_pool_comb > thr_nf)),
            "oof_exceed_co_pool": int(np.sum(nf_pool_co > thr_nf)),
            "oof_exceed_si_pool": int(np.sum(nf_pool_si > nf_tau)),
            "n_folds_floor_hit": int(nf_floor_hits),
        }

    return {
        "thresholds": thresholds,
        "oof_audit": oof_audit,
        "folds": fold_diags,
        "wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 4. Single-Cell Execution Driver (Strict Predict-Freeze -> GT Association)
# =============================================================================

def _ckpt_path(ds: str, seed: int) -> Path:
    return R2B_CKPTS / f"{ds}_s{seed}.json"


def _run_one_cell(ds: str, seed: int, *, force: bool = False) -> dict[str, Any]:
    ck_p = _ckpt_path(ds, seed)
    if (not force) and ck_p.exists():
        cp1.log(f"[CELL {ds} S{seed}] Checkpoint exists ({ck_p.name}), reusing.")
        return cp1.read_json(ck_p)

    ok_disk, disk_info = check_disk_redline(f"pre_cell_{ds}_S{seed}")
    if not ok_disk:
        raise cp1.DiskRedlineError(f"Disk redline hit before {ds} S{seed}: {disk_info}")

    t_cell0 = perf_counter()
    is_smoke = (ds, seed) in SMOKE_CELLS
    cp1.log(
        f"[CELL {ds} S{seed}] START (smoke={is_smoke}, disk free /={disk_info['root_free_gib']:.2f}GiB "
        f".={disk_info['data_free_gib']:.2f}GiB)"
    )

    cdir = SRC_CACHE_ROOT / ds
    mdir = SRC_MODELS_ROOT / ds / f"s{seed}"
    r2a_ck = cp1.read_json(R2A_CKPTS / f"{ds}_s{seed}.json")
    orig_b_metrics = r2a_ck["metrics_by_config"]["B"]
    orig_b_alerts = r2a_ck["alerts_in_eval_by_cfg"]["B"]

    # 1. Load frozen cache + S2_mean scores ONCE (read-only!)
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)
    gamma_ones = np.ones(num_nodes, dtype=np.float32)
    # Enforce strict immutability so NO code can ever mutate shared node_gamma in-place!
    gamma_real.setflags(write=False)
    gamma_ones.setflags(write=False)

    vocab = cp1.read_json(cdir / "vocab.json")
    id_to_tpl: list[str] = vocab["id_to_tpl"]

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
        "node_gamma": gamma_real,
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
    assert va_scores.size == val_full["src"].size and te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # 2. Fit causal View C fusion ONCE on benign VAL (invariant across all configs!)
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

    # 3. Build shared 2-fold balanced diurnal VAL partition ONCE
    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [esc._make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]
    g_val_full = esc._make_itg(bundle, val_full, val_deg_dense)

    # =========================================================================
    # REGIME E=1 (Edge Gamma ON): deploy POT + 2-fold H/H-no-floor OOF + TEST
    # Covers: Full B/H (parity check), w/o V1, w/o Tier-2, w/o Direct-D1,
    #         B/H-no-floor, Singleton-only, w/o M1b, AND w/o Node Gamma (E=1, N=0)!
    # =========================================================================
    t_e1_0 = perf_counter()
    x_val_e1 = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full_e1 = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val_e1)
    m_full_e1_n1 = _fit_pot_params_explicit_r2b(
        cal_full_e1, x_val_e1, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None, call_tag="deploy_E1_N1"
    )
    m_full_e1_n0 = _fit_pot_params_explicit_r2b(
        cal_full_e1, x_val_e1, g_val_full, val_hours, node_gamma_use=gamma_ones, lower=None, call_tag="deploy_E1_N0"
    )
    del x_val_e1

    oof_specs_e1 = {
        "B_ref": {"kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft"},
        "w/o Direct-D1": {"kind": "m1b", "n_flag": 1, "direct_d1": 0, "prop_mode": "soft"},
        "Singleton-only": {"kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "singleton"},
        "w/o M1b": {"kind": "wom1b", "n_flag": 1},
        "w/o Node Gamma": {"kind": "m1b", "n_flag": 0, "direct_d1": 1, "prop_mode": "soft"},
    }
    cal_e1 = _fit_2fold_regime(
        regime_tag="E1",
        bundle=bundle,
        folds2=folds2,
        g_f2=g_f2,
        va_scores=va_scores,
        un=un,
        cal_full=cal_full_e1,
        edge_gamma_use=gamma_real,
        gamma_real=gamma_real,
        gamma_ones=gamma_ones,
        oof_specs=oof_specs_e1,
        also_fit_no_floor_for="B_ref",
    )
    thrs_e1 = cal_e1["thresholds"]
    oof_e1 = cal_e1["oof_audit"]

    # Hard parity assertion on B_ref thresholds & tw vs frozen Round 2A B on EVERY cell!
    assert abs(thrs_e1["B_ref"][0] - float(orig_b_metrics["thr"])) < 1e-9, (
        f"B thr parity mismatch on {ds} S{seed}: {thrs_e1['B_ref'][0]} vs {orig_b_metrics['thr']}"
    )
    assert abs(thrs_e1["B_ref"][1] - float(orig_b_metrics["tau"])) < 1e-9, (
        f"B tau parity mismatch on {ds} S{seed}: {thrs_e1['B_ref'][1]} vs {orig_b_metrics['tau']}"
    )
    assert abs(float(m_full_e1_n1["weak"]) - float(orig_b_metrics["tw"])) < 1e-9, (
        f"B tw parity mismatch on {ds} S{seed}!"
    )

    # Single-pass TEST replay for ALL E=1 configs (7 new configs + B_ref on smoke cells!)
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_specs_e1: dict[str, dict[str, Any]] = {
        "w/o V1": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": False, "enable_t2": True,
            "thr": thrs_e1["B_ref"][0], "tau": thrs_e1["B_ref"][1],
        },
        "w/o Tier-2": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": False,
            "thr": thrs_e1["B_ref"][0], "tau": thrs_e1["B_ref"][1],
        },
        "w/o Direct-D1": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 0, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e1["w/o Direct-D1"][0], "tau": thrs_e1["w/o Direct-D1"][1],
        },
        "B/H-no-floor": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e1["B/H-no-floor"][0], "tau": thrs_e1["B/H-no-floor"][1],
        },
        "Singleton-only": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "singleton",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e1["Singleton-only"][0], "tau": thrs_e1["Singleton-only"][1],
        },
        "w/o M1b": {
            "kind": "wom1b", "n_flag": 1,
            "thr": thrs_e1["w/o M1b"][0], "tau": thrs_e1["w/o M1b"][1],
        },
        "w/o Node Gamma": {
            "kind": "m1b", "n_flag": 0, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e1["w/o Node Gamma"][0], "tau": thrs_e1["w/o Node Gamma"][1],
        },
    }
    if is_smoke:
        test_specs_e1["B_parity_check"] = {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e1["B_ref"][0], "tau": thrs_e1["B_ref"][1],
        }

    out_e1 = run_stream_r2b_group(
        ev_stream=test_ev,
        raw_edge_scores=te_scores,
        bundle=bundle,
        node_seen=node_seen_all,
        un=un,
        cal_pot=cal_full_e1,
        m_pot_by_nflag={1: m_full_e1_n1, 0: m_full_e1_n0},
        edge_gamma_use=gamma_real,
        gamma_real=gamma_real,
        gamma_ones=gamma_ones,
        config_specs=test_specs_e1,
        vb_s_attr_by_nid=vb_s_attr_all,
        vc_zstd=vc_zstd,
        vc_sknn=vc_sknn,
        vc_fus=vc_fus_sd,
        t_test_end_ns=t_test_end,
        collect_null_only=False,
    )
    e1_wall_s = round(perf_counter() - t_e1_0, 4)

    # =========================================================================
    # REGIME E=0 (Edge Gamma OFF): deploy POT + 2-fold H OOF + TEST
    # Covers: w/o Edge Gamma (E=0, N=1) AND w/o Both Gamma (E=0, N=0)
    # =========================================================================
    t_e0_0 = perf_counter()
    x_val_e0 = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_ones)
    cal_full_e0 = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val_e0)
    m_full_e0_n1 = _fit_pot_params_explicit_r2b(
        cal_full_e0, x_val_e0, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None, call_tag="deploy_E0_N1"
    )
    m_full_e0_n0 = _fit_pot_params_explicit_r2b(
        cal_full_e0, x_val_e0, g_val_full, val_hours, node_gamma_use=gamma_ones, lower=None, call_tag="deploy_E0_N0"
    )
    del x_val_e0, g_val_full

    oof_specs_e0 = {
        "w/o Edge Gamma": {"kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft"},
        "w/o Both Gamma": {"kind": "m1b", "n_flag": 0, "direct_d1": 1, "prop_mode": "soft"},
    }
    cal_e0 = _fit_2fold_regime(
        regime_tag="E0",
        bundle=bundle,
        folds2=folds2,
        g_f2=g_f2,
        va_scores=va_scores,
        un=un,
        cal_full=cal_full_e0,
        edge_gamma_use=gamma_ones,
        gamma_real=gamma_real,
        gamma_ones=gamma_ones,
        oof_specs=oof_specs_e0,
        also_fit_no_floor_for=None,
    )
    del g_f2, folds2
    thrs_e0 = cal_e0["thresholds"]
    oof_e0 = cal_e0["oof_audit"]

    test_specs_e0 = {
        "w/o Edge Gamma": {
            "kind": "m1b", "n_flag": 1, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e0["w/o Edge Gamma"][0], "tau": thrs_e0["w/o Edge Gamma"][1],
        },
        "w/o Both Gamma": {
            "kind": "m1b", "n_flag": 0, "direct_d1": 1, "prop_mode": "soft",
            "enable_v1": True, "enable_t2": True,
            "thr": thrs_e0["w/o Both Gamma"][0], "tau": thrs_e0["w/o Both Gamma"][1],
        },
    }
    out_e0 = run_stream_r2b_group(
        ev_stream=test_ev,
        raw_edge_scores=te_scores,
        bundle=bundle,
        node_seen=node_seen_all,
        un=un,
        cal_pot=cal_full_e0,
        m_pot_by_nflag={1: m_full_e0_n1, 0: m_full_e0_n0},
        edge_gamma_use=gamma_ones,
        gamma_real=gamma_real,
        gamma_ones=gamma_ones,
        config_specs=test_specs_e0,
        vb_s_attr_by_nid=vb_s_attr_all,
        vc_zstd=vc_zstd,
        vc_sknn=vc_sknn,
        vc_fus=vc_fus_sd,
        t_test_end_ns=t_test_end,
        collect_null_only=False,
    )
    e0_wall_s = round(perf_counter() - t_e0_0, 4)

    # Combine all newly run config outputs & metadata
    all_cfg_out = {**out_e1["configs"], **out_e0["configs"]}
    all_cfg_thr: dict[str, tuple[float, float]] = {
        "w/o V1": thrs_e1["B_ref"],
        "w/o Tier-2": thrs_e1["B_ref"],
        "w/o Direct-D1": thrs_e1["w/o Direct-D1"],
        "B/H-no-floor": thrs_e1["B/H-no-floor"],
        "Singleton-only": thrs_e1["Singleton-only"],
        "w/o M1b": thrs_e1["w/o M1b"],
        "w/o Node Gamma": thrs_e1["w/o Node Gamma"],
        "w/o Edge Gamma": thrs_e0["w/o Edge Gamma"],
        "w/o Both Gamma": thrs_e0["w/o Both Gamma"],
    }
    all_cfg_tw: dict[str, float] = {
        "w/o V1": float(m_full_e1_n1["weak"]),
        "w/o Tier-2": float(m_full_e1_n1["weak"]),
        "w/o Direct-D1": float(m_full_e1_n1["weak"]),
        "B/H-no-floor": float(m_full_e1_n1["weak"]),
        "Singleton-only": float(m_full_e1_n1["weak"]),
        "w/o M1b": float(m_full_e1_n1["weak"]),
        "w/o Node Gamma": float(m_full_e1_n0["weak"]),
        "w/o Edge Gamma": float(m_full_e0_n1["weak"]),
        "w/o Both Gamma": float(m_full_e0_n0["weak"]),
    }
    all_cfg_oof: dict[str, dict[str, int]] = {
        "w/o V1": oof_e1["B_ref"],
        "w/o Tier-2": oof_e1["B_ref"],
        "w/o Direct-D1": oof_e1["w/o Direct-D1"],
        "B/H-no-floor": oof_e1["B/H-no-floor"],
        "Singleton-only": oof_e1["Singleton-only"],
        "w/o M1b": oof_e1["w/o M1b"],
        "w/o Node Gamma": oof_e1["w/o Node Gamma"],
        "w/o Edge Gamma": oof_e0["w/o Edge Gamma"],
        "w/o Both Gamma": oof_e0["w/o Both Gamma"],
    }

    # 4. FREEZE ALL PREDICTIONS BEFORE TOUCHING ANY GT!
    frozen_alerts_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for cname in NEW_CONFIGS_9:
        em = all_cfg_out[cname]["emitted_alerts"]
        frozen_alerts_by_cfg[cname] = [
            {
                "nid": int(r["nid"]),
                "uuid": str(r["uuid"]),
                "node_type": NT_NAMES[int(node_types[int(r["nid"])])],
                "tier": int(r["tier"]),
                "emit_win": int(r["emit_win"]),
                "score": round(float(r["score"]), 6),
                "template": id_to_tpl[int(node_tpl_id[int(r["nid"])])],
            }
            for _nid, r in sorted(em.items())
        ]

    # 5. NOW (strictly post-freeze) load canonical TC6 truth and evaluate all 9 new configs (+ B parity on smoke)!
    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)
    eval_uuids: set[str] = truth["eval_uuids"]
    gt_uuids: set[str] = truth["gt_uuids"]

    b_parity_report = None
    if is_smoke:
        m_b_chk = esc._evaluate_one_config_on_tc6_truth(
            ds=ds, seed=seed, cfg_name="B_parity_check", cfg_out=all_cfg_out["B_parity_check"],
            thr=thrs_e1["B_ref"][0], tau=thrs_e1["B_ref"][1], tw=float(m_full_e1_n1["weak"]),
            test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
        )
        assert int(m_b_chk["TP"]) == int(orig_b_metrics["TP"]) and int(m_b_chk["FP"]) == int(orig_b_metrics["FP"]), (
            f"B smoke parity TP/FP FAILED on {ds} S{seed}: {m_b_chk['TP']}/{m_b_chk['FP']} vs {orig_b_metrics['TP']}/{orig_b_metrics['FP']}"
        )
        assert abs(float(m_b_chk["MCC"]) - float(orig_b_metrics["MCC"])) < 1e-6, (
            f"B smoke parity MCC FAILED on {ds} S{seed}: {m_b_chk['MCC']} vs {orig_b_metrics['MCC']}"
        )
        assert str(m_b_chk["alerts_sha256"]) == str(orig_b_metrics["alerts_sha256"]), (
            f"B smoke parity alerts_sha256 FAILED on {ds} S{seed}!"
        )
        b_parity_report = {
            "passed": True,
            "TP": int(m_b_chk["TP"]),
            "FP": int(m_b_chk["FP"]),
            "MCC": float(m_b_chk["MCC"]),
            "thr": float(m_b_chk["thr"]),
            "tau": float(m_b_chk["tau"]),
            "alerts_sha256": str(m_b_chk["alerts_sha256"]),
        }
        cp1.log(
            f"  [B PARITY PASS {ds} S{seed}] TP/FP={m_b_chk['TP']}/{m_b_chk['FP']} "
            f"MCC={m_b_chk['MCC']:.6f} thr={m_b_chk['thr']:.6f} sha256={m_b_chk['alerts_sha256'][:12]}"
        )

    metrics_by_config: dict[str, dict[str, Any]] = {}
    for cname in NEW_CONFIGS_9:
        m = esc._evaluate_one_config_on_tc6_truth(
            ds=ds, seed=seed, cfg_name=cname, cfg_out=all_cfg_out[cname],
            thr=all_cfg_thr[cname][0], tau=all_cfg_thr[cname][1], tw=all_cfg_tw[cname],
            test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
        )
        m["reused_from"] = (
            "thr_from_B/H" if cname in ("w/o V1", "w/o Tier-2")
            else "none"
        )
        m["oof_exceed_comb_pool"] = int(all_cfg_oof[cname]["oof_exceed_comb_pool"])
        m["oof_exceed_co_pool"] = int(all_cfg_oof[cname]["oof_exceed_co_pool"])
        m["oof_exceed_si_pool"] = int(all_cfg_oof[cname]["oof_exceed_si_pool"])
        if not m["scenarios_detected"]:
            m["scenarios_detected"] = "NONE"
        metrics_by_config[cname] = m

    # 6. Mechanism audits (strictly post-freeze)
    alerts_in_eval_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for cname in NEW_CONFIGS_9:
        alerts_in_eval_by_cfg[cname] = [
            {
                "uuid": r["uuid"],
                "is_gt": bool(r["uuid"] in gt_uuids),
                "node_type": r["node_type"],
                "tier": r["tier"],
                "template": r["template"],
                "emit_win": r["emit_win"],
                "score": r["score"],
            }
            for r in frozen_alerts_by_cfg[cname]
            if r["uuid"] in eval_uuids
        ]

    # 6A. w/o Tier-2 audit vs Full B/H original Tier-2 first emissions
    orig_b_t2 = [r for r in orig_b_alerts if int(r["tier"]) == 2]
    wo_t2_map = {r["uuid"]: r for r in alerts_in_eval_by_cfg["w/o Tier-2"]}
    t2_van_tp = t2_van_fp = t2_rec_tp = t2_rec_fp = 0
    for r in orig_b_t2:
        u = r["uuid"]
        is_g = bool(r["is_gt"])
        if u in wo_t2_map:
            if is_g: t2_rec_tp += 1
            else: t2_rec_fp += 1
        else:
            if is_g: t2_van_tp += 1
            else: t2_van_fp += 1
    wo_tier2_audit = {
        "orig_b_t2_total": len(orig_b_t2),
        "orig_b_t2_TP": sum(1 for r in orig_b_t2 if r["is_gt"]),
        "orig_b_t2_FP": sum(1 for r in orig_b_t2 if not r["is_gt"]),
        "vanished_TP": t2_van_tp,
        "vanished_FP": t2_van_fp,
        "recovered_as_t1_TP": t2_rec_tp,
        "recovered_as_t1_FP": t2_rec_fp,
    }

    # 6B. w/o M1b Tier-2 absorption audit (honest observed counts, never hardcoded to 0)
    abs_nids = all_cfg_out["w/o M1b"]["t2_absorbed_by_t1_nids"]
    abs_tp = abs_fp = 0
    for nid_a in abs_nids:
        u = un[int(nid_a)].decode("ascii")
        if u not in eval_uuids:
            continue
        if u in gt_uuids:
            abs_tp += 1
        else:
            abs_fp += 1
    m_wom1b = metrics_by_config["w/o M1b"]
    wo_m1b_audit = {
        "thr": float(m_wom1b["thr"]),
        "tau": float(m_wom1b["tau"]),
        "tw": float(m_wom1b["tw"]),
        "tau_ge_thr": bool(float(m_wom1b["tau"]) >= float(m_wom1b["thr"]) - 1e-12),
        "actual_t2_TP": int(m_wom1b["t2_TP"]),
        "actual_t2_FP": int(m_wom1b["t2_FP"]),
        "t2_absorbed_by_t1_TP": abs_tp,
        "t2_absorbed_by_t1_FP": abs_fp,
    }

    # 6C. Singleton-only vs Full B/H audit
    b_map = {r["uuid"]: r for r in orig_b_alerts}
    s_map = {r["uuid"]: r for r in alerts_in_eval_by_cfg["Singleton-only"]}
    u_b, u_s = set(b_map.keys()), set(s_map.keys())
    sing_vs_b_audit = {
        "thr_B": float(orig_b_metrics["thr"]),
        "thr_singleton": float(metrics_by_config["Singleton-only"]["thr"]),
        "thr_diff": round(float(metrics_by_config["Singleton-only"]["thr"]) - float(orig_b_metrics["thr"]), 8),
        "thr_changed": bool(abs(float(metrics_by_config["Singleton-only"]["thr"]) - float(orig_b_metrics["thr"])) > 1e-9),
        "added_TP": sum(1 for u in (u_s - u_b) if s_map[u]["is_gt"]),
        "dropped_TP": sum(1 for u in (u_b - u_s) if b_map[u]["is_gt"]),
        "added_FP": sum(1 for u in (u_s - u_b) if not s_map[u]["is_gt"]),
        "dropped_FP": sum(1 for u in (u_b - u_s) if not b_map[u]["is_gt"]),
        "dropped_FP_by_type": dict(Counter(b_map[u]["node_type"] for u in (u_b - u_s) if not b_map[u]["is_gt"])),
        "added_FP_by_type": dict(Counter(s_map[u]["node_type"] for u in (u_s - u_b) if not s_map[u]["is_gt"])),
        "dropped_TP_uuids": sorted(u for u in (u_b - u_s) if b_map[u]["is_gt"]),
        "added_TP_uuids": sorted(u for u in (u_s - u_b) if s_map[u]["is_gt"]),
    }

    # 6D. B/H-no-floor audit
    bh_nf_audit = {
        "n_folds_floor_hit": int(oof_e1["B/H-no-floor"]["n_folds_floor_hit"]),
        "thr_B_H": float(orig_b_metrics["thr"]),
        "thr_B_H_no_floor": float(metrics_by_config["B/H-no-floor"]["thr"]),
        "thr_diff": round(float(metrics_by_config["B/H-no-floor"]["thr"]) - float(orig_b_metrics["thr"]), 8),
        "tau_B_H": float(orig_b_metrics["tau"]),
        "tau_B_H_no_floor": float(metrics_by_config["B/H-no-floor"]["tau"]),
        "tau_diff": round(float(metrics_by_config["B/H-no-floor"]["tau"]) - float(orig_b_metrics["tau"]), 8),
    }

    cell_wall_s = round(perf_counter() - t_cell0, 4)
    rss_mib = cp1.peak_rss_mib()
    for cname in NEW_CONFIGS_9:
        metrics_by_config[cname]["cell_wall_s"] = cell_wall_s
        metrics_by_config[cname]["peak_rss_mib"] = rss_mib

    ckpt = {
        "dataset": ds,
        "seed": int(seed),
        "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cell_wall_s": cell_wall_s,
        "vc_fus_wall_s": vc_fus_wall_s,
        "e1_wall_s": e1_wall_s,
        "e0_wall_s": e0_wall_s,
        "peak_rss_mib": rss_mib,
        "b_parity_report": b_parity_report,
        "wo_tier2_audit": wo_tier2_audit,
        "wo_m1b_audit": wo_m1b_audit,
        "sing_vs_b_audit": sing_vs_b_audit,
        "bh_nf_audit": bh_nf_audit,
        "metrics_by_config": metrics_by_config,
        "alerts_in_eval_by_cfg": alerts_in_eval_by_cfg,
    }
    cp1.write_json(ck_p, ckpt)

    cp1.log(
        f"[CELL {ds} S{seed}] DONE in {cell_wall_s:.1f}s (E1={e1_wall_s:.1f}s E0={e0_wall_s:.1f}s rss={rss_mib:.0f}MiB) | "
        f"B={orig_b_metrics['TP']}/{orig_b_metrics['FP']}({orig_b_metrics['MCC']:.4f}) | "
        f"noEG={metrics_by_config['w/o Edge Gamma']['TP']}/{metrics_by_config['w/o Edge Gamma']['FP']}({metrics_by_config['w/o Edge Gamma']['MCC']:.4f}) | "
        f"noNG={metrics_by_config['w/o Node Gamma']['TP']}/{metrics_by_config['w/o Node Gamma']['FP']}({metrics_by_config['w/o Node Gamma']['MCC']:.4f}) | "
        f"noBG={metrics_by_config['w/o Both Gamma']['TP']}/{metrics_by_config['w/o Both Gamma']['FP']}({metrics_by_config['w/o Both Gamma']['MCC']:.4f}) | "
        f"noM1b={metrics_by_config['w/o M1b']['TP']}/{metrics_by_config['w/o M1b']['FP']}({metrics_by_config['w/o M1b']['MCC']:.4f}) | "
        f"Sing={metrics_by_config['Singleton-only']['TP']}/{metrics_by_config['Singleton-only']['FP']}({metrics_by_config['Singleton-only']['MCC']:.4f})"
    )

    # Release large arrays immediately
    del val_full, test_ev, va_scores, te_scores, bundle, un, vb_s_attr_all
    del out_e1, out_e0, all_cfg_out, vc_models, vc_fus_sd, cal_full_e1, cal_full_e0
    gc.collect()
    return ckpt


# =============================================================================
# 5. State Management, Smoke Summary & Main Loop
# =============================================================================

def _update_state(
    *,
    status: str,
    completed: list[str],
    current: str | None,
    t_run0: float,
    cell_walls: dict[str, float],
    smoke_done: bool,
    extra: dict[str, Any] | None = None,
) -> None:
    _, disk_info = check_disk_redline("state_update")
    elapsed = round(perf_counter() - t_run0, 2)
    n_done = len(completed)
    est_rem = round((sum(cell_walls.values()) / float(len(cell_walls))) * (30 - n_done), 1) if (cell_walls and n_done < 30) else 0.0
    st = {
        "status": status,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "completed_count": n_done,
        "total_cells": 30,
        "smoke_done": smoke_done,
        "current_cell": current,
        "elapsed_s": elapsed,
        "est_remaining_s_naive": est_rem,
        "disk": disk_info,
        "completed_cells": completed,
        "cell_walls_s": cell_walls,
    }
    if extra:
        st.update(extra)
    cp1.write_json(R2B_ROOT / "state.json", st)


def _write_smoke_summary(smoke_ckpts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for ds, seed in SMOKE_CELLS:
        key = f"{ds}_s{seed}"
        ck = smoke_ckpts[key]
        r2a_b = cp1.read_json(R2A_CKPTS / f"{ds}_s{seed}.json")["metrics_by_config"]["B"]
        rows.append({
            "cell": key,
            "wall_s": ck["cell_wall_s"],
            "b_parity": ck["b_parity_report"],
            "Full B/H": {k: r2a_b[k] for k in ("TP", "FP", "MCC", "adp_online_queue_q0", "thr", "tau")},
            "new_9": {
                c: {k: ck["metrics_by_config"][c][k] for k in ("TP", "FP", "MCC", "adp_online_queue_q0", "thr", "tau", "file_TP", "file_FP", "net_TP", "net_FP")}
                for c in NEW_CONFIGS_9
            },
            "wo_m1b_audit": ck["wo_m1b_audit"],
            "wo_tier2_audit": ck["wo_tier2_audit"],
            "sing_vs_b_audit": ck["sing_vs_b_audit"],
            "bh_nf_audit": ck["bh_nf_audit"],
        })

    # Empirical ETA using measured 4 smoke cells + Round 2A actual per-dataset wall-time ratios!
    r2a_st = cp1.read_json(R2A_ROOT / "state.json")["cell_walls_s"]
    ratios = [
        smoke_ckpts[f"{ds}_s{seed}"]["cell_wall_s"] / max(float(r2a_st[f"{ds}_s{seed}"]), 1.0)
        for ds, seed in SMOKE_CELLS
    ]
    scale_factor = float(np.mean(ratios))
    rem_r2a_s = sum(float(r2a_st[f"{ds}_s{seed}"]) for ds, seed in REMAINING_CELLS)
    est_rem_s = round(rem_r2a_s * scale_factor, 1)

    summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke_cells": rows,
        "smoke_wall_total_s": round(sum(smoke_ckpts[f"{d}_s{s}"]["cell_wall_s"] for d, s in SMOKE_CELLS), 1),
        "r2b_over_r2a_speed_ratio": round(scale_factor, 3),
        "est_remaining_26_cells_s": est_rem_s,
        "est_remaining_26_cells_min": round(est_rem_s / 60.0, 1),
    }
    cp1.write_json(R2B_ROOT / "smoke_summary.json", summary)
    cp1.log(
        f"[SMOKE 4/4 COMPLETE] Wrote smoke_summary.json | ratio_vs_R2A={scale_factor:.2f}x -> "
        f"est remaining 26 cells ~{est_rem_s/60.0:.1f} min"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-run cells even if checkpoint exists")
    ap.add_argument("--smoke-only", action="store_true", help="Stop after 4 smoke cells")
    args = ap.parse_args()

    t_run0 = perf_counter()
    completed: list[str] = []
    cell_walls: dict[str, float] = {}
    smoke_ckpts: dict[str, dict[str, Any]] = {}
    smoke_set = {f"{d}_s{s}" for d, s in SMOKE_CELLS}

    for ds, seed in ALL_30_CELLS:
        ck_p = _ckpt_path(ds, seed)
        key = f"{ds}_s{seed}"
        if (not args.force) and ck_p.exists():
            ck = cp1.read_json(ck_p)
            completed.append(key)
            cell_walls[key] = float(ck.get("cell_wall_s", 0.0))
            if key in smoke_set:
                smoke_ckpts[key] = ck

    smoke_done = all(f"{d}_s{s}" in smoke_ckpts for d, s in SMOKE_CELLS)
    _update_state(
        status="RUNNING", completed=completed, current=None,
        t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
    )

    target_cells = SMOKE_CELLS if args.smoke_only else ALL_30_CELLS
    try:
        for ds, seed in target_cells:
            key = f"{ds}_s{seed}"
            if (not args.force) and key in completed:
                continue
            _update_state(
                status="RUNNING", completed=completed, current=key,
                t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
            )
            ck = _run_one_cell(ds, seed, force=args.force)
            if key not in completed:
                completed.append(key)
            cell_walls[key] = float(ck["cell_wall_s"])
            if key in smoke_set:
                smoke_ckpts[key] = ck
                if (not smoke_done) and all(f"{d}_s{s}" in smoke_ckpts for d, s in SMOKE_CELLS):
                    smoke_done = True
                    _write_smoke_summary(smoke_ckpts)
            _update_state(
                status="RUNNING", completed=completed, current=None,
                t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
            )

        if len(completed) == 30 and not args.smoke_only:
            cp1.log("[ALL 30/30 CELLS COMPLETE] Compiling r2b_cells.csv, r2b_summary.csv, R2B_REPORT_ZH.md...")
            sys.path.insert(0, str(R2B_SCRIPTS))
            import compile_r2b_reports as comp  # noqa: E402
            comp.compile_all()
            _update_state(
                status="DONE", completed=completed, current=None,
                t_run0=t_run0, cell_walls=cell_walls, smoke_done=True,
                extra={"reports_compiled": True},
            )
            cp1.log("[ROUND 2B COMPLETE] All 3 deliverables generated and validated!")
        else:
            _update_state(
                status="SMOKE_DONE" if args.smoke_only else "PARTIAL",
                completed=completed, current=None,
                t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
            )
    except cp1.DiskRedlineError as e:
        cp1.log(f"[PAUSED_DISK] {e}")
        _update_state(
            status="PAUSED_DISK", completed=completed, current=None,
            t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
            extra={"error": str(e)},
        )
        sys.exit(2)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        cp1.log(f"[ERROR] {e}\n{tb}")
        _update_state(
            status="ERROR", completed=completed, current=None,
            t_run0=t_run0, cell_walls=cell_walls, smoke_done=smoke_done,
            extra={"error": str(e)},
        )
        raise


if __name__ == "__main__":
    main()
