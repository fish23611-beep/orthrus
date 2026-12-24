#!/usr/bin/env python3
"""Isolated Pure-CPU Streaming Calibration, Replay & Canonical TC6 Evaluator for F2/P1.

Runs in a dedicated CPU subprocess (CUDA_VISIBLE_DEVICES="") per (dataset, seed).
Evaluates ALL 6 required shared-score configurations on the SAME frozen F2 S2_mean scores:
  1. P1/H-no-floor                 (primary comparison system; 2-fold POT explicit lower=None)
  2. P0/H-no-floor                 (D0 control; 2-fold POT explicit lower=None)
  3. P1/H                          (D1; 2-fold POT explicit lower=cal_full_std.sigma_tail_)
  4. P0/H                          (D0; 2-fold POT explicit lower=cal_full_std.sigma_tail_)
  5. P1/S4_robust                  (D1; 4-block chronological OOF RobustQuantilePOTCalibrator, lower=None)
  6. P1/H-no-floor(frozen-P0-thr)  (D1 replayed end-to-end under same-cell P0/H-no-floor VAL threshold)

STRICT DISCIPLINE:
  - Explicit non-monkey-patched lower=... parameter passing with full per-fold diagnostic logging.
  - Freezes predictions to disk BEFORE reading canonical TC6 GT.
  - Evaluates via stage9b_eval_and_adp.py canonical TC6 eval_universe & GT (474/seed).
  - Supports --verify-prefix future-truncation causal consistency audit (run on THEIA_E3 S0).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import copy
import datetime
import gc
import json
import math
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_p1_tc6 import (
    CACHE_ROOT,
    CONFIGS_6,
    EVAL_ROOT,
    MODELS_ROOT,
    NUM_RELS_R10M,
    STAGE7_MANIFEST,
    VIEWC_DIM_R10M,
    WINDOW_NS_15M,
    CausalViewCStreamerR10M,
    add_readonly_paper2_paths,
    check_disk_or_pause,
    compute_node_first_peak_eval_windows,
    configure_isolated_s7b5,
    extract_causal_prefix_viewc_r10m,
    log,
    peak_rss_mib,
    read_json,
    set_isolated_tmp_env,
    sha256_bytes,
    write_json,
)

set_isolated_tmp_env()
add_readonly_paper2_paths()

import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
from paper2.schema import INFLOW_TO_SUBJECT_RELS as INF_RELS  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

s7b5 = configure_isolated_s7b5()


# =============================================================================
# 1. Self-Contained Copies of Backend Primitives (Zero Legacy Cache/Path Leakage)
# =============================================================================

class RobustQuantilePOTCalibrator:
    """Exact mirror of backend11b.RobustQuantilePOTCalibrator (Winsorized robust tail scale)."""

    def __init__(self, p0: float = 0.999, min_tail: int = 50, winsor_q: float = 0.95) -> None:
        self.p0 = float(p0)
        self.min_tail = int(min_tail)
        self.winsor_q = float(winsor_q)
        self.sorted_dev_: np.ndarray | None = None
        self.u_anchor_: float = 0.0
        self.sigma_tail_: float = 1.0
        self.n_tail_: int = 0
        self.q_max_dev_: float = 0.0
        self.used_fallback_: bool = False
        self.raw_sigma_: float = 1.0

    def fit(self, scores: np.ndarray) -> "RobustQuantilePOTCalibrator":
        a = np.sort(np.asarray(scores, dtype=np.float64))
        n = int(a.size)
        self.sorted_dev_ = a
        if n == 0:
            self.u_anchor_ = 0.0
            self.sigma_tail_ = 1.0
            self.raw_sigma_ = 1.0
            self.n_tail_ = 0
            self.q_max_dev_ = 0.0
            self.used_fallback_ = True
            return self
        u = float(np.quantile(a, self.p0))
        tail = a[a > u] - u
        if tail.size < self.min_tail and n > self.min_tail:
            u = float(a[n - self.min_tail - 1])
            tail = a[a > u] - u
        self.u_anchor_ = u
        self.n_tail_ = int(tail.size)
        if tail.size >= 5:
            raw_m = float(tail.mean())
            cap = float(np.quantile(tail, self.winsor_q))
            w_tail = np.minimum(tail, cap)
            med_scale = float(np.median(tail)) / math.log(2.0)
            rob_scale = max(float(w_tail.mean()), 0.5 * (float(w_tail.mean()) + med_scale))
            iqr_floor = max(1e-3, 0.05 * float(np.std(a)))
            self.raw_sigma_ = max(raw_m, 1e-3)
            self.sigma_tail_ = max(rob_scale, iqr_floor)
            self.used_fallback_ = bool(rob_scale < iqr_floor)
        else:
            s_std = max(float(np.std(a)), 1e-3)
            self.raw_sigma_ = s_std
            self.sigma_tail_ = s_std
            self.used_fallback_ = True
        self.q_max_dev_ = float(self.transform(a[-1:])[0])
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        assert self.sorted_dev_ is not None
        s = np.asarray(scores, dtype=np.float64)
        a = self.sorted_dev_
        n = max(int(a.size), 1)
        pos = np.searchsorted(a, s, side="right")
        p_emp = np.clip((pos + 0.5) / (n + 1.0), 1e-12, 1.0 - 1e-12)
        q_emp = -np.log(1.0 - p_emp)
        q_anchor = -math.log(
            max(
                1.0 - float(np.clip((np.searchsorted(a, self.u_anchor_, side="right") + 0.5) / (n + 1.0), 1e-12, 1.0 - 1e-12)),
                1e-12,
            )
        )
        exc = np.maximum(0.0, s - self.u_anchor_) / max(self.sigma_tail_, 1e-6)
        return np.where(s <= self.u_anchor_, q_emp, q_anchor + exc)

    def hourly_threshold_on_q(self, q_scores: np.ndarray, hours: float, rate_per_hour: float) -> tuple[float, int]:
        k = max(1, int(round(float(rate_per_hour) * float(hours))))
        n = int(q_scores.size)
        if n == 0:
            return 0.0, 0
        if k >= n:
            return float(np.min(q_scores)), n
        thr = float(np.partition(q_scores, n - k)[n - k])
        return thr, k


def compute_m1b_corroboration_decomp(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    *,
    window_ns: int = WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
    """Exact mirror of phase0_forensics.compute_m1b_corroboration_decomp."""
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
            w_fam = math.sqrt(float(graph.node_gamma[u]) * float(graph.node_gamma[v]))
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

        gamma_x = float(graph.node_gamma[x])
        self_q = float(q_scores[nom_eid]) if (is_terminal and nom_eid >= 0) else 0.0

        coarse_gmax: dict[tuple[int, int, int], tuple[float, int]] = {}
        for eid, dh in supp_edge_min_hop.items():
            bw = edge_base_supp.get(eid, 0.0)
            if bw <= 0.0:
                continue
            if nom_eid >= 0 and (eid == nom_eid or edge_pair[eid] == nom_pair or edge_coarse[eid] == nom_coarse):
                continue
            wd = bw * (hop_decay ** dh)
            cg = edge_coarse[eid]
            prev_c = coarse_gmax.get(cg)
            if prev_c is None or wd > prev_c[0]:
                coarse_gmax[cg] = (wd, edge_st[eid])

        if not coarse_gmax:
            continue
        min_req = 1 if is_terminal else 2
        if len(coarse_gmax) < min_req:
            continue
        sts_present = {z[1] for z in coarse_gmax.values()}
        ok_st = any(st != nom_st for st in sts_present) if is_terminal else (len(sts_present) >= 2)
        if not ok_st:
            continue

        c_vals = [z[0] for z in sorted(coarse_gmax.values(), key=lambda z: -z[0])[:top_m_groups]]
        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            sc = gamma_x * (self_q + ext)
            out[x] = {"corrob": sc, "is_terminal": True, "gamma_ext": gamma_x * ext}
        else:
            k_rest = len(c_vals) - 1
            rest = (
                0.25 * (sum(c_vals[1:]) / float(k_rest)) * (1.0 + 0.5 * math.log(float(k_rest)))
                if k_rest > 0
                else 0.0
            )
            sc = gamma_x * 0.85 * (c_vals[0] + rest)
            out[x] = {"corrob": sc, "is_terminal": False, "gamma_ext": 0.0}
    return out


def _tie_edge(g: Any, e: int, un: np.ndarray) -> tuple[int, bytes, bytes, int, int]:
    return (int(g.t_first[e]), un[int(g.src[e])], un[int(g.dst[e])], int(g.rel[e]), int(e))


def _coorigin_key(g: Any, n: int, e: int) -> tuple[Any, ...]:
    if e < 0 or int(g.node_types[n]) == 0 or int(g.edge_peer[e]) != n or int(g.node_types[int(g.edge_actor[e])]) != 0:
        return ("node", int(n))
    return (
        int(g.edge_actor[e]),
        int(g.t_first[e]) // WINDOW_NS_15M,
        int(g.rel[e]),
        bool(INF_RELS[int(g.rel[e])]),
        int(g.node_cat_id[n]),
    )


def _attribution(
    g: Any, ev: dict[str, Any], q: np.ndarray, tw: float, un: np.ndarray
) -> tuple[dict[int, dict[str, Any]], dict[int, int], dict[int, tuple[Any, ...]], dict[int, int]]:
    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}
    for region in ev["regions"]:
        nom = be._extract_region_terminals(g, region, q, tw)
        cm = compute_m1b_corroboration_decomp(g, region, nom, q, tw)
        for n, r in cm.items():
            if n not in best or r["corrob"] > best[n]["corrob"]:
                best[n] = r
        for e in region:
            if float(q[e]) < tw:
                continue
            for n in (int(g.src[e]), int(g.dst[e])):
                if n not in nom or float(q[e]) != float(q[nom[n]]):
                    continue
                r = cm.get(n)
                strength = r["corrob"] if r else 0.0
                k = (-strength, -float(q[e]) if not strength else 0.0, *_tie_edge(g, e, un))
                if n not in ranks or k < ranks[n]:
                    ranks[n] = k
                    pool[n] = int(e)
    assert best.keys() == ev["node_corrob"].keys() and all(
        abs(v["corrob"] - float(ev["node_corrob"][k])) < 1e-10 for k, v in best.items()
    )
    edges = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys = {n: _coorigin_key(g, n, e) for n, e in edges.items()}
    cnt = Counter(keys.values())
    ms = {n: cnt[k] for n, k in keys.items() if cnt[k] > 1}
    return best, edges, keys, ms


def _incident_best_edge(g: Any, n: int, q: np.ndarray, un: np.ndarray) -> int:
    es = np.r_[g.out_eid[g.out_ptr[n] : g.out_ptr[n + 1]], g.in_eid[g.in_ptr[n] : g.in_ptr[n + 1]]]
    if es.size == 0:
        return -1
    qes = q[es]
    mx = qes.max()
    cands = es[qes == mx]
    return int(min(cands.tolist(), key=lambda e: _tie_edge(g, e, un)))


def _cycle_q1(prefix: np.ndarray, poskeys: dict[int, tuple[Any, ...]]) -> np.ndarray:
    cnt: Counter[tuple[Any, ...]] = Counter()
    ordinals = []
    for i in prefix.tolist():
        k = poskeys[int(i)]
        ordinals.append(cnt[k])
        cnt[k] += 1
    return prefix[np.argsort(ordinals, kind="stable")]


def _apply_damping(co: np.ndarray, ix: np.ndarray, damp_mode: str, ms: dict[int, int]) -> np.ndarray:
    out = co.copy()
    if damp_mode == "D0":
        return out
    if damp_mode == "D1":
        if ms:
            p = np.searchsorted(ix, list(ms))
            out[p] /= np.sqrt(np.asarray(list(ms.values()), dtype=np.float64))
        return out
    raise ValueError(f"Unsupported damp_mode={damp_mode!r}")


def _slice_events(ev: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    n_tot = int(ev["src"].size)
    return {k: v[idx] for k, v in ev.items() if isinstance(v, np.ndarray) and v.shape[0] == n_tot}


def _make_itg(
    bundle: dict[str, Any],
    split: dict[str, np.ndarray],
    deg_dense: np.ndarray | None = None,
) -> Any:
    num_nodes = int(bundle["num_nodes"])
    if deg_dense is None:
        _, _, deg_dense = be.compute_unique_neighbor_degrees(split["src"], split["dst"], num_nodes)
    return be.IntervalTemporalGraph(
        split,
        num_nodes,
        bundle["node_types"],
        bundle["node_tpl_id"],
        bundle["node_role_id"],
        bundle["node_cat_id"],
        bundle["node_gamma"],
        bundle["node_train_tpl_count"],
        deg_dense,
        use_interval=True,
        hub_mode="adaptive_passive",
        hub_deg_passive=bundle["hub_deg_passive_val"],
        hub_deg_subject=bundle["hub_deg_subject_val"],
        top_k_subject_fanout=16,
    )


def _split_val_k_time_blocks(
    bundle: dict[str, Any],
    k_blocks: int = 4,
    buffer_ns: int = WINDOW_NS_15M,
) -> list[dict[str, Any]]:
    val_full = bundle["val_full"]
    num_nodes = int(bundle["num_nodes"])
    tf_a = val_full["t_first"]
    tl_a = val_full["t_last"]
    if tf_a.size == 0:
        return []
    t_min = int(tf_a.min())
    t_max = int(tl_a.max())
    span = max(1, t_max - t_min)
    edges = [t_min + (span * i) // k_blocks for i in range(k_blocks + 1)]
    edges[-1] = t_max + 1

    blocks = []
    for blk_i in range(k_blocks):
        t0, t1 = edges[blk_i], edges[blk_i + 1]
        idx_eval = np.flatnonzero((tf_a >= t0) & (tf_a < t1))
        idx_fit = np.flatnonzero((tl_a < t0 - buffer_ns) | (tf_a >= t1 + buffer_ns))
        if idx_eval.size == 0 or idx_fit.size < 100:
            continue
        ev_sub = _slice_events(val_full, idx_eval)
        fit_sub = _slice_events(val_full, idx_fit)
        eval_uniq, _, eval_deg = be.compute_unique_neighbor_degrees(ev_sub["src"], ev_sub["dst"], num_nodes)
        _, _, fit_deg = be.compute_unique_neighbor_degrees(fit_sub["src"], fit_sub["dst"], num_nodes)
        h_eval = max(0.25, float(int(ev_sub["t_last"].max()) - int(ev_sub["t_first"].min())) / 3.6e12)
        h_fit = max(0.25, float(span - (t1 - t0)) / 3.6e12)
        blocks.append({
            "block_id": blk_i,
            "idx_eval": idx_eval,
            "idx_fit": idx_fit,
            "ev_eval": ev_sub,
            "ev_fit": fit_sub,
            "eval_uniq": eval_uniq.astype(np.int32),
            "hours_eval": h_eval,
            "hours_fit": h_fit,
            "g_eval": _make_itg(bundle, ev_sub, eval_deg),
            "g_fit": _make_itg(bundle, fit_sub, fit_deg),
        })
    return blocks


def _fit_pot_params_explicit(
    cal: Any,
    x: np.ndarray,
    g: Any,
    hours: float,
    *,
    lower: float | None,
    call_tag: str,
) -> dict[str, Any]:
    """EXPLICIT non-monkey-patched POT parameterization with mandatory audit logging."""
    raw_sigma = float(cal.sigma_tail_)
    if lower is not None:
        cal.sigma_tail_ = max(raw_sigma, float(lower))
        floor_hit = int(float(lower) > raw_sigma)
    else:
        floor_hit = 0
    eff_sigma = float(cal.sigma_tail_)
    q = cal.transform(x)
    tw, k_weak = cal.hourly_threshold_on_q(q, hours, tf.R_WEAK_PRIMARY)
    w = np.flatnonzero((q >= tw) & (np.maximum(g.node_gamma[g.src], g.node_gamma[g.dst]) * q >= tw))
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
    log(
        f"  [POT {call_tag}] lower={rec['lower_arg']} n={rec['n_edges_fit']:,} tail={rec['n_tail_exceed']:,} "
        f"raw_sig={raw_sigma:.6f} eff_sig={eff_sigma:.6f} floor_hit={floor_hit} fb={used_fb} "
        f"tw={tw:.4f} strong={rec['strong']:.4f} pair={tp:.4f}"
    )
    if lower is None:
        assert floor_hit == 0 and abs(eff_sigma - raw_sigma) < 1e-12, (
            f"POT lower=None invariant violated on {call_tag}: raw={raw_sigma} eff={eff_sigma}"
        )
    return rec


# =============================================================================
# 2. Strictly Causal Streaming Engine (R10-M, num_rels=10)
# =============================================================================

def run_strict_causal_stream_configs(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    bundle: dict[str, Any],
    node_seen: np.ndarray,
    un: np.ndarray,
    cal_pot: Any,
    m_pot: dict[str, Any],
    config_specs: dict[str, dict[str, Any]],
    vb_s_attr_by_nid: np.ndarray | None = None,
    vc_zstd: Any | None = None,
    vc_sknn: Any | None = None,
    vc_fus: Any | None = None,
    cutoff_ns: int | None = None,
    t_test_end_ns: int | None = None,
    collect_null_only: bool = False,
    tick_ns: int = WINDOW_NS_15M,
) -> dict[str, Any]:
    """Execute strictly causal 15-min closed-window streaming for 1+ configs sharing IDENTICAL (cal_pot, m_pot, tau)."""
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

    def _empty() -> dict[str, Any]:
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
            "n_windows_closed": 0,
            "n_windows_unclosed_buffered": 0,
            "n_edges_processed": 0,
            "wall_s": round(perf_counter() - t0, 4),
        }

    if n_e == 0:
        return _empty()

    if n_e > 1 and np.any(tf_all[1:] < tf_all[:-1]):
        ord_e = np.argsort(tf_all, kind="mergesort")
        ev_s = _slice_events(ev_stream, ord_e)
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

    if cutoff_ns is not None:
        closed_mask_w = ((uniq_wins + 1) * tick_ns) <= int(cutoff_ns)
        n_closed_w = int(np.sum(closed_mask_w))
        n_unclosed_w = int(len(uniq_wins) - n_closed_w)
        if n_closed_w == 0:
            res_e = _empty()
            res_e["n_windows_unclosed_buffered"] = n_unclosed_w
            return res_e
        e_limit = int(w_ends[n_closed_w - 1])
    else:
        n_closed_w = int(len(uniq_wins))
        n_unclosed_w = 0
        e_limit = n_e

    x_all = tf.familiarity_edge_score(sc_s[:e_limit], src_s[:e_limit], dst_s[:e_limit], node_gamma)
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
    vc_streamer = CausalViewCStreamerR10M(num_nodes, node_types, num_rels=NUM_RELS_R10M, zstd=vc_zstd)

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
        assert len(taus_set) == 1, f"Shared-horizon batch must share identical tau for exact parity, got {taus_set}"
        min_tau = float(next(iter(config_specs.values()))["tau"])
    else:
        min_tau = 0.0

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

            w_si_s = node_gamma[w_src].astype(np.float64) * qp_w
            w_si_d = node_gamma[w_dst].astype(np.float64) * qp_w
            for cname in config_specs:
                st_d = cfg_state[cname]
                np.maximum.at(st_d["max_si_by_nid"], w_src, w_si_s)
                np.maximum.at(st_d["max_si_by_nid"], w_dst, w_si_d)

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
            ev_hz = _slice_events(ev_s, hz_idx)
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
            best_p, edges_p, _keys_p, ms_p = _attribution(g_hz, evp, qp_hz, tw_p, un)

            term_hz = np.zeros(hz_uniq.size, dtype=np.bool_)
            ext_hz = np.zeros(hz_uniq.size, dtype=np.float64)
            if best_p:
                pb = np.searchsorted(hz_uniq, list(best_p))
                term_hz[pb] = [v["is_terminal"] for v in best_p.values()]
                ext_hz[pb] = [v["gamma_ext"] for v in best_p.values()]

            co_raw = evp["corrob_arr"]
            si_raw = evp["single_attr"]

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
                if dm not in co_cache_dm:
                    co_cache_dm[dm] = _apply_damping(co_raw, hz_uniq, dm, ms_p)
                co_hz = co_cache_dm[dm]

                np.maximum.at(st_d["max_co_by_nid"], hz_uniq, co_hz)
                np.maximum.at(st_d["max_si_by_nid"], hz_uniq, si_raw)
                np.maximum.at(st_d["max_ext_by_nid"], hz_uniq, ext_hz)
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
                t2_hz = (~t1_pre) & hz_sub_m & (~node_seen[hz_uniq]) & (si_raw > tau_v) & (si_raw > 0.0)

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
                            e_attr = _incident_best_edge(g_hz, nid, qp_hz, un)
                        q1_key = _coorigin_key(g_hz, nid, e_attr)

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
                            aq_score = 500.0 + float(si_raw[pos]) / max(tau_v, 1e-6)

                        emitted[nid] = {
                            "nid": nid,
                            "uuid": un[nid].decode("ascii"),
                            "emit_win": w_cur,
                            "tier": tier_v,
                            "score": float(co_hz[pos] if tier_v == 1 else si_raw[pos]),
                            "aq_score": float(aq_score),
                            "co": float(co_hz[pos]),
                            "si": float(si_raw[pos]),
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

    return {
        "configs": cfg_state,
        "n_windows_closed": n_closed_w,
        "n_windows_unclosed_buffered": n_unclosed_w,
        "n_edges_processed": e_limit,
        "wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 3. VAL Calibration (H-no-floor, H, S4_robust) with Explicit POT Logging
# =============================================================================

def fit_val_calibrations_all3(
    bundle: dict[str, Any],
    va_scores: np.ndarray,
    un: np.ndarray,
) -> dict[str, Any]:
    t0 = perf_counter()
    num_nodes = int(bundle["num_nodes"])
    val_full = bundle["val_full"]
    v_uniq = bundle["val_uniq"]
    gamma = bundle["node_gamma"]
    dummy_seen = np.zeros(num_nodes, dtype=np.bool_)

    def fam(z: np.ndarray, e: dict[str, np.ndarray]) -> np.ndarray:
        return tf.familiarity_edge_score(z, e["src"], e["dst"], gamma)

    g_val_full = _make_itg(bundle, val_full, bundle["val_deg_dense"])
    x_val_full = fam(va_scores, val_full)
    if not np.all(np.isfinite(x_val_full)):
        raise RuntimeError("NaN/Inf in x_val_full!")

    # Full-VAL deploy calibrators
    cal_full_std = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val_full)
    m_full_std = _fit_pot_params_explicit(
        cal_full_std, x_val_full, g_val_full, bundle["val_hours"], lower=None, call_tag="deploy_std_fullVAL"
    )

    cal_full_rob = RobustQuantilePOTCalibrator(p0=0.999, min_tail=50, winsor_q=0.95).fit(x_val_full)
    m_full_rob = _fit_pot_params_explicit(
        cal_full_rob, x_val_full, g_val_full, bundle["val_hours"], lower=None, call_tag="deploy_rob_fullVAL"
    )

    # 2-fold balanced diurnal VAL partition
    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [_make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]

    # 2-fold OOF for H-no-floor (EXPLICIT lower=None) and H (EXPLICIT lower=cal_full_std.sigma_tail_)
    oof_diag: dict[str, Any] = {
        "val_total_edges": int(x_val_full.size),
        "val_unique_nodes": int(v_uniq.size),
        "val_hours": float(bundle["val_hours"]),
        "deploy_std": m_full_std,
        "deploy_rob": m_full_rob,
        "folds2_meta": {
            "n_blocks": int(folds2_pack["n_blocks"]),
            "dropped_buffer_events": int(folds2_pack["dropped_buffer_events"]),
            "dropped_buffer_pct": float(folds2_pack["dropped_buffer_pct"]),
        },
        "H-no-floor": {"strict_oof": True, "lower_policy": "explicit_None", "folds": []},
        "H": {"strict_oof": False, "lower_policy": "cal_full_std.sigma_tail_", "shared_lower": float(cal_full_std.sigma_tail_), "folds": []},
        "S4_robust": {"strict_oof": True, "lower_policy": "explicit_None", "blocks": []},
    }

    thresholds: dict[str, dict[str, tuple[float, float]]] = {}

    for cal_key, lower_val in (("H-no-floor", None), ("H", float(cal_full_std.sigma_tail_))):
        pools = {"P0": np.zeros(len(v_uniq), dtype=np.float64), "P1": np.zeros(len(v_uniq), dtype=np.float64)}
        tau_max = 0.0
        for i in range(2):
            f_fit = folds2[i]
            f_ev = folds2[1 - i]
            x_fit = fam(va_scores[f_fit["lt"]], f_fit["split"])
            c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
            mf = _fit_pot_params_explicit(
                c_f, x_fit, g_f2[i], f_fit["hours"], lower=lower_val, call_tag=f"{cal_key}_f{i}->f{1-i}"
            )
            oof_diag[cal_key]["folds"].append({"fold": f"f{i}->f{1-i}", **mf})
            res_null = run_strict_causal_stream_configs(
                ev_stream=f_ev["split"],
                raw_edge_scores=va_scores[f_ev["lt"]],
                bundle=bundle,
                node_seen=dummy_seen,
                un=un,
                cal_pot=c_f,
                m_pot=mf,
                config_specs={"P0": {"damp_mode": "D0"}, "P1": {"damp_mode": "D1"}},
                collect_null_only=True,
            )
            u_ev = f_ev["uniq_nodes"]
            pos_ev = np.searchsorted(v_uniq, u_ev)
            for s in ("P0", "P1"):
                co_ev = res_null["configs"][s]["max_co_by_nid"][u_ev]
                si_ev = res_null["configs"][s]["max_si_by_nid"][u_ev]
                if si_ev.size:
                    tau_max = max(tau_max, float(si_ev.max()))
                np.maximum.at(pools[s], pos_ev, np.maximum(co_ev, si_ev))
        thresholds[cal_key] = {}
        for s in ("P0", "P1"):
            pl = pools[s]
            thr = float(np.partition(pl, -6)[-6]) if len(pl) >= 6 else (float(pl.max()) if len(pl) else 0.0)
            thresholds[cal_key][s] = (thr, float(tau_max))
            oof_diag[cal_key][f"thr_{s}"] = thr
        oof_diag[cal_key]["tau"] = float(tau_max)

    # 4-block chronological OOF for P1/S4_robust (EXPLICIT lower=None)
    blocks4 = _split_val_k_time_blocks(bundle, k_blocks=4, buffer_ns=WINDOW_NS_15M)
    pool_s4 = np.zeros(len(v_uniq), dtype=np.float64)
    tau_s4 = 0.0
    for blk in blocks4:
        x_fit = fam(va_scores[blk["idx_fit"]], blk["ev_fit"])
        c_b = RobustQuantilePOTCalibrator(p0=0.999, min_tail=50, winsor_q=0.95).fit(x_fit)
        mf = _fit_pot_params_explicit(
            c_b, x_fit, blk["g_fit"], blk["hours_fit"], lower=None, call_tag=f"S4_robust_b{blk['block_id']}"
        )
        oof_diag["S4_robust"]["blocks"].append({"block": int(blk["block_id"]), **mf})
        res_null = run_strict_causal_stream_configs(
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
        if si_ev.size:
            tau_s4 = max(tau_s4, float(si_ev.max()))
        np.maximum.at(pool_s4, pos_ev, np.maximum(co_ev, si_ev))
    thr_s4 = float(np.partition(pool_s4, -6)[-6]) if len(pool_s4) >= 6 else (float(pool_s4.max()) if len(pool_s4) else 0.0)
    thresholds["S4_robust"] = {"P1": (thr_s4, float(tau_s4))}
    oof_diag["S4_robust"]["thr_P1"] = thr_s4
    oof_diag["S4_robust"]["tau"] = float(tau_s4)
    oof_diag["S4_robust"]["n_blocks_used"] = len(blocks4)

    return {
        "deploy_std": {"cal": cal_full_std, "m": m_full_std},
        "deploy_rob": {"cal": cal_full_rob, "m": m_full_rob},
        "thresholds": thresholds,
        "cal_diag": oof_diag,
        "val_cal_wall_s": round(perf_counter() - t0, 4),
    }


# =============================================================================
# 4. Future-Truncation Prefix Consistency Check (THEIA_E3 S0)
# =============================================================================

def _compare_emitted_prefix(
    full_emitted: dict[int, dict[str, Any]],
    cand_emitted: dict[int, dict[str, Any]],
    cutoff_ns: int,
    tol: float = 1e-9,
) -> dict[str, Any]:
    f_sub = {int(n): r for n, r in full_emitted.items() if int(r["emit_time_ns"]) <= int(cutoff_ns)}
    c_sub = {int(n): r for n, r in cand_emitted.items()}
    n_unclosed = sum(1 for r in c_sub.values() if int(r["emit_time_ns"]) > int(cutoff_ns))
    f_keys = set(f_sub.keys())
    c_keys = set(c_sub.keys())
    missing = sorted(f_keys - c_keys)
    extra = sorted(c_keys - f_keys)
    ts_diffs = 0
    tier_diffs = 0
    max_sc_err = 0.0
    for nid in sorted(f_keys & c_keys):
        rf, rc = f_sub[nid], c_sub[nid]
        if int(rf["emit_time_ns"]) != int(rc["emit_time_ns"]) or int(rf["event_time_ns"]) != int(rc["event_time_ns"]):
            ts_diffs += 1
        if int(rf["tier"]) != int(rc["tier"]):
            tier_diffs += 1
        for sk in ("score", "co", "si", "aq_score"):
            err = abs(float(rf[sk]) - float(rc[sk]))
            if err > max_sc_err:
                max_sc_err = err
    passed = (
        len(missing) == 0
        and len(extra) == 0
        and n_unclosed == 0
        and ts_diffs == 0
        and tier_diffs == 0
        and max_sc_err <= tol
    )
    return {
        "cutoff_ns": int(cutoff_ns),
        "n_full_le_cutoff": len(f_keys),
        "n_prefix": len(c_keys),
        "missing": len(missing),
        "extra": len(extra),
        "unclosed_force_flush": n_unclosed,
        "ts_diffs": ts_diffs,
        "tier_diffs": tier_diffs,
        "max_score_err": max_sc_err,
        "passed": passed,
    }


def verify_prefix_causality(
    *,
    ev_test: dict[str, np.ndarray],
    te_scores: np.ndarray,
    bundle: dict[str, Any],
    node_seen: np.ndarray,
    un: np.ndarray,
    cal_pot: Any,
    m_pot: dict[str, Any],
    cfg_specs: dict[str, dict[str, Any]],
    full_outputs: dict[str, dict[str, Any]],
    vb_s_attr_by_nid: np.ndarray,
    vc_zstd: Any,
    vc_sknn: Any,
    vc_fus: Any,
) -> dict[str, Any]:
    """Run future-truncation prefix consistency checks + solo vs shared-horizon parity check."""
    tf_a = ev_test["t_first"]
    ticks = (tf_a // WINDOW_NS_15M).astype(np.int64)
    uniq_ticks = np.unique(ticks)
    emit_ws = sorted({
        int(r["emit_win"])
        for c in ("P1/H-no-floor", "P0/H-no-floor")
        for r in full_outputs[c]["emitted_alerts"].values()
    })
    w_mid = emit_ws[len(emit_ws) // 2] if emit_ws else int(uniq_ticks[len(uniq_ticks) // 2])
    w_late = emit_ws[-1] if emit_ws else int(uniq_ticks[max(0, len(uniq_ticks) - 2)])

    cutoffs = [
        ("C1_exact_win_end", int((w_mid + 1) * WINDOW_NS_15M)),
        ("C2_mid_window_unclosed", int(w_mid * WINDOW_NS_15M + WINDOW_NS_15M // 2)),
        ("C3_late_win_end", int((w_late + 1) * WINDOW_NS_15M)),
    ]

    checks: list[dict[str, Any]] = []
    target_cfgs = {k: cfg_specs[k] for k in ("P1/H-no-floor", "P0/H-no-floor")}

    for label, cut_ns in cutoffs:
        keep_idx = np.flatnonzero(tf_a <= cut_ns)
        ev_pref = _slice_events(ev_test, keep_idx)
        sc_pref = te_scores[keep_idx]
        pref_out = run_strict_causal_stream_configs(
            ev_stream=ev_pref,
            raw_edge_scores=sc_pref,
            bundle=bundle,
            node_seen=node_seen,
            un=un,
            cal_pot=cal_pot,
            m_pot=m_pot,
            config_specs=target_cfgs,
            vb_s_attr_by_nid=vb_s_attr_by_nid,
            vc_zstd=vc_zstd,
            vc_sknn=vc_sknn,
            vc_fus=vc_fus,
            cutoff_ns=cut_ns,
            t_test_end_ns=cut_ns,
        )
        for cname in target_cfgs:
            cmp_r = _compare_emitted_prefix(
                full_outputs[cname]["emitted_alerts"],
                pref_out["configs"][cname]["emitted_alerts"],
                cut_ns,
            )
            cmp_r["cutoff_label"] = label
            cmp_r["config"] = cname
            checks.append(cmp_r)
            if not cmp_r["passed"]:
                raise RuntimeError(f"CAUSALITY PREFIX CHECK FAILED ({label}, {cname}): {cmp_r}")

    # Also verify standalone solo run == shared-horizon run for P1/H-no-floor!
    solo_out = run_strict_causal_stream_configs(
        ev_stream=ev_test,
        raw_edge_scores=te_scores,
        bundle=bundle,
        node_seen=node_seen,
        un=un,
        cal_pot=cal_pot,
        m_pot=m_pot,
        config_specs={"P1/H-no-floor": cfg_specs["P1/H-no-floor"]},
        vb_s_attr_by_nid=vb_s_attr_by_nid,
        vc_zstd=vc_zstd,
        vc_sknn=vc_sknn,
        vc_fus=vc_fus,
        cutoff_ns=None,
        t_test_end_ns=int(ev_test["t_last"].max()),
    )
    solo_cmp = _compare_emitted_prefix(
        full_outputs["P1/H-no-floor"]["emitted_alerts"],
        solo_out["configs"]["P1/H-no-floor"]["emitted_alerts"],
        cutoff_ns=(1 << 62),
        tol=1e-12,
    )
    solo_cmp["cutoff_label"] = "SOLO_VS_SHARED_PARITY"
    solo_cmp["config"] = "P1/H-no-floor"
    checks.append(solo_cmp)
    if not solo_cmp["passed"]:
        raise RuntimeError(f"SOLO VS SHARED PARITY FAILED: {solo_cmp}")

    log(f"  [CAUSALITY] ALL {len(checks)}/{len(checks)} prefix & parity checks PASSED!")
    return {"all_passed": True, "n_checks": len(checks), "checks": checks}


# =============================================================================
# 5. Canonical TC6 Evaluation (Called Strictly AFTER Freezing Predictions!)
# =============================================================================

def _compute_online_queue_adp(
    emitted_in_eval: list[dict[str, Any]],
    truth: dict[str, Any],
    *,
    q_mode: str = "Q0",
) -> float:
    """Exact PIDSMaker-style trapezoid ADP strictly over the deliverable online emitted alert queue."""
    n = len(emitted_in_eval)
    n_scen = int(truth["n_scenarios"])
    if n == 0 or n_scen == 0:
        return 0.0
    u2p = truth["uuid_to_pos"]
    gt_mask = truth["gt_mask"]
    pos_to_attacks = truth["pos_to_attacks"]

    # Deterministic Q0 ordering: descending aq_score, ascending canonical uuid
    uuids = [r["uuid"] for r in emitted_in_eval]
    aqs = np.array([float(r["aq_score"]) for r in emitted_in_eval], dtype=np.float64)
    q0_ord = np.lexsort((np.array(uuids, dtype=str), -aqs))
    if q_mode == "Q1":
        poskeys = {int(i): tuple(emitted_in_eval[int(i)]["q1_group_tuple"]) for i in q0_ord.tolist()}
        ord_use = _cycle_q1(q0_ord, poskeys)
    else:
        ord_use = q0_ord

    ordered_pos = [u2p[uuids[int(i)]] for i in ord_use.tolist()]
    y_ord = np.array([bool(gt_mask[p]) for p in ordered_pos], dtype=bool)
    tp = np.cumsum(y_ord, dtype=np.float64)
    fp = np.cumsum(~y_ord, dtype=np.float64)
    precisions = tp / (tp + fp)

    first_rank: dict[int, int] = {}
    for rk, p in enumerate(ordered_pos):
        if gt_mask[p]:
            for a in pos_to_attacks.get(p, ()):
                if a not in first_rank or rk < first_rank[a]:
                    first_rank[a] = rk
    if first_rank:
        fr_sorted = np.sort(np.fromiter(first_rank.values(), dtype=np.int64))
        detected = np.searchsorted(fr_sorted, np.arange(n, dtype=np.int64), side="right")
    else:
        detected = np.zeros(n, dtype=np.int64)
    pct = (detected.astype(np.float64) / float(n_scen)) * 100.0
    x = np.concatenate(([0.0], precisions))
    y_p = np.concatenate(([0.0], pct))
    by_x = np.argsort(x, kind="stable")
    xs, ys = x[by_x], y_p[by_x]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ux = xs[starts]
    uy = np.maximum.reduceat(ys, starts)
    val = float(np.trapezoid(uy, ux) / 100.0) if hasattr(np, "trapezoid") else float(np.trapz(uy, ux) / 100.0)
    return round(val, 6)


def _evaluate_one_config_on_tc6_truth(
    *,
    ds: str,
    seed: int,
    cfg_name: str,
    cfg_out: dict[str, Any],
    thr: float,
    tau: float,
    tw: float,
    test_uniq: np.ndarray,
    un: np.ndarray,
    node_types: np.ndarray,
    truth: dict[str, Any],
) -> dict[str, Any]:
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    emitted_all = cfg_out["emitted_alerts"]
    emitted_in_eval_list = [r for r in emitted_all.values() if r["uuid"] in eval_uuids]
    emitted_outside = [r for r in emitted_all.values() if r["uuid"] not in eval_uuids]

    pred_in = {r["uuid"] for r in emitted_in_eval_list}
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p_gt - tp
    tn = n_univ - p_gt - fp
    assert tp + fp + fn + tn == n_univ

    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p_gt)) if p_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mcc = ev9.scalar_mcc(tp, fp, n_univ, p_gt)
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if bool(tp_set & ss))

    # Entity-type breakdown (Subject=0, File=1, Netflow=2) using canonical node_types via nid
    nid_to_nt = node_types
    subj_tp = subj_fp = file_tp = file_fp = net_tp = net_fp = 0
    t1_tp = t1_fp = t2_tp = t2_fp = 0
    for r in emitted_in_eval_list:
        nt = int(nid_to_nt[int(r["nid"])])
        is_gt = r["uuid"] in gt_uuids
        if nt == 0:
            if is_gt: subj_tp += 1
            else: subj_fp += 1
        elif nt == 1:
            if is_gt: file_tp += 1
            else: file_fp += 1
        elif nt == 2:
            if is_gt: net_tp += 1
            else: net_fp += 1
        if int(r["tier"]) == 1:
            if is_gt: t1_tp += 1
            else: t1_fp += 1
        else:
            if is_gt: t2_tp += 1
            else: t2_fp += 1

    # Full-period continuous ranking aligned to canonical TC6 eval_universe
    max_co_ix = cfg_out["max_co_by_nid"][test_uniq]
    max_si_ix = cfg_out["max_si_by_nid"][test_uniq]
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

    # Place emitted alerts strictly above all non-emitted nodes, ordered by aq_score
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
    adp_oq_q0 = _compute_online_queue_adp(emitted_in_eval_list, truth, q_mode="Q0")
    adp_oq_q1 = _compute_online_queue_adp(emitted_in_eval_list, truth, q_mode="Q1")

    al_uuids_sorted = sorted(pred_in)
    return {
        "dataset": ds,
        "seed": int(seed),
        "config": cfg_name,
        "eval_universe": n_univ,
        "n_gt_active": p_gt,
        "covered_eval_nodes": int(cov_nodes),
        "uuid_coverage_rate": round(cov_nodes / float(n_univ), 6),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "alerts_in_eval": tp + fp,
        "alerts_outside_eval": len(emitted_outside),
        "all_zero_pred": int((tp + fp) == 0),
        "zero_tp_run": int(tp == 0),
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "adp_pidsmaker": rank_m["adp_pidsmaker"],
        "adp_tie_safe": rank_m["adp_tie_safe"],
        "ap_full": rank_m["ap_full"],
        "oracle_mcc": rank_m["oracle_mcc"],
        "adp_online_queue_q0": adp_oq_q0,
        "adp_online_queue_q1": adp_oq_q1,
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det),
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
        "thr": float(thr),
        "tau": float(tau),
        "tw": float(tw),
        "max_co_test": float(max_co_ix.max()) if max_co_ix.size else 0.0,
        "max_si_test": float(max_si_ix.max()) if max_si_ix.size else 0.0,
        "n_candidates_corrob": int(cfg_out["n_candidates_corrob"]),
        "alerts_sha256": sha256_bytes("\n".join(al_uuids_sorted).encode("utf-8")),
    }


# =============================================================================
# 6. Main Cell Evaluation Driver
# =============================================================================

def eval_one_cell(
    ds: str,
    seed: int,
    *,
    verify_prefix: bool = False,
    force: bool = False,
    model_dir_override: Path | None = None,
    eval_dir_override: Path | None = None,
) -> dict[str, Any]:
    edir = eval_dir_override if eval_dir_override is not None else (EVAL_ROOT / ds / f"s{seed}")
    res_path = edir / "eval_result.json"
    if not force and res_path.exists() and (edir / "predictions.json").exists():
        log(f"[EVAL {ds} S{seed}] Already evaluated at {edir}, skipping.")
        return read_json(res_path)

    check_disk_or_pause(f"pre_eval_{ds}_S{seed}")
    t_all0 = perf_counter()
    edir.mkdir(parents=True, exist_ok=True)
    log(f"[EVAL {ds} S{seed}] START (pure CPU, verify_prefix={verify_prefix})")

    cdir = CACHE_ROOT / ds
    mdir = model_dir_override if model_dir_override is not None else (MODELS_ROOT / ds / f"s{seed}")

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

    # Build fast in-RAM UUID lookup array for active VAL U TEST nodes
    un = np.empty(num_nodes, dtype="S36")
    un.fill(b"")
    with np.load(cdir / "active_vt_uuids.npz") as au:
        un[au["nids"]] = au["uuids"]
        test_sl_only_nids = au["test_self_loop_only_nids"].astype(np.int32)

    tv_cat_seen = np.load(cdir / "tv_cat_seen.npy")
    node_seen_all = tv_cat_seen[node_cat_id]

    with np.load(cdir / "vb_scores.npz") as vbz:
        vb_s_attr_all = np.zeros(num_nodes, dtype=np.float64)
        vb_s_attr_all[vbz["val_uniq"]] = vbz["vb_s_attr_val"]
        vb_s_attr_all[vbz["test_uniq"]] = vbz["vb_s_attr_test"]

    with (cdir / "viewc_models.pkl").open("rb") as fh:
        vc_models = pickle.load(fh)
    assert int(vc_models["num_rels"]) == NUM_RELS_R10M
    assert int(vc_models["viewc_dim"]) == VIEWC_DIM_R10M
    vc_zstd = vc_models["zstd"]
    vc_sknn = vc_models["sknn"]

    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
    assert va_scores.size == val_full["src"].size, f"val_scores len mismatch: {va_scores.size} vs {val_full['src'].size}"
    assert te_scores.size == test_ev["src"].size, f"test_scores len mismatch: {te_scores.size} vs {test_ev['src'].size}"
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores)), f"NaN/Inf in frozen S2 scores on {ds} S{seed}!"

    # 1. Fit causal View C fusion strictly on benign VAL (zero TEST!)
    t_vcf0 = perf_counter()
    va_ew = compute_node_first_peak_eval_windows(val_full, val_uniq, node_types, edge_score=va_scores)
    Z_va_cau = extract_causal_prefix_viewc_r10m(
        val_full["src"], val_full["dst"], val_full["t_first"], val_full["rel"], val_full["count"],
        node_types, val_uniq, va_ew, num_rels=NUM_RELS_R10M, zstd=vc_zstd,
    )
    vc_fus_sd = s7b5.FastStratifiedLeftCDFFusion().fit(
        vb_s_attr_all[val_uniq], vc_sknn.score(Z_va_cau, node_types[val_uniq]), node_types[val_uniq]
    )
    del Z_va_cau
    vc_fus_wall_s = round(perf_counter() - t_vcf0, 4)
    gc.collect()

    # 2. Fit VAL OOF calibrations (H-no-floor, H, S4_robust) with explicit POT logging
    val_fit = fit_val_calibrations_all3(bundle, va_scores, un)
    thrs = val_fit["thresholds"]
    dep_std = val_fit["deploy_std"]
    dep_rob = val_fit["deploy_rob"]

    # 3. Run strictly causal streaming replay on TEST across ALL 6 configurations!
    t_str0 = perf_counter()
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0

    # Group A: H-no-floor (P1, P0, and P1 frozen-P0-thr — ALL share identical deploy_std and tau_H_no_floor!)
    tau_hnf = thrs["H-no-floor"]["P1"][1]
    assert abs(tau_hnf - thrs["H-no-floor"]["P0"][1]) < 1e-12
    specs_hnf = {
        "P1/H-no-floor": {"damp_mode": "D1", "thr": thrs["H-no-floor"]["P1"][0], "tau": tau_hnf, "tw": dep_std["m"]["weak"]},
        "P0/H-no-floor": {"damp_mode": "D0", "thr": thrs["H-no-floor"]["P0"][0], "tau": tau_hnf, "tw": dep_std["m"]["weak"]},
        "P1/H-no-floor(frozen-P0-thr)": {
            "damp_mode": "D1",
            "thr": thrs["H-no-floor"]["P0"][0],
            "tau": tau_hnf,
            "tw": dep_std["m"]["weak"],
        },
    }
    out_hnf = run_strict_causal_stream_configs(
        ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
        cal_pot=dep_std["cal"], m_pot=dep_std["m"], config_specs=specs_hnf,
        vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
        cutoff_ns=None, t_test_end_ns=t_test_end,
    )

    # Group B: H (P1, P0 — share identical deploy_std and tau_H)
    tau_h = thrs["H"]["P1"][1]
    assert abs(tau_h - thrs["H"]["P0"][1]) < 1e-12
    specs_h = {
        "P1/H": {"damp_mode": "D1", "thr": thrs["H"]["P1"][0], "tau": tau_h, "tw": dep_std["m"]["weak"]},
        "P0/H": {"damp_mode": "D0", "thr": thrs["H"]["P0"][0], "tau": tau_h, "tw": dep_std["m"]["weak"]},
    }
    out_h = run_strict_causal_stream_configs(
        ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
        cal_pot=dep_std["cal"], m_pot=dep_std["m"], config_specs=specs_h,
        vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
        cutoff_ns=None, t_test_end_ns=t_test_end,
    )

    # Group C: S4_robust (P1)
    tau_s4 = thrs["S4_robust"]["P1"][1]
    specs_s4 = {
        "P1/S4_robust": {"damp_mode": "D1", "thr": thrs["S4_robust"]["P1"][0], "tau": tau_s4, "tw": dep_rob["m"]["weak"]},
    }
    out_s4 = run_strict_causal_stream_configs(
        ev_stream=test_ev, raw_edge_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
        cal_pot=dep_rob["cal"], m_pot=dep_rob["m"], config_specs=specs_s4,
        vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
        cutoff_ns=None, t_test_end_ns=t_test_end,
    )
    stream_eval_wall_s = round(perf_counter() - t_str0, 4)

    all_cfg_outs = {**out_hnf["configs"], **out_h["configs"], **out_s4["configs"]}
    all_specs = {**specs_hnf, **specs_h, **specs_s4}
    assert tuple(all_cfg_outs.keys()) == (
        "P1/H-no-floor", "P0/H-no-floor", "P1/H-no-floor(frozen-P0-thr)", "P1/H", "P0/H", "P1/S4_robust"
    )

    # 4. FREEZE PREDICTIONS TO DISK BEFORE TOUCHING ANY GT!
    frozen_preds = {
        "dataset": ds,
        "seed": int(seed),
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cal_diag": val_fit["cal_diag"],
        "predictions": {
            cname: [
                {k: v for k, v in rec.items() if k != "q1_group_tuple"}
                for _nid, rec in sorted(all_cfg_outs[cname]["emitted_alerts"].items())
            ]
            for cname in CONFIGS_6
        },
    }
    write_json(edir / "predictions.json", frozen_preds)

    # Optional future-truncation prefix causality audit (BEFORE reading GT!)
    prefix_audit = None
    if verify_prefix:
        prefix_audit = verify_prefix_causality(
            ev_test=test_ev, te_scores=te_scores, bundle=bundle, node_seen=node_seen_all, un=un,
            cal_pot=dep_std["cal"], m_pot=dep_std["m"], cfg_specs=specs_hnf,
            full_outputs=out_hnf["configs"],
            vb_s_attr_by_nid=vb_s_attr_all, vc_zstd=vc_zstd, vc_sknn=vc_sknn, vc_fus=vc_fus_sd,
        )

    # 5. NOW (strictly post-freeze) load canonical TC6 truth and evaluate all 6 configs!
    manifest = read_json(STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)

    # Post-freeze audit of self-loop-only GT nodes on TEST
    gt_nids_set = {int(n) for n in truth["nids"][truth["gt_mask"]].tolist()}
    sl_only_gt_nids = sorted(set(test_sl_only_nids.tolist()) & gt_nids_set)

    config_metrics: dict[str, dict[str, Any]] = {}
    for cname in CONFIGS_6:
        sp = all_specs[cname]
        m = _evaluate_one_config_on_tc6_truth(
            ds=ds, seed=seed, cfg_name=cname, cfg_out=all_cfg_outs[cname],
            thr=sp["thr"], tau=sp["tau"], tw=sp["tw"],
            test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
        )
        m["vc_fus_val_wall_s"] = vc_fus_wall_s
        m["val_cal_wall_s"] = val_fit["val_cal_wall_s"]
        m["stream_eval_wall_s"] = stream_eval_wall_s
        m["eval_peak_rss_mib"] = peak_rss_mib()
        m["eval_measurement_scope"] = "single_process_isolated_cpu_subproc"
        config_metrics[cname] = m

    out_payload = {
        "dataset": ds,
        "seed": int(seed),
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "total_eval_wall_s": round(perf_counter() - t_all0, 4),
        "vc_fus_val_wall_s": vc_fus_wall_s,
        "val_cal_wall_s": val_fit["val_cal_wall_s"],
        "stream_eval_wall_s": stream_eval_wall_s,
        "stream_pass_walls_s": {
            "H-no-floor_3cfg": out_hnf["wall_s"],
            "H_2cfg": out_h["wall_s"],
            "S4_robust_1cfg": out_s4["wall_s"],
        },
        "eval_peak_rss_mib": peak_rss_mib(),
        "eval_measurement_scope": "single_process_isolated_cpu_subproc",
        "self_loop_only_test_audit": {
            "n_self_loop_only_test": int(test_sl_only_nids.size),
            "n_self_loop_only_gt": len(sl_only_gt_nids),
            "self_loop_only_gt_nids": sl_only_gt_nids,
        },
        "cal_diag": val_fit["cal_diag"],
        "prefix_causality_audit": prefix_audit,
        "metrics_by_config": config_metrics,
    }
    write_json(res_path, out_payload)

    m_main = config_metrics["P1/H-no-floor"]
    m_p0 = config_metrics["P0/H-no-floor"]
    m_frz = config_metrics["P1/H-no-floor(frozen-P0-thr)"]
    log(
        f"[EVAL {ds} S{seed}] DONE in {out_payload['total_eval_wall_s']:.2f}s (RSS={out_payload['eval_peak_rss_mib']}MiB) | "
        f"P1/H-nf={m_main['TP']}/{m_main['FP']} MCC={m_main['MCC']:.4f} Sc={m_main['n_scenarios_detected']}/{m_main['n_scenarios_total']} | "
        f"P0/H-nf={m_p0['TP']}/{m_p0['FP']} MCC={m_p0['MCC']:.4f} | "
        f"P1(frz-P0)={m_frz['TP']}/{m_frz['FP']} MCC={m_frz['MCC']:.4f}"
    )
    return out_payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU streaming evaluation of 6 shared-score F2/P1 configs.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--verify-prefix", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=None)
    args = ap.parse_args()
    eval_one_cell(
        args.dataset,
        args.seed,
        verify_prefix=args.verify_prefix,
        force=args.force,
        model_dir_override=args.model_dir,
        eval_dir_override=args.eval_dir,
    )


if __name__ == "__main__":
    main()
