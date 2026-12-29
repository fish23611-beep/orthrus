#!/usr/bin/env python3
"""Section 4 Chapter 3 Backend (`C_trans`): Exact Mirror of Frozen CausaLite `C` Backend.

Strictly zero modification to any historical directory or original `C`.
Reads frozen P1 dataset cache (`/mnt/datadisk/yby/mstc/phase2b_tc6_p1/20261222_p1_vs_9g/cache/<DS>/`)
and read-only `degree.so` (`/mnt/datadisk/yby/mstc/phase2b_tc6_p1/20261223_p1_round3_C/kernels/degree.so`),
and evaluates `val_S_trans_agg.npy` + `test_S_trans_agg.npy` (or original `val_S2_mean.npy` + `test_S2_mean.npy`
in `--verify-c-parity` mode) to emit strictly causal closed-window `C_trans` alerts, `alert_conf`,
and canonical TC6 detection metrics (`TP / FP / Precision / Recall / F1 / MCC / ADP / scenarios`).

Writes ONLY to `$D = /mnt/datadisk/yby/mstc/thesis_clear_trans_run/cells/`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from typing import Any

DATA_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
TMP_DIR = DATA_ROOT / "tmp"
CELLS_DIR = DATA_ROOT / "cells"
MODELS_ROOT = DATA_ROOT / "models"
for _d in (TMP_DIR, CELLS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

REPO = (Path(__file__).resolve().parents[3])
P1_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
P1_CACHE_ROOT = P1_ROOT / "cache"
P1_MODELS_ROOT = P1_ROOT / "models"
R3_C_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261223_p1_round3_C")
DEGREE_SO_PATH = R3_C_ROOT / "kernels/degree.so"
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")
STAGE7_MANIFEST = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")

for _p in (str(REPO), str(REPO / "src"), str(STAGE9_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paper2.backend as be  # noqa: E402
import paper2.backend_v2 as tf  # noqa: E402
from paper2.schema import INFLOW_TO_SUBJECT_RELS as INF_RELS  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

WINDOW_NS_15M = 900 * 1_000_000_000
CH3_TRANS_VERSION = "ch3_c_trans_v1"

_DEG_LIB: ctypes.CDLL | None = None


def _get_deg_lib() -> ctypes.CDLL:
    global _DEG_LIB
    if _DEG_LIB is None:
        lib = ctypes.CDLL(str(DEGREE_SO_PATH))
        lib.create.restype = ctypes.c_void_p
        _DEG_LIB = lib
    return _DEG_LIB


class _DegreeStreamer:
    def __init__(self) -> None:
        self._lib = _get_deg_lib()
        self.ptr = ctypes.c_void_p(self._lib.create())

    def ingest_window(self, s: np.ndarray, d: np.ndarray, deg_causal_out: np.ndarray) -> None:
        s_c = np.ascontiguousarray(s, dtype=np.int32)
        d_c = np.ascontiguousarray(d, dtype=np.int32)
        self._lib.step(
            self.ptr, int(s_c.size),
            ctypes.c_void_p(s_c.ctypes.data),
            ctypes.c_void_p(d_c.ctypes.data),
            ctypes.c_void_p(deg_causal_out.ctypes.data),
        )

    def close(self) -> None:
        if self.ptr:
            self._lib.dispose(self.ptr)
            self.ptr = None


class _OOFTracker:
    """Exact mirror of round2c_v2.OOF for base C."""

    def __init__(self, n: int) -> None:
        self.c = np.zeros(n, dtype=np.float64)
        self.tau = 0.0

    def add(self, pos: np.ndarray, co: np.ndarray, si: np.ndarray) -> None:
        np.maximum.at(self.c, pos, np.maximum(co, si))
        if si.size:
            mx = float(np.max(si))
            if mx > self.tau:
                self.tau = mx

    def finish(self) -> tuple[float, float]:
        thr_c = float(np.partition(self.c, -6)[-6]) if self.c.size >= 6 else float(np.max(self.c) if self.c.size else 0.0)
        return thr_c, self.tau


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _slice_events(ev: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    n_tot = int(ev["src"].size)
    return {k: v[idx] for k, v in ev.items() if isinstance(v, np.ndarray) and v.shape[0] == n_tot}


def _make_itg(bundle: dict[str, Any], split: dict[str, np.ndarray], deg_dense: np.ndarray | None = None) -> Any:
    num_nodes = int(bundle["num_nodes"])
    if deg_dense is None:
        _, _, deg_dense = be.compute_unique_neighbor_degrees(split["src"], split["dst"], num_nodes)
    return be.IntervalTemporalGraph(
        split, num_nodes,
        bundle["node_types"], bundle["node_tpl_id"], bundle["node_role_id"],
        bundle["node_cat_id"], bundle["node_gamma"], bundle["node_train_tpl_count"],
        deg_dense, use_interval=True, hub_mode="adaptive_passive",
        hub_deg_passive=bundle["hub_deg_passive_val"],
        hub_deg_subject=bundle["hub_deg_subject_val"],
        top_k_subject_fanout=16,
    )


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


def _incident_best_edge(g: Any, n: int, q: np.ndarray, un: np.ndarray) -> int:
    es = np.r_[g.out_eid[g.out_ptr[n] : g.out_ptr[n + 1]], g.in_eid[g.in_ptr[n] : g.in_ptr[n + 1]]]
    if es.size == 0:
        return -1
    qes = q[es]
    mx = qes.max()
    cands = es[qes == mx]
    return int(min(cands.tolist(), key=lambda e: _tie_edge(g, e, un)))


def _fit_pot_params(
    cal: Any, x: np.ndarray, g: Any, hours: float, *, node_gamma_use: np.ndarray, lower: float | None
) -> dict[str, Any]:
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


def _merge_traces_into_regions(
    graph: Any,
    traces: list[dict[str, Any]],
    q_scores: np.ndarray,
    tau_weak: float,
    node_gamma_use: np.ndarray,
    *,
    window_ns: int = WINDOW_NS_15M,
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


def _extract_region_terminals(
    graph: Any, region_eids: list[int], q_scores: np.ndarray, tau_weak: float, node_gamma_use: np.ndarray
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


def _compute_m1b_corroboration(
    graph: Any,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    un: np.ndarray,
    *,
    gamma_real: np.ndarray,
    window_ns: int = WINDOW_NS_15M,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, dict[str, Any]]:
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
                wd == prev_c[0] and _tie_edge(graph, eid, un) < _tie_edge(graph, prev_c[2], un)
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

        ranked = sorted(coarse_gmax.values(), key=lambda z: (-z[0], _tie_edge(graph, z[2], un)))[:top_m_groups]
        c_vals = [z[0] for z in ranked]
        top_eids = [int(z[2]) for z in ranked]
        top_eid = top_eids[0]

        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            sc = gamma_x * (self_q + ext)
            out[x] = {
                "corrob": sc, "is_terminal": True, "gamma_ext": gamma_x * ext,
                "top_eid": top_eid, "top_eids": top_eids,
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
                "corrob": sc, "is_terminal": False, "gamma_ext": 0.0,
                "top_eid": top_eid, "top_eids": top_eids,
            }
    return out


def _eval_split_m1b_and_attr(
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
    window_ns: int = WINDOW_NS_15M,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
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

    regions = _merge_traces_into_regions(graph, all_traces, q_scores, tau_weak, gamma_real, window_ns=window_ns)

    best: dict[int, dict[str, Any]] = {}
    ranks: dict[int, tuple[Any, ...]] = {}
    pool: dict[int, int] = {}

    for reg_eids in regions:
        nom = _extract_region_terminals(graph, reg_eids, q_scores, tau_weak, gamma_real)
        cm = _compute_m1b_corroboration(
            graph, reg_eids, nom, q_scores, tau_weak, un, gamma_real=gamma_real, window_ns=window_ns
        )
        for n, r in cm.items():
            prev = best.get(n)
            if prev is None or r["corrob"] > prev["corrob"] or (
                r["corrob"] == prev["corrob"]
                and _tie_edge(graph, r["top_eid"], un) < _tie_edge(graph, prev["top_eid"], un)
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
                k = (-strength, -float(q_scores[e]) if not strength else 0.0, *_tie_edge(graph, e, un))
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

    edges_d1 = {n: e for n, e in pool.items() if n not in best or -ranks[n][0] == best[n]["corrob"]}
    keys_d1 = {n: _coorigin_key(graph, n, e) for n, e in edges_d1.items()}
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
            win_b = int(graph.t_first[mapped_eid]) // WINDOW_NS_15M
            prop_keys[n] = (mapped_actor, win_b, "m1b_prop", int(graph.node_cat_id[n]))

    cnt_prop = Counter(prop_keys.values())
    ms_prop_gt1 = {n: cnt_prop[k] for n, k in prop_keys.items() if cnt_prop[k] > 1}

    co_c = corrob_arr.copy()
    if ms_d1:
        p = np.searchsorted(uniq_nodes, list(ms_d1.keys()))
        co_c[p] /= np.sqrt(np.asarray(list(ms_d1.values()), dtype=np.float64))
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
    }


def load_backend_ds_context(ds: str) -> dict[str, Any]:
    """Load strictly label-free P1 dataset cache & 2-fold balanced diurnal VAL splits ONCE per dataset."""
    t0 = perf_counter()
    ds_u = ds.upper()
    cdir = P1_CACHE_ROOT / ds_u
    with np.load(cdir / "node_meta.npz") as nm:
        node_types = np.ascontiguousarray(nm["node_types"], dtype=np.int8)
        node_tpl_id = np.ascontiguousarray(nm["node_tpl_id"], dtype=np.int32)
        node_role_id = np.ascontiguousarray(nm["node_role_id"], dtype=np.int32)
        node_cat_id = np.ascontiguousarray(nm["node_cat_id"], dtype=np.int32)
        node_train_tpl_count = np.ascontiguousarray(nm["node_train_tpl_count"], dtype=np.int64)
        gamma_real = np.ascontiguousarray(nm["node_gamma"], dtype=np.float32)
    num_nodes = int(node_types.size)
    gamma_real.setflags(write=False)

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

    bundle = {
        "dataset": ds_u,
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

    folds2_pack = tf.split_val_balanced_diurnal_blocks(
        val_full, np.arange(len(val_full["src"]), dtype=np.int32), num_nodes, buffer_ns=tf.WINDOW_NS_DEFAULT
    )
    folds2 = [folds2_pack["folds"][0], folds2_pack["folds"][1]]
    g_f2 = [_make_itg(bundle, f["split"], f["deg_dense"]) for f in folds2]
    g_val_full = _make_itg(bundle, val_full, val_deg_dense)

    print(
        f"[CH3-CTX {ds_u:13s}] loaded in {perf_counter()-t0:.2f}s | nodes={num_nodes:,} "
        f"val={val_full['src'].size:,} test={test_ev['src'].size:,} RSS={_peak_rss_mb():.0f}MB",
        flush=True,
    )
    return {
        "dataset": ds_u,
        "bundle": bundle,
        "un": un,
        "node_seen_all": node_seen_all,
        "folds2": folds2,
        "g_f2": g_f2,
        "g_val_full": g_val_full,
    }


def _run_stream_c(
    *,
    ev_stream: dict[str, np.ndarray],
    raw_edge_scores: np.ndarray,
    ds_ctx: dict[str, Any],
    cal_pot: Any,
    m_pot: dict[str, Any],
    collect_null_only: bool,
    oof_obj: _OOFTracker | None = None,
    oof_extra: dict[str, np.ndarray] | None = None,
    thresholds_main: tuple[float, float] | None = None,
    t_test_end_ns: int | None = None,
    tick_ns: int = WINDOW_NS_15M,
) -> dict[str, Any]:
    t0 = perf_counter()
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    node_seen = ds_ctx["node_seen_all"]

    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    gamma_real = bundle["node_gamma"]
    val_uniq = bundle["val_uniq"]
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])

    src_all = np.asarray(ev_stream["src"], dtype=np.int32)
    tf_all = np.asarray(ev_stream["t_first"], dtype=np.int64)
    n_e = int(src_all.size)
    if n_e == 0:
        return {"wall_s": round(perf_counter() - t0, 4)}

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
        raise RuntimeError("NaN/Inf in POT-transformed edge scores!")

    tw_cur = float(m_pot["weak"])
    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)
    deg_streamer = _DegreeStreamer()

    book_c: dict[int, int] = {}
    emitted_detail: dict[int, dict[str, Any]] = {}
    max_co_c = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    max_si_all = None if collect_null_only else np.zeros(num_nodes, dtype=np.float64)
    corrob_seen_c: set[int] = set()

    thr_c = tau_c = 0.0
    if not collect_null_only:
        assert thresholds_main is not None
        thr_c, tau_c = thresholds_main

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
            qp_w = qp_all[s0:e0]

            np.maximum.at(max_tl_causal, w_src, w_tl)
            np.maximum.at(max_tl_causal, w_dst, w_tl)
            deg_streamer.ingest_window(w_src, w_dst, deg_causal)

            ws_s = gamma_real[w_src].astype(np.float64) * qp_w
            ws_d = gamma_real[w_dst].astype(np.float64) * qp_w
            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_s = np.searchsorted(val_uniq, w_src)
                pos_d = np.searchsorted(val_uniq, w_dst)
                z_s = np.zeros(ws_s.size, dtype=np.float64)
                oof_obj.add(pos_s, z_s, ws_s)
                oof_obj.add(pos_d, z_s, ws_d)
                np.maximum.at(oof_extra["si"], pos_s, ws_s)
                np.maximum.at(oof_extra["si"], pos_d, ws_d)
            else:
                assert max_si_all is not None
                np.maximum.at(max_si_all, w_src, ws_s)
                np.maximum.at(max_si_all, w_dst, ws_d)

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

            if not (has_weak_w or (not collect_null_only and max_subj_si_w > tau_c)):
                continue

            hz_idx = np.arange(hz_start, hz_end, dtype=np.int64)
            ev_hz = _slice_events(ev_s, hz_idx)
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_sub_m = node_types[hz_uniq] == 0
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                gamma_real, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )
            res_m = _eval_split_m1b_and_attr(
                g_hz, hz_uniq, qp_hz,
                float(m_pot["weak"]), float(m_pot["strong"]), float(m_pot["pair"]),
                hz_hours, un, gamma_real=gamma_real,
            )
            co_c = res_m["co_c"]
            si_hz = res_m["single_attr"]

            if collect_null_only:
                assert oof_obj is not None and oof_extra is not None
                pos_hz = np.searchsorted(val_uniq, hz_uniq)
                oof_obj.add(pos_hz, co_c, si_hz)
                np.maximum.at(oof_extra["co_c"], pos_hz, co_c)
                np.maximum.at(oof_extra["si"], pos_hz, si_hz)
                continue

            assert max_co_c is not None and max_si_all is not None
            np.maximum.at(max_co_c, hz_uniq, co_c)
            np.maximum.at(max_si_all, hz_uniq, si_hz)
            pos_nz = np.flatnonzero(co_c > 0.0)
            if pos_nz.size:
                corrob_seen_c.update(hz_uniq[pos_nz].tolist())

            cold_hz = hz_sub_m & (~node_seen[hz_uniq])
            a_c = (co_c > thr_c) & (co_c > 0.0)
            b_c = cold_hz & (si_hz > tau_c) & (si_hz > 0.0)
            mask_c = a_c | b_c

            new_pos = [pos for pos in np.flatnonzero(mask_c).tolist() if int(hz_uniq[pos]) not in emitted_detail]
            if not new_pos:
                continue

            rmap: dict[int, int] = {}
            if res_m["regions"]:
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

            emit_proc_ms = (perf_counter() - t_w0) * 1000.0
            edges_p = res_m["edges_d1"]
            for pos in new_pos:
                nid = int(hz_uniq[pos])
                tier_v = 1 if bool(a_c[pos]) else 2
                e_attr = edges_p.get(nid, -1)
                if tier_v == 2:
                    e_attr = _incident_best_edge(g_hz, nid, qp_hz, un)
                if tier_v == 1 and nid in rmap:
                    ev_t_ns = int(rmap[nid])
                elif e_attr >= 0:
                    ev_t_ns = int(g_hz.t_last[e_attr])
                else:
                    ev_t_ns = int(max_tl_causal[nid])
                if ev_t_ns > window_end_ns:
                    ev_t_ns = window_end_ns
                aq_score = (
                    (1000.0 + float(co_c[pos]) / max(thr_c, 1e-6))
                    if tier_v == 1
                    else (500.0 + float(si_hz[pos]) / max(tau_c, 1e-6))
                )
                emitted_detail[nid] = {
                    "nid": nid,
                    "uuid": un[nid].decode("ascii"),
                    "emit_win": w_cur,
                    "tier": tier_v,
                    "score": float(co_c[pos] if tier_v == 1 else si_hz[pos]),
                    "aq_score": float(aq_score),
                    "co": float(co_c[pos]),
                    "si": float(si_hz[pos]),
                    "event_time_ns": ev_t_ns,
                    "window_end_ns": int(window_end_ns),
                    "emit_time_ns": int(window_end_ns),
                    "emitted_pre_test_end": bool(is_pre_test_end),
                    "window_close_to_emit_ms": round(emit_proc_ms, 4),
                }
                book_c[nid] = int(window_end_ns)
    finally:
        deg_streamer.close()

    if collect_null_only:
        return {"wall_s": round(perf_counter() - t0, 4)}
    return {
        "wall_s": round(perf_counter() - t0, 4),
        "book_c": book_c,
        "emitted_detail": emitted_detail,
        "max_co_c": max_co_c,
        "max_si_all": max_si_all,
        "n_cand_corrob_c": len(corrob_seen_c),
    }


def run_ch3_cell(
    ds_ctx: dict[str, Any],
    seed: int,
    *,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    config_name: str = "C_trans",
) -> dict[str, Any]:
    """Run strictly causal Chapter 3 backend on given `(val_scores, test_scores)` and evaluate post-freeze."""
    t0 = perf_counter()
    ds_u = ds_ctx["dataset"]
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    node_types = bundle["node_types"]
    gamma_real = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]

    va_scores = np.ascontiguousarray(val_scores, dtype=np.float32)
    te_scores = np.ascontiguousarray(test_scores, dtype=np.float32)
    assert va_scores.size == val_full["src"].size and te_scores.size == test_ev["src"].size
    assert np.all(np.isfinite(va_scores)) and np.all(np.isfinite(te_scores))

    # 1. Full-VAL deploy POT
    t_val0 = perf_counter()
    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = _fit_pot_params(cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None)
    tw_deploy = float(m_full["weak"])
    lower_val = float(cal_full.sigma_tail_)
    del x_val

    # 2. 2-fold balanced diurnal VAL OOF
    oof_obj = _OOFTracker(len(val_uniq))
    oof_extra = {
        "co_c": np.zeros(len(val_uniq), dtype=np.float64),
        "si": np.zeros(len(val_uniq), dtype=np.float64),
    }
    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma_real)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = _fit_pot_params(c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=lower_val)
        del x_fit
        _run_stream_c(
            ev_stream=f_ev["split"], raw_edge_scores=va_scores[f_ev["lt"]],
            ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f,
            collect_null_only=True, oof_obj=oof_obj, oof_extra=oof_extra,
        )

    thr_c, tau_c = oof_obj.finish()
    if os.environ.get("CAUSALITE_EXPORT"):
        out = Path(os.environ["CAUSALITE_EXPORT"]) / ds_u / f"s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{config_name}_calibration.npz",
                            sorted_val=cal_full.sorted_dev_, p0=cal_full.p0,
                            u=cal_full.u_anchor_, sigma=cal_full.sigma_tail_,
                            n_tail=cal_full.n_tail_, thr=thr_c, tau=tau_c, **m_full)
    val_wall_s = round(perf_counter() - t_val0, 4)
    oof_audit = {
        "comb": int(np.sum(oof_obj.c > thr_c)),
        "co": int(np.sum(oof_extra["co_c"] > thr_c)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    del oof_obj, oof_extra

    # 3. Single-pass TEST closed-window replay (strictly label-free!)
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_out = _run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_scores,
        ds_ctx=ds_ctx, cal_pot=cal_full, m_pot=m_full,
        collect_null_only=False, thresholds_main=(thr_c, tau_c),
        t_test_end_ns=t_test_end,
    )
    book_c = test_out["book_c"]
    emitted_detail = test_out["emitted_detail"]

    # 4. Strictly post-freeze canonical TC6 truth evaluation!
    manifest = json.loads(STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    in_eval_nids: list[int] = []
    outside_count = 0
    eval_time_map: dict[str, int] = {}
    eval_conf_map: dict[str, float] = {}
    eval_tiers_map: dict[str, int] = {}
    for nid, t_ns in book_c.items():
        u = un[int(nid)].decode("ascii")
        if u in eval_uuids:
            in_eval_nids.append(int(nid))
            eval_time_map[u] = int(t_ns)
            eval_conf_map[u] = float(emitted_detail[int(nid)]["aq_score"])
            eval_tiers_map[u] = int(emitted_detail[int(nid)]["tier"])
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

    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p_gt)) if p_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mcc = float(ev9.scalar_mcc(tp, fp, n_univ, p_gt))
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if bool(tp_set & ss))

    subj_tp = subj_fp = file_tp = file_fp = net_tp = net_fp = 0
    t1_tp = t1_fp = t2_tp = t2_fp = 0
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
        if eval_tiers_map[u] == 1:
            if is_gt: t1_tp += 1
            else: t1_fp += 1
        else:
            if is_gt: t2_tp += 1
            else: t2_fp += 1

    # Continuous ADP ranking
    max_co_ix = test_out["max_co_c"][test_uniq]
    max_si_ix = test_out["max_si_all"][test_uniq]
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
    for r in emitted_detail.values():
        if r["uuid"] in u2p:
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

    rec_out = {
        "version": CH3_TRANS_VERSION,
        "config": config_name,
        "dataset": ds_u,
        "seed": int(seed),
        "eval_universe": n_univ,
        "n_gt_active": p_gt,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "alerts_in_eval": tp + fp,
        "alerts_outside_eval": outside_count,
        "subj_TP": subj_tp, "subj_FP": subj_fp,
        "file_TP": file_tp, "file_FP": file_fp,
        "net_TP": net_tp, "net_FP": net_fp,
        "t1_TP": t1_tp, "t1_FP": t1_fp, "t2_TP": t2_tp, "t2_FP": t2_fp,
        "Precision": round(prec, 6) if (tp + fp) > 0 else 0.0,
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "adp_pidsmaker": float(rank_m["adp_pidsmaker"]),
        "adp_tie_safe": float(rank_m["adp_tie_safe"]),
        "ap_full": float(rank_m["ap_full"]),
        "oracle_mcc": float(rank_m["oracle_mcc"]),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
        "thr": float(thr_c),
        "tau": float(tau_c),
        "tw": float(tw_deploy),
        "oof_exceed_comb_pool": int(oof_audit["comb"]),
        "max_co_test": float(max_co_ix.max()) if max_co_ix.size else 0.0,
        "max_si_test": float(max_si_ix.max()) if max_si_ix.size else 0.0,
        "n_candidates_corrob": int(test_out["n_cand_corrob_c"]),
        "alerts_sha256": _sha256_str("\n".join(sorted(pred_in))),
        "alerts": eval_time_map,
        "alert_conf": eval_conf_map,
        "tiers": eval_tiers_map,
        "tp_uuids": sorted(tp_set),
        "val_wall_s": val_wall_s,
        "test_wall_s": float(test_out["wall_s"]),
        "total_wall_s": round(perf_counter() - t0, 4),
        "peak_rss_mb": _peak_rss_mb(),
    }
    return rec_out


def verify_c_parity(ds: str, seed: int) -> None:
    """Assert EXACT 0-diff parity vs frozen Round 3 `C_<DS>_<seed>.json` on original `S2_mean`."""
    ds_u = ds.upper()
    ds_ctx = load_backend_ds_context(ds_u)
    mdir = P1_MODELS_ROOT / ds_u / f"s{seed}"
    va = np.load(mdir / "val_S2_mean.npy")
    te = np.load(mdir / "test_S2_mean.npy")
    got = run_ch3_cell(ds_ctx, seed, val_scores=va, test_scores=te, config_name="C_parity_check")
    ref = json.loads((R3_C_ROOT / "state" / f"C_{ds_u}_{seed}.json").read_text(encoding="utf-8"))

    for k in ("TP", "FP", "FN", "TN", "alerts_sha256", "tiers"):
        assert got[k] == ref[k], f"Parity mismatch on {k}: got={got[k]} vs ref={ref[k]}"
    for k in ("thr", "tau", "tw"):
        assert abs(float(got[k]) - float(ref[k])) < 1e-10, f"Parity mismatch on {k}: got={got[k]} vs ref={ref[k]}"
    assert got["alerts"] == ref["alerts"], "Parity mismatch on alerts dict!"
    print(
        f"PASS C-PARITY {ds_u} S{seed}: TP={got['TP']} FP={got['FP']} F1={got['F1']:.4f} "
        f"thr={got['thr']:.6f} tau={got['tau']:.6f} sha={got['alerts_sha256'][:12]} (0-diff!)",
        flush=True,
    )


def run_c_trans_for_dataset(ds: str, seeds: list[int], *, force: bool = False) -> list[dict[str, Any]]:
    ds_u = ds.upper()
    todo = []
    out_recs: list[dict[str, Any]] = []
    for sd in seeds:
        out_p = CELLS_DIR / f"C_trans_{ds_u}_s{sd}.json"
        if (not force) and out_p.exists():
            rec = json.loads(out_p.read_text(encoding="utf-8"))
            if rec.get("version") == CH3_TRANS_VERSION:
                out_recs.append(rec)
                continue
        todo.append(sd)

    if todo:
        ds_ctx = load_backend_ds_context(ds_u)
        for sd in todo:
            sdir = MODELS_ROOT / ds_u / f"s{sd}"
            va = np.load(sdir / "val_S_trans_agg.npy")
            te = np.load(sdir / "test_S_trans_agg.npy")
            rec = run_ch3_cell(ds_ctx, sd, val_scores=va, test_scores=te, config_name="C_trans")
            out_p = CELLS_DIR / f"C_trans_{ds_u}_s{sd}.json"
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_p, out_p)

            ref_c = json.loads((R3_C_ROOT / "state" / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
            print(
                f"  [C_trans {ds_u:13s} S{sd}] TP={rec['TP']:2d} (C:{ref_c['TP']:2d}) | "
                f"FP={rec['FP']:3d} (C:{ref_c['FP']:3d}) | P={rec['Precision']:.3f} R={rec['Recall']:.3f} "
                f"F1={rec['F1']:.4f} (C:{ref_c['F1']:.4f}) MCC={rec['MCC']:.4f} (C:{ref_c['MCC']:.4f}) "
                f"| scens={rec['scenarios_detected']} | {rec['total_wall_s']:.2f}s",
                flush=True,
            )
            out_recs.append(rec)
        del ds_ctx
        gc.collect()
    return out_recs


def export_c_conf_for_dataset(ds: str, seeds: list[int], *, force: bool = False) -> None:
    """Export read-only helper `C_conf_<DS>_s<seed>.json` containing exact `aq_score` per official C alert
    (hard-verifying 0-diff parity against frozen Round 3 `C_<DS>_<seed>.json`)."""
    ds_u = ds.upper()
    todo = [sd for sd in seeds if force or not (CELLS_DIR / f"C_conf_{ds_u}_s{sd}.json").exists()]
    if not todo:
        return
    ds_ctx = load_backend_ds_context(ds_u)
    for sd in todo:
        mdir = P1_MODELS_ROOT / ds_u / f"s{sd}"
        va = np.load(mdir / "val_S2_mean.npy")
        te = np.load(mdir / "test_S2_mean.npy")
        got = run_ch3_cell(ds_ctx, sd, val_scores=va, test_scores=te, config_name="C_orig")
        ref = json.loads((R3_C_ROOT / "state" / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
        assert got["alerts_sha256"] == ref["alerts_sha256"], f"C_conf parity mismatch {ds_u} S{sd}"
        out_p = CELLS_DIR / f"C_conf_{ds_u}_s{sd}.json"
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps({
            "dataset": ds_u, "seed": int(sd), "alerts_sha256": got["alerts_sha256"],
            "alert_conf": got["alert_conf"], "tiers": got["tiers"],
        }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_p, out_p)
    del ds_ctx
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-c-parity", nargs=2, metavar=("DS", "SEED"))
    ap.add_argument("--export-c-conf", type=str, default="")
    ap.add_argument("--dataset", type=str, default="")
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.verify_c_parity:
        verify_c_parity(args.verify_c_parity[0], int(args.verify_c_parity[1]))
        return
    if args.export_c_conf:
        export_c_conf_for_dataset(args.export_c_conf, seeds, force=args.force)
    if args.dataset:
        run_c_trans_for_dataset(args.dataset, seeds, force=args.force)


if __name__ == "__main__":
    main()
