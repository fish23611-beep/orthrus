"""C++17 accelerated exact backend evaluator for CausaLite P1.

Drop-in bit-exact replacement for `ch3_trans_backend._eval_split_m1b_and_attr`
using compiled `p1_backend_fast.cpp` for weak-pair discovery, local directed tracing,
and M1b_CrossStage_Hard corroboration.
"""
from __future__ import annotations

from collections import Counter
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from time import perf_counter
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parents[5] / Path("experiments/v2_netflow_ab/batch1_causalite_full/results_efficiency/speed_v1_cache")
CPP_PATH = CODE_DIR / "p1_backend_fast.cpp"

_LIB: ctypes.CDLL | None = None


def get_backend_fast_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = CACHE_DIR / f"libp1_backend_fast_{h}.so"
    if not so_path.exists():
        tmp = CACHE_DIR / f"libp1_backend_fast_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-std=c++17", "-shared", "-fPIC", str(CPP_PATH), "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))

    lib.fast_find_directed_weak_pairs.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.fast_find_directed_weak_pairs.restype = ctypes.c_void_p
    lib.weak_pairs_size.argtypes = [ctypes.c_void_p]
    lib.weak_pairs_size.restype = ctypes.c_int64
    lib.weak_pairs_copy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.weak_pairs_copy.restype = None
    lib.weak_pairs_free.argtypes = [ctypes.c_void_p]
    lib.weak_pairs_free.restype = None

    lib.fast_trace_local_directed_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_double,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_trace_local_directed_batch.restype = ctypes.c_void_p
    lib.traces_total_eids.argtypes = [ctypes.c_void_p]
    lib.traces_total_eids.restype = ctypes.c_int64
    lib.traces_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.traces_copy.restype = None
    lib.traces_free.argtypes = [ctypes.c_void_p]
    lib.traces_free.restype = None

    lib.fast_compute_m1b_corroboration.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_double,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_compute_m1b_corroboration.restype = ctypes.c_void_p
    lib.corrob_size.argtypes = [ctypes.c_void_p]
    lib.corrob_size.restype = ctypes.c_int64
    lib.corrob_copy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.corrob_copy.restype = None
    lib.corrob_free.argtypes = [ctypes.c_void_p]
    lib.corrob_free.restype = None

    lib.fast_pot_build_coarse.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.fast_pot_build_coarse.restype = None
    lib.fast_fam_pot_transform.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.fast_fam_pot_transform.restype = None
    lib.fast_extract_unique_nodes.argtypes = [
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_extract_unique_nodes.restype = ctypes.c_int32
    lib.fast_build_compact_csr.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_build_compact_csr.restype = None

    _LIB = lib
    return lib


class FastPOTWrapper:
    """Zero-drift C++ accelerated wrapper around a fitted `QuantilePOTCalibrator`."""

    def __init__(self, cal: Any, num_threads: int = 4) -> None:
        import math
        self.cal = cal
        self.sorted_dev = np.ascontiguousarray(cal.sorted_dev_, dtype=np.float64)
        self.n_dev = int(self.sorted_dev.size)
        self.u_anchor = float(cal.u_anchor_)
        self.q_u = float(cal.q_u_)
        self.sigma_ln10 = float(cal.sigma_tail_) * math.log(10.0)
        self.num_threads = int(num_threads)
        n_c = min(65536, max(1, self.n_dev // 64))
        self.step = max(1, (self.n_dev + n_c - 1) // n_c)
        self.n_coarse = (self.n_dev + self.step - 1) // self.step
        self.coarse_vals = np.empty(self.n_coarse, dtype=np.float64)
        lib = get_backend_fast_lib()
        if self.n_dev > 0:
            lib.fast_pot_build_coarse(
                self.sorted_dev.ctypes.data, self.n_dev, self.n_coarse, self.step, self.coarse_vals.ctypes.data
            )

    def transform_with_fam(
        self,
        raw_scores: np.ndarray,
        src: np.ndarray,
        dst: np.ndarray,
        gamma: np.ndarray,
    ) -> np.ndarray:
        n_e = int(raw_scores.size)
        if n_e == 0:
            return np.empty(0, dtype=np.float32)
        rs = np.ascontiguousarray(raw_scores, dtype=np.float32)
        s = np.ascontiguousarray(src, dtype=np.int32)
        d = np.ascontiguousarray(dst, dtype=np.int32)
        g = np.ascontiguousarray(gamma, dtype=np.float32)
        out = np.empty(n_e, dtype=np.float32)
        lib = get_backend_fast_lib()
        lib.fast_fam_pot_transform(
            self.sorted_dev.ctypes.data, self.n_dev,
            self.coarse_vals.ctypes.data, self.n_coarse, self.step,
            self.u_anchor, self.q_u, self.sigma_ln10,
            rs.ctypes.data, s.ctypes.data, d.ctypes.data, g.ctypes.data,
            n_e, out.ctypes.data, self.num_threads,
        )
        return out


class FastCompactGraph:
    """Lightweight O(N+E) compact CSR graph matching `IntervalTemporalGraph` interface bit-for-bit."""

    def __init__(
        self,
        c_src: np.ndarray, c_dst: np.ndarray,
        t_first: np.ndarray, t_last: np.ndarray,
        rel: np.ndarray, rel_group: np.ndarray, stage: np.ndarray, count: np.ndarray,
        n_nodes: int,
        node_types: np.ndarray, node_tpl_id: np.ndarray, node_role_id: np.ndarray,
        node_cat_id: np.ndarray, node_gamma: np.ndarray, node_train_tpl_count: np.ndarray,
        node_deg_dense: np.ndarray,
        out_ptr: np.ndarray, out_eid: np.ndarray, out_dst: np.ndarray, out_rel: np.ndarray,
        out_t_first: np.ndarray, out_t_last: np.ndarray,
        in_ptr: np.ndarray, in_eid: np.ndarray, in_src: np.ndarray, in_rel: np.ndarray,
        in_t_first: np.ndarray, in_t_last: np.ndarray,
        hub_deg_passive: int, hub_deg_subject: int,
        inflow_rels: np.ndarray,
        window_ns: int = 900 * 1_000_000_000,
    ) -> None:
        self.src = c_src
        self.dst = c_dst
        self.t_first = t_first
        self.t_last = t_last
        self.t = t_first
        self.count = count
        self.rel = rel
        self.rel_group = rel_group
        self.edge_stage = stage
        self.num_nodes = int(n_nodes)
        self.num_edges = int(c_src.size)
        self.use_interval = True
        self.hub_mode = "adaptive_passive"
        self.hub_deg_passive = int(hub_deg_passive)
        self.hub_deg_subject = int(hub_deg_subject)
        self.top_k_subject_fanout = 16
        self.interval_max_span_ns = int(window_ns)

        self.node_types = node_types
        self.node_tpl_id = node_tpl_id
        self.node_role_id = node_role_id
        self.node_cat_id = node_cat_id
        self.node_gamma = node_gamma
        self.node_train_tpl_count = node_train_tpl_count
        self.node_deg_dense = node_deg_dense

        is_passive = (node_types == 1) | (node_types == 2)
        self.is_passive_hub = is_passive & ((node_deg_dense > hub_deg_passive) | (node_train_tpl_count > 1000))
        self.is_high_deg_subject = (node_types == 0) & (node_deg_dense > hub_deg_subject)
        self.is_hub = self.is_passive_hub | self.is_high_deg_subject

        inflow = inflow_rels[rel]
        self.edge_actor = np.where(inflow, c_dst, c_src).astype(np.int32)
        self.edge_peer = np.where(inflow, c_src, c_dst).astype(np.int32)

        self.out_ptr = out_ptr
        self.out_eid = out_eid
        self.out_dst = out_dst
        self.out_rel = out_rel
        self.out_t_first = out_t_first
        self.out_t_last = out_t_last
        self.in_ptr = in_ptr
        self.in_eid = in_eid
        self.in_src = in_src
        self.in_rel = in_rel
        self.in_t_first = in_t_first
        self.in_t_last = in_t_last

    def edge_pair_key(self, eid: int) -> tuple[int, int]:
        u = int(self.src[eid])
        v = int(self.dst[eid])
        return (u, v) if u <= v else (v, u)

    def edge_coarse_key(self, eid: int) -> tuple[int, int, int]:
        return (
            int(self.node_role_id[int(self.edge_actor[eid])]),
            int(self.node_cat_id[int(self.edge_peer[eid])]),
            int(self.rel_group[eid]),
        )


def build_compact_graph_fast(
    ch: Any,
    hz: dict[str, np.ndarray],
    b: dict[str, Any],
    deg: np.ndarray,
    lut: np.ndarray,
    mark_gen: np.ndarray,
    cur_gen: int,
    ids_scratch: np.ndarray,
) -> tuple[FastCompactGraph, np.ndarray, np.ndarray, np.ndarray]:
    lib = get_backend_fast_lib()
    g_src = np.ascontiguousarray(hz["src"], dtype=np.int32)
    g_dst = np.ascontiguousarray(hz["dst"], dtype=np.int32)
    rel = np.ascontiguousarray(hz["rel"], dtype=np.int8)
    rel_group = np.ascontiguousarray(hz["rel_group"], dtype=np.int8)
    stage = np.ascontiguousarray(hz["stage"], dtype=np.int8)
    tf = np.ascontiguousarray(hz["t_first"], dtype=np.int64)
    tl = np.ascontiguousarray(hz["t_last"], dtype=np.int64)
    cnt = np.ascontiguousarray(hz["count"], dtype=np.int32)
    ne = int(g_src.size)

    if ids_scratch.size < 2 * ne:
        ids_buf = np.empty(2 * ne, dtype=np.int32)
    else:
        ids_buf = ids_scratch
    n_u = int(lib.fast_extract_unique_nodes(
        ne, g_src.ctypes.data, g_dst.ctypes.data,
        mark_gen.ctypes.data, cur_gen, ids_buf.ctypes.data, lut.ctypes.data,
    ))
    ids = ids_buf[:n_u].copy()

    c_src = np.empty(ne, dtype=np.int32)
    c_dst = np.empty(ne, dtype=np.int32)
    out_ptr = np.empty(n_u + 1, dtype=np.int32)
    out_eid = np.empty(ne, dtype=np.int32)
    out_dst = np.empty(ne, dtype=np.int32)
    out_rel = np.empty(ne, dtype=np.int8)
    out_tf = np.empty(ne, dtype=np.int64)
    out_tl = np.empty(ne, dtype=np.int64)
    in_ptr = np.empty(n_u + 1, dtype=np.int32)
    in_eid = np.empty(ne, dtype=np.int32)
    in_src = np.empty(ne, dtype=np.int32)
    in_rel = np.empty(ne, dtype=np.int8)
    in_tf = np.empty(ne, dtype=np.int64)
    in_tl = np.empty(ne, dtype=np.int64)

    lib.fast_build_compact_csr(
        n_u, ne,
        g_src.ctypes.data, g_dst.ctypes.data, lut.ctypes.data,
        rel.ctypes.data, tf.ctypes.data, tl.ctypes.data,
        c_src.ctypes.data, c_dst.ctypes.data,
        out_ptr.ctypes.data, out_eid.ctypes.data, out_dst.ctypes.data, out_rel.ctypes.data, out_tf.ctypes.data, out_tl.ctypes.data,
        in_ptr.ctypes.data, in_eid.ctypes.data, in_src.ctypes.data, in_rel.ctypes.data, in_tf.ctypes.data, in_tl.ctypes.data,
    )
    ga = np.ascontiguousarray(b["node_gamma"][ids], dtype=np.float32)
    g = FastCompactGraph(
        c_src, c_dst, tf, tl, rel, rel_group, stage, cnt, n_u,
        np.ascontiguousarray(b["node_types"][ids], dtype=np.int8),
        np.ascontiguousarray(b["node_tpl_id"][ids], dtype=np.int32),
        np.ascontiguousarray(b["node_role_id"][ids], dtype=np.int32),
        np.ascontiguousarray(b["node_cat_id"][ids], dtype=np.int32),
        ga,
        np.ascontiguousarray(b["node_train_tpl_count"][ids], dtype=np.int64),
        np.ascontiguousarray(deg[ids], dtype=np.int32),
        out_ptr, out_eid, out_dst, out_rel, out_tf, out_tl,
        in_ptr, in_eid, in_src, in_rel, in_tf, in_tl,
        int(b["hub_deg_passive_val"]), int(b["hub_deg_subject_val"]),
        ch.INF_RELS, window_ns=int(ch.WINDOW_NS_15M),
    )
    uniq = np.arange(n_u, dtype=np.int32)
    return g, uniq, ids, ga


def _prep_graph_c_views(graph: Any) -> dict[str, np.ndarray]:
    """Cache contiguous int32/uint8 views once on the graph object (reused across c/sh/t!)."""
    cv = getattr(graph, "_fast_c_views", None)
    if cv is not None:
        return cv
    cv = {
        "src": np.ascontiguousarray(graph.src, dtype=np.int32),
        "dst": np.ascontiguousarray(graph.dst, dtype=np.int32),
        "t_first": np.ascontiguousarray(graph.t_first, dtype=np.int64),
        "t_last": np.ascontiguousarray(graph.t_last, dtype=np.int64),
        "rel": np.ascontiguousarray(graph.rel, dtype=np.int8),
        "rel_group": np.ascontiguousarray(graph.rel_group, dtype=np.int8),
        "edge_stage": np.ascontiguousarray(graph.edge_stage, dtype=np.int8),
        "edge_actor": np.ascontiguousarray(graph.edge_actor, dtype=np.int32),
        "edge_peer": np.ascontiguousarray(graph.edge_peer, dtype=np.int32),
        "node_types": np.ascontiguousarray(graph.node_types, dtype=np.int8),
        "node_role_id": np.ascontiguousarray(graph.node_role_id, dtype=np.int32),
        "node_cat_id": np.ascontiguousarray(graph.node_cat_id, dtype=np.int32),
        "node_deg_dense": np.ascontiguousarray(graph.node_deg_dense, dtype=np.int32),
        "is_hub": np.ascontiguousarray(graph.is_hub, dtype=np.uint8),
        "is_passive_hub": np.ascontiguousarray(graph.is_passive_hub, dtype=np.uint8),
        "is_high_deg_subject": np.ascontiguousarray(graph.is_high_deg_subject, dtype=np.uint8),
        "out_ptr": np.ascontiguousarray(graph.out_ptr, dtype=np.int32),
        "out_eid": np.ascontiguousarray(graph.out_eid, dtype=np.int32),
        "out_dst": np.ascontiguousarray(graph.out_dst, dtype=np.int32),
        "out_rel": np.ascontiguousarray(graph.out_rel, dtype=np.int8),
        "out_t_first": np.ascontiguousarray(graph.out_t_first, dtype=np.int64),
        "out_t_last": np.ascontiguousarray(graph.out_t_last, dtype=np.int64),
        "in_ptr": np.ascontiguousarray(graph.in_ptr, dtype=np.int32),
        "in_eid": np.ascontiguousarray(graph.in_eid, dtype=np.int32),
        "in_src": np.ascontiguousarray(graph.in_src, dtype=np.int32),
        "in_rel": np.ascontiguousarray(graph.in_rel, dtype=np.int8),
        "in_t_first": np.ascontiguousarray(graph.in_t_first, dtype=np.int64),
        "in_t_last": np.ascontiguousarray(graph.in_t_last, dtype=np.int64),
    }
    graph._fast_c_views = cv
    return cv


def fast_find_weak_pairs(
    graph: Any,
    weak_eids: np.ndarray,
    q_scores: np.ndarray,
    *,
    window_ns: int = 900 * 1_000_000_000,
    max_hops: int = 3,
    max_bfs_edges: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if weak_eids.size < 2:
        e32 = np.empty(0, dtype=np.int32)
        return e32, e32, e32, np.empty(0, dtype=np.float64)
    lib = get_backend_fast_lib()
    cv = _prep_graph_c_views(graph)
    we = np.ascontiguousarray(weak_eids, dtype=np.int32)
    qs = np.ascontiguousarray(q_scores, dtype=np.float32)
    h = lib.fast_find_directed_weak_pairs(
        int(graph.num_nodes), int(graph.num_edges),
        cv["src"].ctypes.data, cv["dst"].ctypes.data,
        cv["t_first"].ctypes.data, cv["t_last"].ctypes.data,
        cv["edge_actor"].ctypes.data, cv["edge_peer"].ctypes.data, cv["rel_group"].ctypes.data,
        cv["node_role_id"].ctypes.data, cv["node_cat_id"].ctypes.data, cv["node_deg_dense"].ctypes.data,
        cv["is_hub"].ctypes.data, cv["is_high_deg_subject"].ctypes.data,
        cv["out_ptr"].ctypes.data, cv["out_eid"].ctypes.data, cv["out_dst"].ctypes.data,
        cv["out_t_first"].ctypes.data, cv["out_t_last"].ctypes.data,
        int(we.size), we.ctypes.data, qs.ctypes.data,
        int(window_ns), int(max_hops), int(max_bfs_edges),
        int(graph.interval_max_span_ns), int(bool(graph.use_interval)), int(graph.top_k_subject_fanout),
    )
    try:
        m = int(lib.weak_pairs_size(h))
        e1 = np.empty(m, dtype=np.int32)
        e2 = np.empty(m, dtype=np.int32)
        hops = np.empty(m, dtype=np.int32)
        sc = np.empty(m, dtype=np.float64)
        if m > 0:
            lib.weak_pairs_copy(h, e1.ctypes.data, e2.ctypes.data, hops.ctypes.data, sc.ctypes.data)
        return e1, e2, hops, sc
    finally:
        lib.weak_pairs_free(h)


def make_fast_eval_fn(ch: Any, *, profile: bool = False):
    """Build a drop-in replacement for `ch._eval_split_m1b_and_attr`."""
    lib = get_backend_fast_lib()
    window_ns_default = int(ch.WINDOW_NS_15M)
    pair_cap_per_hour = float(ch.be.PAIR_CAP_PER_HOUR)

    def _eval_fast(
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
        max_weak_pair_per_hour: float = pair_cap_per_hour,
        window_ns: int = window_ns_default,
        max_hops: int = 3,
        max_edges_per_trace: int = 1000,
    ) -> dict[str, Any]:
        st: dict[str, float] = {}
        t0 = perf_counter() if profile else 0.0

        cv = _prep_graph_c_views(graph)
        qs = np.ascontiguousarray(q_scores, dtype=np.float32)
        ga = np.ascontiguousarray(gamma_real, dtype=np.float32)

        g_src = ga[cv["src"]]
        g_dst = ga[cv["dst"]]
        max_attr = np.maximum(g_src, g_dst) * qs

        cand_mask = (qs >= tau_weak) & (max_attr >= tau_weak)
        cand_eids = np.flatnonzero(cand_mask)
        if cand_eids.size > max_cand_events:
            top_ord = np.argpartition(qs[cand_eids], -max_cand_events)[-max_cand_events:]
            cand_eids = np.sort(cand_eids[top_ord])

        strong_mask = (
            (qs[cand_eids] > tau_strong) & (max_attr[cand_eids] > tau_strong)
            if cand_eids.size > 0
            else np.empty(0, dtype=bool)
        )
        strong_raw = cand_eids[strong_mask] if cand_eids.size > 0 else np.empty(0, dtype=np.int64)
        strong_seeds: list[int] = []
        seen_strong_grp: set[tuple[int, int, int]] = set()
        if strong_raw.size > 0:
            ord_s = strong_raw[np.argsort(-qs[strong_raw], kind="mergesort")]
            src_a = cv["src"]
            dst_a = cv["dst"]
            tf_a = cv["t_first"]
            for e in ord_s.tolist():
                u_e, v_e = int(src_a[e]), int(dst_a[e])
                pk = (u_e, v_e) if u_e <= v_e else (v_e, u_e)
                gkey = (pk[0], pk[1], int(tf_a[e]) // window_ns)
                if gkey in seen_strong_grp:
                    continue
                seen_strong_grp.add(gkey)
                strong_seeds.append(e)
                if len(strong_seeds) >= max_strong_seeds:
                    break
        if profile:
            st["cand_strong"] = perf_counter() - t0
            t0 = perf_counter()

        # 1. C++ weak-pair discovery
        p_e1, p_e2, _p_hops, p_sc = fast_find_weak_pairs(
            graph, cand_eids, qs, window_ns=window_ns, max_hops=max_hops,
        )
        if profile:
            st["weak_pairs"] = perf_counter() - t0
            t0 = perf_counter()

        max_pairs = max(10, int(round(max_weak_pair_per_hour * max(split_hours, 1.0))))
        selected_pairs: list[tuple[int, int]] = []
        if p_e1.size > 0:
            src_a = cv["src"]
            dst_a = cv["dst"]
            seen_pair_sig: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            for e1_i, e2_i, ps_v in zip(p_e1.tolist(), p_e2.tolist(), p_sc.tolist()):
                if ps_v < tau_pair:
                    break  # sorted descending by pair_score!
                u1, v1 = int(src_a[e1_i]), int(dst_a[e1_i])
                p1 = (u1, v1) if u1 <= v1 else (v1, u1)
                u2, v2 = int(src_a[e2_i]), int(dst_a[e2_i])
                p2 = (u2, v2) if u2 <= v2 else (v2, u2)
                sig = (p1, p2) if p1 <= p2 else (p2, p1)
                if sig in seen_pair_sig:
                    continue
                seen_pair_sig.add(sig)
                selected_pairs.append((e1_i, e2_i))
                if len(selected_pairs) >= max_pairs:
                    break

        # 2. C++ batch local directed trace
        n_tasks = len(strong_seeds) + len(selected_pairs)
        all_traces: list[dict[str, Any]] = []
        if n_tasks > 0:
            seed_ptr_l = [0]
            seed_flat_l: list[int] = []
            for e in strong_seeds:
                seed_flat_l.append(e)
                seed_ptr_l.append(len(seed_flat_l))
            for e1_i, e2_i in selected_pairs:
                seed_flat_l.append(e1_i)
                seed_flat_l.append(e2_i)
                seed_ptr_l.append(len(seed_flat_l))
            seed_ptr_a = np.asarray(seed_ptr_l, dtype=np.int32)
            seed_flat_a = np.asarray(seed_flat_l, dtype=np.int32)

            ht = lib.fast_trace_local_directed_batch(
                int(graph.num_nodes), int(graph.num_edges),
                cv["src"].ctypes.data, cv["dst"].ctypes.data,
                cv["t_first"].ctypes.data, cv["t_last"].ctypes.data,
                cv["node_deg_dense"].ctypes.data,
                cv["is_hub"].ctypes.data, cv["is_passive_hub"].ctypes.data, cv["is_high_deg_subject"].ctypes.data,
                cv["out_ptr"].ctypes.data, cv["out_eid"].ctypes.data, cv["out_dst"].ctypes.data,
                cv["out_rel"].ctypes.data, cv["out_t_first"].ctypes.data, cv["out_t_last"].ctypes.data,
                cv["in_ptr"].ctypes.data, cv["in_eid"].ctypes.data, cv["in_src"].ctypes.data,
                cv["in_rel"].ctypes.data, cv["in_t_first"].ctypes.data, cv["in_t_last"].ctypes.data,
                qs.ctypes.data, float(tau_weak),
                int(window_ns), int(max_hops), int(max_edges_per_trace),
                int(graph.interval_max_span_ns), int(bool(graph.use_interval)),
                int(graph.hub_mode == "adaptive_passive"), int(graph.top_k_subject_fanout),
                int(n_tasks), seed_ptr_a.ctypes.data, seed_flat_a.ctypes.data,
            )
            try:
                tot_e = int(lib.traces_total_eids(ht))
                out_ptr_t = np.empty(n_tasks + 1, dtype=np.int32)
                out_eids_t = np.empty(tot_e, dtype=np.int32)
                lib.traces_copy(ht, out_ptr_t.ctypes.data, out_eids_t.ctypes.data)
            finally:
                lib.traces_free(ht)

            tf_a = cv["t_first"]
            ti = 0
            for e in strong_seeds:
                a0, a1 = int(out_ptr_t[ti]), int(out_ptr_t[ti + 1])
                all_traces.append({
                    "seed_eids": [e], "kind": "strong",
                    "t_center": int(tf_a[e]), "edges": out_eids_t[a0:a1].tolist(),
                })
                ti += 1
            for e1_i, e2_i in selected_pairs:
                a0, a1 = int(out_ptr_t[ti]), int(out_ptr_t[ti + 1])
                all_traces.append({
                    "seed_eids": [e1_i, e2_i], "kind": "weak_pair",
                    "t_center": (int(tf_a[e1_i]) + int(tf_a[e2_i])) // 2,
                    "edges": out_eids_t[a0:a1].tolist(),
                })
                ti += 1
        if profile:
            st["trace"] = perf_counter() - t0
            t0 = perf_counter()

        # 3. Region merge (identical to ch3_trans_backend)
        regions = ch._merge_traces_into_regions(graph, all_traces, qs, tau_weak, ga, window_ns=window_ns)
        if profile:
            st["merge"] = perf_counter() - t0
            t0 = perf_counter()

        # 4. C++ M1b_CrossStage_Hard corroboration per region
        un_c = np.ascontiguousarray(un)
        un_stride = int(un_c.dtype.itemsize)
        best: dict[int, dict[str, Any]] = {}
        ranks: dict[int, tuple[Any, ...]] = {}
        pool: dict[int, int] = {}

        src_a = cv["src"]
        dst_a = cv["dst"]
        for reg_eids in regions:
            if not reg_eids:
                continue
            nom = ch._extract_region_terminals(graph, reg_eids, qs, tau_weak, ga)
            reg_arr = np.asarray(reg_eids, dtype=np.int32)
            if nom:
                tn_a = np.fromiter(nom.keys(), dtype=np.int32, count=len(nom))
                te_a = np.fromiter(nom.values(), dtype=np.int32, count=len(nom))
            else:
                tn_a = np.empty(0, dtype=np.int32)
                te_a = np.empty(0, dtype=np.int32)

            hc = lib.fast_compute_m1b_corroboration(
                int(graph.num_nodes),
                cv["src"].ctypes.data, cv["dst"].ctypes.data,
                cv["t_first"].ctypes.data, cv["t_last"].ctypes.data,
                cv["rel"].ctypes.data, cv["rel_group"].ctypes.data, cv["edge_stage"].ctypes.data,
                cv["edge_actor"].ctypes.data, cv["edge_peer"].ctypes.data,
                cv["node_types"].ctypes.data, cv["node_role_id"].ctypes.data, cv["node_cat_id"].ctypes.data,
                cv["is_hub"].ctypes.data, ga.ctypes.data, qs.ctypes.data,
                un_c.ctypes.data, int(un_stride),
                int(bool(graph.use_interval)), float(tau_weak),
                int(window_ns), 3, 3, 0.85,
                int(reg_arr.size), reg_arr.ctypes.data,
                int(tn_a.size), tn_a.ctypes.data, te_a.ctypes.data,
            )
            cm: dict[int, dict[str, Any]] = {}
            try:
                mc = int(lib.corrob_size(hc))
                if mc > 0:
                    c_nids = np.empty(mc, dtype=np.int32)
                    c_vals = np.empty(mc, dtype=np.float64)
                    c_term = np.empty(mc, dtype=np.int8)
                    c_top = np.empty((mc, 3), dtype=np.int32)
                    c_ntop = np.empty(mc, dtype=np.int32)
                    lib.corrob_copy(
                        hc, c_nids.ctypes.data, c_vals.ctypes.data,
                        c_term.ctypes.data, c_top.ctypes.data, c_ntop.ctypes.data,
                    )
                    for idx_c in range(mc):
                        nid_i = int(c_nids[idx_c])
                        nt = int(c_ntop[idx_c])
                        teids = [int(c_top[idx_c, j]) for j in range(nt)]
                        r_obj = {
                            "corrob": float(c_vals[idx_c]),
                            "is_terminal": bool(c_term[idx_c]),
                            "top_eid": teids[0],
                            "top_eids": teids,
                        }
                        cm[nid_i] = r_obj
                        prev = best.get(nid_i)
                        if prev is None or r_obj["corrob"] > prev["corrob"] or (
                            r_obj["corrob"] == prev["corrob"]
                            and ch._tie_edge(graph, r_obj["top_eid"], un_c) < ch._tie_edge(graph, prev["top_eid"], un_c)
                        ):
                            best[nid_i] = r_obj
            finally:
                lib.corrob_free(hc)

            for e in reg_eids:
                qv_e = float(qs[e])
                if qv_e < tau_weak:
                    continue
                for n_i in (int(src_a[e]), int(dst_a[e])):
                    if n_i not in nom or qv_e != float(qs[nom[n_i]]):
                        continue
                    r = cm.get(n_i)
                    strength = r["corrob"] if r else 0.0
                    k = (-strength, -qv_e if not strength else 0.0, *ch._tie_edge(graph, e, un_c))
                    if n_i not in ranks or k < ranks[n_i]:
                        ranks[n_i] = k
                        pool[n_i] = int(e)
        if profile:
            st["corrob"] = perf_counter() - t0
            t0 = perf_counter()

        # 5. Single attribution + D1 & Propagated Co-Source Damping
        n_u = int(uniq_nodes.size)
        max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
        np.maximum.at(max_node_q, src_a, g_src * qs)
        np.maximum.at(max_node_q, dst_a, g_dst * qs)
        single_attr = max_node_q[uniq_nodes].astype(np.float64)

        nid_to_pos = np.full(graph.num_nodes, -1, dtype=np.int32)
        nid_to_pos[uniq_nodes] = np.arange(n_u, dtype=np.int32)
        corrob_arr = np.zeros(n_u, dtype=np.float64)
        for nid, r in best.items():
            sc_v = float(r["corrob"])
            if sc_v > 0.0:
                pos = int(nid_to_pos[nid])
                if pos >= 0:
                    corrob_arr[pos] = sc_v

        edges_d1 = {n_i: e for n_i, e in pool.items() if n_i not in best or -ranks[n_i][0] == best[n_i]["corrob"]}
        keys_d1 = {n_i: ch._coorigin_key(graph, n_i, e) for n_i, e in edges_d1.items()}
        cnt_d1 = Counter(keys_d1.values())
        ms_d1 = {n_i: cnt_d1[k] for n_i, k in keys_d1.items() if cnt_d1[k] > 1}

        prop_keys: dict[int, tuple[Any, ...]] = {}
        nt_a = cv["node_types"]
        ea_a = cv["edge_actor"]
        tf_a = cv["t_first"]
        nc_a = cv["node_cat_id"]
        for n_i, r in best.items():
            if int(nt_a[n_i]) == 0 or n_i in edges_d1:
                continue
            for cand_eid in r["top_eids"]:
                act_n = int(ea_a[cand_eid])
                if int(nt_a[act_n]) == 0:
                    prop_keys[n_i] = (act_n, int(tf_a[cand_eid]) // window_ns, "m1b_prop", int(nc_a[n_i]))
                    break
        cnt_prop = Counter(prop_keys.values())
        ms_prop_gt1 = {n_i: cnt_prop[k] for n_i, k in prop_keys.items() if cnt_prop[k] > 1}

        co_c = corrob_arr.copy()
        if ms_d1:
            p = np.searchsorted(uniq_nodes, list(ms_d1.keys()))
            co_c[p] /= np.sqrt(np.asarray(list(ms_d1.values()), dtype=np.float64))
        if ms_prop_gt1:
            p = np.searchsorted(uniq_nodes, list(ms_prop_gt1.keys()))
            co_c[p] /= np.sqrt(np.asarray(list(ms_prop_gt1.values()), dtype=np.float64))

        if profile:
            st["d1_damp"] = perf_counter() - t0
        out = {
            "regions": regions,
            "best": best,
            "co_c": co_c,
            "single_attr": single_attr,
            "edges_d1": edges_d1,
            "prop_keys": prop_keys,
        }
        if profile:
            out["sub_timings"] = st
        return out

    return _eval_fast
