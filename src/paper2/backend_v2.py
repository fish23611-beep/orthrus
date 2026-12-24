"""Paper 2 Stage 3 v2 generic backend:
1. EVT_Quantile_POT: Fixed high-quantile anchor (p0=0.999, min_tail=50) smooth POT calibration
   eliminating sample-maximum fold-to-full coordinate drift across OSes.
2. PROC_Bridge: Deterministic 1-hop EVENT_FORK / EVENT_CLONE causal conduction bridge between
   non-Hub subjects that EACH possess their own high-score anomalous edges (q >= tau_weak),
   with strict FP red lines (low-q PROC edges NEVER score as evidence groups, NEVER satisfy
   M1b cross-stage corroboration, and NEVER upgrade benign non-terminal processes to alerts).
3. Dual-granularity evaluation: standard Node-level + Subject-level + Incident/Component-level
   + exact N-way cross-attack PC-DSF verification.

Zero dataset-specific rules or hardcoding; read-only reuse of frozen `paper2.backend`.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
import heapq
import math
from time import perf_counter
from typing import Any

import numpy as np

from paper2.backend import (
    EmpiricalTailCalibrator,
    FP_BUDGETS,
    IntervalTemporalGraph,
    PAIR_CAP_PER_HOUR,
    R_PAIR_DEV,
    R_WEAK_PRIMARY,
    WINDOW_NS_DEFAULT,
    _extract_region_terminals,
    _merge_traces_into_regions,
    compute_m1b_corroboration,
    eval_node_predictions,
    eval_split_m1b,
    familiarity_edge_score,
    oracle_tp_at_fp,
    split_val_balanced_diurnal_blocks,
)

# Deterministic process-spawn relations across Linux (CLONE=9) & FreeBSD (FORK=10)
PROC_SPAWN_RELS = (9, 10)


# =============================================================================
# Revision 1: Standard EVT Fixed-Quantile Anchor POT Calibrator
# =============================================================================


class QuantilePOTCalibrator:
    """Standard EVT fixed-quantile anchor POT calibrator.

    - Fits strictly on `dev_scores` (fit fold or full benign VAL).
    - Anchor `u = Q_{p0}(dev_scores)`, lowered if fewer than `min_tail` samples strictly exceed `u`.
    - For `a <= u`: `-log10((n_ge(a) + 1) / (n + 1))` (empirical survival).
    - For `a > u`: `-log10(1 - p_hat_u) + (a - u) / (sigma * ln(10))`, where
      `1 - p_hat_u = (n_gt_u + 1) / (n + 1)` ensures exact monotonic continuity at `u`,
      and `sigma = max(mean(a_dev[a_dev > u] - u), eps)`.
    """

    def __init__(self, p0: float = 0.999, min_tail: int = 50, eps: float = 1e-3) -> None:
        self.p0 = float(p0)
        self.min_tail = int(min_tail)
        self.eps = float(eps)

        self.sorted_dev_: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_dev_: int = 0
        self.max_dev_: float = 0.0
        self.q_max_dev_: float = 0.0
        self.u_anchor_: float = 0.0
        self.n_tail_: int = 0
        self.p_tail_u_: float = 1.0
        self.q_u_: float = 0.0
        self.sigma_tail_: float = 1.0

    def fit(self, dev_scores: np.ndarray) -> "QuantilePOTCalibrator":
        arr = np.sort(np.asarray(dev_scores, dtype=np.float64))
        n = int(arr.size)
        self.sorted_dev_ = arr
        self.n_dev_ = n
        self.max_dev_ = float(arr[-1])
        self.q_max_dev_ = float(math.log10(n + 1.0))

        u = float(np.quantile(arr, self.p0))
        tail_exc = arr[arr > u] - u
        if tail_exc.size < self.min_tail and n > self.min_tail:
            u_cand = float(arr[n - 1 - self.min_tail])
            if u_cand < u:
                u = u_cand
                tail_exc = arr[arr > u] - u
            if tail_exc.size < self.min_tail:
                pos = int(np.searchsorted(arr, u, side="left"))
                if pos > 0:
                    u = float(arr[pos - 1])
                    tail_exc = arr[arr > u] - u

        n_gt = int(tail_exc.size)
        self.u_anchor_ = u
        self.n_tail_ = n_gt
        self.p_tail_u_ = float(n_gt + 1.0) / float(n + 1.0)
        self.q_u_ = float(-math.log10(self.p_tail_u_))
        mean_exc = float(np.mean(tail_exc)) if n_gt > 0 else float(np.std(arr))
        self.sigma_tail_ = max(mean_exc, self.eps)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        sc = np.asarray(scores, dtype=np.float64)
        idx = np.searchsorted(self.sorted_dev_, sc, side="left")
        n_ge = (self.n_dev_ - idx).astype(np.float64)
        p_emp = (n_ge + 1.0) / (self.n_dev_ + 1.0)
        q = -np.log10(p_emp)
        above = sc > self.u_anchor_
        if np.any(above):
            q[above] = self.q_u_ + (sc[above] - self.u_anchor_) / (self.sigma_tail_ * math.log(10.0))
        return q.astype(np.float32)

    def hourly_threshold_on_q(
        self, dev_q: np.ndarray, dev_hours: float, rate_per_hour: float, k_min: int = 10
    ) -> tuple[float, int]:
        n = int(dev_q.size)
        k = max(int(k_min), min(n - 1, int(round(float(rate_per_hour) * max(float(dev_hours), 1e-6)))))
        thr = float(np.partition(dev_q, n - k)[n - k])
        return thr, k


# =============================================================================
# Revision 2: Deterministic PROC Bridge Helpers (FORK / CLONE 1-hop conduction)
# =============================================================================


def _is_proc_spawn_rel(r: int) -> bool:
    return r == 9 or r == 10


def _build_weak_by_actor_index(
    graph: IntervalTemporalGraph,
    weak_eids: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
) -> dict[int, tuple[list[int], list[int], list[int], float]]:
    """Index weak anomalous edges (q >= tau_weak and subject-attributed) by acting subject node."""
    w_sorted = weak_eids[np.argsort(graph.t_first[weak_eids], kind="mergesort")]
    by_actor: dict[int, tuple[list[int], list[int], list[int], float]] = {}
    for e in w_sorted.tolist():
        qv = float(q_scores[e])
        if qv < tau_weak:
            continue
        # Only genuine non-PROC anomalous edges anchor subject-level PROC bridging
        if _is_proc_spawn_rel(int(graph.rel[e])):
            continue
        act = int(graph.edge_actor[e])
        if int(graph.node_types[act]) != 0 or graph.is_hub[act]:
            continue
        if float(graph.node_gamma[act]) * qv < tau_weak:
            continue
        tf = int(graph.t_first[e])
        tl = int(graph.t_last[e])
        rec = by_actor.get(act)
        if rec is None:
            by_actor[act] = ([tf], [tl], [e], qv)
        else:
            rec[0].append(tf)
            rec[1].append(tl)
            rec[2].append(e)
            if qv > rec[3]:
                by_actor[act] = (rec[0], rec[1], rec[2], qv)
    return by_actor


def find_directed_weak_pairs_v2(
    graph: IntervalTemporalGraph,
    weak_eids: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    *,
    enable_proc_bridge: bool = False,
    max_proc_fanout: int = 16,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_hops: int = 3,
    max_bfs_edges: int = 300,
) -> list[dict[str, Any]]:
    """v1 weak-pair discovery + optional 1-hop deterministic PROC bridge between anomalous subjects."""
    base_pairs = graph.find_directed_weak_pairs(
        weak_eids, q_scores, window_ns=window_ns, max_hops=max_hops, max_bfs_edges=max_bfs_edges
    )
    if (not enable_proc_bridge) or weak_eids.size < 2:
        return base_pairs

    best_pair_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for p in base_pairs:
        e1, e2 = int(p["e1"]), int(p["e2"])
        pk = (e1, e2) if e1 < e2 else (e2, e1)
        best_pair_by_key[pk] = p

    weak_by_actor = _build_weak_by_actor_index(graph, weak_eids, q_scores, tau_weak)
    if len(weak_by_actor) < 2:
        return base_pairs

    # For each anomalous non-Hub parent subject p, look at outgoing FORK/CLONE edges p -> c
    # where c is ALSO a non-Hub anomalous subject in weak_by_actor (capped by max_proc_fanout).
    for p_node, (p_tfs, p_tls, p_eids, _p_maxq) in weak_by_actor.items():
        p0 = int(graph.out_ptr[p_node])
        p1 = int(graph.out_ptr[p_node + 1])
        if p0 >= p1:
            continue
        p_t_min = p_tfs[0] - window_ns
        p_t_max = max(p_tls) + window_ns

        # Find candidate child subjects linked via time-legal FORK/CLONE
        child_bridges: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # c -> [(tf_p, tl_p, eid_p)]
        eids_sl = graph.out_eid[p0:p1]
        dsts_sl = graph.out_dst[p0:p1]
        rels_sl = graph.out_rel[p0:p1]
        tfs_sl = graph.out_t_first[p0:p1]
        tls_sl = graph.out_t_last[p0:p1]

        for eid_p, c_node, rel_p, tf_p, tl_p in zip(
            eids_sl.tolist(), dsts_sl.tolist(), rels_sl.tolist(), tfs_sl.tolist(), tls_sl.tolist()
        ):
            if not _is_proc_spawn_rel(rel_p):
                continue
            if c_node == p_node or c_node not in weak_by_actor:
                continue
            if tl_p < p_t_min or tf_p > p_t_max:
                continue
            child_bridges[c_node].append((tf_p, tl_p, eid_p))

        if not child_bridges:
            continue

        # Cap fanout to max_proc_fanout highest-scoring anomalous children
        ranked_children = sorted(
            child_bridges.items(),
            key=lambda kv: (-weak_by_actor[kv[0]][3], kv[1][0][0], kv[0]),
        )[: int(max_proc_fanout)]

        for c_node, p_edges in ranked_children:
            c_tfs, c_tls, c_eids, _c_maxq = weak_by_actor[c_node]
            # Evaluate causally valid (e1 on parent, e_proc p->c, e2 on child) triples
            for tf_p, tl_p, eid_p in p_edges:
                # Child actions must occur after or overlapping fork within window_ns
                c_lo = bisect_left(c_tfs, tf_p - graph.interval_max_span_ns if graph.use_interval else tf_p)
                c_hi = bisect_right(c_tfs, tl_p + window_ns)
                valid_c = [
                    j for j in range(c_lo, c_hi)
                    if (c_tls[j] >= tf_p if graph.use_interval else c_tfs[j] >= tf_p)
                ]
                if not valid_c:
                    continue

                # Parent actions within window_ns around fork
                p_lo = bisect_left(p_tfs, tf_p - window_ns - (graph.interval_max_span_ns if graph.use_interval else 0))
                p_hi = bisect_right(p_tfs, tl_p + window_ns)
                valid_p = [
                    i for i in range(p_lo, p_hi)
                    if p_tls[i] >= tf_p - window_ns and p_tfs[i] <= tl_p + window_ns
                ]
                if not valid_p:
                    continue

                # Keep top-4 parent & top-4 child weak edges to stay O(1)
                valid_p.sort(key=lambda i: -float(q_scores[p_eids[i]]))
                valid_c.sort(key=lambda j: -float(q_scores[c_eids[j]]))
                for i in valid_p[:4]:
                    e1 = p_eids[i]
                    t1 = p_tfs[i]
                    q1 = float(q_scores[e1])
                    pk1 = graph.edge_pair_key(e1)
                    ck1 = graph.edge_coarse_key(e1)
                    for j in valid_c[:4]:
                        e2 = c_eids[j]
                        if e2 == e1:
                            continue
                        t2 = c_tfs[j]
                        if abs(t2 - t1) > window_ns:
                            continue
                        if graph.edge_pair_key(e2) == pk1 or graph.edge_coarse_key(e2) == ck1:
                            continue
                        # Cross-stage complementarity for PROC-bridged pairs (e.g., parent NET <-> child EXEC/FILE_OUT)
                        if int(graph.edge_stage[e1]) == int(graph.edge_stage[e2]):
                            continue
                        q2 = float(q_scores[e2])
                        pscore = min(q1, q2) + 0.5 * max(q1, q2) - 0.15  # 1-hop PROC bridge
                        pkey = (e1, e2) if e1 < e2 else (e2, e1)
                        prev = best_pair_by_key.get(pkey)
                        if prev is None or pscore > prev["pair_score"]:
                            best_pair_by_key[pkey] = {
                                "e1": e1,
                                "e2": e2,
                                "hops": 1,
                                "dt_sec": round(abs(t2 - t1) / 1e9, 3),
                                "q1": q1,
                                "q2": q2,
                                "pair_score": pscore,
                                "proc_bridge_eid": eid_p,
                            }

    return sorted(best_pair_by_key.values(), key=lambda r: (-r["pair_score"], r["hops"], r["e1"], r["e2"]))


def trace_local_directed_v2(
    graph: IntervalTemporalGraph,
    seed_eids: list[int],
    q_scores: np.ndarray,
    tau_weak: float,
    weak_by_actor: dict[int, tuple[list[int], list[int], list[int], float]] | None,
    *,
    enable_proc_bridge: bool = False,
    max_proc_fanout: int = 16,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_hops: int = 3,
    max_edges: int = 1000,
    extra_bridge_eids: list[int] | None = None,
) -> list[int]:
    """v1 local directed trace + optional bounded 1-hop PROC conduction between anomalous subjects."""
    base_edges = graph.trace_local_directed(
        seed_eids, q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges
    )
    if (not enable_proc_bridge) or (not base_edges) or (weak_by_actor is None):
        return base_edges

    collected: set[int] = set(base_edges)
    if extra_bridge_eids:
        for be in extra_bridge_eids:
            if be >= 0:
                collected.add(int(be))

    t_min_seed = min(int(graph.t_first[e]) for e in seed_eids)
    t_max_seed = max(int(graph.t_last[e]) for e in seed_eids)
    t_lo_global = t_min_seed - window_ns
    t_hi_global = t_max_seed + window_ns

    # Identify non-Hub subjects that ALREADY entered the trace via a high-score anomalous edge (q >= tau_weak)
    cand_subj_bounds: dict[int, tuple[int, int]] = {}
    for eid in base_edges:
        qv = float(q_scores[eid])
        if qv < tau_weak or _is_proc_spawn_rel(int(graph.rel[eid])):
            continue
        act = int(graph.edge_actor[eid])
        if int(graph.node_types[act]) != 0 or graph.is_hub[act]:
            continue
        if float(graph.node_gamma[act]) * qv < tau_weak:
            continue
        tf = int(graph.t_first[eid])
        tl = int(graph.t_last[eid])
        prev = cand_subj_bounds.get(act)
        cand_subj_bounds[act] = (tf, tl) if prev is None else (min(prev[0], tf), max(prev[1], tl))

    if not cand_subj_bounds:
        return sorted(collected, key=lambda e: (int(graph.t_first[e]), e))

    # Bounded 1-hop PROC conduction (forward parent->child AND backward child->parent)
    # ONLY bridging to non-Hub peer subjects that ALSO possess time-legal anomalous edges (q >= tau_weak)!
    bridged_extra_limit = max_edges + 256
    for w, (w_tlo, w_thi) in sorted(cand_subj_bounds.items()):
        if len(collected) >= bridged_extra_limit:
            break
        peer_candidates: list[tuple[float, int, int, int, int]] = []  # (-peer_max_q, tf_p, tl_p, peer_nid, proc_eid)

        # Forward: w -> child (FORK/CLONE)
        p0 = int(graph.out_ptr[w])
        p1 = int(graph.out_ptr[w + 1])
        if p0 < p1:
            for eid_p, c_node, rel_p, tf_p, tl_p in zip(
                graph.out_eid[p0:p1].tolist(),
                graph.out_dst[p0:p1].tolist(),
                graph.out_rel[p0:p1].tolist(),
                graph.out_t_first[p0:p1].tolist(),
                graph.out_t_last[p0:p1].tolist(),
            ):
                if not _is_proc_spawn_rel(rel_p):
                    continue
                if c_node == w or c_node not in weak_by_actor:
                    continue
                if tl_p < max(t_lo_global, w_tlo - window_ns) or tf_p > min(t_hi_global, w_thi + window_ns):
                    continue
                peer_candidates.append((-weak_by_actor[c_node][3], tf_p, tl_p, c_node, eid_p))

        # Backward: parent -> w (FORK/CLONE)
        q0 = int(graph.in_ptr[w])
        q1 = int(graph.in_ptr[w + 1])
        if q0 < q1:
            for eid_p, p_node, rel_p, tf_p, tl_p in zip(
                graph.in_eid[q0:q1].tolist(),
                graph.in_src[q0:q1].tolist(),
                graph.in_rel[q0:q1].tolist(),
                graph.in_t_first[q0:q1].tolist(),
                graph.in_t_last[q0:q1].tolist(),
            ):
                if not _is_proc_spawn_rel(rel_p):
                    continue
                if p_node == w or p_node not in weak_by_actor:
                    continue
                if tl_p < max(t_lo_global, w_tlo - window_ns) or tf_p > min(t_hi_global, w_thi + window_ns):
                    continue
                peer_candidates.append((-weak_by_actor[p_node][3], tf_p, tl_p, p_node, eid_p))

        if not peer_candidates:
            continue

        peer_candidates.sort(key=lambda x: (x[0], x[1], x[3]))
        seen_peers: set[int] = set()
        for _neg_q, tf_p, tl_p, peer_nid, eid_p in peer_candidates:
            if peer_nid in seen_peers:
                continue
            if len(seen_peers) >= int(max_proc_fanout) or len(collected) >= bridged_extra_limit:
                break

            # Verify peer actually has time-legal anomalous edge(s) within window_ns of this PROC edge
            ptfs, ptls, peids, _ = weak_by_actor[peer_nid]
            is_child_peer = int(graph.dst[eid_p]) == peer_nid
            lo_p = bisect_left(
                ptfs,
                (tf_p - (graph.interval_max_span_ns if graph.use_interval else 0))
                if is_child_peer
                else (tf_p - window_ns - (graph.interval_max_span_ns if graph.use_interval else 0)),
            )
            hi_p = bisect_right(ptfs, min(t_hi_global, tl_p + window_ns))
            matched_peer_eids: list[int] = []
            for j in range(lo_p, hi_p):
                if is_child_peer:
                    if (ptls[j] < tf_p) if graph.use_interval else (ptfs[j] < tf_p):
                        continue
                else:
                    if ptls[j] < max(t_lo_global, tf_p - window_ns):
                        continue
                if ptfs[j] > min(t_hi_global, tl_p + window_ns):
                    continue
                matched_peer_eids.append(peids[j])

            if not matched_peer_eids:
                continue

            seen_peers.add(peer_nid)
            collected.add(eid_p)
            # Pull peer's top anomalous edges into the region so peer enters as a genuine terminal
            matched_peer_eids.sort(key=lambda e: (-float(q_scores[e]), int(graph.t_first[e])))
            for pe in matched_peer_eids[: int(max_proc_fanout)]:
                if len(collected) >= bridged_extra_limit:
                    break
                collected.add(pe)

    return sorted(collected, key=lambda e: (int(graph.t_first[e]), e))


def compute_m1b_corroboration_v2(
    graph: IntervalTemporalGraph,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    *,
    enable_proc_bridge: bool = False,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, float]:
    """M1b_CrossStage_Hard corroboration with optional strict 1-hop PROC cross-process conduction.

    Strict FP Red Lines when `enable_proc_bridge=True`:
    1. Low-score PROC edges (`q < tau_weak`) have `edge_base_supp = 0.0` (NEVER scored as evidence,
       NEVER counted as a PROC behavioral stage in `M1b_CrossStage_Hard`).
    2. Non-terminal nodes (`x not in term_nom_edge`, i.e., benign processes with ZERO own anomalous
       edges) NEVER traverse low-q PROC bridge edges and can NEVER be upgraded to alerts by PROC_Bridge.
    3. Only a terminal non-Hub subject `x` (`x in term_nom_edge`) may conduct 1 hop across a time-legal
       PROC edge (`FORK/CLONE`) to a terminal non-Hub parent/child subject `peer` (`peer in term_nom_edge`),
       collecting `peer`'s own time-legal anomalous edges (`q >= tau_weak`) at `dh = 1` (`0.85` decay).
    """
    if not enable_proc_bridge:
        return compute_m1b_corroboration(
            graph,
            reg_eids,
            term_nom_edge,
            q_scores,
            tau_weak,
            window_ns=window_ns,
            max_corrob_hops=max_corrob_hops,
            top_m_groups=top_m_groups,
            hop_decay=hop_decay,
        )

    out: dict[int, float] = {}
    if not reg_eids:
        return out

    fwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    bwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    proc_nbrs: dict[int, list[tuple[int, int, int, bool]]] = defaultdict(list)  # u -> [(tf, tl, peer, is_child)]
    nodes_in_rec: set[int] = set()
    low_q_proc_eids: set[int] = set()

    for eid in reg_eids:
        u, v = int(graph.src[eid]), int(graph.dst[eid])
        if u == v:
            continue
        tf = int(graph.t_first[eid])
        tl = int(graph.t_last[eid])
        fwd[u].append((tf, tl, v, eid))
        bwd[v].append((tf, tl, u, eid))
        nodes_in_rec.add(u)
        nodes_in_rec.add(v)
        if _is_proc_spawn_rel(int(graph.rel[eid])):
            if float(q_scores[eid]) < tau_weak:
                low_q_proc_eids.add(eid)
            proc_nbrs[u].append((tf, tl, v, True))
            proc_nbrs[v].append((tf, tl, u, False))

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
        if is_terminal:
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

        # Forward causal descendants (strictly preserves 100% of v1 traversal; low-q PROC edges
        # have edge_base_supp = 0.0 so they NEVER count as evidence or satisfy M1b stages!)
        f_lo = nom_tf if (is_passive_x and nom_tf is not None and nom_in) else t_anchor_lo
        f_best_t: dict[int, int] = {}
        fq: deque[tuple[int, int, int]] = deque()
        for tf, tl, nxt, eid in fwd.get(x, ()):
            if tl < f_lo or tf > t_anchor_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[nxt]:
                arr = max(f_lo, tf) if use_iv else tf
                pt = f_best_t.get(nxt)
                if pt is None or arr < pt:
                    f_best_t[nxt] = arr
                    fq.append((nxt, arr, 1))
        while fq:
            w, tw, hop = fq.popleft()
            if hop > max_corrob_hops or tw > f_best_t.get(w, tw):
                continue
            for tf, tl, nxt, eid in fwd.get(w, ()):
                if tl < tw or tf > t_anchor_hi:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[nxt]:
                    arr = max(tw, tf) if use_iv else tf
                    pt = f_best_t.get(nxt)
                    if pt is None or arr < pt:
                        f_best_t[nxt] = arr
                        fq.append((nxt, arr, hop + 1))

        # Backward causal ancestors (strictly preserves 100% of v1 traversal)
        b_hi = nom_tl if (is_passive_x and nom_tl is not None and nom_out) else t_anchor_hi
        b_best_t: dict[int, int] = {}
        bq: deque[tuple[int, int, int]] = deque()
        for tf, tl, prv, eid in bwd.get(x, ()):
            if tl < t_anchor_lo or tf > b_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[prv]:
                dep = min(b_hi, tl) if use_iv else tf
                pt = b_best_t.get(prv)
                if pt is None or dep > pt:
                    b_best_t[prv] = dep
                    bq.append((prv, dep, 1))
        while bq:
            w, tw, hop = bq.popleft()
            if hop > max_corrob_hops or tw < b_best_t.get(w, tw):
                continue
            for tf, tl, prv, eid in bwd.get(w, ()):
                if tf > tw or tl < t_anchor_lo:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[prv]:
                    dep = min(tw, tl) if use_iv else tf
                    pt = b_best_t.get(prv)
                    if pt is None or dep > pt:
                        b_best_t[prv] = dep
                        bq.append((prv, dep, hop + 1))

        # 1-hop PROC cross-process conduction ONLY for terminal non-Hub subject x <-> terminal non-Hub peer
        if is_terminal and int(graph.node_types[x]) == 0 and (not graph.is_hub[x]) and x in proc_nbrs:
            for tf_p, tl_p, peer, is_child in proc_nbrs[x]:
                if peer not in term_nom_edge or graph.is_hub[peer]:
                    continue
                if tl_p < t_anchor_lo or tf_p > t_anchor_hi:
                    continue
                # Collect peer's own time-legal high-score incident edges (both inflow & outflow on peer)
                for tf_e, tl_e, _o, eid_e in (*fwd.get(peer, ()), *bwd.get(peer, ())):
                    if edge_base_supp.get(eid_e, 0.0) <= 0.0:
                        continue
                    if is_child:
                        if (tl_e < tf_p) if use_iv else (tf_e < tf_p):
                            continue
                        if tf_e > min(t_anchor_hi, tl_p + window_ns):
                            continue
                    else:
                        if tl_e < max(t_anchor_lo, tf_p - window_ns) or tf_e > min(t_anchor_hi, tl_p + window_ns):
                            continue
                    if 1 < supp_edge_min_hop.get(eid_e, 999):
                        supp_edge_min_hop[eid_e] = 1

        # Also for a terminal passive node x whose nominating edge touches a terminal non-Hub subject w,
        # allow 1-hop PROC conduction from w to its terminal non-Hub parent/child peer at dh = 2.
        if is_terminal and is_passive_x and nom_eid >= 0:
            act_w = int(graph.edge_actor[nom_eid])
            if int(graph.node_types[act_w]) == 0 and (not graph.is_hub[act_w]) and act_w in proc_nbrs:
                for tf_p, tl_p, peer, is_child in proc_nbrs[act_w]:
                    if peer not in term_nom_edge or graph.is_hub[peer]:
                        continue
                    if tl_p < t_anchor_lo or tf_p > t_anchor_hi:
                        continue
                    for tf_e, tl_e, _o, eid_e in (*fwd.get(peer, ()), *bwd.get(peer, ())):
                        if edge_base_supp.get(eid_e, 0.0) <= 0.0:
                            continue
                        if is_child:
                            if (tl_e < tf_p) if use_iv else (tf_e < tf_p):
                                continue
                            if tf_e > min(t_anchor_hi, tl_p + window_ns):
                                continue
                        else:
                            if tl_e < max(t_anchor_lo, tf_p - window_ns) or tf_e > min(t_anchor_hi, tl_p + window_ns):
                                continue
                        if 2 < supp_edge_min_hop.get(eid_e, 999):
                            supp_edge_min_hop[eid_e] = 2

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
            out[x] = gamma_x * (self_q + ext)
        else:
            k_rest = len(c_vals) - 1
            rest = (
                0.25 * (sum(c_vals[1:]) / float(k_rest)) * (1.0 + 0.5 * math.log(float(k_rest)))
                if k_rest > 0
                else 0.0
            )
            out[x] = gamma_x * 0.85 * (c_vals[0] + rest)

    return out


def eval_split_m1b_v2(
    graph: IntervalTemporalGraph,
    uniq_nodes: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    tau_strong: float,
    tau_pair: float,
    split_hours: float,
    *,
    enable_proc_bridge: bool = False,
    max_proc_fanout: int = 16,
    max_cand_events: int = 6000,
    max_strong_seeds: int = 200,
    max_weak_pair_per_hour: float = PAIR_CAP_PER_HOUR,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
    """Stage A tracing + M1b corroboration with optional PROC_Bridge."""
    if not enable_proc_bridge:
        return eval_split_m1b(
            graph,
            uniq_nodes,
            q_scores,
            tau_weak,
            tau_strong,
            tau_pair,
            split_hours,
            max_cand_events=max_cand_events,
            max_strong_seeds=max_strong_seeds,
            max_weak_pair_per_hour=max_weak_pair_per_hour,
            window_ns=window_ns,
            max_hops=max_hops,
            max_edges_per_trace=max_edges_per_trace,
        )

    t0 = perf_counter()
    g_src = graph.node_gamma[graph.src]
    g_dst = graph.node_gamma[graph.dst]
    max_attr = np.maximum(g_src, g_dst) * q_scores

    cand_mask = (q_scores >= tau_weak) & (max_attr >= tau_weak)
    cand_eids = np.flatnonzero(cand_mask)
    if cand_eids.size > max_cand_events:
        top_ord = np.argpartition(q_scores[cand_eids], -max_cand_events)[-max_cand_events:]
        cand_eids = np.sort(cand_eids[top_ord])

    init_cand_nodes: set[int] = set()
    if cand_eids.size > 0:
        s_c = graph.src[cand_eids]
        d_c = graph.dst[cand_eids]
        q_c = q_scores[cand_eids]
        a_s = (graph.node_gamma[s_c] * q_c) >= tau_weak
        a_d = (graph.node_gamma[d_c] * q_c) >= tau_weak
        init_cand_nodes.update(s_c[a_s].tolist())
        init_cand_nodes.update(d_c[a_d].tolist())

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

    weak_by_actor = _build_weak_by_actor_index(graph, cand_eids, q_scores, tau_weak)
    all_pairs = find_directed_weak_pairs_v2(
        graph,
        cand_eids,
        q_scores,
        tau_weak,
        enable_proc_bridge=True,
        max_proc_fanout=max_proc_fanout,
        window_ns=window_ns,
        max_hops=max_hops,
    )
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
        tr_eids = trace_local_directed_v2(
            graph,
            [e],
            q_scores,
            tau_weak,
            weak_by_actor,
            enable_proc_bridge=True,
            max_proc_fanout=max_proc_fanout,
            window_ns=window_ns,
            max_hops=max_hops,
            max_edges=max_edges_per_trace,
        )
        all_traces.append({"seed_eids": [e], "kind": "strong", "t_center": int(graph.t_first[e]), "edges": tr_eids})
    for p in selected_pairs:
        extra_b = [int(p["proc_bridge_eid"])] if "proc_bridge_eid" in p else None
        tr_eids = trace_local_directed_v2(
            graph,
            [p["e1"], p["e2"]],
            q_scores,
            tau_weak,
            weak_by_actor,
            enable_proc_bridge=True,
            max_proc_fanout=max_proc_fanout,
            window_ns=window_ns,
            max_hops=max_hops,
            max_edges=max_edges_per_trace,
            extra_bridge_eids=extra_b,
        )
        t_mid = (int(graph.t_first[p["e1"]]) + int(graph.t_first[p["e2"]])) // 2
        all_traces.append({"seed_eids": [p["e1"], p["e2"]], "kind": "weak_pair", "t_center": t_mid, "edges": tr_eids})

    all_edges: set[int] = set()
    all_nodes: set[int] = set()
    for tr in all_traces:
        for e in tr["edges"]:
            all_edges.add(e)
            all_nodes.add(int(graph.src[e]))
            all_nodes.add(int(graph.dst[e]))

    regions = _merge_traces_into_regions(graph, all_traces, q_scores, tau_weak, window_ns=window_ns)
    node_corrob: dict[int, float] = {}
    for reg_eids in regions:
        term_nom = _extract_region_terminals(graph, reg_eids, q_scores, tau_weak)
        cm = compute_m1b_corroboration_v2(
            graph, reg_eids, term_nom, q_scores, tau_weak, enable_proc_bridge=True, window_ns=window_ns
        )
        for nid, sc in cm.items():
            if sc > node_corrob.get(nid, 0.0):
                node_corrob[nid] = sc

    n_u = int(uniq_nodes.size)
    max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
    np.maximum.at(max_node_q, graph.src, graph.node_gamma[graph.src] * q_scores)
    np.maximum.at(max_node_q, graph.dst, graph.node_gamma[graph.dst] * q_scores)
    single_attr = max_node_q[uniq_nodes].astype(np.float64)

    nid_to_pos = np.full(graph.num_nodes, -1, dtype=np.int32)
    nid_to_pos[uniq_nodes] = np.arange(n_u, dtype=np.int32)
    offset = float(np.max(single_attr)) + 1.0 if n_u > 0 else 1.0

    corrob_arr = np.zeros(n_u, dtype=np.float64)
    corrob_set: set[int] = set()
    for nid, sc in node_corrob.items():
        if sc > 0.0:
            pos = int(nid_to_pos[nid])
            if pos >= 0:
                corrob_arr[pos] = sc
                corrob_set.add(nid)
    cont_arr = np.where(corrob_arr > 0.0, offset + corrob_arr, single_attr)

    return {
        "init_cand_nodes": init_cand_nodes,
        "n_strong_seeds": len(strong_seeds),
        "n_selected_pairs": len(selected_pairs),
        "regions": regions,
        "all_nodes": all_nodes,
        "all_edges": all_edges,
        "single_attr": single_attr,
        "corrob_arr": corrob_arr,
        "cont_arr": cont_arr,
        "corrob_set": corrob_set,
        "node_corrob": node_corrob,
        "stage_a_cpu_sec": round(perf_counter() - t0, 4),
    }


# =============================================================================
# Decoupled PC-DSF with Full N-Way Cross-Attack & Incident Component Metrics
# =============================================================================


def run_decoupled_pcdsf_v2(
    graph: IntervalTemporalGraph,
    regions: list[list[int]],
    alert_nodes: set[int],
    node_scores_map: dict[int, float],
    thr_b: float,
    q_scores: np.ndarray,
    tau_weak: float,
    gt_nodes: set[int],
    scenario_to_nodes: dict[str, set[int]],
    test_days: float,
    *,
    max_path_hops: int = 4,
    max_root_hops: int = 3,
    window_ns: int = WINDOW_NS_DEFAULT,
    lambda_audit: float = 0.25,
    lambda_hub: float = 0.80,
    lambda_gap: float = 0.35,
    lambda_comp: float = 1.20,
) -> dict[str, Any]:
    """Exact Stage B decoupled PC-DSF returning audit compression, N-way cross-merges,
    and Incident/Component-level analyst workload metrics."""
    use_iv = graph.use_interval
    alerted_regions: list[tuple[list[int], set[int]]] = []
    for reg_eids in regions:
        reg_nodes: set[int] = set()
        for e in reg_eids:
            reg_nodes.add(int(graph.src[e]))
            reg_nodes.add(int(graph.dst[e]))
        r_alerts = reg_nodes & alert_nodes
        if r_alerts:
            alerted_regions.append((reg_eids, r_alerts))

    raw_nodes: set[int] = set()
    raw_edges: set[int] = set()
    sf_nodes: set[int] = set()
    sf_edges: set[int] = set()

    path_search_sec = 0.0
    sf_sec = 0.0

    for reg_eids, r_alerts in alerted_regions:
        raw_edges.update(reg_eids)
        for e in reg_eids:
            raw_nodes.add(int(graph.src[e]))
            raw_nodes.add(int(graph.dst[e]))

        t_ps = perf_counter()
        fwd: dict[int, list[tuple[int, int, int, int, float, bool]]] = defaultdict(list)
        bwd: dict[int, list[tuple[int, int, int, int, float, bool]]] = defaultdict(list)
        for eid in reg_eids:
            u, v = int(graph.src[eid]), int(graph.dst[eid])
            if u == v:
                continue
            tf = int(graph.t_first[eid])
            tl = int(graph.t_last[eid])
            is_cand = float(q_scores[eid]) >= tau_weak
            c_e = lambda_audit + (0.0 if is_cand else lambda_gap)
            fwd[u].append((tf, tl, v, eid, c_e, is_cand))
            bwd[v].append((tf, tl, u, eid, c_e, is_cand))
        for u in fwd:
            fwd[u].sort(key=lambda x: x[0])
        for v in bwd:
            bwd[v].sort(key=lambda x: x[0])

        fwd_tf_keys = {u: [x[0] for x in lst] for u, lst in fwd.items()}
        term_t_bounds: dict[int, tuple[int, int]] = {}
        for e in reg_eids:
            tf = int(graph.t_first[e])
            tl = int(graph.t_last[e])
            for w in (int(graph.src[e]), int(graph.dst[e])):
                if w in r_alerts:
                    prev = term_t_bounds.get(w)
                    term_t_bounds[w] = (tf, tl) if prev is None else (min(prev[0], tf), max(prev[1], tl))

        term_set = set(r_alerts)
        denom = max(thr_b, 1.0)
        term_prizes = {w: 3.0 + min(3.0, float(node_scores_map.get(w, denom)) / denom) for w in term_set}
        min_cost_paths: dict[tuple[int, int], tuple[float, list[int]]] = {}

        for src_t in sorted(term_set):
            t_lo_s, t_hi_s = term_t_bounds.get(src_t, (0, 0))
            t_start_lo = t_lo_s - window_ns
            t_end_hi = t_hi_s + window_ns
            pq: list[tuple[float, int, int, int, tuple[int, ...]]] = []
            for tf, tl, v, eid, c_e, _ in fwd.get(src_t, ()):
                if tl < t_start_lo or tf > t_end_hi:
                    continue
                c_step = c_e + (0.0 if v in term_set else lambda_hub * float(graph.node_hub_cost[v]))
                heapq.heappush(pq, (c_step, 1, tf, v, (eid,)))
            best_cs: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
            best_tc: dict[int, tuple[float, list[int]]] = {}
            exp = 0
            while pq and exp < 3000:
                cost, hop, tw, w, peids = heapq.heappop(pq)
                exp += 1
                if any(bc <= cost + 1e-9 and bt <= tw for bc, bt in best_cs[(w, hop)]):
                    continue
                best_cs[(w, hop)].append((cost, tw))
                if w in term_set and w != src_t:
                    prev_b = best_tc.get(w)
                    if prev_b is None or cost < prev_b[0]:
                        best_tc[w] = (cost, list(peids))
                if hop >= max_path_hops or graph.is_hub[w]:
                    continue
                out_l = fwd.get(w)
                if not out_l:
                    continue
                t_cap = min(t_end_hi, int(graph.t_first[peids[0]]) + window_ns)
                lo_s = (tw - graph.interval_max_span_ns) if use_iv else tw
                lo_i = bisect_left(fwd_tf_keys[w], lo_s)
                for j in range(lo_i, len(out_l)):
                    tf, tl, nxt, eid, c_e, _ = out_l[j]
                    if tf > t_cap:
                        break
                    if tl < tw or nxt == src_t or nxt == w:
                        continue
                    if any(int(graph.src[pe]) == nxt or int(graph.dst[pe]) == nxt for pe in peids):
                        continue
                    arr = max(tw, tf) if use_iv else tf
                    dt_f = float(arr - tw) / float(window_ns)
                    c_step = c_e + lambda_gap * dt_f + (0.0 if nxt in term_set else lambda_hub * float(graph.node_hub_cost[nxt]))
                    heapq.heappush(pq, (cost + c_step, hop + 1, arr, nxt, peids + (eid,)))
            for tgt, val in best_tc.items():
                min_cost_paths[(src_t, tgt)] = val

        arbor_units: list[list[int]] = []
        subject_roots = [
            u for u in fwd.keys() if int(graph.node_types[u]) == 0 and (not graph.is_hub[u]) and len(fwd[u]) >= 2
        ]
        for r in subject_roots:
            pq_r: list[tuple[float, int, int, int, tuple[int, ...]]] = []
            for tf, tl, v, eid, c_e, _ in fwd[r]:
                c_step = c_e + (0.0 if v in term_set else lambda_hub * float(graph.node_hub_cost[v]))
                heapq.heappush(pq_r, (c_step, 1, tf, v, (eid,)))
            b_st: dict[tuple[int, int], int] = {}
            reached_t: dict[int, tuple[float, int, int, list[int]]] = {}
            exp_r = 0
            while pq_r and exp_r < 800:
                cost, hop, tw, w, peids = heapq.heappop(pq_r)
                exp_r += 1
                pt = b_st.get((w, hop))
                if pt is not None and pt <= tw:
                    continue
                b_st[(w, hop)] = tw
                if w in term_set and w != r:
                    tf0_e = int(graph.t_first[peids[0]])
                    prev = reached_t.get(w)
                    if prev is None or cost < prev[0]:
                        reached_t[w] = (cost, hop, tf0_e, list(peids))
                if hop >= max_root_hops or graph.is_hub[w]:
                    continue
                out_l = fwd.get(w)
                if not out_l:
                    continue
                t_cap = int(graph.t_first[peids[0]]) + window_ns
                lo_s = (tw - graph.interval_max_span_ns) if use_iv else tw
                lo_i = bisect_left(fwd_tf_keys[w], lo_s)
                for j in range(lo_i, len(out_l)):
                    tf, tl, nxt, eid, c_e, _ = out_l[j]
                    if tf > t_cap:
                        break
                    if tl < tw or nxt == r or nxt == w:
                        continue
                    arr = max(tw, tf) if use_iv else tf
                    dt_f = float(arr - tw) / float(window_ns)
                    c_step = c_e + lambda_gap * dt_f + (0.0 if nxt in term_set else lambda_hub * float(graph.node_hub_cost[nxt]))
                    heapq.heappush(pq_r, (cost + c_step, hop + 1, arr, nxt, peids + (eid,)))
            if len(reached_t) < 2:
                continue
            sorted_rt = sorted(reached_t.items(), key=lambda kv: (kv[1][0], kv[1][1]))
            _t0_node, (_c0, _h0, tf0, p0) = sorted_rt[0]
            for _t_other, (_co, _ho, tfo, po) in sorted_rt[1:]:
                if abs(tf0 - tfo) <= window_ns:
                    comb = sorted(set(p0) | set(po), key=lambda e: (int(graph.t_first[e]), e))
                    arbor_units.append(comb)

        single_anchor_units: list[list[int]] = []
        connected_in_paths: set[int] = set()
        for x, y in min_cost_paths:
            connected_in_paths.add(x)
            connected_in_paths.add(y)
        for comb in arbor_units:
            for e in comb:
                for w in (int(graph.src[e]), int(graph.dst[e])):
                    if w in term_set:
                        connected_in_paths.add(w)
        for t_iso in sorted(term_set - connected_in_paths):
            best_e = -1
            best_q = -1.0
            for _tf, _tl, _v, eid, _ce, _ic in fwd.get(t_iso, ()):
                if float(q_scores[eid]) > best_q:
                    best_q = float(q_scores[eid])
                    best_e = eid
            for _tf, _tl, _u, eid, _ce, _ic in bwd.get(t_iso, ()):
                if float(q_scores[eid]) > best_q:
                    best_q = float(q_scores[eid])
                    best_e = eid
            if best_e >= 0:
                single_anchor_units.append([best_e])

        path_search_sec += perf_counter() - t_ps

        t_sf = perf_counter()
        cand_units: list[dict[str, Any]] = []

        def _add_unit(peids: list[int]) -> None:
            p_nodes: set[int] = set()
            p_ecosts: dict[int, float] = {}
            prev_t = None
            for eid in peids:
                u, v = int(graph.src[eid]), int(graph.dst[eid])
                p_nodes.add(u)
                p_nodes.add(v)
                is_cand = float(q_scores[eid]) >= tau_weak
                ce = lambda_audit + (0.0 if is_cand else lambda_gap)
                te = int(graph.t_first[eid])
                if prev_t is not None and te >= prev_t:
                    ce += lambda_gap * min(1.0, float(te - prev_t) / float(window_ns))
                prev_t = te
                p_ecosts[eid] = ce
            cand_units.append(
                {
                    "edges": peids,
                    "edge_costs": p_ecosts,
                    "nodes": p_nodes,
                    "terms": p_nodes & term_set,
                    "bridges": p_nodes - term_set,
                }
            )

        for _c, peids in min_cost_paths.values():
            _add_unit(peids)
        for comb in arbor_units:
            _add_unit(comb)
        for su in single_anchor_units:
            _add_unit(su)

        f_edges: set[int] = set()
        f_nodes: set[int] = set()
        exp_terms: set[int] = set()
        f_bridges: set[int] = set()
        node_to_comp: dict[int, int] = {}
        next_cid = 0
        used_idx: set[int] = set()

        while cand_units:
            best_gain = 0.0
            best_idx = -1
            best_touched: set[int] = set()
            for idx, cu in enumerate(cand_units):
                if idx in used_idx:
                    continue
                new_t = cu["terms"] - exp_terms
                new_e = [e for e in cu["edges"] if e not in f_edges]
                if not new_t and not new_e:
                    continue
                touched = {node_to_comp[n] for n in cu["nodes"] if n in node_to_comp}
                n_tc = len(touched)
                comp_delta = 1 if n_tc == 0 else -(n_tc - 1)
                prize_gain = sum(term_prizes[z] for z in new_t)
                edge_cost_add = sum(cu["edge_costs"][e] for e in new_e)
                new_b = cu["bridges"] - f_bridges
                bridge_cost_add = sum(lambda_hub * float(graph.node_hub_cost[w]) for w in new_b)
                gain = prize_gain - edge_cost_add - bridge_cost_add - lambda_comp * float(comp_delta)
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    best_idx = idx
                    best_touched = touched
            if best_idx < 0:
                break
            cu = cand_units[best_idx]
            used_idx.add(best_idx)
            f_edges.update(cu["edges"])
            f_nodes.update(cu["nodes"])
            exp_terms.update(cu["terms"])
            f_bridges.update(cu["bridges"])
            if not best_touched:
                cid = next_cid
                next_cid += 1
                for n in cu["nodes"]:
                    node_to_comp[n] = cid
            else:
                keep = min(best_touched)
                if len(best_touched) > 1:
                    for n, cid in list(node_to_comp.items()):
                        if cid in best_touched:
                            node_to_comp[n] = keep
                for n in cu["nodes"]:
                    node_to_comp[n] = keep

        sf_edges.update(f_edges)
        sf_nodes.update(f_nodes)
        sf_sec += perf_counter() - t_sf

    # Connected components on PC-DSF output
    adj: dict[int, set[int]] = defaultdict(set)
    for e in sf_edges:
        u, v = int(graph.src[e]), int(graph.dst[e])
        adj[u].add(v)
        adj[v].add(u)
    seen: set[int] = set()
    comps: list[set[int]] = []
    for n in sf_nodes:
        if n in seen:
            continue
        comp: set[int] = set()
        q = deque([n])
        seen.add(n)
        while q:
            cur = q.popleft()
            comp.add(cur)
            for nb in adj.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(comp)

    # True N-way cross-attack merges & Incident/Component-level workload metrics
    snames = sorted(scenario_to_nodes.keys())
    excl: dict[str, set[int]] = {}
    for s in snames:
        others = set().union(*(scenario_to_nodes[o] for o in snames if o != s)) if len(snames) > 1 else set()
        excl[s] = scenario_to_nodes[s] - others

    nway_cross_merges = 0
    attack_comps = 0
    benign_comps = 0
    covered_scenarios: set[str] = set()
    for c in comps:
        # Does this component contain at least one confirmed GT node (or any GT node in component)?
        if c & gt_nodes:
            attack_comps += 1
            for s in snames:
                if c & scenario_to_nodes[s]:
                    covered_scenarios.add(s)
        else:
            benign_comps += 1
        if len(snames) >= 2:
            hit_excl = [s for s in snames if (c & excl[s])]
            if len(hit_excl) >= 2:
                nway_cross_merges += 1

    alert_gt_total = len(alert_nodes & gt_nodes)
    retained_alert_gt = len(sf_nodes & alert_nodes & gt_nodes)
    raw_e = max(len(raw_edges), 1)

    return {
        "n_alerted_regions": len(alerted_regions),
        "n_alert_nodes_input": len(alert_nodes),
        "n_alert_gt_input": alert_gt_total,
        "LocalTraced_Raw": {
            "total_nodes": len(raw_nodes),
            "audit_edges": len(raw_edges),
        },
        "Decoupled_PCDSF": {
            "total_nodes": len(sf_nodes),
            "retained_alert_nodes": len(sf_nodes & alert_nodes),
            "retained_alert_gt": retained_alert_gt,
            "total_alert_gt": alert_gt_total,
            "confirmed_gt_retention_pct": round(100.0 * retained_alert_gt / max(alert_gt_total, 1), 2)
            if alert_gt_total > 0
            else None,
            "bridge_context_nodes": len(sf_nodes - alert_nodes),
            "audit_edges": len(sf_edges),
            "edge_compression_vs_raw_pct": round(100.0 * (1.0 - len(sf_edges) / raw_e), 2),
            "n_components": len(comps),
            "attack_components": attack_comps,
            "benign_components": benign_comps,
            "benign_components_per_host_day": round(float(benign_comps) / max(float(test_days), 1e-6), 4),
            "covered_scenarios": sorted(covered_scenarios),
            "n_scenarios_covered": len(covered_scenarios),
            "n_scenarios_total": len(snames),
            "cross_attack_merged_components": nway_cross_merges,
            "cpu_ms": round((path_search_sec + sf_sec) * 1000.0, 2),
        },
    }


# =============================================================================
# Unified v2 Backend Pipeline (2x2 Factorial + Sensitivity + Dual-Granularity)
# =============================================================================


def run_paper2_backend_v2_pipeline(
    bundle: dict[str, Any],
    val_lt: np.ndarray,
    test_lt: np.ndarray,
    *,
    use_evt_quantile_pot: bool = True,
    evt_p0: float = 0.999,
    evt_min_tail: int = 50,
    pot_slope_mode: str = "fold_only",  # "fold_only" (strict OOF) or "floor_full" (max(sigma_fold, sigma_full))
    enable_proc_bridge: bool = True,
    max_proc_fanout: int = 16,
    use_interval: bool = True,
    hub_mode: str = "adaptive_passive",
    top_k_subject_fanout: int = 16,
    buffer_ns: int = WINDOW_NS_DEFAULT,
    precomputed_graphs: dict[str, Any] | None = None,
    scenario_to_nodes: dict[str, set[int]] | None = None,
    return_stage_a_arrays: bool = False,
) -> dict[str, Any]:
    """Run Paper 2 v2 backend pipeline (supports V1_Baseline, V2a_EVT_POT, V2b_PROC_Bridge, V2_Full)."""
    assert pot_slope_mode in ("fold_only", "floor_full"), f"Invalid pot_slope_mode={pot_slope_mode!r}"
    t_total0 = perf_counter()

    num_nodes = bundle["num_nodes"]
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_gamma = bundle["node_gamma"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    val_full = bundle["val_full"]
    test = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    test_y_true = bundle["test_y_true"]
    gt_nodes = bundle["gt_nodes"]
    hub_deg_passive = bundle["hub_deg_passive_val"]
    hub_deg_subject = bundle["hub_deg_subject_val"]
    sc_map = scenario_to_nodes if scenario_to_nodes is not None else bundle["attack_to_nodes"]

    if test_y_true is None:
        raise RuntimeError("test_y_true is None. Cannot run evaluation.")

    def _make_cal() -> Any:
        if use_evt_quantile_pot:
            return QuantilePOTCalibrator(p0=evt_p0, min_tail=evt_min_tail)
        return EmpiricalTailCalibrator()

    # 1. Balanced diurnal 2-fold split with 15-min isolation buffer
    t_cal0 = perf_counter()
    fold_pack = split_val_balanced_diurnal_blocks(val_full, val_lt, num_nodes, buffer_ns=buffer_ns)
    f0, f1 = fold_pack["folds"][0], fold_pack["folds"][1]

    g_kwargs = dict(
        use_interval=use_interval,
        hub_mode=hub_mode,
        hub_deg_passive=hub_deg_passive,
        hub_deg_subject=hub_deg_subject,
        top_k_subject_fanout=top_k_subject_fanout,
    )
    if precomputed_graphs is not None:
        g_val_full = precomputed_graphs["g_val_full"]
        g_test = precomputed_graphs["g_test"]
        g_f0 = precomputed_graphs["g_f0"]
        g_f1 = precomputed_graphs["g_f1"]
    else:
        g_val_full = IntervalTemporalGraph(
            val_full, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, bundle["val_deg_dense"], **g_kwargs
        )
        g_test = IntervalTemporalGraph(
            test, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, bundle["test_deg_dense"], **g_kwargs
        )
        g_f0 = IntervalTemporalGraph(
            f0["split"], num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, f0["deg_dense"], **g_kwargs
        )
        g_f1 = IntervalTemporalGraph(
            f1["split"], num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, f1["deg_dense"], **g_kwargs
        )

    a_val_full = familiarity_edge_score(val_lt, val_full["src"], val_full["dst"], node_gamma)
    a_test = familiarity_edge_score(test_lt, test["src"], test["dst"], node_gamma)
    cal_full = _make_cal().fit(a_val_full)

    a_f0 = familiarity_edge_score(f0["lt"], f0["split"]["src"], f0["split"]["dst"], node_gamma)
    a_f1 = familiarity_edge_score(f1["lt"], f1["split"]["src"], f1["split"]["dst"], node_gamma)

    val_nid_to_pos = np.full(num_nodes, -1, dtype=np.int32)
    val_nid_to_pos[val_uniq] = np.arange(val_uniq.size, dtype=np.int32)
    oof_null = np.zeros(val_uniq.size, dtype=np.float64)
    oof_corrob_cnt = 0
    fold_cal_diag: list[dict[str, Any]] = []

    for fname, fit_f, eval_f, g_fit, g_eval, a_fit, a_eval in (
        ("f0->f1", f0, f1, g_f0, g_f1, a_f0, a_f1),
        ("f1->f0", f1, f0, g_f1, g_f0, a_f1, a_f0),
    ):
        cal_f = _make_cal().fit(a_fit)
        sigma_raw = float(cal_f.sigma_tail_)
        if pot_slope_mode == "floor_full":
            cal_f.sigma_tail_ = max(cal_f.sigma_tail_, cal_full.sigma_tail_)
        q_fit = cal_f.transform(a_fit)
        q_eval = cal_f.transform(a_eval)
        tw_f, _ = cal_f.hourly_threshold_on_q(q_fit, fit_f["hours"], R_WEAK_PRIMARY)
        ts_f = float(cal_f.q_max_dev_)
        fit_w = np.flatnonzero(
            (q_fit >= tw_f)
            & (np.maximum(node_gamma[fit_f["split"]["src"]], node_gamma[fit_f["split"]["dst"]]) * q_fit >= tw_f)
        )
        kp_f = max(1, int(round(R_PAIR_DEV * fit_f["hours"])))
        p_crs = find_directed_weak_pairs_v2(
            g_fit, fit_w, q_fit, tw_f, enable_proc_bridge=enable_proc_bridge, max_proc_fanout=max_proc_fanout
        )
        tp_crs = float(p_crs[kp_f - 1]["pair_score"]) if len(p_crs) >= kp_f else 0.0
        ev_crs = eval_split_m1b_v2(
            g_eval,
            eval_f["uniq_nodes"],
            q_eval,
            tw_f,
            ts_f,
            tp_crs,
            eval_f["hours"],
            enable_proc_bridge=enable_proc_bridge,
            max_proc_fanout=max_proc_fanout,
        )
        eval_pos = val_nid_to_pos[eval_f["uniq_nodes"]]
        null_f = np.maximum(ev_crs["corrob_arr"], ev_crs["single_attr"])
        np.maximum.at(oof_null, eval_pos, null_f)
        oof_corrob_cnt += int(np.sum(ev_crs["corrob_arr"] > 0.0))
        fold_cal_diag.append(
            {
                "fold": fname,
                "u_anchor": round(float(getattr(cal_f, "u_anchor_", cal_f.max_dev_)), 5),
                "sigma_raw": round(sigma_raw, 5),
                "sigma_used": round(float(cal_f.sigma_tail_), 5),
                "max_q_eval": round(float(np.max(q_eval)) if q_eval.size else 0.0, 4),
                "max_corrob_eval": round(float(np.max(ev_crs["corrob_arr"])) if ev_crs["corrob_arr"].size else 0.0, 4),
            }
        )

    # Full-VAL q calibrator + weak/strong/pair thresholds (zero TEST access)
    q_val_full = cal_full.transform(a_val_full)
    q_test = cal_full.transform(a_test)
    tau_weak, _ = cal_full.hourly_threshold_on_q(q_val_full, bundle["val_hours"], R_WEAK_PRIMARY)
    tau_strong = float(cal_full.q_max_dev_)
    val_w_full = np.flatnonzero(
        (q_val_full >= tau_weak)
        & (np.maximum(node_gamma[val_full["src"]], node_gamma[val_full["dst"]]) * q_val_full >= tau_weak)
    )
    kp_full = max(1, int(round(R_PAIR_DEV * bundle["val_hours"])))
    val_p = find_directed_weak_pairs_v2(
        g_val_full, val_w_full, q_val_full, tau_weak, enable_proc_bridge=enable_proc_bridge, max_proc_fanout=max_proc_fanout
    )
    tau_pair = float(val_p[kp_full - 1]["pair_score"]) if len(val_p) >= kp_full else 0.0
    cal_sec = round(perf_counter() - t_cal0, 4)

    # Single TEST Stage A pass
    test_stage_a = eval_split_m1b_v2(
        g_test,
        test_uniq,
        q_test,
        tau_weak,
        tau_strong,
        tau_pair,
        bundle["test_hours"],
        enable_proc_bridge=enable_proc_bridge,
        max_proc_fanout=max_proc_fanout,
    )

    # Freeze thresholds for FP_budget = 0, 1, 5
    sorted_null = np.sort(oof_null)[::-1]
    budgets_res: dict[str, Any] = {}
    subject_budgets_res: dict[str, Any] = {}
    alert_sets: dict[int, set[int]] = {}

    init_gt = len(test_stage_a["init_cand_nodes"] & gt_nodes)
    reach_gt = len(test_stage_a["all_nodes"] & gt_nodes)
    corrob_gt = len(test_stage_a["corrob_set"] & gt_nodes)

    subj_mask = node_types[test_uniq] == 0
    yt_subj = test_y_true[subj_mask]
    cont_subj = test_stage_a["cont_arr"][subj_mask]

    for b in FP_BUDGETS:
        thr = float(sorted_null[b]) if sorted_null.size > b else float("inf")
        mask = (test_stage_a["corrob_arr"] > thr) & (test_stage_a["corrob_arr"] > 0.0)
        y_pred = mask.astype(np.int8)
        m = eval_node_predictions(test_y_true, y_pred, test_stage_a["cont_arr"], bundle["test_days"])
        alert_sets[b] = set(test_uniq[y_pred == 1].tolist())
        m.update(
            {
                "fp_budget": b,
                "frozen_thr": round(thr, 6),
                "funnel_init_cand_gt": init_gt,
                "funnel_time_reachable_gt": reach_gt,
                "funnel_corroborated_gt": corrob_gt,
                "funnel_final_tp": int(m["tp"]),
            }
        )
        budgets_res[str(b)] = m

        # Subject-level evaluation (strictly restricted to subject nodes; same frozen threshold!)
        yp_subj = y_pred[subj_mask]
        ms = eval_node_predictions(yt_subj, yp_subj, cont_subj, bundle["test_days"])
        ms["fp_budget"] = b
        ms["n_gt_subjects"] = int(yt_subj.sum())
        ms["n_active_subjects"] = int(subj_mask.sum())
        subject_budgets_res[str(b)] = ms

    oracle_d = oracle_tp_at_fp(test_y_true, test_stage_a["cont_arr"])
    oracle_subj_d = oracle_tp_at_fp(yt_subj, cont_subj) if yt_subj.sum() > 0 else {"0": 0, "1": 0, "5": 0}

    # Stage B Decoupled PC-DSF + Incident/Component metrics on b=0, b=1, b=5
    rec_by_budget: dict[str, Any] = {}
    for b in FP_BUDGETS:
        b_str = str(b)
        rec_by_budget[b_str] = run_decoupled_pcdsf_v2(
            g_test,
            test_stage_a["regions"],
            alert_sets[b],
            test_stage_a["node_corrob"],
            float(budgets_res[b_str]["frozen_thr"]),
            q_test,
            tau_weak,
            gt_nodes,
            sc_map,
            bundle["test_days"],
        )

    out_dict: dict[str, Any] = {
        "config": {
            "use_evt_quantile_pot": use_evt_quantile_pot,
            "evt_p0": evt_p0 if use_evt_quantile_pot else None,
            "evt_min_tail": evt_min_tail if use_evt_quantile_pot else None,
            "pot_slope_mode": pot_slope_mode,
            "enable_proc_bridge": enable_proc_bridge,
            "max_proc_fanout": max_proc_fanout if enable_proc_bridge else None,
            "use_interval": use_interval,
            "hub_mode": hub_mode,
            "hub_deg_passive_val": hub_deg_passive,
            "hub_deg_subject_val": hub_deg_subject,
            "top_k_subject_fanout": top_k_subject_fanout,
        },
        "calibration_diag": {
            "cal_full_u_anchor": round(float(getattr(cal_full, "u_anchor_", cal_full.max_dev_)), 5),
            "cal_full_sigma_tail": round(float(cal_full.sigma_tail_), 5),
            "cal_full_n_tail": int(getattr(cal_full, "n_tail_", 0)),
            "folds": fold_cal_diag,
            "oof_corrob_nodes": oof_corrob_cnt,
        },
        "thresholds": {
            "tau_weak": round(float(tau_weak), 6),
            "tau_strong": round(float(tau_strong), 6),
            "tau_pair": round(float(tau_pair), 6),
        },
        "funnel": {
            "n_strong_seeds": test_stage_a["n_strong_seeds"],
            "n_selected_pairs": test_stage_a["n_selected_pairs"],
            "n_regions": len(test_stage_a["regions"]),
            "traced_nodes": len(test_stage_a["all_nodes"]),
            "traced_edges": len(test_stage_a["all_edges"]),
            "init_cand_gt": init_gt,
            "time_reachable_gt": reach_gt,
            "corroborated_gt": corrob_gt,
        },
        "oracle_tp_at_fp_0_1_5": oracle_d,
        "oracle_subject_tp_at_fp_0_1_5": oracle_subj_d,
        "budgets": budgets_res,
        "subject_budgets": subject_budgets_res,
        "reconstruction_b0": rec_by_budget["0"],
        "reconstruction_b1": rec_by_budget["1"],
        "reconstruction_b5": rec_by_budget["5"],
        "timing_sec": {
            "val_calibration_sec": cal_sec,
            "test_stage_a_trace_corrob_sec": test_stage_a["stage_a_cpu_sec"],
            "test_stage_b_pcdsf_b0_ms": rec_by_budget["0"]["Decoupled_PCDSF"]["cpu_ms"],
            "test_stage_b_pcdsf_b5_ms": rec_by_budget["5"]["Decoupled_PCDSF"]["cpu_ms"],
            "total_backend_cpu_sec": round(perf_counter() - t_total0, 4),
        },
    }
    if return_stage_a_arrays:
        out_dict["_stage_a"] = test_stage_a
        out_dict["_alert_sets"] = alert_sets
        out_dict["_q_test"] = q_test
    return out_dict
