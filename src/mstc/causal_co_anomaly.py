"""Stage 3.5 Controlled Causal Postprocessing & Replay Backend.

Provides two strictly separated evaluation tracks while keeping all frozen Phase 2B
hyperparameters (`hub_deg=200`, `hub_cnt=1000`, `bridge_max_deg=5`, `min_unique_edges=2`,
`min_active_nodes=3`, `window_seconds=900s`, `max_component_span_sec=900s`, `C1f-max`
`alpha=1.05`, `hourly_rate=1.0/hr`) unchanged:

Track (a) — `run_legacy_with_degree_mode`:
    Exact legacy `CoAnomalyDetector` logic with ONLY the degree statistic replaced by:
      - `D0`: full-split undirected unique neighbor degree (bit-identical to legacy).
      - `D1_exact` / `D1_capped`: per-microbatch causal streaming degree from 0 per split.
      - `D2`: TRAIN-frozen degree (unseen nodes = 0), optional comparison.
    VAL thresholds (`tau_ev`, `C1f-max` `tau_high`) are refitted strictly on VAL under the
    corresponding degree rule.

Track (b) — `CausalStreamingCoAnomalyDetector`:
    Full-causal **microbatch causal scoring + finite-horizon expired component settlement**:
      1. Causal `D1` degree (`CappedCausalDegreeTracker`, verified equivalent to `D1_exact`).
      2. Causal-only 1-hop bridging (only using events received up to current microbatch `B_k`,
         NEVER peering into future microbatches).
      3. Causal attributed node-peak (`node_max` accumulated strictly over events with
         `t <= t_close(C)` — NEVER reading future spikes after component closure).
      4. Proven finite-horizon closure watermark:
           `t_close(C) = t_min(C) + max_span_ticks + (window_ticks if enable_causal_bridge else 0)`
         A component settles as soon as a closed microbatch `B_k` has `max_ts(B_k) > t_close(C)`
         (monotone timestamps guarantee NO future event can have `t <= t_close(C)`).
      5. Already-emitted alerts are immutable; `flush_at_end=False` enables exact prefix
         consistency testing without forced prefix-end flushing.
      6. Records per-component settlement & alert timestamps for 3-layer latency accounting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from mstc.causal_degree import (
    CappedCausalDegreeTracker,
    compute_d0_full_split_degrees,
    compute_d1_exact_reference,
    compute_d2_train_frozen_degrees,
    run_d1_capped_stream,
)
from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    apply_asymmetric_attribution,
)


def make_default_phase2b_detector() -> CoAnomalyDetector:
    """Instantiate legacy CoAnomalyDetector with exact frozen Phase 2B DirA YAML parameters."""
    return CoAnomalyDetector(
        beta=1.0,
        window_seconds=900.0,
        max_component_span_sec=900.0,
        time_unit="ns",
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        q_ev=0.9995,
        hub_train_count_threshold=1000,
        hub_degree_threshold=200,
        min_unique_edges=2,
        min_active_nodes=3,
        topk=5,
        use_asym_attr=True,
        use_co_subgraph=True,
        decay_positive_only=True,
        edge_familiarity_damping=True,
        use_template_dedup=True,
        energy_mode="topm_log",
        energy_top_m=2,
        energy_eta=0.25,
        energy_c_max=10,
        enable_causal_bridge=True,
        bridge_max_deg=5,
        bridge_subject_or_unseen_only=True,
        subgraph_gating_mode="val_comp_max_or_win1h_top2",
        peak_anchor_alpha=1.05,
        random_state=0,
    )


def _prepare_event_degree_flags(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    *,
    degree_mode: str,
    batch_size: int = 2048,
    bridge_max_deg: int = 5,
    hub_deg: int = 200,
    train_deg_map: Mapping[int, int] | None = None,
    precomputed_d1_flags: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(src_is_deg_hub, dst_is_deg_hub, src_bridge_deg_ok, dst_bridge_deg_ok)` of shape `[E]`."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    n_ev = int(s.size)

    if precomputed_d1_flags is not None:
        return (
            np.asarray(precomputed_d1_flags["src_is_deg_hub"], dtype=bool),
            np.asarray(precomputed_d1_flags["dst_is_deg_hub"], dtype=bool),
            np.asarray(precomputed_d1_flags["src_bridge_deg_ok"], dtype=bool),
            np.asarray(precomputed_d1_flags["dst_bridge_deg_ok"], dtype=bool),
        )

    if degree_mode == "D0":
        deg_map = compute_d0_full_split_degrees(s, d)
        src_deg = np.fromiter((deg_map.get(int(u), 0) for u in s.tolist()), dtype=np.int64, count=n_ev)
        dst_deg = np.fromiter((deg_map.get(int(v), 0) for v in d.tolist()), dtype=np.int64, count=n_ev)
        return (
            src_deg > hub_deg,
            dst_deg > hub_deg,
            src_deg <= bridge_max_deg,
            dst_deg <= bridge_max_deg,
        )
    if degree_mode == "D2":
        tmap = train_deg_map or {}
        src_deg = np.fromiter((tmap.get(int(u), 0) for u in s.tolist()), dtype=np.int64, count=n_ev)
        dst_deg = np.fromiter((tmap.get(int(v), 0) for v in d.tolist()), dtype=np.int64, count=n_ev)
        return (
            src_deg > hub_deg,
            dst_deg > hub_deg,
            src_deg <= bridge_max_deg,
            dst_deg <= bridge_max_deg,
        )
    if degree_mode == "D1_exact":
        res = compute_d1_exact_reference(
            s, d, t_ns, batch_size=batch_size, bridge_max_deg=bridge_max_deg, hub_deg=hub_deg
        )
        return res.src_is_deg_hub, res.dst_is_deg_hub, res.src_bridge_deg_ok, res.dst_bridge_deg_ok
    if degree_mode == "D1_capped":
        res = run_d1_capped_stream(
            s, d, t_ns, batch_size=batch_size, bridge_max_deg=bridge_max_deg, hub_deg=hub_deg
        )
        return (
            res["src_is_deg_hub"],
            res["dst_is_deg_hub"],
            res["src_bridge_deg_ok"],
            res["dst_bridge_deg_ok"],
        )
    raise ValueError(f"Unsupported degree_mode: {degree_mode!r}")


def _extract_legacy_subgraphs_with_event_deg_flags(
    det: CoAnomalyDetector,
    src: np.ndarray,
    dst: np.ndarray,
    timestamps: np.ndarray,
    event_scores: np.ndarray,
    node_types: np.ndarray,
    node_template_ids: np.ndarray,
    *,
    tau_ev: float,
    uniq_nodes: np.ndarray,
    node_gamma: np.ndarray,
    node_train_counts: np.ndarray,
    src_is_deg_hub: np.ndarray,
    dst_is_deg_hub: np.ndarray,
    src_bridge_deg_ok: np.ndarray,
    dst_bridge_deg_ok: np.ndarray,
) -> dict[str, Any]:
    """Legacy Stage 3 extraction with ONLY per-event degree hub/bridge predicates parameterized.

    When `src_is_deg_hub..dst_bridge_deg_ok` come from `D0`, this reproduces
    `CoAnomalyDetector._extract_micro_subgraphs` bit-for-bit.
    """
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    t = np.asarray(timestamps, dtype=np.int64)
    sc = np.asarray(event_scores, dtype=np.float64)
    if s.size == 0 or uniq_nodes.size == 0:
        return {
            "n_candidate_edges": 0,
            "n_seed_nodes": 0,
            "n_raw_components": 0,
            "direct_bridge_merges": 0,
            "common_neighbor_bridge_merges": 0,
            "span_rejected_merges": 0,
            "subgraphs": [],
            "subgraph_energies": np.empty(0, dtype=np.float64),
        }

    nts = np.asarray(node_types, dtype=np.int64)[uniq_nodes]
    is_train_pub_hub = ((nts == 1) | (nts == 2)) & (node_train_counts > det.hub_train_count_threshold)
    is_subj_or_unseen = (nts == 0) | (node_train_counts == 0)

    # Map per-node static flags to event endpoints
    s_pos = np.searchsorted(uniq_nodes, s)
    d_pos = np.searchsorted(uniq_nodes, d)
    g_src = node_gamma[s_pos]
    g_dst = node_gamma[d_pos]

    ev_hub_src = is_train_pub_hub[s_pos] | src_is_deg_hub
    ev_hub_dst = is_train_pub_hub[d_pos] | dst_is_deg_hub

    ev_br_src = (~ev_hub_src) & src_bridge_deg_ok
    ev_br_dst = (~ev_hub_dst) & dst_bridge_deg_ok
    if det.bridge_subject_or_unseen_only:
        ev_br_src = ev_br_src & is_subj_or_unseen[s_pos]
        ev_br_dst = ev_br_dst & is_subj_or_unseen[d_pos]

    attr_src = apply_asymmetric_attribution(sc, g_src, decay_positive_only=det.decay_positive_only)
    attr_dst = apply_asymmetric_attribution(sc, g_dst, decay_positive_only=det.decay_positive_only)
    max_attr = np.maximum(attr_src, attr_dst)
    if det.edge_familiarity_damping and det.use_asym_attr:
        edge_eff = det._compute_edge_scores(sc, g_src, g_dst)
        cand_mask = (edge_eff > tau_ev) & (max_attr > tau_ev)
    else:
        edge_eff = max_attr
        cand_mask = (sc > tau_ev) & (max_attr > tau_ev)

    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return {
            "n_candidate_edges": 0,
            "n_seed_nodes": 0,
            "n_raw_components": 0,
            "direct_bridge_merges": 0,
            "common_neighbor_bridge_merges": 0,
            "span_rejected_merges": 0,
            "subgraphs": [],
            "subgraph_energies": np.empty(0, dtype=np.float64),
        }

    order = np.argsort(t[cand_idx], kind="mergesort")
    ordered_idx = cand_idx[order]

    c_src = s[ordered_idx]
    c_dst = d[ordered_idx]
    c_t = t[ordered_idx]
    c_sc = sc[ordered_idx]
    c_asrc = attr_src[ordered_idx]
    c_adst = attr_dst[ordered_idx]
    c_eff = edge_eff[ordered_idx]
    hub_src_c = ev_hub_src[ordered_idx]
    hub_dst_c = ev_hub_dst[ordered_idx]

    k_edges = int(ordered_idx.size)
    parent = list(range(k_edges))
    rank = [0] * k_edges
    c_t_list = c_t.tolist()
    comp_tmin = list(c_t_list)
    comp_tmax = list(c_t_list)
    max_span_ticks = det.max_component_span_ticks
    span_rejected = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        new_min = comp_tmin[ra] if comp_tmin[ra] < comp_tmin[rb] else comp_tmin[rb]
        new_max = comp_tmax[ra] if comp_tmax[ra] > comp_tmax[rb] else comp_tmax[rb]
        if max_span_ticks is not None and (new_max - new_min) > max_span_ticks:
            span_rejected[0] += 1
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
            winner = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
            winner = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
            winner = ra
        comp_tmin[winner] = new_min
        comp_tmax[winner] = new_max
        return True

    win_ticks = det.window_ticks
    last_edge: dict[int, tuple[int, int]] = {}
    seed_events_by_node: dict[int, tuple[list[int], list[int]]] = {}

    c_src_list = c_src.tolist()
    c_dst_list = c_dst.tolist()
    c_asrc_list = c_asrc.tolist()
    c_adst_list = c_adst.tolist()
    hub_src_list = hub_src_c.tolist()
    hub_dst_list = hub_dst_c.tolist()

    for i in range(k_edges):
        u = c_src_list[i]
        v = c_dst_list[i]
        ts = c_t_list[i]
        if not hub_src_list[i]:
            prev = last_edge.get(u)
            if prev is not None and (ts - prev[1]) <= win_ticks:
                union(prev[0], i)
            last_edge[u] = (i, ts)
        if v != u and not hub_dst_list[i]:
            prev = last_edge.get(v)
            if prev is not None and (ts - prev[1]) <= win_ticks:
                union(prev[0], i)
            last_edge[v] = (i, ts)
        if c_asrc_list[i] > tau_ev:
            rec_u = seed_events_by_node.get(u)
            if rec_u is None:
                seed_events_by_node[u] = ([ts], [i])
            else:
                rec_u[0].append(ts)
                rec_u[1].append(i)
        if v != u and c_adst_list[i] > tau_ev:
            rec_v = seed_events_by_node.get(v)
            if rec_v is None:
                seed_events_by_node[v] = ([ts], [i])
            else:
                rec_v[0].append(ts)
                rec_v[1].append(i)

    # Legacy bidirectional 1-hop bridging using per-event hub/bridge predicates
    # Replicates co_anomaly_head.py:774-974 bit-for-bit when event flags come from D0.
    direct_merges = 0
    cn_merges = 0
    if det.enable_causal_bridge and k_edges >= 2 and seed_events_by_node:
        from bisect import bisect_left, bisect_right

        n_uniq = uniq_nodes.size
        is_seed_arr = np.zeros(n_uniq, dtype=bool)
        tmin_lut = np.full(n_uniq, np.iinfo(np.int64).max, dtype=np.int64)
        tmax_lut = np.full(n_uniq, np.iinfo(np.int64).min, dtype=np.int64)
        seed_node_ids = np.array(list(seed_events_by_node.keys()), dtype=np.int64)
        seed_pos = np.searchsorted(uniq_nodes, seed_node_ids)
        is_seed_arr[seed_pos] = True
        for nid, pos in zip(seed_node_ids.tolist(), seed_pos.tolist()):
            ts_list = seed_events_by_node[nid][0]
            tmin_lut[pos] = ts_list[0] - win_ticks
            tmax_lut[pos] = ts_list[-1] + win_ticks

        def _matched_seed_edges(nid: int, ev_ts: int) -> list[int]:
            ts_list, e_list = seed_events_by_node[nid]
            lo = bisect_left(ts_list, ev_ts - win_ticks)
            hi = bisect_right(ts_list, ev_ts + win_ticks)
            if lo >= hi:
                return []
            return e_list[lo:hi]

        s_seed_nonhub = is_seed_arr[s_pos] & (~ev_hub_src)
        d_seed_nonhub = is_seed_arr[d_pos] & (~ev_hub_dst)
        non_self = s != d

        # Bridge 2a: Direct link between two distinct non-Hub seed nodes
        m_dir = s_seed_nonhub & d_seed_nonhub & non_self
        if np.any(m_dir):
            di = np.flatnonzero(m_dir)
            dt_arr = t[di]
            sp_d = s_pos[di]
            dp_d = d_pos[di]
            ok = (
                (dt_arr >= tmin_lut[sp_d])
                & (dt_arr <= tmax_lut[sp_d])
                & (dt_arr >= tmin_lut[dp_d])
                & (dt_arr <= tmax_lut[dp_d])
            )
            di = di[ok]
            for ev_i in di.tolist():
                u = int(s[ev_i])
                v = int(d[ev_i])
                ts = int(t[ev_i])
                mu = _matched_seed_edges(u, ts)
                if not mu:
                    continue
                mv = _matched_seed_edges(v, ts)
                if not mv:
                    continue
                anchor_v = mv[0]
                for eu in mu:
                    if union(eu, anchor_v):
                        direct_merges += 1
                anchor_u = mu[0]
                for ev in mv[1:]:
                    if union(anchor_u, ev):
                        direct_merges += 1

        # Bridge 2b: Shared 1-hop eligible bridge neighbor w within <= window
        c1_mask = s_seed_nonhub & ev_br_dst & non_self
        c2_mask = d_seed_nonhub & ev_br_src & non_self
        n1 = int(np.sum(c1_mask))
        n2 = int(np.sum(c2_mask))

        if n1 + n2 > 0:
            if n1 > 0 and n2 > 0:
                seed_arr = np.concatenate((s[c1_mask], d[c2_mask]))
                bridge_arr = np.concatenate((d[c1_mask], s[c2_mask]))
                time_arr = np.concatenate((t[c1_mask], t[c2_mask]))
                sa_pos = np.concatenate((s_pos[c1_mask], d_pos[c2_mask]))
            elif n1 > 0:
                seed_arr = s[c1_mask]
                bridge_arr = d[c1_mask]
                time_arr = t[c1_mask]
                sa_pos = s_pos[c1_mask]
            else:
                seed_arr = d[c2_mask]
                bridge_arr = s[c2_mask]
                time_arr = t[c2_mask]
                sa_pos = d_pos[c2_mask]

            in_win_b = (time_arr >= tmin_lut[sa_pos]) & (time_arr <= tmax_lut[sa_pos])
            if np.any(in_win_b):
                seed_arr = seed_arr[in_win_b]
                bridge_arr = bridge_arr[in_win_b]
                time_arr = time_arr[in_win_b]

                wa_pairs = np.empty(seed_arr.size, dtype=[("w", np.int64), ("a", np.int64)])
                wa_pairs["w"] = bridge_arr
                wa_pairs["a"] = seed_arr
                uniq_wa = np.unique(wa_pairs)
                uw, uc = np.unique(uniq_wa["w"], return_counts=True)
                valid_w = uw[uc >= 2]
                multi_seed_mask = np.isin(bridge_arr, valid_w)

                if np.any(multi_seed_mask):
                    seed_arr = seed_arr[multi_seed_mask]
                    bridge_arr = bridge_arr[multi_seed_mask]
                    time_arr = time_arr[multi_seed_mask]

                    ord_b = np.lexsort((time_arr, bridge_arr))
                    b_sorted = bridge_arr[ord_b].tolist()
                    s_sorted = seed_arr[ord_b].tolist()
                    t_sorted = time_arr[ord_b].tolist()

                    prev_w = -1
                    prev_ts = 0
                    prev_edge = -1
                    for w_cur, a_cur, ts_cur in zip(b_sorted, s_sorted, t_sorted):
                        matched = _matched_seed_edges(a_cur, ts_cur)
                        if not matched:
                            continue
                        cur_edge = matched[0]
                        if len(matched) > 1:
                            for extra_e in matched[1:]:
                                union(cur_edge, extra_e)
                        if w_cur == prev_w:
                            if (ts_cur - prev_ts) <= win_ticks:
                                if union(prev_edge, cur_edge):
                                    cn_merges += 1
                            prev_ts = ts_cur
                            prev_edge = cur_edge
                        else:
                            prev_w = w_cur
                            prev_ts = ts_cur
                            prev_edge = cur_edge

    # Group seed edges by root & compute template-deduped qualifying subgraphs
    comp_edges: dict[int, list[int]] = {}
    for i in range(k_edges):
        r = find(i)
        comp_edges.setdefault(r, []).append(i)

    c_eff_list = c_eff.tolist()
    qualifying: list[dict[str, Any]] = []
    for edge_indices in comp_edges.values():
        node_pair_max_exc: dict[tuple[int, int], float] = {}
        tpl_pair_max_exc: dict[tuple[int, int], float] = {}
        node_max_attr: dict[int, float] = {}
        start_ts = c_t_list[edge_indices[0]]
        end_ts = c_t_list[edge_indices[-1]]
        for ei in edge_indices:
            u = c_src_list[ei]
            v = c_dst_list[ei]
            au = c_asrc_list[ei]
            av = c_adst_list[ei]
            exc = max(0.0, c_eff_list[ei] - tau_ev)
            npair = (u, v) if u <= v else (v, u)
            if exc > node_pair_max_exc.get(npair, -1.0):
                node_pair_max_exc[npair] = exc
            if det.use_template_dedup:
                tu = int(node_template_ids[u])
                tv = int(node_template_ids[v])
                tpair = (tu, tv) if tu <= tv else (tv, tu)
                if exc > tpl_pair_max_exc.get(tpair, -1.0):
                    tpl_pair_max_exc[tpair] = exc
            if au > node_max_attr.get(u, float("-inf")):
                node_max_attr[u] = au
            if av > node_max_attr.get(v, float("-inf")):
                node_max_attr[v] = av

        n_tpl = len(tpl_pair_max_exc) if det.use_template_dedup else len(node_pair_max_exc)
        if n_tpl < det.min_unique_edges:
            continue
        active_nodes = sorted(w for w, val in node_max_attr.items() if val > tau_ev)
        if len(active_nodes) < det.min_active_nodes:
            continue
        excess_pool = list(tpl_pair_max_exc.values()) if det.use_template_dedup else list(node_pair_max_exc.values())
        energy = det._compute_subgraph_energy(excess_pool)
        qualifying.append({
            "energy": float(energy),
            "n_raw_edges": len(edge_indices),
            "n_unique_edges": len(node_pair_max_exc),
            "n_template_edges": n_tpl,
            "n_active_nodes": len(active_nodes),
            "active_nodes": active_nodes,
            "start_ts": int(start_ts),
            "end_ts": int(end_ts),
            "duration_seconds": float(end_ts - start_ts) / float(det.time_scale),
            "node_max_attr_in_comp": {int(w): float(val) for w, val in node_max_attr.items()},
        })

    qualifying.sort(key=lambda r: (-r["energy"], r["active_nodes"][0], r["start_ts"]))
    for sg_id, rec in enumerate(qualifying):
        rec["subgraph_id"] = sg_id

    return {
        "n_candidate_edges": k_edges,
        "n_seed_nodes": len(seed_events_by_node),
        "n_raw_components": len(comp_edges),
        "direct_bridge_merges": direct_merges,
        "common_neighbor_bridge_merges": cn_merges,
        "span_rejected_merges": span_rejected[0],
        "subgraphs": qualifying,
        "subgraph_energies": np.array([r["energy"] for r in qualifying], dtype=np.float64),
    }


def compute_train_template_counts_from_ids(
    tr_src: np.ndarray,
    tr_dst: np.ndarray,
    node_template_ids: np.ndarray,
) -> dict[int, int]:
    """Compute TRAIN template endpoint occurrence counts strictly on `split == 0`."""
    s = np.asarray(tr_src, dtype=np.int64)
    d = np.asarray(tr_dst, dtype=np.int64)
    tids = np.asarray(node_template_ids, dtype=np.int64)
    if s.size == 0:
        return {}
    all_t = np.concatenate([tids[s], tids[d]])
    u_t, cnts = np.unique(all_t, return_counts=True)
    return {int(k): int(c) for k, c in zip(u_t.tolist(), cnts.tolist())}


def compute_gamma_and_train_counts_from_ids(
    uniq_nodes: np.ndarray,
    node_types: np.ndarray,
    node_template_ids: np.ndarray,
    train_tpl_counts: Mapping[int, int],
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to `CoAnomalyDetector.compute_node_gamma_and_train_counts` using integer template IDs."""
    nts = np.asarray(node_types, dtype=np.int64)[uniq_nodes]
    tids = np.asarray(node_template_ids, dtype=np.int64)[uniq_nodes]
    counts = np.fromiter((train_tpl_counts.get(int(t), 0) for t in tids.tolist()), dtype=np.int64, count=uniq_nodes.size)
    gamma = np.ones(uniq_nodes.size, dtype=np.float64)
    passive_seen = ((nts == 1) | (nts == 2)) & (counts > 0)
    if np.any(passive_seen):
        gamma[passive_seen] = 1.0 / (1.0 + float(beta) * np.log1p(counts[passive_seen].astype(np.float64)))
    return gamma, counts


def run_legacy_with_degree_mode(
    *,
    degree_mode: str,
    train_tpl_counts: Mapping[int, int],
    node_types: np.ndarray,
    node_template_ids: np.ndarray,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_t: np.ndarray,
    val_scores: np.ndarray,
    test_src: np.ndarray,
    test_dst: np.ndarray,
    test_t: np.ndarray,
    test_scores: np.ndarray,
    batch_size: int = 2048,
    train_deg_map: Mapping[int, int] | None = None,
    val_precomp_flags: Mapping[str, np.ndarray] | None = None,
    test_precomp_flags: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Track (a): Legacy Stage 3 with ONLY the degree statistic swapped (`D0` / `D1_exact` / `D1_capped` / `D2`)."""
    det = make_default_phase2b_detector()

    # ---- Fit VAL strictly under `degree_mode` ----
    val_uniq = np.unique(np.concatenate([val_src, val_dst]))
    val_gamma, val_cnts = compute_gamma_and_train_counts_from_ids(
        val_uniq, node_types, node_template_ids, train_tpl_counts, beta=det.beta
    )
    vs_pos = np.searchsorted(val_uniq, val_src)
    vd_pos = np.searchsorted(val_uniq, val_dst)
    vg_src = val_gamma[vs_pos]
    vg_dst = val_gamma[vd_pos]

    val_edge_sc = det._compute_edge_scores(val_scores.astype(np.float64), vg_src, vg_dst)
    tau_ev, thr_meta = det._compute_val_threshold(val_edge_sc, val_t)

    val_agg = aggregate_attributed_node_scores(
        val_src, val_dst, val_scores.astype(np.float64), vg_src, vg_dst,
        topk=det.topk, decay_positive_only=det.decay_positive_only,
    )
    val_ev_attr_s = apply_asymmetric_attribution(val_scores.astype(np.float64), vg_src, decay_positive_only=det.decay_positive_only)
    val_ev_attr_d = apply_asymmetric_attribution(val_scores.astype(np.float64), vg_dst, decay_positive_only=det.decay_positive_only)
    val_ev_attr = np.maximum(val_ev_attr_s, val_ev_attr_d)
    win1h_ticks = max(1, int(round(3600.0 * float(det.time_scale))))
    val_bins = (val_t - int(np.min(val_t))) // win1h_ticks
    uniq_b, inv_b = np.unique(val_bins, return_inverse=True)
    w1h_max = np.full(uniq_b.size, float("-inf"), dtype=np.float64)
    np.maximum.at(w1h_max, inv_b, val_ev_attr)
    w1h_desc = np.sort(w1h_max)[::-1]
    val_win1h_top2 = float(w1h_desc[1]) if w1h_desc.size >= 2 else float(w1h_desc[0])

    vf = _prepare_event_degree_flags(
        val_src, val_dst, val_t,
        degree_mode=degree_mode, batch_size=batch_size,
        bridge_max_deg=det.bridge_max_deg, hub_deg=det.hub_degree_threshold,
        train_deg_map=train_deg_map, precomputed_d1_flags=val_precomp_flags,
    )
    val_sg = _extract_legacy_subgraphs_with_event_deg_flags(
        det, val_src, val_dst, val_t, val_scores, node_types, node_template_ids,
        tau_ev=tau_ev, uniq_nodes=val_uniq, node_gamma=val_gamma, node_train_counts=val_cnts,
        src_is_deg_hub=vf[0], dst_is_deg_hub=vf[1], src_bridge_deg_ok=vf[2], dst_bridge_deg_ok=vf[3],
    )
    if val_sg["subgraphs"]:
        val_nids = val_agg["node_ids"]
        val_nmax = val_agg["node_max"]
        val_comp_max = float(max(
            float(np.max(val_nmax[np.searchsorted(val_nids, np.asarray(sg["active_nodes"], dtype=np.int64))]))
            for sg in val_sg["subgraphs"]
        ))
    else:
        val_comp_max = 0.0
    val_c1f_max_ref = max(val_comp_max, val_win1h_top2)
    tau_high = float(det.peak_anchor_alpha * val_c1f_max_ref)

    # ---- Detect on TEST strictly under `degree_mode` ----
    te_uniq = np.unique(np.concatenate([test_src, test_dst]))
    te_gamma, te_cnts = compute_gamma_and_train_counts_from_ids(
        te_uniq, node_types, node_template_ids, train_tpl_counts, beta=det.beta
    )
    ts_pos = np.searchsorted(te_uniq, test_src)
    td_pos = np.searchsorted(te_uniq, test_dst)
    tg_src = te_gamma[ts_pos]
    tg_dst = te_gamma[td_pos]
    te_agg = aggregate_attributed_node_scores(
        test_src, test_dst, test_scores.astype(np.float64), tg_src, tg_dst,
        topk=det.topk, decay_positive_only=det.decay_positive_only,
    )
    te_node_ids = te_agg["node_ids"]
    te_asym_max = te_agg["node_max"]

    tf = _prepare_event_degree_flags(
        test_src, test_dst, test_t,
        degree_mode=degree_mode, batch_size=batch_size,
        bridge_max_deg=det.bridge_max_deg, hub_deg=det.hub_degree_threshold,
        train_deg_map=train_deg_map, precomputed_d1_flags=test_precomp_flags,
    )
    te_sg = _extract_legacy_subgraphs_with_event_deg_flags(
        det, test_src, test_dst, test_t, test_scores, node_types, node_template_ids,
        tau_ev=tau_ev, uniq_nodes=te_uniq, node_gamma=te_gamma, node_train_counts=te_cnts,
        src_is_deg_hub=tf[0], dst_is_deg_hub=tf[1], src_bridge_deg_ok=tf[2], dst_bridge_deg_ok=tf[3],
    )

    y_hat = np.zeros(te_node_ids.size, dtype=np.int8)
    node_sg_energy = np.zeros(te_node_ids.size, dtype=np.float64)
    n_alert_sg = 0
    for sg in te_sg["subgraphs"]:
        pos = np.searchsorted(te_node_ids, np.asarray(sg["active_nodes"], dtype=np.int64))
        sg_peak = float(np.max(te_asym_max[pos])) if pos.size else float("-inf")
        alert = 1 if sg_peak > tau_high else 0
        sg["max_active_node_score"] = sg_peak
        sg["alert_peak_anchor"] = alert
        np.maximum.at(node_sg_energy, pos, float(sg["energy"]))
        if alert == 1:
            n_alert_sg += 1
            y_hat[pos] = 1

    offset = max(0.0, float(np.max(te_asym_max))) + 1.0 if te_node_ids.size else 1.0
    node_scores = te_asym_max.copy()
    in_sg = node_sg_energy > 0.0
    node_scores[in_sg] = offset + node_sg_energy[in_sg]

    return {
        "track": f"legacy_deg_{degree_mode}",
        "degree_mode": degree_mode,
        "tau_ev": float(tau_ev),
        "tau_high": float(tau_high),
        "val_comp_max_peak": float(val_comp_max),
        "val_win1h_top2": float(val_win1h_top2),
        "val_qualifying_subgraphs": len(val_sg["subgraphs"]),
        "test_n_candidate_edges": int(te_sg["n_candidate_edges"]),
        "test_n_qualifying_subgraphs": len(te_sg["subgraphs"]),
        "test_n_alerted_subgraphs": int(n_alert_sg),
        "test_direct_bridge_merges": int(te_sg["direct_bridge_merges"]),
        "test_cn_bridge_merges": int(te_sg["common_neighbor_bridge_merges"]),
        "test_span_rejected_merges": int(te_sg["span_rejected_merges"]),
        "node_ids": te_node_ids,
        "y_hat": y_hat,
        "node_scores": node_scores,
        "node_asym_max": te_asym_max,
        "subgraphs": te_sg["subgraphs"],
    }


# ==============================================================================
# Track (b): Full-Causal Streaming Co-Anomaly Detector with Finite-Horizon Closure
# ==============================================================================

@dataclass
class _ActiveComp:
    comp_id: int
    min_ts: int
    max_ts: int
    close_ts: int  # Proven finite closure watermark: min_ts + max_span_ticks + bridge_horizon_ticks
    seed_edges: list[tuple[int, int, int, float, float, float]]  # (u, v, ts, attr_u, attr_v, exc)
    seed_nodes: set[int]


class CausalStreamingCoAnomalyDetector:
    """Full-causal microbatch streaming Stage 3 backend with finite-horizon component settlement.

    Guarantees:
    - Strictly causal `D1` degree (`CappedCausalDegreeTracker`) reset at split start.
    - Strictly causal 1-hop bridging using only events up to current microbatch `B_k`.
    - Strictly causal component peak anchor: `max_{w in active_nodes} node_max_attr_up_to_close[w]`
      (events with `t > t_close(C)` NEVER affect `C`'s peak, members, or alert decision).
    - Finite closure watermark:
        `t_close(C) = min_ts(C) + max_span_ticks + (window_ticks if enable_causal_bridge else 0)`.
      A component settles at microbatch `B_k` as soon as `max_ts(B_k) > t_close(C)`.
    - Already-settled components and emitted alerts are NEVER mutated by future events.
    - Supports `flush_at_end=False` (for strict prefix-consistency testing) and `flush_at_end=True`
      (for end-of-recording split evaluation, tagging flushed vs naturally expired components).
    """

    def __init__(
        self,
        *,
        beta: float = 1.0,
        window_seconds: float = 900.0,
        max_component_span_sec: float = 900.0,
        hub_train_count_threshold: int = 1000,
        hub_degree_threshold: int = 200,
        bridge_max_deg: int = 5,
        bridge_subject_or_unseen_only: bool = True,
        enable_causal_bridge: bool = True,
        min_unique_edges: int = 2,
        min_active_nodes: int = 3,
        energy_top_m: int = 2,
        energy_eta: float = 0.25,
        energy_c_max: int = 10,
        peak_anchor_alpha: float = 1.05,
        time_scale: int = 1_000_000_000,
        peak_mode: str = "causal_prefix_node_max",  # "causal_prefix_node_max" | "component_internal_max"
        guard_cn_seed_endpoint_nonhub: bool = True,
        guard_cn_bridge_recheck_at_merge: bool = True,
    ) -> None:
        self.beta = float(beta)
        self.time_scale = int(time_scale)
        self.window_ticks = int(round(float(window_seconds) * self.time_scale))
        self.max_span_ticks = int(round(float(max_component_span_sec) * self.time_scale))
        self.hub_train_count_threshold = int(hub_train_count_threshold)
        self.hub_degree_threshold = int(hub_degree_threshold)
        self.bridge_max_deg = int(bridge_max_deg)
        self.bridge_subject_or_unseen_only = bool(bridge_subject_or_unseen_only)
        self.enable_causal_bridge = bool(enable_causal_bridge)
        self.min_unique_edges = int(min_unique_edges)
        self.min_active_nodes = int(min_active_nodes)
        self.energy_top_m = int(energy_top_m)
        self.energy_eta = float(energy_eta)
        self.energy_c_max = int(energy_c_max)
        self.peak_anchor_alpha = float(peak_anchor_alpha)
        self.peak_mode = str(peak_mode)
        self.guard_cn_seed_endpoint_nonhub = bool(guard_cn_seed_endpoint_nonhub)
        self.guard_cn_bridge_recheck_at_merge = bool(guard_cn_bridge_recheck_at_merge)
        self.bridge_horizon_ticks = self.window_ticks if self.enable_causal_bridge else 0

    def _compute_energy(self, excesses: list[float]) -> float:
        if not excesses:
            return 0.0
        vals = sorted(excesses, reverse=True)
        m = min(self.energy_top_m, len(vals))
        top_mean = sum(vals[:m]) / float(m)
        c_eff = min(len(vals), self.energy_c_max)
        return float(top_mean * (1.0 + self.energy_eta * float(np.log(max(1, c_eff)))))

    def run_stream(
        self,
        *,
        src: np.ndarray,
        dst: np.ndarray,
        t_ns: np.ndarray,
        event_scores: np.ndarray,
        node_types: np.ndarray,
        node_template_ids: np.ndarray,
        train_tpl_counts: Mapping[int, int],
        tau_ev: float,
        tau_high: float | None = None,
        batch_size: int = 2048,
        flush_at_end: bool = True,
        initial_deg_tracker: CappedCausalDegreeTracker | None = None,
        return_final_deg_tracker: bool = False,
        trace_nodes: set[int] | None = None,
        use_native_degree_tracker: bool = False,
        prior_bridge_prune_threshold: int = 2_000_000,
    ) -> dict[str, Any]:
        """Process one split strictly causally in microbatches `[k*bs, (k+1)*bs)`."""
        if (
            use_native_degree_tracker
            and initial_deg_tracker is None
            and not return_final_deg_tracker
            and trace_nodes is None
        ):
            return self._run_stream_native_fast(
                src=src,
                dst=dst,
                t_ns=t_ns,
                event_scores=event_scores,
                node_types=node_types,
                node_template_ids=node_template_ids,
                train_tpl_counts=train_tpl_counts,
                tau_ev=tau_ev,
                tau_high=tau_high,
                batch_size=batch_size,
                flush_at_end=flush_at_end,
                prior_bridge_prune_threshold=prior_bridge_prune_threshold,
            )
        s = np.asarray(src, dtype=np.int64)
        d = np.asarray(dst, dtype=np.int64)
        t = np.asarray(t_ns, dtype=np.int64)
        sc = np.asarray(event_scores, dtype=np.float64)
        nts_arr = np.asarray(node_types, dtype=np.int64)
        tids_arr = np.asarray(node_template_ids, dtype=np.int64)
        n_ev = int(s.size)
        bs = max(1, int(batch_size))

        # Precompute strictly TRAIN-only static node properties (no split leakage)
        gamma_cache: dict[int, float] = {}
        cnt_cache: dict[int, int] = {}
        pub_hub_cache: dict[int, bool] = {}

        def _get_train_node_props(nid: int) -> tuple[float, int, bool]:
            g = gamma_cache.get(nid)
            if g is not None:
                return g, cnt_cache[nid], pub_hub_cache[nid]
            nt = int(nts_arr[nid])
            c_tr = int(train_tpl_counts.get(int(tids_arr[nid]), 0))
            if (nt == 1 or nt == 2) and c_tr > 0:
                g = 1.0 / (1.0 + self.beta * float(np.log1p(float(c_tr))))
            else:
                g = 1.0
            is_ph = (nt == 1 or nt == 2) and (c_tr > self.hub_train_count_threshold)
            gamma_cache[nid] = g
            cnt_cache[nid] = c_tr
            pub_hub_cache[nid] = is_ph
            return g, c_tr, is_ph

        if initial_deg_tracker is not None:
            if (
                initial_deg_tracker.bridge_max_deg != self.bridge_max_deg
                or initial_deg_tracker.hub_deg != self.hub_degree_threshold
            ):
                raise ValueError(
                    "initial_deg_tracker thresholds mismatch detector settings: "
                    f"({initial_deg_tracker.bridge_max_deg}, {initial_deg_tracker.hub_deg}) vs "
                    f"({self.bridge_max_deg}, {self.hub_degree_threshold})"
                )
            deg_tracker = initial_deg_tracker.clone()
        else:
            deg_tracker = CappedCausalDegreeTracker(
                bridge_max_deg=self.bridge_max_deg, hub_deg=self.hub_degree_threshold
            )

        active_comps: dict[int, _ActiveComp] = {}
        next_comp_id = 0
        # node -> list of active comp_ids for non-hub direct merges
        node_to_active_comps: dict[int, list[int]] = {}
        # node -> list of (comp_id, last_ts) for active seed nodes (used by causal bridge)
        seed_node_comps: dict[int, list[tuple[int, int]]] = {}
        # bridge_node w -> list of (peer_seed_node, comp_id, bridge_ts)
        bridge_contacts: dict[int, list[tuple[int, int, int]]] = {}
        # recent raw eligible non-seed contacts: seed_candidate -> list of (w, bridge_ts)
        # so if a bridge edge arrives BEFORE the seed edge (within window_ticks), the seed edge can still bridge causally!
        prior_bridge_to_node: dict[int, list[tuple[int, int]]] = {}

        # Causal prefix attributed node max (updated strictly monotonically in event time)
        causal_node_max: dict[int, float] = {}
        seen_nodes: set[int] = set()

        settled_subgraphs: list[dict[str, Any]] = []
        alerted_nodes_first_ts: dict[int, int] = {}
        n_candidate_edges = 0
        direct_bridge_merges = 0
        cn_bridge_merges = 0
        span_rejected_merges = 0

        bridge_diag: dict[str, int] = {
            "shared_ep_attempts": 0,
            "shared_ep_already_same_root": 0,
            "shared_ep_merged": 0,
            "shared_ep_span_rejected": 0,
            "dir_attempts": 0,
            "dir_eligible": 0,
            "dir_already_same_root": 0,
            "dir_merged": 0,
            "dir_span_rejected": 0,
            "cn_attempts": 0,
            "cn_eligible": 0,
            "cn_already_same_root": 0,
            "cn_merged_actual": 0,
            "cn_merged_legacy_counter": 0,
            "cn_span_rejected": 0,
            "cn_rejected_seed_hub_seed_arrival": 0,
            "cn_rejected_seed_hub_nonseed_u": 0,
            "cn_rejected_seed_hub_nonseed_v": 0,
            "cn_rejected_seed_hub_prior_record": 0,
            "cn_rejected_cached_other_seed_hub": 0,
            "cn_rejected_bridge_ineligible_at_merge": 0,
            "cn_rejected_window": 0,
        }
        trace_log: list[dict[str, Any]] = []
        trace_set = set(int(x) for x in trace_nodes) if trace_nodes else None

        def _can_merge(c1: _ActiveComp, c2: _ActiveComp) -> bool:
            nonlocal span_rejected_merges
            if c1.comp_id == c2.comp_id:
                return False
            new_min = c1.min_ts if c1.min_ts < c2.min_ts else c2.min_ts
            new_max = c1.max_ts if c1.max_ts > c2.max_ts else c2.max_ts
            if (new_max - new_min) > self.max_span_ticks:
                span_rejected_merges += 1
                return False
            return True

        def _merge_comps(id_a: int, id_b: int) -> int:
            if id_a == id_b:
                return id_a
            ca = active_comps.get(id_a)
            cb = active_comps.get(id_b)
            if ca is None or cb is None:
                return id_a if ca is not None else id_b
            if not _can_merge(ca, cb):
                return id_a
            # Keep smaller comp_id (earlier created) as canonical winner for determinism
            if ca.comp_id > cb.comp_id:
                ca, cb = cb, ca
            ca.min_ts = min(ca.min_ts, cb.min_ts)
            ca.max_ts = max(ca.max_ts, cb.max_ts)
            ca.close_ts = ca.min_ts + self.max_span_ticks + self.bridge_horizon_ticks
            ca.seed_edges.extend(cb.seed_edges)
            ca.seed_nodes.update(cb.seed_nodes)
            del active_comps[cb.comp_id]
            # Update indices referencing cb.comp_id -> ca.comp_id
            for sn in cb.seed_nodes:
                lst = node_to_active_comps.get(sn)
                if lst is not None:
                    node_to_active_comps[sn] = list(dict.fromkeys(
                        ca.comp_id if cid == cb.comp_id else cid for cid in lst
                    ))
                slst = seed_node_comps.get(sn)
                if slst is not None:
                    seed_node_comps[sn] = [
                        (ca.comp_id if cid == cb.comp_id else cid, ts0) for cid, ts0 in slst
                    ]
            return ca.comp_id

        def _finalize_comp(comp: _ActiveComp, settle_ts: int, settled_by: str) -> None:
            node_pair_max_exc: dict[tuple[int, int], float] = {}
            tpl_pair_max_exc: dict[tuple[int, int], float] = {}
            comp_node_max_attr: dict[int, float] = {}
            for u, v, _, au, av, exc in comp.seed_edges:
                npair = (u, v) if u <= v else (v, u)
                if exc > node_pair_max_exc.get(npair, -1.0):
                    node_pair_max_exc[npair] = exc
                tu = int(tids_arr[u])
                tv = int(tids_arr[v])
                tpair = (tu, tv) if tu <= tv else (tv, tu)
                if exc > tpl_pair_max_exc.get(tpair, -1.0):
                    tpl_pair_max_exc[tpair] = exc
                if au > comp_node_max_attr.get(u, float("-inf")):
                    comp_node_max_attr[u] = au
                if av > comp_node_max_attr.get(v, float("-inf")):
                    comp_node_max_attr[v] = av

            n_tpl = len(tpl_pair_max_exc)
            if n_tpl < self.min_unique_edges:
                return
            active_nodes = sorted(w for w, val in comp_node_max_attr.items() if val > tau_ev)
            if len(active_nodes) < self.min_active_nodes:
                return

            energy = self._compute_energy(list(tpl_pair_max_exc.values()))
            if self.peak_mode == "component_internal_max":
                sg_peak = float(max(comp_node_max_attr[w] for w in active_nodes))
            else:
                # Strictly causal prefix node_max accumulated over events with t <= comp.close_ts
                sg_peak = float(max(causal_node_max.get(w, comp_node_max_attr[w]) for w in active_nodes))

            alert = 1 if (tau_high is not None and sg_peak > tau_high) else 0
            rec = {
                "comp_id": int(comp.comp_id),
                "energy": float(energy),
                "max_active_node_score": float(sg_peak),
                "alert_peak_anchor": int(alert),
                "n_raw_edges": len(comp.seed_edges),
                "n_unique_edges": len(node_pair_max_exc),
                "n_template_edges": int(n_tpl),
                "n_active_nodes": len(active_nodes),
                "active_nodes": active_nodes,
                "start_ts": int(comp.min_ts),
                "end_ts": int(comp.max_ts),
                "close_ts": int(comp.close_ts),
                "settle_ts": int(settle_ts),
                "settlement_delay_sec": float(max(0, settle_ts - comp.min_ts)) / float(self.time_scale),
                "duration_seconds": float(comp.max_ts - comp.min_ts) / float(self.time_scale),
                "settled_by": settled_by,
            }
            settled_subgraphs.append(rec)
            if alert == 1:
                for w in active_nodes:
                    prev_t = alerted_nodes_first_ts.get(w)
                    if prev_t is None or settle_ts < prev_t:
                        alerted_nodes_first_ts[w] = int(settle_ts)

        def _settle_expired(strict_gt_ts: int, batch_close_ts: int) -> None:
            expired_ids = [
                cid for cid, comp in active_comps.items() if strict_gt_ts > comp.close_ts
            ]
            if not expired_ids:
                return
            expired_ids.sort()
            expired_set = set(expired_ids)
            for cid in expired_ids:
                comp = active_comps.pop(cid)
                _finalize_comp(comp, settle_ts=batch_close_ts, settled_by="horizon_expired")
            # Prune expired comp_ids from active lookup tables
            for sn in list(node_to_active_comps.keys()):
                kept = [c for c in node_to_active_comps[sn] if c not in expired_set and c in active_comps]
                if kept:
                    node_to_active_comps[sn] = kept
                else:
                    del node_to_active_comps[sn]
            for sn in list(seed_node_comps.keys()):
                kept_s = [(c, ts0) for c, ts0 in seed_node_comps[sn] if c not in expired_set and c in active_comps]
                if kept_s:
                    seed_node_comps[sn] = kept_s
                else:
                    del seed_node_comps[sn]
            # Prune stale bridge buffers older than (strict_gt_ts - 2*window_ticks)
            cutoff = strict_gt_ts - (self.max_span_ticks + self.bridge_horizon_ticks)
            for w in list(bridge_contacts.keys()):
                kept_b = [
                    (sn, cid, bt) for sn, cid, bt in bridge_contacts[w]
                    if bt >= cutoff and cid in active_comps
                ]
                if kept_b:
                    bridge_contacts[w] = kept_b
                else:
                    del bridge_contacts[w]
            for x in list(prior_bridge_to_node.keys()):
                kept_p = [(w, bt) for w, bt in prior_bridge_to_node[x] if bt >= cutoff]
                if kept_p:
                    prior_bridge_to_node[x] = kept_p
                else:
                    del prior_bridge_to_node[x]

        def _is_bridge_eligible(node: int) -> bool:
            _, c_tr, is_ph = _get_train_node_props(node)
            if is_ph or deg_tracker.is_deg_hub(node):
                return False
            if not deg_tracker.is_bridge_deg_ok(node):
                return False
            if self.bridge_subject_or_unseen_only:
                if int(nts_arr[node]) != 0 and c_tr != 0:
                    return False
            return True

        def _is_hub(node: int) -> bool:
            _, _, is_ph = _get_train_node_props(node)
            return is_ph or deg_tracker.is_deg_hub(node)

        # ---- Main Causal Microbatch Loop ----
        for b0 in range(0, n_ev, bs):
            b1 = min(n_ev, b0 + bs)
            sb = s[b0:b1]
            db = d[b0:b1]
            tb = t[b0:b1]
            scb = sc[b0:b1]
            batch_close_ts = int(tb[-1])

            # Step 1: Update causal D1 degree tracker with current microbatch
            deg_tracker.update_batch(sb, db, tb)

            # Step 2: Process events in chronological order within microbatch B_k
            # Before applying event with timestamp `ti`, settle any active component whose
            # `close_ts < ti` so `causal_node_max` NEVER incorporates events with `t > close_ts`!
            sb_l = sb.tolist()
            db_l = db.tolist()
            tb_l = tb.tolist()
            scb_l = scb.tolist()

            for off, (u, v, ti, sci) in enumerate(zip(sb_l, db_l, tb_l, scb_l)):
                ev_idx = b0 + off
                if active_comps:
                    # Fast check: settle any component strictly closed before ti
                    # (Notice settle_ts is batch_close_ts because B_k is the microbatch whose closure revealed ti)
                    if any(ti > c.close_ts for c in active_comps.values()):
                        _settle_expired(ti, batch_close_ts)

                seen_nodes.add(u)
                seen_nodes.add(v)
                gu, _, _ = _get_train_node_props(u)
                gv, _, _ = _get_train_node_props(v)
                au = sci * gu if sci > 0.0 else sci
                av = sci * gv if sci > 0.0 else sci
                if au > causal_node_max.get(u, float("-inf")):
                    causal_node_max[u] = au
                if av > causal_node_max.get(v, float("-inf")):
                    causal_node_max[v] = av

                edge_eff = sci * float(np.sqrt(gu * gv)) if sci > 0.0 else sci
                max_a = au if au >= av else av
                is_seed = (edge_eff > tau_ev) and (max_a > tau_ev)

                hub_u = _is_hub(u)
                hub_v = _is_hub(v)

                if is_seed:
                    n_candidate_edges += 1
                    exc = max(0.0, edge_eff - tau_ev)
                    cid = next_comp_id
                    next_comp_id += 1
                    comp = _ActiveComp(
                        comp_id=cid,
                        min_ts=ti,
                        max_ts=ti,
                        close_ts=ti + self.max_span_ticks + self.bridge_horizon_ticks,
                        seed_edges=[(u, v, ti, au, av, exc)],
                        seed_nodes=set(),
                    )
                    if au > tau_ev:
                        comp.seed_nodes.add(u)
                    if av > tau_ev:
                        comp.seed_nodes.add(v)
                    active_comps[cid] = comp
                    cur_cid = cid
                    if trace_set is not None and ((u in trace_set) or (v in trace_set)):
                        trace_log.append({
                            "op": "seed_create", "ev_idx": ev_idx, "ts": ti, "comp_id": cid,
                            "u": u, "v": v, "hub_u": hub_u, "hub_v": hub_v,
                            "deg_u": deg_tracker.capped_degree(u), "deg_v": deg_tracker.capped_degree(v),
                            "au": au, "av": av, "edge_eff": edge_eff,
                        })

                    # Direct non-hub merges within window_ticks and span <= max_span_ticks
                    for ep, is_h in ((u, hub_u), (v, hub_v)):
                        if is_h:
                            continue
                        prev_cids = node_to_active_comps.get(ep)
                        if prev_cids:
                            for pcid in list(prev_cids):
                                pcomp = active_comps.get(pcid)
                                if pcomp is None:
                                    continue
                                if (ti - pcomp.max_ts) <= self.window_ticks:
                                    bridge_diag["shared_ep_attempts"] += 1
                                    if pcid == cur_cid:
                                        bridge_diag["shared_ep_already_same_root"] += 1
                                        continue
                                    old_c = cur_cid
                                    ca_nodes = sorted(active_comps[cur_cid].seed_nodes) if trace_set is not None else None
                                    cb_nodes = sorted(pcomp.seed_nodes) if trace_set is not None else None
                                    cur_cid = _merge_comps(cur_cid, pcid)
                                    if cur_cid != old_c or pcid not in active_comps:
                                        bridge_diag["shared_ep_merged"] += 1
                                        if trace_set is not None and (
                                            (ep in trace_set)
                                            or any(x in trace_set for x in (ca_nodes or ()))
                                            or any(x in trace_set for x in (cb_nodes or ()))
                                        ):
                                            trace_log.append({
                                                "op": "shared_ep_merge", "ev_idx": ev_idx, "ts": ti,
                                                "ep": ep, "deg_ep": deg_tracker.capped_degree(ep),
                                                "winner_cid": cur_cid, "src_nodes": ca_nodes, "dst_nodes": cb_nodes,
                                            })
                                    else:
                                        bridge_diag["shared_ep_span_rejected"] += 1
                        node_to_active_comps.setdefault(ep, [])
                        if cur_cid not in node_to_active_comps[ep]:
                            node_to_active_comps[ep].append(cur_cid)

                    # Register active seed nodes and check causal backward 1-hop bridges
                    for ep, ep_attr in ((u, au), (v, av)):
                        if ep_attr <= tau_ev:
                            continue
                        seed_node_comps.setdefault(ep, []).append((cur_cid, ti))
                        if self.enable_causal_bridge:
                            if self.guard_cn_seed_endpoint_nonhub and _is_hub(ep):
                                if prior_bridge_to_node.get(ep):
                                    bridge_diag["cn_rejected_seed_hub_seed_arrival"] += 1
                                    if trace_set is not None and (ep in trace_set):
                                        trace_log.append({
                                            "op": "cn_reject_seed_hub_arrival", "ev_idx": ev_idx, "ts": ti,
                                            "ep": ep, "deg_ep": deg_tracker.capped_degree(ep),
                                        })
                                continue
                            # If ep previously contacted a bridge-eligible node w within window_ticks
                            for w_br, bt_prev in prior_bridge_to_node.get(ep, ()):
                                if (ti - bt_prev) > self.window_ticks:
                                    bridge_diag["cn_rejected_window"] += 1
                                    continue
                                if self.guard_cn_bridge_recheck_at_merge and not _is_bridge_eligible(w_br):
                                    bridge_diag["cn_rejected_bridge_ineligible_at_merge"] += 1
                                    if trace_set is not None and ((ep in trace_set) or (w_br in trace_set)):
                                        trace_log.append({
                                            "op": "cn_reject_bridge_ineligible", "ev_idx": ev_idx, "ts": ti,
                                            "ep": ep, "w_br": w_br, "deg_w": deg_tracker.capped_degree(w_br),
                                            "bt_prev": bt_prev,
                                        })
                                    continue
                                # Record this link into bridge_contacts[w_br] and merge with prior seed contacts on w_br
                                for other_sn, other_cid, other_bt in list(bridge_contacts.get(w_br, ())):
                                    if other_cid not in active_comps:
                                        continue
                                    if abs(bt_prev - other_bt) > self.window_ticks:
                                        bridge_diag["cn_rejected_window"] += 1
                                        continue
                                    bridge_diag["cn_attempts"] += 1
                                    if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                        bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                        if trace_set is not None and (
                                            (ep in trace_set) or (other_sn in trace_set) or (w_br in trace_set)
                                        ):
                                            trace_log.append({
                                                "op": "cn_reject_cached_other_seed_hub", "ev_idx": ev_idx, "ts": ti,
                                                "ep": ep, "other_sn": other_sn, "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": w_br, "deg_w": deg_tracker.capped_degree(w_br),
                                            })
                                        continue
                                    bridge_diag["cn_eligible"] += 1
                                    if other_cid == cur_cid:
                                        bridge_diag["cn_already_same_root"] += 1
                                        continue
                                    old_c = cur_cid
                                    ca_nodes = sorted(active_comps[cur_cid].seed_nodes) if trace_set is not None else None
                                    cb_nodes = sorted(active_comps[other_cid].seed_nodes) if trace_set is not None else None
                                    cur_cid = _merge_comps(cur_cid, other_cid)
                                    if cur_cid != old_c or other_cid not in active_comps:
                                        cn_bridge_merges += 1
                                        bridge_diag["cn_merged_actual"] += 1
                                        bridge_diag["cn_merged_legacy_counter"] += 1
                                        if trace_set is not None and (
                                            (ep in trace_set) or (other_sn in trace_set) or (w_br in trace_set)
                                            or any(x in trace_set for x in (ca_nodes or ()))
                                            or any(x in trace_set for x in (cb_nodes or ()))
                                        ):
                                            trace_log.append({
                                                "op": "cn_seed_back_merge", "ev_idx": ev_idx, "ts": ti,
                                                "ep": ep, "hub_ep": _is_hub(ep), "deg_ep": deg_tracker.capped_degree(ep),
                                                "other_sn": other_sn, "hub_other": _is_hub(other_sn), "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": w_br, "br_ok_w": _is_bridge_eligible(w_br), "deg_w": deg_tracker.capped_degree(w_br),
                                                "bt_prev": bt_prev, "other_bt": other_bt,
                                                "winner_cid": cur_cid, "src_nodes": ca_nodes, "dst_nodes": cb_nodes,
                                            })
                                    else:
                                        bridge_diag["cn_span_rejected"] += 1
                                bridge_contacts.setdefault(w_br, []).append((ep, cur_cid, bt_prev))

                elif self.enable_causal_bridge and u != v:
                    # Non-seed event: check causal 1-hop bridge (direct between two existing seed nodes, or via bridge-eligible w)
                    u_in_seed = u in seed_node_comps
                    v_in_seed = v in seed_node_comps
                    if u_in_seed and v_in_seed and (not hub_u) and (not hub_v):
                        u_valid = [cid for cid, ts0 in seed_node_comps[u] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                        v_valid = [cid for cid, ts0 in seed_node_comps[v] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                        if u_valid and v_valid:
                            c_u = u_valid[-1]
                            c_v = v_valid[-1]
                            if c_u in active_comps and c_v in active_comps:
                                bridge_diag["dir_attempts"] += 1
                                bridge_diag["dir_eligible"] += 1
                                if c_u == c_v:
                                    bridge_diag["dir_already_same_root"] += 1
                                else:
                                    ca_nodes = sorted(active_comps[c_u].seed_nodes) if trace_set is not None else None
                                    cb_nodes = sorted(active_comps[c_v].seed_nodes) if trace_set is not None else None
                                    winner_d = _merge_comps(c_u, c_v)
                                    if (c_u not in active_comps) or (c_v not in active_comps):
                                        direct_bridge_merges += 1
                                        bridge_diag["dir_merged"] += 1
                                        if trace_set is not None and (
                                            (u in trace_set) or (v in trace_set)
                                            or any(x in trace_set for x in (ca_nodes or ()))
                                            or any(x in trace_set for x in (cb_nodes or ()))
                                        ):
                                            trace_log.append({
                                                "op": "dir_br_merge", "ev_idx": ev_idx, "ts": ti,
                                                "u": u, "v": v, "deg_u": deg_tracker.capped_degree(u), "deg_v": deg_tracker.capped_degree(v),
                                                "winner_cid": winner_d, "src_nodes": ca_nodes, "dst_nodes": cb_nodes,
                                            })
                                    else:
                                        bridge_diag["dir_span_rejected"] += 1
                    elif u_in_seed and (not v_in_seed) and _is_bridge_eligible(v):
                        if self.guard_cn_seed_endpoint_nonhub and hub_u:
                            bridge_diag["cn_rejected_seed_hub_nonseed_u"] += 1
                            if trace_set is not None and ((u in trace_set) or (v in trace_set)):
                                trace_log.append({
                                    "op": "cn_reject_seed_hub_nonseed_u", "ev_idx": ev_idx, "ts": ti,
                                    "u": u, "deg_u": deg_tracker.capped_degree(u), "w": v, "deg_w": deg_tracker.capped_degree(v),
                                })
                        else:
                            u_valid = [cid for cid, ts0 in seed_node_comps[u] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                            if u_valid:
                                c_u = u_valid[-1]
                                for other_sn, other_cid, other_bt in list(bridge_contacts.get(v, ())):
                                    if other_cid not in active_comps:
                                        continue
                                    if (ti - other_bt) > self.window_ticks:
                                        bridge_diag["cn_rejected_window"] += 1
                                        continue
                                    bridge_diag["cn_attempts"] += 1
                                    if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                        bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                        if trace_set is not None and ((u in trace_set) or (other_sn in trace_set) or (v in trace_set)):
                                            trace_log.append({
                                                "op": "cn_reject_cached_other_seed_hub", "ev_idx": ev_idx, "ts": ti,
                                                "ep": u, "other_sn": other_sn, "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": v, "deg_w": deg_tracker.capped_degree(v),
                                            })
                                        continue
                                    bridge_diag["cn_eligible"] += 1
                                    if other_cid == c_u:
                                        bridge_diag["cn_already_same_root"] += 1
                                        continue
                                    old_c = c_u
                                    ca_nodes = sorted(active_comps[c_u].seed_nodes) if trace_set is not None else None
                                    cb_nodes = sorted(active_comps[other_cid].seed_nodes) if trace_set is not None else None
                                    c_u = _merge_comps(c_u, other_cid)
                                    if c_u != old_c or other_cid not in active_comps:
                                        bridge_diag["cn_merged_actual"] += 1
                                        if other_cid not in active_comps:
                                            bridge_diag["cn_merged_legacy_counter"] += 1
                                        cn_bridge_merges += 1
                                        if trace_set is not None and (
                                            (u in trace_set) or (other_sn in trace_set) or (v in trace_set)
                                            or any(x in trace_set for x in (ca_nodes or ()))
                                            or any(x in trace_set for x in (cb_nodes or ()))
                                        ):
                                            trace_log.append({
                                                "op": "cn_nonseed_u_merge", "ev_idx": ev_idx, "ts": ti,
                                                "ep": u, "hub_ep": hub_u, "deg_ep": deg_tracker.capped_degree(u),
                                                "other_sn": other_sn, "hub_other": _is_hub(other_sn), "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": v, "br_ok_w": _is_bridge_eligible(v), "deg_w": deg_tracker.capped_degree(v),
                                                "other_bt": other_bt, "winner_cid": c_u, "src_nodes": ca_nodes, "dst_nodes": cb_nodes,
                                            })
                                    else:
                                        bridge_diag["cn_span_rejected"] += 1
                                bridge_contacts.setdefault(v, []).append((u, c_u, ti))
                            prior_bridge_to_node.setdefault(u, []).append((v, ti))
                    elif v_in_seed and (not u_in_seed) and _is_bridge_eligible(u):
                        if self.guard_cn_seed_endpoint_nonhub and hub_v:
                            bridge_diag["cn_rejected_seed_hub_nonseed_v"] += 1
                            if trace_set is not None and ((v in trace_set) or (u in trace_set)):
                                trace_log.append({
                                    "op": "cn_reject_seed_hub_nonseed_v", "ev_idx": ev_idx, "ts": ti,
                                    "v": v, "deg_v": deg_tracker.capped_degree(v), "w": u, "deg_w": deg_tracker.capped_degree(u),
                                })
                        else:
                            v_valid = [cid for cid, ts0 in seed_node_comps[v] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                            if v_valid:
                                c_v = v_valid[-1]
                                for other_sn, other_cid, other_bt in list(bridge_contacts.get(u, ())):
                                    if other_cid not in active_comps:
                                        continue
                                    if (ti - other_bt) > self.window_ticks:
                                        bridge_diag["cn_rejected_window"] += 1
                                        continue
                                    bridge_diag["cn_attempts"] += 1
                                    if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                        bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                        if trace_set is not None and ((v in trace_set) or (other_sn in trace_set) or (u in trace_set)):
                                            trace_log.append({
                                                "op": "cn_reject_cached_other_seed_hub", "ev_idx": ev_idx, "ts": ti,
                                                "ep": v, "other_sn": other_sn, "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": u, "deg_w": deg_tracker.capped_degree(u),
                                            })
                                        continue
                                    bridge_diag["cn_eligible"] += 1
                                    if other_cid == c_v:
                                        bridge_diag["cn_already_same_root"] += 1
                                        continue
                                    old_c = c_v
                                    ca_nodes = sorted(active_comps[c_v].seed_nodes) if trace_set is not None else None
                                    cb_nodes = sorted(active_comps[other_cid].seed_nodes) if trace_set is not None else None
                                    c_v = _merge_comps(c_v, other_cid)
                                    if c_v != old_c or other_cid not in active_comps:
                                        bridge_diag["cn_merged_actual"] += 1
                                        if other_cid not in active_comps:
                                            bridge_diag["cn_merged_legacy_counter"] += 1
                                        cn_bridge_merges += 1
                                        if trace_set is not None and (
                                            (v in trace_set) or (other_sn in trace_set) or (u in trace_set)
                                            or any(x in trace_set for x in (ca_nodes or ()))
                                            or any(x in trace_set for x in (cb_nodes or ()))
                                        ):
                                            trace_log.append({
                                                "op": "cn_nonseed_v_merge", "ev_idx": ev_idx, "ts": ti,
                                                "ep": v, "hub_ep": hub_v, "deg_ep": deg_tracker.capped_degree(v),
                                                "other_sn": other_sn, "hub_other": _is_hub(other_sn), "deg_other": deg_tracker.capped_degree(other_sn),
                                                "w_br": u, "br_ok_w": _is_bridge_eligible(u), "deg_w": deg_tracker.capped_degree(u),
                                                "other_bt": other_bt, "winner_cid": c_v, "src_nodes": ca_nodes, "dst_nodes": cb_nodes,
                                            })
                                    else:
                                        bridge_diag["cn_span_rejected"] += 1
                                bridge_contacts.setdefault(u, []).append((v, c_v, ti))
                            prior_bridge_to_node.setdefault(v, []).append((u, ti))
                    else:
                        # Neither endpoint is currently a seed node (or both are seeds with at least one Hub);
                        # record low-deg bridge contact in rolling buffer so if a non-Hub endpoint becomes
                        # a seed within `window_ticks`, causal backward bridging works.
                        if _is_bridge_eligible(v):
                            if self.guard_cn_seed_endpoint_nonhub and hub_u:
                                bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                            else:
                                prior_bridge_to_node.setdefault(u, []).append((v, ti))
                        if _is_bridge_eligible(u):
                            if self.guard_cn_seed_endpoint_nonhub and hub_v:
                                bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                            else:
                                prior_bridge_to_node.setdefault(v, []).append((u, ti))

        # End of stream: separate unsettled components cleanly
        unsettled_snapshot = [
            {
                "comp_id": int(c.comp_id),
                "min_ts": int(c.min_ts),
                "max_ts": int(c.max_ts),
                "close_ts": int(c.close_ts),
                "n_raw_edges": len(c.seed_edges),
                "seed_nodes": sorted(c.seed_nodes),
            }
            for c in sorted(active_comps.values(), key=lambda x: x.comp_id)
        ]

        settled_before_eof = len(settled_subgraphs)
        if flush_at_end and active_comps:
            eof_ts = int(t[-1]) if n_ev > 0 else 0
            for cid in sorted(list(active_comps.keys())):
                comp = active_comps.pop(cid)
                _finalize_comp(comp, settle_ts=eof_ts, settled_by="eof_flush")

        node_ids = np.array(sorted(seen_nodes), dtype=np.int64)
        node_asym_max = np.array([causal_node_max.get(int(n), float("-inf")) for n in node_ids.tolist()], dtype=np.float64)
        y_hat = np.array([1 if int(n) in alerted_nodes_first_ts else 0 for n in node_ids.tolist()], dtype=np.int8)
        node_sg_energy = np.zeros(node_ids.size, dtype=np.float64)
        for sg in settled_subgraphs:
            pos = np.searchsorted(node_ids, np.asarray(sg["active_nodes"], dtype=np.int64))
            np.maximum.at(node_sg_energy, pos, float(sg["energy"]))
        offset = max(0.0, float(np.max(node_asym_max))) + 1.0 if node_ids.size else 1.0
        node_scores = node_asym_max.copy()
        in_sg = node_sg_energy > 0.0
        node_scores[in_sg] = offset + node_sg_energy[in_sg]

        out_dict: dict[str, Any] = {
            "node_ids": node_ids,
            "y_hat": y_hat,
            "node_scores": node_scores,
            "node_asym_max": node_asym_max,
            "subgraphs": settled_subgraphs,
            "n_settled_before_eof": int(settled_before_eof),
            "n_settled_total": len(settled_subgraphs),
            "n_unsettled_at_end": len(unsettled_snapshot),
            "unsettled_components": unsettled_snapshot,
            "alerted_nodes_first_ts": dict(alerted_nodes_first_ts),
            "n_candidate_edges": int(n_candidate_edges),
            "direct_bridge_merges": int(direct_bridge_merges),
            "cn_bridge_merges": int(cn_bridge_merges),
            "cn_bridge_merges_legacy_counter": int(bridge_diag["cn_merged_legacy_counter"]),
            "span_rejected_merges": int(span_rejected_merges),
            "bridge_diagnostics": dict(bridge_diag),
            "degree_tracker_active_sets": deg_tracker.active_set_count(),
            "degree_tracker_saturated": deg_tracker.saturated_count(),
        }
        if return_final_deg_tracker:
            out_dict["final_deg_tracker"] = deg_tracker
        if trace_set is not None:
            out_dict["trace_log"] = trace_log
        return out_dict

    def _run_stream_native_fast(
        self,
        *,
        src: np.ndarray,
        dst: np.ndarray,
        t_ns: np.ndarray,
        event_scores: np.ndarray,
        node_types: np.ndarray,
        node_template_ids: np.ndarray,
        train_tpl_counts: Mapping[int, int],
        tau_ev: float,
        tau_high: float | None = None,
        batch_size: int = 2048,
        flush_at_end: bool = True,
        prior_bridge_prune_threshold: int = 2_000_000,
    ) -> dict[str, Any]:
        """Bit-identical C-backed streaming D1_capped + flat-array fast path for large splits."""
        from mstc.stage35_native_loader import NativeCappedCausalDegreeTracker

        s = np.asarray(src, dtype=np.int64)
        d = np.asarray(dst, dtype=np.int64)
        t = np.asarray(t_ns, dtype=np.int64)
        sc = np.asarray(event_scores, dtype=np.float64)
        nts_arr = np.asarray(node_types, dtype=np.int8)
        tids_arr = np.asarray(node_template_ids, dtype=np.int64)
        n_ev = int(s.size)
        bs = max(1, int(batch_size))
        num_nodes = int(nts_arr.size)

        # Precompute strictly TRAIN-only per-node arrays once (zero split leakage)
        max_tid = int(tids_arr.max()) + 1 if tids_arr.size > 0 else 1
        tpl_cnt_lut = np.zeros(max_tid, dtype=np.int64)
        for tid_k, cnt_v in train_tpl_counts.items():
            ti_k = int(tid_k)
            if 0 <= ti_k < max_tid:
                tpl_cnt_lut[ti_k] = int(cnt_v)
        node_c_tr = tpl_cnt_lut[tids_arr]
        is_passive = (nts_arr == 1) | (nts_arr == 2)
        gamma_arr = np.ones(num_nodes, dtype=np.float64)
        passive_seen = is_passive & (node_c_tr > 0)
        if np.any(passive_seen):
            gamma_arr[passive_seen] = 1.0 / (
                1.0 + self.beta * np.log1p(node_c_tr[passive_seen].astype(np.float64))
            )
        pub_hub_arr = is_passive & (node_c_tr > self.hub_train_count_threshold)
        subj_or_unseen_arr = (nts_arr == 0) | (node_c_tr == 0)

        deg_tracker = NativeCappedCausalDegreeTracker(
            num_nodes=num_nodes,
            bridge_max_deg=self.bridge_max_deg,
            hub_deg=self.hub_degree_threshold,
        )
        try:
            active_comps: dict[int, _ActiveComp] = {}
            next_comp_id = 0
            min_close_ts = (1 << 62)
            node_to_active_comps: dict[int, list[int]] = {}
            seed_node_comps: dict[int, list[tuple[int, int]]] = {}
            bridge_contacts: dict[int, list[tuple[int, int, int]]] = {}
            prior_bridge_to_node: dict[int, list[tuple[int, int]]] = {}
            prior_entry_count = 0

            causal_node_max_arr = np.full(num_nodes, float("-inf"), dtype=np.float64)
            seen_mask = np.zeros(num_nodes, dtype=np.bool_)

            settled_subgraphs: list[dict[str, Any]] = []
            alerted_nodes_first_ts: dict[int, int] = {}
            n_candidate_edges = 0
            direct_bridge_merges = 0
            cn_bridge_merges = 0
            span_rejected_merges = 0

            bridge_diag: dict[str, int] = {
                "shared_ep_attempts": 0,
                "shared_ep_already_same_root": 0,
                "shared_ep_merged": 0,
                "shared_ep_span_rejected": 0,
                "dir_attempts": 0,
                "dir_eligible": 0,
                "dir_already_same_root": 0,
                "dir_merged": 0,
                "dir_span_rejected": 0,
                "cn_attempts": 0,
                "cn_eligible": 0,
                "cn_already_same_root": 0,
                "cn_merged_actual": 0,
                "cn_merged_legacy_counter": 0,
                "cn_span_rejected": 0,
                "cn_rejected_seed_hub_seed_arrival": 0,
                "cn_rejected_seed_hub_nonseed_u": 0,
                "cn_rejected_seed_hub_nonseed_v": 0,
                "cn_rejected_seed_hub_prior_record": 0,
                "cn_rejected_cached_other_seed_hub": 0,
                "cn_rejected_bridge_ineligible_at_merge": 0,
                "cn_rejected_window": 0,
            }

            def _refresh_min_close() -> None:
                nonlocal min_close_ts
                if not active_comps:
                    min_close_ts = (1 << 62)
                else:
                    min_close_ts = min(c.close_ts for c in active_comps.values())

            def _can_merge(c1: _ActiveComp, c2: _ActiveComp) -> bool:
                nonlocal span_rejected_merges
                if c1.comp_id == c2.comp_id:
                    return False
                new_min = c1.min_ts if c1.min_ts < c2.min_ts else c2.min_ts
                new_max = c1.max_ts if c1.max_ts > c2.max_ts else c2.max_ts
                if (new_max - new_min) > self.max_span_ticks:
                    span_rejected_merges += 1
                    return False
                return True

            def _merge_comps(id_a: int, id_b: int) -> int:
                nonlocal min_close_ts
                if id_a == id_b:
                    return id_a
                ca = active_comps.get(id_a)
                cb = active_comps.get(id_b)
                if ca is None or cb is None:
                    return id_a if ca is not None else id_b
                if not _can_merge(ca, cb):
                    return id_a
                if ca.comp_id > cb.comp_id:
                    ca, cb = cb, ca
                ca.min_ts = min(ca.min_ts, cb.min_ts)
                ca.max_ts = max(ca.max_ts, cb.max_ts)
                ca.close_ts = ca.min_ts + self.max_span_ticks + self.bridge_horizon_ticks
                if ca.close_ts < min_close_ts:
                    min_close_ts = ca.close_ts
                ca.seed_edges.extend(cb.seed_edges)
                ca.seed_nodes.update(cb.seed_nodes)
                del active_comps[cb.comp_id]
                for sn in cb.seed_nodes:
                    lst = node_to_active_comps.get(sn)
                    if lst is not None:
                        node_to_active_comps[sn] = list(dict.fromkeys(
                            ca.comp_id if cid == cb.comp_id else cid for cid in lst
                        ))
                    slst = seed_node_comps.get(sn)
                    if slst is not None:
                        seed_node_comps[sn] = [
                            (ca.comp_id if cid == cb.comp_id else cid, ts0) for cid, ts0 in slst
                        ]
                return ca.comp_id

            def _finalize_comp(comp: _ActiveComp, settle_ts: int, settled_by: str) -> None:
                node_pair_max_exc: dict[tuple[int, int], float] = {}
                tpl_pair_max_exc: dict[tuple[int, int], float] = {}
                comp_node_max_attr: dict[int, float] = {}
                for u, v, _, au, av, exc in comp.seed_edges:
                    npair = (u, v) if u <= v else (v, u)
                    if exc > node_pair_max_exc.get(npair, -1.0):
                        node_pair_max_exc[npair] = exc
                    tu = int(tids_arr[u])
                    tv = int(tids_arr[v])
                    tpair = (tu, tv) if tu <= tv else (tv, tu)
                    if exc > tpl_pair_max_exc.get(tpair, -1.0):
                        tpl_pair_max_exc[tpair] = exc
                    if au > comp_node_max_attr.get(u, float("-inf")):
                        comp_node_max_attr[u] = au
                    if av > comp_node_max_attr.get(v, float("-inf")):
                        comp_node_max_attr[v] = av

                n_tpl = len(tpl_pair_max_exc)
                if n_tpl < self.min_unique_edges:
                    return
                active_nodes = sorted(w for w, val in comp_node_max_attr.items() if val > tau_ev)
                if len(active_nodes) < self.min_active_nodes:
                    return

                energy = self._compute_energy(list(tpl_pair_max_exc.values()))
                if self.peak_mode == "component_internal_max":
                    sg_peak = float(max(comp_node_max_attr[w] for w in active_nodes))
                else:
                    sg_peak = float(
                        max(
                            float(causal_node_max_arr[w])
                            if causal_node_max_arr[w] > float("-inf")
                            else comp_node_max_attr[w]
                            for w in active_nodes
                        )
                    )

                alert = 1 if (tau_high is not None and sg_peak > tau_high) else 0
                rec = {
                    "comp_id": int(comp.comp_id),
                    "energy": float(energy),
                    "max_active_node_score": float(sg_peak),
                    "alert_peak_anchor": int(alert),
                    "n_raw_edges": len(comp.seed_edges),
                    "n_unique_edges": len(node_pair_max_exc),
                    "n_template_edges": int(n_tpl),
                    "n_active_nodes": len(active_nodes),
                    "active_nodes": active_nodes,
                    "start_ts": int(comp.min_ts),
                    "end_ts": int(comp.max_ts),
                    "close_ts": int(comp.close_ts),
                    "settle_ts": int(settle_ts),
                    "settlement_delay_sec": float(max(0, settle_ts - comp.min_ts)) / float(self.time_scale),
                    "duration_seconds": float(comp.max_ts - comp.min_ts) / float(self.time_scale),
                    "settled_by": settled_by,
                }
                settled_subgraphs.append(rec)
                if alert == 1:
                    for w in active_nodes:
                        prev_t = alerted_nodes_first_ts.get(w)
                        if prev_t is None or settle_ts < prev_t:
                            alerted_nodes_first_ts[w] = int(settle_ts)

            def _prune_prior_bridge(cutoff_ts: int) -> None:
                nonlocal prior_entry_count
                new_cnt = 0
                for x in list(prior_bridge_to_node.keys()):
                    kept_p = [(w, bt) for w, bt in prior_bridge_to_node[x] if bt >= cutoff_ts]
                    if kept_p:
                        prior_bridge_to_node[x] = kept_p
                        new_cnt += len(kept_p)
                    else:
                        del prior_bridge_to_node[x]
                prior_entry_count = new_cnt

            def _settle_expired(strict_gt_ts: int, batch_close_ts: int) -> None:
                expired_ids = [
                    cid for cid, comp in active_comps.items() if strict_gt_ts > comp.close_ts
                ]
                if not expired_ids:
                    return
                expired_ids.sort()
                expired_set = set(expired_ids)
                for cid in expired_ids:
                    comp = active_comps.pop(cid)
                    _finalize_comp(comp, settle_ts=batch_close_ts, settled_by="horizon_expired")
                _refresh_min_close()
                for sn in list(node_to_active_comps.keys()):
                    kept = [c for c in node_to_active_comps[sn] if c not in expired_set and c in active_comps]
                    if kept:
                        node_to_active_comps[sn] = kept
                    else:
                        del node_to_active_comps[sn]
                for sn in list(seed_node_comps.keys()):
                    kept_s = [(c, ts0) for c, ts0 in seed_node_comps[sn] if c not in expired_set and c in active_comps]
                    if kept_s:
                        seed_node_comps[sn] = kept_s
                    else:
                        del seed_node_comps[sn]
                cutoff = strict_gt_ts - (self.max_span_ticks + self.bridge_horizon_ticks)
                for w in list(bridge_contacts.keys()):
                    kept_b = [
                        (sn, cid, bt) for sn, cid, bt in bridge_contacts[w]
                        if bt >= cutoff and cid in active_comps
                    ]
                    if kept_b:
                        bridge_contacts[w] = kept_b
                    else:
                        del bridge_contacts[w]
                _prune_prior_bridge(cutoff)

            def _is_bridge_eligible(node: int) -> bool:
                if bool(pub_hub_arr[node]) or deg_tracker.is_deg_hub(node):
                    return False
                if not deg_tracker.is_bridge_deg_ok(node):
                    return False
                if self.bridge_subject_or_unseen_only and not bool(subj_or_unseen_arr[node]):
                    return False
                return True

            def _is_hub(node: int) -> bool:
                return bool(pub_hub_arr[node]) or deg_tracker.is_deg_hub(node)

            # ---- Main Causal Microbatch Loop ----
            for b0 in range(0, n_ev, bs):
                b1 = min(n_ev, b0 + bs)
                sb = s[b0:b1]
                db = d[b0:b1]
                tb = t[b0:b1]
                scb = sc[b0:b1]
                batch_close_ts = int(tb[-1])
                batch_start_ts = int(tb[0])

                # Step 1: Update causal D1 degree tracker with current microbatch
                deg_tracker.update_batch(sb, db, tb)
                flags_b = deg_tracker.query_batch_flags(sb, db)

                gu_b = gamma_arr[sb]
                gv_b = gamma_arr[db]
                pos_b = scb > 0.0
                au_b = np.where(pos_b, scb * gu_b, scb)
                av_b = np.where(pos_b, scb * gv_b, scb)
                edge_eff_b = np.where(pos_b, scb * np.sqrt(gu_b * gv_b), scb)
                max_a_b = np.maximum(au_b, av_b)
                is_seed_b = (edge_eff_b > tau_ev) & (max_a_b > tau_ev)

                hub_u_b = pub_hub_arr[sb] | ((flags_b & 1) != 0)
                hub_v_b = pub_hub_arr[db] | ((flags_b & 2) != 0)
                br_u_b = (~hub_u_b) & ((flags_b & 4) != 0)
                br_v_b = (~hub_v_b) & ((flags_b & 8) != 0)
                if self.bridge_subject_or_unseen_only:
                    br_u_b = br_u_b & subj_or_unseen_arr[sb]
                    br_v_b = br_v_b & subj_or_unseen_arr[db]

                can_expire = bool(active_comps) and (batch_close_ts > min_close_ts)
                has_seed = bool(np.any(is_seed_b))

                if (not can_expire) and (not has_seed) and (not seed_node_comps):
                    # Fast vectorized benign microbatch (100% bit-identical to per-event loop)
                    seen_mask[sb] = True
                    seen_mask[db] = True
                    np.maximum.at(causal_node_max_arr, sb, au_b)
                    np.maximum.at(causal_node_max_arr, db, av_b)
                    if self.enable_causal_bridge:
                        cand_br = np.flatnonzero((sb != db) & (br_u_b | br_v_b))
                        if cand_br.size > 0:
                            u_sub = sb[cand_br].tolist()
                            v_sub = db[cand_br].tolist()
                            t_sub = tb[cand_br].tolist()
                            hu_sub = hub_u_b[cand_br].tolist()
                            hv_sub = hub_v_b[cand_br].tolist()
                            bu_sub = br_u_b[cand_br].tolist()
                            bv_sub = br_v_b[cand_br].tolist()
                            for u, v, ti, hub_u, hub_v, br_u, br_v in zip(
                                u_sub, v_sub, t_sub, hu_sub, hv_sub, bu_sub, bv_sub
                            ):
                                if br_v:
                                    if self.guard_cn_seed_endpoint_nonhub and hub_u:
                                        bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                                    else:
                                        prior_bridge_to_node.setdefault(u, []).append((v, ti))
                                        prior_entry_count += 1
                                if br_u:
                                    if self.guard_cn_seed_endpoint_nonhub and hub_v:
                                        bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                                    else:
                                        prior_bridge_to_node.setdefault(v, []).append((u, ti))
                                        prior_entry_count += 1
                    if prior_bridge_prune_threshold > 0 and prior_entry_count > prior_bridge_prune_threshold:
                        _prune_prior_bridge(batch_start_ts - (self.max_span_ticks + self.bridge_horizon_ticks))
                    continue

                # Full chronological microbatch loop when any component can expire, any seed arrives,
                # or any active seed node exists.
                sb_l = sb.tolist()
                db_l = db.tolist()
                tb_l = tb.tolist()
                au_l = au_b.tolist()
                av_l = av_b.tolist()
                ee_l = edge_eff_b.tolist()
                seed_l = is_seed_b.tolist()
                hu_l = hub_u_b.tolist()
                hv_l = hub_v_b.tolist()
                bu_l = br_u_b.tolist()
                bv_l = br_v_b.tolist()

                for u, v, ti, au, av, edge_eff, is_seed, hub_u, hub_v, br_u, br_v in zip(
                    sb_l, db_l, tb_l, au_l, av_l, ee_l, seed_l, hu_l, hv_l, bu_l, bv_l
                ):
                    if active_comps and ti > min_close_ts:
                        _settle_expired(ti, batch_close_ts)

                    seen_mask[u] = True
                    seen_mask[v] = True
                    if au > causal_node_max_arr[u]:
                        causal_node_max_arr[u] = au
                    if av > causal_node_max_arr[v]:
                        causal_node_max_arr[v] = av

                    if is_seed:
                        n_candidate_edges += 1
                        exc = max(0.0, edge_eff - tau_ev)
                        cid = next_comp_id
                        next_comp_id += 1
                        c_close = ti + self.max_span_ticks + self.bridge_horizon_ticks
                        comp = _ActiveComp(
                            comp_id=cid,
                            min_ts=ti,
                            max_ts=ti,
                            close_ts=c_close,
                            seed_edges=[(u, v, ti, au, av, exc)],
                            seed_nodes=set(),
                        )
                        if au > tau_ev:
                            comp.seed_nodes.add(u)
                        if av > tau_ev:
                            comp.seed_nodes.add(v)
                        active_comps[cid] = comp
                        if c_close < min_close_ts:
                            min_close_ts = c_close
                        cur_cid = cid

                        for ep, is_h in ((u, hub_u), (v, hub_v)):
                            if is_h:
                                continue
                            prev_cids = node_to_active_comps.get(ep)
                            if prev_cids:
                                for pcid in list(prev_cids):
                                    pcomp = active_comps.get(pcid)
                                    if pcomp is None:
                                        continue
                                    if (ti - pcomp.max_ts) <= self.window_ticks:
                                        bridge_diag["shared_ep_attempts"] += 1
                                        if pcid == cur_cid:
                                            bridge_diag["shared_ep_already_same_root"] += 1
                                            continue
                                        old_c = cur_cid
                                        cur_cid = _merge_comps(cur_cid, pcid)
                                        if cur_cid != old_c or pcid not in active_comps:
                                            bridge_diag["shared_ep_merged"] += 1
                                        else:
                                            bridge_diag["shared_ep_span_rejected"] += 1
                            node_to_active_comps.setdefault(ep, [])
                            if cur_cid not in node_to_active_comps[ep]:
                                node_to_active_comps[ep].append(cur_cid)

                        for ep, ep_attr in ((u, au), (v, av)):
                            if ep_attr <= tau_ev:
                                continue
                            seed_node_comps.setdefault(ep, []).append((cur_cid, ti))
                            if self.enable_causal_bridge:
                                if self.guard_cn_seed_endpoint_nonhub and _is_hub(ep):
                                    if prior_bridge_to_node.get(ep):
                                        bridge_diag["cn_rejected_seed_hub_seed_arrival"] += 1
                                    continue
                                for w_br, bt_prev in prior_bridge_to_node.get(ep, ()):
                                    if (ti - bt_prev) > self.window_ticks:
                                        bridge_diag["cn_rejected_window"] += 1
                                        continue
                                    if self.guard_cn_bridge_recheck_at_merge and not _is_bridge_eligible(w_br):
                                        bridge_diag["cn_rejected_bridge_ineligible_at_merge"] += 1
                                        continue
                                    for other_sn, other_cid, other_bt in list(bridge_contacts.get(w_br, ())):
                                        if other_cid not in active_comps:
                                            continue
                                        if abs(bt_prev - other_bt) > self.window_ticks:
                                            bridge_diag["cn_rejected_window"] += 1
                                            continue
                                        bridge_diag["cn_attempts"] += 1
                                        if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                            bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                            continue
                                        bridge_diag["cn_eligible"] += 1
                                        if other_cid == cur_cid:
                                            bridge_diag["cn_already_same_root"] += 1
                                            continue
                                        old_c = cur_cid
                                        cur_cid = _merge_comps(cur_cid, other_cid)
                                        if cur_cid != old_c or other_cid not in active_comps:
                                            cn_bridge_merges += 1
                                            bridge_diag["cn_merged_actual"] += 1
                                            bridge_diag["cn_merged_legacy_counter"] += 1
                                        else:
                                            bridge_diag["cn_span_rejected"] += 1
                                    bridge_contacts.setdefault(w_br, []).append((ep, cur_cid, bt_prev))

                    elif self.enable_causal_bridge and u != v:
                        u_in_seed = u in seed_node_comps
                        v_in_seed = v in seed_node_comps
                        if u_in_seed and v_in_seed and (not hub_u) and (not hub_v):
                            u_valid = [cid for cid, ts0 in seed_node_comps[u] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                            v_valid = [cid for cid, ts0 in seed_node_comps[v] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                            if u_valid and v_valid:
                                c_u = u_valid[-1]
                                c_v = v_valid[-1]
                                if c_u in active_comps and c_v in active_comps:
                                    bridge_diag["dir_attempts"] += 1
                                    bridge_diag["dir_eligible"] += 1
                                    if c_u == c_v:
                                        bridge_diag["dir_already_same_root"] += 1
                                    else:
                                        _merge_comps(c_u, c_v)
                                        if (c_u not in active_comps) or (c_v not in active_comps):
                                            direct_bridge_merges += 1
                                            bridge_diag["dir_merged"] += 1
                                        else:
                                            bridge_diag["dir_span_rejected"] += 1
                        elif u_in_seed and (not v_in_seed) and br_v:
                            if self.guard_cn_seed_endpoint_nonhub and hub_u:
                                bridge_diag["cn_rejected_seed_hub_nonseed_u"] += 1
                            else:
                                u_valid = [cid for cid, ts0 in seed_node_comps[u] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                                if u_valid:
                                    c_u = u_valid[-1]
                                    for other_sn, other_cid, other_bt in list(bridge_contacts.get(v, ())):
                                        if other_cid not in active_comps:
                                            continue
                                        if (ti - other_bt) > self.window_ticks:
                                            bridge_diag["cn_rejected_window"] += 1
                                            continue
                                        bridge_diag["cn_attempts"] += 1
                                        if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                            bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                            continue
                                        bridge_diag["cn_eligible"] += 1
                                        if other_cid == c_u:
                                            bridge_diag["cn_already_same_root"] += 1
                                            continue
                                        old_c = c_u
                                        c_u = _merge_comps(c_u, other_cid)
                                        if c_u != old_c or other_cid not in active_comps:
                                            bridge_diag["cn_merged_actual"] += 1
                                            if other_cid not in active_comps:
                                                bridge_diag["cn_merged_legacy_counter"] += 1
                                            cn_bridge_merges += 1
                                        else:
                                            bridge_diag["cn_span_rejected"] += 1
                                    bridge_contacts.setdefault(v, []).append((u, c_u, ti))
                                prior_bridge_to_node.setdefault(u, []).append((v, ti))
                                prior_entry_count += 1
                        elif v_in_seed and (not u_in_seed) and br_u:
                            if self.guard_cn_seed_endpoint_nonhub and hub_v:
                                bridge_diag["cn_rejected_seed_hub_nonseed_v"] += 1
                            else:
                                v_valid = [cid for cid, ts0 in seed_node_comps[v] if cid in active_comps and (ti - ts0) <= self.window_ticks]
                                if v_valid:
                                    c_v = v_valid[-1]
                                    for other_sn, other_cid, other_bt in list(bridge_contacts.get(u, ())):
                                        if other_cid not in active_comps:
                                            continue
                                        if (ti - other_bt) > self.window_ticks:
                                            bridge_diag["cn_rejected_window"] += 1
                                            continue
                                        bridge_diag["cn_attempts"] += 1
                                        if self.guard_cn_seed_endpoint_nonhub and _is_hub(other_sn):
                                            bridge_diag["cn_rejected_cached_other_seed_hub"] += 1
                                            continue
                                        bridge_diag["cn_eligible"] += 1
                                        if other_cid == c_v:
                                            bridge_diag["cn_already_same_root"] += 1
                                            continue
                                        old_c = c_v
                                        c_v = _merge_comps(c_v, other_cid)
                                        if c_v != old_c or other_cid not in active_comps:
                                            bridge_diag["cn_merged_actual"] += 1
                                            if other_cid not in active_comps:
                                                bridge_diag["cn_merged_legacy_counter"] += 1
                                            cn_bridge_merges += 1
                                        else:
                                            bridge_diag["cn_span_rejected"] += 1
                                    bridge_contacts.setdefault(u, []).append((v, c_v, ti))
                                prior_bridge_to_node.setdefault(v, []).append((u, ti))
                                prior_entry_count += 1
                        else:
                            if br_v:
                                if self.guard_cn_seed_endpoint_nonhub and hub_u:
                                    bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                                else:
                                    prior_bridge_to_node.setdefault(u, []).append((v, ti))
                                    prior_entry_count += 1
                            if br_u:
                                if self.guard_cn_seed_endpoint_nonhub and hub_v:
                                    bridge_diag["cn_rejected_seed_hub_prior_record"] += 1
                                else:
                                    prior_bridge_to_node.setdefault(v, []).append((u, ti))
                                    prior_entry_count += 1

                if prior_bridge_prune_threshold > 0 and prior_entry_count > prior_bridge_prune_threshold:
                    _prune_prior_bridge(batch_start_ts - (self.max_span_ticks + self.bridge_horizon_ticks))

            unsettled_snapshot = [
                {
                    "comp_id": int(c.comp_id),
                    "min_ts": int(c.min_ts),
                    "max_ts": int(c.max_ts),
                    "close_ts": int(c.close_ts),
                    "n_raw_edges": len(c.seed_edges),
                    "seed_nodes": sorted(c.seed_nodes),
                }
                for c in sorted(active_comps.values(), key=lambda x: x.comp_id)
            ]

            settled_before_eof = len(settled_subgraphs)
            if flush_at_end and active_comps:
                eof_ts = int(t[-1]) if n_ev > 0 else 0
                for cid in sorted(list(active_comps.keys())):
                    comp = active_comps.pop(cid)
                    _finalize_comp(comp, settle_ts=eof_ts, settled_by="eof_flush")

            node_ids = np.flatnonzero(seen_mask).astype(np.int64)
            node_asym_max = causal_node_max_arr[node_ids].copy()
            y_hat = np.array([1 if int(n) in alerted_nodes_first_ts else 0 for n in node_ids.tolist()], dtype=np.int8)
            node_sg_energy = np.zeros(node_ids.size, dtype=np.float64)
            for sg in settled_subgraphs:
                pos = np.searchsorted(node_ids, np.asarray(sg["active_nodes"], dtype=np.int64))
                np.maximum.at(node_sg_energy, pos, float(sg["energy"]))
            offset = max(0.0, float(np.max(node_asym_max))) + 1.0 if node_ids.size else 1.0
            node_scores = node_asym_max.copy()
            in_sg = node_sg_energy > 0.0
            node_scores[in_sg] = offset + node_sg_energy[in_sg]

            return {
                "node_ids": node_ids,
                "y_hat": y_hat,
                "node_scores": node_scores,
                "node_asym_max": node_asym_max,
                "subgraphs": settled_subgraphs,
                "n_settled_before_eof": int(settled_before_eof),
                "n_settled_total": len(settled_subgraphs),
                "n_unsettled_at_end": len(unsettled_snapshot),
                "unsettled_components": unsettled_snapshot,
                "alerted_nodes_first_ts": dict(alerted_nodes_first_ts),
                "n_candidate_edges": int(n_candidate_edges),
                "direct_bridge_merges": int(direct_bridge_merges),
                "cn_bridge_merges": int(cn_bridge_merges),
                "cn_bridge_merges_legacy_counter": int(bridge_diag["cn_merged_legacy_counter"]),
                "span_rejected_merges": int(span_rejected_merges),
                "bridge_diagnostics": dict(bridge_diag),
                "degree_tracker_active_sets": deg_tracker.active_set_count(),
                "degree_tracker_saturated": deg_tracker.saturated_count(),
                "degree_tracker_peak_active_sets": deg_tracker.peak_active_set_count(),
                "degree_tracker_peak_alloc_bytes": deg_tracker.peak_alloc_bytes(),
                "native_fast_path_used": True,
            }
        finally:
            deg_tracker.close()

    def fit_val_only(
        self,
        *,
        train_tpl_counts: Mapping[int, int],
        node_types: np.ndarray,
        node_template_ids: np.ndarray,
        val_src: np.ndarray,
        val_dst: np.ndarray,
        val_t: np.ndarray,
        val_scores: np.ndarray,
        batch_size: int = 2048,
        degree_continuity: str = "D1_reset",
        use_native_degree_tracker: bool = True,
    ) -> dict[str, Any]:
        """Calibrate `tau_ev` and `C1f-max` `tau_high` strictly on benign VAL without accessing TEST."""
        if degree_continuity != "D1_reset":
            raise ValueError(f"fit_val_only supports D1_reset only; got {degree_continuity!r}")
        det_ref = make_default_phase2b_detector()

        val_uniq = np.unique(np.concatenate([val_src, val_dst]))
        val_gamma, _ = compute_gamma_and_train_counts_from_ids(
            val_uniq, node_types, node_template_ids, train_tpl_counts, beta=self.beta
        )
        vs_pos = np.searchsorted(val_uniq, val_src)
        vd_pos = np.searchsorted(val_uniq, val_dst)
        vg_src = val_gamma[vs_pos]
        vg_dst = val_gamma[vd_pos]

        val_sc64 = np.asarray(val_scores, dtype=np.float64)
        val_edge_sc = det_ref._compute_edge_scores(val_sc64, vg_src, vg_dst)
        tau_ev, thr_meta = det_ref._compute_val_threshold(val_edge_sc, val_t)

        val_ev_attr_s = apply_asymmetric_attribution(val_sc64, vg_src, decay_positive_only=True)
        val_ev_attr_d = apply_asymmetric_attribution(val_sc64, vg_dst, decay_positive_only=True)
        val_ev_attr = np.maximum(val_ev_attr_s, val_ev_attr_d)
        win1h_ticks = max(1, int(round(3600.0 * float(self.time_scale))))
        val_bins = (val_t - int(np.min(val_t))) // win1h_ticks
        uniq_b, inv_b = np.unique(val_bins, return_inverse=True)
        w1h_max = np.full(uniq_b.size, float("-inf"), dtype=np.float64)
        np.maximum.at(w1h_max, inv_b, val_ev_attr)
        w1h_desc = np.sort(w1h_max)[::-1]
        val_win1h_top1 = float(w1h_desc[0])
        val_win1h_top2 = float(w1h_desc[1]) if w1h_desc.size >= 2 else float(w1h_desc[0])
        val_n_1h_bins = int(uniq_b.size)

        val_res = self.run_stream(
            src=val_src,
            dst=val_dst,
            t_ns=val_t,
            event_scores=val_sc64,
            node_types=node_types,
            node_template_ids=node_template_ids,
            train_tpl_counts=train_tpl_counts,
            tau_ev=float(tau_ev),
            tau_high=None,
            batch_size=batch_size,
            flush_at_end=True,
            use_native_degree_tracker=use_native_degree_tracker,
        )
        val_subgraphs = val_res["subgraphs"]
        if val_subgraphs:
            top_val_sg = max(val_subgraphs, key=lambda g: (float(g["max_active_node_score"]), float(g["energy"])))
            val_comp_max: float | None = float(top_val_sg["max_active_node_score"])
            val_comp_max_num = val_comp_max
            val_top_sg_summary = {
                "comp_id": int(top_val_sg["comp_id"]),
                "max_active_node_score": float(top_val_sg["max_active_node_score"]),
                "energy": float(top_val_sg["energy"]),
                "n_active_nodes": int(top_val_sg["n_active_nodes"]),
                "n_template_edges": int(top_val_sg["n_template_edges"]),
                "settled_by": str(top_val_sg["settled_by"]),
                "active_nodes": [int(x) for x in top_val_sg["active_nodes"]],
            }
        else:
            val_comp_max = None
            val_comp_max_num = 0.0
            val_top_sg_summary = None

        val_c1f_max_ref = max(val_comp_max_num, val_win1h_top2)
        val_c1f_max_floor_used = bool(val_comp_max is None or val_win1h_top2 >= val_comp_max_num)
        if val_comp_max is None:
            peak_source = "val_win1h_top2_empty_val_comp"
        elif val_comp_max_num > val_win1h_top2:
            peak_source = "val_comp_peak"
        else:
            peak_source = "val_win1h_top2_floor"
        tau_high = float(self.peak_anchor_alpha * val_c1f_max_ref)

        return {
            "degree_continuity": degree_continuity,
            "peak_mode": self.peak_mode,
            "guard_cn_seed_endpoint_nonhub": self.guard_cn_seed_endpoint_nonhub,
            "guard_cn_bridge_recheck_at_merge": self.guard_cn_bridge_recheck_at_merge,
            "hub_degree_threshold": self.hub_degree_threshold,
            "hub_train_count_threshold": self.hub_train_count_threshold,
            "bridge_max_deg": self.bridge_max_deg,
            "peak_anchor_alpha": self.peak_anchor_alpha,
            "tau_ev": float(tau_ev),
            "tau_ev_meta": thr_meta,
            "val_comp_peak": val_comp_max,
            "val_comp_max_peak": float(val_comp_max_num),
            "val_win1h_top1": float(val_win1h_top1),
            "val_win1h_top2": float(val_win1h_top2),
            "val_n_1h_bins": val_n_1h_bins,
            "val_c1f_max_ref": float(val_c1f_max_ref),
            "val_c1f_max_floor_used": val_c1f_max_floor_used,
            "val_peak_source": peak_source,
            "val_empty_components": bool(len(val_subgraphs) == 0),
            "val_top_component": val_top_sg_summary,
            "tau_high": float(tau_high),
            "val_n_candidate_edges": int(val_res["n_candidate_edges"]),
            "val_qualifying_subgraphs": len(val_subgraphs),
            "val_n_settled_before_eof": int(val_res["n_settled_before_eof"]),
            "val_n_unsettled_at_end": int(val_res["n_unsettled_at_end"]),
            "val_direct_bridge_merges": int(val_res["direct_bridge_merges"]),
            "val_cn_bridge_merges": int(val_res["cn_bridge_merges"]),
            "val_span_rejected_merges": int(val_res["span_rejected_merges"]),
            "val_bridge_diagnostics": val_res["bridge_diagnostics"],
            "val_subgraphs": val_subgraphs,
        }

    def fit_val_and_detect(
        self,
        *,
        train_tpl_counts: Mapping[int, int],
        node_types: np.ndarray,
        node_template_ids: np.ndarray,
        val_src: np.ndarray,
        val_dst: np.ndarray,
        val_t: np.ndarray,
        val_scores: np.ndarray,
        test_src: np.ndarray,
        test_dst: np.ndarray,
        test_t: np.ndarray,
        test_scores: np.ndarray,
        batch_size: int = 2048,
        flush_at_end: bool = True,
        degree_continuity: str = "D1_reset",  # "D1_reset" | "D1_cont"
        train_src: np.ndarray | None = None,
        train_dst: np.ndarray | None = None,
        train_t: np.ndarray | None = None,
        initial_train_deg_tracker: CappedCausalDegreeTracker | None = None,
    ) -> dict[str, Any]:
        """Fit `tau_ev` & `C1f-max` `tau_high` strictly on VAL using causal streaming, then detect on TEST."""
        if degree_continuity not in ("D1_reset", "D1_cont"):
            raise ValueError(f"Unsupported degree_continuity={degree_continuity!r}")
        det_ref = make_default_phase2b_detector()

        val_uniq = np.unique(np.concatenate([val_src, val_dst]))
        val_gamma, _ = compute_gamma_and_train_counts_from_ids(
            val_uniq, node_types, node_template_ids, train_tpl_counts, beta=self.beta
        )
        vs_pos = np.searchsorted(val_uniq, val_src)
        vd_pos = np.searchsorted(val_uniq, val_dst)
        vg_src = val_gamma[vs_pos]
        vg_dst = val_gamma[vd_pos]

        val_edge_sc = det_ref._compute_edge_scores(val_scores.astype(np.float64), vg_src, vg_dst)
        tau_ev, _ = det_ref._compute_val_threshold(val_edge_sc, val_t)

        val_ev_attr_s = apply_asymmetric_attribution(val_scores.astype(np.float64), vg_src, decay_positive_only=True)
        val_ev_attr_d = apply_asymmetric_attribution(val_scores.astype(np.float64), vg_dst, decay_positive_only=True)
        val_ev_attr = np.maximum(val_ev_attr_s, val_ev_attr_d)
        win1h_ticks = max(1, int(round(3600.0 * float(self.time_scale))))
        val_bins = (val_t - int(np.min(val_t))) // win1h_ticks
        uniq_b, inv_b = np.unique(val_bins, return_inverse=True)
        w1h_max = np.full(uniq_b.size, float("-inf"), dtype=np.float64)
        np.maximum.at(w1h_max, inv_b, val_ev_attr)
        w1h_desc = np.sort(w1h_max)[::-1]
        val_win1h_top2 = float(w1h_desc[1]) if w1h_desc.size >= 2 else float(w1h_desc[0])

        val_init_tracker: CappedCausalDegreeTracker | None = None
        if degree_continuity == "D1_cont":
            if initial_train_deg_tracker is not None:
                val_init_tracker = initial_train_deg_tracker
            else:
                if train_src is None or train_dst is None:
                    raise ValueError("D1_cont requires train_src/train_dst or initial_train_deg_tracker")
                val_init_tracker = CappedCausalDegreeTracker(
                    bridge_max_deg=self.bridge_max_deg, hub_deg=self.hub_degree_threshold
                )
                val_init_tracker.update_split_stream(train_src, train_dst, train_t, batch_size=batch_size)

        val_res = self.run_stream(
            src=val_src, dst=val_dst, t_ns=val_t, event_scores=val_scores,
            node_types=node_types, node_template_ids=node_template_ids,
            train_tpl_counts=train_tpl_counts, tau_ev=tau_ev, tau_high=None,
            batch_size=batch_size, flush_at_end=True,
            initial_deg_tracker=val_init_tracker,
            return_final_deg_tracker=(degree_continuity == "D1_cont"),
        )
        val_comp_max = (
            float(max(sg["max_active_node_score"] for sg in val_res["subgraphs"]))
            if val_res["subgraphs"]
            else 0.0
        )
        val_c1f_max_ref = max(val_comp_max, val_win1h_top2)
        tau_high = float(self.peak_anchor_alpha * val_c1f_max_ref)

        te_init_tracker = val_res["final_deg_tracker"] if degree_continuity == "D1_cont" else None
        te_res = self.run_stream(
            src=test_src, dst=test_dst, t_ns=test_t, event_scores=test_scores,
            node_types=node_types, node_template_ids=node_template_ids,
            train_tpl_counts=train_tpl_counts, tau_ev=tau_ev, tau_high=tau_high,
            batch_size=batch_size, flush_at_end=flush_at_end,
            initial_deg_tracker=te_init_tracker,
            return_final_deg_tracker=False,
        )
        n_alert_sg = sum(1 for sg in te_res["subgraphs"] if sg["alert_peak_anchor"] == 1)
        return {
            "track": f"full_causal_{self.peak_mode}",
            "degree_mode": "D1_capped_cont" if degree_continuity == "D1_cont" else "D1_capped",
            "degree_continuity": degree_continuity,
            "peak_mode": self.peak_mode,
            "guard_cn_seed_endpoint_nonhub": self.guard_cn_seed_endpoint_nonhub,
            "guard_cn_bridge_recheck_at_merge": self.guard_cn_bridge_recheck_at_merge,
            "tau_ev": float(tau_ev),
            "tau_high": float(tau_high),
            "val_comp_max_peak": float(val_comp_max),
            "val_win1h_top2": float(val_win1h_top2),
            "val_qualifying_subgraphs": len(val_res["subgraphs"]),
            "val_subgraphs": val_res["subgraphs"],
            "val_bridge_diagnostics": val_res["bridge_diagnostics"],
            "test_n_candidate_edges": int(te_res["n_candidate_edges"]),
            "test_n_qualifying_subgraphs": len(te_res["subgraphs"]),
            "test_n_settled_before_eof": int(te_res["n_settled_before_eof"]),
            "test_n_unsettled_at_end": int(te_res["n_unsettled_at_end"]),
            "test_n_alerted_subgraphs": int(n_alert_sg),
            "test_direct_bridge_merges": int(te_res["direct_bridge_merges"]),
            "test_cn_bridge_merges": int(te_res["cn_bridge_merges"]),
            "test_cn_bridge_merges_legacy_counter": int(te_res["cn_bridge_merges_legacy_counter"]),
            "test_span_rejected_merges": int(te_res["span_rejected_merges"]),
            "test_bridge_diagnostics": te_res["bridge_diagnostics"],
            "node_ids": te_res["node_ids"],
            "y_hat": te_res["y_hat"],
            "node_scores": te_res["node_scores"],
            "node_asym_max": te_res["node_asym_max"],
            "subgraphs": te_res["subgraphs"],
            "alerted_nodes_first_ts": te_res["alerted_nodes_first_ts"],
        }
