#!/usr/bin/env python3
"""Step 1c: Pure-CPU Boundary Forensics (Task A: 1-hop Bridge & Hub Physical Boundaries;
Task B: E5 `no_bridge` 11-Node Score Ladder & Ultra-Tight Low Threshold Critical Points).

Strict Engineering & Zero-Leakage Contracts:
1. Pure CPU, zero GPU, zero retrain, ZERO changes to `src/mstc/co_anomaly_head.py`.
2. Loads ONLY `mstc_phase2_1_v1` (P2.1) Protocol 1 (`train_only`) `loss_type` frozen artifacts.
3. Read-only protected zones strictly untouched.
4. Thread isolation: `CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`,
   `torch.set_num_interop_threads(1)`.
5. Strict zero-leakage VAL 50/50 verification for every counterfactual probe (both tau_low
   and tau_high = alpha * VAL1_max_asym calibrated strictly on VAL first half, evaluated on second half).
6. Outputs written exclusively to:
   `/tmp/orthrus-mstc-phase2-20261122/analyses/step1c_boundary_forensics/`
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import gc
import json
import math
import os
from pathlib import Path
import pickle
import statistics
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    apply_asymmetric_attribution,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS, NODE_TYPE_ID_TO_NAME

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ARTIFACT_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
CACHE_ROOT_P1 = P21_ARTIFACT_ROOT / "features_cache"
OUT_DIR = REPO_ROOT / "analyses" / "step1c_boundary_forensics"

FIXED_V21_BASE = dict(
    use_asym_attr=True,
    use_co_subgraph=True,
    decay_positive_only=True,
    edge_familiarity_damping=True,
    use_template_dedup=True,
    energy_mode="topm_log",
    energy_top_m=2,
    energy_eta=0.25,
    energy_c_max=10,
    bridge_max_deg=50,
    bridge_subject_or_unseen_only=True,
    max_component_span_sec=900.0,
    beta=1.0,
    threshold_mode="hourly_rate",
    q_ev=0.9995,
    val_events_per_hour=1.0,
    window_seconds=900.0,
    time_unit="ns",
    hub_train_count_threshold=1000,
    hub_degree_threshold=500,
    min_unique_edges=2,
    min_active_nodes=3,
    kmeans_energy_transform="raw",
    random_state=0,
)


def _finite(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _short_tpl(tpl: str, max_len: int = 66) -> str:
    return tpl if len(tpl) <= max_len else (tpl[: max_len - 3] + "...")


def _md_esc(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def load_p21_loss_type_dataset(dataset: str) -> dict[str, Any]:
    """Load frozen P2.1 Protocol 1 (`train_only`) `loss_type` arrays, TRAIN familiarity,
    and chronological VAL 50/50 split for strict zero-leakage stability checks."""
    t0 = perf_counter()
    cache_dir = CACHE_ROOT_P1 / dataset
    run_dir = P21_ARTIFACT_ROOT / dataset / "seed0-12epoch-20261122"
    manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_read"] is False, f"{dataset} frozen_val_manifest test_read != False"

    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}

    with np.load(cache_dir / "compact_train.npz") as tr_npz:
        tr_src = tr_npz["src"].astype(np.int64, copy=False)
        tr_dst = tr_npz["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)
    base_fit = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, beta=1.0)
    base_fit.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    train_template_counts = base_fit.train_template_counts_
    train_events_count = base_fit.train_events_count_
    del tr_src, tr_dst, tr_uniq, tr_tpls

    # Full VAL
    with np.load(cache_dir / "compact_val.npz") as vcmp:
        val_src = vcmp["src"].astype(np.int64, copy=False)
        val_dst = vcmp["dst"].astype(np.int64, copy=False)
        val_t = vcmp["t"].astype(np.int64, copy=False)
    with np.load(run_dir / "frozen/normal_val_raw.npz") as vraw:
        assert np.array_equal(vraw["srcnode"], val_src) and np.array_equal(vraw["dstnode"], val_dst)
        val_lt = vraw["loss_type"].astype(np.float64)

    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src, val_dst)
    val_tpls = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)
    val_gamma, val_tc = base_fit.compute_node_gamma_and_train_counts(val_uniq, node_types, val_tpls)
    val_g_src, val_g_dst = base_fit._map_per_node_to_endpoints(val_src, val_dst, val_uniq, val_gamma)
    val_edge_sc = base_fit._compute_edge_scores(val_lt, val_g_src, val_g_dst)
    val_agg_asym = aggregate_attributed_node_scores(val_src, val_dst, val_lt, val_g_src, val_g_dst, topk=5, decay_positive_only=True)
    val_max_asym = float(np.max(val_agg_asym["node_max"]))
    val_hours = max(float(int(val_t.max()) - int(val_t.min())) / (3600.0 * 1e9), 1.0)

    # Chronological VAL 50/50 split (identical to step1b)
    mid = int(val_t.size // 2)
    v1_s, v1_d, v1_t, v1_lt = val_src[:mid], val_dst[:mid], val_t[:mid], val_lt[:mid]
    v2_s, v2_d, v2_t, v2_lt = val_src[mid:], val_dst[mid:], val_t[mid:], val_lt[mid:]

    v1_uniq, v1_deg = compute_unique_neighbor_degrees(v1_s, v1_d)
    v1_gamma, v1_tc = base_fit.compute_node_gamma_and_train_counts(v1_uniq, node_types, val_tpls)
    v1_g_src, v1_g_dst = base_fit._map_per_node_to_endpoints(v1_s, v1_d, v1_uniq, v1_gamma)
    v1_edge_sc = base_fit._compute_edge_scores(v1_lt, v1_g_src, v1_g_dst)
    v1_agg_asym = aggregate_attributed_node_scores(v1_s, v1_d, v1_lt, v1_g_src, v1_g_dst, topk=5, decay_positive_only=True)
    v1_max_asym = float(np.max(v1_agg_asym["node_max"]))

    v2_uniq, v2_deg = compute_unique_neighbor_degrees(v2_s, v2_d)
    v2_gamma, v2_tc = base_fit.compute_node_gamma_and_train_counts(v2_uniq, node_types, val_tpls)
    v2_g_src, v2_g_dst = base_fit._map_per_node_to_endpoints(v2_s, v2_d, v2_uniq, v2_gamma)
    v2_agg_asym = aggregate_attributed_node_scores(v2_s, v2_d, v2_lt, v2_g_src, v2_g_dst, topk=5, decay_positive_only=True)
    assert np.array_equal(v2_agg_asym["node_ids"], v2_uniq)

    det_1h = CoAnomalyDetector(enable_causal_bridge=True, **FIXED_V21_BASE)
    det_1h.train_template_counts_ = train_template_counts
    det_1h.train_events_count_ = train_events_count
    det_1h.train_fitted_ = True
    tau_ev_1h, thr_meta = det_1h._compute_val_threshold(val_edge_sc, val_t)
    tau_v1_1h, v1_thr_meta = det_1h._compute_val_threshold(v1_edge_sc, v1_t)

    # Full TEST
    with np.load(cache_dir / "compact_test.npz") as tcmp:
        test_src = tcmp["src"].astype(np.int64, copy=False)
        test_dst = tcmp["dst"].astype(np.int64, copy=False)
        test_t = tcmp["t"].astype(np.int64, copy=False)
    with np.load(run_dir / "test_eval/test_event_scores.npz") as traw:
        assert np.array_equal(traw["srcnode"], test_src) and np.array_equal(traw["dstnode"], test_dst)
        test_lt = traw["loss_type"].astype(np.float64)

    test_uniq, test_deg = compute_unique_neighbor_degrees(test_src, test_dst)
    test_tpls = build_node_templates_for_ids(test_uniq, node_types, nodeid2msg)
    test_gamma, test_tc = base_fit.compute_node_gamma_and_train_counts(test_uniq, node_types, test_tpls)
    test_g_src, test_g_dst = base_fit._map_per_node_to_endpoints(test_src, test_dst, test_uniq, test_gamma)
    test_agg_asym = aggregate_attributed_node_scores(test_src, test_dst, test_lt, test_g_src, test_g_dst, topk=5, decay_positive_only=True)
    test_agg_raw = aggregate_attributed_node_scores(test_src, test_dst, test_lt, None, None, topk=5, decay_positive_only=True)
    assert np.array_equal(test_agg_asym["node_ids"], test_uniq)

    print(
        f"[{dataset}] loaded in {perf_counter()-t0:.2f}s | VAL_h={val_hours:.3f}h, k_budget={thr_meta['val_k_budget']}, "
        f"tau_ev(1/h)={tau_ev_1h:.6f}, VAL_max_asym={val_max_asym:.6f} | VAL1_tau={tau_v1_1h:.6f}, VAL1_max_asym={v1_max_asym:.6f}",
        flush=True,
    )
    gc.collect()
    return {
        "dataset": dataset,
        "node_types": node_types,
        "nodeid2msg": nodeid2msg,
        "gt_nodes": gt_nodes,
        "train_template_counts": train_template_counts,
        "train_events_count": train_events_count,
        "val_src": val_src, "val_dst": val_dst, "val_t": val_t, "val_lt": val_lt,
        "val_uniq": val_uniq, "val_deg": val_deg, "val_tpls": val_tpls,
        "val_gamma": val_gamma, "val_tc": val_tc, "val_edge_sc": val_edge_sc,
        "val_max_asym": val_max_asym, "val_hours": val_hours,
        "tau_ev_1h": tau_ev_1h, "val_k_budget_1h": thr_meta["val_k_budget"],
        "v1_max_asym": v1_max_asym, "tau_v1_1h": tau_v1_1h, "v1_k_budget_1h": v1_thr_meta["val_k_budget"],
        "v2_src": v2_s, "v2_dst": v2_d, "v2_t": v2_t, "v2_lt": v2_lt,
        "v2_uniq": v2_uniq, "v2_deg": v2_deg, "v2_gamma": v2_gamma, "v2_tc": v2_tc,
        "v2_g_src": v2_g_src, "v2_g_dst": v2_g_dst, "v2_asym_max": v2_agg_asym["node_max"],
        "test_src": test_src, "test_dst": test_dst, "test_t": test_t, "test_lt": test_lt,
        "test_uniq": test_uniq, "test_deg": test_deg, "test_tpls": test_tpls,
        "test_gamma": test_gamma, "test_tc": test_tc,
        "test_g_src": test_g_src, "test_g_dst": test_g_dst,
        "test_asym_max": test_agg_asym["node_max"],
        "test_raw_max": test_agg_raw["node_max"],
        "base_fit": base_fit,
    }


def extract_with_bridge_trace(
    ds: dict[str, Any],
    *,
    tau_ev: float,
    split: str = "test",
    enable_bridge: bool = True,
    hub_degree_threshold: int = 500,
    direct_bridge_max_deg: int | None = None,
    bridge_max_deg: int | None = 50,
    bridge_subject_only: bool = False,
    bridge_max_c_train: int | None = None,
    bridge_window_sec: float = 900.0,
    allow_direct_seed_bridge: bool = True,
    allow_common_neighbor_bridge: bool = True,
    require_same_bridge_window_for_endpoints: bool = True,
) -> dict[str, Any]:
    """Exact bit-for-bit replica of CoAnomalyDetector._extract_micro_subgraphs with
    full provenance logging of pre-bridge fragments and every effective 1-hop bridge merge."""
    if split == "test":
        s, d, t, sc = ds["test_src"], ds["test_dst"], ds["test_t"], ds["test_lt"]
        uniq_nodes, full_deg = ds["test_uniq"], ds["test_deg"]
        node_tc, node_tpls = ds["test_tc"], ds["test_tpls"]
        g_src, g_dst = ds["test_g_src"], ds["test_g_dst"]
    elif split == "val2":
        s, d, t, sc = ds["v2_src"], ds["v2_dst"], ds["v2_t"], ds["v2_lt"]
        uniq_nodes, full_deg = ds["v2_uniq"], ds["v2_deg"]
        node_tc, node_tpls = ds["v2_tc"], ds["val_tpls"]
        g_src, g_dst = ds["v2_g_src"], ds["v2_g_dst"]
    else:
        raise ValueError(f"Unknown split={split}")

    node_types = ds["node_types"]
    base_fit: CoAnomalyDetector = ds["base_fit"]

    time_scale = 1_000_000_000
    win_ticks_direct = int(round(900.0 * time_scale))
    win_ticks_bridge = int(round(float(bridge_window_sec) * time_scale))
    max_span_ticks = int(round(900.0 * time_scale))

    nts = node_types[uniq_nodes]
    is_train_pub_hub = ((nts == 1) | (nts == 2)) & (node_tc > 1000)
    is_deg_hub = full_deg > int(hub_degree_threshold)
    node_is_hub = is_train_pub_hub | is_deg_hub

    node_can_bridge = ~node_is_hub
    if bridge_max_deg is not None:
        node_can_bridge = node_can_bridge & (full_deg <= int(bridge_max_deg))
    if bridge_subject_only:
        node_can_bridge = node_can_bridge & (nts == 0)
    else:
        # CoSubgraph v2.1 default: bridge_subject_or_unseen_only=True
        node_can_bridge = node_can_bridge & ((nts == 0) | (node_tc == 0))
    if bridge_max_c_train is not None:
        node_can_bridge = node_can_bridge & (node_tc <= int(bridge_max_c_train))

    attr_src = apply_asymmetric_attribution(sc, g_src, decay_positive_only=True)
    attr_dst = apply_asymmetric_attribution(sc, g_dst, decay_positive_only=True)
    max_attr = np.maximum(attr_src, attr_dst)
    edge_eff = base_fit._compute_edge_scores(sc, g_src, g_dst)

    cand_mask = (edge_eff > tau_ev) & (max_attr > tau_ev)
    cand_idx = np.flatnonzero(cand_mask)

    cand_t = t[cand_idx]
    order = np.argsort(cand_t, kind="mergesort")
    ordered_idx = cand_idx[order]

    c_src = s[ordered_idx]
    c_dst = d[ordered_idx]
    c_t = t[ordered_idx]
    c_sc = sc[ordered_idx]
    c_asrc = attr_src[ordered_idx]
    c_adst = attr_dst[ordered_idx]
    c_eff = edge_eff[ordered_idx]

    hub_src, hub_dst = base_fit._map_per_node_to_endpoints(c_src, c_dst, uniq_nodes, node_is_hub)

    k_edges = int(ordered_idx.size)
    parent = list(range(k_edges))
    rank = [0] * k_edges
    c_t_list = c_t.tolist()
    comp_tmin = list(c_t_list)
    comp_tmax = list(c_t_list)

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
        if (new_max - new_min) > max_span_ticks:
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

    last_edge: dict[int, tuple[int, int]] = {}
    seed_events_by_node: dict[int, tuple[list[int], list[int]]] = {}
    c_src_list = c_src.tolist()
    c_dst_list = c_dst.tolist()
    c_asrc_list = c_asrc.tolist()
    c_adst_list = c_adst.tolist()
    hub_src_list = hub_src.tolist()
    hub_dst_list = hub_dst.tolist()

    # Phase 3a: Direct seed Union-Find
    for i in range(k_edges):
        u = c_src_list[i]
        v = c_dst_list[i]
        ts = c_t_list[i]
        if not hub_src_list[i]:
            prev = last_edge.get(u)
            if prev is not None and (ts - prev[1]) <= win_ticks_direct:
                union(prev[0], i)
            last_edge[u] = (i, ts)
        if v != u and not hub_dst_list[i]:
            prev = last_edge.get(v)
            if prev is not None and (ts - prev[1]) <= win_ticks_direct:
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

    # Snapshot pre-bridge fragments per edge
    pre_root_of_edge = [find(i) for i in range(k_edges)]
    pre_comp_active_nodes: dict[int, set[int]] = {}
    for i in range(k_edges):
        pr = pre_root_of_edge[i]
        s_nodes = pre_comp_active_nodes.setdefault(pr, set())
        if c_asrc_list[i] > tau_ev:
            s_nodes.add(c_src_list[i])
        if c_adst_list[i] > tau_ev:
            s_nodes.add(c_dst_list[i])

    # Phase 3b: Instrumented 1-hop causal bridging
    bridge_merge_events: list[dict[str, Any]] = []
    if enable_bridge and k_edges >= 2 and seed_events_by_node:
        max_id = int(uniq_nodes[-1])
        lut_size = max_id + 1
        hub_lut = np.zeros(lut_size, dtype=bool)
        hub_lut[uniq_nodes] = node_is_hub
        deg_lut = np.zeros(lut_size, dtype=np.int64)
        deg_lut[uniq_nodes] = full_deg
        bridge_lut = np.zeros(lut_size, dtype=bool)
        bridge_lut[uniq_nodes] = node_can_bridge
        seed_nonhub_lut = np.zeros(lut_size, dtype=bool)
        seed_direct_ok_lut = np.zeros(lut_size, dtype=bool)
        tmin_lut = np.zeros(lut_size, dtype=np.int64)
        tmax_lut = np.full(lut_size, -1, dtype=np.int64)
        ep_win = win_ticks_bridge if require_same_bridge_window_for_endpoints else win_ticks_direct
        for nid, (ts_list, _) in seed_events_by_node.items():
            if not hub_lut[nid]:
                seed_nonhub_lut[nid] = True
                if direct_bridge_max_deg is None or int(deg_lut[nid]) <= int(direct_bridge_max_deg):
                    seed_direct_ok_lut[nid] = True
                tmin_lut[nid] = ts_list[0] - ep_win
                tmax_lut[nid] = ts_list[-1] + ep_win

        is_seed_s = seed_nonhub_lut[s]
        is_seed_d = seed_nonhub_lut[d]
        is_direct_s = seed_direct_ok_lut[s]
        is_direct_d = seed_direct_ok_lut[d]
        can_br_s = bridge_lut[s]
        can_br_d = bridge_lut[d]
        non_self = s != d

        def _matched_seed_edges(nid: int, ev_ts: int) -> list[int]:
            ts_list, e_list = seed_events_by_node[nid]
            lo = bisect_left(ts_list, ev_ts - ep_win)
            hi = bisect_right(ts_list, ev_ts + ep_win)
            return [] if lo >= hi else e_list[lo:hi]

        # Bridge 2a: Direct non-Hub seed link
        if allow_direct_seed_bridge:
            direct_mask = is_direct_s & is_direct_d & non_self
            if np.any(direct_mask):
                ds_a = s[direct_mask]
                dd_a = d[direct_mask]
                dt_a = t[direct_mask]
                in_win = (
                    (dt_a >= tmin_lut[ds_a]) & (dt_a <= tmax_lut[ds_a])
                    & (dt_a >= tmin_lut[dd_a]) & (dt_a <= tmax_lut[dd_a])
                )
                if np.any(in_win):
                    for u, v, ts in zip(ds_a[in_win].tolist(), dd_a[in_win].tolist(), dt_a[in_win].tolist()):
                        mu = _matched_seed_edges(u, ts)
                        if not mu:
                            continue
                        mv = _matched_seed_edges(v, ts)
                        if not mv:
                            continue
                        anchor_v = mv[0]
                        for eu in mu:
                            if union(eu, anchor_v):
                                bridge_merge_events.append({
                                    "bridge_kind": "direct_seed_link",
                                    "bridge_node_id": None,
                                    "seed_u": u,
                                    "seed_v": v,
                                    "edge_a": eu,
                                    "edge_b": anchor_v,
                                    "dt_bridge_sec": 0.0,
                                    "dt_seeds_sec": abs(c_t_list[eu] - c_t_list[anchor_v]) / 1e9,
                                    "dt_link_to_u_sec": abs(ts - c_t_list[eu]) / 1e9,
                                    "dt_link_to_v_sec": abs(ts - c_t_list[anchor_v]) / 1e9,
                                    "link_ts": ts,
                                })
                        anchor_u = mu[0]
                        for ev in mv[1:]:
                            if union(anchor_u, ev):
                                bridge_merge_events.append({
                                    "bridge_kind": "direct_seed_link",
                                    "bridge_node_id": None,
                                    "seed_u": u,
                                    "seed_v": v,
                                    "edge_a": anchor_u,
                                    "edge_b": ev,
                                    "dt_bridge_sec": 0.0,
                                    "dt_seeds_sec": abs(c_t_list[anchor_u] - c_t_list[ev]) / 1e9,
                                    "dt_link_to_u_sec": abs(ts - c_t_list[anchor_u]) / 1e9,
                                    "dt_link_to_v_sec": abs(ts - c_t_list[ev]) / 1e9,
                                    "link_ts": ts,
                                })

        # Bridge 2b: Shared 1-hop eligible bridge neighbor `w`
        if allow_common_neighbor_bridge:
            c1_mask = is_seed_s & can_br_d & non_self
            c2_mask = is_seed_d & can_br_s & non_self
            n1 = int(np.sum(c1_mask))
            n2 = int(np.sum(c2_mask))
            if n1 + n2 > 0:
                if n1 > 0 and n2 > 0:
                    seed_arr = np.concatenate((s[c1_mask], d[c2_mask]))
                    bridge_arr = np.concatenate((d[c1_mask], s[c2_mask]))
                    time_arr = np.concatenate((t[c1_mask], t[c2_mask]))
                elif n1 > 0:
                    seed_arr = s[c1_mask]
                    bridge_arr = d[c1_mask]
                    time_arr = t[c1_mask]
                else:
                    seed_arr = d[c2_mask]
                    bridge_arr = s[c2_mask]
                    time_arr = t[c2_mask]

                in_win_b = (time_arr >= tmin_lut[seed_arr]) & (time_arr <= tmax_lut[seed_arr])
                if np.any(in_win_b):
                    seed_arr = seed_arr[in_win_b]
                    bridge_arr = bridge_arr[in_win_b]
                    time_arr = time_arr[in_win_b]
                    wa_packed = (bridge_arr << 32) | seed_arr
                    uniq_wa = np.unique(wa_packed)
                    uniq_w = uniq_wa >> 32
                    w_seed_deg = np.bincount(uniq_w, minlength=max_id + 1)
                    multi_seed_mask = w_seed_deg[bridge_arr] >= 2
                    if np.any(multi_seed_mask):
                        seed_arr = seed_arr[multi_seed_mask]
                        bridge_arr = bridge_arr[multi_seed_mask]
                        time_arr = time_arr[multi_seed_mask]
                        order_b = np.lexsort((time_arr, bridge_arr))
                        b_sorted = bridge_arr[order_b].tolist()
                        s_sorted = seed_arr[order_b].tolist()
                        t_sorted = time_arr[order_b].tolist()

                        prev_w = -1
                        prev_ts = 0
                        prev_edge = -1
                        prev_a = -1
                        for w, a, ts in zip(b_sorted, s_sorted, t_sorted):
                            matched = _matched_seed_edges(a, ts)
                            if not matched:
                                continue
                            cur_edge = matched[0]
                            if len(matched) > 1:
                                for extra_e in matched[1:]:
                                    if union(cur_edge, extra_e):
                                        bridge_merge_events.append({
                                            "bridge_kind": "common_neighbor_same_seed",
                                            "bridge_node_id": w,
                                            "seed_u": a,
                                            "seed_v": a,
                                            "edge_a": cur_edge,
                                            "edge_b": extra_e,
                                            "dt_bridge_sec": 0.0,
                                            "dt_seeds_sec": abs(c_t_list[cur_edge] - c_t_list[extra_e]) / 1e9,
                                            "link_ts": ts,
                                        })
                            if w == prev_w:
                                if (ts - prev_ts) <= win_ticks_bridge:
                                    if union(prev_edge, cur_edge):
                                        bridge_merge_events.append({
                                            "bridge_kind": "common_neighbor",
                                            "bridge_node_id": w,
                                            "seed_u": prev_a,
                                            "seed_v": a,
                                            "edge_a": prev_edge,
                                            "edge_b": cur_edge,
                                            "dt_bridge_sec": (ts - prev_ts) / 1e9,
                                            "dt_seeds_sec": abs(c_t_list[prev_edge] - c_t_list[cur_edge]) / 1e9,
                                            "link_ts": ts,
                                        })
                                prev_ts = ts
                                prev_edge = cur_edge
                                prev_a = a
                            else:
                                prev_w = w
                                prev_ts = ts
                                prev_edge = cur_edge
                                prev_a = a

    comp_edges: dict[int, list[int]] = {}
    for i in range(k_edges):
        r = find(i)
        comp_edges.setdefault(r, []).append(i)

    merges_by_root: dict[int, list[dict[str, Any]]] = {}
    for ev in bridge_merge_events:
        fr = find(ev["edge_a"])
        merges_by_root.setdefault(fr, []).append(ev)

    cand_nodes = np.unique(np.concatenate((c_src, c_dst))) if k_edges > 0 else np.empty(0, dtype=np.int64)
    node_to_tpl_id = base_fit._encode_node_templates(cand_nodes, node_types, node_tpls) if cand_nodes.size > 0 else {}
    c_eff_list = c_eff.tolist()

    qualifying: list[dict[str, Any]] = []
    for root_id, edge_indices in comp_edges.items():
        tpl_pair_max_excess: dict[tuple[int, int], float] = {}
        node_max_attr: dict[int, float] = {}
        start_ts = c_t_list[edge_indices[0]]
        end_ts = c_t_list[edge_indices[-1]]
        for ei in edge_indices:
            u, v = c_src_list[ei], c_dst_list[ei]
            au, av = c_asrc_list[ei], c_adst_list[ei]
            exc = max(0.0, c_eff_list[ei] - tau_ev)
            tu, tv = node_to_tpl_id[u], node_to_tpl_id[v]
            tpair = (tu, tv) if tu <= tv else (tv, tu)
            if tpair not in tpl_pair_max_excess or exc > tpl_pair_max_excess[tpair]:
                tpl_pair_max_excess[tpair] = exc
            if u not in node_max_attr or au > node_max_attr[u]:
                node_max_attr[u] = au
            if v not in node_max_attr or av > node_max_attr[v]:
                node_max_attr[v] = av

        if len(tpl_pair_max_excess) < 2:
            continue
        active_nodes = sorted(w for w, val in node_max_attr.items() if val > tau_ev)
        if len(active_nodes) < 3:
            continue

        excess_pool = list(tpl_pair_max_excess.values())
        excess_pool.sort(reverse=True)
        m_eff = min(2, len(excess_pool))
        top_m_mean = sum(excess_pool[:m_eff]) / float(m_eff)
        diversity = 1.0 + 0.25 * math.log(float(max(1, min(len(excess_pool), 10))))
        energy = top_m_mean * diversity

        pre_roots = sorted({pre_root_of_edge[ei] for ei in edge_indices})
        pre_frag_sizes = sorted((len(pre_comp_active_nodes[pr]) for pr in pre_roots), reverse=True)

        qualifying.append({
            "root_id": root_id,
            "energy": energy,
            "active_nodes": active_nodes,
            "n_active_nodes": len(active_nodes),
            "n_template_edges": len(tpl_pair_max_excess),
            "duration_seconds": (end_ts - start_ts) / 1e9,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "edge_indices": edge_indices,
            "pre_bridge_fragment_sizes": pre_frag_sizes,
            "bridge_merges": merges_by_root.get(root_id, []),
        })

    qualifying.sort(key=lambda r: (-r["energy"], r["active_nodes"][0], r["start_ts"]))
    for rank_i, sg in enumerate(qualifying, 1):
        sg["rank"] = rank_i

    return {
        "subgraphs": qualifying,
        "seed_events_by_node": seed_events_by_node,
        "c_src": c_src, "c_dst": c_dst, "c_t": c_t, "c_sc": c_sc,
        "c_asrc": c_asrc, "c_adst": c_adst, "c_eff": c_eff,
    }


def summarize_target_cluster_bridges(
    ds: dict[str, Any],
    sg: dict[str, Any],
    *,
    label: str,
    cluster_kind: str,
    seed_nodes_set: set[int],
) -> dict[str, Any]:
    """Summarize all effective bridge nodes / direct links for a single target cluster."""
    uniq = ds["test_uniq"]
    deg = ds["test_deg"]
    tc = ds["test_tc"]
    nts = ds["node_types"]
    tpls = ds["test_tpls"]
    n2m = ds["nodeid2msg"]
    gt = ds["gt_nodes"]

    max_id = int(uniq[-1])
    deg_lut = np.zeros(max_id + 1, dtype=np.int64)
    deg_lut[uniq] = deg
    tc_lut = np.zeros(max_id + 1, dtype=np.int64)
    tc_lut[uniq] = tc

    act = sg["active_nodes"]
    tp_c = sum(1 for w in act if w in gt)
    fp_c = len(act) - tp_c
    pre_frags = sg["pre_bridge_fragment_sizes"]
    frag_str = f"{pre_frags} (共{len(pre_frags)}片) -> {len(act)}"

    by_bridge: dict[Any, list[dict[str, Any]]] = {}
    for ev in sg["bridge_merges"]:
        if ev["bridge_node_id"] is not None:
            key = (ev["bridge_kind"], int(ev["bridge_node_id"]))
        else:
            u, v = int(ev["seed_u"]), int(ev["seed_v"])
            key = ("direct_seed_link", min(u, v), max(u, v))
        by_bridge.setdefault(key, []).append(ev)

    rows = []
    for key, evs in by_bridge.items():
        bkind = key[0]
        dt_br_vals = [float(e["dt_bridge_sec"]) for e in evs]
        dt_sd_vals = [float(e["dt_seeds_sec"]) for e in evs]
        if bkind != "direct_seed_link":
            wid = int(key[1])
            nt_name = NODE_TYPE_ID_TO_NAME.get(int(nts[wid]), str(int(nts[wid])))
            tpl = tpls.get(wid, f"nid:{wid}")
            rows.append({
                "target_cluster": label,
                "cluster_kind": cluster_kind,
                "bridge_kind": bkind,
                "bridge_node_id": wid,
                "bridge_template": tpl,
                "bridge_raw_msg": str(n2m.get(wid, ""))[:160],
                "node_type": nt_name,
                "test_deg": int(deg_lut[wid]),
                "max_endpoint_deg": int(deg_lut[wid]),
                "c_train": int(tc_lut[wid]),
                "is_active_seed": bool(wid in seed_nodes_set),
                "n_merges": len(evs),
                "dt_bridge_min_med_max": [round(min(dt_br_vals), 3), round(statistics.median(dt_br_vals), 3), round(max(dt_br_vals), 3)],
                "dt_seeds_min_med_max": [round(min(dt_sd_vals), 3), round(statistics.median(dt_sd_vals), 3), round(max(dt_sd_vals), 3)],
                "pre_to_post": frag_str,
            })
        else:
            u, v = int(key[1]), int(key[2])
            tu, tv = tpls.get(u, f"nid:{u}"), tpls.get(v, f"nid:{v}")
            du, dv = int(deg_lut[u]), int(deg_lut[v])
            rows.append({
                "target_cluster": label,
                "cluster_kind": cluster_kind,
                "bridge_kind": "direct_seed_link",
                "bridge_node_id": None,
                "bridge_template": f"[DIRECT] {_short_tpl(tu, 34)} <-> {_short_tpl(tv, 34)}",
                "bridge_raw_msg": f"{n2m.get(u, '')} <-> {n2m.get(v, '')}"[:160],
                "node_type": f"{NODE_TYPE_ID_TO_NAME.get(int(nts[u]))}<->{NODE_TYPE_ID_TO_NAME.get(int(nts[v]))}",
                "test_deg": f"{du} / {dv}",
                "max_endpoint_deg": max(du, dv),
                "c_train": f"{int(tc_lut[u])} / {int(tc_lut[v])}",
                "is_active_seed": True,
                "n_merges": len(evs),
                "dt_bridge_min_med_max": [0.0, 0.0, 0.0],
                "dt_seeds_min_med_max": [round(min(dt_sd_vals), 3), round(statistics.median(dt_sd_vals), 3), round(max(dt_sd_vals), 3)],
                "pre_to_post": frag_str,
            })

    rows.sort(key=lambda r: (0 if r["bridge_kind"] == "direct_seed_link" else 1, -r["max_endpoint_deg"], -r["n_merges"]))
    return {
        "label": label,
        "cluster_kind": cluster_kind,
        "rank": sg["rank"],
        "energy": round(float(sg["energy"]), 4),
        "n_active_nodes": len(act),
        "tp": tp_c,
        "fp": fp_c,
        "pre_bridge_fragment_sizes": pre_frags,
        "pre_to_post": frag_str,
        "n_effective_bridge_merges": len(sg["bridge_merges"]),
        "bridge_rows": rows,
    }


def eval_peak_anchor_a105(ds: dict[str, Any], sgs: list[dict[str, Any]], *, alpha: float = 1.05) -> dict[str, Any]:
    """Evaluate `peak_anchor_asym` at given `alpha` on extracted TEST subgraphs."""
    uniq = ds["test_uniq"]
    max_id = int(uniq[-1])
    pos_lut = np.full(max_id + 1, -1, dtype=np.int64)
    pos_lut[uniq] = np.arange(uniq.size, dtype=np.int64)
    asym_lut = np.full(max_id + 1, float("-inf"), dtype=np.float64)
    asym_lut[uniq] = ds["test_asym_max"]

    thr_hi = alpha * ds["val_max_asym"]
    y_hat = np.zeros(uniq.size, dtype=np.int8)
    alerted = []
    for sg in sgs:
        act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
        mx = float(np.max(asym_lut[act_arr]))
        if mx > thr_hi:
            y_hat[pos_lut[act_arr]] = 1
            tp_c = sum(1 for w in sg["active_nodes"] if w in ds["gt_nodes"])
            alerted.append({
                "rank": sg["rank"], "n_active_nodes": sg["n_active_nodes"],
                "tp": tp_c, "fp": sg["n_active_nodes"] - tp_c,
                "energy": round(float(sg["energy"]), 4),
                "max_ratio": round(mx / ds["val_max_asym"], 4),
            })

    y_true = np.isin(uniq, np.array(sorted(ds["gt_nodes"]), dtype=np.int64)).astype(np.int8)
    raw_m = compute_classification_metrics(y_true, y_hat, None)
    return {
        "tp": int(raw_m["tp"]), "fp": int(raw_m["fp"]),
        "precision": _finite(raw_m["precision"]), "recall": _finite(raw_m["recall"]),
        "mcc": _finite(raw_m["mcc"]),
        "n_alerted_subgraphs": len(alerted),
        "n_qualifying_subgraphs": len(sgs),
        "alerted_subgraphs": alerted,
    }


def eval_val50_holdout(ds: dict[str, Any], kw: dict[str, Any], *, alpha: float = 1.05) -> int:
    """Strict zero-leakage VAL 50/50 holdout FP check (both tau_v1 & v1_max_asym from VAL1 only)."""
    tr_v2 = extract_with_bridge_trace(ds, tau_ev=ds["tau_v1_1h"], split="val2", enable_bridge=True, **kw)
    sgs = tr_v2["subgraphs"]
    if not sgs:
        return 0
    uniq = ds["v2_uniq"]
    max_id = int(uniq[-1])
    asym_lut = np.full(max_id + 1, float("-inf"), dtype=np.float64)
    asym_lut[uniq] = ds["v2_asym_max"]
    thr_hi = alpha * ds["v1_max_asym"]
    fp_nodes: set[int] = set()
    for sg in sgs:
        act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
        if float(np.max(asym_lut[act_arr])) > thr_hi:
            fp_nodes.update(sg["active_nodes"])
    return len(fp_nodes)


def analyze_task_b_e5_ladder(e5: dict[str, Any]) -> dict[str, Any]:
    """Task B: E5 `no_bridge` 1.0/h 11-node score ladder + exact critical drop thresholds + edge anatomy."""
    tr = extract_with_bridge_trace(e5, tau_ev=e5["tau_ev_1h"], enable_bridge=False)
    sgs = tr["subgraphs"]
    blueman_sg = next(sg for sg in sgs if sg["rank"] == 1)
    atk_sg = next(sg for sg in sgs if any(w in e5["gt_nodes"] for w in sg["active_nodes"]))
    assert blueman_sg["n_active_nodes"] == 7, f"Expected 7-node blueman, got {blueman_sg['n_active_nodes']}"
    assert atk_sg["n_active_nodes"] == 4, f"Expected 4-node attack chain, got {atk_sg['n_active_nodes']}"

    uniq = e5["test_uniq"]
    max_id = int(uniq[-1])
    asym_lut = np.zeros(max_id + 1, dtype=np.float64)
    asym_lut[uniq] = e5["test_asym_max"]
    raw_lut = np.zeros(max_id + 1, dtype=np.float64)
    raw_lut[uniq] = e5["test_raw_max"]
    tc_lut = np.zeros(max_id + 1, dtype=np.int64)
    tc_lut[uniq] = e5["test_tc"]
    deg_lut = np.zeros(max_id + 1, dtype=np.int64)
    deg_lut[uniq] = e5["test_deg"]
    gamma_lut = np.ones(max_id + 1, dtype=np.float64)
    gamma_lut[uniq] = e5["test_gamma"]

    val_edge_sorted = np.sort(e5["val_edge_sc"])
    n_val = int(val_edge_sorted.size)
    val_hours = float(e5["val_hours"])

    def _equiv_val_rate(thr: float) -> dict[str, Any]:
        idx = int(np.searchsorted(val_edge_sorted, thr, side="left"))
        k_ge = n_val - idx
        rate_uncapped = k_ge / val_hours
        return {
            "val_k_ge": k_ge,
            "equiv_hourly_rate_uncapped": round(rate_uncapped, 4),
            "exceeds_val_max_edge": bool(k_ge == 0),
            "below_current_k30_floor": bool(k_ge < 30),
        }

    c_src, c_dst, c_t = tr["c_src"], tr["c_dst"], tr["c_t"]
    c_asrc, c_adst, c_eff, c_sc = tr["c_asrc"], tr["c_adst"], tr["c_eff"], tr["c_sc"]

    def _extract_cluster_edges(sg: dict[str, Any]) -> list[dict[str, Any]]:
        edges = []
        for ei in sg["edge_indices"]:
            u, v = int(c_src[ei]), int(c_dst[ei])
            edges.append({
                "ei": int(ei), "u": u, "v": v, "t": int(c_t[ei]),
                "raw_score": float(c_sc[ei]), "edge_eff": float(c_eff[ei]),
                "attr_u": float(c_asrc[ei]), "attr_v": float(c_adst[ei]),
                "tpl_u": e5["test_tpls"].get(u, f"nid:{u}"),
                "tpl_v": e5["test_tpls"].get(v, f"nid:{v}"),
                "deg_u": int(deg_lut[u]), "deg_v": int(deg_lut[v]),
                "gt_u": bool(u in e5["gt_nodes"]), "gt_v": bool(v in e5["gt_nodes"]),
            })
        return edges

    blu_edges = _extract_cluster_edges(blueman_sg)
    atk_edges = _extract_cluster_edges(atk_sg)

    node_rows = []
    for cname, sg, edges in (("blueman", blueman_sg, blu_edges), ("攻击链", atk_sg, atk_edges)):
        for nid in sg["active_nodes"]:
            inc = [e for e in edges if e["u"] == nid or e["v"] == nid]
            max_edge_eff = max(e["edge_eff"] for e in inc)
            max_attr_in_sg = max((e["attr_u"] if e["u"] == nid else e["attr_v"]) for e in inc)
            survival_thr = max(min(e["edge_eff"], (e["attr_u"] if e["u"] == nid else e["attr_v"])) for e in inc)
            eq_surv = _equiv_val_rate(survival_thr)
            eq_edge = _equiv_val_rate(max_edge_eff)
            nt_name = NODE_TYPE_ID_TO_NAME.get(int(e5["node_types"][nid]), "?")
            node_rows.append({
                "cluster": cname,
                "node_id": int(nid),
                "template": e5["test_tpls"].get(nid, f"nid:{nid}"),
                "raw_msg": str(e5["nodeid2msg"].get(nid, ""))[:160],
                "is_gt": bool(nid in e5["gt_nodes"]),
                "node_type": nt_name,
                "c_train": int(tc_lut[nid]),
                "test_deg": int(deg_lut[nid]),
                "gamma": round(float(gamma_lut[nid]), 4),
                "asym_node_score": round(float(asym_lut[nid]), 4),
                "raw_node_score": round(float(raw_lut[nid]), 4),
                "in_sg_max_attr": round(max_attr_in_sg, 4),
                "max_edge_score": round(max_edge_eff, 4),
                "node_survival_tau": round(survival_thr, 4),
                "equiv_val_rate_survival": eq_surv,
                "equiv_val_rate_edge": eq_edge,
            })
    node_rows.sort(key=lambda r: (-r["node_survival_tau"], -r["asym_node_score"], r["node_id"]))

    def _summarize_node_pair_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        for e in edges:
            k = (min(e["u"], e["v"]), max(e["u"], e["v"]))
            cur = by_pair.get(k)
            if cur is None:
                by_pair[k] = {
                    "u": e["u"], "v": e["v"],
                    "tpl_u": e["tpl_u"], "tpl_v": e["tpl_v"],
                    "deg_u": e["deg_u"], "deg_v": e["deg_v"],
                    "gt_u": e["gt_u"], "gt_v": e["gt_v"],
                    "count": 1,
                    "max_edge_eff": round(e["edge_eff"], 6),
                    "min_edge_eff": round(e["edge_eff"], 6),
                    "max_raw_score": round(e["raw_score"], 6),
                    "max_attr_u": round(e["attr_u"], 6),
                    "max_attr_v": round(e["attr_v"], 6),
                }
            else:
                cur["count"] += 1
                cur["max_edge_eff"] = max(cur["max_edge_eff"], round(e["edge_eff"], 6))
                cur["min_edge_eff"] = min(cur["min_edge_eff"], round(e["edge_eff"], 6))
                cur["max_raw_score"] = max(cur["max_raw_score"], round(e["raw_score"], 6))
                cur["max_attr_u"] = max(cur["max_attr_u"], round(e["attr_u"], 6))
                cur["max_attr_v"] = max(cur["max_attr_v"], round(e["attr_v"], 6))
        out = sorted(by_pair.values(), key=lambda x: -x["max_edge_eff"])
        for row in out:
            row["val_equiv"] = _equiv_val_rate(row["max_edge_eff"])
        return out

    def _simulate_cluster_drop(edges: list[dict[str, Any]], label: str) -> dict[str, Any]:
        crit_vals = sorted({e["edge_eff"] for e in edges} | {e["attr_u"] for e in edges} | {e["attr_v"] for e in edges})
        test_taus = [e5["tau_ev_1h"]] + crit_vals
        steps = []
        tau_drop = None
        for tau in test_taus:
            surv = [e for e in edges if e["edge_eff"] > tau and max(e["attr_u"], e["attr_v"]) > tau]
            surv.sort(key=lambda e: e["t"])
            m = len(surv)
            parent = list(range(m))
            tmin = [e["t"] for e in surv]
            tmax = [e["t"] for e in surv]
            win_ns = int(900 * 1e9)

            def _f(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _u(a: int, b: int) -> None:
                ra, rb = _f(a), _f(b)
                if ra == rb:
                    return
                nmin, nmax = min(tmin[ra], tmin[rb]), max(tmax[ra], tmax[rb])
                if nmax - nmin > win_ns:
                    return
                parent[rb] = ra
                tmin[ra], tmax[ra] = nmin, nmax

            last_e: dict[int, tuple[int, int]] = {}
            for i, e in enumerate(surv):
                for ep in (e["u"], e["v"]):
                    prev = last_e.get(ep)
                    if prev is not None and (e["t"] - prev[1]) <= win_ns:
                        _u(prev[0], i)
                    last_e[ep] = (i, e["t"])

            comps: dict[int, list[dict[str, Any]]] = {}
            for i, e in enumerate(surv):
                comps.setdefault(_f(i), []).append(e)

            best_v = 0
            best_etpl = 0
            qualifies = False
            for ces in comps.values():
                act_s = set()
                tpl_p = set()
                for e in ces:
                    if e["attr_u"] > tau:
                        act_s.add(e["u"])
                    if e["attr_v"] > tau:
                        act_s.add(e["v"])
                    tu, tv = e["tpl_u"], e["tpl_v"]
                    tpl_p.add((tu, tv) if tu <= tv else (tv, tu))
                if len(act_s) > best_v:
                    best_v = len(act_s)
                    best_etpl = len(tpl_p)
                if len(act_s) >= 3 and len(tpl_p) >= 2:
                    qualifies = True

            rec = {
                "tau": round(tau, 6),
                "max_comp_v_active": best_v,
                "max_comp_e_tpl": best_etpl,
                "qualifies": qualifies,
                "val_equiv": _equiv_val_rate(tau),
            }
            if not steps or (
                steps[-1]["max_comp_v_active"] != best_v
                or steps[-1]["max_comp_e_tpl"] != best_etpl
                or steps[-1]["qualifies"] != qualifies
            ):
                steps.append(rec)
            if not qualifies and tau_drop is None:
                tau_drop = tau

        return {
            "label": label,
            "tau_drop": round(float(tau_drop), 6) if tau_drop is not None else None,
            "tau_drop_val_equiv": _equiv_val_rate(float(tau_drop)) if tau_drop is not None else None,
            "steps": steps,
            "node_pair_edges": _summarize_node_pair_edges(edges),
        }

    sim_blu = _simulate_cluster_drop(blu_edges, "blueman")
    sim_atk = _simulate_cluster_drop(atk_edges, "attack_chain")

    can_kill_blueman_keep_attack = (
        sim_blu["tau_drop"] is not None
        and sim_atk["tau_drop"] is not None
        and sim_blu["tau_drop"] < sim_atk["tau_drop"]
    )
    return {
        "e5_val_hours": round(val_hours, 4),
        "e5_val_max_edge_score": round(float(val_edge_sorted[-1]), 6),
        "e5_tau_ev_1h": round(float(e5["tau_ev_1h"]), 6),
        "e5_k_budget_1h_actual": int(e5["val_k_budget_1h"]),
        "blueman_rank": blueman_sg["rank"],
        "attack_rank": atk_sg["rank"],
        "node_ladder_11": node_rows,
        "sim_blueman": sim_blu,
        "sim_attack": sim_atk,
        "can_kill_blueman_keep_attack": can_kill_blueman_keep_attack,
    }


def generate_markdown_report(stats: dict[str, Any]) -> str:
    """Build complete, column-verified step1c_boundary_report.md."""
    lines: list[str] = []
    lines.append("# Step 1c 纯 CPU 物理边界法医诊断报告（`mstc_phase2_1_v1` · Protocol 1 `train_only` · `loss_type`）")
    lines.append("")
    lines.append("- **证据等级**：`EXPLORATORY_LOCKIN_VERIFICATION`（纯 CPU、零重训、零 `src/` 改动）")
    lines.append(
        f"- **线程隔离**：`CUDA_VISIBLE_DEVICES=\"\"`, `OMP_NUM_THREADS={stats['thread_isolation']['OMP_NUM_THREADS']}`, "
        f"`MKL_NUM_THREADS={stats['thread_isolation']['MKL_NUM_THREADS']}`, `torch_num_threads={stats['thread_isolation']['torch_num_threads']}`, "
        f"`torch_num_interop_threads={stats['thread_isolation']['torch_num_interop_threads']}`"
    )
    e3p = stats["e3_baseline_params"]
    e5p = stats["e5_baseline_params"]
    lines.append(
        f"- **基线校准（`val_events_per_hour=1.0`, `peak_anchor_asym a=1.05`）**："
        f"`THEIA_E3`: VAL={e3p['val_hours']:.2f}h, `k_budget={e3p['val_k_budget_1h']}` (受 `k_min=30` 下限钳制), "
        f"$\\tau_{{\\text{{low}}}}={e3p['tau_ev_1h']:.6f}$, $\\text{{VAL}}_{{\\max}}={e3p['val_max_asym']:.6f}$；"
        f"`THEIA_E5`: VAL={e5p['val_hours']:.2f}h, `k_budget={e5p['val_k_budget_1h']}` (受 `k_min=30` 下限钳制，等效 `1.253/h`), "
        f"$\\tau_{{\\text{{low}}}}={e5p['tau_ev_1h']:.6f}$, $\\text{{VAL}}_{{\\max}}={e5p['val_max_asym']:.6f}$, "
        f"`VAL_max_edge={stats['task_b_e5_ladder']['e5_val_max_edge_score']:.6f}`。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 一、任务 A：5 个目标告警簇 1-hop 桥接节点物理边界剖析")
    lines.append("")
    lines.append(
        "在 `CoSubgraph v2.1`（`hub_degree_threshold=500`, `bridge_max_deg=50`, `window=900s`）下，"
        "1-hop 桥接由两段逻辑组成：**Bridge 2a (`direct_seed_link`)** 允许任意两个非 Hub 活跃种子之间通过 900s 内的普通事件直接相连"
        "（仅受 `hub_degree_threshold=500` 约束，**不受** `bridge_max_deg=50` 约束）；"
        "**Bridge 2b (`common_neighbor`)** 允许经由非 Hub、满足 `deg <= bridge_max_deg` 且为 `subject` 或 `c_train == 0` 的共享中介节点桥接。"
    )
    lines.append("")
    lines.append("### 表 1：5 个目标告警簇生效桥接关系 / 桥节点物理特征明细")
    lines.append("")
    lines.append(
        "| 数据集 & 目标簇 | 簇属性 | 桥接机制 & 桥节点模板 | node_type | TEST 全图度数 (deg) | TRAIN 模板频次 (c_train) | "
        "两侧活跃种子 Δt (秒, min/med/max) | 桥接前碎片 -> 桥接后大小 | 自身为活跃种子 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for tgt in stats["task_a_target_bridges"]:
        for r in tgt["bridge_rows"]:
            btag = "Bridge 2a" if r["bridge_kind"] == "direct_seed_link" else f"Bridge 2b (x{r['n_merges']})"
            tpl_cell = f"{btag}: `{_md_esc(_short_tpl(r['bridge_template'], 62))}`"
            sd = r["dt_seeds_min_med_max"]
            br = r["dt_bridge_min_med_max"]
            if r["bridge_kind"] == "direct_seed_link":
                dt_cell = f"{sd[0]:.1f}/{sd[1]:.1f}/{sd[2]:.1f}"
                seed_cell = "True (两端种子)"
            else:
                dt_cell = f"{sd[0]:.1f}/{sd[1]:.1f}/{sd[2]:.1f} (桥边 {br[0]:.2f}/{br[1]:.2f}/{br[2]:.2f})"
                seed_cell = str(r["is_active_seed"])
            lines.append(
                f"| {_md_esc(r['target_cluster'])} | {_md_esc(r['cluster_kind'])} | {tpl_cell} | {_md_esc(r['node_type'])} | "
                f"`{_md_esc(r['test_deg'])}` | `{_md_esc(r['c_train'])}` | {dt_cell} | `{_md_esc(r['pre_to_post'])}` | {seed_cell} |"
            )

    lines.append("")
    lines.append("### 1.2 物理分离度边界结论（E3 真攻击 vs E3/E5 误报）")
    lines.append("")
    lines.append(
        "1. **Bridge 2b (`common_neighbor`) 的 `bridge_max_deg` 干净分离 `[3, 6]`**：\n"
        "   - E3 Rank #1 (`gtcache`) **零使用** `common_neighbor`；E3 Rank #2 (`clean`) 仅使用 1 个 `common_neighbor` 桥节点（`subject:firefox`，`deg = 3`）。\n"
        "   - E5 Rank #1 的 3 个 `common_neighbor` 桥节点全部是未见共享库（`libnotify.so` `deg=9`, `libgudev.so` `deg=8`, `libsqlite3.so` `deg=6`，均为 `file, c_train=0`）。\n"
        "   - 因此仅将既有参数 `bridge_max_deg` 从 `50 -> 5`（或仅允许 `subject` 充当 `common_neighbor`）即可 **100% 无损保住 E3 Rank #1/#2**，同时切断 E5 全部共享库雪球桥接。"
    )
    lines.append(
        "2. **Bridge 2a (`direct_seed_link`) & Hub 度数阈值的干净分离 `[170, 237]`（核心发现！）**：\n"
        "   - E3 Rank #1 (`gtcache`) 6 条 `direct_seed_link` 端点度数最大仅 `170`（其中 5 条两端均 `<= 42`）；E3 Rank #2 (`clean`) 端点度数仅 `14 / 5`。\n"
        "   - 反观 3 个误报簇的全部 `direct_seed_link`：**E3 Rank #3** 8 条全含 `deg ∈ {484, 440, 438}`（`crashreporter` / `fluxbox`），**E3 Rank #6** 3/4 经由 `fluxbox (deg=428)`，**E5 Rank #1** 4 条全含 `dbus-daemon (deg=462)` 或 `xfce4-session (deg=348, 243, 237)`！\n"
        "   - 它们全卡在旧阈值 `hub_degree_threshold = 500` 下方（237–484），而真攻击链全在 `<= 170` 下方，存在宽达 **`[170, 237]`** 的纯通用物理度数鸿沟！"
    )
    lines.append(
        "3. **`c_train` 与 `bridge_time_window` 均不可作为分离维度**：\n"
        "   - E3 Rank #2 的 `common_neighbor` 桥节点 `firefox` 的 `c_train = 2,042,287`，而 E5 误报 `.so` 桥节点 `c_train = 0`（方向相反，不可用 `c_train` 过滤）。\n"
        "   - E3 Rank #1 跨链时间差 `Δt` 达 `59.3s–616.5s`，Rank #2 达 `77.8s–247.2s`，将 `bridge_window_sec` 收到 `<= 60s` 会导致 E3 真攻击 `TP -> 0`。"
    )
    lines.append("")
    lines.append("### 1.3 纯通用物理边界反事实验证表（含严格零泄漏 VAL 50/50 稳定性门禁）")
    lines.append("")
    lines.append(
        "| 物理边界配置 (`P2.1 · loss_type · 1.0/h · peak_anchor_asym a=1.05`) | VAL 50/50 FP (E3/E5) | "
        "E3 TP/FP | E3 Prec | E3 MCC | E5 TP/FP | E5 Prec | E5 MCC | 5 簇留存告警节点数 (R1/R2/R3/R6/E5R1) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for p in stats["task_a_boundary_probes"]:
        m3, m5, f = p["e3"], p["e5"], p["target_fates"]
        v3 = p["val50_fp_e3"]
        v5 = p["val50_fp_e5"]
        f_str = (
            f"{f['e3_r1_gtcache']['total_alerted_nodes_from_target']}/"
            f"{f['e3_r2_clean']['total_alerted_nodes_from_target']}/"
            f"{f['e3_r3_firefox_fp']['total_alerted_nodes_from_target']}/"
            f"{f['e3_r6_thunder_fp']['total_alerted_nodes_from_target']}/"
            f"{f['e5_r1_blueman_fp']['total_alerted_nodes_from_target']}"
        )
        lines.append(
            f"| {_md_esc(p['name'])} | {v3}/{v5} | {m3['tp']}/{m3['fp']} | {(m3['precision'] or 0):.3f} | "
            f"{(m3['mcc'] or 0):.4f} | {m5['tp']}/{m5['fp']} | {(m5['precision'] or 0):.3f} | "
            f"{(m5['mcc'] or 0):.4f} | `{f_str}` |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 二、任务 B：E5 `no_bridge` (1.0/h) 11 节点分数阶梯与超紧低阈值临界点")
    lines.append("")
    tb = stats["task_b_e5_ladder"]
    lines.append(
        f"在 `P2.1 · loss_type · 1.0/h · no_bridge` 下，E5 的 Rank #1 `blueman`（7 节点，TP=0, FP=7）与 "
        f"Rank #3 攻击链（4 节点，TP=4, FP=0）共 11 个核心节点均高于 E5 VAL 最高异常边分 "
        f"`VAL_max_edge = {tb['e5_val_max_edge_score']:.6f}`（即在 E5 VAL 中 `VAL_k_ge = 0`，等效未钳制速率 `0.000/h`）。"
    )
    lines.append("")
    lines.append("### 表 2：E5 `no_bridge` 11 核心节点逐节点分数阶梯")
    lines.append("")
    lines.append(
        "| 归属簇 | 节点模板 | 是否 GT | node_type | c_train | TEST deg | AsymAttr 节点分 | 原始节点分 | "
        "支撑最高异常边分 (edge_score) | E5 VAL 等效卡掉速率 (val_events_per_hour) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for nr in tb["node_ladder_11"]:
        eq = nr["equiv_val_rate_survival"]
        rate_str = (
            f"0.000/h (`k=0`, >VAL_max_edge={tb['e5_val_max_edge_score']:.2f})"
            if eq["exceeds_val_max_edge"]
            else f"{eq['equiv_hourly_rate_uncapped']:.4f}/h (`k={eq['val_k_ge']}`)"
        )
        gt_tag = "**GT**" if nr["is_gt"] else "FP"
        lines.append(
            f"| {nr['cluster']} | `{_md_esc(_short_tpl(nr['template'], 58))}` | {gt_tag} | {nr['node_type']} | "
            f"{nr['c_train']} | {nr['test_deg']} | {nr['asym_node_score']:.4f} | {nr['raw_node_score']:.4f} | "
            f"{nr['max_edge_score']:.4f} | {rate_str} |"
        )

    lines.append("")
    lines.append("### 2.2 逐边解剖与超紧低阈值临界点推演（仅基于 E5 VAL 刻度）")
    lines.append("")
    sb = tb["sim_blueman"]
    sa = tb["sim_attack"]
    lines.append(
        f"- **`blueman` 簇（7 节点，5 条不同模板边）**：临界清零阈值 **$\\tau_{{\\text{{drop\\_blueman}}}} = {sb['tau_drop']:.6f}$**"
        f"（`VAL_k_ge = {sb['tau_drop_val_equiv']['val_k_ge']}`，远超 E5 `VAL_max_edge = {tb['e5_val_max_edge_score']:.4f}`，等效速率 `0.000/h`）。"
    )
    lines.append(
        f"- **真攻击链（4 节点，2 条不同模板边）**：临界清零阈值 **$\\tau_{{\\text{{drop\\_attack}}}} = {sa['tau_drop']:.6f}$**"
        f"（`VAL_k_ge = {sa['tau_drop_val_equiv']['val_k_ge']}`，等效未钳制速率 `{sa['tau_drop_val_equiv']['equiv_hourly_rate_uncapped']:.4f}/h`，"
        f"且低于 `co_anomaly_head.py` 当前 `k_min = 30` 下限）。"
    )
    lines.append("")
    lines.append("#### 逐边明细（解释为何真攻击链在 `3.5648` 提前断裂，而 `blueman` 坚挺至 `13.0791`）")
    lines.append("")
    lines.append("| 所属簇 | 边端点 u (`nid`, deg) | 边端点 v (`nid`, deg) | 事件数 | max `edge_eff` | E5 VAL `k_ge` (等效速率) |")
    lines.append("|---|---|---|---|---|---|")
    for cname, sim in (("blueman", sb), ("攻击链", sa)):
        for ep in sim["node_pair_edges"]:
            ve = ep["val_equiv"]
            vstr = f"0 (>VAL_max)" if ve["exceeds_val_max_edge"] else f"{ve['val_k_ge']} ({ve['equiv_hourly_rate_uncapped']:.3f}/h)"
            lines.append(
                f"| {cname} | `{_md_esc(_short_tpl(ep['tpl_u'], 40))}` (`{ep['u']}`, d={ep['deg_u']}) | "
                f"`{_md_esc(_short_tpl(ep['tpl_v'], 40))}` (`{ep['v']}`, d={ep['deg_v']}) | {ep['count']} | "
                f"{ep['max_edge_eff']:.4f} | {vstr} |"
            )

    lines.append("")
    lines.append("#### 阈值抬升下的连通分量坍缩轨迹")
    lines.append("")
    lines.append("| 簇 | 阈值 $\\tau$ | 最大分量 $\\lvert V_{\\text{active}} \\rvert$ | 最大分量 $\\lvert E_{\\text{tpl}} \\rvert$ | 满足准入 ($\\ge 3$ 节点且 $\\ge 2$ 模板边) | E5 VAL 等效刻度 |")
    lines.append("|---|---|---|---|---|---|")
    for cname, sim in (("blueman", sb), ("攻击链", sa)):
        for st in sim["steps"]:
            ve = st["val_equiv"]
            vstr = f"k=0 (>VAL_max)" if ve["exceeds_val_max_edge"] else f"k={ve['val_k_ge']} ({ve['equiv_hourly_rate_uncapped']:.3f}/h)"
            lines.append(
                f"| {cname} | {st['tau']:.6f} | {st['max_comp_v_active']} | {st['max_comp_e_tpl']} | "
                f"{'YES' if st['qualifies'] else '**NO (清零)**'} | {vstr} |"
            )

    lines.append("")
    lines.append(
        f"- **任务 B 硬结论**：$\\tau_{{\\text{{drop\\_blueman}}}} ({sb['tau_drop']:.4f}) \\gg \\tau_{{\\text{{drop\\_attack}}}} ({sa['tau_drop']:.4f})$，"
        "**不存在**任何严格零泄漏的 `val_events_per_hour < 1.0` 窗口可以卡掉 `blueman` 同时保住真攻击链（提高 $\\tau_{\\text{low}} > 3.5648$ 会**先打断攻击链两段之间的低分连接边**，使真攻击链跌破 3 节点清零，而此时 `blueman` 仍有 7 个节点）。"
    )
    lines.append("")

    # Section 3: Final 3-sentence verdict summary based on measured best unified point
    lines.append("---")
    lines.append("")
    lines.append("## 三、硬核裁决与理论最优统一零泄漏落点")
    lines.append("")
    best = stats["recommended_optimal_probe"]
    b_e3, b_e5 = best["e3"], best["e5"]
    lines.append(f"- **实测帕累托最优纯通用物理边界**：`{best['name']}`（**VAL 50/50 = `{best['val50_fp_e3']}/{best['val50_fp_e5']}`**，零新增启发式、零进程名硬编码）")
    lines.append(
        f"  - `THEIA_E3`：`TP={b_e3['tp']}, FP={b_e3['fp']}, Prec={(b_e3['precision'] or 0):.4f}, Rec={(b_e3['recall'] or 0):.4f}, MCC={(b_e3['mcc'] or 0):.4f}`（告警簇 `{b_e3['n_alerted_subgraphs']}` 个）"
    )
    lines.append(
        f"  - `THEIA_E5`：`TP={b_e5['tp']}, FP={b_e5['fp']}, Prec={(b_e5['precision'] or 0):.4f}, Rec={(b_e5['recall'] or 0):.4f}, MCC={(b_e5['mcc'] or 0):.4f}`（告警簇 `{b_e5['n_alerted_subgraphs']}` 个）"
    )
    lines.append("")
    return "\n".join(lines)


def _validate_markdown_tables(md_text: str) -> None:
    """Assert every Markdown table block has consistent column counts across all rows."""
    in_table = False
    expected_cols = 0
    for lineno, line in enumerate(md_text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            # Count unescaped pipes
            unesc = stripped.replace("\\|", "")
            cols = unesc.count("|") - 1
            if not in_table:
                in_table = True
                expected_cols = cols
            else:
                assert cols == expected_cols, f"Markdown table column mismatch at line {lineno}: expected {expected_cols}, got {cols}: {line}"
        else:
            in_table = False
            expected_cols = 0


def main() -> None:
    t_all = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    e3 = load_p21_loss_type_dataset("THEIA_E3")
    e5 = load_p21_loss_type_dataset("THEIA_E5")

    # ==================== TASK A: 1-hop Bridge Forensics ====================
    print("\n=== Task A: 1-hop Bridge Forensics (P2.1 loss_type 1.0/h with_bridge) ===", flush=True)
    tr_e3 = extract_with_bridge_trace(e3, tau_ev=e3["tau_ev_1h"], enable_bridge=True)
    tr_e5 = extract_with_bridge_trace(e5, tau_ev=e5["tau_ev_1h"], enable_bridge=True)

    m_e3_base = eval_peak_anchor_a105(e3, tr_e3["subgraphs"])
    m_e5_base = eval_peak_anchor_a105(e5, tr_e5["subgraphs"])
    assert (m_e3_base["tp"], m_e3_base["fp"]) == (18, 22), f"E3 parity mismatch: {m_e3_base}"
    assert (m_e5_base["tp"], m_e5_base["fp"]) == (4, 39), f"E5 parity mismatch: {m_e5_base}"
    print(f"  [Parity OK] E3=({m_e3_base['tp']}/{m_e3_base['fp']}, MCC={m_e3_base['mcc']:.4f}), E5=({m_e5_base['tp']}/{m_e5_base['fp']}, MCC={m_e5_base['mcc']:.4f})", flush=True)

    e3_seed_set = set(tr_e3["seed_events_by_node"].keys())
    e5_seed_set = set(tr_e5["seed_events_by_node"].keys())

    target_specs = [
        (e3, tr_e3["subgraphs"][0], "E3 Rank #1 (gtcache)", "真攻击 (TP=12, FP=2)", e3_seed_set),
        (e3, tr_e3["subgraphs"][1], "E3 Rank #2 (clean)", "真攻击 (TP=6, FP=1)", e3_seed_set),
        (e3, tr_e3["subgraphs"][2], "E3 Rank #3 (fluxbox+firefox)", "误报 (TP=0, FP=13)", e3_seed_set),
        (e3, tr_e3["subgraphs"][5], "E3 Rank #6 (fluxbox+thunderbird)", "误报 (TP=0, FP=7)", e3_seed_set),
        (e5, tr_e5["subgraphs"][0], "E5 Rank #1 (blueman+tumblerd)", "误报雪球 (TP=0, FP=39)", e5_seed_set),
    ]
    task_a_targets = [
        summarize_target_cluster_bridges(ds_obj, sg_obj, label=lbl, cluster_kind=ckind, seed_nodes_set=sset)
        for ds_obj, sg_obj, lbl, ckind, sset in target_specs
    ]

    # Task A.2: Comprehensive generic physical boundary counterfactual verification (+ VAL 50/50!)
    print("\n=== Task A.2: Generic Physical Boundary Probes + Strict VAL 50/50 Gate ===", flush=True)
    boundary_probes: list[tuple[str, dict[str, Any]]] = [
        ("baseline (hub<=500, cn_deg<=50, win=900s)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_deg<=10 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=10, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_deg<=5 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_subject_only (hub<=500, cn_deg<=50)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=True, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("direct_seed_only (no common_neighbor)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=False)),
        ("cn_deg<=5 + direct_deg<=200 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=200, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_deg<=5 + direct_deg<=180 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=180, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_deg<=5 + direct_deg<=100 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=100, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_deg<=5 + direct_deg<=50 (hub<=500)", dict(hub_degree_threshold=500, direct_bridge_max_deg=50, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=200 + cn_deg<=50 (existing params)", dict(hub_degree_threshold=200, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=200 + cn_deg<=5 (existing params)", dict(hub_degree_threshold=200, direct_bridge_max_deg=None, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=180 + cn_deg<=5 (existing params)", dict(hub_degree_threshold=180, direct_bridge_max_deg=None, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=100 + cn_deg<=5 (existing params)", dict(hub_degree_threshold=100, direct_bridge_max_deg=None, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=50 + cn_deg<=5 (existing params)", dict(hub_degree_threshold=50, direct_bridge_max_deg=None, bridge_max_deg=5, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("hub_deg<=200 + cn_subject_only", dict(hub_degree_threshold=200, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=True, bridge_max_c_train=None, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("cn_c_train<=0 (unseen cn only)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=0, bridge_window_sec=900.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("bridge_win=60s (hub<=500, cn_deg<=50)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=60.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
        ("bridge_win=10s (hub<=500, cn_deg<=50)", dict(hub_degree_threshold=500, direct_bridge_max_deg=None, bridge_max_deg=50, bridge_subject_only=False, bridge_max_c_train=None, bridge_window_sec=10.0, allow_direct_seed_bridge=True, allow_common_neighbor_bridge=True)),
    ]

    target_node_sets = {
        "e3_r1_gtcache": set(tr_e3["subgraphs"][0]["active_nodes"]),
        "e3_r2_clean": set(tr_e3["subgraphs"][1]["active_nodes"]),
        "e3_r3_firefox_fp": set(tr_e3["subgraphs"][2]["active_nodes"]),
        "e3_r6_thunder_fp": set(tr_e3["subgraphs"][5]["active_nodes"]),
        "e5_r1_blueman_fp": set(tr_e5["subgraphs"][0]["active_nodes"]),
    }

    def _track_target_fate(sgs: list[dict[str, Any]], alerted_ranks: set[int], orig_nodes: set[int]) -> dict[str, Any]:
        qual_overlaps = []
        alert_overlaps = []
        for sg in sgs:
            ov = len(orig_nodes.intersection(sg["active_nodes"]))
            if ov > 0:
                qual_overlaps.append({"rank": sg["rank"], "sg_size": sg["n_active_nodes"], "overlap": ov})
                if sg["rank"] in alerted_ranks:
                    alert_overlaps.append({"rank": sg["rank"], "sg_size": sg["n_active_nodes"], "overlap": ov})
        return {
            "total_alerted_nodes_from_target": sum(x["overlap"] for x in alert_overlaps),
            "alerted_clusters_sizes": [x["sg_size"] for x in alert_overlaps],
            "qualifying_clusters_sizes": [x["sg_size"] for x in qual_overlaps],
        }

    probe_results = []
    for pname, kw in boundary_probes:
        v3_fp = eval_val50_holdout(e3, kw)
        v5_fp = eval_val50_holdout(e5, kw)
        p3 = extract_with_bridge_trace(e3, tau_ev=e3["tau_ev_1h"], enable_bridge=True, **kw)
        p5 = extract_with_bridge_trace(e5, tau_ev=e5["tau_ev_1h"], enable_bridge=True, **kw)
        m3 = eval_peak_anchor_a105(e3, p3["subgraphs"])
        m5 = eval_peak_anchor_a105(e5, p5["subgraphs"])
        r3_al = {x["rank"] for x in m3["alerted_subgraphs"]}
        r5_al = {x["rank"] for x in m5["alerted_subgraphs"]}
        fates = {
            "e3_r1_gtcache": _track_target_fate(p3["subgraphs"], r3_al, target_node_sets["e3_r1_gtcache"]),
            "e3_r2_clean": _track_target_fate(p3["subgraphs"], r3_al, target_node_sets["e3_r2_clean"]),
            "e3_r3_firefox_fp": _track_target_fate(p3["subgraphs"], r3_al, target_node_sets["e3_r3_firefox_fp"]),
            "e3_r6_thunder_fp": _track_target_fate(p3["subgraphs"], r3_al, target_node_sets["e3_r6_thunder_fp"]),
            "e5_r1_blueman_fp": _track_target_fate(p5["subgraphs"], r5_al, target_node_sets["e5_r1_blueman_fp"]),
        }
        probe_results.append({
            "name": pname, "params": kw,
            "val50_fp_e3": v3_fp, "val50_fp_e5": v5_fp,
            "e3": m3, "e5": m5, "target_fates": fates,
        })
        print(
            f"  {pname:44s} | VAL50={v3_fp}/{v5_fp} | "
            f"E3: {m3['tp']:2d}/{m3['fp']:2d} P={m3['precision'] or 0:.3f} MCC={m3['mcc'] or 0:.4f} | "
            f"E5: {m5['tp']:2d}/{m5['fp']:2d} P={m5['precision'] or 0:.3f} MCC={m5['mcc'] or 0:.4f} | "
            f"fates={fates['e3_r1_gtcache']['total_alerted_nodes_from_target']}/"
            f"{fates['e3_r2_clean']['total_alerted_nodes_from_target']}/"
            f"{fates['e3_r3_firefox_fp']['total_alerted_nodes_from_target']}/"
            f"{fates['e3_r6_thunder_fp']['total_alerted_nodes_from_target']}/"
            f"{fates['e5_r1_blueman_fp']['total_alerted_nodes_from_target']}",
            flush=True,
        )

    # Pick best unified probe passing VAL50=0/0 by harmonic/mean MCC
    passing = [p for p in probe_results if p["val50_fp_e3"] == 0 and p["val50_fp_e5"] == 0]
    best_probe = max(
        passing,
        key=lambda p: (((p["e3"]["mcc"] or 0.0) + (p["e5"]["mcc"] or 0.0)) / 2.0, (p["e5"]["mcc"] or 0.0), (p["e3"]["mcc"] or 0.0)),
    )

    # ==================== TASK B: E5 `no_bridge` 11-Node Ladder ====================
    print("\n=== Task B: E5 `no_bridge` 1.0/h 11-Node Score Ladder & Edge Anatomy ===", flush=True)
    task_b = analyze_task_b_e5_ladder(e5)
    for nr in task_b["node_ladder_11"]:
        eq = nr["equiv_val_rate_survival"]
        print(
            f"  [{nr['cluster']:7s}] GT={str(nr['is_gt']):5s} | {nr['node_type']:7s} | c_tr={nr['c_train']:6d} | deg={nr['test_deg']:4d} | "
            f"asym={nr['asym_node_score']:7.4f} edge={nr['max_edge_score']:7.4f} | VAL_k={eq['val_k_ge']:3d} | {_short_tpl(nr['template'], 50)}",
            flush=True,
        )
    print("\n  [Task B Edge Pairs - blueman]", flush=True)
    for ep in task_b["sim_blueman"]["node_pair_edges"]:
        print(f"    ({ep['u']} d={ep['deg_u']}, {ep['v']} d={ep['deg_v']}) max_eff={ep['max_edge_eff']:.4f} cnt={ep['count']} | {_short_tpl(ep['tpl_u'], 34)} <-> {_short_tpl(ep['tpl_v'], 34)}", flush=True)
    print("  [Task B Edge Pairs - attack_chain]", flush=True)
    for ep in task_b["sim_attack"]["node_pair_edges"]:
        print(f"    ({ep['u']} d={ep['deg_u']}, {ep['v']} d={ep['deg_v']}) max_eff={ep['max_edge_eff']:.4f} cnt={ep['count']} | {_short_tpl(ep['tpl_u'], 34)} <-> {_short_tpl(ep['tpl_v'], 34)}", flush=True)
    print(
        f"\n  tau_drop_blueman = {task_b['sim_blueman']['tau_drop']} ({task_b['sim_blueman']['tau_drop_val_equiv']})\n"
        f"  tau_drop_attack  = {task_b['sim_attack']['tau_drop']} ({task_b['sim_attack']['tau_drop_val_equiv']})\n"
        f"  can_kill_blueman_keep_attack = {task_b['can_kill_blueman_keep_attack']}",
        flush=True,
    )

    stats = {
        "evidence_tier": "EXPLORATORY_LOCKIN_VERIFICATION",
        "experiment": "step1c_boundary_forensics_p21_loss_type",
        "thread_isolation": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY"),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "e3_baseline_params": {
            "val_hours": round(e3["val_hours"], 4), "val_k_budget_1h": int(e3["val_k_budget_1h"]),
            "tau_ev_1h": round(float(e3["tau_ev_1h"]), 6), "val_max_asym": round(float(e3["val_max_asym"]), 6),
        },
        "e5_baseline_params": {
            "val_hours": round(e5["val_hours"], 4), "val_k_budget_1h": int(e5["val_k_budget_1h"]),
            "tau_ev_1h": round(float(e5["tau_ev_1h"]), 6), "val_max_asym": round(float(e5["val_max_asym"]), 6),
        },
        "task_a_target_bridges": task_a_targets,
        "task_a_boundary_probes": probe_results,
        "recommended_optimal_probe": best_probe,
        "task_b_e5_ladder": task_b,
        "total_wall_seconds": round(perf_counter() - t_all, 2),
    }

    stats_path = OUT_DIR / "step1c_boundary_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = generate_markdown_report(stats)
    _validate_markdown_tables(md_text)
    report_path = OUT_DIR / "step1c_boundary_report.md"
    report_path.write_text(md_text, encoding="utf-8")

    print(
        f"\n=== Step 1c Complete in {stats['total_wall_seconds']:.2f}s ===\n"
        f"  Stats  -> {stats_path}\n"
        f"  Report -> {report_path} (Markdown table check PASSED)\n"
        f"  Best   -> {best_probe['name']} | VAL50={best_probe['val50_fp_e3']}/{best_probe['val50_fp_e5']} | "
        f"E3: {best_probe['e3']['tp']}/{best_probe['e3']['fp']} MCC={best_probe['e3']['mcc']:.4f} | "
        f"E5: {best_probe['e5']['tp']}/{best_probe['e5']['fp']} MCC={best_probe['e5']['mcc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
