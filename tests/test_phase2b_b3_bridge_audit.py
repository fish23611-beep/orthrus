"""Phase 2B B3 Bridge Fix, Minimal Counterexamples, D1_cont, and Prefix Invariance Unit Tests (Pure CPU)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mstc.causal_co_anomaly import (
    CausalStreamingCoAnomalyDetector,
    make_default_phase2b_detector,
    run_legacy_with_degree_mode,
)
from mstc.causal_degree import CappedCausalDegreeTracker

NS = 1_000_000_000


def _make_detector(g_ep: bool, g_br: bool, **kwargs) -> CausalStreamingCoAnomalyDetector:
    defaults = dict(
        window_seconds=900.0,
        max_component_span_sec=900.0,
        hub_train_count_threshold=1000,
        hub_degree_threshold=200,
        bridge_max_deg=5,
        bridge_subject_or_unseen_only=True,
        enable_causal_bridge=True,
        min_unique_edges=2,
        min_active_nodes=3,
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=g_ep,
        guard_cn_bridge_recheck_at_merge=g_br,
    )
    defaults.update(kwargs)
    return CausalStreamingCoAnomalyDetector(**defaults)


def _run_stream(
    det: CausalStreamingCoAnomalyDetector,
    edges: list[tuple[int, int, int, float]],
    *,
    n_nodes: int = 1000,
    node_types: np.ndarray | None = None,
    node_tids: np.ndarray | None = None,
    train_tpl_counts: dict[int, int] | None = None,
    tau_ev: float = 1.5,
    tau_high: float = 5.0,
    batch_size: int = 1,
    flush_at_end: bool = True,
    initial_deg_tracker: CappedCausalDegreeTracker | None = None,
) -> dict:
    src = np.array([e[0] for e in edges], dtype=np.int64)
    dst = np.array([e[1] for e in edges], dtype=np.int64)
    t_ns = np.array([e[2] for e in edges], dtype=np.int64)
    sc = np.array([e[3] for e in edges], dtype=np.float64)
    nts = np.zeros(n_nodes, dtype=np.int8) if node_types is None else node_types
    tids = np.arange(n_nodes, dtype=np.int64) if node_tids is None else node_tids
    return det.run_stream(
        src=src,
        dst=dst,
        t_ns=t_ns,
        event_scores=sc,
        node_types=nts,
        node_template_ids=tids,
        train_tpl_counts={} if train_tpl_counts is None else train_tpl_counts,
        tau_ev=tau_ev,
        tau_high=tau_high,
        batch_size=batch_size,
        flush_at_end=flush_at_end,
        initial_deg_tracker=initial_deg_tracker,
    )


def _make_hub_prefix(hub_node: int, start_peer: int, count: int, t0: int) -> list[tuple[int, int, int, float]]:
    return [(hub_node, start_peer + i, t0 + i, 0.1) for i in range(count)]


# ==============================================================================
# 1. Seed Endpoint Degree Hub (u-side, v-side, and seed-arrival backward lookup)
# ==============================================================================

def test_cn_seed_endpoint_deg_hub_both_sides_and_seed_arrival():
    """Verify G00/G01 wrongly merge via a degree-Hub (>200) seed endpoint while G10/G11 block it."""
    # Case A: Hub on u-side of non-seed contact (u=10 [Hub, deg=201], w=50 [deg<=5])
    # Seed 1: (20, 21) -> contact (20, 50) puts 20 in bridge_contacts[50]
    # Seed 2: (10, 11) where 10 is Hub (deg=201) -> contact (10, 50) tries to merge {10,11} with {20,21}
    edges_u = _make_hub_prefix(10, 300, 201, 1 * NS) + [
        (20, 21, 100 * NS, 10.0),  # seed 1
        (20, 50, 101 * NS, 0.1),   # non-seed: 20 -> w=50
        (10, 11, 102 * NS, 10.0),  # seed 2 (10 is Hub!)
        (10, 50, 103 * NS, 0.1),   # non-seed: Hub 10 (u-side) -> w=50
    ]
    # Case B: Hub on v-side of non-seed contact (w=50 -> v=10 [Hub, deg=201])
    edges_v = _make_hub_prefix(10, 300, 201, 1 * NS) + [
        (20, 21, 100 * NS, 10.0),
        (20, 50, 101 * NS, 0.1),
        (10, 11, 102 * NS, 10.0),
        (50, 10, 103 * NS, 0.1),   # non-seed: w=50 -> Hub 10 (v-side)
    ]
    # Case C: Hub on seed-arrival backward lookup: (10, 50) recorded before 10 becomes seed
    edges_back = _make_hub_prefix(10, 300, 201, 1 * NS) + [
        (20, 21, 100 * NS, 10.0),
        (20, 50, 101 * NS, 0.1),
        (10, 50, 102 * NS, 0.1),   # prior non-seed while 10 is already Hub
        (10, 11, 103 * NS, 10.0),  # 10 becomes seed -> backward lookup via w=50
    ]

    for edges in (edges_u, edges_v, edges_back):
        r00 = _run_stream(_make_detector(False, False), edges)
        r01 = _run_stream(_make_detector(False, True), edges)
        r10 = _run_stream(_make_detector(True, False), edges)
        r11 = _run_stream(_make_detector(True, True), edges)

        assert len(r00["subgraphs"]) == 1 and r00["cn_bridge_merges"] == 1
        assert len(r01["subgraphs"]) == 1 and r01["cn_bridge_merges"] == 1
        assert len(r10["subgraphs"]) == 0 and r10["cn_bridge_merges"] == 0
        assert len(r11["subgraphs"]) == 0 and r11["cn_bridge_merges"] == 0


# ==============================================================================
# 2. Cached Seed Endpoint Crosses 200 -> 201 Between Record and Merge
# ==============================================================================

def test_cn_cached_endpoint_crosses_200_to_201():
    """Cached endpoint A (deg=200 at record) crosses 200->201 before merge with B via w=50."""
    # Case 2a: other_sn (node 10) cached in bridge_contacts[50] at deg=200, then crosses to 201 before node 20 arrives
    # Note: seed (10, 11) + contact (10, 50) + 198 peers = 200 unique neighbors for node 10!
    edges_other = _make_hub_prefix(10, 300, 198, 1 * NS) + [
        (10, 11, 100 * NS, 10.0),  # deg(10)=199 (<=200)
        (10, 50, 101 * NS, 0.1),   # deg(10)=200 (still non-Hub -> cached in bridge_contacts[50])
        (10, 800, 102 * NS, 0.1),  # deg(10)=201 -> NOW HUB!
        (20, 21, 103 * NS, 10.0),  # seed 2 (non-Hub)
        (20, 50, 104 * NS, 0.1),   # non-seed: 20 -> w=50 sees cached other_sn=10 (now Hub!)
    ]
    # Case 2b: ep (node 10) cached in prior_bridge_to_node[10] at deg=200, then crosses to 201 before seed (10, 11)
    edges_prior = _make_hub_prefix(10, 300, 199, 1 * NS) + [
        (20, 21, 100 * NS, 10.0),
        (20, 50, 101 * NS, 0.1),   # cached 20 in bridge_contacts[50]
        (10, 50, 102 * NS, 0.1),   # deg(10)=200 (still non-Hub -> cached (50, t) in prior_bridge_to_node[10])
        (10, 800, 103 * NS, 0.1),  # deg(10)=201 -> NOW HUB!
        (10, 11, 104 * NS, 10.0),  # seed arrival for now-Hub 10
    ]
    # Case 2c: other_sn (node 10) cached in bridge_contacts[50] at deg=200, crosses to 201,
    # then non-Hub node 20 triggers seed-arrival backward lookup via prior_bridge_to_node[20]
    edges_other_seed_back = _make_hub_prefix(10, 300, 198, 1 * NS) + [
        (10, 11, 100 * NS, 10.0),  # deg(10)=199
        (10, 50, 101 * NS, 0.1),   # deg(10)=200 -> cached in bridge_contacts[50]
        (20, 50, 102 * NS, 0.1),   # cached (50, t) in prior_bridge_to_node[20]
        (10, 800, 103 * NS, 0.1),  # deg(10)=201 -> NOW HUB!
        (20, 21, 104 * NS, 10.0),  # seed arrival for non-Hub 20 -> sees cached other_sn=10 (now Hub!)
    ]

    for edges in (edges_other, edges_prior, edges_other_seed_back):
        r00 = _run_stream(_make_detector(False, False), edges)
        r01 = _run_stream(_make_detector(False, True), edges)
        r10 = _run_stream(_make_detector(True, False), edges)
        r11 = _run_stream(_make_detector(True, True), edges)
        assert len(r00["subgraphs"]) == 1 and r00["cn_bridge_merges"] == 1
        assert len(r01["subgraphs"]) == 1 and r01["cn_bridge_merges"] == 1
        assert len(r10["subgraphs"]) == 0 and r10["cn_bridge_merges"] == 0
        assert len(r11["subgraphs"]) == 0 and r11["cn_bridge_merges"] == 0


def test_cn_merge_counter_undercount_when_other_cid_lt_cur_cid():
    """Verify actual cn_bridge_merges counts merges even when earlier comp_id (other_cid < c_u) wins,
    while cn_bridge_merges_legacy_counter exposes the old `other_cid not in active_comps` undercount bug."""
    edges = [
        (10, 11, 100 * NS, 10.0),  # comp_id=0
        (10, 50, 101 * NS, 0.1),   # bridge_contacts[50] gets (10, cid=0)
        (20, 21, 102 * NS, 10.0),  # comp_id=1 (> 0)
        (20, 50, 103 * NS, 0.1),   # non-seed merge(c_u=1, other_cid=0) -> winner=0, cid=1 deleted, cid=0 STILL active!
    ]
    r = _run_stream(_make_detector(True, True), edges)
    assert len(r["subgraphs"]) == 1
    assert r["subgraphs"][0]["active_nodes"] == [10, 11, 20, 21]
    assert r["cn_bridge_merges"] == 1
    assert r["cn_bridge_merges_legacy_counter"] == 0  # old lines 1133/1146 missed this merge!


# ==============================================================================
# 3. Cached Common Neighbor w_br Crosses 5 -> 6 Before Merge
# ==============================================================================

def test_cn_cached_bridge_crosses_5_to_6():
    """Cached w_br=50 has deg=5 when recorded in prior_bridge_to_node[20], crosses 5->6 before seed2 arrives."""
    edges = [
        (10, 11, 100 * NS, 10.0),  # seed 1
        (10, 50, 101 * NS, 0.1),   # deg(50)=1 -> bridge_contacts[50] has 10
        (20, 50, 102 * NS, 0.1),   # deg(50)=2 -> prior_bridge_to_node[20] caches w_br=50!
        # Push w_br=50 from deg=2 -> deg=6 (neighbors 51, 52, 53, 54)
        (50, 51, 103 * NS, 0.1),
        (50, 52, 104 * NS, 0.1),
        (50, 53, 105 * NS, 0.1),
        (50, 54, 106 * NS, 0.1),   # deg(50)=6 -> NO LONGER BRIDGE-ELIGIBLE!
        (20, 21, 107 * NS, 10.0),  # seed 2 -> backward lookup on prior_bridge_to_node[20]
    ]
    r00 = _run_stream(_make_detector(False, False), edges)
    r10 = _run_stream(_make_detector(True, False), edges)
    r01 = _run_stream(_make_detector(False, True), edges)
    r11 = _run_stream(_make_detector(True, True), edges)

    # G00 and G10 do NOT re-check w_br at merge time -> wrongly merge!
    assert len(r00["subgraphs"]) == 1 and r00["cn_bridge_merges"] == 1
    assert len(r10["subgraphs"]) == 1 and r10["cn_bridge_merges"] == 1
    # G01 and G11 re-check _is_bridge_eligible(w_br) at merge time -> reject!
    assert len(r01["subgraphs"]) == 0 and r01["cn_bridge_merges"] == 0
    assert r01["bridge_diagnostics"]["cn_rejected_bridge_ineligible_at_merge"] == 1
    assert len(r11["subgraphs"]) == 0 and r11["cn_bridge_merges"] == 0
    assert r11["bridge_diagnostics"]["cn_rejected_bridge_ineligible_at_merge"] == 1


# ==============================================================================
# 4. Template Frequency Hub (Passive FILE/NET c_train > 1000, even with deg == 1)
# ==============================================================================

def test_cn_template_freq_hub_endpoint_and_seen_passive_bridge():
    n_nodes = 100
    nts = np.zeros(n_nodes, dtype=np.int8)
    nts[10] = 1  # FILE node 10 -> c_train = 1001 => Frequency Hub! (gamma ~= 0.1264)
    nts[51] = 1  # FILE node 51 -> c_train = 5 => seen passive (NOT bridge-eligible!)
    tids = np.arange(n_nodes, dtype=np.int64)
    tr_cnts = {10: 1001, 51: 5}

    # Raw score 40.0 -> au(10) = 40 * 0.1264 = 5.05 > tau_ev=1.5, b = 40*sqrt(0.1264) = 14.22 > 1.5
    # So node 10 is an active seed endpoint AND a Frequency Hub with deg == 2!
    edges_freq_hub_ep = [
        (20, 21, 100 * NS, 10.0),
        (20, 50, 101 * NS, 0.1),
        (10, 11, 102 * NS, 40.0),
        (10, 50, 103 * NS, 0.1),  # Freq Hub 10 contacts subject bridge w=50
    ]
    r00 = _run_stream(_make_detector(False, False), edges_freq_hub_ep, n_nodes=n_nodes, node_types=nts, node_tids=tids, train_tpl_counts=tr_cnts)
    r11 = _run_stream(_make_detector(True, True), edges_freq_hub_ep, n_nodes=n_nodes, node_types=nts, node_tids=tids, train_tpl_counts=tr_cnts)
    assert len(r00["subgraphs"]) == 1 and r00["cn_bridge_merges"] == 1
    assert len(r11["subgraphs"]) == 0 and r11["cn_bridge_merges"] == 0

    # Seen passive FILE node 51 (c_train=5, deg=2 <= 5) MUST NOT act as bridge w!
    edges_seen_passive_w = [
        (20, 21, 100 * NS, 10.0),
        (20, 51, 101 * NS, 0.1),
        (30, 31, 102 * NS, 10.0),
        (30, 51, 103 * NS, 0.1),
    ]
    for ge, gb in ((False, False), (True, True)):
        r = _run_stream(_make_detector(ge, gb), edges_seen_passive_w, n_nodes=n_nodes, node_types=nts, node_tids=tids, train_tpl_counts=tr_cnts)
        assert len(r["subgraphs"]) == 0 and r["cn_bridge_merges"] == 0


# ==============================================================================
# 5. Legal Direct Bridge, Legal CN Bridge, Endpoint Deg > 5 Allowed, Unseen File w
# ==============================================================================

def test_valid_bridges_and_endpoint_not_capped_at_5():
    n_nodes = 200
    nts = np.zeros(n_nodes, dtype=np.int8)
    nts[50] = 1  # unseen FILE (c_train == 0) -> valid bridge!

    # Give seed endpoints 10 and 20 degree = 12 (> 5 and <= 200) to prove endpoints do NOT have <= 5 cap!
    edges_cn_valid = (
        _make_hub_prefix(10, 60, 10, 1 * NS)
        + _make_hub_prefix(20, 80, 10, 20 * NS)
        + [
            (10, 11, 100 * NS, 10.0),  # seed 1 (deg(10)=11)
            (10, 50, 101 * NS, 0.1),   # deg(10)=12, deg(50)=1
            (20, 50, 102 * NS, 0.1),   # deg(20)=11, deg(50)=2 (bridge-first for 20!)
            (20, 21, 103 * NS, 10.0),  # seed 2 (deg(20)=12) -> merges cleanly via unseen FILE w=50!
        ]
    )
    r11 = _run_stream(_make_detector(True, True), edges_cn_valid, n_nodes=n_nodes, node_types=nts)
    assert len(r11["subgraphs"]) == 1
    assert r11["subgraphs"][0]["active_nodes"] == [10, 11, 20, 21]
    assert r11["cn_bridge_merges"] == 1

    # Valid direct bridge (arrives after both seed edges)
    edges_dir_after = [
        (10, 11, 100 * NS, 10.0),
        (20, 21, 101 * NS, 10.0),
        (10, 20, 102 * NS, 0.1),  # direct bridge between seed 10 and seed 20
    ]
    r_dir = _run_stream(_make_detector(True, True), edges_dir_after, n_nodes=n_nodes, node_types=nts)
    assert len(r_dir["subgraphs"]) == 1
    assert r_dir["subgraphs"][0]["active_nodes"] == [10, 11, 20, 21]
    assert r_dir["direct_bridge_merges"] == 1


# ==============================================================================
# 6. Out-of-Order Direct Bridge Counterexample (Independent Defect Not Mixed into G11)
# ==============================================================================

def test_out_of_order_direct_bridge_counterexample_isolated_from_g11():
    """Bridge edge (10, 20) arrives BEFORE 2nd seed edge (20, 21) within window W, with deg(10)=deg(20)=10 (>5, <=200).

    - Offline B1 merges them via bidirectional direct bridge.
    - Streaming G00..G11 (keeping direct bridge unchanged per Section 3) do NOT merge them because
      no prior direct-bridge buffer exists for endpoints with deg > 5.
    - Also tests out-of-window (dt = W + 1) rejection in BOTH offline and streaming.
    """
    n_nodes = 200
    nts = np.zeros(n_nodes, dtype=np.int8)
    tids = np.arange(n_nodes, dtype=np.int64)
    edges_ooo = (
        _make_hub_prefix(10, 60, 8, 1 * NS)
        + _make_hub_prefix(20, 80, 8, 20 * NS)
        + [
            (10, 11, 100 * NS, 10.0),  # seed 1
            (10, 20, 110 * NS, 0.1),   # non-seed direct bridge arrives BEFORE seed 2!
            (20, 21, 120 * NS, 10.0),  # seed 2 (within 10s <= 900s)
        ]
    )
    for ge, gb in ((False, False), (True, False), (False, True), (True, True)):
        r = _run_stream(_make_detector(ge, gb), edges_ooo, n_nodes=n_nodes, node_types=nts, node_tids=tids)
        assert len(r["subgraphs"]) == 0
        assert r["direct_bridge_merges"] == 0

    # Verify offline B1 DOES merge them via direct bridge
    src = np.array([e[0] for e in edges_ooo], dtype=np.int64)
    dst = np.array([e[1] for e in edges_ooo], dtype=np.int64)
    t_ns = np.array([e[2] for e in edges_ooo], dtype=np.int64)
    sc = np.array([e[3] for e in edges_ooo], dtype=np.float64)
    val_s = np.array([150, 151], dtype=np.int64)
    val_d = np.array([152, 153], dtype=np.int64)
    val_t = np.array([1 * NS, 10000 * NS], dtype=np.int64)
    val_sc = np.array([0.5, 0.5], dtype=np.float64)
    b1 = run_legacy_with_degree_mode(
        degree_mode="D1_capped", train_tpl_counts={}, node_types=nts, node_template_ids=tids,
        val_src=val_s, val_dst=val_d, val_t=val_t, val_scores=val_sc,
        test_src=src, test_dst=dst, test_t=t_ns, test_scores=sc, batch_size=1,
    )
    assert b1["test_direct_bridge_merges"] == 1
    assert b1["test_n_qualifying_subgraphs"] == 1

    # Out-of-window direct bridge (dt = 900s + 1ns) MUST be rejected
    edges_oow = [
        (10, 11, 100 * NS, 10.0),
        (20, 21, 101 * NS, 10.0),
        (10, 20, 100 * NS + 900 * NS + 1, 0.1),  # 900s + 1ns after seed 1
    ]
    r_oow = _run_stream(_make_detector(True, True), edges_oow, n_nodes=n_nodes, node_types=nts, node_tids=tids)
    assert len(r_oow["subgraphs"]) == 0 and r_oow["direct_bridge_merges"] == 0


# ==============================================================================
# 7. Reverse Dups, Self-Loop, Same-TS, Exact Window/Span Boundaries, EOF, Hub Alert Preserved
# ==============================================================================

def test_edge_cases_window_span_selfloop_samets_eof_and_hub_alert():
    # Reverse dups & self-loop do NOT inflate degree beyond 5 for w=50
    edges_rev_self = [
        (50, 50, 1 * NS, 0.1),  # self-loop (deg still 0)
        (50, 51, 2 * NS, 0.1),
        (51, 50, 3 * NS, 0.1),  # reverse dup (deg still 1)
        (50, 52, 4 * NS, 0.1),
        (50, 53, 5 * NS, 0.1),  # deg=3
        (10, 11, 100 * NS, 10.0),
        (10, 50, 100 * NS, 0.1),  # same timestamp! deg(50)=4
        (20, 21, 100 * NS, 10.0),
        (20, 50, 100 * NS, 0.1),  # same timestamp! deg(50)=5 (exact boundary <= 5 -> valid!)
    ]
    r = _run_stream(_make_detector(True, True), edges_rev_self, batch_size=1)
    assert len(r["subgraphs"]) == 1 and r["cn_bridge_merges"] == 1

    # Exact window boundary (dt == 900s accepted vs 900s+1ns rejected)
    edges_win_ok = [
        (10, 11, 100 * NS, 10.0),
        (20, 21, 100 * NS + 900 * NS, 10.0),
        (10, 20, 100 * NS + 900 * NS, 0.1),
    ]
    edges_win_fail = [
        (10, 11, 100 * NS, 10.0),
        (20, 21, 100 * NS + 900 * NS, 10.0),
        (10, 20, 100 * NS + 900 * NS + 1, 0.1),
    ]
    assert len(_run_stream(_make_detector(True, True), edges_win_ok)["subgraphs"]) == 1
    assert len(_run_stream(_make_detector(True, True), edges_win_fail)["subgraphs"]) == 0

    # Exact span rejection (new_max - new_min == 900s+1ns rejected)
    edges_span_rej = [
        (10, 11, 100 * NS, 10.0),
        (11, 12, 600 * NS, 10.0),           # merges with seed1 (span=500s)
        (12, 13, 100 * NS + 900 * NS + 1, 10.0),  # dt=400s<=900s from 600s, BUT total span=900s+1ns > 900s!
    ]
    r_span = _run_stream(_make_detector(True, True), edges_span_rej)
    assert r_span["span_rejected_merges"] == 1
    assert len(r_span["subgraphs"]) == 1
    assert r_span["subgraphs"][0]["active_nodes"] == [10, 11, 12]

    # EOF semantics: flush_at_end=False vs True
    r_no_eof = _run_stream(_make_detector(True, True), edges_rev_self, flush_at_end=False)
    assert r_no_eof["n_settled_total"] == 0 and r_no_eof["n_unsettled_at_end"] == 1
    r_eof = _run_stream(_make_detector(True, True), edges_rev_self, flush_at_end=True)
    assert r_eof["n_settled_total"] == 1 and r_eof["subgraphs"][0]["settled_by"] == "eof_flush"

    # Hub entity MUST NOT be deleted or prevented from alerting when connected via non-Hub neighbor!
    edges_hub_alert = _make_hub_prefix(10, 300, 201, 1 * NS) + [
        (10, 20, 100 * NS, 10.0),  # 10 is Hub, 20 is non-Hub
        (20, 30, 101 * NS, 10.0),  # merges with (10,20) via non-Hub 20!
    ]
    r_ha = _run_stream(_make_detector(True, True), edges_hub_alert, tau_high=5.0)
    assert len(r_ha["subgraphs"]) == 1
    assert r_ha["subgraphs"][0]["active_nodes"] == [10, 20, 30]
    assert r_ha["subgraphs"][0]["alert_peak_anchor"] == 1
    assert 10 in r_ha["alerted_nodes_first_ts"]


# ==============================================================================
# 8. D1_cont: Cross-Split Dedup, Single-Endpoint Saturation, State Restore & VAL Isolation
# ==============================================================================

def test_d1_cont_dedup_saturation_restore_and_val_isolation():
    # (a) Same neighbor repeated across TRAIN -> VAL -> TEST MUST NOT sum degrees!
    tr_s = np.array([1, 1, 1, 1, 1], dtype=np.int64)
    tr_d = np.array([2, 3, 4, 2, 3], dtype=np.int64)  # deg(1) = 3: {2,3,4}
    va_s = np.array([1, 2, 1], dtype=np.int64)
    va_d = np.array([2, 1, 5], dtype=np.int64)        # adds ONLY 5 -> deg(1) = 4: {2,3,4,5}
    te_s = np.array([1, 1], dtype=np.int64)
    te_d = np.array([4, 6], dtype=np.int64)           # adds ONLY 6 -> deg(1) = 5 (NOT 3+2+2=7!)

    t_cont = CappedCausalDegreeTracker(bridge_max_deg=5, hub_deg=200)
    t_cont.update_split_stream(tr_s, tr_d, batch_size=2)
    assert t_cont.capped_degree(1) == 3
    s_after_tr = t_cont.export_state()
    t_cont.update_split_stream(va_s, va_d, batch_size=2)
    assert t_cont.capped_degree(1) == 4
    s_after_va = t_cont.export_state()
    t_cont.update_split_stream(te_s, te_d, batch_size=2)
    assert t_cont.capped_degree(1) == 5
    assert t_cont.is_bridge_deg_ok(1)

    # Restore from exported state MUST match continuous stream bit-for-bit
    t_restored = CappedCausalDegreeTracker.from_state(s_after_tr)
    t_restored.update_split_stream(va_s, va_d, batch_size=2)
    assert t_restored.export_state() == s_after_va
    t_restored2 = CappedCausalDegreeTracker.from_state(s_after_va)
    t_restored2.update_split_stream(te_s, te_d, batch_size=2)
    assert t_restored2.export_state() == t_cont.export_state()

    # (b) Single-endpoint saturation across splits: node 10 saturates in TRAIN (deg=201),
    # then (10, 99) in TEST still counts 10 for unsaturated node 99!
    tr_sat_s = np.full(201, 10, dtype=np.int64)
    tr_sat_d = np.arange(300, 501, dtype=np.int64)
    t_sat = CappedCausalDegreeTracker(bridge_max_deg=5, hub_deg=200)
    t_sat.update_split_stream(tr_sat_s, tr_sat_d, batch_size=64)
    assert t_sat.is_saturated(10) and t_sat.is_deg_hub(10)
    t_sat_re = CappedCausalDegreeTracker.from_state(t_sat.export_state())
    t_sat_re.update_batch(
        np.array([10, 99, 99, 99, 99, 99], dtype=np.int64),
        np.array([99, 601, 602, 603, 604, 605], dtype=np.int64),
    )
    assert t_sat_re.is_saturated(10)
    assert t_sat_re.capped_degree(99) == 6
    assert not t_sat_re.is_bridge_deg_ok(99)

    # (c) VAL evidence isolation under fit_val_and_detect(degree_continuity="D1_cont"):
    # Put a huge score on node 10 and bridge contact (10, 50) in VAL; TEST must NOT inherit VAL peak or VAL bridge!
    n_nodes = 100
    nts = np.zeros(n_nodes, dtype=np.int8)
    tids = np.arange(n_nodes, dtype=np.int64)
    tr_src = np.array([1, 2], dtype=np.int64)
    tr_dst = np.array([2, 3], dtype=np.int64)
    # VAL has a 1-hour span, node 10 gets score 50.0 (peak) & contacts w=50
    val_src = np.array([10, 10, 80, 81, 82, 83], dtype=np.int64)
    val_dst = np.array([11, 50, 81, 82, 83, 84], dtype=np.int64)
    val_t = np.array([100, 101, 500, 1000, 4000, 8000], dtype=np.int64) * NS
    val_sc = np.array([50.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    # TEST has ONLY ONE seed edge (20, 21) + contact (20, 50) at t=8050s (within 900s of VAL if leaked!)
    # and ONE isolated seed edge (10, 12) with score 2.0 (would exceed tau_high if VAL peak 50.0 leaked!)
    te_src = np.array([20, 20, 10], dtype=np.int64)
    te_dst = np.array([21, 50, 12], dtype=np.int64)
    te_t = np.array([8050, 8051, 8052], dtype=np.int64) * NS
    te_sc = np.array([2.0, 0.1, 2.0], dtype=np.float64)

    det = _make_detector(True, True)
    out = det.fit_val_and_detect(
        train_tpl_counts={}, node_types=nts, node_template_ids=tids,
        val_src=val_src, val_dst=val_dst, val_t=val_t, val_scores=val_sc,
        test_src=te_src, test_dst=te_dst, test_t=te_t, test_scores=te_sc,
        batch_size=2, flush_at_end=True,
        degree_continuity="D1_cont", train_src=tr_src, train_dst=tr_dst,
    )
    # Because VAL bridge_contacts & VAL causal_node_max are NOT leaked into TEST:
    # (20,21) cannot bridge to VAL's (10,11) via w=50, AND node 10's TEST max is 2.0 (NOT 50.0!)
    assert out["test_n_qualifying_subgraphs"] == 0
    pos10 = int(np.searchsorted(out["node_ids"], 10))
    assert out["node_asym_max"][pos10] == pytest.approx(2.0)


# ==============================================================================
# 9. Prefix Consistency Tests for Both G11_reset and G11_cont (No Forced EOF!)
# ==============================================================================

@pytest.mark.parametrize("use_cont", [False, True])
def test_prefix_consistency_g11_reset_and_cont_no_forced_flush(use_cont: bool):
    n_nodes = 600
    nts = np.zeros(n_nodes, dtype=np.int8)
    tids = np.arange(n_nodes, dtype=np.int64)

    init_tr = None
    if use_cont:
        init_tr = CappedCausalDegreeTracker(bridge_max_deg=5, hub_deg=200)
        init_tr.update_batch(np.array([1, 2, 50], dtype=np.int64), np.array([500, 501, 502], dtype=np.int64))

    # Prefix P: 4 microbatches of bs=8 (32 events)
    # Comp 1 at t=100..110s (nodes 1,2,3,4 via legal cn_br w=50) -> close_ts=1900s -> settles inside P!
    # Comp 2 at t=2400..2410s (nodes 20,21,22,23) -> close_ts=4200s -> UNSETTLED at end of P!
    p_edges = [
        (1, 2, 100 * NS, 12.0),
        (1, 50, 102 * NS, 0.1),
        (3, 50, 104 * NS, 0.1),
        (3, 4, 106 * NS, 12.0),
        (60, 61, 300 * NS, 0.2),
        (62, 63, 500 * NS, 0.2),
        (64, 65, 700 * NS, 0.2),
        (66, 67, 900 * NS, 0.2),
        (70, 71, 1100 * NS, 0.2),
        (72, 73, 1300 * NS, 0.2),
        (74, 75, 1500 * NS, 0.2),
        (76, 77, 1700 * NS, 0.2),
        (78, 79, 1950 * NS, 0.2),  # triggers settlement of Comp 1!
        (80, 81, 2000 * NS, 0.2),
        (82, 83, 2100 * NS, 0.2),
        (84, 85, 2200 * NS, 0.2),
        (20, 21, 2400 * NS, 3.0),
        (21, 22, 2405 * NS, 3.0),
        (22, 23, 2410 * NS, 3.0),
        (86, 87, 2420 * NS, 0.2),
        (88, 89, 2440 * NS, 0.2),
        (90, 91, 2460 * NS, 0.2),
        (92, 93, 2480 * NS, 0.2),
        (94, 95, 2500 * NS, 0.2),
    ]
    s1_edges = [(100 + i, 120 + i, (2600 + i * 350) * NS, 0.2) for i in range(8)]
    # Adversarial suffix S2: pushes settled nodes 1 & 50 across 5->6 and 200->201, spikes 999.0 on 1 & 20, adds late bridges!
    s2_edges = (
        [(1, 200 + i, (2600 + i) * NS, 999.0 if i == 0 else 0.1) for i in range(210)]
        + [(50, 450 + i, (2900 + i) * NS, 0.1) for i in range(10)]
        + [(20, 25, 3000 * NS, 999.0), (1, 20, 3005 * NS, 0.1)]
        + [(140 + i, 150 + i, (4300 + i * 100) * NS, 0.1) for i in range(2)]
    )

    det = _make_detector(True, True)
    rp = _run_stream(det, p_edges, n_nodes=n_nodes, node_types=nts, node_tids=tids, batch_size=8, flush_at_end=False, initial_deg_tracker=init_tr)
    r1 = _run_stream(det, p_edges + s1_edges, n_nodes=n_nodes, node_types=nts, node_tids=tids, batch_size=8, flush_at_end=False, initial_deg_tracker=init_tr)
    r2 = _run_stream(det, p_edges + s2_edges, n_nodes=n_nodes, node_types=nts, node_tids=tids, batch_size=8, flush_at_end=False, initial_deg_tracker=init_tr)

    t_pe = p_edges[-1][2]
    assert rp["n_settled_before_eof"] == 1 and rp["n_unsettled_at_end"] == 1
    sp = [sg for sg in rp["subgraphs"] if sg["settle_ts"] <= t_pe]
    sp1 = [sg for sg in r1["subgraphs"] if sg["settle_ts"] <= t_pe]
    sp2 = [sg for sg in r2["subgraphs"] if sg["settle_ts"] <= t_pe]
    assert sp == sp1 == sp2
    assert sp[0]["active_nodes"] == [1, 2, 3, 4]
    assert sp[0]["alert_peak_anchor"] == 1
    for w in (1, 2, 3, 4):
        assert rp["alerted_nodes_first_ts"][w] == r1["alerted_nodes_first_ts"][w] == r2["alerted_nodes_first_ts"][w]
