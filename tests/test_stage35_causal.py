"""Comprehensive Stage 3.5 CPU Unit Tests.

Covers:
1. D1 causal degree boundaries (5/6, 200/201), duplicate edges, reverse edges,
   self-loops, single-endpoint saturation + immediate set release, split reset,
   and 100% Python vs C & Exact vs Capped equivalence.
2. Qorig vs Qpos time-gap boundaries: empty positive gaps, single positive gap,
   rounded Q50 == Q90 (no +1 ns fabrication) + next-distinct-gap comparison,
   zero-gap exclusion, and bit-exact native C vs PyTorch HistoryStore+MultiScaleNeighborLoader parity.
3. Track (a) D0 parity against legacy `CoAnomalyDetector`.
4. Track (b) Full-causal Prefix Consistency Tests (no forced flush at prefix end):
   same complete prefix + 2 divergent future suffixes (degree crossing 5/200,
   extreme future peak spikes, future bridges, late attributes & new nodes) ->
   100% identical settled alerts, component members, scores, and first_alert_ts;
   unsettled components separated cleanly.
5. Isolated normalization trial (`//`, valid `::ffff:a.b.c.d`, `<UNNAMED fd:N>`)
   without modifying production `semantic_normalization.py`.
6. Lightweight atomic epoch-boundary `last_resumable` checkpointing:
   forbids HistoryStore tensors, verifies exact epoch-boundary resume equivalence
   on a CPU multi-epoch run.
"""
from __future__ import annotations

import copy
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mstc.causal_co_anomaly import (
    CausalStreamingCoAnomalyDetector,
    compute_train_template_counts_from_ids,
    make_default_phase2b_detector,
    run_legacy_with_degree_mode,
)
from mstc.causal_degree import (
    CappedCausalDegreeTracker,
    compute_d1_exact_reference,
    run_d1_capped_stream,
)
from mstc.history_store import HistoryStore
from mstc.multiscale_sampler import MultiScaleNeighborLoader
from mstc.norm_trial import compare_single_entity, trial_normalize_entity_text
from mstc.resumable_checkpoint import (
    load_last_resumable,
    restore_rng_state,
    save_last_resumable_atomic,
)
from mstc.semantic_normalization import normalize_entity_text
from mstc.stage35_native_loader import (
    load_native,
    native_compute_train_gaps_ns,
    native_d1_capped,
    native_d1_exact,
)
from mstc.time_gap_stage35 import (
    compute_consecutive_train_gaps_ns,
    fit_qorig_and_qpos_from_gaps,
)


# ==============================================================================
# 1. D1 Causal Degree Unit Tests (Section 4.4 & 6.2)
# ==============================================================================

def test_d1_capped_boundaries_dups_reverse_selfloop_saturation_and_reset():
    tr = CappedCausalDegreeTracker(bridge_max_deg=5, hub_deg=200)
    assert tr.cap == 201

    # Self-loop must NOT increase degree
    tr.update_batch(np.array([10]), np.array([10]), np.array([100]))
    assert tr.capped_degree(10) == 0
    assert tr.is_bridge_deg_ok(10)
    assert not tr.is_deg_hub(10)
    assert tr.active_set_count() == 0  # lazy allocation!

    # Add 5 unique neighbors to node 10 + duplicates + reverse edges -> deg == 5 (still bridge OK)
    tr.update_batch(
        np.array([10, 10, 11, 10, 12, 10, 10, 10]),
        np.array([11, 11, 10, 12, 10, 13, 14, 15]),
        np.array([200] * 8),
    )
    assert tr.capped_degree(10) == 5
    assert tr.is_bridge_deg_ok(10)
    assert not tr.is_deg_hub(10)

    # 6th unique neighbor -> crosses 5 -> 6 (loses bridge eligibility)
    tr.update_batch(np.array([10]), np.array([16]), np.array([300]))
    assert tr.capped_degree(10) == 6
    assert not tr.is_bridge_deg_ok(10)
    assert not tr.is_deg_hub(10)
    assert tr.threshold_crossings()["first_bridge_loss_batch"][10] == 2

    # Bring node 10 up to exactly 200 unique neighbors (not yet hub, not saturated)
    peers_7_to_200 = np.arange(1000, 1000 + 194, dtype=np.int64)
    tr.update_batch(np.full(194, 10, dtype=np.int64), peers_7_to_200, np.full(194, 400, dtype=np.int64))
    assert tr.capped_degree(10) == 200
    assert not tr.is_deg_hub(10)
    assert not tr.is_saturated(10)

    # 201st unique neighbor -> saturates node 10, immediately releases node 10's set!
    sets_before = tr.active_set_count()
    tr.update_batch(np.array([10]), np.array([2000]), np.array([500]))
    assert tr.capped_degree(10) == 201
    assert tr.is_deg_hub(10)
    assert tr.is_saturated(10)
    assert 10 not in tr._neighbors  # neighbor set freed immediately!
    assert tr.capped_degree(2000) == 1
    assert tr.active_set_count() == sets_before  # -1 freed for node 10, +1 newly allocated for node 2000

    # Single-endpoint saturation check: future edge (10, 2001) keeps 10 saturated,
    # while unsaturated peer 2001 STILL records 10 and updates normally!
    tr.update_batch(np.array([10, 2001, 2001, 2001, 2001, 2001]), np.array([2001, 3001, 3002, 3003, 3004, 3005]), np.full(6, 600))
    assert tr.is_saturated(10)
    assert tr.capped_degree(2001) == 6  # 10 + 3001..3005
    assert not tr.is_bridge_deg_ok(2001)

    # Split reset clears all state cleanly
    tr.reset_split()
    assert tr.capped_degree(10) == 0
    assert not tr.is_saturated(10)
    assert tr.active_set_count() == 0
    assert tr.saturated_count() == 0


def test_d1_exact_vs_capped_python_and_native_c_equivalence():
    rng = np.random.default_rng(42)
    n_nodes = 400
    n_events = 6000
    # Skewed distribution so some nodes cross 5->6 and some cross 200->201, plus self-loops & dups
    src = rng.choice(n_nodes, size=n_events, p=np.linspace(10, 1, n_nodes) / np.linspace(10, 1, n_nodes).sum())
    dst = rng.integers(0, n_nodes, size=n_events)
    # Inject a guaranteed super-hub node 0 crossing 201 and self-loops
    src[:260] = 0
    dst[:260] = np.arange(260) % 250  # includes self-loop 0->0 and duplicates
    t = np.cumsum(rng.integers(0, 5, size=n_events, dtype=np.int64)) + 1_000_000_000

    for bs in (1, 17, 128):
        exact_py = compute_d1_exact_reference(src, dst, t, batch_size=bs, bridge_max_deg=5, hub_deg=200)
        cap_py = run_d1_capped_stream(src, dst, t, batch_size=bs, bridge_max_deg=5, hub_deg=200)
        exact_c = native_d1_exact(n_nodes, src, dst, batch_size=bs, bridge_max_deg=5, hub_deg=200, return_flags=True)
        cap_c = native_d1_capped(n_nodes, src, dst, batch_size=bs, bridge_max_deg=5, hub_deg=200, return_flags=True)

        assert np.array_equal(exact_py.src_is_deg_hub, cap_py["src_is_deg_hub"])
        assert np.array_equal(exact_py.dst_is_deg_hub, cap_py["dst_is_deg_hub"])
        assert np.array_equal(exact_py.src_bridge_deg_ok, cap_py["src_bridge_deg_ok"])
        assert np.array_equal(exact_py.dst_bridge_deg_ok, cap_py["dst_bridge_deg_ok"])
        assert exact_py.first_bridge_loss_batch == cap_py["first_bridge_loss_batch"]
        assert exact_py.first_hub_cross_batch == cap_py["first_hub_cross_batch"]

        assert exact_c["flags_ordered_hash"] == cap_c["flags_ordered_hash"]
        assert np.array_equal(exact_c["flags"], cap_c["flags"])
        assert np.array_equal(exact_c["bridge_loss_batch"], cap_c["bridge_loss_batch"])
        assert np.array_equal(exact_c["hub_cross_batch"], cap_c["hub_cross_batch"])

        # Cross-check C flags vs Python flags bit-for-bit
        py_flags = (
            exact_py.src_is_deg_hub.astype(np.uint8)
            | (exact_py.dst_is_deg_hub.astype(np.uint8) << 1)
            | (exact_py.src_bridge_deg_ok.astype(np.uint8) << 2)
            | (exact_py.dst_bridge_deg_ok.astype(np.uint8) << 3)
        )
        assert np.array_equal(py_flags, exact_c["flags"])


# ==============================================================================
# 2. Qorig vs Qpos Edge Cases & Native C vs PyTorch HistoryStore Parity (Section 3)
# ==============================================================================

def test_qorig_qpos_edge_cases_no_1ns_fabrication():
    # Case A: empty positive gaps (all delta == 0)
    res_empty = fit_qorig_and_qpos_from_gaps(np.array([0, 0, 0, 0], dtype=np.int64))
    assert res_empty["Qpos"].status == "degenerate_no_positive_gaps"
    assert res_empty["Qpos"].effective_scales == 0
    assert res_empty["Qpos"].tau_short_ns is None

    # Case B: single distinct positive gap -> effective_scales == 1, NO +1 ns!
    res_single = fit_qorig_and_qpos_from_gaps(np.array([0, 0, 1_000_000, 1_000_000, 1_000_000], dtype=np.int64))
    assert res_single["Qpos"].status == "degenerate_single_positive_gap"
    assert res_single["Qpos"].effective_scales == 1
    assert res_single["Qpos"].tau_short_ns == 1_000_000
    assert res_single["Qpos"].tau_medium_ns == 1_000_000
    assert res_single["Qpos"].alt_next_distinct_medium_ns is None

    # Case C: Q50 == Q90 with strictly larger observed positive gap -> report alt comparison without +1 ns!
    gaps_eq = np.array([1_000_000] * 92 + [2_000_000] * 5 + [10_000_000] * 3, dtype=np.int64)
    res_eq = fit_qorig_and_qpos_from_gaps(gaps_eq)
    assert res_eq["Qpos"].status == "degenerate_medium_empty_q50_eq_q90"
    assert res_eq["Qpos"].effective_scales == 2
    assert res_eq["Qpos"].tau_short_ns == 1_000_000
    assert res_eq["Qpos"].tau_medium_ns == 1_000_000  # NOT 1_000_001!
    assert res_eq["Qpos"].alt_next_distinct_medium_ns == 2_000_000
    assert "Qpos_next_distinct" in res_eq
    assert res_eq["Qpos_next_distinct"].tau_medium_ns == 2_000_000
    assert res_eq["Qpos_next_distinct"].effective_scales == 3


def test_native_c_multiscale_matches_pytorch_history_store_exact():
    rng = np.random.default_rng(7)
    n_nodes = 30
    n_events = 500
    src = rng.integers(0, n_nodes, size=n_events, dtype=np.int64)
    dst = rng.integers(0, n_nodes, size=n_events, dtype=np.int64)
    # Include deliberate same-timestamp bursts & self-loops
    dt = rng.choice([0, 0, 100, 10_000, 1_000_000], size=n_events)
    t_ns = np.cumsum(dt).astype(np.int64) + 1_000_000_000
    eids = np.arange(n_events, dtype=np.int64)

    # Check gap computation parity Python vs C
    g_py = compute_consecutive_train_gaps_ns(src, dst, t_ns, num_nodes=n_nodes)
    g_c, diag_c = native_compute_train_gaps_ns(n_nodes, src, dst, t_ns)
    assert np.array_equal(g_py["gaps_ns"], g_c)
    assert g_py["n_zero_gaps"] == diag_c["n_zero_gaps"]
    assert g_py["zero_from_selfloop_dual_read"] == diag_c["zero_from_selfloop_dual_read"]

    # Compare C simulator vs PyTorch HistoryStore + MultiScaleNeighborLoader for both tau_short=0 and tau_short>0
    lib = load_native()
    for tau_s, tau_m in [(0, 50_000), (5_000, 500_000)]:
        bs = 32
        hs = HistoryStore(num_nodes=n_nodes, candidate_capacity=64, device="cpu")
        loader = MultiScaleNeighborLoader(
            history_store=hs, tau_short_ns=tau_s, tau_medium_ns=tau_m,
            short_budget=8, medium_budget=8, long_budget=8,
        )
        py_src_s = py_src_m = py_src_l = 0
        py_src_ne_s = py_src_ne_m = py_src_ne_l = 0
        py_src_vis = 0
        for b0 in range(0, n_events, bs):
            b1 = min(n_events, b0 + bs)
            sb = torch.from_numpy(src[b0:b1])
            db = torch.from_numpy(dst[b0:b1])
            tb = torch.from_numpy(t_ns[b0:b1])
            eb = torch.from_numpy(eids[b0:b1])
            # Call MultiScaleNeighborLoader(sb, db, tb) directly (exact training/eval path!)
            res = loader(sb, db, tb)
            src_pos = res["src_query_index"]
            sm = res["short_mask"][src_pos].sum(dim=1)
            mm = res["medium_mask"][src_pos].sum(dim=1)
            lm = res["long_mask"][src_pos].sum(dim=1)
            py_src_s += int(sm.sum().item())
            py_src_m += int(mm.sum().item())
            py_src_l += int(lm.sum().item())
            py_src_ne_s += int((sm > 0).sum().item())
            py_src_ne_m += int((mm > 0).sum().item())
            py_src_ne_l += int((lm > 0).sum().item())
            py_src_vis += int(((sm + mm + lm) > 0).sum().item())
            hs.insert(sb, db, eb, tb)

        ts_ring = np.full((n_nodes, 64), -1, dtype=np.int64)
        eid_ring = np.full((n_nodes, 64), -1, dtype=np.int64)
        head = np.zeros(n_nodes, dtype=np.int32)
        cnt = np.zeros(n_nodes, dtype=np.int32)
        stats = np.zeros(48, dtype=np.int64)
        rc = lib.simulate_multiscale_c64_exact(
            n_nodes, 64, bs, tau_s, tau_m, 8, 8, 8, n_events,
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            t_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ts_ring.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            eid_ring.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            head.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            0, b"",
        )
        assert rc == 0
        assert int(stats[1]) == py_src_vis
        assert int(stats[4]) == py_src_ne_s
        assert int(stats[5]) == py_src_ne_m
        assert int(stats[6]) == py_src_ne_l
        assert int(stats[7]) == py_src_s
        assert int(stats[8]) == py_src_m
        assert int(stats[9]) == py_src_l


import ctypes


# ==============================================================================
# 3. Track (a) D0 Parity vs Legacy CoAnomalyDetector
# ==============================================================================

def test_track_a_d0_matches_legacy_co_anomaly_detector_exact():
    rng = np.random.default_rng(123)
    n_nodes = 120
    node_types = np.array([i % 3 for i in range(n_nodes)], dtype=np.int8)
    node_tpl_ids = np.arange(n_nodes, dtype=np.int64) % 40
    node_tpl_map = {i: f"tpl_{int(node_tpl_ids[i])}" for i in range(n_nodes)}

    tr_src = rng.integers(0, n_nodes, size=2000, dtype=np.int64)
    tr_dst = rng.integers(0, n_nodes, size=2000, dtype=np.int64)

    val_src = rng.integers(0, n_nodes, size=1000, dtype=np.int64)
    val_dst = rng.integers(0, n_nodes, size=1000, dtype=np.int64)
    val_t = np.arange(1000, dtype=np.int64) * 3_600_000_000  # 1000s span
    val_sc = rng.uniform(0.1, 2.0, size=1000).astype(np.float32)

    te_src = rng.integers(0, n_nodes, size=1200, dtype=np.int64)
    te_dst = rng.integers(0, n_nodes, size=1200, dtype=np.int64)
    te_t = np.arange(1200, dtype=np.int64) * 3_600_000_000
    te_sc = rng.uniform(0.1, 2.0, size=1200).astype(np.float32)
    # Inject a strong 3-node co-anomalous attack subgraph in TEST
    te_src[500:503] = [0, 3, 6]
    te_dst[500:503] = [3, 6, 9]
    te_t[500:503] = [te_t[500], te_t[500] + 1_000_000_000, te_t[500] + 2_000_000_000]
    te_sc[500:503] = 15.0

    # Legacy detector
    det = make_default_phase2b_detector()
    det.fit_train_familiarity(tr_src, tr_dst, node_types, node_tpl_map)
    det.fit_val(val_src, val_dst, val_t, val_sc, node_types, node_tpl_map)
    out_leg = det.detect(te_src, te_dst, te_t, te_sc, node_types, node_tpl_map)

    # Track (a) D0
    tr_cnts = compute_train_template_counts_from_ids(tr_src, tr_dst, node_tpl_ids)
    out_d0 = run_legacy_with_degree_mode(
        degree_mode="D0",
        train_tpl_counts=tr_cnts,
        node_types=node_types,
        node_template_ids=node_tpl_ids,
        val_src=val_src, val_dst=val_dst, val_t=val_t, val_scores=val_sc,
        test_src=te_src, test_dst=te_dst, test_t=te_t, test_scores=te_sc,
    )

    assert np.isclose(out_d0["tau_ev"], det.tau_ev_, atol=1e-12)
    assert np.isclose(out_d0["tau_high"], det.val_c1f_max_threshold_asym_, atol=1e-12)
    assert np.array_equal(out_d0["node_ids"], out_leg["node_ids"])
    assert np.array_equal(out_d0["y_hat"], out_leg["decisions"]["Subgraph_PeakAnchor"]["y_hat"])
    assert np.allclose(out_d0["node_scores"], out_leg["node_scores"], atol=1e-10)


# ==============================================================================
# 4. Prefix Consistency Tests (Section 4.6)
# ==============================================================================

def test_prefix_consistency_causal_streaming_exact_no_flush():
    """Same prefix P + two adversarial divergent future suffixes S1 vs S2:
    - S1 stays quiet.
    - S2 pushes prefix nodes across deg 5->6 and 200->201, injects an extreme future spike
      (score=999.0) on prefix nodes, adds future bridge edges, and introduces new nodes.
    Assert: ALL components settled inside P have 100% identical alert entity set, members,
            peak score, energy, and first_alert_ts; unsettled components separated cleanly.
    """
    ns = 1_000_000_000
    n_nodes = 600
    node_types = np.zeros(n_nodes, dtype=np.int8)  # subjects so gamma=1.0 cleanly
    node_tpl_ids = np.arange(n_nodes, dtype=np.int64)

    # Prefix P: microbatch size = 8, total 32 events (4 complete microbatches!)
    # Component 1 (at t=100s..110s, nodes 1,2,3,4) -> close_ts = 100 + 1800 = 1900s
    # Later benign events in P reach t = 2500s -> Component 1 MUST settle inside P!
    # Component 2 (at t=2400s..2410s, nodes 20,21,22,23) -> close_ts = 4200s -> UNSETTLED at end of P!
    p_src = np.array([1, 2, 3, 50, 51, 52, 53, 54,
                      60, 61, 62, 63, 64, 65, 66, 67,
                      70, 71, 72, 73, 74, 75, 76, 77,
                      20, 21, 22, 80, 81, 82, 83, 84], dtype=np.int64)
    p_dst = np.array([2, 3, 4, 55, 56, 57, 58, 59,
                      68, 69, 70, 71, 72, 73, 74, 75,
                      78, 79, 80, 81, 82, 83, 84, 85,
                      21, 22, 23, 86, 87, 88, 89, 90], dtype=np.int64)
    p_t = np.array(
        [100, 105, 110, 200, 300, 400, 500, 600,
         700, 800, 900, 1000, 1100, 1200, 1300, 1400,
         1500, 1600, 1950, 2000, 2100, 2200, 2300, 2350,
         2400, 2405, 2410, 2420, 2440, 2460, 2480, 2500],
        dtype=np.int64,
    ) * ns
    p_sc = np.full(32, 0.5, dtype=np.float32)
    p_sc[0:3] = [12.0, 12.0, 12.0]   # Component 1 strong alert (above tau_high=5.0)
    p_sc[24:27] = [3.0, 3.0, 3.0]    # Component 2 borderline (below tau_high=5.0 unless future spike hits it!)

    # Suffix 1 (benign continuation up to t=5000s)
    s1_src = np.array([91, 92, 93, 94, 95, 96, 97, 98], dtype=np.int64)
    s1_dst = np.array([92, 93, 94, 95, 96, 97, 98, 99], dtype=np.int64)
    s1_t = np.array([2600, 3000, 3500, 4000, 4300, 4500, 4800, 5000], dtype=np.int64) * ns
    s1_sc = np.full(8, 0.2, dtype=np.float32)

    # Suffix 2 (adversarial: crosses deg 5->6 & 200->201 on nodes 1 & 2, extreme spike 999 on node 1 & node 20, bridges!)
    s2_src_list = [1] * 210 + [20, 2] + [400, 401, 402, 403]
    s2_dst_list = list(range(200, 410)) + [25, 30] + [401, 402, 403, 404]
    s2_t_list = [2600 + i for i in range(len(s2_src_list))]
    s2_t_list[-1] = 5000
    s2_sc_list = [0.2] * len(s2_src_list)
    s2_sc_list[0] = 999.0   # extreme future spike on settled node 1!
    s2_sc_list[210] = 999.0  # extreme future spike on unsettled Component 2 node 20!

    s2_src = np.array(s2_src_list, dtype=np.int64)
    s2_dst = np.array(s2_dst_list, dtype=np.int64)
    s2_t = np.array(s2_t_list, dtype=np.int64) * ns
    s2_sc = np.array(s2_sc_list, dtype=np.float32)

    det = CausalStreamingCoAnomalyDetector()
    res_p = det.run_stream(
        src=p_src, dst=p_dst, t_ns=p_t, event_scores=p_sc,
        node_types=node_types, node_template_ids=node_tpl_ids,
        train_tpl_counts={}, tau_ev=1.5, tau_high=5.0, batch_size=8, flush_at_end=False,
    )
    res_ps1 = det.run_stream(
        src=np.concatenate([p_src, s1_src]), dst=np.concatenate([p_dst, s1_dst]),
        t_ns=np.concatenate([p_t, s1_t]), event_scores=np.concatenate([p_sc, s1_sc]),
        node_types=node_types, node_template_ids=node_tpl_ids,
        train_tpl_counts={}, tau_ev=1.5, tau_high=5.0, batch_size=8, flush_at_end=False,
    )
    res_ps2 = det.run_stream(
        src=np.concatenate([p_src, s2_src]), dst=np.concatenate([p_dst, s2_dst]),
        t_ns=np.concatenate([p_t, s2_t]), event_scores=np.concatenate([p_sc, s2_sc]),
        node_types=node_types, node_template_ids=node_tpl_ids,
        train_tpl_counts={}, tau_ev=1.5, tau_high=5.0, batch_size=8, flush_at_end=False,
    )

    # Component 1 MUST be settled inside P, and Component 2 MUST be unsettled at end of P!
    assert res_p["n_settled_before_eof"] == 1
    assert res_p["n_unsettled_at_end"] == 1
    assert res_p["subgraphs"][0]["active_nodes"] == [1, 2, 3, 4]
    assert res_p["subgraphs"][0]["alert_peak_anchor"] == 1
    assert res_p["subgraphs"][0]["max_active_node_score"] == pytest.approx(12.0)

    # Extract all components settled at or before prefix end (settle_ts <= max(p_t))
    t_prefix_end = int(p_t[-1])
    settled_p = [sg for sg in res_p["subgraphs"] if sg["settle_ts"] <= t_prefix_end]
    settled_s1 = [sg for sg in res_ps1["subgraphs"] if sg["settle_ts"] <= t_prefix_end]
    settled_s2 = [sg for sg in res_ps2["subgraphs"] if sg["settle_ts"] <= t_prefix_end]

    assert settled_p == settled_s1 == settled_s2
    for w in [1, 2, 3, 4]:
        assert res_p["alerted_nodes_first_ts"][w] == res_ps1["alerted_nodes_first_ts"][w] == res_ps2["alerted_nodes_first_ts"][w]

    # Meanwhile, Component 2 (unsettled at prefix end) legitimately diverges in S1 vs S2 after t=4200s!
    c2_s1 = [sg for sg in res_ps1["subgraphs"] if 20 in sg["active_nodes"]][0]
    c2_s2 = [sg for sg in res_ps2["subgraphs"] if 20 in sg["active_nodes"]][0]
    assert c2_s1["active_nodes"] == [20, 21, 22, 23]
    assert c2_s1["alert_peak_anchor"] == 0
    assert set([20, 21, 22, 23]).issubset(set(c2_s2["active_nodes"]))
    assert c2_s2["alert_peak_anchor"] == 1


# ==============================================================================
# 5. Isolated Normalization Trial Unit Tests (Section 2.5)
# ==============================================================================

def test_norm_trial_fixes_without_mutating_orig():
    # 1. Double slash in FreeBSD /tmp//random
    orig_f = normalize_entity_text(1, "file:/tmp//make0prdyg")
    trial_f = trial_normalize_entity_text(1, "file:/tmp//make0prdyg")
    assert orig_f == "file:/tmp//make0prdyg"  # original untouched!
    assert trial_f == "file:/tmp/<TMP>"

    # 2. Valid IPv4-mapped IPv6 ::ffff:128.55.12.166
    orig_v6 = normalize_entity_text(2, "netflow:::ffff:128.55.12.166:443->::ffff:192.168.1.5:54321")
    trial_v6 = trial_normalize_entity_text(2, "netflow:::ffff:128.55.12.166:443->::ffff:192.168.1.5:54321")
    assert "ip_v6_" in orig_v6
    assert trial_v6 == "netflow:ip_pub_128_55:port_443->ip_priv_192_168:port_EPHEM"

    # Invalid IPv4-mapped IPv6 (octet > 255) must NOT be misclassified as valid IPv4
    trial_bad = trial_normalize_entity_text(2, "netflow:::ffff:999.1.2.3:80->0.0.0.0:0")
    assert "ip_pub_999" not in trial_bad

    # 3. <UNNAMED fd:119>
    orig_ufd = normalize_entity_text(2, "netflow:<UNNAMED fd:119>:-1->0:0")
    trial_ufd = trial_normalize_entity_text(2, "netflow:<UNNAMED fd:119>:-1->0:0")
    assert "ip_v6_<UNNAMED" in orig_ufd
    assert trial_ufd == "netflow:ip_unnamed_fd:port_unk->ip_other_0:port_0"

    cmp_res = compare_single_entity(2, "netflow:<UNNAMED fd:119>:-1->0:0")
    assert cmp_res["text_changed"] and cmp_res["tokens_changed"]


# ==============================================================================
# 6. Lightweight Atomic Epoch-Boundary `last_resumable` Checkpointing (Section 5)
# ==============================================================================

def test_resumable_checkpoint_forbids_history_and_resumes_identically(tmp_path: Path):
    ckpt_path = tmp_path / "last_resumable.pt"

    # Reject any HistoryStore tensor leakage into checkpoint
    with pytest.raises(ValueError, match="Forbidden HistoryStore"):
        save_last_resumable_atomic(
            ckpt_path,
            epoch=1,
            model_state_dict={"w": torch.zeros(2)},
            ema_state_dict=None,
            optimizer_state_dict={},
            scheduler_state_dict=None,
            best_val_metric=1.0,
            best_epoch=1,
            sampler_meta={"history_store": {"neighbor_id": torch.zeros((4, 64), dtype=torch.int64)}},
        )

    # Verify exact epoch-boundary resume equivalence: 4 continuous epochs vs stop at epoch 2 + resume to epoch 4
    def _run_toy_training(stop_at: int | None, resume_from: Path | None):
        torch.manual_seed(1234)
        np.random.seed(1234)
        random.seed(1234)
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(16, 4))
        ema = copy.deepcopy(model)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=1e-4)
        start_ep = 1
        best_val = float("inf")
        best_ep = 0

        if resume_from is not None:
            ck = load_last_resumable(resume_from, map_location="cpu")
            model.load_state_dict(ck["model_state_dict"])
            ema.load_state_dict(ck["ema_state_dict"])
            opt.load_state_dict(ck["optimizer_state_dict"])
            sched.load_state_dict(ck["scheduler_state_dict"])
            best_val = ck["best_val_metric"]
            best_ep = ck["best_epoch"]
            start_ep = ck["completed_epoch"] + 1
            restore_rng_state(ck["rng_state"])

        # Deterministic synthetic dataset
        gen = torch.Generator().manual_seed(99)
        x = torch.randn(32, 8, generator=gen)
        y = torch.randint(0, 4, (32,), generator=gen)

        for ep in range(start_ep, 5):
            model.train()
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.99).add_(pm, alpha=0.01)
            val_loss = float(loss.item())
            if val_loss < best_val:
                best_val = val_loss
                best_ep = ep
            if stop_at is not None and ep == stop_at:
                save_last_resumable_atomic(
                    ckpt_path,
                    epoch=ep,
                    model_state_dict=model.state_dict(),
                    ema_state_dict=ema.state_dict(),
                    optimizer_state_dict=opt.state_dict(),
                    scheduler_state_dict=sched.state_dict(),
                    best_val_metric=best_val,
                    best_epoch=best_ep,
                    sampler_meta={"tau_short_ns": 1000, "tau_medium_ns": 100000, "candidate_capacity": 64},
                )
                return None, None, best_val, best_ep
        return model.state_dict(), ema.state_dict(), best_val, best_ep

    m_full, ema_full, bv_full, be_full = _run_toy_training(stop_at=None, resume_from=None)
    _run_toy_training(stop_at=2, resume_from=None)
    m_res, ema_res, bv_res, be_res = _run_toy_training(stop_at=None, resume_from=ckpt_path)

    assert be_full == be_res
    assert bv_full == pytest.approx(bv_res, abs=1e-12)
    for k in m_full:
        assert torch.equal(m_full[k], m_res[k])
        assert torch.equal(ema_full[k], ema_res[k])


def test_rel10_order_matches_src_config_rel2id_minus_one():
    from config import rel2id
    from mstc.tc6_protocol import REL10_ORDER, REL10_TO_ID
    assert len(REL10_ORDER) == 10
    for name, idx in REL10_TO_ID.items():
        assert rel2id[name] - 1 == idx
