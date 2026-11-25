"""Unit tests for Innovation 3 (`mstc.co_anomaly_head.CoAnomalyDetector`)."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.orthrus_head import aggregate_node_scores


def test_theia_bidirectional_edge_direction_asymmetric_attribution():
    """Verify decay follows node_type + TRAIN familiarity, NEVER src/dst position.

    In DARPA THEIA, data-flow edges like `file-OPEN-subject` put `file` in `src`
    and `subject` in `dst`, while `subject-WRITE-file` puts `subject` in `src`
    and `file` in `dst`. Both directions must decay the familiar file and preserve
    the active subject and unseen payload file.
    """
    # Node 0: subject:/bin/bash (active)
    # Node 1: file:/etc/group (familiar passive, seen 100 times in TRAIN)
    # Node 2: file:/run/shm/lc (unseen passive, seen 0 times in TRAIN)
    # Node 3: netflow:128.55.12.110:EPHEM->208.203.20.42:80 (unseen passive)
    # Node 4: netflow:128.55.12.110:EPHEM->128.55.12.10:53 (familiar passive, seen 50 times)
    node_types = np.array([0, 1, 1, 2, 2], dtype=np.int8)
    nodeid2msg = {
        0: "subject:/bin/bash -bash",
        1: "file:/etc/group",
        2: "file:/run/shm/lc",
        3: "netflow:128.55.12.110:40837->208.203.20.42:80",
        4: "netflow:128.55.12.110:51234->128.55.12.10:53",
    }
    templates = build_node_templates_for_ids(np.arange(5), node_types, nodeid2msg)

    # TRAIN: 100 events of file:/etc/group (src) -> subject (dst), and 50 events of subject -> dns netflow
    train_src = np.concatenate([np.full(100, 1, dtype=np.int64), np.full(50, 0, dtype=np.int64)])
    train_dst = np.concatenate([np.full(100, 0, dtype=np.int64), np.full(50, 4, dtype=np.int64)])

    det = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=False, beta=1.0)
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)

    gamma, counts = det.compute_node_gamma_and_train_counts(np.arange(5), node_types, templates)
    # Subject (node 0): always 1.0 even though seen 150 times in TRAIN
    assert counts[0] == 150
    assert gamma[0] == pytest.approx(1.0)
    # Familiar file (node 1): seen 100 times -> 1 / (1 + ln(101))
    assert counts[1] == 100
    assert gamma[1] == pytest.approx(1.0 / (1.0 + math.log1p(100)))
    # Unseen file (node 2) and unseen C2 netflow (node 3): 1.0
    assert counts[2] == 0 and gamma[2] == pytest.approx(1.0)
    assert counts[3] == 0 and gamma[3] == pytest.approx(1.0)
    # Familiar DNS netflow (node 4): seen 50 times -> 1 / (1 + ln(51))
    assert counts[4] == 50
    assert gamma[4] == pytest.approx(1.0 / (1.0 + math.log1p(50)))

    # Check event attribution on `file:/etc/group (src=1) -> OPEN -> subject (dst=0)` with score 20.0
    # and `subject (src=0) -> WRITE -> file:/run/shm/lc (dst=2)` with score 15.0
    ev_src = np.array([1, 0], dtype=np.int64)
    ev_dst = np.array([0, 2], dtype=np.int64)
    ev_sc = np.array([20.0, 15.0], dtype=np.float64)
    agg = aggregate_attributed_node_scores(ev_src, ev_dst, ev_sc, gamma[ev_src], gamma[ev_dst])
    score_by_node = dict(zip(agg["node_ids"].tolist(), agg["node_max"].tolist()))
    assert score_by_node[0] == pytest.approx(20.0)  # subject dst NOT decayed
    assert score_by_node[1] == pytest.approx(20.0 * gamma[1])  # file src decayed!
    assert score_by_node[2] == pytest.approx(15.0)  # unseen payload NOT decayed


def test_train_only_zero_leakage_under_test_perturbation():
    """Perturbing TEST frequencies/templates must NOT change gamma, tau_ev, or S_max_val."""
    node_types = np.array([0, 0, 1, 1, 1], dtype=np.int8)
    templates_a = {
        0: "subject:/bin/bash",
        1: "subject:/usr/bin/firefox",
        2: "file:/etc/passwd",
        3: "file:/tmp/new_payload_a",
        4: "file:/tmp/other_file",
    }
    templates_b = dict(templates_a)
    templates_b[3] = "file:/completely/mutated/test/template"

    train_src = np.array([2, 2, 2, 0, 0], dtype=np.int64)
    train_dst = np.array([0, 0, 1, 4, 4], dtype=np.int64)

    # Normal VAL with 100 events
    rng = np.random.default_rng(42)
    val_src = np.tile(np.array([2, 0], dtype=np.int64), 50)
    val_dst = np.tile(np.array([0, 4], dtype=np.int64), 50)
    val_t = np.arange(100, dtype=np.int64) * 10 * 1_000_000_000  # 10s apart in ns
    val_scores = rng.uniform(0.1, 2.0, size=100)

    det_a = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, q_ev=0.95, time_unit="ns")
    det_a.fit_train_familiarity(train_src, train_dst, node_types, templates_a)
    val_a = det_a.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates_a)

    det_b = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, q_ev=0.95, time_unit="ns")
    det_b.fit_train_familiarity(train_src, train_dst, node_types, templates_b)
    val_b = det_b.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates_b)

    assert det_a.train_template_counts_ == det_b.train_template_counts_
    assert val_a["tau_ev"] == val_b["tau_ev"]
    assert val_a["val_max_subgraph_energy"] == val_b["val_max_subgraph_energy"]

    # Even if node 3 appears 10,000 times in TEST, its gamma remains 1.0 (unseen in TRAIN)
    g_a, c_a = det_a.compute_node_gamma_and_train_counts(np.array([3]), node_types, templates_a)
    g_b, c_b = det_b.compute_node_gamma_and_train_counts(np.array([3]), node_types, templates_b)
    assert c_a[0] == 0 and c_b[0] == 0
    assert g_a[0] == pytest.approx(1.0) and g_b[0] == pytest.approx(1.0)


def test_15min_window_boundary_and_bridge_hub_isolation():
    """Verify exact 900s window boundary (<= 900s merges, > 900s splits) and Hub isolation."""
    ns = 1_000_000_000
    # Nodes:
    # 0, 1, 2: subjects in chain A (active)
    # 3, 4: subjects in chain B (active)
    # 5: file:/etc/group (TRAIN high-freq passive hub, count = 1500 > 1000)
    # 6: subject:/sbin/high_deg_hub (high-degree hub in TEST full graph, deg > 5)
    # 7..13: extra neighbor files to give node 6 degree > 5 (using hub_degree_threshold=5)
    node_types = np.array([0, 0, 0, 0, 0, 1, 0] + [1] * 8, dtype=np.int8)
    templates = {i: f"subject:proc_{i}" if node_types[i] == 0 else f"file:f_{i}" for i in range(15)}
    templates[5] = "file:/etc/group"

    # TRAIN gives file 5 count = 1500 (> 1000)
    train_src = np.full(1500, 5, dtype=np.int64)
    train_dst = np.full(1500, 0, dtype=np.int64)

    # Normal VAL: low scores (all <= 1.0)
    val_src = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    val_dst = np.array([5, 5, 5, 5, 5], dtype=np.int64)
    val_t = np.arange(5, dtype=np.int64) * 10 * ns
    val_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)

    det = CoAnomalyDetector(
        use_asym_attr=True,
        use_co_subgraph=True,
        q_ev=0.80,
        window_seconds=900.0,
        time_unit="ns",
        hub_train_count_threshold=1000,
        hub_degree_threshold=5,
        min_unique_edges=2,
        min_active_nodes=3,
    )
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    assert det.val_max_subgraph_energy_ == 0.0

    # TEST edges:
    # 1) Chain A within exact 900s boundary: (0, 1) at t=0s and (1, 2) at t=900s -> MUST MERGE!
    # 2) Node 1 also has edge (1, 3) at t=1801s (901s after t=900s) -> MUST SPLIT from Chain A!
    # 3) Hub 5 (c_train=1500) connects node 0 (t=10s) and node 4 (t=20s) -> MUST NOT bridge 0 and 4!
    # 4) Hub 6 has 7 low-score normal edges to nodes 7..13 (full degree = 7 > 5), plus two high-score
    #    edges (6, 3) and (6, 4) at t=20s -> Hub 6 MUST NOT bridge 3 and 4!
    test_src = np.array([0, 1, 1, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6], dtype=np.int64)
    test_dst = np.array([1, 2, 3, 0, 4, 3, 4, 7, 8, 9, 10, 11, 12, 13], dtype=np.int64)
    test_t = (
        np.array([0, 900, 1801, 10, 20, 20, 20, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64) * ns
    )
    test_scores = np.array(
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        dtype=np.float64,
    )

    out = det.detect(test_src, test_dst, test_t, test_scores, node_types, templates)
    # Only Chain A ({0, 1, 2}) passes |E_uniq| >= 2 and |V_active| >= 3!
    # Node 5 (Hub) is excluded from V_active (gamma < 1 and gamma*10 ~ 1.2 > tau_ev? wait check!).
    # Wait: tau_ev = quantile([0.1..0.5], 0.8) = 0.42; gamma(5)*10 = 1.20 > 0.42 if score=10!
    # Let's check active nodes and non-bridging explicitly:
    assert len(out["subgraphs"]) >= 1
    # Verify node 0 and node 2 are merged in the same subgraph, while node 4 is NOT merged with node 0
    sg_with_0 = [sg for sg in out["subgraphs"] if 0 in sg["active_nodes"]]
    assert len(sg_with_0) == 1
    assert {0, 1, 2}.issubset(set(sg_with_0[0]["active_nodes"]))
    assert 3 not in sg_with_0[0]["active_nodes"]  # split by > 900s gap (1801 - 900 = 901s)
    assert 4 not in sg_with_0[0]["active_nodes"]  # not bridged through Hub 5 or Hub 6


def test_isolated_single_edge_spike_filtered_and_attack_chain_detected():
    """Single-edge extreme spike (like E5 dbus -> blueman) must be filtered; 3-node chain detected."""
    # Nodes:
    # 0: benign dbus-daemon (subject)
    # 1: benign blueman-mechanism (file, unseen or seen)
    # 2: atk firefox (subject)
    # 3: atk /run/shm/lc (file, unseen)
    # 4: atk 208.203.20.42:80 (netflow, unseen)
    # 5: benign /etc/passwd (file, seen 200 times in TRAIN)
    # 6: benign normal proc (subject)
    node_types = np.array([0, 1, 0, 1, 2, 1, 0], dtype=np.int8)
    templates = {
        0: "subject:/bin/dbus-daemon",
        1: "file:/usr/lib/blueman/blueman-mechanism",
        2: "subject:/usr/local/lib/firefox",
        3: "file:/run/shm/lc",
        4: "netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80",
        5: "file:/etc/passwd",
        6: "subject:/bin/bash",
    }

    # TRAIN: 200 normal events (6 -> 5)
    train_src = np.full(200, 6, dtype=np.int64)
    train_dst = np.full(200, 5, dtype=np.int64)

    # Normal VAL: 1000 normal events with score <= 5.0
    val_src = np.full(1000, 6, dtype=np.int64)
    val_dst = np.full(1000, 5, dtype=np.int64)
    val_t = np.arange(1000, dtype=np.int64)
    val_scores = np.linspace(0.1, 5.0, 1000)

    det = CoAnomalyDetector(
        use_asym_attr=True,
        use_co_subgraph=True,
        edge_familiarity_damping=False,
        q_ev=0.99,
        window_seconds=900.0,
        time_unit="s",
    )
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)

    # TEST:
    # - Extreme isolated single-edge spike (repeated 5x on SAME pair (0, 1), score = 90.0!)
    # - Real attack chain (2 -> 3 at t=100, 2 -> 4 at t=120, plus 5 -> 2 familiar /etc/passwd at t=125)
    #   with moderate score = 20.0 (much lower than the 90.0 single-edge spike!)
    test_src = np.array([0, 0, 0, 0, 0, 2, 2, 5, 6], dtype=np.int64)
    test_dst = np.array([1, 1, 1, 1, 1, 3, 4, 2, 5], dtype=np.int64)
    test_t = np.array([10, 11, 12, 13, 14, 100, 120, 125, 200], dtype=np.int64)
    test_scores = np.array([90.0, 90.0, 90.0, 90.0, 90.0, 20.0, 18.0, 15.0, 0.5], dtype=np.float64)

    out = det.detect(test_src, test_dst, test_t, test_scores, node_types, templates)

    # Single-edge spike (0, 1) has |E_uniq| == 1 and |V_active| == 2 -> MUST be filtered out!
    assert len(out["subgraphs"]) == 1
    sg = out["subgraphs"][0]
    # Active nodes in attack chain: {2, 3, 4}; familiar /etc/passwd (node 5) has gamma*15 ~ 2.38 < tau_ev(~4.95) -> EXCLUDED!
    assert sg["active_nodes"] == [2, 3, 4]
    assert sg["inactive_nodes"] == [5]

    for rule in ("Subgraph_VMax+KM", "Subgraph_VMaxOnly"):
        yh = out["decisions"][rule]["y_hat"]
        alerted = set(out["node_ids"][yh == 1].tolist())
        assert alerted == {2, 3, 4}, f"Unexpected alerted set for {rule}: {alerted}"


def test_symmetric_baseline_matches_orthrus_aggregate():
    """When use_asym_attr=False, aggregate_attributed_node_scores matches orthrus_head exactly."""
    src = np.array([1, 2, 1, 3, 2], dtype=np.int64)
    dst = np.array([0, 0, 3, 1, 2], dtype=np.int64)
    scores = np.array([1.5, 4.2, 2.7, 9.1, 3.3], dtype=np.float64)
    ref = aggregate_node_scores(src, dst, scores, topk=5)
    got = aggregate_attributed_node_scores(src, dst, scores, topk=5)
    assert np.array_equal(ref["node_ids"], got["node_ids"])
    assert np.array_equal(ref["counts"], got["counts"])
    assert np.allclose(ref["node_max"], got["node_max"])
    assert np.allclose(ref["topk_mean"], got["topk_mean"])
    assert np.allclose(ref["node_mean"], got["node_mean"])

    # Also verify unique neighbor degree excludes self-loops and duplicate pairs
    nids, deg = compute_unique_neighbor_degrees(src, dst)
    deg_map = dict(zip(nids.tolist(), deg.tolist()))
    # Edges undirected non-self: {0,1}, {0,2}, {1,3} -> deg(0)=2, deg(1)=2, deg(2)=1, deg(3)=1
    assert deg_map == {0: 2, 1: 2, 2: 1, 3: 1}


def test_ablation_switches_asym_only_and_cosubgraph_only():
    """Verify independent ablation toggles (`w/o CoSubgraph` and `w/o AsymAttr`) and 1D KMeans."""
    # Nodes:
    # 0: atk subject A, 1: atk file payload (unseen), 2: atk netflow C2 (unseen)
    # 3: familiar file /etc/group (seen 500x in TRAIN)
    # 4: benign subject B, 5: benign file unseen_x, 6: benign file unseen_y
    node_types = np.array([0, 1, 2, 1, 0, 1, 1], dtype=np.int8)
    templates = {
        0: "subject:/tmp/gtcache",
        1: "file:/home/admin/clean",
        2: "netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80",
        3: "file:/etc/group",
        4: "subject:/bin/bash",
        5: "file:/tmp/benign_x",
        6: "file:/tmp/benign_y",
    }
    train_src = np.full(500, 3, dtype=np.int64)
    train_dst = np.full(500, 4, dtype=np.int64)

    val_src = np.full(100, 3, dtype=np.int64)
    val_dst = np.full(100, 4, dtype=np.int64)
    val_t = np.arange(100, dtype=np.int64)
    val_scores = np.linspace(0.5, 4.0, 100)

    # TEST:
    # - High-energy attack chain: (3->0, sc=30), (0->1, sc=30), (0->2, sc=28) -> total excess huge
    # - Low-energy secondary chain: (4->5, sc=5.0), (4->6, sc=5.0) -> exceeds val_max=0, lower cluster
    test_src = np.array([3, 0, 0, 4, 4], dtype=np.int64)
    test_dst = np.array([0, 1, 2, 5, 6], dtype=np.int64)
    test_t = np.array([10, 15, 20, 100, 110], dtype=np.int64)
    test_scores = np.array([30.0, 30.0, 28.0, 5.0, 5.0], dtype=np.float64)

    # 1. Full Innovation 3: familiar file 3 has gamma = 1/(1+ln(501)) = 0.1385 -> 0.1385*30=4.15 > tau_ev(3.96)?
    # Raise train count to 5000 so gamma = 0.105 -> 0.105*30 = 3.15 < tau_ev(3.96)
    train_src_big = np.full(5000, 3, dtype=np.int64)
    train_dst_big = np.full(5000, 4, dtype=np.int64)

    det_full = CoAnomalyDetector(
        use_asym_attr=True,
        use_co_subgraph=True,
        edge_familiarity_damping=False,
        q_ev=0.99,
        time_unit="s",
    )
    det_full.fit_train_familiarity(train_src_big, train_dst_big, node_types, templates)
    det_full.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_full = det_full.detect(test_src, test_dst, test_t, test_scores, node_types, templates)

    # Subgraph_VMax+KM alerts only the high-energy attack chain {0, 1, 2} (excluding familiar file 3!)
    alert_km = set(out_full["node_ids"][out_full["decisions"]["Subgraph_VMax+KM"]["y_hat"] == 1].tolist())
    alert_vmo = set(out_full["node_ids"][out_full["decisions"]["Subgraph_VMaxOnly"]["y_hat"] == 1].tolist())
    assert alert_km == {0, 1, 2}
    assert alert_vmo == {0, 1, 2, 4, 5, 6}
    assert 3 not in alert_km and 3 not in alert_vmo

    # 2. w/o AsymAttr (CoSubgraph only): gamma === 1.0 -> familiar file 3 IS included in active_nodes!
    det_no_asym = CoAnomalyDetector(
        use_asym_attr=False, use_co_subgraph=True, q_ev=0.99, time_unit="s"
    )
    det_no_asym.fit_train_familiarity(train_src_big, train_dst_big, node_types, templates)
    det_no_asym.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_no_asym = det_no_asym.detect(test_src, test_dst, test_t, test_scores, node_types, templates)
    alert_no_asym = set(
        out_no_asym["node_ids"][out_no_asym["decisions"]["Subgraph_VMax+KM"]["y_hat"] == 1].tolist()
    )
    assert 3 in alert_no_asym  # FP passive file included without AsymAttr!

    # 3. w/o CoSubgraph (AsymAttr only): node_max mode works and decays node 3 below val_max!
    det_asym_only = CoAnomalyDetector(
        use_asym_attr=True, use_co_subgraph=False, q_ev=0.99, time_unit="s"
    )
    det_asym_only.fit_train_familiarity(train_src_big, train_dst_big, node_types, templates)
    det_asym_only.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_asym = det_asym_only.detect(test_src, test_dst, test_t, test_scores, node_types, templates)
    assert set(out_asym["decisions"].keys()) == {"ExactKM20", "VMax+KM", "VMaxOnly"}
    alert_asym_km = set(out_asym["node_ids"][out_asym["decisions"]["VMax+KM"]["y_hat"] == 1].tolist())
    assert alert_asym_km == {0, 1, 2}
    assert 3 not in alert_asym_km


def test_v2_asym_attr_does_not_uplift_negative_scores():
    """Upgrade 1: negative standardized scores (e.g. z_fused < 0) must NEVER be uplifted by gamma < 1."""
    node_types = np.array([0, 1], dtype=np.int8)
    templates = {0: "subject:/bin/bash", 1: "file:/etc/passwd"}
    train_src = np.full(1000, 1, dtype=np.int64)
    train_dst = np.full(1000, 0, dtype=np.int64)

    det = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=False, decay_positive_only=True)
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)
    gamma, _ = det.compute_node_gamma_and_train_counts(np.array([0, 1]), node_types, templates)
    assert gamma[0] == pytest.approx(1.0)
    assert gamma[1] < 0.2

    # Two events: one negative normal score (-1.5), one positive anomaly (+10.0)
    ev_src = np.array([1, 1], dtype=np.int64)
    ev_dst = np.array([0, 0], dtype=np.int64)
    ev_neg_only = np.array([-1.5, -0.8], dtype=np.float64)
    agg_neg = aggregate_attributed_node_scores(
        ev_src, ev_dst, ev_neg_only, gamma[ev_src], gamma[ev_dst], decay_positive_only=True
    )
    score_neg = dict(zip(agg_neg["node_ids"].tolist(), agg_neg["node_max"].tolist()))
    # Familiar file must stay at -0.8, NOT uplifted to -0.8 * gamma[1] (~ -0.10)!
    assert score_neg[1] == pytest.approx(-0.8)
    assert score_neg[0] == pytest.approx(-0.8)

    # Positive score is still decayed normally for familiar file
    ev_pos = np.array([10.0, -1.5], dtype=np.float64)
    agg_pos = aggregate_attributed_node_scores(
        ev_src, ev_dst, ev_pos, gamma[ev_src], gamma[ev_dst], decay_positive_only=True
    )
    score_pos = dict(zip(agg_pos["node_ids"].tolist(), agg_pos["node_max"].tolist()))
    assert score_pos[0] == pytest.approx(10.0)
    assert score_pos[1] == pytest.approx(10.0 * gamma[1])


def test_v2_same_template_6pid_star_filtered_by_template_dedup():
    """Upgrade 2a: 6 distinct PIDs sharing ONE template accessing 1 file -> |E_tpl|=1 < 2 -> FILTERED!"""
    # Nodes 0..5: 6 distinct PIDs of ./qt-opensource-linux-x64-5.10.1.run (SAME template!)
    # Node 6: file:/home/admin/Qt5.10.1/bin/qmake (unseen)
    # Nodes 7, 8: benign background for VAL
    node_types = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1], dtype=np.int8)
    templates = {i: "subject:/home/admin/qt-opensource-linux-x64-5.10.1.run" for i in range(6)}
    templates[6] = "file:/home/admin/Qt5.10.1/bin/qmake"
    templates[7] = "subject:/bin/bash"
    templates[8] = "file:/etc/passwd"

    train_src = np.full(100, 8, dtype=np.int64)
    train_dst = np.full(100, 7, dtype=np.int64)
    val_src = np.full(100, 8, dtype=np.int64)
    val_dst = np.full(100, 7, dtype=np.int64)
    val_t = np.arange(100, dtype=np.int64)
    val_scores = np.linspace(0.1, 3.0, 100)

    # TEST: 6 distinct PIDs all touch qmake within 2 seconds with high score 30.0
    test_src = np.array([6, 6, 6, 6, 6, 6], dtype=np.int64)
    test_dst = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    test_t = np.array([10, 10, 11, 11, 12, 12], dtype=np.int64)
    test_scores = np.full(6, 30.0, dtype=np.float64)

    # v1 (use_template_dedup=False) would let it pass as |E_uniq|=6, |V_act|=7
    det_v1 = CoAnomalyDetector(
        use_template_dedup=False, energy_mode="sum", enable_causal_bridge=False, q_ev=0.95, time_unit="s"
    )
    det_v1.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_v1.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_v1 = det_v1.detect(test_src, test_dst, test_t, test_scores, node_types, templates)
    assert len(out_v1["subgraphs"]) == 1

    # v2 (use_template_dedup=True) collapses all 6 edges into |E_tpl|=1 < 2 -> strictly filtered!
    det_v2 = CoAnomalyDetector(
        use_template_dedup=True, energy_mode="topm_log", enable_causal_bridge=True, q_ev=0.95, time_unit="s"
    )
    det_v2.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_v2.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_v2 = det_v2.detect(test_src, test_dst, test_t, test_scores, node_types, templates)
    assert len(out_v2["subgraphs"]) == 0
    assert int(np.sum(out_v2["decisions"]["Subgraph_VMaxOnly"]["y_hat"])) == 0


def test_v2_374_edge_low_score_star_loses_to_3_edge_high_score_chain():
    """Upgrade 2b: 374-edge low-excess star (excess=5) must score FAR BELOW 3-edge high-score chain (excess=30)."""
    # Nodes 0: benign firefox (subject), nodes 1..374: 374 distinct external HTTP netflows (distinct templates!)
    # Nodes 375: atk firefox (subject), 376: atk /run/shm/lc (file), 377: atk C2 (netflow), 378: atk child (subject)
    # Nodes 379, 380: VAL background
    n_total = 381
    node_types = np.zeros(n_total, dtype=np.int8)
    node_types[1:375] = 2  # netflow
    node_types[376] = 1  # file
    node_types[377] = 2  # netflow
    node_types[380] = 1  # file

    templates = {0: "subject:/usr/bin/firefox_benign"}
    for i in range(1, 375):
        templates[i] = f"netflow:ip_pub_100_{i}:port_80"
    templates[375] = "subject:/usr/bin/firefox_atk"
    templates[376] = "file:/run/shm/lc"
    templates[377] = "netflow:ip_pub_208_203:port_80"
    templates[378] = "subject:/usr/bin/firefox_child"
    templates[379] = "subject:/bin/bash"
    templates[380] = "file:/etc/passwd"

    train_src = np.full(100, 380, dtype=np.int64)
    train_dst = np.full(100, 379, dtype=np.int64)
    val_src = np.full(100, 380, dtype=np.int64)
    val_dst = np.full(100, 379, dtype=np.int64)
    val_t = np.arange(100, dtype=np.int64)
    val_scores = np.full(100, 4.0, dtype=np.float64)  # tau_ev = 4.0

    # TEST:
    # Star: 374 edges from node 0 to nodes 1..374, raw score = 9.0 (excess = 5.0 each!)
    # Chain: (375 -> 376, raw=34.0 => exc=30.0), (375 -> 377, raw=34.0 => exc=30.0), (377 -> 378, raw=34.0 => exc=30.0)
    star_src = np.full(374, 0, dtype=np.int64)
    star_dst = np.arange(1, 375, dtype=np.int64)
    star_t = np.full(374, 100, dtype=np.int64)
    star_sc = np.full(374, 9.0, dtype=np.float64)

    chain_src = np.array([375, 375, 377], dtype=np.int64)
    chain_dst = np.array([376, 377, 378], dtype=np.int64)
    chain_t = np.array([500, 510, 520], dtype=np.int64)
    chain_sc = np.array([34.0, 34.0, 34.0], dtype=np.float64)

    test_src = np.concatenate([star_src, chain_src])
    test_dst = np.concatenate([star_dst, chain_dst])
    test_t = np.concatenate([star_t, chain_t])
    test_sc = np.concatenate([star_sc, chain_sc])

    det = CoAnomalyDetector(
        edge_familiarity_damping=False,
        use_template_dedup=True,
        energy_mode="topm_log",
        energy_top_m=2,
        energy_eta=0.25,
        energy_c_max=10,
        enable_causal_bridge=False,
        q_ev=0.95,
        time_unit="s",
    )
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out = det.detect(test_src, test_dst, test_t, test_sc, node_types, templates)

    assert len(out["subgraphs"]) == 2
    sg0, sg1 = out["subgraphs"][0], out["subgraphs"][1]
    # Rank #1 MUST be the 4-node attack chain, NOT the 374-edge star!
    assert sg0["active_nodes"] == [375, 376, 377, 378]
    assert sg0["energy"] == pytest.approx(30.0 * (1.0 + 0.25 * math.log(3.0)))
    assert sg1["energy"] == pytest.approx(5.0 * (1.0 + 0.25 * math.log(10.0)))
    assert sg0["energy"] > 4.0 * sg1["energy"]
    # Subgraph_VMax+KM alerts ONLY the 4-node attack chain (FP = 0!)
    alerted = set(out["node_ids"][out["decisions"]["Subgraph_VMax+KM"]["y_hat"] == 1].tolist())
    assert alerted == {375, 376, 377, 378}


def test_v2_1hop_causal_bridge_merges_isolated_seeds_without_expanding_to_bridge_or_siblings():
    """Upgrade 3: two isolated 1-edge seeds bridged via shared non-Hub parent within 900s;
    parent and benign siblings must NEVER enter V_k^active!"""
    # Nodes:
    # 0: non-Hub parent process (benign bridge node, NOT in V_seed!)
    # 1: atk proc clean, 2: atk file /home/admin/clean
    # 3: atk proc profile, 4: atk file /home/admin/profile
    # 5: benign sibling proc spawned by parent 0 (normal low-score event)
    # 6: atk proc late_isolated, 7: atk file /var/log/mail (at t=2500s, > 900s away -> must NOT merge!)
    # 8, 9: VAL normal background
    node_types = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int8)
    templates = {
        0: "subject:/usr/bin/parent_shell",
        1: "subject:/home/admin/clean",
        2: "file:/home/admin/clean",
        3: "subject:/home/admin/profile",
        4: "file:/home/admin/profile",
        5: "subject:/bin/ls_benign_sibling",
        6: "subject:/var/log/mail",
        7: "file:/var/log/mail",
        8: "subject:/bin/bash",
        9: "file:/etc/passwd",
    }
    train_src = np.full(100, 9, dtype=np.int64)
    train_dst = np.full(100, 8, dtype=np.int64)
    val_src = np.full(100, 9, dtype=np.int64)
    val_dst = np.full(100, 8, dtype=np.int64)
    val_t = np.arange(100, dtype=np.int64)
    val_scores = np.linspace(0.1, 3.0, 100)

    # TEST edges:
    # - Normal low-score CLONE edges from parent 0: (0->1, t=100, sc=0.5), (0->3, t=200, sc=0.5),
    #   (0->5, t=150, sc=0.5), (0->6, t=2500, sc=0.5)
    # - Isolated high-score EXECUTE seed edges:
    #   (2->1, t=105, sc=28.0), (4->3, t=205, sc=27.0), (7->6, t=2505, sc=20.0)
    test_src = np.array([0, 2, 0, 0, 4, 0, 7], dtype=np.int64)
    test_dst = np.array([1, 1, 5, 3, 3, 6, 6], dtype=np.int64)
    test_t = np.array([100, 105, 150, 200, 205, 2500, 2505], dtype=np.int64)
    test_sc = np.array([0.5, 28.0, 0.5, 0.5, 27.0, 0.5, 20.0], dtype=np.float64)

    # Without bridge: all 3 seed edges remain isolated |E_tpl|=1 -> 0 qualifying subgraphs!
    det_no_br = CoAnomalyDetector(
        enable_causal_bridge=False, q_ev=0.95, window_seconds=900.0, time_unit="s"
    )
    det_no_br.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_no_br.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_no_br = det_no_br.detect(test_src, test_dst, test_t, test_sc, node_types, templates)
    assert len(out_no_br["subgraphs"]) == 0

    # With 1-hop non-Hub bridge: seeds (2->1) and (4->3) merge via parent 0 within 900s!
    # Parent 0, benign sibling 5, and late seed (7->6 at t=2505s) must NOT be in V_k^active!
    det_br = CoAnomalyDetector(
        enable_causal_bridge=True, q_ev=0.95, window_seconds=900.0, time_unit="s"
    )
    det_br.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_br.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_br = det_br.detect(test_src, test_dst, test_t, test_sc, node_types, templates)

    assert len(out_br["subgraphs"]) == 1
    sg = out_br["subgraphs"][0]
    assert sg["active_nodes"] == [1, 2, 3, 4]
    assert 0 not in sg["active_nodes"]  # bridge parent NEVER expanded into V_active!
    assert 5 not in sg["active_nodes"]  # benign sibling NEVER expanded!
    assert 6 not in sg["active_nodes"] and 7 not in sg["active_nodes"]  # > 900s apart -> split!
    for rule in ("Subgraph_VMax+KM", "Subgraph_VMaxOnly"):
        alerted = set(out_br["node_ids"][out_br["decisions"][rule]["y_hat"] == 1].tolist())
        assert alerted == {1, 2, 3, 4}


def test_v2_1_sqrt_geom_edge_damping_and_val_test_scale_consistency():
    """Refinement A: sqrt(gamma_u*gamma_v) suppresses familiar-file spikes while keeping VAL/TEST tau_ev on s_edge."""
    # Node types: 0-5=subject, 10-12=familiar files, 20-21=unseen payload/IP
    node_types = np.zeros(22, dtype=np.int8)
    node_types[10:13] = 1
    node_types[20] = 1
    node_types[21] = 2

    templates = {nid: f"subject:/usr/bin/app_{nid}" for nid in range(6)}
    templates[10] = "file:/etc/shadow"
    templates[11] = "file:/proc/<PID>/fd/<NUM>"
    templates[12] = "file:/home/user/.cache/startupCache"
    templates[20] = "file:/tmp/evil_dropper"
    templates[21] = "netflow:<IP_4>:<PORT>"

    # TRAIN: 200 occurrences of each familiar file -> gamma ~ 1 / (1 + ln(201)) ~ 0.1586
    # => sqrt(gamma_subj * gamma_file) ~ 0.398
    train_src = np.concatenate([
        np.full(200, 10, dtype=np.int64),
        np.full(200, 11, dtype=np.int64),
        np.full(200, 12, dtype=np.int64),
    ])
    train_dst = np.zeros(600, dtype=np.int64)

    # Normal VAL: 190 normal subject<->familiar-file events + 10 moderate subject<->subject events
    # Include a couple high raw spikes on familiar file 10 (raw 8.0 -> s_edge ~ 3.18)
    val_src = np.concatenate([np.full(190, 10, dtype=np.int64), np.full(10, 1, dtype=np.int64)])
    val_dst = np.concatenate([np.zeros(190, dtype=np.int64), np.full(10, 2, dtype=np.int64)])
    val_t = np.arange(200, dtype=np.int64)
    val_scores = np.full(200, 1.0, dtype=np.float64)
    val_scores[:5] = 8.0     # familiar file spikes: s_edge ~ 3.19
    val_scores[-3:] = 4.5    # subject<->subject: s_edge = 4.5 -> sets tau_ev = 4.5 at q_ev=0.99

    # TEST:
    # 1) Benign familiar-file cluster across 3 subjects (3, 5, 6) touching familiar files 10, 11, 12 (raw=9.0)
    #    (above raw_tau_ev=8.0, but s_edge ~ 9*0.398 = 3.58 < tau_ev_edge=4.5 -> SUPPRESSED in v2.1!)
    # 2) Attack cluster around subject 4 touching unseen payload 20 & unseen netflow 21 with raw=20.0
    #    (c_train=0 -> w_edge=1.0 -> s_edge=20.0 >> tau_ev -> DETECTED in v2.1!)
    test_src = np.array([10, 11, 10, 12, 11, 20, 21], dtype=np.int64)
    test_dst = np.array([3, 3, 5, 6, 6, 4, 4], dtype=np.int64)
    test_t = np.array([100, 101, 102, 103, 104, 200, 201], dtype=np.int64)
    test_sc = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 20.0, 20.0], dtype=np.float64)

    det_v21 = CoAnomalyDetector(
        edge_familiarity_damping=True, q_ev=0.99, time_unit="s"
    )
    det_v21.fit_train_familiarity(train_src, train_dst, node_types, templates)
    vsum = det_v21.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    assert vsum["tau_ev"] < vsum["raw_tau_ev"]  # scale consistency on s_edge!

    out_v21 = det_v21.detect(test_src, test_dst, test_t, test_sc, node_types, templates)
    assert len(out_v21["subgraphs"]) == 1
    assert out_v21["subgraphs"][0]["active_nodes"] == [4, 20, 21]
    assert out_v21["subgraph_stats"]["n_candidate_edges"] == 2  # familiar spikes completely suppressed

    # Contrast: disabling edge_familiarity_damping lets the benign familiar cluster pass
    det_v2 = CoAnomalyDetector(
        edge_familiarity_damping=False, q_ev=0.99, time_unit="s"
    )
    det_v2.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_v2.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out_v2 = det_v2.detect(test_src, test_dst, test_t, test_sc, node_types, templates)
    assert len(out_v2["subgraphs"]) == 2


def test_v2_1_bridge_max_deg_50_and_non_transitive_span_900_stop_snowball():
    """Refinement B: bridge_max_deg=50, subject/unseen bridge gate, and span<=900s halt snowballs."""
    # Node 0: busy daemon subject (deg=60 in split > bridge_max_deg=50)
    # Node 7: seen passive file (c_train=10, deg=4 <= 50)
    # Node 8: low-deg subject (deg=2 <= 50)
    # Nodes 1..6: isolated seed endpoints touched by busy daemon 0 (at t=100..120)
    # Nodes 10..13: attack seeds bridged by low-deg subject 8 (at t=200..210)
    # Nodes 30..33: transitive chain on subject 30 with steps of 500s (0, 500, 1000, 1500) -> must split!
    node_types = np.zeros(120, dtype=np.int8)
    node_types[7] = 1
    node_types[20:80] = 1  # normal targets giving node 0 deg=60

    templates = {nid: f"subject:/usr/bin/proc_{nid}" for nid in range(120)}
    templates[7] = "file:/etc/ld.so.cache"
    for nid in range(20, 80):
        templates[nid] = f"file:/tmp/norm_{nid}"

    train_src = np.full(10, 7, dtype=np.int64)
    train_dst = np.zeros(10, dtype=np.int64)
    val_src = np.full(100, 7, dtype=np.int64)
    val_dst = np.zeros(100, dtype=np.int64)
    val_t = np.arange(100, dtype=np.int64)
    val_scores = np.linspace(0.1, 3.0, 100)

    src_list: list[int] = []
    dst_list: list[int] = []
    t_list: list[int] = []
    sc_list: list[float] = []

    # 60 normal edges for busy daemon 0 so unique_deg(0) >= 60 > 50
    for idx, nb in enumerate(range(20, 80)):
        src_list.append(0)
        dst_list.append(nb)
        t_list.append(10 + idx)
        sc_list.append(0.5)

    # Low-score bridge attempts from busy daemon 0 to isolated seeds (1,2), (3,4), (5,6)
    for nb, ts in ((1, 100), (3, 105), (5, 110)):
        src_list.append(0)
        dst_list.append(nb)
        t_list.append(ts)
        sc_list.append(0.5)
    for u, v, ts in ((1, 2, 101), (3, 4, 106), (5, 6, 111)):
        src_list.append(u)
        dst_list.append(v)
        t_list.append(ts)
        sc_list.append(25.0)

    # Low-score bridge attempts from seen file 7 to isolated seeds (14,15) and (16,17)
    for nb, ts in ((14, 150), (16, 155)):
        src_list.append(7)
        dst_list.append(nb)
        t_list.append(ts)
        sc_list.append(0.5)
    for u, v, ts in ((14, 15, 151), (16, 17, 156)):
        src_list.append(u)
        dst_list.append(v)
        t_list.append(ts)
        sc_list.append(25.0)

    # Eligible low-deg subject 8 bridges isolated seeds (10,11) and (12,13) within 10s
    src_list.extend([8, 8, 10, 12])
    dst_list.extend([10, 12, 11, 13])
    t_list.extend([200, 205, 201, 206])
    sc_list.extend([0.5, 0.5, 25.0, 25.0])

    # Transitive chain on subject 30 (hub-free, unseen): steps of 500s (1000, 1500, 2000, 2500)
    # First 2 edges span 500s <= 900s (merge!); edge 3 at 2000 makes span 1000s > 900s (REJECTED!)
    src_list.extend([30, 30, 30, 30])
    dst_list.extend([31, 32, 33, 34])
    t_list.extend([1000, 1500, 2000, 2500])
    sc_list.extend([25.0, 25.0, 25.0, 25.0])

    test_src = np.array(src_list, dtype=np.int64)
    test_dst = np.array(dst_list, dtype=np.int64)
    test_t = np.array(t_list, dtype=np.int64)
    test_sc = np.array(sc_list, dtype=np.float64)

    det = CoAnomalyDetector(
        edge_familiarity_damping=True,
        enable_causal_bridge=True,
        bridge_max_deg=50,
        bridge_subject_or_unseen_only=True,
        max_component_span_sec=900.0,
        q_ev=0.95,
        window_seconds=900.0,
        time_unit="s",
    )
    det.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det.fit_val(val_src, val_dst, val_t, val_scores, node_types, templates)
    out = det.detect(test_src, test_dst, test_t, test_sc, node_types, templates)

    # Every component must obey non-transitive span <= 900s
    for sg in out["subgraphs"]:
        assert sg["duration_seconds"] <= 900.0
    assert out["subgraph_stats"]["span_rejected_merges"] >= 1

    # Busy daemon (0 -> {1..6}) and seen file (7 -> {14..17}) MUST NOT form subgraphs!
    # Low-deg subject 8 -> {10,11,12,13} MUST form a subgraph without 8!
    # Chain on 30 splits cleanly into [30,31,32] (span 500s) and [30,33,34] (span 500s)
    active_sets = [set(sg["active_nodes"]) for sg in out["subgraphs"]]
    assert {10, 11, 12, 13} in active_sets
    assert all(0 not in s and 1 not in s and 7 not in s and 14 not in s and 8 not in s for s in active_sets)
    assert {30, 31, 32} in active_sets
    assert {30, 33, 34} in active_sets


def test_v2_1_hourly_rate_exact_kth_largest_and_scale_invariance():
    """Step 2.1: `hourly_rate` picks exact k_val-th largest via np.partition and stays scale-invariant under 10x background inflation."""
    node_types = np.zeros(10, dtype=np.int8)
    node_types[5:] = 1
    templates = {i: f"subject:/usr/bin/app_{i}" if i < 5 else f"file:/tmp/f_{i}" for i in range(10)}

    # Base VAL: 1,000 normal events across exactly 10.0 hours (36,000s) -> budget k_val = 15.0 * 10 = 150
    n_base = 1000
    t_base = np.linspace(0, 36_000, n_base, dtype=np.int64)
    val_src_base = np.zeros(n_base, dtype=np.int64)
    val_dst_base = np.full(n_base, 1, dtype=np.int64)
    rng = np.random.default_rng(7)
    sc_base = rng.uniform(0.1, 2.0, size=n_base)
    # Inject exactly 150 high-score background events (> 3.0) over 10 hours
    sc_base[-150:] = np.linspace(3.01, 6.0, 150)

    det_base = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=15.0,
        time_unit="s",
    )
    det_base.fit_train_familiarity(val_src_base[:10], val_dst_base[:10], node_types, templates)
    vsum_base = det_base.fit_val(val_src_base, val_dst_base, t_base, sc_base, node_types, templates)

    assert vsum_base["threshold_mode"] == "hourly_rate"
    assert vsum_base["val_hours"] == pytest.approx(10.0)
    assert vsum_base["val_k_budget"] == 150
    expected_tau = float(np.sort(sc_base)[-150])
    assert det_base.tau_ev_ == pytest.approx(expected_tau)

    # Inflate low-score normal traffic 10x (10,000 events) over the SAME 10.0 hours!
    # quantile(0.9995) would shift dramatically to ~5.99, whereas hourly_rate keeps k_val=150 & tau_ev invariant!
    n_extra = 9000
    t_inf = np.concatenate([t_base, np.linspace(1, 35_999, n_extra, dtype=np.int64)])
    order = np.argsort(t_inf)
    t_inf = t_inf[order]
    sc_inf = np.concatenate([sc_base, rng.uniform(0.1, 2.0, size=n_extra)])[order]
    val_src_inf = np.zeros(n_base + n_extra, dtype=np.int64)
    val_dst_inf = np.full(n_base + n_extra, 1, dtype=np.int64)

    det_inf = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=15.0,
        time_unit="s",
    )
    det_inf.fit_train_familiarity(val_src_base[:10], val_dst_base[:10], node_types, templates)
    vsum_inf = det_inf.fit_val(val_src_inf, val_dst_inf, t_inf, sc_inf, node_types, templates)

    assert vsum_inf["val_k_budget"] == 150
    assert det_inf.tau_ev_ == pytest.approx(det_base.tau_ev_)


def test_v2_1_hourly_rate_zero_leakage_from_test():
    """Verify `hourly_rate` frozen VAL state depends 0% on TEST timestamps or scores."""
    node_types = np.array([0, 0, 1, 2], dtype=np.int8)
    templates = {0: "subject:/bin/a", 1: "subject:/bin/b", 2: "file:/tmp/x", 3: "netflow:1.2.3.4:80"}

    train_src = np.array([0, 0, 1], dtype=np.int64)
    train_dst = np.array([2, 2, 2], dtype=np.int64)
    val_src = np.zeros(500, dtype=np.int64)
    val_dst = np.ones(500, dtype=np.int64)
    val_t = np.linspace(0, 7200, 500, dtype=np.int64)  # 2.0h -> k_val=30
    val_sc = np.linspace(0.1, 5.0, 500, dtype=np.float64)

    d1 = CoAnomalyDetector(threshold_mode="hourly_rate", val_events_per_hour=15.0, time_unit="s")
    d1.fit_train_familiarity(train_src, train_dst, node_types, templates)
    v1 = d1.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)

    d2 = CoAnomalyDetector(threshold_mode="hourly_rate", val_events_per_hour=15.0, time_unit="s")
    d2.fit_train_familiarity(train_src, train_dst, node_types, templates)
    v2 = d2.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)

    d1.detect(
        np.array([0, 1]), np.array([3, 2]), np.array([8000, 8010]), np.array([9.0, 9.0]),
        node_types, templates,
    )
    d2.detect(
        np.array([0, 1]), np.array([3, 2]), np.array([999_999, 999_999]), np.array([9999.0, 9999.0]),
        node_types, templates,
    )
    assert v1["tau_ev"] == v2["tau_ev"] == d1.tau_ev_ == d2.tau_ev_
    assert v1["val_hours"] == v2["val_hours"] == pytest.approx(2.0)
    assert v1["val_k_budget"] == v2["val_k_budget"] == 30
    assert d1.val_max_subgraph_energy_ == d2.val_max_subgraph_energy_


def test_v2_1_kmeans_energy_transform_log1p_damping_and_compatibility():
    """Verify `kmeans_energy_transform='log1p'` damps a single extreme spike without altering subgraph ordering."""
    from mstc.co_anomaly_head import detect_1d_val_max_kmeans

    # Invalid transform must fail fast
    with pytest.raises(ValueError, match="kmeans_energy_transform"):
        CoAnomalyDetector(kmeans_energy_transform="sqrt")  # type: ignore[arg-type]

    # Synthetic candidate energies: one extreme spike (90.0), two strong chains (25.0, 20.0), and 10 weak clusters (1..3)
    sg_ids = np.arange(13, dtype=np.int64)
    sg_energies = np.array(
        [90.0, 25.0, 20.0, 3.0, 2.8, 2.5, 2.2, 2.0, 1.8, 1.5, 1.3, 1.1, 1.0],
        dtype=np.float64,
    )
    res_raw = detect_1d_val_max_kmeans(0.5, sg_ids, sg_energies, random_state=0, energy_transform="raw")
    res_log = detect_1d_val_max_kmeans(0.5, sg_ids, sg_energies, random_state=0, energy_transform="log1p")

    # Candidate ordering and raw candidate scores remain identical
    assert np.array_equal(res_raw["candidate_ids"], res_log["candidate_ids"])
    assert np.allclose(res_raw["candidate_scores"], res_log["candidate_scores"])
    # Under raw KMeans, extreme 90.0 pulls the high centroid alone -> misses 25.0 & 20.0
    assert set(sg_ids[res_raw["y_hat"] == 1].tolist()) == {0}
    # Under log1p KMeans, tail damping rescues the strong 25.0 & 20.0 subgraphs into the high cluster
    assert set(sg_ids[res_log["y_hat"] == 1].tolist()) == {0, 1, 2}

    # End-to-end CoAnomalyDetector default backward compatibility ("raw") vs "log1p"
    det_default = CoAnomalyDetector()
    assert det_default.kmeans_energy_transform == "raw"
    det_log = CoAnomalyDetector(kmeans_energy_transform="log1p")
    assert det_log.kmeans_energy_transform == "log1p"


def test_v2_2_peak_anchor_asym_alerts_attack_suppresses_lukewarm_and_beats_kmeans_spike():
    """Peak-Anchored Hysteresis Gating alerts anchored clusters, suppresses lukewarm clusters,
    and avoids KMeans high-centroid capture by a single extreme spike."""
    # Invalid config values fail fast
    with pytest.raises(ValueError, match="subgraph_gating_mode"):
        CoAnomalyDetector(subgraph_gating_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="peak_anchor_alpha"):
        CoAnomalyDetector(peak_anchor_alpha=0.0)
    with pytest.raises(ValueError, match="peak_anchor_alpha"):
        CoAnomalyDetector(peak_anchor_alpha=-1.0)
    with pytest.raises(ValueError, match="peak_anchor_alpha"):
        CoAnomalyDetector(peak_anchor_alpha=float("nan"))

    # Nodes:
    # 0, 1: VAL normal background (subject 0, file 1)
    # 2, 3, 4: Extreme spike cluster (score 40.0, way above alpha*val_max=10.5)
    # 5, 6, 7: Genuine attack cluster (score 12.0 > 1.05*10.0=10.5, would be missed by 1D KMeans next to 40.0!)
    # 8, 9, 10: Lukewarm benign cluster (score 9.0 > tau_ev=4.0, energy > S_max_val=0, but 9.0 <= 10.5 -> SUPPRESSED!)
    node_types = np.array([0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 1], dtype=np.int8)
    templates = {
        0: "subject:/bin/bash",
        1: "file:/etc/passwd",
        2: "subject:/usr/bin/extreme_app",
        3: "file:/tmp/ext_a",
        4: "netflow:10.0.0.1:80",
        5: "subject:/usr/local/lib/firefox",
        6: "file:/run/shm/lc",
        7: "netflow:208.203.20.42:80",
        8: "subject:/usr/bin/lukewarm",
        9: "file:/tmp/luke_a",
        10: "file:/tmp/luke_b",
    }
    train_src = np.full(100, 1, dtype=np.int64)
    train_dst = np.full(100, 0, dtype=np.int64)

    # Normal VAL: 100 events over 2 hours, max score = 10.0 (on subject 0 <-> file 1)
    # so val_max_node_asym = 10.0 (subject 0 has gamma=1.0), tau_high(alpha=1.05) = 10.5.
    val_src = np.full(100, 1, dtype=np.int64)
    val_dst = np.full(100, 0, dtype=np.int64)
    val_t = np.linspace(0, 7200, 100, dtype=np.int64)
    val_sc = np.linspace(0.5, 4.0, 100, dtype=np.float64)
    val_sc[-1] = 10.0  # single VAL peak -> val_max_node_asym = val_max_node_raw = 10.0

    # TEST: 3 qualifying subgraphs
    test_src = np.array([2, 2, 5, 5, 8, 8], dtype=np.int64)
    test_dst = np.array([3, 4, 6, 7, 9, 10], dtype=np.int64)
    test_t = np.array([100, 105, 500, 505, 900, 905], dtype=np.int64)
    test_sc = np.array([40.0, 40.0, 12.0, 12.0, 9.0, 9.0], dtype=np.float64)

    det_pa = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        subgraph_gating_mode="peak_anchor_asym",
        peak_anchor_alpha=1.05,
        time_unit="s",
    )
    det_pa.fit_train_familiarity(train_src, train_dst, node_types, templates)
    vsum = det_pa.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)

    assert vsum["subgraph_gating_mode"] == "peak_anchor_asym"
    assert vsum["peak_anchor_alpha"] == pytest.approx(1.05)
    assert vsum["val_max_node_asym"] == pytest.approx(10.0)
    assert vsum["val_max_node_raw"] == pytest.approx(10.0)
    assert vsum["val_peak_anchor_threshold_asym"] == pytest.approx(10.5)
    assert det_pa.val_max_node_asym_ == pytest.approx(10.0)
    assert det_pa.val_max_node_raw_ == pytest.approx(10.0)

    out_pa = det_pa.detect(test_src, test_dst, test_t, test_sc, node_types, templates)
    assert out_pa["primary_decision_key"] == "Subgraph_PeakAnchor"
    assert out_pa["subgraph_gating_mode"] == "peak_anchor_asym"
    assert out_pa["decisions"]["Subgraph_PeakAnchor"]["centers"] is None
    assert out_pa["decisions"]["Subgraph_PeakAnchor"]["tau_high"] == pytest.approx(10.5)
    assert out_pa["decisions"]["Subgraph_PeakAnchor"]["n_alerted_subgraphs"] == 2

    # PeakAnchor directly replaces KMeans in Subgraph_VMax+KM as well
    assert np.array_equal(
        out_pa["decisions"]["Subgraph_PeakAnchor"]["y_hat"],
        out_pa["decisions"]["Subgraph_VMax+KM"]["y_hat"],
    )
    alerted_pa = set(out_pa["node_ids"][out_pa["decisions"]["Subgraph_PeakAnchor"]["y_hat"] == 1].tolist())
    # Extreme cluster {2,3,4} AND attack cluster {5,6,7} alerted; lukewarm {8,9,10} SUPPRESSED!
    assert alerted_pa == {2, 3, 4, 5, 6, 7}
    assert {8, 9, 10}.isdisjoint(alerted_pa)

    # Contrast: default KMeans gets captured by the 40.0 extreme spike and MISSES attack cluster {5,6,7}!
    det_km = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        time_unit="s",
    )
    assert det_km.subgraph_gating_mode == "kmeans"
    assert det_km.peak_anchor_alpha == pytest.approx(1.05)
    det_km.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_km.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)
    out_km = det_km.detect(test_src, test_dst, test_t, test_sc, node_types, templates)
    assert set(out_km["decisions"].keys()) == {"Subgraph_VMax+KM", "Subgraph_VMaxOnly"}
    assert out_km["primary_decision_key"] == "Subgraph_VMax+KM"
    assert out_km["decisions"]["Subgraph_VMax+KM"]["centers"] is not None
    alerted_km = set(out_km["node_ids"][out_km["decisions"]["Subgraph_VMax+KM"]["y_hat"] == 1].tolist())
    assert alerted_km == {2, 3, 4}  # KMeans missed {5, 6, 7}!


def test_v2_2_peak_anchor_asym_vs_raw_decays_familiar_passive_node():
    """Verify `peak_anchor_asym` suppresses a benign cluster whose only raw peak comes from
    a TRAIN-familiar passive file (like E3 cron.daily + /etc/shadow), whereas `peak_anchor_raw` alerts it."""
    # Node 0: VAL subject; Node 1: familiar file /etc/shadow (seen 50x in TRAIN -> gamma ~ 0.203)
    # Node 2: unrelated high-score subject touching /etc/shadow outside the cluster window (isolated 1-edge)
    # Nodes 3, 4, 5: benign cron cluster (subject 3, unseen file 4, familiar /etc/shadow 1)
    #                Note: in this cluster, /etc/shadow gets score 11.0 * gamma ~ 2.23 from edge (2,1) at t=5000,
    #                or 10.3 from edge (3,1) at t=100; let's make /etc/shadow active inside cron cluster via
    #                gamma * 10.3 = 2.09 > tau_ev (~1.0), while subject 3 has score 10.3 (< 1.05 * 10.0 = 10.5),
    #                AND /etc/shadow has a separate raw spike 11.0 (> 10.5) at t=5000 (gamma * 11.0 = 2.23 < 10.5)!
    node_types = np.array([0, 1, 0, 0, 1, 1], dtype=np.int8)
    templates = {
        0: "subject:/bin/bash",
        1: "file:/etc/shadow",
        2: "subject:/usr/bin/unrelated_spike",
        3: "subject:/etc/cron.daily/passwd",
        4: "file:/tmp/cron_unseen_a",
        5: "file:/tmp/cron_unseen_b",
    }
    train_src = np.full(50, 1, dtype=np.int64)
    train_dst = np.full(50, 0, dtype=np.int64)

    # Normal VAL: 100 events, max subject score = 10.0 -> val_max_node_asym = val_max_node_raw = 10.0
    val_src = np.full(100, 1, dtype=np.int64)
    val_dst = np.full(100, 0, dtype=np.int64)
    val_t = np.linspace(0, 7200, 100, dtype=np.int64)
    val_sc = np.linspace(0.1, 1.0, 100, dtype=np.float64)
    val_sc[-1] = 10.0

    # TEST:
    # - Benign cron cluster at t=100..110: (3 -> 4, sc=10.3), (3 -> 1, sc=10.3), (3 -> 5, sc=10.2)
    #   All active nodes in cluster: {3, 4, 5, 1} because gamma(1)*10.3 ~ 2.09 > tau_ev (~0.5).
    # - Isolated event far away (t=5000s > 900s): (2 -> 1, sc=11.0) -> node 1 has raw_max=11.0 (>10.5!),
    #   but asym_max(1) = gamma(1)*11.0 ~ 2.23 << 10.5!
    #   So inside cron cluster {1, 3, 4, 5}: max_asym = 10.3 <= 10.5 (SUPPRESSED), max_raw = 11.0 > 10.5 (ALERTED)!
    test_src = np.array([3, 3, 3, 2], dtype=np.int64)
    test_dst = np.array([4, 1, 5, 1], dtype=np.int64)
    test_t = np.array([100, 105, 110, 5000], dtype=np.int64)
    test_sc = np.array([10.3, 10.3, 10.2, 11.0], dtype=np.float64)

    common_kw = dict(
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        peak_anchor_alpha=1.05,
        enable_causal_bridge=False,
        time_unit="s",
    )

    det_asym = CoAnomalyDetector(subgraph_gating_mode="peak_anchor_asym", **common_kw)
    det_asym.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_asym.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)
    out_asym = det_asym.detect(test_src, test_dst, test_t, test_sc, node_types, templates)

    det_raw = CoAnomalyDetector(subgraph_gating_mode="peak_anchor_raw", **common_kw)
    det_raw.fit_train_familiarity(train_src, train_dst, node_types, templates)
    det_raw.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)
    out_raw = det_raw.detect(test_src, test_dst, test_t, test_sc, node_types, templates)

    assert len(out_asym["subgraphs"]) == 1
    assert 1 in out_asym["subgraphs"][0]["active_nodes"]
    # peak_anchor_asym suppresses the benign cron cluster (0 alerts!)
    assert int(np.sum(out_asym["decisions"]["Subgraph_PeakAnchor"]["y_hat"])) == 0
    assert out_asym["decisions"]["Subgraph_PeakAnchor"]["edge_case"] == "zero_subgraphs_above_peak_anchor"
    # peak_anchor_raw alerts it due to un-decayed familiar /etc/shadow raw peak 11.0 > 10.5
    assert int(np.sum(out_raw["decisions"]["Subgraph_PeakAnchor"]["y_hat"])) == len(
        out_raw["subgraphs"][0]["active_nodes"]
    )
    assert out_raw["decisions"]["Subgraph_PeakAnchor"]["n_alerted_subgraphs"] == 1


def test_v2_2_peak_anchor_val_50_50_strict_fit_half_calibration():
    """Verify VAL 50/50 holdout calibrates BOTH tau_low (hourly_rate) and tau_high
    (alpha * val_max_node) strictly from fit half VAL1 with zero leakage from VAL2."""
    node_types = np.array([0, 1, 0, 1, 2], dtype=np.int8)
    templates = {
        0: "subject:/bin/bash",
        1: "file:/etc/passwd",
        2: "subject:/usr/bin/app",
        3: "file:/tmp/f_a",
        4: "netflow:1.2.3.4:80",
    }
    train_src = np.full(100, 1, dtype=np.int64)
    train_dst = np.full(100, 0, dtype=np.int64)

    # Full VAL: 200 events over 4 hours; split chronologically 50/50 -> VAL1 (0..2h), VAL2 (2h..4h)
    rng = np.random.default_rng(123)
    v1_src = np.full(100, 1, dtype=np.int64)
    v1_dst = np.full(100, 0, dtype=np.int64)
    v1_t = np.linspace(0, 7200, 100, dtype=np.int64)
    v1_sc = rng.uniform(0.1, 3.0, size=100)
    v1_sc[42] = 8.0  # VAL1 true max = 8.0 -> tau_high = 1.05 * 8.0 = 8.4

    # Normal VAL2: includes a qualifying lukewarm cluster with scores 7.5 (< 8.4) -> 0 FP!
    v2_src_clean = np.concatenate([np.full(98, 1, dtype=np.int64), np.array([2, 2], dtype=np.int64)])
    v2_dst_clean = np.concatenate([np.full(98, 0, dtype=np.int64), np.array([3, 4], dtype=np.int64)])
    v2_t_clean = np.linspace(7201, 14400, 100, dtype=np.int64)
    v2_sc_clean = rng.uniform(0.1, 3.0, size=100)
    v2_sc_clean[-2:] = 7.5

    # Perturbed VAL2: inject an extreme spike (99.0) into VAL2
    v2_sc_spike = v2_sc_clean.copy()
    v2_sc_spike[-2:] = 99.0

    det_a = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        subgraph_gating_mode="peak_anchor_asym",
        peak_anchor_alpha=1.05,
        time_unit="s",
    )
    det_a.fit_train_familiarity(train_src, train_dst, node_types, templates)
    va = det_a.fit_val(v1_src, v1_dst, v1_t, v1_sc, node_types, templates)

    det_b = CoAnomalyDetector(
        threshold_mode="hourly_rate",
        val_events_per_hour=1.0,
        subgraph_gating_mode="peak_anchor_asym",
        peak_anchor_alpha=1.05,
        time_unit="s",
    )
    det_b.fit_train_familiarity(train_src, train_dst, node_types, templates)
    vb = det_b.fit_val(v1_src, v1_dst, v1_t, v1_sc, node_types, templates)

    out_clean = det_a.detect(v2_src_clean, v2_dst_clean, v2_t_clean, v2_sc_clean, node_types, templates)
    out_spike = det_b.detect(v2_src_clean, v2_dst_clean, v2_t_clean, v2_sc_spike, node_types, templates)

    # Both tau_low and tau_high depend 0% on VAL2 (strict fit-half isolation!)
    assert va["tau_ev"] == vb["tau_ev"] == det_a.tau_ev_ == det_b.tau_ev_
    assert va["val_max_node_asym"] == vb["val_max_node_asym"] == pytest.approx(8.0)
    assert va["val_max_node_raw"] == vb["val_max_node_raw"] == pytest.approx(8.0)
    assert va["val_peak_anchor_threshold_asym"] == pytest.approx(8.4)
    assert det_a.val_peak_anchor_threshold_asym_ == det_b.val_peak_anchor_threshold_asym_ == pytest.approx(8.4)

    # Clean VAL2 lukewarm cluster (7.5 <= 8.4) yields 0 FP; injected spike (99.0 > 8.4) alerts {2, 3, 4}
    assert len(out_clean["subgraphs"]) == 1
    assert int(np.sum(out_clean["decisions"]["Subgraph_PeakAnchor"]["y_hat"])) == 0
    assert set(
        out_spike["node_ids"][out_spike["decisions"]["Subgraph_PeakAnchor"]["y_hat"] == 1].tolist()
    ) == {2, 3, 4}


def test_v2_2_peak_anchor_empty_and_zero_subgraph_edge_cases():
    """Verify peak_anchor_asym and peak_anchor_raw handle empty TEST and zero-subgraph splits cleanly."""
    node_types = np.array([0, 1], dtype=np.int8)
    templates = {0: "subject:/bin/bash", 1: "file:/etc/passwd"}
    val_src = np.zeros(50, dtype=np.int64)
    val_dst = np.ones(50, dtype=np.int64)
    val_t = np.arange(50, dtype=np.int64)
    val_sc = np.linspace(0.1, 2.0, 50, dtype=np.float64)

    for mode in ("peak_anchor_asym", "peak_anchor_raw"):
        det = CoAnomalyDetector(
            threshold_mode="hourly_rate",
            val_events_per_hour=1.0,
            subgraph_gating_mode=mode,
            peak_anchor_alpha=1.05,
            time_unit="s",
        )
        det.fit_train_familiarity(val_src, val_dst, node_types, templates)
        det.fit_val(val_src, val_dst, val_t, val_sc, node_types, templates)

        out_empty = det.detect(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            node_types,
            templates,
        )
        assert out_empty["decisions"]["Subgraph_PeakAnchor"]["y_hat"].size == 0
        assert out_empty["decisions"]["Subgraph_PeakAnchor"]["edge_case"] == "zero_qualifying_subgraphs"

        out_low = det.detect(
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([100], dtype=np.int64),
            np.array([0.5], dtype=np.float64),
            node_types,
            templates,
        )
        assert int(np.sum(out_low["decisions"]["Subgraph_PeakAnchor"]["y_hat"])) == 0
        assert out_low["decisions"]["Subgraph_PeakAnchor"]["edge_case"] == "zero_qualifying_subgraphs"






