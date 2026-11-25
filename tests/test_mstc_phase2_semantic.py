"""Unit tests for MSTC Phase 2 Semantic V1 (`mstc_phase2_semantic_v1`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from decoders import EdgeTypeDecoder
from encoders import GraphTransformer
from mstc.history_store import HistoryStore
from mstc.multiscale_encoder import MultiScaleOrthrusEncoder
from mstc.multiscale_sampler import MultiScaleNeighborLoader
from mstc.orthrus_head import (
    aggregate_node_scores,
    compute_val_z_fused,
    evaluate_dual_track,
    extract_top20_gap_forensics,
    fit_frozen_calibrator_track2,
    orthrus_detect_topk_kmeans,
    orthrus_detect_val_max_kmeans,
)
from mstc.phase2_semantic import (
    BidirectionalSemanticHead,
    Phase2FastHistory,
    SemanticPrototypeClusterer,
    compute_smoothed_triplet_weights,
    triplet_id,
)
from mstc.semantic_normalization import (
    build_or_load_phase2_cache,
    normalize_entity_text,
    tokenize_normalized_entity,
)
from model import MSTCPhase2SemanticOrthrus


def test_normalize_and_tokenize_strip_noise_preserve_signal():
    ff1 = (
        "subject:/home/admin/Downloads/firefox/firefox "
        "/home/admin/Downloads/firefox/firefox -contentproc -childID 21 -isForBrowser "
        "-intPrefs 5:50|6:-1 -boolPrefs 1:0|2:1 "
        "-stringPrefs 191:332; \xa0¼½|192:8;moderate| "
        "-greomni /home/admin/Downloads/firefox/omni.ja 13557 true tab"
    )
    ff2 = (
        "subject:/home/admin/Downloads/firefox/firefox "
        "/home/admin/Downloads/firefox/firefox -contentproc -childID 99 -isForBrowser "
        "-intPrefs 9:12|8:-5 -boolPrefs 1:1|2:0 "
        "-stringPrefs 191:9;abc| "
        "-greomni /home/admin/Downloads/firefox/omni.ja 48201 false tab"
    )
    n1 = normalize_entity_text(0, ff1)
    n2 = normalize_entity_text(0, ff2)
    assert n1 == n2
    assert "-contentproc" in n1
    assert "21" not in n1 and "99" not in n1
    toks = tokenize_normalized_entity(0, n1)
    assert "type:subject" in toks
    assert "exe_firefox" in toks

    # sshd normalization across pts terminals
    s1 = normalize_entity_text(0, "subject:/usr/sbin/sshd sshd: admin@pts/3   ")
    s2 = normalize_entity_text(0, "subject:/usr/sbin/sshd sshd: admin@pts/17   ")
    assert s1 == s2
    assert "exe_sshd" in tokenize_normalized_entity(0, s1)

    # Preserve meaningful payload paths while collapsing random shm/tmp hashes
    assert normalize_entity_text(1, "file:/run/shm/lc") == "file:/run/shm/lc"
    assert normalize_entity_text(1, "file:/home/admin/clean") == "file:/home/admin/clean"
    c1 = normalize_entity_text(1, "file:/run/shm/org.chromium.wLJAmM")
    c2 = normalize_entity_text(1, "file:/run/shm/org.chromium.VOfHVG")
    assert c1 == c2

    # Netflow: ephemeral ports >= 32768 collapse; service ports like 80 and 53 stay intact
    nf_a = normalize_entity_text(2, "netflow:128.55.12.110:58828->128.55.12.10:53")
    nf_b = normalize_entity_text(2, "netflow:128.55.12.110:41234->128.55.12.10:53")
    nf_c2 = normalize_entity_text(2, "netflow:128.55.12.110:40837->208.203.20.42:80")
    assert nf_a == nf_b
    assert nf_a != nf_c2
    assert "port_53" in nf_a and "port_80" in nf_c2 and "port_EPHEM" in nf_a


def _synthetic_graph():
    nodeid2msg = {
        0: "subject:/bin/bash -bash",
        1: "subject:/usr/bin/python2.7 /usr/bin/python app.py",
        2: "file:/etc/passwd",
        3: "file:/home/admin/data.txt",
        4: "netflow:128.55.12.110:40001->128.55.12.10:53",
        5: "subject:/usr/sbin/sshd sshd: admin@pts/3",
        6: "file:/run/shm/lc",
        7: "netflow:128.55.12.110:45000->208.203.20.42:80",
    }
    compact = {
        "src": np.array([0, 0, 1, 1, 0, 5, 5], dtype=np.int64),
        "dst": np.array([2, 4, 3, 2, 2, 6, 7], dtype=np.int64),
        "t": np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.int64),
        "src_type": np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int8),
        "dst_type": np.array([1, 2, 1, 1, 1, 1, 2], dtype=np.int8),
        "edge_type_index": np.array([3, 8, 3, 2, 3, 8, 0], dtype=np.int8),
        "split": np.array([0, 0, 0, 0, 1, 2, 2], dtype=np.int8),
    }
    return compact, nodeid2msg


def test_strict_train_only_cache_clustering_and_weights(tmp_path: Path):
    compact_a, n2m_a = _synthetic_graph()
    compact_b = {k: v.copy() for k, v in compact_a.items()}
    compact_b["edge_type_index"][5:] = 9  # Mutate TEST events
    n2m_b = dict(n2m_a)
    n2m_b[6] = "file:/completely/different/test/payload/xyz_999"

    m_a = build_or_load_phase2_cache(
        "SYNTH", tmp_path / "a", emb_dim=16, seed=0, w2v_epochs=5,
        compact_override=compact_a, nodeid2msg_override=n2m_a, force_rebuild=True,
    )
    m_b = build_or_load_phase2_cache(
        "SYNTH", tmp_path / "b", emb_dim=16, seed=0, w2v_epochs=5,
        compact_override=compact_b, nodeid2msg_override=n2m_b, force_rebuild=True,
    )

    nf_a = np.load(tmp_path / "a/SYNTH/node_features.npy")
    nf_b = np.load(tmp_path / "b/SYNTH/node_features.npy")
    assert nf_a.shape == (8, 19)
    # TRAIN/VAL node embeddings (nodes 0..4) must be bit-identical even if TEST changed
    assert np.array_equal(nf_a[:5], nf_b[:5])

    nt = np.load(tmp_path / "a/SYNTH/node_types.npy")
    tr_idx = compact_a["split"] == 0
    w_a, cnt_a = compute_smoothed_triplet_weights(
        compact_a["src_type"][tr_idx],
        compact_a["edge_type_index"][tr_idx],
        compact_a["dst_type"][tr_idx],
        power=0.5, clip_min=0.25, clip_max=5.0, smoothing=1.0,
    )
    w_b, cnt_b = compute_smoothed_triplet_weights(
        compact_b["src_type"][tr_idx],
        compact_b["edge_type_index"][tr_idx],
        compact_b["dst_type"][tr_idx],
        power=0.5, clip_min=0.25, clip_max=5.0, smoothing=1.0,
    )
    assert np.array_equal(w_a, w_b)
    assert np.array_equal(cnt_a, cnt_b)
    assert np.all((w_a >= 0.25) & (w_a <= 5.0))
    # More frequent triplet (0, 3, 1: count 2) <= rarer (0, 2, 1: count 1)
    assert w_a[triplet_id(0, 3, 1)] <= w_a[triplet_id(0, 2, 1)]

    tr_nodes = np.unique(np.concatenate([compact_a["src"][tr_idx], compact_a["dst"][tr_idx]]))
    cl_a = SemanticPrototypeClusterer({0: 2, 1: 2, 2: 2}, random_state=0).fit(tr_nodes, nf_a, nt)
    cl_b = SemanticPrototypeClusterer({0: 2, 1: 2, 2: 2}, random_state=0).fit(tr_nodes, nf_b, nt)
    for t_id in (0, 1, 2):
        assert np.array_equal(cl_a.centers[t_id], cl_b.centers[t_id])

    # Phase2FastHistory split boundary check
    clusters = cl_a.assign(nf_a, nt)
    hist = Phase2FastHistory(tmp_path / "a/SYNTH", clusters, "cpu")
    assert hist.test_opened is False
    with pytest.raises(PermissionError):
        hist.split_arrays("test")
    assert hist.test_opened is False
    list(hist.batches("test", allow_test=True))
    assert hist.test_opened is True


def test_independent_gate_no_target_leakage_and_dropout_modes(tmp_path: Path):
    torch.manual_seed(0)
    compact, n2m = _synthetic_graph()
    build_or_load_phase2_cache(
        "SYNTH", tmp_path, emb_dim=16, seed=0, w2v_epochs=5,
        compact_override=compact, nodeid2msg_override=n2m, force_rebuild=True,
    )
    nf = np.load(tmp_path / "SYNTH/node_features.npy")
    nt = np.load(tmp_path / "SYNTH/node_types.npy")
    tr_nodes = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    clusterer = SemanticPrototypeClusterer({0: 2, 1: 2, 2: 2}, random_state=0).fit(tr_nodes, nf, nt)
    clusters = clusterer.assign(nf, nt)

    hist = Phase2FastHistory(tmp_path / "SYNTH", clusters, "cpu")
    store = HistoryStore(num_nodes=8, candidate_capacity=16, device="cpu")
    loader = MultiScaleNeighborLoader(store, tau_short_ns=25, tau_medium_ns=50, tau_max_ns=100, short_budget=4, medium_budget=4, long_budget=4)
    graph_enc = GraphTransformer(24, 16, 12, 10, dropout=0.0, activation=torch.nn.ReLU(), num_heads=2)
    encoder = MultiScaleOrthrusEncoder(
        shared_graph_encoder=graph_enc,
        neighbor_loader=loader,
        in_dim=19,
        temporal_dim=24,
        node_out_dim=12,
        edge_features=("edge_type",),
        node_dropout=0.5,
        history_drop_prob=0.5,
        endpoint_independent_gate=True,
        fast_vectorized_history=True,
    )
    # Seed causal history for node 0
    store.insert(src=torch.tensor([0]), dst=torch.tensor([2]), event_id=torch.tensor([0]), timestamp_ns=torch.tensor([10]))

    # 1. At eval(), h_src must be invariant to x_dst mutations and disconnected dst swaps
    encoder.eval()
    x0 = hist.node_features[torch.tensor([0])]
    x3 = hist.node_features[torch.tensor([3])]
    x7_perturbed = torch.randn_like(x3) * 100.0

    with torch.no_grad():
        h_src_a, _ = encoder(
            edge_index=torch.tensor([[0], [3]]), t=torch.tensor([100]), msg=None,
            x=(x0, x3), full_data=hist, global_event_index=torch.tensor([4]), update_history=False,
        )
        h_src_b, _ = encoder(
            edge_index=torch.tensor([[0], [7]]), t=torch.tensor([100]), msg=None,
            x=(x0, x7_perturbed), full_data=hist, global_event_index=torch.tensor([4]), update_history=False,
        )
        assert torch.max(torch.abs(h_src_a - h_src_b)).item() <= 1e-6

        # eval() must be deterministic across repeated calls despite node_dropout=0.5
        h_src_c, _ = encoder(
            edge_index=torch.tensor([[0], [3]]), t=torch.tensor([100]), msg=None,
            x=(x0, x3), full_data=hist, global_event_index=torch.tensor([4]), update_history=False,
        )
        assert torch.allclose(h_src_a, h_src_c)

    # 2. BidirectionalSemanticHead type masking + backward gradient flow
    type_mask = clusterer.build_type_cluster_mask("cpu")
    head = BidirectionalSemanticHead(12, 10, type_mask, hidden_dim=16, rel_emb_dim=8, dropout=0.0)
    h_s = torch.randn(4, 12, requires_grad=True)
    h_d = torch.randn(4, 12, requires_grad=True)
    rel = torch.tensor([0, 3, 8, 2], dtype=torch.long)
    st = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    dt = torch.tensor([1, 2, 1, 2], dtype=torch.long)
    cs = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    cd = torch.tensor([2, 4, 3, 4], dtype=torch.long)

    fwd_logits = head.forward_logits(h_s, rel, dt)
    # Clusters not valid for dst_type must be masked to -1e4
    assert torch.all(fwd_logits[0, :2] == -1e4)
    assert torch.all(fwd_logits[0, 4:] == -1e4)
    out = head(h_s, h_d, rel, st, dt, cs, cd, inference=True)
    assert torch.isfinite(out["loss_semantic"]).all()
    assert out["fwd_rank"].min() >= 1 and out["bwd_rank"].min() >= 1
    out["loss_semantic"].mean().backward()
    assert h_s.grad is not None and h_d.grad is not None

    # 3. Model end-to-end forward + commit_history equivalence
    dec = EdgeTypeDecoder(12, 10, torch.nn.CrossEntropyLoss(), 0.0, 2, torch.nn.ReLU())
    model = MSTCPhase2SemanticOrthrus(encoder, dec, head, semantic_weight=1.0)
    model.eval()
    model.reset_state()
    state_before = encoder.history_state_dict()
    batches = list(hist.batches("train", batch_size=2))
    model.encoder.commit_history(batches[0].edge_index, batches[0].t, batches[0].global_event_index)
    state_commit = encoder.history_state_dict()

    model.encoder.load_history_state_dict(state_before)
    _ = model(batches[0], hist, inference=True, update_history=True)
    state_full = encoder.history_state_dict()
    for k in state_commit:
        if isinstance(state_commit[k], torch.Tensor):
            assert torch.equal(state_commit[k], state_full[k])
        else:
            assert state_commit[k] == state_full[k]

    # 4. Verify train() mode applies non-zero dropout stochasticity across runs
    model.train()
    torch.manual_seed(11)
    h_tr1, _ = encoder(
        edge_index=torch.tensor([[0], [3]]), t=torch.tensor([100]), msg=None,
        x=(x0, x3), full_data=hist, global_event_index=torch.tensor([4]), update_history=False,
    )
    diffs = []
    for sd in range(12, 22):
        torch.manual_seed(sd)
        h_tr2, _ = encoder(
            edge_index=torch.tensor([[0], [3]]), t=torch.tensor([100]), msg=None,
            x=(x0, x3), full_data=hist, global_event_index=torch.tensor([4]), update_history=False,
        )
        diffs.append(float(torch.max(torch.abs(h_tr1 - h_tr2))))
    assert max(diffs) > 0.0

    # 5. CUDA deterministic forward+backward verification if GPU is available
    if torch.cuda.is_available():
        prev_det = torch.are_deterministic_algorithms_enabled()
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        try:
            dev = torch.device("cuda:0")
            model_cu = MSTCPhase2SemanticOrthrus(
                MultiScaleOrthrusEncoder(
                    shared_graph_encoder=GraphTransformer(24, 16, 12, 10, dropout=0.1, activation=torch.nn.ReLU(), num_heads=2),
                    neighbor_loader=MultiScaleNeighborLoader(
                        HistoryStore(num_nodes=8, candidate_capacity=16, device="cpu"),
                        tau_short_ns=25, tau_medium_ns=50, tau_max_ns=100, short_budget=4, medium_budget=4, long_budget=4,
                    ),
                    in_dim=19, temporal_dim=24, node_out_dim=12, edge_features=("edge_type",),
                    node_dropout=0.25, history_drop_prob=0.15, endpoint_independent_gate=True, fast_vectorized_history=True,
                ),
                EdgeTypeDecoder(12, 10, torch.nn.CrossEntropyLoss(), 0.0, 2, torch.nn.ReLU()),
                BidirectionalSemanticHead(12, 10, clusterer.build_type_cluster_mask(dev), hidden_dim=16, rel_emb_dim=8),
            ).to(dev)
            hist_cu = Phase2FastHistory(tmp_path / "SYNTH", clusters, dev)
            model_cu.train()
            for b in hist_cu.batches("train", batch_size=2):
                out_cu = model_cu(b, hist_cu, inference=False, update_history=True)
                out_cu["loss"].backward()
                assert torch.isfinite(out_cu["loss"])
        finally:
            torch.use_deterministic_algorithms(prev_det)


def test_orthrus_head_val_max_kmeans_edge_cases():
    # Vectorized aggregation test
    src = np.array([10, 10, 10, 20], dtype=np.int64)
    dst = np.array([30, 10, 40, 30], dtype=np.int64)
    scores = np.array([1.0, 5.0, 2.0, 10.0], dtype=np.float64)
    agg = aggregate_node_scores(src, dst, scores, topk=2)
    idx10 = int(np.searchsorted(agg["node_ids"], 10))
    # Node 10 touches event 0(1.0), event 1 as src(5.0) & dst(5.0), event 2(2.0) -> count=4, top2=(5+5)/2=5.0
    assert agg["counts"][idx10] == 4
    assert np.isclose(agg["node_mean"][idx10], 13.0 / 4.0)
    assert np.isclose(agg["topk_mean"][idx10], 5.0)

    val_scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    t_ids = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    # Edge case 1: 0 candidates > val_max
    r0 = orthrus_detect_val_max_kmeans(val_scores, t_ids, np.array([0.5, 1.0, 2.9, 3.0, 0.1]))
    assert r0["n_candidates"] == 0
    assert r0["edge_case"] == "zero_candidates_above_val_max"
    assert r0["y_hat"].sum() == 0

    # Edge case 2: 1 candidate > val_max
    r1 = orthrus_detect_val_max_kmeans(val_scores, t_ids, np.array([0.5, 1.0, 5.0, 2.0, 0.1]))
    assert r1["n_candidates"] == 1
    assert r1["edge_case"] == "single_candidate_above_val_max"
    assert r1["y_hat"].tolist() == [0, 0, 1, 0, 0]

    # Edge case 3: >= 2 identical candidate scores > val_max
    r_id = orthrus_detect_val_max_kmeans(val_scores, t_ids, np.array([0.5, 4.5, 4.5, 2.0, 0.1]))
    assert r_id["n_candidates"] == 2
    assert r_id["edge_case"] == "identical_candidate_scores"
    assert r_id["y_hat"].tolist() == [0, 1, 1, 0, 0]

    # Normal KMeans K=2 separation
    r_km = orthrus_detect_val_max_kmeans(val_scores, t_ids, np.array([1.0, 3.5, 3.6, 9.8, 10.2]))
    assert r_km["n_candidates"] == 4
    assert r_km["edge_case"] is None
    assert r_km["y_hat"].tolist() == [0, 0, 0, 1, 1]


def test_dual_track_calibrator_and_evaluation():
    rng = np.random.default_rng(0)
    n_val = 200
    val_raw = {
        "srcnode": rng.integers(0, 20, size=n_val, dtype=np.int64),
        "dstnode": rng.integers(20, 40, size=n_val, dtype=np.int64),
        "src_type": np.zeros(n_val, dtype=np.int16),
        "dst_type": np.ones(n_val, dtype=np.int16),
        "edge_type_index": rng.integers(0, 3, size=n_val, dtype=np.int16),
        "score_phase2": rng.uniform(0.1, 1.0, size=n_val).astype(np.float32),
        "loss_type": rng.uniform(0.05, 0.5, size=n_val).astype(np.float32),
        "loss_semantic": rng.uniform(0.05, 0.5, size=n_val).astype(np.float32),
    }
    bundle = fit_frozen_calibrator_track2(val_raw, field="score_phase2", min_triplet_samples=10, min_type_pair_samples=20)
    assert bundle["val_events"] == n_val

    n_test = 100
    test_raw = {
        "srcnode": np.concatenate([rng.integers(0, 20, size=n_test - 5), np.full(5, 99)]).astype(np.int64),
        "dstnode": rng.integers(20, 40, size=n_test, dtype=np.int64),
        "src_type": np.zeros(n_test, dtype=np.int16),
        "dst_type": np.ones(n_test, dtype=np.int16),
        "edge_type_index": np.zeros(n_test, dtype=np.int16),
        "score_phase2": np.concatenate([rng.uniform(0.1, 1.0, size=n_test - 5), np.full(5, 8.0)]).astype(np.float32),
        "loss_type": np.concatenate([rng.uniform(0.05, 0.5, size=n_test - 5), np.full(5, 4.0)]).astype(np.float32),
        "loss_semantic": np.concatenate([rng.uniform(0.05, 0.5, size=n_test - 5), np.full(5, 4.0)]).astype(np.float32),
        "fwd_rank": np.concatenate([np.ones(n_test - 5, dtype=np.int32), np.full(5, 50, dtype=np.int32)]),
        "bwd_rank": np.ones(n_test, dtype=np.int32),
    }
    node_types = np.zeros(105, dtype=np.int8)
    node_types[20:40] = 1
    metrics = evaluate_dual_track(
        dataset="THEIA_E3",
        val_raw=val_raw,
        test_raw=test_raw,
        gt_nodes={99},
        node_types=node_types,
        frozen_track1_thresholds={"score_phase2": {"node_mean": 1.0, "top5_mean": 1.0}},
        frozen_calibrator_bundle=bundle,
    )
    assert metrics["evidence_tier"] == "EXPLORATORY_POST_TEST_DIAGNOSTIC_ONLY"
    assert metrics["track1_orthrus_val_max_kmeans"]["score_phase2"]["node_mean"]["tp"] == 1
    assert metrics["track2_p0_calibrated"]["node_metrics"]["tp"] == 1


def test_phase2_1_unidirectional_label_smoothing_and_type_unweighted():
    torch.manual_seed(7)
    type_mask = torch.tensor(
        [
            [True, True, False, False, False, False],
            [False, False, True, True, False, False],
            [False, False, False, False, True, True],
        ],
        dtype=torch.bool,
    )
    head_smooth = BidirectionalSemanticHead(
        8, 4, type_mask, hidden_dim=16, rel_emb_dim=4, dropout=0.0,
        bidirectional=False, label_smoothing=0.05,
    )
    assert head_smooth.bwd_classifier is None
    assert head_smooth.bwd_net is None
    with pytest.raises(RuntimeError):
        head_smooth.backward_logits(torch.zeros(2, 8), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))

    # Matching unsmoothed head with identical fwd weights
    head_hard = BidirectionalSemanticHead(
        8, 4, type_mask, hidden_dim=16, rel_emb_dim=4, dropout=0.0,
        bidirectional=False, label_smoothing=0.0,
    )
    head_hard.load_state_dict(head_smooth.state_dict())

    h_s = torch.randn(4, 8, requires_grad=True)
    h_d = torch.randn(4, 8, requires_grad=True)
    rel = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    st = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    dt = torch.tensor([1, 2, 1, 0], dtype=torch.long)
    cs = torch.tensor([0, 1, 2, 4], dtype=torch.long)
    cd = torch.tensor([2, 4, 3, 1], dtype=torch.long)

    # Train mode applies masked label smoothing (finite, < 20, strictly differs from hard CE)
    head_smooth.train()
    head_hard.train()
    out_sm = head_smooth(h_s, h_d, rel, st, dt, cs, cd, inference=False)
    out_hd = head_hard(h_s, h_d, rel, st, dt, cs, cd, inference=False)
    assert torch.isfinite(out_sm["loss_fwd"]).all()
    assert float(out_sm["loss_fwd"].max()) < 20.0
    assert torch.allclose(out_sm["loss_semantic"], out_sm["loss_fwd"])
    assert torch.all(out_sm["loss_bwd"] == 0.0)
    assert not torch.allclose(out_sm["loss_fwd"], out_hd["loss_fwd"])

    # Backprop from unidirectional loss_semantic sends zero gradient into h_dst
    out_sm["loss_semantic"].mean().backward()
    assert h_s.grad is not None
    assert h_d.grad is None

    # Eval/inference mode disables label smoothing and returns exact unsmoothed surprisal
    head_smooth.eval()
    head_hard.eval()
    with torch.no_grad():
        ev_sm = head_smooth(h_s.detach(), h_d.detach(), rel, st, dt, cs, cd, inference=True)
        ev_hd = head_hard(h_s.detach(), h_d.detach(), rel, st, dt, cs, cd, inference=True)
        assert torch.allclose(ev_sm["loss_fwd"], ev_hd["loss_fwd"])
        assert torch.all(ev_sm["bwd_rank"] == 0)

    # Model-level check: triplet_weight_on_type=False keeps loss_type unweighted
    enc = SimpleNamespace(
        forward=lambda **kw: (torch.ones(4, 8) * 0.5, torch.ones(4, 8) * 0.25),
        reset_state=lambda: None,
    )
    # Use a real linear module so EdgeTypeDecoder works cleanly
    class DummyEnc(torch.nn.Module):
        def forward(self, edge_index, t, msg, x, full_data, inference=False, global_event_index=None, update_history=True):
            n = edge_index.size(1)
            return torch.full((n, 8), 0.3, requires_grad=not inference), torch.full((n, 8), -0.2, requires_grad=not inference)
        def reset_state(self):
            pass

    dec = EdgeTypeDecoder(8, 10, torch.nn.CrossEntropyLoss(), 0.0, 2, torch.nn.ReLU())
    weights = np.ones(90, dtype=np.float32)
    weights[triplet_id(0, 1, 1)] = 4.0
    weights[triplet_id(1, 2, 2)] = 0.5
    mdl = MSTCPhase2SemanticOrthrus(
        DummyEnc(), dec, head_hard, semantic_weight=0.25,
        triplet_weights=weights, triplet_weight_on_type=False,
    )
    batch = SimpleNamespace(
        src=torch.tensor([0, 1]),
        dst=torch.tensor([2, 3]),
        t=torch.tensor([10, 20]),
        src_type=torch.tensor([0, 1]),
        dst_type=torch.tensor([1, 2]),
        edge_type_index=torch.tensor([1, 2]),
        global_event_index=torch.tensor([0, 1]),
        node_features=torch.zeros((4, 10)),
        node_clusters=torch.tensor([0, 2, 3, 5]),
    )
    res_tr = mdl(batch, None, inference=False)
    with torch.no_grad():
        res_ev = mdl(batch, None, inference=True)
    w_t = torch.tensor([4.0, 0.5])
    expected_loss = res_ev["loss_type"].mean() + 0.25 * (w_t * res_ev["loss_fwd"]).sum() / w_t.sum()
    assert torch.isclose(res_tr["loss"], expected_loss, atol=1e-5)


def test_phase2_1_generic_normalization_and_attack_preservation():
    # URL generalization in subject cmdlines
    u1 = normalize_entity_text(0, "subject:/home/admin/Downloads/firefox/firefox /home/admin/Downloads/firefox/firefox http://www.nasa.ng/ -new-tab")
    u2 = normalize_entity_text(0, "subject:/home/admin/Downloads/firefox/firefox /home/admin/Downloads/firefox/firefox http://example.org/foo?x=1 -new-tab")
    u3 = normalize_entity_text(0, "subject:/home/admin/Downloads/firefox/firefox /home/admin/Downloads/firefox/firefox https://secure.site.org/path")
    u4 = normalize_entity_text(0, "subject:/usr/local/lib/firefox-54.0.1/firefox firefox www.snapfish.com www.uvm.edu")
    assert u1 == u2 and "url_http" in u1
    assert "url_https" in u3
    assert "url_web" in u4

    # Browser cache / safebrowsing / startupCache / temp PID collapse
    c1 = normalize_entity_text(1, "file:/home/admin/.cache/mozilla/firefox/pe11scpa.default/safebrowsing-updating/test-track-simple.pset")
    c2 = normalize_entity_text(1, "file:/home/admin/.cache/mozilla/firefox/xyz999.default/safebrowsing-updating/goog-phish.sbstore")
    assert c1 == c2 and "<CACHE>" in c1
    assert normalize_entity_text(1, "file:/var/cache/app/foo.cache") == normalize_entity_text(1, "file:/var/cache/app/bar.cache")
    g1 = normalize_entity_text(1, "file:/tmp/GeckoChildCrash525284.extra")
    g2 = normalize_entity_text(1, "file:/tmp/GeckoChildCrash534971.extra")
    assert g1 == g2
    assert normalize_entity_text(1, "file:/etc/ld.so.cache") == "file:/etc/ld.so.cache"

    # Same-IP loopback collapse preserving low service port vs distinct remote flow
    lb1 = normalize_entity_text(2, "netflow:128.55.12.110:56740->128.55.12.110:5901")
    lb2 = normalize_entity_text(2, "netflow:128.55.12.110:49100->128.55.12.110:5901")
    lb_ssh = normalize_entity_text(2, "netflow:128.55.12.110:49100->128.55.12.110:22")
    ext = normalize_entity_text(2, "netflow:128.55.12.110:40837->208.203.20.42:80")
    assert lb1 == lb2 and "ip_self_loopback" in lb1 and "port_5901" in lb1
    assert lb1 != lb_ssh and "port_22" in lb_ssh
    assert "ip_pub_208_203:port_80" in ext

    # Critical attack artifacts MUST remain completely uncollapsed
    for p in (
        "file:/etc/firefox/native-messaging-hosts/pass_mgr",
        "file:/etc/firefox/native-messaging-hosts/gtcache",
        "file:/home/admin/clean",
        "file:/home/admin/profile",
        "file:/run/shm/lc",
        "file:/var/log/mail",
    ):
        assert normalize_entity_text(1, p) == p


def test_phase2_1_orthrus_exact_topk_kmeans_and_z_fused():
    from detection.evaluation_utils import compute_kmeans_labels

    node_ids = np.arange(30, dtype=np.int64)
    scores = np.concatenate([np.linspace(0.1, 2.0, 25), np.array([5.0, 5.2, 12.0, 12.5, 13.0])])
    legacy_in = {int(n): {"score": float(s), "y_hat": 0} for n, s in zip(node_ids, scores)}
    legacy_out = compute_kmeans_labels(legacy_in, topk_K=20)
    legacy_alerts = sorted(n for n, d in legacy_out.items() if d["y_hat"] == 1)

    det = orthrus_detect_topk_kmeans(node_ids, scores, topk_K=20, random_state=0)
    our_alerts = sorted(int(n) for n in node_ids[det["y_hat"] == 1])
    assert our_alerts == legacy_alerts == [27, 28, 29]

    # VAL-only z_fused consistency
    v_lt = np.array([0.5, 1.0, 1.5], dtype=np.float64)
    v_lf = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    t_lt = np.array([2.0, 10.0], dtype=np.float64)
    t_lf = np.array([0.0, 100.0], dtype=np.float64)
    v_zf, t_zf, stats = compute_val_z_fused(v_lt, v_lf, t_lt, t_lf, alpha=0.25, clip_low=0.0, clip_high=10.0)
    assert np.isclose(stats["loss_type_mean"], 1.0)
    # Neg z_fwd clipped to 0.0; extreme z_fwd clipped to 10.0
    assert np.isclose(t_zf[0], (2.0 - 1.0) / stats["loss_type_std"])
    assert np.isclose(t_zf[1], (10.0 - 1.0) / stats["loss_type_std"] + 0.25 * 10.0)
    # Replaying frozen_stats matches identically even if different val_lt/val_lf passed
    _, t_zf2, _ = compute_val_z_fused(np.zeros(2), np.zeros(2), t_lt, t_lf, frozen_stats=stats)
    assert np.allclose(t_zf, t_zf2)

    # evaluate_dual_track integration with ExactKM20, node_max, z_fused & Top-20 forensics
    rng = np.random.default_rng(1)
    n_val, n_test = 100, 80
    val_raw = {
        "srcnode": rng.integers(0, 15, size=n_val, dtype=np.int64),
        "dstnode": rng.integers(15, 30, size=n_val, dtype=np.int64),
        "src_type": np.zeros(n_val, dtype=np.int16),
        "dst_type": np.ones(n_val, dtype=np.int16),
        "edge_type_index": rng.integers(0, 3, size=n_val, dtype=np.int16),
        "score_phase2": rng.uniform(0.1, 1.0, size=n_val).astype(np.float32),
        "loss_type": rng.uniform(0.1, 1.0, size=n_val).astype(np.float32),
        "loss_fwd": rng.uniform(0.1, 1.0, size=n_val).astype(np.float32),
    }
    bundle = fit_frozen_calibrator_track2(val_raw, field="score_phase2", min_triplet_samples=10, min_type_pair_samples=20)
    test_raw = {
        "srcnode": np.concatenate([rng.integers(0, 15, size=n_test - 4), np.full(4, 95)]).astype(np.int64),
        "dstnode": rng.integers(15, 30, size=n_test, dtype=np.int64),
        "src_type": np.zeros(n_test, dtype=np.int16),
        "dst_type": np.ones(n_test, dtype=np.int16),
        "edge_type_index": np.zeros(n_test, dtype=np.int16),
        "score_phase2": np.concatenate([rng.uniform(0.1, 1.0, size=n_test - 4), np.full(4, 9.0)]).astype(np.float32),
        "loss_type": np.concatenate([rng.uniform(0.1, 1.0, size=n_test - 4), np.full(4, 8.0)]).astype(np.float32),
        "loss_fwd": np.concatenate([rng.uniform(0.1, 1.0, size=n_test - 4), np.full(4, 5.0)]).astype(np.float32),
        "fwd_rank": np.ones(n_test, dtype=np.int32),
    }
    node_types = np.zeros(100, dtype=np.int8)
    node_types[15:30] = 1
    n2m = {i: f"node_{i}" for i in range(100)}
    metrics = evaluate_dual_track(
        dataset="THEIA_E3",
        val_raw=val_raw,
        test_raw=test_raw,
        gt_nodes={95, 96},
        node_types=node_types,
        frozen_track1_thresholds={},
        frozen_calibrator_bundle=bundle,
        nodeid2msg=n2m,
    )
    assert metrics["track1_orthrus_exact_kmeans_top20"]["z_fused"]["node_max"]["tp"] >= 1
    assert metrics["track1_orthrus_val_max_kmeans"]["z_fused"]["node_max"]["tp"] >= 1
    assert metrics["track1_orthrus_val_max_only"]["z_fused"]["node_max"]["tp"] >= 1
    assert len(metrics["forensics"]["top20_gap_forensics"]["z_fused"]["node_max"]["top20_nodes"]) <= 20


def test_phase2_2_type_label_smoothing_train_only_and_eval_exact_ce():
    """Phase 2.2: `type_label_smoothing=0.01` applies ONLY in training (`train()` & `inference=False`), while eval uses exact NLL."""
    import yaml

    cfg_path = Path(__file__).resolve().parent.parent / "config/experiments/mstc_phase2_2_v1.yml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["version"] == "mstc_phase2_2_v1"
    assert float(cfg["phase2_semantic"]["type_label_smoothing"]) == pytest.approx(0.01)

    class FixedEnc(torch.nn.Module):
        def forward(self, edge_index, t, msg, x, full_data, inference=False, global_event_index=None, update_history=True):
            n = edge_index.size(1)
            hs = torch.tensor([[0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, -0.1]] * n, dtype=torch.float32)
            hd = torch.tensor([[-0.3, 0.6, 0.2, -0.4, 0.5, -0.1, 0.3, 0.2]] * n, dtype=torch.float32)
            if not inference:
                hs.requires_grad_(True)
                hd.requires_grad_(True)
            return hs, hd

        def reset_state(self):
            pass

    dec = EdgeTypeDecoder(8, 10, torch.nn.CrossEntropyLoss(), 0.0, 2, torch.nn.ReLU())
    type_mask = torch.zeros(3, 6, dtype=torch.bool)
    type_mask[0, :2] = True
    type_mask[1, 2:4] = True
    type_mask[2, 4:6] = True
    sem_head = BidirectionalSemanticHead(
        8, 10, type_mask, hidden_dim=16, rel_emb_dim=4, dropout=0.0,
        bidirectional=False, label_smoothing=0.0,
    )
    mdl_smooth = MSTCPhase2SemanticOrthrus(
        FixedEnc(), dec, sem_head, semantic_weight=0.25,
        triplet_weight_on_type=False, type_label_smoothing=0.01,
    )
    mdl_exact = MSTCPhase2SemanticOrthrus(
        FixedEnc(), dec, sem_head, semantic_weight=0.25,
        triplet_weight_on_type=False, type_label_smoothing=0.0,
    )

    batch = SimpleNamespace(
        src=torch.tensor([0, 1]),
        dst=torch.tensor([2, 3]),
        t=torch.tensor([10, 20]),
        src_type=torch.tensor([0, 1]),
        dst_type=torch.tensor([1, 2]),
        edge_type_index=torch.tensor([1, 2]),
        global_event_index=torch.tensor([0, 1]),
        node_features=torch.zeros((4, 10)),
        node_clusters=torch.tensor([0, 2, 3, 5]),
    )

    # Training mode (`inference=False`): smoothed CE differs from unsmoothed exact CE
    mdl_smooth.train()
    mdl_exact.train()
    tr_sm = mdl_smooth(batch, None, inference=False)
    tr_ex = mdl_exact(batch, None, inference=False)
    assert not torch.isclose(tr_sm["loss_type"], tr_ex["loss_type"], atol=1e-6)

    # Eval / frozen VAL & TEST mode: exact NLL (-log p), identical to type_label_smoothing=0.0
    mdl_smooth.eval()
    mdl_exact.eval()
    with torch.no_grad():
        ev_sm_inf = mdl_smooth(batch, None, inference=True)
        ev_ex_inf = mdl_exact(batch, None, inference=True)
        ev_sm_noinf = mdl_smooth(batch, None, inference=False)
        assert torch.allclose(ev_sm_inf["loss_type"], ev_ex_inf["loss_type"])
        assert torch.allclose(ev_sm_noinf["loss_type"], ev_ex_inf["loss_type"].mean())


def test_paper_w2v_full_attributes_scope_isolation_no_test_in_gnn_kmeans_val(tmp_path: Path):
    """Protocol 2: `w2v_corpus_scope='full_attributes'` embeds TEST tokens in static W2V ONLY, while KMeans/GNN/VAL never read TEST."""
    import yaml
    from gensim.models import Word2Vec

    root = Path(__file__).resolve().parent.parent
    cfg_p1 = yaml.safe_load((root / "config/experiments/mstc_phase2_2_v1.yml").read_text(encoding="utf-8"))
    cfg_p2 = yaml.safe_load((root / "config/experiments/mstc_phase2_2_paper_w2v.yml").read_text(encoding="utf-8"))
    assert cfg_p2["version"] == "mstc_phase2_2_paper_w2v"
    assert cfg_p2["phase2_semantic"]["w2v_corpus_scope"] == "full_attributes"
    assert cfg_p1["detection"] == cfg_p2["detection"]
    p2_sem_no_scope = {k: v for k, v in cfg_p2["phase2_semantic"].items() if k != "w2v_corpus_scope"}
    assert cfg_p1["phase2_semantic"] == p2_sem_no_scope

    from mstc.semantic_normalization import build_or_load_phase2_cache

    compact, n2m = _synthetic_graph()
    n2m = dict(n2m)
    n2m[6] = "file:/opt/custom/crashreporter_unique_xyz"

    mf_tr = build_or_load_phase2_cache(
        "THEIA_E3",
        tmp_path / "c_train",
        emb_dim=16,
        seed=0,
        w2v_epochs=5,
        w2v_corpus_scope="train_only",
        compact_override=compact,
        nodeid2msg_override=n2m,
    )
    mf_full = build_or_load_phase2_cache(
        "THEIA_E3",
        tmp_path / "c_full",
        emb_dim=16,
        seed=0,
        w2v_epochs=5,
        w2v_corpus_scope="full_attributes",
        compact_override=compact,
        nodeid2msg_override=n2m,
    )
    assert mf_tr["w2v_corpus_scope"] == "train_only"
    assert mf_full["w2v_corpus_scope"] == "full_attributes"

    wv_tr = Word2Vec.load(str(Path(mf_tr["cache_dir"]) / "word2vec.model")).wv
    wv_full = Word2Vec.load(str(Path(mf_full["cache_dir"]) / "word2vec.model")).wv
    assert "base_crashreporter_unique_xyz" not in wv_tr
    assert "base_crashreporter_unique_xyz" in wv_full

    # Remove `compact_test.npz` completely and verify clustering + VAL iteration never touch TEST
    cdir = Path(mf_full["cache_dir"])
    (cdir / "compact_test.npz").unlink()
    with np.load(cdir / "compact_train.npz") as tr:
        train_nodes = np.unique(np.concatenate((tr["src"], tr["dst"])))
    feats = np.load(cdir / "node_features.npy")
    nts = np.load(cdir / "node_types.npy")
    clusterer = SemanticPrototypeClusterer(
        clusters_per_type={0: 2, 1: 2, 2: 2}, batch_size=32, random_state=0
    ).fit(train_nodes, feats, nts)
    clusters = clusterer.assign(feats, nts)

    hist = Phase2FastHistory(cdir, clusters, torch.device("cpu"))
    assert not hist.test_opened
    val_batches = list(hist.batches("val", batch_size=4, allow_test=False))
    assert len(val_batches) >= 1
    assert not hist.test_opened

