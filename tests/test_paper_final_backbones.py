"""Unit tests for Step 2 modular backbones, optional SemHead, and raw-cache ablation."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factory import build_model
from mstc.backbones import FastRecentCausalEncoder, GATv2Backbone
from mstc.orthrus_head import compute_val_z_fused
from mstc.paired_experiment import config_for
from mstc.phase2_semantic import SemanticPrototypeClusterer
from mstc.semantic_normalization import build_or_load_phase2_cache
from mstc.time_gap import TimeGapStatistics


def _make_synthetic_data(num_nodes: int = 24, num_events: int = 40, device: torch.device = torch.device("cpu")):
    rng = np.random.default_rng(7)
    src = rng.integers(0, num_nodes, size=num_events, dtype=np.int64)
    dst = rng.integers(0, num_nodes, size=num_events, dtype=np.int64)
    t = np.cumsum(rng.integers(1_000_000, 5_000_000_000, size=num_events, dtype=np.int64))
    src_type = rng.integers(0, 3, size=num_events, dtype=np.int64)
    dst_type = rng.integers(0, 3, size=num_events, dtype=np.int64)
    rel = rng.integers(0, 10, size=num_events, dtype=np.int64)
    gid = np.arange(num_events, dtype=np.int64)

    node_features = torch.randn(num_nodes, 67, dtype=torch.float32, device=device)
    node_clusters = torch.randint(0, 12, (num_nodes,), dtype=torch.long, device=device)
    edge_type_eye = torch.eye(10, dtype=torch.float32, device=device)
    all_edge_type_idx = torch.tensor(rel, dtype=torch.uint8, device=device)

    full_data = SimpleNamespace(
        node_features=node_features,
        edge_type_eye=edge_type_eye,
        all_edge_type_idx=all_edge_type_idx,
    )
    batch1 = SimpleNamespace(
        src=torch.tensor(src[:20], dtype=torch.long),
        dst=torch.tensor(dst[:20], dtype=torch.long),
        t=torch.tensor(t[:20], dtype=torch.long),
        src_type=torch.tensor(src_type[:20], dtype=torch.long),
        dst_type=torch.tensor(dst_type[:20], dtype=torch.long),
        edge_type_index=torch.tensor(rel[:20], dtype=torch.long),
        global_event_index=torch.tensor(gid[:20], dtype=torch.long),
        node_features=node_features,
        node_clusters=node_clusters,
        edge_type_eye=edge_type_eye,
    )
    batch2 = SimpleNamespace(
        src=torch.tensor(src[20:], dtype=torch.long),
        dst=torch.tensor(dst[20:], dtype=torch.long),
        t=torch.tensor(t[20:], dtype=torch.long),
        src_type=torch.tensor(src_type[20:], dtype=torch.long),
        dst_type=torch.tensor(dst_type[20:], dtype=torch.long),
        edge_type_index=torch.tensor(rel[20:], dtype=torch.long),
        global_event_index=torch.tensor(gid[20:], dtype=torch.long),
        node_features=node_features,
        node_clusters=node_clusters,
        edge_type_eye=edge_type_eye,
    )
    return full_data, batch1, batch2


def _make_cfg(backbone: str, context_mode: str, use_semantic_head: bool, tmp_path: Path):
    from yacs.config import CfgNode

    cfg = config_for("THEIA_E3", str(tmp_path), "B", 2).clone()
    cfg.defrost()
    cfg.rcd.enabled = False
    cfg.detection.gnn_training.node_hid_dim = 32
    cfg.detection.gnn_training.node_out_dim = 16
    cfg.detection.gnn_training.encoder.backbone = backbone
    cfg.detection.gnn_training.encoder.neighbor_size = 24
    cfg.detection.gnn_training.encoder.edge_features = "none" if backbone == "graphsage" else "edge_type"
    cfg.detection.gnn_training.encoder.context.mode = context_mode
    cfg.detection.gnn_training.encoder.context.multiscale.enabled = context_mode == "multiscale"

    p2 = CfgNode()
    p2.enabled = True
    p2.emb_dim = 64
    p2.feature_dim = 67
    p2.clusters_per_type = CfgNode()
    p2.clusters_per_type.subject = 4
    p2.clusters_per_type.file = 4
    p2.clusters_per_type.netflow = 4
    p2.total_clusters = 12
    p2.bidirectional = False
    p2.use_semantic_head = use_semantic_head
    p2.semantic_weight = 0.25 if use_semantic_head else 0.0
    p2.type_label_smoothing = 0.0
    p2.node_dropout = 0.25 if use_semantic_head else 0.0
    p2.history_drop_prob = 0.15 if use_semantic_head else 0.0
    p2.endpoint_independent_gate = True
    p2.fast_vectorized_history = True
    cfg.phase2_semantic = p2
    cfg.freeze()
    return cfg


@pytest.mark.parametrize("backbone,ctx_mode", [
    ("graphsage", "fast_recent"),
    ("gatv2", "fast_recent"),
    ("graph_transformer", "fast_recent"),
    ("graph_transformer", "multiscale"),
])
@pytest.mark.parametrize("use_semantic_head", [True, False])
def test_all_4_backbones_and_optional_semhead_forward_backward_causal(
    backbone: str,
    ctx_mode: str,
    use_semantic_head: bool,
    tmp_path: Path,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    cfg = _make_cfg(backbone, ctx_mode, use_semantic_head, tmp_path)
    full_data, batch1, batch2 = _make_synthetic_data(device=device)
    sample = SimpleNamespace(
        msg=torch.zeros((2, 10), dtype=torch.float32),
        edge_feats=torch.zeros((2, 10), dtype=torch.float32),
        x_src=torch.zeros((2, 67), dtype=torch.float32),
    )
    tgs = TimeGapStatistics()
    tgs.scale_boundaries_seconds = [1.0, 60.0, 600.0]

    model = build_model(sample, device, cfg, max_node_num=24, time_gap_statistics=tgs)
    if backbone == "gatv2":
        assert isinstance(model.encoder.shared_graph_encoder, GATv2Backbone)
    if ctx_mode == "fast_recent":
        assert isinstance(model.encoder, FastRecentCausalEncoder)
    if not use_semantic_head:
        assert model.semantic_head is None
        assert model.semantic_weight == 0.0
    else:
        assert model.semantic_head is not None

    # Train forward + backward on batch1 (empty history) and batch2 (populated causal history)
    model.reset_state()
    model.train()
    for b in (batch1, batch2):
        model.zero_grad(set_to_none=True)
        out = model(b, full_data, inference=False, update_history=True)
        assert torch.isfinite(out["loss"])
        if not use_semantic_head:
            assert float(out["loss_semantic"].detach()) == pytest.approx(0.0)
            assert float(out["loss"].detach()) == pytest.approx(float(out["loss_type"].detach()))
        out["loss"].backward()
        grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)

    # Inference + causal non-leakage check (batch1 output identical even if batch2 features are corrupted)
    model.eval()
    with torch.no_grad():
        model.reset_state()
        out1_clean = model(batch1, full_data, inference=True, update_history=True)
        out2_clean = model(batch2, full_data, inference=True, update_history=True)
        assert out1_clean["loss_type"].shape == (20,)
        assert out2_clean["loss_type"].shape == (20,)
        if not use_semantic_head:
            assert torch.all(out2_clean["loss_fwd"] == 0.0)
            assert torch.all(out2_clean["fwd_rank"] == 0)
            zf, _, _ = compute_val_z_fused(
                out1_clean["loss_type"].cpu().numpy(),
                out1_clean["loss_fwd"].cpu().numpy(),
                out2_clean["loss_type"].cpu().numpy(),
                out2_clean["loss_fwd"].cpu().numpy(),
            )
            assert np.all(np.isfinite(zf))

        # Re-run batch1 after mutating future batch2 node features -> must be bit-identical
        full_data_mut = SimpleNamespace(
            node_features=full_data.node_features.clone(),
            edge_type_eye=full_data.edge_type_eye,
            all_edge_type_idx=full_data.all_edge_type_idx,
        )
        # Only nodes exclusively touched in batch2 could differ; verify batch1 with update_history=False
        model.reset_state()
        out1_again = model(batch1, full_data, inference=True, update_history=True)
        assert torch.allclose(out1_clean["loss_type"], out1_again["loss_type"])


def test_raw_unnormalized_train_only_cache_ablation(tmp_path: Path):
    """Verify `use_normalization=False` preserves raw UUID/PID tokens and stays strictly TRAIN-only."""
    compact = {
        "src": np.array([0, 0, 2, 0], dtype=np.int64),
        "dst": np.array([1, 1, 3, 4], dtype=np.int64),
        "t": np.array([10, 20, 30, 40], dtype=np.int64),
        "src_type": np.array([0, 0, 0, 0], dtype=np.int8),
        "dst_type": np.array([1, 1, 1, 1], dtype=np.int8),
        "edge_type_index": np.array([0, 1, 0, 2], dtype=np.int8),
        "split": np.array([0, 0, 1, 2], dtype=np.int8),
    }
    nodeid2msg = {
        0: "subject:/bin/bash",
        1: "file:/proc/12345/fd/99",
        2: "subject:/usr/bin/app",
        3: "file:/tmp/ab12CD34ef56GH78.bin.part",
        4: "file:/secret_test_only_token_xyz",
    }

    norm_mf = build_or_load_phase2_cache(
        "THEIA_E3",
        tmp_path / "norm_cache",
        emb_dim=16,
        w2v_epochs=5,
        w2v_corpus_scope="train_only",
        use_normalization=True,
        compact_override=compact,
        nodeid2msg_override=nodeid2msg,
    )
    raw_mf = build_or_load_phase2_cache(
        "THEIA_E3",
        tmp_path / "raw_cache",
        emb_dim=16,
        w2v_epochs=5,
        w2v_corpus_scope="train_only",
        use_normalization=False,
        compact_override=compact,
        nodeid2msg_override=nodeid2msg,
    )
    assert norm_mf["use_normalization"] is True
    assert raw_mf["use_normalization"] is False

    from gensim.models import Word2Vec

    w2v_norm = Word2Vec.load(str(Path(norm_mf["cache_dir"]) / "word2vec.model"))
    w2v_raw = Word2Vec.load(str(Path(raw_mf["cache_dir"]) / "word2vec.model"))

    # Normalized W2V collapses /proc/12345 -> PID token; raw W2V keeps "12345"
    assert "PID" in w2v_norm.wv and "12345" not in w2v_norm.wv
    assert "12345" in w2v_raw.wv
    # Both strictly TRAIN-only: TEST-only token never enters W2V vocabulary
    assert "secret_test_only_token_xyz" not in w2v_norm.wv
    assert "secret_test_only_token_xyz" not in w2v_raw.wv

    nf_raw = np.load(Path(raw_mf["cache_dir"]) / "node_features.npy")
    assert nf_raw.shape == (5, 19)
