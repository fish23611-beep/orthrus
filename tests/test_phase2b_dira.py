"""CPU Unit Tests for Phase 2B Direction A:
Residual-LN + Biased Linear EdgeTypeDecoder + Static-KL (0.10) + Mild Head L2 (1e-3) + Monotonic C1f-max.

Covers all 5 mandatory pre-GPU verification contracts plus causality & config integrity:
  1. Optimizer parameter-group audit: final_linear.weight (1e-3), head bias & all LayerNorm w/b (0.0),
     remaining trainable params (1e-5); every requires_grad=True param assigned once, no dup, no miss.
  2. asym_mask boundary verification: exhaustive truth table + encoder integration, verifying
     (no-history + history_drop) and any-endpoint feat_drop are strictly False.
  3. Static-KL teacher path under torch.no_grad(): builds no autograd graph, backpropagates zero
     gradients through teacher, switches Dropout/BatchNorm to eval() during teacher forward without
     mutating BN running stats or adding dropout noise, strictly restores training modes (even on error),
     returns scalar 0 on empty asym_mask, and disables Static-KL in eval/inference.
  4. C1f-max monotonic gate: stays monotonically >= 1.05 * val_win1h_top2 when val_comp_max_peak <
     val_win1h_top2, equals 1.05 * val_win1h_top2 when 0 VAL components, and rises to
     1.05 * val_comp_max_peak when val_comp_max_peak > val_win1h_top2.
  5. Independent evaluation subprocess isolation: run_all runs train in subprocess #1 (exits before eval)
     and evaluate in fresh Python interpreter subprocess #2 with deterministic_algorithms=False,
     train_pid != eval_pid, eval_start_time >= train_end_time, and dual-gate replay output.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as orthrus_cfg

_gt_dir = "./Ground_Truth/darpa/"
if Path(_gt_dir).is_dir():
    orthrus_cfg.ROOT_GROUND_TRUTH_DIR = _gt_dir

from decoders import EdgeTypeDecoder
from encoders import GraphTransformer
from model import MSTCPhase2SemanticOrthrus
from mstc.co_anomaly_head import CoAnomalyDetector
from mstc.history_store import HistoryStore
from mstc.multiscale_encoder import MultiScaleOrthrusEncoder, compute_static_kl_asym_mask
from mstc.multiscale_sampler import MultiScaleNeighborLoader
from mstc.phase2_semantic import BidirectionalSemanticHead, Phase2FastHistory, SemanticPrototypeClusterer

_dira_spec = importlib.util.spec_from_file_location("run_phase2b_dira_mod", ROOT / "scripts/run_phase2b_dira.py")
assert _dira_spec is not None and _dira_spec.loader is not None
dira_mod = importlib.util.module_from_spec(_dira_spec)
_dira_spec.loader.exec_module(dira_mod)


def _make_synthetic_encoder(
    *,
    num_nodes: int = 32,
    in_dim: int = 67,
    temporal_dim: int = 32,
    node_out_dim: int = 64,
    edge_dim: int = 10,
    node_dropout: float = 0.10,
    history_drop_prob: float = 0.20,
    residual_ln_align: bool = True,
) -> MultiScaleOrthrusEncoder:
    torch.manual_seed(0)
    gt = GraphTransformer(
        in_dim=temporal_dim,
        hid_dim=32,
        out_dim=node_out_dim,
        edge_dim=edge_dim,
        dropout=0.0,
        activation=nn.ReLU(),
        num_heads=4,
    )
    store = HistoryStore(num_nodes=num_nodes, candidate_capacity=32, device="cpu")
    loader = MultiScaleNeighborLoader(
        history_store=store,
        tau_short_ns=10_000_000_000,
        tau_medium_ns=600_000_000_000,
        short_budget=8,
        medium_budget=8,
        long_budget=8,
    )
    return MultiScaleOrthrusEncoder(
        shared_graph_encoder=gt,
        neighbor_loader=loader,
        in_dim=in_dim,
        temporal_dim=temporal_dim,
        node_out_dim=node_out_dim,
        use_node_feats_in_gnn=True,
        edge_features=("edge_type",),
        device="cpu",
        gate_hidden_dim=32,
        use_scale_embedding=True,
        fusion="gated",
        node_dropout=node_dropout,
        history_drop_prob=history_drop_prob,
        endpoint_independent_gate=True,
        fast_vectorized_history=True,
        residual_ln_align=residual_ln_align,
    )


def _make_synthetic_model(
    *,
    dropout: float = 0.0,
    static_kl_weight: float = 0.10,
    node_dropout: float = 0.10,
    history_drop_prob: float = 0.20,
) -> MSTCPhase2SemanticOrthrus:
    enc = _make_synthetic_encoder(
        node_dropout=node_dropout,
        history_drop_prob=history_drop_prob,
        residual_ln_align=True,
    )
    def ce(x, y, inference=False, **kwargs):
        return F.cross_entropy(x, y, reduction="none" if inference else "mean")

    dec = EdgeTypeDecoder(
        in_dim=64,
        num_edge_types=10,
        loss_fn=ce,
        dropout=dropout,
        num_layers=2,
        activation=nn.ReLU(),
    )
    mask = torch.zeros((3, 12), dtype=torch.bool)
    mask[0, 0:4] = True
    mask[1, 4:8] = True
    mask[2, 8:12] = True
    sem_head = BidirectionalSemanticHead(
        node_out_dim=64,
        num_edge_types=10,
        type_cluster_mask=mask,
        hidden_dim=32,
        rel_emb_dim=16,
        dropout=0.1,
        bidirectional=False,
        label_smoothing=0.05,
    )
    return MSTCPhase2SemanticOrthrus(
        encoder=enc,
        edge_decoder=dec,
        semantic_head=sem_head,
        semantic_weight=0.25,
        triplet_weight_on_type=False,
        type_label_smoothing=0.0,
        static_kl_weight=static_kl_weight,
    )


def _make_fake_full_data(num_nodes: int = 32, num_events: int = 64, in_dim: int = 67):
    torch.manual_seed(7)
    return SimpleNamespace(
        node_features=torch.randn(num_nodes, in_dim),
        all_edge_type_idx=torch.randint(0, 10, (num_events,), dtype=torch.uint8),
        edge_type_eye=torch.eye(10, dtype=torch.float32),
    )


def test_1_optimizer_param_groups_audit():
    """(1) Optimizer parameter groups cleanly partition all requires_grad=True params with exact WD."""
    model = _make_synthetic_model()
    # Freeze one unrelated parameter to confirm requires_grad=False params are excluded cleanly
    model.semantic_head.fwd_rel_emb.weight.requires_grad_(False)

    opt, audit = dira_mod.build_dira_optimizer_and_audit(
        model, lr=1e-4, classifier_weight_decay=1e-3, default_weight_decay=1e-5
    )
    assert isinstance(opt, torch.optim.AdamW)
    assert audit["passed"] is True
    assert audit["duplicate_count"] == 0
    assert audit["missing_count"] == 0
    assert audit["assigned_tensors"] == audit["total_trainable_tensors"]
    assert audit["assigned_elements"] == audit["total_trainable_elements"]

    by_name = {g["name"]: g for g in audit["groups"]}
    # Group 1: ONLY final_linear.weight -> wd=1e-3
    assert by_name["final_linear_weight"]["weight_decay"] == pytest.approx(1e-3)
    assert by_name["final_linear_weight"]["param_names"] == ["edge_decoder.lin_seq.3.weight"]
    assert by_name["final_linear_weight"]["num_elements"] == 128 * 10

    # Group 2: final_linear.bias + all 4 LayerNorm weight/bias (8 tensors) = 9 tensors -> wd=0.0
    assert by_name["no_decay_head_bias_and_ln"]["weight_decay"] == 0.0
    expected_no_decay = {
        "edge_decoder.lin_seq.3.bias",
        "encoder.ln_static_src.weight",
        "encoder.ln_static_src.bias",
        "encoder.ln_static_dst.weight",
        "encoder.ln_static_dst.bias",
        "encoder.ln_hist.weight",
        "encoder.ln_hist.bias",
        "encoder.ln_out.weight",
        "encoder.ln_out.bias",
    }
    assert set(by_name["no_decay_head_bias_and_ln"]["param_names"]) == expected_no_decay

    # Group 3: all remaining trainable params -> wd=1e-5
    assert by_name["rest"]["weight_decay"] == pytest.approx(1e-5)
    assert "semantic_head.fwd_rel_emb.weight" not in by_name["rest"]["param_names"]
    assert "edge_decoder.lin_src.weight" in by_name["rest"]["param_names"]
    assert "edge_decoder.lin_seq.0.weight" in by_name["rest"]["param_names"]

    # Negative check: corrupting a group's WD or duplicating a param MUST fail audit
    bad_opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    with pytest.raises(AssertionError):
        dira_mod.audit_optimizer_param_groups(model, bad_opt)


def test_2_asym_mask_boundary_cases():
    """(2) Exhaustive truth-table & encoder check for Static-KL asym_mask."""
    rows = []
    expected = []
    for hs in (False, True):
        for hd in (False, True):
            for hds in (False, True):
                for hdd in (False, True):
                    for fds in (False, True):
                        for fdd in (False, True):
                            rows.append((hs, hd, hds, hdd, fds, fdd))
                            eff_s = hs and (not hds)
                            eff_d = hd and (not hdd)
                            clean = (not fds) and (not fdd)
                            expected.append((eff_s ^ eff_d) and clean)

    t = torch.tensor(rows, dtype=torch.bool)
    got = compute_static_kl_asym_mask(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5])
    exp_t = torch.tensor(expected, dtype=torch.bool)
    assert torch.equal(got, exp_t)

    # Explicit mandatory boundary assertions:
    # (a) no history + history_drop -> False
    assert bool(
        compute_static_kl_asym_mask(
            torch.tensor([False]), torch.tensor([False]),
            torch.tensor([True]), torch.tensor([False]),
            torch.tensor([False]), torch.tensor([False]),
        ).item()
    ) is False
    # (b) src has history, dst does not, src hits history_drop -> BOTH effectively static -> False
    assert bool(
        compute_static_kl_asym_mask(
            torch.tensor([True]), torch.tensor([False]),
            torch.tensor([True]), torch.tensor([False]),
            torch.tensor([False]), torch.tensor([False]),
        ).item()
    ) is False
    # (c) asymmetric effective history, but src OR dst hits feat_drop -> False
    assert bool(
        compute_static_kl_asym_mask(
            torch.tensor([True, True]), torch.tensor([False, False]),
            torch.tensor([False, False]), torch.tensor([False, False]),
            torch.tensor([True, False]), torch.tensor([False, True]),
        ).any().item()
    ) is False
    # (d) both have history, exactly one hits history_drop, clean_static -> True
    assert bool(
        compute_static_kl_asym_mask(
            torch.tensor([True]), torch.tensor([True]),
            torch.tensor([True]), torch.tensor([False]),
            torch.tensor([False]), torch.tensor([False]),
        ).item()
    ) is True

    # End-to-end check inside MultiScaleOrthrusEncoder._forward_phase2
    enc = _make_synthetic_encoder(node_dropout=0.0, history_drop_prob=0.0)
    full = _make_fake_full_data()
    # Populate history ONLY for node 5 (warm), leaving node 20 cold
    enc.commit_history(
        torch.tensor([[1, 2], [5, 5]], dtype=torch.long),
        torch.tensor([10, 20], dtype=torch.long) * 1_000_000_000,
        torch.tensor([0, 1], dtype=torch.long),
    )
    # Edges: (20->5 asym), (20->21 both cold), (5->5 both warm), (5->22 asym)
    q_e = torch.tensor([[20, 20, 5, 5], [5, 21, 5, 22]], dtype=torch.long)
    q_t = torch.tensor([100, 101, 102, 103], dtype=torch.long) * 1_000_000_000
    q_g = torch.tensor([2, 3, 4, 5], dtype=torch.long)

    enc.train()
    enc(q_e, q_t, None, (full.node_features, full.node_features), full, inference=False, global_event_index=q_g, update_history=False)
    assert enc.last_static_aux is not None
    assert enc.last_static_aux["asym_mask"].tolist() == [True, False, False, True]

    # Now force node_dropout=1.0 -> ALL endpoints hit feat_drop -> asym_mask MUST be all False!
    enc.node_dropout = 1.0
    enc(q_e, q_t, None, (full.node_features, full.node_features), full, inference=False, global_event_index=q_g, update_history=False)
    assert enc.last_static_aux["asym_mask"].tolist() == [False, False, False, False]

    # Now force history_drop_prob=1.0, node_dropout=0.0 -> all effective history dropped -> all False!
    enc.node_dropout = 0.0
    enc.history_drop_prob = 1.0
    enc(q_e, q_t, None, (full.node_features, full.node_features), full, inference=False, global_event_index=q_g, update_history=False)
    assert enc.last_static_aux["asym_mask"].tolist() == [False, False, False, False]


def test_3_static_kl_teacher_no_grad_and_dropout_bn_mode_restore():
    """(3) Static-KL teacher runs in no_grad + eval() for Dropout/BN, builds no graph, restores mode."""
    model = _make_synthetic_model(dropout=0.5, static_kl_weight=0.10)
    # Inject a BatchNorm1d inside edge_decoder.lin_seq to verify BN eval switching & frozen running stats
    old_seq = list(model.edge_decoder.lin_seq)
    bn = nn.BatchNorm1d(128)
    model.edge_decoder.lin_seq = nn.Sequential(old_seq[0], bn, old_seq[1], old_seq[2], old_seq[3])
    model.train()

    assert model.edge_decoder.has_dropout_or_batchnorm() is True
    assert model.edge_decoder.training is True
    assert bn.training is True

    # Hook to observe training mode & grad status INSIDE teacher forward
    observed_modes: list[tuple[bool, bool, bool]] = []
    def _bn_hook(mod, inp, out):
        observed_modes.append((mod.training, torch.is_grad_enabled(), out.requires_grad))

    handle = bn.register_forward_hook(_bn_hook)
    rm_before = bn.running_mean.clone()
    rv_before = bn.running_var.clone()
    nbt_before = int(bn.num_batches_tracked.item())

    cur_s = torch.randn(8, 64, requires_grad=True)
    cur_d = torch.randn(8, 64, requires_grad=True)
    asym_mask = torch.tensor([True, False, True, True, False, False, True, False])
    logits_student = torch.randn(8, 10, requires_grad=True)

    # Repeat with different RNG seeds to verify zero dropout stochasticity in teacher!
    torch.manual_seed(111)
    loss1 = model.compute_static_kl_loss(logits_student, cur_s, cur_d, asym_mask)
    torch.manual_seed(999)
    loss2 = model.compute_static_kl_loss(logits_student, cur_s, cur_d, asym_mask)
    handle.remove()

    assert torch.allclose(loss1, loss2, atol=0.0), "Teacher forward had dropout stochasticity!"
    assert float(loss1.item()) >= 0.0 and torch.isfinite(loss1)
    assert len(observed_modes) == 2
    for is_train, grad_enabled, out_req_grad in observed_modes:
        assert is_train is False, "BatchNorm/Dropout was NOT switched to eval() during teacher forward!"
        assert grad_enabled is False, "Teacher forward was NOT inside torch.no_grad()!"
        assert out_req_grad is False, "Teacher forward built an autograd graph!"

    # BN running stats untouched, training mode strictly restored
    assert torch.equal(bn.running_mean, rm_before)
    assert torch.equal(bn.running_var, rv_before)
    assert int(bn.num_batches_tracked.item()) == nbt_before
    assert model.edge_decoder.training is True
    assert bn.training is True
    for m in model.edge_decoder.modules():
        assert m.training is True

    # Backward through loss1: ONLY logits_student receives gradients; ZERO gradients through teacher!
    model.zero_grad(set_to_none=True)
    loss1.backward()
    assert logits_student.grad is not None and logits_student.grad[asym_mask].abs().sum().item() > 0.0
    assert logits_student.grad[~asym_mask].abs().sum().item() == 0.0
    assert cur_s.grad is None, "Teacher leaked gradient into cur_s!"
    assert cur_d.grad is None, "Teacher leaked gradient into cur_d!"
    for name, p in model.named_parameters():
        assert p.grad is None, f"Teacher leaked gradient into model parameter {name}!"

    # Empty asym_mask returns same-device scalar zero with no NaN
    empty_mask = torch.zeros(8, dtype=torch.bool)
    z_loss = model.compute_static_kl_loss(logits_student.detach(), cur_s, cur_d, empty_mask)
    assert z_loss.ndim == 0 and float(z_loss.item()) == 0.0 and z_loss.device == logits_student.device

    # Verify exception inside teacher still strictly restores training mode
    def _boom_hook(mod, inp, out):
        raise RuntimeError("injected failure")
    h_boom = bn.register_forward_hook(_boom_hook)
    with pytest.raises(RuntimeError, match="injected failure"):
        model.compute_static_kl_loss(logits_student.detach(), cur_s, cur_d, asym_mask)
    h_boom.remove()
    assert model.edge_decoder.training is True and bn.training is True

    # Verify eval()/inference disables Static-KL completely
    model2 = _make_synthetic_model(dropout=0.0, static_kl_weight=0.10)
    full = _make_fake_full_data()
    model2.encoder.commit_history(
        torch.tensor([[1, 2], [5, 5]], dtype=torch.long),
        torch.tensor([10, 20], dtype=torch.long) * 1_000_000_000,
        torch.tensor([0, 1], dtype=torch.long),
    )
    batch = SimpleNamespace(
        src=torch.tensor([20, 5], dtype=torch.long),
        dst=torch.tensor([5, 21], dtype=torch.long),
        t=torch.tensor([100, 101], dtype=torch.long) * 1_000_000_000,
        src_type=torch.tensor([0, 0], dtype=torch.long),
        dst_type=torch.tensor([1, 1], dtype=torch.long),
        edge_type_index=torch.tensor([1, 2], dtype=torch.long),
        global_event_index=torch.tensor([2, 3], dtype=torch.long),
        node_features=full.node_features,
        node_clusters=torch.zeros(32, dtype=torch.long),
    )
    model2.eval()
    out_eval = model2(batch, full, inference=True, update_history=False)
    assert float(out_eval["loss_cons"].item()) == 0.0
    assert int(out_eval["asym_mask_count"].item()) == 0


def test_4_c1f_max_monotonic_gate():
    """(4) C1f-max stays monotonically >= 1.05 * val_win1h_top2 even when VAL has a weak component."""
    node_types = np.zeros(120, dtype=np.int8)
    node_tpls = {i: f"subject:/bin/p{i}" for i in range(120)}
    hr = 3600 * 1_000_000_000

    # Base VAL: 40 low edges (0.5) + 3 isolated spikes across 3 hours: 14.0, 6.725 (win1h_top2), 5.0
    val_src_base = np.array([10 + i for i in range(40)] + [1, 2, 3], dtype=np.int64)
    val_dst_base = np.array([60 + i for i in range(40)] + [4, 5, 6], dtype=np.int64)
    val_t_base = np.array([i * 1_000_000_000 for i in range(40)] + [100, 1 * hr + 100, 2 * hr + 100], dtype=np.int64)
    val_sc_base = np.array([0.5] * 40 + [14.0, 6.725, 5.0], dtype=np.float64)

    def _mk(mode: str) -> CoAnomalyDetector:
        d = CoAnomalyDetector(
            use_asym_attr=True,
            use_co_subgraph=True,
            threshold_mode="hourly_rate",
            val_events_per_hour=1.0,
            min_unique_edges=2,
            min_active_nodes=3,
            hub_degree_threshold=200,
            bridge_max_deg=5,
            subgraph_gating_mode=mode,
            peak_anchor_alpha=1.05,
        )
        d.fit_train_familiarity(np.array([110], dtype=np.int64), np.array([111], dtype=np.int64), node_types, node_tpls)
        return d

    # Case A: 0 VAL qualifying components -> C1f-max == C1f == 1.05 * 6.725
    d_max_0 = _mk("val_comp_max_or_win1h_top2")
    s0 = d_max_0.fit_val(val_src_base, val_dst_base, val_t_base, val_sc_base, node_types, node_tpls)
    assert s0["val_qualifying_subgraphs"] == 0
    assert s0["val_comp_max_peak_asym"] is None
    assert s0["val_win1h_top2_asym"] == pytest.approx(6.725)
    assert s0["val_c1f_max_threshold_asym"] == pytest.approx(1.05 * 6.725)

    # Case B: Weak VAL component (peak=4.412 < win1h_top2=6.725) — exact Phase 2B Seed 2 failure!
    # C1f drops to 1.05 * 4.412, whereas C1f-max MUST remain monotonically at 1.05 * 6.725!
    val_src_weak = np.concatenate([val_src_base, np.array([7, 8], dtype=np.int64)])
    val_dst_weak = np.concatenate([val_dst_base, np.array([8, 9], dtype=np.int64)])
    val_t_weak = np.concatenate([val_t_base, np.array([3 * hr + 10, 3 * hr + 20], dtype=np.int64)])
    val_sc_weak = np.concatenate([val_sc_base, np.array([4.412, 4.100], dtype=np.float64)])

    d_orig_weak = _mk("val_comp_or_win1h_top2")
    d_max_weak = _mk("val_comp_max_or_win1h_top2")
    sw_orig = d_orig_weak.fit_val(val_src_weak, val_dst_weak, val_t_weak, val_sc_weak, node_types, node_tpls)
    sw_max = d_max_weak.fit_val(val_src_weak, val_dst_weak, val_t_weak, val_sc_weak, node_types, node_tpls)
    assert sw_max["val_qualifying_subgraphs"] == 1
    assert sw_max["val_comp_max_peak_asym"] == pytest.approx(4.412)
    assert sw_orig["val_c1f_threshold_asym"] == pytest.approx(1.05 * 4.412)
    assert sw_max["val_c1f_max_threshold_asym"] == pytest.approx(1.05 * 6.725)
    assert sw_max["val_c1f_max_threshold_asym"] > sw_orig["val_c1f_threshold_asym"]
    assert sw_max["val_c1f_max_floor_used"] is True

    # Verify detect() applies tau_high == 1.05 * 6.725 (does NOT alert a test component with peak=5.5!)
    te_src = np.array([50, 51], dtype=np.int64)
    te_dst = np.array([51, 52], dtype=np.int64)
    te_t = np.array([5 * hr + 10, 5 * hr + 20], dtype=np.int64)
    te_sc = np.array([5.5, 5.2], dtype=np.float64)
    out_orig = d_orig_weak.detect(te_src, te_dst, te_t, te_sc, node_types, node_tpls)
    out_max = d_max_weak.detect(te_src, te_dst, te_t, te_sc, node_types, node_tpls)
    assert out_orig["decisions"]["Subgraph_PeakAnchor"]["tau_high"] == pytest.approx(1.05 * 4.412)
    assert out_orig["decisions"]["Subgraph_PeakAnchor"]["n_alerted_subgraphs"] == 1
    assert out_max["decisions"]["Subgraph_PeakAnchor"]["tau_high"] == pytest.approx(1.05 * 6.725)
    assert out_max["decisions"]["Subgraph_PeakAnchor"]["n_alerted_subgraphs"] == 0

    # Case C: Strong VAL component (peak=15.0 > win1h_top2=14.0) -> rises strictly above floor to 1.05 * 15.0
    val_sc_strong = np.concatenate([val_sc_base, np.array([15.0, 14.5], dtype=np.float64)])
    d_max_strong = _mk("val_comp_max_or_win1h_top2")
    ss = d_max_strong.fit_val(val_src_weak, val_dst_weak, val_t_weak, val_sc_strong, node_types, node_tpls)
    assert ss["val_comp_max_peak_asym"] == pytest.approx(15.0)
    assert ss["val_win1h_top2_asym"] == pytest.approx(14.0)
    assert ss["val_c1f_max_threshold_asym"] == pytest.approx(1.05 * 15.0)
    assert ss["val_c1f_max_floor_used"] is False


def test_5_independent_eval_subprocess_isolation(tmp_path: Path):
    """(5) End-to-end run_all launches Stage 1 and Stage 2 in separate Python subprocesses with det=False in eval."""
    cache_root = tmp_path / "cache"
    ds_cache = cache_root / "THEIA_E5"
    ds_cache.mkdir(parents=True)
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    out_dir = tmp_path / "run_out"

    rng = np.random.default_rng(42)
    n_nodes = 48
    nf = rng.normal(size=(n_nodes, 67)).astype(np.float32)
    nt = np.array([i % 3 for i in range(n_nodes)], dtype=np.int8)
    np.save(ds_cache / "node_features.npy", nf)
    np.save(ds_cache / "node_types.npy", nt)

    for split, offset, n_ev in (("train", 0, 64), ("val", 64, 64), ("test", 128, 64)):
        src = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
        dst = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
        np.savez(
            ds_cache / f"compact_{split}.npz",
            src=src,
            dst=dst,
            t=(np.arange(offset, offset + n_ev, dtype=np.int64) + 1) * 600_000_000_000,
            src_type=nt[src].astype(np.int8),
            dst_type=nt[dst].astype(np.int8),
            edge_type_index=rng.integers(0, 10, size=n_ev, dtype=np.int16),
            event_index=np.arange(offset, offset + n_ev, dtype=np.int64),
        )
    (ds_cache / "cache_manifest.json").write_text(
        json.dumps(
            {
                "version": "synth",
                "dataset": "THEIA_E5",
                "num_nodes": n_nodes,
                "feature_dim": 67,
                "sha256": {
                    "compact_train.npz": "a",
                    "compact_val.npz": "b",
                    "node_features.npy": "c",
                },
            }
        ),
        encoding="utf-8",
    )

    nodeid2msg_path = meta_dir / "nodeid2msg.pkl"
    with nodeid2msg_path.open("wb") as fh:
        pickle.dump({i: f"/bin/node_{i}" for i in range(n_nodes)}, fh)
    with (meta_dir / "ground_truth_nodes.pkl").open("wb") as fh:
        pickle.dump({0, 1, 2}, fh)
    with (meta_dir / "node_id_to_uuid.pkl").open("wb") as fh:
        pickle.dump({i: f"uuid-{i:04d}" for i in range(n_nodes)}, fh)
    with (meta_dir / "attack_to_nodes.pkl").open("wb") as fh:
        pickle.dump({"attack_0": [0, 1, 2]}, fh)

    cmd = [
        sys.executable,
        str(ROOT / "scripts/run_phase2b_dira.py"),
        "run_all",
        "--dataset", "THEIA_E5",
        "--seed", "1",
        "--output", str(out_dir),
        "--cache-root", str(cache_root),
        "--device", "cpu",
        "--epochs", "2",
        "--train-limit", "64",
        "--val-limit", "64",
        "--test-limit", "64",
        "--meta-dir", str(meta_dir),
        "--nodeid2msg-path", str(nodeid2msg_path),
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"run_all failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    manifest = json.loads((out_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_dir / "test_eval" / "eval_metrics.json").read_text(encoding="utf-8"))

    # Strict subprocess isolation assertions
    assert manifest["test_read"] is False
    assert manifest["train_deterministic_algorithms"] is True
    assert manifest["optimizer_param_group_audit"]["passed"] is True
    assert len(manifest["epochs_history"]) == 2
    ep2 = manifest["epochs_history"][1]
    assert "train_asym_mask_ratio" in ep2
    assert "train_loss_cons" in ep2
    assert "train_cons_to_type_ratio" in ep2
    assert "train_relu_sample_nnz_rate" in ep2
    assert "train_relu_epoch_dead_neuron_ratio" in ep2
    assert "train_logit_span_batch_mean" in ep2
    assert "train_pred_entropy_mean" in ep2
    assert len(ep2["classifier_ema"]["row_norms"]) == 10
    assert len(ep2["classifier_ema"]["biases"]) == 10

    rt = metrics["runtime"]
    assert rt["subprocess_isolated"] is True
    assert rt["train_pid"] != rt["eval_pid"]
    assert rt["eval_pid"] != os.getpid()
    assert rt["eval_start_time"] >= rt["train_end_time"]
    assert rt["deterministic_algorithms"] is False
    assert "c1f_orig" in metrics["dual_gate_replay"]
    assert "c1f_max" in metrics["dual_gate_replay"]


def test_6_unified_config_and_causality_contract():
    """(6) Unified Direction A YAML applies identically across datasets and preserves strict causality."""
    overlay = ROOT / "config/experiments/mstc_phase2b_dira_resln_linear_statickl_v1.yml"
    for ds in ("THEIA_E3", "THEIA_E5"):
        cfg = dira_mod._base.load_phase2_cfg(ds, Path("/tmp/test_dira_unused"), overlay_path=overlay)
        p2 = cfg.phase2_semantic
        h = cfg.co_anomaly_head
        assert int(cfg.detection.gnn_training.num_epochs) == 8
        assert float(cfg.detection.gnn_training.lr) == pytest.approx(1e-4)
        assert float(cfg.detection.gnn_training.weight_decay) == pytest.approx(1e-5)
        assert float(cfg.detection.gnn_training.classifier_weight_decay) == pytest.approx(1e-3)
        assert int(p2.val_batch_size) == 2048 and int(p2.test_batch_size) == 2048
        assert float(p2.history_drop_prob) == pytest.approx(0.20)
        assert float(p2.node_dropout) == pytest.approx(0.10)
        assert bool(p2.residual_ln_align) is True
        assert float(p2.type_label_smoothing) == pytest.approx(0.0)
        assert float(p2.semantic_weight) == pytest.approx(0.25)
        assert float(p2.static_kl_weight) == pytest.approx(0.10)
        assert float(p2.ema_decay) == pytest.approx(0.995)
        assert int(p2.cluster_random_state) == 0 and int(p2.cluster_n_init) == 10
        assert str(h.subgraph_gating_mode) == "val_comp_max_or_win1h_top2"
        assert float(h.peak_anchor_alpha) == pytest.approx(1.05)
        assert int(h.min_unique_edges) == 2 and int(h.min_active_nodes) == 3
        assert float(h.window_seconds) == pytest.approx(900.0)
        assert float(h.max_component_span_sec) == pytest.approx(900.0)
        assert int(h.hub_degree_threshold) == 200 and int(h.hub_train_count_threshold) == 1000
        assert int(h.bridge_max_deg) == 5 and float(h.val_events_per_hour) == pytest.approx(1.0)

    # Strict causality: future events in HistoryStore never leak into earlier predictions
    enc1 = _make_synthetic_encoder(node_dropout=0.0, history_drop_prob=0.0)
    enc2 = _make_synthetic_encoder(node_dropout=0.0, history_drop_prob=0.0)
    enc2.load_state_dict(enc1.state_dict())
    enc1.eval()
    enc2.eval()
    full = _make_fake_full_data()
    e0 = torch.tensor([[1, 2], [4, 5]], dtype=torch.long)
    t0 = torch.tensor([1, 2], dtype=torch.long) * 1_000_000_000
    g0 = torch.tensor([0, 1], dtype=torch.long)
    e1 = torch.tensor([[10, 1], [4, 11]], dtype=torch.long)
    t1 = torch.tensor([100, 101], dtype=torch.long) * 1_000_000_000
    g1 = torch.tensor([2, 3], dtype=torch.long)
    ef = torch.tensor([[10, 4], [4, 11]], dtype=torch.long)
    tf = torch.tensor([500, 501], dtype=torch.long) * 1_000_000_000
    gf = torch.tensor([4, 5], dtype=torch.long)
    with torch.no_grad():
        enc1.commit_history(e0, t0, g0)
        hs1, hd1 = enc1(e1, t1, None, (full.node_features, full.node_features), full, inference=True, global_event_index=g1, update_history=False)
        enc2.commit_history(e0, t0, g0)
        enc2.commit_history(ef, tf, gf)
        hs2, hd2 = enc2(e1, t1, None, (full.node_features, full.node_features), full, inference=True, global_event_index=g1, update_history=False)
    assert torch.allclose(hs1, hs2, atol=1e-6)
    assert torch.allclose(hd1, hd2, atol=1e-6)
