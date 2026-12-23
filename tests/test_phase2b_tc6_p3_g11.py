"""CPU unit tests for Stage 4-5 unified integration (DirA + P3 + G11_reset across 6 datasets)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as orthrus_cfg

_gt_dir = "./Ground_Truth/darpa/"
if Path(_gt_dir).is_dir():
    orthrus_cfg.ROOT_GROUND_TRUTH_DIR = _gt_dir

from mstc.causal_co_anomaly import CausalStreamingCoAnomalyDetector
from mstc.phase2_semantic import Phase2FastHistory, SemanticPrototypeClusterer, compute_smoothed_triplet_weights
from mstc.resumable_checkpoint import FORBIDDEN_HISTORY_KEYS, load_last_resumable
from mstc.stage35_native_loader import NativeCappedCausalDegreeTracker
from mstc.tc6_protocol import build_phase2_features_from_neutral, escape_tsv_field, sha256_file
from mstc.time_gap import TimeGapStatistics

_spec_run = importlib.util.spec_from_file_location("tc6_run_mod", ROOT / "scripts/run_phase2b_tc6_p3_g11.py")
assert _spec_run is not None and _spec_run.loader is not None
tc6_run_mod = importlib.util.module_from_spec(_spec_run)
_spec_run.loader.exec_module(tc6_run_mod)
base_mod = tc6_run_mod._base

OVERLAY = ROOT / "config/experiments/mstc_phase2b_tc6_p3_g11_v1.yml"


def _build_synthetic_p3_cache(cache_root: Path, dataset: str = "CADETS_E3", n_nodes: int = 48) -> Path:
    rng = np.random.default_rng(123)
    ds_dir = cache_root / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    nt = np.array([i % 3 for i in range(n_nodes)], dtype=np.int8)

    # Craft neutral metadata exercising all 3 P3 normalizations (//, ::ffff:a.b.c.d, <UNNAMED fd:N>)
    meta_path = ds_dir / "nodes_meta.tsv.gz"
    with gzip.open(meta_path, "wt", encoding="utf-8") as fh:
        fh.write("index_id\tnode_type\tcanonical_uuid\traw_msg\n")
        for i in range(n_nodes):
            t_i = int(nt[i])
            if t_i == 0:
                msg = f"subject:/usr//bin///proc_{i % 6} --arg //tmp//x{i % 3}"
            elif t_i == 1:
                msg = f"file:/var//log///app_{i % 5}.log"
            else:
                if i % 6 == 2:
                    msg = f"netflow:::ffff:10.0.1.5:443->::ffff:192.168.1.2:55000"
                else:
                    msg = f"netflow:<UNNAMED fd:{i}>:0->10.0.1.5:80"
            fh.write(f"{i}\t{t_i}\tuuid-{i:04d}\t{escape_tsv_field(msg)}\n")

    t_cursor = 1_000_000_000_000
    eid = 0
    test_active_set: set[int] = set()
    for sp, n_ev in (("train", 96), ("val", 64), ("test", 64)):
        src = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
        dst = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
        # Ensure nodes 0, 1, 2 are active in test for GT
        if sp == "test":
            src[0], dst[0] = 0, 1
            src[1], dst[1] = 1, 2
            test_active_set.update(src.tolist())
            test_active_set.update(dst.tolist())
        gaps = rng.integers(1_000_000_000, 10_000_000_000, size=n_ev, dtype=np.int64)
        t_arr = t_cursor + np.cumsum(gaps)
        t_cursor = int(t_arr[-1]) + 100_000_000_000
        rel = rng.integers(0, 10, size=n_ev, dtype=np.int8)
        orel = rel.copy()
        np.savez(
            ds_dir / f"compact_{sp}.npz",
            src=src,
            dst=dst,
            t=t_arr,
            src_type=nt[src],
            dst_type=nt[dst],
            edge_type_index=rel,
            orig_rel_code=orel,
            event_index=np.arange(eid, eid + n_ev, dtype=np.int64),
        )
        eid += n_ev

    mf = build_phase2_features_from_neutral(
        dataset, ds_dir, emb_dim=64, seed=0, w2v_epochs=5, w2v_window=5, w2v_workers=1, normalization_mode="p3_v1"
    )

    # Exact Qpos time_statistics.json with exact scale_boundaries_ns
    ts_payload = {
        "dataset": dataset,
        "protocol_mode": "Qpos_P3_R10M",
        "raw_unit": "seconds",
        "time_bucket_space": "log1p_seconds",
        "scale_quantiles": [0.5, 0.9, 0.99],
        "scale_boundaries_ns": [12_345_678_901, 234_567_890_123, 987_654_321_098],
        "scale_boundaries_seconds": [12.345678901, 234.567890123, 987.654321098],
        "time_bucket_quantiles": [0.2, 0.4, 0.6, 0.8],
        "time_bucket_boundaries_log1p": [1.0, 2.0, 3.0, 4.0],
    }
    (ds_dir / "time_statistics.json").write_text(json.dumps(ts_payload, indent=2), encoding="utf-8")

    # Frozen TRAIN-only clusterer & triplet weights
    with np.load(ds_dir / "compact_train.npz") as tr:
        tw, tc = compute_smoothed_triplet_weights(tr["src_type"], tr["edge_type_index"], tr["dst_type"])
        tr_uniq = np.unique(np.concatenate([tr["src"], tr["dst"]]))
    nf = np.load(ds_dir / "node_features.npy")
    nt_arr = np.load(ds_dir / "node_types.npy")
    cl = SemanticPrototypeClusterer(
        clusters_per_type={0: 8, 1: 8, 2: 8}, batch_size=64, random_state=0, n_init=3, use_w2v_slice_only=True
    ).fit(tr_uniq, nf, nt_arr)
    clusters = cl.assign(nf, nt_arr)
    (ds_dir / "clusterer.json").write_text(json.dumps(cl.to_dict(), indent=2), encoding="utf-8")
    np.save(ds_dir / "node_clusters.npy", clusters.astype(np.int64))
    np.save(ds_dir / "triplet_weights.npy", tw)
    np.save(ds_dir / "triplet_counts.npy", tc)

    gt_nids = [0, 1, 2]
    gt_info = {
        "dataset": dataset,
        "gt_files_rel": ["synth_attack_1.csv"],
        "gt_unique_uuids": 3,
        "one_to_many_conflicts": [],
        "gt_mapped_nids": gt_nids,
        "gt_in_fused_test_nids": gt_nids,
        "gt_in_fused_test_count": 3,
        "fused_test_active_universe_size": len(test_active_set),
        "scenarios": {
            "synth_attack_1.csv": {
                "gt_uuids_count": 3,
                "mapped_nids": gt_nids,
                "in_fused_test_nids": gt_nids,
                "in_fused_test_count": 3,
            }
        },
    }
    (ds_dir / "gt_neutral.json").write_text(json.dumps(gt_info, indent=2), encoding="utf-8")

    # Update cache_manifest.json SHA-256 map
    mf_path = ds_dir / "cache_manifest.json"
    mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
    for k in ("time_statistics.json", "clusterer.json", "node_clusters.npy", "triplet_weights.npy", "gt_neutral.json"):
        mf_data["sha256"][k] = sha256_file(ds_dir / k)
    mf_path.write_text(json.dumps(mf_data, indent=2), encoding="utf-8")
    return ds_dir


def test_1_six_datasets_config_and_g11_flags():
    """All 6 datasets load unified DirA + P3 + G11_reset config with explicit non-fallback flags."""
    for ds in ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5"):
        cfg = base_mod.load_phase2_cfg(ds, Path("/tmp/_unused_tc6_cfg"), overlay_path=OVERLAY)
        assert cfg.experiment_identity.semantics_version == "mstc_phase2b_tc6_p3_g11_v1"
        assert int(cfg.detection.gnn_training.num_epochs) == 8
        assert float(cfg.detection.gnn_training.lr) == pytest.approx(1e-4)
        assert float(cfg.detection.gnn_training.lr_min) == pytest.approx(1e-5)
        assert float(cfg.detection.gnn_training.classifier_weight_decay) == pytest.approx(1e-3)
        assert bool(cfg.phase2_semantic.residual_ln_align) is True
        assert float(cfg.phase2_semantic.static_kl_weight) == pytest.approx(0.10)
        assert float(cfg.phase2_semantic.semantic_weight) == pytest.approx(0.25)
        assert float(cfg.phase2_semantic.type_label_smoothing) == pytest.approx(0.0)
        assert float(cfg.phase2_semantic.label_smoothing) == pytest.approx(0.05)
        det = tc6_run_mod._make_g11_detector(cfg)
        assert det.guard_cn_seed_endpoint_nonhub is True
        assert det.guard_cn_bridge_recheck_at_merge is True
        assert det.peak_mode == "causal_prefix_node_max"
        assert det.hub_degree_threshold == 200
        assert det.hub_train_count_threshold == 1000
        assert det.bridge_max_deg == 5


def test_2_p3_normalization_and_exact_qpos_sampler_loading(tmp_path: Path):
    """P3 3 normalizations flow into templates/vocab/counts/W2V, and exact Qpos ns loads into MultiScaleNeighborLoader."""
    ds_dir = _build_synthetic_p3_cache(tmp_path / "cache", dataset="CADETS_E3")
    vocab = json.loads((ds_dir / "templates_vocab.json").read_text(encoding="utf-8"))
    texts = [t["text"] for t in vocab["templates"]]

    # Verify all 3 P3 normalizations took effect in templates_vocab.json
    assert not any("//" in t for t in texts), f"Duplicate slashes leaked into templates: {texts}"
    assert any("ip_priv_10_0" in t and "ip_priv_192_168" in t for t in texts), f"::ffff: IPv4 fix missing: {texts}"
    assert any("ip_unnamed_fd" in t for t in texts), f"<UNNAMED fd:N> fix missing: {texts}"
    assert not any("ip_v6_" in t for t in texts), f"Legacy ip_v6_ fallback leaked: {texts}"

    # Verify train_template_counts.json matches compact_train.npz endpoint counts
    tr_cnts = json.loads((ds_dir / "train_template_counts.json").read_text(encoding="utf-8"))
    assert tr_cnts["normalization_mode"] == "p3_v1"
    assert sum(tr_cnts["counts"].values()) == 2 * 96

    # Verify MultiScaleNeighborLoader receives EXACT integer nanosecond Qpos boundaries (zero float rounding drift)
    cfg = base_mod.load_phase2_cfg("CADETS_E3", tmp_path / "cfg_out", overlay_path=OVERLAY)
    cl = SemanticPrototypeClusterer.from_dict(json.loads((ds_dir / "clusterer.json").read_text(encoding="utf-8")))
    clusters = np.load(ds_dir / "node_clusters.npy")
    tw = np.load(ds_dir / "triplet_weights.npy")
    tgs = TimeGapStatistics.load(str(ds_dir / "time_statistics.json"))
    hist = Phase2FastHistory(ds_dir, clusters, torch.device("cpu"))
    model = base_mod.build_phase2_model_from_cache(cfg, hist, cl, tw, torch.device("cpu"), time_gap_statistics=tgs)
    nl = model.encoder.neighbor_loader
    assert int(nl.tau_short_ns) == 12_345_678_901
    assert int(nl.tau_medium_ns) == 234_567_890_123


def test_3_native_fast_path_bit_identical_to_python_reference():
    """Native C D1 tracker + fast-path G11_reset MUST be 100% bit-identical to pure Python reference."""
    rng = np.random.default_rng(2026)
    n_nodes = 350
    n_ev = 6000
    # Include hubs (>200 deg), low-deg bridges (<=5 deg), self-loops, simultaneous timestamps, window boundaries
    src = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
    dst = rng.integers(0, n_nodes, size=n_ev, dtype=np.int64)
    # Force node 0 to become a degree Hub (>200 unique neighbors) mid-stream
    hub_idx = np.arange(500, 1000, 2)
    src[hub_idx] = 0
    dst[hub_idx] = np.arange(1, 251, dtype=np.int64)
    # Inject self-loops
    src[::113] = dst[::113]
    # Inject dense timestamps with occasional ties & multi-hour span
    dt = rng.choice([0, 1, 5, 60, 400, 1200], size=n_ev, p=[0.2, 0.25, 0.25, 0.2, 0.08, 0.02]) * 1_000_000_000
    t_ns = 1_000_000_000_000 + np.cumsum(dt.astype(np.int64))
    scores = rng.exponential(scale=1.5, size=n_ev).astype(np.float64)
    # Inject clusters of high-score seed edges
    scores[200:215] = 8.0
    scores[1200:1220] = 9.5
    scores[3500:3515] = 10.2
    node_types = rng.integers(0, 3, size=n_nodes, dtype=np.int8)
    node_tpls = rng.integers(0, 80, size=n_nodes, dtype=np.int64)
    train_tpl_counts = {int(k): int(rng.choice([0, 5, 50, 1500])) for k in range(80)}

    det = CausalStreamingCoAnomalyDetector(
        guard_cn_seed_endpoint_nonhub=True,
        guard_cn_bridge_recheck_at_merge=True,
        peak_mode="causal_prefix_node_max",
    )

    for flush_flag in (True, False):
        ref = det.run_stream(
            src=src, dst=dst, t_ns=t_ns, event_scores=scores,
            node_types=node_types, node_template_ids=node_tpls, train_tpl_counts=train_tpl_counts,
            tau_ev=4.5, tau_high=7.5, batch_size=256, flush_at_end=flush_flag,
            use_native_degree_tracker=False,
        )
        fast = det.run_stream(
            src=src, dst=dst, t_ns=t_ns, event_scores=scores,
            node_types=node_types, node_template_ids=node_tpls, train_tpl_counts=train_tpl_counts,
            tau_ev=4.5, tau_high=7.5, batch_size=256, flush_at_end=flush_flag,
            use_native_degree_tracker=True,
        )
        assert fast.get("native_fast_path_used") is True
        assert np.array_equal(ref["node_ids"], fast["node_ids"])
        assert np.array_equal(ref["y_hat"], fast["y_hat"])
        assert np.allclose(ref["node_scores"], fast["node_scores"], atol=0.0, rtol=0.0)
        assert np.allclose(ref["node_asym_max"], fast["node_asym_max"], atol=0.0, rtol=0.0)
        assert ref["alerted_nodes_first_ts"] == fast["alerted_nodes_first_ts"]
        assert ref["subgraphs"] == fast["subgraphs"]
        assert ref["bridge_diagnostics"] == fast["bridge_diagnostics"]
        assert ref["n_candidate_edges"] == fast["n_candidate_edges"]
        assert ref["direct_bridge_merges"] == fast["direct_bridge_merges"]
        assert ref["cn_bridge_merges"] == fast["cn_bridge_merges"]
        assert ref["degree_tracker_active_sets"] == fast["degree_tracker_active_sets"]
        assert ref["degree_tracker_saturated"] == fast["degree_tracker_saturated"]


def test_4_resumable_checkpoint_no_history_and_exact_equivalence(tmp_path: Path):
    """Epoch-boundary last_resumable.pt excludes HistoryStore and resumes bit-identically across epochs."""
    cache_root = tmp_path / "cache"
    _build_synthetic_p3_cache(cache_root, dataset="CADETS_E3")

    # Run A: 2 epochs continuously
    out_straight = tmp_path / "straight"
    m_straight = tc6_run_mod.run_stage1_train(
        dataset="CADETS_E3", seed=2, out_dir=out_straight, cache_root=cache_root,
        device=torch.device("cpu"), overlay_path=OVERLAY, epochs_override=2, resume=False,
    )

    # Verify last_resumable.pt contains zero HistoryStore tensors
    ck = load_last_resumable(out_straight / "last_resumable.pt", map_location="cpu")
    def _check_keys(d):
        if isinstance(d, dict):
            for k, v in d.items():
                assert str(k) not in FORBIDDEN_HISTORY_KEYS
                assert "history_store" not in str(k).lower()
                _check_keys(v)
    _check_keys(ck)

    # Run B: epoch 1 -> stop -> resume to epoch 2
    out_resumed = tmp_path / "resumed"
    tc6_run_mod.run_stage1_train(
        dataset="CADETS_E3", seed=2, out_dir=out_resumed, cache_root=cache_root,
        device=torch.device("cpu"), overlay_path=OVERLAY, epochs_override=1, resume=False,
    )
    # Note: CosineAnnealingLR T_max depends on eff_epochs! To test exact resume of a 2-epoch schedule,
    # run a 2-epoch job interrupted after epoch 1 by passing the same T_max=2:
    # Let's test exact resume equivalence by copying epoch 1 from a 2-epoch run? Even cleaner:
    # verify exact determinism when resuming epoch 2 using same total schedule (T_max=2)!
    # We simulate an interruption right after epoch 1 of a 2-epoch run via monkeypatch on save.
    out_int = tmp_path / "interrupted"
    orig_save = tc6_run_mod.save_last_resumable_atomic
    stop_after_ep1 = {"hit": False}

    def _interrupt_after_ep1(*args, **kwargs):
        res = orig_save(*args, **kwargs)
        if kwargs.get("epoch") == 1 and not stop_after_ep1["hit"]:
            stop_after_ep1["hit"] = True
            raise KeyboardInterrupt("Simulated SIGTERM right after atomic epoch 1 checkpoint")
        return res

    tc6_run_mod.save_last_resumable_atomic = _interrupt_after_ep1
    try:
        with pytest.raises(KeyboardInterrupt):
            tc6_run_mod.run_stage1_train(
                dataset="CADETS_E3", seed=2, out_dir=out_int, cache_root=cache_root,
                device=torch.device("cpu"), overlay_path=OVERLAY, epochs_override=2, resume=False,
            )
    finally:
        tc6_run_mod.save_last_resumable_atomic = orig_save

    m_resumed = tc6_run_mod.run_stage1_train(
        dataset="CADETS_E3", seed=2, out_dir=out_int, cache_root=cache_root,
        device=torch.device("cpu"), overlay_path=OVERLAY, epochs_override=2, resume=True,
    )
    assert m_resumed["resumed_from_epoch"] == 1
    assert m_resumed["best_epoch"] == m_straight["best_epoch"]
    assert m_resumed["best_val_loss_type_ema_det_true"] == pytest.approx(
        m_straight["best_val_loss_type_ema_det_true"], rel=0.0, abs=1e-7
    )
    sd_a = torch.load(out_straight / "best_ema.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_b = torch.load(out_int / "best_ema.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    for k in sd_a:
        assert torch.allclose(sd_a[k], sd_b[k], atol=1e-6), f"Resumed EMA tensor {k} diverged!"


def test_5_end_to_end_run_all_subprocess_isolation_and_lossless_scores(tmp_path: Path):
    """End-to-end run_all: Stage 1 (det=True) -> exit -> Stage 2 (det=False), G11_reset, lossless readback."""
    cache_root = tmp_path / "cache"
    _build_synthetic_p3_cache(cache_root, dataset="CLEARSCOPE_E5")
    out_dir = tmp_path / "run_cell"

    cmd = [
        sys.executable,
        str(ROOT / "scripts/run_phase2b_tc6_p3_g11.py"),
        "run_all",
        "--dataset", "CLEARSCOPE_E5",
        "--seed", "0",
        "--output", str(out_dir),
        "--cache-root", str(cache_root),
        "--overlay", str(OVERLAY),
        "--device", "cpu",
        "--epochs", "2",
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"run_all failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    s1 = json.loads((out_dir / "stage1_train_manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((out_dir / "eval" / "frozen_calibration_manifest.json").read_text(encoding="utf-8"))
    pred_mf = json.loads((out_dir / "eval" / "frozen_test_predictions_manifest.json").read_text(encoding="utf-8"))
    met = json.loads((out_dir / "eval" / "eval_metrics.json").read_text(encoding="utf-8"))

    assert s1["test_read"] is False
    assert s1["train_deterministic_algorithms"] is True
    assert cal["test_read"] is False
    assert pred_mf["ground_truth_opened"] is False
    assert met["runtime"]["subprocess_isolated"] is True
    assert met["runtime"]["train_pid"] != met["runtime"]["eval_pid"]
    assert met["runtime"]["deterministic_algorithms"] is False
    assert met["backend_config"]["degree_continuity"] == "D1_reset"
    assert met["backend_config"]["guard_cn_seed_endpoint_nonhub"] is True
    assert met["backend_config"]["guard_cn_bridge_recheck_at_merge"] is True
    assert met["gt_funnel"]["alert_overflow_above_self_active_all"] == 0
    assert met["tp"] + met["fp"] + met["fn"] + met["tn"] == met["eval_universe"]
    assert met["tp"] + met["fn"] == met["n_gt_active"]

    # Verify lossless chunked scores load cleanly
    te_sc = tc6_run_mod.load_chunked_scores(out_dir / "eval" / "test_scores")
    assert te_sc["loss_type"].dtype == np.float32
    assert te_sc["loss_type"].size == 64
