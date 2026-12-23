#!/usr/bin/env python3
"""Runner for MSTC Phase 2 Semantic V1 (`mstc_phase2_semantic_v1`).

Subcommands:
  prepare_cache  Build strictly TRAIN-only Word2Vec + normalized static node features
  smoke          Bounded end-to-end verification on a prefix of THEIA_E3
  pilot          Full 1-epoch THEIA_E3 throughput and VRAM performance gate
  train          Normal-only TRAIN + VAL freeze (zero TEST access)
  evaluate       One-shot SHA-256 verified TEST inference & dual-track evaluation
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import resource
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any

# Determinism env must be set before CUDA/CuBLAS initialization
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from yacs.config import CfgNode

torch.set_num_threads(2)
try:
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from factory import build_model
from mstc.orthrus_head import (
    EVIDENCE_TIER,
    aggregate_node_scores,
    compute_val_z_fused,
    evaluate_dual_track,
    fit_frozen_calibrator_track2,
)
from mstc.paired_data import PairedWindowSource
from mstc.paired_experiment import config_for
from mstc.phase2_semantic import (
    Phase2FastHistory,
    SemanticPrototypeClusterer,
    compute_smoothed_triplet_weights,
)
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS, build_or_load_phase2_cache
from mstc.time_gap import TimeGapStatistics

DEFAULT_CACHE_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_v1/features_cache").resolve()
DEFAULT_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_v1").resolve()
DEFAULT_PHASE2_1_CACHE_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_1_v1/features_cache").resolve()
DEFAULT_PHASE2_1_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_1_v1").resolve()
DEFAULT_PHASE2_2_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_phase2_2_v1").resolve()
DEFAULT_DUAL_PROTOCOL_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_paper_dual_protocol_v1").resolve()
DEFAULT_DUAL_PROTOCOL_CACHE_ROOT = DEFAULT_DUAL_PROTOCOL_ARTIFACT_ROOT / "features_cache_full_w2v"
DEFAULT_PAPER_FINAL_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_paper_final_v1").resolve()
DEFAULT_PLAN_A_ARTIFACT_ROOT = Path("experiments/stage9g/artifacts/mstc_plan_a_alpha100_final").resolve()
DEFAULT_PHASE2B_DIRA_ARTIFACT_ROOT = Path("experiments/stage9g/phase2b_dira_resln_linear_statickl_v1").resolve()
OVERLAY_PATH = ROOT / "config/experiments/mstc_phase2_semantic_v1.yml"
SUPPORTED_OVERLAY_VERSIONS = (
    "mstc_phase2_semantic_v1",
    "mstc_phase2_1_v1",
    "mstc_phase2_2_v1",
    "mstc_phase2_2_paper_w2v",
    "mstc_paper_final_v1",
    "mstc_plan_a_alpha100_final",
    "mstc_phase2b_dira_resln_linear_statickl_v1",
    "mstc_phase2b_tc6_p3_g11_v1",
)
ARTIFACT_ROOT_BY_VERSION = {
    "mstc_phase2_semantic_v1": DEFAULT_ARTIFACT_ROOT,
    "mstc_phase2_1_v1": DEFAULT_PHASE2_1_ARTIFACT_ROOT,
    "mstc_phase2_2_v1": DEFAULT_PHASE2_2_ARTIFACT_ROOT,
    "mstc_phase2_2_paper_w2v": DEFAULT_DUAL_PROTOCOL_ARTIFACT_ROOT,
    "mstc_paper_final_v1": DEFAULT_PAPER_FINAL_ARTIFACT_ROOT,
    "mstc_plan_a_alpha100_final": DEFAULT_PLAN_A_ARTIFACT_ROOT,
    "mstc_phase2b_dira_resln_linear_statickl_v1": DEFAULT_PHASE2B_DIRA_ARTIFACT_ROOT,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _configure_determinism(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _device_memory_stats(device: torch.device) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    }
    if device.type == "cuda" and torch.cuda.is_available():
        stats.update(
            peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated(device) / (2**20), 2),
            peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved(device) / (2**20), 2),
            cuda_device=torch.cuda.get_device_name(device),
        )
    return stats


def _resolve_overlay_path(overlay_path: Path | None) -> Path:
    p = OVERLAY_PATH if overlay_path is None else Path(overlay_path)
    return p if p.is_absolute() else (ROOT / p)


def _overlay_version(overlay_path: Path) -> str:
    overlay = CfgNode.load_cfg(overlay_path.read_text(encoding="utf-8"))
    ver = str(overlay.version)
    if ver not in SUPPORTED_OVERLAY_VERSIONS:
        raise ValueError(f"Unexpected overlay version: {ver}")
    return ver


def _overlay_w2v_corpus_scope(overlay_path: Path) -> str:
    overlay = CfgNode.load_cfg(overlay_path.read_text(encoding="utf-8"))
    p2 = getattr(overlay, "phase2_semantic", None)
    return str(getattr(p2, "w2v_corpus_scope", "train_only")) if p2 is not None else "train_only"


def _assert_output_under_root(output: Path, *, overlay_version: str = "mstc_phase2_semantic_v1") -> Path:
    resolved = output.resolve()
    root = ARTIFACT_ROOT_BY_VERSION.get(overlay_version, DEFAULT_ARTIFACT_ROOT).resolve()
    mount = Path(".").resolve()
    if not mount.is_mount() or not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(
            f"Artifacts for {overlay_version} must live in an isolated subdirectory under {root}; got {resolved}"
        )
    return resolved


def load_phase2_cfg(
    dataset: str,
    output_dir: Path,
    *,
    overlay_path: Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
) -> CfgNode:
    resolved_overlay = _resolve_overlay_path(overlay_path)
    overlay = CfgNode.load_cfg(resolved_overlay.read_text(encoding="utf-8"))
    if overlay.version not in SUPPORTED_OVERLAY_VERSIONS:
        raise ValueError(f"Unexpected overlay version: {overlay.version}")

    ep = int(epochs if epochs is not None else overlay.detection.gnn_training.num_epochs)
    cfg = config_for(dataset, str(output_dir), "B", ep).clone()
    cfg.defrost()
    cfg.rcd.enabled = bool(overlay.rcd.enabled)
    cfg.detection.gnn_training.num_epochs = ep
    cfg.detection.gnn_training.lr = float(lr if lr is not None else overlay.detection.gnn_training.lr)
    cfg.detection.gnn_training.lr_min = float(
        getattr(overlay.detection.gnn_training, "lr_min", cfg.detection.gnn_training.lr)
    )
    cfg.detection.gnn_training.lr_scheduler = str(
        getattr(overlay.detection.gnn_training, "lr_scheduler", "none")
    )
    cfg.detection.gnn_training.weight_decay = float(overlay.detection.gnn_training.weight_decay)
    if getattr(overlay.detection.gnn_training, "classifier_weight_decay", None) is not None:
        cfg.detection.gnn_training.classifier_weight_decay = float(
            overlay.detection.gnn_training.classifier_weight_decay
        )
    cfg.detection.gnn_training.node_hid_dim = int(overlay.detection.gnn_training.node_hid_dim)
    cfg.detection.gnn_training.node_out_dim = int(overlay.detection.gnn_training.node_out_dim)
    ov_enc = overlay.detection.gnn_training.encoder
    cfg.detection.gnn_training.encoder.batch_size = int(
        batch_size if batch_size is not None else ov_enc.batch_size
    )
    cfg.detection.gnn_training.encoder.edge_features = str(ov_enc.edge_features)
    if getattr(ov_enc, "backbone", None) is not None:
        cfg.detection.gnn_training.encoder.backbone = str(ov_enc.backbone)
    if getattr(ov_enc, "neighbor_size", None) is not None:
        cfg.detection.gnn_training.encoder.neighbor_size = int(ov_enc.neighbor_size)
    ov_ctx = getattr(ov_enc, "context", None)
    if ov_ctx is not None:
        if getattr(ov_ctx, "mode", None) is not None:
            cfg.detection.gnn_training.encoder.context.mode = str(ov_ctx.mode)
        ov_ms = getattr(ov_ctx, "multiscale", None)
        if ov_ms is not None and getattr(ov_ms, "enabled", None) is not None:
            cfg.detection.gnn_training.encoder.context.multiscale.enabled = bool(ov_ms.enabled)

    cfg.phase2_semantic = overlay.phase2_semantic.clone()
    if getattr(overlay, "co_anomaly_head", None) is not None:
        cfg.co_anomaly_head = overlay.co_anomaly_head.clone()
    cfg.experiment_identity.semantics_version = overlay.version
    if str(overlay.version) in (
        "mstc_paper_final_v1",
        "mstc_plan_a_alpha100_final",
        "mstc_phase2b_dira_resln_linear_statickl_v1",
        "mstc_phase2b_tc6_p3_g11_v1",
    ):
        ls_val = float(getattr(cfg.phase2_semantic, "type_label_smoothing", 0.0))
        scope_val = str(getattr(cfg.phase2_semantic, "w2v_corpus_scope", "train_only"))
        if ls_val != 0.0:
            raise ValueError(f"{overlay.version} requires type_label_smoothing == 0.0, got {ls_val}")
        if scope_val != "train_only":
            raise ValueError(f"{overlay.version} requires w2v_corpus_scope == 'train_only', got {scope_val!r}")
    cfg.freeze()
    return cfg


def build_phase2_model_from_cache(
    cfg: CfgNode,
    history: Phase2FastHistory,
    clusterer: SemanticPrototypeClusterer,
    triplet_weights: np.ndarray,
    device: torch.device,
    *,
    time_gap_statistics: TimeGapStatistics | None = None,
) -> torch.nn.Module:
    # Build matching data_sample with explicit feature_dim (67) and edge_dim (10)
    data_sample = SimpleNamespace(
        msg=torch.zeros((2, 10), dtype=torch.float32),
        edge_feats=torch.zeros((2, 10), dtype=torch.float32),
        x_src=torch.zeros((2, history.feature_dim), dtype=torch.float32),
    )
    cfg_build = cfg.clone()
    cfg_build.defrost()
    cfg_build.phase2_semantic.clusters_per_type.subject = int(clusterer.type_counts[0])
    cfg_build.phase2_semantic.clusters_per_type.file = int(clusterer.type_counts[1])
    cfg_build.phase2_semantic.clusters_per_type.netflow = int(clusterer.type_counts[2])
    cfg_build.phase2_semantic.total_clusters = int(clusterer.total_clusters)
    cfg_build.freeze()

    if time_gap_statistics is None:
        cache_ts_path = history.cache_dir / "time_statistics.json"
        if cache_ts_path.exists():
            time_gap_statistics = TimeGapStatistics.load(str(cache_ts_path))
        else:
            time_gap_statistics = TimeGapStatistics.load(PairedWindowSource(cfg.dataset.name).statistics_path)

    model = build_model(
        data_sample,
        device,
        cfg_build,
        max_node_num=history.num_nodes,
        time_gap_statistics=time_gap_statistics,
    )
    model.set_triplet_weights(triplet_weights)
    return model


def _fit_train_clusterer_and_weights(cache_dir: Path, cfg: CfgNode, seed: int) -> tuple[SemanticPrototypeClusterer, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"]
        tr_dst = tr["dst"]
        tr_st = tr["src_type"]
        tr_rel = tr["edge_type_index"]
        tr_dt = tr["dst_type"]

    p2 = cfg.phase2_semantic
    triplet_weights, triplet_counts = compute_smoothed_triplet_weights(
        tr_st,
        tr_rel,
        tr_dt,
        power=float(p2.triplet_weight_power),
        clip_min=float(p2.triplet_weight_clip_min),
        clip_max=float(p2.triplet_weight_clip_max),
        smoothing=float(p2.triplet_weight_smoothing),
    )

    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    train_unique_nodes = np.unique(np.concatenate((tr_src, tr_dst)))

    clusterer = SemanticPrototypeClusterer(
        clusters_per_type={
            0: int(p2.clusters_per_type.subject),
            1: int(p2.clusters_per_type.file),
            2: int(p2.clusters_per_type.netflow),
        },
        batch_size=int(p2.cluster_batch_size),
        random_state=int(seed),
        use_w2v_slice_only=True,
    ).fit(train_unique_nodes, node_features, node_types)
    clusters = clusterer.assign(node_features, node_types)
    return clusterer, clusters, triplet_weights, triplet_counts


def _run_split_inference(
    model: torch.nn.Module,
    history: Phase2FastHistory,
    split: str,
    batch_size: int,
    *,
    allow_test: bool = False,
) -> dict[str, np.ndarray]:
    n = history.split_size(split, allow_test=allow_test)
    buf = {
        "event_index": np.empty(n, dtype=np.int64),
        "srcnode": np.empty(n, dtype=np.int64),
        "dstnode": np.empty(n, dtype=np.int64),
        "src_type": np.empty(n, dtype=np.int16),
        "dst_type": np.empty(n, dtype=np.int16),
        "edge_type_index": np.empty(n, dtype=np.int16),
        "score_phase2": np.empty(n, dtype=np.float32),
        "loss_type": np.empty(n, dtype=np.float32),
        "loss_semantic": np.empty(n, dtype=np.float32),
        "loss_fwd": np.empty(n, dtype=np.float32),
        "loss_bwd": np.empty(n, dtype=np.float32),
        "fwd_rank": np.empty(n, dtype=np.int32),
        "bwd_rank": np.empty(n, dtype=np.int32),
    }

    model.eval()
    offset = 0
    with torch.no_grad():
        for batch in history.batches(split, batch_size=batch_size, allow_test=allow_test):
            out = model(batch, history, inference=True, update_history=True)
            k = batch.num_events
            end = offset + k
            buf["event_index"][offset:end] = batch.global_event_index.numpy()
            buf["srcnode"][offset:end] = batch.src.numpy()
            buf["dstnode"][offset:end] = batch.dst.numpy()
            buf["src_type"][offset:end] = batch.src_type.numpy()
            buf["dst_type"][offset:end] = batch.dst_type.numpy()
            buf["edge_type_index"][offset:end] = batch.edge_type_index.numpy()
            buf["score_phase2"][offset:end] = out["score_phase2"].detach().cpu().numpy()
            buf["loss_type"][offset:end] = out["loss_type"].detach().cpu().numpy()
            buf["loss_semantic"][offset:end] = out["loss_semantic"].detach().cpu().numpy()
            buf["loss_fwd"][offset:end] = out["loss_fwd"].detach().cpu().numpy()
            buf["loss_bwd"][offset:end] = out["loss_bwd"].detach().cpu().numpy()
            buf["fwd_rank"][offset:end] = out["fwd_rank"].detach().cpu().numpy()
            buf["bwd_rank"][offset:end] = out["bwd_rank"].detach().cpu().numpy()
            offset = end

    if offset != n:
        raise RuntimeError(f"Incomplete {split} inference stream: {offset} != {n}")
    return buf


def _replay_commit_only(
    model: torch.nn.Module,
    history: Phase2FastHistory,
    splits: tuple[str, ...],
    batch_size: int = 8192,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in splits:
        n = 0
        for batch in history.batches(split, batch_size=batch_size, allow_test=False):
            model.encoder.commit_history(batch.edge_index, batch.t, batch.global_event_index)
            n += batch.num_events
        counts[split] = n
    return counts


def _freeze_from_val_arrays(
    *,
    cfg: CfgNode,
    overlay_path: Path,
    out_dir: Path,
    cache_dir: Path,
    dataset: str,
    val_raw: dict[str, np.ndarray],
    best_epoch: int,
    best_ckpt_path: Path,
    clusterer_path: Path,
    weights_path: Path,
    history: Phase2FastHistory,
    training_summary: list[dict[str, Any]],
    w2v_corpus_scope: str = "train_only",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if history.test_opened:
        raise RuntimeError("SECURITY VIOLATION: TEST split was opened before VAL freeze!")

    frozen_dir = out_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    val_raw_path = frozen_dir / "normal_val_raw.npz"
    np.savez(val_raw_path, **val_raw)

    oh = cfg.phase2_semantic.orthrus_head
    topk = int(oh.topk)
    z_alpha = float(getattr(oh, "z_fusion_alpha", 0.25))
    z_lo = float(getattr(oh, "z_fusion_clip_low", 0.0))
    z_hi = float(getattr(oh, "z_fusion_clip_high", 10.0))
    val_zf, _, z_stats = compute_val_z_fused(
        val_raw["loss_type"],
        val_raw["loss_fwd"],
        alpha=z_alpha,
        clip_low=z_lo,
        clip_high=z_hi,
    )
    val_for_thr = dict(val_raw)
    val_for_thr["z_fused"] = val_zf

    track1_thresholds: dict[str, dict[str, float]] = {}
    for field in ("score_phase2", "loss_type", "loss_semantic", "loss_fwd", "loss_bwd", "z_fused"):
        agg = aggregate_node_scores(val_for_thr["srcnode"], val_for_thr["dstnode"], val_for_thr[field], topk=topk)
        track1_thresholds[field] = {
            "node_max": float(np.max(agg["node_max"])),
            "node_mean": float(np.max(agg["node_mean"])),
            f"top{topk}_mean": float(np.max(agg["topk_mean"])),
            "node_max_p999": float(np.quantile(agg["node_max"], 0.999)),
            "node_mean_p999": float(np.quantile(agg["node_mean"], 0.999)),
            f"top{topk}_mean_p999": float(np.quantile(agg["topk_mean"], 0.999)),
        }

    track2_bundle = fit_frozen_calibrator_track2(
        val_raw,
        field="score_phase2",
        method=str(cfg.calibration.method),
        min_triplet_samples=int(cfg.calibration.min_triplet_samples),
        min_type_pair_samples=int(cfg.calibration.min_type_pair_samples),
        epsilon=float(cfg.calibration.epsilon),
        topk=topk,
        quantile=float(cfg.node_threshold.quantile),
    )
    cal_path = frozen_dir / "track2_calibrator.pkl"
    with cal_path.open("wb") as fh:
        pickle.dump(track2_bundle["calibrator"], fh, protocol=pickle.HIGHEST_PROTOCOL)
    thr_path = frozen_dir / "track2_node_threshold.json"
    _write_json(
        thr_path,
        {
            "field": track2_bundle["field"],
            "threshold": track2_bundle["threshold"],
            "quantile": track2_bundle["quantile"],
            "val_nodes": track2_bundle["val_nodes"],
            "val_events": track2_bundle["val_events"],
            "at_ceiling_events": track2_bundle["at_ceiling_events"],
            "val_cal_node_top5_max": track2_bundle["val_cal_node_top5_max"],
        },
    )

    manifest = {
        "stage": "FROZEN_NORMAL_VAL",
        "version": cfg.experiment_identity.semantics_version,
        "w2v_corpus_scope": str(w2v_corpus_scope),
        "overlay_path": str(overlay_path),
        "dataset": dataset,
        "cache_dir": str(cache_dir),
        "test_read": False,
        "best_epoch": int(best_epoch),
        **(extra_metadata or {}),
        "best_checkpoint": str(best_ckpt_path),
        "clusterer_path": str(clusterer_path),
        "triplet_weights_path": str(weights_path),
        "normal_val_raw_path": str(val_raw_path),
        "track2_calibrator_path": str(cal_path),
        "track2_threshold_path": str(thr_path),
        "track1_val_max_thresholds": track1_thresholds,
        "z_fusion_stats": z_stats,
        "val_events": int(len(val_raw["score_phase2"])),
        "epochs_history": training_summary,
        "sha256": {
            "best_checkpoint": _sha256_file(best_ckpt_path),
            "clusterer": _sha256_file(clusterer_path),
            "triplet_weights": _sha256_file(weights_path),
            "normal_val_raw": _sha256_file(val_raw_path),
            "track2_calibrator": _sha256_file(cal_path),
            "track2_threshold": _sha256_file(thr_path),
        },
    }
    _write_json(out_dir / "frozen_val_manifest.json", manifest)
    return manifest


def run_training_pipeline(
    *,
    dataset: str,
    out_dir: Path,
    cache_dir: Path,
    device: torch.device,
    overlay_path: Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    seed: int = 0,
    train_limit: int | None = None,
    val_limit: int | None = None,
) -> dict[str, Any]:
    t0 = perf_counter()
    _configure_determinism(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    resolved_overlay = _resolve_overlay_path(overlay_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_phase2_cfg(
        dataset, out_dir, overlay_path=resolved_overlay, epochs=epochs, batch_size=batch_size, lr=lr
    )
    eff_epochs = int(cfg.detection.gnn_training.num_epochs)
    eff_batch_size = int(cfg.detection.gnn_training.encoder.batch_size)
    expected_w2v_scope = str(getattr(cfg.phase2_semantic, "w2v_corpus_scope", "train_only"))
    cache_mf_path = Path(cache_dir) / "cache_manifest.json"
    cache_use_norm = True
    if cache_mf_path.exists():
        cache_mf = json.loads(cache_mf_path.read_text(encoding="utf-8"))
        cache_use_norm = bool(cache_mf.get("use_normalization", True))
        actual_cache_scope = str(cache_mf.get("w2v_corpus_scope", cache_mf.get("corpus_scope", "train_only")))
        if actual_cache_scope != expected_w2v_scope:
            raise ValueError(
                f"Cache w2v_corpus_scope mismatch for {cache_dir}: cache={actual_cache_scope!r} vs overlay={expected_w2v_scope!r}"
            )

    clusterer, clusters, triplet_weights, triplet_counts = _fit_train_clusterer_and_weights(
        cache_dir, cfg, seed
    )
    clusterer_path = out_dir / "clusterer.json"
    _write_json(clusterer_path, clusterer.to_dict())
    weights_path = out_dir / "triplet_weights.npy"
    np.save(weights_path, triplet_weights)
    np.save(out_dir / "triplet_counts.npy", triplet_counts)

    history = Phase2FastHistory(
        cache_dir,
        clusters,
        device,
        train_limit=train_limit,
        val_limit=val_limit,
    )
    model = build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.detection.gnn_training.lr),
        weight_decay=float(cfg.detection.gnn_training.weight_decay),
    )
    sched_mode = str(getattr(cfg.detection.gnn_training, "lr_scheduler", "none")).strip().lower()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, eff_epochs),
            eta_min=float(getattr(cfg.detection.gnn_training, "lr_min", 1e-5)),
        )
        if sched_mode == "cosine"
        else None
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_score = float("inf")
    best_epoch = -1
    best_ckpt_path = out_dir / "best_checkpoint.pt"
    best_val_raw: dict[str, np.ndarray] | None = None
    epochs_history: list[dict[str, Any]] = []
    train_n = history.split_size("train")

    for ep in range(1, eff_epochs + 1):
        model.reset_state()
        model.train()
        ep_t0 = perf_counter()
        ep_lr = float(optimizer.param_groups[0]["lr"])
        loss_sum = type_sum = sem_sum = fwd_sum = bwd_sum = score_sum = 0.0
        seen = 0
        for batch_idx, batch in enumerate(history.batches("train", batch_size=eff_batch_size, allow_test=False), 1):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch, history, inference=False, update_history=True)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {ep}, seen={seen}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            k = batch.num_events
            seen += k
            loss_sum += float(loss.detach()) * k
            type_sum += float(out["loss_type"].detach()) * k
            sem_sum += float(out["loss_semantic"].detach()) * k
            fwd_sum += float(out["loss_fwd"].detach()) * k
            bwd_sum += float(out["loss_bwd"].detach()) * k
            score_sum += float(out["score_phase2"].detach()) * k
            if batch_idx % 1000 == 0:
                elapsed = max(perf_counter() - ep_t0, 1e-6)
                print(
                    f"  [Epoch {ep}/{eff_epochs} lr={ep_lr:.2e} step {batch_idx}] seen={seen:,}/{train_n:,} "
                    f"({100.0*seen/max(train_n,1):.1f}%) ev/s={seen/elapsed:.1f} "
                    f"avg_lt={type_sum/seen:.4f} avg_fwd={fwd_sum/seen:.4f}",
                    flush=True,
                )

        if scheduler is not None:
            scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = perf_counter() - ep_t0

        # Normal VAL on post-TRAIN causal history state
        val_t0 = perf_counter()
        val_raw = _run_split_inference(model, history, "val", batch_size=eff_batch_size, allow_test=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_sec = perf_counter() - val_t0

        val_lt = float(val_raw["loss_type"].mean())
        val_sem = float(val_raw["loss_semantic"].mean())
        val_fwd = float(val_raw["loss_fwd"].mean())
        val_bwd = float(val_raw["loss_bwd"].mean())
        val_p2 = float(val_raw["score_phase2"].mean())
        if not np.isfinite(val_p2):
            raise FloatingPointError(f"Non-finite VAL score_phase2 at epoch {ep}")

        ep_ckpt = ckpt_dir / f"epoch_{ep:03d}.pt"
        torch.save(
            {
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "val_score_phase2": val_p2,
                "val_loss_type": val_lt,
                "val_loss_semantic": val_sem,
                "val_loss_fwd": val_fwd,
            },
            ep_ckpt,
        )

        rec = {
            "epoch": ep,
            "lr": ep_lr,
            "train_events": seen,
            "train_seconds": round(train_sec, 3),
            "train_events_per_sec": round(seen / max(train_sec, 1e-6), 2),
            "val_events": int(len(val_raw["score_phase2"])),
            "val_seconds": round(val_sec, 3),
            "val_events_per_sec": round(len(val_raw["score_phase2"]) / max(val_sec, 1e-6), 2),
            "train_weighted_loss": loss_sum / max(seen, 1),
            "train_loss_type": type_sum / max(seen, 1),
            "train_loss_semantic": sem_sum / max(seen, 1),
            "train_loss_fwd": fwd_sum / max(seen, 1),
            "train_loss_bwd": bwd_sum / max(seen, 1),
            "train_score_phase2": score_sum / max(seen, 1),
            "val_loss_type": val_lt,
            "val_loss_semantic": val_sem,
            "val_loss_fwd": val_fwd,
            "val_loss_bwd": val_bwd,
            "val_score_phase2": val_p2,
            **_device_memory_stats(device),
        }
        epochs_history.append(rec)
        print(
            f"[Epoch {ep}/{eff_epochs} lr={ep_lr:.2e}] train_ev/s={rec['train_events_per_sec']:.1f} ({train_sec:.1f}s) | "
            f"val_s={val_sec:.1f}s | train_p2={rec['train_score_phase2']:.4f} "
            f"val_p2={val_p2:.4f} (lt={val_lt:.4f}, fwd={val_fwd:.4f})",
            flush=True,
        )

        if val_p2 < best_val_score:
            best_val_score = val_p2
            best_epoch = ep
            best_val_raw = val_raw
            torch.save(torch.load(ep_ckpt, map_location="cpu", weights_only=False), best_ckpt_path)

    assert best_val_raw is not None
    assert not history.test_opened

    enc_cfg = cfg.detection.gnn_training.encoder
    ctx_mode = str(getattr(getattr(enc_cfg, "context", None), "mode", "multiscale"))
    extra_meta = {
        "backbone": str(getattr(enc_cfg, "backbone", "graph_transformer")),
        "context_mode": ctx_mode,
        "neighbor_size": int(getattr(enc_cfg, "neighbor_size", 24)),
        "use_semantic_head": bool(getattr(cfg.phase2_semantic, "use_semantic_head", True)),
        "use_normalization": bool(cache_use_norm),
        "node_dropout": float(getattr(cfg.phase2_semantic, "node_dropout", 0.0)),
        "history_drop_prob": float(getattr(cfg.phase2_semantic, "history_drop_prob", 0.0)),
        "type_label_smoothing": float(getattr(cfg.phase2_semantic, "type_label_smoothing", 0.0)),
    }

    manifest = _freeze_from_val_arrays(
        cfg=cfg,
        overlay_path=resolved_overlay,
        out_dir=out_dir,
        cache_dir=cache_dir,
        dataset=dataset,
        val_raw=best_val_raw,
        best_epoch=best_epoch,
        best_ckpt_path=best_ckpt_path,
        clusterer_path=clusterer_path,
        weights_path=weights_path,
        history=history,
        training_summary=epochs_history,
        w2v_corpus_scope=expected_w2v_scope,
        extra_metadata=extra_meta,
    )
    manifest["total_wall_seconds"] = round(perf_counter() - t0, 3)
    manifest["memory_stats"] = _device_memory_stats(device)
    _write_json(out_dir / "frozen_val_manifest.json", manifest)
    return manifest


def run_frozen_evaluation(
    *,
    dataset: str,
    frozen_run: Path,
    eval_out: Path,
    device: torch.device,
    overlay_path: Path | None = None,
    batch_size: int = 2048,
    test_limit: int | None = None,
    export_csv: bool = False,
) -> dict[str, Any]:
    t0 = perf_counter()
    manifest_path = frozen_run / "frozen_val_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != dataset or manifest.get("test_read") is not False:
        raise ValueError("Invalid frozen_val_manifest.json contract")

    resolved_overlay = _resolve_overlay_path(
        Path(manifest["overlay_path"]) if overlay_path is None and manifest.get("overlay_path") else overlay_path
    )

    # Strict SHA-256 verification before reading TEST
    sha_map = manifest["sha256"]
    checks = [
        ("best_checkpoint", Path(manifest["best_checkpoint"])),
        ("clusterer", Path(manifest["clusterer_path"])),
        ("triplet_weights", Path(manifest["triplet_weights_path"])),
        ("normal_val_raw", Path(manifest["normal_val_raw_path"])),
        ("track2_calibrator", Path(manifest["track2_calibrator_path"])),
        ("track2_threshold", Path(manifest["track2_threshold_path"])),
    ]
    for key, path in checks:
        actual = _sha256_file(path)
        if actual != sha_map[key]:
            raise ValueError(f"SHA-256 mismatch for {key} ({path}): {actual} != {sha_map[key]}")

    cache_dir = Path(manifest["cache_dir"])
    eval_out.mkdir(parents=True, exist_ok=True)
    cfg = load_phase2_cfg(dataset, eval_out, overlay_path=resolved_overlay)
    clusterer = SemanticPrototypeClusterer.from_dict(
        json.loads(Path(manifest["clusterer_path"]).read_text(encoding="utf-8"))
    )
    node_features = np.load(cache_dir / "node_features.npy")
    node_types = np.load(cache_dir / "node_types.npy")
    clusters = clusterer.assign(node_features, node_types)
    triplet_weights = np.load(manifest["triplet_weights_path"])

    history = Phase2FastHistory(cache_dir, clusters, device, test_limit=test_limit)
    model = build_phase2_model_from_cache(cfg, history, clusterer, triplet_weights, device)
    ckpt = torch.load(manifest["best_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.reset_state()

    # Replay causal history ONLY for TRAIN+VAL before opening TEST
    t_rep = perf_counter()
    replay_counts = _replay_commit_only(model, history, ("train", "val"), batch_size=8192)
    replay_sec = perf_counter() - t_rep
    assert not history.test_opened

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_test = perf_counter()
    test_raw = _run_split_inference(model, history, "test", batch_size=batch_size, allow_test=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_sec = perf_counter() - t_test
    assert history.test_opened

    test_npz = eval_out / "test_event_scores.npz"
    np.savez(test_npz, **test_raw)

    if export_csv:
        csv_path = eval_out / "test_event_predictions.csv.gz"
        cols = list(test_raw.keys())
        with gzip.open(csv_path, "wt", compresslevel=3, newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for row in zip(*(test_raw[c].tolist() for c in cols)):
                w.writerow(row)

    with np.load(manifest["normal_val_raw_path"]) as vnpz:
        val_raw = {k: vnpz[k] for k in vnpz.files}
    with Path(manifest["track2_calibrator_path"]).open("rb") as fh:
        calibrator = pickle.load(fh)
    thr_info = json.loads(Path(manifest["track2_threshold_path"]).read_text(encoding="utf-8"))
    cal_bundle = {"calibrator": calibrator, **thr_info}

    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    gt_path = next(src_root.rglob("ground_truth_nodes.pkl"))
    n2m_path = next(src_root.rglob("nodeid2msg.pkl"))
    with gt_path.open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}
    with n2m_path.open("rb") as fh:
        nodeid2msg = pickle.load(fh)

    oh = cfg.phase2_semantic.orthrus_head
    dual_metrics = evaluate_dual_track(
        dataset=dataset,
        val_raw=val_raw,
        test_raw=test_raw,
        gt_nodes=gt_nodes,
        node_types=node_types,
        frozen_track1_thresholds=manifest["track1_val_max_thresholds"],
        frozen_calibrator_bundle=cal_bundle,
        nodeid2msg=nodeid2msg,
        topk=int(oh.topk),
        kmeans_top_K=int(getattr(oh, "kmeans_top_K", 20)),
        kmeans_random_state=int(oh.kmeans_random_state),
        z_fusion_stats=manifest.get("z_fusion_stats"),
        z_fusion_alpha=float(getattr(oh, "z_fusion_alpha", 0.25)),
        z_fusion_clip_low=float(getattr(oh, "z_fusion_clip_low", 0.0)),
        z_fusion_clip_high=float(getattr(oh, "z_fusion_clip_high", 10.0)),
    )
    dual_metrics["version"] = str(cfg.experiment_identity.semantics_version)
    dual_metrics["overlay_path"] = str(resolved_overlay)
    dual_metrics["runtime"] = {
        "replay_counts": replay_counts,
        "replay_seconds": round(replay_sec, 3),
        "test_events": int(len(test_raw["score_phase2"])),
        "test_seconds": round(test_sec, 3),
        "test_events_per_sec": round(len(test_raw["score_phase2"]) / max(test_sec, 1e-6), 2),
        "total_eval_seconds": round(perf_counter() - t0, 3),
        **_device_memory_stats(device),
    }
    dual_metrics["frozen_manifest_sha256"] = _sha256_file(manifest_path)

    _write_json(eval_out / "dual_track_metrics.json", dual_metrics)

    def _fmt(v: Any) -> str:
        return "None" if v is None else f"{v:.4f}"

    t1_lt = dual_metrics["track1_orthrus_val_max_kmeans"]["loss_type"]["node_max"]
    t1_zf = dual_metrics["track1_orthrus_val_max_kmeans"]["z_fused"]["node_max"]
    t1_km20 = dual_metrics["track1_orthrus_exact_kmeans_top20"]["z_fused"]["node_max"]
    t2 = dual_metrics["track2_p0_calibrated"]["node_metrics"]
    print(
        f"[Evaluate {dataset}] ({EVIDENCE_TIER}) test_ev/s={dual_metrics['runtime']['test_events_per_sec']:.1f} | "
        f"VMax+KM(lt nmax) TP={t1_lt['tp']} FP={t1_lt['fp']} MCC={_fmt(t1_lt['mcc'])} | "
        f"VMax+KM(zf nmax) TP={t1_zf['tp']} FP={t1_zf['fp']} MCC={_fmt(t1_zf['mcc'])} | "
        f"ExactKM20(zf nmax) TP={t1_km20['tp']} FP={t1_km20['fp']} MCC={_fmt(t1_km20['mcc'])} | "
        f"Track2(P0 cal) TP={t2['tp']} FP={t2['fp']} MCC={_fmt(t2['mcc'])}"
    )
    return dual_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("prepare_cache")
    pc.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    pc.add_argument("--cache-root", type=Path, default=None)
    pc.add_argument("--overlay", type=Path, default=OVERLAY_PATH)
    pc.add_argument("--emb-dim", type=int, default=64)
    pc.add_argument("--w2v-epochs", type=int, default=15)
    pc.add_argument("--w2v-workers", type=int, default=1)
    pc.add_argument("--w2v-corpus-scope", choices=("train_only", "full_attributes"), default=None)
    pc.add_argument("--no-normalization", action="store_true")
    pc.add_argument("--seed", type=int, default=0)
    pc.add_argument("--force-rebuild", action="store_true")

    sm = sub.add_parser("smoke")
    sm.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), default="THEIA_E3")
    sm.add_argument("--output", type=Path, required=True)
    sm.add_argument("--overlay", type=Path, default=OVERLAY_PATH)
    sm.add_argument("--cache-root", type=Path, default=None)
    sm.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    sm.add_argument("--epochs", type=int, default=2)
    sm.add_argument("--max-events", type=int, default=8192)
    sm.add_argument("--batch-size", type=int, default=1024)
    sm.add_argument("--lr", type=float, default=1e-4)
    sm.add_argument("--seed", type=int, default=0)

    pi = sub.add_parser("pilot")
    pi.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), default="THEIA_E3")
    pi.add_argument("--output", type=Path, required=True)
    pi.add_argument("--cache-root", type=Path, default=None)
    pi.add_argument("--overlay", type=Path, default=OVERLAY_PATH)
    pi.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    pi.add_argument("--batch-size", type=int, default=1024)
    pi.add_argument("--lr", type=float, default=1e-4)
    pi.add_argument("--seed", type=int, default=0)

    tr = sub.add_parser("train")
    tr.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    tr.add_argument("--output", type=Path, required=True)
    tr.add_argument("--cache-root", type=Path, default=None)
    tr.add_argument("--overlay", type=Path, default=OVERLAY_PATH)
    tr.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--lr", type=float, default=None)
    tr.add_argument("--seed", type=int, default=0)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--dataset", choices=("THEIA_E3", "THEIA_E5"), required=True)
    ev.add_argument("--frozen-run", type=Path, required=True)
    ev.add_argument("--output", type=Path, default=None)
    ev.add_argument("--overlay", type=Path, default=None)
    ev.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ev.add_argument("--batch-size", type=int, default=2048)
    ev.add_argument("--export-csv", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.cmd == "evaluate":
        manifest_path = args.frozen_run / "frozen_val_manifest.json"
        if args.overlay is not None:
            resolved_overlay = _resolve_overlay_path(args.overlay)
        elif manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            resolved_overlay = _resolve_overlay_path(
                Path(m["overlay_path"]) if m.get("overlay_path") else None
            )
        else:
            resolved_overlay = OVERLAY_PATH
    else:
        resolved_overlay = _resolve_overlay_path(args.overlay)

    overlay_ver = _overlay_version(resolved_overlay)
    overlay_w2v_scope = _overlay_w2v_corpus_scope(resolved_overlay)
    if overlay_ver == "mstc_phase2_2_paper_w2v":
        default_cache_root = DEFAULT_DUAL_PROTOCOL_CACHE_ROOT
    elif overlay_ver in (
        "mstc_phase2_1_v1",
        "mstc_phase2_2_v1",
        "mstc_paper_final_v1",
        "mstc_plan_a_alpha100_final",
        "mstc_phase2b_dira_resln_linear_statickl_v1",
    ):
        default_cache_root = DEFAULT_PHASE2_1_CACHE_ROOT
    else:
        default_cache_root = DEFAULT_CACHE_ROOT

    if args.cmd == "prepare_cache":
        cache_root = default_cache_root if args.cache_root is None else args.cache_root
        w2v_scope = args.w2v_corpus_scope if args.w2v_corpus_scope is not None else overlay_w2v_scope
        manifest = build_or_load_phase2_cache(
            args.dataset,
            cache_root,
            emb_dim=args.emb_dim,
            seed=args.seed,
            w2v_epochs=args.w2v_epochs,
            w2v_workers=args.w2v_workers,
            w2v_corpus_scope=w2v_scope,
            use_normalization=not args.no_normalization,
            force_rebuild=args.force_rebuild,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    out_dir = _assert_output_under_root(
        args.output if args.cmd != "evaluate" or args.output is not None else args.frozen_run / "test_eval",
        overlay_version=overlay_ver,
    )
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    if args.cmd == "smoke":
        if args.cache_root is not None:
            smoke_cache_dir = Path(args.cache_root) / args.dataset
            ev_limit = int(args.max_events) if args.max_events and args.max_events > 0 else None
        else:
            smoke_cache_root = out_dir / "smoke_cache"
            build_or_load_phase2_cache(
                args.dataset,
                smoke_cache_root,
                emb_dim=64,
                seed=args.seed,
                w2v_epochs=5,
                w2v_workers=1,
                w2v_corpus_scope=overlay_w2v_scope,
                train_limit=args.max_events,
                val_limit=args.max_events,
                test_limit=args.max_events,
            )
            smoke_cache_dir = smoke_cache_root / args.dataset
            ev_limit = None
        run_training_pipeline(
            dataset=args.dataset,
            out_dir=out_dir,
            cache_dir=smoke_cache_dir,
            device=device,
            overlay_path=resolved_overlay,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            train_limit=ev_limit,
            val_limit=ev_limit,
        )
        run_frozen_evaluation(
            dataset=args.dataset,
            frozen_run=out_dir,
            eval_out=out_dir / "test_eval",
            device=device,
            overlay_path=resolved_overlay,
            batch_size=args.batch_size,
            test_limit=ev_limit,
        )
    elif args.cmd == "pilot":
        cache_root = default_cache_root if args.cache_root is None else args.cache_root
        cache_dir = Path(cache_root) / args.dataset
        manifest = run_training_pipeline(
            dataset=args.dataset,
            out_dir=out_dir,
            cache_dir=cache_dir,
            device=device,
            overlay_path=resolved_overlay,
            epochs=1,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        ep0 = manifest["epochs_history"][0]
        gate = {
            "dataset": args.dataset,
            "train_events_per_sec": ep0["train_events_per_sec"],
            "val_events_per_sec": ep0["val_events_per_sec"],
            "peak_cuda_allocated_mib": ep0.get("peak_cuda_allocated_mib"),
            "passes_throughput_gate_ge_2500": ep0["train_events_per_sec"] >= 2500.0,
            "passes_vram_gate_le_12288_mib": (ep0.get("peak_cuda_allocated_mib") or 0.0) <= 12288.0,
            "val_score_phase2": ep0["val_score_phase2"],
            "test_read": manifest["test_read"],
        }
        _write_json(out_dir / "pilot_gate.json", gate)
        print("PILOT GATE:", json.dumps(gate, indent=2))
    elif args.cmd == "train":
        cache_root = default_cache_root if args.cache_root is None else args.cache_root
        cache_dir = Path(cache_root) / args.dataset
        run_training_pipeline(
            dataset=args.dataset,
            out_dir=out_dir,
            cache_dir=cache_dir,
            device=device,
            overlay_path=resolved_overlay,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
    elif args.cmd == "evaluate":
        frozen_run = _assert_output_under_root(args.frozen_run, overlay_version=overlay_ver)
        run_frozen_evaluation(
            dataset=args.dataset,
            frozen_run=frozen_run,
            eval_out=out_dir,
            device=device,
            overlay_path=resolved_overlay,
            batch_size=args.batch_size,
            export_csv=args.export_csv,
        )


if __name__ == "__main__":
    main()
