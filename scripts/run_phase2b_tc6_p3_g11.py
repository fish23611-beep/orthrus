#!/usr/bin/env python3
"""Unified Stage 4-5 runner for Phase 2B: DirA + P3 + G11_reset across 6 DARPA TC datasets.

Subcommands:
  train      Stage 1 subprocess #1: det=True, Residual-LN + biased linear 128->10 + Static-KL (0.10)
             + EMA (0.995) + AdamW cosine 8 epochs + atomic lightweight epoch-boundary last_resumable.pt
             (zero HistoryStore tensors) + best_ema.pt selected by min val_loss_type_ema over ep 2..8.
             Strictly zero TEST access; exits cleanly to release GPU.
  evaluate   Stage 2 fresh subprocess #2: det=False, model.eval(), verifies Stage 1 & cache SHA-256,
             continuous TRAIN (commit) -> VAL (score+commit) -> lossless float32 chunked VAL scores
             + bit-exact readback check -> CPU G11_reset VAL calibration freeze BEFORE opening TEST ->
             TEST (score+commit) -> lossless float32 chunked TEST scores + bit-exact readback check ->
             GPU release -> CPU G11_reset TEST streaming detection -> pre-GT prediction freeze ->
             strictly post-freeze GT metrics, funnel, scenario coverage, and resource accounting.
  run_all    Runs Stage 1 in subprocess #1, waits for complete exit, then runs Stage 2 in fresh subprocess #2.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import time
from time import perf_counter
from typing import Any
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as orthrus_config

DEFAULT_GT_ROOT = "./Ground_Truth/darpa/"
if Path(DEFAULT_GT_ROOT).is_dir():
    orthrus_config.ROOT_GROUND_TRUTH_DIR = DEFAULT_GT_ROOT

# Import shared helpers from DirA & base Phase 2 runners without duplicating math
def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_dira = _load_script_module("mstc_phase2b_dira_mod", ROOT / "scripts/run_phase2b_dira.py")
_base = _dira._base

from mstc.causal_co_anomaly import (
    CausalStreamingCoAnomalyDetector,
    compute_gamma_and_train_counts_from_ids,
)
from mstc.co_anomaly_head import apply_asymmetric_attribution
from mstc.metrics import compute_classification_metrics
from mstc.phase2_semantic import Phase2FastHistory, SemanticPrototypeClusterer
from mstc.resumable_checkpoint import (
    load_last_resumable,
    restore_rng_state,
    save_last_resumable_atomic,
)
from mstc.time_gap import TimeGapStatistics

DEFAULT_OVERLAY = ROOT / "config/experiments/mstc_phase2b_tc6_p3_g11_v1.yml"
SCORE_CHUNK_SIZE = 10_000_000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _git_rev_parse(ref: str = "HEAD") -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", ref], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def _host_ram_stats() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                k, val = line.split(":", 1)
                info[k.strip()] = int(val.strip().split()[0])
        tot = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        out["host_mem_total_mib"] = round(tot / 1024.0, 1)
        out["host_mem_used_mib"] = round((tot - avail) / 1024.0, 1)
        out["host_mem_avail_mib"] = round(avail / 1024.0, 1)
    except Exception:
        pass
    return out


def _mem_stats(device: torch.device) -> dict[str, Any]:
    d = _dira._device_memory_stats(device)
    d.update(_host_ram_stats())
    return d


def _assert_safe_output_dir(out_dir: Path) -> Path:
    resolved = _dira._assert_safe_output_dir(out_dir)
    extra_forbidden = (
        Path("experiments/stage9g/phase2b_tc6_v1").resolve(),
        Path("experiments/stage9g/phase2b_b3_bridge_audit").resolve(),
        Path("experiments/stage9g/phase2b_dira_resln_linear_statickl_v1").resolve(),
    )
    for froot in extra_forbidden:
        if resolved == froot or resolved.is_relative_to(froot):
            raise ValueError(f"Refusing to write inside historical Stage 3.5 / B3 / DirA root: {resolved}")
    return resolved


def _verify_cache_hashes(cache_dir: Path, required_keys: tuple[str, ...]) -> dict[str, Any]:
    mf_path = cache_dir / "cache_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    sha_map = mf.get("sha256", {})
    for key in required_keys:
        p = cache_dir / key
        if not p.exists():
            raise FileNotFoundError(f"Missing cache artifact: {p}")
        expected = sha_map.get(key)
        if expected is not None:
            actual = _sha256_file(p)
            if actual != expected:
                raise ValueError(f"Cache SHA-256 mismatch for {p}: {actual} != {expected}")
    return mf


def _score_split_lossless(
    model: nn.Module,
    history: Phase2FastHistory,
    split: str,
    batch_size: int,
    *,
    allow_test: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run causal split inference returning compact lossless float32 scores + exact event_index."""
    n = history.split_size(split, allow_test=allow_test)
    buf = {
        "event_index": np.empty(n, dtype=np.int64),
        "loss_type": np.empty(n, dtype=np.float32),
        "loss_semantic": np.empty(n, dtype=np.float32),
        "loss_fwd": np.empty(n, dtype=np.float32),
        "score_phase2": np.empty(n, dtype=np.float32),
    }

    device = next(model.edge_decoder.parameters()).device
    hidden_dim = int(model.edge_decoder.final_linear_layer().in_features)
    relu_nnz_sum = torch.zeros((), dtype=torch.float64, device=device)
    neuron_active_counts = torch.zeros(hidden_dim, dtype=torch.int64, device=device)
    logit_span_batch_sum = torch.zeros((), dtype=torch.float64, device=device)
    pred_entropy_sum = torch.zeros((), dtype=torch.float64, device=device)
    n_batches = 0

    model.eval()
    offset = 0
    with torch.no_grad():
        for batch in history.batches(split, batch_size=batch_size, allow_test=allow_test):
            out = model(batch, history, inference=True, update_history=True, return_diagnostics=True)
            k = batch.num_events
            end = offset + k
            buf["event_index"][offset:end] = batch.global_event_index.numpy()
            buf["loss_type"][offset:end] = out["loss_type"].detach().cpu().numpy()
            buf["loss_semantic"][offset:end] = out["loss_semantic"].detach().cpu().numpy()
            buf["loss_fwd"][offset:end] = out["loss_fwd"].detach().cpu().numpy()
            buf["score_phase2"][offset:end] = out["score_phase2"].detach().cpu().numpy()

            z = out["z_hid"].float()
            pos_mask = z > 0
            relu_nnz_sum += pos_mask.float().mean(dim=-1).sum(dtype=torch.float64)
            neuron_active_counts += pos_mask.sum(dim=0, dtype=torch.int64)
            lg = out["edge_logits"].float()
            logit_span_batch_sum += float((lg.max() - lg.min()).item())
            log_p = F.log_softmax(lg, dim=-1)
            pred_entropy_sum += (-(log_p.exp() * log_p).sum(dim=-1)).sum(dtype=torch.float64)
            n_batches += 1
            offset = end

    if offset != n:
        raise RuntimeError(f"Incomplete {split} inference stream: {offset} != {n}")

    for k_f in ("loss_type", "loss_semantic", "loss_fwd", "score_phase2"):
        if not bool(np.all(np.isfinite(buf[k_f]))):
            raise FloatingPointError(f"Non-finite values in {split} {k_f}")

    dead_mask = neuron_active_counts == 0
    tel = {
        "relu_sample_nnz_rate": round(float(relu_nnz_sum.item() / max(n, 1)), 6),
        "relu_dead_neuron_count": int(dead_mask.sum().item()),
        "logit_span_batch_mean": round(float(logit_span_batch_sum.item() / max(n_batches, 1)), 6),
        "pred_entropy_mean": round(float(pred_entropy_sum.item() / max(n, 1)), 6),
    }
    return buf, tel


def save_chunked_scores_lossless_and_verify(
    out_dir: Path,
    scores: dict[str, np.ndarray],
    *,
    split: str,
    dataset: str,
    compact_npz_path: Path,
    compact_npz_sha256: str,
    batch_size: int,
    chunk_size: int = SCORE_CHUNK_SIZE,
) -> dict[str, Any]:
    """Save full-precision float32 scores in uncompressed chunks and verify bit-exact readback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(scores["event_index"].size)
    fields = ("event_index", "loss_type", "loss_semantic", "loss_fwd", "score_phase2")
    chunks_meta: list[dict[str, Any]] = []

    for cidx, start in enumerate(range(0, max(n, 1), int(chunk_size))):
        if n == 0 and cidx > 0:
            break
        end = min(n, start + int(chunk_size))
        cpath = out_dir / f"chunk_{cidx:03d}.npz"
        payload = {f: scores[f][start:end] for f in fields}
        np.savez(cpath, **payload)
        # Immediate bit-exact readback verification (zero precision loss!)
        with np.load(cpath) as rb:
            for f in fields:
                arr_rb = rb[f]
                if arr_rb.dtype != payload[f].dtype or not np.array_equal(arr_rb, payload[f]):
                    raise RuntimeError(f"Bit-exact readback verification FAILED for {cpath} field={f}")
        chunks_meta.append({
            "chunk_idx": cidx,
            "file": cpath.name,
            "start": int(start),
            "end": int(end),
            "count": int(end - start),
            "bytes": int(cpath.stat().st_size),
            "sha256": _sha256_file(cpath),
        })

    manifest = {
        "schema": "mstc_phase2b_lossless_scores_v1",
        "dataset": dataset,
        "split": split,
        "num_events": n,
        "batch_size": int(batch_size),
        "time_unit": "ns",
        "compression": "none_uncompressed_lossless_float32",
        "bit_exact_readback_verified": True,
        "compact_npz_path": str(compact_npz_path),
        "compact_npz_sha256": compact_npz_sha256,
        "dtypes": {f: str(scores[f].dtype) for f in fields},
        "chunks": chunks_meta,
    }
    mf_path = out_dir / "scores_manifest.json"
    _write_json_atomic(mf_path, manifest)
    manifest["manifest_path"] = str(mf_path)
    manifest["manifest_sha256"] = _sha256_file(mf_path)
    return manifest


def load_chunked_scores(scores_dir: Path) -> dict[str, np.ndarray]:
    mf = json.loads((scores_dir / "scores_manifest.json").read_text(encoding="utf-8"))
    fields = list(mf["dtypes"].keys())
    parts: dict[str, list[np.ndarray]] = {f: [] for f in fields}
    for ch in mf["chunks"]:
        with np.load(scores_dir / ch["file"]) as d:
            for f in fields:
                parts[f].append(d[f])
    return {f: np.concatenate(parts[f]) if parts[f] else np.empty(0) for f in fields}


def _make_g11_detector(cfg: Any) -> CausalStreamingCoAnomalyDetector:
    """Instantiate CausalStreamingCoAnomalyDetector with EXPLICIT G11_reset contract verification."""
    h = cfg.co_anomaly_head
    g_ep = bool(getattr(h, "guard_cn_seed_endpoint_nonhub", True))
    g_br = bool(getattr(h, "guard_cn_bridge_recheck_at_merge", True))
    deg_cont = str(getattr(h, "degree_continuity", "D1_reset"))
    peak_mode = str(getattr(h, "peak_mode", "causal_prefix_node_max"))
    if not (g_ep is True and g_br is True and deg_cont == "D1_reset" and peak_mode == "causal_prefix_node_max"):
        raise ValueError(
            "Stage 4-5 formal configuration MUST enforce G11_reset: "
            f"guard_cn_seed_endpoint_nonhub={g_ep}, guard_cn_bridge_recheck_at_merge={g_br}, "
            f"degree_continuity={deg_cont!r}, peak_mode={peak_mode!r}"
        )
    det = CausalStreamingCoAnomalyDetector(
        beta=float(h.beta),
        window_seconds=float(h.window_seconds),
        max_component_span_sec=float(h.max_component_span_sec),
        hub_train_count_threshold=int(h.hub_train_count_threshold),
        hub_degree_threshold=int(h.hub_degree_threshold),
        bridge_max_deg=int(h.bridge_max_deg),
        bridge_subject_or_unseen_only=bool(h.bridge_subject_or_unseen_only),
        enable_causal_bridge=bool(h.enable_causal_bridge),
        min_unique_edges=int(h.min_unique_edges),
        min_active_nodes=int(h.min_active_nodes),
        energy_top_m=int(h.energy_top_m),
        energy_eta=float(h.energy_eta),
        energy_c_max=int(h.energy_c_max),
        peak_anchor_alpha=float(h.peak_anchor_alpha),
        time_scale=1_000_000_000,
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=True,
        guard_cn_bridge_recheck_at_merge=True,
    )
    assert det.guard_cn_seed_endpoint_nonhub is True
    assert det.guard_cn_bridge_recheck_at_merge is True
    assert det.peak_mode == "causal_prefix_node_max"
    return det


def _load_uuid_map_for_nodes(meta_tsv_gz: Path, target_nodes: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    if not meta_tsv_gz.exists() or not target_nodes:
        return out
    with gzip.open(meta_tsv_gz, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid = int(parts[0])
            if nid in target_nodes:
                out[nid] = parts[2]
    return out


def _compute_gt_funnel(
    *,
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_scores: np.ndarray,
    node_types: np.ndarray,
    node_template_ids: np.ndarray,
    train_tpl_counts: dict[int, int],
    tau_ev: float,
    beta: float,
    subgraphs: list[dict[str, Any]],
    alerted_nodes: set[int],
    gt_active_nids: set[int],
    active_universe: np.ndarray,
) -> dict[str, Any]:
    """Compute exact 5-stage deduplicated GT funnel and verify alert upper bound."""
    uniq = active_universe
    gamma, _ = compute_gamma_and_train_counts_from_ids(
        uniq, node_types, node_template_ids, train_tpl_counts, beta=beta
    )
    s_pos = np.searchsorted(uniq, te_src)
    d_pos = np.searchsorted(uniq, te_dst)
    gs = gamma[s_pos]
    gd = gamma[d_pos]
    sc64 = te_scores.astype(np.float64, copy=False)
    pos = sc64 > 0.0
    asrc = np.where(pos, sc64 * gs, sc64)
    adst = np.where(pos, sc64 * gd, sc64)
    edge_eff = np.where(pos, sc64 * np.sqrt(gs * gd), sc64)
    cand_mask = (edge_eff > tau_ev) & (np.maximum(asrc, adst) > tau_ev)

    c_idx = np.flatnonzero(cand_mask)
    cand_ep_set: set[int] = set()
    self_active_set: set[int] = set()
    if c_idx.size > 0:
        cs = te_src[c_idx]
        cd = te_dst[c_idx]
        cas = asrc[c_idx]
        cad = adst[c_idx]
        cand_ep_set.update(np.unique(np.concatenate([cs, cd])).tolist())
        sa_s = cs[cas > tau_ev]
        sa_d = cd[cad > tau_ev]
        if sa_s.size > 0:
            self_active_set.update(np.unique(sa_s).tolist())
        if sa_d.size > 0:
            self_active_set.update(np.unique(sa_d).tolist())

    qual_comp_nodes: set[int] = set()
    for sg in subgraphs:
        qual_comp_nodes.update(int(w) for w in sg["active_nodes"])

    gt_stage0 = set(gt_active_nids)
    gt_stage1 = gt_stage0 & cand_ep_set
    gt_stage2 = gt_stage0 & self_active_set
    gt_stage3 = gt_stage0 & qual_comp_nodes
    gt_stage4 = gt_stage0 & alerted_nodes

    overflow_all = alerted_nodes - self_active_set
    overflow_gt = gt_stage4 - gt_stage2

    return {
        "n_candidate_edges_check": int(c_idx.size),
        "all_candidate_endpoint_nodes": len(cand_ep_set),
        "all_self_attr_active_nodes": len(self_active_set),
        "all_qualifying_comp_nodes": len(qual_comp_nodes),
        "all_alerted_nodes": len(alerted_nodes),
        "alert_overflow_above_self_active_all": len(overflow_all),
        "alert_overflow_above_self_active_gt": len(overflow_gt),
        "gt_stage0_active": len(gt_stage0),
        "gt_stage1_candidate_endpoint": len(gt_stage1),
        "gt_stage2_self_attr_above_tau_ev": len(gt_stage2),
        "gt_stage3_in_qualifying_comp": len(gt_stage3),
        "gt_stage4_alerted_tp": len(gt_stage4),
        "gt_stage1_nids": sorted(gt_stage1),
        "gt_stage2_nids": sorted(gt_stage2),
        "gt_stage3_nids": sorted(gt_stage3),
        "gt_stage4_nids": sorted(gt_stage4),
    }


def run_stage1_train(
    *,
    dataset: str,
    seed: int,
    out_dir: Path,
    cache_root: Path,
    device: torch.device,
    overlay_path: Path = DEFAULT_OVERLAY,
    epochs_override: int | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    t0 = perf_counter()
    train_start_wall = time.time()
    out_dir = _assert_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_root) / dataset

    det_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _dira._configure_train_determinism(seed)
        _dira._reset_cuda_peak_stats(device)

        # Verify P3 cache integrity BEFORE training (never touch compact_test.npz!)
        cache_mf = _verify_cache_hashes(
            cache_dir,
            (
                "compact_train.npz",
                "compact_val.npz",
                "node_features.npy",
                "node_types.npy",
                "node_template_ids.npy",
                "time_statistics.json",
                "clusterer.json",
                "node_clusters.npy",
                "triplet_weights.npy",
            ),
        )
        cfg = _base.load_phase2_cfg(
            dataset, out_dir / "_cfg_unused", overlay_path=overlay_path, epochs=epochs_override
        )
        p2 = cfg.phase2_semantic
        eff_epochs = int(cfg.detection.gnn_training.num_epochs)
        train_bs = int(cfg.detection.gnn_training.encoder.batch_size)
        val_bs = int(getattr(p2, "val_batch_size", 2048))
        test_bs = int(getattr(p2, "test_batch_size", 2048))
        if val_bs != test_bs:
            raise ValueError(f"val_batch_size ({val_bs}) != test_batch_size ({test_bs})")
        ema_decay = float(getattr(p2, "ema_decay", 0.995))
        sel_min_ep = min(int(getattr(p2, "selection_min_epoch", 2)), eff_epochs)
        lambda_cons = float(getattr(p2, "static_kl_weight", 0.10))
        cls_wd = float(getattr(cfg.detection.gnn_training, "classifier_weight_decay", 1e-3))
        default_wd = float(cfg.detection.gnn_training.weight_decay)

        # Load frozen TRAIN-only clusterer, clusters, triplet weights, and Qpos TimeGapStatistics
        clusterer_path = cache_dir / "clusterer.json"
        clusters_path = cache_dir / "node_clusters.npy"
        weights_path = cache_dir / "triplet_weights.npy"
        ts_path = cache_dir / "time_statistics.json"

        clusterer = SemanticPrototypeClusterer.from_dict(json.loads(clusterer_path.read_text(encoding="utf-8")))
        clusters = np.load(clusters_path)
        triplet_weights = np.load(weights_path)
        tgs = TimeGapStatistics.load(str(ts_path))
        ts_meta = json.loads(ts_path.read_text(encoding="utf-8"))

        # Re-seed right before model init so model initialization depends solely on `seed`
        _dira._configure_train_determinism(seed)
        history = Phase2FastHistory(
            cache_dir,
            clusters,
            device,
            train_limit=train_limit,
            val_limit=val_limit,
        )
        model = _base.build_phase2_model_from_cache(
            cfg, history, clusterer, triplet_weights, device, time_gap_statistics=tgs
        )

        # Verify live MultiScaleNeighborLoader loaded exact P3 Qpos nanosecond boundaries!
        nl = model.encoder.neighbor_loader
        exp_ns = ts_meta.get("scale_boundaries_ns")
        if exp_ns is not None:
            if int(nl.tau_short_ns) != int(exp_ns[0]) or int(nl.tau_medium_ns) != int(exp_ns[1]):
                raise AssertionError(
                    f"Sampler loaded wrong boundaries: ({nl.tau_short_ns}, {nl.tau_medium_ns}) vs expected {exp_ns[:2]}"
                )
        sampler_meta = {
            "tau_short_ns": int(nl.tau_short_ns),
            "tau_medium_ns": int(nl.tau_medium_ns),
            "tau_extreme_ns": int(exp_ns[2]) if (exp_ns and len(exp_ns) > 2) else None,
            "candidate_capacity": int(nl.history_store.candidate_capacity),
            "budgets": [int(nl.short_budget), int(nl.medium_budget), int(nl.long_budget)],
            "scale_mode": str(ts_meta.get("protocol_mode", "Qpos")),
        }

        contract_check = _dira._verify_dira_contract(model, history)
        optimizer, opt_audit = _dira.build_dira_optimizer_and_audit(
            model,
            lr=float(cfg.detection.gnn_training.lr),
            classifier_weight_decay=cls_wd,
            default_weight_decay=default_wd,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, eff_epochs),
            eta_min=float(getattr(cfg.detection.gnn_training, "lr_min", 1e-5)),
        )
        ema_params = _dira._clone_ema_params(model)

        overlay_sha = _sha256_file(overlay_path.resolve())
        input_sig = {
            "dataset": dataset,
            "seed": int(seed),
            "overlay_sha256": overlay_sha,
            "compact_train_sha256": cache_mf["sha256"]["compact_train.npz"],
            "compact_val_sha256": cache_mf["sha256"]["compact_val.npz"],
            "node_features_sha256": cache_mf["sha256"]["node_features.npy"],
            "clusterer_sha256": cache_mf["sha256"]["clusterer.json"],
            "time_statistics_sha256": cache_mf["sha256"]["time_statistics.json"],
        }

        last_resumable_path = out_dir / "last_resumable.pt"
        best_ckpt_path = out_dir / "best_ema.pt"
        start_epoch = 1
        best_val_lt = float("inf")
        best_epoch = -1
        epochs_history: list[dict[str, Any]] = []
        resumed_from_epoch: int | None = None

        if resume and last_resumable_path.exists():
            ck = load_last_resumable(last_resumable_path, map_location="cpu")
            ck_sig = ck.get("extra_meta", {}).get("input_signature", {})
            if ck_sig != input_sig:
                raise ValueError(f"Resume signature mismatch in {last_resumable_path}: {ck_sig} != {input_sig}")
            model.load_state_dict(ck["model_state_dict"])
            if ck["ema_state_dict"] is not None:
                for k_name, p_ema in ema_params.items():
                    p_ema.copy_(ck["ema_state_dict"][k_name].to(device))
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            if ck["scheduler_state_dict"] is not None:
                scheduler.load_state_dict(ck["scheduler_state_dict"])
            best_val_lt = float(ck["best_val_metric"])
            best_epoch = int(ck["best_epoch"])
            epochs_history = list(ck.get("extra_meta", {}).get("epochs_history", []))
            resumed_from_epoch = int(ck["completed_epoch"])
            start_epoch = resumed_from_epoch + 1
            restore_rng_state(ck["rng_state"])
            print(
                f"[TC6-P3-G11 RESUME] {dataset} S{seed} restored completed_epoch={resumed_from_epoch} "
                f"(best_ep={best_epoch}, best_val_lt={best_val_lt:.6f}) -> continuing from epoch {start_epoch}",
                flush=True,
            )

        train_n = history.split_size("train")
        hidden_dim = int(model.edge_decoder.final_linear_layer().in_features)
        print(
            f"[TC6-P3-G11 Train] {dataset} S{seed} pid={os.getpid()} dev={device} ep={start_epoch}..{eff_epochs} "
            f"train_n={train_n:,} val_n={history.split_size('val'):,} "
            f"Qpos=({sampler_meta['tau_short_ns']/1e9:.3f}s,{sampler_meta['tau_medium_ns']/1e9:.3f}s) "
            f"wd=({cls_wd},0,{default_wd}) det=True",
            flush=True,
        )

        for ep in range(start_epoch, eff_epochs + 1):
            model.reset_state()
            model.train()
            ep_t0 = perf_counter()
            ep_lr = float(optimizer.param_groups[0]["lr"])

            loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            type_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            sem_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            cons_ev_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            asym_cnt_t = torch.zeros((), dtype=torch.int64, device=device)
            seen = 0
            n_batches = 0

            for batch_idx, batch in enumerate(history.batches("train", batch_size=train_bs, allow_test=False), 1):
                optimizer.zero_grad(set_to_none=True)
                out = model(batch, history, inference=False, update_history=True, return_diagnostics=False)
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                _dira._update_ema_params(model, ema_params, ema_decay)

                k = batch.num_events
                seen += k
                n_batches += 1
                with torch.no_grad():
                    loss_d = loss.detach().to(torch.float64)
                    if not torch.isfinite(loss_d):
                        raise FloatingPointError(f"Non-finite training loss at ep={ep} step={batch_idx}")
                    loss_sum_t += loss_d * k
                    type_sum_t += out["loss_type"].detach().to(torch.float64) * k
                    sem_sum_t += out["loss_semantic"].detach().to(torch.float64) * k
                    cons_ev_sum_t += out["loss_cons"].detach().to(torch.float64) * k
                    asym_cnt_t += out["asym_mask_count"].detach().to(torch.int64)

                if batch_idx % 5000 == 0:
                    el = max(perf_counter() - ep_t0, 1e-6)
                    print(
                        f"  [{dataset} S{seed} Ep {ep}/{eff_epochs} step {batch_idx}] "
                        f"seen={seen:,}/{train_n:,} ({100.0*seen/max(train_n,1):.1f}%) "
                        f"ev/s={seen/el:.0f} lt={float(type_sum_t.item()/seen):.4f}",
                        flush=True,
                    )

            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_sec = perf_counter() - ep_t0

            train_weighted_loss = float(loss_sum_t.item() / max(seen, 1))
            train_lt = float(type_sum_t.item() / max(seen, 1))
            train_sem = float(sem_sum_t.item() / max(seen, 1))
            train_cons = float(cons_ev_sum_t.item() / max(seen, 1))
            train_asym_ratio = float(asym_cnt_t.item() / max(seen, 1))

            raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema_sd = _dira._build_ema_state_dict(model, ema_params)
            cls_ema_stats = _dira._classifier_weight_bias_stats(ema_sd)

            # In-train EMA VAL evaluation (det=True, val_bs=2048, after TRAIN commit-only replay)
            model.load_state_dict(ema_sd)
            model.eval()
            model.reset_state()
            val_t0 = perf_counter()
            with torch.no_grad():
                _base._replay_commit_only(model, history, ("train",), batch_size=8192)
                val_buf, val_tel = _score_split_lossless(model, history, "val", batch_size=val_bs, allow_test=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_sec = perf_counter() - val_t0
            model.load_state_dict(raw_sd)

            val_lt = float(val_buf["loss_type"].astype(np.float64).mean())
            val_sem = float(val_buf["loss_semantic"].astype(np.float64).mean())
            val_lt_max = float(val_buf["loss_type"].max())
            del val_buf
            if not math.isfinite(val_lt):
                raise FloatingPointError(f"Non-finite VAL loss_type at epoch {ep}")

            selected_now = False
            if ep >= sel_min_ep and (
                val_lt < best_val_lt - 1e-12 or (abs(val_lt - best_val_lt) <= 1e-12 and ep > best_epoch)
            ):
                best_val_lt = val_lt
                best_epoch = ep
                selected_now = True
                tmp_best = best_ckpt_path.with_suffix(f".pt.tmp.{os.getpid()}")
                torch.save(
                    {
                        "schema": "mstc_phase2b_best_ema_v1",
                        "dataset": dataset,
                        "seed": int(seed),
                        "epoch": ep,
                        "weight_source": "ema",
                        "ema_decay": ema_decay,
                        "model_state_dict": ema_sd,
                        "val_loss_type_ema_det_true": val_lt,
                        "val_loss_semantic_ema_det_true": val_sem,
                        "input_signature": input_sig,
                    },
                    tmp_best,
                )
                os.replace(tmp_best, best_ckpt_path)

            mem = _mem_stats(device)
            rec = {
                "epoch": ep,
                "lr": ep_lr,
                "train_events": seen,
                "train_seconds": round(train_sec, 3),
                "train_events_per_sec": round(seen / max(train_sec, 1e-6), 2),
                "val_events": int(history.split_size("val")),
                "val_seconds": round(val_sec, 3),
                "val_events_per_sec": round(history.split_size("val") / max(val_sec, 1e-6), 2),
                "train_weighted_loss": train_weighted_loss,
                "train_loss_type": train_lt,
                "train_loss_semantic": train_sem,
                "train_loss_cons": train_cons,
                "train_asym_mask_ratio": round(train_asym_ratio, 6),
                "val_loss_type_ema": val_lt,
                "val_loss_semantic_ema": val_sem,
                "val_loss_type_max_ema": val_lt_max,
                "val_ema_telemetry": val_tel,
                "classifier_ema": cls_ema_stats,
                "selected_as_best": selected_now,
                **mem,
            }
            epochs_history.append(rec)

            # Atomic epoch-boundary lightweight last_resumable.pt (STRICTLY NO HistoryStore!)
            save_last_resumable_atomic(
                last_resumable_path,
                epoch=ep,
                model_state_dict=raw_sd,
                ema_state_dict=ema_sd,
                optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict(),
                best_val_metric=best_val_lt,
                best_epoch=best_epoch,
                sampler_meta=sampler_meta,
                extra_meta={
                    "input_signature": input_sig,
                    "epochs_history": epochs_history,
                    "amp_scaler": None,
                },
            )
            print(
                f"[{dataset} S{seed} Ep {ep}/{eff_epochs} lr={ep_lr:.2e}] "
                f"train={rec['train_events_per_sec']:.0f}ev/s ({train_sec:.1f}s) "
                f"lt={train_lt:.4f} sem={train_sem:.4f} cons={train_cons:.4f} | "
                f"val_ema={val_sec:.1f}s lt={val_lt:.6f} (max={val_lt_max:.2f}) "
                f"vram_alloc={mem.get('peak_cuda_allocated_mib')}MiB rss={mem.get('peak_rss_mib')}MiB"
                + (" *BEST*" if selected_now else ""),
                flush=True,
            )

        for w in caught:
            msg = f"{w.category.__name__}: {w.message}"
            if msg not in det_warnings:
                det_warnings.append(msg)

    assert best_epoch >= sel_min_ep and best_ckpt_path.exists()
    if history.test_opened:
        raise RuntimeError("SECURITY VIOLATION: TEST split opened during Stage 1 training!")

    train_end_wall = time.time()
    manifest = {
        "stage": "STAGE1_TRAIN_COMPLETE_NO_TEST",
        "version": str(cfg.experiment_identity.semantics_version),
        "git_commit_sha": _git_rev_parse("HEAD"),
        "software_versions": _dira._software_versions(),
        "overlay_path": str(overlay_path.resolve()),
        "overlay_sha256": overlay_sha,
        "dataset": dataset,
        "seed": int(seed),
        "train_pid": int(os.getpid()),
        "train_ppid": int(os.getppid()),
        "train_start_time": train_start_wall,
        "train_end_time": train_end_wall,
        "train_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "determinism_warnings": det_warnings,
        "resumed_from_epoch": resumed_from_epoch,
        "cache_dir": str(cache_dir),
        "test_read": False,
        "train_batch_size": train_bs,
        "val_batch_size": val_bs,
        "test_batch_size": test_bs,
        "ema_decay": ema_decay,
        "static_kl_weight": lambda_cons,
        "sampler_meta": sampler_meta,
        "input_signature": input_sig,
        "selection_policy": f"argmin_val_loss_type_ema_ep_{sel_min_ep}_to_{eff_epochs}",
        "best_epoch": int(best_epoch),
        "best_val_loss_type_ema_det_true": float(best_val_lt),
        "best_ema_path": str(best_ckpt_path),
        "last_resumable_path": str(last_resumable_path),
        "last_resumable_bytes": int(last_resumable_path.stat().st_size),
        "best_ema_bytes": int(best_ckpt_path.stat().st_size),
        "clusterer_path": str(clusterer_path),
        "node_clusters_path": str(clusters_path),
        "triplet_weights_path": str(weights_path),
        "time_statistics_path": str(ts_path),
        "contract_check": contract_check,
        "optimizer_param_group_audit": opt_audit,
        "epochs_history": epochs_history,
        "total_wall_seconds": round(perf_counter() - t0, 3),
        "memory_stats": _mem_stats(device),
        "sha256": {
            "best_ema": _sha256_file(best_ckpt_path),
            "last_resumable": _sha256_file(last_resumable_path),
            "clusterer": _sha256_file(clusterer_path),
            "triplet_weights": _sha256_file(weights_path),
            "time_statistics": _sha256_file(ts_path),
        },
    }
    _write_json_atomic(out_dir / "stage1_train_manifest.json", manifest)
    print(
        f"[Stage1 DONE] {dataset} S{seed} pid={os.getpid()} best_ep={best_epoch} "
        f"val_lt_detT={best_val_lt:.6f} wall={manifest['total_wall_seconds']:.1f}s "
        f"last_resumable={manifest['last_resumable_bytes']/1048576:.2f}MiB",
        flush=True,
    )
    del history, model, optimizer, ema_params
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return manifest


def run_stage2_evaluate(
    *,
    dataset: str,
    run_dir: Path,
    device: torch.device,
    test_limit: int | None = None,
    allow_same_pid: bool = False,
) -> dict[str, Any]:
    eval_start_wall = time.time()
    t0 = perf_counter()

    _dira._configure_eval_nondeterministic()
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Stage 2 isolated evaluation MUST have deterministic_algorithms=False")

    run_dir = _assert_safe_output_dir(run_dir)
    s1_path = run_dir / "stage1_train_manifest.json"
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    if s1.get("dataset") != dataset or s1.get("test_read") is not False:
        raise ValueError(f"Invalid stage1_train_manifest.json in {s1_path}")
    if (not allow_same_pid) and int(s1["train_pid"]) == int(os.getpid()):
        raise RuntimeError("Stage 2 evaluation MUST run in a separate fresh Python subprocess!")
    if eval_start_wall < float(s1["train_end_time"]):
        raise RuntimeError("Stage 2 started before Stage 1 finished!")

    # Strict SHA-256 verification BEFORE touching TEST
    for key, pkey in (
        ("best_ema", "best_ema_path"),
        ("clusterer", "clusterer_path"),
        ("triplet_weights", "triplet_weights_path"),
        ("time_statistics", "time_statistics_path"),
    ):
        actual = _sha256_file(Path(s1[pkey]))
        if actual != s1["sha256"][key]:
            raise ValueError(f"Stage 1 SHA-256 mismatch for {key}: {actual} != {s1['sha256'][key]}")

    cache_dir = Path(s1["cache_dir"])
    cache_mf = _verify_cache_hashes(
        cache_dir,
        (
            "compact_train.npz",
            "compact_val.npz",
            "compact_test.npz",
            "node_features.npy",
            "node_types.npy",
            "node_template_ids.npy",
            "train_template_counts.json",
            "time_statistics.json",
            "clusterer.json",
            "node_clusters.npy",
            "triplet_weights.npy",
        ),
    )

    overlay_path = Path(s1["overlay_path"])
    val_bs = int(s1["val_batch_size"])
    test_bs = int(s1["test_batch_size"])
    assert val_bs == test_bs == 2048

    cfg = _base.load_phase2_cfg(dataset, run_dir / "_eval_cfg_unused", overlay_path=overlay_path)
    clusterer = SemanticPrototypeClusterer.from_dict(
        json.loads(Path(s1["clusterer_path"]).read_text(encoding="utf-8"))
    )
    clusters = np.load(s1["node_clusters_path"])
    triplet_weights = np.load(s1["triplet_weights_path"])
    tgs = TimeGapStatistics.load(s1["time_statistics_path"])

    if device.type == "cuda":
        torch.cuda.empty_cache()
    _dira._reset_cuda_peak_stats(device)

    history = Phase2FastHistory(cache_dir, clusters, device, test_limit=test_limit)
    model = _base.build_phase2_model_from_cache(
        cfg, history, clusterer, triplet_weights, device, time_gap_statistics=tgs
    )
    ckpt = torch.load(s1["best_ema_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.reset_state()

    # Step 2A: Continuous TRAIN (commit) -> VAL (score+commit, det=False) strictly before TEST
    t_tr_rep = perf_counter()
    train_replay_counts = _base._replay_commit_only(model, history, ("train",), batch_size=8192)
    train_replay_sec = perf_counter() - t_tr_rep
    assert not history.test_opened

    t_val_inf = perf_counter()
    val_scores, val_tel = _score_split_lossless(model, history, "val", batch_size=val_bs, allow_test=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    val_inf_sec = perf_counter() - t_val_inf
    assert not history.test_opened

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    val_scores_mf = save_chunked_scores_lossless_and_verify(
        eval_dir / "val_scores",
        val_scores,
        split="val",
        dataset=dataset,
        compact_npz_path=cache_dir / "compact_val.npz",
        compact_npz_sha256=cache_mf["sha256"]["compact_val.npz"],
        batch_size=val_bs,
    )

    val_lt_det_false = float(val_scores["loss_type"].astype(np.float64).mean())
    val_lt_det_true = float(s1["best_val_loss_type_ema_det_true"])

    # Step 2B: CPU G11_reset VAL Calibration & Freeze STRICTLY BEFORE OPENING TEST
    t_val_cal = perf_counter()
    node_types = np.load(cache_dir / "node_types.npy")
    node_template_ids = np.load(cache_dir / "node_template_ids.npy")
    tr_tpl_raw = json.loads((cache_dir / "train_template_counts.json").read_text(encoding="utf-8"))
    train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}

    with np.load(cache_dir / "compact_val.npz") as vc:
        val_src = vc["src"][: val_scores["loss_type"].size].astype(np.int64, copy=False)
        val_dst = vc["dst"][: val_scores["loss_type"].size].astype(np.int64, copy=False)
        val_t = vc["t"][: val_scores["loss_type"].size].astype(np.int64, copy=False)
        assert np.array_equal(vc["event_index"][: val_scores["loss_type"].size], val_scores["event_index"])

    det = _make_g11_detector(cfg)
    cal = det.fit_val_only(
        train_tpl_counts=train_tpl_counts,
        node_types=node_types,
        node_template_ids=node_template_ids,
        val_src=val_src,
        val_dst=val_dst,
        val_t=val_t,
        val_scores=val_scores["loss_type"],
        batch_size=val_bs,
        degree_continuity="D1_reset",
        use_native_degree_tracker=True,
    )
    val_cal_sec = perf_counter() - t_val_cal
    assert not history.test_opened, "SECURITY VIOLATION: TEST opened before calibration freeze!"

    cal_manifest = {
        "stage": "FROZEN_VAL_CALIBRATION_G11_RESET",
        "dataset": dataset,
        "seed": int(s1["seed"]),
        "best_epoch": int(s1["best_epoch"]),
        "test_read": False,
        "val_batch_size": val_bs,
        "val_events": int(val_scores["loss_type"].size),
        "val_loss_type_ema_det_true": val_lt_det_true,
        "val_loss_type_ema_det_false": val_lt_det_false,
        "val_det_abs_diff": abs(val_lt_det_false - val_lt_det_true),
        "val_telemetry_det_false": val_tel,
        "val_scores_manifest_sha256": val_scores_mf["manifest_sha256"],
        "calibration": cal,
        "val_inference_seconds": round(val_inf_sec, 3),
        "val_calibration_cpu_seconds": round(val_cal_sec, 3),
    }
    cal_manifest_path = eval_dir / "frozen_calibration_manifest.json"
    _write_json_atomic(cal_manifest_path, cal_manifest)
    cal_manifest_sha = _sha256_file(cal_manifest_path)

    # Free VAL arrays before running TEST inference
    del val_scores, val_src, val_dst, val_t
    gc.collect()

    # Step 2C: Continuous Post-(TRAIN->VAL) -> TEST Inference (det=False)
    t_test_inf = perf_counter()
    test_scores, test_tel = _score_split_lossless(model, history, "test", batch_size=test_bs, allow_test=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_inf_sec = perf_counter() - t_test_inf
    assert history.test_opened
    eval_gpu_mem = _mem_stats(device)

    # Release GPU model & HistoryStore immediately before CPU TEST streaming detection
    del history, model, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    test_scores_mf = save_chunked_scores_lossless_and_verify(
        eval_dir / "test_scores",
        test_scores,
        split="test",
        dataset=dataset,
        compact_npz_path=cache_dir / "compact_test.npz",
        compact_npz_sha256=cache_mf["sha256"]["compact_test.npz"],
        batch_size=test_bs,
    )

    # Step 2D: CPU G11_reset TEST Streaming Detection (fresh D1_reset tracker) & Pre-GT Freeze
    t_test_s3 = perf_counter()
    with np.load(cache_dir / "compact_test.npz") as tc:
        n_te = int(test_scores["loss_type"].size)
        te_src = tc["src"][:n_te].astype(np.int64, copy=False)
        te_dst = tc["dst"][:n_te].astype(np.int64, copy=False)
        te_t = tc["t"][:n_te].astype(np.int64, copy=False)
        assert np.array_equal(tc["event_index"][:n_te], test_scores["event_index"])

    tau_ev = float(cal["tau_ev"])
    tau_high = float(cal["tau_high"])
    te_res = det.run_stream(
        src=te_src,
        dst=te_dst,
        t_ns=te_t,
        event_scores=test_scores["loss_type"],
        node_types=node_types,
        node_template_ids=node_template_ids,
        train_tpl_counts=train_tpl_counts,
        tau_ev=tau_ev,
        tau_high=tau_high,
        batch_size=test_bs,
        flush_at_end=True,
        use_native_degree_tracker=True,
    )
    test_s3_sec = perf_counter() - t_test_s3

    pred_npz_path = eval_dir / "frozen_predictions.npz"
    np.savez(
        pred_npz_path,
        node_ids=te_res["node_ids"],
        y_hat=te_res["y_hat"],
        node_scores=te_res["node_scores"],
        node_asym_max=te_res["node_asym_max"],
    )

    subgraphs_sorted = sorted(
        te_res["subgraphs"],
        key=lambda r: (-float(r["max_active_node_score"]), -float(r["energy"]), int(r["comp_id"])),
    )
    sg_json_path = eval_dir / "frozen_subgraphs.json"
    _write_json_atomic(
        sg_json_path,
        {
            "ground_truth_opened": False,
            "dataset": dataset,
            "seed": int(s1["seed"]),
            "degree_continuity": "D1_reset",
            "peak_mode": det.peak_mode,
            "guard_cn_seed_endpoint_nonhub": det.guard_cn_seed_endpoint_nonhub,
            "guard_cn_bridge_recheck_at_merge": det.guard_cn_bridge_recheck_at_merge,
            "tau_ev": tau_ev,
            "tau_high": tau_high,
            "n_candidate_edges": int(te_res["n_candidate_edges"]),
            "n_qualifying_subgraphs": len(subgraphs_sorted),
            "n_settled_before_eof": int(te_res["n_settled_before_eof"]),
            "n_unsettled_at_end": int(te_res["n_unsettled_at_end"]),
            "n_alerted_subgraphs": sum(1 for g in subgraphs_sorted if int(g["alert_peak_anchor"]) == 1),
            "direct_bridge_merges": int(te_res["direct_bridge_merges"]),
            "cn_bridge_merges": int(te_res["cn_bridge_merges"]),
            "span_rejected_merges": int(te_res["span_rejected_merges"]),
            "bridge_diagnostics": te_res["bridge_diagnostics"],
            "alerted_nodes_first_ts": {str(k): int(v) for k, v in te_res["alerted_nodes_first_ts"].items()},
            "subgraphs_sorted_by_peak": subgraphs_sorted,
        },
    )

    pred_manifest_path = eval_dir / "frozen_test_predictions_manifest.json"
    _write_json_atomic(
        pred_manifest_path,
        {
            "ground_truth_opened": False,
            "dataset": dataset,
            "seed": int(s1["seed"]),
            "best_epoch": int(s1["best_epoch"]),
            "stage1_manifest_sha256": _sha256_file(s1_path),
            "calibration_manifest_sha256": cal_manifest_sha,
            "test_scores_manifest_sha256": test_scores_mf["manifest_sha256"],
            "sha256": {
                "frozen_predictions": _sha256_file(pred_npz_path),
                "frozen_subgraphs": _sha256_file(sg_json_path),
            },
        },
    )

    # Step 2E: STRICTLY POST-FREEZE Ground Truth Evaluation, Funnel & Scenario Coverage
    gt_info = json.loads((cache_dir / "gt_neutral.json").read_text(encoding="utf-8"))
    node_ids = te_res["node_ids"]
    y_hat = te_res["y_hat"]
    node_scores = te_res["node_scores"]
    node_asym_max = te_res["node_asym_max"]
    active_set = set(node_ids.tolist())

    gt_all_mapped = set(int(x) for x in gt_info["gt_mapped_nids"])
    gt_active = gt_all_mapped & active_set
    if test_limit is None:
        assert len(gt_active) == int(gt_info["gt_in_fused_test_count"]), (
            f"GT active count mismatch: {len(gt_active)} != {gt_info['gt_in_fused_test_count']}"
        )
        assert int(node_ids.size) == int(gt_info["fused_test_active_universe_size"]), (
            f"Universe size mismatch: {node_ids.size} != {gt_info['fused_test_active_universe_size']}"
        )

    y_true = np.array([1 if int(n) in gt_active else 0 for n in node_ids.tolist()], dtype=np.int8)

    # Deterministic UUID tie-ranking for ADP
    uuid_map = _load_uuid_map_for_nodes(cache_dir / "nodes_meta.tsv.gz", active_set)
    test_uuids = np.array([uuid_map.get(int(n), f"{int(n):010d}") for n in node_ids.tolist()], dtype=object)
    uuid_order = np.argsort(test_uuids.astype(str))
    tie_rank = np.empty(node_ids.size, dtype=np.int64)
    tie_rank[uuid_order] = np.arange(node_ids.size, dtype=np.int64)

    node2attacks: dict[int, set[int]] = defaultdict(set)
    scen_names = sorted(gt_info["scenarios"].keys())
    for aid, sname in enumerate(scen_names):
        for nid in gt_info["scenarios"][sname]["in_fused_test_nids"]:
            ni = int(nid)
            if ni in gt_active:
                node2attacks[ni].add(aid)

    cm = compute_classification_metrics(y_true, y_hat, node_scores)
    tp = int(cm["tp"])
    fp = int(cm["fp"])
    fn = int(cm["fn"])
    tn = int(cm["tn"])
    assert tp + fp + fn + tn == int(node_ids.size)
    assert tp + fn == len(gt_active)

    zero_alert = (tp + fp) == 0
    prec_defined = not zero_alert
    mcc_denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc_defined = mcc_denom > 0
    precision = 0.0 if not prec_defined else float(tp / (tp + fp))
    recall = 0.0 if (tp + fn) == 0 else float(tp / (tp + fn))
    f1 = 0.0 if (2 * tp + fp + fn) == 0 else float(2 * tp / (2 * tp + fp + fn))
    mcc = 0.0 if not mcc_defined else float((tp * tn - fp * fn) / math.sqrt(float(mcc_denom)))

    adp_tiered = _dira.compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=y_hat)
    adp_cont = _dira.compute_adp_label_free(node_ids, node_scores, y_true, node2attacks, tie_rank, tier=None)

    alerted_first_ts: dict[int, int] = te_res["alerted_nodes_first_ts"]
    alerted_set = set(alerted_first_ts.keys())
    tp_nids = sorted(alerted_set & gt_active)
    fp_nids = sorted(alerted_set - gt_active)
    first_alert_ts = min(alerted_first_ts.values()) if alerted_first_ts else None
    first_tp_ts = min((alerted_first_ts[n] for n in tp_nids), default=None)
    first_fp_ts = min((alerted_first_ts[n] for n in fp_nids), default=None)

    funnel = _compute_gt_funnel(
        te_src=te_src,
        te_dst=te_dst,
        te_scores=test_scores["loss_type"],
        node_types=node_types,
        node_template_ids=node_template_ids,
        train_tpl_counts=train_tpl_counts,
        tau_ev=tau_ev,
        beta=det.beta,
        subgraphs=subgraphs_sorted,
        alerted_nodes=alerted_set,
        gt_active_nids=gt_active,
        active_universe=node_ids,
    )
    assert funnel["alert_overflow_above_self_active_all"] == 0, (
        f"Alert overflow above Stage-2 self-active upper bound: {funnel['alert_overflow_above_self_active_all']}"
    )

    scenario_cov: dict[str, Any] = {}
    for sname in scen_names:
        s_gt = sorted(set(int(x) for x in gt_info["scenarios"][sname]["in_fused_test_nids"]) & active_set)
        s_tp = [n for n in s_gt if n in alerted_set]
        scenario_cov[sname] = {
            "n_gt_active": len(s_gt),
            "n_tp": len(s_tp),
            "detected": bool(len(s_tp) > 0),
            "tp_nids": s_tp,
            "first_tp_ts_ns": min((alerted_first_ts[n] for n in s_tp), default=None),
        }

    eval_end_wall = time.time()
    metrics = {
        "dataset": dataset,
        "seed": int(s1["seed"]),
        "version": str(cfg.experiment_identity.semantics_version),
        "git_commit_sha": _git_rev_parse("HEAD"),
        "best_epoch": int(s1["best_epoch"]),
        "best_val_loss_type_ema_det_true": val_lt_det_true,
        "best_val_loss_type_ema_det_false": val_lt_det_false,
        "val_det_abs_diff": abs(val_lt_det_false - val_lt_det_true),
        "backend_config": {
            "degree_continuity": "D1_reset",
            "peak_mode": det.peak_mode,
            "guard_cn_seed_endpoint_nonhub": det.guard_cn_seed_endpoint_nonhub,
            "guard_cn_bridge_recheck_at_merge": det.guard_cn_bridge_recheck_at_merge,
            "hub_degree_threshold": det.hub_degree_threshold,
            "hub_train_count_threshold": det.hub_train_count_threshold,
            "bridge_max_deg": det.bridge_max_deg,
            "window_seconds": float(cfg.co_anomaly_head.window_seconds),
            "max_component_span_sec": float(cfg.co_anomaly_head.max_component_span_sec),
            "peak_anchor_alpha": det.peak_anchor_alpha,
        },
        "calibration": {
            "tau_ev": tau_ev,
            "val_comp_peak": cal["val_comp_peak"],
            "val_win1h_top1": cal["val_win1h_top1"],
            "val_win1h_top2": cal["val_win1h_top2"],
            "val_c1f_max_ref": cal["val_c1f_max_ref"],
            "val_peak_source": cal["val_peak_source"],
            "val_empty_components": cal["val_empty_components"],
            "val_qualifying_subgraphs": cal["val_qualifying_subgraphs"],
            "tau_high": tau_high,
        },
        "eval_universe": int(node_ids.size),
        "n_gt_active": len(gt_active),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mcc": round(mcc, 6),
        "precision_defined": prec_defined,
        "mcc_defined": mcc_defined,
        "zero_alert": zero_alert,
        "adp_tiered": round(float(adp_tiered), 6) if math.isfinite(adp_tiered) else None,
        "adp_cont": round(float(adp_cont), 6) if math.isfinite(adp_cont) else None,
        "first_alert_ts_ns": first_alert_ts,
        "first_tp_alert_ts_ns": first_tp_ts,
        "first_fp_alert_ts_ns": first_fp_ts,
        "tp_nids": tp_nids,
        "fp_nids": fp_nids,
        "n_candidate_edges": int(te_res["n_candidate_edges"]),
        "n_qualifying_subgraphs": len(subgraphs_sorted),
        "n_alerted_subgraphs": sum(1 for g in subgraphs_sorted if int(g["alert_peak_anchor"]) == 1),
        "n_settled_before_eof": int(te_res["n_settled_before_eof"]),
        "n_unsettled_at_end": int(te_res["n_unsettled_at_end"]),
        "direct_bridge_merges": int(te_res["direct_bridge_merges"]),
        "cn_bridge_merges": int(te_res["cn_bridge_merges"]),
        "span_rejected_merges": int(te_res["span_rejected_merges"]),
        "bridge_diagnostics": te_res["bridge_diagnostics"],
        "gt_funnel": funnel,
        "scenario_coverage": scenario_cov,
        "test_telemetry_det_false": test_tel,
        "runtime": {
            "subprocess_isolated": bool(int(s1["train_pid"]) != int(os.getpid())),
            "train_pid": int(s1["train_pid"]),
            "eval_pid": int(os.getpid()),
            "train_end_time": float(s1["train_end_time"]),
            "eval_start_time": eval_start_wall,
            "eval_end_time": eval_end_wall,
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "train_replay_events": int(train_replay_counts["train"]),
            "train_replay_seconds": round(train_replay_sec, 3),
            "val_events": int(cal_manifest["val_events"]),
            "val_inference_seconds": round(val_inf_sec, 3),
            "val_calibration_cpu_seconds": round(val_cal_sec, 3),
            "test_events": int(n_te),
            "test_inference_seconds": round(test_inf_sec, 3),
            "test_events_per_sec": round(n_te / max(test_inf_sec, 1e-6), 2),
            "test_cpu_stage3_seconds": round(test_s3_sec, 3),
            "total_eval_wall_seconds": round(perf_counter() - t0, 3),
            "gpu_mem_stats": eval_gpu_mem,
            "end_mem_stats": _mem_stats(torch.device("cpu")),
        },
    }
    _write_json_atomic(eval_dir / "eval_metrics.json", metrics)
    print(
        f"[Stage2 DONE] {dataset} S{s1['seed']} pid={os.getpid()} ep={s1['best_epoch']} | "
        f"TP={tp}/{len(gt_active)} FP={fp} P={precision:.4f} R={recall:.4f} F1={f1:.4f} MCC={mcc:.4f} "
        f"ADP=({metrics['adp_tiered']},{metrics['adp_cont']}) zero_alert={zero_alert} | "
        f"test_inf={test_inf_sec:.1f}s cpu_g11={test_s3_sec:.1f}s "
        f"vram_alloc={eval_gpu_mem.get('peak_cuda_allocated_mib')}MiB",
        flush=True,
    )
    return metrics


def run_all_subprocesses(args: argparse.Namespace) -> None:
    """Orchestrate Stage 1 (`train`) -> full exit -> Stage 2 (`evaluate`) in distinct subprocesses."""
    out_dir = _assert_safe_output_dir(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_manifest = out_dir / "stage1_train_manifest.json"
    eval_metrics = out_dir / "eval" / "eval_metrics.json"

    if args.resume and eval_metrics.exists():
        print(f"[run_all] {args.dataset} S{args.seed} already completed ({eval_metrics}); skipping.", flush=True)
        return

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    if not (args.resume and s1_manifest.exists()):
        cmd1 = [
            sys.executable,
            str(Path(__file__).resolve()),
            "train",
            "--dataset", args.dataset,
            "--seed", str(args.seed),
            "--output", str(out_dir),
            "--cache-root", str(args.cache_root),
            "--overlay", str(args.overlay),
            "--device", args.device,
        ]
        if args.epochs is not None:
            cmd1.extend(["--epochs", str(args.epochs)])
        if args.train_limit is not None:
            cmd1.extend(["--train-limit", str(args.train_limit)])
        if args.val_limit is not None:
            cmd1.extend(["--val-limit", str(args.val_limit)])
        if args.resume:
            cmd1.append("--resume")
        print(f"[run_all] Launching Stage 1 subprocess: {' '.join(cmd1)}", flush=True)
        p1 = subprocess.run(cmd1, env=env, check=False)
        if p1.returncode != 0:
            raise SystemExit(p1.returncode)

    cmd2 = [
        sys.executable,
        str(Path(__file__).resolve()),
        "evaluate",
        "--dataset", args.dataset,
        "--run-dir", str(out_dir),
        "--device", args.device,
    ]
    if args.test_limit is not None:
        cmd2.extend(["--test-limit", str(args.test_limit)])
    print(f"[run_all] Launching Stage 2 isolated subprocess: {' '.join(cmd2)}", flush=True)
    p2 = subprocess.run(cmd2, env=env, check=False)
    if p2.returncode != 0:
        raise SystemExit(p2.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4-5 DirA + P3 + G11_reset runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--seed", type=int, required=True)
    p_tr.add_argument("--output", type=Path, required=True)
    p_tr.add_argument("--cache-root", type=Path, required=True)
    p_tr.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    p_tr.add_argument("--device", default="cuda:0")
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--train-limit", type=int, default=None)
    p_tr.add_argument("--val-limit", type=int, default=None)
    p_tr.add_argument("--resume", action="store_true")

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--dataset", required=True)
    p_ev.add_argument("--run-dir", type=Path, required=True)
    p_ev.add_argument("--device", default="cuda:0")
    p_ev.add_argument("--test-limit", type=int, default=None)
    p_ev.add_argument("--allow-same-pid", action="store_true")

    p_all = sub.add_parser("run_all")
    p_all.add_argument("--dataset", required=True)
    p_all.add_argument("--seed", type=int, required=True)
    p_all.add_argument("--output", type=Path, required=True)
    p_all.add_argument("--cache-root", type=Path, required=True)
    p_all.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    p_all.add_argument("--device", default="cuda:0")
    p_all.add_argument("--epochs", type=int, default=None)
    p_all.add_argument("--train-limit", type=int, default=None)
    p_all.add_argument("--val-limit", type=int, default=None)
    p_all.add_argument("--test-limit", type=int, default=None)
    p_all.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "train":
        run_stage1_train(
            dataset=args.dataset,
            seed=args.seed,
            out_dir=args.output,
            cache_root=args.cache_root,
            device=torch.device(args.device),
            overlay_path=args.overlay,
            epochs_override=args.epochs,
            train_limit=args.train_limit,
            val_limit=args.val_limit,
            resume=args.resume,
        )
    elif args.cmd == "evaluate":
        run_stage2_evaluate(
            dataset=args.dataset,
            run_dir=args.run_dir,
            device=torch.device(args.device),
            test_limit=args.test_limit,
            allow_same_pid=args.allow_same_pid,
        )
    else:
        run_all_subprocesses(args)


if __name__ == "__main__":
    main()
