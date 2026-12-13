#!/usr/bin/env python3
"""Pure-CPU 3-Seed (0/1/2) Evaluation & Report Generator for MSTC-PIDS and Native_ORTHRUS (VMO).

Strictly read-only on all frozen repos & protected artifacts. Writes ONLY under:
  /mnt/datadisk/yby/mstc/main_comparison/local_seeds/

Metrics computed per seed & 3-seed mean +- std (sample std ddof=1):
  TP, FP, Prec, Rec, F1, MCC, AUROC, AUPRC, ADP, VAL 50/50 FP
  + Efficiency: train_wall_sec, infer_sec, infer_ev_s, peak_vram_train_mib, peak_vram_infer_mib

Notes on ADP:
  - Uses exact PIDSMaker / ProvFusion trapezoidal AUC of (% Detected Attacks vs Precision),
    STRICTLY LABEL-FREE (deterministic node_id tie-break; never peeks at y_true).
  - For Native_ORTHRUS (VMO): unstratified continuous `node_max` score descending.
  - For MSTC-PIDS:
      * `adp` (framework-level, following ProvFusion §5.1.3 stratified ranking spirit, label-free):
        Primary key `y_hat` descending (alerted co-anomaly subgraph tier > non-alerted tier),
        secondary key continuous framework `node_scores` descending, tie-break `node_id` ascending.
      * `adp_raw_score`: unstratified continuous framework `node_scores` descending (diagnostic).
  - Never outputs Accuracy.
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import defaultdict
import gc
import glob
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import aggregate_node_scores, orthrus_detect_val_max_kmeans
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

OUT_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds")
P21_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")
FORMAL_SPEC_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"

DATASETS = ("THEIA_E3", "THEIA_E5")
SEEDS = (0, 1, 2)

MSTC_RUN_DIRS = {
    "THEIA_E3": {
        0: P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122",
        1: OUT_ROOT / "mstc_pids" / "THEIA_E3" / "seed1-12epoch",
        2: OUT_ROOT / "mstc_pids" / "THEIA_E3" / "seed2-12epoch",
    },
    "THEIA_E5": {
        0: P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122",
        1: OUT_ROOT / "mstc_pids" / "THEIA_E5" / "seed1-12epoch",
        2: OUT_ROOT / "mstc_pids" / "THEIA_E5" / "seed2-12epoch",
    },
}

NATIVE_ORTHRUS_RUN_DIRS = {
    "THEIA_E3": {
        0: Path("/mnt/datadisk/yby/mstc/artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
        1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
        2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
    },
    "THEIA_E5": {
        0: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
        1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
        2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float(2 * tp / denom)


def safe_metric(val: float) -> float:
    f = float(val)
    return 0.0 if (math.isnan(f) or not math.isfinite(f)) else f


def compute_adp_label_free(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tier: np.ndarray | None = None,
) -> float:
    """Compute Average Detection Precision (ADP) matching PIDSMaker/ProvFusion integral,
    with STRICTLY LABEL-FREE deterministic tie-breaking (never uses y_true to sort).

    When `tier` is provided (e.g., binary y_hat for MSTC-PIDS framework-level stratified ADP),
    sorts by (-tier, -scores, +node_ids). Otherwise sorts by (-scores, +node_ids).
    """
    n = len(node_ids)
    assert len(scores) == n and len(y_true) == n
    if tier is not None:
        # np.lexsort sorts by last key first -> primary: -tier, secondary: -scores, tertiary: node_ids
        order = np.lexsort((node_ids.astype(np.int64), -scores.astype(np.float64), -tier.astype(np.int64)))
    else:
        order = np.lexsort((node_ids.astype(np.int64), -scores.astype(np.float64)))

    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]

    total_attacks = len({a for aset in node2attacks.values() for a in aset})
    assert total_attacks > 0, "Empty attack mapping"

    # Fast vectorized prefix TP / precision, then scan only needed positions for attack detection
    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    idx_1based = np.arange(1, n + 1, dtype=np.float64)
    prec_arr = tp_cum / idx_1based

    # Track detected attacks percentage across prefix
    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    all_detected_idx = n
    # Only nodes in node2attacks can change len(detected_attacks)
    atk_node_set = set(node2attacks.keys())
    cur_pct = 0.0
    for i in range(n):
        nid = int(sorted_nodes[i])
        if nid in atk_node_set:
            detected_attacks.update(node2attacks[nid])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                all_detected_idx = i
                break
        det_pct[i] = cur_pct

    # Group duplicate precision values by taking max detected_attacks_percentage, starting from (0.0, 0.0)
    precision_to_max: dict[float, float] = {0.0: 0.0}
    # Fast path: where det_pct == 100.0 after all_detected_idx, only max precision matters — actually
    # precision can vary at every position, so iterate efficiently over unique/changed pairs
    # Vectorized grouping via sorting by precision:
    prec_all = np.empty(n + 1, dtype=np.float64)
    pct_all = np.empty(n + 1, dtype=np.float64)
    prec_all[0] = 0.0
    pct_all[0] = 0.0
    prec_all[1:] = prec_arr
    pct_all[1:] = det_pct

    p_order = np.argsort(prec_all, kind="mergesort")
    p_sorted = prec_all[p_order]
    y_sorted = pct_all[p_order]

    # Segment boundaries where precision changes
    change = np.empty(len(p_sorted), dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    seg_starts = np.nonzero(change)[0]
    unique_precisions = p_sorted[seg_starts]
    max_pcts = np.maximum.reduceat(y_sorted, seg_starts)

    auc = float(np.trapz(max_pcts, unique_precisions) / 100.0)
    return auc


def load_frozen_spec() -> dict[str, Any]:
    spec_doc = json.loads(FORMAL_SPEC_PATH.read_text(encoding="utf-8"))
    h = spec_doc["shared_co_anomaly_head_v2_2"]
    assert h["score_channel"] == "loss_type"
    assert h["subgraph_gating_mode"] == "peak_anchor_asym"
    assert abs(float(h["peak_anchor_alpha"]) - 1.05) < 1e-9
    return {
        "use_asym_attr": bool(h["use_asym_attr"]),
        "use_co_subgraph": bool(h["use_co_subgraph"]),
        "decay_positive_only": bool(h["decay_positive_only"]),
        "edge_familiarity_damping": bool(h["edge_familiarity_damping"]),
        "use_template_dedup": bool(h["use_template_dedup"]),
        "energy_mode": str(h["energy_mode"]),
        "energy_top_m": int(h["energy_top_m"]),
        "energy_eta": float(h["energy_eta"]),
        "energy_c_max": int(h["energy_c_max"]),
        "enable_causal_bridge": bool(h["enable_causal_bridge"]),
        "bridge_max_deg": int(h["bridge_max_deg"]),
        "bridge_subject_or_unseen_only": bool(h["bridge_subject_or_unseen_only"]),
        "window_seconds": float(h["window_seconds"]),
        "max_component_span_sec": float(h["max_component_span_sec"]),
        "time_unit": str(h["time_unit"]),
        "beta": float(h["beta"]),
        "threshold_mode": str(h["threshold_mode"]),
        "val_events_per_hour": float(h["val_events_per_hour"]),
        "q_ev": float(h["q_ev"]),
        "hub_train_count_threshold": int(h["hub_train_count_threshold"]),
        "hub_degree_threshold": int(h["hub_degree_threshold"]),
        "min_unique_edges": int(h["min_unique_edges"]),
        "min_active_nodes": int(h["min_active_nodes"]),
        "topk": int(h["topk"]),
        "kmeans_top_K": int(h["kmeans_top_K"]),
        "kmeans_energy_transform": str(h["kmeans_energy_transform"]),
        "subgraph_gating_mode": str(h["subgraph_gating_mode"]),
        "peak_anchor_alpha": float(h["peak_anchor_alpha"]),
        "random_state": int(h["random_state"]),
    }


def load_shared_dataset(dataset: str) -> dict[str, Any]:
    t0 = perf_counter()
    cache_dir = P21_ROOT / "features_cache" / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}
    with next(src_root.rglob("attack_to_nodes.pkl")).open("rb") as fh:
        atk2nodes_raw = pickle.load(fh)
    gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)

    with np.load(cache_dir / "compact_train.npz") as tr_npz:
        tr_src = tr_npz["src"].astype(np.int64, copy=False)
        tr_dst = tr_npz["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)
    base_det = CoAnomalyDetector()
    base_det.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    train_template_counts = dict(base_det.train_template_counts_)
    train_events_count = int(base_det.train_events_count_)
    del tr_src, tr_dst, tr_uniq, tr_tpls
    gc.collect()

    with np.load(cache_dir / "compact_val.npz") as vcmp:
        val_src = vcmp["src"].astype(np.int64, copy=False)
        val_dst = vcmp["dst"].astype(np.int64, copy=False)
        val_t = vcmp["t"].astype(np.int64, copy=False)
    mid = int(val_src.size // 2)
    v1_s, v1_d, v1_t = val_src[:mid], val_dst[:mid], val_t[:mid]
    v2_s, v2_d, v2_t = val_src[mid:], val_dst[mid:], val_t[mid:]
    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src, val_dst)
    val_tpls = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)
    v1_uniq, v1_deg = compute_unique_neighbor_degrees(v1_s, v1_d)
    v2_uniq, v2_deg = compute_unique_neighbor_degrees(v2_s, v2_d)

    with np.load(cache_dir / "compact_test.npz") as tcmp:
        test_src = tcmp["src"].astype(np.int64, copy=False)
        test_dst = tcmp["dst"].astype(np.int64, copy=False)
        test_t = tcmp["t"].astype(np.int64, copy=False)
    test_uniq, test_deg = compute_unique_neighbor_degrees(test_src, test_dst)
    test_tpls = build_node_templates_for_ids(test_uniq, node_types, nodeid2msg)
    test_y_true = np.isin(test_uniq, gt_arr).astype(np.int8)

    test_node_set = set(test_uniq.tolist())
    node2attacks: dict[int, set[int]] = defaultdict(set)
    for atk_id, nids in atk2nodes_raw.items():
        for nid in nids:
            nid_i = int(nid)
            if nid_i in gt_nodes and nid_i in test_node_set:
                node2attacks[nid_i].add(int(atk_id))

    print(
        f"[{dataset}] Loaded in {perf_counter()-t0:.2f}s | TEST nodes={test_uniq.size:,} "
        f"GT={int(test_y_true.sum())} attacks={len(atk2nodes_raw)}",
        flush=True,
    )
    return {
        "dataset": dataset,
        "node_types": node_types,
        "gt_nodes": gt_nodes,
        "gt_arr": gt_arr,
        "node2attacks": dict(node2attacks),
        "n_attacks": len(atk2nodes_raw),
        "train_template_counts": train_template_counts,
        "train_events_count": train_events_count,
        "val_src": val_src, "val_dst": val_dst, "val_t": val_t,
        "val_uniq": val_uniq, "val_deg": val_deg, "val_tpls": val_tpls,
        "v1_src": v1_s, "v1_dst": v1_d, "v1_t": v1_t, "v1_uniq": v1_uniq, "v1_deg": v1_deg,
        "v2_src": v2_s, "v2_dst": v2_d, "v2_t": v2_t, "v2_uniq": v2_uniq, "v2_deg": v2_deg,
        "val_mid": mid,
        "test_src": test_src, "test_dst": test_dst, "test_t": test_t,
        "test_uniq": test_uniq, "test_deg": test_deg, "test_tpls": test_tpls,
        "test_y_true": test_y_true,
    }


def eval_mstc_seed(ds: dict[str, Any], seed: int, run_dir: Path, det_kwargs: dict[str, Any]) -> dict[str, Any]:
    mf_path = run_dir / "frozen_val_manifest.json"
    vraw_path = run_dir / "frozen" / "normal_val_raw.npz"
    traw_path = run_dir / "test_eval" / "test_event_scores.npz"
    dt_path = run_dir / "test_eval" / "dual_track_metrics.json"
    for p in (mf_path, vraw_path, traw_path, dt_path):
        if not p.exists():
            raise FileNotFoundError(f"Incomplete MSTC run {run_dir}: missing {p}")

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    dt = json.loads(dt_path.read_text(encoding="utf-8"))
    assert mf.get("test_read") is False, f"test_read != False in {run_dir}"

    with np.load(vraw_path) as vraw:
        assert np.array_equal(vraw["srcnode"], ds["val_src"])
        assert np.array_equal(vraw["dstnode"], ds["val_dst"])
        val_lt = vraw["loss_type"].astype(np.float64)
    with np.load(traw_path) as traw:
        assert np.array_equal(traw["srcnode"], ds["test_src"])
        assert np.array_equal(traw["dstnode"], ds["test_dst"])
        test_lt = traw["loss_type"].astype(np.float64)

    assert int(np.isnan(val_lt).sum()) == 0 and int(np.isnan(test_lt).sum()) == 0, f"NaN in {run_dir}"
    mid = ds["val_mid"]

    def _new_det() -> CoAnomalyDetector:
        d = CoAnomalyDetector(**det_kwargs)
        d.train_template_counts_ = ds["train_template_counts"]
        d.train_events_count_ = ds["train_events_count"]
        d.train_fitted_ = True
        return d

    det50 = _new_det()
    det50.fit_val(
        ds["v1_src"], ds["v1_dst"], ds["v1_t"], val_lt[:mid],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
    )
    out_v2 = det50.detect(
        ds["v2_src"], ds["v2_dst"], ds["v2_t"], val_lt[mid:],
        ds["node_types"], ds["val_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
    )
    val50_fp = int(np.sum(out_v2["decisions"][out_v2["primary_decision_key"]]["y_hat"]))

    det = _new_det()
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], val_lt,
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
    )
    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], test_lt,
        ds["node_types"], ds["test_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
    )
    assert np.array_equal(out_test["node_ids"], ds["test_uniq"])
    dec = out_test["decisions"][out_test["primary_decision_key"]]
    y_hat = dec["y_hat"].astype(np.int8)
    node_scores = out_test["node_scores"].astype(np.float64)

    m = compute_classification_metrics(ds["test_y_true"], y_hat, node_scores)
    adp_fw = compute_adp_label_free(ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], tier=y_hat)
    adp_raw = compute_adp_label_free(ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], tier=None)

    # Efficiency & VRAM
    hist = mf["epochs_history"]
    vram_train_alloc = max(
        [float(mf["memory_stats"]["peak_cuda_allocated_mib"])]
        + [float(e["peak_cuda_allocated_mib"]) for e in hist]
    )
    vram_train_resv = max(
        [float(mf["memory_stats"].get("peak_cuda_reserved_mib", 0.0))]
        + [float(e.get("peak_cuda_reserved_mib", 0.0)) for e in hist]
    )
    rt = dt["runtime"]
    infer_sec = float(rt["test_seconds"])
    infer_ev_s = float(rt["test_events_per_sec"])
    vram_infer_alloc = float(rt["peak_cuda_allocated_mib"])
    vram_infer_resv = float(rt.get("peak_cuda_reserved_mib", 0.0))

    # Note for Seed 0 where test_seconds may be in dual_track_metrics.json
    tp, fp, tn, fn = int(m["tp"]), int(m["fp"]), int(m["tn"]), int(m["fn"])
    return {
        "seed": seed,
        "run_dir": str(run_dir),
        "best_epoch": int(mf["best_epoch"]),
        "nan_count": 0,
        "metrics": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": safe_metric(m["precision"]),
            "recall": safe_metric(m["recall"]),
            "f1": safe_f1(tp, fp, fn),
            "mcc": safe_metric(m["mcc"]),
            "auroc": safe_metric(m["auroc"]),
            "auprc": safe_metric(m["auprc"]),
            "adp": float(adp_fw),
            "adp_raw_score": float(adp_raw),
            "val_50_50_fp": val50_fp,
            "alert_subgraphs": int(dec.get("n_alerted_subgraphs", 0)),
        },
        "efficiency": {
            "train_wall_sec": round(float(mf["total_wall_seconds"]), 2),
            "train_wall_min": round(float(mf["total_wall_seconds"]) / 60.0, 2),
            "infer_sec": round(infer_sec, 2),
            "infer_ev_s": round(infer_ev_s, 2),
            "peak_vram_train_alloc_mib": round(vram_train_alloc, 2),
            "peak_vram_train_resv_mib": round(vram_train_resv, 2),
            "peak_vram_infer_alloc_mib": round(vram_infer_alloc, 2),
            "peak_vram_infer_resv_mib": round(vram_infer_resv, 2),
            "peak_vram_mib": round(max(vram_train_alloc, vram_infer_alloc), 2),
        },
    }


def eval_native_orthrus_seed(ds: dict[str, Any], seed: int, run_dir: Path, verify_sha: bool = True) -> dict[str, Any]:
    val_npy = run_dir / "selected_validation.npy"
    test_npy = run_dir / "test_events_raw.npy"
    sealed_path = run_dir / "RAW_TEST_SEALED.json"
    tr_exit_path = run_dir / "train_exit.json"
    inf_exit_path = run_dir / "selected_inference_exit.json"

    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    lock_path = run_dir / "SELECTED_CHECKPOINT_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    tr_exit = json.loads(tr_exit_path.read_text(encoding="utf-8"))
    inf_exit = json.loads(inf_exit_path.read_text(encoding="utf-8"))
    assert sealed.get("complete") is True
    assert sealed.get("test_labels_read", False) is False
    if verify_sha:
        files_meta = sealed.get("files", {})
        exp_val_sha = files_meta.get("selected_validation.npy", {}).get("sha256") if isinstance(files_meta.get("selected_validation.npy"), dict) else files_meta.get("selected_validation.npy")
        exp_test_sha = files_meta.get("test_events_raw.npy", {}).get("sha256") if isinstance(files_meta.get("test_events_raw.npy"), dict) else files_meta.get("test_events_raw.npy")
        if exp_val_sha:
            assert sha256_file(val_npy) == exp_val_sha, f"VAL sha256 mismatch in {run_dir}"
        if exp_test_sha:
            assert sha256_file(test_npy) == exp_test_sha, f"TEST sha256 mismatch in {run_dir}"

    v = np.load(val_npy)
    te = np.load(test_npy)
    assert np.array_equal(v["srcnode"], ds["val_src"]) and np.array_equal(v["dstnode"], ds["val_dst"])
    assert np.array_equal(te["srcnode"], ds["test_src"]) and np.array_equal(te["dstnode"], ds["test_dst"])
    val_s = v["score_raw"].astype(np.float64)
    test_s = te["score_raw"].astype(np.float64)
    assert int(np.isnan(val_s).sum()) == 0 and int(np.isnan(test_s).sum()) == 0

    mid = ds["val_mid"]
    v1_agg = aggregate_node_scores(ds["v1_src"], ds["v1_dst"], val_s[:mid], topk=5)
    v2_agg = aggregate_node_scores(ds["v2_src"], ds["v2_dst"], val_s[mid:], topk=5)
    v1_max = float(np.max(v1_agg["node_max"])) if v1_agg["node_max"].size else 0.0
    val50_vmo_fp = int(np.sum(v2_agg["node_max"] > v1_max))
    km50 = orthrus_detect_val_max_kmeans(v1_agg["node_max"], v2_agg["node_ids"], v2_agg["node_max"], random_state=0)
    val50_km_fp = int(np.sum(km50["y_hat"]))

    val_agg = aggregate_node_scores(ds["val_src"], ds["val_dst"], val_s, topk=5)
    test_agg = aggregate_node_scores(ds["test_src"], ds["test_dst"], test_s, topk=5)
    assert np.array_equal(test_agg["node_ids"], ds["test_uniq"])
    val_max = float(np.max(val_agg["node_max"]))
    node_scores = test_agg["node_max"].astype(np.float64)
    y_hat_vmo = (node_scores > val_max).astype(np.int8)
    km_res = orthrus_detect_val_max_kmeans(val_agg["node_max"], test_agg["node_ids"], node_scores, random_state=0)

    m_vmo = compute_classification_metrics(ds["test_y_true"], y_hat_vmo, node_scores)
    m_km = compute_classification_metrics(ds["test_y_true"], km_res["y_hat"], node_scores)
    adp = compute_adp_label_free(ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], tier=None)

    tr_peaks = sorted(glob.glob(str(run_dir / "train_gpu_peak_*.json")))
    inf_peaks = sorted(glob.glob(str(run_dir / "selected_inference_gpu_peak_*.json")))
    tr_pk = json.loads(Path(tr_peaks[-1]).read_text()) if tr_peaks else {}
    inf_pk = json.loads(Path(inf_peaks[-1]).read_text()) if inf_peaks else {}

    tr_alloc = tr_pk.get("allocated_bytes", 0) / (1024 ** 2)
    tr_resv = tr_pk.get("reserved_bytes", 0) / (1024 ** 2)
    inf_alloc = inf_pk.get("allocated_bytes", 0) / (1024 ** 2)
    inf_resv = inf_pk.get("reserved_bytes", 0) / (1024 ** 2)

    infer_sec = float(sealed["test"]["seconds"])
    infer_ev_s = float(sealed["test"]["events_per_second"])
    tp, fp, tn, fn = int(m_vmo["tp"]), int(m_vmo["fp"]), int(m_vmo["tn"]), int(m_vmo["fn"])
    tp_km, fp_km, tn_km, fn_km = int(m_km["tp"]), int(m_km["fp"]), int(m_km["tn"]), int(m_km["fn"])

    res = {
        "seed": seed,
        "run_dir": str(run_dir),
        "source_lock_sha256": sealed["identity"]["source_lock_sha256"],
        "data_manifest_sha256": sealed["identity"]["data_manifest_sha256"],
        "selected_epoch": int(lock.get("epoch", -1)),
        "sha256_verified": verify_sha,
        "nan_count": 0,
        "metrics": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": safe_metric(m_vmo["precision"]),
            "recall": safe_metric(m_vmo["recall"]),
            "f1": safe_f1(tp, fp, fn),
            "mcc": safe_metric(m_vmo["mcc"]),
            "auroc": safe_metric(m_vmo["auroc"]),
            "auprc": safe_metric(m_vmo["auprc"]),
            "adp": float(adp),
            "val_50_50_fp": val50_vmo_fp,
            "val_max": round(val_max, 6),
        },
        "ref_vmax_km": {
            "tp": tp_km,
            "fp": fp_km,
            "precision": float(m_km["precision"]),
            "recall": float(m_km["recall"]),
            "f1": safe_f1(tp_km, fp_km, fn_km),
            "mcc": float(m_km["mcc"]),
            "val_50_50_fp": val50_km_fp,
        },
        "efficiency": {
            "train_wall_sec": round(float(tr_exit["wall_seconds"]), 2),
            "train_wall_min": round(float(tr_exit["wall_seconds"]) / 60.0, 2),
            "infer_sec": round(infer_sec, 2),
            "infer_ev_s": round(infer_ev_s, 2),
            "infer_wall_sec_total": round(float(inf_exit["wall_seconds"]), 2),
            "peak_vram_train_alloc_mib": round(tr_alloc, 2),
            "peak_vram_train_resv_mib": round(tr_resv, 2),
            "peak_vram_infer_alloc_mib": round(inf_alloc, 2),
            "peak_vram_infer_resv_mib": round(inf_resv, 2),
            "peak_vram_mib": round(max(tr_alloc, inf_alloc), 2),
        },
    }
    # Save standardized per-seed summary under isolated local_seeds/native_orthrus/
    out_seed_dir = OUT_ROOT / "native_orthrus" / ds["dataset"]
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    (out_seed_dir / f"seed{seed}_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def summarize_seeds(seed_list: list[dict[str, Any]], keys: list[str], section: str) -> dict[str, Any]:
    out = {}
    for k in keys:
        vals = [float(r[section][k]) for r in seed_list]
        arr = np.array(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        out[k] = {"mean": mean, "std": std, "values": vals}
    return out


def fmt_ms(d: dict[str, Any], k: str, dec: int = 4) -> str:
    m, s = d[k]["mean"], d[k]["std"]
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def generate_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# 本地 3-Seed（Seed 0/1/2）主对比实验汇总报告",
        "",
        "- **口径说明**：严格零泄漏 `train_only` 词表、纯验证集阈值/门控（无测试集窥探、无 Stage 7 攻击链追踪）、统计量为 3-seed **均值 ± 样本标准差（`ddof=1`）**。",
        "- **ADP 口径**：严格无标签窥探（label-free deterministic tie-break），采用 PIDSMaker / ProvFusion 同口径梯形积分（`% Detected Attacks vs Precision`）。`MSTC-PIDS` 主列采用参照 ProvFusion §5.1.3 的框架级分层排序（告警子图节点 `y_hat=1` 优先于未告警节点 `y_hat=0`，同层内按连续框架分数降序），括号内附未分层原始连续分数 `ADP_raw`。",
        "- **不输出 Accuracy**（极端类别不平衡下无区分度）。",
        "",
        "## 1. 3-Seed 综合指标（均值 ± 标准差）",
        "",
        "| Dataset | Method | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP | VAL 50/50 FP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for method_key, method_label in [("MSTC-PIDS", "MSTC-PIDS (Frozen Spec)"), ("Native_ORTHRUS_VMO", "Native_ORTHRUS (VMO)")]:
            blk = payload["methods"][method_key][ds]
            if not blk["complete_3seed"]:
                lines.append(f"| {ds} | {method_label} | *(pending: {len(blk['seeds'])}/3 seeds)* | - | - | - | - | - | - | - | - | - |")
                continue
            sm = blk["summary_metrics"]
            adp_cell = fmt_ms(sm, "adp", 4)
            if method_key == "MSTC-PIDS":
                adp_cell += f" (raw: {fmt_ms(sm, 'adp_raw_score', 4)})"
            lines.append(
                f"| {ds} | {method_label} | {fmt_ms(sm, 'tp', 2)} | {fmt_ms(sm, 'fp', 2)} | "
                f"{fmt_ms(sm, 'precision', 4)} | {fmt_ms(sm, 'recall', 4)} | {fmt_ms(sm, 'f1', 4)} | "
                f"{fmt_ms(sm, 'mcc', 4)} | {fmt_ms(sm, 'auroc', 4)} | {fmt_ms(sm, 'auprc', 4)} | "
                f"{adp_cell} | {fmt_ms(sm, 'val_50_50_fp', 2)} |"
            )

    lines += [
        "",
        "## 2. 逐 Seed 明细与效率 / 峰值显存",
        "",
        "| Dataset | Method | Seed | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP | VAL 50/50 FP | Train Wall (s) | Infer (s) | Infer (ev/s) | Peak VRAM Alloc (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for method_key, method_label in [("MSTC-PIDS", "MSTC-PIDS"), ("Native_ORTHRUS_VMO", "Native_ORTHRUS (VMO)")]:
            blk = payload["methods"][method_key][ds]
            for r in blk["seeds"]:
                m, e = r["metrics"], r["efficiency"]
                lines.append(
                    f"| {ds} | {method_label} | {r['seed']} | {m['tp']} | {m['fp']} | "
                    f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['mcc']:.4f} | "
                    f"{m['auroc']:.4f} | {m['auprc']:.4f} | {m['adp']:.4f} | {m['val_50_50_fp']} | "
                    f"{e['train_wall_sec']:.1f} | {e['infer_sec']:.1f} | {e['infer_ev_s']:,.1f} | {e['peak_vram_mib']:.1f} |"
                )

    lines += [
        "",
        "## 3. 3-Seed 效率与显存汇总（均值 ± 标准差）",
        "",
        "| Dataset | Method | Train Wall (s) | Infer (s) | Infer Throughput (ev/s) | Peak VRAM Alloc (MiB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for method_key, method_label in [("MSTC-PIDS", "MSTC-PIDS"), ("Native_ORTHRUS_VMO", "Native_ORTHRUS (VMO)")]:
            blk = payload["methods"][method_key][ds]
            if not blk["complete_3seed"]:
                continue
            se = blk["summary_efficiency"]
            lines.append(
                f"| {ds} | {method_label} | {fmt_ms(se, 'train_wall_sec', 1)} | {fmt_ms(se, 'infer_sec', 1)} | "
                f"{fmt_ms(se, 'infer_ev_s', 1)} | {fmt_ms(se, 'peak_vram_mib', 1)} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--skip-sha", action="store_true")
    args = parser.parse_args()

    det_kwargs = load_frozen_spec()
    payload: dict[str, Any] = {
        "protocol": "train_only_zero_leakage_pure_detection",
        "std_ddof": 1,
        "adp_definition": {
            "integral": "trapezoidal AUC of (% detected attacks vs precision), identical to PIDSMaker/ProvFusion",
            "tie_breaking": "strictly label-free deterministic (ascending node_id), zero y_true peeking",
            "mstc_pids_stratification": "ProvFusion §5.1.3 stratified ranking: primary y_hat desc, secondary node_scores desc (raw unstratified also saved as adp_raw_score)",
        },
        "methods": {"MSTC-PIDS": {}, "Native_ORTHRUS_VMO": {}},
    }

    metric_keys_mstc = ["tp", "fp", "precision", "recall", "f1", "mcc", "auroc", "auprc", "adp", "adp_raw_score", "val_50_50_fp"]
    metric_keys_orth = ["tp", "fp", "precision", "recall", "f1", "mcc", "auroc", "auprc", "adp", "val_50_50_fp"]
    eff_keys = ["train_wall_sec", "infer_sec", "infer_ev_s", "peak_vram_train_alloc_mib", "peak_vram_infer_alloc_mib", "peak_vram_mib"]

    for ds_name in DATASETS:
        ds = load_shared_dataset(ds_name)

        # 1. MSTC-PIDS
        mstc_seeds = []
        for s in SEEDS:
            rdir = MSTC_RUN_DIRS[ds_name][s]
            try:
                r = eval_mstc_seed(ds, s, rdir, det_kwargs)
                mstc_seeds.append(r)
                m = r["metrics"]
                print(
                    f"  [MSTC-PIDS] {ds_name} seed{s}: TP={m['tp']} FP={m['fp']} Prec={m['precision']:.4f} "
                    f"Rec={m['recall']:.4f} F1={m['f1']:.4f} MCC={m['mcc']:.4f} AUROC={m['auroc']:.4f} "
                    f"AUPRC={m['auprc']:.4f} ADP={m['adp']:.4f} (raw={m['adp_raw_score']:.4f}) VAL50={m['val_50_50_fp']}",
                    flush=True,
                )
            except FileNotFoundError as exc:
                if args.allow_partial:
                    print(f"  [MSTC-PIDS] {ds_name} seed{s}: PENDING ({exc})", flush=True)
                else:
                    raise
        payload["methods"]["MSTC-PIDS"][ds_name] = {
            "complete_3seed": len(mstc_seeds) == 3,
            "seeds": mstc_seeds,
            "summary_metrics": summarize_seeds(mstc_seeds, metric_keys_mstc, "metrics") if mstc_seeds else {},
            "summary_efficiency": summarize_seeds(mstc_seeds, eff_keys, "efficiency") if mstc_seeds else {},
        }

        # 2. Native_ORTHRUS (VMO)
        orth_seeds = []
        for s in SEEDS:
            rdir = NATIVE_ORTHRUS_RUN_DIRS[ds_name][s]
            r = eval_native_orthrus_seed(ds, s, rdir, verify_sha=(not args.skip_sha))
            orth_seeds.append(r)
            m = r["metrics"]
            print(
                f"  [Native_ORTHRUS VMO] {ds_name} seed{s}: TP={m['tp']} FP={m['fp']} Prec={m['precision']:.4f} "
                f"Rec={m['recall']:.4f} F1={m['f1']:.4f} MCC={m['mcc']:.4f} AUROC={m['auroc']:.4f} "
                f"AUPRC={m['auprc']:.4f} ADP={m['adp']:.4f} VAL50={m['val_50_50_fp']}",
                flush=True,
            )
        payload["methods"]["Native_ORTHRUS_VMO"][ds_name] = {
            "complete_3seed": len(orth_seeds) == 3,
            "seeds": orth_seeds,
            "summary_metrics": summarize_seeds(orth_seeds, metric_keys_orth, "metrics"),
            "summary_efficiency": summarize_seeds(orth_seeds, eff_keys, "efficiency"),
        }

    # Verify Seed 0 exact anchors
    e3_s0 = payload["methods"]["MSTC-PIDS"]["THEIA_E3"]["seeds"][0]["metrics"]
    e5_s0 = payload["methods"]["MSTC-PIDS"]["THEIA_E5"]["seeds"][0]["metrics"]
    assert (e3_s0["tp"], e3_s0["fp"], e3_s0["val_50_50_fp"]) == (18, 2, 0), f"E3 Seed0 mismatch: {e3_s0}"
    assert (e5_s0["tp"], e5_s0["fp"], e5_s0["val_50_50_fp"]) == (4, 0, 0), f"E5 Seed0 mismatch: {e5_s0}"
    o_e3_s0 = payload["methods"]["Native_ORTHRUS_VMO"]["THEIA_E3"]["seeds"][0]["metrics"]
    o_e5_s0 = payload["methods"]["Native_ORTHRUS_VMO"]["THEIA_E5"]["seeds"][0]["metrics"]
    assert (o_e3_s0["tp"], o_e3_s0["fp"]) == (10, 44), f"Native E3 Seed0 mismatch: {o_e3_s0}"
    assert (o_e5_s0["tp"], o_e5_s0["fp"]) == (2, 7), f"Native E5 Seed0 mismatch: {o_e5_s0}"
    print("[ANCHOR CHECK] Seed 0 exact parity verified for MSTC-PIDS & Native_ORTHRUS (VMO)!", flush=True)

    json_path = OUT_ROOT / "local_3seed_metrics.json"
    md_path = OUT_ROOT / "LOCAL_3SEED_REPORT.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(generate_markdown_report(payload), encoding="utf-8")
    print(f"[SAVED] {json_path}\n[SAVED] {md_path}", flush=True)


if __name__ == "__main__":
    main()
