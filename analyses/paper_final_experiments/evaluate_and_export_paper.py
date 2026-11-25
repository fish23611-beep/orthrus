#!/usr/bin/env python3
"""Pure-CPU Full Evaluation, Verification, and Automated SCI Paper Export (Tables 1-5).

Strictly enforces:
- Pure CPU + thread isolation (`CUDA_VISIBLE_DEVICES=""`, torch threads 2 / interop 1).
- Single formal frozen post-processing specification:
  `/tmp/orthrus-mstc-phase2-20261122/analyses/freeze_v2_2_sensitivity/FROZEN_FRAMEWORK_SPEC.json`
- Strictly zero-leakage Protocol 1 (`train_only`) evaluation across Group A (Ablations),
  Group B (4 Backbones x {Vanilla, + Ours}), Group C (RTX 4090 Efficiency & VRAM),
  plus Table 5 read-only reuse of Protocol 2 (`mstc_paper_dual_protocol_v1`),
  P2.2 (`type_ls=0.01`), and `hub_degree_threshold` sensitivity scans.
- Never outputs Accuracy in any file, table, CSV, or report.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import gc
import json
import math
from pathlib import Path
import pickle
import statistics
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import yaml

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

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
P2_DUAL_ROOT = ARTIFACT_BASE / "mstc_paper_dual_protocol_v1"
FINAL_ARTIFACT_ROOT = ARTIFACT_BASE / "mstc_paper_final_v1"
NTA_ROOT = ARTIFACT_BASE / "nta_runtime_v3_2_p0_seed0"

FORMAL_SPEC_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
SENSITIVITY_JSON_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "sensitivity_curves.json"
SENSITIVITY_CSV_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "sensitivity_curves.csv"
DUAL_PROTO_SUMMARY_PATH = Path(
    "/tmp/orthrus-nta-p0-20261120/analyses/dual_protocol_freeze_20261122/dual_protocol_summary.json"
)
P21_SUMMARY_PATH = Path(
    "/tmp/orthrus-nta-p0-20261120/analyses/phase2_1_validation_20261122/phase2_1_summary.json"
)
OUT_DIR = REPO_ROOT / "analyses" / "paper_final_experiments"
TABLE2_BENCH_PATH = OUT_DIR / "table2_standardized_benchmark.json"

DATASETS = ("THEIA_E3", "THEIA_E5")
ALLOWED_SCORE_CHANNELS = ("loss_type",)

# Literature reference rows from USENIX Sec'25 ORTHRUS paper (original paper protocol)
LITERATURE_REFS: list[dict[str, Any]] = [
    {
        "method": "Kairos^\\dagger",
        "md_method": "`Kairos`†",
        "THEIA_E3": {"tp": 4, "fp": 0, "precision": 1.00, "recall": None, "f1": None, "mcc": 0.18, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 0, "fp": 2, "precision": 0.00, "recall": None, "f1": None, "mcc": 0.00, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
    {
        "method": "ThreaTrace^\\dagger",
        "md_method": "`ThreaTrace`†",
        "THEIA_E3": {"tp": 88, "fp": 672000, "fp_display": "672k", "precision": 0.00, "recall": None, "f1": None, "mcc": -0.01, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 66, "fp": 739000, "fp_display": "739k", "precision": 0.00, "recall": None, "f1": None, "mcc": 0.00, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
    {
        "method": "SIGL^\\dagger",
        "md_method": "`SIGL`†",
        "THEIA_E3": {"tp": 1, "fp": 29, "precision": 0.03, "recall": None, "f1": None, "mcc": 0.02, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 0, "fp": 23, "precision": 0.00, "recall": None, "f1": None, "mcc": 0.00, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
    {
        "method": "MAGIC^\\dagger",
        "md_method": "`MAGIC`†",
        "THEIA_E3": {"tp": 115, "fp": 395000, "fp_display": "395k", "precision": 0.00, "recall": None, "f1": None, "mcc": 0.01, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 1, "fp": 297000, "fp_display": "297k", "precision": 0.00, "recall": None, "f1": None, "mcc": -0.01, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
    {
        "method": "Flash^\\dagger",
        "md_method": "`Flash`†",
        "THEIA_E3": {"tp": 22, "fp": 32000, "fp_display": "32k", "precision": 0.00, "recall": None, "f1": None, "mcc": 0.01, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 43, "fp": 296000, "fp_display": "296k", "precision": 0.00, "recall": None, "f1": None, "mcc": 0.00, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
    {
        "method": "ORTHRUS-ano^\\dagger",
        "md_method": "`ORTHRUS-ano`†",
        "THEIA_E3": {"tp": 8, "fp": 0, "precision": 1.00, "recall": None, "f1": None, "mcc": 0.26, "auroc": None, "auprc": None, "val_50_50_fp": None},
        "THEIA_E5": {"tp": 2, "fp": 0, "precision": 1.00, "recall": None, "f1": None, "mcc": 0.17, "auroc": None, "auprc": None, "val_50_50_fp": None},
    },
]

NEW_RUN_SPECS: list[tuple[str, str, str, bool]] = [
    # (exp_id, label, backbone, is_norm_cache)
    ("ablation_wo_norm_colddrop", "w/o Norm & Cold-Drop", "MSTC", False),
    ("ablation_wo_semhead", "w/o SemHead", "MSTC", True),
    ("backbone_mstc_vanilla", "MSTC (Vanilla)", "MSTC", False),
    ("backbone_graphsage_ours", "GraphSAGE (+ Ours)", "GraphSAGE", True),
    ("backbone_graphsage_vanilla", "GraphSAGE (Vanilla)", "GraphSAGE", False),
    ("backbone_gatv2_ours", "GATv2 (+ Ours)", "GATv2", True),
    ("backbone_gatv2_vanilla", "GATv2 (Vanilla)", "GATv2", False),
    ("backbone_graphtransformer_ours", "GraphTransformer (+ Ours)", "GraphTransformer", True),
    ("backbone_graphtransformer_vanilla", "GraphTransformer (Vanilla)", "GraphTransformer", False),
]

STEP1C_TARGETS = {
    "THEIA_E3": {"val_50_50_fp": 0, "tp": 18, "fp": 2, "precision": 0.9000, "recall": 0.1525, "mcc": 0.3705, "n_alerted_subgraphs": 2},
    "THEIA_E5": {"val_50_50_fp": 0, "tp": 4, "fp": 0, "precision": 1.0000, "recall": 0.0580, "mcc": 0.2408, "n_alerted_subgraphs": 1},
}


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _load_frozen_spec() -> dict[str, Any]:
    spec_doc = json.loads(FORMAL_SPEC_PATH.read_text(encoding="utf-8"))
    head = spec_doc["shared_co_anomaly_head_v2_2"]
    assert head["score_channel"] == "loss_type"
    assert head["threshold_mode"] == "hourly_rate"
    assert float(head["val_events_per_hour"]) == 1.0
    assert int(head["hub_degree_threshold"]) == 200
    assert int(head["bridge_max_deg"]) == 5
    assert float(head["window_seconds"]) == 900.0
    assert float(head["max_component_span_sec"]) == 900.0
    assert head["subgraph_gating_mode"] == "peak_anchor_asym"
    assert abs(float(head["peak_anchor_alpha"]) - 1.05) < 1e-9
    assert int(head["min_unique_edges"]) == 2
    assert int(head["min_active_nodes"]) == 3
    uni = spec_doc["frozen_unified_config"]
    assert uni.get("protocol") == "train_only"
    assert float(uni.get("type_label_smoothing", -1.0)) == 0.0
    assert spec_doc.get("lockin_gate_passed") is True
    return spec_doc


def _detector_kwargs_from_spec(spec_doc: dict[str, Any]) -> dict[str, Any]:
    h = spec_doc["shared_co_anomaly_head_v2_2"]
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


def _audit_manifest(run_dir: Path, label: str) -> dict[str, Any]:
    mf_path = run_dir / "frozen_val_manifest.json"
    assert mf_path.exists(), f"Missing frozen_val_manifest.json for {label}: {mf_path}"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert mf.get("test_read") is False, f"{label} violated test_read=False"

    # Verify protocol == train_only and type_label_smoothing == 0.0
    exp_meta = mf.get("experiment_metadata")
    if isinstance(exp_meta, dict):
        assert exp_meta.get("w2v_corpus_scope") == "train_only", f"{label} w2v_corpus_scope != train_only"
        assert float(exp_meta.get("type_label_smoothing", -1.0)) == 0.0, f"{label} type_label_smoothing != 0.0"
        return {
            "path": str(mf_path),
            "test_read": mf["test_read"],
            "w2v_corpus_scope": exp_meta["w2v_corpus_scope"],
            "type_label_smoothing": exp_meta["type_label_smoothing"],
            "backbone": exp_meta.get("backbone", "mstc"),
            "use_semantic_head": exp_meta.get("use_semantic_head", True),
            "manifest": mf,
        }

    # P2.1 fallback via overlay YAML + cache_manifest.json inspection
    overlay_path = Path(mf["overlay_path"])
    ov = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
    p2s = ov.get("phase2_semantic", {})
    cache_mf = json.loads((Path(mf["cache_dir"]) / "cache_manifest.json").read_text(encoding="utf-8"))
    scope = str(p2s.get("w2v_corpus_scope", cache_mf.get("w2v_corpus_scope", cache_mf.get("corpus_scope", ""))))
    tls = float(p2s.get("type_label_smoothing", 0.0))
    assert scope == "train_only", f"{label} w2v_corpus_scope={scope!r} != 'train_only'"
    assert tls == 0.0, f"{label} overlay type_label_smoothing={tls!r} != 0.0"
    return {
        "path": str(mf_path),
        "test_read": mf["test_read"],
        "w2v_corpus_scope": scope,
        "type_label_smoothing": tls,
        "backbone": "mstc",
        "use_semantic_head": True,
        "manifest": mf,
    }


def _load_shared_dataset_graph(dataset: str) -> dict[str, Any]:
    """Load Protocol 1 graph structure, TRAIN counts, VAL splits, TEST splits, and GT."""
    t0 = perf_counter()
    cache_dir = P21_ROOT / "features_cache" / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}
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

    print(
        f"[{dataset}] graph loaded in {perf_counter() - t0:.2f}s | "
        f"TRAIN={train_events_count:,} VAL={val_src.size:,} TEST={test_src.size:,} "
        f"(nodes={test_uniq.size:,}, GT={int(test_y_true.sum())})",
        flush=True,
    )
    return {
        "dataset": dataset,
        "node_types": node_types,
        "gt_nodes": gt_nodes,
        "gt_arr": gt_arr,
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


def _load_loss_type_arrays(run_dir: Path, ds: dict[str, Any]) -> dict[str, np.ndarray]:
    with np.load(run_dir / "frozen" / "normal_val_raw.npz") as vraw:
        assert np.array_equal(vraw["srcnode"], ds["val_src"]), f"VAL src mismatch in {run_dir}"
        assert np.array_equal(vraw["dstnode"], ds["val_dst"]), f"VAL dst mismatch in {run_dir}"
        val_lt = vraw["loss_type"].astype(np.float64)
    with np.load(run_dir / "test_eval" / "test_event_scores.npz") as traw:
        assert np.array_equal(traw["srcnode"], ds["test_src"]), f"TEST src mismatch in {run_dir}"
        assert np.array_equal(traw["dstnode"], ds["test_dst"]), f"TEST dst mismatch in {run_dir}"
        test_lt = traw["loss_type"].astype(np.float64)
    mid = ds["val_mid"]
    return {"val_lt": val_lt, "v1_lt": val_lt[:mid], "v2_lt": val_lt[mid:], "test_lt": test_lt}


def _eval_co_anomaly(
    ds: dict[str, Any],
    scores: dict[str, np.ndarray],
    det_kwargs: dict[str, Any],
    *,
    decision_override: str | None = None,
) -> dict[str, Any]:
    """Run VAL 50/50 holdout + Full VAL->TEST via CoAnomalyDetector."""
    def _new_det() -> CoAnomalyDetector:
        d = CoAnomalyDetector(**det_kwargs)
        d.train_template_counts_ = ds["train_template_counts"]
        d.train_events_count_ = ds["train_events_count"]
        d.train_fitted_ = True
        return d

    # 1. VAL 50/50 chronological holdout
    det50 = _new_det()
    det50.fit_val(
        ds["v1_src"], ds["v1_dst"], ds["v1_t"], scores["v1_lt"],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
    )
    out_v2 = det50.detect(
        ds["v2_src"], ds["v2_dst"], ds["v2_t"], scores["v2_lt"],
        ds["node_types"], ds["val_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
    )
    dkey50 = decision_override if decision_override is not None else out_v2["primary_decision_key"]
    dec50 = out_v2["decisions"][dkey50]
    val50_fp = int(np.sum(dec50["y_hat"]))

    # 2. Full VAL -> TEST
    det = _new_det()
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], scores["val_lt"],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
    )
    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], scores["test_lt"],
        ds["node_types"], ds["test_tpls"],
        return_subgraph_details=False,
        split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
    )
    assert np.array_equal(out_test["node_ids"], ds["test_uniq"])
    dkey = decision_override if decision_override is not None else out_test["primary_decision_key"]
    dec = out_test["decisions"][dkey]
    y_hat = dec["y_hat"]
    m = compute_classification_metrics(ds["test_y_true"], y_hat, out_test["node_scores"])
    n_subg = dec.get("n_alerted_subgraphs")
    return {
        "val_50_50_fp": val50_fp,
        "val_50_50_fp_subgraphs": dec50.get("n_alerted_subgraphs"),
        "tp": int(m["tp"]),
        "fp": int(m["fp"]),
        "tn": int(m["tn"]),
        "fn": int(m["fn"]),
        "precision": _finite(m["precision"]),
        "recall": _finite(m["recall"]),
        "f1": _finite(m["f1"]),
        "mcc": _finite(m["mcc"]),
        "auroc": _finite(m["auroc"]),
        "auprc": _finite(m["auprc"]),
        "alert_subgraphs": int(n_subg) if n_subg is not None else None,
        "n_qualifying_subgraphs": int(out_test["subgraph_stats"]["n_qualifying_subgraphs"]),
        "tau_ev": round(float(val_sum["tau_ev"]), 6),
        "val_max_node_asym": round(float(val_sum["val_max_node_asym"]), 6),
        "val_max_node_raw": round(float(val_sum["val_max_node_raw"]), 6),
    }


def _eval_vanilla_node_level(ds: dict[str, Any], scores: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Evaluate Vanilla node_max under VMax+KM and VMaxOnly + VAL 50/50 holdout."""
    v1_agg = aggregate_node_scores(ds["v1_src"], ds["v1_dst"], scores["v1_lt"], topk=5)
    v2_agg = aggregate_node_scores(ds["v2_src"], ds["v2_dst"], scores["v2_lt"], topk=5)
    v1_max = float(np.max(v1_agg["node_max"])) if v1_agg["node_max"].size else 0.0
    km50 = orthrus_detect_val_max_kmeans(v1_agg["node_max"], v2_agg["node_ids"], v2_agg["node_max"], random_state=0)
    val50_km_fp = int(np.sum(km50["y_hat"]))
    val50_vmo_fp = int(np.sum(v2_agg["node_max"] > v1_max))

    val_agg = aggregate_node_scores(ds["val_src"], ds["val_dst"], scores["val_lt"], topk=5)
    test_agg = aggregate_node_scores(ds["test_src"], ds["test_dst"], scores["test_lt"], topk=5)
    assert np.array_equal(test_agg["node_ids"], ds["test_uniq"])
    val_max = float(np.max(val_agg["node_max"])) if val_agg["node_max"].size else 0.0

    km_res = orthrus_detect_val_max_kmeans(val_agg["node_max"], test_agg["node_ids"], test_agg["node_max"], random_state=0)
    y_hat_vmo = (test_agg["node_max"] > val_max).astype(np.int8)

    results: dict[str, dict[str, Any]] = {}
    for rule_name, y_hat, v50_fp in (
        ("VMax+KM", km_res["y_hat"], val50_km_fp),
        ("VMaxOnly", y_hat_vmo, val50_vmo_fp),
    ):
        m = compute_classification_metrics(ds["test_y_true"], y_hat, test_agg["node_max"])
        results[rule_name] = {
            "val_50_50_fp": v50_fp,
            "val_50_50_fp_subgraphs": None,
            "tp": int(m["tp"]),
            "fp": int(m["fp"]),
            "tn": int(m["tn"]),
            "fn": int(m["fn"]),
            "precision": _finite(m["precision"]),
            "recall": _finite(m["recall"]),
            "f1": _finite(m["f1"]),
            "mcc": _finite(m["mcc"]),
            "auroc": _finite(m["auroc"]),
            "auprc": _finite(m["auprc"]),
            "alert_subgraphs": None,
            "n_candidates_above_valmax": int(np.sum(test_agg["node_max"] > val_max)),
            "val_max": round(val_max, 6),
        }
    return results


def _extract_runtime_stats(run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    dt = json.loads((run_dir / "test_eval" / "dual_track_metrics.json").read_text(encoding="utf-8"))
    hist = manifest["epochs_history"]
    train_rates = [float(e["train_events_per_sec"]) for e in hist]
    train_secs = [float(e["train_seconds"]) for e in hist]
    val_secs = [float(e["val_seconds"]) for e in hist]
    vram_train = max(
        [float(manifest["memory_stats"]["peak_cuda_allocated_mib"])]
        + [float(e["peak_cuda_allocated_mib"]) for e in hist]
    )
    rt = dt["runtime"]
    vram_infer = float(rt["peak_cuda_allocated_mib"])
    return {
        "epochs": len(hist),
        "best_epoch": int(manifest["best_epoch"]),
        "mean_train_ev_s": round(statistics.mean(train_rates), 2),
        "best_ep_train_ev_s": round(float(hist[int(manifest["best_epoch"]) - 1]["train_events_per_sec"]), 2),
        "mean_train_sec_per_epoch": round(statistics.mean(train_secs), 2),
        "median_train_sec_per_epoch": round(statistics.median(train_secs), 2),
        "mean_val_sec_per_epoch": round(statistics.mean(val_secs), 2),
        "total_train_wall_sec": round(float(manifest["total_wall_seconds"]), 2),
        "total_train_wall_min": round(float(manifest["total_wall_seconds"]) / 60.0, 2),
        "infer_events": int(rt["test_events"]),
        "infer_sec": round(float(rt["test_seconds"]), 2),
        "infer_ev_s": round(float(rt["test_events_per_sec"]), 2),
        "peak_vram_train_mib": round(vram_train, 2),
        "peak_vram_infer_mib": round(vram_infer, 2),
        "peak_vram_max_mib": round(max(vram_train, vram_infer), 2),
        "device_name": rt.get("cuda_device", manifest["memory_stats"].get("cuda_device", "RTX 4090")),
    }


def _collect_native_orthrus_stats() -> dict[str, dict[str, Any]]:
    dp = json.loads(DUAL_PROTO_SUMMARY_PATH.read_text(encoding="utf-8"))
    p21 = json.loads(P21_SUMMARY_PATH.read_text(encoding="utf-8"))
    native_refs = dp["references"]["Native_ORTHRUS_seed0"]
    out: dict[str, dict[str, Any]] = {}
    for ds in DATASETS:
        ref = native_refs[ds]
        perf = p21["datasets"][ds]["performance_and_vram"]
        nta_dir = NTA_ROOT / ds / "seed0-6epoch-p0-20261120-131810"
        st_tr = json.loads((nta_dir / "train" / "status.json").read_text(encoding="utf-8"))
        st_te = json.loads((nta_dir / "test" / "status.json").read_text(encoding="utf-8"))
        tr_wall = float(st_tr["elapsed_seconds"])
        te_wall = float(st_te["elapsed_seconds"])
        train_ev_s = float(perf["p0_ep1_train_events_per_sec"])
        infer_ev_s = float(perf["p0_m1_test_events_per_sec"])
        n_train_ev = int(st_tr["selected_normal_events"]["train"])
        out[ds] = {
            "VMax+KM": {
                "val_50_50_fp": None,
                "tp": int(ref["orthrus_val_max_kmeans"]["tp"]),
                "fp": int(ref["orthrus_val_max_kmeans"]["fp"]),
                "tn": int(ref["orthrus_val_max_kmeans"]["tn"]),
                "fn": int(ref["orthrus_val_max_kmeans"]["fn"]),
                "precision": _finite(ref["orthrus_val_max_kmeans"]["precision"]),
                "recall": _finite(ref["orthrus_val_max_kmeans"]["recall"]),
                "f1": _finite(ref["orthrus_val_max_kmeans"]["f1"]),
                "mcc": _finite(ref["orthrus_val_max_kmeans"]["mcc"]),
                "auroc": _finite(ref["orthrus_val_max_kmeans"]["auroc"]),
                "auprc": _finite(ref["orthrus_val_max_kmeans"]["auprc"]),
                "alert_subgraphs": None,
            },
            "VMaxOnly": {
                "val_50_50_fp": None,
                "tp": int(ref["orthrus_val_max_only"]["tp"]),
                "fp": int(ref["orthrus_val_max_only"]["fp"]),
                "tn": int(ref["orthrus_val_max_only"]["tn"]),
                "fn": int(ref["orthrus_val_max_only"]["fn"]),
                "precision": _finite(ref["orthrus_val_max_only"]["precision"]),
                "recall": _finite(ref["orthrus_val_max_only"]["recall"]),
                "f1": _finite(ref["orthrus_val_max_only"]["f1"]),
                "mcc": _finite(ref["orthrus_val_max_only"]["mcc"]),
                "auroc": _finite(ref["orthrus_val_max_only"]["auroc"]),
                "auprc": _finite(ref["orthrus_val_max_only"]["auprc"]),
                "alert_subgraphs": None,
            },
            "runtime": {
                "epochs": 6,
                "train_ev_s": round(train_ev_s, 2),
                "infer_ev_s": round(infer_ev_s, 2),
                "time_per_epoch_sec": round(n_train_ev / train_ev_s, 2),
                "total_train_wall_sec": round(tr_wall, 2),
                "total_train_wall_min": round(tr_wall / 60.0, 2),
                "total_test_wall_sec": round(te_wall, 2),
                "peak_vram_train_mib": round(float(st_tr["peak_cuda_allocated_mib"]), 2),
                "peak_vram_infer_mib": round(float(st_te["peak_cuda_allocated_mib"]), 2),
            },
        }
    return out


def _assert_step1c(full_res: dict[str, dict[str, Any]]) -> None:
    for ds, tgt in STEP1C_TARGETS.items():
        got = full_res[ds]
        assert got["val_50_50_fp"] == tgt["val_50_50_fp"], f"{ds} VAL50 mismatch: {got}"
        assert got["tp"] == tgt["tp"] and got["fp"] == tgt["fp"], f"{ds} TP/FP mismatch: {got}"
        assert got["alert_subgraphs"] == tgt["n_alerted_subgraphs"], f"{ds} subgraphs mismatch: {got}"
        for k in ("precision", "recall", "mcc"):
            assert abs(float(got[k]) - tgt[k]) < 1e-4, f"{ds} {k}: {got[k]} vs {tgt[k]}"


def _nz(val: float | None) -> float:
    return 0.0 if val is None else float(val)


def _fmt(val: float | None, d: int = 4) -> str:
    return "--" if val is None else f"{val:.{d}f}"


def _fmt_md(val: float | None, d: int = 4) -> str:
    return "-" if val is None else f"{val:.{d}f}"


def _fmt_int(val: Any) -> str:
    return "-" if val is None else str(val)


def _fmt_delta(a: float | None, b: float | None, d: int = 4) -> str:
    if a is None and b is None:
        return "0.0000"
    diff = _nz(a) - _nz(b)
    return f"{diff:+.{d}f}"


def _validate_md_tables(md_text: str) -> None:
    expected_cols: int | None = None
    in_table = False
    for idx, line in enumerate(md_text.splitlines(), 1):
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            # Count unescaped pipes
            cnt = s.count("|") - s.count("\\|") - 1
            if not in_table:
                expected_cols = cnt
                in_table = True
            else:
                assert cnt == expected_cols, f"Markdown table column mismatch at line {idx}: {cnt} != {expected_cols}\n{s}"
        else:
            in_table = False
            expected_cols = None


def _validate_latex_tables(tex_text: str) -> None:
    # Check brace balance
    bal = 0
    for ch in tex_text:
        if ch == "{":
            bal += 1
        elif ch == "}":
            bal -= 1
            assert bal >= 0, "Unbalanced '}' in paper_tables.tex"
    assert bal == 0, f"Unclosed '{{' in paper_tables.tex (balance={bal})"
    assert tex_text.count("\\toprule") == 5, "Expected 5 tables with \\toprule"
    assert tex_text.count("\\midrule") >= 5, "Expected \\midrule in each table"
    assert tex_text.count("\\bottomrule") == 5, "Expected 5 tables with \\bottomrule"


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def _bold_if(s: str, cond: bool) -> str:
    return f"\\textbf{{{s}}}" if cond else s


def main() -> None:
    t_start = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec_doc = _load_frozen_spec()
    det_kwargs = _detector_kwargs_from_spec(spec_doc)

    graphs = {ds: _load_shared_dataset_graph(ds) for ds in DATASETS}
    native = _collect_native_orthrus_stats()

    manifests_audit: dict[str, Any] = {}
    runtimes: dict[str, dict[str, dict[str, Any]]] = {}
    co_results: dict[str, dict[str, dict[str, Any]]] = {}
    vanilla_results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    # 1. Reused P2.1 (Full Framework, w/o AsymAttr, w/o CoSubgraph)
    co_results["full_framework"] = {}
    co_results["ablation_wo_asym_attr"] = {}
    co_results["ablation_wo_cosubgraph"] = {}
    runtimes["mstc_ours"] = {}
    manifests_audit["mstc_ours"] = {}

    for ds_name in DATASETS:
        ds = graphs[ds_name]
        p21_dir = P21_ROOT / ds_name / "seed0-12epoch-20261122"
        au = _audit_manifest(p21_dir, f"mstc_phase2_1_v1/{ds_name}")
        manifests_audit["mstc_ours"][ds_name] = {k: v for k, v in au.items() if k != "manifest"}
        runtimes["mstc_ours"][ds_name] = _extract_runtime_stats(p21_dir, au["manifest"])
        scores = _load_loss_type_arrays(p21_dir, ds)

        # Full Framework
        co_results["full_framework"][ds_name] = _eval_co_anomaly(ds, scores, det_kwargs)
        # w/o AsymAttr
        kw_no_asym = dict(det_kwargs, use_asym_attr=False, subgraph_gating_mode="peak_anchor_raw", peak_anchor_alpha=1.05)
        co_results["ablation_wo_asym_attr"][ds_name] = _eval_co_anomaly(ds, scores, kw_no_asym)
        # w/o CoSubgraph (node-level VMaxOnly on AsymAttr)
        kw_no_cosub = dict(det_kwargs, use_asym_attr=True, use_co_subgraph=False)
        co_results["ablation_wo_cosubgraph"][ds_name] = _eval_co_anomaly(
            ds, scores, kw_no_cosub, decision_override="VMaxOnly"
        )

    _assert_step1c(co_results["full_framework"])
    print("[REGRESSION PASS] Full Framework reproduces exact step1c targets (<1e-4).", flush=True)

    # 2. All 18 newly trained models (mstc_paper_final_v1)
    for exp_id, label, backbone, _is_norm in NEW_RUN_SPECS:
        runtimes[exp_id] = {}
        manifests_audit[exp_id] = {}
        is_vanilla = exp_id.endswith("_vanilla")
        if is_vanilla:
            vanilla_results[exp_id] = {}
        else:
            co_results[exp_id] = {}

        for ds_name in DATASETS:
            ds = graphs[ds_name]
            run_dir = FINAL_ARTIFACT_ROOT / exp_id / ds_name / "seed0-12epoch"
            au = _audit_manifest(run_dir, f"{exp_id}/{ds_name}")
            manifests_audit[exp_id][ds_name] = {k: v for k, v in au.items() if k != "manifest"}
            runtimes[exp_id][ds_name] = _extract_runtime_stats(run_dir, au["manifest"])
            scores = _load_loss_type_arrays(run_dir, ds)
            if is_vanilla:
                vanilla_results[exp_id][ds_name] = _eval_vanilla_node_level(ds, scores)
            else:
                co_results[exp_id][ds_name] = _eval_co_anomaly(ds, scores, det_kwargs)

    # 3. Table 5 Read-Only Protocol 2 (mstc_paper_dual_protocol_v1) & P2.2 & Sensitivity CSV
    p2_dual_results: dict[str, dict[str, Any]] = {}
    for ds_name in DATASETS:
        ds = graphs[ds_name]
        p2_dir = P2_DUAL_ROOT / ds_name / "seed0-12epoch-paper-w2v"
        scores_p2 = _load_loss_type_arrays(p2_dir, ds)
        p2_dual_results[ds_name] = _eval_co_anomaly(ds, scores_p2, det_kwargs)

    sens_json = json.loads(SENSITIVITY_JSON_PATH.read_text(encoding="utf-8"))
    p22_ctrl = sens_json["p22_control_center"]
    with SENSITIVITY_CSV_PATH.open("r", encoding="utf-8") as fh:
        sens_rows = list(csv.DictReader(fh))
    hub_sens = {
        ds_name: [
            r for r in sens_rows
            if r["model_source"] == "mstc_phase2_1_v1"
            and r["dataset"] == ds_name
            and r["sweep_param"] == "hub_degree_threshold"
        ]
        for ds_name in DATASETS
    }

    # Build Cross-Backbone Matrix (Group B)
    backbone_order = [
        ("GraphSAGE", "backbone_graphsage_vanilla", "backbone_graphsage_ours"),
        ("GATv2", "backbone_gatv2_vanilla", "backbone_gatv2_ours"),
        ("GraphTransformer", "backbone_graphtransformer_vanilla", "backbone_graphtransformer_ours"),
        ("MSTC", "backbone_mstc_vanilla", "full_framework"),
    ]
    backbone_matrix: list[dict[str, Any]] = []
    for bname, van_id, ours_id in backbone_order:
        rt_id = "mstc_ours" if ours_id == "full_framework" else ours_id
        for ds_name in DATASETS:
            v_km = vanilla_results[van_id][ds_name]["VMax+KM"]
            v_mo = vanilla_results[van_id][ds_name]["VMaxOnly"]
            ours_m = co_results[ours_id][ds_name]
            backbone_matrix.append(
                {
                    "backbone": bname,
                    "dataset": ds_name,
                    "vanilla_vmax_km": v_km,
                    "vanilla_vmax_only": v_mo,
                    "ours": ours_m,
                    "ours_runtime": runtimes[rt_id][ds_name],
                    "vanilla_runtime": runtimes[van_id][ds_name],
                    "delta_vs_vmax_km": {
                        "mcc": _nz(ours_m["mcc"]) - _nz(v_km["mcc"]),
                        "precision": _nz(ours_m["precision"]) - _nz(v_km["precision"]),
                        "auroc": _nz(ours_m["auroc"]) - _nz(v_km["auroc"]),
                        "auprc": _nz(ours_m["auprc"]) - _nz(v_km["auprc"]),
                    },
                    "delta_vs_vmax_only": {
                        "mcc": _nz(ours_m["mcc"]) - _nz(v_mo["mcc"]),
                        "precision": _nz(ours_m["precision"]) - _nz(v_mo["precision"]),
                        "auroc": _nz(ours_m["auroc"]) - _nz(v_mo["auroc"]),
                        "auprc": _nz(ours_m["auprc"]) - _nz(v_mo["auprc"]),
                    },
                }
            )

    # Efficiency summary (Table 2): use standardized single-slot GPU 0 (0-7,16-23) benchmark when present
    std_bench: dict[str, Any] | None = None
    if TABLE2_BENCH_PATH.exists():
        std_bench = json.loads(TABLE2_BENCH_PATH.read_text(encoding="utf-8"))
        assert len(std_bench.get("models", {})) >= 5, "Incomplete table2_standardized_benchmark.json"

    eff_models = [
        ("Native_ORTHRUS_seed0 (6ep, RCD neg)", "native", None),
        ("Ours (GraphSAGE, 12ep)", "backbone_graphsage_ours", "GraphSAGE"),
        ("Ours (GATv2, 12ep)", "backbone_gatv2_ours", "GATv2"),
        ("Ours (GraphTransformer, 12ep)", "backbone_graphtransformer_ours", "GraphTransformer"),
        ("Ours (MSTC, 12ep)", "mstc_ours", "MSTC"),
    ]
    efficiency_rows: list[dict[str, Any]] = []
    for ds_name in DATASETS:
        nat_rt = native[ds_name]["runtime"]
        efficiency_rows.append(
            {
                "dataset": ds_name,
                "model": "Native_ORTHRUS_seed0 (6ep, RCD neg)",
                "epochs": 6,
                "train_ev_s": nat_rt["train_ev_s"],
                "train_speedup": 1.0,
                "infer_ev_s": nat_rt["infer_ev_s"],
                "infer_speedup": 1.0,
                "time_per_epoch_sec": nat_rt["time_per_epoch_sec"],
                "total_train_min": nat_rt["total_train_wall_min"],
                "peak_vram_train_mib": nat_rt["peak_vram_train_mib"],
                "peak_vram_infer_mib": nat_rt["peak_vram_infer_mib"],
                "benchmark_source": "nta_runtime_v3_2_p0_seed0",
            }
        )
        for label, key, _bk in eff_models[1:]:
            rt = runtimes[key][ds_name]
            b_rec = std_bench["models"][key][ds_name] if std_bench and key in std_bench["models"] else None
            if b_rec is not None:
                tr_ev_s = float(b_rec["train_ev_s"])
                in_ev_s = float(b_rec["infer_ev_s"])
                t_ep = float(b_rec["train_sec_per_epoch"])
                # Standardized 12-epoch wall estimate from identical hardware slot (train + val per epoch)
                tot_min = round(12.0 * (float(b_rec["train_sec_per_epoch"]) + float(b_rec["val_sec_per_epoch"])) / 60.0, 2)
                vram_tr = float(b_rec["peak_vram_train_allocated_mib"])
                vram_in = float(b_rec["peak_vram_infer_allocated_mib"])
                src_tag = f"gpu0_sym_{b_rec['core_mask']}"
            else:
                tr_ev_s = rt["mean_train_ev_s"]
                in_ev_s = rt["infer_ev_s"]
                t_ep = rt["mean_train_sec_per_epoch"]
                tot_min = rt["total_train_wall_min"]
                vram_tr = rt["peak_vram_train_mib"]
                vram_in = rt["peak_vram_infer_mib"]
                src_tag = "full_run"
            efficiency_rows.append(
                {
                    "dataset": ds_name,
                    "model": label,
                    "epochs": rt["epochs"],
                    "train_ev_s": round(tr_ev_s, 2),
                    "train_speedup": round(tr_ev_s / nat_rt["train_ev_s"], 2),
                    "infer_ev_s": round(in_ev_s, 2),
                    "infer_speedup": round(in_ev_s / nat_rt["infer_ev_s"], 2),
                    "time_per_epoch_sec": round(t_ep, 2),
                    "total_train_min": tot_min,
                    "peak_vram_train_mib": round(vram_tr, 2),
                    "peak_vram_infer_mib": round(vram_in, 2),
                    "benchmark_source": src_tag,
                }
            )

    # Save CSV (strictly NO accuracy column!)
    csv_rows: list[dict[str, Any]] = []
    def _push_csv(group: str, variant: str, ds_name: str, rule: str, m: dict[str, Any], rt: dict[str, Any] | None = None) -> None:
        row = {
            "group": group,
            "variant": variant,
            "dataset": ds_name,
            "rule": rule,
            "val_50_50_fp": m.get("val_50_50_fp"),
            "tp": m.get("tp"),
            "fp": m.get("fp"),
            "tn": m.get("tn"),
            "fn": m.get("fn"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "mcc": m.get("mcc"),
            "auroc": m.get("auroc"),
            "auprc": m.get("auprc"),
            "alert_subgraphs": m.get("alert_subgraphs"),
            "mean_train_ev_s": rt.get("mean_train_ev_s", rt.get("train_ev_s")) if rt else None,
            "infer_ev_s": rt.get("infer_ev_s") if rt else None,
            "peak_vram_train_mib": rt.get("peak_vram_train_mib") if rt else None,
            "peak_vram_infer_mib": rt.get("peak_vram_infer_mib") if rt else None,
        }
        assert "accuracy" not in row and "acc" not in row
        csv_rows.append(row)

    for ds_name in DATASETS:
        _push_csv("main_baseline", "Native_ORTHRUS_seed0", ds_name, "VMax+KM", native[ds_name]["VMax+KM"], native[ds_name]["runtime"])
        _push_csv("main_baseline", "Native_ORTHRUS_seed0", ds_name, "VMaxOnly", native[ds_name]["VMaxOnly"], native[ds_name]["runtime"])
        _push_csv("ablation", "Full Framework (Ours)", ds_name, "Subgraph_PeakAnchor", co_results["full_framework"][ds_name], runtimes["mstc_ours"][ds_name])
        _push_csv("ablation", "w/o Norm & Cold-Drop", ds_name, "Subgraph_PeakAnchor", co_results["ablation_wo_norm_colddrop"][ds_name], runtimes["ablation_wo_norm_colddrop"][ds_name])
        _push_csv("ablation", "w/o SemHead", ds_name, "Subgraph_PeakAnchor", co_results["ablation_wo_semhead"][ds_name], runtimes["ablation_wo_semhead"][ds_name])
        _push_csv("ablation", "w/o AsymAttr", ds_name, "Subgraph_PeakAnchor_Raw", co_results["ablation_wo_asym_attr"][ds_name], runtimes["mstc_ours"][ds_name])
        _push_csv("ablation", "w/o CoSubgraph", ds_name, "VMaxOnly_AsymAttr", co_results["ablation_wo_cosubgraph"][ds_name], runtimes["mstc_ours"][ds_name])
        for bname, van_id, ours_id in backbone_order:
            _push_csv("backbone_matrix", f"{bname}_Vanilla", ds_name, "VMax+KM", vanilla_results[van_id][ds_name]["VMax+KM"], runtimes[van_id][ds_name])
            _push_csv("backbone_matrix", f"{bname}_Vanilla", ds_name, "VMaxOnly", vanilla_results[van_id][ds_name]["VMaxOnly"], runtimes[van_id][ds_name])
            rt_id = "mstc_ours" if ours_id == "full_framework" else ours_id
            _push_csv("backbone_matrix", f"{bname}_Ours", ds_name, "Subgraph_PeakAnchor", co_results[ours_id][ds_name], runtimes[rt_id][ds_name])
        _push_csv("protocol2_reuse", "MSTC_Protocol2_PaperW2V", ds_name, "Subgraph_PeakAnchor", p2_dual_results[ds_name], None)

    csv_path = OUT_DIR / "all_experiments_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    all_json = {
        "formal_spec_path": str(FORMAL_SPEC_PATH),
        "protocol": "train_only",
        "step1c_regression_verified": True,
        "manifests_audit": manifests_audit,
        "literature_references": LITERATURE_REFS,
        "native_orthrus_seed0": native,
        "ablations": {
            "full_framework": co_results["full_framework"],
            "wo_norm_colddrop": co_results["ablation_wo_norm_colddrop"],
            "wo_semhead": co_results["ablation_wo_semhead"],
            "wo_asym_attr": co_results["ablation_wo_asym_attr"],
            "wo_cosubgraph": co_results["ablation_wo_cosubgraph"],
        },
        "backbone_matrix": backbone_matrix,
        "efficiency_rtx4090": efficiency_rows,
        "standardized_table2_benchmark": std_bench,
        "table5_protocol_and_sensitivity": {
            "protocol2_paper_w2v_formal_v2_2": p2_dual_results,
            "p22_type_label_smoothing_0_01": p22_ctrl,
            "hub_degree_threshold_sweep_p21": hub_sens,
        },
        "runtimes_all_runs": runtimes,
        "cpu_eval_wall_seconds": round(perf_counter() - t_start, 2),
    }
    json_path = OUT_DIR / "all_experiments_metrics.json"
    json_path.write_text(json.dumps(all_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # =========================================================================
    # Build LaTeX tables (paper_tables.tex) & Markdown Report
    # =========================================================================
    tex_lines: list[str] = [
        "% Auto-generated SCI Paper Tables (IEEE / Elsevier booktabs format)",
        "% Strict Zero-Leakage Protocol 1 (train_only), Formal FROZEN_FRAMEWORK_SPEC v2.2",
        "% Note: Accuracy is intentionally omitted due to extreme class imbalance (~0.01% attack nodes).",
        "",
    ]

    # --- TABLE 1 ---
    tex_lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main detection comparison on DARPA THEIA E3 and E5. Upper block cites literature-protocol baselines ($\\dagger$); lower block compares all methods strictly under zero-leakage Protocol~1 (\\texttt{train\\_only}, seed=0) with identical dataset splits and label sets. Same-protocol best values are highlighted in \\textbf{bold}.}",
        "\\label{tab:main_comparison}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{l|cccccccc|c}",
        "\\toprule",
        "\\textbf{Method / Rule} & \\textbf{TP} & \\textbf{FP} & \\textbf{Prec} & \\textbf{Rec} & \\textbf{F1} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{VAL 50/50 FP} \\\\",
        "\\midrule",
    ])
    for ds_idx, ds_name in enumerate(DATASETS):
        ds_title = "DARPA THEIA E3 (118 attack nodes)" if ds_name == "THEIA_E3" else "DARPA THEIA E5 (69 attack nodes)"
        tex_lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{Panel {chr(65+ds_idx)}: {ds_title}}}}} \\\\")
        tex_lines.append("\\midrule")
        for ref in LITERATURE_REFS:
            r = ref[ds_name]
            fp_s = r.get("fp_display", str(r["fp"]))
            tex_lines.append(
                f"${ref['method']}$ & {r['tp']} & {fp_s} & {_fmt(r['precision'], 2)} & -- & -- & {_fmt(r['mcc'], 2)} & -- & -- & -- \\\\"
            )
        tex_lines.append("\\midrule")
        p1_rows = [
            ("Native\\_ORTHRUS (VMax+KM)", native[ds_name]["VMax+KM"]),
            ("Native\\_ORTHRUS (VMaxOnly)", native[ds_name]["VMaxOnly"]),
            ("Vanilla MSTC (VMax+KM)", vanilla_results["backbone_mstc_vanilla"][ds_name]["VMax+KM"]),
            ("Vanilla MSTC (VMaxOnly)", vanilla_results["backbone_mstc_vanilla"][ds_name]["VMaxOnly"]),
            ("Ours (MSTC + Frozen v2.2)", co_results["full_framework"][ds_name]),
        ]
        # Auto-bold best in Protocol 1 block for Prec, Rec, F1, MCC, AUROC, AUPRC
        best_p1: dict[str, float] = {}
        for metric in ("precision", "recall", "f1", "mcc", "auroc", "auprc"):
            vals = [_nz(m[metric]) for _, m in p1_rows if m[metric] is not None]
            best_p1[metric] = max(vals) if vals else -1.0
        for name, m in p1_rows:
            is_best = lambda k: m[k] is not None and abs(float(m[k]) - best_p1[k]) < 1e-6 and best_p1[k] > 0
            p_s = _bold_if(_fmt(m["precision"]), is_best("precision"))
            r_s = _bold_if(_fmt(m["recall"]), is_best("recall"))
            f1_s = _bold_if(_fmt(m["f1"]), is_best("f1"))
            mcc_s = _bold_if(_fmt(m["mcc"]), is_best("mcc"))
            auroc_s = _bold_if(_fmt(m["auroc"]), is_best("auroc"))
            auprc_s = _bold_if(_fmt(m["auprc"]), is_best("auprc"))
            v50_s = "--" if m["val_50_50_fp"] is None else str(m["val_50_50_fp"])
            tex_lines.append(
                f"{name} & {m['tp']} & {m['fp']} & {p_s} & {r_s} & {f1_s} & {mcc_s} & {auroc_s} & {auprc_s} & {v50_s} \\\\"
            )
        if ds_idx == 0:
            tex_lines.append("\\midrule")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{minipage}{\\textwidth}\\footnotesize\\vspace{4pt}",
        "$\\dagger$ Literature values cited directly from ORTHRUS (USENIX Sec'25) under original full-corpus/paper settings. "
        "Lower block enforces strict zero-leakage Protocol~1 (\\texttt{train\\_only}, \\texttt{type\\_label\\_smoothing=0.0}). "
        "\\texttt{Vanilla MSTC} uses fast representation-only training without RCD negative sampling (matched in architecture/optimizer to MSTC). "
        "\\texttt{Native\\_ORTHRUS} VAL 50/50 raw per-event score arrays were not exported by the reference pipeline (--).",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ])

    # --- TABLE 2 ---
    tex_lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{System runtime throughput and peak CUDA memory efficiency on NVIDIA GeForce RTX~4090 across DARPA THEIA E3 and E5.}",
        "\\label{tab:system_efficiency}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{ll|rrrrrrr}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Train ev/s} & \\textbf{Train Spd.} & \\textbf{Infer ev/s} & \\textbf{Infer Spd.} & \\textbf{Time/Ep (s)} & \\textbf{Total (min)} & \\textbf{VRAM (MiB)} \\\\",
        "\\midrule",
    ])
    for ds_idx, ds_name in enumerate(DATASETS):
        rows_ds = [r for r in efficiency_rows if r["dataset"] == ds_name]
        best_tr = max(r["train_ev_s"] for r in rows_ds)
        best_in = max(r["infer_ev_s"] for r in rows_ds)
        lowest_vram = min(max(r["peak_vram_train_mib"], r["peak_vram_infer_mib"]) for r in rows_ds)
        for r in rows_ds:
            vram_pk = max(r["peak_vram_train_mib"], r["peak_vram_infer_mib"])
            tr_s = _bold_if(f"{r['train_ev_s']:,.1f}", abs(r["train_ev_s"] - best_tr) < 1e-4)
            sp_tr = f"{r['train_speedup']:.1f}$\\times$" if r["train_speedup"] > 1.0 else "1.0$\\times$"
            in_s = _bold_if(f"{r['infer_ev_s']:,.1f}", abs(r["infer_ev_s"] - best_in) < 1e-4)
            sp_in = f"{r['infer_speedup']:.1f}$\\times$" if r["infer_speedup"] > 1.0 else "1.0$\\times$"
            vr_s = _bold_if(f"{vram_pk:,.1f}", abs(vram_pk - lowest_vram) < 1e-4)
            tex_lines.append(
                f"{_tex_escape(ds_name)} & {_tex_escape(r['model'])} & {tr_s} & {sp_tr} & {in_s} & {sp_in} & "
                f"{r['time_per_epoch_sec']:.1f} & {r['total_train_min']:.1f} & {vr_s} \\\\"
            )
        if ds_idx == 0:
            tex_lines.append("\\midrule")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{minipage}{\\textwidth}\\footnotesize\\vspace{4pt}",
        "Measured on NVIDIA GeForce RTX~4090 (24~GiB) with identical physical core affinity (GPU~0, symmetric 4~P-core + 8~E-core slice \\texttt{0-7,16-23}, \\texttt{torch.set\\_num\\_threads(2)}, \\texttt{PYTORCH\\_CUDA\\_ALLOC\\_CONF=expandable\\_segments:True}). "
        "\\texttt{Native\\_ORTHRUS\\_seed0} runs 6 epochs with RCD negative sampling; all \\texttt{+ Ours} backbones run 12 epochs (Total train time scales standardized 1-epoch train+val wall time to 12 epochs). "
        "VRAM reports peak allocated CUDA memory (\\texttt{max(train, infer)}).",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ])

    # --- TABLE 3 ---
    ablation_rows = [
        ("Full Framework (Ours)", "full_framework"),
        ("w/o Norm \\& Cold-Drop", "ablation_wo_norm_colddrop"),
        ("w/o SemHead$^{\\ddagger}$", "ablation_wo_semhead"),
        ("w/o AsymAttr", "ablation_wo_asym_attr"),
        ("w/o CoSubgraph", "ablation_wo_cosubgraph"),
    ]
    tex_lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Ablation study on the MSTC backbone under strict Protocol~1 (\\texttt{train\\_only}, \\texttt{type\\_label\\_smoothing=0.0}) and identical formal v2.2 post-processing parameters.}",
        "\\label{tab:ablation}",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\begin{tabular}{l|cccccccc|cc}",
        "\\toprule",
        "\\textbf{Variant} & \\textbf{TP} & \\textbf{FP} & \\textbf{Prec} & \\textbf{Rec} & \\textbf{F1} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{VAL50 FP} & \\textbf{Subg.} \\\\",
        "\\midrule",
    ])
    for ds_idx, ds_name in enumerate(DATASETS):
        tex_lines.append(f"\\multicolumn{{11}}{{l}}{{\\textit{{{_tex_escape(ds_name)}}}}} \\\\")
        tex_lines.append("\\midrule")
        best_ab: dict[str, float] = {}
        for k in ("precision", "recall", "f1", "mcc", "auroc", "auprc"):
            vals = [_nz(co_results[key][ds_name][k]) for _, key in ablation_rows if co_results[key][ds_name][k] is not None]
            best_ab[k] = max(vals) if vals else -1.0
        for label, key in ablation_rows:
            m = co_results[key][ds_name]
            b = lambda k: m[k] is not None and abs(float(m[k]) - best_ab[k]) < 1e-6 and best_ab[k] > 0
            subg = "--" if m["alert_subgraphs"] is None else str(m["alert_subgraphs"])
            tex_lines.append(
                f"{label} & {m['tp']} & {m['fp']} & {_bold_if(_fmt(m['precision']), b('precision'))} & "
                f"{_bold_if(_fmt(m['recall']), b('recall'))} & {_bold_if(_fmt(m['f1']), b('f1'))} & "
                f"{_bold_if(_fmt(m['mcc']), b('mcc'))} & {_bold_if(_fmt(m['auroc']), b('auroc'))} & "
                f"{_bold_if(_fmt(m['auprc']), b('auprc'))} & {m['val_50_50_fp']} & {subg} \\\\"
            )
        if ds_idx == 0:
            tex_lines.append("\\midrule")
    wo_sem_e3_rate = (
        float(std_bench["models"]["ablation_wo_semhead"]["THEIA_E3"]["train_ev_s"])
        if std_bench and "ablation_wo_semhead" in std_bench.get("models", {})
        else float(runtimes["ablation_wo_semhead"]["THEIA_E3"]["mean_train_ev_s"])
    )
    wo_sem_e5_rate = (
        float(std_bench["models"]["ablation_wo_semhead"]["THEIA_E5"]["train_ev_s"])
        if std_bench and "ablation_wo_semhead" in std_bench.get("models", {})
        else float(runtimes["ablation_wo_semhead"]["THEIA_E5"]["mean_train_ev_s"])
    )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{minipage}{\\textwidth}\\footnotesize\\vspace{4pt}",
        "$\\ddagger$ \\texttt{w/o SemHead} keeps Cold-Drop enabled (\\texttt{node\\_dropout=0.25}, \\texttt{history\\_drop\\_prob=0.15}) while removing the SemanticHead branch and loss; "
        f"standardized GPU~0 (\\texttt{{0-7,16-23}}) training throughput is {wo_sem_e3_rate:,.1f} ev/s (E3) and {wo_sem_e5_rate:,.1f} ev/s (E5).",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ])

    # --- TABLE 4 ---
    tex_lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-backbone generalizability across four message-passing/attention encoders under Protocol~1 (\\texttt{train\\_only}, seed=0) with zero parameter re-tuning across backbones. $\\Delta$ measures \\texttt{+ Ours} relative to \\texttt{Vanilla (VMax+KM)}.}",
        "\\label{tab:backbone_matrix}",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{tabular}{ll|cccccc|c}",
        "\\toprule",
        "\\textbf{Backbone / Variant} & \\textbf{Rule} & \\textbf{TP/FP} & \\textbf{Prec} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{$\\Delta$MCC / $\\Delta$Prec} & \\textbf{VAL50 FP} \\\\",
        "\\midrule",
    ])
    for ds_idx, ds_name in enumerate(DATASETS):
        tex_lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{_tex_escape(ds_name)}}}}} \\\\")
        tex_lines.append("\\midrule")
        sub_bm = [r for r in backbone_matrix if r["dataset"] == ds_name]
        best_mcc = max(_nz(r["ours"]["mcc"]) for r in sub_bm)
        best_prec = max(_nz(r["ours"]["precision"]) for r in sub_bm)
        for r in sub_bm:
            bk = r["backbone"]
            vkm = r["vanilla_vmax_km"]
            vmo = r["vanilla_vmax_only"]
            om = r["ours"]
            dk = r["delta_vs_vmax_km"]
            tex_lines.append(
                f"{bk} (Vanilla) & VMax+KM & {vkm['tp']}/{vkm['fp']} & {_fmt(vkm['precision'])} & {_fmt(vkm['mcc'])} & "
                f"{_fmt(vkm['auroc'])} & {_fmt(vkm['auprc'])} & -- & {vkm['val_50_50_fp']} \\\\"
            )
            tex_lines.append(
                f"{bk} (Vanilla) & VMaxOnly & {vmo['tp']}/{vmo['fp']} & {_fmt(vmo['precision'])} & {_fmt(vmo['mcc'])} & "
                f"{_fmt(vmo['auroc'])} & {_fmt(vmo['auprc'])} & -- & {vmo['val_50_50_fp']} \\\\"
            )
            mcc_s = _bold_if(_fmt(om["mcc"]), om["mcc"] is not None and abs(om["mcc"] - best_mcc) < 1e-6)
            prec_s = _bold_if(_fmt(om["precision"]), om["precision"] is not None and abs(om["precision"] - best_prec) < 1e-6)
            tex_lines.append(
                f"\\textbf{{{bk} (+ Ours)}} & Frozen v2.2 & {om['tp']}/{om['fp']} & {prec_s} & {mcc_s} & "
                f"{_fmt(om['auroc'])} & {_fmt(om['auprc'])} & {dk['mcc']:+.4f} / {dk['precision']:+.4f} & {om['val_50_50_fp']} \\\\"
            )
            tex_lines.append("\\midrule")
    # Remove trailing \midrule before \bottomrule
    if tex_lines[-1] == "\\midrule":
        tex_lines.pop()
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{minipage}{\\textwidth}\\footnotesize\\vspace{4pt}",
        "All \\texttt{Vanilla} baselines omit Norm+Cold-Drop and SemHead (same fast single-pass architecture/optimizer) and use node-level \\texttt{VMax+KM}/\\texttt{VMaxOnly}. "
        "All \\texttt{+ Ours} models strictly share the exact same frozen \\texttt{FROZEN\\_FRAMEWORK\\_SPEC.json} parameters without backbone-specific tuning. "
        "Undefined precision/MCC (zero predicted positives) is treated as 0.0000 when computing $\\Delta$.",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ])

    # --- TABLE 5 ---
    tex_lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Anti-leakage protocol comparison, label-smoothing tail calibration control, and post-processing parameter sensitivity plateau (formal v2.2 detector).}",
        "\\label{tab:protocol_and_sensitivity}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{ll|cccccc|c}",
        "\\toprule",
        "\\textbf{Study / Setting} & \\textbf{Dataset} & \\textbf{TP/FP} & \\textbf{Prec} & \\textbf{Rec} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{VAL50 FP} \\\\",
        "\\midrule",
    ])
    t5_top = [
        ("Protocol 1 (\\texttt{train\\_only}, \\texttt{type\\_ls=0.0}, Ours)", ds, co_results["full_framework"][ds])
        for ds in DATASETS
    ] + [
        ("Protocol 2 (\\texttt{paper\\_w2v} reuse, Frozen v2.2)", ds, p2_dual_results[ds])
        for ds in DATASETS
    ] + [
        ("P2.2 Control (\\texttt{train\\_only}, \\texttt{type\\_ls=0.01})", ds, p22_ctrl[ds])
        for ds in DATASETS
    ]
    for label, ds_name, m in t5_top:
        tex_lines.append(
            f"{label} & {_tex_escape(ds_name)} & {m['tp']}/{m['fp']} & {_fmt(m['precision'])} & {_fmt(m['recall'])} & "
            f"{_fmt(m['mcc'])} & {_fmt(m['auroc'])} & {_fmt(m['auprc'])} & {m['val_50_50_fp']} \\\\"
        )
    tex_lines.append("\\midrule")
    tex_lines.append("\\multicolumn{9}{l}{\\textit{Selected \\texttt{hub\\_degree\\_threshold} sweep on Protocol 1 (P2.1, identical E3/E5 parameter)}} \\\\")
    tex_lines.append("\\midrule")
    sel_h = {"80", "100", "120", "150", "180", "200", "220", "250", "300", "500"}
    for r_e3, r_e5 in zip(hub_sens["THEIA_E3"], hub_sens["THEIA_E5"]):
        if r_e3["param_value"] not in sel_h:
            continue
        for ds_name, r in (("THEIA_E3", r_e3), ("THEIA_E5", r_e5)):
            star = " (frozen)" if r["param_value"] == "200" else ""
            prec_v = None if r["precision"] == "" else float(r["precision"])
            rec_v = None if r["recall"] == "" else float(r["recall"])
            mcc_v = None if r["mcc"] == "" else float(r["mcc"])
            aur_v = None if r["auroc"] == "" else float(r["auroc"])
            aup_v = None if r["auprc"] == "" else float(r["auprc"])
            tex_lines.append(
                f"\\texttt{{hub\\_degree\\_threshold={r['param_value']}}}{star} & {_tex_escape(ds_name)} & "
                f"{r['tp']}/{r['fp']} & {_fmt(prec_v)} & {_fmt(rec_v)} & {_fmt(mcc_v)} & "
                f"{_fmt(aur_v)} & {_fmt(aup_v)} & {r['val_50_50_fp']} \\\\"
            )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])

    tex_str = "\n".join(tex_lines)
    _validate_latex_tables(tex_str)
    tex_path = OUT_DIR / "paper_tables.tex"
    tex_path.write_text(tex_str, encoding="utf-8")

    # =========================================================================
    # Build Markdown Summary Report (PAPER_FINAL_SUMMARY_REPORT.md)
    # =========================================================================
    md: list[str] = [
        "# MSTC + Peak-Anchor v2.2 SCI 论文全量实验汇总报告",
        "",
        f"- **正式锁版规范**: `{FORMAL_SPEC_PATH}` (`protocol=train_only`, `type_label_smoothing=0.0`, `peak_anchor_asym`, `alpha=1.05`, `hub_degree_threshold=200`, `bridge_max_deg=5`, `hourly_rate=1.0/h`)",
        f"- **只读保护状态**: `mstc_phase2_1_v1`、`nta_runtime_v3_2_p0_seed0` 等 6 个受保护目录仅只读复用",
        f"- **零泄漏审计**: 全部 {len(manifests_audit) * 2} 组 Protocol 1 运行均验证 `test_read: false`、`w2v_corpus_scope: train_only`、`type_label_smoothing: 0.0`",
        "",
        "## Table 1：主实验对比（双区块分层：文献协议† vs 严格零泄漏 Protocol 1）",
        "",
        "| Dataset | Method / Rule | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | VAL 50/50 FP |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for ds_name in DATASETS:
        for ref in LITERATURE_REFS:
            r = ref[ds_name]
            fp_s = r.get("fp_display", str(r["fp"]))
            md.append(f"| {ds_name} | {ref['md_method']} | {r['tp']} | {fp_s} | {_fmt_md(r['precision'], 2)} | - | - | {_fmt_md(r['mcc'], 2)} | - | - | - |")
        for name, m in [
            ("Native_ORTHRUS_seed0 (VMax+KM)", native[ds_name]["VMax+KM"]),
            ("Native_ORTHRUS_seed0 (VMaxOnly)", native[ds_name]["VMaxOnly"]),
            ("Vanilla MSTC (VMax+KM)", vanilla_results["backbone_mstc_vanilla"][ds_name]["VMax+KM"]),
            ("Vanilla MSTC (VMaxOnly)", vanilla_results["backbone_mstc_vanilla"][ds_name]["VMaxOnly"]),
            ("**Ours (MSTC + Frozen v2.2)**", co_results["full_framework"][ds_name]),
        ]:
            md.append(
                f"| {ds_name} | {name} | {m['tp']} | {m['fp']} | {_fmt_md(m['precision'])} | {_fmt_md(m['recall'])} | "
                f"{_fmt_md(m['f1'])} | {_fmt_md(m['mcc'])} | {_fmt_md(m['auroc'])} | {_fmt_md(m['auprc'])} | {_fmt_int(m['val_50_50_fp'])} |"
            )

    md.extend([
        "",
        "## Table 2：系统效率与显存实测对比（NVIDIA GeForce RTX 4090）",
        "",
        "| Dataset | Model | Epochs | Train ev/s | Train Speedup | Infer ev/s | Infer Speedup | Time/Ep (s) | Total (min) | Peak VRAM Train/Infer (MiB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in efficiency_rows:
        md.append(
            f"| {r['dataset']} | {r['model']} | {r['epochs']} | {r['train_ev_s']:,.1f} | {r['train_speedup']:.1f}x | "
            f"{r['infer_ev_s']:,.1f} | {r['infer_speedup']:.1f}x | {r['time_per_epoch_sec']:.1f} | {r['total_train_min']:.1f} | "
            f"{r['peak_vram_train_mib']:.1f} / {r['peak_vram_infer_mib']:.1f} |"
        )

    md.extend([
        "",
        "## Table 3：消融实验结果（MSTC 骨干，Strict Protocol 1）",
        "",
        "| Dataset | Variant | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | VAL 50/50 FP | Alert Subgraphs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for ds_name in DATASETS:
        for label, key in [
            ("**Full Framework (Ours)**", "full_framework"),
            ("w/o Norm & Cold-Drop", "ablation_wo_norm_colddrop"),
            ("w/o SemHead*", "ablation_wo_semhead"),
            ("w/o AsymAttr", "ablation_wo_asym_attr"),
            ("w/o CoSubgraph (VMaxOnly)", "ablation_wo_cosubgraph"),
        ]:
            m = co_results[key][ds_name]
            md.append(
                f"| {ds_name} | {label} | {m['tp']} | {m['fp']} | {_fmt_md(m['precision'])} | {_fmt_md(m['recall'])} | "
                f"{_fmt_md(m['f1'])} | {_fmt_md(m['mcc'])} | {_fmt_md(m['auroc'])} | {_fmt_md(m['auprc'])} | "
                f"{m['val_50_50_fp']} | {_fmt_int(m['alert_subgraphs'])} |"
            )
    md.append(
        f"\n> *注：`w/o SemHead` 保留冷启动正则（`node_dropout=0.25, history_drop_prob=0.15`），同口径标准化测速（GPU 0, `0-7,16-23`）训练吞吐率为 E3 `{wo_sem_e3_rate:,.1f} ev/s`、E5 `{wo_sem_e5_rate:,.1f} ev/s`。"
    )

    md.extend([
        "",
        "## Table 4：跨骨干网络通用性矩阵（4 骨干 x {Vanilla, + Ours}）",
        "",
        "| Dataset | Backbone | Vanilla (VMax+KM) TP/FP / Prec / MCC / VAL50 | Vanilla (VMaxOnly) TP/FP / Prec / MCC / VAL50 | + Ours (Frozen v2.2) TP/FP / Prec / MCC / AUROC / AUPRC / VAL50 | ΔMCC / ΔPrec / ΔAUROC / ΔAUPRC (vs VMax+KM) |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for r in backbone_matrix:
        vkm = r["vanilla_vmax_km"]
        vmo = r["vanilla_vmax_only"]
        om = r["ours"]
        dk = r["delta_vs_vmax_km"]
        md.append(
            f"| {r['dataset']} | {r['backbone']} | "
            f"{vkm['tp']}/{vkm['fp']} / {_fmt_md(vkm['precision'])} / {_fmt_md(vkm['mcc'])} / {vkm['val_50_50_fp']} | "
            f"{vmo['tp']}/{vmo['fp']} / {_fmt_md(vmo['precision'])} / {_fmt_md(vmo['mcc'])} / {vmo['val_50_50_fp']} | "
            f"**{om['tp']}/{om['fp']} / {_fmt_md(om['precision'])} / {_fmt_md(om['mcc'])} / {_fmt_md(om['auroc'])} / {_fmt_md(om['auprc'])} / {om['val_50_50_fp']}** | "
            f"{dk['mcc']:+.4f} / {dk['precision']:+.4f} / {dk['auroc']:+.4f} / {dk['auprc']:+.4f} |"
        )

    md.extend([
        "",
        "## Table 5：防泄漏协议对比、Label Smoothing 控制与 `hub_degree_threshold` 稳态平台",
        "",
        "| Study / Parameter | Dataset | TP/FP | Prec | Rec | MCC | AUROC | AUPRC | VAL 50/50 FP | Alert Subg. |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for label, ds_name, m in [
        ("Protocol 1 (`train_only`, `type_ls=0.0`, P2.1)", "THEIA_E3", co_results["full_framework"]["THEIA_E3"]),
        ("Protocol 1 (`train_only`, `type_ls=0.0`, P2.1)", "THEIA_E5", co_results["full_framework"]["THEIA_E5"]),
        ("Protocol 2 (`paper_w2v` reuse, Frozen v2.2)", "THEIA_E3", p2_dual_results["THEIA_E3"]),
        ("Protocol 2 (`paper_w2v` reuse, Frozen v2.2)", "THEIA_E5", p2_dual_results["THEIA_E5"]),
        ("P2.2 Control (`train_only`, `type_ls=0.01`)", "THEIA_E3", p22_ctrl["THEIA_E3"]),
        ("P2.2 Control (`train_only`, `type_ls=0.01`)", "THEIA_E5", p22_ctrl["THEIA_E5"]),
    ]:
        md.append(
            f"| {label} | {ds_name} | {m['tp']}/{m['fp']} | {_fmt_md(m['precision'])} | {_fmt_md(m['recall'])} | "
            f"{_fmt_md(m['mcc'])} | {_fmt_md(m['auroc'])} | {_fmt_md(m['auprc'])} | {m['val_50_50_fp']} | "
            f"{_fmt_int(m.get('alert_subgraphs', m.get('n_alerted_subgraphs')))} |"
        )
    for r_e3, r_e5 in zip(hub_sens["THEIA_E3"], hub_sens["THEIA_E5"]):
        for ds_name, r in (("THEIA_E3", r_e3), ("THEIA_E5", r_e5)):
            tag = " **(Frozen)**" if r["param_value"] == "200" else ""
            p_s = _fmt_md(float(r["precision"])) if r["precision"] != "" else "-"
            rc_s = _fmt_md(float(r["recall"])) if r["recall"] != "" else "-"
            mc_s = _fmt_md(float(r["mcc"])) if r["mcc"] != "" else "-"
            au_s = _fmt_md(float(r["auroc"])) if r["auroc"] != "" else "-"
            ap_s = _fmt_md(float(r["auprc"])) if r["auprc"] != "" else "-"
            md.append(
                f"| `hub_degree_threshold={r['param_value']}`{tag} | {ds_name} | {r['tp']}/{r['fp']} | "
                f"{p_s} | {rc_s} | {mc_s} | {au_s} | "
                f"{ap_s} | {r['val_50_50_fp']} | {r['n_alerted_subgraphs']} |"
            )

    md.extend([
        "",
        "## 零泄漏与清单完整性核查",
        "",
        "| Run ID | Dataset | `test_read` | `w2v_corpus_scope` | `type_label_smoothing` | Manifest Path |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for exp_id, ds_map in manifests_audit.items():
        for ds_name, info in ds_map.items():
            md.append(
                f"| `{exp_id}` | {ds_name} | `{info['test_read']}` | `{info['w2v_corpus_scope']}` | "
                f"`{info['type_label_smoothing']}` | `{info['path']}` |"
            )

    md_str = "\n".join(md) + "\n"
    _validate_md_tables(md_str)
    md_path = OUT_DIR / "PAPER_FINAL_SUMMARY_REPORT.md"
    md_path.write_text(md_str, encoding="utf-8")

    print(
        f"[EXPORT OK] Wrote:\n  - {json_path}\n  - {csv_path}\n  - {tex_path}\n  - {md_path}\n"
        f"Total pure-CPU eval+export time: {perf_counter() - t_start:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
