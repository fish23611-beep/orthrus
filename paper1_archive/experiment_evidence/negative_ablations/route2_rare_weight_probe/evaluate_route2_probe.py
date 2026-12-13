#!/usr/bin/env python3
"""Pure-CPU Frozen-Protocol Evaluation & Tail-Peak Forensics for Route 2 Rare Edge-Weight Probe.

Strictly enforces:
- Pure CPU (`CUDA_VISIBLE_DEVICES=""`), torch threads 2 / interop 1.
- Exact frozen post-processing spec (`FROZEN_FRAMEWORK_SPEC.json`), zero parameter tuning.
- Zero writes to any of the 6 read-only protected zones or existing paper delivery directories.
- Outputs isolated under `/tmp/orthrus-mstc-phase2-20261122/analyses/route2_rare_weight_probe/`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
PAPER_EVAL_DIR = REPO_ROOT / "analyses" / "paper_final_experiments"
FORENSICS_DIR = REPO_ROOT / "analyses" / "backbone_tail_forensics"
for p in (str(REPO_ROOT / "src"), str(PAPER_EVAL_DIR), str(FORENSICS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_and_export_paper as paper_eval  # noqa: E402
assert torch.get_num_threads() == 2 and torch.get_num_interop_threads() == 1
import readonly_audit  # noqa: E402
from config import rel2id  # noqa: E402
from mstc.co_anomaly_head import (  # noqa: E402
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    apply_asymmetric_attribution,
)
from mstc.metrics import compute_classification_metrics  # noqa: E402

PROBE_DIR = REPO_ROOT / "analyses" / "route2_rare_weight_probe"
ART_ROOT = Path("/tmp/route2_rare_weight_probe_artifacts")
P21_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")

METRICS_JSON_PATH = PROBE_DIR / "probe_metrics.json"
REPORT_MD_PATH = PROBE_DIR / "PROBE_REPORT.md"

DATASETS = ("THEIA_E3", "THEIA_E5")
PROBE_RUNS: list[tuple[str, str, float]] = [
    ("E3_gamma025", "THEIA_E3", 0.25),
    ("E3_gamma050", "THEIA_E3", 0.50),
    ("E5_gamma025", "THEIA_E5", 0.25),
    ("E5_gamma050", "THEIA_E5", 0.50),
]
NODE_TYPE_NAME = {0: "subject", 1: "file", 2: "netflow"}


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _fmt_f(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _fmt_ratio(val: float | None, digits: int = 3) -> str:
    return "-" if val is None else f"{val:.{digits}f}×"


def _new_detector(ds: dict[str, Any], det_kwargs: dict[str, Any]) -> CoAnomalyDetector:
    d = CoAnomalyDetector(**det_kwargs)
    d.train_template_counts_ = ds["train_template_counts"]
    d.train_events_count_ = ds["train_events_count"]
    d.train_fitted_ = True
    return d


def _build_dense_pos(uniq_nodes: np.ndarray) -> np.ndarray:
    max_id = int(uniq_nodes[-1]) if uniq_nodes.size > 0 else -1
    dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
    dense_pos[uniq_nodes] = np.arange(uniq_nodes.size, dtype=np.int64)
    return dense_pos


def _compute_val_node_asym(
    det: CoAnomalyDetector,
    src: np.ndarray,
    dst: np.ndarray,
    scores: np.ndarray,
    uniq_nodes: np.ndarray,
    node_types: np.ndarray,
    node_tpls: dict[int, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gamma, train_counts = det.compute_node_gamma_and_train_counts(uniq_nodes, node_types, node_tpls)
    g_src, g_dst = det._map_per_node_to_endpoints(src, dst, uniq_nodes, gamma)
    agg = aggregate_attributed_node_scores(
        src,
        dst,
        scores,
        g_src,
        g_dst,
        topk=det.topk,
        decay_positive_only=det.decay_positive_only,
    )
    assert np.array_equal(agg["node_ids"], uniq_nodes)
    return agg["node_ids"], agg["node_max"], gamma, train_counts


def _per_edge_type_loss_summary(
    val_rel: np.ndarray,
    val_lt: np.ndarray,
    test_rel: np.ndarray,
    test_lt: np.ndarray,
    is_gt_edge_test: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for idx in range(10):
        vm = val_rel == idx
        tm_gt = (test_rel == idx) & is_gt_edge_test
        tm_bg = (test_rel == idx) & (~is_gt_edge_test)
        rows.append(
            {
                "edge_type_index": idx,
                "edge_type_name": str(rel2id.get(idx + 1, f"EDGE_{idx}")),
                "val_count": int(np.sum(vm)),
                "val_mean_lt": round(float(np.mean(val_lt[vm])), 6) if np.any(vm) else None,
                "val_p99_lt": round(float(np.quantile(val_lt[vm], 0.99)), 6) if np.any(vm) else None,
                "val_max_lt": round(float(np.max(val_lt[vm])), 6) if np.any(vm) else None,
                "test_benign_count": int(np.sum(tm_bg)),
                "test_benign_mean_lt": round(float(np.mean(test_lt[tm_bg])), 6) if np.any(tm_bg) else None,
                "test_gt_count": int(np.sum(tm_gt)),
                "test_gt_mean_lt": round(float(np.mean(test_lt[tm_gt])), 6) if np.any(tm_gt) else None,
                "test_gt_max_lt": round(float(np.max(test_lt[tm_gt])), 6) if np.any(tm_gt) else None,
            }
        )
    return rows


def evaluate_single_run(
    *,
    run_id: str,
    dataset: str,
    gamma: float,
    run_dir: Path,
    ds: dict[str, Any],
    det_kwargs: dict[str, Any],
    val_rel: np.ndarray,
    test_rel: np.ndarray,
) -> dict[str, Any]:
    mf_path = run_dir / "frozen_val_manifest.json"
    val_npz_path = run_dir / "frozen" / "normal_val_raw.npz"
    test_npz_path = run_dir / "test_eval" / "test_event_scores.npz"
    if not (mf_path.exists() and val_npz_path.exists() and test_npz_path.exists()):
        return {
            "run_id": run_id,
            "dataset": dataset,
            "gamma": gamma,
            "run_dir": str(run_dir),
            "status": "FAILED_OR_INCOMPLETE",
            "missing_files": [
                str(p) for p in (mf_path, val_npz_path, test_npz_path) if not p.exists()
            ],
        }

    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    assert manifest.get("test_read") is False, f"{run_id} violated test_read=False"
    assert manifest.get("w2v_corpus_scope", "train_only") == "train_only", f"{run_id} not train_only"
    assert float(manifest.get("type_label_smoothing", 0.0)) == 0.0, f"{run_id} type_ls != 0.0"

    rare_weights_path = run_dir / "rare_edge_type_weights.json"
    rare_weights_doc = (
        json.loads(rare_weights_path.read_text(encoding="utf-8"))
        if rare_weights_path.exists()
        else None
    )

    with np.load(val_npz_path) as vraw:
        assert np.array_equal(vraw["srcnode"], ds["val_src"]), f"VAL src mismatch in {run_id}"
        assert np.array_equal(vraw["dstnode"], ds["val_dst"]), f"VAL dst mismatch in {run_id}"
        val_lt = vraw["loss_type"].astype(np.float64)
    with np.load(test_npz_path) as traw:
        assert np.array_equal(traw["srcnode"], ds["test_src"]), f"TEST src mismatch in {run_id}"
        assert np.array_equal(traw["dstnode"], ds["test_dst"]), f"TEST dst mismatch in {run_id}"
        test_lt = traw["loss_type"].astype(np.float64)

    assert np.all(np.isfinite(val_lt)) and np.min(val_lt) >= 0.0, f"Invalid VAL loss_type in {run_id}"
    assert np.all(np.isfinite(test_lt)) and np.min(test_lt) >= 0.0, f"Invalid TEST loss_type in {run_id}"

    mid = ds["val_mid"]
    v1_lt, v2_lt = val_lt[:mid], val_lt[mid:]
    node_types = ds["node_types"]
    gt_nodes = ds["gt_nodes"]
    gt_arr = ds["gt_arr"]
    test_uniq = ds["test_uniq"]
    test_deg = ds["test_deg"]
    test_y_true = ds["test_y_true"]
    val_uniq = ds["val_uniq"]
    val_deg = ds["val_deg"]
    test_dense_pos = _build_dense_pos(test_uniq)
    is_gt_edge_test = np.isin(ds["test_src"], gt_arr) | np.isin(ds["test_dst"], gt_arr)

    # 1. VAL 50/50 chronological holdout
    det50 = _new_detector(ds, det_kwargs)
    det50.fit_val(
        ds["v1_src"], ds["v1_dst"], ds["v1_t"], v1_lt,
        node_types, ds["val_tpls"],
        split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
    )
    out_v2 = det50.detect(
        ds["v2_src"], ds["v2_dst"], ds["v2_t"], v2_lt,
        node_types, ds["val_tpls"],
        return_subgraph_details=True,
        split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
    )
    dec50 = out_v2["decisions"][out_v2["primary_decision_key"]]
    val50_fp = int(np.sum(dec50["y_hat"]))
    val50_fp_sg = int(dec50.get("n_alerted_subgraphs", 0))

    # 2. Full VAL -> TEST (frozen CoAnomalyDetector)
    det = _new_detector(ds, det_kwargs)
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], val_lt,
        node_types, ds["val_tpls"],
        split_cache={"uniq_nodes": val_uniq, "degrees": val_deg},
    )
    assert val_sum["threshold_mode"] == "hourly_rate"
    assert int(val_sum["val_k_budget"]) == 30
    assert int(val_sum["hub_degree_threshold"]) == 200
    assert int(val_sum["bridge_max_deg"]) == 5
    assert val_sum["subgraph_gating_mode"] == "peak_anchor_asym"
    assert abs(float(val_sum["peak_anchor_alpha"]) - 1.05) < 1e-9

    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], test_lt,
        node_types, ds["test_tpls"],
        return_subgraph_details=True,
        split_cache={"uniq_nodes": test_uniq, "degrees": test_deg},
    )
    assert np.array_equal(out_test["node_ids"], test_uniq)
    dec = out_test["decisions"][out_test["primary_decision_key"]]
    y_hat = dec["y_hat"]
    m = compute_classification_metrics(test_y_true, y_hat, out_test["node_scores"])

    # 3. Tail-peak forensic diagnostics
    _, val_node_asym, val_gamma, val_train_counts = _compute_val_node_asym(
        det, ds["val_src"], ds["val_dst"], val_lt, val_uniq, node_types, ds["val_tpls"]
    )
    val_order = np.argsort(-val_node_asym, kind="mergesort")
    val_sorted = val_node_asym[val_order]
    val_max_asym = float(val_sorted[0])
    val_top2 = float(val_sorted[1])
    val_top3 = float(val_sorted[2])
    val_p999 = float(np.quantile(val_node_asym, 0.999))
    assert abs(val_max_asym - float(det.val_max_node_asym_)) < 1e-12
    tau_low = float(val_sum["tau_ev"])
    tau_high = float(det.peak_anchor_alpha * val_max_asym)

    val_top3_nodes = []
    for r_idx in range(min(3, val_order.size)):
        pos = int(val_order[r_idx])
        nid = int(val_uniq[pos])
        val_top3_nodes.append(
            {
                "rank": r_idx + 1,
                "node_id": nid,
                "node_type": NODE_TYPE_NAME.get(int(node_types[nid]), str(int(node_types[nid]))),
                "asym_max": round(float(val_node_asym[pos]), 6),
                "deg": int(val_deg[pos]),
                "c_train": int(val_train_counts[pos]),
                "gamma": round(float(val_gamma[pos]), 6),
                "template": str(ds["val_tpls"].get(nid, "<missing>")),
            }
        )

    test_asym_max = out_test["node_asym_max"]
    test_subgraphs = out_test["subgraphs"]
    gt_positions = np.flatnonzero(test_y_true == 1)
    gt_scores = test_asym_max[gt_positions]
    best_gt_local = int(np.argmax(gt_scores))
    best_gt_pos = int(gt_positions[best_gt_local])
    best_gt_nid = int(test_uniq[best_gt_pos])
    max_gt_asym = float(gt_scores[best_gt_local])
    max_gt_rank = int(np.sum(test_asym_max > max_gt_asym)) + 1

    gt_subgraphs: list[dict[str, Any]] = []
    captured_gt_nodes: set[int] = set()
    alerted_sg_summaries: list[dict[str, Any]] = []
    for sg_idx, sg in enumerate(test_subgraphs):
        act_nodes = [int(w) for w in sg["active_nodes"]]
        act_gt = [w for w in act_nodes if w in gt_nodes]
        act_fp = [w for w in act_nodes if w not in gt_nodes]
        sg_peak = float(sg["max_active_node_score"])
        sg_ratio = float(sg["peak_anchor_ratio"])
        if act_gt:
            captured_gt_nodes.update(act_gt)
            gt_only_peak = max(float(test_asym_max[test_dense_pos[w]]) for w in act_gt)
            gt_subgraphs.append(
                {
                    "subgraph_id": int(sg["subgraph_id"]),
                    "n_active_nodes": int(sg["n_active_nodes"]),
                    "n_gt_active": len(act_gt),
                    "n_fp_active": len(act_fp),
                    "n_template_edges": int(sg["n_template_edges"]),
                    "duration_seconds": round(float(sg["duration_seconds"]), 2),
                    "energy": round(float(sg["energy"]), 6),
                    "sg_peak": round(sg_peak, 6),
                    "sg_peak_ratio": round(sg_ratio, 6),
                    "gt_only_peak": round(gt_only_peak, 6),
                    "gt_only_peak_ratio": round(gt_only_peak / val_max_asym, 6),
                    "alerted": bool(sg_peak > tau_high),
                }
            )
        if sg_peak > tau_high:
            alerted_sg_summaries.append(
                {
                    "subgraph_id": int(sg["subgraph_id"]),
                    "n_active_nodes": int(sg["n_active_nodes"]),
                    "n_gt_active": len(act_gt),
                    "n_fp_active": len(act_fp),
                    "sg_peak": round(sg_peak, 6),
                    "sg_peak_ratio": round(sg_ratio, 6),
                }
            )

    gt_subgraphs.sort(key=lambda r: (-r["sg_peak"], -r["energy"]))
    best_gt_sg_peak = gt_subgraphs[0]["sg_peak"] if gt_subgraphs else None
    best_gt_sg_peak_ratio = gt_subgraphs[0]["sg_peak_ratio"] if gt_subgraphs else None

    # Training summary
    epochs_hist = manifest.get("epochs_history", [])
    best_ep = int(manifest.get("best_epoch", -1))
    best_ep_rec = epochs_hist[best_ep - 1] if 1 <= best_ep <= len(epochs_hist) else {}

    per_edge_summary = _per_edge_type_loss_summary(
        val_rel, val_lt, test_rel, test_lt, is_gt_edge_test
    )

    return {
        "run_id": run_id,
        "dataset": dataset,
        "gamma": float(gamma),
        "run_dir": str(run_dir),
        "status": "OK",
        "training": {
            "best_epoch": best_ep,
            "num_epochs": len(epochs_hist),
            "total_wall_seconds": manifest.get("total_wall_seconds"),
            "peak_cuda_allocated_mib": (manifest.get("memory_stats") or {}).get("peak_cuda_allocated_mib"),
            "best_ep_train_loss_type": _finite(best_ep_rec.get("train_loss_type")),
            "best_ep_train_loss_type_weighted": _finite(best_ep_rec.get("train_loss_type_weighted")),
            "best_ep_val_loss_type": _finite(best_ep_rec.get("val_loss_type")),
            "best_ep_val_score_phase2": _finite(best_ep_rec.get("val_score_phase2")),
            "last_ep_val_loss_type": _finite(epochs_hist[-1].get("val_loss_type")) if epochs_hist else None,
            "last_ep_val_score_phase2": _finite(epochs_hist[-1].get("val_score_phase2")) if epochs_hist else None,
        },
        "rare_edge_type_weights": rare_weights_doc,
        "detection": {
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
            "val_50_50_fp": val50_fp,
            "val_50_50_fp_subgraphs": val50_fp_sg,
            "alert_clusters": int(dec.get("n_alerted_subgraphs", 0)),
        },
        "tail_forensics": {
            "val_max": round(val_max_asym, 6),
            "val_top2": round(val_top2, 6),
            "val_top3": round(val_top3, 6),
            "val_max_over_top2": round(val_max_asym / val_top2, 6) if val_top2 > 0 else None,
            "val_p999": round(val_p999, 6),
            "tau_low": round(tau_low, 6),
            "tau_high": round(tau_high, 6),
            "val_k_budget": int(val_sum["val_k_budget"]),
            "n_qualifying_subgraphs": int(len(test_subgraphs)),
            "n_gt_candidate_subgraphs": int(len(gt_subgraphs)),
            "n_gt_captured_in_subgraphs": int(len(captured_gt_nodes)),
            "best_gt_subgraph_peak": round(float(best_gt_sg_peak), 6) if best_gt_sg_peak is not None else None,
            "best_gt_subgraph_peak_over_val_max": round(float(best_gt_sg_peak_ratio), 6) if best_gt_sg_peak_ratio is not None else None,
            "max_gt_asym": round(max_gt_asym, 6),
            "max_gt_asym_over_val_max": round(max_gt_asym / val_max_asym, 6),
            "max_gt_rank": max_gt_rank,
            "max_gt_node_id": best_gt_nid,
            "max_gt_template": str(ds["test_tpls"].get(best_gt_nid, "<missing>")),
            "gt_nodes_above_val_max": int(np.sum(gt_scores > val_max_asym)),
            "gt_nodes_above_tau_high": int(np.sum(gt_scores > tau_high)),
            "val_top3_nodes": val_top3_nodes,
            "gt_subgraphs_top5": gt_subgraphs[:5],
            "alerted_subgraphs": alerted_sg_summaries,
        },
        "per_edge_type_loss_type": per_edge_summary,
    }


def evaluate_gate_for_gamma(
    gamma_label: str,
    e3_res: dict[str, Any],
    e5_res: dict[str, Any],
    base_e5_mcc: float,
) -> dict[str, Any]:
    if e3_res.get("status") != "OK" or e5_res.get("status") != "OK":
        return {
            "gamma": gamma_label,
            "verdict": "FAIL",
            "reason": "One or more runs failed/incomplete",
            "gate1_val50_zero": False,
            "gate2_e5_zero_regression": False,
            "gate3_substantial_leap": False,
        }
    d3 = e3_res["detection"]
    d5 = e5_res["detection"]

    gate1 = (d3["val_50_50_fp"] == 0) and (d5["val_50_50_fp"] == 0)
    e5_mcc = float(d5["mcc"] or 0.0)
    # Match both exact unrounded baseline MCC (0.240761...) and rounded 0.2408
    gate2_exact = (d5["tp"] >= 4) and (d5["fp"] == 0) and (e5_mcc >= base_e5_mcc - 1e-9)
    gate2_strict_02408 = (d5["tp"] >= 4) and (d5["fp"] == 0) and (round(e5_mcc, 4) >= 0.2408)
    gate2 = gate2_exact and gate2_strict_02408

    e3_mcc = float(d3["mcc"] or 0.0)
    e3_prec = float(d3["precision"] or 0.0)
    e5_prec = float(d5["precision"] or 0.0)
    gate3_e3 = (e3_mcc >= 0.50) and (e3_prec >= 0.85)
    gate3_e5 = (e5_mcc >= 0.35) and (e5_prec >= 0.90)
    gate3 = gate3_e3 or gate3_e5

    passed = gate1 and gate2 and gate3
    return {
        "gamma": gamma_label,
        "verdict": "PASS" if passed else "FAIL",
        "gate1_val50_zero": gate1,
        "gate1_detail": f"E3 VAL50={d3['val_50_50_fp']}, E5 VAL50={d5['val_50_50_fp']}",
        "gate2_e5_zero_regression": gate2,
        "gate2_detail": f"E5 TP={d5['tp']} (>=4), FP={d5['fp']} (==0), MCC={e5_mcc:.6f} (base={base_e5_mcc:.6f}, rounded={round(e5_mcc,4):.4f}>=0.2408)",
        "gate3_substantial_leap": gate3,
        "gate3_e3_pass": gate3_e3,
        "gate3_e5_pass": gate3_e5,
        "gate3_detail": (
            f"E3 MCC={e3_mcc:.4f} (>=0.50?) & Prec={e3_prec:.4f} (>=0.85?) -> {gate3_e3}; "
            f"E5 MCC={e5_mcc:.4f} (>=0.35?) & Prec={e5_prec:.4f} (>=0.90?) -> {gate3_e5}"
        ),
    }


def render_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    overall = payload["overall_verdict"]
    lines.append(f"# Route 2 限时只读保护探针报告（仅训练期温和稀有边类加权）")
    lines.append("")
    lines.append(f"- **最终换轨判决**：**`{overall}`**")
    lines.append(f"- **评测口径**：严格冻结 `FROZEN_FRAMEWORK_SPEC.json`（`protocol=train_only`, `type_label_smoothing=0.0`, `score_channel=loss_type`, `alpha=1.05`, `k_val=30`, `deg>200`, `c_train>1000`, `bridge_max_deg=5`, `window=900s`，推理期严禁加权）")
    lines.append(f"- **6 个只读保护区 SHA-256 核验**：`{payload['readonly_audit']['status']}`")
    lines.append("")

    # Table 1: Detection Metrics Comparison
    lines.append("## 1. 检测指标并排对比（Seed 0，严格冻结后处理口径）")
    lines.append("")
    lines.append("| Dataset | Variant | gamma | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | VAL 50/50 FP | Alert Clusters |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    ordered_rows: list[tuple[str, str, dict[str, Any]]] = [
        ("THEIA_E3", "Route A Baseline (Frozen)", payload["baselines"]["THEIA_E3"]),
        ("THEIA_E3", "Route 2 Probe (`E3_gamma025`)", payload["probes"]["E3_gamma025"]),
        ("THEIA_E3", "Route 2 Probe (`E3_gamma050`)", payload["probes"]["E3_gamma050"]),
        ("THEIA_E5", "Route A Baseline (Frozen)", payload["baselines"]["THEIA_E5"]),
        ("THEIA_E5", "Route 2 Probe (`E5_gamma025`)", payload["probes"]["E5_gamma025"]),
        ("THEIA_E5", "Route 2 Probe (`E5_gamma050`)", payload["probes"]["E5_gamma050"]),
    ]
    for ds_name, label, rec in ordered_rows:
        if rec.get("status") != "OK":
            lines.append(f"| {ds_name} | {label} | {rec['gamma']:.2f} | FAILED | - | - | - | - | - | - | - | - | - |")
            continue
        d = rec["detection"]
        lines.append(
            f"| {ds_name} | {label} | {rec['gamma']:.2f} | {d['tp']} | {d['fp']} | "
            f"{_fmt_f(d['precision'])} | {_fmt_f(d['recall'])} | {_fmt_f(d['f1'])} | "
            f"{_fmt_f(d['mcc'])} | {_fmt_f(d['auroc'])} | {_fmt_f(d['auprc'])} | "
            f"{d['val_50_50_fp']} | {d['alert_clusters']} |"
        )
    lines.append("")

    # Table 2: Tail-Peak Forensics
    lines.append("## 2. 尾峰法医诊断对比（判断尾峰裕度是否拉宽或被压穿）")
    lines.append("")
    lines.append("| Dataset | Variant | gamma | VAL_max | VAL_p99.9 | VAL_max/Top2 | tau_low | tau_high (1.05×) | Qual. Subgraphs | GT Subgraphs | Best GT SG Peak | peak / VAL_max | Max GT Node / VAL_max |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds_name, label, rec in ordered_rows:
        if rec.get("status") != "OK":
            lines.append(f"| {ds_name} | {label} | {rec['gamma']:.2f} | FAILED | - | - | - | - | - | - | - | - | - |")
            continue
        tf = rec["tail_forensics"]
        lines.append(
            f"| {ds_name} | {label} | {rec['gamma']:.2f} | {_fmt_f(tf['val_max'], 4)} | "
            f"{_fmt_f(tf['val_p999'], 4)} | {_fmt_ratio(tf['val_max_over_top2'], 3)} | "
            f"{_fmt_f(tf['tau_low'], 4)} | {_fmt_f(tf['tau_high'], 4)} | "
            f"{tf['n_qualifying_subgraphs']} | {tf['n_gt_candidate_subgraphs']} | "
            f"{_fmt_f(tf['best_gt_subgraph_peak'], 4)} | {_fmt_ratio(tf['best_gt_subgraph_peak_over_val_max'], 3)} | "
            f"{_fmt_ratio(tf['max_gt_asym_over_val_max'], 3)} |"
        )
    lines.append("")

    # Table 3: Hard Gate Verdicts
    lines.append("## 3. 硬性换轨判决门禁（同一组 `gamma` 须同时满足全部 3 条）")
    lines.append("")
    lines.append("| gamma | 门禁 1: E3 & E5 VAL50==0 | 门禁 2: E5 零退化 (TP>=4, FP==0, MCC>=0.2408) | 门禁 3: 实质性跃升 (E3 MCC>=0.50 & Prec>=0.85 或 E5 MCC>=0.35 & Prec>=0.90) | 最终判决 |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for gkey in ("0.25", "0.50"):
        gv = payload["gate_verdicts"][gkey]
        lines.append(
            f"| `gamma={gkey}` | **{'PASS' if gv['gate1_val50_zero'] else 'FAIL'}** ({gv.get('gate1_detail', '')}) | "
            f"**{'PASS' if gv['gate2_e5_zero_regression'] else 'FAIL'}** ({gv.get('gate2_detail', '')}) | "
            f"**{'PASS' if gv['gate3_substantial_leap'] else 'FAIL'}** ({gv.get('gate3_detail', '')}) | "
            f"**`{gv['verdict']}`** |"
        )
    lines.append("")

    # Table 4: TRAIN-only Edge-Type Weights
    lines.append("## 4. 严格 TRAIN-only 边类计数与归一化权重向量")
    lines.append("")
    lines.append("| Edge ID | Edge Type | E3 TRAIN Count | E3 w (γ=0.25) | E3 w (γ=0.50) | E5 TRAIN Count | E5 w (γ=0.25) | E5 w (γ=0.50) |")
    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    w_e3_25 = (payload["probes"]["E3_gamma025"].get("rare_edge_type_weights") or {})
    w_e3_50 = (payload["probes"]["E3_gamma050"].get("rare_edge_type_weights") or {})
    w_e5_25 = (payload["probes"]["E5_gamma025"].get("rare_edge_type_weights") or {})
    w_e5_50 = (payload["probes"]["E5_gamma050"].get("rare_edge_type_weights") or {})
    for idx in range(10):
        ename = str(rel2id.get(idx + 1, f"EDGE_{idx}"))
        c3 = w_e3_25.get("counts", [None] * 10)[idx]
        c5 = w_e5_25.get("counts", [None] * 10)[idx]
        v325 = w_e3_25.get("weights", [None] * 10)[idx]
        v350 = w_e3_50.get("weights", [None] * 10)[idx]
        v525 = w_e5_25.get("weights", [None] * 10)[idx]
        v550 = w_e5_50.get("weights", [None] * 10)[idx]
        lines.append(
            f"| {idx} | `{ename}` | {c3:,} | {_fmt_f(v325, 4)} | {_fmt_f(v350, 4)} | "
            f"{c5:,} | {_fmt_f(v525, 4)} | {_fmt_f(v550, 4)} |"
            if (c3 is not None and c5 is not None)
            else f"| {idx} | `{ename}` | {c3} | {_fmt_f(v325, 4)} | {_fmt_f(v350, 4)} | {c5} | {_fmt_f(v525, 4)} | {_fmt_f(v550, 4)} |"
        )
    lines.append("")

    # Table 5: Training Convergence Summary
    lines.append("## 5. 训练收敛与算力开销摘要")
    lines.append("")
    lines.append("| Run | Dataset | gamma | Best Ep | Train `loss_type` | Train `loss_type_w` | VAL `loss_type` | VAL `score_p2` | Wall Time (s) | Peak VRAM (MiB) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for run_id, ds_name, gamma in PROBE_RUNS:
        rec = payload["probes"][run_id]
        if rec.get("status") != "OK":
            lines.append(f"| `{run_id}` | {ds_name} | {gamma:.2f} | FAILED | - | - | - | - | - | - |")
            continue
        tr = rec["training"]
        lines.append(
            f"| `{run_id}` | {ds_name} | {gamma:.2f} | {tr['best_epoch']}/{tr['num_epochs']} | "
            f"{_fmt_f(tr['best_ep_train_loss_type'], 4)} | {_fmt_f(tr['best_ep_train_loss_type_weighted'], 4)} | "
            f"{_fmt_f(tr['best_ep_val_loss_type'], 4)} | {_fmt_f(tr['best_ep_val_score_phase2'], 4)} | "
            f"{_fmt_f(tr['total_wall_seconds'], 1)} | {_fmt_f(tr['peak_cuda_allocated_mib'], 1)} |"
        )
    lines.append("")

    # Mechanism / Forensic Summary
    lines.append("## 6. 机理与换轨结论")
    lines.append("")
    for ds_name in DATASETS:
        base = payload["baselines"][ds_name]
        b_d = base["detection"]
        b_tf = base["tail_forensics"]
        lines.append(f"### {ds_name}")
        lines.append(
            f"- **Route A 基线**：TP/FP=`{b_d['tp']}/{b_d['fp']}`, Prec=`{_fmt_f(b_d['precision'])}`, "
            f"Rec=`{_fmt_f(b_d['recall'])}`, F1=`{_fmt_f(b_d['f1'])}`, MCC=`{_fmt_f(b_d['mcc'])}`, "
            f"VAL_max=`{_fmt_f(b_tf['val_max'], 4)}`, peak/VAL_max=`{_fmt_ratio(b_tf['best_gt_subgraph_peak_over_val_max'], 3)}`。"
        )
        for run_id, r_ds, gamma in PROBE_RUNS:
            if r_ds != ds_name:
                continue
            rec = payload["probes"][run_id]
            if rec.get("status") != "OK":
                lines.append(f"- **`{run_id}` (`gamma={gamma:.2f}`)**：运行未完成/失败。")
                continue
            d = rec["detection"]
            tf = rec["tail_forensics"]
            delta_mcc = (d["mcc"] - b_d["mcc"]) if (d["mcc"] is not None and b_d["mcc"] is not None) else None
            delta_str = f"{delta_mcc:+.4f}" if delta_mcc is not None else "N/A"
            lines.append(
                f"- **`{run_id}` (`gamma={gamma:.2f}`)**：TP/FP=`{d['tp']}/{d['fp']}`, Prec=`{_fmt_f(d['precision'])}`, "
                f"Rec=`{_fmt_f(d['recall'])}`, MCC=`{_fmt_f(d['mcc'])}` (Δ={delta_str}), VAL50=`{d['val_50_50_fp']}`, "
                f"VAL_max=`{_fmt_f(tf['val_max'], 4)}` (vs 基线 `{_fmt_f(b_tf['val_max'], 4)}`), "
                f"GT 候选子图数=`{tf['n_gt_candidate_subgraphs']}`, "
                f"peak/VAL_max=`{_fmt_ratio(tf['best_gt_subgraph_peak_over_val_max'], 3)}` "
                f"(vs 基线 `{_fmt_ratio(b_tf['best_gt_subgraph_peak_over_val_max'], 3)}`)。"
            )
        lines.append("")

    if overall == "PASS":
        lines.append("**最终结论：`PASS`** — 存在至少一组 `gamma` 同时满足全部 3 条硬性换轨门禁，具备换轨条件。")
    else:
        lines.append("**最终结论：`FAIL`** — `gamma=0.25` 与 `gamma=0.50` 均未能同时通过全部 3 条硬性换轨门禁，建议继续维持已封箱的 Route A 路线。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = perf_counter()
    spec_doc = paper_eval._load_frozen_spec()
    det_kwargs = paper_eval._detector_kwargs_from_spec(spec_doc)

    graphs: dict[str, dict[str, Any]] = {}
    edge_rels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds_name in DATASETS:
        graphs[ds_name] = paper_eval._load_shared_dataset_graph(ds_name)
        cache_dir = P21_ROOT / "features_cache" / ds_name
        with np.load(cache_dir / "compact_val.npz") as vcmp:
            v_rel = vcmp["edge_type_index"].astype(np.int64, copy=False)
        with np.load(cache_dir / "compact_test.npz") as tcmp:
            t_rel = tcmp["edge_type_index"].astype(np.int64, copy=False)
        edge_rels[ds_name] = (v_rel, t_rel)

    # 1. Verify Route A frozen baselines (strictly read-only!)
    baselines: dict[str, dict[str, Any]] = {}
    for ds_name in DATASETS:
        base_dir = P21_ROOT / ds_name / "seed0-12epoch-20261122"
        v_rel, t_rel = edge_rels[ds_name]
        baselines[ds_name] = evaluate_single_run(
            run_id=f"{ds_name}_baseline_gamma000",
            dataset=ds_name,
            gamma=0.0,
            run_dir=base_dir,
            ds=graphs[ds_name],
            det_kwargs=det_kwargs,
            val_rel=v_rel,
            test_rel=t_rel,
        )

    # Strict regression check on baselines
    b_e3 = baselines["THEIA_E3"]["detection"]
    b_e5 = baselines["THEIA_E5"]["detection"]
    assert b_e3["tp"] == 18 and b_e3["fp"] == 2 and b_e3["val_50_50_fp"] == 0, f"E3 baseline mismatch: {b_e3}"
    assert b_e5["tp"] == 4 and b_e5["fp"] == 0 and b_e5["val_50_50_fp"] == 0, f"E5 baseline mismatch: {b_e5}"
    print("[BASELINES VERIFIED] Exact reproduction of Route A frozen E3 (18/2) and E5 (4/0).", flush=True)

    # 2. Evaluate all 4 Route 2 probe runs
    probes: dict[str, dict[str, Any]] = {}
    for run_id, ds_name, gamma in PROBE_RUNS:
        run_dir = ART_ROOT / run_id
        v_rel, t_rel = edge_rels[ds_name]
        print(f"[EVALUATING] {run_id} ({ds_name}, gamma={gamma:.2f}) from {run_dir}...", flush=True)
        probes[run_id] = evaluate_single_run(
            run_id=run_id,
            dataset=ds_name,
            gamma=gamma,
            run_dir=run_dir,
            ds=graphs[ds_name],
            det_kwargs=det_kwargs,
            val_rel=v_rel,
            test_rel=t_rel,
        )

    # 3. Hard switching gate verdict
    gate_verdicts = {
        "0.25": evaluate_gate_for_gamma(
            "0.25", probes["E3_gamma025"], probes["E5_gamma025"], float(b_e5["mcc"])
        ),
        "0.50": evaluate_gate_for_gamma(
            "0.50", probes["E3_gamma050"], probes["E5_gamma050"], float(b_e5["mcc"])
        ),
    }
    overall_verdict = (
        "PASS"
        if any(v["verdict"] == "PASS" for v in gate_verdicts.values())
        else "FAIL"
    )

    # 4. Read-only protected zones SHA-256 verification
    pre = json.loads(readonly_audit.SNAPSHOT_PATH.read_text(encoding="utf-8"))
    cur = readonly_audit.scan_protected()
    ro_checks = {}
    all_ro_ok = True
    for k in readonly_audit.PROTECTED_DIRS:
        ok = (
            pre[k]["file_count"] == cur[k]["file_count"]
            and pre[k]["tree_meta_sha256"] == cur[k]["tree_meta_sha256"]
            and pre[k]["manifest_hashes"] == cur[k]["manifest_hashes"]
        )
        ro_checks[k] = {"intact": ok, "file_count": cur[k]["file_count"]}
        all_ro_ok = all_ro_ok and ok
    assert all_ro_ok, f"Read-only audit failed: {ro_checks}"

    payload = {
        "probe_name": "route2_rare_weight_probe",
        "overall_verdict": overall_verdict,
        "eval_wall_seconds": round(perf_counter() - t0, 2),
        "frozen_spec_path": str(paper_eval.FORMAL_SPEC_PATH),
        "frozen_detector_kwargs": det_kwargs,
        "readonly_audit": {
            "status": "ALL_6_PROTECTED_ZONES_INTACT",
            "zones": ro_checks,
        },
        "baselines": baselines,
        "probes": probes,
        "gate_verdicts": gate_verdicts,
    }

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_MD_PATH.write_text(render_report(payload), encoding="utf-8")
    print(f"[DONE] Saved {METRICS_JSON_PATH} and {REPORT_MD_PATH} | OVERALL VERDICT: {overall_verdict}", flush=True)


if __name__ == "__main__":
    main()
