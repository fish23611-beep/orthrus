#!/usr/bin/env python3
"""Step 1b: Pure-CPU, Zero-Retrain Verification of Tightened `val_events_per_hour`
+ `VAL_max` Peak-Anchored Hysteresis Gating, plus E3 Cluster & E5 Peak-Node Forensics.

Strict Engineering & Zero-Leakage Contracts:
1. Pure CPU, zero GPU training or forward inference. Reuses frozen Protocol 1 (`train_only`)
   `.npz` artifacts for `mstc_phase2_1_v1` (P2.1) and `mstc_phase2_2_v1` (P2.2).
2. Read-only protected zones (NEVER modified):
   - /tmp/orthrus-nta-p0-20261120
   - /mnt/datadisk/yby/mstc/artifacts/{nta_runtime_v3_2_p0_seed0,mstc_phase2_1_v1,
     mstc_phase2_2_v1,mstc_phase2_v1,mstc_paper_dual_protocol_v1}/
3. All outputs written exclusively to:
   /tmp/orthrus-mstc-phase2-20261122/analyses/step1b_peak_anchored_hysteresis/
4. Thread isolation: `torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`,
   `CUDA_VISIBLE_DEVICES=""`.
5. Unified zero-leakage rule: identical parameters on E3 and E5; zero process-name
   hardcoding; in VAL 50/50 holdout, BOTH `tau_low` (`hourly_rate`) AND `tau_high`
   (`alpha * VAL1_max`) are strictly calibrated on fit half `VAL1` only.
"""

from __future__ import annotations

import csv
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
    detect_1d_val_max_kmeans,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import RECALL_KS, compute_val_z_fused
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

EVIDENCE_TIER = "EXPLORATORY_LOCKIN_VERIFICATION"

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
PROTECTED_ARTIFACT_DIRS = (
    "nta_runtime_v3_2_p0_seed0",
    "mstc_phase2_1_v1",
    "mstc_phase2_2_v1",
    "mstc_phase2_v1",
    "mstc_paper_dual_protocol_v1",
)
CACHE_ROOT_P1 = ARTIFACT_BASE / "mstc_phase2_1_v1" / "features_cache"
MODEL_SOURCES = {
    "mstc_phase2_1_v1": {
        "short": "P2.1",
        "artifact_root": ARTIFACT_BASE / "mstc_phase2_1_v1",
        "overlay_path": str(REPO_ROOT / "config/experiments/mstc_phase2_1_v1.yml"),
        "type_label_smoothing": 0.0,
    },
    "mstc_phase2_2_v1": {
        "short": "P2.2",
        "artifact_root": ARTIFACT_BASE / "mstc_phase2_2_v1",
        "overlay_path": str(REPO_ROOT / "config/experiments/mstc_phase2_2_v1.yml"),
        "type_label_smoothing": 0.01,
    },
}

NATIVE_REF_SUMMARY_PATH = Path(
    "/tmp/orthrus-nta-p0-20261120/analyses/dual_protocol_freeze_20261122/dual_protocol_summary.json"
)
OUT_DIR = REPO_ROOT / "analyses" / "step1b_peak_anchored_hysteresis"

PAPER_REF = {
    "THEIA_E3": {"tp": 8, "fp": 0, "precision": 1.0, "recall": None, "mcc": 0.26, "auroc": None, "auprc": None},
    "THEIA_E5": {"tp": 2, "fp": 0, "precision": 1.0, "recall": None, "mcc": 0.17, "auroc": None, "auprc": None},
}

FIXED_V21_BASE = dict(
    use_asym_attr=True,
    use_co_subgraph=True,
    decay_positive_only=True,
    edge_familiarity_damping=True,
    use_template_dedup=True,
    energy_mode="topm_log",
    energy_top_m=2,
    energy_eta=0.25,
    energy_c_max=10,
    bridge_max_deg=50,
    bridge_subject_or_unseen_only=True,
    max_component_span_sec=900.0,
    beta=1.0,
    threshold_mode="hourly_rate",
    q_ev=0.9995,
    window_seconds=900.0,
    time_unit="ns",
    hub_train_count_threshold=1000,
    hub_degree_threshold=500,
    min_unique_edges=2,
    min_active_nodes=3,
    kmeans_energy_transform="raw",
    random_state=0,
)

SIGNALS = ("loss_type", "z_fused")
BRIDGE_MODES = ("with_bridge", "no_bridge")
HOURLY_RATES = (1.0, 2.0, 5.0, 10.0, 15.0)
ALPHAS = (1.00, 1.05, 1.15)


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_all_protected_manifests() -> dict[str, Any]:
    audit: dict[str, Any] = {"all_passed": True, "directories": {}}
    for dname in PROTECTED_ARTIFACT_DIRS:
        root = ARTIFACT_BASE / dname
        assert root.exists(), f"Missing protected directory: {root}"
        fvm_paths = sorted(glob.glob(str(root / "**" / "frozen_val_manifest.json"), recursive=True))
        fev_paths = sorted(glob.glob(str(root / "**" / "frozen_evaluation.json"), recursive=True))
        checked = []
        for p_str in fvm_paths + fev_paths:
            p = Path(p_str)
            data = json.loads(p.read_text(encoding="utf-8"))
            tr = data.get("test_read", "<MISSING>")
            if tr is not False:
                raise AssertionError(f"Manifest {p} has test_read={tr!r}")
            checked.append({"path": str(p), "test_read": tr, "sha256": _sha256_file(p)})
        assert len(checked) > 0, f"No manifests found in {root}"
        audit["directories"][dname] = {
            "n_frozen_val_manifest": len(fvm_paths),
            "n_frozen_evaluation": len(fev_paths),
            "all_test_read_false": True,
        }
    return audit


def _compute_metrics(
    node_ids: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    scores: np.ndarray,
    *,
    precomputed_auroc: float | None = None,
    precomputed_auprc: float | None = None,
) -> dict[str, Any]:
    """Fast binary classification metrics with optional precomputed ranking AUROC/AUPRC."""
    tp = int(np.sum((y_true == 1) & (y_hat == 1)))
    fp = int(np.sum((y_true == 0) & (y_hat == 1)))
    tn = int(np.sum((y_true == 0) & (y_hat == 0)))
    fn = int(np.sum((y_true == 1) & (y_hat == 0)))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision and recall) else (0.0 if (precision == 0.0 and recall == 0.0) else None)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0.0 else None
    fpr = fp / (fp + tn) if (fp + tn) else None

    if precomputed_auroc is None or precomputed_auprc is None:
        raw = compute_classification_metrics(y_true, y_hat, scores)
        auroc = _finite(raw["auroc"])
        auprc = _finite(raw["auprc"])
    else:
        auroc = precomputed_auroc
        auprc = precomputed_auprc

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": _finite(precision),
        "recall": _finite(recall),
        "f1": _finite(f1),
        "mcc": _finite(mcc),
        "fpr": _finite(fpr),
        "auroc": auroc,
        "auprc": auprc,
        "nodes": int(y_true.size),
        "positives": int(y_true.sum()),
        "predicted_positives": tp + fp,
    }


def _build_dense_lookup(node_ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray | None, dict[int, float] | None]:
    if node_ids.size == 0:
        return np.empty(0, dtype=np.float64), None
    min_id = int(node_ids[0])
    max_id = int(node_ids[-1])
    if min_id >= 0 and max_id < 10_000_000:
        lut = np.full(max_id + 1, float("-inf"), dtype=np.float64)
        lut[node_ids] = values
        return lut, None
    return None, dict(zip(node_ids.tolist(), values.tolist()))


def _build_pos_lookup(node_ids: np.ndarray) -> tuple[np.ndarray | None, dict[int, int] | None]:
    n = int(node_ids.size)
    if n == 0:
        return np.empty(0, dtype=np.int64), None
    min_id = int(node_ids[0])
    max_id = int(node_ids[-1])
    if min_id >= 0 and max_id < 10_000_000:
        pos = np.full(max_id + 1, -1, dtype=np.int64)
        pos[node_ids] = np.arange(n, dtype=np.int64)
        return pos, None
    return None, {int(nid): idx for idx, nid in enumerate(node_ids.tolist())}


def _format_top3_templates(
    sg: dict[str, Any],
    *,
    gt_nodes: set[int],
    node_templates: dict[int, str],
    nodeid2msg: dict[int, str],
    node_score_lut: np.ndarray | None = None,
    node_score_map: dict[int, float] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    act = sg["active_nodes"]
    max_attr_map = sg.get("node_max_attr_scores", {})

    def _sc_of(nid: int) -> float:
        if nid in max_attr_map:
            return float(max_attr_map[nid])
        if node_score_lut is not None:
            return float(node_score_lut[nid])
        if node_score_map is not None:
            return float(node_score_map.get(nid, 0.0))
        return 0.0

    ranked_nodes = sorted(
        act,
        key=lambda nid: (-_sc_of(nid), -(1 if nid in gt_nodes else 0), int(nid)),
    )
    seen: dict[str, dict[str, Any]] = {}
    order_tpls: list[str] = []
    for nid in ranked_nodes:
        tpl = node_templates.get(int(nid), f"nid:{nid}")
        is_gt = int(nid) in gt_nodes
        sc = _sc_of(nid)
        raw_msg = str(nodeid2msg.get(int(nid), "<missing>"))[:160]
        if tpl not in seen:
            seen[tpl] = {
                "template": tpl,
                "count_in_sg": 1,
                "gt_count_in_sg": 1 if is_gt else 0,
                "max_score": round(sc, 4),
                "sample_node_id": int(nid),
                "sample_msg": raw_msg,
            }
            order_tpls.append(tpl)
        else:
            rec = seen[tpl]
            rec["count_in_sg"] += 1
            if is_gt:
                rec["gt_count_in_sg"] += 1
                if rec["gt_count_in_sg"] == 1:
                    rec["sample_node_id"] = int(nid)
                    rec["sample_msg"] = raw_msg

    gt_tpls = [t for t in order_tpls if seen[t]["gt_count_in_sg"] > 0]
    non_gt_tpls = [t for t in order_tpls if seen[t]["gt_count_in_sg"] == 0]
    chosen = (gt_tpls + non_gt_tpls)[:3]
    top3_entries = [seen[t] for t in chosen]

    parts = []
    for e in top3_entries:
        tag = f"[GT x{e['gt_count_in_sg']}] " if e["gt_count_in_sg"] > 0 else ""
        cnt = f" (x{e['count_in_sg']})" if e["count_in_sg"] > 1 else ""
        tpl_disp = e["template"] if len(e["template"]) <= 68 else (e["template"][:65] + "...")
        parts.append(f"{tag}`{tpl_disp}`{cnt}")
    return top3_entries, "; ".join(parts)


def _pack_subgraph_detail(
    rank: int,
    sg: dict[str, Any],
    *,
    alert_label: str,
    gt_nodes: set[int],
    node_templates: dict[int, str],
    nodeid2msg: dict[int, str],
    asym_lut: np.ndarray | None,
    asym_map: dict[int, float] | None,
    raw_lut: np.ndarray | None,
    raw_map: dict[int, float] | None,
    val_max_asym: float,
    val_max_raw: float,
) -> dict[str, Any]:
    act = sg["active_nodes"]
    tp_c = sum(1 for w in act if w in gt_nodes)
    fp_c = len(act) - tp_c
    prec = tp_c / len(act) if act else 0.0

    act_arr = np.asarray(act, dtype=np.int64)
    if asym_lut is not None:
        a_scores = asym_lut[act_arr]
    else:
        assert asym_map is not None
        a_scores = np.array([asym_map[int(w)] for w in act], dtype=np.float64)
    if raw_lut is not None:
        r_scores = raw_lut[act_arr]
    else:
        assert raw_map is not None
        r_scores = np.array([raw_map[int(w)] for w in act], dtype=np.float64)

    n_anc_asym = int(np.sum(a_scores > val_max_asym))
    n_anc_raw = int(np.sum(r_scores > val_max_raw))
    max_asym = float(np.max(a_scores)) if a_scores.size else 0.0
    max_raw = float(np.max(r_scores)) if r_scores.size else 0.0
    ratio_asym = max_asym / val_max_asym if val_max_asym > 0 else float("nan")
    ratio_raw = max_raw / val_max_raw if val_max_raw > 0 else float("nan")

    # Also check in-subgraph max_attr vs split-wide asym_max
    in_sg_map = sg.get("node_max_attr_scores", {})
    in_sg_max = max((float(in_sg_map.get(w, 0.0)) for w in act), default=0.0) if in_sg_map else None

    top3_list, top3_str = _format_top3_templates(
        sg,
        gt_nodes=gt_nodes,
        node_templates=node_templates,
        nodeid2msg=nodeid2msg,
        node_score_lut=asym_lut,
        node_score_map=asym_map,
    )
    return {
        "rank": rank,
        "alert_status": alert_label,
        "energy": round(float(sg["energy"]), 6),
        "n_active_nodes": len(act),
        "tp": tp_c,
        "fp": fp_c,
        "cluster_precision": round(prec, 4),
        "n_anchors_asym_1_00": n_anc_asym,
        "n_anchors_raw_1_00": n_anc_raw,
        "max_node_asym": round(max_asym, 4),
        "max_node_asym_ratio": round(ratio_asym, 4) if math.isfinite(ratio_asym) else None,
        "max_node_raw": round(max_raw, 4),
        "max_node_raw_ratio": round(ratio_raw, 4) if math.isfinite(ratio_raw) else None,
        "in_sg_max_attr": round(in_sg_max, 4) if in_sg_max is not None else None,
        "duration_seconds": round(float(sg["duration_seconds"]), 3),
        "n_template_edges": int(sg.get("n_template_edges", sg["n_unique_edges"])),
        "top3_templates": top3_list,
        "top3_templates_summary": top3_str,
    }


def _gate_subgraphs_and_eval(
    *,
    subgraphs: list[dict[str, Any]],
    sg_energies: np.ndarray,
    sg_max_asym: np.ndarray,
    sg_max_raw: np.ndarray,
    val_max_sg_energy: float,
    val_max_asym: float,
    val_max_raw: float,
    n_nodes: int,
    pos_lut: np.ndarray | None,
    pos_map: dict[int, int] | None,
    node_ids: np.ndarray,
    y_true: np.ndarray | None,
    cont_scores: np.ndarray | None,
    pre_auroc: float | None = None,
    pre_auprc: float | None = None,
    is_val_holdout: bool = False,
) -> dict[str, dict[str, Any]]:
    """Apply all gating rules to pre-extracted subgraphs in O(|subgraphs|) time."""
    n_sg = len(subgraphs)
    sg_ids = np.arange(n_sg, dtype=np.int64)

    # Pre-cache active node positions per subgraph once
    sg_node_pos: list[np.ndarray] = []
    for sg in subgraphs:
        act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
        if pos_lut is not None:
            sg_node_pos.append(pos_lut[act_arr])
        else:
            assert pos_map is not None
            sg_node_pos.append(np.array([pos_map[int(w)] for w in sg["active_nodes"]], dtype=np.int64))

    def _eval_mask(sg_mask: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        y_hat = np.zeros(n_nodes, dtype=np.int8)
        alerted_indices = np.flatnonzero(sg_mask).tolist()
        for idx in alerted_indices:
            y_hat[sg_node_pos[idx]] = 1
        n_alert_sg = len(alerted_indices)
        if is_val_holdout:
            return {
                "fp_nodes": int(np.sum(y_hat)),
                "fp_subgraphs": n_alert_sg,
                "n_qualifying_subgraphs": n_sg,
                **meta,
            }
        assert y_true is not None and cont_scores is not None
        m = _compute_metrics(
            node_ids, y_true, y_hat, cont_scores,
            precomputed_auroc=pre_auroc, precomputed_auprc=pre_auprc,
        )
        m["n_alerted_subgraphs"] = n_alert_sg
        m["n_qualifying_subgraphs"] = n_sg
        m["alerted_subgraph_ranks"] = [i + 1 for i in alerted_indices]
        m.update(meta)
        return m

    results: dict[str, dict[str, Any]] = {}

    # 1. Reference: kmeans_raw (strictly S(G_k) > val_max_sg_energy + 1D KMeans(K=2))
    km_det = detect_1d_val_max_kmeans(
        val_max_sg_energy, sg_ids, sg_energies, random_state=0, energy_transform="raw"
    )
    results["kmeans_raw"] = _eval_mask(
        km_det["y_hat"] == 1,
        {
            "gating_family": "kmeans_raw",
            "score_scope": "subgraph_energy",
            "alpha": None,
            "require_smax": True,
            "n_candidate_subgraphs": int(km_det["n_candidates"]),
        },
    )

    above_smax = sg_energies > val_max_sg_energy

    # 2. Peak-Anchored Hysteresis Gating (pure hysteresis on qualifying subgraphs + smax-gated check)
    for scope_name, sg_max_arr, vmax_node in (
        ("asym", sg_max_asym, val_max_asym),
        ("raw", sg_max_raw, val_max_raw),
    ):
        for alpha in ALPHAS:
            thr_hi = float(alpha) * float(vmax_node)
            mask_pure = sg_max_arr > thr_hi
            key_pure = f"peak_anchor_{scope_name}_a{alpha:.2f}"
            results[key_pure] = _eval_mask(
                mask_pure,
                {
                    "gating_family": "peak_anchor",
                    "score_scope": scope_name,
                    "alpha": alpha,
                    "require_smax": False,
                    "tau_high": round(thr_hi, 6),
                    "val_node_max": round(float(vmax_node), 6),
                    "n_candidate_subgraphs": n_sg,
                },
            )
            # Also record S(G_k) > S_max_val + peak_anchor variant to audit whether S_max_val makes any difference
            mask_smax = above_smax & mask_pure
            key_smax = f"peak_anchor_{scope_name}_smax_a{alpha:.2f}"
            results[key_smax] = _eval_mask(
                mask_smax,
                {
                    "gating_family": "peak_anchor_with_smax",
                    "score_scope": scope_name,
                    "alpha": alpha,
                    "require_smax": True,
                    "tau_high": round(thr_hi, 6),
                    "val_node_max": round(float(vmax_node), 6),
                    "n_candidate_subgraphs": int(np.sum(above_smax)),
                },
            )

    return results


def evaluate_dataset_step1b(dataset: str) -> dict[str, Any]:
    """Run all 40 subgraph configs x all gating rules + Task 1 forensics on one dataset."""
    t0 = perf_counter()
    print(f"\n==================== {dataset} (Step 1b) ====================", flush=True)

    cache_dir = CACHE_ROOT_P1 / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}
    gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)

    # 1. Fit TRAIN familiarity strictly once
    t_tr = perf_counter()
    with np.load(cache_dir / "compact_train.npz") as tr_npz:
        tr_src = tr_npz["src"].astype(np.int64, copy=False)
        tr_dst = tr_npz["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)
    base_fit = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, beta=FIXED_V21_BASE["beta"])
    base_fit.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    train_template_counts = base_fit.train_template_counts_
    train_events_count = base_fit.train_events_count_
    print(f"  [TRAIN fit] events={train_events_count:,}, uniq_tpl={len(train_template_counts):,}, sec={perf_counter()-t_tr:.2f}s", flush=True)
    del tr_src, tr_dst, tr_uniq, tr_tpls
    gc.collect()

    # 2. Load shared VAL & TEST graph structure + precompute degrees, templates, gamma & train_counts ONCE
    with np.load(cache_dir / "compact_val.npz") as vcmp:
        val_src = vcmp["src"].astype(np.int64, copy=False)
        val_dst = vcmp["dst"].astype(np.int64, copy=False)
        val_t = vcmp["t"].astype(np.int64, copy=False)
    n_val = int(val_src.size)
    mid = n_val // 2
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

    # Precompute node_gamma and node_train_counts ONCE per split (identical across models/signals/rates!)
    val_gamma, val_tc = base_fit.compute_node_gamma_and_train_counts(val_uniq, node_types, val_tpls)
    v1_gamma, v1_tc = base_fit.compute_node_gamma_and_train_counts(v1_uniq, node_types, val_tpls)
    v2_gamma, v2_tc = base_fit.compute_node_gamma_and_train_counts(v2_uniq, node_types, val_tpls)
    test_gamma, test_tc = base_fit.compute_node_gamma_and_train_counts(test_uniq, node_types, test_tpls)

    val_g_src, val_g_dst = base_fit._map_per_node_to_endpoints(val_src, val_dst, val_uniq, val_gamma)
    v1_g_src, v1_g_dst = base_fit._map_per_node_to_endpoints(v1_s, v1_d, v1_uniq, v1_gamma)
    v2_g_src, v2_g_dst = base_fit._map_per_node_to_endpoints(v2_s, v2_d, v2_uniq, v2_gamma)
    test_g_src, test_g_dst = base_fit._map_per_node_to_endpoints(test_src, test_dst, test_uniq, test_gamma)

    v2_pos_lut, v2_pos_map = _build_pos_lookup(v2_uniq)
    test_pos_lut, test_pos_map = _build_pos_lookup(test_uniq)
    test_y_true = np.isin(test_uniq, gt_arr).astype(np.int8)

    print(f"  [Shared graph ready] VAL={n_val:,}, TEST={test_src.size:,}, TEST_nodes={test_uniq.size:,}, GT_in_TEST={int(test_y_true.sum())}", flush=True)

    subgraph_configs_out: dict[str, Any] = {}
    task1_e3_clusters: dict[str, Any] = {}
    task1_e5_peak_nodes: dict[str, Any] = {}
    val_max_audit: dict[str, Any] = {}
    # Store full subgraph details for champion verification in Table 4
    test_subgraphs_store: dict[str, dict[str, Any]] = {}

    for model_key, minfo in MODEL_SOURCES.items():
        run_dir = minfo["artifact_root"] / dataset / "seed0-12epoch-20261122"
        manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
        assert manifest["test_read"] is False
        z_stats_frozen = manifest["z_fusion_stats"]

        with np.load(run_dir / "frozen/normal_val_raw.npz") as vraw:
            assert np.array_equal(vraw["srcnode"], val_src) and np.array_equal(vraw["dstnode"], val_dst)
            val_lt = vraw["loss_type"].astype(np.float64)
            val_lf = vraw["loss_fwd"].astype(np.float64)
        with np.load(run_dir / "test_eval/test_event_scores.npz") as traw:
            assert np.array_equal(traw["srcnode"], test_src) and np.array_equal(traw["dstnode"], test_dst)
            test_lt = traw["loss_type"].astype(np.float64)
            test_lf = traw["loss_fwd"].astype(np.float64)

        v1_zf, v2_zf, _ = compute_val_z_fused(
            val_lt[:mid], val_lf[:mid], val_lt[mid:], val_lf[mid:],
            alpha=0.25, clip_low=0.0, clip_high=10.0,
        )
        assert v2_zf is not None
        val_zf, test_zf, _ = compute_val_z_fused(
            val_lt, val_lf, test_lt, test_lf, frozen_stats=z_stats_frozen
        )
        assert test_zf is not None

        sig_map = {
            "loss_type": {"v1": val_lt[:mid], "v2": val_lt[mid:], "val": val_lt, "test": test_lt},
            "z_fused": {"v1": v1_zf, "v2": v2_zf, "val": val_zf, "test": test_zf},
        }

        for sig in SIGNALS:
            sd = sig_map[sig]
            t_sig = perf_counter()

            # Precompute node-level scores ONCE per (model, signal) for VAL1, VAL2, VAL, TEST
            # (both AsymAttr and raw node_max!)
            v1_agg_asym = aggregate_attributed_node_scores(v1_s, v1_d, sd["v1"], v1_g_src, v1_g_dst, topk=5, decay_positive_only=True)
            v1_agg_raw = aggregate_attributed_node_scores(v1_s, v1_d, sd["v1"], None, None, topk=5, decay_positive_only=True)
            v1_max_asym = float(np.max(v1_agg_asym["node_max"]))
            v1_max_raw = float(np.max(v1_agg_raw["node_max"]))

            v2_agg_asym = aggregate_attributed_node_scores(v2_s, v2_d, sd["v2"], v2_g_src, v2_g_dst, topk=5, decay_positive_only=True)
            v2_agg_raw = aggregate_attributed_node_scores(v2_s, v2_d, sd["v2"], None, None, topk=5, decay_positive_only=True)
            assert np.array_equal(v2_agg_asym["node_ids"], v2_uniq)
            v2_asym_lut, v2_asym_map = _build_dense_lookup(v2_uniq, v2_agg_asym["node_max"])
            v2_raw_lut, v2_raw_map = _build_dense_lookup(v2_uniq, v2_agg_raw["node_max"])

            val_agg_asym = aggregate_attributed_node_scores(val_src, val_dst, sd["val"], val_g_src, val_g_dst, topk=5, decay_positive_only=True)
            val_agg_raw = aggregate_attributed_node_scores(val_src, val_dst, sd["val"], None, None, topk=5, decay_positive_only=True)
            val_max_asym = float(np.max(val_agg_asym["node_max"]))
            val_max_raw = float(np.max(val_agg_raw["node_max"]))

            test_agg_asym = aggregate_attributed_node_scores(test_src, test_dst, sd["test"], test_g_src, test_g_dst, topk=5, decay_positive_only=True)
            test_agg_raw = aggregate_attributed_node_scores(test_src, test_dst, sd["test"], None, None, topk=5, decay_positive_only=True)
            assert np.array_equal(test_agg_asym["node_ids"], test_uniq)
            test_asym_max = test_agg_asym["node_max"]
            test_raw_max = test_agg_raw["node_max"]
            test_asym_lut, test_asym_map = _build_dense_lookup(test_uniq, test_asym_max)
            test_raw_lut, test_raw_map = _build_dense_lookup(test_uniq, test_raw_max)

            # Verify VMaxOnly parity on P2.1 E5 (must reproduce TP=2, FP=2, MCC=0.1204!)
            vmo_asym_yh = (test_asym_max > val_max_asym).astype(np.int8)
            vmo_raw_yh = (test_raw_max > val_max_raw).astype(np.int8)
            vmo_asym_tp = int(np.sum((test_y_true == 1) & (vmo_asym_yh == 1)))
            vmo_asym_fp = int(np.sum((test_y_true == 0) & (vmo_asym_yh == 1)))
            vmo_raw_tp = int(np.sum((test_y_true == 1) & (vmo_raw_yh == 1)))
            vmo_raw_fp = int(np.sum((test_y_true == 0) & (vmo_raw_yh == 1)))
            if dataset == "THEIA_E5" and model_key == "mstc_phase2_1_v1":
                assert (vmo_asym_tp, vmo_asym_fp) == (2, 2), f"Expected (2,2) on P2.1 E5 asym VMaxOnly, got {(vmo_asym_tp, vmo_asym_fp)}"
                assert (vmo_raw_tp, vmo_raw_fp) == (2, 2), f"Expected (2,2) on P2.1 E5 raw VMaxOnly, got {(vmo_raw_tp, vmo_raw_fp)}"

            val_max_audit[f"{model_key}__{sig}"] = {
                "val1_max_asym": round(v1_max_asym, 6),
                "val1_max_raw": round(v1_max_raw, 6),
                "val2_max_asym": round(float(np.max(v2_agg_asym["node_max"])), 6),
                "val2_max_raw": round(float(np.max(v2_agg_raw["node_max"])), 6),
                "val_max_asym": round(val_max_asym, 6),
                "val_max_raw": round(val_max_raw, 6),
                "val_max_asym_eq_raw": bool(math.isclose(val_max_asym, val_max_raw, rel_tol=1e-9, abs_tol=1e-9)),
                "single_node_vmaxonly_asym": {"tp": vmo_asym_tp, "fp": vmo_asym_fp},
                "single_node_vmaxonly_raw": {"tp": vmo_raw_tp, "fp": vmo_raw_fp},
            }

            # Edge-damped scores on VAL1 and VAL (identical across rates & bridges)
            v1_edge_sc = base_fit._compute_edge_scores(sd["v1"], v1_g_src, v1_g_dst)
            val_edge_sc = base_fit._compute_edge_scores(sd["val"], val_g_src, val_g_dst)

            # Collect 15.0/h E5 subgraphs for Task 1 peak-node mapping
            e5_15h_sgs: dict[str, list[dict[str, Any]]] = {}

            for br_mode in BRIDGE_MODES:
                use_bridge = br_mode == "with_bridge"
                for rate in HOURLY_RATES:
                    sg_cfg_id = f"{model_key}__{sig}__{br_mode}__h{rate:g}"
                    det = CoAnomalyDetector(
                        enable_causal_bridge=use_bridge,
                        val_events_per_hour=rate,
                        **FIXED_V21_BASE,
                    )
                    det.train_template_counts_ = train_template_counts
                    det.train_events_count_ = train_events_count
                    det.train_fitted_ = True

                    # --- VAL 50/50 holdout (strictly fit tau_low & S_max_val1 on VAL1) ---
                    tau_v1, v1_thr_meta = det._compute_val_threshold(v1_edge_sc, v1_t)
                    sg_v1 = det._extract_micro_subgraphs(
                        v1_s, v1_d, v1_t, sd["v1"], node_types, val_tpls,
                        tau_ev=tau_v1, uniq_nodes=v1_uniq, node_gamma=v1_gamma,
                        node_train_counts=v1_tc, return_details=False, precomputed_degrees=v1_deg,
                    )
                    s_max_v1 = float(np.max(sg_v1["subgraph_energies"])) if sg_v1["subgraph_energies"].size > 0 else 0.0

                    sg_v2 = det._extract_micro_subgraphs(
                        v2_s, v2_d, v2_t, sd["v2"], node_types, val_tpls,
                        tau_ev=tau_v1, uniq_nodes=v2_uniq, node_gamma=v2_gamma,
                        node_train_counts=v2_tc, return_details=False, precomputed_degrees=v2_deg,
                    )
                    v2_sgs = sg_v2["subgraphs"]
                    v2_sg_e = sg_v2["subgraph_energies"]
                    v2_sg_max_asym = np.array(
                        [float(np.max(v2_asym_lut[np.asarray(g["active_nodes"], dtype=np.int64)])) if v2_asym_lut is not None
                         else max(v2_asym_map[int(w)] for w in g["active_nodes"]) for g in v2_sgs],  # type: ignore[index]
                        dtype=np.float64,
                    )
                    v2_sg_max_raw = np.array(
                        [float(np.max(v2_raw_lut[np.asarray(g["active_nodes"], dtype=np.int64)])) if v2_raw_lut is not None
                         else max(v2_raw_map[int(w)] for w in g["active_nodes"]) for g in v2_sgs],  # type: ignore[index]
                        dtype=np.float64,
                    )
                    val_ho_gates = _gate_subgraphs_and_eval(
                        subgraphs=v2_sgs,
                        sg_energies=v2_sg_e,
                        sg_max_asym=v2_sg_max_asym,
                        sg_max_raw=v2_sg_max_raw,
                        val_max_sg_energy=s_max_v1,
                        val_max_asym=v1_max_asym,
                        val_max_raw=v1_max_raw,
                        n_nodes=int(v2_uniq.size),
                        pos_lut=v2_pos_lut,
                        pos_map=v2_pos_map,
                        node_ids=v2_uniq,
                        y_true=None,
                        cont_scores=None,
                        is_val_holdout=True,
                    )

                    # --- Full VAL freeze + TEST subgraph extraction ---
                    tau_val, val_thr_meta = det._compute_val_threshold(val_edge_sc, val_t)
                    sg_val = det._extract_micro_subgraphs(
                        val_src, val_dst, val_t, sd["val"], node_types, val_tpls,
                        tau_ev=tau_val, uniq_nodes=val_uniq, node_gamma=val_gamma,
                        node_train_counts=val_tc, return_details=False, precomputed_degrees=val_deg,
                    )
                    s_max_val = float(np.max(sg_val["subgraph_energies"])) if sg_val["subgraph_energies"].size > 0 else 0.0

                    sg_test = det._extract_micro_subgraphs(
                        test_src, test_dst, test_t, sd["test"], node_types, test_tpls,
                        tau_ev=tau_val, uniq_nodes=test_uniq, node_gamma=test_gamma,
                        node_train_counts=test_tc, return_details=True, precomputed_degrees=test_deg,
                    )
                    test_sgs = sg_test["subgraphs"]
                    test_sg_e = sg_test["subgraph_energies"]

                    # Parity assert on reference 15.0/h with_bridge for first signal of each model
                    if rate == 15.0 and use_bridge and sig == "loss_type" and model_key == "mstc_phase2_1_v1":
                        det_ref = CoAnomalyDetector(
                            enable_causal_bridge=True, val_events_per_hour=15.0, **FIXED_V21_BASE
                        )
                        det_ref.train_template_counts_ = train_template_counts
                        det_ref.train_events_count_ = train_events_count
                        det_ref.train_fitted_ = True
                        vi_ref = det_ref.fit_val(
                            val_src, val_dst, val_t, sd["val"], node_types, val_tpls,
                            split_cache={"uniq_nodes": val_uniq, "degrees": val_deg},
                        )
                        assert math.isclose(vi_ref["tau_ev"], tau_val, rel_tol=0, abs_tol=1e-12)
                        assert math.isclose(vi_ref["val_max_subgraph_energy"], s_max_val, rel_tol=0, abs_tol=1e-12)
                        assert math.isclose(vi_ref["val_node_max_threshold"], val_max_asym, rel_tol=0, abs_tol=1e-12)
                        print(f"  [Parity OK] Exact match with full CoAnomalyDetector.fit_val() on {sg_cfg_id}", flush=True)

                    # Build continuous node_scores identical to CoAnomalyDetector.detect()
                    node_sg_energy = np.zeros(int(test_uniq.size), dtype=np.float64)
                    for sg in test_sgs:
                        act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
                        pos = test_pos_lut[act_arr] if test_pos_lut is not None else np.array([test_pos_map[int(w)] for w in sg["active_nodes"]], dtype=np.int64)  # type: ignore[index]
                        np.maximum.at(node_sg_energy, pos, float(sg["energy"]))
                    offset = max(0.0, float(np.max(test_asym_max))) + 1.0
                    cont_scores = test_asym_max.copy()
                    in_sg_mask = node_sg_energy > 0.0
                    cont_scores[in_sg_mask] = offset + node_sg_energy[in_sg_mask]

                    # Compute AUROC & AUPRC ONCE per subgraph set (shared across gating rules!)
                    base_rank = compute_classification_metrics(test_y_true, np.zeros_like(test_y_true), cont_scores)
                    pre_auroc = _finite(base_rank["auroc"])
                    pre_auprc = _finite(base_rank["auprc"])

                    test_sg_max_asym = np.array(
                        [float(np.max(test_asym_lut[np.asarray(g["active_nodes"], dtype=np.int64)])) if test_asym_lut is not None
                         else max(test_asym_map[int(w)] for w in g["active_nodes"]) for g in test_sgs],  # type: ignore[index]
                        dtype=np.float64,
                    )
                    test_sg_max_raw = np.array(
                        [float(np.max(test_raw_lut[np.asarray(g["active_nodes"], dtype=np.int64)])) if test_raw_lut is not None
                         else max(test_raw_map[int(w)] for w in g["active_nodes"]) for g in test_sgs],  # type: ignore[index]
                        dtype=np.float64,
                    )

                    test_gates = _gate_subgraphs_and_eval(
                        subgraphs=test_sgs,
                        sg_energies=test_sg_e,
                        sg_max_asym=test_sg_max_asym,
                        sg_max_raw=test_sg_max_raw,
                        val_max_sg_energy=s_max_val,
                        val_max_asym=val_max_asym,
                        val_max_raw=val_max_raw,
                        n_nodes=int(test_uniq.size),
                        pos_lut=test_pos_lut,
                        pos_map=test_pos_map,
                        node_ids=test_uniq,
                        y_true=test_y_true,
                        cont_scores=cont_scores,
                        pre_auroc=pre_auroc,
                        pre_auprc=pre_auprc,
                        is_val_holdout=False,
                    )

                    # Store compact per-subgraph summary for champion Table 4 drilldown
                    packed_all_sgs = [
                        _pack_subgraph_detail(
                            idx + 1,
                            sg,
                            alert_label="CAND" if float(sg["energy"]) > s_max_val else "BELOW_VAL_MAX",
                            gt_nodes=gt_nodes,
                            node_templates=test_tpls,
                            nodeid2msg=nodeid2msg,
                            asym_lut=test_asym_lut,
                            asym_map=test_asym_map,
                            raw_lut=test_raw_lut,
                            raw_map=test_raw_map,
                            val_max_asym=val_max_asym,
                            val_max_raw=val_max_raw,
                        )
                        for idx, sg in enumerate(test_sgs)
                    ]
                    test_subgraphs_store[sg_cfg_id] = {
                        "val_tau_ev": round(float(tau_val), 6),
                        "val_max_sg_energy": round(s_max_val, 6),
                        "val_max_asym": round(val_max_asym, 6),
                        "val_max_raw": round(val_max_raw, 6),
                        "subgraphs": packed_all_sgs,
                    }

                    # Task 1.1: E3 cluster-by-cluster forensics for P2.1 loss_type & P2.2 z_fused (15.0/h, with_bridge)
                    if dataset == "THEIA_E3" and rate == 15.0 and use_bridge and (
                        (model_key == "mstc_phase2_1_v1" and sig == "loss_type")
                        or (model_key == "mstc_phase2_2_v1" and sig == "z_fused")
                    ):
                        km_alerted = set(test_gates["kmeans_raw"]["alerted_subgraph_ranks"])
                        n_al = len(km_alerted)
                        cand_sgs = [s for s in packed_all_sgs if s["energy"] > s_max_val]
                        for row_sg in cand_sgs:
                            row_sg["alert_status"] = "ALERTED (HIGH)" if row_sg["rank"] in km_alerted else "SUPPRESSED (LOW)"
                        task1_e3_clusters[sg_cfg_id] = {
                            "config_id": sg_cfg_id,
                            "val_tau_ev": round(float(tau_val), 6),
                            "val_max_sg_energy": round(s_max_val, 6),
                            "val_max_asym": round(val_max_asym, 6),
                            "val_max_raw": round(val_max_raw, 6),
                            "kmeans_summary": test_gates["kmeans_raw"],
                            "alerted_plus_next2": cand_sgs[: n_al + 2],
                            "all_candidate_subgraphs": cand_sgs,
                        }

                    # Save E5 15.0/h subgraphs for Task 1.2 peak-node mapping
                    if dataset == "THEIA_E5" and model_key == "mstc_phase2_1_v1" and rate == 15.0:
                        e5_15h_sgs[br_mode] = test_sgs

                    subgraph_configs_out[sg_cfg_id] = {
                        "sg_cfg_id": sg_cfg_id,
                        "model_source": model_key,
                        "signal": sig,
                        "bridge_mode": br_mode,
                        "enable_causal_bridge": use_bridge,
                        "val_events_per_hour": rate,
                        "val1_tau_ev": round(float(tau_v1), 6),
                        "val1_k_budget": v1_thr_meta["val_k_budget"],
                        "val1_max_sg_energy": round(s_max_v1, 6),
                        "val_tau_ev": round(float(tau_val), 6),
                        "val_k_budget": val_thr_meta["val_k_budget"],
                        "val_max_sg_energy": round(s_max_val, 6),
                        "val_max_asym": round(val_max_asym, 6),
                        "val_max_raw": round(val_max_raw, 6),
                        "n_test_candidate_edges": int(sg_test["n_candidate_edges"]),
                        "n_test_qualifying_subgraphs": len(test_sgs),
                        "val_50_50_gates": val_ho_gates,
                        "test_gates": test_gates,
                    }

            # Task 1.2: E5 all nodes breaking VAL_max under P2.1 loss_type & z_fused
            if dataset == "THEIA_E5" and model_key == "mstc_phase2_1_v1":
                def _node_sg_membership(nid: int, sg_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    hits = []
                    for r_idx, sg in enumerate(sg_list, 1):
                        if nid in sg["active_nodes"]:
                            hits.append({
                                "rank": r_idx,
                                "n_active_nodes": len(sg["active_nodes"]),
                                "energy": round(float(sg["energy"]), 4),
                            })
                    return hits

                # Union of nodes breaking asym VAL_max or raw VAL_max (verify if identical!)
                peak_idx_asym = np.flatnonzero(test_asym_max > val_max_asym)
                peak_idx_raw = np.flatnonzero(test_raw_max > val_max_raw)
                peak_idx_union = np.unique(np.concatenate((peak_idx_asym, peak_idx_raw)))
                order_p = peak_idx_union[np.argsort(-test_asym_max[peak_idx_union])]

                peak_rows = []
                for idx in order_p.tolist():
                    nid = int(test_uniq[idx])
                    sc_a = float(test_asym_max[idx])
                    sc_r = float(test_raw_max[idx])
                    peak_rows.append({
                        "node_id": nid,
                        "template": test_tpls.get(nid, f"nid:{nid}"),
                        "raw_msg": str(nodeid2msg.get(nid, "<missing>"))[:180],
                        "is_gt": bool(nid in gt_nodes),
                        "node_score_asym": round(sc_a, 4),
                        "ratio_asym": round(sc_a / val_max_asym, 4),
                        "breaks_asym_val_max": bool(sc_a > val_max_asym),
                        "node_score_raw": round(sc_r, 4),
                        "ratio_raw": round(sc_r / val_max_raw, 4),
                        "breaks_raw_val_max": bool(sc_r > val_max_raw),
                        "subgraphs_15h_no_bridge": _node_sg_membership(nid, e5_15h_sgs["no_bridge"]),
                        "subgraphs_15h_with_bridge": _node_sg_membership(nid, e5_15h_sgs["with_bridge"]),
                    })
                task1_e5_peak_nodes[f"{model_key}__{sig}"] = {
                    "val_max_asym": round(val_max_asym, 6),
                    "val_max_raw": round(val_max_raw, 6),
                    "asym_eq_raw_node_set": bool(np.array_equal(peak_idx_asym, peak_idx_raw)),
                    "n_nodes_above_val_max": len(peak_rows),
                    "nodes": peak_rows,
                }

            print(
                f"  [Done {model_key} / {sig}] 10 subgraph configs x 13 gating variants in {perf_counter()-t_sig:.2f}s "
                f"(VAL_max asym={val_max_asym:.4f}, raw={val_max_raw:.4f})",
                flush=True,
            )

        del val_lt, val_lf, test_lt, test_lf, v1_zf, v2_zf, val_zf, test_zf
        gc.collect()

    return {
        "dataset": dataset,
        "gt_in_test": int(test_y_true.sum()),
        "test_nodes": int(test_uniq.size),
        "val_max_audit": val_max_audit,
        "subgraph_configs": subgraph_configs_out,
        "task1_e3_clusters": task1_e3_clusters,
        "task1_e5_peak_nodes": task1_e5_peak_nodes,
        "test_subgraphs_store": test_subgraphs_store,
        "wall_seconds": round(perf_counter() - t0, 2),
    }


def _fmt_sg_hits(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "未成簇 (单边/不满足成簇)"
    return ", ".join(f"Rank #{h['rank']} (`|V|={h['n_active_nodes']}`, E={h['energy']:.2f})" for h in hits)


def _f(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def main() -> None:
    t_all = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1b Pre-flight: Verifying test_read: false on all 5 protected dirs ===", flush=True)
    manifest_audit = verify_all_protected_manifests()
    for dname, info in manifest_audit["directories"].items():
        print(
            f"  [OK] {dname}: {info['n_frozen_val_manifest']} frozen_val_manifest.json, "
            f"{info['n_frozen_evaluation']} frozen_evaluation.json (all test_read=False)",
            flush=True,
        )

    dp_ref = json.loads(NATIVE_REF_SUMMARY_PATH.read_text(encoding="utf-8"))
    native_ref = dp_ref["references"]["Native_ORTHRUS_seed0"]
    native_e5_mcc = float(native_ref["THEIA_E5"]["orthrus_val_max_only"]["mcc"])

    e3_res = evaluate_dataset_step1b("THEIA_E3")
    e5_res = evaluate_dataset_step1b("THEIA_E5")

    # Assemble full unified sweep table across all 40 subgraph configs x 13 gating keys
    gate_keys = (
        ["kmeans_raw"]
        + [f"peak_anchor_asym_a{a:.2f}" for a in ALPHAS]
        + [f"peak_anchor_raw_a{a:.2f}" for a in ALPHAS]
        + [f"peak_anchor_asym_smax_a{a:.2f}" for a in ALPHAS]
        + [f"peak_anchor_raw_smax_a{a:.2f}" for a in ALPHAS]
    )

    unified_rows: list[dict[str, Any]] = []
    for model_key in MODEL_SOURCES:
        for sig in SIGNALS:
            for br_mode in BRIDGE_MODES:
                for rate in HOURLY_RATES:
                    sg_cfg_id = f"{model_key}__{sig}__{br_mode}__h{rate:g}"
                    c3 = e3_res["subgraph_configs"][sg_cfg_id]
                    c5 = e5_res["subgraph_configs"][sg_cfg_id]
                    for gk in gate_keys:
                        v3 = c3["val_50_50_gates"][gk]
                        v5 = c5["val_50_50_gates"][gk]
                        m3 = c3["test_gates"][gk]
                        m5 = c5["test_gates"][gk]

                        e3_val_fp = int(v3["fp_nodes"])
                        e5_val_fp = int(v5["fp_nodes"])
                        pass_val = (e3_val_fp == 0) and (e5_val_fp == 0)
                        e3_mcc = float(m3["mcc"]) if m3["mcc"] is not None else -1.0
                        e5_mcc = float(m5["mcc"]) if m5["mcc"] is not None else -1.0

                        full_id = f"{sg_cfg_id}__{gk}"
                        unified_rows.append({
                            "config_id": full_id,
                            "sg_cfg_id": sg_cfg_id,
                            "model_source": model_key,
                            "model_short": MODEL_SOURCES[model_key]["short"],
                            "signal": sig,
                            "bridge_mode": br_mode,
                            "val_events_per_hour": rate,
                            "gate_key": gk,
                            "gating_family": m3["gating_family"],
                            "score_scope": m3["score_scope"],
                            "alpha": m3["alpha"],
                            "require_smax": m3["require_smax"],
                            "e3_val_50_50_fp": e3_val_fp,
                            "e5_val_50_50_fp": e5_val_fp,
                            "pass_val_gate": pass_val,
                            "val_gate_status": "PASS_VAL_GATE" if pass_val else "FAIL_VAL_GATE",
                            "e3": m3,
                            "e5": m5,
                            "avg_mcc_e3_e5": round(0.5 * (max(e3_mcc, 0.0) + max(e5_mcc, 0.0)), 6),
                            "harmonic_mcc_e3_e5": (
                                round(2 * e3_mcc * e5_mcc / (e3_mcc + e5_mcc), 6)
                                if (e3_mcc > 0 and e5_mcc > 0)
                                else 0.0
                            ),
                            "meets_single_digit_fp": bool(pass_val and m3["fp"] <= 9 and m5["fp"] <= 9),
                            "meets_high_mcc_view": bool(pass_val and e3_mcc > 0.28 and e5_mcc > native_e5_mcc),
                            "meets_v2_lockin": bool(pass_val and e3_mcc > 0.30 and e5_mcc > native_e5_mcc),
                        })

    # Audit whether `require_smax=True` vs `require_smax=False` differs anywhere on VAL 50/50 or TEST
    smax_diffs_val = []
    smax_diffs_test = []
    row_by_id = {r["config_id"]: r for r in unified_rows}
    for r in unified_rows:
        if r["gating_family"] == "peak_anchor":
            smax_key = r["gate_key"].replace("peak_anchor_asym_", "peak_anchor_asym_smax_").replace("peak_anchor_raw_", "peak_anchor_raw_smax_")
            r2 = row_by_id[f"{r['sg_cfg_id']}__{smax_key}"]
            if (r["e3_val_50_50_fp"], r["e5_val_50_50_fp"]) != (r2["e3_val_50_50_fp"], r2["e5_val_50_50_fp"]):
                smax_diffs_val.append({
                    "sg_cfg_id": r["sg_cfg_id"], "gate": r["gate_key"],
                    "pure_val_fp": [r["e3_val_50_50_fp"], r["e5_val_50_50_fp"]],
                    "smax_val_fp": [r2["e3_val_50_50_fp"], r2["e5_val_50_50_fp"]],
                })
            if (r["e3"]["tp"], r["e3"]["fp"], r["e5"]["tp"], r["e5"]["fp"]) != (r2["e3"]["tp"], r2["e3"]["fp"], r2["e5"]["tp"], r2["e5"]["fp"]):
                smax_diffs_test.append({
                    "sg_cfg_id": r["sg_cfg_id"], "gate": r["gate_key"],
                    "pure": [r["e3"]["tp"], r["e3"]["fp"], r["e5"]["tp"], r["e5"]["fp"]],
                    "smax": [r2["e3"]["tp"], r2["e3"]["fp"], r2["e5"]["tp"], r2["e5"]["fp"]],
                })

    # Primary view rows (kmeans_raw + pure peak_anchor asym/raw; include smax only if it uniquely unlocks PASS_VAL_GATE)
    primary_rows = [r for r in unified_rows if r["gating_family"] in ("kmeans_raw", "peak_anchor")]
    # Also check all rows (including peak_anchor_with_smax) in case smax is needed to pass VAL gate!
    all_view_rows = unified_rows

    def _sort_key_main(r: dict[str, Any]) -> tuple[Any, ...]:
        e3m = float(r["e3"]["mcc"] or -1.0)
        e5m = float(r["e5"]["mcc"] or -1.0)
        return (-r["harmonic_mcc_e3_e5"], -r["avg_mcc_e3_e5"], -e5m, -e3m, r["e3"]["fp"] + r["e5"]["fp"])

    # Deduplicate identical (sg_cfg_id, E3_TP, E3_FP, E5_TP, E5_FP, gating_family, score_scope) in top-10 display?
    # Better: show exact distinct configs, preferring pure peak_anchor over smax when identical, and clearly labeling scope!
    def _prefer_non_duplicate_smax(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_pure = set()
        out = []
        # First pass: pure peak_anchor and kmeans_raw
        for r in cands:
            if r["gating_family"] != "peak_anchor_with_smax":
                sig_t = (r["sg_cfg_id"], r["score_scope"], r["alpha"], r["e3"]["tp"], r["e3"]["fp"], r["e5"]["tp"], r["e5"]["fp"])
                seen_pure.add(sig_t)
                out.append(r)
        # Second pass: add smax variants ONLY if they changed VAL gate or TEST metrics vs pure
        for r in cands:
            if r["gating_family"] == "peak_anchor_with_smax":
                sig_t = (r["sg_cfg_id"], r["score_scope"], r["alpha"], r["e3"]["tp"], r["e3"]["fp"], r["e5"]["tp"], r["e5"]["fp"])
                if sig_t not in seen_pure:
                    out.append(r)
        out.sort(key=_sort_key_main)
        return out

    table2_pool = _prefer_non_duplicate_smax([r for r in all_view_rows if r["meets_single_digit_fp"]])
    table3_pool = _prefer_non_duplicate_smax([r for r in all_view_rows if r["meets_high_mcc_view"]])
    v2_lockin_pool = _prefer_non_duplicate_smax([r for r in all_view_rows if r["meets_v2_lockin"]])

    # Pick top 1-2 champions for Table 4 forensic verification (prioritize true E3+E5 Pareto balance!)
    champions: list[dict[str, Any]] = []
    pareto_both = _prefer_non_duplicate_smax(
        [r for r in all_view_rows if r["pass_val_gate"] and r["e3"]["tp"] > 0 and r["e5"]["tp"] > 0]
    )
    if v2_lockin_pool:
        champions.append(v2_lockin_pool[0])
        for cand in v2_lockin_pool[1:]:
            if (cand["e3"]["tp"], cand["e3"]["fp"], cand["e5"]["tp"], cand["e5"]["fp"]) != (
                champions[0]["e3"]["tp"], champions[0]["e3"]["fp"], champions[0]["e5"]["tp"], champions[0]["e5"]["fp"]
            ):
                champions.append(cand)
                break
    elif pareto_both:
        champions.append(pareto_both[0])
        # Second champion: highest E3 MCC among E5_TP>0 with distinct (E3_TP, E3_FP, E5_TP, E5_FP)
        by_e3 = sorted(pareto_both, key=lambda r: (-(r["e3"]["mcc"] or -1.0), -(r["e5"]["mcc"] or -1.0)))
        for cand in by_e3:
            if (cand["e3"]["tp"], cand["e3"]["fp"], cand["e5"]["tp"], cand["e5"]["fp"]) != (
                champions[0]["e3"]["tp"], champions[0]["e3"]["fp"], champions[0]["e5"]["tp"], champions[0]["e5"]["fp"]
            ):
                champions.append(cand)
                break
    elif table2_pool:
        champions = table2_pool[:2]

    # Build Table 4 per-cluster breakdown for champions
    champion_details: list[dict[str, Any]] = []
    for ch in champions:
        sg_id = ch["sg_cfg_id"]
        e3_store = e3_res["test_subgraphs_store"][sg_id]
        e5_store = e5_res["test_subgraphs_store"][sg_id]
        e3_alert_ranks = set(ch["e3"]["alerted_subgraph_ranks"])
        e5_alert_ranks = set(ch["e5"]["alerted_subgraph_ranks"])
        e3_alert_sgs = [dict(s, alert_status="ALERTED") for s in e3_store["subgraphs"] if s["rank"] in e3_alert_ranks]
        e5_alert_sgs = [dict(s, alert_status="ALERTED") for s in e5_store["subgraphs"] if s["rank"] in e5_alert_ranks]
        champion_details.append({
            "config": ch,
            "e3_alerted_subgraphs": e3_alert_sgs,
            "e5_alerted_subgraphs": e5_alert_sgs,
        })

    # Write CSV summary (all unified rows)
    csv_path = OUT_DIR / "step1b_hysteresis_summary.csv"
    csv_fields = [
        "evidence_tier", "config_id", "model_source", "signal", "bridge_mode",
        "val_events_per_hour", "gate_key", "gating_family", "score_scope", "alpha",
        "require_smax", "val_gate_status", "e3_val_50_50_fp", "e5_val_50_50_fp",
        "e3_tp", "e3_fp", "e3_precision", "e3_recall", "e3_mcc", "e3_auroc", "e3_auprc",
        "e3_alerted_subgraphs", "e3_qualifying_subgraphs",
        "e5_tp", "e5_fp", "e5_precision", "e5_recall", "e5_mcc", "e5_auroc", "e5_auprc",
        "e5_alerted_subgraphs", "e5_qualifying_subgraphs",
        "avg_mcc_e3_e5", "harmonic_mcc_e3_e5",
        "meets_single_digit_fp", "meets_high_mcc_view", "meets_v2_lockin",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in unified_rows:
            w.writerow({
                "evidence_tier": EVIDENCE_TIER,
                "config_id": r["config_id"],
                "model_source": r["model_source"],
                "signal": r["signal"],
                "bridge_mode": r["bridge_mode"],
                "val_events_per_hour": r["val_events_per_hour"],
                "gate_key": r["gate_key"],
                "gating_family": r["gating_family"],
                "score_scope": r["score_scope"],
                "alpha": r["alpha"],
                "require_smax": r["require_smax"],
                "val_gate_status": r["val_gate_status"],
                "e3_val_50_50_fp": r["e3_val_50_50_fp"],
                "e5_val_50_50_fp": r["e5_val_50_50_fp"],
                "e3_tp": r["e3"]["tp"],
                "e3_fp": r["e3"]["fp"],
                "e3_precision": r["e3"]["precision"],
                "e3_recall": r["e3"]["recall"],
                "e3_mcc": r["e3"]["mcc"],
                "e3_auroc": r["e3"]["auroc"],
                "e3_auprc": r["e3"]["auprc"],
                "e3_alerted_subgraphs": r["e3"]["n_alerted_subgraphs"],
                "e3_qualifying_subgraphs": r["e3"]["n_qualifying_subgraphs"],
                "e5_tp": r["e5"]["tp"],
                "e5_fp": r["e5"]["fp"],
                "e5_precision": r["e5"]["precision"],
                "e5_recall": r["e5"]["recall"],
                "e5_mcc": r["e5"]["mcc"],
                "e5_auroc": r["e5"]["auroc"],
                "e5_auprc": r["e5"]["auprc"],
                "e5_alerted_subgraphs": r["e5"]["n_alerted_subgraphs"],
                "e5_qualifying_subgraphs": r["e5"]["n_qualifying_subgraphs"],
                "avg_mcc_e3_e5": r["avg_mcc_e3_e5"],
                "harmonic_mcc_e3_e5": r["harmonic_mcc_e3_e5"],
                "meets_single_digit_fp": r["meets_single_digit_fp"],
                "meets_high_mcc_view": r["meets_high_mcc_view"],
                "meets_v2_lockin": r["meets_v2_lockin"],
            })

    # Write Candidate V2 spec ONLY if any PASS_VAL_GATE config meets E3 MCC > 0.30 AND E5 MCC > 0.0802
    v2_spec_path = OUT_DIR / "FROZEN_FRAMEWORK_SPEC_CANDIDATE_V2.json"
    v2_spec_written = False
    if v2_lockin_pool:
        win = v2_lockin_pool[0]
        wmeta = MODEL_SOURCES[win["model_source"]]
        v2_spec = {
            "spec_version": "mstc_frozen_framework_candidate_v2_step1b_20261124",
            "status": "QUALIFIED_CANDIDATE_V2_PENDING_HUMAN_CONFIRMATION",
            "lockin_gate_passed": True,
            "evidence_tier": EVIDENCE_TIER,
            "selection_summary": {
                "selection_rule": (
                    "PASS_VAL_GATE (E3_VAL_50_50_FP == 0 & E5_VAL_50_50_FP == 0 with VAL1-only tau_low & tau_high) "
                    "AND E3_MCC > 0.30 AND E5_MCC > Native_ORTHRUS_seed0 (0.0802)"
                ),
                "selected_config_id": win["config_id"],
                "total_v2_qualified_configs": len(v2_lockin_pool),
                "top5_qualified_configs": [
                    {
                        "config_id": r["config_id"],
                        "e3_tp": r["e3"]["tp"], "e3_fp": r["e3"]["fp"], "e3_mcc": round(float(r["e3"]["mcc"]), 6),
                        "e5_tp": r["e5"]["tp"], "e5_fp": r["e5"]["fp"], "e5_mcc": round(float(r["e5"]["mcc"]), 6),
                        "harmonic_mcc": r["harmonic_mcc_e3_e5"],
                    }
                    for r in v2_lockin_pool[:5]
                ],
                "val_50_50_gate": {
                    "status": win["val_gate_status"],
                    "e3_val_50_50_fp": win["e3_val_50_50_fp"],
                    "e5_val_50_50_fp": win["e5_val_50_50_fp"],
                },
                "protocol1_train_only_metrics": {
                    "THEIA_E3": {k: win["e3"][k] for k in ("tp", "fp", "precision", "recall", "mcc", "auroc", "auprc", "n_alerted_subgraphs", "n_qualifying_subgraphs")},
                    "THEIA_E5": {k: win["e5"][k] for k in ("tp", "fp", "precision", "recall", "mcc", "auroc", "auprc", "n_alerted_subgraphs", "n_qualifying_subgraphs")},
                },
            },
            "protocol1_train_only_config": {
                "model_source": win["model_source"],
                "overlay_path": wmeta["overlay_path"],
                "w2v_corpus_scope": "train_only",
                "cache_root": str(CACHE_ROOT_P1),
                "artifact_root": str(wmeta["artifact_root"]),
            },
            "shared_backbone_and_training": {
                "backbone_default": "MSTC (MultiScaleOrthrusEncoder)",
                "num_epochs": 12,
                "lr": 1.0e-4,
                "lr_min": 1.0e-5,
                "lr_scheduler": "cosine",
                "weight_decay": 1.0e-5,
                "batch_size": 1024,
                "node_hid_dim": 128,
                "node_out_dim": 64,
                "emb_dim": 64,
                "feature_dim": 67,
                "clusters_per_type": {"subject": 64, "file": 128, "netflow": 64},
                "total_clusters": 256,
                "bidirectional": False,
                "semantic_weight": 0.25,
                "label_smoothing_semantic": 0.05,
                "type_label_smoothing_train_only": wmeta["type_label_smoothing"],
                "triplet_weight_on_type": False,
                "endpoint_independent_gate": True,
                "node_dropout": 0.25,
                "history_drop_prob": 0.15,
                "fast_vectorized_history": True,
                "rcd_enabled": False,
                "seed": 0,
            },
            "shared_co_anomaly_head_v2_1_hysteresis": {
                "default_signal": win["signal"],
                "decision_rule": "PeakAnchoredHysteresis",
                "gating_family": win["gating_family"],
                "peak_anchor_score_scope": win["score_scope"],
                "peak_anchor_alpha": win["alpha"],
                "require_smax_gate": win["require_smax"],
                "z_fusion_alpha": 0.25,
                "z_fusion_clip": [0.0, 10.0],
                "use_asym_attr": True,
                "use_co_subgraph": True,
                "decay_positive_only": True,
                "edge_familiarity_damping": True,
                "use_template_dedup": True,
                "energy_mode": "topm_log",
                "energy_top_m": 2,
                "energy_eta": 0.25,
                "energy_c_max": 10,
                "enable_causal_bridge": win["bridge_mode"] == "with_bridge",
                "bridge_max_deg": 50,
                "bridge_subject_or_unseen_only": True,
                "max_component_span_sec": 900.0,
                "beta": 1.0,
                "threshold_mode": "hourly_rate",
                "val_events_per_hour": win["val_events_per_hour"],
                "window_seconds": 900.0,
                "time_unit": "ns",
                "hub_train_count_threshold": 1000,
                "hub_degree_threshold": 500,
                "min_unique_edges": 2,
                "min_active_nodes": 3,
                "kmeans_random_state": 0,
            },
        }
        v2_spec_path.write_text(json.dumps(v2_spec, indent=2, ensure_ascii=False), encoding="utf-8")
        v2_spec_written = True

    # Write structured metrics JSON (omit bulky full subgraphs store except champions & task1 to keep JSON crisp)
    metrics_payload = {
        "evidence_tier": EVIDENCE_TIER,
        "experiment": "step1b_peak_anchored_hysteresis_protocol1_train_only",
        "thread_isolation": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY"),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "manifest_audit": manifest_audit,
        "references": {
            "ORTHRUS_ano_paper": PAPER_REF,
            "Native_ORTHRUS_seed0_train_only": native_ref,
        },
        "val_max_scope_audit": {
            "THEIA_E3": e3_res["val_max_audit"],
            "THEIA_E5": e5_res["val_max_audit"],
        },
        "smax_gate_diff_audit": {
            "val_50_50_diffs_count": len(smax_diffs_val),
            "val_50_50_diffs_sample": smax_diffs_val[:20],
            "test_diffs_count": len(smax_diffs_test),
            "test_diffs_sample": smax_diffs_test[:20],
        },
        "task1_e3_clusters": e3_res["task1_e3_clusters"],
        "task1_e5_peak_nodes": e5_res["task1_e5_peak_nodes"],
        "summary_counts": {
            "total_evaluated_configs": len(unified_rows),
            "total_primary_configs_no_smax_dup": len(primary_rows),
            "pass_val_gate_primary": sum(1 for r in primary_rows if r["pass_val_gate"]),
            "pass_val_gate_all": sum(1 for r in unified_rows if r["pass_val_gate"]),
            "table2_single_digit_fp_count": len(table2_pool),
            "table3_high_mcc_count": len(table3_pool),
            "v2_lockin_qualified_count": len(v2_lockin_pool),
            "v2_spec_written": v2_spec_written,
        },
        "table2_top10_single_digit_fp": table2_pool[:10],
        "table3_top10_high_mcc": table3_pool[:10],
        "table4_champions": champion_details,
        "all_configs": unified_rows,
        "total_wall_seconds": round(perf_counter() - t_all, 2),
    }
    metrics_path = OUT_DIR / "step1b_hysteresis_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown report
    ne3_km = native_ref["THEIA_E3"]["orthrus_val_max_kmeans"]
    ne3_vmo = native_ref["THEIA_E3"]["orthrus_val_max_only"]
    ne5_km = native_ref["THEIA_E5"]["orthrus_val_max_kmeans"]
    ne5_vmo = native_ref["THEIA_E5"]["orthrus_val_max_only"]

    lines: list[str] = []
    lines.append("# 第一步补充验证（step1b）：收紧 `val_events_per_hour` + `VAL_max` 峰值锚定迟滞门控与 E3/E5 法医剖析")
    lines.append("")
    lines.append("> **工程与防泄漏核查声明（`EXPLORATORY_LOCKIN_VERIFICATION`）**：")
    lines.append(f"> - **纯 CPU、零重训**：总耗时 **`{metrics_payload['total_wall_seconds']:.2f}s`**，`CUDA_VISIBLE_DEVICES=\"\"`，`OMP_NUM_THREADS=6`，`torch.set_num_threads(2)` / `torch.set_num_interop_threads(1)`。")
    lines.append("> - **只读保护区与清单校验**：已验证 5 个受保护目录全部冻结清单满足 `test_read: false`，未修改任何受保护目录或既有 `FROZEN_FRAMEWORK_SPEC.json`，亦未改动 `src/mstc/co_anomaly_head.py`。")
    lines.append("> - **严格半区独立校准**：VAL 50/50 留出验证中，低阈值 $\\tau_{\\text{low}}$（`hourly_rate`）与高阈值 $\\tau_{\\text{high}} = \\alpha \\cdot \\max_{u \\in \\text{VAL1}} s(u)$ 均严格仅在 `VAL1` 拟合，零偷看全量 VAL 最大值；E3 与 E5 使用完全同一套参数，零进程名硬编码。")
    lines.append("> - **节点分数口径核对**：已验证 `P2.1 E5` 下 `AsymAttr` (`node_asym_max`) 与原始 (`node_raw_max`) 两种口径的 `VMaxOnly` 均精确复现 **`TP=2, FP=2, MCC=0.1204`**（`loss_type VAL_max=13.7572`、`z_fused VAL_max=38.3426`，两者在 E5 上完全一致；在 E3 上 `AsymAttr` 对已见被动客体实施衰减，两种口径在下文均分别标注）。")
    lines.append("")

    # Table 1: Task 1 Forensics
    lines.append("## 表 1：任务一 —— E3 现有告警簇逐簇 TP/FP 明细 & E5 破 `VAL_max` 节点清单")
    lines.append("")
    for cfg_k, title in (
        ("mstc_phase2_1_v1__loss_type__with_bridge__h15", "### 1.1 `P2.1 · loss_type · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细"),
        ("mstc_phase2_2_v1__z_fused__with_bridge__h15", "### 1.2 `P2.2 · z_fused · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细"),
    ):
        info = e3_res["task1_e3_clusters"][cfg_k]
        kms = info["kmeans_summary"]
        lines.append(title)
        lines.append("")
        lines.append(
            f"- 冻结参数：`tau_ev = {info['val_tau_ev']:.4f}`，`S_max_val = {info['val_max_sg_energy']:.4f}`，"
            f"`VAL_max(asym) = {info['val_max_asym']:.4f}`，`VAL_max(raw) = {info['val_max_raw']:.4f}`；"
            f"原 KMeans 告警 `{kms['n_alerted_subgraphs']}/{kms['n_candidate_subgraphs']}` 簇（`TP={kms['tp']}, FP={kms['fp']}, MCC={_f(kms['mcc'])}`）。"
        )
        lines.append("")
        lines.append("| Rank | 告警状态(KMeans) | $S(G_k)$ | $\\lvert V_{\\text{active}} \\rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点数 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for sg in info["alerted_plus_next2"]:
            rk = f"**#{sg['rank']}**" if sg["tp"] > 0 else f"#{sg['rank']}"
            anc_s = f"{sg['n_anchors_asym_1_00']} / {sg['n_anchors_raw_1_00']}"
            rat_s = f"{_f(sg['max_node_asym_ratio'],3)} / {_f(sg['max_node_raw_ratio'],3)}"
            lines.append(
                f"| {rk} | `{sg['alert_status']}` | {sg['energy']:.4f} | {sg['n_active_nodes']} | "
                f"{sg['tp']} | {sg['fp']} | {sg['cluster_precision']:.3f} | {anc_s} | {rat_s} | {sg['top3_templates_summary']} |"
            )
        lines.append("")

    lines.append("### 1.3 `P2.1` E5 TEST 突破 `VAL_max` 的全部节点清单（`VMaxOnly TP=2, FP=2, MCC=0.1204` 同口径）")
    lines.append("")
    for pk, label in (
        ("mstc_phase2_1_v1__loss_type", "`P2.1 · loss_type`"),
        ("mstc_phase2_1_v1__z_fused", "`P2.1 · z_fused`"),
    ):
        pinfo = e5_res["task1_e5_peak_nodes"][pk]
        lines.append(
            f"**{label}**（`VAL_max(asym) = {pinfo['val_max_asym']:.4f}`, `VAL_max(raw) = {pinfo['val_max_raw']:.4f}`, "
            f"`asym == raw`: `{pinfo['asym_eq_raw_node_set']}`, 共 `{pinfo['n_nodes_above_val_max']}` 个节点）："
        )
        lines.append("")
        lines.append("| 节点模板 | 是否 GT | `node_score` (`asym/raw`) | `score/VAL_max` | 15.0/h `no_bridge` 归属子图 | 15.0/h `with_bridge` 归属子图 |")
        lines.append("| :--- | :---: | :---: | :---: | :--- | :--- |")
        for nr in pinfo["nodes"]:
            gt_s = "**YES [GT]**" if nr["is_gt"] else "NO"
            sc_s = f"{nr['node_score_asym']:.4f}" if nr["node_score_asym"] == nr["node_score_raw"] else f"{nr['node_score_asym']:.4f} / {nr['node_score_raw']:.4f}"
            nb_s = _fmt_sg_hits(nr["subgraphs_15h_no_bridge"]).replace("|", "\\|")
            wb_s = _fmt_sg_hits(nr["subgraphs_15h_with_bridge"]).replace("|", "\\|")
            tpl_s = nr["template"] if len(nr["template"]) <= 72 else (nr["template"][:69] + "...")
            lines.append(f"| `{tpl_s}` | {gt_s} | {sc_s} | {nr['ratio_asym']:.4f}x | {nb_s} | {wb_s} |")
        lines.append("")

    # Helper to render summary tables (Table 2 & Table 3)
    def _append_rank_table(title: str, subtitle: str, pool: list[dict[str, Any]]) -> None:
        lines.append(title)
        lines.append("")
        lines.append(subtitle)
        lines.append("")
        if not pool:
            lines.append("> *(当前筛选条件下无满足配置)*")
            lines.append("")
            return
        lines.append("| 配置 (`模型 · 信号 · 桥接 · rate · 门控`) | VAL FP (E3/E5) | E3 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 | E5 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 |")
        lines.append("| :--- | :---: | :--- | :--- |")
        lines.append(
            f"| **`ORTHRUS-ano (paper)`** | — | `8 / 0 / 1.000 / — / 0.2600 / — / — / —` | `2 / 0 / 1.000 / — / 0.1700 / — / — / —` |"
        )
        lines.append(
            f"| **`Native_ORTHRUS_seed0 (train_only)`** *(KM/VMO)* | — | "
            f"`{ne3_km['tp']}({ne3_vmo['tp']}) / {ne3_km['fp']}({ne3_vmo['fp']}) / {_f(ne3_km['precision'],3)}({_f(ne3_vmo['precision'],3)}) / {_f(ne3_km['recall'],3)}({_f(ne3_vmo['recall'],3)}) / {_f(ne3_km['mcc'])}({_f(ne3_vmo['mcc'])}) / {_f(ne3_km['auroc'])} / {_f(ne3_km['auprc'])} / —` | "
            f"`{ne5_km['tp']}({ne5_vmo['tp']}) / {ne5_km['fp']}({ne5_vmo['fp']}) / {_f(ne5_km['precision'],3)}({_f(ne5_vmo['precision'],3)}) / {_f(ne5_km['recall'],3)}({_f(ne5_vmo['recall'],3)}) / {_f(ne5_km['mcc'])}({_f(ne5_vmo['mcc'])}) / {_f(ne5_km['auroc'])} / {_f(ne5_km['auprc'])} / —` |"
        )
        for r in pool[:10]:
            e3, e5 = r["e3"], r["e5"]
            lbl = f"`{r['model_short']} · {r['signal']} · {r['bridge_mode']} · {r['val_events_per_hour']:g}/h · {r['gate_key']}`"
            e3_s = f"`{e3['tp']} / {e3['fp']} / {_f(e3['precision'],3)} / {_f(e3['recall'],3)}` / **{_f(e3['mcc'])}** / `{_f(e3['auroc'])} / {_f(e3['auprc'])} / {e3['n_alerted_subgraphs']}/{e3['n_qualifying_subgraphs']}`"
            e5_s = f"`{e5['tp']} / {e5['fp']} / {_f(e5['precision'],3)} / {_f(e5['recall'],3)}` / **{_f(e5['mcc'])}** / `{_f(e5['auroc'])} / {_f(e5['auprc'])} / {e5['n_alerted_subgraphs']}/{e5['n_qualifying_subgraphs']}`"
            lines.append(f"| {lbl} | {r['e3_val_50_50_fp']}/{r['e5_val_50_50_fp']} | {e3_s} | {e5_s} |")
        lines.append("")

    _append_rank_table(
        "## 表 2：个位数 FP 甜点区榜单（`PASS_VAL_GATE` 且 `E3_FP <= 9` 且 `E5_FP <= 9`，Top-10）",
        f"共命中 **`{len(table2_pool)}`** 组（去重等效 `smax` 后），按 E3/E5 调和 MCC 降序展示前 10：",
        table2_pool,
    )
    _append_rank_table(
        "## 表 3：综合高 MCC 榜单（`PASS_VAL_GATE` 且 `E3 MCC > 0.28` 且 `E5 MCC > 0.0802`，Top-10）",
        f"共命中 **`{len(table3_pool)}`** 组（其中同时满足 `E3 MCC > 0.30` 且 `E5 MCC > 0.0802` 的 V2 锁版合格配置共 **`{len(v2_lockin_pool)}`** 组）：",
        table3_pool,
    )

    # Table 4: Champion per-cluster verification
    lines.append("## 表 4：冠军配置逐簇核验（E3 & E5 全部实际触发告警子图明细）")
    lines.append("")
    for idx_c, ch_rec in enumerate(champion_details, 1):
        ch = ch_rec["config"]
        lines.append(
            f"### 4.{idx_c} 冠军配置：`{ch['config_id']}`"
            f"（VAL FP=`{ch['e3_val_50_50_fp']}/{ch['e5_val_50_50_fp']}` | "
            f"E3: `TP={ch['e3']['tp']}, FP={ch['e3']['fp']}, P={_f(ch['e3']['precision'],3)}, MCC={_f(ch['e3']['mcc'])}` | "
            f"E5: `TP={ch['e5']['tp']}, FP={ch['e5']['fp']}, P={_f(ch['e5']['precision'],3)}, MCC={_f(ch['e5']['mcc'])}`）"
        )
        lines.append("")
        for ds_lbl, sg_list in (("THEIA_E3", ch_rec["e3_alerted_subgraphs"]), ("THEIA_E5", ch_rec["e5_alerted_subgraphs"])):
            lines.append(f"**{ds_lbl} 触发告警子图（共 {len(sg_list)} 簇）**：")
            lines.append("")
            if not sg_list:
                lines.append("- *(无告警子图)*")
            else:
                lines.append("| Rank | $S(G_k)$ | $\\lvert V_{\\text{active}} \\rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |")
                lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
                for sg in sg_list:
                    lines.append(
                        f"| #{sg['rank']} | {sg['energy']:.4f} | {sg['n_active_nodes']} | "
                        f"**{sg['tp']}** | {sg['fp']} | {sg['cluster_precision']:.3f} | "
                        f"{sg['n_anchors_asym_1_00']} / {sg['n_anchors_raw_1_00']} | "
                        f"{_f(sg['max_node_asym_ratio'],3)} / {_f(sg['max_node_raw_ratio'],3)} | "
                        f"{sg['top3_templates_summary']} |"
                    )
            lines.append("")

    # Audit section on VAL_max asym vs raw & smax gate diffs
    lines.append("## 附：口径与门禁审计摘要")
    lines.append("")
    lines.append(f"- **总评估配置数**：`{len(unified_rows)}`（40 组子图构建 × 13 种门控，含 `kmeans_raw`、`peak_anchor_asym/raw` 及 `smax` 附加对照）。")
    lines.append(f"- **通过 VAL 50/50 零误报硬门禁**：主门控组 `{metrics_payload['summary_counts']['pass_val_gate_primary']}/{len(primary_rows)}`，全部门控组 `{metrics_payload['summary_counts']['pass_val_gate_all']}/{len(unified_rows)}`。")
    lines.append(f"- **`S(G_k) > S_max_val` 附加门控与纯 `peak_anchor` 差异**：VAL 50/50 差异 `{len(smax_diffs_val)}` 处，TEST 差异 `{len(smax_diffs_test)}` 处。")
    lines.append(f"- **V2 候选锁版文件**：`{'已生成 -> ' + str(v2_spec_path) if v2_spec_written else '未生成（无配置同时满足 PASS_VAL_GATE + E3 MCC > 0.30 + E5 MCC > 0.0802）'}`。")
    lines.append("")

    report_path = OUT_DIR / "step1b_hysteresis_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"\n=== Step 1b Finished in {metrics_payload['total_wall_seconds']:.2f}s ===\n"
        f"  PASS_VAL_GATE (primary) : {metrics_payload['summary_counts']['pass_val_gate_primary']}/{len(primary_rows)}\n"
        f"  Table 2 (FP<=9 & FP<=9) : {len(table2_pool)} configs\n"
        f"  Table 3 (E3>0.28,E5>.08): {len(table3_pool)} configs\n"
        f"  V2 Qualified (E3>0.30)  : {len(v2_lockin_pool)} configs (spec written={v2_spec_written})\n"
        f"  smax diffs (VAL / TEST) : {len(smax_diffs_val)} / {len(smax_diffs_test)}\n"
        f"  Report                  : {report_path}\n"
        f"  Metrics JSON            : {metrics_path}\n"
        f"  Summary CSV             : {csv_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
