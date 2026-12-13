#!/usr/bin/env python3
"""Pure-CPU Read-Only Full Recomputation & Consistency Audit for Plan A (alpha = 1.00 x val_max).

Strict Red Lines Enforced:
- ZERO GPU usage (CUDA_VISIBLE_DEVICES=""), ZERO retraining, ZERO source edits.
- Strictly read-only on all 6 protected zones, frozen repo (/tmp/orthrus-mstc-phase2-20261122),
  and all 4 prior paper delivery directories.
- Writes ONLY under /mnt/datadisk/yby/mstc/paper_plan_a_alpha100/.
- ZERO Accuracy output anywhere.
- All ADP computed with strictly label-free deterministic node_uuid ascending tie-break
  (plus cross-check against node_id tie-break and reverse node_uuid tie-break).
- Sample standard deviation strictly ddof=1.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("TMPDIR", "/mnt/datadisk/yby/tmp")

from collections import defaultdict
import csv
import gc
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
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import aggregate_node_scores, orthrus_detect_val_max_kmeans
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

# Output directory (exclusively on data disk)
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Read-only input paths
ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
P22_ROOT = ARTIFACT_BASE / "mstc_phase2_2_v1"
P2_DUAL_ROOT = ARTIFACT_BASE / "mstc_paper_dual_protocol_v1"
FINAL_ARTIFACT_ROOT = ARTIFACT_BASE / "mstc_paper_final_v1"
MAIN_COMP_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison")
LOCAL_SEEDS_ROOT = MAIN_COMP_ROOT / "local_seeds"
ROUTE2_ARCHIVE_ROOT = Path("/mnt/datadisk/yby/mstc/negative_ablations/route2_rare_weight_probe")
ROUTE2_ARTIFACTS_ROOT = Path("/tmp/route2_rare_weight_probe_artifacts")

FORMAL_SPEC_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
TABLE2_BENCH_PATH = REPO_ROOT / "analyses" / "paper_final_experiments" / "table2_standardized_benchmark.json"
FINAL_UNIFIED_JSON = MAIN_COMP_ROOT / "final_unified_comparison.json"
FORENSICS_3SEED_JSON = LOCAL_SEEDS_ROOT / "mstc_3seed_gating_forensics.json"
LOCAL_3SEED_JSON = LOCAL_SEEDS_ROOT / "local_3seed_metrics.json"
ROUTE2_PROBE_JSON = ROUTE2_ARCHIVE_ROOT / "probe_metrics.json"

DATASETS = ("THEIA_E3", "THEIA_E5")
SEEDS = (0, 1, 2)
RAW_TEST_EVENTS = {"THEIA_E3": 4977126, "THEIA_E5": 14605144}

META_DIRS = {
    "THEIA_E3": Path(
        "/mnt/datadisk/yby/mstc/artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
    "THEIA_E5": Path(
        "/mnt/datadisk/yby/mstc/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/"
        "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
    ),
}

MSTC_3SEED_DIRS = {
    "THEIA_E3": {
        0: P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122",
        1: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E3" / "seed1-12epoch",
        2: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E3" / "seed2-12epoch",
    },
    "THEIA_E5": {
        0: P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122",
        1: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E5" / "seed1-12epoch",
        2: LOCAL_SEEDS_ROOT / "mstc_pids" / "THEIA_E5" / "seed2-12epoch",
    },
}

# Published literature benchmarks verified verbatim from:
# 1) Bilot et al., KDD '26 ("PIDSMaker: Building and Evaluating Provenance-based Intrusion Detection Systems"), Table 1 (best of 5 runs)
# 2) Jiang et al., USENIX Security '25 ("ORTHRUS"), Table 1 (ORTHRUS-ano)
PIDSMAKER_GROUP_A_REFS = {
    "THEIA_E3": [
        {
            "method": "THREATRACE†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 118, "fp_best_display": "701k", "fp_best": 701000,
            "prec_best": 0.00, "rec_best": 1.00, "f1_derived": "0.0003*", "mcc_best": "0.00",
            "adp_best": 0.10,
        },
        {
            "method": "NODLINK†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 94, "fp_best_display": "445k", "fp_best": 445000,
            "prec_best": 0.00, "rec_best": 0.80, "f1_derived": "0.0004*", "mcc_best": "-0.00",
            "adp_best": 0.50,
        },
        {
            "method": "MAGIC†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 74, "fp_best_display": "196k", "fp_best": 196000,
            "prec_best": 0.00, "rec_best": 0.63, "f1_derived": "0.0008*", "mcc_best": "-0.00",
            "adp_best": 0.00,
        },
        {
            "method": "FLASH†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 3, "fp_best_display": "8k", "fp_best": 8000,
            "prec_best": 0.00, "rec_best": 0.03, "f1_derived": "0.0007*", "mcc_best": "0.00",
            "adp_best": 0.05,
        },
        {
            "method": "KAIROS†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 2, "fp_best_display": "337", "fp_best": 337,
            "prec_best": 0.01, "rec_best": 0.02, "f1_derived": "0.0088*", "mcc_best": "0.00",
            "adp_best": 0.50,
        },
    ],
    "THEIA_E5": [
        {
            "method": "THREATRACE†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 64, "fp_best_display": "722k", "fp_best": 722000,
            "prec_best": 0.00, "rec_best": 0.93, "f1_derived": "0.0002*", "mcc_best": "-0.01",
            "adp_best": 0.05,
        },
        {
            "method": "NODLINK†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 57, "fp_best_display": "273k", "fp_best": 273000,
            "prec_best": 0.00, "rec_best": 0.83, "f1_derived": "0.0004*", "mcc_best": "0.01",
            "adp_best": 0.00,
        },
        {
            "method": "MAGIC†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 68, "fp_best_display": "445k", "fp_best": 445000,
            "prec_best": 0.00, "rec_best": 0.99, "f1_derived": "0.0003*", "mcc_best": "0.00",
            "adp_best": 1.00,
        },
        {
            "method": "FLASH†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 31, "fp_best_display": "311k", "fp_best": 311000,
            "prec_best": 0.00, "rec_best": 0.45, "f1_derived": "0.0002*", "mcc_best": "-0.00",
            "adp_best": 0.02,
        },
        {
            "method": "KAIROS†",
            "source": "Bilot et al. (KDD'26, PIDSMaker Table 1, best of 5 runs)",
            "tp_best": 2, "fp_best_display": "15", "fp_best": 15,
            "prec_best": 0.12, "rec_best": 0.03, "f1_derived": "0.0465*", "mcc_best": "0.05",
            "adp_best": 0.50,
        },
    ],
}

ORTHRUS_ANO_GROUP_B_REF = {
    "THEIA_E3": {
        "method": "ORTHRUS-ano‡",
        "source": "Jiang et al. (USENIX Sec'25, ORTHRUS Table 1; full-corpus W2V + test K-Means)",
        "tp": 8, "fp": 0, "prec": 1.00, "mcc": 0.26,
    },
    "THEIA_E5": {
        "method": "ORTHRUS-ano‡",
        "source": "Jiang et al. (USENIX Sec'25, ORTHRUS Table 1; full-corpus W2V + test K-Means)",
        "tp": 2, "fp": 0, "prec": 1.00, "mcc": 0.17,
    },
}


def finite_or_none(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def finite_or_zero(v: Any) -> float:
    if v is None:
        return 0.0
    f = float(v)
    return f if math.isfinite(f) else 0.0


def safe_f1(tp: int, fp: int, fn: int) -> float | None:
    denom = 2 * tp + fp + fn
    return None if denom == 0 else float(2 * tp / denom)


def agg_ddof1(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [finite_or_zero(r.get(k)) for r in rows]
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": vals,
        }
    return out


def pick_best_seed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        rows,
        key=lambda r: (
            finite_or_zero(r.get("mcc")),
            finite_or_zero(r.get("f1")),
            finite_or_zero(r.get("adp")),
            -int(r.get("seed", 0)),
        ),
    )


def load_frozen_detector_kwargs(alpha: float = 1.00) -> dict[str, Any]:
    spec_doc = json.loads(FORMAL_SPEC_PATH.read_text(encoding="utf-8"))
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
        "peak_anchor_alpha": float(alpha),
        "random_state": int(h["random_state"]),
    }


def compute_adp_label_free(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tie_rank: np.ndarray,
    tier: np.ndarray | None = None,
) -> float:
    """Strictly label-free trapezoidal ADP with deterministic tie_rank ascending tie-break.

    Primary key: -tier (when stratified), Secondary: -scores, Tertiary: +tie_rank (node_uuid rank).
    ZERO y_true peeking!
    """
    n = len(node_ids)
    assert len(scores) == n and len(y_true) == n and len(tie_rank) == n
    if tier is not None:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64), -tier.astype(np.int64)))
    else:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64)))

    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in node2attacks.values() for a in aset})
    assert total_attacks > 0

    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    prec_arr = tp_cum / np.arange(1, n + 1, dtype=np.float64)

    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    atk_node_set = set(node2attacks.keys())
    cur_pct = 0.0
    prev_i = 0
    for i in np.flatnonzero(sorted_labels).tolist():
        nid = int(sorted_nodes[i])
        if nid in atk_node_set:
            if cur_pct > 0.0 and i > prev_i:
                det_pct[prev_i:i] = cur_pct
            detected_attacks.update(node2attacks[nid])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            prev_i = i
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                prev_i = n
                break
    if cur_pct > 0.0 and prev_i < n:
        det_pct[prev_i:] = cur_pct

    prec_all = np.empty(n + 1, dtype=np.float64)
    pct_all = np.empty(n + 1, dtype=np.float64)
    prec_all[0] = 0.0
    pct_all[0] = 0.0
    prec_all[1:] = prec_arr
    pct_all[1:] = det_pct

    p_order = np.argsort(prec_all, kind="mergesort")
    p_sorted = prec_all[p_order]
    y_sorted = pct_all[p_order]
    change = np.empty(len(p_sorted), dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    seg_starts = np.nonzero(change)[0]
    unique_precisions = p_sorted[seg_starts]
    max_pcts = np.maximum.reduceat(y_sorted, seg_starts)
    return float(np.trapz(max_pcts, unique_precisions) / 100.0)


def load_dataset_context(dataset: str) -> dict[str, Any]:
    t0 = perf_counter()
    cache_dir = P21_ROOT / "features_cache" / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    meta_dir = META_DIRS[dataset]

    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with (meta_dir / "node_id_to_uuid.pkl").open("rb") as fh:
        nid2uuid = pickle.load(fh)
    with (meta_dir / "ground_truth_nodes.pkl").open("rb") as fh:
        gt_raw = pickle.load(fh)
    with (meta_dir / "attack_to_nodes.pkl").open("rb") as fh:
        atk_raw = pickle.load(fh)

    gt_nodes = {int(x) for x in (gt_raw.keys() if isinstance(gt_raw, dict) else gt_raw)}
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

    # Canonical node_uuid ascending rank for deterministic label-free tie-breaking
    test_uuids = np.array([str(nid2uuid[int(nid)]) for nid in test_uniq], dtype=object)
    uuid_order = np.argsort(test_uuids.astype(str))
    uuid_rank = np.empty(test_uniq.size, dtype=np.int64)
    uuid_rank[uuid_order] = np.arange(test_uniq.size, dtype=np.int64)
    uuid_rank_rev = (test_uniq.size - 1) - uuid_rank

    # Build node2attacks strictly restricted to GT nodes present in TEST
    test_node_set = set(test_uniq.tolist())
    node2attacks: dict[int, set[int]] = defaultdict(set)
    for aid, aname in enumerate(sorted(atk_raw.keys())):
        anodes = atk_raw[aname]
        if isinstance(anodes, dict):
            anodes = anodes.get("nids", anodes.keys())
        for n in anodes:
            ni = int(n)
            if ni in gt_nodes and ni in test_node_set:
                node2attacks[ni].add(aid)

    expected_nodes = 699295 if dataset == "THEIA_E3" else 747452
    expected_gt = 118 if dataset == "THEIA_E3" else 69
    expected_atk = 2 if dataset == "THEIA_E3" else 1
    assert test_uniq.size == expected_nodes, f"{dataset} nodes {test_uniq.size} != {expected_nodes}"
    assert int(test_y_true.sum()) == expected_gt, f"{dataset} GT {test_y_true.sum()} != {expected_gt}"
    assert len({a for s in node2attacks.values() for a in s}) == expected_atk

    print(
        f"[{dataset}] Loaded in {perf_counter() - t0:.2f}s | TEST nodes={test_uniq.size:,}, "
        f"GT={int(test_y_true.sum())}, Attacks={expected_atk}",
        flush=True,
    )
    return {
        "dataset": dataset,
        "node_types": node_types,
        "gt_nodes": gt_nodes,
        "gt_arr": gt_arr,
        "node2attacks": dict(node2attacks),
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
        "uuid_rank": uuid_rank,
        "uuid_rank_rev": uuid_rank_rev,
    }


def load_loss_type_arrays(run_dir: Path, ds: dict[str, Any]) -> dict[str, np.ndarray]:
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


def make_detector(ds: dict[str, Any], det_kwargs: dict[str, Any]) -> CoAnomalyDetector:
    d = CoAnomalyDetector(**det_kwargs)
    d.train_template_counts_ = ds["train_template_counts"]
    d.train_events_count_ = ds["train_events_count"]
    d.train_fitted_ = True
    return d


def compute_val_asym_node_max(
    det: CoAnomalyDetector,
    src: np.ndarray,
    dst: np.ndarray,
    scores: np.ndarray,
    uniq_nodes: np.ndarray,
    node_types: np.ndarray,
    node_tpls: Any,
) -> tuple[np.ndarray, np.ndarray]:
    val_gamma, _ = det.compute_node_gamma_and_train_counts(uniq_nodes, node_types, node_tpls)
    g_src, g_dst = det._map_per_node_to_endpoints(src, dst, uniq_nodes, val_gamma)
    agg = aggregate_attributed_node_scores(
        src, dst, scores, g_src, g_dst, topk=det.topk, decay_positive_only=det.decay_positive_only
    )
    return agg["node_ids"], agg["node_max"]


def tail_stats(arr: np.ndarray) -> dict[str, float]:
    s = np.sort(arr)[::-1]
    t1 = float(s[0]) if len(s) >= 1 else 0.0
    t2 = float(s[1]) if len(s) >= 2 else t1
    t3 = float(s[2]) if len(s) >= 3 else t2
    t5 = float(s[4]) if len(s) >= 5 else t3
    return {
        "val_max": t1,
        "val_top2": t2,
        "val_top3": t3,
        "val_top5": t5,
        "val_p999": float(np.quantile(arr, 0.999)),
        "val_p9999": float(np.quantile(arr, 0.9999)),
        "val_max_over_top2": float(t1 / t2) if t2 > 0 else float("inf"),
    }


def eval_co_anomaly_full(
    ds: dict[str, Any],
    scores: dict[str, np.ndarray],
    det_kwargs: dict[str, Any],
    *,
    decision_override: str | None = None,
    stratified_adp: bool = True,
    return_details: bool = False,
) -> dict[str, Any]:
    """Run VAL 50/50 holdout + Full VAL->TEST via CoAnomalyDetector + strict node_uuid ADP."""
    # 1. VAL 50/50 holdout
    det50 = make_detector(ds, det_kwargs)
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
    det = make_detector(ds, det_kwargs)
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], scores["val_lt"],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
    )
    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], scores["test_lt"],
        ds["node_types"], ds["test_tpls"],
        return_subgraph_details=return_details,
        split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
    )
    assert np.array_equal(out_test["node_ids"], ds["test_uniq"])
    dkey = decision_override if decision_override is not None else out_test["primary_decision_key"]
    dec = out_test["decisions"][dkey]
    y_hat = dec["y_hat"]
    node_scores = out_test["node_scores"]
    m = compute_classification_metrics(ds["test_y_true"], y_hat, node_scores)

    tier = y_hat if stratified_adp else None
    adp_uuid = compute_adp_label_free(
        ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=tier
    )
    adp_uuid_rev = compute_adp_label_free(
        ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank_rev"], tier=tier
    )
    adp_nid = compute_adp_label_free(
        ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], ds["test_uniq"], tier=tier
    )
    adp_raw_uuid = compute_adp_label_free(
        ds["test_uniq"], node_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=None
    )

    n_subg = dec.get("n_alerted_subgraphs")
    res: dict[str, Any] = {
        "decision_key": dkey,
        "val_50_50_fp": val50_fp,
        "val_50_50_fp_subgraphs": int(dec50["n_alerted_subgraphs"]) if dec50.get("n_alerted_subgraphs") is not None else None,
        "tp": int(m["tp"]),
        "fp": int(m["fp"]),
        "tn": int(m["tn"]),
        "fn": int(m["fn"]),
        "precision": finite_or_none(m["precision"]),
        "recall": finite_or_none(m["recall"]),
        "f1": finite_or_none(m["f1"]),
        "mcc": finite_or_none(m["mcc"]),
        "auroc": finite_or_none(m["auroc"]),
        "auprc": finite_or_none(m["auprc"]),
        "adp": adp_uuid,
        "adp_uuid_rev": adp_uuid_rev,
        "adp_node_id": adp_nid,
        "adp_raw_uuid": adp_raw_uuid,
        "alert_subgraphs": int(n_subg) if n_subg is not None else None,
        "n_qualifying_subgraphs": int(out_test["subgraph_stats"]["n_qualifying_subgraphs"]),
        "tau_ev": round(float(val_sum["tau_ev"]), 6),
        "val_max_node_asym": round(float(val_sum["val_max_node_asym"]), 6),
        "val_max_node_raw": round(float(val_sum["val_max_node_raw"]), 6),
    }
    if return_details:
        res["_out_test"] = out_test
        res["_det"] = det
        res["_det50"] = det50
        res["_out_v2"] = out_v2
    return res


def eval_vanilla_node_level(ds: dict[str, Any], scores: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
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

    adp_unstrat = compute_adp_label_free(
        ds["test_uniq"], test_agg["node_max"], ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=None
    )

    out: dict[str, dict[str, Any]] = {}
    for rule_name, y_hat, v50_fp in (
        ("VMax+KM", km_res["y_hat"], val50_km_fp),
        ("VMaxOnly", y_hat_vmo, val50_vmo_fp),
    ):
        m = compute_classification_metrics(ds["test_y_true"], y_hat, test_agg["node_max"])
        adp_strat = compute_adp_label_free(
            ds["test_uniq"], test_agg["node_max"], ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=y_hat
        )
        out[rule_name] = {
            "decision_key": rule_name,
            "val_50_50_fp": v50_fp,
            "val_50_50_fp_subgraphs": None,
            "tp": int(m["tp"]),
            "fp": int(m["fp"]),
            "tn": int(m["tn"]),
            "fn": int(m["fn"]),
            "precision": finite_or_none(m["precision"]),
            "recall": finite_or_none(m["recall"]),
            "f1": finite_or_none(m["f1"]),
            "mcc": finite_or_none(m["mcc"]),
            "auroc": finite_or_none(m["auroc"]),
            "auprc": finite_or_none(m["auprc"]),
            "adp": adp_unstrat,
            "adp_stratified": adp_strat,
            "alert_subgraphs": None,
            "val_max": round(val_max, 6),
        }
    return out


def gate_subgraphs_custom(
    subgraphs: list[dict[str, Any]],
    node_ids: np.ndarray,
    asym_max: np.ndarray,
    tau_high: float | None,
    val_max_sg_e: float,
    mode: str,
) -> tuple[np.ndarray, int]:
    n_nodes = len(node_ids)
    max_id = int(node_ids[-1]) if n_nodes > 0 else 0
    dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
    dense_pos[node_ids] = np.arange(n_nodes, dtype=np.int64)

    y_hat = np.zeros(n_nodes, dtype=np.int8)
    n_alert_sg = 0
    for sg in subgraphs:
        act_arr = np.asarray(sg["active_nodes"], dtype=np.int64)
        pos = dense_pos[act_arr]
        if mode == "subgraph_vmax_only":
            alert = float(sg["energy"]) > val_max_sg_e
        else:
            assert tau_high is not None
            sg_peak = float(np.max(asym_max[pos])) if pos.size > 0 else float("-inf")
            alert = sg_peak > tau_high
        if alert:
            n_alert_sg += 1
            y_hat[pos] = 1
    return y_hat, n_alert_sg


def run_gating_variants_on_cached_detect(
    ds: dict[str, Any],
    scores: dict[str, np.ndarray],
    det_kwargs: dict[str, Any],
    variants: list[tuple[str, str, str | None, float]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run CoAnomalyDetector once (VAL50 + Full VAL->TEST) and evaluate multiple gating thresholds."""
    det50 = make_detector(ds, det_kwargs)
    v1_sum = det50.fit_val(
        ds["v1_src"], ds["v1_dst"], ds["v1_t"], scores["v1_lt"],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
    )
    _, v1_asym_nmax = compute_val_asym_node_max(
        det50, ds["v1_src"], ds["v1_dst"], scores["v1_lt"], ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
    )
    v1_tail = tail_stats(v1_asym_nmax)
    out_v2 = det50.detect(
        ds["v2_src"], ds["v2_dst"], ds["v2_t"], scores["v2_lt"],
        ds["node_types"], ds["val_tpls"],
        return_subgraph_details=True,
        split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
    )
    v2_sgs = out_v2["subgraphs"]
    v2_asym_nmax = out_v2["node_asym_max"]
    v2_nids = out_v2["node_ids"]

    det = make_detector(ds, det_kwargs)
    val_sum = det.fit_val(
        ds["val_src"], ds["val_dst"], ds["val_t"], scores["val_lt"],
        ds["node_types"], ds["val_tpls"],
        split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
    )
    _, val_asym_nmax = compute_val_asym_node_max(
        det, ds["val_src"], ds["val_dst"], scores["val_lt"], ds["val_uniq"], ds["node_types"], ds["val_tpls"]
    )
    val_tail = tail_stats(val_asym_nmax)
    out_test = det.detect(
        ds["test_src"], ds["test_dst"], ds["test_t"], scores["test_lt"],
        ds["node_types"], ds["test_tpls"],
        return_subgraph_details=True,
        split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
    )
    assert np.array_equal(out_test["node_ids"], ds["test_uniq"])
    test_sgs = out_test["subgraphs"]
    test_asym_nmax = out_test["node_asym_max"]
    test_node_scores = out_test["node_scores"]

    # Subgraph tail diagnostics
    max_id = int(ds["test_uniq"][-1])
    dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
    dense_pos[ds["test_uniq"]] = np.arange(ds["test_uniq"].size, dtype=np.int64)
    gt_nodes = ds["gt_nodes"]

    gt_sg_peaks = []
    gt_captured_set: set[int] = set()
    benign_sg_peaks = []
    for sg in test_sgs:
        act = [int(x) for x in sg["active_nodes"]]
        pos = dense_pos[np.asarray(act, dtype=np.int64)]
        pk = float(np.max(test_asym_nmax[pos])) if pos.size > 0 else float("-inf")
        gt_in_sg = [n for n in act if n in gt_nodes]
        if gt_in_sg:
            gt_sg_peaks.append(pk)
            gt_captured_set.update(gt_in_sg)
        else:
            benign_sg_peaks.append(pk)

    gt_mask = ds["test_y_true"] == 1
    max_gt_asym = float(np.max(test_asym_nmax[gt_mask])) if np.any(gt_mask) else 0.0
    best_gt_sg_peak = max(gt_sg_peaks) if gt_sg_peaks else None
    best_benign_sg_peak = max(benign_sg_peaks) if benign_sg_peaks else None

    diag = {
        **val_tail,
        "tau_ev": float(val_sum["tau_ev"]),
        "val_max_sg_energy": float(det.val_max_subgraph_energy_),
        "n_qualifying_subgraphs": len(test_sgs),
        "n_gt_candidate_subgraphs": len(gt_sg_peaks),
        "n_gt_captured_in_subgraphs": len(gt_captured_set),
        "best_gt_subgraph_peak": best_gt_sg_peak,
        "best_gt_subgraph_peak_over_val_max": (best_gt_sg_peak / val_tail["val_max"]) if (best_gt_sg_peak is not None and val_tail["val_max"] > 0) else None,
        "best_benign_subgraph_peak": best_benign_sg_peak,
        "best_benign_subgraph_peak_over_val_max": (best_benign_sg_peak / val_tail["val_max"]) if (best_benign_sg_peak is not None and val_tail["val_max"] > 0) else None,
        "max_gt_asym": max_gt_asym,
        "max_gt_asym_over_val_max": max_gt_asym / val_tail["val_max"] if val_tail["val_max"] > 0 else None,
    }

    # Also compute Subgraph+KM(raw) from CoAnomalyDetector(subgraph_gating_mode="kmeans") if requested
    results: dict[str, dict[str, Any]] = {}
    for vkey, mode, anchor_key, alpha in variants:
        if mode == "subgraph_kmeans":
            km_kw = dict(det_kwargs, subgraph_gating_mode="kmeans")
            res_km = eval_co_anomaly_full(ds, scores, km_kw, decision_override="Subgraph_VMax+KM", stratified_adp=True)
            results[vkey] = res_km
            continue

        if mode == "subgraph_vmax_only":
            tau_v1 = None
            tau_full = None
        else:
            assert anchor_key is not None
            tau_v1 = float(alpha * v1_tail[anchor_key])
            tau_full = float(alpha * val_tail[anchor_key])

        y50, n50_sg = gate_subgraphs_custom(
            v2_sgs, v2_nids, v2_asym_nmax, tau_v1, float(det50.val_max_subgraph_energy_), mode
        )
        y_hat, n_alert_sg = gate_subgraphs_custom(
            test_sgs, ds["test_uniq"], test_asym_nmax, tau_full, float(det.val_max_subgraph_energy_), mode
        )
        m = compute_classification_metrics(ds["test_y_true"], y_hat, test_node_scores)
        adp_uuid = compute_adp_label_free(
            ds["test_uniq"], test_node_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=y_hat
        )
        adp_uuid_rev = compute_adp_label_free(
            ds["test_uniq"], test_node_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank_rev"], tier=y_hat
        )
        adp_nid = compute_adp_label_free(
            ds["test_uniq"], test_node_scores, ds["test_y_true"], ds["node2attacks"], ds["test_uniq"], tier=y_hat
        )
        results[vkey] = {
            "tau_high": tau_full,
            "val_50_50_fp": int(np.sum(y50)),
            "val_50_50_fp_subgraphs": int(n50_sg),
            "tp": int(m["tp"]),
            "fp": int(m["fp"]),
            "tn": int(m["tn"]),
            "fn": int(m["fn"]),
            "precision": finite_or_none(m["precision"]),
            "recall": finite_or_none(m["recall"]),
            "f1": finite_or_none(m["f1"]),
            "mcc": finite_or_none(m["mcc"]),
            "auroc": finite_or_none(m["auroc"]),
            "auprc": finite_or_none(m["auprc"]),
            "adp": adp_uuid,
            "adp_uuid_rev": adp_uuid_rev,
            "adp_node_id": adp_nid,
            "alert_subgraphs": int(n_alert_sg),
            "n_qualifying_subgraphs": len(test_sgs),
        }
    return results, diag


def main() -> None:
    t_all = perf_counter()
    print("=== Plan A (alpha = 1.00 x val_max) Pure-CPU Read-Only Master Recomputation ===", flush=True)

    contexts = {ds: load_dataset_context(ds) for ds in DATASETS}
    kw_a100 = load_frozen_detector_kwargs(alpha=1.00)
    kw_a105 = load_frozen_detector_kwargs(alpha=1.05)

    final_unified = json.loads(FINAL_UNIFIED_JSON.read_text(encoding="utf-8"))
    table2_bench = json.loads(TABLE2_BENCH_PATH.read_text(encoding="utf-8"))
    local_3seed = json.loads(LOCAL_3SEED_JSON.read_text(encoding="utf-8"))
    route2_archived = json.loads(ROUTE2_PROBE_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # TASK 1A: Table 1 (MSTC-PIDS 3-Seed Recompute at alpha=1.00 / 1.05 / val_top2 + Full Group A/B)
    # =========================================================================
    print("\n--- [Task 1A] Recomputing MSTC-PIDS 3-Seed (alpha sweep + val_top2) with strict node_uuid ADP ---", flush=True)
    alpha_sweep_vals = [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15]
    mstc_3seed_variants = [
        (f"alpha_{a:.2f}", "peak_anchor", "val_max", a) for a in alpha_sweep_vals
    ] + [
        ("val_top2_1.00", "peak_anchor", "val_top2", 1.00),
        ("val_top2_1.05", "peak_anchor", "val_top2", 1.05),
        ("subgraph_vmax_only", "subgraph_vmax_only", None, 1.00),
    ]

    mstc_3seed_recomputed: dict[str, Any] = {}
    adp_tiebreak_audit: list[dict[str, Any]] = []

    for ds_name in DATASETS:
        ds = contexts[ds_name]
        per_variant_seeds: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in mstc_3seed_variants}
        seed_diags: dict[int, Any] = {}
        for seed in SEEDS:
            rdir = MSTC_3SEED_DIRS[ds_name][seed]
            scores = load_loss_type_arrays(rdir, ds)
            vres, diag = run_gating_variants_on_cached_detect(ds, scores, kw_a100, mstc_3seed_variants)
            seed_diags[seed] = diag
            for vkey, vdata in vres.items():
                rec = {"seed": seed, **vdata}
                per_variant_seeds[vkey].append(rec)
                if vkey in ("alpha_1.00", "alpha_1.05", "val_top2_1.00", "val_top2_1.05"):
                    adp_tiebreak_audit.append({
                        "dataset": ds_name,
                        "variant": vkey,
                        "seed": seed,
                        "adp_uuid": vdata["adp"],
                        "adp_uuid_rev": vdata["adp_uuid_rev"],
                        "adp_node_id": vdata["adp_node_id"],
                        "diff_uuid_vs_nid": abs(vdata["adp"] - vdata["adp_node_id"]),
                        "diff_uuid_vs_rev": abs(vdata["adp"] - vdata["adp_uuid_rev"]),
                    })

        agg_map: dict[str, Any] = {}
        for vkey, srows in per_variant_seeds.items():
            agg = agg_ddof1(srows, ["tp", "fp", "precision", "recall", "f1", "mcc", "auroc", "auprc", "adp", "val_50_50_fp"])
            best = pick_best_seed(srows)
            agg_map[vkey] = {
                "per_seed": srows,
                "aggregate": agg,
                "best_seed": best,
            }
        mstc_3seed_recomputed[ds_name] = {
            "seed_tail_diagnostics": seed_diags,
            "variants": agg_map,
        }

    # Verify exact prompt targets for alpha=1.00
    e3_a100 = mstc_3seed_recomputed["THEIA_E3"]["variants"]["alpha_1.00"]
    e5_a100 = mstc_3seed_recomputed["THEIA_E5"]["variants"]["alpha_1.00"]
    assert abs(e3_a100["aggregate"]["mcc"]["mean"] - 0.2301) < 1e-4, e3_a100["aggregate"]["mcc"]
    assert abs(e3_a100["aggregate"]["mcc"]["std"] - 0.1998) < 1e-4, e3_a100["aggregate"]["mcc"]
    assert e3_a100["best_seed"]["seed"] == 2 and e3_a100["best_seed"]["tp"] == 17 and e3_a100["best_seed"]["fp"] == 2
    assert e3_a100["per_seed"][0]["tp"] == 18 and e3_a100["per_seed"][0]["fp"] == 7
    assert e3_a100["aggregate"]["val_50_50_fp"]["mean"] == 0.0 and e3_a100["aggregate"]["val_50_50_fp"]["std"] == 0.0
    assert abs(e5_a100["aggregate"]["mcc"]["mean"] - 0.0802) < 1e-4, e5_a100["aggregate"]["mcc"]
    assert abs(e5_a100["aggregate"]["mcc"]["std"] - 0.1390) < 1e-4, e5_a100["aggregate"]["mcc"]
    assert e5_a100["best_seed"]["seed"] == 0 and e5_a100["best_seed"]["tp"] == 4 and e5_a100["best_seed"]["fp"] == 0
    assert e5_a100["aggregate"]["val_50_50_fp"]["mean"] == 0.0 and e5_a100["aggregate"]["val_50_50_fp"]["std"] == 0.0
    print("[VERIFY PASS] Table 1 MSTC-PIDS (alpha=1.00) 3-seed targets 100% matched on E3 & E5!", flush=True)

    # Assemble Table 1 structured object
    table1_data: dict[str, Any] = {}
    for ds_name in DATASETS:
        fu_ds = final_unified["datasets"][ds_name]
        table1_data[ds_name] = {
            "group_a_literature_pidsmaker": PIDSMAKER_GROUP_A_REFS[ds_name],
            "group_a_local_3seed": {
                "Native_ORTHRUS (VMO)": fu_ds["Native_ORTHRUS (VMO)"],
                "VELOX": fu_ds["VELOX"],
                "MSTC-PIDS (Ours, alpha=1.00)": mstc_3seed_recomputed[ds_name]["variants"]["alpha_1.00"],
                "MSTC-PIDS (Ref, alpha=1.05)": mstc_3seed_recomputed[ds_name]["variants"]["alpha_1.05"],
                "MSTC-PIDS (Ref, val_top2 alpha=1.00)": mstc_3seed_recomputed[ds_name]["variants"]["val_top2_1.00"],
                "MSTC-PIDS (Ref, val_top2 alpha=1.05)": mstc_3seed_recomputed[ds_name]["variants"]["val_top2_1.05"],
            },
            "group_b_cross_paradigm_or_non_zero_leak": {
                "ORTHRUS-ano (Paper)": ORTHRUS_ANO_GROUP_B_REF[ds_name],
                "ProvFusion (Native FP32, train_only)": fu_ds["ProvFusion"],
            },
        }

    # =========================================================================
    # TASK 1B: Table 2 (Same-Hardware Single RTX 4090 Efficiency & VRAM — Unified Standardized Spec)
    # =========================================================================
    print("\n--- [Task 1B] Reconciling Table 2 Single RTX 4090 Efficiency & VRAM ---", flush=True)
    table2_data: dict[str, Any] = {}
    for ds_name in DATASETS:
        eff_fu = final_unified["efficiency"][ds_name]
        mb = table2_bench["models"]["mstc_ours"][ds_name]
        vmo_seeds = local_3seed["methods"]["Native_ORTHRUS_VMO"][ds_name]["seeds"]
        vmo_train_resv_max = max(float(s["efficiency"].get("peak_vram_train_resv_mib", 0.0)) for s in vmo_seeds)
        vmo_infer_resv_max = max(float(s["efficiency"].get("peak_vram_infer_resv_mib", 0.0)) for s in vmo_seeds)

        mstc_12ep_train_pure_sec = 12.0 * float(mb["train_sec_per_epoch"])
        mstc_12ep_train_val_sec = 12.0 * (float(mb["train_sec_per_epoch"]) + float(mb["val_sec_per_epoch"]))
        mstc_infer_sec = float(mb["infer_sec"])
        mstc_infer_ev_s = float(mb["infer_ev_s"])
        mstc_train_alloc = float(mb["peak_vram_train_allocated_mib"])
        mstc_train_resv = float(mb["peak_vram_train_reserved_mib"])
        mstc_eval_alloc = float(mb["peak_vram_infer_allocated_mib"])
        mstc_eval_resv = float(mb["peak_vram_infer_reserved_mib"])

        vmo = eff_fu["Native_ORTHRUS (VMO)"]
        velox = eff_fu["VELOX"]
        pf = eff_fu["ProvFusion"]

        ratios = {
            # Speedups (MSTC vs baseline)
            "infer_speedup_mstc_vs_vmo": mstc_infer_ev_s / float(vmo["infer_ev_s_mean"]),
            "infer_time_ratio_vmo_over_mstc": float(vmo["infer_sec_mean"]) / mstc_infer_sec,
            "infer_speedup_mstc_vs_provfusion_raw": mstc_infer_ev_s / float(pf["infer_ev_s_raw_mean"]),
            "infer_time_ratio_provfusion_over_mstc": float(pf["infer_sec_mean"]) / mstc_infer_sec,
            "infer_speedup_mstc_vs_velox_wall": mstc_infer_ev_s / float(velox["infer_ev_s_wall_mean"]),
            "infer_time_ratio_velox_wall_over_mstc": float(velox["infer_wall_sec_mean"]) / mstc_infer_sec,
            # VRAM compression (baseline / MSTC)
            "vram_alloc_compression_provfusion_vs_mstc_train": float(pf["peak_vram_overall_alloc_mib"]) / mstc_train_alloc,
            "vram_alloc_compression_provfusion_vs_mstc_eval": float(pf["peak_vram_overall_alloc_mib"]) / mstc_eval_alloc,
            "vram_resv_compression_provfusion_vs_mstc_train": float(pf["peak_vram_overall_resv_mib"]) / mstc_train_resv,
            "vram_resv_compression_provfusion_vs_mstc_eval": float(pf["peak_vram_overall_resv_mib"]) / mstc_eval_resv,
            "vram_alloc_compression_vmo_vs_mstc_train": float(vmo["peak_vram_train_alloc_mib"]) / mstc_train_alloc,
            "vram_alloc_compression_vmo_vs_mstc_eval": float(vmo["peak_vram_infer_alloc_mib"]) / mstc_eval_alloc,
            "vram_alloc_compression_velox_vs_mstc_train": float(velox["peak_vram_train_alloc_mib"]) / mstc_train_alloc,
            "vram_alloc_compression_velox_vs_mstc_eval": float(velox["peak_vram_infer_alloc_mib"]) / mstc_eval_alloc,
        }

        table2_data[ds_name] = {
            "systems": {
                "Native_ORTHRUS (VMO)": {
                    "epochs": 6,
                    "train_sec": float(vmo["train_sec_mean"]),
                    "infer_sec": float(vmo["infer_sec_mean"]),
                    "infer_ev_s": float(vmo["infer_ev_s_mean"]),
                    "train_alloc_mib": float(vmo["peak_vram_train_alloc_mib"]),
                    "eval_alloc_mib": float(vmo["peak_vram_infer_alloc_mib"]),
                    "train_resv_mib": vmo_train_resv_max if vmo_train_resv_max > 0 else None,
                    "eval_resv_mib": vmo_infer_resv_max if vmo_infer_resv_max > 0 else None,
                    "host_rss_gib": None,
                    "source": "local_3seed_metrics.json (3-seed mean, isolated eval)",
                },
                "VELOX": {
                    "epochs": None,
                    "train_sec": float(velox["train_sec_mean"]),
                    "infer_compute_sec": float(velox["infer_compute_sec_mean"]),
                    "infer_wall_sec": float(velox["infer_wall_sec_mean"]),
                    "infer_ev_s_compute": float(velox["infer_ev_s_compute_mean"]),
                    "infer_ev_s_wall": float(velox["infer_ev_s_wall_mean"]),
                    "train_alloc_mib": float(velox["peak_vram_train_alloc_mib"]),
                    "eval_alloc_mib": float(velox["peak_vram_infer_alloc_mib"]),
                    "train_resv_mib": None,
                    "eval_resv_mib": None,
                    "host_rss_gib": velox.get("peak_host_rss_gib_max"),
                    "source": "final_unified_comparison.json (3-seed isolated single RTX 4090)",
                },
                "MSTC-PIDS (Ours, Standardized Subprocess)": {
                    "epochs": 12,
                    "train_sec_per_epoch": float(mb["train_sec_per_epoch"]),
                    "val_sec_per_epoch": float(mb["val_sec_per_epoch"]),
                    "train_sec_12ep_pure": mstc_12ep_train_pure_sec,
                    "train_sec_12ep_with_val": mstc_12ep_train_val_sec,
                    "train_ev_s": float(mb["train_ev_s"]),
                    "infer_sec": mstc_infer_sec,
                    "infer_ev_s": mstc_infer_ev_s,
                    "train_alloc_mib": mstc_train_alloc,
                    "train_resv_mib": mstc_train_resv,
                    "eval_alloc_mib": mstc_eval_alloc,
                    "eval_resv_mib": mstc_eval_resv,
                    "host_rss_gib": None,
                    "source": "table2_standardized_benchmark.json (isolated subprocess, GPU 0 exclusive, core_mask 0-7,16-23, bs=2048)",
                },
                "ProvFusion (Native FP32)": {
                    "epochs": None,
                    "train_sec": float(pf["train_sec_total_mean"]),
                    "mae_train_sec": float(pf["mae_train_sec_mean"]),
                    "lp_train_sec": float(pf["lp_train_sec_mean"]),
                    "infer_sec": float(pf["infer_sec_mean"]),
                    "infer_ev_s_raw": float(pf["infer_ev_s_raw_mean"]),
                    "infer_ev_s_dgl": float(pf["infer_ev_s_dgl_mean"]),
                    "train_alloc_mib": float(pf["peak_vram_overall_alloc_mib"]),
                    "eval_alloc_mib": float(pf["peak_vram_overall_alloc_mib"]),
                    "overall_resv_mib": float(pf["peak_vram_overall_resv_mib"]),
                    "host_rss_gib": pf.get("peak_host_rss_gib_max"),
                    "source": "final_unified_comparison.json (3-seed native FP32 single RTX 4090)",
                },
            },
            "ratios": ratios,
        }

    # =========================================================================
    # TASK 2A: Table 3 (Module Ablation — Progressive Ladder + Leave-One-Out, alpha=1.00 vs 1.05)
    # =========================================================================
    print("\n--- [Task 2A] Recomputing Table 3 (Module Ablation) at alpha=1.00 vs 1.05 ---", flush=True)
    table3_data: dict[str, Any] = {}
    for ds_name in DATASETS:
        ds = contexts[ds_name]
        p21_scores = load_loss_type_arrays(P21_ROOT / ds_name / "seed0-12epoch-20261122", ds)
        van_scores = load_loss_type_arrays(FINAL_ARTIFACT_ROOT / "backbone_mstc_vanilla" / ds_name / "seed0-12epoch", ds)
        wo_nc_scores = load_loss_type_arrays(FINAL_ARTIFACT_ROOT / "ablation_wo_norm_colddrop" / ds_name / "seed0-12epoch", ds)
        wo_sh_scores = load_loss_type_arrays(FINAL_ARTIFACT_ROOT / "ablation_wo_semhead" / ds_name / "seed0-12epoch", ds)

        # Progressive additive ladder
        van_node = eval_vanilla_node_level(ds, van_scores)
        # + Innovation 1 (Semantic Norm + Cold-Drop + SemHead) evaluated at raw node level (no AsymAttr, no CoSubgraph)
        p21_raw_node = eval_vanilla_node_level(ds, p21_scores)
        # + Innovation 2 (+ AsymAttr, still node-level, no CoSubgraph)
        kw_no_cosub = dict(kw_a100, use_asym_attr=True, use_co_subgraph=False)
        p21_asym_vmo = eval_co_anomaly_full(ds, p21_scores, kw_no_cosub, decision_override="VMaxOnly", stratified_adp=False)
        p21_asym_km = eval_co_anomaly_full(ds, p21_scores, kw_no_cosub, decision_override="VMax+KM", stratified_adp=False)
        # + Innovation 3a (+ CoSubgraph Hub-Isolated Tight-Bridge, without Peak Anchor gating -> Subgraph_VMaxOnly)
        p21_sg_vmo = eval_co_anomaly_full(ds, p21_scores, kw_a100, decision_override="Subgraph_VMaxOnly", stratified_adp=True)
        # + Innovation 3b (Full Framework at alpha=1.00 and alpha=1.05)
        full_100 = eval_co_anomaly_full(ds, p21_scores, kw_a100, stratified_adp=True)
        full_105 = eval_co_anomaly_full(ds, p21_scores, kw_a105, stratified_adp=True)

        # Leave-one-out variants at alpha=1.00 and alpha=1.05
        wo_nc_vars, wo_nc_diag = run_gating_variants_on_cached_detect(
            ds, wo_nc_scores, kw_a100, [("a100", "peak_anchor", "val_max", 1.00), ("a105", "peak_anchor", "val_max", 1.05)]
        )
        wo_nc_100, wo_nc_105 = wo_nc_vars["a100"], wo_nc_vars["a105"]

        wo_sh_vars, wo_sh_diag = run_gating_variants_on_cached_detect(
            ds, wo_sh_scores, kw_a100, [("a100", "peak_anchor", "val_max", 1.00), ("a105", "peak_anchor", "val_max", 1.05)]
        )
        wo_sh_100, wo_sh_105 = wo_sh_vars["a100"], wo_sh_vars["a105"]

        kw_wo_asym_100 = dict(kw_a100, use_asym_attr=False, subgraph_gating_mode="peak_anchor_raw", peak_anchor_alpha=1.00)
        kw_wo_asym_105 = dict(kw_a105, use_asym_attr=False, subgraph_gating_mode="peak_anchor_raw", peak_anchor_alpha=1.05)
        wo_asym_100 = eval_co_anomaly_full(ds, p21_scores, kw_wo_asym_100, stratified_adp=True)
        wo_asym_105 = eval_co_anomaly_full(ds, p21_scores, kw_wo_asym_105, stratified_adp=True)

        # w/o CoSubgraph (node-level VMaxOnly on AsymAttr — note stratified vs unstratified ADP)
        wo_cosub = p21_asym_vmo

        table3_data[ds_name] = {
            "progressive_ladder": [
                {"step": "0a", "variant": "Vanilla MSTC (VMax+KM)", "rule": "VMax+KM", "metrics": van_node["VMax+KM"]},
                {"step": "0b", "variant": "Vanilla MSTC (VMaxOnly)", "rule": "VMaxOnly", "metrics": van_node["VMaxOnly"]},
                {"step": "1a", "variant": "+ I1: SemNorm + Cold-Drop + SemHead (VMax+KM)", "rule": "VMax+KM (raw)", "metrics": p21_raw_node["VMax+KM"]},
                {"step": "1b", "variant": "+ I1: SemNorm + Cold-Drop + SemHead (VMaxOnly)", "rule": "VMaxOnly (raw)", "metrics": p21_raw_node["VMaxOnly"]},
                {"step": "2a", "variant": "+ I1 + I2: + AsymAttr (VMax+KM)", "rule": "VMax+KM (asym)", "metrics": p21_asym_km},
                {"step": "2b", "variant": "+ I1 + I2: + AsymAttr (VMaxOnly)", "rule": "VMaxOnly (asym)", "metrics": p21_asym_vmo},
                {"step": "3a", "variant": "+ I1 + I2 + I3a: + Hub-Isolated Tight-Bridge CoSubgraph (No Peak Gate)", "rule": "Subgraph_VMaxOnly", "metrics": p21_sg_vmo},
                {"step": "3b", "variant": "+ I1 + I2 + I3b: Full Framework (alpha=1.00 x val_max, Plan A)", "rule": "Subgraph_PeakAnchor (alpha=1.00)", "metrics": full_100},
                {"step": "3c", "variant": "(Ref) Full Framework (alpha=1.05 x val_max)", "rule": "Subgraph_PeakAnchor (alpha=1.05)", "metrics": full_105},
            ],
            "leave_one_out": {
                "Full Framework (Ours)": {"alpha_1.00": full_100, "alpha_1.05": full_105},
                "w/o Norm & Cold-Drop": {"alpha_1.00": wo_nc_100, "alpha_1.05": wo_nc_105, "tail_diagnostics": wo_nc_diag},
                "w/o SemHead": {"alpha_1.00": wo_sh_100, "alpha_1.05": wo_sh_105, "tail_diagnostics": wo_sh_diag},
                "w/o AsymAttr": {"alpha_1.00": wo_asym_100, "alpha_1.05": wo_asym_105},
                "w/o CoSubgraph (VMaxOnly)": {"alpha_1.00": wo_cosub, "alpha_1.05": wo_cosub},
            },
        }
        print(
            f"  [Table 3 {ds_name}] Full(1.00)={full_100['tp']}/{full_100['fp']} MCC={full_100['mcc']} V50={full_100['val_50_50_fp']} | "
            f"wo_NC(1.00)={wo_nc_100['tp']}/{wo_nc_100['fp']} MCC={wo_nc_100['mcc']} V50={wo_nc_100['val_50_50_fp']} | "
            f"wo_SH(1.00)={wo_sh_100['tp']}/{wo_sh_100['fp']} MCC={wo_sh_100['mcc']} V50={wo_sh_100['val_50_50_fp']} | "
            f"wo_Asym(1.00)={wo_asym_100['tp']}/{wo_asym_100['fp']} MCC={wo_asym_100['mcc']} V50={wo_asym_100['val_50_50_fp']}",
            flush=True,
        )

    # =========================================================================
    # TASK 2B: Table 4 (Encoder Synergy Mechanism + Counterfactual Gating + Fig. 3 CSV)
    # =========================================================================
    print("\n--- [Task 2B] Recomputing Table 4 (4 Backbones x Vanilla/Ours + Counterfactual Gating) ---", flush=True)
    backbone_specs = [
        ("GraphSAGE", FINAL_ARTIFACT_ROOT / "backbone_graphsage_vanilla", FINAL_ARTIFACT_ROOT / "backbone_graphsage_ours"),
        ("GATv2", FINAL_ARTIFACT_ROOT / "backbone_gatv2_vanilla", FINAL_ARTIFACT_ROOT / "backbone_gatv2_ours"),
        ("GraphTransformer", FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_vanilla", FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_ours"),
        ("MSTC", FINAL_ARTIFACT_ROOT / "backbone_mstc_vanilla", None),  # MSTC + Ours comes from P21_ROOT
    ]
    cf_variants = [
        ("Subgraph_VMaxOnly", "subgraph_vmax_only", None, 1.00),
        ("Subgraph+KM(raw)", "subgraph_kmeans", None, 1.00),
        ("PA alpha=0.90", "peak_anchor", "val_max", 0.90),
        ("PA alpha=0.95", "peak_anchor", "val_max", 0.95),
        ("PA alpha=1.00", "peak_anchor", "val_max", 1.00),
        ("PA alpha=1.05", "peak_anchor", "val_max", 1.05),
        ("RobustPA_VAL_Top2 (1.00)", "peak_anchor", "val_top2", 1.00),
        ("RobustPA_VAL_Top2 (1.05)", "peak_anchor", "val_top2", 1.05),
        ("RobustPA_VAL_Top3 (1.00)", "peak_anchor", "val_top3", 1.00),
        ("RobustPA_VAL_Top3 (1.05)", "peak_anchor", "val_top3", 1.05),
    ]

    table4_data: dict[str, Any] = {"THEIA_E3": {}, "THEIA_E5": {}}
    fig3_csv_rows: list[dict[str, Any]] = []
    single_scale_leak_alerts: list[dict[str, Any]] = []

    for ds_name in DATASETS:
        ds = contexts[ds_name]
        for bname, van_root, ours_root in backbone_specs:
            van_dir = van_root / ds_name / "seed0-12epoch"
            ours_dir = (P21_ROOT / ds_name / "seed0-12epoch-20261122") if ours_root is None else (ours_root / ds_name / "seed0-12epoch")

            van_scores = load_loss_type_arrays(van_dir, ds)
            ours_scores = load_loss_type_arrays(ours_dir, ds)

            van_res = eval_vanilla_node_level(ds, van_scores)
            cf_res, diag = run_gating_variants_on_cached_detect(ds, ours_scores, kw_a100, cf_variants)
            # Also compute VMaxOnly (node-level AsymAttr) counterfactual for completeness
            ours_vmo_node = eval_co_anomaly_full(
                ds, ours_scores, dict(kw_a100, use_co_subgraph=False), decision_override="VMaxOnly", stratified_adp=False
            )
            cf_res["VMaxOnly (1.00x node)"] = ours_vmo_node

            ours_100 = cf_res["PA alpha=1.00"]
            ours_105 = cf_res["PA alpha=1.05"]
            v_km = van_res["VMax+KM"]

            delta_100_vs_vkm = {
                "mcc": finite_or_zero(ours_100["mcc"]) - finite_or_zero(v_km["mcc"]),
                "precision": finite_or_zero(ours_100["precision"]) - finite_or_zero(v_km["precision"]),
                "auroc": finite_or_zero(ours_100["auroc"]) - finite_or_zero(v_km["auroc"]),
                "auprc": finite_or_zero(ours_100["auprc"]) - finite_or_zero(v_km["auprc"]),
            }
            delta_105_vs_vkm = {
                "mcc": finite_or_zero(ours_105["mcc"]) - finite_or_zero(v_km["mcc"]),
                "precision": finite_or_zero(ours_105["precision"]) - finite_or_zero(v_km["precision"]),
                "auroc": finite_or_zero(ours_105["auroc"]) - finite_or_zero(v_km["auroc"]),
                "auprc": finite_or_zero(ours_105["auprc"]) - finite_or_zero(v_km["auprc"]),
            }

            if bname != "MSTC":
                if ours_100["tp"] > 0 or ours_100["tp"] != ours_105["tp"] or ours_100["fp"] != ours_105["fp"] or ours_100["val_50_50_fp"] > 0:
                    single_scale_leak_alerts.append({
                        "dataset": ds_name,
                        "backbone": bname,
                        "alpha_1.05": {"tp": ours_105["tp"], "fp": ours_105["fp"], "val50": ours_105["val_50_50_fp"]},
                        "alpha_1.00": {"tp": ours_100["tp"], "fp": ours_100["fp"], "val50": ours_100["val_50_50_fp"]},
                    })

            table4_data[ds_name][bname] = {
                "vanilla_vmax_km": v_km,
                "vanilla_vmax_only": van_res["VMaxOnly"],
                "ours_alpha_1.00": ours_100,
                "ours_alpha_1.05": ours_105,
                "delta_1.00_vs_vkm": delta_100_vs_vkm,
                "delta_1.05_vs_vkm": delta_105_vs_vkm,
                "tail_diagnostics": diag,
                "counterfactual_gating": cf_res,
            }

            # Push Fig. 3 Panel (a) row
            fig3_csv_rows.append({
                "panel": "a_tail_sharpness",
                "dataset": ds_name,
                "backbone": bname,
                "rule": "PA alpha=1.00 (Plan A Default)",
                "alpha_gate_line": 1.00,
                "val_p999_asym": round(diag["val_p999"], 6),
                "val_max_asym": round(diag["val_max"], 6),
                "val_top2_asym": round(diag["val_top2"], 6),
                "val_max_over_top2": round(diag["val_max_over_top2"], 6),
                "n_qualifying_subgraphs": diag["n_qualifying_subgraphs"],
                "n_gt_candidate_subgraphs": diag["n_gt_candidate_subgraphs"],
                "n_gt_captured_in_subgraphs": diag["n_gt_captured_in_subgraphs"],
                "best_gt_subgraph_peak": round(diag["best_gt_subgraph_peak"], 6) if diag["best_gt_subgraph_peak"] is not None else "",
                "best_gt_subgraph_peak_over_val_max": round(diag["best_gt_subgraph_peak_over_val_max"], 6) if diag["best_gt_subgraph_peak_over_val_max"] is not None else "",
                "max_gt_asym": round(diag["max_gt_asym"], 6),
                "max_gt_asym_over_val_max": round(diag["max_gt_asym_over_val_max"], 6) if diag["max_gt_asym_over_val_max"] is not None else "",
                "tp": ours_100["tp"],
                "fp": ours_100["fp"],
                "precision": ours_100["precision"] if ours_100["precision"] is not None else "",
                "recall": ours_100["recall"] if ours_100["recall"] is not None else "",
                "f1": ours_100["f1"] if ours_100["f1"] is not None else "",
                "mcc": ours_100["mcc"] if ours_100["mcc"] is not None else "",
                "auroc": ours_100["auroc"] if ours_100["auroc"] is not None else "",
                "auprc": ours_100["auprc"] if ours_100["auprc"] is not None else "",
                "adp": round(ours_100["adp"], 6),
                "val_50_50_fp": ours_100["val_50_50_fp"],
                "alert_subgraphs": ours_100["alert_subgraphs"],
            })

            # Push Fig. 3 Panel (b) counterfactual gating rows
            for cf_key, cf_val in cf_res.items():
                fig3_csv_rows.append({
                    "panel": "b_counterfactual_gating",
                    "dataset": ds_name,
                    "backbone": bname,
                    "rule": cf_key,
                    "alpha_gate_line": 1.00,
                    "val_p999_asym": round(diag["val_p999"], 6),
                    "val_max_asym": round(diag["val_max"], 6),
                    "val_top2_asym": round(diag["val_top2"], 6),
                    "val_max_over_top2": round(diag["val_max_over_top2"], 6),
                    "n_qualifying_subgraphs": diag["n_qualifying_subgraphs"],
                    "n_gt_candidate_subgraphs": diag["n_gt_candidate_subgraphs"],
                    "n_gt_captured_in_subgraphs": diag["n_gt_captured_in_subgraphs"],
                    "best_gt_subgraph_peak": round(diag["best_gt_subgraph_peak"], 6) if diag["best_gt_subgraph_peak"] is not None else "",
                    "best_gt_subgraph_peak_over_val_max": round(diag["best_gt_subgraph_peak_over_val_max"], 6) if diag["best_gt_subgraph_peak_over_val_max"] is not None else "",
                    "max_gt_asym": round(diag["max_gt_asym"], 6),
                    "max_gt_asym_over_val_max": round(diag["max_gt_asym_over_val_max"], 6) if diag["max_gt_asym_over_val_max"] is not None else "",
                    "tp": cf_val["tp"],
                    "fp": cf_val["fp"],
                    "precision": cf_val["precision"] if cf_val["precision"] is not None else "",
                    "recall": cf_val["recall"] if cf_val["recall"] is not None else "",
                    "f1": cf_val["f1"] if cf_val["f1"] is not None else "",
                    "mcc": cf_val["mcc"] if cf_val["mcc"] is not None else "",
                    "auroc": cf_val["auroc"] if cf_val["auroc"] is not None else "",
                    "auprc": cf_val["auprc"] if cf_val["auprc"] is not None else "",
                    "adp": round(cf_val["adp"], 6),
                    "val_50_50_fp": cf_val["val_50_50_fp"],
                    "alert_subgraphs": cf_val["alert_subgraphs"] if cf_val["alert_subgraphs"] is not None else "",
                })
            print(
                f"  [Table 4 {ds_name} {bname}] a=1.00: {ours_100['tp']}/{ours_100['fp']} MCC={ours_100['mcc']} V50={ours_100['val_50_50_fp']} | "
                f"a=1.05: {ours_105['tp']}/{ours_105['fp']} | gt_pk/vmax={diag['best_gt_subgraph_peak_over_val_max']}",
                flush=True,
            )

    # =========================================================================
    # TASK 2C: Table 5 (Sensitivity Sweeps centered at alpha=1.00 + val_top2 + Dual Protocol + P2.2)
    # =========================================================================
    print("\n--- [Task 2C] Recomputing Table 5 (Sensitivity Sweeps + Dual Protocol + P2.2) at alpha=1.00 ---", flush=True)
    hub_vals = [80, 100, 120, 150, 180, 200, 220, 250, 300, 500]
    bridge_vals = [2, 3, 5, 8, 10, 20, 50]

    table5_data: dict[str, Any] = {
        "dual_protocol_and_control": {},
        "alpha_sweep_seed0_p21": {},
        "alpha_sweep_seed0_p22": {},
        "alpha_sweep_3seed_p21": {},
        "hub_sweep_alpha100_p21": {},
        "hub_sweep_alpha105_p21": {},
        "bridge_sweep_alpha100_p21": {},
        "bridge_sweep_alpha105_p21": {},
    }
    fig4_csv_rows: list[dict[str, Any]] = []

    for ds_name in DATASETS:
        ds = contexts[ds_name]
        p21_scores = load_loss_type_arrays(P21_ROOT / ds_name / "seed0-12epoch-20261122", ds)
        p22_scores = load_loss_type_arrays(P22_ROOT / ds_name / "seed0-12epoch-20261122", ds)
        p2_dual_scores = load_loss_type_arrays(P2_DUAL_ROOT / ds_name / "seed0-12epoch-paper-w2v", ds)

        # Dual protocol & P2.2 control at alpha=1.00 and alpha=1.05 (with tail forensics)
        dp_vars = [
            ("alpha_1.00", "peak_anchor", "val_max", 1.00),
            ("alpha_1.05", "peak_anchor", "val_max", 1.05),
            ("val_top2_1.00", "peak_anchor", "val_top2", 1.00),
        ]
        p21_dp, p21_diag = run_gating_variants_on_cached_detect(ds, p21_scores, kw_a100, dp_vars)
        p2_dual_dp, p2_dual_diag = run_gating_variants_on_cached_detect(ds, p2_dual_scores, kw_a100, dp_vars)
        p22_dp, p22_diag = run_gating_variants_on_cached_detect(ds, p22_scores, kw_a100, dp_vars)

        table5_data["dual_protocol_and_control"][ds_name] = {
            "Protocol 1 (train_only, type_ls=0.0, P2.1)": {"variants": p21_dp, "tail_diagnostics": p21_diag},
            "Protocol 2 (paper_w2v reuse)": {"variants": p2_dual_dp, "tail_diagnostics": p2_dual_diag},
            "P2.2 Control (train_only, type_ls=0.01)": {"variants": p22_dp, "tail_diagnostics": p22_diag},
        }
        print(
            f"  [Table 5 DualProto {ds_name}] P2_dual(1.00)={p2_dual_dp['alpha_1.00']['tp']}/{p2_dual_dp['alpha_1.00']['fp']} "
            f"MCC={p2_dual_dp['alpha_1.00']['mcc']} V50={p2_dual_dp['alpha_1.00']['val_50_50_fp']} gt_pk/vmax={p2_dual_diag['best_gt_subgraph_peak_over_val_max']} | "
            f"P2.2(1.00)={p22_dp['alpha_1.00']['tp']}/{p22_dp['alpha_1.00']['fp']} V50={p22_dp['alpha_1.00']['val_50_50_fp']}",
            flush=True,
        )

        # Alpha sweep Seed 0 on P2.1 & P2.2
        a_vars_s0 = [(f"alpha_{a:.2f}", "peak_anchor", "val_max", a) for a in alpha_sweep_vals] + [
            ("val_top2_1.00", "peak_anchor", "val_top2", 1.00),
            ("val_top2_1.05", "peak_anchor", "val_top2", 1.05),
        ]
        p21_a_s0, _ = run_gating_variants_on_cached_detect(ds, p21_scores, kw_a100, a_vars_s0)
        p22_a_s0, _ = run_gating_variants_on_cached_detect(ds, p22_scores, kw_a100, a_vars_s0)
        table5_data["alpha_sweep_seed0_p21"][ds_name] = p21_a_s0
        table5_data["alpha_sweep_seed0_p22"][ds_name] = p22_a_s0
        table5_data["alpha_sweep_3seed_p21"][ds_name] = mstc_3seed_recomputed[ds_name]["variants"]

        # Hub degree threshold sweep at alpha=1.00 and alpha=1.05 (reuse cached subgraphs per hub value!)
        hub_100_list = []
        hub_105_list = []
        for hval in hub_vals:
            hkw = dict(kw_a100, hub_degree_threshold=hval)
            hres, _ = run_gating_variants_on_cached_detect(
                ds, p21_scores, hkw, [("a100", "peak_anchor", "val_max", 1.00), ("a105", "peak_anchor", "val_max", 1.05)]
            )
            hub_100_list.append({"hub_degree_threshold": hval, **hres["a100"]})
            hub_105_list.append({"hub_degree_threshold": hval, **hres["a105"]})
        table5_data["hub_sweep_alpha100_p21"][ds_name] = hub_100_list
        table5_data["hub_sweep_alpha105_p21"][ds_name] = hub_105_list

        # Bridge max deg sweep at alpha=1.00 and alpha=1.05
        br_100_list = []
        br_105_list = []
        for bval in bridge_vals:
            bkw = dict(kw_a100, bridge_max_deg=bval)
            bres, _ = run_gating_variants_on_cached_detect(
                ds, p21_scores, bkw, [("a100", "peak_anchor", "val_max", 1.00), ("a105", "peak_anchor", "val_max", 1.05)]
            )
            br_100_list.append({"bridge_max_deg": bval, **bres["a100"]})
            br_105_list.append({"bridge_max_deg": bval, **bres["a105"]})
        table5_data["bridge_sweep_alpha100_p21"][ds_name] = br_100_list
        table5_data["bridge_sweep_alpha105_p21"][ds_name] = br_105_list

        # Populate Fig. 4 CSV rows
        # (a/b) Ablations at alpha=1.00
        for vname, vobj in table3_data[ds_name]["leave_one_out"].items():
            m100 = vobj["alpha_1.00"]
            fig4_csv_rows.append({
                "panel": "ab_ablation_alpha100",
                "dataset": ds_name,
                "scope": "seed0_p21",
                "sweep_param": "ablation_variant",
                "param_label": vname,
                "param_value": "",
                "anchor_role": "primary_default" if vname == "Full Framework (Ours)" else "ablation",
                "tp_mean": m100["tp"], "tp_std": "",
                "fp_mean": m100["fp"], "fp_std": "",
                "precision_mean": m100["precision"] if m100["precision"] is not None else "", "precision_std": "",
                "recall_mean": m100["recall"] if m100["recall"] is not None else "", "recall_std": "",
                "f1_mean": m100["f1"] if m100["f1"] is not None else "", "f1_std": "",
                "mcc_mean": m100["mcc"] if m100["mcc"] is not None else "", "mcc_std": "",
                "auroc_mean": m100["auroc"] if m100["auroc"] is not None else "", "auroc_std": "",
                "auprc_mean": m100["auprc"] if m100["auprc"] is not None else "", "auprc_std": "",
                "adp_mean": round(m100["adp"], 6), "adp_std": "",
                "val_50_50_fp_mean": m100["val_50_50_fp"], "val_50_50_fp_std": "",
                "alert_subgraphs": m100["alert_subgraphs"] if m100["alert_subgraphs"] is not None else "",
            })

        # (c) Hub degree threshold sweep at alpha=1.00 (and alpha=1.05 ref)
        for hrow in hub_100_list:
            fig4_csv_rows.append({
                "panel": "c_hub_degree_alpha100",
                "dataset": ds_name,
                "scope": "seed0_p21",
                "sweep_param": "hub_degree_threshold",
                "param_label": f"hub_deg={hrow['hub_degree_threshold']}",
                "param_value": hrow["hub_degree_threshold"],
                "anchor_role": "primary_default" if hrow["hub_degree_threshold"] == 200 else "sweep",
                "tp_mean": hrow["tp"], "tp_std": "",
                "fp_mean": hrow["fp"], "fp_std": "",
                "precision_mean": hrow["precision"] if hrow["precision"] is not None else "", "precision_std": "",
                "recall_mean": hrow["recall"] if hrow["recall"] is not None else "", "recall_std": "",
                "f1_mean": hrow["f1"] if hrow["f1"] is not None else "", "f1_std": "",
                "mcc_mean": hrow["mcc"] if hrow["mcc"] is not None else "", "mcc_std": "",
                "auroc_mean": hrow["auroc"] if hrow["auroc"] is not None else "", "auroc_std": "",
                "auprc_mean": hrow["auprc"] if hrow["auprc"] is not None else "", "auprc_std": "",
                "adp_mean": round(hrow["adp"], 6), "adp_std": "",
                "val_50_50_fp_mean": hrow["val_50_50_fp"], "val_50_50_fp_std": "",
                "alert_subgraphs": hrow["alert_subgraphs"],
            })

        # (c_sup) Bridge max deg sweep at alpha=1.00
        for brow in br_100_list:
            fig4_csv_rows.append({
                "panel": "c_sup_bridge_deg_alpha100",
                "dataset": ds_name,
                "scope": "seed0_p21",
                "sweep_param": "bridge_max_deg",
                "param_label": f"bridge_max_deg={brow['bridge_max_deg']}",
                "param_value": brow["bridge_max_deg"],
                "anchor_role": "primary_default" if brow["bridge_max_deg"] == 5 else "sweep",
                "tp_mean": brow["tp"], "tp_std": "",
                "fp_mean": brow["fp"], "fp_std": "",
                "precision_mean": brow["precision"] if brow["precision"] is not None else "", "precision_std": "",
                "recall_mean": brow["recall"] if brow["recall"] is not None else "", "recall_std": "",
                "f1_mean": brow["f1"] if brow["f1"] is not None else "", "f1_std": "",
                "mcc_mean": brow["mcc"] if brow["mcc"] is not None else "", "mcc_std": "",
                "auroc_mean": brow["auroc"] if brow["auroc"] is not None else "", "auroc_std": "",
                "auprc_mean": brow["auprc"] if brow["auprc"] is not None else "", "auprc_std": "",
                "adp_mean": round(brow["adp"], 6), "adp_std": "",
                "val_50_50_fp_mean": brow["val_50_50_fp"], "val_50_50_fp_std": "",
                "alert_subgraphs": brow["alert_subgraphs"],
            })

        # (d) Peak-anchor alpha dual-y-axis (MCC + Precision): BOTH 3-seed Mean+-Std AND Seed 0 + val_top2
        for a in alpha_sweep_vals:
            vkey = f"alpha_{a:.2f}"
            role = "primary_default" if abs(a - 1.00) < 1e-9 else ("conservative_margin_ref" if abs(a - 1.05) < 1e-9 else "sweep")
            # 3-seed row
            agg = mstc_3seed_recomputed[ds_name]["variants"][vkey]["aggregate"]
            fig4_csv_rows.append({
                "panel": "d_alpha_dual_axis_3seed",
                "dataset": ds_name,
                "scope": "3seed_mean_std_ddof1",
                "sweep_param": "peak_anchor_alpha",
                "param_label": f"alpha={a:.2f} x val_max",
                "param_value": a,
                "anchor_role": role,
                "tp_mean": round(agg["tp"]["mean"], 4), "tp_std": round(agg["tp"]["std"], 4),
                "fp_mean": round(agg["fp"]["mean"], 4), "fp_std": round(agg["fp"]["std"], 4),
                "precision_mean": round(agg["precision"]["mean"], 6), "precision_std": round(agg["precision"]["std"], 6),
                "recall_mean": round(agg["recall"]["mean"], 6), "recall_std": round(agg["recall"]["std"], 6),
                "f1_mean": round(agg["f1"]["mean"], 6), "f1_std": round(agg["f1"]["std"], 6),
                "mcc_mean": round(agg["mcc"]["mean"], 6), "mcc_std": round(agg["mcc"]["std"], 6),
                "auroc_mean": round(agg["auroc"]["mean"], 6), "auroc_std": round(agg["auroc"]["std"], 6),
                "auprc_mean": round(agg["auprc"]["mean"], 6), "auprc_std": round(agg["auprc"]["std"], 6),
                "adp_mean": round(agg["adp"]["mean"], 6), "adp_std": round(agg["adp"]["std"], 6),
                "val_50_50_fp_mean": round(agg["val_50_50_fp"]["mean"], 4), "val_50_50_fp_std": round(agg["val_50_50_fp"]["std"], 4),
                "alert_subgraphs": "",
            })
            # Seed 0 row
            s0 = p21_a_s0[vkey]
            fig4_csv_rows.append({
                "panel": "d_alpha_dual_axis_seed0",
                "dataset": ds_name,
                "scope": "seed0_p21",
                "sweep_param": "peak_anchor_alpha",
                "param_label": f"alpha={a:.2f} x val_max",
                "param_value": a,
                "anchor_role": role,
                "tp_mean": s0["tp"], "tp_std": "",
                "fp_mean": s0["fp"], "fp_std": "",
                "precision_mean": s0["precision"] if s0["precision"] is not None else "", "precision_std": "",
                "recall_mean": s0["recall"] if s0["recall"] is not None else "", "recall_std": "",
                "f1_mean": s0["f1"] if s0["f1"] is not None else "", "f1_std": "",
                "mcc_mean": s0["mcc"] if s0["mcc"] is not None else "", "mcc_std": "",
                "auroc_mean": s0["auroc"] if s0["auroc"] is not None else "", "auroc_std": "",
                "auprc_mean": s0["auprc"] if s0["auprc"] is not None else "", "auprc_std": "",
                "adp_mean": round(s0["adp"], 6), "adp_std": "",
                "val_50_50_fp_mean": s0["val_50_50_fp"], "val_50_50_fp_std": "",
                "alert_subgraphs": s0["alert_subgraphs"],
            })

        # Add val_top2 robust anchor rows to Fig. 4 CSV (3-seed & Seed 0)
        for vkey, label, aval in (
            ("val_top2_1.00", "alpha=1.00 x val_top2", 1.00),
            ("val_top2_1.05", "alpha=1.05 x val_top2", 1.05),
        ):
            agg = mstc_3seed_recomputed[ds_name]["variants"][vkey]["aggregate"]
            fig4_csv_rows.append({
                "panel": "d_alpha_dual_axis_3seed",
                "dataset": ds_name,
                "scope": "3seed_mean_std_ddof1",
                "sweep_param": "robust_val_top2_anchor",
                "param_label": label,
                "param_value": aval,
                "anchor_role": "robust_val_top2_ref",
                "tp_mean": round(agg["tp"]["mean"], 4), "tp_std": round(agg["tp"]["std"], 4),
                "fp_mean": round(agg["fp"]["mean"], 4), "fp_std": round(agg["fp"]["std"], 4),
                "precision_mean": round(agg["precision"]["mean"], 6), "precision_std": round(agg["precision"]["std"], 6),
                "recall_mean": round(agg["recall"]["mean"], 6), "recall_std": round(agg["recall"]["std"], 6),
                "f1_mean": round(agg["f1"]["mean"], 6), "f1_std": round(agg["f1"]["std"], 6),
                "mcc_mean": round(agg["mcc"]["mean"], 6), "mcc_std": round(agg["mcc"]["std"], 6),
                "auroc_mean": round(agg["auroc"]["mean"], 6), "auroc_std": round(agg["auroc"]["std"], 6),
                "auprc_mean": round(agg["auprc"]["mean"], 6), "auprc_std": round(agg["auprc"]["std"], 6),
                "adp_mean": round(agg["adp"]["mean"], 6), "adp_std": round(agg["adp"]["std"], 6),
                "val_50_50_fp_mean": round(agg["val_50_50_fp"]["mean"], 4), "val_50_50_fp_std": round(agg["val_50_50_fp"]["std"], 4),
                "alert_subgraphs": "",
            })

    # =========================================================================
    # TASK 3: Route 2 Negative Ablation Consistency Audit (alpha=1.00 vs 1.05)
    # =========================================================================
    print("\n--- [Task 3] Verifying Route 2 Negative Ablation Consistency at alpha=1.00 vs 1.05 ---", flush=True)
    route2_audit: dict[str, Any] = {"probes": {}, "gate_verdicts_alpha100": {}, "gate_verdicts_archived_alpha105": route2_archived["gate_verdicts"]}

    for ds_name, gamma_tag, gamma_val in (
        ("THEIA_E3", "E3_gamma025", 0.25),
        ("THEIA_E3", "E3_gamma050", 0.50),
        ("THEIA_E5", "E5_gamma025", 0.25),
        ("THEIA_E5", "E5_gamma050", 0.50),
    ):
        ds = contexts[ds_name]
        pdir = ROUTE2_ARTIFACTS_ROOT / gamma_tag
        arch = route2_archived["probes"][gamma_tag]
        if pdir.exists():
            pscores = load_loss_type_arrays(pdir, ds)
            pres, pdiag = run_gating_variants_on_cached_detect(
                ds, pscores, kw_a100,
                [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)],
            )
            # Sanity verify alpha=1.05 matches archived probe_metrics.json verbatim
            assert pres["alpha_1.05"]["tp"] == arch["detection"]["tp"], f"{gamma_tag} tp mismatch"
            assert pres["alpha_1.05"]["fp"] == arch["detection"]["fp"], f"{gamma_tag} fp mismatch"
            assert pres["alpha_1.05"]["val_50_50_fp"] == arch["detection"]["val_50_50_fp"]
            route2_audit["probes"][gamma_tag] = {
                "dataset": ds_name,
                "gamma": gamma_val,
                "archived_alpha_1.05_verified": True,
                "alpha_1.00": pres["alpha_1.00"],
                "alpha_1.05": pres["alpha_1.05"],
                "tail_diagnostics": pdiag,
            }
            print(
                f"  [Route 2 {gamma_tag}] a=1.05: {pres['alpha_1.05']['tp']}/{pres['alpha_1.05']['fp']} | "
                f"a=1.00: {pres['alpha_1.00']['tp']}/{pres['alpha_1.00']['fp']} Prec={pres['alpha_1.00']['precision']} "
                f"MCC={pres['alpha_1.00']['mcc']} V50={pres['alpha_1.00']['val_50_50_fp']} | "
                f"gt_sg={pdiag['n_gt_candidate_subgraphs']} pk/vmax={pdiag['best_gt_subgraph_peak_over_val_max']}",
                flush=True,
            )

    # Evaluate the 3 hard gates at alpha=1.00 for gamma=0.25 and gamma=0.50
    base_e5_mcc = table3_data["THEIA_E5"]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]["mcc"]
    for gstr, e3k, e5k in (("0.25", "E3_gamma025", "E5_gamma025"), ("0.50", "E3_gamma050", "E5_gamma050")):
        e3m = route2_audit["probes"][e3k]["alpha_1.00"]
        e5m = route2_audit["probes"][e5k]["alpha_1.00"]
        g1 = (e3m["val_50_50_fp"] == 0) and (e5m["val_50_50_fp"] == 0)
        e5_mcc_num = finite_or_zero(e5m["mcc"])
        g2 = (e5m["tp"] >= 4) and (e5m["fp"] == 0) and (round(e5_mcc_num, 4) >= round(float(base_e5_mcc), 4))
        e3_mcc_num = finite_or_zero(e3m["mcc"])
        e3_prec_num = finite_or_zero(e3m["precision"])
        e5_prec_num = finite_or_zero(e5m["precision"])
        g3_e3 = (e3_mcc_num >= 0.50) and (e3_prec_num >= 0.85)
        g3_e5 = (e5_mcc_num >= 0.35) and (e5_prec_num >= 0.90)
        g3 = g3_e3 or g3_e5
        verdict = "PASS" if (g1 and g2 and g3) else "FAIL"
        route2_audit["gate_verdicts_alpha100"][gstr] = {
            "gamma": gstr,
            "verdict": verdict,
            "gate1_val50_zero": g1,
            "gate1_detail": f"E3 VAL50={e3m['val_50_50_fp']}, E5 VAL50={e5m['val_50_50_fp']}",
            "gate2_e5_zero_regression": g2,
            "gate2_detail": f"E5 TP={e5m['tp']} (>=4), FP={e5m['fp']} (==0), MCC={e5_mcc_num:.6f} (base={float(base_e5_mcc):.6f})",
            "gate3_substantial_leap": g3,
            "gate3_detail": f"E3 MCC={e3_mcc_num:.4f} (>=0.50?) & Prec={e3_prec_num:.4f} (>=0.85?) -> {g3_e3}; E5 MCC={e5_mcc_num:.4f} (>=0.35?) & Prec={e5_prec_num:.4f} (>=0.90?) -> {g3_e5}",
        }
    route2_audit["overall_verdict_alpha100"] = (
        "PASS" if any(v["verdict"] == "PASS" for v in route2_audit["gate_verdicts_alpha100"].values()) else "FAIL"
    )
    assert route2_audit["overall_verdict_alpha100"] == "FAIL"
    print(f"[VERIFY PASS] Route 2 overall verdict at alpha=1.00 = {route2_audit['overall_verdict_alpha100']}", flush=True)

    # =========================================================================
    # WRITE CSV & MASTER JSON OUTPUTS
    # =========================================================================
    fig3_csv_path = OUT_DIR / "fig3_backbone_alpha100.csv"
    with fig3_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fig3_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(fig3_csv_rows)

    fig4_csv_path = OUT_DIR / "fig4_sensitivity_alpha100.csv"
    with fig4_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fig4_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(fig4_csv_rows)

    # Check ADP tie-break sensitivity across all audited runs
    max_diff_uuid_nid = max(x["diff_uuid_vs_nid"] for x in adp_tiebreak_audit)
    max_diff_uuid_rev = max(x["diff_uuid_vs_rev"] for x in adp_tiebreak_audit)

    master_json = {
        "meta": {
            "plan": "Plan A (alpha = 1.00 x val_max, no extra empirical multiplier)",
            "execution_mode": "pure_cpu_readonly",
            "elapsed_seconds": round(perf_counter() - t_all, 2),
            "std_ddof": 1,
            "adp_tiebreak": "strictly label-free deterministic node_uuid ascending",
            "adp_tiebreak_max_diff_uuid_vs_node_id": max_diff_uuid_nid,
            "adp_tiebreak_max_diff_uuid_vs_rev_uuid": max_diff_uuid_rev,
            "forbidden_metric_excluded": True,
        },
        "health_checks": {
            "table1_alpha100_3seed_verified": True,
            "single_scale_leak_alerts_at_alpha100": single_scale_leak_alerts,
            "adp_tiebreak_audit": adp_tiebreak_audit,
        },
        "table1_main_comparison": table1_data,
        "table2_efficiency_rtx4090": table2_data,
        "table3_module_ablation": table3_data,
        "table4_encoder_synergy": table4_data,
        "table5_sensitivity_and_dual_protocol": table5_data,
        "route2_negative_ablation_audit": route2_audit,
    }

    master_json_path = OUT_DIR / "plan_a_alpha100_all_tables.json"
    txt_json = json.dumps(master_json, indent=2, ensure_ascii=False, allow_nan=False)
    assert "accuracy" not in txt_json.lower(), "FORBIDDEN: accuracy string found in JSON output!"
    master_json_path.write_text(txt_json + "\n", encoding="utf-8")

    print(f"\n[DONE] Saved master JSON: {master_json_path}", flush=True)
    print(f"[DONE] Saved Fig. 3 CSV:  {fig3_csv_path} ({len(fig3_csv_rows)} rows)", flush=True)
    print(f"[DONE] Saved Fig. 4 CSV:  {fig4_csv_path} ({len(fig4_csv_rows)} rows)", flush=True)
    print(f"[AUDIT] Max |ADP(uuid) - ADP(node_id)| = {max_diff_uuid_nid:.12f} | Max |ADP(uuid) - ADP(rev_uuid)| = {max_diff_uuid_rev:.12f}", flush=True)
    print(f"[AUDIT] Single-scale leak alerts at alpha=1.00: {single_scale_leak_alerts}", flush=True)
    print(f"[TIME] Total pure-CPU runtime: {perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
