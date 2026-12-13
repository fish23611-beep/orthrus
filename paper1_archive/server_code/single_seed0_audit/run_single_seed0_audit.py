#!/usr/bin/env python3
"""Pure-CPU Read-Only Single-Seed (Seed 0) Full Audit: alpha=1.05 vs alpha=1.00.

Strict Constraints:
- ZERO GPU usage (CUDA_VISIBLE_DEVICES=""), ZERO retraining.
- Strictly read-only on ../orthrus-next and all archived experiment/paper directories.
- PYTHONDONTWRITEBYTECODE=1 & sys.dont_write_bytecode = True to avoid creating __pycache__ in orthrus-next.
- Writes ONLY under analyses/single_seed0_audit/.
- Strictly label-free deterministic node_uuid ascending tie-break for ADP.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

from collections import defaultdict
import csv
import gc
import json
import math
from pathlib import Path
import pickle
import re
from time import perf_counter
from typing import Any

import numpy as np
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

WORKSPACE_ROOT = Path("/home/yby/mstc/code/orthrus")
ORTHRUS_NEXT_ROOT = Path("/home/yby/mstc/code/orthrus-next")
if str(ORTHRUS_NEXT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ORTHRUS_NEXT_ROOT / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import aggregate_node_scores, orthrus_detect_val_max_kmeans
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

OUT_DIR = WORKSPACE_ROOT / "analyses" / "single_seed0_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Read-only archive paths
ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
P22_ROOT = ARTIFACT_BASE / "mstc_phase2_2_v1"
P2_DUAL_ROOT = ARTIFACT_BASE / "mstc_paper_dual_protocol_v1"
FINAL_ARTIFACT_ROOT = ARTIFACT_BASE / "mstc_paper_final_v1"

MAIN_COMP_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison")
LOCAL_3SEED_JSON = MAIN_COMP_ROOT / "local_seeds" / "local_3seed_metrics.json"
MAIN_BASELINES_JSON = MAIN_COMP_ROOT / "main_comparison_baselines_metrics.json"
FINAL_UNIFIED_JSON = MAIN_COMP_ROOT / "final_unified_comparison.json"

PLAN_A_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
SUBMISSION_AUDIT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206")
VERIFIED_TPUT_JSON = SUBMISSION_AUDIT_DIR / "verified_throughput_comparison.json"
VELOX_TIMING_CSV = SUBMISSION_AUDIT_DIR / "velox_per_seed_timing.csv"
HOST_RSS_CSV = SUBMISSION_AUDIT_DIR / "host_rss_verified.csv"

FORMAL_SPEC_PATH = ORTHRUS_NEXT_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
ALL_EXP_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "paper_final_experiments" / "all_experiments_metrics.json"
TABLE2_BENCH_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "paper_final_experiments" / "table2_standardized_benchmark.json"
ROUTE2_PROBE_JSON = Path("/mnt/datadisk/yby/mstc/negative_ablations/route2_rare_weight_probe/probe_metrics.json")
ROUTE2_TMP_ROOT = Path("/tmp/route2_rare_weight_probe_artifacts")
PROVFUSION_LOGS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/logs")

DATASETS = ("THEIA_E3", "THEIA_E5")
RAW_TEST_EVENTS = {"THEIA_E3": 4977126, "THEIA_E5": 14605144}

META_DIRS = {
    "THEIA_E3": ARTIFACT_BASE / "u4090_e3/graph_construction/THEIA_E3/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata",
    "THEIA_E5": ARTIFACT_BASE / "u4090_e5/graph_construction/THEIA_E5/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata",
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

    test_uuids = np.array([str(nid2uuid[int(nid)]) for nid in test_uniq], dtype=object)
    uuid_order = np.argsort(test_uuids.astype(str))
    uuid_rank = np.empty(test_uniq.size, dtype=np.int64)
    uuid_rank[uuid_order] = np.arange(test_uniq.size, dtype=np.int64)
    uuid_rank_rev = (test_uniq.size - 1) - uuid_rank

    test_node_set = set(test_uniq.tolist())
    node2attacks: dict[int, set[int]] = defaultdict(set)
    attack_names = sorted(atk_raw.keys())
    for aid, aname in enumerate(attack_names):
        anodes = atk_raw[aname]
        if isinstance(anodes, dict):
            anodes = anodes.get("nids", anodes.keys())
        for n in anodes:
            ni = int(n)
            if ni in gt_nodes and ni in test_node_set:
                node2attacks[ni].add(aid)

    print(
        f"[{dataset}] Loaded context in {perf_counter() - t0:.2f}s | "
        f"TEST nodes={test_uniq.size:,}, GT={int(test_y_true.sum())}, Attacks={attack_names}",
        flush=True,
    )
    return {
        "dataset": dataset,
        "node_types": node_types,
        "nodeid2msg": nodeid2msg,
        "nid2uuid": nid2uuid,
        "gt_nodes": gt_nodes,
        "gt_arr": gt_arr,
        "attack_names": attack_names,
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
        "alert_subgraphs": int(n_subg) if n_subg is not None else None,
        "n_qualifying_subgraphs": int(out_test["subgraph_stats"]["n_qualifying_subgraphs"]),
        "tau_ev": round(float(val_sum["tau_ev"]), 6),
        "val_max_node_asym": round(float(val_sum["val_max_node_asym"]), 6),
        "val_max_node_raw": round(float(val_sum["val_max_node_raw"]), 6),
    }
    if return_details:
        res["_out_test"] = out_test
        res["_det"] = det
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
    *,
    return_test_output: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    det50 = make_detector(ds, det_kwargs)
    det50.fit_val(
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

    diag: dict[str, Any] = {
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
    if return_test_output:
        diag["_out_test"] = out_test
        diag["_det"] = det

    results: dict[str, dict[str, Any]] = {}
    for vkey, mode, anchor_key, alpha in variants:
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


def extract_fig5_case_details(
    ds: dict[str, Any],
    out_test: dict[str, Any],
    val_max: float,
    tau_ev: float,
) -> dict[str, Any]:
    test_sgs = out_test["subgraphs"]
    node_ids = out_test["node_ids"]
    asym_max = out_test["node_asym_max"]
    node_gamma = out_test["node_gamma"]
    gt_nodes = ds["gt_nodes"]
    test_tpls = ds["test_tpls"]
    nid2uuid = ds["nid2uuid"]

    max_id = int(node_ids[-1])
    dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
    dense_pos[node_ids] = np.arange(node_ids.size, dtype=np.int64)

    sg_summaries = []
    for idx, sg in enumerate(test_sgs):
        act = [int(x) for x in sg["active_nodes"]]
        pos = dense_pos[np.asarray(act, dtype=np.int64)]
        node_details = []
        for nid, p in zip(act, pos.tolist()):
            a_score = float(asym_max[p])
            node_details.append({
                "node_id": nid,
                "uuid": str(nid2uuid.get(nid, "")),
                "template": str(test_tpls.get(nid, "")),
                "is_gt": nid in gt_nodes,
                "asym_max": a_score,
                "asym_over_val_max": a_score / val_max if val_max > 0 else None,
                "gamma": float(node_gamma[p]),
            })
        node_details.sort(key=lambda x: (-x["asym_max"], x["node_id"]))
        peak_node = node_details[0]
        peak_score = peak_node["asym_max"]
        peak_ratio = peak_score / val_max if val_max > 0 else None
        gt_cnt = sum(1 for x in node_details if x["is_gt"])
        fp_cnt = len(node_details) - gt_cnt
        sg_summaries.append({
            "orig_index": idx,
            "n_active_nodes": len(node_details),
            "n_gt": gt_cnt,
            "n_benign_fp": fp_cnt,
            "energy": float(sg["energy"]),
            "n_unique_edges": int(sg.get("n_unique_edges", 0)),
            "n_template_edges": int(sg.get("n_template_edges", sg.get("n_unique_edges", 0))),
            "start_ts": int(sg.get("start_ts", 0)),
            "end_ts": int(sg.get("end_ts", 0)),
            "peak_asym": peak_score,
            "peak_over_val_max": peak_ratio,
            "survives_alpha_1.00": bool(peak_score > 1.00 * val_max),
            "survives_alpha_1.05": bool(peak_score > 1.05 * val_max),
            "peak_node": peak_node,
            "nodes": node_details,
            "top_unique_edges": sg.get("top_unique_edges", [])[:15],
        })

    sg_summaries.sort(key=lambda x: (-x["peak_asym"], -x["energy"]))
    for rank, s in enumerate(sg_summaries, start=1):
        s["rank_by_peak"] = rank

    surv_100 = [s for s in sg_summaries if s["survives_alpha_1.00"]]
    surv_105 = [s for s in sg_summaries if s["survives_alpha_1.05"]]
    pruned_100_to_105 = [s for s in sg_summaries if s["survives_alpha_1.00"] and not s["survives_alpha_1.05"]]

    return {
        "tau_ev": tau_ev,
        "val_max_asym": val_max,
        "tau_high_1.00": 1.00 * val_max,
        "tau_high_1.05": 1.05 * val_max,
        "n_total_candidate_subgraphs": len(sg_summaries),
        "n_alerted_alpha_1.00": len(surv_100),
        "n_alerted_alpha_1.05": len(surv_105),
        "alerted_subgraphs_alpha_1.00": surv_100,
        "alerted_subgraphs_alpha_1.05": surv_105,
        "pruned_between_1.00_and_1.05": pruned_100_to_105,
        "top_unalerted_benign_subgraphs": [s for s in sg_summaries if not s["survives_alpha_1.00"] and s["n_gt"] == 0][:5],
        "unalerted_gt_subgraphs": [s for s in sg_summaries if not s["survives_alpha_1.05"] and s["n_gt"] > 0],
    }


def extract_baselines_seed0() -> dict[str, Any]:
    local_3seed = json.loads(LOCAL_3SEED_JSON.read_text(encoding="utf-8"))
    main_baselines = json.loads(MAIN_BASELINES_JSON.read_text(encoding="utf-8"))
    table2_bench = json.loads(TABLE2_BENCH_JSON.read_text(encoding="utf-8"))
    verified_tput = json.loads(VERIFIED_TPUT_JSON.read_text(encoding="utf-8"))

    # Parse ProvFusion LP train/infer timing from logs for Seed 0
    pf_lp_s0: dict[str, dict[str, float]] = {}
    for ds, fname in (("THEIA_E3", "THEIA_E3_seed0.log"), ("THEIA_E5", "THEIA_E5_step3a_native_seed0.log")):
        p = PROVFUSION_LOGS / fname
        if p.exists():
            m = re.findall(
                r"\[LP_TIMING\]\s+train_sec=([0-9.]+)\s+infer_test_sec=([0-9.]+)\s+infer_val_sec=([0-9.]+)",
                p.read_text(encoding="utf-8", errors="ignore"),
            )
            if m:
                tr, it, iv = m[-1]
                pf_lp_s0[ds] = {"lp_train_sec": float(tr), "lp_infer_test_sec": float(it), "lp_infer_val_sec": float(iv)}

    # Load host RSS verified CSV
    rss_rows = []
    with HOST_RSS_CSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rss_rows.append(r)

    # Load VELOX per-seed timing CSV
    velox_csv_s0 = {}
    with VELOX_TIMING_CSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["seed"] == "0":
                velox_csv_s0[r["dataset"]] = r

    out: dict[str, Any] = {"detection_table2": {}, "efficiency_table3": {}}
    for ds in DATASETS:
        # 1. ORTHRUS (VMaxOnly) Seed 0
        orth_s0 = [s for s in local_3seed["methods"]["Native_ORTHRUS_VMO"][ds]["seeds"] if s["seed"] == 0][0]
        # 2. VELOX Seed 0
        vel_s0 = [s for s in main_baselines["velox"][ds]["seeds"] if s["seed"] == 0][0]
        # 3. ProvFusion (Native FP32) Seed 0
        pf_s0 = [s for s in main_baselines["provfusion"][ds]["native"]["seeds"] if s["seed"] == 0][0]
        pf_vt_s0 = [s for s in verified_tput["four_system_comparison"][ds]["ProvFusion"]["per_seed"] if s["seed"] == 0][0]
        # 4. MSTC-PIDS standardized benchmark & production Seed 0 efficiency
        mstc_bench = table2_bench["models"]["mstc_ours"][ds]
        mstc_prod_s0 = [s for s in local_3seed["methods"]["MSTC-PIDS"][ds]["seeds"] if s["seed"] == 0][0]

        out["detection_table2"][ds] = {
            "ORTHRUS_VMO": {
                "seed": 0,
                "tp": orth_s0["metrics"]["tp"],
                "fp": orth_s0["metrics"]["fp"],
                "tn": orth_s0["metrics"]["tn"],
                "fn": orth_s0["metrics"]["fn"],
                "precision": orth_s0["metrics"]["precision"],
                "recall": orth_s0["metrics"]["recall"],
                "f1": orth_s0["metrics"]["f1"],
                "mcc": orth_s0["metrics"]["mcc"],
                "auroc": orth_s0["metrics"]["auroc"],
                "auprc": orth_s0["metrics"]["auprc"],
                "adp": orth_s0["metrics"]["adp"],
                "val_50_50_fp": orth_s0["metrics"]["val_50_50_fp"],
                "source": str(LOCAL_3SEED_JSON),
            },
            "VELOX": {
                "seed": 0,
                "tp": vel_s0["tp"],
                "fp": vel_s0["fp"],
                "fn": vel_s0["fn"],
                "precision": vel_s0["prec"],
                "recall": vel_s0["rec"],
                "f1": vel_s0["f1"],
                "mcc": vel_s0["mcc"],
                "auroc": vel_s0["auroc"],
                "auprc": vel_s0["auprc"],
                "adp": vel_s0["adp"],
                "val_50_50_fp": None,
                "source": str(MAIN_BASELINES_JSON),
            },
            "ProvFusion_FP32": {
                "seed": 0,
                "tp": pf_s0["tp"],
                "fp": pf_s0["fp"],
                "fn": pf_s0["fn"],
                "precision": pf_s0["prec"],
                "recall": pf_s0["rec"],
                "f1": pf_s0["f1"],
                "mcc": pf_s0["mcc"],
                "auroc": pf_s0["auroc"],
                "auprc": pf_s0["auprc"],
                "adp": pf_s0["adp"],
                "val_50_50_fp": None,
                "source": str(MAIN_BASELINES_JSON),
            },
        }

        # Filter RSS rows for this dataset
        ds_rss = [r for r in rss_rows if r["dataset"] == ds]

        out["efficiency_table3"][ds] = {
            "ORTHRUS_VMO": {
                "has_seed0_timing_vram": True,
                "seed0": {
                    "epochs": 6,
                    "train_wall_sec": orth_s0["efficiency"]["train_wall_sec"],
                    "infer_sec": orth_s0["efficiency"]["infer_sec"],
                    "infer_ev_s": orth_s0["efficiency"]["infer_ev_s"],
                    "infer_wall_sec_total": orth_s0["efficiency"].get("infer_wall_sec_total"),
                    "train_alloc_mib": orth_s0["efficiency"]["peak_vram_train_alloc_mib"],
                    "train_resv_mib": orth_s0["efficiency"]["peak_vram_train_resv_mib"],
                    "eval_alloc_mib": orth_s0["efficiency"]["peak_vram_infer_alloc_mib"],
                    "eval_resv_mib": orth_s0["efficiency"]["peak_vram_infer_resv_mib"],
                },
                "host_rss_seed0_status": "LOWER_BOUND_ONLY_10S_POLLING (train >=4.73 GiB, eval >=4.03 GiB)" if ds == "THEIA_E3" else "NOT_RECORDED",
                "3seed_mean_ref": verified_tput["four_system_comparison"][ds]["Native_ORTHRUS"]["aggregate"],
            },
            "VELOX": {
                "has_seed0_timing_vram": True,
                "seed0": {
                    "epochs": 8,
                    "train_wall_sec": vel_s0["timing"]["train_wall_sec"],
                    "train_epoch_mean_sec": vel_s0["timing"]["train_epoch_mean_sec"],
                    "infer_compute_sec": vel_s0["timing"]["infer_test_compute_sec"],
                    "infer_wall_sec": vel_s0["timing"]["infer_test_wall_sec"],
                    "infer_ev_s_compute_velox_edges": vel_s0["timing"]["infer_ev_s_compute"],
                    "infer_ev_s_wall_velox_edges": vel_s0["timing"]["infer_ev_s_wall"],
                    "infer_ev_s_compute_ref_edges": float(velox_csv_s0[ds]["recalc_ev_s_compute_ref_edges_rounded_t"]),
                    "infer_ev_s_wall_ref_edges": float(velox_csv_s0[ds]["recalc_ev_s_wall_ref_edges_rounded_t"]),
                    "train_alloc_mib": vel_s0["timing"]["peak_train_gpu_alloc_mib"],
                    "train_resv_mib": vel_s0["timing"]["peak_train_gpu_resv_mib"],
                    "eval_alloc_mib": vel_s0["timing"]["peak_infer_gpu_alloc_mib"],
                    "eval_resv_mib": vel_s0["timing"]["peak_infer_gpu_resv_mib"],
                    "io_stall_outlier": velox_csv_s0[ds]["io_stall_outlier"],
                },
                "host_rss_seed0_status": "VERIFIED_KERNEL_RU_MAXRSS (44,820.01 MiB = 43.77 GiB)" if ds == "THEIA_E5" else "NOT_RECORDED",
            },
            "ProvFusion_FP32": {
                "has_seed0_timing_vram": True,
                "seed0": {
                    "mae_train_sec": pf_s0["timing"]["mae_train_sec"],
                    "lp_train_sec": pf_lp_s0[ds]["lp_train_sec"],
                    "train_total_sec": round(pf_s0["timing"]["mae_train_sec"] + pf_lp_s0[ds]["lp_train_sec"], 4),
                    "infer_sec": pf_vt_s0["reported_infer_sec"],
                    "infer_breakdown": {
                        "embed_sec_train_val_test": pf_vt_s0["embed_sec_train_val_test"],
                        "lp_infer_test_sec": pf_vt_s0["lp_infer_test_sec"],
                        "knn_sec_val_and_test": pf_vt_s0["knn_sec_val_and_test"],
                        "agg_sec_val_and_test": pf_vt_s0["agg_sec_val_and_test"],
                        "eval_voting_sec_excluded": pf_vt_s0["eval_voting_sec_excluded"],
                    },
                    "infer_ev_s_raw": pf_vt_s0["infer_ev_s_raw"],
                    "infer_ev_s_dgl": pf_vt_s0["infer_ev_s_dgl"],
                    "mae_train_alloc_mib": pf_s0["timing"]["peak_vram_mae_train_alloc_mib"],
                    "mae_train_resv_mib": pf_s0["timing"]["peak_vram_mae_train_resv_mib"],
                    "overall_eval_alloc_mib": pf_s0["timing"]["peak_vram_overall_alloc_mib"],
                    "overall_eval_resv_mib": pf_s0["timing"]["peak_vram_overall_resv_mib"],
                },
                "host_rss_seed0_status": "NOT_RECORDED (E5 Seed 1=23.13 GiB, Seed 2=23.15 GiB only; E3 none)",
            },
            "MSTC_PIDS": {
                "has_seed0_standardized_benchmark": True,
                "standardized_gpu0_exclusive_seed0": {
                    "epochs": 12,
                    "train_sec_per_epoch": mstc_bench["train_sec_per_epoch"],
                    "val_sec_per_epoch": mstc_bench["val_sec_per_epoch"],
                    "train_12ep_pure_sec": round(12.0 * mstc_bench["train_sec_per_epoch"], 3),
                    "train_12ep_with_val_sec": round(12.0 * (mstc_bench["train_sec_per_epoch"] + mstc_bench["val_sec_per_epoch"]), 3),
                    "train_ev_s": mstc_bench["train_ev_s"],
                    "infer_sec": mstc_bench["infer_sec"],
                    "infer_ev_s": mstc_bench["infer_ev_s"],
                    "train_alloc_mib": mstc_bench["peak_vram_train_allocated_mib"],
                    "train_resv_mib": mstc_bench["peak_vram_train_reserved_mib"],
                    "eval_alloc_mib": mstc_bench["peak_vram_infer_allocated_mib"],
                    "eval_resv_mib": mstc_bench["peak_vram_infer_reserved_mib"],
                    "host_rss_bench_train_gib": 3.66 if ds == "THEIA_E3" else 6.58,
                    "host_rss_bench_eval_gib": 5.23 if ds == "THEIA_E3" else 10.02,
                },
                "production_seed0_non_isolated": {
                    "train_wall_sec": mstc_prod_s0["efficiency"]["train_wall_sec"],
                    "infer_sec": mstc_prod_s0["efficiency"]["infer_sec"],
                    "infer_ev_s": mstc_prod_s0["efficiency"]["infer_ev_s"],
                    "train_alloc_mib": mstc_prod_s0["efficiency"]["peak_vram_train_alloc_mib"],
                    "train_resv_mib": mstc_prod_s0["efficiency"]["peak_vram_train_resv_mib"],
                    "eval_alloc_mib": mstc_prod_s0["efficiency"]["peak_vram_infer_alloc_mib"],
                    "eval_resv_mib": mstc_prod_s0["efficiency"]["peak_vram_infer_resv_mib"],
                    "host_rss_prod_train_gib": 3.77 if ds == "THEIA_E3" else 6.61,
                    "host_rss_prod_eval_gib": 5.26 if ds == "THEIA_E3" else 10.01,
                },
            },
            "rss_records_count": len(ds_rss),
        }
    return out


def main() -> None:
    t_start = perf_counter()
    print("=== Single-Seed (Seed 0) Pure-CPU Read-Only Audit: alpha=1.05 vs alpha=1.00 ===", flush=True)

    # Part 1: Baselines Seed 0
    print("\n--- [Part 1] Extracting Baselines Seed 0 (Table 2 & Table 3) ---", flush=True)
    baselines_s0 = extract_baselines_seed0()

    # Load dataset contexts (pure CPU)
    contexts = {ds: load_dataset_context(ds) for ds in DATASETS}
    kw_a100 = load_frozen_detector_kwargs(alpha=1.00)
    kw_a105 = load_frozen_detector_kwargs(alpha=1.05)

    # Cache inventory tracking
    cache_inventory: list[dict[str, Any]] = []

    def check_cache(tag: str, run_dir: Path) -> bool:
        val_p = run_dir / "frozen" / "normal_val_raw.npz"
        test_p = run_dir / "test_eval" / "test_event_scores.npz"
        ok = val_p.exists() and test_p.exists()
        cache_inventory.append({
            "tag": tag,
            "run_dir": str(run_dir),
            "val_npz_exists": val_p.exists(),
            "test_npz_exists": test_p.exists(),
            "ready": ok,
        })
        return ok

    # Part 2.1 & 2.5: MSTC-PIDS Main Row + Alpha Sweep + Fig 5 Case Study
    print("\n--- [Part 2.1 & 2.5] Recomputing MSTC-PIDS Seed 0 Main Row, Alpha Sweep & Fig 5 Cases ---", flush=True)
    alpha_vals = [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15]
    alpha_variants = [
        (f"alpha_{a:.2f}", "peak_anchor", "val_max", a) for a in alpha_vals
    ] + [
        ("val_top2_1.00", "peak_anchor", "val_top2", 1.00),
        ("val_top2_1.05", "peak_anchor", "val_top2", 1.05),
        ("val_top3_1.00", "peak_anchor", "val_top3", 1.00),
        ("val_top3_1.05", "peak_anchor", "val_top3", 1.05),
        ("subgraph_vmax_only", "subgraph_vmax_only", None, 1.00),
    ]

    mstc_main_s0: dict[str, Any] = {}
    fig5_cases: dict[str, Any] = {}

    for ds_name in DATASETS:
        ds = contexts[ds_name]
        p21_dir = P21_ROOT / ds_name / "seed0-12epoch-20261122"
        assert check_cache(f"MSTC_Full_P21_{ds_name}_seed0", p21_dir)
        p21_scores = load_loss_type_arrays(p21_dir, ds)

        vres, diag = run_gating_variants_on_cached_detect(
            ds, p21_scores, kw_a100, alpha_variants, return_test_output=True
        )
        out_test = diag.pop("_out_test")
        diag.pop("_det")

        mstc_main_s0[ds_name] = {
            "alpha_1.00": vres["alpha_1.00"],
            "alpha_1.05": vres["alpha_1.05"],
            "alpha_sweep": vres,
            "tail_diagnostics": diag,
        }
        fig5_cases[ds_name] = extract_fig5_case_details(ds, out_test, diag["val_max"], diag["tau_ev"])

        m105 = vres["alpha_1.05"]
        m100 = vres["alpha_1.00"]
        print(
            f"  [{ds_name} Main Seed0] a=1.05: {m105['tp']}/{m105['fp']} Prec={m105['precision']:.4f} "
            f"Rec={m105['recall']:.4f} F1={m105['f1']:.4f} MCC={m105['mcc']:.4f} ADP={m105['adp']:.4f} V50={m105['val_50_50_fp']} | "
            f"a=1.00: {m100['tp']}/{m100['fp']} Prec={m100['precision']:.4f} MCC={m100['mcc']:.4f} V50={m100['val_50_50_fp']}",
            flush=True,
        )

    # Assert exact user targets for alpha=1.05
    e3_105 = mstc_main_s0["THEIA_E3"]["alpha_1.05"]
    e5_105 = mstc_main_s0["THEIA_E5"]["alpha_1.05"]
    assert e3_105["tp"] == 18 and e3_105["fp"] == 2
    assert abs(e3_105["precision"] - 0.9000) < 1e-4
    assert abs(e3_105["recall"] - 0.152542) < 1e-4
    assert abs(e3_105["mcc"] - 0.370491) < 1e-4
    assert e3_105["val_50_50_fp"] == 0
    assert e5_105["tp"] == 4 and e5_105["fp"] == 0
    assert abs(e5_105["precision"] - 1.0000) < 1e-4
    assert abs(e5_105["recall"] - 0.057971) < 1e-4
    assert abs(e5_105["mcc"] - 0.240761) < 1e-4
    assert e5_105["val_50_50_fp"] == 0
    print("[VERIFY PASS] Table 2 Seed 0 @ alpha=1.05 exact targets confirmed on E3 & E5!", flush=True)

    # Part 2.2: Table 4 Progressive & Leave-One-Out Ablations
    print("\n--- [Part 2.2] Recomputing Table 4 Ablations (alpha=1.05 vs 1.00) ---", flush=True)
    table4_ablation: dict[str, Any] = {}
    for ds_name in DATASETS:
        ds = contexts[ds_name]
        p21_dir = P21_ROOT / ds_name / "seed0-12epoch-20261122"
        van_dir = FINAL_ARTIFACT_ROOT / "backbone_mstc_vanilla" / ds_name / "seed0-12epoch"
        wo_nc_dir = FINAL_ARTIFACT_ROOT / "ablation_wo_norm_colddrop" / ds_name / "seed0-12epoch"
        wo_sh_dir = FINAL_ARTIFACT_ROOT / "ablation_wo_semhead" / ds_name / "seed0-12epoch"
        assert check_cache(f"MSTC_Vanilla_{ds_name}_seed0", van_dir)
        assert check_cache(f"Ablation_wo_NormColdDrop_{ds_name}_seed0", wo_nc_dir)
        assert check_cache(f"Ablation_wo_SemHead_{ds_name}_seed0", wo_sh_dir)

        p21_scores = load_loss_type_arrays(p21_dir, ds)
        van_scores = load_loss_type_arrays(van_dir, ds)
        wo_nc_scores = load_loss_type_arrays(wo_nc_dir, ds)
        wo_sh_scores = load_loss_type_arrays(wo_sh_dir, ds)

        van_node = eval_vanilla_node_level(ds, van_scores)
        p21_raw_node = eval_vanilla_node_level(ds, p21_scores)
        kw_no_cosub = dict(kw_a100, use_asym_attr=True, use_co_subgraph=False)
        p21_asym_vmo = eval_co_anomaly_full(ds, p21_scores, kw_no_cosub, decision_override="VMaxOnly", stratified_adp=False)
        p21_asym_km = eval_co_anomaly_full(ds, p21_scores, kw_no_cosub, decision_override="VMax+KM", stratified_adp=False)
        p21_sg_vmo = eval_co_anomaly_full(ds, p21_scores, kw_a100, decision_override="Subgraph_VMaxOnly", stratified_adp=True)

        full_100 = eval_co_anomaly_full(ds, p21_scores, kw_a100, stratified_adp=True)
        full_105 = eval_co_anomaly_full(ds, p21_scores, kw_a105, stratified_adp=True)

        wo_nc_vars, wo_nc_diag = run_gating_variants_on_cached_detect(
            ds, wo_nc_scores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
        )
        wo_sh_vars, wo_sh_diag = run_gating_variants_on_cached_detect(
            ds, wo_sh_scores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
        )

        kw_wo_asym_100 = dict(kw_a100, use_asym_attr=False, subgraph_gating_mode="peak_anchor_raw", peak_anchor_alpha=1.00)
        kw_wo_asym_105 = dict(kw_a105, use_asym_attr=False, subgraph_gating_mode="peak_anchor_raw", peak_anchor_alpha=1.05)
        wo_asym_100 = eval_co_anomaly_full(ds, p21_scores, kw_wo_asym_100, stratified_adp=True)
        wo_asym_105 = eval_co_anomaly_full(ds, p21_scores, kw_wo_asym_105, stratified_adp=True)

        # Also check node-level VMaxOnly at 1.05x for w/o CoSubgraph? Wait: VMaxOnly is literally > 1.00*val_max (no subgraph peak anchor),
        # but let's also compute node-level asym > 1.05*val_max as a diagnostic reference!
        det_asym_ref = make_detector(ds, kw_no_cosub)
        det_asym_ref.fit_val(
            ds["val_src"], ds["val_dst"], ds["val_t"], p21_scores["val_lt"],
            ds["node_types"], ds["val_tpls"],
            split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
        )
        out_asym_ref = det_asym_ref.detect(
            ds["test_src"], ds["test_dst"], ds["test_t"], p21_scores["test_lt"],
            ds["node_types"], ds["test_tpls"],
            return_subgraph_details=False,
            split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
        )
        y_hat_node105 = (out_asym_ref["node_asym_max"] > 1.05 * float(det_asym_ref.val_max_node_asym_)).astype(np.int8)
        m_node105 = compute_classification_metrics(ds["test_y_true"], y_hat_node105, out_asym_ref["node_scores"])

        table4_ablation[ds_name] = {
            "progressive_ladder": [
                {"step": "0a", "variant": "Vanilla MSTC (VMax+KM)", "metrics": van_node["VMax+KM"]},
                {"step": "0b", "variant": "Vanilla MSTC (VMaxOnly)", "metrics": van_node["VMaxOnly"]},
                {"step": "1a", "variant": "+ I1: SemNorm+Cold-Drop+SemHead (VMax+KM)", "metrics": p21_raw_node["VMax+KM"]},
                {"step": "1b", "variant": "+ I1: SemNorm+Cold-Drop+SemHead (VMaxOnly)", "metrics": p21_raw_node["VMaxOnly"]},
                {"step": "2a", "variant": "+ I1+I2: + AsymAttr (VMax+KM)", "metrics": p21_asym_km},
                {"step": "2b", "variant": "+ I1+I2: + AsymAttr (VMaxOnly)", "metrics": p21_asym_vmo},
                {"step": "3a", "variant": "+ I1+I2+I3a: + CoSubgraph (Subgraph_VMaxOnly)", "metrics": p21_sg_vmo},
                {"step": "3b_100", "variant": "+ I1+I2+I3b: Full Framework (alpha=1.00)", "metrics": full_100},
                {"step": "3b_105", "variant": "+ I1+I2+I3b: Full Framework (alpha=1.05)", "metrics": full_105},
            ],
            "leave_one_out": {
                "Full Framework (Ours)": {"alpha_1.00": full_100, "alpha_1.05": full_105},
                "w/o Norm & Cold-Drop": {"alpha_1.00": wo_nc_vars["alpha_1.00"], "alpha_1.05": wo_nc_vars["alpha_1.05"], "tail_diagnostics": wo_nc_diag},
                "w/o SemHead": {"alpha_1.00": wo_sh_vars["alpha_1.00"], "alpha_1.05": wo_sh_vars["alpha_1.05"], "tail_diagnostics": wo_sh_diag},
                "w/o AsymAttr": {"alpha_1.00": wo_asym_100, "alpha_1.05": wo_asym_105},
                "w/o CoSubgraph (VMaxOnly)": {
                    "alpha_1.00": p21_asym_vmo,
                    "alpha_1.05": p21_asym_vmo,
                    "node_1.05x_diagnostic": {
                        "tp": int(m_node105["tp"]), "fp": int(m_node105["fp"]),
                        "precision": finite_or_none(m_node105["precision"]),
                        "recall": finite_or_none(m_node105["recall"]),
                        "f1": finite_or_none(m_node105["f1"]),
                        "mcc": finite_or_none(m_node105["mcc"]),
                    },
                },
            },
        }
        print(
            f"  [Table 4 {ds_name}] Full(1.05)={full_105['tp']}/{full_105['fp']} MCC={full_105['mcc']:.4f} | "
            f"wo_NC(1.05)={wo_nc_vars['alpha_1.05']['tp']}/{wo_nc_vars['alpha_1.05']['fp']} MCC={finite_or_zero(wo_nc_vars['alpha_1.05']['mcc']):.4f} | "
            f"wo_SH(1.05)={wo_sh_vars['alpha_1.05']['tp']}/{wo_sh_vars['alpha_1.05']['fp']} MCC={finite_or_zero(wo_sh_vars['alpha_1.05']['mcc']):.4f} | "
            f"wo_Asym(1.05)={wo_asym_105['tp']}/{wo_asym_105['fp']} MCC={finite_or_zero(wo_asym_105['mcc']):.4f}",
            flush=True,
        )

    # Part 2.3: Table 5 Backbone Replacement
    print("\n--- [Part 2.3] Recomputing Table 5 Backbones (alpha=1.05 vs 1.00) ---", flush=True)
    backbone_specs = [
        ("GraphSAGE", FINAL_ARTIFACT_ROOT / "backbone_graphsage_vanilla", FINAL_ARTIFACT_ROOT / "backbone_graphsage_ours"),
        ("GATv2", FINAL_ARTIFACT_ROOT / "backbone_gatv2_vanilla", FINAL_ARTIFACT_ROOT / "backbone_gatv2_ours"),
        ("GraphTransformer", FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_vanilla", FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_ours"),
        ("MSTC", FINAL_ARTIFACT_ROOT / "backbone_mstc_vanilla", None),
    ]
    table5_backbones: dict[str, Any] = {"THEIA_E3": {}, "THEIA_E5": {}}
    for ds_name in DATASETS:
        ds = contexts[ds_name]
        for bname, van_root, ours_root in backbone_specs:
            van_dir = van_root / ds_name / "seed0-12epoch"
            ours_dir = (P21_ROOT / ds_name / "seed0-12epoch-20261122") if ours_root is None else (ours_root / ds_name / "seed0-12epoch")
            if bname != "MSTC":
                assert check_cache(f"Backbone_{bname}_Vanilla_{ds_name}_seed0", van_dir)
                assert check_cache(f"Backbone_{bname}_Ours_{ds_name}_seed0", ours_dir)
            van_scores = load_loss_type_arrays(van_dir, ds)
            ours_scores = load_loss_type_arrays(ours_dir, ds)

            van_res = eval_vanilla_node_level(ds, van_scores)
            ours_vars, diag = run_gating_variants_on_cached_detect(
                ds, ours_scores, kw_a100,
                [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)],
            )
            table5_backbones[ds_name][bname] = {
                "vanilla_vmax_km": van_res["VMax+KM"],
                "vanilla_vmax_only": van_res["VMaxOnly"],
                "ours_alpha_1.00": ours_vars["alpha_1.00"],
                "ours_alpha_1.05": ours_vars["alpha_1.05"],
                "tail_diagnostics": diag,
            }
            print(
                f"  [Table 5 {ds_name} {bname}] a=1.05: {ours_vars['alpha_1.05']['tp']}/{ours_vars['alpha_1.05']['fp']} "
                f"MCC={ours_vars['alpha_1.05']['mcc']} V50={ours_vars['alpha_1.05']['val_50_50_fp']} | "
                f"a=1.00: {ours_vars['alpha_1.00']['tp']}/{ours_vars['alpha_1.00']['fp']} | "
                f"gt_pk/vmax={diag['best_gt_subgraph_peak_over_val_max']} | ben_pk/vmax={diag['best_benign_subgraph_peak_over_val_max']}",
                flush=True,
            )

    # Part 2.4: Table 6(b) Hub/Bridge sensitivity & Table 6(c) Protocol/LS/Route2
    print("\n--- [Part 2.4] Recomputing Table 6(b) & 6(c) (alpha=1.05 vs 1.00) ---", flush=True)
    hub_vals = [80, 100, 120, 150, 180, 200, 220, 250, 300, 500]
    bridge_vals = [2, 3, 5, 8, 10, 20, 50]

    table6_sensitivity: dict[str, Any] = {
        "hub_sweep": {"THEIA_E3": [], "THEIA_E5": []},
        "bridge_sweep": {"THEIA_E3": [], "THEIA_E5": []},
        "protocol_and_strategy": {"THEIA_E3": {}, "THEIA_E5": {}},
    }

    # Load archived Plan A tables & Route 2 probe metrics for cross-check & Route 2 fallback
    plan_a_archived = json.loads(PLAN_A_TABLES_JSON.read_text(encoding="utf-8"))
    route2_archived = json.loads(ROUTE2_PROBE_JSON.read_text(encoding="utf-8"))

    for ds_name in DATASETS:
        ds = contexts[ds_name]
        p21_dir = P21_ROOT / ds_name / "seed0-12epoch-20261122"
        p22_dir = P22_ROOT / ds_name / "seed0-12epoch-20261122"
        p2_dual_dir = P2_DUAL_ROOT / ds_name / "seed0-12epoch-paper-w2v"
        assert check_cache(f"P22_LabelSmooth001_{ds_name}_seed0", p22_dir)
        assert check_cache(f"Protocol2_PaperW2V_{ds_name}_seed0", p2_dual_dir)

        p21_scores = load_loss_type_arrays(p21_dir, ds)
        p22_scores = load_loss_type_arrays(p22_dir, ds)
        p2_dual_scores = load_loss_type_arrays(p2_dual_dir, ds)

        # Hub sweep
        for hval in hub_vals:
            hkw = dict(kw_a100, hub_degree_threshold=hval)
            hres, _ = run_gating_variants_on_cached_detect(
                ds, p21_scores, hkw,
                [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)],
            )
            table6_sensitivity["hub_sweep"][ds_name].append({
                "hub_degree_threshold": hval,
                "alpha_1.00": hres["alpha_1.00"],
                "alpha_1.05": hres["alpha_1.05"],
            })

        # Bridge sweep
        for bval in bridge_vals:
            bkw = dict(kw_a100, bridge_max_deg=bval)
            bres, _ = run_gating_variants_on_cached_detect(
                ds, p21_scores, bkw,
                [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)],
            )
            table6_sensitivity["bridge_sweep"][ds_name].append({
                "bridge_max_deg": bval,
                "alpha_1.00": bres["alpha_1.00"],
                "alpha_1.05": bres["alpha_1.05"],
            })

        # Protocol 1, Protocol 2, P2.2 Label Smoothing 0.01
        p21_dp, p21_diag = run_gating_variants_on_cached_detect(
            ds, p21_scores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
        )
        p2_dual_dp, p2_dual_diag = run_gating_variants_on_cached_detect(
            ds, p2_dual_scores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
        )
        p22_dp, p22_diag = run_gating_variants_on_cached_detect(
            ds, p22_scores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
        )

        table6_sensitivity["protocol_and_strategy"][ds_name] = {
            "Protocol 1 (train_only, type_ls=0.0)": {"alpha_1.00": p21_dp["alpha_1.00"], "alpha_1.05": p21_dp["alpha_1.05"], "tail_diagnostics": p21_diag, "source": "recomputed_from_npz"},
            "Protocol 2 (paper_w2v reuse)": {"alpha_1.00": p2_dual_dp["alpha_1.00"], "alpha_1.05": p2_dual_dp["alpha_1.05"], "tail_diagnostics": p2_dual_diag, "source": "recomputed_from_npz"},
            "P2.2 Control (Label Smoothing 0.01)": {"alpha_1.00": p22_dp["alpha_1.00"], "alpha_1.05": p22_dp["alpha_1.05"], "tail_diagnostics": p22_diag, "source": "recomputed_from_npz"},
        }

        # Route 2 gamma=0.25 and 0.50
        ds_short = "E3" if ds_name == "THEIA_E3" else "E5"
        for gamma_val, g_suffix in ((0.25, "gamma025"), (0.50, "gamma050")):
            gtag = f"{ds_short}_{g_suffix}"
            rdir = ROUTE2_TMP_ROOT / gtag
            has_npz = check_cache(f"Route2_{gtag}_seed0", rdir)
            if has_npz:
                rscores = load_loss_type_arrays(rdir, ds)
                rres, rdiag = run_gating_variants_on_cached_detect(
                    ds, rscores, kw_a100, [("alpha_1.00", "peak_anchor", "val_max", 1.00), ("alpha_1.05", "peak_anchor", "val_max", 1.05)]
                )
                table6_sensitivity["protocol_and_strategy"][ds_name][f"Route 2 (gamma={gamma_val:.2f})"] = {
                    "alpha_1.00": rres["alpha_1.00"],
                    "alpha_1.05": rres["alpha_1.05"],
                    "tail_diagnostics": rdiag,
                    "source": "recomputed_from_npz",
                }
            else:
                # Pull from archived plan_a_alpha100_all_tables.json & cross-verify against probe_metrics.json
                arch_pa = plan_a_archived["route2_negative_ablation_audit"]["probes"][gtag]
                arch_pm = route2_archived["probes"][gtag]
                assert arch_pa["alpha_1.05"]["tp"] == arch_pm["detection"]["tp"]
                assert arch_pa["alpha_1.05"]["fp"] == arch_pm["detection"]["fp"]
                assert arch_pa["alpha_1.05"]["val_50_50_fp"] == arch_pm["detection"]["val_50_50_fp"]
                table6_sensitivity["protocol_and_strategy"][ds_name][f"Route 2 (gamma={gamma_val:.2f})"] = {
                    "alpha_1.00": arch_pa["alpha_1.00"],
                    "alpha_1.05": arch_pa["alpha_1.05"],
                    "tail_diagnostics": arch_pa["tail_diagnostics"],
                    "source": "archived_verified_dual_json (tmp npz cleared; verified plan_a_alpha100_all_tables.json == probe_metrics.json)",
                }

        print(f"  [Table 6 {ds_name}] Hub/Bridge/Protocol/Route2 completed!", flush=True)

    # Cross-verification against archived JSONs (plan_a_alpha100_all_tables.json & all_experiments_metrics.json)
    print("\n--- [Cross-Check] Verifying exact match against archived JSONs ---", flush=True)
    all_exp = json.loads(ALL_EXP_JSON.read_text(encoding="utf-8"))
    consistency_checks: list[dict[str, Any]] = []

    def add_check(name: str, obs: Any, ref: Any, tol: float = 1e-6) -> None:
        if obs is None and ref is None:
            ok = True
        elif isinstance(obs, (int, float)) and isinstance(ref, (int, float)):
            ok = math.isclose(float(obs), float(ref), rel_tol=0.0, abs_tol=tol)
        else:
            ok = (obs == ref)
        consistency_checks.append({"check": name, "observed": obs, "archived": ref, "pass": ok})
        if not ok:
            print(f"  [MISMATCH] {name}: obs={obs} vs ref={ref}", flush=True)

    for ds_name in DATASETS:
        # Check Table 4 LOO against plan_a_alpha100_all_tables.json (both 1.00 & 1.05)
        for vname in ("Full Framework (Ours)", "w/o Norm & Cold-Drop", "w/o SemHead", "w/o AsymAttr", "w/o CoSubgraph (VMaxOnly)"):
            for ak in ("alpha_1.00", "alpha_1.05"):
                obs = table4_ablation[ds_name]["leave_one_out"][vname][ak]
                ref = plan_a_archived["table3_module_ablation"][ds_name]["leave_one_out"][vname][ak]
                add_check(f"T4_{ds_name}_{vname}_{ak}_tp", obs["tp"], ref["tp"], 0)
                add_check(f"T4_{ds_name}_{vname}_{ak}_fp", obs["fp"], ref["fp"], 0)
                add_check(f"T4_{ds_name}_{vname}_{ak}_mcc", obs["mcc"], ref["mcc"], 1e-9)
                add_check(f"T4_{ds_name}_{vname}_{ak}_adp", obs["adp"], ref["adp"], 1e-9)

        # Check Table 5 backbones against plan_a_alpha100_all_tables.json
        for bname in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            for ak_obs, ak_ref in (("ours_alpha_1.00", "ours_alpha_1.00"), ("ours_alpha_1.05", "ours_alpha_1.05")):
                obs = table5_backbones[ds_name][bname][ak_obs]
                ref = plan_a_archived["table4_encoder_synergy"][ds_name][bname][ak_ref]
                add_check(f"T5_{ds_name}_{bname}_{ak_obs}_tp", obs["tp"], ref["tp"], 0)
                add_check(f"T5_{ds_name}_{bname}_{ak_obs}_fp", obs["fp"], ref["fp"], 0)
                add_check(f"T5_{ds_name}_{bname}_{ak_obs}_mcc", obs["mcc"], ref["mcc"], 1e-9)

        # Check Table 6(b) Hub & Bridge sweeps against plan_a_alpha100_all_tables.json
        for i, hrow in enumerate(table6_sensitivity["hub_sweep"][ds_name]):
            ref100 = plan_a_archived["table5_sensitivity_and_dual_protocol"]["hub_sweep_alpha100_p21"][ds_name][i]
            ref105 = plan_a_archived["table5_sensitivity_and_dual_protocol"]["hub_sweep_alpha105_p21"][ds_name][i]
            add_check(f"T6b_hub{hrow['hub_degree_threshold']}_{ds_name}_100_tp_fp", (hrow["alpha_1.00"]["tp"], hrow["alpha_1.00"]["fp"]), (ref100["tp"], ref100["fp"]))
            add_check(f"T6b_hub{hrow['hub_degree_threshold']}_{ds_name}_105_tp_fp", (hrow["alpha_1.05"]["tp"], hrow["alpha_1.05"]["fp"]), (ref105["tp"], ref105["fp"]))

        for i, brow in enumerate(table6_sensitivity["bridge_sweep"][ds_name]):
            ref100 = plan_a_archived["table5_sensitivity_and_dual_protocol"]["bridge_sweep_alpha100_p21"][ds_name][i]
            ref105 = plan_a_archived["table5_sensitivity_and_dual_protocol"]["bridge_sweep_alpha105_p21"][ds_name][i]
            add_check(f"T6b_br{brow['bridge_max_deg']}_{ds_name}_100_tp_fp", (brow["alpha_1.00"]["tp"], brow["alpha_1.00"]["fp"]), (ref100["tp"], ref100["fp"]))
            add_check(f"T6b_br{brow['bridge_max_deg']}_{ds_name}_105_tp_fp", (brow["alpha_1.05"]["tp"], brow["alpha_1.05"]["fp"]), (ref105["tp"], ref105["fp"]))

        # Check all_experiments_metrics.json (alpha=1.05) on ablations
        for k_obs, k_ae in (
            ("Full Framework (Ours)", "full_framework"),
            ("w/o Norm & Cold-Drop", "wo_norm_colddrop"),
            ("w/o SemHead", "wo_semhead"),
            ("w/o AsymAttr", "wo_asym_attr"),
        ):
            obs = table4_ablation[ds_name]["leave_one_out"][k_obs]["alpha_1.05"]
            ref = all_exp["ablations"][k_ae][ds_name]
            add_check(f"AE105_{ds_name}_{k_ae}_tp", obs["tp"], ref["tp"], 0)
            add_check(f"AE105_{ds_name}_{k_ae}_fp", obs["fp"], ref["fp"], 0)
            add_check(f"AE105_{ds_name}_{k_ae}_mcc", obs["mcc"], ref["mcc"], 1e-6)

    n_pass = sum(1 for c in consistency_checks if c["pass"])
    n_tot = len(consistency_checks)
    print(f"[Cross-Check] {n_pass}/{n_tot} assertions PASSED!", flush=True)
    assert n_pass == n_tot, f"Some consistency checks failed: {[c for c in consistency_checks if not c['pass']]}"

    # Save master JSON output
    output_doc = {
        "meta": {
            "mode": "pure_cpu_readonly",
            "seed": 0,
            "candidates": ["alpha=1.05 x VAL_max", "alpha=1.00 x VAL_max"],
            "elapsed_sec": round(perf_counter() - t_start, 2),
            "consistency_checks_passed": f"{n_pass}/{n_tot}",
        },
        "cache_inventory": cache_inventory,
        "baselines_seed0": baselines_s0,
        "mstc_main_seed0": mstc_main_s0,
        "table4_ablation_seed0": table4_ablation,
        "table5_backbones_seed0": table5_backbones,
        "table6_sensitivity_seed0": table6_sensitivity,
        "fig5_case_study_seed0": fig5_cases,
    }
    out_json = OUT_DIR / "single_seed0_audit_results.json"
    out_json.write_text(json.dumps(output_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {out_json} in {perf_counter() - t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
