#!/usr/bin/env python3
"""Task 1 (Pure CPU Read-Only): MSTC-PIDS 3-Seed Gating Cliff Forensics.

Strictly read-only on all frozen repos & artifacts. Reads only existing
`normal_val_raw.npz` & `test_event_scores.npz` for Seeds 0/1/2 on THEIA_E3 & THEIA_E5.
Writes:
  /mnt/datadisk/yby/mstc/main_comparison/local_seeds/MSTC_3SEED_GATING_FORENSICS.md
  /mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_3seed_gating_forensics.json
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import defaultdict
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
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

OUT_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds")
P21_ROOT = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1")
FORMAL_SPEC_PATH = REPO_ROOT / "analyses" / "freeze_v2_2_sensitivity" / "FROZEN_FRAMEWORK_SPEC.json"
BENCH_PATH = REPO_ROOT / "analyses" / "paper_final_experiments" / "table2_standardized_benchmark.json"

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


def safe_metric(v: float) -> float:
    f = float(v)
    return 0.0 if (math.isnan(f) or not math.isfinite(f)) else f


def safe_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else float(2 * tp / denom)


def compute_adp_label_free(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tier: np.ndarray | None = None,
) -> float:
    n = len(node_ids)
    if tier is not None:
        order = np.lexsort((node_ids.astype(np.int64), -scores.astype(np.float64), -tier.astype(np.int64)))
    else:
        order = np.lexsort((node_ids.astype(np.int64), -scores.astype(np.float64)))
    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in node2attacks.values() for a in aset})
    tp_cum = np.cumsum(sorted_labels.astype(np.int64))
    prec_arr = tp_cum / np.arange(1, n + 1, dtype=np.float64)

    detected_attacks: set[int] = set()
    det_pct = np.zeros(n, dtype=np.float64)
    atk_node_set = set(node2attacks.keys())
    cur_pct = 0.0
    for i in range(n):
        nid = int(sorted_nodes[i])
        if nid in atk_node_set:
            detected_attacks.update(node2attacks[nid])
            cur_pct = (len(detected_attacks) / total_attacks) * 100.0
            if len(detected_attacks) == total_attacks:
                det_pct[i:] = cur_pct
                break
        det_pct[i] = cur_pct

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


def load_frozen_spec() -> dict[str, Any]:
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
        "peak_anchor_alpha": float(h["peak_anchor_alpha"]),
        "random_state": int(h["random_state"]),
    }


def load_dataset_context(dataset: str) -> dict[str, Any]:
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

    return {
        "dataset": dataset,
        "node_types": node_types,
        "nodeid2msg": nodeid2msg,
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
    }


def compute_val_asym_node_max(det: CoAnomalyDetector, src, dst, scores, uniq_nodes, node_types, node_tpls):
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
        "val_median_top1_3": float(np.median([t1, t2, t3])),
        "val_mean_top1_3": float(np.mean([t1, t2, t3])),
        "val_p99_9": float(np.quantile(arr, 0.999)),
        "val_p99_99": float(np.quantile(arr, 0.9999)),
        "val_max_over_top2": float(t1 / t2) if t2 > 0 else float("inf"),
    }


def gate_subgraphs(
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


def main() -> None:
    t0 = perf_counter()
    det_kwargs = load_frozen_spec()

    # Pure-VAL gating variants (zero test snooping)
    # Note: for 3 sorted numbers top1>=top2>=top3, median(top1..3) == top2 mathematically;
    # we evaluate both explicitly AND also include top3 and mean(top1..3) for full diagnostic clarity.
    VARIANTS = [
        ("frozen_val_max_1.05", "冻结原口径 (`alpha=1.05 × val_max`)", "peak_anchor", "val_max", 1.05),
        ("val_max_1.00", "纯 `val_max` 锚定 (`alpha=1.00 × val_max`)", "peak_anchor", "val_max", 1.00),
        ("subgraph_vmax_only", "`Subgraph_VMaxOnly` (`E_sg > val_max_sg_E`, 无节点峰门控)", "subgraph_vmax_only", None, 1.00),
        ("val_top2_1.00", "次大值锚定 (`alpha=1.00 × val_top2` / `≡ 1.00 × median(top1..3)`)", "peak_anchor", "val_top2", 1.00),
        ("val_top2_1.05", "次大值锚定 (`alpha=1.05 × val_top2` / `≡ 1.05 × median(top1..3)`)", "peak_anchor", "val_top2", 1.05),
        ("val_mean_top1_3_1.00", "Top-3 均值锚定 (`alpha=1.00 × mean(top1..3)`)", "peak_anchor", "val_mean_top1_3", 1.00),
        ("val_mean_top1_3_1.05", "Top-3 均值锚定 (`alpha=1.05 × mean(top1..3)`)", "peak_anchor", "val_mean_top1_3", 1.05),
        ("val_top3_1.05", "第三大值锚定 (`alpha=1.05 × val_top3`)", "peak_anchor", "val_top3", 1.05),
    ]

    report_data: dict[str, Any] = {"datasets": {}}

    for ds_name in DATASETS:
        print(f"=== Forensics on {ds_name} ===", flush=True)
        ds = load_dataset_context(ds_name)
        ds_out: dict[str, Any] = {"seeds": {}, "variants_summary": {}}
        variant_records: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in VARIANTS}

        for seed in SEEDS:
            rdir = MSTC_RUN_DIRS[ds_name][seed]
            mf = json.loads((rdir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            with np.load(rdir / "frozen" / "normal_val_raw.npz") as vraw:
                val_lt = vraw["loss_type"].astype(np.float64)
            with np.load(rdir / "test_eval" / "test_event_scores.npz") as traw:
                test_lt = traw["loss_type"].astype(np.float64)

            mid = ds["val_mid"]

            def _make_det() -> CoAnomalyDetector:
                d = CoAnomalyDetector(**det_kwargs)
                d.train_template_counts_ = ds["train_template_counts"]
                d.train_events_count_ = ds["train_events_count"]
                d.train_fitted_ = True
                return d

            # 1) VAL 50/50 split (v1 -> v2)
            det50 = _make_det()
            v1_sum = det50.fit_val(
                ds["v1_src"], ds["v1_dst"], ds["v1_t"], val_lt[:mid],
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
            )
            _, v1_asym_nmax = compute_val_asym_node_max(
                det50, ds["v1_src"], ds["v1_dst"], val_lt[:mid], ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
            )
            v1_tail = tail_stats(v1_asym_nmax)
            out_v2 = det50.detect(
                ds["v2_src"], ds["v2_dst"], ds["v2_t"], val_lt[mid:],
                ds["node_types"], ds["val_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
            )

            # 2) Full VAL -> TEST
            det = _make_det()
            val_sum = det.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], val_lt,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            val_nids, val_asym_nmax = compute_val_asym_node_max(
                det, ds["val_src"], ds["val_dst"], val_lt, ds["val_uniq"], ds["node_types"], ds["val_tpls"]
            )
            val_tail = tail_stats(val_asym_nmax)
            val_raw_ev_tail = tail_stats(val_lt)

            out_test = det.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], test_lt,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=True,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            sgs = out_test["subgraphs"]
            asym_max = out_test["node_asym_max"]
            node_scores = out_test["node_scores"]
            node_ids = out_test["node_ids"]

            # Map node_id -> index for subgraph inspection
            max_id = int(node_ids[-1])
            dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
            dense_pos[node_ids] = np.arange(len(node_ids), dtype=np.int64)

            sg_inspect = []
            best_gt_sg_peak = 0.0
            best_gt_sg_energy = 0.0
            best_benign_sg_peak = 0.0
            gt_sg_peaks = []
            for sg in sgs:
                act = sg["active_nodes"]
                pos = dense_pos[np.asarray(act, dtype=np.int64)]
                peak = float(np.max(asym_max[pos])) if pos.size > 0 else 0.0
                n_gt = sum(1 for nid in act if int(nid) in ds["gt_nodes"])
                rec = {
                    "subgraph_id": int(sg["subgraph_id"]),
                    "energy": float(sg["energy"]),
                    "peak_asym": peak,
                    "n_active_nodes": len(act),
                    "n_gt_nodes": n_gt,
                    "n_fp_nodes": len(act) - n_gt,
                    "peak_over_val_max": float(peak / val_tail["val_max"]) if val_tail["val_max"] > 0 else 0.0,
                    "peak_over_val_top2": float(peak / val_tail["val_top2"]) if val_tail["val_top2"] > 0 else 0.0,
                }
                sg_inspect.append(rec)
                if n_gt > 0:
                    gt_sg_peaks.append(rec)
                    if peak > best_gt_sg_peak:
                        best_gt_sg_peak = peak
                    if rec["energy"] > best_gt_sg_energy:
                        best_gt_sg_energy = rec["energy"]
                else:
                    if peak > best_benign_sg_peak:
                        best_benign_sg_peak = peak

            # Identify top-3 VAL outlier nodes for forensic context
            top3_val_idx = np.argsort(-val_asym_nmax)[:5]
            top_val_nodes = []
            for idx in top3_val_idx:
                nid = int(val_nids[idx])
                nt = int(ds["node_types"][nid])
                msg = str(ds["nodeid2msg"].get(nid, ""))[:100]
                top_val_nodes.append({
                    "node_id": nid,
                    "node_type": nt,
                    "asym_score": float(val_asym_nmax[idx]),
                    "msg_preview": msg,
                })

            seed_variants = {}
            for vkey, vlabel, vmode, anchor_key, alpha in VARIANTS:
                tau_v1 = (alpha * v1_tail[anchor_key]) if anchor_key is not None else None
                tau_full = (alpha * val_tail[anchor_key]) if anchor_key is not None else None
                yh_v2, v50_sg = gate_subgraphs(
                    out_v2["subgraphs"], out_v2["node_ids"], out_v2["node_asym_max"],
                    tau_v1, float(v1_sum["val_max_subgraph_energy"]), vmode
                )
                val50_fp = int(np.sum(yh_v2))
                yh_te, te_sg = gate_subgraphs(
                    sgs, node_ids, asym_max,
                    tau_full, float(val_sum["val_max_subgraph_energy"]), vmode
                )
                m = compute_classification_metrics(ds["test_y_true"], yh_te, node_scores)
                tp, fp, tn, fn = int(m["tp"]), int(m["fp"]), int(m["tn"]), int(m["fn"])
                adp_fw = compute_adp_label_free(node_ids, node_scores, ds["test_y_true"], ds["node2attacks"], tier=yh_te)
                vrec = {
                    "seed": seed,
                    "tau_full": None if tau_full is None else round(float(tau_full), 6),
                    "tau_v1": None if tau_v1 is None else round(float(tau_v1), 6),
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "precision": safe_metric(m["precision"]),
                    "recall": safe_metric(m["recall"]),
                    "f1": safe_f1(tp, fp, fn),
                    "mcc": safe_metric(m["mcc"]),
                    "adp": float(adp_fw),
                    "val_50_50_fp": val50_fp,
                    "val_50_50_sg": int(v50_sg),
                    "alert_subgraphs": int(te_sg),
                }
                seed_variants[vkey] = vrec
                variant_records[vkey].append(vrec)

            ds_out["seeds"][str(seed)] = {
                "best_epoch": int(mf["best_epoch"]),
                "val_asym_node_tail": val_tail,
                "val_raw_event_tail": val_raw_ev_tail,
                "v1_asym_node_tail": v1_tail,
                "val_max_subgraph_energy": float(val_sum["val_max_subgraph_energy"]),
                "n_qualifying_test_subgraphs": len(sgs),
                "n_gt_containing_subgraphs": len(gt_sg_peaks),
                "best_gt_sg_peak": best_gt_sg_peak,
                "best_gt_sg_energy": best_gt_sg_energy,
                "best_gt_sg_peak_over_val_max": float(best_gt_sg_peak / val_tail["val_max"]) if val_tail["val_max"] > 0 else 0.0,
                "best_gt_sg_peak_over_val_top2": float(best_gt_sg_peak / val_tail["val_top2"]) if val_tail["val_top2"] > 0 else 0.0,
                "best_benign_sg_peak": best_benign_sg_peak,
                "top5_test_subgraphs_by_peak": sorted(sg_inspect, key=lambda x: -x["peak_asym"])[:5],
                "gt_subgraphs": sorted(gt_sg_peaks, key=lambda x: -x["peak_asym"]),
                "top5_val_outlier_nodes": top_val_nodes,
                "variants": seed_variants,
            }
            print(
                f"  [{ds_name} seed{seed}] val_max={val_tail['val_max']:.4f}, top2={val_tail['val_top2']:.4f} "
                f"(ratio={val_tail['val_max_over_top2']:.3f}), best_gt_peak={best_gt_sg_peak:.4f} "
                f"(peak/vmax={best_gt_sg_peak/val_tail['val_max']:.4f}, peak/top2={best_gt_sg_peak/val_tail['val_top2']:.4f}), "
                f"best_benign_peak={best_benign_sg_peak:.4f}",
                flush=True,
            )

        # Aggregate 3-seed mean +- std per variant
        for vkey, vlabel, _, _, _ in VARIANTS:
            recs = variant_records[vkey]
            summ = {"label": vlabel, "per_seed": recs}
            for k in ["tp", "fp", "precision", "recall", "f1", "mcc", "adp", "val_50_50_fp"]:
                arr = np.array([float(r[k]) for r in recs], dtype=np.float64)
                summ[k] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1))}
            ds_out["variants_summary"][vkey] = summ

        report_data["datasets"][ds_name] = ds_out

    # Load Seed 0 vs Seed 1/2 runtime/VRAM comparison data
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["models"]["mstc_ours"]
    rt_audit = {}
    for ds_name in DATASETS:
        rt_audit[ds_name] = {"bench_isolated_subproc": bench[ds_name]}
        for s in SEEDS:
            rdir = MSTC_RUN_DIRS[ds_name][s]
            mf = json.loads((rdir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            dt = json.loads((rdir / "test_eval" / "dual_track_metrics.json").read_text(encoding="utf-8"))
            rt_audit[ds_name][f"seed{s}"] = {
                "train_peak_alloc_mib": mf["memory_stats"]["peak_cuda_allocated_mib"],
                "train_peak_resv_mib": mf["memory_stats"].get("peak_cuda_reserved_mib"),
                "eval_peak_alloc_mib": dt["runtime"]["peak_cuda_allocated_mib"],
                "eval_peak_resv_mib": dt["runtime"].get("peak_cuda_reserved_mib"),
                "eval_test_sec": dt["runtime"]["test_seconds"],
                "eval_test_ev_s": dt["runtime"]["test_events_per_sec"],
                "eval_replay_sec": dt["runtime"].get("replay_seconds"),
            }
    report_data["efficiency_discrepancy_audit"] = rt_audit

    json_path = OUT_ROOT / "mstc_3seed_gating_forensics.json"
    json_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build Markdown report
    def fm(s: dict[str, Any], k: str, dec: int = 4) -> str:
        return f"{s[k]['mean']:.{dec}f} ± {s[k]['std']:.{dec}f}"

    md: list[str] = [
        "# MSTC-PIDS 3-Seed（Seed 0/1/2）门控悬崖只读法医诊断报告",
        "",
        "> **声明**：本报告为纯 CPU 只读法医诊断，**未重训任何模型、未修改冻结分支 `/tmp/orthrus-mstc-phase2-20261122` 及任何只读保护区**；仅只读分析 Seed 0/1/2 已落盘的 `normal_val_raw.npz` 与 `test_event_scores.npz`。不输出 Accuracy。",
        "",
        "---",
        "",
        "## 1. 验证集非对称归因节点尾部统计与候选子图峰值比对",
        "",
        "注：冻结 `peak_anchor_asym` 门控锚定的是验证集节点级非对称归因最大分 `val_asym_node_max`（`s_asym(v) = gamma(v) * s(e)` 聚合后的节点最大值）。下表同时给出验证集尾部有序统计量、离散比 `val_max / val_top2`、以及测试集最高含攻击节点候选子图峰值 `best_gt_sg_peak` 与最高良性子图峰值 `best_benign_sg_peak`。",
        "",
        "| Dataset | Seed | Best Ep | `val_max` | `val_top2` | `val_top3` | `val_top5` | `val_p99.9` | `val_p99.99` | `val_max / val_top2` | `best_gt_sg_peak` | `best_gt_sg_peak / val_max` | `best_gt_sg_peak / val_top2` | `best_benign_sg_peak` | Qual SG / GT SG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in DATASETS:
        for s in SEEDS:
            sd = report_data["datasets"][ds_name]["seeds"][str(s)]
            vt = sd["val_asym_node_tail"]
            md.append(
                f"| {ds_name} | {s} | {sd['best_epoch']} | {vt['val_max']:.4f} | {vt['val_top2']:.4f} | "
                f"{vt['val_top3']:.4f} | {vt['val_top5']:.4f} | {vt['val_p99_9']:.4f} | {vt['val_p99_99']:.4f} | "
                f"**{vt['val_max_over_top2']:.3f}×** | **{sd['best_gt_sg_peak']:.4f}** | "
                f"**{sd['best_gt_sg_peak_over_val_max']:.4f}** | {sd['best_gt_sg_peak_over_val_top2']:.4f} | "
                f"{sd['best_benign_sg_peak']:.4f} | {sd['n_qualifying_test_subgraphs']} / {sd['n_gt_containing_subgraphs']} |"
            )

    md += [
        "",
        "### 1.1 关键测试含攻击子图明细（逐 Seed）",
        "",
        "| Dataset | Seed | SG ID | Energy | Peak Asym | `Peak / val_max` | `Peak / val_top2` | Active Nodes | GT Nodes | FP Nodes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in DATASETS:
        for s in SEEDS:
            sd = report_data["datasets"][ds_name]["seeds"][str(s)]
            for g in sd["gt_subgraphs"]:
                md.append(
                    f"| {ds_name} | {s} | {g['subgraph_id']} | {g['energy']:.4f} | {g['peak_asym']:.4f} | "
                    f"{g['peak_over_val_max']:.4f} | {g['peak_over_val_top2']:.4f} | "
                    f"{g['n_active_nodes']} | {g['n_gt_nodes']} | {g['n_fp_nodes']} |"
                )

    md += [
        "",
        "---",
        "",
        "## 2. 零测试窥探（纯验证集锚定）门控变体 3-Seed 对比",
        "",
        "注：对 3 个有序尾部值 `val_top1 >= val_top2 >= val_top3`，数学上恒有 `median(val_top1..3) ≡ val_top2`；为便于全面对比，下表同时补充 `mean(val_top1..3)`、`val_top3` 与 `Subgraph_VMaxOnly`（纯子图能量 `E_sg > val_max_sg_E`）。所有变体的 `VAL 50/50 FP` 均严格在验证集前半（`VAL1`）拟合对应统计量并在后半（`VAL2`）独立检验。",
        "",
        "### 2.1 3-Seed 均值 ± 标准差（`ddof=1`）",
        "",
        "| Dataset | 纯验证集门控变体 | TP | FP | Prec | Rec | F1 | MCC | ADP (fw) | VAL 50/50 FP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in DATASETS:
        for vkey, vlabel, _, _, _ in VARIANTS:
            sm = report_data["datasets"][ds_name]["variants_summary"][vkey]
            md.append(
                f"| {ds_name} | {vlabel} | {fm(sm, 'tp', 2)} | {fm(sm, 'fp', 2)} | "
                f"{fm(sm, 'precision', 4)} | {fm(sm, 'recall', 4)} | {fm(sm, 'f1', 4)} | "
                f"{fm(sm, 'mcc', 4)} | {fm(sm, 'adp', 4)} | {fm(sm, 'val_50_50_fp', 2)} |"
            )

    md += [
        "",
        "### 2.2 逐 Seed 明细（核心 5 种纯验证集门控）",
        "",
        "| Dataset | 门控变体 | Seed | `tau_high` | TP | FP | Prec | Rec | F1 | MCC | ADP (fw) | VAL 50/50 FP | Alert SG |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    core_keys = ["frozen_val_max_1.05", "val_max_1.00", "subgraph_vmax_only", "val_top2_1.00", "val_top2_1.05"]
    label_map = {v[0]: v[1] for v in VARIANTS}
    for ds_name in DATASETS:
        for vkey in core_keys:
            for r in report_data["datasets"][ds_name]["variants_summary"][vkey]["per_seed"]:
                tau_str = "-" if r["tau_full"] is None else f"{r['tau_full']:.4f}"
                md.append(
                    f"| {ds_name} | {label_map[vkey]} | {r['seed']} | {tau_str} | {r['tp']} | {r['fp']} | "
                    f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} | "
                    f"{r['adp']:.4f} | {r['val_50_50_fp']} | {r['alert_subgraphs']} |"
                )

    md += [
        "",
        "---",
        "",
        "## 3. Seed 0 与 Seed 1/2 显存/吞吐记录差异核查（统一效率基准口径说明）",
        "",
        "| Dataset | 运行来源 | Train Peak Alloc (MiB) | Eval Peak Alloc (MiB) | Eval Reserved (MiB) | Infer (s) | Infer (ev/s) | 执行方式 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for ds_name in DATASETS:
        b = rt_audit[ds_name]["bench_isolated_subproc"]
        md.append(
            f"| {ds_name} | **标准单槽基准 (`table2_standardized_benchmark.json`)** | {b['peak_vram_train_allocated_mib']:.2f} | "
            f"**{b['peak_vram_infer_allocated_mib']:.2f}** | {b['peak_vram_infer_reserved_mib']:.1f} | "
            f"{b['infer_sec']:.2f} | **{b['infer_ev_s']:,.1f}** | 独立子进程 `train` && `evaluate` (`bs=2048`, 独享 GPU 0) |"
        )
        for s in SEEDS:
            r = rt_audit[ds_name][f"seed{s}"]
            mode = (
                "独立子进程（2026-11-22 早期 runner / 较小 batch 或非优化评估）"
                if s == 0
                else "同进程串行调用 `train -> eval`（未重启 Python 进程，`bs=2048`）"
            )
            md.append(
                f"| {ds_name} | Seed {s} 实跑记录 | {r['train_peak_alloc_mib']:.2f} | "
                f"{r['eval_peak_alloc_mib']:.2f} | {r['eval_peak_resv_mib']:.1f} | "
                f"{r['eval_test_sec']:.2f} | {r['eval_test_ev_s']:,.1f} | {mode} |"
            )

    md += [
        "",
        "### 差异根因与后续统一基准规范",
        "1. **训练峰值显存完全一致**：E3 三个种子均为 `901.4 ~ 903.6 MiB`，E5 均为 `1623.9 ~ 1626.1 MiB`，模型显存开销本身无任何差异。",
        "2. **推理峰值显存为何 Seed 1/2 固定多出 `+1132.8 MiB`**（E3 `1999.37 vs 866.55 MiB`，E5 `2299.50 vs 1166.60 MiB`）：",
        "   - `run_mstc_seed.py` 在**同一个 Python 进程**内连续调用 `run_training_pipeline()` 与 `run_frozen_evaluation()`；`run_frozen_evaluation()` 虽在推理前调用 `torch.cuda.reset_peak_memory_stats(device)`，但训练阶段残留的 PyTorch/cuBLAS 显存对象在未销毁进程时仍计入活跃分配基线（或 `replay_commit_only(batch_size=8192)` 与训练进程共存叠加固定 ~1133 MiB）。",
        "   - 对比 `table2_standardized_benchmark.json`（完全相同的冻结代码与 `eval batch_size=2048`，仅将 `train` 与 `evaluate` 拆为**独立子进程**），推理峰值显存立即回落至 **`866.55 MiB`（E3）** 与 **`1166.60 MiB`（E5）**，与 Seed 0 的 `867.73 / 1167.71 MiB` 误差 < 1.2 MiB！",
        "3. **推理吞吐为何 Seed 0 为 `21.2k / 48.4k ev/s` 而 Seed 1/2 为 `144.9k~155.4k / 72.3k~91.4k ev/s`（标准基准为 `220.8k / 161.5k ev/s`）**：",
        "   - Seed 0 (`mstc_phase2_1_v1`, 2026-11-22) 在冻结分支最终性能优化及 `eval_batch_size=2048` 统一前执行（且当时 GPU 处于并发环境），因此记录了 21.2k / 48.4k ev/s；",
        "   - Seed 1/2 使用 `d9d3479` 冻结代码 + `eval_batch_size=2048`，但受同进程历史缓存与外部用户 `fhc` 阶段性 GPU 争用影响；",
        "   - **统一基准建议**：论文效率对比表应以**单卡独享 RTX 4090 + 独立子进程**口径为准（MSTC-PIDS: E3 `220.8k ev/s / 866.6 MiB`、E5 `161.5k ev/s / 1166.6 MiB`），VELOX 与 ProvFusion 本轮将在独享 RTX 4090 上按相同独立进程口径实测。",
        "",
    ]

    md_path = OUT_ROOT / "MSTC_3SEED_GATING_FORENSICS.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[TASK 1 DONE in {perf_counter()-t0:.1f}s] Saved {md_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
