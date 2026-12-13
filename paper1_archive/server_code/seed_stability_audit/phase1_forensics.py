#!/usr/bin/env python3
"""Phase 1 Read-Only Forensics: 3-Seed Full Breakdown & Failure Attribution.

Strict constraints:
- Pure CPU read-only analysis; zero modification to frozen repos/artifacts.
- Reuses frozen `src/mstc/co_anomaly_head.py` & `src/mstc/metrics.py` from
  `/home/yby/mstc/code/orthrus-next` (commit e219678, paper/mstc-pids-final-20261201).
- Exact cross-check against `plan_a_alpha100_all_tables.json` and
  `FROZEN_FRAMEWORK_SPEC_PLAN_A.json`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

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

FROZEN_REPO = Path("/home/yby/mstc/code/orthrus-next")
if str(FROZEN_REPO / "src") not in sys.path:
    sys.path.insert(0, str(FROZEN_REPO / "src"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.metrics import compute_classification_metrics
from mstc.orthrus_head import aggregate_node_scores
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS

OUT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_BASE = Path("/mnt/datadisk/yby/mstc/artifacts")
P21_ROOT = ARTIFACT_BASE / "mstc_phase2_1_v1"
LOCAL_SEEDS_ROOT = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds")
PLAN_A_SPEC_PATH = FROZEN_REPO / "analyses/paper_plan_a_final/FROZEN_FRAMEWORK_SPEC_PLAN_A.json"
PLAN_A_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")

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


def load_plan_a_detector_kwargs(alpha: float = 1.00) -> dict[str, Any]:
    spec = json.loads(PLAN_A_SPEC_PATH.read_text(encoding="utf-8"))
    h = spec["shared_co_anomaly_head_plan_a"]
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


def compute_adp_label_free(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    node2attacks: dict[int, set[int]],
    tie_rank: np.ndarray,
    tier: np.ndarray | None = None,
) -> float:
    n = len(node_ids)
    if tier is not None:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64), -tier.astype(np.int64)))
    else:
        order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64)))

    sorted_nodes = node_ids[order]
    sorted_labels = y_true[order]
    total_attacks = len({a for aset in node2attacks.values() for a in aset})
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


def compute_rank_stats(
    scores: np.ndarray,
    y_true: np.ndarray,
    tie_rank: np.ndarray,
    prefix: str,
) -> dict[str, Any]:
    """Compute strict label-free (tie_rank ascending) attack node rank stats + AUROC/AUPRC."""
    dummy_pred = np.zeros_like(y_true, dtype=np.int8)
    cm = compute_classification_metrics(y_true, dummy_pred, scores)

    order = np.lexsort((tie_rank.astype(np.int64), -scores.astype(np.float64)))
    inv_rank = np.empty(scores.size, dtype=np.int64)
    inv_rank[order] = np.arange(1, scores.size + 1, dtype=np.int64)  # 1-based

    atk_idx = np.flatnonzero(y_true == 1)
    atk_scores = scores[atk_idx]
    atk_ranks = np.sort(inv_rank[atk_idx])

    # Also compute exact tie-aware strict better count (1 + #(s > s_atk))
    s_atk_max = float(np.max(atk_scores))
    strict_gt_max = int(np.sum(scores > s_atk_max))
    tied_max = int(np.sum(scores == s_atk_max))

    return {
        f"{prefix}_auroc": float(cm["auroc"]),
        f"{prefix}_auprc": float(cm["auprc"]),
        f"{prefix}_attack_max": s_atk_max,
        f"{prefix}_attack_top2": float(np.sort(atk_scores)[::-1][1]) if atk_scores.size >= 2 else s_atk_max,
        f"{prefix}_attack_median": float(np.median(atk_scores)),
        f"{prefix}_attack_top1_rank": int(atk_ranks[0]),
        f"{prefix}_attack_top1_strict_rank_range": f"{strict_gt_max + 1}..{strict_gt_max + tied_max}",
        f"{prefix}_attack_top3_rank": int(atk_ranks[2]) if atk_ranks.size >= 3 else int(atk_ranks[-1]),
        f"{prefix}_attack_top5_rank": int(atk_ranks[4]) if atk_ranks.size >= 5 else int(atk_ranks[-1]),
        f"{prefix}_attack_top10_rank": int(atk_ranks[9]) if atk_ranks.size >= 10 else int(atk_ranks[-1]),
        f"{prefix}_attack_median_rank": float(np.median(atk_ranks)),
        f"{prefix}_attack_in_top10": int(np.sum(atk_ranks <= 10)),
        f"{prefix}_attack_in_top50": int(np.sum(atk_ranks <= 50)),
        f"{prefix}_attack_in_top100": int(np.sum(atk_ranks <= 100)),
        f"{prefix}_attack_in_top1000": int(np.sum(atk_ranks <= 1000)),
    }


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

    print(
        f"[{dataset}] Context loaded in {perf_counter() - t0:.2f}s | "
        f"VAL events={val_src.size:,} span={(val_t.max()-val_t.min())/3.6e12:.2f}h | "
        f"TEST nodes={test_uniq.size:,} GT={int(test_y_true.sum())}",
        flush=True,
    )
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
        "uuid_rank": uuid_rank,
    }


def make_detector(ds: dict[str, Any], det_kwargs: dict[str, Any]) -> CoAnomalyDetector:
    d = CoAnomalyDetector(**det_kwargs)
    d.train_template_counts_ = ds["train_template_counts"]
    d.train_events_count_ = ds["train_events_count"]
    d.train_fitted_ = True
    return d


def val_window_maxes(val_t: np.ndarray, val_scores: np.ndarray, win_sec: float) -> list[float]:
    t0 = int(np.min(val_t))
    win_ns = int(round(win_sec * 1e9))
    bins = (val_t - t0) // win_ns
    uniq_b = np.unique(bins)
    out = []
    for b in uniq_b.tolist():
        out.append(float(np.max(val_scores[bins == b])))
    return out


def main() -> None:
    t_start = perf_counter()
    det_kwargs = load_plan_a_detector_kwargs(alpha=1.00)
    plan_a_tables = json.loads(PLAN_A_TABLES_JSON.read_text(encoding="utf-8"))

    all_rows: list[dict[str, Any]] = []
    deep_diagnostics: dict[str, Any] = {}

    for dataset in ("THEIA_E3", "THEIA_E5"):
        ds = load_dataset_context(dataset)
        deep_diagnostics[dataset] = {"seeds": {}, "e5_gt_node_comparison": {}}
        ds_rows: list[dict[str, Any]] = []

        # Track per-seed GT node scores to diagnose cross-seed score shift vs collapse
        gt_node_scores_by_seed: dict[int, dict[int, dict[str, float]]] = {}

        for seed in (0, 1, 2):
            run_dir = MSTC_3SEED_DIRS[dataset][seed]
            manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            best_epoch = int(manifest["best_epoch"])

            with np.load(run_dir / "frozen" / "normal_val_raw.npz") as vraw:
                assert np.array_equal(vraw["srcnode"], ds["val_src"])
                assert np.array_equal(vraw["dstnode"], ds["val_dst"])
                val_lt = vraw["loss_type"].astype(np.float64)
                val_sem = vraw["loss_semantic"].astype(np.float64)
                val_p2 = vraw["score_phase2"].astype(np.float64)
            with np.load(run_dir / "test_eval" / "test_event_scores.npz") as traw:
                assert np.array_equal(traw["srcnode"], ds["test_src"])
                assert np.array_equal(traw["dstnode"], ds["test_dst"])
                test_lt = traw["loss_type"].astype(np.float64)
                test_sem = traw["loss_semantic"].astype(np.float64)
                test_p2 = traw["score_phase2"].astype(np.float64)

            mid = ds["val_mid"]

            # 1. VAL 50/50 check (exact Plan A)
            det50 = make_detector(ds, det_kwargs)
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
            val50_fp = int(np.sum(out_v2["decisions"]["Subgraph_PeakAnchor"]["y_hat"]))

            # 2. Full VAL -> TEST (exact Plan A)
            det = make_detector(ds, det_kwargs)
            val_sum = det.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], val_lt,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            out_test = det.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], test_lt,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=True,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            assert np.array_equal(out_test["node_ids"], ds["test_uniq"])

            # Verify exact match with frozen Plan A tables
            dec = out_test["decisions"]["Subgraph_PeakAnchor"]
            y_hat = dec["y_hat"]
            cont_scores = out_test["node_scores"]
            asym_scores = out_test["node_asym_max"]
            cm_post = compute_classification_metrics(ds["test_y_true"], y_hat, cont_scores)
            adp_post = compute_adp_label_free(
                ds["test_uniq"], cont_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=y_hat
            )
            fpr_post = float(cm_post["fp"]) / float(cm_post["fp"] + cm_post["tn"])

            # Cross-check against archived Plan A per-seed numbers
            ref_seeds = plan_a_tables["table1_main_comparison"][dataset]["group_a_local_3seed"]["MSTC-PIDS (Ours, alpha=1.00)"]["per_seed"]
            ref_s = [r for r in ref_seeds if int(r["seed"]) == seed][0]
            assert int(cm_post["tp"]) == int(ref_s["tp"]), f"TP mismatch {dataset} s{seed}"
            assert int(cm_post["fp"]) == int(ref_s["fp"]), f"FP mismatch {dataset} s{seed}"
            assert abs(float(cm_post["auroc"]) - float(ref_s["auroc"])) < 1e-10
            assert abs(float(cm_post["auprc"]) - float(ref_s["auprc"])) < 1e-10
            assert abs(adp_post - float(ref_s["adp"])) < 1e-10

            # Raw (un-decayed) node_max scores
            raw_agg_test = aggregate_node_scores(ds["test_src"], ds["test_dst"], test_lt, topk=5)
            assert np.array_equal(raw_agg_test["node_ids"], ds["test_uniq"])
            raw_node_max = raw_agg_test["node_max"]

            # Also check other channels (loss_semantic, score_phase2, z_fused) pre-gate ranking
            z_stats = manifest.get("z_fusion_stats", {})
            lt_mu = float(z_stats.get("loss_type_mean", np.mean(val_lt)))
            lt_sd = max(float(z_stats.get("loss_type_std", np.std(val_lt))), 1e-8)
            sem_mu = float(z_stats.get("loss_fwd_mean", np.mean(val_sem)))
            sem_sd = max(float(z_stats.get("loss_fwd_std", np.std(val_sem))), 1e-8)
            z_test_ev = np.clip((test_lt - lt_mu) / lt_sd, 0.0, 10.0) + 0.25 * np.clip((test_sem - sem_mu) / sem_sd, 0.0, 10.0)
            z_val_ev = np.clip((val_lt - lt_mu) / lt_sd, 0.0, 10.0) + 0.25 * np.clip((val_sem - sem_mu) / sem_sd, 0.0, 10.0)
            raw_sem_node = aggregate_node_scores(ds["test_src"], ds["test_dst"], test_sem, topk=5)["node_max"]
            raw_p2_node = aggregate_node_scores(ds["test_src"], ds["test_dst"], test_p2, topk=5)["node_max"]
            raw_zf_node = aggregate_node_scores(ds["test_src"], ds["test_dst"], z_test_ev, topk=5)["node_max"]

            # VAL AsymAttr node_max distribution
            val_gamma, _ = det.compute_node_gamma_and_train_counts(ds["val_uniq"], ds["node_types"], ds["val_tpls"])
            g_src_v, g_dst_v = det._map_per_node_to_endpoints(ds["val_src"], ds["val_dst"], ds["val_uniq"], val_gamma)
            val_agg_asym = aggregate_attributed_node_scores(
                ds["val_src"], ds["val_dst"], val_lt, g_src_v, g_dst_v, topk=5, decay_positive_only=True
            )
            val_asym_node = val_agg_asym["node_max"]
            val_asym_sorted = np.sort(val_asym_node)[::-1]
            val_max = float(val_asym_sorted[0])
            val_top2 = float(val_asym_sorted[1])
            val_top3 = float(val_asym_sorted[2])
            val_top5 = float(val_asym_sorted[4])
            val_top10 = float(val_asym_sorted[9])
            val_q99 = float(np.quantile(val_asym_node, 0.99))
            val_q999 = float(np.quantile(val_asym_node, 0.999))
            val_q9999 = float(np.quantile(val_asym_node, 0.9999))
            val_median = float(np.median(val_asym_node))
            val_mad = float(np.median(np.abs(val_asym_node - val_median)))
            val_mean = float(np.mean(val_asym_node))
            val_std = float(np.std(val_asym_node, ddof=1))

            # Also VAL raw event quantiles & hourly window maxes (on AsymAttr event max_attr)
            val_ev_asym = np.maximum(
                np.where(val_lt > 0, g_src_v * val_lt, val_lt),
                np.where(val_lt > 0, g_dst_v * val_lt, val_lt),
            )
            win_1h_maxes = val_window_maxes(ds["val_t"], val_ev_asym, 3600.0)
            win_15m_maxes = val_window_maxes(ds["val_t"], val_ev_asym, 900.0)

            # Pre-gating ranking stats on raw_node_max, asym_node_max, and cont_scores
            rk_raw = compute_rank_stats(raw_node_max, ds["test_y_true"], ds["uuid_rank"], "raw")
            rk_asym = compute_rank_stats(asym_scores, ds["test_y_true"], ds["uuid_rank"], "asym")
            rk_cont = compute_rank_stats(cont_scores, ds["test_y_true"], ds["uuid_rank"], "cont")

            # Subgraph diagnostics
            sgs = out_test["subgraphs"]
            gt_sgs = []
            benign_sgs = []
            for rank_e, sg in enumerate(sgs, start=1):
                act = sg["active_nodes"]
                n_gt = sum(1 for w in act if w in ds["gt_nodes"])
                n_fp = len(act) - n_gt
                rec_sg = {
                    "rank_by_energy": rank_e,
                    "subgraph_id": sg["subgraph_id"],
                    "energy": float(sg["energy"]),
                    "peak_asym": float(sg["max_active_node_score"]),
                    "n_active": len(act),
                    "n_gt": n_gt,
                    "n_fp": n_fp,
                    "peak_over_val_max": float(sg["max_active_node_score"]) / val_max,
                    "peak_over_val_top2": float(sg["max_active_node_score"]) / val_top2,
                    "alert_plan_a": int(sg["alert_peak_anchor"]),
                }
                if n_gt > 0:
                    gt_sgs.append(rec_sg)
                else:
                    benign_sgs.append(rec_sg)

            sgs_by_peak = sorted(
                gt_sgs + benign_sgs, key=lambda x: (-x["peak_asym"], x["rank_by_energy"])
            )
            for rp, rec_sg in enumerate(sgs_by_peak, start=1):
                rec_sg["rank_by_peak"] = rp

            best_gt_sg = max(gt_sgs, key=lambda x: x["peak_asym"]) if gt_sgs else None
            best_benign_sg = max(benign_sgs, key=lambda x: x["peak_asym"]) if benign_sgs else None

            # Record top GT nodes detail
            gt_idx = np.flatnonzero(ds["test_y_true"] == 1)
            gt_nids = ds["test_uniq"][gt_idx]
            gt_node_scores_by_seed[seed] = {
                int(nid): {
                    "raw": float(raw_node_max[idx]),
                    "asym": float(asym_scores[idx]),
                    "cont": float(cont_scores[idx]),
                    "sem": float(raw_sem_node[idx]),
                    "p2": float(raw_p2_node[idx]),
                    "zf": float(raw_zf_node[idx]),
                }
                for nid, idx in zip(gt_nids.tolist(), gt_idx.tolist())
            }

            row = {
                "dataset": dataset,
                "seed": str(seed),
                "best_epoch": best_epoch,
                # Pre-gating raw node_max
                "raw_auroc": rk_raw["raw_auroc"],
                "raw_auprc": rk_raw["raw_auprc"],
                "raw_attack_max": rk_raw["raw_attack_max"],
                "raw_attack_top1_rank": rk_raw["raw_attack_top1_rank"],
                "raw_attack_top5_rank": rk_raw["raw_attack_top5_rank"],
                "raw_attack_median_rank": rk_raw["raw_attack_median_rank"],
                "raw_attack_in_top50": rk_raw["raw_attack_in_top50"],
                # Pre-gating asym node_max
                "asym_auroc": rk_asym["asym_auroc"],
                "asym_auprc": rk_asym["asym_auprc"],
                "test_attack_max": rk_asym["asym_attack_max"],
                "asym_attack_top1_rank": rk_asym["asym_attack_top1_rank"],
                "asym_attack_top1_strict_range": rk_asym["asym_attack_top1_strict_rank_range"],
                "asym_attack_top3_rank": rk_asym["asym_attack_top3_rank"],
                "asym_attack_top5_rank": rk_asym["asym_attack_top5_rank"],
                "asym_attack_top10_rank": rk_asym["asym_attack_top10_rank"],
                "asym_attack_median_rank": rk_asym["asym_attack_median_rank"],
                "asym_attack_in_top10": rk_asym["asym_attack_in_top10"],
                "asym_attack_in_top50": rk_asym["asym_attack_in_top50"],
                "asym_attack_in_top100": rk_asym["asym_attack_in_top100"],
                # Pre-gating CoSubgraph continuous score (Plan A AUROC/AUPRC)
                "cont_auroc": rk_cont["cont_auroc"],
                "cont_auprc": rk_cont["cont_auprc"],
                "cont_attack_top1_rank": rk_cont["cont_attack_top1_rank"],
                "cont_attack_median_rank": rk_cont["cont_attack_median_rank"],
                # Subgraph summary
                "n_qualifying_subgraphs": len(sgs),
                "n_gt_subgraphs": len(gt_sgs),
                "gt_nodes_in_subgraphs": sum(g["n_gt"] for g in gt_sgs),
                "best_gt_sg_peak": best_gt_sg["peak_asym"] if best_gt_sg else float("nan"),
                "best_gt_sg_peak_rank": best_gt_sg["rank_by_peak"] if best_gt_sg else -1,
                "best_gt_sg_energy_rank": best_gt_sg["rank_by_energy"] if best_gt_sg else -1,
                "best_benign_sg_peak": best_benign_sg["peak_asym"] if best_benign_sg else float("nan"),
                # VAL tail diagnostics
                "val_max": val_max,
                "val_top2": val_top2,
                "val_top3": val_top3,
                "val_top5": val_top5,
                "val_top10": val_top10,
                "val_q99": val_q99,
                "val_q99_9": val_q999,
                "val_q99_99": val_q9999,
                "val_median": val_median,
                "val_mad": val_mad,
                "val_mean": val_mean,
                "val_std": val_std,
                "val_max_over_val_top2": val_max / val_top2,
                "test_attack_max_over_val_max": rk_asym["asym_attack_max"] / val_max,
                "test_attack_max_over_val_top2": rk_asym["asym_attack_max"] / val_top2,
                "best_gt_sg_peak_over_val_max": (best_gt_sg["peak_asym"] / val_max) if best_gt_sg else float("nan"),
                "best_gt_sg_peak_over_val_top2": (best_gt_sg["peak_asym"] / val_top2) if best_gt_sg else float("nan"),
                "best_benign_sg_peak_over_val_max": (best_benign_sg["peak_asym"] / val_max) if best_benign_sg else float("nan"),
                # Post-gating Plan A
                "tau_ev": float(val_sum["tau_ev"]),
                "tau_high": float(dec["tau_high"]),
                "alert_subgraphs": int(dec["n_alerted_subgraphs"]),
                "val_50_50_fp": val50_fp,
                "tp": int(cm_post["tp"]),
                "fp": int(cm_post["fp"]),
                "tn": int(cm_post["tn"]),
                "fn": int(cm_post["fn"]),
                "precision": finite_or_none(cm_post["precision"]),
                "recall": finite_or_none(cm_post["recall"]),
                "f1": finite_or_none(cm_post["f1"]),
                "mcc": finite_or_none(cm_post["mcc"]),
                "fpr": fpr_post,
                "adp": adp_post,
            }
            ds_rows.append(row)
            all_rows.append(row)

            # Extra channels diagnostic
            ch_diag = {}
            for cname, arr_t, arr_v in [
                ("loss_type_raw", raw_node_max, val_lt),
                ("loss_semantic_raw", raw_sem_node, val_sem),
                ("score_phase2_raw", raw_p2_node, val_p2),
                ("z_fused_raw", raw_zf_node, z_val_ev),
            ]:
                r_ch = compute_rank_stats(arr_t, ds["test_y_true"], ds["uuid_rank"], "c")
                vmax_ch = float(np.max(arr_v))
                ch_diag[cname] = {
                    "auroc": r_ch["c_auroc"],
                    "auprc": r_ch["c_auprc"],
                    "attack_max": r_ch["c_attack_max"],
                    "val_ev_max": vmax_ch,
                    "atk_max_over_val_max": r_ch["c_attack_max"] / vmax_ch if vmax_ch > 0 else float("nan"),
                    "top1_rank": r_ch["c_attack_top1_rank"],
                    "median_rank": r_ch["c_attack_median_rank"],
                }

            deep_diagnostics[dataset]["seeds"][str(seed)] = {
                "best_epoch": best_epoch,
                "val_1h_window_maxes_sorted_desc": sorted(win_1h_maxes, reverse=True),
                "val_15m_window_maxes_top10": sorted(win_15m_maxes, reverse=True)[:10],
                "gt_subgraphs": gt_sgs,
                "top10_subgraphs_by_peak": sgs_by_peak[:10],
                "other_channels": ch_diag,
            }

            print(
                f"[{dataset} S{seed} ep{best_epoch:02d}] "
                f"RAW(AUROC={row['raw_auroc']:.4f} AUPRC={row['raw_auprc']:.4f} atk_max={row['raw_attack_max']:.2f} r1={row['raw_attack_top1_rank']}) | "
                f"ASYM(AUROC={row['asym_auroc']:.4f} AUPRC={row['asym_auprc']:.4f} atk_max={row['test_attack_max']:.2f} r1={row['asym_attack_top1_rank']} medR={row['asym_attack_median_rank']:.0f}) | "
                f"VAL(max={val_max:.2f} top2={val_top2:.2f} max/top2={val_max/val_top2:.2f}) | "
                f"GT_SG_peak={row['best_gt_sg_peak']:.2f} (rk={row['best_gt_sg_peak_rank']}/{len(sgs)}) BEN_peak={row['best_benign_sg_peak']:.2f} | "
                f"POST: TP={row['tp']} FP={row['fp']} MCC={finite_or_zero(row['mcc']):.4f} ADP={adp_post:.4f}",
                flush=True,
            )

        # Compute 3-seed Mean and Std (ddof=1) rows (following Plan A agg_ddof1: None -> 0.0 for prec/f1/mcc)
        numeric_cols = [
            k for k in ds_rows[0].keys()
            if k not in ("dataset", "seed", "asym_attack_top1_strict_range")
        ]
        mean_row: dict[str, Any] = {"dataset": dataset, "seed": "mean", "asym_attack_top1_strict_range": ""}
        std_row: dict[str, Any] = {"dataset": dataset, "seed": "std_ddof1", "asym_attack_top1_strict_range": ""}
        for k in numeric_cols:
            vals = [finite_or_zero(r[k]) for r in ds_rows]
            mean_row[k] = float(np.mean(vals))
            std_row[k] = float(np.std(vals, ddof=1))
        all_rows.append(mean_row)
        all_rows.append(std_row)

        # Top GT nodes comparison across seeds (especially revealing for E5!)
        s0_sorted_gt = sorted(
            gt_node_scores_by_seed[0].items(),
            key=lambda kv: -kv[1]["asym"],
        )[:15]
        gt_comp = []
        for nid, _ in s0_sorted_gt:
            gt_comp.append({
                "node_id": nid,
                "node_type": int(ds["node_types"][nid]),
                "template": ds["test_tpls"].get(nid, ""),
                "msg": str(ds["nodeid2msg"].get(nid, ""))[:140],
                "s0_asym": round(gt_node_scores_by_seed[0][nid]["asym"], 4),
                "s1_asym": round(gt_node_scores_by_seed[1][nid]["asym"], 4),
                "s2_asym": round(gt_node_scores_by_seed[2][nid]["asym"], 4),
                "s0_raw": round(gt_node_scores_by_seed[0][nid]["raw"], 4),
                "s1_raw": round(gt_node_scores_by_seed[1][nid]["raw"], 4),
                "s2_raw": round(gt_node_scores_by_seed[2][nid]["raw"], 4),
                "s0_sem": round(gt_node_scores_by_seed[0][nid]["sem"], 4),
                "s1_sem": round(gt_node_scores_by_seed[1][nid]["sem"], 4),
                "s2_sem": round(gt_node_scores_by_seed[2][nid]["sem"], 4),
            })
        deep_diagnostics[dataset]["top15_gt_nodes_cross_seed"] = gt_comp

        del ds
        gc.collect()

    # Write per_seed_forensics.csv
    csv_path = OUT_DIR / "per_seed_forensics.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUT_DIR / "phase1_deep_diagnostics.json"
    json_path.write_text(
        json.dumps({"rows": all_rows, "deep_diagnostics": deep_diagnostics}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Phase 1 finished in {perf_counter() - t_start:.2f}s -> {csv_path} & {json_path}", flush=True)


if __name__ == "__main__":
    main()
