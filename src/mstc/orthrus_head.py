"""Phase 2 Module 5: Vectorized ORTHRUS Sec 4.4 detection head and dual-track evaluator.

Includes:
- `aggregate_node_scores`: O(M log M) vectorized `node_mean` (ORTHRUS Eq.10) & `top5_mean`.
- `orthrus_detect_val_max_kmeans`: VAL max gate + K-means (K=2) with full edge-case handling.
- `fit_frozen_calibrator_track2`: Fits P0 `HierarchicalRelationCalibrator` strictly on normal VAL
  and derives normal-VAL LOO 0.999 Top-5 node threshold.
- `evaluate_dual_track`: Evaluates both Track 1 (ORTHRUS Sec 4.4 untruncated detection) and
  Track 2 (P0 calibrated comparator + Hits@K + within-type/activity AUROC + forensics).
  All TEST + Ground-Truth metrics are tagged `EXPLORATORY_POST_TEST_DIAGNOSTIC_ONLY`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans

from .calibration import HierarchicalRelationCalibrator
from .metrics import compute_classification_metrics
from .nta_calibration import fit_normal_columns, query_nta_rows, validation_columns
from .semantic_normalization import NODE_TYPE_ID_TO_NAME

EVIDENCE_TIER = "EXPLORATORY_POST_TEST_DIAGNOSTIC_ONLY"
ACTIVITY_BINS = ((1, 1), (2, 4), (5, 19), (20, 99), (100, None))
RECALL_KS = (10, 50, 100, 500, 1000, 5000)


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def aggregate_node_scores(
    src: np.ndarray,
    dst: np.ndarray,
    event_scores: np.ndarray,
    *,
    topk: int = 5,
) -> dict[str, np.ndarray]:
    """Aggregate per-event scores to endpoints (preserving self-loop multiplicity)."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    sc = np.asarray(event_scores, dtype=np.float64)
    if s.size == 0:
        return {
            "node_ids": np.empty(0, dtype=np.int64),
            "counts": np.empty(0, dtype=np.int64),
            "node_mean": np.empty(0, dtype=np.float64),
            "topk_mean": np.empty(0, dtype=np.float64),
            "node_max": np.empty(0, dtype=np.float64),
        }

    all_nodes = np.concatenate((s, d))
    all_scores = np.concatenate((sc, sc))

    # lexsort sorts by last key primary (all_nodes asc), then (-all_scores asc => score desc)
    order = np.lexsort((-all_scores, all_nodes))
    nodes_sorted = all_nodes[order]
    scores_sorted = all_scores[order]

    is_new = np.empty(nodes_sorted.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = nodes_sorted[1:] != nodes_sorted[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = nodes_sorted.size

    uniq_nodes = nodes_sorted[starts]
    counts = ends - starts

    csum = np.empty(scores_sorted.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(scores_sorted, out=csum[1:])

    node_mean = (csum[ends] - csum[starts]) / counts
    k_val = max(1, int(topk))
    top_ends = np.minimum(ends, starts + k_val)
    top_counts = np.minimum(counts, k_val)
    topk_mean = (csum[top_ends] - csum[starts]) / top_counts
    node_max = scores_sorted[starts]

    return {
        "node_ids": uniq_nodes,
        "counts": counts,
        "node_mean": node_mean,
        "topk_mean": topk_mean,
        "node_max": node_max,
    }


def orthrus_detect_val_max_kmeans(
    val_node_scores: np.ndarray,
    test_node_ids: np.ndarray,
    test_node_scores: np.ndarray,
    *,
    random_state: int = 0,
) -> dict[str, Any]:
    """ORTHRUS Sec 4.4 untruncated node detector: VAL max filter + K-means (K=2)."""
    val_arr = np.asarray(val_node_scores, dtype=np.float64)
    t_ids = np.asarray(test_node_ids, dtype=np.int64)
    t_scores = np.asarray(test_node_scores, dtype=np.float64)

    if val_arr.size == 0 or t_ids.size == 0:
        return {
            "val_max": float("nan") if val_arr.size == 0 else float(np.max(val_arr)),
            "n_candidates": 0,
            "centers": None,
            "high_cluster_threshold": None,
            "edge_case": "empty_inputs",
            "y_hat": np.zeros(t_ids.size, dtype=np.int8),
            "candidate_node_ids": np.empty(0, dtype=np.int64),
            "candidate_scores": np.empty(0, dtype=np.float64),
        }

    val_max = float(np.max(val_arr))
    cand_mask = t_scores > val_max
    cand_idx = np.flatnonzero(cand_mask)
    y_hat = np.zeros(t_ids.size, dtype=np.int8)

    centers: list[float] | None = None
    high_thr: float | None = None
    edge_case: str | None = None

    if cand_idx.size == 0:
        edge_case = "zero_candidates_above_val_max"
    elif cand_idx.size == 1:
        y_hat[cand_idx[0]] = 1
        edge_case = "single_candidate_above_val_max"
        high_thr = float(t_scores[cand_idx[0]])
    else:
        cand_vals = t_scores[cand_idx]
        if np.unique(cand_vals).size < 2:
            y_hat[cand_idx] = 1
            edge_case = "identical_candidate_scores"
            high_thr = float(cand_vals[0])
        else:
            km = KMeans(n_clusters=2, random_state=int(random_state), n_init=10)
            km.fit(cand_vals.reshape(-1, 1))
            raw_centers = km.cluster_centers_.flatten()
            high_cluster = int(np.argmax(raw_centers))
            pos_mask = km.labels_ == high_cluster
            y_hat[cand_idx[pos_mask]] = 1
            centers = sorted(float(c) for c in raw_centers.tolist())
            high_thr = float(np.min(cand_vals[pos_mask]))

    order = cand_idx[np.argsort(-t_scores[cand_idx], kind="mergesort")]
    return {
        "val_max": val_max,
        "n_candidates": int(cand_idx.size),
        "centers": centers,
        "high_cluster_threshold": high_thr,
        "edge_case": edge_case,
        "y_hat": y_hat,
        "candidate_node_ids": t_ids[order],
        "candidate_scores": t_scores[order],
    }


def orthrus_detect_topk_kmeans(
    test_node_ids: np.ndarray,
    test_node_scores: np.ndarray,
    *,
    topk_K: int = 20,
    random_state: int = 0,
) -> dict[str, Any]:
    """Exact original ORTHRUS `compute_kmeans_labels(results, topk_K=20)` protocol."""
    t_ids = np.asarray(test_node_ids, dtype=np.int64)
    t_scores = np.asarray(test_node_scores, dtype=np.float64)
    y_hat = np.zeros(t_ids.size, dtype=np.int8)
    if t_ids.size == 0 or int(topk_K) <= 0:
        return {
            "k_used": 0,
            "centers": None,
            "high_cluster_threshold": None,
            "edge_case": "empty_inputs",
            "y_hat": y_hat,
            "selected_node_ids": np.empty(0, dtype=np.int64),
            "selected_scores": np.empty(0, dtype=np.float64),
        }

    k = min(int(topk_K), int(t_ids.size))
    order = np.argsort(t_scores, kind="mergesort")
    top_idx = order[-k:]
    top_scores = t_scores[top_idx]

    centers: list[float] | None = None
    high_thr: float | None = None
    edge_case: str | None = None
    if k == 1:
        y_hat[top_idx[0]] = 1
        edge_case = "single_candidate"
        high_thr = float(top_scores[0])
    elif np.unique(top_scores).size < 2:
        y_hat[top_idx] = 1
        edge_case = "identical_topk_scores"
        high_thr = float(top_scores[0])
    else:
        km = KMeans(n_clusters=2, random_state=int(random_state), n_init=10)
        km.fit(top_scores.reshape(-1, 1))
        raw_centers = km.cluster_centers_.flatten()
        high_cluster = int(np.argmax(raw_centers))
        pos_mask = km.labels_ == high_cluster
        y_hat[top_idx[pos_mask]] = 1
        centers = sorted(float(c) for c in raw_centers.tolist())
        high_thr = float(np.min(top_scores[pos_mask]))

    sel_idx = np.flatnonzero(y_hat == 1)
    sel_order = sel_idx[np.argsort(-t_scores[sel_idx], kind="mergesort")]
    return {
        "k_used": int(k),
        "centers": centers,
        "high_cluster_threshold": high_thr,
        "edge_case": edge_case,
        "y_hat": y_hat,
        "selected_node_ids": t_ids[sel_order],
        "selected_scores": t_scores[sel_order],
    }


def compute_val_z_fused(
    val_loss_type: np.ndarray,
    val_loss_fwd: np.ndarray,
    test_loss_type: np.ndarray | None = None,
    test_loss_fwd: np.ndarray | None = None,
    *,
    alpha: float = 0.25,
    clip_low: float = 0.0,
    clip_high: float = 10.0,
    frozen_stats: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
    """VAL-only Z-score fusion: `z(loss_type) + alpha * clip(z(loss_fwd), low, high)`."""
    v_lt = np.asarray(val_loss_type, dtype=np.float64)
    v_lf = np.asarray(val_loss_fwd, dtype=np.float64)
    if frozen_stats is not None:
        mu_lt = float(frozen_stats["loss_type_mean"])
        sd_lt = max(float(frozen_stats["loss_type_std"]), 1e-6)
        mu_lf = float(frozen_stats["loss_fwd_mean"])
        sd_lf = max(float(frozen_stats["loss_fwd_std"]), 1e-6)
        a = float(frozen_stats.get("alpha", alpha))
        lo = float(frozen_stats.get("clip_low", clip_low))
        hi = float(frozen_stats.get("clip_high", clip_high))
    else:
        mu_lt = float(np.mean(v_lt)) if v_lt.size else 0.0
        sd_lt = max(float(np.std(v_lt)), 1e-6) if v_lt.size else 1.0
        mu_lf = float(np.mean(v_lf)) if v_lf.size else 0.0
        sd_lf = max(float(np.std(v_lf)), 1e-6) if v_lf.size else 1.0
        a, lo, hi = float(alpha), float(clip_low), float(clip_high)

    val_zf = ((v_lt - mu_lt) / sd_lt) + a * np.clip((v_lf - mu_lf) / sd_lf, lo, hi)
    test_zf: np.ndarray | None = None
    if test_loss_type is not None and test_loss_fwd is not None:
        t_lt = np.asarray(test_loss_type, dtype=np.float64)
        t_lf = np.asarray(test_loss_fwd, dtype=np.float64)
        test_zf = ((t_lt - mu_lt) / sd_lt) + a * np.clip((t_lf - mu_lf) / sd_lf, lo, hi)

    stats = {
        "loss_type_mean": mu_lt,
        "loss_type_std": sd_lt,
        "loss_fwd_mean": mu_lf,
        "loss_fwd_std": sd_lf,
        "alpha": a,
        "clip_low": lo,
        "clip_high": hi,
    }
    return val_zf, test_zf, stats


def extract_top20_gap_forensics(
    test_node_ids: np.ndarray,
    scores: np.ndarray,
    counts: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    nodeid2msg: Mapping[int, str],
) -> dict[str, Any]:
    """Fig. 4a style Top-20 node distribution and missed-attack gap forensics."""
    order = np.lexsort((test_node_ids, -scores))
    rank_of = np.empty(test_node_ids.size, dtype=np.int64)
    rank_of[order] = np.arange(1, test_node_ids.size + 1)

    top20 = []
    for r, idx in enumerate(order[:20], 1):
        nid = int(test_node_ids[idx])
        top20.append({
            "rank": r,
            "node_id": nid,
            "y_true": int(y_true[idx]),
            "y_hat": int(y_hat[idx]),
            "score": float(scores[idx]),
            "endpoint_count": int(counts[idx]),
            "msg": str(nodeid2msg.get(nid, "<missing>"))[:160],
        })

    top10_atk = []
    top10_missed_atk = []
    for idx in order:
        if y_true[idx] == 1:
            nid = int(test_node_ids[idx])
            entry = {
                "rank": int(rank_of[idx]),
                "node_id": nid,
                "y_hat": int(y_hat[idx]),
                "score": float(scores[idx]),
                "endpoint_count": int(counts[idx]),
                "msg": str(nodeid2msg.get(nid, "<missing>"))[:160],
            }
            if len(top10_atk) < 10:
                top10_atk.append(entry)
            if y_hat[idx] == 0 and len(top10_missed_atk) < 10:
                top10_missed_atk.append(entry)
            if len(top10_atk) >= 10 and len(top10_missed_atk) >= 10:
                break

    benign_idx = np.flatnonzero(y_true[order] == 0)
    atk_idx = np.flatnonzero(y_true[order] == 1)
    top1_benign = float(scores[order[benign_idx[0]]]) if benign_idx.size else None
    top20_benign = float(scores[order[benign_idx[19]]]) if benign_idx.size >= 20 else None
    top1_atk = float(scores[order[atk_idx[0]]]) if atk_idx.size else None
    gap = (
        (top1_atk - top1_benign)
        if (top1_atk is not None and top1_benign is not None)
        else None
    )
    return {
        "top20_nodes": top20,
        "top10_attack_nodes": top10_atk,
        "top10_missed_attack_nodes": top10_missed_atk,
        "top1_benign_score": top1_benign,
        "top20_benign_score": top20_benign,
        "top1_attack_score": top1_atk,
        "gap_top1_attack_minus_top1_benign": gap,
    }


def _ranking_metrics(y_true: np.ndarray, y_hat: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    raw = compute_classification_metrics(y_true, y_hat, scores)
    order = np.lexsort((np.arange(scores.size), -scores))
    yt_ord = y_true[order]
    positives = int(y_true.sum())
    n_nodes = int(y_true.size)

    rec_k = {}
    prec_k = {}
    for k in RECALL_KS:
        kk = min(int(k), n_nodes)
        hits = int(yt_ord[:kk].sum()) if kk > 0 else 0
        rec_k[str(k)] = (hits / positives) if positives else None
        prec_k[str(k)] = (hits / kk) if kk > 0 else None

    out = {k: _finite_float(v) if isinstance(v, float) else int(v) for k, v in raw.items()}
    out["nodes"] = n_nodes
    out["positives"] = positives
    out["predicted_positives"] = int(raw["tp"]) + int(raw["fp"])
    out["recall_at_k"] = rec_k
    out["precision_at_k"] = prec_k
    return out


def fit_frozen_calibrator_track2(
    val_raw: Mapping[str, np.ndarray],
    field: str = "score_phase2",
    *,
    method: str = "hierarchical_relation",
    min_triplet_samples: int = 100,
    min_type_pair_samples: int = 200,
    epsilon: float = 1e-12,
    topk: int = 5,
    quantile: float = 0.999,
) -> dict[str, Any]:
    """Fit P0 hierarchical empirical calibrator & VAL LOO quantile threshold strictly on VAL."""
    n = int(len(val_raw[field]))
    struct_val = np.empty(
        n,
        dtype=[
            ("src_type", np.int16),
            ("edge_type_index", np.int16),
            ("dst_type", np.int16),
            (field, np.float64),
        ],
    )
    struct_val["src_type"] = val_raw["src_type"]
    struct_val["edge_type_index"] = val_raw["edge_type_index"]
    struct_val["dst_type"] = val_raw["dst_type"]
    struct_val[field] = val_raw[field]

    calibrator = fit_normal_columns(
        struct_val,
        field,
        method=method,
        min_triplet_samples=min_triplet_samples,
        min_type_pair_samples=min_type_pair_samples,
        epsilon=epsilon,
    )
    val_cal_scores, at_ceiling = validation_columns(calibrator, struct_val, field)
    val_agg = aggregate_node_scores(val_raw["srcnode"], val_raw["dstnode"], val_cal_scores, topk=topk)
    thr = float(np.quantile(val_agg["topk_mean"], float(quantile))) if val_agg["topk_mean"].size else 0.0
    calibrator._fit_events = ()
    return {
        "field": field,
        "calibrator": calibrator,
        "threshold": thr,
        "quantile": float(quantile),
        "val_nodes": int(val_agg["node_ids"].size),
        "val_events": int(len(val_raw[field])),
        "at_ceiling_events": int(at_ceiling),
        "val_cal_node_top5_max": float(np.max(val_agg["topk_mean"])) if val_agg["topk_mean"].size else None,
        "val_cal_node_top5_p999": thr,
    }


def calibrate_events_vectorized(
    calibrator: HierarchicalRelationCalibrator,
    src_type: np.ndarray,
    edge_type_index: np.ndarray,
    dst_type: np.ndarray,
    scores: np.ndarray,
    *,
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Fast chunked calibration using P0 `query_nta_rows`."""
    n = int(scores.size)
    out = np.empty(n, dtype=np.float64)
    refs: dict[tuple[int, int, int], Any] = {}
    st_arr = src_type.astype(np.int64, copy=False)
    rel_arr = edge_type_index.astype(np.int64, copy=False)
    dt_arr = dst_type.astype(np.int64, copy=False)
    sc_arr = scores.astype(np.float64, copy=False)
    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        rows = zip(
            st_arr[start:end].tolist(),
            rel_arr[start:end].tolist(),
            dt_arr[start:end].tolist(),
            sc_arr[start:end].tolist(),
        )
        res = query_nta_rows(calibrator, refs, rows, end - start)
        out[start:end] = [r[0] for r in res]
    return out


def compute_within_type_activity_auroc(
    node_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    counts: np.ndarray,
    node_types: np.ndarray,
) -> dict[str, Any]:
    """Compute AUROC/AUPRC/FPR stratified by (node_type, activity_bin)."""
    nt_per_node = node_types[node_ids]
    out: dict[str, Any] = {}
    auroc_vals = []
    for nt in (0, 1, 2):
        tname = NODE_TYPE_ID_TO_NAME[nt]
        for lo, hi in ACTIVITY_BINS:
            bname = f"{lo}" if hi == lo else (f"{lo}-{hi}" if hi is not None else f"{lo}+")
            mask = (nt_per_node == nt) & (counts >= lo)
            if hi is not None:
                mask = mask & (counts <= hi)
            if not np.any(mask):
                continue
            yt = y_true[mask]
            yh = y_hat[mask]
            sc = scores[mask]
            n = int(yt.size)
            pos = int(yt.sum())
            neg = n - pos
            fp = int(np.sum((yt == 0) & (yh == 1)))
            entry: dict[str, Any] = {
                "nodes": n,
                "positives": pos,
                "negatives": neg,
                "fp": fp,
                "fpr": (fp / neg) if neg > 0 else None,
            }
            if pos > 0 and neg > 0:
                m = compute_classification_metrics(yt, yh, sc)
                entry["auroc"] = _finite_float(m["auroc"])
                entry["auprc"] = _finite_float(m["auprc"])
                if entry["auroc"] is not None:
                    auroc_vals.append(entry["auroc"])
            else:
                entry["auroc"] = None
                entry["auprc"] = None
            out[f"{tname}:{bname}"] = entry
    return {
        "strata": out,
        "macro_stratum_auroc": float(np.mean(auroc_vals)) if auroc_vals else None,
    }


def _forensic_node_summary(
    dataset: str,
    test_node_ids: np.ndarray,
    scores: np.ndarray,
    counts: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    nodeid2msg: Mapping[int, str],
) -> dict[str, Any]:
    order = np.lexsort((test_node_ids, -scores))
    rank_of_idx = np.empty(test_node_ids.size, dtype=np.int64)
    rank_of_idx[order] = np.arange(1, test_node_ids.size + 1)

    top15_fp = []
    for idx in order:
        if y_true[idx] == 0:
            nid = int(test_node_ids[idx])
            top15_fp.append({
                "rank": int(rank_of_idx[idx]),
                "node_id": nid,
                "score": float(scores[idx]),
                "endpoint_count": int(counts[idx]),
                "y_hat": int(y_hat[idx]),
                "msg": str(nodeid2msg.get(nid, "<missing>"))[:160],
            })
            if len(top15_fp) >= 15:
                break

    if dataset == "THEIA_E3":
        patterns = ("pass_mgr", "/home/admin/clean", "/home/admin/profile", "gtcache", "/var/log/mail", "bin/qmake", "firefox")
    else:
        patterns = ("-contentproc", "/bin/bash -bash", "sshd", "/run/shm/lc", "208.203.20.42", "firefox")

    pattern_stats = {}
    for pat in patterns:
        norm_ranks, gt_ranks = [], []
        norm_scores, gt_scores = [], []
        best_gt_sample = None
        best_norm_sample = None
        for idx in range(test_node_ids.size):
            nid = int(test_node_ids[idx])
            msg = str(nodeid2msg.get(nid, ""))
            if pat in msg:
                rk = int(rank_of_idx[idx])
                sc = float(scores[idx])
                if y_true[idx] == 1:
                    gt_ranks.append(rk)
                    gt_scores.append(sc)
                    if best_gt_sample is None or rk < best_gt_sample["rank"]:
                        best_gt_sample = {"rank": rk, "node_id": nid, "score": sc, "act": int(counts[idx]), "y_hat": int(y_hat[idx]), "msg": msg[:140]}
                else:
                    norm_ranks.append(rk)
                    norm_scores.append(sc)
                    if best_norm_sample is None or rk < best_norm_sample["rank"]:
                        best_norm_sample = {"rank": rk, "node_id": nid, "score": sc, "act": int(counts[idx]), "y_hat": int(y_hat[idx]), "msg": msg[:140]}
        pattern_stats[pat] = {
            "gt_count": len(gt_ranks),
            "gt_best_rank": min(gt_ranks) if gt_ranks else None,
            "gt_median_rank": float(np.median(gt_ranks)) if gt_ranks else None,
            "gt_best_score": max(gt_scores) if gt_scores else None,
            "gt_sample": best_gt_sample,
            "normal_count": len(norm_ranks),
            "normal_best_rank": min(norm_ranks) if norm_ranks else None,
            "normal_max_score": max(norm_scores) if norm_scores else None,
            "normal_sample": best_norm_sample,
        }

    return {"top15_false_positives": top15_fp, "key_entity_diagnostics": pattern_stats}


def evaluate_dual_track(
    *,
    dataset: str,
    val_raw: Mapping[str, np.ndarray],
    test_raw: Mapping[str, np.ndarray],
    gt_nodes: set[int],
    node_types: np.ndarray,
    frozen_track1_thresholds: Mapping[str, Mapping[str, float]],
    frozen_calibrator_bundle: Mapping[str, Any],
    nodeid2msg: Mapping[int, str] | None = None,
    topk: int = 5,
    kmeans_top_K: int = 20,
    kmeans_random_state: int = 0,
    z_fusion_stats: Mapping[str, Any] | None = None,
    z_fusion_alpha: float = 0.25,
    z_fusion_clip_low: float = 0.0,
    z_fusion_clip_high: float = 10.0,
) -> dict[str, Any]:
    """Run aligned Track 1 (ORTHRUS Sec 4.4 / Exact Top-K / VMaxOnly) + Track 2."""
    gt_arr = np.array(sorted(gt_nodes), dtype=np.int64)
    src_t = test_raw["srcnode"]
    dst_t = test_raw["dstnode"]

    val_work = dict(val_raw)
    test_work = dict(test_raw)
    used_z_stats: dict[str, float] | None = None
    if (
        "loss_type" in val_work
        and "loss_fwd" in val_work
        and "loss_type" in test_work
        and "loss_fwd" in test_work
    ):
        val_zf, test_zf, used_z_stats = compute_val_z_fused(
            val_work["loss_type"],
            val_work["loss_fwd"],
            test_work["loss_type"],
            test_work["loss_fwd"],
            alpha=z_fusion_alpha,
            clip_low=z_fusion_clip_low,
            clip_high=z_fusion_clip_high,
            frozen_stats=z_fusion_stats,
        )
        val_work.setdefault("z_fused", val_zf)
        assert test_zf is not None
        test_work.setdefault("z_fused", test_zf)

    # Track 1: Raw signals across (node_max, topk_mean, node_mean) and 3 decision rules
    track1: dict[str, Any] = {}
    track1_exact_km20: dict[str, Any] = {}
    track1_vmax_only: dict[str, Any] = {}
    ref_node_ids = None
    ref_counts = None
    ref_y_true = None
    val_node_cache: dict[str, dict[str, np.ndarray]] = {}
    node_score_cache: dict[str, dict[str, np.ndarray]] = {}

    candidate_fields = ("score_phase2", "loss_type", "loss_semantic", "loss_fwd", "loss_bwd", "z_fused")
    for field in candidate_fields:
        if field not in val_work or field not in test_work:
            continue
        v_agg = aggregate_node_scores(val_work["srcnode"], val_work["dstnode"], val_work[field], topk=topk)
        t_agg = aggregate_node_scores(src_t, dst_t, test_work[field], topk=topk)
        val_node_cache[field] = v_agg
        node_score_cache[field] = t_agg
        if ref_node_ids is None:
            ref_node_ids = t_agg["node_ids"]
            ref_counts = t_agg["counts"]
            ref_y_true = np.isin(ref_node_ids, gt_arr).astype(np.int8)

        field_res = {}
        field_km20 = {}
        field_vmo = {}
        for agg_key, agg_label in (
            ("node_max", "node_max"),
            ("node_mean", "node_mean"),
            ("topk_mean", f"top{topk}_mean"),
        ):
            frozen_vmax = frozen_track1_thresholds.get(field, {}).get(agg_label)
            val_scores_ref = (
                np.array([frozen_vmax], dtype=np.float64)
                if frozen_vmax is not None
                else v_agg[agg_key]
            )
            det = orthrus_detect_val_max_kmeans(
                val_scores_ref,
                t_agg["node_ids"],
                t_agg[agg_key],
                random_state=kmeans_random_state,
            )
            m = _ranking_metrics(ref_y_true, det["y_hat"], t_agg[agg_key])
            field_res[agg_label] = {
                **m,
                "val_max": det["val_max"],
                "n_candidates": det["n_candidates"],
                "centers": det["centers"],
                "high_cluster_threshold": det["high_cluster_threshold"],
                "edge_case": det["edge_case"],
            }

            det20 = orthrus_detect_topk_kmeans(
                t_agg["node_ids"],
                t_agg[agg_key],
                topk_K=kmeans_top_K,
                random_state=kmeans_random_state,
            )
            m20 = _ranking_metrics(ref_y_true, det20["y_hat"], t_agg[agg_key])
            field_km20[agg_label] = {
                **m20,
                "k_used": det20["k_used"],
                "centers": det20["centers"],
                "high_cluster_threshold": det20["high_cluster_threshold"],
                "edge_case": det20["edge_case"],
            }

            vmax_val = float(det["val_max"])
            yh_vmo = (t_agg[agg_key] > vmax_val).astype(np.int8)
            m_vmo = _ranking_metrics(ref_y_true, yh_vmo, t_agg[agg_key])
            field_vmo[agg_label] = {
                **m_vmo,
                "val_max": vmax_val,
            }
        track1[field] = field_res
        track1_exact_km20[field] = field_km20
        track1_vmax_only[field] = field_vmo

    # Track 2: P0 Calibrated Comparator on primary field
    cal_field = str(frozen_calibrator_bundle["field"])
    calibrator = frozen_calibrator_bundle["calibrator"]
    cal_thr = float(frozen_calibrator_bundle["threshold"])
    test_cal_ev = calibrate_events_vectorized(
        calibrator,
        test_work["src_type"],
        test_work["edge_type_index"],
        test_work["dst_type"],
        test_work[cal_field],
    )
    cal_agg = aggregate_node_scores(src_t, dst_t, test_cal_ev, topk=topk)
    cal_y_true = np.isin(cal_agg["node_ids"], gt_arr).astype(np.int8)
    cal_y_hat = (cal_agg["topk_mean"] > cal_thr).astype(np.int8)
    cal_metrics = _ranking_metrics(cal_y_true, cal_y_hat, cal_agg["topk_mean"])
    cal_strata = compute_within_type_activity_auroc(
        cal_agg["node_ids"],
        cal_agg["topk_mean"],
        cal_y_true,
        cal_y_hat,
        cal_agg["counts"],
        node_types,
    )

    # Uncalibrated within-type/activity AUROC on score_phase2 topk_mean
    raw_p2_agg = node_score_cache["score_phase2"]
    vmax_p2_t5 = frozen_track1_thresholds.get("score_phase2", {}).get(f"top{topk}_mean")
    if vmax_p2_t5 is None:
        vmax_p2_t5 = float(np.max(val_node_cache["score_phase2"]["topk_mean"]))
    det_p2_top5 = orthrus_detect_val_max_kmeans(
        np.array([vmax_p2_t5], dtype=np.float64),
        raw_p2_agg["node_ids"],
        raw_p2_agg["topk_mean"],
        random_state=kmeans_random_state,
    )
    raw_p2_strata = compute_within_type_activity_auroc(
        raw_p2_agg["node_ids"],
        raw_p2_agg["topk_mean"],
        ref_y_true,
        det_p2_top5["y_hat"],
        raw_p2_agg["counts"],
        node_types,
    )

    # Hits@1/5/10 diagnostics on attack vs normal events
    is_atk_ev = np.isin(src_t, gt_arr) | np.isin(dst_t, gt_arr)
    hits_diag: dict[str, Any] = {}
    for rank_col in ("fwd_rank", "bwd_rank"):
        if rank_col not in test_work:
            continue
        rk = test_work[rank_col]
        if int(rk.max(initial=0)) == 0:
            continue
        hits_diag[rank_col] = {
            "normal": {
                f"hits_at_{k}": float((rk[~is_atk_ev] <= k).mean()) if np.any(~is_atk_ev) else None
                for k in (1, 5, 10)
            },
            "attack_related": {
                f"hits_at_{k}": float((rk[is_atk_ev] <= k).mean()) if np.any(is_atk_ev) else None
                for k in (1, 5, 10)
            },
        }

    # Event-level AUROC breakdown
    yt_ev = is_atk_ev.astype(np.int8)
    ev_auroc = {}
    for col in candidate_fields:
        if col in test_work and np.unique(yt_ev).size == 2:
            if col == "loss_bwd" and np.all(test_work[col] == 0):
                continue
            m_ev = compute_classification_metrics(yt_ev, np.zeros_like(yt_ev), test_work[col])
            ev_auroc[col] = {
                "auroc": _finite_float(m_ev["auroc"]),
                "auprc": _finite_float(m_ev["auprc"]),
            }

    forensics: dict[str, Any] = {}
    if nodeid2msg is not None:
        vmax_p2_nm = frozen_track1_thresholds.get("score_phase2", {}).get("node_mean")
        if vmax_p2_nm is None:
            vmax_p2_nm = float(np.max(val_node_cache["score_phase2"]["node_mean"]))
        forensics["raw_score_phase2_node_mean"] = _forensic_node_summary(
            dataset, raw_p2_agg["node_ids"], raw_p2_agg["node_mean"],
            raw_p2_agg["counts"], ref_y_true,
            orthrus_detect_val_max_kmeans(
                np.array([vmax_p2_nm], dtype=np.float64),
                raw_p2_agg["node_ids"],
                raw_p2_agg["node_mean"],
                random_state=kmeans_random_state,
            )["y_hat"],
            nodeid2msg,
        )
        forensics["calibrated_score_phase2_top5"] = _forensic_node_summary(
            dataset, cal_agg["node_ids"], cal_agg["topk_mean"],
            cal_agg["counts"], cal_y_true, cal_y_hat, nodeid2msg
        )
        gap_map: dict[str, Any] = {}
        for g_field in ("loss_type", "loss_fwd", "z_fused", "score_phase2"):
            if g_field not in node_score_cache:
                continue
            t_agg_f = node_score_cache[g_field]
            v_agg_f = val_node_cache[g_field]
            gap_map[g_field] = {}
            for ak, al in (("node_max", "node_max"), ("topk_mean", f"top{topk}_mean")):
                fvm = frozen_track1_thresholds.get(g_field, {}).get(al)
                vm_arr = np.array([fvm], dtype=np.float64) if fvm is not None else v_agg_f[ak]
                det_vm = orthrus_detect_val_max_kmeans(
                    vm_arr, t_agg_f["node_ids"], t_agg_f[ak], random_state=kmeans_random_state
                )
                gap_map[g_field][al] = extract_top20_gap_forensics(
                    t_agg_f["node_ids"],
                    t_agg_f[ak],
                    t_agg_f["counts"],
                    ref_y_true,
                    det_vm["y_hat"],
                    nodeid2msg,
                )
        forensics["top20_gap_forensics"] = gap_map

    return {
        "evidence_tier": EVIDENCE_TIER,
        "dataset": dataset,
        "z_fusion_stats": used_z_stats,
        "track1_orthrus_val_max_kmeans": track1,
        "track1_orthrus_exact_kmeans_top20": track1_exact_km20,
        "track1_orthrus_val_max_only": track1_vmax_only,
        "track2_p0_calibrated": {
            "field": cal_field,
            "threshold": cal_thr,
            "node_metrics": cal_metrics,
            "within_type_activity": cal_strata,
        },
        "track2_raw_score_phase2_top5_within_type_activity": raw_p2_strata,
        "event_level_auroc": ev_auroc,
        "semantic_cluster_hits": hits_diag,
        "forensics": forensics,
    }
