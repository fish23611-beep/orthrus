"""Paper 2 locked backend: Interval-aware directed temporal tracing, M1b_CrossStage_Hard,
event-balanced 2-fold diurnal ProtoB (with 15-min boundary buffer), quantile-adaptive
passive Hub blocking, and Decoupled PC-DSF reconstruction.

Zero dependency on Paper 1 analyses/ scripts. Pure CPU, strictly zero-leakage.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
import heapq
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from paper2.schema import (
    DATASET_SPECS,
    INFLOW_TO_SUBJECT_RELS,
    PAPER2_CACHE_ROOT,
    REL_GROUP_TO_STAGE,
)

WINDOW_NS_DEFAULT = 900 * 1_000_000_000  # 15 minutes in nanoseconds
FP_BUDGETS = (0, 1, 5)
R_WEAK_PRIMARY = 30.0
R_PAIR_DEV = 2.0
PAIR_CAP_PER_HOUR = 4.0


# =============================================================================
# Core Utilities: Degrees, Familiarity, Calibrator, Metrics
# =============================================================================


def compute_unique_neighbor_degrees(
    src: np.ndarray,
    dst: np.ndarray,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected unique neighbor degree per active node + dense array `int32[num_nodes]`."""
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    dense = np.zeros(int(num_nodes), dtype=np.int32)
    if s.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), dense

    m = s != d
    u = np.minimum(s[m], d[m])
    v = np.maximum(s[m], d[m])
    if u.size == 0:
        uniq = np.unique(np.concatenate([s, d]))
        return uniq, np.zeros(uniq.size, dtype=np.int32), dense

    # Fast 64-bit packed key deduplication (exact when num_nodes < 2^32)
    keys = (u << 32) | v
    keys = np.unique(keys)
    uu = keys >> 32
    vv = keys & 0xFFFFFFFF
    endpoints = np.concatenate([uu, vv])
    uniq, cnt = np.unique(endpoints, return_counts=True)
    deg = cnt.astype(np.int32)
    dense[uniq] = deg
    return uniq, deg, dense


def familiarity_edge_score(
    raw_score: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    node_gamma: np.ndarray,
) -> np.ndarray:
    """Dual-endpoint geometric familiarity damping on positive scores."""
    w = np.sqrt(node_gamma[src] * node_gamma[dst])
    return np.where(raw_score > 0.0, w * raw_score, raw_score).astype(np.float32)


def fit_adaptive_hub_thresholds(
    val_uniq: np.ndarray,
    val_deg_dense: np.ndarray,
    node_types: np.ndarray,
    *,
    quantile: float = 99.5,
    passive_floor: int = 50,
    subject_floor: int = 200,
) -> tuple[int, int]:
    """Fit quantile-adaptive passive & subject Hub degree thresholds strictly on benign VAL."""
    if val_uniq.size == 0:
        return int(passive_floor), int(subject_floor)
    passive_mask = (node_types[val_uniq] == 1) | (node_types[val_uniq] == 2)
    p_nodes = val_uniq[passive_mask]
    if p_nodes.size == 0:
        hub_p = int(passive_floor)
    else:
        q_p = int(math.ceil(float(np.percentile(val_deg_dense[p_nodes], float(quantile)))))
        hub_p = max(q_p, int(passive_floor))

    s_nodes = val_uniq[node_types[val_uniq] == 0]
    if s_nodes.size == 0:
        hub_s = int(subject_floor)
    else:
        q_s = int(math.ceil(float(np.percentile(val_deg_dense[s_nodes], float(quantile)))))
        hub_s = max(q_s, int(subject_floor))
    return hub_p, hub_s


def fit_adaptive_passive_hub_threshold(
    val_uniq: np.ndarray,
    val_deg_dense: np.ndarray,
    node_types: np.ndarray,
    *,
    quantile: float = 99.5,
    floor: int = 50,
) -> int:
    """Backward-compatible wrapper returning passive Hub threshold."""
    hub_p, _ = fit_adaptive_hub_thresholds(
        val_uniq, val_deg_dense, node_types, quantile=quantile, passive_floor=floor
    )
    return hub_p


class EmpiricalTailCalibrator:
    """Strictly dev-fitted -log10 empirical survival mapping with smooth POT continuation."""

    def __init__(self) -> None:
        self.sorted_dev_: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_dev_: int = 0
        self.max_dev_: float = 0.0
        self.q_max_dev_: float = 0.0
        self.sigma_tail_: float = 1.0

    def fit(self, dev_scores: np.ndarray) -> "EmpiricalTailCalibrator":
        arr = np.sort(np.asarray(dev_scores, dtype=np.float64))
        self.sorted_dev_ = arr
        self.n_dev_ = int(arr.size)
        self.max_dev_ = float(arr[-1])
        self.q_max_dev_ = float(math.log10(self.n_dev_ + 1.0))
        u_999 = float(np.quantile(arr, 0.999))
        tail_exc = arr[arr > u_999] - u_999
        mean_exc = float(np.mean(tail_exc)) if tail_exc.size > 0 else float(np.std(arr))
        self.sigma_tail_ = max(mean_exc, 1e-3)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        sc = np.asarray(scores, dtype=np.float64)
        idx = np.searchsorted(self.sorted_dev_, sc, side="left")
        n_ge = (self.n_dev_ - idx).astype(np.float64)
        p_emp = (n_ge + 1.0) / (self.n_dev_ + 1.0)
        q = -np.log10(p_emp)
        above = sc > self.max_dev_
        if np.any(above):
            q[above] = self.q_max_dev_ + (sc[above] - self.max_dev_) / (self.sigma_tail_ * math.log(10.0))
        return q.astype(np.float32)

    def hourly_threshold_on_q(
        self, dev_q: np.ndarray, dev_hours: float, rate_per_hour: float, k_min: int = 10
    ) -> tuple[float, int]:
        n = int(dev_q.size)
        k = max(int(k_min), min(n - 1, int(round(float(rate_per_hour) * max(float(dev_hours), 1e-6)))))
        thr = float(np.partition(dev_q, n - k)[n - k])
        return thr, k


def eval_node_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cont_scores: np.ndarray,
    test_days: float,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)
    sc = np.asarray(cont_scores, dtype=np.float64)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (not math.isnan(prec) and not math.isnan(rec) and (prec + rec) > 0) else float("nan")
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(tp * tn - fp * fn) / denom if denom > 0 else float("nan")
    auprc = float(average_precision_score(yt, sc)) if (tp + fn) > 0 and (tn + fp) > 0 else float("nan")
    auroc = float(roc_auc_score(yt, sc)) if (tp + fn) > 0 and (tn + fp) > 0 else float("nan")

    zero_fp_status = "TP>0/0FP" if (tp > 0 and fp == 0) else ("0TP/0FP" if (tp == 0 and fp == 0) else f"TP={tp}/FP={fp}")
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": None if math.isnan(prec) else round(prec, 4),
        "recall": None if math.isnan(rec) else round(rec, 4),
        "f1": None if math.isnan(f1) else round(f1, 4),
        "mcc": None if math.isnan(mcc) else round(mcc, 4),
        "auprc": None if math.isnan(auprc) else round(auprc, 6),
        "auroc": None if math.isnan(auroc) else round(auroc, 4),
        "fp_per_host_day": round(float(fp) / max(float(test_days), 1e-6), 4),
        "zero_fp_status": zero_fp_status,
    }


def oracle_tp_at_fp(y_true: np.ndarray, scores: np.ndarray, budgets: tuple[int, ...] = (0, 1, 5)) -> dict[str, int]:
    order = np.argsort(-scores, kind="mergesort")
    yt = y_true[order]
    sc = scores[order]
    n = sc.size
    tp = fp = 0
    best = {b: 0 for b in budgets}
    i = 0
    while i < n:
        j = i
        val = sc[i]
        while j < n and sc[j] == val:
            if yt[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        for b in budgets:
            if fp <= b and tp > best[b]:
                best[b] = tp
        if fp > max(budgets):
            break
        i = j
    return {str(b): int(best[b]) for b in budgets}


# =============================================================================
# Cache Loader (Strictly Enforcing Closed-Book Discipline)
# =============================================================================


def load_paper2_cache_bundle(
    dataset_name: str,
    *,
    cache_root: str | Path = PAPER2_CACHE_ROOT,
    load_test_gt: bool = True,
    allow_closed_book_unlock: bool = False,
) -> dict[str, Any]:
    """Load unified Paper 2 interval cache (train stats, val, test, node meta).

    Raises RuntimeError if `load_test_gt=True` on closed-book datasets (cadets_e3 / clearscope_e3)
    without explicit `allow_closed_book_unlock=True`.
    """
    ds = dataset_name.lower()
    spec = DATASET_SPECS[ds]
    if spec.closed_book_locked and load_test_gt and not allow_closed_book_unlock:
        raise RuntimeError(
            f"CLOSED-BOOK VIOLATION BLOCKED: {ds} is locked for Stage 1! "
            "Do NOT read or evaluate TEST ground-truth labels on closed-book datasets."
        )

    cdir = Path(cache_root) / ds
    manifest = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
    vocab = json.loads((cdir / "vocab.json").read_text(encoding="utf-8"))

    with np.load(cdir / "node_meta.npz") as nm:
        node_types = nm["node_types"]
        node_tpl_id = nm["node_tpl_id"]
        node_role_id = nm["node_role_id"]
        node_cat_id = nm["node_cat_id"]
        node_train_tpl_count = nm["node_train_tpl_count"]
        node_gamma = nm["node_gamma"]

    num_nodes = int(node_types.size)

    splits: dict[str, dict[str, np.ndarray]] = {}
    for sp in ("val", "test"):
        with np.load(cdir / f"events_{sp}.npz") as z:
            splits[sp] = {k: z[k] for k in z.files}

    val_full = splits["val"]
    test = splits["test"]

    def _span_hours(sp_d: dict[str, np.ndarray]) -> float:
        if sp_d["t_first"].size == 0:
            return 0.0
        return float(int(sp_d["t_last"].max()) - int(sp_d["t_first"].min())) / 3.6e12

    val_hours = _span_hours(val_full)
    test_hours = _span_hours(test)

    val_uniq, _val_deg, val_deg_dense = compute_unique_neighbor_degrees(val_full["src"], val_full["dst"], num_nodes)
    test_uniq, _test_deg, test_deg_dense = compute_unique_neighbor_degrees(test["src"], test["dst"], num_nodes)
    hub_deg_passive, hub_deg_subject = fit_adaptive_hub_thresholds(
        val_uniq, val_deg_dense, node_types, quantile=99.5, passive_floor=50, subject_floor=200
    )

    gt_nodes: set[int] = set()
    attack_to_nodes: dict[str, set[int]] = {}
    test_y_true: np.ndarray | None = None
    if load_test_gt:
        gt_path = cdir / "gt_eval.json"
        gt_obj = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_nodes = {int(x) for x in gt_obj["gt_nodes"]}
        attack_to_nodes = {str(k): {int(x) for x in v} for k, v in gt_obj["attack_to_nodes"].items()}
        gt_mask = np.zeros(num_nodes, dtype=bool)
        if gt_nodes:
            arr = np.array(sorted(gt_nodes), dtype=np.int64)
            gt_mask[arr[arr < num_nodes]] = True
        test_y_true = gt_mask[test_uniq].astype(np.int8)

    return {
        "dataset": ds,
        "cache_dir": str(cdir),
        "manifest": manifest,
        "vocab": vocab,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tpl_id": node_tpl_id,
        "node_role_id": node_role_id,
        "node_cat_id": node_cat_id,
        "node_train_tpl_count": node_train_tpl_count,
        "node_gamma": node_gamma,
        "val_full": val_full,
        "test": test,
        "val_hours": val_hours,
        "test_hours": test_hours,
        "test_days": test_hours / 24.0,
        "val_uniq": val_uniq,
        "val_deg_dense": val_deg_dense,
        "test_uniq": test_uniq,
        "test_deg_dense": test_deg_dense,
        "hub_deg_passive_val": hub_deg_passive,
        "hub_deg_subject_val": hub_deg_subject,
        "gt_nodes": gt_nodes,
        "attack_to_nodes": attack_to_nodes,
        "test_y_true": test_y_true,
    }


# =============================================================================
# Event-Balanced 2-Fold Diurnal ProtoB Split with 15-Minute Boundary Buffer
# =============================================================================


def split_val_balanced_diurnal_blocks(
    val_full: dict[str, np.ndarray],
    val_lt: np.ndarray,
    num_nodes: int,
    *,
    buffer_ns: int = WINDOW_NS_DEFAULT,
    min_block_slots: int = 2,
    drop_penalty: float = 2.0,
) -> dict[str, Any]:
    """Split VAL chronologically into 2K event-balanced alternating blocks covering full diurnal cycle,
    aligned to native 15-minute buckets with a dropped 15-minute quiet separator slot between every
    pair of adjacent blocks.

    Guarantees:
    - Strictly `t_first(block m+1) - t_last(block m) >= buffer_ns` (15 minutes) for every edge across
      adjacent blocks (zero 15-min tracing window bleed across folds).
    - Near-50/50 Fold 0 / Fold 1 event balance while placing separator gaps in quiet slots (<9% drop).
    - Zero leakage: depends exclusively on benign VAL edge timestamps.
    """
    t_first = val_full["t_first"]
    t_last = val_full["t_last"]
    n = int(t_first.size)
    if n == 0:
        raise ValueError("Empty VAL split")

    b_f = t_first // int(buffer_ns)
    b_l = t_last // int(buffer_ns)
    b_min = int(b_f.min())
    b_max = int(b_l.max())
    M = b_max - b_min + 1
    span_h = (int(t_last.max()) - int(t_first.min())) / 3.6e12

    if span_h >= 18.0:
        K2 = 12
    elif span_h >= 12.0:
        K2 = 8
    elif span_h >= 6.0:
        K2 = 6
    else:
        K2 = 4
    while K2 > 4 and M < K2 * (min_block_slots + 1) - 1:
        K2 -= 2
    if M < 4 * (min_block_slots + 1) - 1:
        K2 = 2
        min_block_slots = max(1, (M - 1) // 2)

    counts = np.bincount((b_f - b_min).astype(np.int64), minlength=M).astype(np.float64)
    pref = np.zeros(M + 1, dtype=np.float64)
    pref[1:] = np.cumsum(counts)
    total = float(pref[M])
    target = max(total / float(K2), 1.0)

    # Exact 1D DP placing (K2 - 1) quiet 15-min separator slots g_1 < ... < g_{K2-1}
    INF = 1e18
    dp = np.full((K2, M), INF, dtype=np.float64)
    par = np.full((K2, M), -1, dtype=np.int32)

    for g in range(min_block_slots, M - (K2 - 1) * (min_block_slots + 1) + 1):
        e0 = pref[g] - pref[0]
        dp[1, g] = ((e0 - target) / target) ** 2 + drop_penalty * (counts[g] / target)

    for m in range(2, K2):
        lo_g = m * min_block_slots + (m - 1)
        hi_g = M - (K2 - m) * (min_block_slots + 1) + 1
        for g in range(lo_g, hi_g):
            best_c = INF
            best_p = -1
            drop_c = drop_penalty * (counts[g] / target)
            for pg in range((m - 1) * min_block_slots + (m - 2), g - min_block_slots):
                prev_v = dp[m - 1, pg]
                if prev_v >= INF * 0.5:
                    continue
                em = pref[g] - pref[pg + 1]
                c = prev_v + ((em - target) / target) ** 2 + drop_c
                if c < best_c:
                    best_c = c
                    best_p = pg
            dp[m, g] = best_c
            par[m, g] = best_p

    best_total = INF
    best_last = -1
    for g in range((K2 - 1) * min_block_slots + (K2 - 2), M - min_block_slots):
        prev_v = dp[K2 - 1, g]
        if prev_v >= INF * 0.5:
            continue
        elast = pref[M] - pref[g + 1]
        c = prev_v + ((elast - target) / target) ** 2
        if c < best_total:
            best_total = c
            best_last = g

    gaps = [0] * (K2 - 1)
    cur = best_last
    for m in range(K2 - 1, 0, -1):
        gaps[m - 1] = cur
        cur = int(par[m, cur])

    # Map every slot s in 0..M-1 to block id 0..K2-1 or -1 for separator gap slots
    slot_to_blk = np.full(M, -1, dtype=np.int16)
    start = 0
    for b_idx, g in enumerate(gaps):
        slot_to_blk[start:g] = b_idx
        start = g + 1
    slot_to_blk[start:M] = K2 - 1

    bf_blk = slot_to_blk[(b_f - b_min).astype(np.int64)]
    bl_blk = slot_to_blk[(b_l - b_min).astype(np.int64)]
    blk_id = np.where((bf_blk >= 0) & (bf_blk == bl_blk), bf_blk, -1).astype(np.int16)

    dropped_buf = int((blk_id < 0).sum())
    folds: dict[int, dict[str, Any]] = {}
    for f in (0, 1):
        mask = (blk_id >= 0) & ((blk_id % 2) == f)
        idx = np.flatnonzero(mask)
        sub = {k: v[idx] for k, v in val_full.items()}
        sub_lt = val_lt[idx]
        eff_ns = 0
        f_blks = [b for b in range(K2) if b % 2 == f]
        for b in f_blks:
            bm = blk_id[idx] == b
            if np.any(bm):
                eff_ns += int(sub["t_last"][bm].max()) - int(sub["t_first"][bm].min())
        eff_hours = max(float(eff_ns) / 3.6e12, 0.25)
        u_nodes, _u_deg, deg_dense = compute_unique_neighbor_degrees(sub["src"], sub["dst"], num_nodes)
        folds[f] = {
            "split": sub,
            "lt": sub_lt,
            "hours": eff_hours,
            "n_events": int(idx.size),
            "blocks": f_blks,
            "uniq_nodes": u_nodes,
            "deg_dense": deg_dense,
        }

    return {
        "n_blocks": K2,
        "buffer_sec": int(buffer_ns // 1_000_000_000),
        "gap_slots": gaps,
        "dropped_buffer_events": dropped_buf,
        "dropped_buffer_pct": round(100.0 * dropped_buf / max(n, 1), 3),
        "folds": folds,
    }


# =============================================================================
# Interval-Aware Temporal Graph with Quantile-Adaptive Passive Hub Blocking
# =============================================================================


class IntervalTemporalGraph:
    """CSR forward/backward interval temporal graph supporting both:
    - `use_interval=True`: exact interval causality `t_first(e1) <= t_last(e2)` (arrival = max(tw, t_first(e2)))
    - `use_interval=False`: point-time ablation `t_first(e1) <= t_first(e2)` (arrival = t_first(e2))
    And both Hub modes:
    - `hub_mode="adaptive_passive"`: passive-only Hub mask (`deg > hub_deg_passive | c_train > 1000`),
      NEVER blocking `subject`, capping high-deg subject fan-out to Top-K high-score edges!
    - `hub_mode="legacy_hard200"`: legacy Paper 1/P0 rule (`deg > 200 | (is_passive & c_train > 1000)`).
    """

    def __init__(
        self,
        split: dict[str, np.ndarray],
        num_nodes: int,
        node_types: np.ndarray,
        node_tpl_id: np.ndarray,
        node_role_id: np.ndarray,
        node_cat_id: np.ndarray,
        node_gamma: np.ndarray,
        node_train_tpl_count: np.ndarray,
        node_deg_dense: np.ndarray,
        *,
        use_interval: bool = True,
        hub_mode: str = "adaptive_passive",
        hub_deg_passive: int = 200,
        hub_deg_subject: int = 200,
        hub_train_thr: int = 1000,
        top_k_subject_fanout: int = 16,
        interval_max_span_ns: int = WINDOW_NS_DEFAULT,
    ) -> None:
        t0 = perf_counter()
        self.src = np.asarray(split["src"], dtype=np.int64)
        self.dst = np.asarray(split["dst"], dtype=np.int64)
        self.t_first = np.asarray(split["t_first"], dtype=np.int64)
        self.t_last = np.asarray(split["t_last"], dtype=np.int64) if use_interval else self.t_first
        self.t = self.t_first  # canonical anchor timestamp
        self.count = np.asarray(split["count"], dtype=np.int32)
        self.rel = np.asarray(split["rel"], dtype=np.int8)
        self.rel_group = np.asarray(split["rel_group"], dtype=np.int8)
        self.edge_stage = np.asarray(split["stage"], dtype=np.int8)
        self.num_nodes = int(num_nodes)
        self.num_edges = int(self.src.size)
        self.use_interval = bool(use_interval)
        self.hub_mode = str(hub_mode)
        self.hub_deg_passive = int(hub_deg_passive)
        self.hub_deg_subject = int(hub_deg_subject)
        self.top_k_subject_fanout = int(top_k_subject_fanout)
        self.interval_max_span_ns = int(interval_max_span_ns)

        self.node_types = node_types
        self.node_tpl_id = node_tpl_id
        self.node_role_id = node_role_id
        self.node_cat_id = node_cat_id
        self.node_gamma = node_gamma
        self.node_train_tpl_count = node_train_tpl_count
        self.node_deg_dense = node_deg_dense

        is_passive = (node_types == 1) | (node_types == 2)
        if hub_mode == "adaptive_passive":
            self.is_passive_hub = is_passive & (
                (node_deg_dense > int(hub_deg_passive)) | (node_train_tpl_count > int(hub_train_thr))
            )
            self.is_high_deg_subject = (node_types == 0) & (node_deg_dense > int(hub_deg_subject))
            # Transit-blocking hub mask: prevents bridging unrelated nodes through passive hubs OR
            # extreme super-daemon subjects (> Q_val_subject(0.995)), while NEVER killing a subject
            # itself (high-deg subjects still collect 1-hop corroboration & Top-K anomalous hop-0 trace).
            self.is_hub = self.is_passive_hub | self.is_high_deg_subject
            denom_arr = np.where(is_passive, float(max(hub_deg_passive, 50)), float(max(hub_deg_subject, 200)))
        elif hub_mode == "legacy_hard200":
            self.is_passive_hub = is_passive & (
                (node_deg_dense > 200) | (node_train_tpl_count > int(hub_train_thr))
            )
            self.is_high_deg_subject = np.zeros(self.num_nodes, dtype=bool)
            self.is_hub = (node_deg_dense > 200) | (is_passive & (node_train_tpl_count > int(hub_train_thr)))
            denom_arr = np.full(self.num_nodes, 200.0, dtype=np.float64)
        else:
            raise ValueError(f"Unknown hub_mode={hub_mode!r}")

        log_deg_norm = np.log1p(node_deg_dense.astype(np.float64)) / np.log1p(denom_arr)
        log_tr_norm = np.log1p(node_train_tpl_count.astype(np.float64)) / math.log1p(float(hub_train_thr))
        self.node_hub_cost = (
            np.maximum(0.0, log_deg_norm - 0.30) + 0.50 * is_passive.astype(np.float64) * np.minimum(log_tr_norm, 2.0)
        ).astype(np.float32)

        inflow = INFLOW_TO_SUBJECT_RELS[self.rel]
        self.edge_actor = np.where(inflow, self.dst, self.src).astype(np.int64)
        self.edge_peer = np.where(inflow, self.src, self.dst).astype(np.int64)

        # Build forward CSR sorted by (src, t_first)
        out_ord = np.argsort(self.src, kind="mergesort")
        self.out_eid = out_ord.astype(np.int32)
        self.out_t_first = self.t_first[out_ord]
        self.out_t_last = self.t_last[out_ord]
        self.out_dst = self.dst[out_ord]
        self.out_rel = self.rel[out_ord]
        self.out_ptr = np.searchsorted(self.src[out_ord], np.arange(self.num_nodes + 1, dtype=np.int64)).astype(np.int32)

        # Build backward CSR sorted by (dst, t_first)
        in_ord = np.argsort(self.dst, kind="mergesort")
        self.in_eid = in_ord.astype(np.int32)
        self.in_t_first = self.t_first[in_ord]
        self.in_t_last = self.t_last[in_ord]
        self.in_src = self.src[in_ord]
        self.in_rel = self.rel[in_ord]
        self.in_ptr = np.searchsorted(self.dst[in_ord], np.arange(self.num_nodes + 1, dtype=np.int64)).astype(np.int32)

        self.build_seconds = round(perf_counter() - t0, 3)

    def edge_pair_key(self, eid: int) -> tuple[int, int]:
        u = int(self.src[eid])
        v = int(self.dst[eid])
        return (u, v) if u <= v else (v, u)

    def edge_coarse_key(self, eid: int) -> tuple[int, int, int]:
        ar = int(self.node_role_id[int(self.edge_actor[eid])])
        pc = int(self.node_cat_id[int(self.edge_peer[eid])])
        rg = int(self.rel_group[eid])
        return (ar, pc, rg)

    def _fwd_slice_bounds(self, w: int, tw: int, t_hi: int) -> tuple[int, int, int]:
        p0 = int(self.out_ptr[w])
        p1 = int(self.out_ptr[w + 1])
        if p0 >= p1:
            return p0, 0, 0
        tf_slice = self.out_t_first[p0:p1]
        lo_search = (tw - self.interval_max_span_ns) if self.use_interval else tw
        lo = int(np.searchsorted(tf_slice, lo_search, side="left"))
        hi = int(np.searchsorted(tf_slice, t_hi, side="right"))
        return p0, lo, hi

    def _bwd_slice_bounds(self, w: int, t_lo: int, tw: int) -> tuple[int, int, int]:
        p0 = int(self.in_ptr[w])
        p1 = int(self.in_ptr[w + 1])
        if p0 >= p1:
            return p0, 0, 0
        tf_slice = self.in_t_first[p0:p1]
        lo_search = (t_lo - self.interval_max_span_ns) if self.use_interval else t_lo
        lo = int(np.searchsorted(tf_slice, lo_search, side="left"))
        hi = int(np.searchsorted(tf_slice, tw, side="right"))
        return p0, lo, hi

    def find_directed_weak_pairs(
        self,
        weak_eids: np.ndarray,
        q_scores: np.ndarray,
        *,
        window_ns: int = WINDOW_NS_DEFAULT,
        max_hops: int = 3,
        max_bfs_edges: int = 300,
    ) -> list[dict[str, Any]]:
        """Discover causally-connected weak pairs using coarse semantic-action dedup + interval causality."""
        if weak_eids.size < 2:
            return []

        # Index weak candidate edges by src sorted by t_first
        w_sorted = weak_eids[np.argsort(self.t_first[weak_eids], kind="mergesort")]
        weak_by_src: dict[int, tuple[list[int], list[int], list[int]]] = {}
        w_pair: dict[int, tuple[int, int]] = {}
        w_ckey: dict[int, tuple[int, int, int]] = {}
        for e in w_sorted.tolist():
            u = int(self.src[e])
            tf = int(self.t_first[e])
            tl = int(self.t_last[e])
            rec = weak_by_src.get(u)
            if rec is None:
                weak_by_src[u] = ([tf], [tl], [e])
            else:
                rec[0].append(tf)
                rec[1].append(tl)
                rec[2].append(e)
            w_pair[e] = self.edge_pair_key(e)
            w_ckey[e] = self.edge_coarse_key(e)

        best_pair_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        top_k_wp = max(16, self.top_k_subject_fanout // 2)

        for e1 in w_sorted.tolist():
            v1 = int(self.dst[e1])
            if self.is_hub[v1]:
                continue
            t1 = int(self.t_first[e1])
            t_hi = t1 + window_ns
            p1_key = w_pair[e1]
            c1_key = w_ckey[e1]
            q1 = float(q_scores[e1])

            reached_t: dict[int, tuple[int, int]] = {v1: (t1, 0)}
            bfs_q: deque[tuple[int, int, int]] = deque([(v1, t1, 0)])
            edges_seen = 0

            while bfs_q and edges_seen < max_bfs_edges:
                w, tw, hop = bfs_q.popleft()
                cur_best = reached_t.get(w)
                if cur_best is not None and tw > cur_best[0]:
                    continue

                rec = weak_by_src.get(w)
                if rec is not None:
                    tf_list, tl_list, e_list = rec
                    lo_s = (tw - self.interval_max_span_ns) if self.use_interval else tw
                    lo = bisect_left(tf_list, lo_s)
                    hi = bisect_right(tf_list, t_hi)
                    for j in range(lo, hi):
                        if tl_list[j] < tw:
                            continue
                        e2 = e_list[j]
                        if e2 == e1:
                            continue
                        if w_pair[e2] == p1_key or w_ckey[e2] == c1_key:
                            continue
                        q2 = float(q_scores[e2])
                        pscore = min(q1, q2) + 0.5 * max(q1, q2) - 0.15 * float(hop)
                        pkey = (e1, e2) if e1 < e2 else (e2, e1)
                        prev_p = best_pair_by_key.get(pkey)
                        if prev_p is None or pscore > prev_p["pair_score"]:
                            t_eff = max(tw, tf_list[j]) if self.use_interval else tf_list[j]
                            best_pair_by_key[pkey] = {
                                "e1": e1,
                                "e2": e2,
                                "hops": hop,
                                "dt_sec": round((t_eff - t1) / 1e9, 3),
                                "q1": q1,
                                "q2": q2,
                                "pair_score": pscore,
                            }

                if hop >= max_hops:
                    continue

                p0, lo_e, hi_e = self._fwd_slice_bounds(w, tw, t_hi)
                if lo_e >= hi_e:
                    continue

                # For high-deg subject w, rank by highest edge q_score + weak_by_src priority and cap fanout
                earliest_dst: dict[int, tuple[int, float]] = {}  # d_node -> (earliest_arr, max_q)
                eids_sl = self.out_eid[p0 + lo_e : p0 + hi_e]
                dsts_sl = self.out_dst[p0 + lo_e : p0 + hi_e]
                tfs_sl = self.out_t_first[p0 + lo_e : p0 + hi_e]
                tls_sl = self.out_t_last[p0 + lo_e : p0 + hi_e]

                for eid_np, d_np, tf_np, tl_np in zip(
                    eids_sl.tolist(), dsts_sl.tolist(), tfs_sl.tolist(), tls_sl.tolist()
                ):
                    if tl_np < tw or d_np == w or self.is_hub[d_np]:
                        continue
                    arr_t = tw if (self.use_interval and tf_np < tw) else tf_np
                    qv = float(q_scores[eid_np])
                    prev_ed = earliest_dst.get(d_np)
                    if prev_ed is None:
                        earliest_dst[d_np] = (arr_t, qv)
                    else:
                        earliest_dst[d_np] = (min(prev_ed[0], arr_t), max(prev_ed[1], qv))

                if self.is_high_deg_subject[w]:
                    nbrs = sorted(
                        earliest_dst.items(),
                        key=lambda kv: (0 if kv[0] in weak_by_src else 1, -kv[1][1], int(self.node_deg_dense[kv[0]]), kv[1][0]),
                    )[:top_k_wp]
                else:
                    nbrs = sorted(
                        earliest_dst.items(),
                        key=lambda kv: (0 if kv[0] in weak_by_src else 1, int(self.node_deg_dense[kv[0]]), kv[1][0]),
                    )

                for d_node, (arr_t, _mq) in nbrs:
                    if edges_seen >= max_bfs_edges:
                        break
                    edges_seen += 1
                    prev_r = reached_t.get(d_node)
                    if prev_r is None or arr_t < prev_r[0]:
                        reached_t[d_node] = (arr_t, hop + 1)
                        bfs_q.append((d_node, arr_t, hop + 1))

        return sorted(best_pair_by_key.values(), key=lambda r: (-r["pair_score"], r["hops"], r["e1"], r["e2"]))

    def trace_local_directed(
        self,
        seed_eids: list[int],
        q_scores: np.ndarray,
        tau_weak: float,
        *,
        window_ns: int = WINDOW_NS_DEFAULT,
        max_hops: int = 3,
        max_edges: int = 1000,
    ) -> list[int]:
        """Bidirectional interval-respecting local directed trace with adaptive passive Hub blocking."""
        collected: set[int] = set()
        if not seed_eids:
            return []

        t_min_seed = min(int(self.t_first[e]) for e in seed_eids)
        t_max_seed = max(int(self.t_last[e]) for e in seed_eids)
        t_lo_global = t_min_seed - window_ns
        t_hi_global = t_max_seed + window_ns

        for e in seed_eids:
            collected.add(int(e))

        # --- Forward trace ---
        fwd_best_t: dict[int, int] = {}
        fwd_q: deque[tuple[int, int, int]] = deque()
        for e in seed_eids:
            v = int(self.dst[e])
            tv = int(self.t_first[e])
            # Never kill a high-deg subject seed endpoint under adaptive_passive;
            # only block passive hubs (or legacy_hard200 hubs).
            can_seed_expand = (not self.is_passive_hub[v]) if self.hub_mode == "adaptive_passive" else (not self.is_hub[v])
            if can_seed_expand:
                prev_t = fwd_best_t.get(v)
                if prev_t is None or tv < prev_t:
                    fwd_best_t[v] = tv
                    fwd_q.append((v, tv, 0))

        fwd_budget = max_edges // 2 + len(seed_eids)
        while fwd_q and len(collected) < fwd_budget:
            w, tw, hop = fwd_q.popleft()
            if hop >= max_hops or tw > fwd_best_t.get(w, tw):
                continue
            p0, lo, hi = self._fwd_slice_bounds(w, tw, t_hi_global)
            if lo >= hi:
                continue

            best_by_nr: dict[tuple[int, int], tuple[int, int, int]] = {}  # (dst, rel) -> (earliest_eid, max_q_eid, earliest_arr)
            eids_sl = self.out_eid[p0 + lo : p0 + hi]
            dsts_sl = self.out_dst[p0 + lo : p0 + hi]
            rels_sl = self.out_rel[p0 + lo : p0 + hi]
            tfs_sl = self.out_t_first[p0 + lo : p0 + hi]
            tls_sl = self.out_t_last[p0 + lo : p0 + hi]

            for eid_np, d_np, r_np, tf_np, tl_np in zip(
                eids_sl.tolist(), dsts_sl.tolist(), rels_sl.tolist(), tfs_sl.tolist(), tls_sl.tolist()
            ):
                if tl_np < tw or d_np == w:
                    continue
                arr_t = tw if (self.use_interval and tf_np < tw) else tf_np
                k_nr = (d_np, r_np)
                prev = best_by_nr.get(k_nr)
                if prev is None:
                    best_by_nr[k_nr] = (eid_np, eid_np, arr_t)
                else:
                    e_early, e_best, best_arr = prev
                    if arr_t < best_arr:
                        e_early = eid_np
                        best_arr = arr_t
                    if float(q_scores[eid_np]) > float(q_scores[e_best]):
                        e_best = eid_np
                    best_by_nr[k_nr] = (e_early, e_best, best_arr)

            cand_items = []
            for (d_node, _r), (e_early, e_best, best_arr) in best_by_nr.items():
                is_cand = 1 if float(q_scores[e_best]) >= tau_weak else 0
                is_nh = 1 if not self.is_hub[d_node] else 0
                cand_items.append(
                    (
                        -is_cand,
                        -float(q_scores[e_best]),
                        -is_nh,
                        int(self.node_deg_dense[d_node]),
                        best_arr,
                        d_node,
                        e_early,
                        e_best,
                    )
                )
            cand_items.sort()
            if self.is_high_deg_subject[w]:
                # High-deg subject: restrict fan-out strictly to Top-K anomalous edges (q >= tau_weak)
                cand_items = [it for it in cand_items if it[0] == -1][: self.top_k_subject_fanout]

            for item in cand_items:
                if len(collected) >= fwd_budget:
                    break
                best_arr, d_node, e_early, e_best = item[4], item[5], item[6], item[7]
                collected.add(e_early)
                if e_best != e_early and len(collected) < fwd_budget:
                    collected.add(e_best)
                if not self.is_hub[d_node]:
                    prev_t = fwd_best_t.get(d_node)
                    if prev_t is None or best_arr < prev_t:
                        fwd_best_t[d_node] = best_arr
                        if hop + 1 < max_hops:
                            fwd_q.append((d_node, best_arr, hop + 1))

        # --- Backward trace ---
        bwd_best_t: dict[int, int] = {}
        bwd_q: deque[tuple[int, int, int]] = deque()
        for e in seed_eids:
            u = int(self.src[e])
            tu = int(self.t_last[e]) if self.use_interval else int(self.t_first[e])
            can_seed_expand = (not self.is_passive_hub[u]) if self.hub_mode == "adaptive_passive" else (not self.is_hub[u])
            if can_seed_expand:
                prev_t = bwd_best_t.get(u)
                if prev_t is None or tu > prev_t:
                    bwd_best_t[u] = tu
                    bwd_q.append((u, tu, 0))

        while bwd_q and len(collected) < max_edges:
            w, tw, hop = bwd_q.popleft()
            if hop >= max_hops or tw < bwd_best_t.get(w, tw):
                continue
            p0, lo, hi = self._bwd_slice_bounds(w, t_lo_global, tw)
            if lo >= hi:
                continue

            best_by_nr_b: dict[tuple[int, int], tuple[int, int, int]] = {}  # (src, rel) -> (latest_eid, max_q_eid, latest_dep)
            eids_sl = self.in_eid[p0 + lo : p0 + hi]
            srcs_sl = self.in_src[p0 + lo : p0 + hi]
            rels_sl = self.in_rel[p0 + lo : p0 + hi]
            tfs_sl = self.in_t_first[p0 + lo : p0 + hi]
            tls_sl = self.in_t_last[p0 + lo : p0 + hi]

            for eid_np, s_np, r_np, tf_np, tl_np in zip(
                eids_sl.tolist(), srcs_sl.tolist(), rels_sl.tolist(), tfs_sl.tolist(), tls_sl.tolist()
            ):
                if tl_np < t_lo_global or tf_np > tw or s_np == w:
                    continue
                dep_t = min(tw, tl_np) if self.use_interval else tf_np
                k_nr = (s_np, r_np)
                prev = best_by_nr_b.get(k_nr)
                if prev is None:
                    best_by_nr_b[k_nr] = (eid_np, eid_np, dep_t)
                else:
                    e_late, e_best, best_dep = prev
                    if dep_t > best_dep:
                        e_late = eid_np
                        best_dep = dep_t
                    if float(q_scores[eid_np]) > float(q_scores[e_best]):
                        e_best = eid_np
                    best_by_nr_b[k_nr] = (e_late, e_best, best_dep)

            cand_items_b = []
            for (s_node, _r), (e_late, e_best, best_dep) in best_by_nr_b.items():
                is_cand = 1 if float(q_scores[e_best]) >= tau_weak else 0
                is_nh = 1 if not self.is_hub[s_node] else 0
                cand_items_b.append(
                    (
                        -is_cand,
                        -float(q_scores[e_best]),
                        -is_nh,
                        int(self.node_deg_dense[s_node]),
                        -best_dep,
                        s_node,
                        e_late,
                        e_best,
                    )
                )
            cand_items_b.sort()
            if self.is_high_deg_subject[w]:
                # High-deg subject: restrict fan-out strictly to Top-K anomalous edges (q >= tau_weak)
                cand_items_b = [it for it in cand_items_b if it[0] == -1][: self.top_k_subject_fanout]

            for item in cand_items_b:
                if len(collected) >= max_edges:
                    break
                best_dep = -item[4]
                s_node, e_late, e_best = item[5], item[6], item[7]
                collected.add(e_late)
                if e_best != e_late and len(collected) < max_edges:
                    collected.add(e_best)
                if not self.is_hub[s_node]:
                    prev_t = bwd_best_t.get(s_node)
                    if prev_t is None or best_dep > prev_t:
                        bwd_best_t[s_node] = best_dep
                        if hop + 1 < max_hops:
                            bwd_q.append((s_node, best_dep, hop + 1))

        return sorted(collected, key=lambda e: (int(self.t_first[e]), e))


# =============================================================================
# Triggering, Region Merging, M1b_CrossStage_Hard Corroboration, Decoupled PC-DSF
# =============================================================================


def _merge_traces_into_regions(
    graph: IntervalTemporalGraph,
    traces: list[dict[str, Any]],
    q_scores: np.ndarray,
    tau_weak: float,
    *,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_region_edges: int = 2000,
) -> list[list[int]]:
    if not traces:
        return []
    k = len(traces)
    trace_terms: list[set[int]] = []
    trace_t_min: list[int] = []
    trace_t_max: list[int] = []
    for tr in traces:
        eids = tr["edges"]
        terms: set[int] = set()
        t_lo = int(tr["t_center"])
        t_hi = int(tr["t_center"])
        for e in eids:
            tf = int(graph.t_first[e])
            tl = int(graph.t_last[e])
            if tf < t_lo:
                t_lo = tf
            if tl > t_hi:
                t_hi = tl
            if float(q_scores[e]) >= tau_weak:
                for w in (int(graph.src[e]), int(graph.dst[e])):
                    if not graph.is_hub[w] and float(graph.node_gamma[w]) * float(q_scores[e]) >= tau_weak:
                        terms.add(w)
        trace_terms.append(terms)
        trace_t_min.append(t_lo)
        trace_t_max.append(t_hi)

    parent = list(range(k))
    comp_tmin = list(trace_t_min)
    comp_tmax = list(trace_t_max)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        nmin = min(comp_tmin[ra], comp_tmin[rb])
        nmax = max(comp_tmax[ra], comp_tmax[rb])
        if (nmax - nmin) > 2 * window_ns:
            return
        parent[rb] = ra
        comp_tmin[ra] = nmin
        comp_tmax[ra] = nmax

    term_to_traces: dict[int, list[int]] = {}
    for i, ts in enumerate(trace_terms):
        for w in ts:
            term_to_traces.setdefault(w, []).append(i)

    for idxs in term_to_traces.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda idx: traces[idx]["t_center"])
        for j in range(1, len(idxs)):
            if traces[idxs[j]]["t_center"] - traces[idxs[j - 1]]["t_center"] <= window_ns:
                union(idxs[j - 1], idxs[j])

    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)

    regions: list[list[int]] = []
    for member_idxs in groups.values():
        eset: set[int] = set()
        seed_set: set[int] = set()
        for idx in member_idxs:
            eset.update(traces[idx]["edges"])
            seed_set.update(traces[idx]["seed_eids"])
        if len(eset) > max_region_edges:
            rest = sorted(eset - seed_set, key=lambda e: (-float(q_scores[e]), int(graph.t_first[e])))
            keep = list(seed_set) + rest[: max(0, max_region_edges - len(seed_set))]
            eset = set(keep)
        regions.append(sorted(eset, key=lambda e: (int(graph.t_first[e]), e)))
    return regions


def _extract_region_terminals(
    graph: IntervalTemporalGraph,
    region_eids: list[int],
    q_scores: np.ndarray,
    tau_weak: float,
) -> dict[int, int]:
    term_nom_edge: dict[int, int] = {}
    term_nom_score: dict[int, float] = {}
    for eid in region_eids:
        qv = float(q_scores[eid])
        if qv < tau_weak:
            continue
        for w in (int(graph.src[eid]), int(graph.dst[eid])):
            attr_w = float(graph.node_gamma[w]) * qv
            if attr_w >= tau_weak:
                prev = term_nom_score.get(w)
                if prev is None or attr_w > prev:
                    term_nom_score[w] = attr_w
                    term_nom_edge[w] = eid
    return term_nom_edge


def compute_m1b_corroboration(
    graph: IntervalTemporalGraph,
    reg_eids: list[int],
    term_nom_edge: dict[int, int],
    q_scores: np.ndarray,
    tau_weak: float,
    *,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_corrob_hops: int = 3,
    top_m_groups: int = 3,
    hop_decay: float = 0.85,
) -> dict[int, float]:
    """Locked M1b_CrossStage_Hard corroboration with interval causality."""
    out: dict[int, float] = {}
    if not reg_eids:
        return out

    fwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)  # (t_first, t_last, dst, eid)
    bwd: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)  # (t_first, t_last, src, eid)
    nodes_in_rec: set[int] = set()
    for eid in reg_eids:
        u, v = int(graph.src[eid]), int(graph.dst[eid])
        if u == v:
            continue
        tf = int(graph.t_first[eid])
        tl = int(graph.t_last[eid])
        fwd[u].append((tf, tl, v, eid))
        bwd[v].append((tf, tl, u, eid))
        nodes_in_rec.add(u)
        nodes_in_rec.add(v)
    for u in fwd:
        fwd[u].sort(key=lambda x: x[0])
    for v in bwd:
        bwd[v].sort(key=lambda x: x[0])

    edge_base_supp: dict[int, float] = {}
    edge_pair: dict[int, tuple[int, int]] = {}
    edge_coarse: dict[int, tuple[int, int, int]] = {}
    edge_st: dict[int, int] = {}
    for eid in reg_eids:
        qv = float(q_scores[eid])
        if qv >= tau_weak:
            u, v = int(graph.src[eid]), int(graph.dst[eid])
            w_fam = math.sqrt(float(graph.node_gamma[u]) * float(graph.node_gamma[v]))
            edge_base_supp[eid] = w_fam * qv
        else:
            edge_base_supp[eid] = 0.0
        edge_pair[eid] = graph.edge_pair_key(eid)
        edge_coarse[eid] = graph.edge_coarse_key(eid)
        edge_st[eid] = int(graph.edge_stage[eid])

    use_iv = graph.use_interval

    for x in sorted(nodes_in_rec):
        is_terminal = x in term_nom_edge
        nom_eid = term_nom_edge.get(x, -1)
        nom_pair = edge_pair.get(nom_eid) if nom_eid >= 0 else None
        nom_coarse = edge_coarse.get(nom_eid) if nom_eid >= 0 else None
        nom_st = edge_st.get(nom_eid, -1) if nom_eid >= 0 else -1
        nom_tf = int(graph.t_first[nom_eid]) if nom_eid >= 0 else None
        nom_tl = int(graph.t_last[nom_eid]) if nom_eid >= 0 else None

        is_passive_x = int(graph.node_types[x]) in (1, 2)
        if nom_tf is not None and nom_tl is not None:
            t_anchor_lo = nom_tf - window_ns
            t_anchor_hi = nom_tl + window_ns
            nom_in = int(graph.dst[nom_eid]) == x
            nom_out = int(graph.src[nom_eid]) == x
        else:
            inc_tf = [e[0] for e in fwd.get(x, ())] + [e[0] for e in bwd.get(x, ())]
            inc_tl = [e[1] for e in fwd.get(x, ())] + [e[1] for e in bwd.get(x, ())]
            t_anchor_lo = min(inc_tf) - window_ns if inc_tf else 0
            t_anchor_hi = max(inc_tl) + window_ns if inc_tl else 0
            nom_in = False
            nom_out = False

        supp_edge_min_hop: dict[int, int] = {}

        # Forward causal descendants
        f_lo = nom_tf if (is_passive_x and nom_tf is not None and nom_in) else t_anchor_lo
        f_best_t: dict[int, int] = {}
        fq: deque[tuple[int, int, int]] = deque()
        for tf, tl, nxt, eid in fwd.get(x, ()):
            if tl < f_lo or tf > t_anchor_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[nxt]:
                arr = max(f_lo, tf) if use_iv else tf
                pt = f_best_t.get(nxt)
                if pt is None or arr < pt:
                    f_best_t[nxt] = arr
                    fq.append((nxt, arr, 1))
        while fq:
            w, tw, hop = fq.popleft()
            if hop > max_corrob_hops or tw > f_best_t.get(w, tw):
                continue
            for tf, tl, nxt, eid in fwd.get(w, ()):
                if tl < tw or tf > t_anchor_hi:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[nxt]:
                    arr = max(tw, tf) if use_iv else tf
                    pt = f_best_t.get(nxt)
                    if pt is None or arr < pt:
                        f_best_t[nxt] = arr
                        fq.append((nxt, arr, hop + 1))

        # Backward causal ancestors
        b_hi = nom_tl if (is_passive_x and nom_tl is not None and nom_out) else t_anchor_hi
        b_best_t: dict[int, int] = {}
        bq: deque[tuple[int, int, int]] = deque()
        for tf, tl, prv, eid in bwd.get(x, ()):
            if tl < t_anchor_lo or tf > b_hi:
                continue
            supp_edge_min_hop[eid] = 0
            if not graph.is_hub[prv]:
                dep = min(b_hi, tl) if use_iv else tf
                pt = b_best_t.get(prv)
                if pt is None or dep > pt:
                    b_best_t[prv] = dep
                    bq.append((prv, dep, 1))
        while bq:
            w, tw, hop = bq.popleft()
            if hop > max_corrob_hops or tw < b_best_t.get(w, tw):
                continue
            for tf, tl, prv, eid in bwd.get(w, ()):
                if tf > tw or tl < t_anchor_lo:
                    continue
                if hop < supp_edge_min_hop.get(eid, 999):
                    supp_edge_min_hop[eid] = hop
                if hop < max_corrob_hops and not graph.is_hub[prv]:
                    dep = min(tw, tl) if use_iv else tf
                    pt = b_best_t.get(prv)
                    if pt is None or dep > pt:
                        b_best_t[prv] = dep
                        bq.append((prv, dep, hop + 1))

        gamma_x = float(graph.node_gamma[x])
        self_q = float(q_scores[nom_eid]) if (is_terminal and nom_eid >= 0) else 0.0

        coarse_gmax: dict[tuple[int, int, int], tuple[float, int]] = {}  # ckey -> (w, stage)
        for eid, dh in supp_edge_min_hop.items():
            bw = edge_base_supp.get(eid, 0.0)
            if bw <= 0.0:
                continue
            if nom_eid >= 0 and (eid == nom_eid or edge_pair[eid] == nom_pair or edge_coarse[eid] == nom_coarse):
                continue
            wd = bw * (hop_decay ** dh)
            cg = edge_coarse[eid]
            prev_c = coarse_gmax.get(cg)
            if prev_c is None or wd > prev_c[0]:
                coarse_gmax[cg] = (wd, edge_st[eid])

        if not coarse_gmax:
            continue
        min_req = 1 if is_terminal else 2
        if len(coarse_gmax) < min_req:
            continue
        sts_present = {z[1] for z in coarse_gmax.values()}
        ok_st = any(st != nom_st for st in sts_present) if is_terminal else (len(sts_present) >= 2)
        if not ok_st:
            continue

        c_vals = [z[0] for z in sorted(coarse_gmax.values(), key=lambda z: -z[0])[:top_m_groups]]
        if is_terminal:
            k = len(c_vals)
            ext = 0.25 * (sum(c_vals) / float(k)) * (1.0 + 0.5 * math.log(float(k)))
            out[x] = gamma_x * (self_q + ext)
        else:
            k_rest = len(c_vals) - 1
            rest = (
                0.25 * (sum(c_vals[1:]) / float(k_rest)) * (1.0 + 0.5 * math.log(float(k_rest)))
                if k_rest > 0
                else 0.0
            )
            out[x] = gamma_x * 0.85 * (c_vals[0] + rest)

    return out


def eval_split_m1b(
    graph: IntervalTemporalGraph,
    uniq_nodes: np.ndarray,
    q_scores: np.ndarray,
    tau_weak: float,
    tau_strong: float,
    tau_pair: float,
    split_hours: float,
    *,
    max_cand_events: int = 6000,
    max_strong_seeds: int = 200,
    max_weak_pair_per_hour: float = PAIR_CAP_PER_HOUR,
    window_ns: int = WINDOW_NS_DEFAULT,
    max_hops: int = 3,
    max_edges_per_trace: int = 1000,
) -> dict[str, Any]:
    t0 = perf_counter()
    g_src = graph.node_gamma[graph.src]
    g_dst = graph.node_gamma[graph.dst]
    max_attr = np.maximum(g_src, g_dst) * q_scores

    cand_mask = (q_scores >= tau_weak) & (max_attr >= tau_weak)
    cand_eids = np.flatnonzero(cand_mask)
    if cand_eids.size > max_cand_events:
        top_ord = np.argpartition(q_scores[cand_eids], -max_cand_events)[-max_cand_events:]
        cand_eids = np.sort(cand_eids[top_ord])

    init_cand_nodes: set[int] = set()
    if cand_eids.size > 0:
        s_c = graph.src[cand_eids]
        d_c = graph.dst[cand_eids]
        q_c = q_scores[cand_eids]
        a_s = (graph.node_gamma[s_c] * q_c) >= tau_weak
        a_d = (graph.node_gamma[d_c] * q_c) >= tau_weak
        init_cand_nodes.update(s_c[a_s].tolist())
        init_cand_nodes.update(d_c[a_d].tolist())

    strong_mask = (
        (q_scores[cand_eids] > tau_strong) & (max_attr[cand_eids] > tau_strong)
        if cand_eids.size > 0
        else np.empty(0, dtype=bool)
    )
    strong_raw = cand_eids[strong_mask] if cand_eids.size > 0 else np.empty(0, dtype=np.int64)
    strong_seeds: list[int] = []
    seen_strong_grp: set[tuple[int, int, int]] = set()
    if strong_raw.size > 0:
        ord_s = strong_raw[np.argsort(-q_scores[strong_raw], kind="mergesort")]
        for e in ord_s.tolist():
            pk = graph.edge_pair_key(e)
            tb = int(graph.t_first[e]) // window_ns
            gkey = (pk[0], pk[1], tb)
            if gkey in seen_strong_grp:
                continue
            seen_strong_grp.add(gkey)
            strong_seeds.append(e)
            if len(strong_seeds) >= max_strong_seeds:
                break

    all_pairs = graph.find_directed_weak_pairs(cand_eids, q_scores, window_ns=window_ns, max_hops=max_hops)
    max_pairs = max(10, int(round(max_weak_pair_per_hour * max(split_hours, 1.0))))
    selected_pairs: list[dict[str, Any]] = []
    seen_pair_sig: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for p in all_pairs:
        if p["pair_score"] < tau_pair:
            continue
        p1 = graph.edge_pair_key(p["e1"])
        p2 = graph.edge_pair_key(p["e2"])
        sig = (p1, p2) if p1 <= p2 else (p2, p1)
        if sig in seen_pair_sig:
            continue
        seen_pair_sig.add(sig)
        selected_pairs.append(p)
        if len(selected_pairs) >= max_pairs:
            break

    all_traces: list[dict[str, Any]] = []
    for e in strong_seeds:
        tr_eids = graph.trace_local_directed(
            [e], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        all_traces.append({"seed_eids": [e], "kind": "strong", "t_center": int(graph.t_first[e]), "edges": tr_eids})
    for p in selected_pairs:
        tr_eids = graph.trace_local_directed(
            [p["e1"], p["e2"]], q_scores, tau_weak, window_ns=window_ns, max_hops=max_hops, max_edges=max_edges_per_trace
        )
        t_mid = (int(graph.t_first[p["e1"]]) + int(graph.t_first[p["e2"]])) // 2
        all_traces.append({"seed_eids": [p["e1"], p["e2"]], "kind": "weak_pair", "t_center": t_mid, "edges": tr_eids})

    all_edges: set[int] = set()
    all_nodes: set[int] = set()
    for tr in all_traces:
        for e in tr["edges"]:
            all_edges.add(e)
            all_nodes.add(int(graph.src[e]))
            all_nodes.add(int(graph.dst[e]))

    regions = _merge_traces_into_regions(graph, all_traces, q_scores, tau_weak, window_ns=window_ns)
    node_corrob: dict[int, float] = {}
    for reg_eids in regions:
        term_nom = _extract_region_terminals(graph, reg_eids, q_scores, tau_weak)
        cm = compute_m1b_corroboration(graph, reg_eids, term_nom, q_scores, tau_weak, window_ns=window_ns)
        for nid, sc in cm.items():
            if sc > node_corrob.get(nid, 0.0):
                node_corrob[nid] = sc

    n_u = int(uniq_nodes.size)
    max_node_q = np.zeros(graph.num_nodes, dtype=np.float32)
    np.maximum.at(max_node_q, graph.src, graph.node_gamma[graph.src] * q_scores)
    np.maximum.at(max_node_q, graph.dst, graph.node_gamma[graph.dst] * q_scores)
    single_attr = max_node_q[uniq_nodes].astype(np.float64)

    nid_to_pos = np.full(graph.num_nodes, -1, dtype=np.int32)
    nid_to_pos[uniq_nodes] = np.arange(n_u, dtype=np.int32)
    offset = float(np.max(single_attr)) + 1.0 if n_u > 0 else 1.0

    corrob_arr = np.zeros(n_u, dtype=np.float64)
    corrob_set: set[int] = set()
    for nid, sc in node_corrob.items():
        if sc > 0.0:
            pos = int(nid_to_pos[nid])
            if pos >= 0:
                corrob_arr[pos] = sc
                corrob_set.add(nid)
    cont_arr = np.where(corrob_arr > 0.0, offset + corrob_arr, single_attr)

    return {
        "init_cand_nodes": init_cand_nodes,
        "n_strong_seeds": len(strong_seeds),
        "n_selected_pairs": len(selected_pairs),
        "regions": regions,
        "all_nodes": all_nodes,
        "all_edges": all_edges,
        "single_attr": single_attr,
        "corrob_arr": corrob_arr,
        "cont_arr": cont_arr,
        "corrob_set": corrob_set,
        "node_corrob": node_corrob,
        "stage_a_cpu_sec": round(perf_counter() - t0, 4),
    }


def run_decoupled_pcdsf(
    graph: IntervalTemporalGraph,
    regions: list[list[int]],
    alert_nodes: set[int],
    node_scores_map: dict[int, float],
    thr_b0: float,
    q_scores: np.ndarray,
    tau_weak: float,
    gt_nodes: set[int],
    attack_to_nodes: dict[str, set[int]],
    *,
    max_path_hops: int = 4,
    max_root_hops: int = 3,
    window_ns: int = WINDOW_NS_DEFAULT,
    lambda_audit: float = 0.25,
    lambda_hub: float = 0.80,
    lambda_gap: float = 0.35,
    lambda_comp: float = 1.20,
) -> dict[str, Any]:
    """Stage B decoupled reconstruction (Shortest-Path Union vs Greedy PC-DSF) with interval causality."""
    use_iv = graph.use_interval
    alerted_regions: list[tuple[list[int], set[int]]] = []
    for reg_eids in regions:
        reg_nodes: set[int] = set()
        for e in reg_eids:
            reg_nodes.add(int(graph.src[e]))
            reg_nodes.add(int(graph.dst[e]))
        r_alerts = reg_nodes & alert_nodes
        if r_alerts:
            alerted_regions.append((reg_eids, r_alerts))

    raw_nodes: set[int] = set()
    raw_edges: set[int] = set()
    sp_nodes: set[int] = set()
    sp_edges: set[int] = set()
    sf_nodes: set[int] = set()
    sf_edges: set[int] = set()

    path_search_sec = 0.0
    sp_sec = 0.0
    sf_sec = 0.0

    for reg_eids, r_alerts in alerted_regions:
        raw_edges.update(reg_eids)
        for e in reg_eids:
            raw_nodes.add(int(graph.src[e]))
            raw_nodes.add(int(graph.dst[e]))

        t_ps = perf_counter()
        fwd: dict[int, list[tuple[int, int, int, int, float, bool]]] = defaultdict(list)
        bwd: dict[int, list[tuple[int, int, int, int, float, bool]]] = defaultdict(list)
        for eid in reg_eids:
            u, v = int(graph.src[eid]), int(graph.dst[eid])
            if u == v:
                continue
            tf = int(graph.t_first[eid])
            tl = int(graph.t_last[eid])
            is_cand = float(q_scores[eid]) >= tau_weak
            c_e = lambda_audit + (0.0 if is_cand else lambda_gap)
            fwd[u].append((tf, tl, v, eid, c_e, is_cand))
            bwd[v].append((tf, tl, u, eid, c_e, is_cand))
        for u in fwd:
            fwd[u].sort(key=lambda x: x[0])
        for v in bwd:
            bwd[v].sort(key=lambda x: x[0])

        fwd_tf_keys = {u: [x[0] for x in lst] for u, lst in fwd.items()}

        term_t_bounds: dict[int, tuple[int, int]] = {}
        for e in reg_eids:
            tf = int(graph.t_first[e])
            tl = int(graph.t_last[e])
            for w in (int(graph.src[e]), int(graph.dst[e])):
                if w in r_alerts:
                    prev = term_t_bounds.get(w)
                    term_t_bounds[w] = (tf, tl) if prev is None else (min(prev[0], tf), max(prev[1], tl))

        term_set = set(r_alerts)
        denom = max(thr_b0, 1.0)
        term_prizes = {w: 3.0 + min(3.0, float(node_scores_map.get(w, denom)) / denom) for w in term_set}

        min_hop_paths: dict[tuple[int, int], list[int]] = {}
        min_cost_paths: dict[tuple[int, int], tuple[float, list[int]]] = {}

        for src_t in sorted(term_set):
            t_lo_s, t_hi_s = term_t_bounds.get(src_t, (0, 0))
            t_start_lo = t_lo_s - window_ns
            t_end_hi = t_hi_s + window_ns

            # 1a) Min-cost
            pq: list[tuple[float, int, int, int, tuple[int, ...]]] = []
            for tf, tl, v, eid, c_e, _ in fwd.get(src_t, ()):
                if tl < t_start_lo or tf > t_end_hi:
                    continue
                c_step = c_e + (0.0 if v in term_set else lambda_hub * float(graph.node_hub_cost[v]))
                heapq.heappush(pq, (c_step, 1, tf, v, (eid,)))

            best_cs: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
            best_tc: dict[int, tuple[float, list[int]]] = {}
            exp = 0
            while pq and exp < 3000:
                cost, hop, tw, w, peids = heapq.heappop(pq)
                exp += 1
                if any(bc <= cost + 1e-9 and bt <= tw for bc, bt in best_cs[(w, hop)]):
                    continue
                best_cs[(w, hop)].append((cost, tw))
                if w in term_set and w != src_t:
                    prev_b = best_tc.get(w)
                    if prev_b is None or cost < prev_b[0]:
                        best_tc[w] = (cost, list(peids))
                if hop >= max_path_hops or graph.is_hub[w]:
                    continue
                out_l = fwd.get(w)
                if not out_l:
                    continue
                t_cap = min(t_end_hi, int(graph.t_first[peids[0]]) + window_ns)
                lo_s = (tw - graph.interval_max_span_ns) if use_iv else tw
                lo_i = bisect_left(fwd_tf_keys[w], lo_s)
                for j in range(lo_i, len(out_l)):
                    tf, tl, nxt, eid, c_e, _ = out_l[j]
                    if tf > t_cap:
                        break
                    if tl < tw or nxt == src_t or nxt == w:
                        continue
                    if any(int(graph.src[pe]) == nxt or int(graph.dst[pe]) == nxt for pe in peids):
                        continue
                    arr = max(tw, tf) if use_iv else tf
                    dt_f = float(arr - tw) / float(window_ns)
                    c_step = c_e + lambda_gap * dt_f + (0.0 if nxt in term_set else lambda_hub * float(graph.node_hub_cost[nxt]))
                    heapq.heappush(pq, (cost + c_step, hop + 1, arr, nxt, peids + (eid,)))
            for tgt, val in best_tc.items():
                min_cost_paths[(src_t, tgt)] = val

            # 1b) Min-hop
            pq_h: list[tuple[int, float, int, int, tuple[int, ...]]] = []
            for tf, tl, v, eid, c_e, _ in fwd.get(src_t, ()):
                if tl < t_start_lo or tf > t_end_hi:
                    continue
                heapq.heappush(pq_h, (1, c_e, tf, v, (eid,)))
            best_ht: dict[tuple[int, int], int] = {}
            best_th: dict[int, tuple[int, float, list[int]]] = {}
            exp_h = 0
            while pq_h and exp_h < 3000:
                hop, cost, tw, w, peids = heapq.heappop(pq_h)
                exp_h += 1
                pt = best_ht.get((w, hop))
                if pt is not None and pt <= tw:
                    continue
                best_ht[(w, hop)] = tw
                if w in term_set and w != src_t:
                    prev_bh = best_th.get(w)
                    if prev_bh is None or (hop, cost) < (prev_bh[0], prev_bh[1]):
                        best_th[w] = (hop, cost, list(peids))
                if hop >= max_path_hops or graph.is_hub[w]:
                    continue
                out_l = fwd.get(w)
                if not out_l:
                    continue
                t_cap = min(t_end_hi, int(graph.t_first[peids[0]]) + window_ns)
                lo_s = (tw - graph.interval_max_span_ns) if use_iv else tw
                lo_i = bisect_left(fwd_tf_keys[w], lo_s)
                for j in range(lo_i, len(out_l)):
                    tf, tl, nxt, eid, c_e, _ = out_l[j]
                    if tf > t_cap:
                        break
                    if tl < tw or nxt == src_t or nxt == w:
                        continue
                    if any(int(graph.src[pe]) == nxt or int(graph.dst[pe]) == nxt for pe in peids):
                        continue
                    arr = max(tw, tf) if use_iv else tf
                    heapq.heappush(pq_h, (hop + 1, cost + c_e, arr, nxt, peids + (eid,)))
            for tgt, (_h, _c, plist) in best_th.items():
                min_hop_paths[(src_t, tgt)] = plist

        # 2) Subject-rooted arborescence forks
        arbor_units: list[list[int]] = []
        subject_roots = [
            u for u in fwd.keys() if int(graph.node_types[u]) == 0 and (not graph.is_hub[u]) and len(fwd[u]) >= 2
        ]
        for r in subject_roots:
            pq_r: list[tuple[float, int, int, int, tuple[int, ...]]] = []
            for tf, tl, v, eid, c_e, _ in fwd[r]:
                c_step = c_e + (0.0 if v in term_set else lambda_hub * float(graph.node_hub_cost[v]))
                heapq.heappush(pq_r, (c_step, 1, tf, v, (eid,)))
            b_st: dict[tuple[int, int], int] = {}
            reached_t: dict[int, tuple[float, int, int, list[int]]] = {}
            exp_r = 0
            while pq_r and exp_r < 800:
                cost, hop, tw, w, peids = heapq.heappop(pq_r)
                exp_r += 1
                pt = b_st.get((w, hop))
                if pt is not None and pt <= tw:
                    continue
                b_st[(w, hop)] = tw
                if w in term_set and w != r:
                    tf0_e = int(graph.t_first[peids[0]])
                    prev = reached_t.get(w)
                    if prev is None or cost < prev[0]:
                        reached_t[w] = (cost, hop, tf0_e, list(peids))
                if hop >= max_root_hops or graph.is_hub[w]:
                    continue
                out_l = fwd.get(w)
                if not out_l:
                    continue
                t_cap = int(graph.t_first[peids[0]]) + window_ns
                lo_s = (tw - graph.interval_max_span_ns) if use_iv else tw
                lo_i = bisect_left(fwd_tf_keys[w], lo_s)
                for j in range(lo_i, len(out_l)):
                    tf, tl, nxt, eid, c_e, _ = out_l[j]
                    if tf > t_cap:
                        break
                    if tl < tw or nxt == r or nxt == w:
                        continue
                    arr = max(tw, tf) if use_iv else tf
                    dt_f = float(arr - tw) / float(window_ns)
                    c_step = c_e + lambda_gap * dt_f + (0.0 if nxt in term_set else lambda_hub * float(graph.node_hub_cost[nxt]))
                    heapq.heappush(pq_r, (cost + c_step, hop + 1, arr, nxt, peids + (eid,)))
            if len(reached_t) < 2:
                continue
            sorted_rt = sorted(reached_t.items(), key=lambda kv: (kv[1][0], kv[1][1]))
            _t0_node, (_c0, _h0, tf0, p0) = sorted_rt[0]
            for _t_other, (_co, _ho, tfo, po) in sorted_rt[1:]:
                if abs(tf0 - tfo) <= window_ns:
                    comb = sorted(set(p0) | set(po), key=lambda e: (int(graph.t_first[e]), e))
                    arbor_units.append(comb)

        # 3) Direct 1-hop anchor for isolated confirmed terminals
        single_anchor_units: list[list[int]] = []
        connected_in_paths: set[int] = set()
        for x, y in min_cost_paths:
            connected_in_paths.add(x)
            connected_in_paths.add(y)
        for comb in arbor_units:
            for e in comb:
                for w in (int(graph.src[e]), int(graph.dst[e])):
                    if w in term_set:
                        connected_in_paths.add(w)
        for t_iso in sorted(term_set - connected_in_paths):
            best_e = -1
            best_q = -1.0
            for _tf, _tl, _v, eid, _ce, _ic in fwd.get(t_iso, ()):
                if float(q_scores[eid]) > best_q:
                    best_q = float(q_scores[eid])
                    best_e = eid
            for _tf, _tl, _u, eid, _ce, _ic in bwd.get(t_iso, ()):
                if float(q_scores[eid]) > best_q:
                    best_q = float(q_scores[eid])
                    best_e = eid
            if best_e >= 0:
                single_anchor_units.append([best_e])

        path_search_sec += perf_counter() - t_ps

        # Shortest-Path Union
        t_sp = perf_counter()
        reg_sp_edges: set[int] = set()
        for peids in min_hop_paths.values():
            reg_sp_edges.update(peids)
        for comb in arbor_units:
            reg_sp_edges.update(comb)
        for su in single_anchor_units:
            reg_sp_edges.update(su)
        sp_edges.update(reg_sp_edges)
        for e in reg_sp_edges:
            sp_nodes.add(int(graph.src[e]))
            sp_nodes.add(int(graph.dst[e]))
        sp_sec += perf_counter() - t_sp

        # Greedy PC-DSF
        t_sf = perf_counter()
        cand_units: list[dict[str, Any]] = []

        def _add_unit(peids: list[int]) -> None:
            p_nodes: set[int] = set()
            p_ecosts: dict[int, float] = {}
            prev_t = None
            for eid in peids:
                u, v = int(graph.src[eid]), int(graph.dst[eid])
                p_nodes.add(u)
                p_nodes.add(v)
                is_cand = float(q_scores[eid]) >= tau_weak
                ce = lambda_audit + (0.0 if is_cand else lambda_gap)
                te = int(graph.t_first[eid])
                if prev_t is not None and te >= prev_t:
                    ce += lambda_gap * min(1.0, float(te - prev_t) / float(window_ns))
                prev_t = te
                p_ecosts[eid] = ce
            cand_units.append(
                {
                    "edges": peids,
                    "edge_costs": p_ecosts,
                    "nodes": p_nodes,
                    "terms": p_nodes & term_set,
                    "bridges": p_nodes - term_set,
                }
            )

        for _c, peids in min_cost_paths.values():
            _add_unit(peids)
        for comb in arbor_units:
            _add_unit(comb)
        for su in single_anchor_units:
            _add_unit(su)

        f_edges: set[int] = set()
        f_nodes: set[int] = set()
        exp_terms: set[int] = set()
        f_bridges: set[int] = set()
        node_to_comp: dict[int, int] = {}
        next_cid = 0
        used_idx: set[int] = set()

        while cand_units:
            best_gain = 0.0
            best_idx = -1
            best_touched: set[int] = set()
            for idx, cu in enumerate(cand_units):
                if idx in used_idx:
                    continue
                new_t = cu["terms"] - exp_terms
                new_e = [e for e in cu["edges"] if e not in f_edges]
                if not new_t and not new_e:
                    continue
                touched = {node_to_comp[n] for n in cu["nodes"] if n in node_to_comp}
                n_tc = len(touched)
                comp_delta = 1 if n_tc == 0 else -(n_tc - 1)
                prize_gain = sum(term_prizes[z] for z in new_t)
                edge_cost_add = sum(cu["edge_costs"][e] for e in new_e)
                new_b = cu["bridges"] - f_bridges
                bridge_cost_add = sum(lambda_hub * float(graph.node_hub_cost[w]) for w in new_b)
                gain = prize_gain - edge_cost_add - bridge_cost_add - lambda_comp * float(comp_delta)
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    best_idx = idx
                    best_touched = touched
            if best_idx < 0:
                break
            cu = cand_units[best_idx]
            used_idx.add(best_idx)
            f_edges.update(cu["edges"])
            f_nodes.update(cu["nodes"])
            exp_terms.update(cu["terms"])
            f_bridges.update(cu["bridges"])
            if not best_touched:
                cid = next_cid
                next_cid += 1
                for n in cu["nodes"]:
                    node_to_comp[n] = cid
            else:
                keep = min(best_touched)
                if len(best_touched) > 1:
                    for n, cid in list(node_to_comp.items()):
                        if cid in best_touched:
                            node_to_comp[n] = keep
                for n in cu["nodes"]:
                    node_to_comp[n] = keep

        sf_edges.update(f_edges)
        sf_nodes.update(f_nodes)
        sf_sec += perf_counter() - t_sf

    def _component_metrics(edge_set: set[int], node_set: set[int]) -> dict[str, Any]:
        adj: dict[int, set[int]] = defaultdict(set)
        for e in edge_set:
            u, v = int(graph.src[e]), int(graph.dst[e])
            adj[u].add(v)
            adj[v].add(u)
        seen: set[int] = set()
        comps: list[set[int]] = []
        for n in node_set:
            if n in seen:
                continue
            comp: set[int] = set()
            q = deque([n])
            seen.add(n)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nb in adj.get(cur, ()):
                    if nb not in seen:
                        seen.add(nb)
                        q.append(nb)
            comps.append(comp)

        cross_merges = 0
        if len(attack_to_nodes) >= 2:
            akeys = sorted(attack_to_nodes.keys())
            a0 = attack_to_nodes[akeys[0]]
            a1 = attack_to_nodes[akeys[1]]
            a0_excl = a0 - a1
            a1_excl = a1 - a0
            for c in comps:
                if (c & a0_excl) and (c & a1_excl):
                    cross_merges += 1

        alert_gt_total = len(alert_nodes & gt_nodes)
        retained_alert_gt = len(node_set & alert_nodes & gt_nodes)
        retained_alert_all = len(node_set & alert_nodes)
        bridge_nodes = len(node_set - alert_nodes)
        return {
            "total_nodes": len(node_set),
            "retained_alert_nodes": retained_alert_all,
            "retained_alert_gt": retained_alert_gt,
            "total_alert_gt": alert_gt_total,
            "confirmed_gt_retention_pct": round(100.0 * retained_alert_gt / max(alert_gt_total, 1), 2) if alert_gt_total > 0 else None,
            "bridge_context_nodes": bridge_nodes,
            "audit_edges": len(edge_set),
            "n_components": len(comps),
            "cross_attack_merged_components": cross_merges,
        }

    m_raw = _component_metrics(raw_edges, raw_nodes)
    m_sp = _component_metrics(sp_edges, sp_nodes)
    m_sf = _component_metrics(sf_edges, sf_nodes)

    raw_e = max(m_raw["audit_edges"], 1)
    sp_e = max(m_sp["audit_edges"], 1)
    m_raw["edge_compression_vs_raw_pct"] = 0.0
    m_sp["edge_compression_vs_raw_pct"] = round(100.0 * (1.0 - m_sp["audit_edges"] / raw_e), 2)
    m_sf["edge_compression_vs_raw_pct"] = round(100.0 * (1.0 - m_sf["audit_edges"] / raw_e), 2)
    m_sf["edge_compression_vs_sp_pct"] = round(100.0 * (1.0 - m_sf["audit_edges"] / sp_e), 2)

    m_raw["cpu_ms"] = 0.0
    m_sp["cpu_ms"] = round((path_search_sec + sp_sec) * 1000.0, 2)
    m_sf["cpu_ms"] = round((path_search_sec + sf_sec) * 1000.0, 2)

    return {
        "n_alerted_regions": len(alerted_regions),
        "n_alert_nodes_input": len(alert_nodes),
        "n_alert_gt_input": len(alert_nodes & gt_nodes),
        "LocalTraced_Raw": m_raw,
        "Decoupled_ShortestPath": m_sp,
        "Decoupled_PCDSF": m_sf,
    }


def run_paper2_backend_pipeline(
    bundle: dict[str, Any],
    val_lt: np.ndarray,
    test_lt: np.ndarray,
    *,
    use_interval: bool = True,
    hub_mode: str = "adaptive_passive",
    top_k_subject_fanout: int = 16,
    buffer_ns: int = WINDOW_NS_DEFAULT,
    pcdsf_budget: int = 0,
    precomputed_graphs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete locked Paper 2 backend (ProtoB balanced diurnal + M1b + Decoupled PC-DSF).

    Optionally accepts `precomputed_graphs` containing `g_val_full`, `g_test`, `fold_pack_base`,
    `g_f0`, `g_f1` to avoid rebuilding CSR across multiple seeds on the same graph config.
    """
    t_total0 = perf_counter()
    num_nodes = bundle["num_nodes"]
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_gamma = bundle["node_gamma"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    val_full = bundle["val_full"]
    test = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    test_y_true = bundle["test_y_true"]
    gt_nodes = bundle["gt_nodes"]
    hub_deg_passive = bundle["hub_deg_passive_val"]
    hub_deg_subject = bundle["hub_deg_subject_val"]

    if test_y_true is None:
        raise RuntimeError("test_y_true is None (closed-book bundle). Cannot run GT evaluation.")

    # 1. Balanced diurnal 2-fold split with 15-min isolation buffer
    t_cal0 = perf_counter()
    fold_pack = split_val_balanced_diurnal_blocks(val_full, val_lt, num_nodes, buffer_ns=buffer_ns)
    f0, f1 = fold_pack["folds"][0], fold_pack["folds"][1]

    g_kwargs = dict(
        use_interval=use_interval,
        hub_mode=hub_mode,
        hub_deg_passive=hub_deg_passive,
        hub_deg_subject=hub_deg_subject,
        top_k_subject_fanout=top_k_subject_fanout,
    )
    if precomputed_graphs is not None:
        g_val_full = precomputed_graphs["g_val_full"]
        g_test = precomputed_graphs["g_test"]
        g_f0 = precomputed_graphs["g_f0"]
        g_f1 = precomputed_graphs["g_f1"]
    else:
        g_val_full = IntervalTemporalGraph(
            val_full, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, bundle["val_deg_dense"], **g_kwargs
        )
        g_test = IntervalTemporalGraph(
            test, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, bundle["test_deg_dense"], **g_kwargs
        )
        g_f0 = IntervalTemporalGraph(
            f0["split"], num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, f0["deg_dense"], **g_kwargs
        )
        g_f1 = IntervalTemporalGraph(
            f1["split"], num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
            node_gamma, node_train_tpl_count, f1["deg_dense"], **g_kwargs
        )

    a_val_full = familiarity_edge_score(val_lt, val_full["src"], val_full["dst"], node_gamma)
    a_test = familiarity_edge_score(test_lt, test["src"], test["dst"], node_gamma)
    cal_full = EmpiricalTailCalibrator().fit(a_val_full)

    a_f0 = familiarity_edge_score(f0["lt"], f0["split"]["src"], f0["split"]["dst"], node_gamma)
    a_f1 = familiarity_edge_score(f1["lt"], f1["split"]["src"], f1["split"]["dst"], node_gamma)

    val_nid_to_pos = np.full(num_nodes, -1, dtype=np.int32)
    val_nid_to_pos[val_uniq] = np.arange(val_uniq.size, dtype=np.int32)
    oof_null = np.zeros(val_uniq.size, dtype=np.float64)
    oof_corrob_cnt = 0

    for fit_f, eval_f, g_fit, g_eval, a_fit, a_eval in (
        (f0, f1, g_f0, g_f1, a_f0, a_f1),
        (f1, f0, g_f1, g_f0, a_f1, a_f0),
    ):
        cal_f = EmpiricalTailCalibrator().fit(a_fit)
        # Scale-consistent POT slope (strictly benign VAL): prevents a once-per-day cron burst
        # landing in only one fold from creating a 10x POT unit mismatch between OOF and full-VAL.
        cal_f.sigma_tail_ = max(cal_f.sigma_tail_, cal_full.sigma_tail_)
        q_fit = cal_f.transform(a_fit)
        q_eval = cal_f.transform(a_eval)
        tw_f, _ = cal_f.hourly_threshold_on_q(q_fit, fit_f["hours"], R_WEAK_PRIMARY)
        ts_f = float(cal_f.q_max_dev_)
        fit_w = np.flatnonzero(
            (q_fit >= tw_f) & (np.maximum(node_gamma[fit_f["split"]["src"]], node_gamma[fit_f["split"]["dst"]]) * q_fit >= tw_f)
        )
        kp_f = max(1, int(round(R_PAIR_DEV * fit_f["hours"])))
        p_crs = g_fit.find_directed_weak_pairs(fit_w, q_fit)
        tp_crs = float(p_crs[kp_f - 1]["pair_score"]) if len(p_crs) >= kp_f else 0.0
        ev_crs = eval_split_m1b(g_eval, eval_f["uniq_nodes"], q_eval, tw_f, ts_f, tp_crs, eval_f["hours"])
        eval_pos = val_nid_to_pos[eval_f["uniq_nodes"]]
        null_f = np.maximum(ev_crs["corrob_arr"], ev_crs["single_attr"])
        np.maximum.at(oof_null, eval_pos, null_f)
        oof_corrob_cnt += int(np.sum(ev_crs["corrob_arr"] > 0.0))

    # Full-VAL q calibrator + weak/strong/pair thresholds (zero TEST access)
    q_val_full = cal_full.transform(a_val_full)
    q_test = cal_full.transform(a_test)
    tau_weak, _ = cal_full.hourly_threshold_on_q(q_val_full, bundle["val_hours"], R_WEAK_PRIMARY)
    tau_strong = float(cal_full.q_max_dev_)
    val_w_full = np.flatnonzero(
        (q_val_full >= tau_weak) & (np.maximum(node_gamma[val_full["src"]], node_gamma[val_full["dst"]]) * q_val_full >= tau_weak)
    )
    kp_full = max(1, int(round(R_PAIR_DEV * bundle["val_hours"])))
    val_p = g_val_full.find_directed_weak_pairs(val_w_full, q_val_full)
    tau_pair = float(val_p[kp_full - 1]["pair_score"]) if len(val_p) >= kp_full else 0.0
    cal_sec = round(perf_counter() - t_cal0, 4)

    # Single TEST Stage A pass
    test_stage_a = eval_split_m1b(g_test, test_uniq, q_test, tau_weak, tau_strong, tau_pair, bundle["test_hours"])

    # Freeze thresholds for FP_budget = 0, 1, 5
    sorted_null = np.sort(oof_null)[::-1]
    budgets_res: dict[str, Any] = {}
    alert_sets: dict[int, set[int]] = {}
    init_gt = len(test_stage_a["init_cand_nodes"] & gt_nodes)
    reach_gt = len(test_stage_a["all_nodes"] & gt_nodes)
    corrob_gt = len(test_stage_a["corrob_set"] & gt_nodes)

    for b in FP_BUDGETS:
        thr = float(sorted_null[b]) if sorted_null.size > b else float("inf")
        mask = (test_stage_a["corrob_arr"] > thr) & (test_stage_a["corrob_arr"] > 0.0)
        y_pred = mask.astype(np.int8)
        m = eval_node_predictions(test_y_true, y_pred, test_stage_a["cont_arr"], bundle["test_days"])
        alert_sets[b] = set(test_uniq[y_pred == 1].tolist())
        m.update(
            {
                "fp_budget": b,
                "frozen_thr": round(thr, 6),
                "funnel_init_cand_gt": init_gt,
                "funnel_time_reachable_gt": reach_gt,
                "funnel_corroborated_gt": corrob_gt,
                "funnel_final_tp": int(m["tp"]),
            }
        )
        budgets_res[str(b)] = m

    oracle_d = oracle_tp_at_fp(test_y_true, test_stage_a["cont_arr"])

    # Stage B Decoupled PC-DSF on b=0 (and also b=5 if b=0 has 0 alerts, or requested budget)
    thr_b = float(budgets_res[str(pcdsf_budget)]["frozen_thr"])
    rec_b0 = run_decoupled_pcdsf(
        g_test,
        test_stage_a["regions"],
        alert_sets[pcdsf_budget],
        test_stage_a["node_corrob"],
        thr_b,
        q_test,
        tau_weak,
        gt_nodes,
        bundle["attack_to_nodes"],
    )
    # Also run on b=5 for visibility when b=0 is ultra-conservative
    rec_b5 = run_decoupled_pcdsf(
        g_test,
        test_stage_a["regions"],
        alert_sets[5],
        test_stage_a["node_corrob"],
        float(budgets_res["5"]["frozen_thr"]),
        q_test,
        tau_weak,
        gt_nodes,
        bundle["attack_to_nodes"],
    )

    # Top-10 ranked node forensics
    id_to_tpl = bundle["vocab"]["id_to_tpl"]
    ord10 = np.argsort(-test_stage_a["cont_arr"], kind="mergesort")[:10]
    top10 = [
        {
            "nid": int(test_uniq[pos]),
            "is_gt": bool(test_y_true[pos] == 1),
            "corrob_score": round(float(test_stage_a["corrob_arr"][pos]), 4),
            "tpl": id_to_tpl[int(node_tpl_id[int(test_uniq[pos])])],
        }
        for pos in ord10.tolist()
    ]

    return {
        "config": {
            "use_interval": use_interval,
            "hub_mode": hub_mode,
            "hub_deg_passive_val": hub_deg_passive,
            "hub_deg_subject_val": hub_deg_subject,
            "top_k_subject_fanout": top_k_subject_fanout,
            "buffer_sec": fold_pack["buffer_sec"],
        },
        "diurnal_folds": {
            "n_blocks": fold_pack["n_blocks"],
            "dropped_buffer_events": fold_pack["dropped_buffer_events"],
            "dropped_buffer_pct": fold_pack["dropped_buffer_pct"],
            "fold0_hours": round(f0["hours"], 3),
            "fold0_events": f0["n_events"],
            "fold1_hours": round(f1["hours"], 3),
            "fold1_events": f1["n_events"],
            "oof_corrob_nodes": oof_corrob_cnt,
        },
        "thresholds": {
            "tau_weak": round(float(tau_weak), 6),
            "tau_strong": round(float(tau_strong), 6),
            "tau_pair": round(float(tau_pair), 6),
        },
        "funnel": {
            "n_strong_seeds": test_stage_a["n_strong_seeds"],
            "n_selected_pairs": test_stage_a["n_selected_pairs"],
            "n_regions": len(test_stage_a["regions"]),
            "traced_nodes": len(test_stage_a["all_nodes"]),
            "traced_edges": len(test_stage_a["all_edges"]),
            "init_cand_gt": init_gt,
            "time_reachable_gt": reach_gt,
            "corroborated_gt": corrob_gt,
        },
        "oracle_tp_at_fp_0_1_5": oracle_d,
        "budgets": budgets_res,
        "reconstruction_b0": rec_b0,
        "reconstruction_b5": rec_b5,
        "top10_nodes": top10,
        "timing_sec": {
            "val_calibration_sec": cal_sec,
            "test_stage_a_trace_corrob_sec": test_stage_a["stage_a_cpu_sec"],
            "test_stage_b_pcdsf_b0_ms": rec_b0["Decoupled_PCDSF"]["cpu_ms"],
            "test_stage_b_pcdsf_b5_ms": rec_b5["Decoupled_PCDSF"]["cpu_ms"],
            "total_backend_cpu_sec": round(perf_counter() - t_total0, 4),
        },
    }
