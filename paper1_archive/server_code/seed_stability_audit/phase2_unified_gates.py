#!/usr/bin/env python3
"""Phase 2 Read-Only Evaluation: Strictly Val-Only Unified Zero-Retrain Gating Rules.

Strict constraints:
- Pure CPU read-only recomputation; zero modification to frozen repos/artifacts.
- Reuses `CoAnomalyDetector` and `compute_classification_metrics` verbatim from
  `/home/yby/mstc/code/orthrus-next/src/mstc/`.
- Zero test leakage: every threshold/scale parameter depends strictly on TRAIN/VAL
  (and on VAL1 only for VAL 50/50 holdout verification).
- Single global formula + fixed hyperparameters across all 6 runs (E3/E5 x seed 0/1/2),
  plus ablation monotonicity & cross-backbone fairness audit.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import csv
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from scipy.stats import genpareto
import torch

AUDIT_DIR = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit")
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from phase1_forensics import (
    ARTIFACT_BASE,
    FROZEN_REPO,
    LOCAL_SEEDS_ROOT,
    MSTC_3SEED_DIRS,
    P21_ROOT,
    compute_adp_label_free,
    finite_or_none,
    finite_or_zero,
    load_dataset_context,
    load_plan_a_detector_kwargs,
    make_detector,
)
from mstc.co_anomaly_head import aggregate_attributed_node_scores
from mstc.metrics import compute_classification_metrics

FINAL_ARTIFACT_ROOT = ARTIFACT_BASE / "mstc_paper_final_v1"

ABLATION_AND_BACKBONE_RUNS = {
    "ablation_full_ours": {
        "THEIA_E3": P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122",
        "THEIA_E5": P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122",
        "override": {},
    },
    "ablation_wo_norm_colddrop": {
        "THEIA_E3": FINAL_ARTIFACT_ROOT / "ablation_wo_norm_colddrop" / "THEIA_E3" / "seed0-12epoch",
        "THEIA_E5": FINAL_ARTIFACT_ROOT / "ablation_wo_norm_colddrop" / "THEIA_E5" / "seed0-12epoch",
        "override": {},
    },
    "ablation_wo_semhead": {
        "THEIA_E3": FINAL_ARTIFACT_ROOT / "ablation_wo_semhead" / "THEIA_E3" / "seed0-12epoch",
        "THEIA_E5": FINAL_ARTIFACT_ROOT / "ablation_wo_semhead" / "THEIA_E5" / "seed0-12epoch",
        "override": {},
    },
    "ablation_wo_asym_attr": {
        "THEIA_E3": P21_ROOT / "THEIA_E3" / "seed0-12epoch-20261122",
        "THEIA_E5": P21_ROOT / "THEIA_E5" / "seed0-12epoch-20261122",
        "override": {"use_asym_attr": False},
    },
    "backbone_graphsage_ours": {
        "THEIA_E3": FINAL_ARTIFACT_ROOT / "backbone_graphsage_ours" / "THEIA_E3" / "seed0-12epoch",
        "THEIA_E5": FINAL_ARTIFACT_ROOT / "backbone_graphsage_ours" / "THEIA_E5" / "seed0-12epoch",
        "override": {},
    },
    "backbone_gatv2_ours": {
        "THEIA_E3": FINAL_ARTIFACT_ROOT / "backbone_gatv2_ours" / "THEIA_E3" / "seed0-12epoch",
        "THEIA_E5": FINAL_ARTIFACT_ROOT / "backbone_gatv2_ours" / "THEIA_E5" / "seed0-12epoch",
        "override": {},
    },
    "backbone_graphtransformer_ours": {
        "THEIA_E3": FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_ours" / "THEIA_E3" / "seed0-12epoch",
        "THEIA_E5": FINAL_ARTIFACT_ROOT / "backbone_graphtransformer_ours" / "THEIA_E5" / "seed0-12epoch",
        "override": {},
    },
}


def compute_val_asym_arrays(
    det: Any,
    src: np.ndarray,
    dst: np.ndarray,
    scores: np.ndarray,
    uniq_nodes: np.ndarray,
    node_types: np.ndarray,
    node_tpls: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (val_asym_node_max, val_asym_event_max_attr) strictly from VAL."""
    val_gamma, _ = det.compute_node_gamma_and_train_counts(uniq_nodes, node_types, node_tpls)
    g_src, g_dst = det._map_per_node_to_endpoints(src, dst, uniq_nodes, val_gamma)
    agg = aggregate_attributed_node_scores(
        src, dst, scores, g_src, g_dst, topk=det.topk, decay_positive_only=det.decay_positive_only
    )
    ev_attr_src = np.where(scores > 0.0, g_src * scores, scores)
    ev_attr_dst = np.where(scores > 0.0, g_dst * scores, scores)
    ev_max_attr = np.maximum(ev_attr_src, ev_attr_dst)
    return agg["node_max"], ev_max_attr


def compute_window_maxes(t: np.ndarray, ev_scores: np.ndarray, win_sec: float) -> np.ndarray:
    t0 = int(np.min(t))
    win_ns = int(round(win_sec * 1e9))
    bins = (t - t0) // win_ns
    uniq_b = np.unique(bins)
    out = np.empty(uniq_b.size, dtype=np.float64)
    for idx, b in enumerate(uniq_b.tolist()):
        out[idx] = float(np.max(ev_scores[bins == b]))
    return out


def fit_evt_pot_threshold(
    val_node_scores: np.ndarray,
    *,
    q0: float = 0.99,
    target_p: float | None = None,
    expected_exceedances_in_val: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Strictly VAL-only Peaks-Over-Threshold (GPD) extreme quantile estimator.

    Either `target_p` (fixed exceedance probability) or `expected_exceedances_in_val`
    (scale-free `p = k / N_val`, e.g., k=1 -> expected 1 exceedance per VAL span)
    must be provided.
    """
    x = np.asarray(val_node_scores, dtype=np.float64)
    n_val = int(x.size)
    u = float(np.quantile(x, q0))
    excess = x[x > u] - u
    n_u = int(excess.size)
    if n_u < 10:
        # Fallback if too few exceedances
        tau = float(np.max(x))
        return tau, {"u": u, "n_u": float(n_u), "xi": float("nan"), "sigma": float("nan"), "p": float("nan")}

    xi, _loc, sigma = genpareto.fit(excess, floc=0.0)
    xi = float(xi)
    sigma = float(sigma)
    if target_p is not None:
        p = float(target_p)
    else:
        assert expected_exceedances_in_val is not None
        p = float(expected_exceedances_in_val) / float(n_val)

    ratio = (float(n_u) / float(n_val)) / max(p, 1e-15)
    if ratio <= 1.0:
        tau = u
    elif abs(xi) < 1e-6:
        tau = u + sigma * math.log(ratio)
    else:
        tau = u + (sigma / xi) * (math.pow(ratio, xi) - 1.0)
    return float(tau), {"u": u, "n_u": float(n_u), "xi": xi, "sigma": sigma, "p": p}


def compute_all_val_thresholds(
    val_node_asym: np.ndarray,
    val_ev_asym: np.ndarray,
    val_t: np.ndarray,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Pre-registered Val-Only gating thresholds (zero test access)."""
    s_desc = np.sort(val_node_asym)[::-1]
    t1 = float(s_desc[0])
    t2 = float(s_desc[1]) if s_desc.size >= 2 else t1
    t3 = float(s_desc[2]) if s_desc.size >= 3 else t2
    mean13 = float(np.mean(s_desc[: min(3, s_desc.size)]))

    w1h = np.sort(compute_window_maxes(val_t, val_ev_asym, 3600.0))[::-1]
    w1h_top2 = float(w1h[1]) if w1h.size >= 2 else float(w1h[0])
    w1h_mean13 = float(np.mean(w1h[: min(3, w1h.size)]))

    w15m = np.sort(compute_window_maxes(val_t, val_ev_asym, 900.0))[::-1]
    w15m_top2 = float(w15m[1]) if w15m.size >= 2 else float(w15m[0])
    w15m_q95 = float(np.quantile(w15m, 0.95))

    pot_invN, pot_invN_meta = fit_evt_pot_threshold(val_node_asym, q0=0.99, expected_exceedances_in_val=1.0)
    pot_halfN, pot_halfN_meta = fit_evt_pot_threshold(val_node_asym, q0=0.99, expected_exceedances_in_val=0.5)
    pot_1e5, pot_1e5_meta = fit_evt_pot_threshold(val_node_asym, q0=0.99, target_p=1e-5)

    thresholds = {
        "R0_plan_a_val_max_1.00": 1.00 * t1,
        "R0b_ref_val_max_1.05": 1.05 * t1,
        "R1_order_val_top2_1.00": 1.00 * t2,
        "R2_order_val_top2_1.05": 1.05 * t2,
        "R3_order_val_top3_1.00": 1.00 * t3,
        "R4_order_val_top3_1.05": 1.05 * t3,
        "R5_order_mean_top1_3_1.00": 1.00 * mean13,
        "R6_order_mean_top1_3_1.05": 1.05 * mean13,
        "R7_win1h_top2_1.00": 1.00 * w1h_top2,
        "R8_win1h_top2_1.05": 1.05 * w1h_top2,
        "R9_win1h_mean_top1_3_1.00": 1.00 * w1h_mean13,
        "R10_win15m_top2_1.00": 1.00 * w15m_top2,
        "R11_win15m_q95_1.00": 1.00 * w15m_q95,
        "R12_evt_pot_q99_exp1": pot_invN,
        "R13_evt_pot_q99_exp0.5": pot_halfN,
        "R14_evt_pot_q99_p1e5": pot_1e5,
    }
    meta = {
        "n_val_nodes": int(val_node_asym.size),
        "n_win_1h": int(w1h.size),
        "n_win_15m": int(w15m.size),
        "pot_exp1": pot_invN_meta,
        "pot_exp0.5": pot_halfN_meta,
        "pot_p1e5": pot_1e5_meta,
    }
    return thresholds, meta


def apply_peak_threshold_to_subgraphs(
    out_detect: dict[str, Any],
    tau_high: float,
) -> tuple[np.ndarray, int]:
    """Re-gate qualifying subgraphs with a custom VAL-derived `tau_high` (identical semantics to CoAnomalyDetector)."""
    node_ids = out_detect["node_ids"]
    n_nodes = int(node_ids.size)
    y_hat = np.zeros(n_nodes, dtype=np.int8)
    if n_nodes == 0:
        return y_hat, 0

    min_id = int(node_ids[0])
    max_id = int(node_ids[-1])
    use_dense = min_id >= 0 and max_id < 10_000_000
    if use_dense:
        dense_pos = np.full(max_id + 1, -1, dtype=np.int64)
        dense_pos[node_ids] = np.arange(n_nodes, dtype=np.int64)
    else:
        node_idx_map = {int(nid): i for i, nid in enumerate(node_ids.tolist())}

    n_alert_sg = 0
    for sg in out_detect["subgraphs"]:
        if float(sg["max_active_node_score"]) > tau_high:
            n_alert_sg += 1
            act = np.asarray(sg["active_nodes"], dtype=np.int64)
            pos = dense_pos[act] if use_dense else np.array([node_idx_map[int(w)] for w in sg["active_nodes"]], dtype=np.int64)
            y_hat[pos] = 1
    return y_hat, n_alert_sg


def eval_custom_gate_on_pair(
    ds: dict[str, Any],
    out_v2: dict[str, Any],
    out_test: dict[str, Any],
    tau_v1: float,
    tau_full: float,
    tau_ev: float,
) -> dict[str, Any]:
    y_v2, v50_sg = apply_peak_threshold_to_subgraphs(out_v2, tau_v1)
    v50_fp = int(np.sum(y_v2))

    y_test, n_sg = apply_peak_threshold_to_subgraphs(out_test, tau_full)
    cont_scores = out_test["node_scores"]
    cm = compute_classification_metrics(ds["test_y_true"], y_test, cont_scores)
    adp = compute_adp_label_free(
        ds["test_uniq"], cont_scores, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=y_test
    )
    fpr = float(cm["fp"]) / float(cm["fp"] + cm["tn"])
    return {
        "tau_ev": tau_ev,
        "tau_v1": tau_v1,
        "tau_high": tau_full,
        "val_50_50_fp": v50_fp,
        "val_50_50_sg": v50_sg,
        "alert_subgraphs": n_sg,
        "n_qualifying_subgraphs": int(out_test["subgraph_stats"]["n_qualifying_subgraphs"]),
        "tp": int(cm["tp"]),
        "fp": int(cm["fp"]),
        "tn": int(cm["tn"]),
        "fn": int(cm["fn"]),
        "precision": finite_or_none(cm["precision"]),
        "recall": finite_or_none(cm["recall"]),
        "f1": finite_or_none(cm["f1"]),
        "mcc": finite_or_none(cm["mcc"]),
        "fpr": fpr,
        "auroc": float(cm["auroc"]),
        "auprc": float(cm["auprc"]),
        "adp": adp,
    }


def val_robust_scale_transform(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly VAL-only pre-aggregation scale normalization.

    Note: `loss_type` has >50% near-zero values on E5 (MAD ~ 5e-5), so we use
    well-conditioned upper-tail / std scales that never blow up.
    """
    if mode == "val_std_shift_pos":
        mu = float(np.median(val_scores))
        # Robust scale with std fallback when MAD collapses (< 1e-3 * std)
        mad = float(np.median(np.abs(val_scores - mu)))
        sd = float(np.std(val_scores, ddof=1))
        scale = max(1.4826 * mad, sd, 1e-8)
        return np.maximum(0.0, (val_scores - mu) / scale), np.maximum(0.0, (test_scores - mu) / scale)
    elif mode == "val_q999_div":
        q999 = max(float(np.quantile(val_scores, 0.999)), 1e-8)
        return val_scores / q999, test_scores / q999
    else:
        raise ValueError(f"Unknown mode: {mode}")


def summarize_3seed(rule_id: str, family: str, dataset: str, per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in per_seed:
        rows.append({"rule_id": rule_id, "family": family, "dataset": dataset, **r})
    num_keys = [
        "tau_ev", "tau_v1", "tau_high", "val_50_50_fp", "val_50_50_sg", "alert_subgraphs",
        "n_qualifying_subgraphs", "tp", "fp", "tn", "fn", "precision", "recall",
        "f1", "mcc", "fpr", "auroc", "auprc", "adp",
    ]
    mean_r: dict[str, Any] = {"rule_id": rule_id, "family": family, "dataset": dataset, "seed": "mean"}
    std_r: dict[str, Any] = {"rule_id": rule_id, "family": family, "dataset": dataset, "seed": "std_ddof1"}
    cv_r: dict[str, Any] = {"rule_id": rule_id, "family": family, "dataset": dataset, "seed": "cv_std_over_mean"}
    for k in num_keys:
        vals = [finite_or_zero(r[k]) for r in per_seed]
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        mean_r[k] = m
        std_r[k] = s
        cv_r[k] = (s / abs(m)) if abs(m) > 1e-12 else float("nan")
    rows.extend([mean_r, std_r, cv_r])
    return rows


RULE_FAMILIES = {
    "R0_plan_a_val_max_1.00": "1_baseline",
    "R0b_ref_val_max_1.05": "1_baseline",
    "R1_order_val_top2_1.00": "2_order_stat",
    "R2_order_val_top2_1.05": "2_order_stat",
    "R3_order_val_top3_1.00": "2_order_stat",
    "R4_order_val_top3_1.05": "2_order_stat",
    "R5_order_mean_top1_3_1.00": "2_order_stat",
    "R6_order_mean_top1_3_1.05": "2_order_stat",
    "R7_win1h_top2_1.00": "3_time_window",
    "R8_win1h_top2_1.05": "3_time_window",
    "R9_win1h_mean_top1_3_1.00": "3_time_window",
    "R10_win15m_top2_1.00": "3_time_window",
    "R11_win15m_q95_1.00": "3_time_window",
    "R12_evt_pot_q99_exp1": "4_scale_evt_pot",
    "R13_evt_pot_q99_exp0.5": "4_scale_evt_pot",
    "R14_evt_pot_q99_p1e5": "4_scale_evt_pot",
    "R15_robust_scale_val_max_1.00": "4_scale_evt_pot",
    "R16_robust_scale_val_top2_1.00": "4_scale_evt_pot",
    "E1_3seed_ev_zmean_val_max_1.00": "5_ensemble_3x_cost",
    "E2_3seed_ev_zmean_val_top2_1.00": "5_ensemble_3x_cost",
    "E3_3seed_ev_q999mean_val_max_1.00": "5_ensemble_3x_cost",
    "E4_3seed_ev_q999mean_val_top2_1.00": "5_ensemble_3x_cost",
    "E5_3seed_node_zmean_vmax": "5_ensemble_3x_cost",
    "E6_3seed_node_rankmean_top2": "5_ensemble_3x_cost",
}


def main() -> None:
    t0 = perf_counter()
    det_kwargs = load_plan_a_detector_kwargs(alpha=1.00)

    all_csv_rows: list[dict[str, Any]] = []
    pot_diagnostics: dict[str, Any] = {}
    ablation_check_results: dict[str, Any] = {}

    # Rules to cross-check on ablations & cross-backbone matrix
    ABLATION_CHECK_RULES = [
        "R0_plan_a_val_max_1.00",
        "R0b_ref_val_max_1.05",
        "R1_order_val_top2_1.00",
        "R2_order_val_top2_1.05",
        "R5_order_mean_top1_3_1.00",
        "R6_order_mean_top1_3_1.05",
        "R7_win1h_top2_1.00",
        "R8_win1h_top2_1.05",
        "R12_evt_pot_q99_exp1",
        "R14_evt_pot_q99_p1e5",
    ]

    for dataset in ("THEIA_E3", "THEIA_E5"):
        ds = load_dataset_context(dataset)
        pot_diagnostics[dataset] = {}
        ablation_check_results[dataset] = {}

        # Load all 3 seeds raw scores once (needed for single-seed rules + 3-seed ensemble)
        seed_val_lt: dict[int, np.ndarray] = {}
        seed_test_lt: dict[int, np.ndarray] = {}
        for seed in (0, 1, 2):
            rdir = MSTC_3SEED_DIRS[dataset][seed]
            with np.load(rdir / "frozen" / "normal_val_raw.npz") as vraw:
                seed_val_lt[seed] = vraw["loss_type"].astype(np.float64)
            with np.load(rdir / "test_eval" / "test_event_scores.npz") as traw:
                seed_test_lt[seed] = traw["loss_type"].astype(np.float64)

        mid = ds["val_mid"]
        per_rule_seed_results: dict[str, list[dict[str, Any]]] = {k: [] for k in RULE_FAMILIES if not k.startswith("E")}

        # Keep AsymAttr node scores for node-level ensemble reference
        val_asym_nodes_by_seed: dict[int, np.ndarray] = {}
        v1_asym_nodes_by_seed: dict[int, np.ndarray] = {}
        v2_asym_nodes_by_seed: dict[int, np.ndarray] = {}
        test_asym_nodes_by_seed: dict[int, np.ndarray] = {}

        for seed in (0, 1, 2):
            v_lt = seed_val_lt[seed]
            t_lt = seed_test_lt[seed]

            # --- Standard CoAnomalyDetector run (shared across R0..R14) ---
            det50 = make_detector(ds, det_kwargs)
            det50.fit_val(
                ds["v1_src"], ds["v1_dst"], ds["v1_t"], v_lt[:mid],
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
            )
            out_v2 = det50.detect(
                ds["v2_src"], ds["v2_dst"], ds["v2_t"], v_lt[mid:],
                ds["node_types"], ds["val_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
            )
            v1_node_asym, v1_ev_asym = compute_val_asym_arrays(
                det50, ds["v1_src"], ds["v1_dst"], v_lt[:mid], ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
            )
            thr_v1, _ = compute_all_val_thresholds(v1_node_asym, v1_ev_asym, ds["v1_t"])

            det = make_detector(ds, det_kwargs)
            val_sum = det.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], v_lt,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            out_test = det.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], t_lt,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            val_node_asym, val_ev_asym = compute_val_asym_arrays(
                det, ds["val_src"], ds["val_dst"], v_lt, ds["val_uniq"], ds["node_types"], ds["val_tpls"]
            )
            thr_full, pot_meta = compute_all_val_thresholds(val_node_asym, val_ev_asym, ds["val_t"])
            pot_diagnostics[dataset][f"seed{seed}"] = pot_meta

            val_asym_nodes_by_seed[seed] = val_node_asym
            v1_asym_nodes_by_seed[seed] = v1_node_asym
            v2_asym_nodes_by_seed[seed] = out_v2["node_asym_max"]
            test_asym_nodes_by_seed[seed] = out_test["node_asym_max"]

            for rule_id, tau_full in thr_full.items():
                res = eval_custom_gate_on_pair(
                    ds, out_v2, out_test, thr_v1[rule_id], tau_full, float(val_sum["tau_ev"])
                )
                per_rule_seed_results[rule_id].append({"seed": str(seed), **res})

            # --- Family 4: Pre-aggregation VAL robust scale normalization (R15, R16) ---
            v1_s_norm, v2_s_norm = val_robust_scale_transform(v_lt[:mid], v_lt[mid:], "val_std_shift_pos")
            val_s_norm, test_s_norm = val_robust_scale_transform(v_lt, t_lt, "val_std_shift_pos")

            det50_n = make_detector(ds, det_kwargs)
            det50_n.fit_val(
                ds["v1_src"], ds["v1_dst"], ds["v1_t"], v1_s_norm,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
            )
            out_v2_n = det50_n.detect(
                ds["v2_src"], ds["v2_dst"], ds["v2_t"], v2_s_norm,
                ds["node_types"], ds["val_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
            )
            v1_na_n, _ = compute_val_asym_arrays(
                det50_n, ds["v1_src"], ds["v1_dst"], v1_s_norm, ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
            )
            v1_na_n_s = np.sort(v1_na_n)[::-1]

            det_n = make_detector(ds, det_kwargs)
            val_sum_n = det_n.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], val_s_norm,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            out_test_n = det_n.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], test_s_norm,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            val_na_n, _ = compute_val_asym_arrays(
                det_n, ds["val_src"], ds["val_dst"], val_s_norm, ds["val_uniq"], ds["node_types"], ds["val_tpls"]
            )
            val_na_n_s = np.sort(val_na_n)[::-1]

            per_rule_seed_results["R15_robust_scale_val_max_1.00"].append({
                "seed": str(seed),
                **eval_custom_gate_on_pair(
                    ds, out_v2_n, out_test_n, float(v1_na_n_s[0]), float(val_na_n_s[0]), float(val_sum_n["tau_ev"])
                ),
            })
            per_rule_seed_results["R16_robust_scale_val_top2_1.00"].append({
                "seed": str(seed),
                **eval_custom_gate_on_pair(
                    ds, out_v2_n, out_test_n, float(v1_na_n_s[1]), float(val_na_n_s[1]), float(val_sum_n["tau_ev"])
                ),
            })

        # Emit single-seed summaries (R0..R16)
        for rule_id, s_rows in per_rule_seed_results.items():
            summary_rows = summarize_3seed(rule_id, RULE_FAMILIES[rule_id], dataset, s_rows)
            all_csv_rows.extend(summary_rows)
            m_row = [r for r in summary_rows if r["seed"] == "mean"][0]
            sd_row = [r for r in summary_rows if r["seed"] == "std_ddof1"][0]
            tp_str = "/".join(str(r["tp"]) for r in s_rows)
            fp_str = "/".join(str(r["fp"]) for r in s_rows)
            print(
                f"[{dataset}] {rule_id:<30s} | V50={int(sum(r['val_50_50_fp'] for r in s_rows))} | "
                f"TP={tp_str} ({m_row['tp']:.2f}±{sd_row['tp']:.2f}) | "
                f"FP={fp_str} ({m_row['fp']:.2f}±{sd_row['fp']:.2f}) | "
                f"F1={m_row['f1']:.4f}±{sd_row['f1']:.4f} | MCC={m_row['mcc']:.4f}±{sd_row['mcc']:.4f}",
                flush=True,
            )

        # --- Family 5: 3-Seed Lightweight Ensembles (3x inference cost, zero seed picking) ---
        for ens_mode, r_vmax, r_top2 in [
            ("val_std_shift_pos", "E1_3seed_ev_zmean_val_max_1.00", "E2_3seed_ev_zmean_val_top2_1.00"),
            ("val_q999_div", "E3_3seed_ev_q999mean_val_max_1.00", "E4_3seed_ev_q999mean_val_top2_1.00"),
        ]:
            v1_list, v2_list, val_list, test_list = [], [], [], []
            for seed in (0, 1, 2):
                v1n, v2n = val_robust_scale_transform(seed_val_lt[seed][:mid], seed_val_lt[seed][mid:], ens_mode)
                vn, tn = val_robust_scale_transform(seed_val_lt[seed], seed_test_lt[seed], ens_mode)
                v1_list.append(v1n)
                v2_list.append(v2n)
                val_list.append(vn)
                test_list.append(tn)
            v1_ens = np.mean(v1_list, axis=0)
            v2_ens = np.mean(v2_list, axis=0)
            val_ens = np.mean(val_list, axis=0)
            test_ens = np.mean(test_list, axis=0)

            det50_e = make_detector(ds, det_kwargs)
            det50_e.fit_val(
                ds["v1_src"], ds["v1_dst"], ds["v1_t"], v1_ens,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
            )
            out_v2_e = det50_e.detect(
                ds["v2_src"], ds["v2_dst"], ds["v2_t"], v2_ens,
                ds["node_types"], ds["val_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
            )
            v1_na_e, _ = compute_val_asym_arrays(
                det50_e, ds["v1_src"], ds["v1_dst"], v1_ens, ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
            )
            v1_na_e_s = np.sort(v1_na_e)[::-1]

            det_e = make_detector(ds, det_kwargs)
            val_sum_e = det_e.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], val_ens,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            out_test_e = det_e.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], test_ens,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            val_na_e, _ = compute_val_asym_arrays(
                det_e, ds["val_src"], ds["val_dst"], val_ens, ds["val_uniq"], ds["node_types"], ds["val_tpls"]
            )
            val_na_e_s = np.sort(val_na_e)[::-1]

            for rid, idx_ord in [(r_vmax, 0), (r_top2, 1)]:
                res_e = eval_custom_gate_on_pair(
                    ds, out_v2_e, out_test_e, float(v1_na_e_s[idx_ord]), float(val_na_e_s[idx_ord]), float(val_sum_e["tau_ev"])
                )
                all_csv_rows.append({"rule_id": rid, "family": RULE_FAMILIES[rid], "dataset": dataset, "seed": "ens_3seed", **res_e})
                print(
                    f"[{dataset}] {rid:<30s} | V50={res_e['val_50_50_fp']} | "
                    f"TP={res_e['tp']} FP={res_e['fp']} | Prec={finite_or_zero(res_e['precision']):.4f} | "
                    f"F1={finite_or_zero(res_e['f1']):.4f} | MCC={finite_or_zero(res_e['mcc']):.4f} | "
                    f"AUROC={res_e['auroc']:.4f} AUPRC={res_e['auprc']:.4f}",
                    flush=True,
                )

        # Pure node-level 3-seed ensembles (E5: val-std normalized node mean > val_max; E6: rank-avg > val_top2)
        v1_n_z, v2_n_z, val_n_z, test_n_z = [], [], [], []
        v1_n_rk, v2_n_rk, val_n_rk, test_n_rk = [], [], [], []
        for seed in (0, 1, 2):
            v1a, v2a = val_robust_scale_transform(v1_asym_nodes_by_seed[seed], v2_asym_nodes_by_seed[seed], "val_std_shift_pos")
            va, ta = val_robust_scale_transform(val_asym_nodes_by_seed[seed], test_asym_nodes_by_seed[seed], "val_std_shift_pos")
            v1_n_z.append(v1a); v2_n_z.append(v2a); val_n_z.append(va); test_n_z.append(ta)

            # Empirical -log(p_val) rank mapping strictly from VAL (and VAL1 for 50/50)
            v1_s = np.sort(v1_asym_nodes_by_seed[seed])
            n1 = v1_s.size
            v1_p = (1.0 + (n1 - np.searchsorted(v1_s, v1_asym_nodes_by_seed[seed], side="left"))) / (n1 + 1.0)
            v2_p = (1.0 + (n1 - np.searchsorted(v1_s, v2_asym_nodes_by_seed[seed], side="left"))) / (n1 + 1.0)
            v1_n_rk.append(-np.log(v1_p))
            v2_n_rk.append(-np.log(v2_p))

            vf_s = np.sort(val_asym_nodes_by_seed[seed])
            nf = vf_s.size
            vf_p = (1.0 + (nf - np.searchsorted(vf_s, val_asym_nodes_by_seed[seed], side="left"))) / (nf + 1.0)
            tf_p = (1.0 + (nf - np.searchsorted(vf_s, test_asym_nodes_by_seed[seed], side="left"))) / (nf + 1.0)
            val_n_rk.append(-np.log(vf_p))
            test_n_rk.append(-np.log(tf_p))

        for rid, v1_arr, v2_arr, vf_arr, tf_arr, ord_idx in [
            ("E5_3seed_node_zmean_vmax", np.mean(v1_n_z, axis=0), np.mean(v2_n_z, axis=0), np.mean(val_n_z, axis=0), np.mean(test_n_z, axis=0), 0),
            ("E6_3seed_node_rankmean_top2", np.mean(v1_n_rk, axis=0), np.mean(v2_n_rk, axis=0), np.mean(val_n_rk, axis=0), np.mean(test_n_rk, axis=0), 1),
        ]:
            t_v1 = float(np.sort(v1_arr)[::-1][ord_idx])
            t_vf = float(np.sort(vf_arr)[::-1][ord_idx])
            v50_fp = int(np.sum(v2_arr > t_v1))
            y_t = (tf_arr > t_vf).astype(np.int8)
            cm = compute_classification_metrics(ds["test_y_true"], y_t, tf_arr)
            adp = compute_adp_label_free(
                ds["test_uniq"], tf_arr, ds["test_y_true"], ds["node2attacks"], ds["uuid_rank"], tier=y_t
            )
            fpr = float(cm["fp"]) / float(cm["fp"] + cm["tn"])
            rec = {
                "rule_id": rid, "family": RULE_FAMILIES[rid], "dataset": dataset, "seed": "ens_3seed",
                "tau_ev": float("nan"), "tau_v1": t_v1, "tau_high": t_vf,
                "val_50_50_fp": v50_fp, "val_50_50_sg": None, "alert_subgraphs": None, "n_qualifying_subgraphs": None,
                "tp": int(cm["tp"]), "fp": int(cm["fp"]), "tn": int(cm["tn"]), "fn": int(cm["fn"]),
                "precision": finite_or_none(cm["precision"]), "recall": finite_or_none(cm["recall"]),
                "f1": finite_or_none(cm["f1"]), "mcc": finite_or_none(cm["mcc"]),
                "fpr": fpr, "auroc": float(cm["auroc"]), "auprc": float(cm["auprc"]), "adp": adp,
            }
            all_csv_rows.append(rec)
            print(
                f"[{dataset}] {rid:<30s} | V50={v50_fp} | TP={rec['tp']} FP={rec['fp']} | "
                f"Prec={finite_or_zero(rec['precision']):.4f} | MCC={finite_or_zero(rec['mcc']):.4f} | "
                f"AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f}",
                flush=True,
            )

        # --- Ablation & Cross-Backbone Monotonicity / Fairness Audit ---
        print(f"\n[{dataset}] Checking ablation & backbone monotonicity...", flush=True)
        for vname, vspec in ABLATION_AND_BACKBONE_RUNS.items():
            rdir = vspec[dataset]
            if not (rdir / "frozen" / "normal_val_raw.npz").exists() or not (rdir / "test_eval" / "test_event_scores.npz").exists():
                ablation_check_results[dataset][vname] = {"status": "MISSING", "path": str(rdir)}
                continue
            with np.load(rdir / "frozen" / "normal_val_raw.npz") as vraw:
                v_lt = vraw["loss_type"].astype(np.float64)
            with np.load(rdir / "test_eval" / "test_event_scores.npz") as traw:
                t_lt = traw["loss_type"].astype(np.float64)

            kw = dict(det_kwargs)
            kw.update(vspec["override"])

            det50_a = make_detector(ds, kw)
            det50_a.fit_val(
                ds["v1_src"], ds["v1_dst"], ds["v1_t"], v_lt[:mid],
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["v1_uniq"], "degrees": ds["v1_deg"]},
            )
            out_v2_a = det50_a.detect(
                ds["v2_src"], ds["v2_dst"], ds["v2_t"], v_lt[mid:],
                ds["node_types"], ds["val_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["v2_uniq"], "degrees": ds["v2_deg"]},
            )
            v1_na_a, v1_ev_a = compute_val_asym_arrays(
                det50_a, ds["v1_src"], ds["v1_dst"], v_lt[:mid], ds["v1_uniq"], ds["node_types"], ds["val_tpls"]
            )
            thr_v1_a, _ = compute_all_val_thresholds(v1_na_a, v1_ev_a, ds["v1_t"])

            det_a = make_detector(ds, kw)
            val_sum_a = det_a.fit_val(
                ds["val_src"], ds["val_dst"], ds["val_t"], v_lt,
                ds["node_types"], ds["val_tpls"],
                split_cache={"uniq_nodes": ds["val_uniq"], "degrees": ds["val_deg"]},
            )
            out_test_a = det_a.detect(
                ds["test_src"], ds["test_dst"], ds["test_t"], t_lt,
                ds["node_types"], ds["test_tpls"],
                return_subgraph_details=False,
                split_cache={"uniq_nodes": ds["test_uniq"], "degrees": ds["test_deg"]},
            )
            val_na_a, val_ev_a = compute_val_asym_arrays(
                det_a, ds["val_src"], ds["val_dst"], v_lt, ds["val_uniq"], ds["node_types"], ds["val_tpls"]
            )
            thr_full_a, _ = compute_all_val_thresholds(val_na_a, val_ev_a, ds["val_t"])

            v_res = {}
            for rid in ABLATION_CHECK_RULES:
                v_res[rid] = eval_custom_gate_on_pair(
                    ds, out_v2_a, out_test_a, thr_v1_a[rid], thr_full_a[rid], float(val_sum_a["tau_ev"])
                )
            ablation_check_results[dataset][vname] = v_res
            print(
                f"  [{dataset}] {vname:<28s} | PlanA={v_res['R0_plan_a_val_max_1.00']['tp']}/{v_res['R0_plan_a_val_max_1.00']['fp']} (MCC={finite_or_zero(v_res['R0_plan_a_val_max_1.00']['mcc']):.4f}) | "
                f"top2_1.00={v_res['R1_order_val_top2_1.00']['tp']}/{v_res['R1_order_val_top2_1.00']['fp']} (MCC={finite_or_zero(v_res['R1_order_val_top2_1.00']['mcc']):.4f}) | "
                f"mean13_1.05={v_res['R6_order_mean_top1_3_1.05']['tp']}/{v_res['R6_order_mean_top1_3_1.05']['fp']} (MCC={finite_or_zero(v_res['R6_order_mean_top1_3_1.05']['mcc']):.4f}) | "
                f"win1h_top2={v_res['R7_win1h_top2_1.00']['tp']}/{v_res['R7_win1h_top2_1.00']['fp']} (MCC={finite_or_zero(v_res['R7_win1h_top2_1.00']['mcc']):.4f})",
                flush=True,
            )

        del ds, seed_val_lt, seed_test_lt
        gc.collect()

    # Save unified_gate_comparison.csv
    csv_path = AUDIT_DIR / "unified_gate_comparison.csv"
    fieldnames = [
        "rule_id", "family", "dataset", "seed",
        "tau_ev", "tau_v1", "tau_high", "val_50_50_fp", "val_50_50_sg",
        "alert_subgraphs", "n_qualifying_subgraphs",
        "tp", "fp", "tn", "fn", "precision", "recall", "f1", "mcc", "fpr", "auroc", "auprc", "adp",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_csv_rows)

    aux_path = AUDIT_DIR / "phase2_pot_and_ablation_audit.json"
    aux_path.write_text(
        json.dumps({"pot_diagnostics": pot_diagnostics, "ablation_and_backbone_audit": ablation_check_results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Phase 2 finished in {perf_counter() - t0:.2f}s -> {csv_path} & {aux_path}", flush=True)


if __name__ == "__main__":
    main()
