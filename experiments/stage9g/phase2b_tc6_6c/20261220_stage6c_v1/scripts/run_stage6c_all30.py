#!/usr/bin/env python3
"""Phase 2B · Stage 6C — Full 30-cell (6 datasets x 5 seeds) pure-CPU detection replay (Sections 1-3).

Executes:
- Synthetic self-tests (Stage 6B + Stage 6C G2 / U_valid_peak / multi-threshold W stream)
- Section 1: Reuse Stage 6B E0 full-precision Base (R3+D_A), All (R3+D_A+W_joint), and
             post-6B development control Select (tau_ev > 0.5*tau_high_A ? All : Base)
- Section 2: Shared single-pass incremental W state under E0 and G2 comparing 4 weak-channel
             self-attribution variants: W0, W_half, W_ent, W_select, with sparse VAL guard
             (N_valid < k_ent or k_ent == 0 -> suppress direct alerts, retain investigation fallback
             records and quantify standalone sparse-VAL delta), CLEARSCOPE_E3 subject 282354 audit,
             and 6-dataset vs 5-dataset (no CADETS_E3) comparisons
- Section 3: G1 (original E_gap) & G2 (skip-1 breakpoint ONLY on non-G1 cells) audit,
             reusing Stage 6B cache_egap for CLEARSCOPE_E5 S0/S2/S3/S4 and running native C
             G11_reset replay ONLY on CLEARSCOPE_E5 S1; 2 tracks (E0, G2) x 2 strong thresholds
             (T3, T_floor=max(T3, 0.5*tau_high_A)) x 5 weak choices (None, W0, W_half, W_ent, W_select)
             = 20 unified rules + G1 diff + spot-checks (CADETS_E3 S3 cid=5, THEIA_E5 S2 4 GT,
             CLEARSCOPE_E5 S4 core cluster) + reuse of Stage 6B R4/R4_log post-hoc ranking.

Strictly skips Section 4 (no file investigation or provenance chaining; no forward_files.csv).

Outputs in experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1/:
- results_30.csv
- calibration.csv
- alert_delta.csv
- stage6c_details.json
- cache_g2/CLEARSCOPE_E5_seed1.json
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

S6B_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/scripts").resolve()
sys.path.insert(0, str(S6B_SCRIPTS))

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

from mstc.causal_co_anomaly import make_default_phase2b_detector
from run_stage6b_all30 import (
    ALL_DATASETS,
    SEEDS,
    build_gamma_lut,
    comp_alerts_from_subgraphs,
    format_stable_key,
    load_chunked_scores,
    load_nodes_meta_subset,
    make_g11_detector,
    merge_alert_channels,
    peak_rss_mib,
    sample_mean_std,
)
from stage6c_core import (
    calibrate_val_A_and_B,
    compute_component_scores,
    compute_metrics,
    detect_egap_g2,
    run_joint_D_and_W6c_stream,
    run_stage6c_self_tests,
)

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6A_ROOT = ROOT / "phase2b_tc6_6a_fast/20261220_stage6a_fast_v1"
S6B_ROOT = ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"
OUT_DIR = ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"

DS_NO_CADETS_E3 = ("THEIA_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
WEAK_CHOICES = ("None", "W0", "W_half", "W_ent", "W_select")
STRONG_THRS = ("T3", "T_floor")


def rule_name_for(strong_thr: str, weak_ch: str) -> str:
    base = f"R3({strong_thr})+D_A"
    return base if weak_ch == "None" else f"{base}+{weak_ch}"


def eval_alerts_6c(
    *,
    first_ts: dict[int, int],
    first_src: dict[int, str],
    settle_delay_map: dict[int, float],
    gt_nids: set[int],
    scen_sets: dict[str, set[int]],
    eval_universe: int,
    n_gt_active: int,
    base_tp_set: set[int],
    base_fp_set: set[int],
    base_mcc: float,
    base_scen_det: set[str],
    h0_tp_set: set[int],
    h0_fp_set: set[int],
    h0_mcc: float,
    h0_scen_det: set[str],
    dataset_first_gt_ts: int,
) -> dict[str, Any]:
    al_nodes = set(first_ts.keys())
    tp_set = al_nodes & gt_nids
    fp_set = al_nodes - gt_nids
    tp = len(tp_set)
    fp = len(fp_set)
    m = compute_metrics(tp, fp, eval_universe, n_gt_active)

    scen_det = {sn for sn, ss in scen_sets.items() if (tp_set & ss)}

    valid_all_ts = [ts for ts in first_ts.values() if ts >= 0]
    first_al_ts = min(valid_all_ts) if valid_all_ts else None

    first_tp_ts = None
    first_tp_src = ""
    first_tp_sdel = None
    for w in tp_set:
        ts = first_ts[w]
        if ts >= 0 and (first_tp_ts is None or ts < first_tp_ts):
            first_tp_ts = ts
            first_tp_src = first_src.get(w, "")
            first_tp_sdel = settle_delay_map.get(w, 0.0)

    first_hit_delay_sec = (
        round((first_tp_ts - dataset_first_gt_ts) / 1e9, 3) if first_tp_ts is not None else ""
    )
    first_hit_sdel_sec = (
        round(first_tp_sdel, 3) if (first_tp_sdel is not None and math.isfinite(first_tp_sdel)) else ""
    )

    return {
        **m,
        "fp_le_9": bool(fp <= 9),
        "tp_gt0_fp_le_9": bool((tp > 0) and (fp <= 9)),
        "delta_tp_vs_base": tp - len(base_tp_set),
        "delta_fp_vs_base": fp - len(base_fp_set),
        "delta_mcc_vs_base": round(m["MCC"] - base_mcc, 6),
        "delta_tp_vs_h0": tp - len(h0_tp_set),
        "delta_fp_vs_h0": fp - len(h0_fp_set),
        "delta_mcc_vs_h0": round(m["MCC"] - h0_mcc, 6),
        "n_scenarios_total": len(scen_sets),
        "n_scenarios_detected": len(scen_det),
        "scenarios_detected": ";".join(sorted(scen_det)),
        "delta_scen_vs_base": len(scen_det) - len(base_scen_det),
        "scenarios_gained_vs_base": ";".join(sorted(scen_det - base_scen_det)),
        "scenarios_lost_vs_base": ";".join(sorted(base_scen_det - scen_det)),
        "scenarios_gained_vs_h0": ";".join(sorted(scen_det - h0_scen_det)),
        "scenarios_lost_vs_h0": ";".join(sorted(h0_scen_det - scen_det)),
        "first_alert_ts_ns": first_al_ts if first_al_ts is not None else "",
        "first_tp_alert_ts_ns": first_tp_ts if first_tp_ts is not None else "",
        "first_tp_source": first_tp_src,
        "first_hit_delay_sec": first_hit_delay_sec,
        "first_hit_settlement_delay_sec": first_hit_sdel_sec,
        "_tp_set": tp_set,
        "_fp_set": fp_set,
        "_scen_det": scen_det,
        "_first_ts": first_ts,
        "_first_src": first_src,
    }


def make_delta_row(
    *,
    cmp_kind: str,
    dataset: str,
    seed: int,
    track: str,
    rule: str,
    ref_label: str,
    cur_ev: dict[str, Any],
    ref_ev: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ctp, cfp, csc = cur_ev["_tp_set"], cur_ev["_fp_set"], cur_ev["_scen_det"]
    rtp, rfp, rsc = ref_ev["_tp_set"], ref_ev["_fp_set"], ref_ev["_scen_det"]
    add_tp = sorted(ctp - rtp)
    lost_tp = sorted(rtp - ctp)
    ov_tp = ctp & rtp
    add_fp = cfp - rfp
    lost_fp = rfp - cfp
    ov_fp = cfp & rfp
    add_sc = sorted(csc - rsc)
    lost_sc = sorted(rsc - csc)
    ov_sc = sorted(csc & rsc)
    net_tp = len(ctp) - len(rtp)
    net_fp = len(cfp) - len(rfp)
    if len(add_tp) > 0:
        fp_per_new_tp: Any = round(len(add_fp) / float(len(add_tp)), 4)
    elif len(add_fp) > 0:
        fp_per_new_tp = "INF"
    else:
        fp_per_new_tp = "NA"
    return {
        "cmp_kind": cmp_kind,
        "dataset": dataset,
        "seed": seed,
        "track": track,
        "rule": rule,
        "ref_label": ref_label,
        "cur_TP": len(ctp),
        "cur_FP": len(cfp),
        "cur_MCC": cur_ev["MCC"],
        "cur_scen": len(csc),
        "ref_TP": len(rtp),
        "ref_FP": len(rfp),
        "ref_MCC": ref_ev["MCC"],
        "ref_scen": len(rsc),
        "net_delta_TP": net_tp,
        "net_delta_FP": net_fp,
        "net_delta_MCC": round(cur_ev["MCC"] - ref_ev["MCC"], 6),
        "net_delta_scen": len(csc) - len(rsc),
        "added_TP_count": len(add_tp),
        "lost_TP_count": len(lost_tp),
        "overlap_TP_count": len(ov_tp),
        "added_FP_count": len(add_fp),
        "lost_FP_count": len(lost_fp),
        "overlap_FP_count": len(ov_fp),
        "added_scen_count": len(add_sc),
        "lost_scen_count": len(lost_sc),
        "overlap_scen_count": len(ov_sc),
        "fp_per_added_tp": fp_per_new_tp,
        "added_TP_nids": ";".join(str(x) for x in add_tp),
        "lost_TP_nids": ";".join(str(x) for x in lost_tp),
        "added_scenarios": ";".join(add_sc),
        "lost_scenarios": ";".join(lost_sc),
        "extra_json": json.dumps(extra, ensure_ascii=False) if extra else "",
    }


def calibrate_and_run_track(
    *,
    track_name: str,
    tau_ev_source: str,
    tau_ev: float,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_t: np.ndarray,
    val_rel: np.ndarray,
    val_b: np.ndarray,
    val_au: np.ndarray,
    val_av: np.ndarray,
    val_qual_sgs: list[dict[str, Any]],
    val_win1h_top2_h0: float,
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_t: np.ndarray,
    te_rel: np.ndarray,
    te_pf_idx: np.ndarray,
    te_pf_b: np.ndarray,
    te_pf_au: np.ndarray,
    te_pf_av: np.ndarray,
    test_sgs: list[dict[str, Any]],
    node_tids: np.ndarray,
    p99_val_b: float,
    k_val: int,
    g2_info: dict[str, Any],
    gt_nids: set[int],
    scen_sets: dict[str, set[int]],
    eval_universe: int,
    n_gt_active: int,
    dataset_first_gt_ts: int,
) -> dict[str, Any]:
    """Full-precision calibration + single-pass joint D_A + multi-threshold W execution for one track."""
    val_comp_peak = float(max(g["max_active_node_score"] for g in val_qual_sgs)) if val_qual_sgs else None
    tau_high_h0 = 1.05 * max(val_comp_peak if val_comp_peak is not None else 0.0, val_win1h_top2_h0)

    ab_cal = calibrate_val_A_and_B(
        val_t=val_t,
        val_b=val_b,
        val_au=val_au,
        val_av=val_av,
        tau_ev=tau_ev,
        tau_high_h0=tau_high_h0,
        val_qual_subgraphs=val_qual_sgs,
    )
    tau_high_a = float(ab_cal["A"]["tau"])
    t3_info = ab_cal["T"]["R3"]
    if t3_info["fallback_h0"]:
        t3_tau = tau_high_h0
    else:
        t3_tau = float(t3_info["tau"])
    t_floor_tau = max(t3_tau, 0.5 * tau_high_a)

    ratio_tau_ev_thA = tau_ev / tau_high_a if tau_high_a > 0.0 else float("inf")
    select_cond = bool(tau_ev > 0.5 * tau_high_a)

    # k_ent: unique VAL self-attributed candidate endpoints (each endpoint uses its own a_v)
    val_cand_mask = (val_b > tau_ev) & (np.maximum(val_au, val_av) > tau_ev)
    vc_idx = np.flatnonzero(val_cand_mask)
    val_self_set: set[int] = set()
    if vc_idx.size > 0:
        val_self_set.update(val_src[vc_idx[val_au[vc_idx] > tau_ev]].tolist())
        val_self_set.update(val_dst[vc_idx[val_av[vc_idx] > tau_ev]].tolist())
    k_ent = len(val_self_set)

    q_val = min(p99_val_b, tau_ev)
    val_pf_idx = np.flatnonzero(val_b > q_val)

    # VAL Pass 1: D_H0/D_A check + entity_A_peak + entity_U_valid_peak
    val_dw1 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx],
        dst=val_dst[val_pf_idx],
        rel=val_rel[val_pf_idx],
        t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx],
        a_u=val_au[val_pf_idx],
        a_v=val_av[val_pf_idx],
        node_tids=node_tids,
        tau_ev=tau_ev,
        q_val=q_val,
        tau_high_h0=tau_high_h0,
        tau_high_a=tau_high_a,
        run_d=True,
        w_variant_configs=None,
    )
    ent_A_val = val_dw1["W"]["entity_A_peak"]
    ent_U_val = val_dw1["W"]["entity_U_valid_peak"]
    assert set(ent_A_val.keys()) == set(ent_U_val.keys())
    n_valid = len(ent_A_val)

    val_A_desc = np.sort(np.fromiter(ent_A_val.values(), dtype=np.float64))[::-1] if n_valid > 0 else np.empty(0, dtype=np.float64)
    val_U_desc = np.sort(np.fromiter(ent_U_val.values(), dtype=np.float64))[::-1] if n_valid > 0 else np.empty(0, dtype=np.float64)
    val_A_max = float(val_A_desc[0]) if n_valid > 0 else 0.0
    val_U_max = float(val_U_desc[0]) if n_valid > 0 else 0.0

    sparse_val = bool((n_valid < k_ent) or (k_ent == 0))
    h_w0 = float(tau_ev)
    h_whalf = max(float(tau_ev), 0.5 * tau_high_a)

    if not sparse_val:
        tau_acc_ent = float(val_A_desc[k_ent - 1])
        tau_acc_ent_run = tau_acc_ent
        u_k: float | None = float(val_U_desc[k_ent - 1])
        u_k_tie_count: int | None = int(np.sum(val_U_desc == u_k))
        h_went: float | None = max(float(tau_ev), u_k)
        h_went_run = h_went
        tau_acc_ent_inv = tau_acc_ent
    else:
        tau_acc_ent = float("nan")
        tau_acc_ent_inv = val_A_max if n_valid > 0 else float("inf")
        tau_acc_ent_run = tau_acc_ent_inv
        u_k = None
        u_k_tie_count = None
        h_went = None
        # For sparse VAL investigation fallback, mirror 6B max-fallback on U too (on CLEARSCOPE_E5 G2 val_U_max < tau_ev)
        h_went_run = max(float(tau_ev), val_U_max)

    # VAL Pass 2: exact simultaneous joint-trigger entity counts on VAL for W0, W_half, W_ent
    w_cfgs = {
        "W0": (tau_acc_ent_run, h_w0),
        "W_half": (tau_acc_ent_run, h_whalf),
        "W_ent": (tau_acc_ent_run, h_went_run),
    }
    val_dw2 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx],
        dst=val_dst[val_pf_idx],
        rel=val_rel[val_pf_idx],
        t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx],
        a_u=val_au[val_pf_idx],
        a_v=val_av[val_pf_idx],
        node_tids=node_tids,
        tau_ev=tau_ev,
        q_val=q_val,
        tau_high_h0=tau_high_h0,
        tau_high_a=tau_high_a,
        run_d=False,
        w_variant_configs=w_cfgs,
    )
    val_jtrig = {
        vn: len(val_dw2["W"]["variants"][vn]["first_ts"])
        for vn in ("W0", "W_half", "W_ent")
    }

    # TEST single-pass joint D_A + shared incremental W (W0, W_half, W_ent)
    # Note: te_pf_* may be pre-filtered at min(q_e0, q_g2); filter to te_pf_b > q_val cleanly
    if te_pf_b.size > 0 and float(np.min(te_pf_b)) <= q_val:
        pm = te_pf_b > q_val
        t_idx = te_pf_idx[pm]
        t_b = te_pf_b[pm]
        t_au = te_pf_au[pm]
        t_av = te_pf_av[pm]
    else:
        t_idx = te_pf_idx
        t_b = te_pf_b
        t_au = te_pf_au
        t_av = te_pf_av

    te_dw = run_joint_D_and_W6c_stream(
        ev_indices=t_idx,
        src=te_src[t_idx],
        dst=te_dst[t_idx],
        rel=te_rel[t_idx],
        t_ns=te_t[t_idx],
        b_e=t_b,
        a_u=t_au,
        a_v=t_av,
        node_tids=node_tids,
        tau_ev=tau_ev,
        q_val=q_val,
        tau_high_h0=tau_high_h0,
        tau_high_a=tau_high_a,
        run_d=True,
        w_variant_configs=w_cfgs,
    )

    d_a_ts = te_dw["D_A"]["first_ts"]
    d_h0_ts = te_dw["D_H0"]["first_ts"]

    # Raw (no sparse guard) vs Direct (with sparse VAL guard: N_valid < k_ent or k_ent == 0 -> {})
    w_raw_ts = {vn: te_dw["W"]["variants"][vn]["first_ts"] for vn in ("W0", "W_half", "W_ent")}
    w_raw_ev = {vn: te_dw["W"]["variants"][vn]["evidence"] for vn in ("W0", "W_half", "W_ent")}

    if not sparse_val:
        w_direct_ts = {
            "None": {},
            "W0": w_raw_ts["W0"],
            "W_half": w_raw_ts["W_half"],
            "W_ent": w_raw_ts["W_ent"],
            "W_select": w_raw_ts["W0"] if select_cond else {},
        }
    else:
        w_direct_ts = {
            "None": {},
            "W0": {},
            "W_half": {},
            "W_ent": {},
            "W_select": {},
        }

    # Strong component alerts: H0, A, R3(T3), R3(T_floor)
    h0_ts, h0_sdel, h0_nal = comp_alerts_from_subgraphs(test_sgs, "R0", tau_high_h0)
    a_ts, a_sdel, a_nal = comp_alerts_from_subgraphs(test_sgs, "R0", tau_high_a)
    t3_ts, t3_sdel, t3_nal = comp_alerts_from_subgraphs(test_sgs, "R3", t3_tau)
    tf_ts, tf_sdel, tf_nal = comp_alerts_from_subgraphs(test_sgs, "R3", t_floor_tau)

    # First trigger times of W_ent on TEST (both direct and raw/inv)
    went_direct = w_direct_ts["W_ent"]
    went_first_al = min(went_direct.values()) if went_direct else ""
    went_gt_hits = [ts for nid, ts in went_direct.items() if nid in gt_nids]
    went_first_tp = min(went_gt_hits) if went_gt_hits else ""

    calib_rec = {
        "track": track_name,
        "tau_ev_source": tau_ev_source,
        "tau_ev": round(tau_ev, 6),
        "tau_ev_full": repr(tau_ev),
        "k_val": k_val,
        "p99_val_b": round(p99_val_b, 6),
        "g1_best_i": g2_info["g1"]["best_i"],
        "g1_max_ratio": round(g2_info["g1"]["max_ratio"], 4) if g2_info["g1"]["max_ratio"] is not None else "",
        "g1_triggered": g2_info["g1"]["triggered"],
        "g2_n_qual": g2_info["g2_n_qual"],
        "g2_best_i": g2_info["g2_best_i"] if g2_info["g2_best_i"] is not None else "",
        "g2_b_i": round(g2_info["g2_b_i"], 6) if g2_info["g2_b_i"] is not None else "",
        "g2_b_i_plus_2": round(g2_info["g2_b_i_plus_2"], 6) if g2_info["g2_b_i_plus_2"] is not None else "",
        "g2_max_ratio": round(g2_info["g2_max_ratio"], 4) if g2_info["g2_max_ratio"] is not None else "",
        "g2_applied": g2_info["g2_applied"],
        "tau_high_H0": round(tau_high_h0, 6),
        "tau_high_A": round(tau_high_a, 6),
        "tau_high_A_full": repr(tau_high_a),
        "A_ctrl_type": ab_cal["A"]["ctrl_type"],
        "B_val": round(ab_cal["B"]["val"], 6) if ab_cal["B"]["val"] is not None else "",
        "T3": round(t3_tau, 6),
        "T3_ctrl_type": t3_info["ctrl_type"],
        "T_floor": round(t_floor_tau, 6),
        "half_tau_high_A": round(0.5 * tau_high_a, 6),
        "t_floor_gt_t3": bool(t_floor_tau > t3_tau + 1e-15),
        "ratio_tau_ev_over_tau_high_A": round(ratio_tau_ev_thA, 6),
        "select_cond_tau_ev_gt_half_tau_high_A": select_cond,
        "q_val": round(q_val, 6),
        "k_ent": k_ent,
        "N_valid": n_valid,
        "sparse_val": sparse_val,
        "tau_acc_ent": round(tau_acc_ent, 6) if not sparse_val else "NA_SPARSE",
        "tau_acc_ent_inv_fallback": round(tau_acc_ent_inv, 6) if math.isfinite(tau_acc_ent_inv) else "NA",
        "val_A_max": round(val_A_max, 6),
        "h_W0": round(h_w0, 6),
        "h_W_half": round(h_whalf, 6),
        "u_k": round(u_k, 6) if u_k is not None else "NA_SPARSE",
        "u_k_tie_count": u_k_tie_count if u_k_tie_count is not None else "",
        "h_W_ent": round(h_went, 6) if h_went is not None else "NA_SPARSE",
        "val_D_A_trig_ent": len(val_dw1["D_A"]["first_ts"]),
        "val_joint_trig_W0": val_jtrig["W0"],
        "val_joint_trig_W_half": val_jtrig["W_half"],
        "val_joint_trig_W_ent": val_jtrig["W_ent"],
        "test_W0_direct_ent": len(w_direct_ts["W0"]),
        "test_W_half_direct_ent": len(w_direct_ts["W_half"]),
        "test_W_ent_direct_ent": len(w_direct_ts["W_ent"]),
        "test_W_ent_first_alert_ts_ns": went_first_al,
        "test_W_ent_first_tp_ts_ns": went_first_tp,
        "test_W0_inv_ent": len(w_raw_ts["W0"]),
        "test_W_half_inv_ent": len(w_raw_ts["W_half"]),
        "test_W_ent_inv_ent": len(w_raw_ts["W_ent"]),
    }

    return {
        "calib": calib_rec,
        "tau_ev": tau_ev,
        "tau_high_h0": tau_high_h0,
        "tau_high_a": tau_high_a,
        "t3_tau": t3_tau,
        "t_floor_tau": t_floor_tau,
        "q_val": q_val,
        "k_ent": k_ent,
        "n_valid": n_valid,
        "sparse_val": sparse_val,
        "select_cond": select_cond,
        "ratio_tau_ev_thA": ratio_tau_ev_thA,
        "comp": {
            "H0": (h0_ts, h0_sdel, h0_nal),
            "A": (a_ts, a_sdel, a_nal),
            "T3": (t3_ts, t3_sdel, t3_nal),
            "T_floor": (tf_ts, tf_sdel, tf_nal),
        },
        "D_H0_ts": d_h0_ts,
        "D_A_ts": d_a_ts,
        "W_direct_ts": w_direct_ts,
        "W_raw_ts": w_raw_ts,
        "W_raw_ev": w_raw_ev,
        "entity_U_valid_peak_test": te_dw["W"]["entity_U_valid_peak"],
        "entity_A_peak_test": te_dw["W"]["entity_A_peak"],
    }


def main() -> None:
    t_global = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cache_g2").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)

    # 0. Synthetic self-tests (abort immediately on any failure)
    st_res = run_stage6c_self_tests()
    print(f"[Stage 6C Synthetic Self-Test PASS] {st_res}", flush=True)

    # Load Stage 6B results_30.csv (read-only) for bit-exact verification & Section 1 reuse
    s6b_cells: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    with (S6B_ROOT / "results_30.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["row_type"] == "cell":
                s6b_cells[(row["track"], row["rule"], row["dataset"], int(row["seed"]))] = row

    # Load Stage 6B ranking_posthoc.csv macro & dataset means (read-only reuse for R4/R4_log note)
    s6b_posthoc_macro: list[dict[str, Any]] = []
    with (S6B_ROOT / "ranking_posthoc.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["row_type"] == "macro_6ds":
                s6b_posthoc_macro.append(row)

    # Load P3 results_30.csv & gt_funnel.csv for cross-check
    p3_res30: dict[tuple[str, int], dict[str, Any]] = {}
    with (P3_ROOT / "results_30.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p3_res30[(row["dataset"], int(row["seed"]))] = row

    p3_funnel: dict[tuple[str, int], dict[str, Any]] = {}
    with (P3_ROOT / "gt_funnel.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p3_funnel[(row["dataset"], int(row["seed"]))] = row

    det_ref = make_default_phase2b_detector()

    results_cell_rows: list[dict[str, Any]] = []
    calib_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    details: dict[str, Any] = {
        "synthetic_self_test": st_res,
        "section1_select_cells": [],
        "section1_totals_check": {},
        "clearscope_e3_subject_282354": [],
        "cadets_e3_s3_cid5_audit": {},
        "theia_e5_t_floor_audit": {},
        "clearscope_e5_g1_g2_audit": [],
        "g1_vs_g2_diff_cells": [],
        "sparse_val_standalone_delta": [],
        "s6b_r4_posthoc_macro_reused": s6b_posthoc_macro,
        "per_dataset_timing": {},
    }

    for ds in ALL_DATASETS:
        ds_t0 = perf_counter()
        cdir = P3_ROOT / "cache" / ds
        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
        eval_universe = int(gt_info["fused_test_active_universe_size"])
        n_gt_active = len(gt_nids)
        scen_sets = {
            Path(sn).stem: set(int(x) for x in sinfo["in_fused_test_nids"])
            for sn, sinfo in gt_info["scenarios"].items()
        }

        node_types = np.load(cdir / "node_types.npy")
        node_tids = np.load(cdir / "node_template_ids.npy")
        tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
        train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}
        gamma_lut = build_gamma_lut(node_types, node_tids, train_tpl_counts, beta=1.0)

        with np.load(cdir / "compact_val.npz") as va:
            val_src = va["src"].astype(np.int64, copy=False)
            val_dst = va["dst"].astype(np.int64, copy=False)
            val_t = va["t"].astype(np.int64, copy=False)
            val_rel = va["edge_type_index"].astype(np.int8, copy=False)

        with np.load(cdir / "compact_test.npz") as te:
            te_src = te["src"].astype(np.int64, copy=False)
            te_dst = te["dst"].astype(np.int64, copy=False)
            te_t = te["t"].astype(np.int64, copy=False)
            te_rel = te["edge_type_index"].astype(np.int8, copy=False)

        gt_arr = np.array(sorted(gt_nids), dtype=np.int64)
        gt_ev_mask = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
        dataset_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_mask)[0])])
        del gt_ev_mask

        # Precompute CLEARSCOPE_E3 subject 282354 first file interaction timestamps
        cs3_first_gt_file_ts: int | None = None
        cs3_first_any_file_ts: int | None = None
        if ds == "CLEARSCOPE_E3":
            subj_nid = 282354
            file_gt_arr = np.array(sorted(gt_nids - {subj_nid}), dtype=np.int64)
            m282 = (te_src == subj_nid) | (te_dst == subj_nid)
            t282 = te_t[m282]
            p282 = np.where(te_src[m282] == subj_nid, te_dst[m282], te_src[m282])
            cs3_first_gt_file_ts = int(t282[np.isin(p282, file_gt_arr)].min())
            cs3_first_any_file_ts = int(t282[node_types[p282] == 1].min())

        val_gu = gamma_lut[val_src]
        val_gv = gamma_lut[val_dst]
        val_sqrt_g = np.sqrt(val_gu * val_gv)

        meta_needed: set[int] = set(gt_nids)
        te5_seed_tfloor_records: list[dict[str, Any]] = []

        for seed in SEEDS:
            cell_t0 = perf_counter()
            rdir = P3_ROOT / "runs" / ds / f"seed_{seed}"
            met = json.loads((rdir / "eval/eval_metrics.json").read_text(encoding="utf-8"))
            cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
            fg = json.loads((rdir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
            cal = cal_mf["calibration"]
            sgs_e0 = fg["subgraphs_sorted_by_peak"]
            val_qual_sgs_e0 = cal["val_subgraphs"]
            r30_ref = p3_res30[(ds, seed)]
            fun_ref = p3_funnel[(ds, seed)]

            tau_ev_e0 = float(cal["tau_ev"])
            k_val = int(cal["tau_ev_meta"]["val_k_budget"])
            val_win1h_top2_h0 = float(cal["val_win1h_top2"])

            # Load VAL scores once
            val_sc32 = load_chunked_scores(rdir / "eval/val_scores")
            val_sc64 = val_sc32.astype(np.float64, copy=False)
            val_pos = val_sc64 > 0.0
            val_au = np.where(val_pos, val_sc64 * val_gu, val_sc64)
            val_av = np.where(val_pos, val_sc64 * val_gv, val_sc64)
            val_b = np.where(val_pos, val_sc64 * val_sqrt_g, val_sc64)

            p99_val_b = float(np.quantile(val_b, 0.99))
            tau_ev_chk, _ = det_ref._compute_val_threshold(val_b, val_t)
            assert abs(tau_ev_chk - tau_ev_e0) < 1e-12

            # G1 & G2 breakpoint detection
            g2_info = detect_egap_g2(val_b, tau_ev_e0, k_val, p99_val_b)
            tau_ev_g1 = float(g2_info["tau_ev_g1"])
            tau_ev_g2 = float(g2_info["tau_ev_g2"])

            q_e0 = min(p99_val_b, tau_ev_e0)
            q_g2 = min(p99_val_b, tau_ev_g2)
            q_scan = min(q_e0, q_g2)

            # Scan TEST scores ONCE -> extract b > q_scan (and keep te_sc32 only if G2 newly replays!)
            te_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
            te_n_ev = int(te_mf["num_events"])
            need_new_g2_replay = bool(g2_info["g2_applied"])  # ONLY CLEARSCOPE_E5 S1!
            need_g2_funnel = bool(g2_info["threshold_changed_vs_e0"])  # CLEARSCOPE_E5 S0..S4

            te_sc32_full = np.empty(te_n_ev, dtype=np.float32) if need_new_g2_replay else None

            pf_idx_parts: list[np.ndarray] = []
            pf_b_parts: list[np.ndarray] = []
            pf_au_parts: list[np.ndarray] = []
            pf_av_parts: list[np.ndarray] = []

            g2_s1_nodes: set[int] = set()
            g2_s2_nodes: set[int] = set()
            g2_n_cand_edges = 0

            for ch in te_mf["chunks"]:
                c0, c1 = int(ch["start"]), int(ch["end"])
                with np.load(rdir / "eval/test_scores" / ch["file"]) as z:
                    sc32_c = z["loss_type"]
                if te_sc32_full is not None:
                    te_sc32_full[c0:c1] = sc32_c
                sc64_c = sc32_c.astype(np.float64, copy=False)
                su = te_src[c0:c1]
                dv = te_dst[c0:c1]
                gu = gamma_lut[su]
                gv = gamma_lut[dv]
                pos = sc64_c > 0.0
                au_c = np.where(pos, sc64_c * gu, sc64_c)
                av_c = np.where(pos, sc64_c * gv, sc64_c)
                be_c = np.where(pos, sc64_c * np.sqrt(gu * gv), sc64_c)

                pm = be_c > q_scan
                if np.any(pm):
                    pi = np.flatnonzero(pm)
                    pf_idx_parts.append(pi + c0)
                    pf_b_parts.append(be_c[pi].copy())
                    pf_au_parts.append(au_c[pi].copy())
                    pf_av_parts.append(av_c[pi].copy())

                if need_g2_funnel:
                    cm2 = (be_c > tau_ev_g2) & (np.maximum(au_c, av_c) > tau_ev_g2)
                    if np.any(cm2):
                        ci2 = np.flatnonzero(cm2)
                        g2_n_cand_edges += int(ci2.size)
                        cu2 = su[ci2]
                        cv2 = dv[ci2]
                        g2_s1_nodes.update(cu2.tolist())
                        g2_s1_nodes.update(cv2.tolist())
                        g2_s2_nodes.update(cu2[au_c[ci2] > tau_ev_g2].tolist())
                        g2_s2_nodes.update(cv2[av_c[ci2] > tau_ev_g2].tolist())

            if pf_idx_parts:
                te_pf_idx = np.concatenate(pf_idx_parts)
                te_pf_b = np.concatenate(pf_b_parts)
                te_pf_au = np.concatenate(pf_au_parts)
                te_pf_av = np.concatenate(pf_av_parts)
            else:
                te_pf_idx = np.empty(0, dtype=np.int64)
                te_pf_b = np.empty(0, dtype=np.float64)
                te_pf_au = np.empty(0, dtype=np.float64)
                te_pf_av = np.empty(0, dtype=np.float64)
            del pf_idx_parts, pf_b_parts, pf_au_parts, pf_av_parts

            # --- Run Track E0 ---
            e0_run = calibrate_and_run_track(
                track_name="E0",
                tau_ev_source="E0",
                tau_ev=tau_ev_e0,
                val_src=val_src, val_dst=val_dst, val_t=val_t, val_rel=val_rel,
                val_b=val_b, val_au=val_au, val_av=val_av,
                val_qual_sgs=val_qual_sgs_e0, val_win1h_top2_h0=val_win1h_top2_h0,
                te_src=te_src, te_dst=te_dst, te_t=te_t, te_rel=te_rel,
                te_pf_idx=te_pf_idx, te_pf_b=te_pf_b, te_pf_au=te_pf_au, te_pf_av=te_pf_av,
                test_sgs=sgs_e0, node_tids=node_tids,
                p99_val_b=p99_val_b, k_val=k_val, g2_info=g2_info,
                gt_nids=gt_nids, scen_sets=scen_sets,
                eval_universe=eval_universe, n_gt_active=n_gt_active,
                dataset_first_gt_ts=dataset_first_gt_ts,
            )

            # --- Run Track G2 (reuse E0 if unchanged; reuse cache_egap if G1; replay G11_reset if G2 applied) ---
            g2_replay_elapsed = 0.0
            val_sgs_g2 = val_qual_sgs_e0
            test_sgs_g2 = sgs_e0
            g2_val_n_cand_edges = None

            if not g2_info["threshold_changed_vs_e0"]:
                g2_run = e0_run
            else:
                if g2_info["tau_ev_source"] == "G1":
                    cache_p = S6B_ROOT / "cache_egap" / f"{ds}_seed{seed}.json"
                    cached = json.loads(cache_p.read_text(encoding="utf-8"))
                    assert abs(float(cached["summary"]["tau_ev_gap"]) - tau_ev_g2) < 1e-5
                    assert int(cached["summary"]["egap_n_cand_edges"]) == g2_n_cand_edges
                    val_sgs_g2 = cached["val_subgraphs"]
                    test_sgs_g2 = cached["test_subgraphs"]
                    g2_val_n_cand_edges = int(cached["summary"]["egap_val_n_cand_edges"])
                else:
                    # G2 skip-1 newly applied (CLEARSCOPE_E5 S1)! Replay G11_reset native C!
                    t_rep0 = perf_counter()
                    assert te_sc32_full is not None
                    det_g = make_g11_detector()
                    val_res_g = det_g.run_stream(
                        src=val_src, dst=val_dst, t_ns=val_t, event_scores=val_sc64,
                        node_types=node_types, node_template_ids=node_tids,
                        train_tpl_counts=train_tpl_counts,
                        tau_ev=tau_ev_g2, tau_high=None,
                        batch_size=2048, flush_at_end=True, use_native_degree_tracker=True,
                    )
                    val_sgs_g2 = val_res_g["subgraphs"]
                    g2_val_n_cand_edges = int(val_res_g["n_candidate_edges"])
                    vcp_g2 = float(max(g["max_active_node_score"] for g in val_sgs_g2)) if val_sgs_g2 else None
                    th_h0_g2 = 1.05 * max(vcp_g2 if vcp_g2 is not None else 0.0, val_win1h_top2_h0)

                    te_sc64_g = te_sc32_full.astype(np.float64, copy=False)
                    te_res_g = det_g.run_stream(
                        src=te_src, dst=te_dst, t_ns=te_t, event_scores=te_sc64_g,
                        node_types=node_types, node_template_ids=node_tids,
                        train_tpl_counts=train_tpl_counts,
                        tau_ev=tau_ev_g2, tau_high=th_h0_g2,
                        batch_size=2048, flush_at_end=True, use_native_degree_tracker=True,
                    )
                    test_sgs_g2 = te_res_g["subgraphs"]
                    assert int(te_res_g["n_candidate_edges"]) == g2_n_cand_edges
                    g2_replay_elapsed = round(perf_counter() - t_rep0, 3)

                    (OUT_DIR / "cache_g2" / f"{ds}_seed{seed}.json").write_text(
                        json.dumps({
                            "summary": {
                                "dataset": ds,
                                "seed": seed,
                                "tau_ev_e0": round(tau_ev_e0, 6),
                                "tau_ev_g2": round(tau_ev_g2, 6),
                                "tau_ev_source": g2_info["tau_ev_source"],
                                "g2_best_i": g2_info["g2_best_i"],
                                "g2_max_ratio": round(g2_info["g2_max_ratio"], 6),
                                "g2_val_n_cand_edges": g2_val_n_cand_edges,
                                "g2_val_n_qual_sg": len(val_sgs_g2),
                                "g2_test_n_cand_edges": g2_n_cand_edges,
                                "g2_test_n_qual_sg": len(test_sgs_g2),
                                "replay_elapsed_sec": g2_replay_elapsed,
                            },
                            "val_subgraphs": val_sgs_g2,
                            "test_subgraphs": test_sgs_g2,
                        }, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    del te_sc32_full, te_sc64_g, val_res_g, te_res_g

                g2_run = calibrate_and_run_track(
                    track_name="G2",
                    tau_ev_source=g2_info["tau_ev_source"],
                    tau_ev=tau_ev_g2,
                    val_src=val_src, val_dst=val_dst, val_t=val_t, val_rel=val_rel,
                    val_b=val_b, val_au=val_au, val_av=val_av,
                    val_qual_sgs=val_sgs_g2, val_win1h_top2_h0=val_win1h_top2_h0,
                    te_src=te_src, te_dst=te_dst, te_t=te_t, te_rel=te_rel,
                    te_pf_idx=te_pf_idx, te_pf_b=te_pf_b, te_pf_au=te_pf_au, te_pf_av=te_pf_av,
                    test_sgs=test_sgs_g2, node_tids=node_tids,
                    p99_val_b=p99_val_b, k_val=k_val, g2_info=g2_info,
                    gt_nids=gt_nids, scen_sets=scen_sets,
                    eval_universe=eval_universe, n_gt_active=n_gt_active,
                    dataset_first_gt_ts=dataset_first_gt_ts,
                )

            del val_sc32, val_sc64, val_pos, val_au, val_av, val_b
            del te_pf_idx, te_pf_b, te_pf_au, te_pf_av

            # --- Calibration rows: E0, G2, and G1 (when G1 != G2, i.e., CLEARSCOPE_E5 S1) ---
            cal_e0 = {"dataset": ds, "seed": seed, **e0_run["calib"]}
            cal_g2 = {"dataset": ds, "seed": seed, **g2_run["calib"]}
            cal_g2["track"] = "G2"
            calib_rows.append(cal_e0)
            calib_rows.append(cal_g2)
            if g2_info["threshold_changed_vs_g1"]:
                cal_g1 = dict(cal_e0)
                cal_g1["track"] = "G1_diff_only"
                calib_rows.append(cal_g1)

            # --- Evaluate Reference Baselines (E0 H0, E0 Base = R3(T3)+D_A, E0 All = R3(T3)+D_A+W_joint_6b) ---
            h0_ts, h0_sdel, h0_nal = e0_run["comp"]["H0"]
            e0_t3_ts, e0_t3_sdel, e0_t3_nal = e0_run["comp"]["T3"]
            e0_da_ts = e0_run["D_A_ts"]

            mts_h0, msrc_h0, msdel_h0 = merge_alert_channels([("comp", h0_ts, h0_sdel)])
            h0_tp_set = set(mts_h0.keys()) & gt_nids
            h0_fp_set = set(mts_h0.keys()) - gt_nids
            h0_m_tmp = compute_metrics(len(h0_tp_set), len(h0_fp_set), eval_universe, n_gt_active)
            h0_mcc = h0_m_tmp["MCC"]
            h0_scen_det = {sn for sn, ss in scen_sets.items() if (h0_tp_set & ss)}

            mts_base, msrc_base, msdel_base = merge_alert_channels([
                ("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None),
            ])
            base_tp_set = set(mts_base.keys()) & gt_nids
            base_fp_set = set(mts_base.keys()) - gt_nids
            base_m_tmp = compute_metrics(len(base_tp_set), len(base_fp_set), eval_universe, n_gt_active)
            base_mcc = base_m_tmp["MCC"]
            base_scen_det = {sn for sn, ss in scen_sets.items() if (base_tp_set & ss)}

            # Bit-exact check vs Stage 6B results_30.csv!
            ref_6b_h0 = s6b_cells[("E0_formal", "H0", ds, seed)]
            ref_6b_base = s6b_cells[("E0_formal", "R3+D_A", ds, seed)]
            ref_6b_all = s6b_cells[("E0_formal", "R3+D_A+W_joint", ds, seed)]
            assert len(h0_tp_set) == int(ref_6b_h0["TP"]) and len(h0_fp_set) == int(ref_6b_h0["FP"])
            assert len(base_tp_set) == int(ref_6b_base["TP"]) and len(base_fp_set) == int(ref_6b_base["FP"])

            mts_all6b, msrc_all6b, msdel_all6b = merge_alert_channels([
                ("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None), ("W_joint", e0_run["W_raw_ts"]["W0"], None),
            ])
            assert len(set(mts_all6b.keys()) & gt_nids) == int(ref_6b_all["TP"]), f"{ds} S{seed} All TP mismatch vs 6B"
            assert len(set(mts_all6b.keys()) - gt_nids) == int(ref_6b_all["FP"]), f"{ds} S{seed} All FP mismatch vs 6B"

            def _eval_and_record(
                track: str, rname: str, strong_thr: str, weak_ch: str,
                chans: list[tuple[str, dict[int, int], dict[int, float] | None]],
                n_al_sg: int, elapsed_s: float, rss_mb: float,
            ) -> dict[str, Any]:
                mts, msrc, msdel = merge_alert_channels(chans)
                ev = eval_alerts_6c(
                    first_ts=mts, first_src=msrc, settle_delay_map=msdel,
                    gt_nids=gt_nids, scen_sets=scen_sets,
                    eval_universe=eval_universe, n_gt_active=n_gt_active,
                    base_tp_set=base_tp_set, base_fp_set=base_fp_set,
                    base_mcc=base_mcc, base_scen_det=base_scen_det,
                    h0_tp_set=h0_tp_set, h0_fp_set=h0_fp_set,
                    h0_mcc=h0_mcc, h0_scen_det=h0_scen_det,
                    dataset_first_gt_ts=dataset_first_gt_ts,
                )
                row_clean = {k: v for k, v in ev.items() if not k.startswith("_")}
                results_cell_rows.append({
                    "row_type": "cell",
                    "track": track,
                    "dataset": ds,
                    "seed": seed,
                    "best_epoch": int(met["best_epoch"]),
                    "rule": rname,
                    "strong_thresh": strong_thr,
                    "weak_channel": weak_ch,
                    "eval_universe": eval_universe,
                    "n_gt_active": n_gt_active,
                    "n_alert_sg": n_al_sg,
                    **row_clean,
                    "cell_elapsed_sec": elapsed_s,
                    "peak_rss_mib": rss_mb,
                })
                return ev

            cell_elapsed = round(perf_counter() - cell_t0, 3)
            cur_rss = peak_rss_mib()

            # Section 1 reused reference rows (E0_6B_ref)
            ev_h0 = _eval_and_record("E0_6B_ref", "H0", "H0", "None", [("comp", h0_ts, h0_sdel)], h0_nal, cell_elapsed, cur_rss)
            ev_base = _eval_and_record("E0_6B_ref", "Base", "T3", "None", [("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None)], e0_t3_nal, cell_elapsed, cur_rss)
            ev_all = _eval_and_record("E0_6B_ref", "All", "T3", "W_joint_6B", [("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None), ("W_joint", e0_run["W_raw_ts"]["W0"], None)], e0_t3_nal, cell_elapsed, cur_rss)

            sel_use_all = bool(e0_run["select_cond"])
            if sel_use_all:
                sel_chans = [("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None), ("W_joint", e0_run["W_raw_ts"]["W0"], None)]
            else:
                sel_chans = [("comp", e0_t3_ts, e0_t3_sdel), ("D_A", e0_da_ts, None)]
            ev_select = _eval_and_record("E0_6B_ref", "Select", "T3", "Select_6B_dev", sel_chans, e0_t3_nal, cell_elapsed, cur_rss)

            details["section1_select_cells"].append({
                "dataset": ds,
                "seed": seed,
                "tau_ev_e0": round(e0_run["tau_ev"], 6),
                "tau_high_A": round(e0_run["tau_high_a"], 6),
                "ratio_tau_ev_over_tau_high_A": round(e0_run["ratio_tau_ev_thA"], 6),
                "chosen_row": "All" if sel_use_all else "Base",
                "TP": ev_select["TP"],
                "FP": ev_select["FP"],
                "MCC": ev_select["MCC"],
                "n_scen": ev_select["n_scenarios_detected"],
                "delta_tp_vs_base": ev_select["delta_tp_vs_base"],
                "delta_fp_vs_base": ev_select["delta_fp_vs_base"],
                "delta_scen_vs_base": ev_select["delta_scen_vs_base"],
                "scenarios_gained_vs_base": ev_select["scenarios_gained_vs_base"],
            })
            delta_rows.append(make_delta_row(
                cmp_kind="Section1_Select_vs_Base", dataset=ds, seed=seed,
                track="E0_6B_ref", rule="Select", ref_label="E0_Base",
                cur_ev=ev_select, ref_ev=ev_base,
                extra={"ratio_tau_ev_over_tau_high_A": round(e0_run["ratio_tau_ev_thA"], 6), "chosen_row": "All" if sel_use_all else "Base"},
            ))

            # --- Evaluate all 20 main rules: 2 tracks (E0, G2) x 2 thresholds (T3, T_floor) x 5 weak choices ---
            ev_grid: dict[tuple[str, str, str], dict[str, Any]] = {}
            for tname, trun in (("E0", e0_run), ("G2", g2_run)):
                da_t = trun["D_A_ts"]
                for sthr in STRONG_THRS:
                    c_ts, c_sdel, c_nal = trun["comp"][sthr]
                    for wch in WEAK_CHOICES:
                        rname = rule_name_for(sthr, wch)
                        chans = [("comp", c_ts, c_sdel), ("D_A", da_t, None)]
                        if wch != "None":
                            chans.append((wch, trun["W_direct_ts"][wch], None))
                        ev_c = _eval_and_record(tname, rname, sthr, wch, chans, c_nal, cell_elapsed, cur_rss)
                        ev_grid[(tname, sthr, wch)] = ev_c

                        # Diffs vs E0 Base and vs E0 H0
                        delta_rows.append(make_delta_row(
                            cmp_kind="vs_E0_Base", dataset=ds, seed=seed,
                            track=tname, rule=rname, ref_label="E0_Base",
                            cur_ev=ev_c, ref_ev=ev_base,
                        ))
                        delta_rows.append(make_delta_row(
                            cmp_kind="vs_E0_H0", dataset=ds, seed=seed,
                            track=tname, rule=rname, ref_label="E0_H0",
                            cur_ev=ev_c, ref_ev=ev_h0,
                        ))

                    # Per-W net increment vs same-track same-strong-threshold base (no W)
                    strong_ev = ev_grid[(tname, sthr, "None")]
                    for wch in ("W0", "W_half", "W_ent", "W_select"):
                        rname = rule_name_for(sthr, wch)
                        delta_rows.append(make_delta_row(
                            cmp_kind="W_vs_same_strong_base", dataset=ds, seed=seed,
                            track=tname, rule=rname, ref_label=f"{tname}:{rule_name_for(sthr, 'None')}",
                            cur_ev=ev_grid[(tname, sthr, wch)], ref_ev=strong_ev,
                        ))

                # T_floor vs T3 (same track, same weak channel)
                for wch in WEAK_CHOICES:
                    delta_rows.append(make_delta_row(
                        cmp_kind="T_floor_vs_T3", dataset=ds, seed=seed,
                        track=tname, rule=rule_name_for("T_floor", wch),
                        ref_label=f"{tname}:{rule_name_for('T3', wch)}",
                        cur_ev=ev_grid[(tname, "T_floor", wch)],
                        ref_ev=ev_grid[(tname, "T3", wch)],
                    ))

                # Diagnostic track: without sparse VAL guard (for quantifying sparse VAL handling alone!)
                t3_ts_t, t3_sdel_t, t3_nal_t = trun["comp"]["T3"]
                for wvn in ("W0", "W_half", "W_ent"):
                    ch_ng = [("comp", t3_ts_t, t3_sdel_t), ("D_A", da_t, None), (f"{wvn}_no_guard", trun["W_raw_ts"][wvn], None)]
                    ev_ng = _eval_and_record(f"{tname}_sparse_val_diag", f"R3(T3)+D_A+{wvn}_no_sparse_guard", "T3", f"{wvn}_no_guard", ch_ng, t3_nal_t, 0.0, cur_rss)
                    if trun["sparse_val"]:
                        ev_gd = ev_grid[(tname, "T3", wvn)]
                        delta_rows.append(make_delta_row(
                            cmp_kind="sparse_val_guard_delta", dataset=ds, seed=seed,
                            track=tname, rule=rule_name_for("T3", wvn),
                            ref_label=f"{tname}:R3(T3)+D_A+{wvn}_no_sparse_guard",
                            cur_ev=ev_gd, ref_ev=ev_ng,
                            extra={"N_valid": trun["n_valid"], "k_ent": trun["k_ent"]},
                        ))
                        details["sparse_val_standalone_delta"].append({
                            "dataset": ds,
                            "seed": seed,
                            "track": tname,
                            "weak": wvn,
                            "N_valid": trun["n_valid"],
                            "k_ent": trun["k_ent"],
                            "no_guard_TP": ev_ng["TP"],
                            "no_guard_FP": ev_ng["FP"],
                            "no_guard_MCC": ev_ng["MCC"],
                            "no_guard_scen": ev_ng["n_scenarios_detected"],
                            "with_guard_TP": ev_gd["TP"],
                            "with_guard_FP": ev_gd["FP"],
                            "with_guard_MCC": ev_gd["MCC"],
                            "with_guard_scen": ev_gd["n_scenarios_detected"],
                            "delta_TP": ev_gd["TP"] - ev_ng["TP"],
                            "delta_FP": ev_gd["FP"] - ev_ng["FP"],
                            "delta_MCC": round(ev_gd["MCC"] - ev_ng["MCC"], 6),
                            "delta_scen": ev_gd["n_scenarios_detected"] - ev_ng["n_scenarios_detected"],
                        })

            # G1 vs G2 diff cell (CLEARSCOPE_E5 S1 only!)
            if g2_info["threshold_changed_vs_g1"]:
                diff_rules = {}
                for sthr in STRONG_THRS:
                    for wch in WEAK_CHOICES:
                        rname = rule_name_for(sthr, wch)
                        ev_g1_c = ev_grid[("E0", sthr, wch)]  # On S1, G1 == E0!
                        ev_g2_c = ev_grid[("G2", sthr, wch)]
                        diff_rules[rname] = {
                            "G1_TP": ev_g1_c["TP"], "G1_FP": ev_g1_c["FP"], "G1_MCC": ev_g1_c["MCC"], "G1_scen": ev_g1_c["n_scenarios_detected"],
                            "G2_TP": ev_g2_c["TP"], "G2_FP": ev_g2_c["FP"], "G2_MCC": ev_g2_c["MCC"], "G2_scen": ev_g2_c["n_scenarios_detected"],
                        }
                        delta_rows.append(make_delta_row(
                            cmp_kind="G2_vs_G1_diff_cell", dataset=ds, seed=seed,
                            track="G2", rule=rname, ref_label=f"G1:{rname}",
                            cur_ev=ev_g2_c, ref_ev=ev_g1_c,
                        ))
                details["g1_vs_g2_diff_cells"].append({
                    "dataset": ds,
                    "seed": seed,
                    "tau_ev_g1": round(tau_ev_g1, 6),
                    "tau_ev_g2": round(tau_ev_g2, 6),
                    "g2_best_i": g2_info["g2_best_i"],
                    "g2_b_i": round(g2_info["g2_b_i"], 6),
                    "g2_b_i_plus_2": round(g2_info["g2_b_i_plus_2"], 6),
                    "g2_max_ratio": round(g2_info["g2_max_ratio"], 6),
                    "rules": diff_rules,
                })

            # --- Spot-Check 1: CLEARSCOPE_E3 subject 282354 ---
            if ds == "CLEARSCOPE_E3":
                subj_nid = 282354
                assert cs3_first_gt_file_ts is not None and cs3_first_any_file_ts is not None
                subj_rec: dict[str, Any] = {
                    "seed": seed,
                    "tau_ev": round(e0_run["tau_ev"], 6),
                    "tau_high_A": round(e0_run["tau_high_a"], 6),
                    "h_W0": e0_run["calib"]["h_W0"],
                    "h_W_half": e0_run["calib"]["h_W_half"],
                    "h_W_ent": e0_run["calib"]["h_W_ent"],
                    "subj_test_A_peak": round(e0_run["entity_A_peak_test"].get(subj_nid, 0.0), 6),
                    "subj_test_U_valid_peak": round(e0_run["entity_U_valid_peak_test"].get(subj_nid, float("nan")), 6),
                    "first_gt_file_ts_ns": cs3_first_gt_file_ts,
                    "first_any_file_ts_ns": cs3_first_any_file_ts,
                    "variants": {},
                }
                for wch in ("W0", "W_half", "W_ent", "W_select"):
                    w_ts = e0_run["W_direct_ts"][wch]
                    hit = subj_nid in w_ts
                    ht = w_ts[subj_nid] if hit else None
                    subj_rec["variants"][wch] = {
                        "hit": hit,
                        "lost_subject": not hit,
                        "first_hit_ts_ns": ht,
                        "lead_vs_first_gt_file_sec": round((cs3_first_gt_file_ts - ht) / 1e9, 3) if ht is not None else None,
                        "lead_vs_first_any_file_sec": round((cs3_first_any_file_ts - ht) / 1e9, 3) if ht is not None else None,
                        "total_w_centers": len(w_ts),
                        "w_fp": len(set(w_ts.keys()) - gt_nids),
                    }
                details["clearscope_e3_subject_282354"].append(subj_rec)

            # --- Spot-Check 2: CADETS_E3 S3 cid=5 & T3 vs T_floor under E0+D_A+W_half ---
            if ds == "CADETS_E3" and seed == 3:
                cid5 = next(g for g in sgs_e0 if int(g["comp_id"]) == 5)
                cid5_act = set(int(w) for w in cid5["active_nodes"])
                cid5_gt = sorted(cid5_act & gt_nids)
                cid5_fp = sorted(cid5_act - gt_nids)
                cid5_sc = compute_component_scores(cid5)
                w0_s = set(e0_run["W_direct_ts"]["W0"].keys())
                wh_s = set(e0_run["W_direct_ts"]["W_half"].keys())
                we_s = set(e0_run["W_direct_ts"]["W_ent"].keys())
                da_s = set(e0_run["D_A_ts"].keys())
                ev_t3_wh = ev_grid[("E0", "T3", "W_half")]
                ev_tf_wh = ev_grid[("E0", "T_floor", "W_half")]
                ev_t3_we = ev_grid[("E0", "T3", "W_ent")]
                ev_tf_we = ev_grid[("E0", "T_floor", "W_ent")]
                meta_needed.update(cid5_gt)
                details["cadets_e3_s3_cid5_audit"] = {
                    "comp_id": 5,
                    "n_active": int(cid5["n_active_nodes"]),
                    "R3": round(cid5_sc["R3"], 6),
                    "T3": round(e0_run["t3_tau"], 6),
                    "half_tau_high_A": round(0.5 * e0_run["tau_high_a"], 6),
                    "T_floor": round(e0_run["t_floor_tau"], 6),
                    "cid5_gt_nids": cid5_gt,
                    "cid5_fp_count": len(cid5_fp),
                    "overlap_cid5_gt_with_W0": sorted(set(cid5_gt) & w0_s),
                    "overlap_cid5_gt_with_W_half": sorted(set(cid5_gt) & wh_s),
                    "overlap_cid5_gt_with_W_ent": sorted(set(cid5_gt) & we_s),
                    "overlap_cid5_gt_with_D_A": sorted(set(cid5_gt) & da_s),
                    "overlap_cid5_fp_with_W_half": len(set(cid5_fp) & wh_s),
                    "overlap_cid5_fp_with_W_ent": len(set(cid5_fp) & we_s),
                    "E0_T3_DA_W_half": {"TP": ev_t3_wh["TP"], "FP": ev_t3_wh["FP"], "MCC": ev_t3_wh["MCC"]},
                    "E0_Tfloor_DA_W_half": {"TP": ev_tf_wh["TP"], "FP": ev_tf_wh["FP"], "MCC": ev_tf_wh["MCC"]},
                    "E0_T3_DA_W_ent": {"TP": ev_t3_we["TP"], "FP": ev_t3_we["FP"], "MCC": ev_t3_we["MCC"]},
                    "E0_Tfloor_DA_W_ent": {"TP": ev_tf_we["TP"], "FP": ev_tf_we["FP"], "MCC": ev_tf_we["MCC"]},
                    "matches_expected_10_21_to_9_14": (
                        ev_t3_wh["TP"] == 10 and ev_t3_wh["FP"] == 21
                        and ev_tf_wh["TP"] == 9 and ev_tf_wh["FP"] == 14
                    ),
                }

            # --- Spot-Check 3: THEIA_E5 S2 4 GT & 5-seed T_floor FP reduction ---
            if ds == "THEIA_E5":
                rec_te5 = {
                    "seed": seed,
                    "T3": round(e0_run["t3_tau"], 6),
                    "half_tau_high_A": round(0.5 * e0_run["tau_high_a"], 6),
                    "T_floor": round(e0_run["t_floor_tau"], 6),
                    "by_weak": {},
                }
                for wch in WEAK_CHOICES:
                    e3 = ev_grid[("E0", "T3", wch)]
                    ef = ev_grid[("E0", "T_floor", wch)]
                    rec_te5["by_weak"][wch] = {
                        "T3_TP": e3["TP"], "T3_FP": e3["FP"], "T3_MCC": e3["MCC"],
                        "Tf_TP": ef["TP"], "Tf_FP": ef["FP"], "Tf_MCC": ef["MCC"],
                        "delta_TP": ef["TP"] - e3["TP"],
                        "delta_FP": ef["FP"] - e3["FP"],
                    }
                if seed == 2:
                    s2_t3_gt = sorted(ev_grid[("E0", "T3", "None")]["_tp_set"])
                    s2_tf_gt = sorted(ev_grid[("E0", "T_floor", "None")]["_tp_set"])
                    s2_gt_comp = next((g for g in sgs_e0 if set(int(w) for w in g["active_nodes"]) & gt_nids), None)
                    rec_te5["s2_t3_gt_nids"] = s2_t3_gt
                    rec_te5["s2_tf_gt_nids"] = s2_tf_gt
                    if s2_gt_comp is not None:
                        rec_te5["s2_gt_comp_id"] = int(s2_gt_comp["comp_id"])
                        rec_te5["s2_gt_comp_R3"] = round(compute_component_scores(s2_gt_comp)["R3"], 6)
                    meta_needed.update(s2_t3_gt)
                te5_seed_tfloor_records.append(rec_te5)

            # --- Spot-Check 4: CLEARSCOPE_E5 G1/G2 funnel & S4 core cluster ---
            if ds == "CLEARSCOPE_E5":
                e0_gt_sgs = [g for g in sgs_e0 if (set(int(w) for w in g["active_nodes"]) & gt_nids)]
                best_e0_core = max(e0_gt_sgs, key=lambda g: compute_component_scores(g)["R3"])
                core_gt_nids = sorted(set(int(w) for w in best_e0_core["active_nodes"]) & gt_nids)

                g2_s3_nodes = {int(w) for g in test_sgs_g2 for w in g["active_nodes"]}
                g2_core_sg = None
                for g in test_sgs_g2:
                    act_g = set(int(w) for w in g["active_nodes"])
                    if set(core_gt_nids).issubset(act_g):
                        sc_g = compute_component_scores(g)
                        g2_core_sg = {
                            "comp_id": int(g["comp_id"]),
                            "n_active": int(g["n_active_nodes"]),
                            "n_tpl": int(g["n_template_edges"]),
                            "n_gt": len(act_g & gt_nids),
                            "n_fp": len(act_g - gt_nids),
                            "P": round(sc_g["P"], 6),
                            "E": round(sc_g["E"], 6),
                            "M": round(sc_g["M"], 6),
                            "R3": round(sc_g["R3"], 6),
                            "alerted_by_H0_G2": bool(sc_g["P"] > g2_run["tau_high_h0"]),
                            "alerted_by_A_G2": bool(sc_g["P"] > g2_run["tau_high_a"]),
                            "alerted_by_R3_T3_G2": bool(sc_g["R3"] > g2_run["t3_tau"]),
                            "alerted_by_R3_Tfloor_G2": bool(sc_g["R3"] > g2_run["t_floor_tau"]),
                            "margin_R3_vs_T3_G2": round(sc_g["R3"] - g2_run["t3_tau"], 6),
                            "margin_P_vs_tau_high_A_G2": round(sc_g["P"] - g2_run["tau_high_a"], 6),
                        }
                        break

                e0_h0_tp = set(e0_run["comp"]["H0"][0].keys()) & gt_nids
                g2_h0_tp = set(g2_run["comp"]["H0"][0].keys()) & gt_nids
                e0_r3_tp = ev_grid[("E0", "T3", "None")]["_tp_set"]
                g2_r3_tp = ev_grid[("G2", "T3", "None")]["_tp_set"]
                g2_tf_tp = ev_grid[("G2", "T_floor", "None")]["_tp_set"]
                lost_h0_gt = sorted(e0_h0_tp - g2_h0_tp)
                lost_r3_gt = sorted(e0_r3_tp - g2_r3_tp)
                meta_needed.update(lost_h0_gt)
                meta_needed.update(lost_r3_gt)
                meta_needed.update(core_gt_nids)

                details["clearscope_e5_g1_g2_audit"].append({
                    "seed": seed,
                    "tau_ev_source": g2_info["tau_ev_source"],
                    "tau_ev_e0": round(tau_ev_e0, 6),
                    "tau_ev_g1": round(tau_ev_g1, 6),
                    "tau_ev_g2": round(tau_ev_g2, 6),
                    "g1_best_i": g2_info["g1"]["best_i"],
                    "g1_max_ratio": round(g2_info["g1"]["max_ratio"], 4),
                    "g2_best_i": g2_info["g2_best_i"],
                    "g2_b_i": round(g2_info["g2_b_i"], 6) if g2_info["g2_b_i"] is not None else None,
                    "g2_b_i_plus_2": round(g2_info["g2_b_i_plus_2"], 6) if g2_info["g2_b_i_plus_2"] is not None else None,
                    "g2_max_ratio": round(g2_info["g2_max_ratio"], 4) if g2_info["g2_max_ratio"] is not None else None,
                    "g2_geom_mid": round(g2_info["g2_geom_mid"], 6) if g2_info["g2_geom_mid"] is not None else None,
                    "b_21": round(g2_info["b_21"], 6),
                    "b_22": round(g2_info["b_22"], 6),
                    "b_23": round(g2_info["b_23"], 6),
                    "e0_n_cand_edges": int(r30_ref["n_cand_edges"]),
                    "g2_n_cand_edges": g2_n_cand_edges,
                    "e0_gt_stage1": int(fun_ref["gt_stage1_cand_ep"]),
                    "g2_gt_stage1": len(g2_s1_nodes & gt_nids),
                    "e0_gt_stage2": int(fun_ref["gt_stage2_self_attr"]),
                    "g2_gt_stage2": len(g2_s2_nodes & gt_nids),
                    "e0_gt_stage3": int(fun_ref["gt_stage3_qual_comp"]),
                    "g2_gt_stage3": len(g2_s3_nodes & gt_nids),
                    "e0_n_qual_sg": len(sgs_e0),
                    "g2_n_qual_sg": len(test_sgs_g2),
                    "g2_val_n_cand_edges": g2_val_n_cand_edges,
                    "g2_val_n_qual_sg": len(val_sgs_g2),
                    "e0_H0_TP_FP": f"{len(e0_h0_tp)}/{len(set(e0_run['comp']['H0'][0].keys()) - gt_nids)}",
                    "g2_H0_TP_FP": f"{len(g2_h0_tp)}/{len(set(g2_run['comp']['H0'][0].keys()) - gt_nids)}",
                    "e0_R3_T3_DA_TP_FP": f"{ev_grid[('E0','T3','None')]['TP']}/{ev_grid[('E0','T3','None')]['FP']}",
                    "g2_R3_T3_DA_TP_FP": f"{ev_grid[('G2','T3','None')]['TP']}/{ev_grid[('G2','T3','None')]['FP']}",
                    "g2_R3_Tfloor_DA_TP_FP": f"{ev_grid[('G2','T_floor','None')]['TP']}/{ev_grid[('G2','T_floor','None')]['FP']}",
                    "g2_T3": round(g2_run["t3_tau"], 6),
                    "g2_T_floor": round(g2_run["t_floor_tau"], 6),
                    "g2_tau_high_A": round(g2_run["tau_high_a"], 6),
                    "g2_D_A_TP_FP": f"{len(set(g2_run['D_A_ts'].keys()) & gt_nids)}/{len(set(g2_run['D_A_ts'].keys()) - gt_nids)}",
                    "lost_H0_gt_nids": lost_h0_gt,
                    "lost_R3_T3_DA_gt_nids": lost_r3_gt,
                    "core_gt_nids": core_gt_nids,
                    "core_cluster_g2": g2_core_sg,
                    "g2_replay_elapsed_sec": g2_replay_elapsed,
                })

            print(
                f"  [6C {ds} S{seed}] {perf_counter()-cell_t0:.2f}s | "
                f"Base={ev_base['TP']}/{ev_base['FP']}({ev_base['MCC']:.4f}) | "
                f"E0_T3+Wh={ev_grid[('E0','T3','W_half')]['TP']}/{ev_grid[('E0','T3','W_half')]['FP']}({ev_grid[('E0','T3','W_half')]['MCC']:.4f}) | "
                f"E0_Tf+Wh={ev_grid[('E0','T_floor','W_half')]['TP']}/{ev_grid[('E0','T_floor','W_half')]['FP']}({ev_grid[('E0','T_floor','W_half')]['MCC']:.4f}) | "
                f"G2_Tf+Wh={ev_grid[('G2','T_floor','W_half')]['TP']}/{ev_grid[('G2','T_floor','W_half')]['FP']}({ev_grid[('G2','T_floor','W_half')]['MCC']:.4f}) | "
                f"E0_Tf+We={ev_grid[('E0','T_floor','W_ent')]['TP']}/{ev_grid[('E0','T_floor','W_ent')]['FP']}({ev_grid[('E0','T_floor','W_ent')]['MCC']:.4f}) | "
                f"rss={peak_rss_mib():.0f}MiB",
                flush=True,
            )

            del e0_run, g2_run
            gc.collect()

        # Enrich spot-check node identities using nodes_meta.tsv.gz once per dataset
        meta_map = load_nodes_meta_subset(cdir / "nodes_meta.tsv.gz", meta_needed)
        if ds == "CADETS_E3" and details["cadets_e3_s3_cid5_audit"]:
            aud = details["cadets_e3_s3_cid5_audit"]
            aud["cid5_gt_entities"] = [
                {"nid": w, **meta_map.get(w, {})} for w in aud["cid5_gt_nids"]
            ]
        if ds == "THEIA_E5":
            s2_rec = next(r for r in te5_seed_tfloor_records if r["seed"] == 2)
            s2_gt_ents = [{"nid": w, **meta_map.get(w, {})} for w in s2_rec["s2_t3_gt_nids"]]
            sum_dfp_by_weak = {
                wch: sum(r["by_weak"][wch]["delta_FP"] for r in te5_seed_tfloor_records)
                for wch in WEAK_CHOICES
            }
            sum_dtp_by_weak = {
                wch: sum(r["by_weak"][wch]["delta_TP"] for r in te5_seed_tfloor_records)
                for wch in WEAK_CHOICES
            }
            details["theia_e5_t_floor_audit"] = {
                "per_seed": te5_seed_tfloor_records,
                "s2_gt_entities": s2_gt_ents,
                "five_seed_net_delta_FP_by_weak": sum_dfp_by_weak,
                "five_seed_net_delta_TP_by_weak": sum_dtp_by_weak,
            }
        if ds == "CLEARSCOPE_E5":
            for rec in details["clearscope_e5_g1_g2_audit"]:
                rec["lost_H0_gt_entities"] = [
                    {"nid": w, **meta_map.get(w, {})} for w in rec["lost_H0_gt_nids"]
                ]
                rec["lost_R3_T3_DA_gt_entities"] = [
                    {"nid": w, **meta_map.get(w, {})} for w in rec["lost_R3_T3_DA_gt_nids"]
                ]
                rec["core_gt_entities"] = [
                    {"nid": w, **meta_map.get(w, {})} for w in rec["core_gt_nids"]
                ]

        details["per_dataset_timing"][ds] = {
            "elapsed_sec": round(perf_counter() - ds_t0, 2),
            "peak_rss_mib": peak_rss_mib(),
        }
        del val_src, val_dst, val_t, val_rel, te_src, te_dst, te_t, te_rel, val_gu, val_gv, val_sqrt_g
        gc.collect()

    # =========================================================================
    # Aggregations: dataset_mean_std, macro_6ds, macro_5ds_no_cadets_e3
    # =========================================================================
    by_tr_ds: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    track_rule_order: list[tuple[str, str, str, str]] = []
    seen_tr: set[tuple[str, str]] = set()
    for r in results_cell_rows:
        k = (r["track"], r["rule"])
        if k not in seen_tr:
            seen_tr.add(k)
            track_rule_order.append((r["track"], r["rule"], r["strong_thresh"], r["weak_channel"]))
        by_tr_ds[(r["track"], r["rule"], r["dataset"])].append(r)

    # Verify Section 1 exact totals
    def _sec1_check(rname: str) -> dict[str, Any]:
        cells_r = [r for ds in ALL_DATASETS for r in by_tr_ds[("E0_6B_ref", rname, ds)]]
        ds_mccs = [float(np.mean([r["MCC"] for r in by_tr_ds[("E0_6B_ref", rname, ds)]])) for ds in ALL_DATASETS]
        return {
            "sum_TP": sum(int(r["TP"]) for r in cells_r),
            "sum_FP": sum(int(r["FP"]) for r in cells_r),
            "sum_scen": sum(int(r["n_scenarios_detected"]) for r in cells_r),
            "macro_6ds_MCC": round(float(np.mean(ds_mccs)), 6),
        }

    s1_base = _sec1_check("Base")
    s1_all = _sec1_check("All")
    s1_sel = _sec1_check("Select")
    details["section1_totals_check"] = {"Base": s1_base, "All": s1_all, "Select": s1_sel}
    assert s1_base == {"sum_TP": 150, "sum_FP": 1120, "sum_scen": 27, "macro_6ds_MCC": 0.074352}, f"Base mismatch: {s1_base}"
    assert s1_all == {"sum_TP": 284, "sum_FP": 77974, "sum_scen": 60, "macro_6ds_MCC": 0.068767}, f"All mismatch: {s1_all}"
    assert s1_sel == {"sum_TP": 191, "sum_FP": 1183, "sum_scen": 41, "macro_6ds_MCC": 0.107462}, f"Select mismatch: {s1_sel}"
    assert details["cadets_e3_s3_cid5_audit"]["matches_expected_10_21_to_9_14"], (
        f"CADETS_E3 S3 T3->T_floor check failed: {details['cadets_e3_s3_cid5_audit']}"
    )
    print(f"[Section 1 & Spot-Checks PASS] Base={s1_base} All={s1_all} Select={s1_sel}", flush=True)

    agg_rows: list[dict[str, Any]] = []
    macro_summary_json: list[dict[str, Any]] = []

    for track, rule, sthr, wch in track_rule_order:
        ds_stats: dict[str, dict[str, Any]] = {}
        for ds in ALL_DATASETS:
            rows_d = by_tr_ds[(track, rule, ds)]
            tp_m, tp_s = sample_mean_std([r["TP"] for r in rows_d])
            fp_m, fp_s = sample_mean_std([r["FP"] for r in rows_d])
            pr_m, pr_s = sample_mean_std([r["Precision"] for r in rows_d])
            rc_m, rc_s = sample_mean_std([r["Recall"] for r in rows_d])
            f1_m, f1_s = sample_mean_std([r["F1"] for r in rows_d])
            mcc_m, mcc_s = sample_mean_std([r["MCC"] for r in rows_d])

            wb = sum(1 for r in rows_d if r["delta_mcc_vs_base"] > 1e-12)
            lb = sum(1 for r in rows_d if r["delta_mcc_vs_base"] < -1e-12)
            tb = 5 - wb - lb

            wh = sum(1 for r in rows_d if r["delta_mcc_vs_h0"] > 1e-12)
            lh = sum(1 for r in rows_d if r["delta_mcc_vs_h0"] < -1e-12)
            th = 5 - wh - lh

            z_cnt = sum(1 for r in rows_d if r["zero_alert"])
            fp9_cnt = sum(1 for r in rows_d if r["fp_le_9"])
            tp_fp9_cnt = sum(1 for r in rows_d if r["tp_gt0_fp_le_9"])

            ds_stats[ds] = {
                "tp_m": tp_m, "fp_m": fp_m, "pr_m": pr_m, "rc_m": rc_m, "f1_m": f1_m, "mcc_m": mcc_m, "mcc_s": mcc_s,
                "sum_tp": sum(int(r["TP"]) for r in rows_d),
                "sum_fp": sum(int(r["FP"]) for r in rows_d),
                "dtp_base": sum(int(r["delta_tp_vs_base"]) for r in rows_d),
                "dfp_base": sum(int(r["delta_fp_vs_base"]) for r in rows_d),
                "dtp_h0": sum(int(r["delta_tp_vs_h0"]) for r in rows_d),
                "dfp_h0": sum(int(r["delta_fp_vs_h0"]) for r in rows_d),
                "scen_det": sum(int(r["n_scenarios_detected"]) for r in rows_d),
                "scen_tot": sum(int(r["n_scenarios_total"]) for r in rows_d),
                "dscen_base": sum(int(r["delta_scen_vs_base"]) for r in rows_d),
                "wb": wb, "tb": tb, "lb": lb,
                "wh": wh, "th": th, "lh": lh,
                "zero": z_cnt, "fp9": fp9_cnt, "tp_fp9": tp_fp9_cnt,
            }

            agg_rows.append({
                "row_type": "dataset_mean_std",
                "track": track,
                "dataset": ds,
                "seed": f"W/T/L_vs_Base={wb}/{tb}/{lb}",
                "best_epoch": "",
                "rule": rule,
                "strong_thresh": sthr,
                "weak_channel": wch,
                "eval_universe": rows_d[0]["eval_universe"],
                "n_gt_active": rows_d[0]["n_gt_active"],
                "n_alert_sg": round(float(np.mean([r["n_alert_sg"] for r in rows_d])), 2),
                "TP": f"{tp_m:.2f} ± {tp_s:.2f}",
                "FP": f"{fp_m:.2f} ± {fp_s:.2f}",
                "FN": "",
                "TN": "",
                "Precision": f"{pr_m:.4f} ± {pr_s:.4f}",
                "Recall": f"{rc_m:.4f} ± {rc_s:.4f}",
                "F1": f"{f1_m:.4f} ± {f1_s:.4f}",
                "MCC": f"{mcc_m:.4f} ± {mcc_s:.4f}",
                "precision_defined": sum(1 for r in rows_d if r["precision_defined"]),
                "mcc_defined": sum(1 for r in rows_d if r["mcc_defined"]),
                "zero_alert": z_cnt,
                "fp_le_9": fp9_cnt,
                "tp_gt0_fp_le_9": tp_fp9_cnt,
                "delta_tp_vs_base": ds_stats[ds]["dtp_base"],
                "delta_fp_vs_base": ds_stats[ds]["dfp_base"],
                "delta_mcc_vs_base": round(float(np.mean([r["delta_mcc_vs_base"] for r in rows_d])), 6),
                "delta_tp_vs_h0": ds_stats[ds]["dtp_h0"],
                "delta_fp_vs_h0": ds_stats[ds]["dfp_h0"],
                "delta_mcc_vs_h0": round(float(np.mean([r["delta_mcc_vs_h0"] for r in rows_d])), 6),
                "n_scenarios_total": ds_stats[ds]["scen_tot"],
                "n_scenarios_detected": ds_stats[ds]["scen_det"],
                "scenarios_detected": f"{ds_stats[ds]['scen_det']}/{ds_stats[ds]['scen_tot']}",
                "delta_scen_vs_base": ds_stats[ds]["dscen_base"],
                "scenarios_gained_vs_base": "",
                "scenarios_lost_vs_base": "",
                "scenarios_gained_vs_h0": "",
                "scenarios_lost_vs_h0": "",
                "first_alert_ts_ns": "",
                "first_tp_alert_ts_ns": "",
                "first_tp_source": "",
                "first_hit_delay_sec": "",
                "first_hit_settlement_delay_sec": "",
                "cell_elapsed_sec": "",
                "peak_rss_mib": "",
            })

        def _build_macro(row_type: str, ds_label: str, ds_subset: tuple[str, ...]) -> dict[str, Any]:
            m_mcc, s_mcc = sample_mean_std([ds_stats[d]["mcc_m"] for d in ds_subset])
            m_tp, s_tp = sample_mean_std([ds_stats[d]["tp_m"] for d in ds_subset])
            m_fp, s_fp = sample_mean_std([ds_stats[d]["fp_m"] for d in ds_subset])
            m_pr, s_pr = sample_mean_std([ds_stats[d]["pr_m"] for d in ds_subset])
            m_rc, s_rc = sample_mean_std([ds_stats[d]["rc_m"] for d in ds_subset])
            m_f1, s_f1 = sample_mean_std([ds_stats[d]["f1_m"] for d in ds_subset])

            sub_cells = [r for d in ds_subset for r in by_tr_ds[(track, rule, d)]]
            sum_tp = sum(ds_stats[d]["sum_tp"] for d in ds_subset)
            sum_fp = sum(ds_stats[d]["sum_fp"] for d in ds_subset)
            dtp_b = sum(ds_stats[d]["dtp_base"] for d in ds_subset)
            dfp_b = sum(ds_stats[d]["dfp_base"] for d in ds_subset)
            dtp_h = sum(ds_stats[d]["dtp_h0"] for d in ds_subset)
            dfp_h = sum(ds_stats[d]["dfp_h0"] for d in ds_subset)
            sc_det = sum(ds_stats[d]["scen_det"] for d in ds_subset)
            sc_tot = sum(ds_stats[d]["scen_tot"] for d in ds_subset)
            dsc_b = sum(ds_stats[d]["dscen_base"] for d in ds_subset)
            wb = sum(ds_stats[d]["wb"] for d in ds_subset)
            tb = sum(ds_stats[d]["tb"] for d in ds_subset)
            lb = sum(ds_stats[d]["lb"] for d in ds_subset)
            wh = sum(ds_stats[d]["wh"] for d in ds_subset)
            th = sum(ds_stats[d]["th"] for d in ds_subset)
            lh = sum(ds_stats[d]["lh"] for d in ds_subset)
            z_c = sum(ds_stats[d]["zero"] for d in ds_subset)
            fp9_c = sum(ds_stats[d]["fp9"] for d in ds_subset)
            tp_fp9_c = sum(ds_stats[d]["tp_fp9"] for d in ds_subset)

            dmcc_b = round(float(np.mean([float(np.mean([r["delta_mcc_vs_base"] for r in by_tr_ds[(track, rule, d)]])) for d in ds_subset])), 6)
            dmcc_h = round(float(np.mean([float(np.mean([r["delta_mcc_vs_h0"] for r in by_tr_ds[(track, rule, d)]])) for d in ds_subset])), 6)

            hit_dels = [float(r["first_hit_delay_sec"]) for r in sub_cells if r["first_hit_delay_sec"] != ""]
            sdel_dels = [float(r["first_hit_settlement_delay_sec"]) for r in sub_cells if r["first_hit_settlement_delay_sec"] != ""]
            med_hit = round(float(np.median(hit_dels)), 3) if hit_dels else ""
            mean_sdel = round(float(np.mean(sdel_dels)), 3) if sdel_dels else ""

            row = {
                "row_type": row_type,
                "track": track,
                "dataset": ds_label,
                "seed": f"W/T/L_vs_Base={wb}/{tb}/{lb}",
                "best_epoch": "",
                "rule": rule,
                "strong_thresh": sthr,
                "weak_channel": wch,
                "eval_universe": "",
                "n_gt_active": "",
                "n_alert_sg": "",
                "TP": f"{sum_tp} (macro {m_tp:.2f}±{s_tp:.2f})",
                "FP": f"{sum_fp} (macro {m_fp:.2f}±{s_fp:.2f})",
                "FN": "",
                "TN": "",
                "Precision": f"{m_pr:.4f} ± {s_pr:.4f}",
                "Recall": f"{m_rc:.4f} ± {s_rc:.4f}",
                "F1": f"{m_f1:.4f} ± {s_f1:.4f}",
                "MCC": f"{m_mcc:.6f} ± {s_mcc:.6f}",
                "precision_defined": len(sub_cells) - z_c,
                "mcc_defined": len(sub_cells) - z_c,
                "zero_alert": z_c,
                "fp_le_9": fp9_c,
                "tp_gt0_fp_le_9": tp_fp9_c,
                "delta_tp_vs_base": dtp_b,
                "delta_fp_vs_base": dfp_b,
                "delta_mcc_vs_base": dmcc_b,
                "delta_tp_vs_h0": dtp_h,
                "delta_fp_vs_h0": dfp_h,
                "delta_mcc_vs_h0": dmcc_h,
                "n_scenarios_total": sc_tot,
                "n_scenarios_detected": sc_det,
                "scenarios_detected": f"{sc_det}/{sc_tot}",
                "delta_scen_vs_base": dsc_b,
                "scenarios_gained_vs_base": "",
                "scenarios_lost_vs_base": "",
                "scenarios_gained_vs_h0": "",
                "scenarios_lost_vs_h0": "",
                "first_alert_ts_ns": "",
                "first_tp_alert_ts_ns": "",
                "first_tp_source": "",
                "first_hit_delay_sec": med_hit,
                "first_hit_settlement_delay_sec": mean_sdel,
                "cell_elapsed_sec": "",
                "peak_rss_mib": "",
            }
            agg_rows.append(row)
            return {
                "macro_mcc": m_mcc, "macro_mcc_std": s_mcc,
                "macro_prec": m_pr, "macro_rec": m_rc, "macro_f1": m_f1,
                "sum_tp": sum_tp, "sum_fp": sum_fp,
                "dtp_vs_base": dtp_b, "dfp_vs_base": dfp_b, "dmcc_vs_base": dmcc_b,
                "scen_det": sc_det, "scen_tot": sc_tot, "dscen_vs_base": dsc_b,
                "wtl_vs_base": f"{wb}/{tb}/{lb}", "wtl_vs_h0": f"{wh}/{th}/{lh}",
                "zero_alert": z_c, "fp_le_9": fp9_c, "tp_gt0_fp_le_9": tp_fp9_c,
                "both_tp_up_fp_down_vs_base": bool((dtp_b > 0) and (dfp_b < 0)),
                "med_hit_delay": med_hit, "mean_settle_delay": mean_sdel,
            }

        m6 = _build_macro("macro_6ds", "MACRO_6DS", ALL_DATASETS)
        m5 = _build_macro("macro_5ds_no_cadets_e3", "MACRO_5DS_NO_CADETS_E3", DS_NO_CADETS_E3)
        macro_summary_json.append({
            "track": track,
            "rule": rule,
            "strong_thresh": sthr,
            "weak_channel": wch,
            "macro_6ds": m6,
            "macro_5ds_no_cadets_e3": m5,
            "per_ds_mcc": {d: round(ds_stats[d]["mcc_m"], 6) for d in ALL_DATASETS},
            "per_ds_tp_fp": {d: f"{ds_stats[d]['sum_tp']}/{ds_stats[d]['sum_fp']}" for d in ALL_DATASETS},
        })

    # Write CSV deliverables
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT_DIR / "results_30.csv", results_cell_rows + agg_rows)
    _write_csv(OUT_DIR / "calibration.csv", calib_rows)
    _write_csv(OUT_DIR / "alert_delta.csv", delta_rows)

    total_elapsed = round(perf_counter() - t_global, 2)
    final_rss = peak_rss_mib()
    details["macro_summary"] = macro_summary_json
    details["total_elapsed_sec"] = total_elapsed
    details["peak_rss_mib"] = final_rss
    (OUT_DIR / "stage6c_details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[STAGE 6C ALL 30 CELLS DONE] elapsed={total_elapsed}s peak_rss={final_rss} MiB", flush=True)


if __name__ == "__main__":
    main()
