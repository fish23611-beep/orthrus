#!/usr/bin/env python3
"""Compile Round 2B Deliverables (3 Files Only):
  1. r2b_cells.csv    (12 configs x 30 cells = 360 unique rows; Precision='NA' when 0 alerts)
  2. r2b_summary.csv  (all_6ds, excl_CLEARSCOPE_E3_5ds, excl_THEIA_E3_5ds, and 6 per-dataset tables)
  3. R2B_REPORT_ZH.md (12-config main table, 2x2 Gamma & 2x2 D1 interaction tables, component audits, B vs Singleton-only)
Plus strict validation ensuring 360 complete rows, zero NaN, zero PENDING.
"""
from __future__ import annotations

from collections import Counter
import csv
import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

BASE_P1 = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1")
R2A_ROOT = BASE_P1 / "20261222_p1_round2a_m1b_d1"
ABL_ROOT = BASE_P1 / "20261222_p1_cpu_ablation"
R2B_ROOT = BASE_P1 / "20261222_p1_round2b_backend"
R2B_CKPTS = R2B_ROOT / "checkpoints"
R2A_CKPTS = R2A_ROOT / "checkpoints"

DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
DS_NO_CS3: tuple[str, ...] = ("THEIA_E3", "CADETS_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
DS_NO_TH3: tuple[str, ...] = ("CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

CONFIGS_12: tuple[str, ...] = (
    "Full B/H",
    "w/o Edge Gamma",
    "w/o Node Gamma",
    "w/o Both Gamma",
    "w/o M1b",
    "w/o V1",
    "w/o Tier-2",
    "w/o Direct-D1",
    "w/o Prop-D1 (P1/H)",
    "w/o Both D1 (P0/H)",
    "B/H-no-floor",
    "Singleton-only",
)
CONFIG_GROUP_MAP: dict[str, str] = {
    "Full B/H": "main_reused",
    "w/o Edge Gamma": "A_gamma_2x2",
    "w/o Node Gamma": "A_gamma_2x2",
    "w/o Both Gamma": "A_gamma_2x2",
    "w/o M1b": "B_core_ablation",
    "w/o V1": "B_core_ablation",
    "w/o Tier-2": "B_core_ablation",
    "w/o Direct-D1": "B_d1_2x2",
    "w/o Prop-D1 (P1/H)": "B_d1_2x2_reused",
    "w/o Both D1 (P0/H)": "B_d1_2x2_reused",
    "B/H-no-floor": "C_cal_and_soft",
    "Singleton-only": "C_cal_and_soft",
}
NEW_CONFIGS_9: tuple[str, ...] = (
    "w/o Edge Gamma",
    "w/o Node Gamma",
    "w/o Both Gamma",
    "w/o M1b",
    "w/o V1",
    "w/o Tier-2",
    "w/o Direct-D1",
    "B/H-no-floor",
    "Singleton-only",
)

CELL_FIELDS: list[str] = [
    "config",
    "group",
    "dataset",
    "seed",
    "reused_from",
    "eval_universe",
    "n_gt_active",
    "covered_eval_nodes",
    "uuid_coverage_rate",
    "TP",
    "FP",
    "FN",
    "TN",
    "alerts_in_eval",
    "alerts_outside_eval",
    "all_zero_pred",
    "zero_tp_run",
    "subj_TP",
    "subj_FP",
    "file_TP",
    "file_FP",
    "net_TP",
    "net_FP",
    "t1_TP",
    "t1_FP",
    "t2_TP",
    "t2_FP",
    "Precision",
    "Recall",
    "F1",
    "MCC",
    "adp_pidsmaker",
    "adp_tie_safe",
    "ap_full",
    "oracle_mcc",
    "adp_online_queue_q0",
    "adp_online_queue_q1",
    "n_scenarios_detected",
    "n_scenarios_total",
    "scenarios_detected",
    "thr",
    "tau",
    "tw",
    "oof_exceed_comb_pool",
    "oof_exceed_co_pool",
    "oof_exceed_si_pool",
    "max_co_test",
    "max_si_test",
    "n_candidates_corrob",
    "alerts_sha256",
    "cell_wall_s",
    "peak_rss_mib",
]


def _read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _atomic_write_text(p: Path, txt: str) -> None:
    tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, p)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size >= 2 else 0.0


def _fmt_prec(tp: int, fp: int) -> str:
    if (tp + fp) == 0:
        return "NA"
    return f"{tp / float(tp + fp):.6f}"


def _fmt_f6(v: float) -> str:
    assert math.isfinite(v), f"Non-finite float: {v}"
    return f"{v:.6f}"


def _load_all_data() -> tuple[
    dict[str, dict[tuple[str, int], dict[str, Any]]],
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], dict[str, Any]],
]:
    r2a_df = pd.read_csv(R2A_ROOT / "r2a_cells.csv", keep_default_na=False)
    opt_df = pd.read_csv(ABL_ROOT / "opt_cells.csv", keep_default_na=False)

    r2b_ckpts: dict[tuple[str, int], dict[str, Any]] = {}
    r2a_ckpts: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in DS_ORDER:
        for s in SEEDS_5:
            p_b = R2B_CKPTS / f"{ds}_s{s}.json"
            assert p_b.exists(), f"Missing R2B checkpoint: {p_b}"
            r2b_ckpts[(ds, s)] = _read_json(p_b)
            p_a = R2A_CKPTS / f"{ds}_s{s}.json"
            assert p_a.exists(), f"Missing R2A checkpoint: {p_a}"
            r2a_ckpts[(ds, s)] = _read_json(p_a)

    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]] = {c: {} for c in CONFIGS_12}

    def _norm_row(raw: dict[str, Any], cfg_name: str, reused_tag: str) -> dict[str, Any]:
        tp = int(raw["TP"])
        fp = int(raw["FP"])
        sc_det_s = str(raw["scenarios_detected"]).strip()
        if not sc_det_s:
            sc_det_s = "NONE"
        out = {
            "config": cfg_name,
            "group": CONFIG_GROUP_MAP[cfg_name],
            "dataset": str(raw["dataset"]),
            "seed": int(raw["seed"]),
            "reused_from": reused_tag,
            "eval_universe": int(raw["eval_universe"]),
            "n_gt_active": int(raw["n_gt_active"]),
            "covered_eval_nodes": int(raw["covered_eval_nodes"]),
            "uuid_coverage_rate": _fmt_f6(float(raw["uuid_coverage_rate"])),
            "TP": tp,
            "FP": fp,
            "FN": int(raw["FN"]),
            "TN": int(raw["TN"]),
            "alerts_in_eval": int(raw["alerts_in_eval"]),
            "alerts_outside_eval": int(raw["alerts_outside_eval"]),
            "all_zero_pred": int(raw["all_zero_pred"]),
            "zero_tp_run": int(raw["zero_tp_run"]),
            "subj_TP": int(raw["subj_TP"]),
            "subj_FP": int(raw["subj_FP"]),
            "file_TP": int(raw["file_TP"]),
            "file_FP": int(raw["file_FP"]),
            "net_TP": int(raw["net_TP"]),
            "net_FP": int(raw["net_FP"]),
            "t1_TP": int(raw["t1_TP"]),
            "t1_FP": int(raw["t1_FP"]),
            "t2_TP": int(raw["t2_TP"]),
            "t2_FP": int(raw["t2_FP"]),
            "Precision": _fmt_prec(tp, fp),
            "Recall": _fmt_f6(float(raw["Recall"])),
            "F1": _fmt_f6(float(raw["F1"])),
            "MCC": _fmt_f6(float(raw["MCC"])),
            "adp_pidsmaker": _fmt_f6(float(raw["adp_pidsmaker"])),
            "adp_tie_safe": _fmt_f6(float(raw["adp_tie_safe"])),
            "ap_full": _fmt_f6(float(raw["ap_full"])),
            "oracle_mcc": _fmt_f6(float(raw["oracle_mcc"])),
            "adp_online_queue_q0": _fmt_f6(float(raw["adp_online_queue_q0"])),
            "adp_online_queue_q1": _fmt_f6(float(raw["adp_online_queue_q1"])),
            "n_scenarios_detected": int(raw["n_scenarios_detected"]),
            "n_scenarios_total": int(raw["n_scenarios_total"]),
            "scenarios_detected": sc_det_s,
            "thr": _fmt_f6(float(raw["thr"])),
            "tau": _fmt_f6(float(raw["tau"])),
            "tw": _fmt_f6(float(raw["tw"])),
            "oof_exceed_comb_pool": raw["oof_exceed_comb_pool"],
            "oof_exceed_co_pool": raw["oof_exceed_co_pool"],
            "oof_exceed_si_pool": raw["oof_exceed_si_pool"],
            "max_co_test": _fmt_f6(float(raw["max_co_test"])),
            "max_si_test": _fmt_f6(float(raw["max_si_test"])),
            "n_candidates_corrob": int(raw["n_candidates_corrob"]),
            "alerts_sha256": str(raw["alerts_sha256"]),
            "cell_wall_s": round(float(raw["cell_wall_s"]), 4),
            "peak_rss_mib": round(float(raw["peak_rss_mib"]), 2),
        }
        return out

    # 1. Reused from r2a_cells.csv: Full B/H (B) & w/o Prop-D1 (P1/H)
    for src_cfg, dst_cfg in (("B", "Full B/H"), ("P1/H", "w/o Prop-D1 (P1/H)")):
        sub = r2a_df[r2a_df["config"] == src_cfg]
        assert len(sub) == 30, f"Expected 30 rows for {src_cfg} in r2a_cells.csv, got {len(sub)}"
        for _, r in sub.iterrows():
            d = r.to_dict()
            d["oof_exceed_comb_pool"] = int(d["oof_exceed_comb_pool"])
            d["oof_exceed_co_pool"] = int(d["oof_exceed_co_pool"])
            d["oof_exceed_si_pool"] = int(d["oof_exceed_si_pool"])
            row = _norm_row(d, dst_cfg, f"r2a_cells.csv::{src_cfg}")
            by_cfg[dst_cfg][(row["dataset"], row["seed"])] = row

    # 2. Reused from opt_cells.csv: w/o Both D1 (P0/H)
    sub_p0 = opt_df[opt_df["config"] == "P0/H"]
    assert len(sub_p0) == 30, f"Expected 30 rows for P0/H in opt_cells.csv, got {len(sub_p0)}"
    for _, r in sub_p0.iterrows():
        d = r.to_dict()
        d["oof_exceed_comb_pool"] = int(d["oof_exceed_full_pool"])
        d["oof_exceed_co_pool"] = "NA"
        d["oof_exceed_si_pool"] = int(d["oof_si_exceed_full_pool"])
        row = _norm_row(d, "w/o Both D1 (P0/H)", "opt_cells.csv::P0/H")
        by_cfg["w/o Both D1 (P0/H)"][(row["dataset"], row["seed"])] = row

    # 3. 9 newly executed configs from r2b checkpoints
    for ds in DS_ORDER:
        for s in SEEDS_5:
            ck = r2b_ckpts[(ds, s)]
            for c in NEW_CONFIGS_9:
                m = ck["metrics_by_config"][c]
                row = _norm_row(m, c, str(m.get("reused_from", "none")))
                by_cfg[c][(ds, s)] = row

    # Verify anchor numbers on the 3 reused baselines
    def _chk_anchor(cfg: str, exp_tp: int, exp_fp: int, exp_mcc: float) -> None:
        cells = by_cfg[cfg]
        assert len(cells) == 30
        tp = sum(r["TP"] for r in cells.values())
        fp = sum(r["FP"] for r in cells.values())
        mcc = float(np.mean([np.mean([float(cells[(ds, s)]["MCC"]) for ds in DS_ORDER]) for s in SEEDS_5]))
        assert tp == exp_tp and fp == exp_fp, f"Anchor TP/FP mismatch for {cfg}: {tp}/{fp} vs {exp_tp}/{exp_fp}"
        assert abs(mcc - exp_mcc) < 1e-5, f"Anchor MCC mismatch for {cfg}: {mcc:.6f} vs {exp_mcc:.6f}"

    _chk_anchor("Full B/H", 520, 560, 0.270572)
    _chk_anchor("w/o Prop-D1 (P1/H)", 526, 1144, 0.269594)
    _chk_anchor("w/o Both D1 (P0/H)", 503, 1155, 0.254717)

    return by_cfg, r2b_ckpts, r2a_ckpts


# =============================================================================
# 1. Write r2b_cells.csv (360 unique rows)
# =============================================================================

def _write_r2b_cells_csv(by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]]) -> None:
    rows = []
    seen_keys = set()
    for c in CONFIGS_12:
        for ds in DS_ORDER:
            for s in SEEDS_5:
                r = by_cfg[c][(ds, s)]
                k = (r["config"], r["dataset"], r["seed"])
                assert k not in seen_keys, f"Duplicate row key: {k}"
                seen_keys.add(k)
                rows.append(r)
    assert len(rows) == 360
    out_p = R2B_ROOT / "r2b_cells.csv"
    tmp_p = R2B_ROOT / f".r2b_cells.{os.getpid()}.csv"
    with tmp_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CELL_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_p, out_p)


# =============================================================================
# 2. Aggregation & Paired Diffs + Write r2b_summary.csv
# =============================================================================

def _summarize_scope(
    cells_c: dict[tuple[str, int], dict[str, Any]],
    cells_ref: dict[tuple[str, int], dict[str, Any]],
    datasets: tuple[str, ...],
    scope_name: str,
    cfg_name: str,
) -> dict[str, Any]:
    seed_mccs_c = [float(np.mean([float(cells_c[(ds, s)]["MCC"]) for ds in datasets])) for s in SEEDS_5]
    seed_mccs_r = [float(np.mean([float(cells_ref[(ds, s)]["MCC"]) for ds in datasets])) for s in SEEDS_5]
    diffs = [mc - mr for mc, mr in zip(seed_mccs_c, seed_mccs_r)]

    mcc_m, mcc_s = _mean_std(seed_mccs_c)
    dm_m, dm_s = _mean_std(diffs)
    w = sum(1 for d in diffs if d > 1e-9)
    t = sum(1 for d in diffs if abs(d) <= 1e-9)
    l = sum(1 for d in diffs if d < -1e-9)

    tp = sum(int(cells_c[(ds, s)]["TP"]) for ds in datasets for s in SEEDS_5)
    fp = sum(int(cells_c[(ds, s)]["FP"]) for ds in datasets for s in SEEDS_5)
    gt_tot = sum(int(cells_c[(ds, s)]["n_gt_active"]) for ds in datasets for s in SEEDS_5)
    tp_r = sum(int(cells_ref[(ds, s)]["TP"]) for ds in datasets for s in SEEDS_5)
    fp_r = sum(int(cells_ref[(ds, s)]["FP"]) for ds in datasets for s in SEEDS_5)

    prec_c = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    prec_r = (tp_r / float(tp_r + fp_r)) if (tp_r + fp_r) > 0 else None
    dprec_str = (
        f"{(prec_c - prec_r):+.6f}"
        if (prec_c is not None and prec_r is not None)
        else "NA"
    )
    rec_c = tp / float(gt_tot) if gt_tot > 0 else 0.0

    worst_k = max(((ds, s) for ds in datasets for s in SEEDS_5), key=lambda k: (int(cells_c[k]["FP"]), k[0], k[1]))
    hit_cells = sum(1 for ds in datasets for s in SEEDS_5 if int(cells_c[(ds, s)]["TP"]) > 0)
    sc_det = sum(int(cells_c[(ds, s)]["n_scenarios_detected"]) for ds in datasets for s in SEEDS_5)
    sc_tot = sum(int(cells_c[(ds, s)]["n_scenarios_total"]) for ds in datasets for s in SEEDS_5)

    adp_m = float(np.mean([np.mean([float(cells_c[(ds, s)]["adp_pidsmaker"]) for ds in datasets]) for s in SEEDS_5]))
    ts_m = float(np.mean([np.mean([float(cells_c[(ds, s)]["adp_tie_safe"]) for ds in datasets]) for s in SEEDS_5]))
    ap_m = float(np.mean([np.mean([float(cells_c[(ds, s)]["ap_full"]) for ds in datasets]) for s in SEEDS_5]))
    q0_m = float(np.mean([np.mean([float(cells_c[(ds, s)]["adp_online_queue_q0"]) for ds in datasets]) for s in SEEDS_5]))

    return {
        "scope": scope_name,
        "config": cfg_name,
        "n_cells": len(datasets) * 5,
        "sum_TP": tp,
        "sum_FP": fp,
        "mean_TP_per_seed": f"{tp / 5.0:.2f}",
        "mean_FP_per_seed": f"{fp / 5.0:.2f}",
        "pooled_PREC": "NA" if prec_c is None else f"{prec_c:.6f}",
        "pooled_Recall": f"{rec_c:.6f}",
        "MCC_mean": f"{mcc_m:.6f}",
        "MCC_std": f"{mcc_s:.6f}",
        "MCC_mean_pm_std": f"{mcc_m:.6f} ± {mcc_s:.6f}",
        "dMCC_vs_B_mean": f"{dm_m:+.6f}",
        "dMCC_vs_B_std": f"{dm_s:.6f}",
        "dMCC_vs_B_WTL": f"{w}/{t}/{l}",
        "dTP_vs_B": tp - tp_r,
        "dFP_vs_B": fp - fp_r,
        "dPREC_vs_B": dprec_str,
        "worst_fp": int(cells_c[worst_k]["FP"]),
        "worst_cell": f"{worst_k[0]}:S{worst_k[1]}",
        "hit_cells": hit_cells,
        "n_cells_total": len(datasets) * 5,
        "scenarios_detected": sc_det,
        "scenarios_total": sc_tot,
        "adp_pidsmaker_mean": f"{adp_m:.6f}",
        "adp_tie_safe_mean": f"{ts_m:.6f}",
        "ap_full_mean": f"{ap_m:.6f}",
        "Q0_mean": f"{q0_m:.6f}",
        # internal numeric helpers (not written to CSV)
        "_mcc_m": mcc_m,
        "_mcc_s": mcc_s,
        "_dm_m": dm_m,
        "_dm_s": dm_s,
        "_seed_mccs": seed_mccs_c,
        "_prec_c": prec_c,
    }


SUMMARY_FIELDS: list[str] = [
    "scope",
    "config",
    "n_cells",
    "sum_TP",
    "sum_FP",
    "mean_TP_per_seed",
    "mean_FP_per_seed",
    "pooled_PREC",
    "pooled_Recall",
    "MCC_mean",
    "MCC_std",
    "MCC_mean_pm_std",
    "dMCC_vs_B_mean",
    "dMCC_vs_B_std",
    "dMCC_vs_B_WTL",
    "dTP_vs_B",
    "dFP_vs_B",
    "dPREC_vs_B",
    "worst_fp",
    "worst_cell",
    "hit_cells",
    "n_cells_total",
    "scenarios_detected",
    "scenarios_total",
    "adp_pidsmaker_mean",
    "adp_tie_safe_mean",
    "ap_full_mean",
    "Q0_mean",
]


def _build_and_write_summary(
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    scopes: list[tuple[str, tuple[str, ...]]] = [
        ("all_6ds", DS_ORDER),
        ("excl_CLEARSCOPE_E3_5ds", DS_NO_CS3),
        ("excl_THEIA_E3_5ds", DS_NO_TH3),
    ] + [(f"dataset:{ds}", (ds,)) for ds in DS_ORDER]

    ref_b = by_cfg["Full B/H"]
    summary_idx: dict[str, dict[str, dict[str, Any]]] = {}
    csv_rows: list[dict[str, Any]] = []

    for sc_name, ds_tup in scopes:
        summary_idx[sc_name] = {}
        for c in CONFIGS_12:
            rec = _summarize_scope(by_cfg[c], ref_b, ds_tup, sc_name, c)
            summary_idx[sc_name][c] = rec
            csv_rows.append({f: rec[f] for f in SUMMARY_FIELDS})

    out_p = R2B_ROOT / "r2b_summary.csv"
    tmp_p = R2B_ROOT / f".r2b_summary.{os.getpid()}.csv"
    with tmp_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(tmp_p, out_p)
    return summary_idx


# =============================================================================
# 3. 2x2 Factorial Interaction Computation Helper
# =============================================================================

def _compute_2x2_interaction(
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]],
    c11: str,
    c10: str,
    c01: str,
    c00: str,
) -> dict[str, Any]:
    def _seed_mccs(cfg: str) -> list[float]:
        return [float(np.mean([float(by_cfg[cfg][(ds, s)]["MCC"]) for ds in DS_ORDER])) for s in SEEDS_5]

    def _tpfp(cfg: str) -> tuple[int, int]:
        return (
            sum(int(by_cfg[cfg][(ds, s)]["TP"]) for ds in DS_ORDER for s in SEEDS_5),
            sum(int(by_cfg[cfg][(ds, s)]["FP"]) for ds in DS_ORDER for s in SEEDS_5),
        )

    m11, m10, m01, m00 = _seed_mccs(c11), _seed_mccs(c10), _seed_mccs(c01), _seed_mccs(c00)
    tp11, fp11 = _tpfp(c11)
    tp10, fp10 = _tpfp(c10)
    tp01, fp01 = _tpfp(c01)
    tp00, fp00 = _tpfp(c00)

    def _diff_stats(a: list[float], b: list[float]) -> dict[str, Any]:
        ds_l = [x - y for x, y in zip(a, b)]
        mm, ms = _mean_std(ds_l)
        return {
            "mean": mm,
            "std": ms,
            "W": sum(1 for d in ds_l if d > 1e-9),
            "T": sum(1 for d in ds_l if abs(d) <= 1e-9),
            "L": sum(1 for d in ds_l if d < -1e-9),
        }

    inter_l = [a - b - c + d for a, b, c, d in zip(m11, m10, m01, m00)]
    im, istd = _mean_std(inter_l)
    return {
        "m11": _mean_std(m11), "tp11": tp11, "fp11": fp11,
        "m10": _mean_std(m10), "tp10": tp10, "fp10": fp10,
        "m01": _mean_std(m01), "tp01": tp01, "fp01": fp01,
        "m00": _mean_std(m00), "tp00": tp00, "fp00": fp00,
        # Conditional effect of Factor 1 (row=1 vs 0) given Factor 2=1 and Factor 2=0
        "f1_given_f2_on": {**_diff_stats(m11, m01), "dTP": tp11 - tp01, "dFP": fp11 - fp01},
        "f1_given_f2_off": {**_diff_stats(m10, m00), "dTP": tp10 - tp00, "dFP": fp10 - fp00},
        # Conditional effect of Factor 2 (col=1 vs 0) given Factor 1=1 and Factor 1=0
        "f2_given_f1_on": {**_diff_stats(m11, m10), "dTP": tp11 - tp10, "dFP": fp11 - fp10},
        "f2_given_f1_off": {**_diff_stats(m01, m00), "dTP": tp01 - tp00, "dFP": fp01 - fp00},
        # Interaction M11 - M10 - M01 + M00
        "interaction_mcc_mean": im,
        "interaction_mcc_std": istd,
        "interaction_dTP": tp11 - tp10 - tp01 + tp00,
        "interaction_dFP": fp11 - fp10 - fp01 + fp00,
    }


def _fmt_ce(ce: dict[str, Any]) -> str:
    return f"`{ce['mean']:+.6f} ± {ce['std']:.6f}` (`W/T/L={ce['W']}/{ce['T']}/{ce['L']}`, `ΔTP={ce['dTP']:+d}, ΔFP={ce['dFP']:+d}`)"


# =============================================================================
# 4. Write R2B_REPORT_ZH.md
# =============================================================================

def _write_r2b_report_zh(
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]],
    summary_idx: dict[str, dict[str, dict[str, Any]]],
    r2b_ckpts: dict[tuple[str, int], dict[str, Any]],
    r2a_ckpts: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_cell_wall_s = sum(float(r2b_ckpts[(ds, s)]["cell_wall_s"]) for ds in DS_ORDER for s in SEEDS_5)
    s6 = summary_idx["all_6ds"]
    s_nocs3 = summary_idx["excl_CLEARSCOPE_E3_5ds"]
    s_noth3 = summary_idx["excl_THEIA_E3_5ds"]

    gamma_2x2 = _compute_2x2_interaction(
        by_cfg, "Full B/H", "w/o Node Gamma", "w/o Edge Gamma", "w/o Both Gamma"
    )
    d1_2x2 = _compute_2x2_interaction(
        by_cfg, "Full B/H", "w/o Prop-D1 (P1/H)", "w/o Direct-D1", "w/o Both D1 (P0/H)"
    )

    # Aggregate mechanism audits across all 30 cells
    # 1. w/o Tier-2 recovery
    t2_orig_tp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["orig_b_t2_TP"] for ds in DS_ORDER for s in SEEDS_5)
    t2_orig_fp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["orig_b_t2_FP"] for ds in DS_ORDER for s in SEEDS_5)
    t2_van_tp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["vanished_TP"] for ds in DS_ORDER for s in SEEDS_5)
    t2_van_fp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["vanished_FP"] for ds in DS_ORDER for s in SEEDS_5)
    t2_rec_tp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["recovered_as_t1_TP"] for ds in DS_ORDER for s in SEEDS_5)
    t2_rec_fp = sum(r2b_ckpts[(ds, s)]["wo_tier2_audit"]["recovered_as_t1_FP"] for ds in DS_ORDER for s in SEEDS_5)

    # 2. w/o M1b Tier-2 absorption
    m1b_tau_ge_thr = sum(1 for ds in DS_ORDER for s in SEEDS_5 if r2b_ckpts[(ds, s)]["wo_m1b_audit"]["tau_ge_thr"])
    m1b_act_t2_tp = sum(r2b_ckpts[(ds, s)]["wo_m1b_audit"]["actual_t2_TP"] for ds in DS_ORDER for s in SEEDS_5)
    m1b_act_t2_fp = sum(r2b_ckpts[(ds, s)]["wo_m1b_audit"]["actual_t2_FP"] for ds in DS_ORDER for s in SEEDS_5)
    m1b_abs_tp = sum(r2b_ckpts[(ds, s)]["wo_m1b_audit"]["t2_absorbed_by_t1_TP"] for ds in DS_ORDER for s in SEEDS_5)
    m1b_abs_fp = sum(r2b_ckpts[(ds, s)]["wo_m1b_audit"]["t2_absorbed_by_t1_FP"] for ds in DS_ORDER for s in SEEDS_5)

    # 3. B/H-no-floor fold floor hits & threshold shifts
    nf_cells_hit = sum(1 for ds in DS_ORDER for s in SEEDS_5 if r2b_ckpts[(ds, s)]["bh_nf_audit"]["n_folds_floor_hit"] > 0)
    nf_folds_hit = sum(r2b_ckpts[(ds, s)]["bh_nf_audit"]["n_folds_floor_hit"] for ds in DS_ORDER for s in SEEDS_5)
    nf_thr_changed = sum(1 for ds in DS_ORDER for s in SEEDS_5 if abs(r2b_ckpts[(ds, s)]["bh_nf_audit"]["thr_diff"]) > 1e-9)

    # 4. Singleton-only vs Full B/H detailed audit
    sing_thr_changed_cells = [
        (ds, s, r2b_ckpts[(ds, s)]["sing_vs_b_audit"])
        for ds in DS_ORDER for s in SEEDS_5
        if r2b_ckpts[(ds, s)]["sing_vs_b_audit"]["thr_changed"]
    ]
    # Audit specific subsets from Round 2A B:
    #  - CLEARSCOPE_E3 residual 17 File FPs in Full B/H
    #  - Other 5 datasets residual 9 propagated FPs (p1h_first_emit_audit where b_prop_attributed & not is_gt & not vanished_in_B)
    #  - Other 5 datasets 11 propagated TPs (3 distinct UUIDs)
    #  - All 520 TPs of Full B/H
    cs3_res17_tot = cs3_res17_kept = cs3_res17_drop = 0
    o5_prop_fp_tot = o5_prop_fp_kept = o5_prop_fp_drop = 0
    o5_prop_tp_tot = o5_prop_tp_kept = o5_prop_tp_drop = 0
    o5_prop_tp_uuids: set[str] = set()
    all520_kept = all520_drop = sing_added_tp = sing_added_fp = 0
    sing_drop_fp_by_ds: Counter[str] = Counter()
    sing_add_fp_by_ds: Counter[str] = Counter()

    for ds in DS_ORDER:
        for s in SEEDS_5:
            b_al = r2a_ckpts[(ds, s)]["alerts_in_eval_by_cfg"]["B"]
            s_al = r2b_ckpts[(ds, s)]["alerts_in_eval_by_cfg"]["Singleton-only"]
            b_u = {r["uuid"]: r for r in b_al}
            s_u = {r["uuid"]: r for r in s_al}
            audit_r2a = r2a_ckpts[(ds, s)]["p1h_first_emit_audit"]

            for u, r in b_u.items():
                if r["is_gt"]:
                    if u in s_u: all520_kept += 1
                    else: all520_drop += 1
                else:
                    if u not in s_u:
                        sing_drop_fp_by_ds[ds] += 1
            for u, r in s_u.items():
                if u not in b_u:
                    if r["is_gt"]: sing_added_tp += 1
                    else:
                        sing_added_fp += 1
                        sing_add_fp_by_ds[ds] += 1

            if ds == "CLEARSCOPE_E3":
                for u, r in b_u.items():
                    if (not r["is_gt"]) and r["node_type"] == "File":
                        cs3_res17_tot += 1
                        if u in s_u: cs3_res17_kept += 1
                        else: cs3_res17_drop += 1
            else:
                for rec in audit_r2a:
                    if rec["b_prop_attributed"] and (not rec["vanished_in_B"]):
                        u = rec["uuid"]
                        if rec["is_gt"]:
                            o5_prop_tp_tot += 1
                            o5_prop_tp_uuids.add(u)
                            if u in s_u: o5_prop_tp_kept += 1
                            else: o5_prop_tp_drop += 1
                        else:
                            o5_prop_fp_tot += 1
                            if u in s_u: o5_prop_fp_kept += 1
                            else: o5_prop_fp_drop += 1

    lines: list[str] = []
    lines.append("# Round 2B 终审报告：冻结主系统 `B/H` 论文全量后端消融（12 配置 × 30 格，R2B_REPORT_ZH.md）")
    lines.append("")
    lines.append(
        f"> **更新时间**：`{now_str}`｜**完成进度**：`30/30` 格（`12 × 30 = 360` 格完整齐备；9 组新增消融累计格计算耗时 `{total_cell_wall_s:.1f}s` = `{total_cell_wall_s/60.0:.1f} min`）"
    )
    lines.append(
        "> **基线与口径说明**：外部七基线五种子分集表直接引用 [baseline_by_dataset.csv](experiments/p1/phase2b_tc6_p1/20261222_p1_round2a_m1b_d1/baseline_by_dataset.csv)（本报告不重复打印）；"
        "`Full B/H`、`w/o Prop-D1 (P1/H)` 复用自 [r2a_cells.csv](experiments/p1/phase2b_tc6_p1/20261222_p1_round2a_m1b_d1/r2a_cells.csv)，`w/o Both D1 (P0/H)` 复用自 [opt_cells.csv](experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/opt_cells.csv)；"
        "沿用 TC6 规范 UUID / 每种子 `474 GT`，6 集宏均先种子内等权再报 5 种子 `mean ± std (ddof=1)`，所有上游改动在 VAL 折外与 TEST 严格对称生效并在预测冻结后关联 GT。"
    )
    lines.append("")

    # Section 1: 12-Config Main Ablation Table
    lines.append("## 1. 首屏总表：12 配置全量后端消融汇总（全 6 集 × 5 种子 + 去单集 5 集稳健性）")
    lines.append("")
    lines.append(
        "| 配置 | 6 集宏均 MCC (5s) | 配对 `ΔMCC` vs `Full B/H` (`W/T/L`) | 累计 TP/FP (单种子均值) | 汇总 P / R | 最差格 FP | 命中格 | 场景 | 全期 ADP / AP | 在线 `Q0` | 去 `CLEARSCOPE_E3` 5 集 MCC (`Δ`) | 去 `THEIA_E3` 5 集 MCC (`Δ`) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CONFIGS_12:
        r = s6[c]
        r_nc = s_nocs3[c]
        r_nt = s_noth3[c]
        bold = "**" if c == "Full B/H" else ""
        dm_s = "—" if c == "Full B/H" else f"`{r['dMCC_vs_B_mean']} ± {r['dMCC_vs_B_std']}` (`{r['dMCC_vs_B_WTL']}`)"
        d_nc = "—" if c == "Full B/H" else f"`{r_nc['dMCC_vs_B_mean']}`"
        d_nt = "—" if c == "Full B/H" else f"`{r_nt['dMCC_vs_B_mean']}`"
        lines.append(
            f"| {bold}`{c}`{bold} | `{r['MCC_mean_pm_std']}` | {dm_s} | "
            f"`{r['sum_TP']}/{r['sum_FP']}` (`{r['mean_TP_per_seed']}/{r['mean_FP_per_seed']}`) | "
            f"`{r['pooled_PREC']}` / `{r['pooled_Recall']}` | `{r['worst_fp']}` (`{r['worst_cell']}`) | "
            f"`{r['hit_cells']}/30` | `{r['scenarios_detected']}/60` | "
            f"`{float(r['adp_pidsmaker_mean']):.4f} / {float(r['ap_full_mean']):.4f}` | `{float(r['Q0_mean']):.4f}` | "
            f"`{r_nc['MCC_mean']}` ({d_nc}) | `{r_nt['MCC_mean']}` ({d_nt}) |"
        )
    lines.append("")

    # Section 2: Two 2x2 Factorial Interaction Tables
    lines.append("## 2. 两组 2×2 严格因子交互分析（`Edge × Node Gamma` 与 `Direct-D1 × Prop-D1`）")
    lines.append("")
    lines.append("### 2.1 边级与节点级熟悉度 2×2 交互表（`Edge Gamma (E) × Node Gamma (N)`）")
    lines.append("")
    lines.append("**两独立开关涉及的实际源码位置（严禁就地修改共享 `node_gamma`，全流程传递独立只读数组 `edge_gamma_use` / `node_gamma_use`）**：")
    lines.append("- **边级开关 `E`（`edge_gamma_use`）**：① POT 校准前边分调制 `paper2/backend.py::familiarity_edge_score` L72–L80（$x_e = \\sqrt{\\gamma_u \\gamma_v}\\,S_2$，同步影响折内与部署 POT 拟合、尾尺度下界及 `q/tw`）；② M1b 协作支持边权 `paper2/backend.py::compute_m1b_corroboration` L1122（$w_{\\text{fam}} = \\sqrt{\\gamma_u \\gamma_v}$，作用于支持边 `wd`）。")
    lines.append("- **节点级开关 `N`（`node_gamma_use`）**：① POT pair 弱候选筛选 `eval_stream_cell.py::_fit_pot_params_explicit` L520；② Stage A 候选与单边归因 `paper2/backend.py::eval_split_m1b` L1277–L1293, L1367–L1368；③ 轨迹合并共享终结节点判断 `paper2/backend.py::_merge_traces_into_regions` L997；④ 区域终结资格判断 `paper2/backend.py::_extract_region_terminals` L1070；⑤ 终结/非终结 M1b 节点乘子 `paper2/backend.py::compute_m1b_corroboration` L1217（$\\gamma_x$）及流式闭窗单边 `si`（`eval_stream_cell.py` L711–L712）。")
    lines.append("")
    lines.append("| 边级 `E` \\ 节点级 `N` | `N = 1`（开节点熟悉度） | `N = 0`（关节点熟悉度） | `N` 的条件效应（`N=1` vs `N=0`） |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **`E = 1`（开边熟悉度）** | **`Full B/H`**: `{gamma_2x2['m11'][0]:.6f} ± {gamma_2x2['m11'][1]:.6f}` (`{gamma_2x2['tp11']}/{gamma_2x2['fp11']}`) | "
        f"`w/o Node Gamma`: `{gamma_2x2['m10'][0]:.6f} ± {gamma_2x2['m10'][1]:.6f}` (`{gamma_2x2['tp10']}/{gamma_2x2['fp10']}`) | "
        f"{_fmt_ce(gamma_2x2['f2_given_f1_on'])} |"
    )
    lines.append(
        f"| **`E = 0`（关边熟悉度）** | `w/o Edge Gamma`: `{gamma_2x2['m01'][0]:.6f} ± {gamma_2x2['m01'][1]:.6f}` (`{gamma_2x2['tp01']}/{gamma_2x2['fp01']}`) | "
        f"`w/o Both Gamma`: `{gamma_2x2['m00'][0]:.6f} ± {gamma_2x2['m00'][1]:.6f}` (`{gamma_2x2['tp00']}/{gamma_2x2['fp00']}`) | "
        f"{_fmt_ce(gamma_2x2['f2_given_f1_off'])} |"
    )
    lines.append(
        f"| **`E` 的条件效应（`E=1` vs `E=0`）** | {_fmt_ce(gamma_2x2['f1_given_f2_on'])} | "
        f"{_fmt_ce(gamma_2x2['f1_given_f2_off'])} | "
        f"**交互项 `I = M11−M10−M01+M00`**: `{gamma_2x2['interaction_mcc_mean']:+.6f} ± {gamma_2x2['interaction_mcc_std']:.6f}` (`ΔTP={gamma_2x2['interaction_dTP']:+d}, ΔFP={gamma_2x2['interaction_dFP']:+d}`) |"
    )
    lines.append("")

    lines.append("### 2.2 双层共源衰减 2×2 交互表（`Direct-D1 × Prop-D1`）")
    lines.append("")
    lines.append("| 直接层 `Direct-D1` \\ 传播层 `Prop-D1` | `Prop-D1 = 1`（开传播衰减） | `Prop-D1 = 0`（关传播衰减） | `Prop-D1` 的条件效应（`Prop=1` vs `Prop=0`） |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **`Direct-D1 = 1`（开直接衰减）** | **`Full B/H`**: `{d1_2x2['m11'][0]:.6f} ± {d1_2x2['m11'][1]:.6f}` (`{d1_2x2['tp11']}/{d1_2x2['fp11']}`) | "
        f"`w/o Prop-D1 (P1/H)`: `{d1_2x2['m10'][0]:.6f} ± {d1_2x2['m10'][1]:.6f}` (`{d1_2x2['tp10']}/{d1_2x2['fp10']}`) | "
        f"{_fmt_ce(d1_2x2['f2_given_f1_on'])} |"
    )
    lines.append(
        f"| **`Direct-D1 = 0`（关直接衰减）** | `w/o Direct-D1`: `{d1_2x2['m01'][0]:.6f} ± {d1_2x2['m01'][1]:.6f}` (`{d1_2x2['tp01']}/{d1_2x2['fp01']}`) | "
        f"`w/o Both D1 (P0/H)`: `{d1_2x2['m00'][0]:.6f} ± {d1_2x2['m00'][1]:.6f}` (`{d1_2x2['tp00']}/{d1_2x2['fp00']}`) | "
        f"{_fmt_ce(d1_2x2['f2_given_f1_off'])} |"
    )
    lines.append(
        f"| **`Direct-D1` 的条件效应（`Direct=1` vs `Direct=0`）** | {_fmt_ce(d1_2x2['f1_given_f2_on'])} | "
        f"{_fmt_ce(d1_2x2['f1_given_f2_off'])} | "
        f"**交互项 `I = M11−M10−M01+M00`**: `{d1_2x2['interaction_mcc_mean']:+.6f} ± {d1_2x2['interaction_mcc_std']:.6f}` (`ΔTP={d1_2x2['interaction_dTP']:+d}, ΔFP={d1_2x2['interaction_dFP']:+d}`) |"
    )
    lines.append("")

    # Section 3: Per-dataset 12-config table
    lines.append("## 3. 逐数据集 5 种子详细消融表（MCC `mean±std`，括号内为 5 种子累计 `TP/FP` 与场景）")
    lines.append("")
    lines.append("| 配置 | `THEIA_E3` | `CADETS_E3` | `CLEARSCOPE_E3` | `THEIA_E5` | `CADETS_E5` | `CLEARSCOPE_E5` |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in CONFIGS_12:
        cols = []
        for ds in DS_ORDER:
            r = summary_idx[f"dataset:{ds}"][c]
            cols.append(f"`{r['_mcc_m']:.4f}±{r['_mcc_s']:.4f}` (`{r['sum_TP']}/{r['sum_FP']}`, `{r['scenarios_detected']}/{r['scenarios_total']}`)")
        bold = "**" if c == "Full B/H" else ""
        lines.append(f"| {bold}`{c}`{bold} | " + " | ".join(cols) + " |")
    lines.append("")

    # Section 4: Core component conclusions (w/o M1b, w/o V1, w/o Tier-2, B/H-no-floor)
    lines.append("## 4. 核心后端组件消融实证结论（`w/o M1b` / `w/o V1` / `w/o Tier-2` / `B/H-no-floor`）")
    lines.append("")
    r_m1b = s6["w/o M1b"]; r_v1 = s6["w/o V1"]; r_t2 = s6["w/o Tier-2"]; r_nf = s6["B/H-no-floor"]; r_b = s6["Full B/H"]
    lines.append(
        f"1. **`w/o M1b`（单边归因基线）**：6 集宏均 MCC = `{r_m1b['MCC_mean_pm_std']}`（相对 `Full B/H` `ΔMCC = {r_m1b['dMCC_vs_B_mean']} ± {r_m1b['dMCC_vs_B_std']}`, `W/T/L={r_m1b['dMCC_vs_B_WTL']}`），"
        f"累计 `TP/FP = {r_m1b['sum_TP']}/{r_m1b['sum_FP']}`（`ΔTP={r_m1b['dTP_vs_B']:+d}, ΔFP={r_m1b['dFP_vs_B']:+d}`，汇总 P=`{r_m1b['pooled_PREC']}`），最差格 FP=`{r_m1b['worst_fp']}`（`{r_m1b['worst_cell']}`），场景=`{r_m1b['scenarios_detected']}/60`。"
        f"**`tau >= thr` 下 Tier-2 吸收核实**：全 30 格中有 **`{m1b_tau_ge_thr}/30`** 格满足 `tau >= thr`，实际观测到 `Tier-2` 发射 **`{m1b_act_t2_tp} TP / {m1b_act_t2_fp} FP`**，冷启动主体满足 `si > tau` 但已被 `Tier-1` 优先吸收的计数为 **`{m1b_abs_tp} TP / {m1b_abs_fp} FP`**。"
    )
    lines.append(
        f"2. **`w/o V1`（关闭被动实体 View B/C 否决）**：复用 `Full B/H` 阈值（因 `V1` 不进入 VAL OOF 阈值路径）并完整流式重放，6 集宏均 MCC = `{r_v1['MCC_mean_pm_std']}`（相对 `Full B/H` `ΔMCC = {r_v1['dMCC_vs_B_mean']} ± {r_v1['dMCC_vs_B_std']}`, `W/T/L={r_v1['dMCC_vs_B_WTL']}`），"
        f"累计 `TP/FP = {r_v1['sum_TP']}/{r_v1['sum_FP']}`（`ΔTP={r_v1['dTP_vs_B']:+d}, ΔFP={r_v1['dFP_vs_B']:+d}`，汇总 P=`{r_v1['pooled_PREC']}`），最差格 FP=`{r_v1['worst_fp']}`（`{r_v1['worst_cell']}`）。"
    )
    lines.append(
        f"3. **`w/o Tier-2`（关闭冷启动主体单边补报）**：保留完整 OOF 池与 Tier-1 真实重放，6 集宏均 MCC = `{r_t2['MCC_mean_pm_std']}`（相对 `Full B/H` `ΔMCC = {r_t2['dMCC_vs_B_mean']} ± {r_t2['dMCC_vs_B_std']}`, `W/T/L={r_t2['dMCC_vs_B_WTL']}`），"
        f"累计 `TP/FP = {r_t2['sum_TP']}/{r_t2['sum_FP']}`（`ΔTP={r_t2['dTP_vs_B']:+d}, ΔFP={r_t2['dFP_vs_B']:+d}`），场景=`{r_t2['scenarios_detected']}/60`。"
        f"**原 Tier-2 首报去向核实**：`Full B/H` 原全部 **`{t2_orig_tp + t2_orig_fp}`** 次 Tier-2 首报（`{t2_orig_tp} TP + {t2_orig_fp} FP`）中，关闭 Tier-2 后**最终消失 `{t2_van_tp} TP / {t2_van_fp} FP`**、**后续被 Tier-1 补报 `{t2_rec_tp} TP / {t2_rec_fp} FP`**。"
    )
    lines.append(
        f"4. **`B/H-no-floor`（双折 POT `lower=None` 严格折外隔离）**：仅去除两折 POT 的全 VAL 尾尺度下界（`{nf_folds_hit}/60` 个折触发原下界，覆盖 `{nf_cells_hit}/30` 格；`{nf_thr_changed}/30` 格 `thr` 变化；其余共享全 VAL 统计量如 Hub 99.5% 阈值、昼夜切块边界、部署 POT 及 `vc_fus_sd` 保持不变），"
        f"6 集宏均 MCC = `{r_nf['MCC_mean_pm_std']}`（相对 `Full B/H` `ΔMCC = {r_nf['dMCC_vs_B_mean']} ± {r_nf['dMCC_vs_B_std']}`, `W/T/L={r_nf['dMCC_vs_B_WTL']}`），"
        f"累计 `TP/FP = {r_nf['sum_TP']}/{r_nf['sum_FP']}`（`ΔTP={r_nf['dTP_vs_B']:+d}, ΔFP={r_nf['dFP_vs_B']:+d}`），命中格=`{r_nf['hit_cells']}/30`，场景=`{r_nf['scenarios_detected']}/60`。"
    )
    lines.append("")

    # Section 5: B (1/sqrt(m)) vs Singleton-only Special Comparison
    r_sg = s6["Singleton-only"]
    lines.append("## 5. `B (1/sqrt(m))` vs `Singleton-only` 专项对照与诚实评估")
    lines.append("")
    lines.append("| 指标项 | `Full B/H` (`1/sqrt(m)` 软衰减) | `Singleton-only` (`m>1` 硬置零) | 差值 (`Singleton-only − B`) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| 6 集宏均 MCC (5s) | `{r_b['MCC_mean_pm_std']}` | `{r_sg['MCC_mean_pm_std']}` | `{r_sg['dMCC_vs_B_mean']} ± {r_sg['dMCC_vs_B_std']}` (`W/T/L={r_sg['dMCC_vs_B_WTL']}`) |")
    lines.append(f"| 去 `CLEARSCOPE_E3` 5 集 MCC | `{s_nocs3['Full B/H']['MCC_mean_pm_std']}` | `{s_nocs3['Singleton-only']['MCC_mean_pm_std']}` | `{s_nocs3['Singleton-only']['dMCC_vs_B_mean']} ± {s_nocs3['Singleton-only']['dMCC_vs_B_std']}` (`W/T/L={s_nocs3['Singleton-only']['dMCC_vs_B_WTL']}`) |")
    lines.append(f"| 累计 `TP/FP`（单种子均值） | `{r_b['sum_TP']}/{r_b['sum_FP']}` (`{r_b['mean_TP_per_seed']}/{r_b['mean_FP_per_seed']}`) | `{r_sg['sum_TP']}/{r_sg['sum_FP']}` (`{r_sg['mean_TP_per_seed']}/{r_sg['mean_FP_per_seed']}`) | `ΔTP={r_sg['dTP_vs_B']:+d}, ΔFP={r_sg['dFP_vs_B']:+d}` |")
    lines.append(f"| 汇总 `PREC` / `Recall` | `{r_b['pooled_PREC']}` / `{r_b['pooled_Recall']}` | `{r_sg['pooled_PREC']}` / `{r_sg['pooled_Recall']}` | `ΔPREC={r_sg['dPREC_vs_B']}` |")
    lines.append(f"| 最差格 FP / 命中格 / 场景 | `{r_b['worst_fp']}` (`{r_b['worst_cell']}`) / `{r_b['hit_cells']}/30` / `{r_b['scenarios_detected']}/60` | `{r_sg['worst_fp']}` (`{r_sg['worst_cell']}`) / `{r_sg['hit_cells']}/30` / `{r_sg['scenarios_detected']}/60` | `ΔworstFP={r_sg['worst_fp'] - r_b['worst_fp']:+d}` |")
    lines.append(f"| 在线队列 `Q0` / 全期 `ADP` | `{float(r_b['Q0_mean']):.4f}` / `{float(r_b['adp_pidsmaker_mean']):.4f}` | `{float(r_sg['Q0_mean']):.4f}` / `{float(r_sg['adp_pidsmaker_mean']):.4f}` | `{float(r_sg['Q0_mean'])-float(r_b['Q0_mean']):+.4f}` / `{float(r_sg['adp_pidsmaker_mean'])-float(r_b['adp_pidsmaker_mean']):+.4f}` |")
    lines.append("")
    lines.append("**关键细粒度对账（严格对照 `Full B/H` 残余集合）**：")
    lines.append(f"- **VAL 阈值变化格数**：`Singleton-only` 相对 `Full B/H` 有 **`{len(sing_thr_changed_cells)}/30`** 格发生 `thr` 变化" + (
        ("：" + "；".join(f"`{ds}:S{s}` (`{a['thr_B']:.4f}→{a['thr_singleton']:.4f}`, `Δ={a['thr_diff']:+.4f}`)" for ds, s, a in sing_thr_changed_cells[:10]))
        if sing_thr_changed_cells else "（全 30 格阈值与 `B` 严格一致）。"
    ))
    lines.append(f"- **`CLEARSCOPE_E3` 残余 `{cs3_res17_tot}` 个 File FP**：`Singleton-only` 留存 **`{cs3_res17_kept}`** 个、额外消减 **`{cs3_res17_drop}`** 个（分数据集消减 FP 分布：`{dict(sing_drop_fp_by_ds)}`，新增 FP 分布：`{dict(sing_add_fp_by_ds)}`）。")
    lines.append(f"- **其余 5 集残余 `{o5_prop_fp_tot}` 个传播 FP**：`Singleton-only` 留存 **`{o5_prop_fp_kept}`** 个、额外消减 **`{o5_prop_fp_drop}`** 个。")
    lines.append(f"- **其余 5 集 `{o5_prop_tp_tot}` 次传播 TP（`{len(o5_prop_tp_uuids)}` 个不同 UUID）**：`Singleton-only` 留存 **`{o5_prop_tp_kept}/{o5_prop_tp_tot}`**，损失 **`{o5_prop_tp_drop}`** 次。")
    lines.append(f"- **全 30 格 `Full B/H` 全部 `520` TP**：`Singleton-only` 留存 **`{all520_kept}/520`**，损失 **`{all520_drop}`** 次，新增 **`{sing_added_tp}`** 次 TP。")
    lines.append("")

    # Honest assessment of soft 1/sqrt(m) vs hard singleton
    sg_beats_b_mcc = r_sg["_mcc_m"] > r_b["_mcc_m"] + 1e-6
    sg_drops_tp = (all520_drop > 0)
    if (not sg_drops_tp) and (r_sg["sum_FP"] < r_b["sum_FP"]) and (r_sg["_mcc_m"] >= r_b["_mcc_m"] - 1e-6):
        honest_eval = (
            f"**诚实评估（数据不支持“连续软衰减显著优于硬单例”的强宣称）**：在当前 TC6 五种子实测中，`Singleton-only` 完整保留了全部 `520/520` TP（含全部 `{o5_prop_tp_tot}` 次 `m=1` 单文件载荷传播 TP），"
            f"同时把残余小簇（`m=2–8`）误报再削减 **`{r_b['sum_FP'] - r_sg['sum_FP']}`** 个（`FP: {r_b['sum_FP']} → {r_sg['sum_FP']}`，汇总 P `{r_b['pooled_PREC']} → {r_sg['pooled_PREC']}`），"
            f"6 集宏均 MCC 与 `B` 相比为 `{r_sg['dMCC_vs_B_mean']} ± {r_sg['dMCC_vs_B_std']}`（`W/T/L={r_sg['dMCC_vs_B_WTL']}`）。"
            f"因此，**在论文中不应把 `1/sqrt(m)` 包装为比硬单例更优的“经验胜者”，而应如实定位**：① 核心收益来自“将未覆盖的非终结被动传播纳入同一共源分组统计量 `m`”，② `1/sqrt(m)` 的价值在于**与直接层 `Direct-D1` 保持统一的连续幂律形式**（避免对 `m=2` 小簇双文件真攻击施加不连续零截断的理论风险），而在 TC6 上所有非终结传播真阳性恰为 `m=1`、残余 `m>=2` 均为良性小簇，故两者在 TC6 上几乎持平且 `Singleton-only` 略更省误报。"
        )
    elif sg_drops_tp:
        honest_eval = (
            f"**诚实评估（数据支持连续软衰减 `1/sqrt(m)`）**：`Singleton-only` 在 `m>1` 处直接置零导致损失 **`{all520_drop}`** 个真实 TP（相对 `B` `ΔMCC={r_sg['dMCC_vs_B_mean']}`），"
            f"证实连续软衰减 `1/sqrt(m)` 能在压制大簇良性传播的同时保住小簇真阳性。"
        )
    else:
        honest_eval = (
            f"**诚实评估**：`B` 与 `Singleton-only` 在 TC6 全 30 格上表现高度接近（`ΔMCC={r_sg['dMCC_vs_B_mean']} ± {r_sg['dMCC_vs_B_std']}`，`ΔTP={r_sg['dTP_vs_B']:+d}, ΔFP={r_sg['dFP_vs_B']:+d}`），"
            f"说明共源传播抑噪的主要机制收益来自正确的传播源归因与簇大小 `m` 统计，而非衰减曲线形态的精细调参。"
        )
    lines.append(honest_eval)
    lines.append("")

    content = "\n".join(lines) + "\n"
    _atomic_write_text(R2B_ROOT / "R2B_REPORT_ZH.md", content)
    return {
        "total_cell_wall_s": total_cell_wall_s,
        "gamma_2x2": gamma_2x2,
        "d1_2x2": d1_2x2,
        "sing_thr_changed": len(sing_thr_changed_cells),
    }


# =============================================================================
# 5. Strict Validation Across All 3 Deliverables
# =============================================================================

def validate_all_3_deliverables() -> dict[str, Any]:
    req_files = [
        R2B_ROOT / "r2b_cells.csv",
        R2B_ROOT / "r2b_summary.csv",
        R2B_ROOT / "R2B_REPORT_ZH.md",
    ]
    rep: dict[str, Any] = {}
    for p in req_files:
        assert p.exists() and p.stat().st_size > 0, f"Deliverable missing or empty: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "PENDING" not in txt, f"Found PENDING in {p.name}!"
        assert "NaN" not in txt, f"Found NaN in {p.name}!"
        if p.suffix == ".csv":
            df = pd.read_csv(p, keep_default_na=False)
            assert not df.isin(["", "nan", "NaN", "None", "PENDING"]).any().any(), f"Blank/NaN/PENDING cell in {p.name}!"
            rep[p.name] = {"bytes": p.stat().st_size, "rows": len(df), "cols": len(df.columns)}
        else:
            rep[p.name] = {"bytes": p.stat().st_size, "lines": len(txt.splitlines())}

    df_c = pd.read_csv(R2B_ROOT / "r2b_cells.csv", keep_default_na=False)
    assert len(df_c) == 360, f"r2b_cells.csv expected 360 rows, got {len(df_c)}"
    assert len(df_c.drop_duplicates(subset=["config", "dataset", "seed"])) == 360, "Duplicate (config, dataset, seed) in r2b_cells.csv!"
    zero_al = df_c[(df_c["TP"].astype(int) + df_c["FP"].astype(int)) == 0]
    if len(zero_al) > 0:
        assert (zero_al["Precision"] == "NA").all(), "Zero-alarm row in r2b_cells.csv must have Precision='NA'!"
    return rep


def compile_all() -> dict[str, Any]:
    by_cfg, r2b_ckpts, r2a_ckpts = _load_all_data()
    _write_r2b_cells_csv(by_cfg)
    summary_idx = _build_and_write_summary(by_cfg)
    rep_meta = _write_r2b_report_zh(by_cfg, summary_idx, r2b_ckpts, r2a_ckpts)
    val_rep = validate_all_3_deliverables()
    print("[VALIDATE PASS] All 3 Round 2B deliverables verified:", json.dumps(val_rep, ensure_ascii=False))
    return {"val_rep": val_rep, "rep_meta": rep_meta}


if __name__ == "__main__":
    compile_all()
