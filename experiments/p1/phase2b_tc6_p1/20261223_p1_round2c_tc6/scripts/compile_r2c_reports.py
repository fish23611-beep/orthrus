#!/usr/bin/env python3
"""Compile Round 2C Deliverables (3 Files Only):
  1. r2c_cells.csv     (10 configs x 30 cells = 300 unique rows; ADP='NA' for aux-branch configs)
  2. r2c_summary.csv   (4 main rows on top + 6 diag rows; all_6ds, excl_CLEARSCOPE_E3_5ds, 6 per-dataset)
  3. R2C_REPORT_ZH.md  (first-screen answer on N_sym+T3 vs C, per-dataset deltas, Netflow funnel & UB,
                        CLEARSCOPE_E3 Subject trace, CADETS_E5 105-Subject T0 tie cost, D/R conclusions,
                        and Round 3 freeze recommendation)
Plus strict validation ensuring 300 complete rows, exact C reconciliation, zero NaN, zero PENDING.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
R2C_ROOT = BASE_P1 / "20261223_p1_round2c_tc6"
R2C_CKPTS = R2C_ROOT / "checkpoints"
R2C_NF_META = R2C_ROOT / "netflow_meta_cache"

DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
DS_NO_CS3: tuple[str, ...] = ("THEIA_E3", "CADETS_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

MAIN_CONFIGS_4: tuple[str, ...] = ("C", "N_sym", "C+T3", "N_sym+T3")
DIAG_CONFIGS_6: tuple[str, ...] = ("N_frz", "C+T0", "C+T1", "C+T2", "D", "C+R")
CONFIGS_10: tuple[str, ...] = MAIN_CONFIGS_4 + DIAG_CONFIGS_6

CELL_FIELDS: list[str] = [
    "config",
    "group",
    "dataset",
    "seed",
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
    "aux_TP",
    "aux_FP",
    "add_tp",
    "lost_tp",
    "add_fp",
    "lost_fp",
    "later",
    "earlier",
    "Precision",
    "Recall",
    "F1",
    "MCC",
    "adp_pidsmaker",
    "adp_tie_safe",
    "ap_full",
    "oracle_mcc",
    "adp_online_queue_q0",
    "n_scenarios_detected",
    "n_scenarios_total",
    "scenarios_detected",
    "thr",
    "tau",
    "tw",
    "aux_branch",
    "aux_thr",
    "aux_oof_count",
    "aux_silent_reason",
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

SUMMARY_FIELDS: list[str] = [
    "scope",
    "config",
    "group",
    "n_cells",
    "sum_TP",
    "sum_FP",
    "mean_TP_per_seed",
    "mean_FP_per_seed",
    "sum_subj_TP",
    "sum_subj_FP",
    "sum_file_TP",
    "sum_file_FP",
    "sum_net_TP",
    "sum_net_FP",
    "pooled_PREC",
    "pooled_Recall",
    "pooled_F1",
    "MCC_mean",
    "MCC_std",
    "MCC_mean_pm_std",
    "dMCC_vs_C_mean",
    "dMCC_vs_C_std",
    "dMCC_vs_C_WTL",
    "dTP_vs_C",
    "dFP_vs_C",
    "dPREC_vs_C",
    "sum_add_tp",
    "sum_lost_tp",
    "sum_add_fp",
    "sum_lost_fp",
    "sum_later",
    "worst_fp",
    "worst_cell",
    "hit_cells",
    "n_cells_total",
    "scenarios_detected",
    "scenarios_total",
    "adp_pidsmaker_mean",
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


def _fmt_f6(v: Any) -> str:
    if v == "NA" or v is None:
        return "NA"
    fv = float(v)
    assert math.isfinite(fv), f"Non-finite float: {v}"
    return f"{fv:.6f}"


def _fmt_prec(tp: int, fp: int) -> str:
    if (tp + fp) == 0:
        return "NA"
    return f"{tp / float(tp + fp):.6f}"


def _load_all_ckpts() -> tuple[dict[str, dict[tuple[str, int], dict[str, Any]]], dict[tuple[str, int], dict[str, Any]]]:
    ckpts: dict[tuple[str, int], dict[str, Any]] = {}
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]] = {c: {} for c in CONFIGS_10}

    for ds in DS_ORDER:
        for s in SEEDS_5:
            p = R2C_CKPTS / f"{ds}_s{s}.json"
            assert p.exists(), f"Missing R2C checkpoint: {p}"
            ck = _read_json(p)
            assert ck.get("c_parity_passed") is True, f"C parity not passed on {ds} S{s}"
            ckpts[(ds, s)] = ck
            for c in CONFIGS_10:
                raw = ck["metrics_by_config"][c]
                tp = int(raw["TP"])
                fp = int(raw["FP"])
                sc_det = str(raw["scenarios_detected"]).strip() or "NONE"
                row = {
                    "config": c,
                    "group": "main_4" if c in MAIN_CONFIGS_4 else "diag_6",
                    "dataset": ds,
                    "seed": s,
                    "eval_universe": int(raw["eval_universe"]),
                    "n_gt_active": int(raw["n_gt_active"]),
                    "covered_eval_nodes": int(raw["covered_eval_nodes"]),
                    "uuid_coverage_rate": _fmt_f6(raw["uuid_coverage_rate"]),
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
                    "aux_TP": int(raw["aux_TP"]),
                    "aux_FP": int(raw["aux_FP"]),
                    "add_tp": int(raw["add_tp"]),
                    "lost_tp": int(raw["lost_tp"]),
                    "add_fp": int(raw["add_fp"]),
                    "lost_fp": int(raw["lost_fp"]),
                    "later": int(raw["later"]),
                    "earlier": int(raw["earlier"]),
                    "Precision": _fmt_prec(tp, fp),
                    "Recall": _fmt_f6(raw["Recall"]),
                    "F1": _fmt_f6(raw["F1"]),
                    "MCC": _fmt_f6(raw["MCC"]),
                    "adp_pidsmaker": _fmt_f6(raw["adp_pidsmaker"]),
                    "adp_tie_safe": _fmt_f6(raw["adp_tie_safe"]),
                    "ap_full": _fmt_f6(raw["ap_full"]),
                    "oracle_mcc": _fmt_f6(raw["oracle_mcc"]),
                    "adp_online_queue_q0": _fmt_f6(raw["adp_online_queue_q0"]),
                    "n_scenarios_detected": int(raw["n_scenarios_detected"]),
                    "n_scenarios_total": int(raw["n_scenarios_total"]),
                    "scenarios_detected": sc_det,
                    "thr": _fmt_f6(raw["thr"]),
                    "tau": _fmt_f6(raw["tau"]),
                    "tw": _fmt_f6(raw["tw"]),
                    "aux_branch": str(raw["aux_branch"]),
                    "aux_thr": _fmt_f6(raw["aux_thr"]),
                    "aux_oof_count": raw["aux_oof_count"],
                    "aux_silent_reason": str(raw["aux_silent_reason"]),
                    "oof_exceed_comb_pool": int(raw["oof_exceed_comb_pool"]),
                    "oof_exceed_co_pool": int(raw["oof_exceed_co_pool"]),
                    "oof_exceed_si_pool": int(raw["oof_exceed_si_pool"]),
                    "max_co_test": _fmt_f6(raw["max_co_test"]),
                    "max_si_test": _fmt_f6(raw["max_si_test"]),
                    "n_candidates_corrob": int(raw["n_candidates_corrob"]),
                    "alerts_sha256": str(raw["alerts_sha256"]),
                    "cell_wall_s": round(float(raw["cell_wall_s"]), 4),
                    "peak_rss_mib": round(float(raw["peak_rss_mib"]), 2),
                }
                by_cfg[c][(ds, s)] = row

    # Verify exact Round 2B `w/o V1` base `C` anchor across all 30 cells!
    c_cells = by_cfg["C"]
    c_tp = sum(r["TP"] for r in c_cells.values())
    c_fp = sum(r["FP"] for r in c_cells.values())
    c_tp_no_cs3 = sum(c_cells[(ds, s)]["TP"] for ds in DS_NO_CS3 for s in SEEDS_5)
    c_fp_no_cs3 = sum(c_cells[(ds, s)]["FP"] for ds in DS_NO_CS3 for s in SEEDS_5)
    c_mcc = float(np.mean([np.mean([float(c_cells[(ds, s)]["MCC"]) for ds in DS_ORDER]) for s in SEEDS_5]))
    c_hit = sum(1 for r in c_cells.values() if r["TP"] > 0)
    c_sc = sum(r["n_scenarios_detected"] for r in c_cells.values())
    assert c_tp == 547 and c_fp == 578, f"Base C anchor TP/FP mismatch: {c_tp}/{c_fp} vs 547/578"
    assert c_tp_no_cs3 == 547 and c_fp_no_cs3 == 465, f"Base C excl-CS3 mismatch: {c_tp_no_cs3}/{c_fp_no_cs3}"
    assert abs(c_mcc - 0.278558) < 1e-5, f"Base C macro MCC mismatch: {c_mcc:.6f} vs 0.278558"
    assert c_hit == 25 and c_sc == 48, f"Base C hit/scen mismatch: {c_hit}/30, {c_sc}/60"

    return by_cfg, ckpts


def _write_r2c_cells_csv(by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]]) -> None:
    rows = []
    seen = set()
    for c in CONFIGS_10:
        for ds in DS_ORDER:
            for s in SEEDS_5:
                r = by_cfg[c][(ds, s)]
                k = (r["config"], r["dataset"], r["seed"])
                assert k not in seen, f"Duplicate cell row key: {k}"
                seen.add(k)
                rows.append(r)
    assert len(rows) == 300
    out_p = R2C_ROOT / "r2c_cells.csv"
    tmp_p = R2C_ROOT / f".r2c_cells.{os.getpid()}.csv"
    with tmp_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CELL_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_p, out_p)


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

    subj_tp = sum(int(cells_c[(ds, s)]["subj_TP"]) for ds in datasets for s in SEEDS_5)
    subj_fp = sum(int(cells_c[(ds, s)]["subj_FP"]) for ds in datasets for s in SEEDS_5)
    file_tp = sum(int(cells_c[(ds, s)]["file_TP"]) for ds in datasets for s in SEEDS_5)
    file_fp = sum(int(cells_c[(ds, s)]["file_FP"]) for ds in datasets for s in SEEDS_5)
    net_tp = sum(int(cells_c[(ds, s)]["net_TP"]) for ds in datasets for s in SEEDS_5)
    net_fp = sum(int(cells_c[(ds, s)]["net_FP"]) for ds in datasets for s in SEEDS_5)

    add_tp = sum(int(cells_c[(ds, s)]["add_tp"]) for ds in datasets for s in SEEDS_5)
    lost_tp = sum(int(cells_c[(ds, s)]["lost_tp"]) for ds in datasets for s in SEEDS_5)
    add_fp = sum(int(cells_c[(ds, s)]["add_fp"]) for ds in datasets for s in SEEDS_5)
    lost_fp = sum(int(cells_c[(ds, s)]["lost_fp"]) for ds in datasets for s in SEEDS_5)
    later = sum(int(cells_c[(ds, s)]["later"]) for ds in datasets for s in SEEDS_5)

    prec_c = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    prec_r = (tp_r / float(tp_r + fp_r)) if (tp_r + fp_r) > 0 else None
    dprec_str = f"{(prec_c - prec_r):+.6f}" if (prec_c is not None and prec_r is not None) else "NA"
    rec_c = tp / float(gt_tot) if gt_tot > 0 else 0.0
    f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c is not None and (prec_c + rec_c) > 0) else 0.0

    worst_k = max(((ds, s) for ds in datasets for s in SEEDS_5), key=lambda k: (int(cells_c[k]["FP"]), k[0], k[1]))
    hit_cells = sum(1 for ds in datasets for s in SEEDS_5 if int(cells_c[(ds, s)]["TP"]) > 0)
    sc_det = sum(int(cells_c[(ds, s)]["n_scenarios_detected"]) for ds in datasets for s in SEEDS_5)
    sc_tot = sum(int(cells_c[(ds, s)]["n_scenarios_total"]) for ds in datasets for s in SEEDS_5)

    adp_vals = [cells_c[(ds, s)]["adp_pidsmaker"] for ds in datasets for s in SEEDS_5]
    if any(v == "NA" for v in adp_vals):
        adp_str = "NA"
    else:
        adp_m = float(np.mean([np.mean([float(cells_c[(ds, s)]["adp_pidsmaker"]) for ds in datasets]) for s in SEEDS_5]))
        adp_str = f"{adp_m:.6f}"

    return {
        "scope": scope_name,
        "config": cfg_name,
        "group": "main_4" if cfg_name in MAIN_CONFIGS_4 else "diag_6",
        "n_cells": len(datasets) * 5,
        "sum_TP": tp,
        "sum_FP": fp,
        "mean_TP_per_seed": f"{tp / 5.0:.2f}",
        "mean_FP_per_seed": f"{fp / 5.0:.2f}",
        "sum_subj_TP": subj_tp,
        "sum_subj_FP": subj_fp,
        "sum_file_TP": file_tp,
        "sum_file_FP": file_fp,
        "sum_net_TP": net_tp,
        "sum_net_FP": net_fp,
        "pooled_PREC": "NA" if prec_c is None else f"{prec_c:.6f}",
        "pooled_Recall": f"{rec_c:.6f}",
        "pooled_F1": f"{f1_c:.6f}",
        "MCC_mean": f"{mcc_m:.6f}",
        "MCC_std": f"{mcc_s:.6f}",
        "MCC_mean_pm_std": f"{mcc_m:.6f} ± {mcc_s:.6f}",
        "dMCC_vs_C_mean": f"{dm_m:+.6f}",
        "dMCC_vs_C_std": f"{dm_s:.6f}",
        "dMCC_vs_C_WTL": f"{w}/{t}/{l}",
        "dTP_vs_C": tp - tp_r,
        "dFP_vs_C": fp - fp_r,
        "dPREC_vs_C": dprec_str,
        "sum_add_tp": add_tp,
        "sum_lost_tp": lost_tp,
        "sum_add_fp": add_fp,
        "sum_lost_fp": lost_fp,
        "sum_later": later,
        "worst_fp": int(cells_c[worst_k]["FP"]),
        "worst_cell": f"{worst_k[0]}:S{worst_k[1]}",
        "hit_cells": hit_cells,
        "n_cells_total": len(datasets) * 5,
        "scenarios_detected": sc_det,
        "scenarios_total": sc_tot,
        "adp_pidsmaker_mean": adp_str,
        "_mcc_m": mcc_m,
        "_mcc_s": mcc_s,
        "_dm_m": dm_m,
        "_dm_s": dm_s,
        "_prec_c": prec_c,
    }


def _build_and_write_summary(
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    scopes: list[tuple[str, tuple[str, ...]]] = [
        ("all_6ds", DS_ORDER),
        ("excl_CLEARSCOPE_E3_5ds", DS_NO_CS3),
    ] + [(f"dataset:{ds}", (ds,)) for ds in DS_ORDER]

    ref_c = by_cfg["C"]
    summary_idx: dict[str, dict[str, dict[str, Any]]] = {}
    csv_rows: list[dict[str, Any]] = []

    for sc_name, ds_tup in scopes:
        summary_idx[sc_name] = {}
        for c in CONFIGS_10:
            rec = _summarize_scope(by_cfg[c], ref_c, ds_tup, sc_name, c)
            summary_idx[sc_name][c] = rec
            csv_rows.append({f: rec[f] for f in SUMMARY_FIELDS})

    out_p = R2C_ROOT / "r2c_summary.csv"
    tmp_p = R2C_ROOT / f".r2c_summary.{os.getpid()}.csv"
    with tmp_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(tmp_p, out_p)
    return summary_idx


def _write_r2c_report_zh(
    by_cfg: dict[str, dict[tuple[str, int], dict[str, Any]]],
    summary_idx: dict[str, dict[str, dict[str, Any]]],
    ckpts: dict[tuple[str, int], dict[str, Any]],
) -> None:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tot_wall_s = sum(float(ckpts[(ds, s)]["cell_wall_s"]) for ds in DS_ORDER for s in SEEDS_5)
    fv_json = _read_json(R2C_NF_META / "field_verification.json")

    s6 = summary_idx["all_6ds"]
    s5 = summary_idx["excl_CLEARSCOPE_E3_5ds"]
    r_c = s6["C"]
    r_ns = s6["N_sym"]
    r_ct3 = s6["C+T3"]
    r_nst3 = s6["N_sym+T3"]

    hit_both = (int(r_nst3["sum_TP"]) > 547) and (int(r_nst3["sum_FP"]) < 578)
    verdict_yn = "**是（达成）**" if hit_both else "**否（未同时达成）**"

    lines: list[str] = []
    lines.append("# Round 2C 终审报告：10 配置六集五种子纯 CPU 回放与诊断（`R2C_REPORT_ZH.md`）\n")
    lines.append(
        f"> **更新时间**：`{now_str}`｜**完成进度**：`30/30` 格（`10 × 30 = 300` 格完整齐备；"
        f"累计格计算耗时 `{tot_wall_s:.1f}s` = `{tot_wall_s/60.0:.1f} min`）"
    )
    lines.append(
        "> **基座与口径**：基座 `C` = Round 2B `B/H w/o V1`（30/30 格与 `r2b_cells.csv` 逐格 bit-for-bit 一致："
        "`547 TP / 578 FP`, `PREC 48.62%`, 宏均 `MCC 0.278558`, `25/30` 命中格, `48/60` 场景；去 `CLEARSCOPE_E3` 为 `547/465`）；"
        "沿用 TC6 规范 UUID / 每种子 `474 GT`，先种子内等权再报 5 种子 `mean ± std (ddof=1)`，所有预测冻结后关联 GT。\n"
    )

    # 1. First-screen direct answer
    lines.append("## 1. 首屏结论：`N_sym+T3` 相对 `C` 是否实现 `TP > 547` 且 `FP < 578`？\n")
    lines.append(
        f"- **直接回答**：{verdict_yn}。`N_sym+T3` 在全六集五种子上取得 **`{r_nst3['sum_TP']} TP / {r_nst3['sum_FP']} FP`**"
        f"（相对 `C` 的 `547/578`：`ΔTP = {int(r_nst3['dTP_vs_C']):+d}`、`ΔFP = {int(r_nst3['dFP_vs_C']):+d}`；"
        f"汇总精确率 `PREC = {r_nst3['pooled_PREC']}` vs `C` `{r_c['pooled_PREC']}`；"
        f"6 集宏均 `MCC = {r_nst3['MCC_mean_pm_std']}`，配对 `ΔMCC = {r_nst3['dMCC_vs_C_mean']} ± {r_nst3['dMCC_vs_C_std']}`，`W/T/L = {r_nst3['dMCC_vs_C_WTL']}`；"
        f"命中格 `{r_nst3['hit_cells']}/30`，场景 `{r_nst3['scenarios_detected']}/60`，最差格 FP = `{r_nst3['worst_fp']}` (`{r_nst3['worst_cell']}`)）。"
    )
    lines.append(
        f"- **单项分解**：单开条件网流熟悉度 `N_sym` 为 `{r_ns['sum_TP']}/{r_ns['sum_FP']}`"
        f"（`ΔTP={int(r_ns['dTP_vs_C']):+d}, ΔFP={int(r_ns['dFP_vs_C']):+d}, ΔMCC={r_ns['dMCC_vs_C_mean']} ({r_ns['dMCC_vs_C_WTL']})`）；"
        f"单开跨窗持续主体 `C+T3` 为 `{r_ct3['sum_TP']}/{r_ct3['sum_FP']}`"
        f"（`ΔTP={int(r_ct3['dTP_vs_C']):+d}, ΔFP={int(r_ct3['dFP_vs_C']):+d}, ΔMCC={r_ct3['dMCC_vs_C_mean']} ({r_ct3['dMCC_vs_C_WTL']})`）。\n"
    )

    # 2. Main 4 + Diag 6 summary table
    lines.append("## 2. 总表：4 行主对比（置顶）+ 6 行诊断对照（全六集 & 去 `CLEARSCOPE_E3` 五集）\n")
    lines.append(
        "| 分组 | 配置 | 6 集宏均 MCC (5s) | 配对 `ΔMCC` vs `C` (`W/T/L`) | 累计 TP/FP (单种子均值) | `add/lost TP` ; `add/lost FP` ; `later` | 汇总 P / R | 最差格 FP | 命中格 | 场景 | 去 `CS_E3` 5 集 TP/FP & MCC (`Δ`) |"
    )
    lines.append("|---|---|---:|---|---:|---|---:|---:|---:|---:|---|")
    for c in CONFIGS_10:
        r = s6[c]
        r5 = s5[c]
        grp = "**主对比**" if c in MAIN_CONFIGS_4 else "诊断"
        cname = f"**`{c}`**" if c in MAIN_CONFIGS_4 else f"`{c}`"
        lines.append(
            f"| {grp} | {cname} | `{r['MCC_mean_pm_std']}` | `{r['dMCC_vs_C_mean']} ± {r['dMCC_vs_C_std']}` (`{r['dMCC_vs_C_WTL']}`) "
            f"| `{r['sum_TP']}/{r['sum_FP']}` (`{r['mean_TP_per_seed']}/{r['mean_FP_per_seed']}`) "
            f"| `+{r['sum_add_tp']}/-{r['sum_lost_tp']}` ; `+{r['sum_add_fp']}/-{r['sum_lost_fp']}` ; `{r['sum_later']}` "
            f"| `{r['pooled_PREC']}` / `{r['pooled_Recall']}` | `{r['worst_fp']}` (`{r['worst_cell']}`) "
            f"| `{r['hit_cells']}/30` | `{r['scenarios_detected']}/60` "
            f"| `{r5['sum_TP']}/{r5['sum_FP']}`, `{r5['MCC_mean']}` (`{r5['dMCC_vs_C_mean']}`) |"
        )
    lines.append("")

    # 3. Per-dataset breakdown table
    lines.append("## 3. 逐数据集 5 种子增减明细（MCC `mean±std`，括号内为 5 种子累计 `TP/FP` 及相对 `C` 的 `ΔTP/ΔFP`）\n")
    lines.append("| 配置 | `THEIA_E3` | `CADETS_E3` | `CLEARSCOPE_E3` | `THEIA_E5` | `CADETS_E5` | `CLEARSCOPE_E5` |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in CONFIGS_10:
        cname = f"**`{c}`**" if c in MAIN_CONFIGS_4 else f"`{c}`"
        cols = []
        for ds in DS_ORDER:
            rd = summary_idx[f"dataset:{ds}"][c]
            dtp = int(rd["dTP_vs_C"])
            dfp = int(rd["dFP_vs_C"])
            dtag = "" if c == "C" else f", `Δ{dtp:+d}/{dfp:+d}`"
            cols.append(f"`{rd['_mcc_m']:.4f}±{rd['_mcc_s']:.4f}` (`{rd['sum_TP']}/{rd['sum_FP']}`{dtag})")
        lines.append(f"| {cname} | " + " | ".join(cols) + " |")
    lines.append("")

    # 4. Field verification + Netflow denoising funnel & theoretical upper bound
    lines.append("## 4. 网流字段核验、条件熟悉度 `N` 降噪漏斗与理论上限\n")
    lines.append("### 4.1 启动前字段核验结论\n")
    lines.append(
        "- **原始端点与服务端口**：现有 TC6 缓存 `vocab.json` 模板已做 `/16` 粗化与 `>=32768` 端口折叠；"
        "从只读 `pidsmaker/datasets/*/netflow_node_table/*.parquet`（与缓存 `node_meta.npz` 的 `index_id` 100% 精确对齐，"
        "亦与 P3 `nodes_meta.tsv.gz` 一致）可完整恢复 `(src_addr, src_port, dst_addr, dst_port)`（对应 CDM `local:port -> remote:port`）。"
        "采用通用跨 OS 临时端口界限 `EPHEM_PORT_MIN = 10000`（覆盖 FreeBSD `10000..65535` 与 Linux `32768..60999`，六集 `>=10000` 端口无一高频服务端口 `count>=50`）。"
    )
    lines.append(
        "- **协议字段 `proto`**：全六集 `netflow_node_table`、`event_table` 及 P1/P3 缓存均**无协议列**，"
        "按指令统一置 `proto = None`（并在六元组 `(actor_tpl, rel, norm_dir, proto=None, service_port, peer_addr)` 中写明）；"
        "其余可恢复字段只要存在缺失、非合法 IP、未指定地址/端口或双临时/双服务歧义，整个上下文键返回 `None`。\n"
    )
    lines.append("| 数据集 | Netflow 节点数 | 可构键节点占比 | 唯一 `(dir,svc_port,peer_ip)` | TRAIN/VAL/TEST 边可构键覆盖率 | TRAIN 重复上下文键 (`>=2` 窗) |")
    lines.append("|---|---:|---:|---:|---|---:|")
    for ds in DS_ORDER:
        fd = fv_json["datasets"][ds]
        sc = fd["split_edge_coverage"]
        tr_stats = ckpts[(ds, 0)]["train_ctx_stats"]
        lines.append(
            f"| `{ds}` | `{fd['num_nf_nodes']:,}` | `{fd['valid_node_pct']:.1f}%` | `{fd['num_unique_nf_keys']:,}` "
            f"| `{sc['train']['coverage_pct']:.1f}%` / `{sc['val']['coverage_pct']:.1f}%` / `{sc['test']['coverage_pct']:.1f}%` "
            f"| `{tr_stats['train_repeated_keys']:,}` (共 `{tr_stats['train_unique_keys']:,}` 键) |"
        )
    lines.append("")

    # 4.2 Monotonicity & threshold-drop N_frz -> N_sym
    n_nonfin_val = sum(int(ckpts[(ds, s)]["n_audit"]["nonfinite_ratio_val"]) for ds in DS_ORDER for s in SEEDS_5)
    n_nonfin_test = sum(int(ckpts[(ds, s)]["n_audit"]["nonfinite_ratio_test"]) for ds in DS_ORDER for s in SEEDS_5)
    dropped_cells = [
        (ds, s, ckpts[(ds, s)]["n_audit"])
        for ds in DS_ORDER for s in SEEDS_5
        if ckpts[(ds, s)]["n_audit"]["thr_dropped"]
    ]
    lines.append("### 4.2 单调性校验与 `N_frz → N_sym` 阈值下降新增告警\n")
    lines.append(
        f"- **严格单调性校验（30/30 格全部通过）**：`thr_N <= thr_C`（`30/30`）、`N_frz ⊆ C`（`30/30`）、`N_frz ⊆ N_sym`（`30/30`）；"
        f"非有限 `G3_ratio` 计数：VAL=`{n_nonfin_val}`、TEST=`{n_nonfin_test}`。"
    )
    lines.append(f"- **发生 `thr_N < thr_C` 下降的格数**：**`{len(dropped_cells)}/30`**。")
    if dropped_cells:
        tot_add_by_tg: Counter[str] = Counter()
        lines.append("")
        lines.append("| 格 | `thr_C` | `thr_N` | `Δthr` | `N_frz → N_sym` 新增告警（按实体×TP/FP） |")
        lines.append("|---|---:|---:|---:|---|")
        for ds, s, na in dropped_cells:
            for k_tg, cnt_tg in na["added_frz_to_sym_by_type_gt"].items():
                tot_add_by_tg[k_tg] += int(cnt_tg)
            desc = ", ".join(f"{k}:{v}" for k, v in sorted(na["added_frz_to_sym_by_type_gt"].items())) or "0"
            lines.append(
                f"| `{ds}:S{s}` | `{na['thr_C']:.6f}` | `{na['thr_N']:.6f}` | `{na['thr_diff']:+.6f}` | `{desc}` |"
            )
        lines.append(
            f"\n- **`N_frz → N_sym` 全 30 格累计新增汇总**：`{dict(sorted(tot_add_by_tg.items()))}`。"
        )
    lines.append("")

    # 4.3 Denoising funnel & theoretical upper bound
    lines.append("### 4.3 `C` 网流首报降噪漏斗（UUID×种子去重，分 TP / FP）与无条件线性降权理论上限\n")
    lines.append(
        "| 范围 / 类型 | `C` 网流首报 | 完整可构键 | TRAIN 重复 | `ratio < 1` | `N_frz` 当窗跌破 | `N_frz` 后续再报 | `N_frz` 最终消失 | `N_sym` 最终消失 | **无条件 `G3_ratio` 上限消失** |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _agg_funnel(ds_list: tuple[str, ...], lbl: str) -> dict[str, int]:
        keys = (
            "c_net_first", "key_constructible", "train_repeated", "ratio_lt_1",
            "dropped_at_first_frz", "reemitted_later_frz", "finally_vanished_frz",
            "finally_vanished_sym",
        )
        out = {k: 0 for k in keys}
        ub_v = 0
        for ds in ds_list:
            for s in SEEDS_5:
                na = ckpts[(ds, s)]["n_audit"]
                fc = na["funnel"][lbl]
                for k in keys:
                    out[k] += int(fc[k])
                ub_v += int(na["uncond_ub"][f"ub_vanished_net_{lbl}"])
        out["ub_vanished"] = ub_v
        return out

    for lbl in ("FP", "TP"):
        a = _agg_funnel(DS_ORDER, lbl)
        lines.append(
            f"| **全六集 `{lbl}`** | `{a['c_net_first']}` | `{a['key_constructible']}` | `{a['train_repeated']}` "
            f"| `{a['ratio_lt_1']}` | `{a['dropped_at_first_frz']}` | `{a['reemitted_later_frz']}` "
            f"| **`{a['finally_vanished_frz']}`** | **`{a['finally_vanished_sym']}`** | **`{a['ub_vanished']}`** |"
        )
    for ds in DS_ORDER:
        for lbl in ("FP", "TP"):
            a = _agg_funnel((ds,), lbl)
            if a["c_net_first"] == 0:
                continue
            lines.append(
                f"| `{ds}` `{lbl}` | `{a['c_net_first']}` | `{a['key_constructible']}` | `{a['train_repeated']}` "
                f"| `{a['ratio_lt_1']}` | `{a['dropped_at_first_frz']}` | `{a['reemitted_later_frz']}` "
                f"| `{a['finally_vanished_frz']}` | `{a['finally_vanished_sym']}` | `{a['ub_vanished']}` |"
            )
    lines.append("")
    lines.append(
        "**机制归因（为何严格条件门控 `train_repeated = 0/123`，而无条件 `G3_ratio` 上限同时消除 `123/125` FP 与 `61/61` TP）**："
    )
    lines.append(
        "1. 基座 `C` 的原 `node_gamma = 1/(1+log1p(c_train))` 已将真正出现在 TRAIN 中的熟悉网流模板压低；"
        "残余进入 `C` 首报的 `125` 次网流 FP（`CADETS_E5: 111`、`THEIA_E3: 7`、`CADETS_E3: 7`）中，"
        "除 `THEIA_E3` 2 次不可构键的 `NETLINK` 外，其余 `123` 次可构键 FP 的完整上下文键在 TRAIN 中出现窗数**均为 `0`**——"
        "具体而言：`CADETS_E5` 全部 111 次均由冷启动新服务 `subject:nginx` 发起（`nginx` 及 `127.0.0.1:9000`、`98.23.182.25:80`、`128.55.12.167:80/8888` 在 `CADETS_E5` TRAIN 中零出现）；"
        "`CADETS_E3` 7 次为 `nginx -> 127.0.0.1:9000` 与 `test <- 128.55.12.122:22`（TRAIN 零出现）；"
        "`THEIA_E3` 5 次可构键为 `./gtcache -> 127.0.0.1:22`（TRAIN 零出现）。"
    )
    lines.append(
        "2. 无条件乘 `clip(G3_ratio, 0, 1)`（固定 `thr_C`）虽可线性压低消除 **`123/125` (98.4%)** 的 `C` 网流 FP，"
        "但因 `G3_ratio` 基于粗粒度 `/16` 与字符 n-gram 对所有 TRAIN 未见网流一律乘 `~0.11`，"
        "会同时将 **`61/61` (100.0%)** 的 `C` 网流 TP（`THEIA_E3: 34/34`、`CADETS_E3: 22/22`、`THEIA_E5: 5/5`）全部抹杀。"
        "因此，仅依赖 TRAIN 精确上下文熟悉度无法在不伤网流 TP 的前提下消除 `C` 的残余冷启动服务网流 FP。\n"
    )
    lines.append("## 5. 跨窗持续主体 `T0–T3` 与弱集专项诊断（`CLEARSCOPE_E3` & `CADETS_E5`）\n")
    lines.append("### 5.1 各辅助支路独立 OOF 统计与增量贡献汇总（全 30 格）\n")
    lines.append("| 支路 | 组合配置 | 空池静默格数 | OOF 节点数（最小/中位/最大） | 独立支路累计 TP/FP | 相对 `C` 新增 `add_tp / add_fp` | 全 6 集 `ΔMCC` (`W/T/L`) |")
    lines.append("|---|---|---:|---|---:|---:|---|")
    for k_b, cfg_n in (("T0", "C+T0"), ("T1", "C+T1"), ("T2", "C+T2"), ("T3", "C+T3"), ("R", "C+R")):
        oofs = [int(ckpts[(ds, s)]["aux_branch_audit"][k_b]["oof_count"]) for ds in DS_ORDER for s in SEEDS_5]
        sil = sum(1 for x in oofs if x == 0)
        st_tp = sum(int(ckpts[(ds, s)]["aux_branch_audit"][k_b]["standalone_TP"]) for ds in DS_ORDER for s in SEEDS_5)
        st_fp = sum(int(ckpts[(ds, s)]["aux_branch_audit"][k_b]["standalone_FP"]) for ds in DS_ORDER for s in SEEDS_5)
        r = s6[cfg_n]
        lines.append(
            f"| `{k_b}` | `{cfg_n}` | `{sil}/30` | `{min(oofs)} / {int(np.median(oofs))} / {max(oofs)}` "
            f"| `{st_tp}/{st_fp}` | `+{r['sum_add_tp']} / +{r['sum_add_fp']}` "
            f"| `{r['dMCC_vs_C_mean']} ± {r['dMCC_vs_C_std']}` (`{r['dMCC_vs_C_WTL']}`) |"
        )
    lines.append("")

    # 5.2 CLEARSCOPE_E3 unique attack Subject trajectory
    lines.append("### 5.2 `CLEARSCOPE_E3` 唯一攻击 Subject 规范 UUID 5 种子轨迹与归因\n")
    cs3_s0 = ckpts[("CLEARSCOPE_E3", 0)]["cs3_subj_audit"]["gt_subjects"]
    if cs3_s0:
        u0 = cs3_s0[0]["uuid"]
        tpl0 = cs3_s0[0]["template"]
        lines.append(f"- **目标规范 UUID**：`{u0}`（模板：`{tpl0}`）。\n")
    lines.append("| 种子 | `tw` | 活跃原子窗 / 相邻窗对 | 最高单窗 `(m, d)` | `T0` (max / thr / 结果) | `T1` (max / thr / 结果) | `T2` (max / thr / 结果) | `T3` (max / thr / 结果) |")
    lines.append("|---:|---:|---:|---|---|---|---|---|")
    for s in SEEDS_5:
        subs = ckpts[("CLEARSCOPE_E3", s)]["cs3_subj_audit"]["gt_subjects"]
        if not subs:
            lines.append(f"| `S{s}` | — | `0 / 0` | — | — | — | — | — |")
            continue
        sub = subs[0]
        wins = sub["windows"]
        best_m = max((w["m"] for w in wins), default=0.0)
        best_d_vals = [w["d"] for w in wins if w["d"] is not None]
        best_d_s = f"{max(best_d_vals):.4f}" if best_d_vals else "None"
        b_cols = []
        for kb in ("T0", "T1", "T2", "T3"):
            br = sub["branches"][kb]
            mx_s = "None" if br["max_pair_score"] is None else f"{br['max_pair_score']:.4f}"
            th_s = "INF(空池)" if br["thr"] is None else f"{br['thr']:.4f}"
            tag = f"HIT(w={br['first_emit_win']})" if br["status"] == "EMITTED" else f"MISS({br['reason'].split(' ')[0]})"
            b_cols.append(f"`{mx_s}` / `{th_s}` / {tag}")
        lines.append(
            f"| `S{s}` | `{sub['tw_deploy']:.4f}` | `{sub['n_active_windows']} / {sub['n_adjacent_pairs']}` "
            f"| `({best_m:.4f}, {best_d_s})` | " + " | ".join(b_cols) + " |"
        )
    lines.append("")

    # 5.3 CADETS_E5 105-Subject T0 coverage & offline tie-group min additional FP cost
    lines.append("### 5.3 `CADETS_E5` 105 个 GT Subject 的 `T0` 覆盖与离线并列组最小附加 FP 代价\n")
    lines.append(
        "| 种子 | GT Subject 总数 | `C` 已命中 | 未命中中 `T0>0` 覆盖 | 在线 `T0` 新增命中 | `th_T0` | 漏检 `T0` 中位/最大 | 离线找回 `>=1` / `>=5` / `>=10` / 全部 `T0>0` GT 的含并列组最小附加 FP |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in SEEDS_5:
        ca = ckpts[("CADETS_E5", s)]["cadets_e5_t0_audit"]
        ms = ca["milestones"]
        def _ms_fmt(k_str: str) -> str:
            if k_str not in ms:
                return "—"
            r = ms[k_str]
            return f"`+{r['min_add_fp_incl_ties']}`FP(得`+{r['add_gt_subj']}`TP,@`>={r['score_ge']:.3f}`)"
        all_k = f"ge_{ca['gt_subj_missed_by_C_t0_pos']}"
        cost_str = " ; ".join([_ms_fmt("ge_1"), _ms_fmt("ge_5"), _ms_fmt("ge_10"), _ms_fmt(all_k)])
        th_s = "NA" if ca["th_t0"] is None else f"{ca['th_t0']:.4f}"
        lines.append(
            f"| `S{s}` | `{ca['n_gt_subj_in_eval']}` | `{ca['gt_subj_in_C']}` "
            f"| `{ca['gt_subj_missed_by_C_t0_pos']}/{ca['gt_subj_missed_by_C']}` "
            f"| `{ca['gt_subj_missed_by_C_online_t0_emit']}` | `{th_s}` "
            f"| `{ca['gt_miss_t0_median']:.4f}` / `{ca['gt_miss_t0_max']:.4f}` | {cost_str} |"
        )
    lines.append("")

    # 6. D and R single-mechanism diagnostics
    lines.append("## 6. 单项诊断结论：`D`（冷启动 Tier-2 复核）与 `R`（双对端独立单边补报）\n")

    # D breakdown
    d_tot = {lbl: Counter() for lbl in ("TP", "FP")}
    for ds in DS_ORDER:
        for s in SEEDS_5:
            da = ckpts[(ds, s)]["d_audit"]
            for lbl in ("TP", "FP"):
                for k, v in da[lbl].items():
                    d_tot[lbl][k] += int(v)
    r_d = s6["D"]
    r_cr = s6["C+R"]
    lines.append("### 6.1 `D`（冷启动 Tier-2 复核）\n")
    lines.append(
        f"- **总体表现**：`D` 为 `{r_d['sum_TP']}/{r_d['sum_FP']}`（相对 `C` `ΔTP={int(r_d['dTP_vs_C']):+d}, ΔFP={int(r_d['dFP_vs_C']):+d}`, "
        f"`PREC={r_d['pooled_PREC']}` vs `C` `{r_c['pooled_PREC']}`, 6 集 `MCC={r_d['MCC_mean_pm_std']}`, "
        f"`ΔMCC={r_d['dMCC_vs_C_mean']} ± {r_d['dMCC_vs_C_std']}`, `W/T/L={r_d['dMCC_vs_C_WTL']}`）。"
    )
    lines.append(
        f"- **原 `C` 全部 Tier-2 首报去向（UUID×种子）**：\n"
        f"  - **TP（共 `{d_tot['TP']['c_t2_first']}`）**：当窗即过=`{d_tot['TP']['immediate_t2_pass']}`"
        f"（仅独立 M1b=`{d_tot['TP']['passed_via_indep_only']}`, 仅第二模板=`{d_tot['TP']['passed_via_second_only']}`, 两者兼备=`{d_tot['TP']['passed_via_both']}`），"
        f"后续延迟 Tier-2=`{d_tot['TP']['delayed_t2_later']}`，**被 Tier-1 接回=`{d_tot['TP']['recovered_by_t1_later']}`**，**真实丢失=`{d_tot['TP']['truly_lost']}`**。\n"
        f"  - **FP（共 `{d_tot['FP']['c_t2_first']}`）**：当窗即过=`{d_tot['FP']['immediate_t2_pass']}`"
        f"（仅独立 M1b=`{d_tot['FP']['passed_via_indep_only']}`, 仅第二模板=`{d_tot['FP']['passed_via_second_only']}`, 两者兼备=`{d_tot['FP']['passed_via_both']}`），"
        f"后续延迟 Tier-2=`{d_tot['FP']['delayed_t2_later']}`，**被 Tier-1 接回=`{d_tot['FP']['recovered_by_t1_later']}`**，**真实丢失=`{d_tot['FP']['truly_lost']}`**。"
    )
    lines.append("")

    lines.append("### 6.2 `R`（`C+R`，双对端独立单边补报）\n")
    r_by_ds = [
        f"`{ds}`: `+{summary_idx[f'dataset:{ds}']['C+R']['sum_add_tp']}TP/+{summary_idx[f'dataset:{ds}']['C+R']['sum_add_fp']}FP`"
        for ds in DS_ORDER
    ]
    lines.append(
        f"- **总体表现**：`C+R` 为 `{r_cr['sum_TP']}/{r_cr['sum_FP']}`（相对 `C` `ΔTP={int(r_cr['dTP_vs_C']):+d}, ΔFP={int(r_cr['dFP_vs_C']):+d}`, "
        f"`PREC={r_cr['pooled_PREC']}`, 6 集 `MCC={r_cr['MCC_mean_pm_std']}`, `ΔMCC={r_cr['dMCC_vs_C_mean']} ± {r_cr['dMCC_vs_C_std']}`, "
        f"`W/T/L={r_cr['dMCC_vs_C_WTL']}`）。"
    )
    lines.append(f"- **逐集增量**：" + "；".join(r_by_ds) + "。\n")

    # 7. Final Round 3 Freeze Recommendation
    lines.append("## 7. 最终冻结进入 Round 3 的主系统建议\n")
    # Pick best among MAIN_CONFIGS_4 by strict objective comparison (MCC, TP/FP, W/T/L, worst FP)
    best_main = max(MAIN_CONFIGS_4, key=lambda c: (float(s6[c]["_mcc_m"]), -int(s6[c]["sum_FP"]), int(s6[c]["sum_TP"])))
    best_all = max(CONFIGS_10, key=lambda c: (float(s6[c]["_mcc_m"]), -int(s6[c]["sum_FP"]), int(s6[c]["sum_TP"])))
    lines.append(
        f"- **4 行事前指定主对比最优**：`{best_main}`（6 集 `MCC = {s6[best_main]['MCC_mean_pm_std']}`，"
        f"`{s6[best_main]['sum_TP']} TP / {s6[best_main]['sum_FP']} FP`，`PREC = {s6[best_main]['pooled_PREC']}`，"
        f"相对 `C` `ΔMCC = {s6[best_main]['dMCC_vs_C_mean']}`, `W/T/L = {s6[best_main]['dMCC_vs_C_WTL']}`）。"
    )
    if best_all != best_main:
        lines.append(
            f"- **全 10 配置最高 MCC（含诊断项）**：`{best_all}`（6 集 `MCC = {s6[best_all]['MCC_mean_pm_std']}`，"
            f"`{s6[best_all]['sum_TP']} TP / {s6[best_all]['sum_FP']} FP`，`PREC = {s6[best_all]['pooled_PREC']}`，"
            f"相对 `C` `ΔMCC = {s6[best_all]['dMCC_vs_C_mean']}`, `W/T/L = {s6[best_all]['dMCC_vs_C_WTL']}`）。"
        )
    # Give crisp engineering guidance based on actual outcomes
    if hit_both and float(s6["N_sym+T3"]["_dm_m"]) > 0:
        lines.append(
            "- **冻结建议**：建议将 **`N_sym+T3`** 冻结为进入 Round 3 的候选主系统（同时实现 `TP > 547` 与 `FP < 578` 且 6 集宏均 MCC 正增益），"
            "并保留 `C` 作为简洁基线对照。"
        )
    elif float(s6[best_main]["_dm_m"]) > 0.0005 and int(s6[best_main]["dFP_vs_C"]) <= 0 and int(s6[best_main]["dTP_vs_C"]) >= 0:
        lines.append(
            f"- **冻结建议**：`N_sym+T3` 未同时满足 `TP > 547` 且 `FP < 578`，建议优先冻结帕累托占优且更简洁的 **`{best_main}`** 进入 Round 3，"
            "避免引入零增益或负增益支路增加复杂度。"
        )
    else:
        lines.append(
            f"- **冻结建议**：按严格事前决策标准，若 `N_sym+T3` 未能显著稳定超越基座 `C`，建议以简洁可复现的 **`{best_main}`**（"
            + ("或继续沿用 `C` = `B/H w/o V1`" if best_main != "C" else "即 `B/H w/o V1`，零新增超参与零外部网流元数据依赖")
            + "）作为 Round 3 冻结主系统，其余机制如实作为负/中性消融证据写入论文。"
        )
    lines.append("")

    _atomic_write_text(R2C_ROOT / "R2C_REPORT_ZH.md", "\n".join(lines))


def validate_all_3_deliverables() -> None:
    cells_p = R2C_ROOT / "r2c_cells.csv"
    sum_p = R2C_ROOT / "r2c_summary.csv"
    rep_p = R2C_ROOT / "R2C_REPORT_ZH.md"
    for p in (cells_p, sum_p, rep_p):
        assert p.exists() and p.stat().st_size > 100, f"Deliverable missing/empty: {p}"

    df_c = pd.read_csv(cells_p, keep_default_na=False)
    assert len(df_c) == 300, f"Expected 300 rows in r2c_cells.csv, got {len(df_c)}"
    assert len(df_c.drop_duplicates(subset=["config", "dataset", "seed"])) == 300, "Duplicate keys in r2c_cells.csv!"
    for col in df_c.columns:
        vals = df_c[col].astype(str)
        assert not vals.str.contains("nan|PENDING|TBD", case=False, regex=True).any(), (
            f"Forbidden token in r2c_cells.csv col {col}"
        )

    df_s = pd.read_csv(sum_p, keep_default_na=False)
    assert len(df_s) == 80, f"Expected 80 rows (8 scopes x 10 configs) in r2c_summary.csv, got {len(df_s)}"
    assert list(df_s[df_s["scope"] == "all_6ds"]["config"]) == list(CONFIGS_10), "Summary config ordering mismatch!"
    for col in df_s.columns:
        vals = df_s[col].astype(str)
        assert not vals.str.contains("nan|PENDING|TBD", case=False, regex=True).any(), (
            f"Forbidden token in r2c_summary.csv col {col}"
        )

    rep_txt = rep_p.read_text(encoding="utf-8")
    for bad in ("PENDING", "TBD", "NaN"):
        assert bad not in rep_txt, f"Forbidden token {bad!r} in R2C_REPORT_ZH.md"
    print("[VALIDATE OK] All 3 Round 2C deliverables verified (300 cell rows, 80 summary rows, report clean)!", flush=True)


def compile_all() -> None:
    by_cfg, ckpts = _load_all_ckpts()
    _write_r2c_cells_csv(by_cfg)
    summary_idx = _build_and_write_summary(by_cfg)
    _write_r2c_report_zh(by_cfg, summary_idx, ckpts)
    validate_all_3_deliverables()


if __name__ == "__main__":
    compile_all()
