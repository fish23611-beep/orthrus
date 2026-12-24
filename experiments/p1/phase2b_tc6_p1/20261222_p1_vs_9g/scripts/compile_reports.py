#!/usr/bin/env python3
"""Compile the 4 final deliverables for TC6 F2/P1 vs MSTC 9G:
  1. OUT_ROOT/pilot_s0.md   (updated incrementally after every S0 dataset)
  2. OUT_ROOT/cells.csv     (per-cell per-config metrics, ADP, breakdowns, resources)
  3. OUT_ROOT/summary.csv   (per-seed 6-ds equal-weight -> 5-seed mean+-std, paired dMCC vs 9G Main/LowFP)
  4. OUT_ROOT/REPORT_ZH.md  (front-screen answers to Q1 & Q2 + route recommendation + all diagnostic tables)
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_p1_tc6 import (
    ALL8_TUNED_DIR,
    ALL8_UNTUNED_DIR,
    CACHE_ROOT,
    CANONICAL_DS_ORDER,
    CONFIGS_6,
    EVAL_ROOT,
    MODELS_ROOT,
    OUT_ROOT,
    S0_DATASET_ORDER,
    SEEDS_5,
    STAGE9G_FREEZE_DIR,
    log,
    read_json,
    write_csv,
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _load_9g_reference() -> dict[str, Any]:
    cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (STAGE9G_FREEZE_DIR / "cells.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = r["method"]
            if m in ("M+G4_pair+G3_L", "B+G4_pair+G3_L", "M", "B"):
                cells[(m, r["dataset"], int(r["seed"]))] = r
    macro: dict[str, dict[str, Any]] = {}
    with (STAGE9G_FREEZE_DIR / "macro.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            macro[r["method"]] = r
    ranking: dict[tuple[str, int], dict[str, Any]] = {}
    rk_p = STAGE9G_FREEZE_DIR / "ranking.csv"
    if rk_p.exists():
        with rk_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("row_type") == "cell" and r.get("method") == "M+G4_pair+G3_L":
                    ranking[(r["dataset"], int(r["seed"]))] = r
    return {"cells": cells, "macro": macro, "ranking": ranking}


def _load_external_baselines_completed() -> dict[str, Any]:
    """Read ONLY already-completed untuned & tuned baseline results (no waiting, no zero-padding)."""
    untuned_cells: list[dict[str, Any]] = []
    u_p = ALL8_UNTUNED_DIR / "all8_5seed_cells.csv"
    if u_p.exists():
        with u_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("run_status", "").startswith("DONE"):
                    untuned_cells.append(r)

    untuned_summary: list[dict[str, Any]] = []
    us_p = ALL8_UNTUNED_DIR / "all8_5seed_summary.csv"
    if us_p.exists():
        with us_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("row_type") == "macro_6ds_5seed":
                    untuned_summary.append(r)

    # For tuned baselines, inspect live completed cells directly from cells/*/STATUS.json + unified_eval.json
    tuned_cells: list[dict[str, Any]] = []
    t_cells_dir = ALL8_TUNED_DIR / "cells"
    if t_cells_dir.exists():
        for cdir in sorted(t_cells_dir.iterdir()):
            if not cdir.is_dir():
                continue
            st_p = cdir / "STATUS.json"
            ev_p = cdir / "unified_eval.json"
            if not st_p.exists() or not ev_p.exists():
                continue
            try:
                st = read_json(st_p)
                if st.get("status") != "DONE":
                    continue
                ev = read_json(ev_p)
                tuned_cells.append({
                    "method": ev.get("baseline", cdir.name.split("_")[0]),
                    "dataset": ev["dataset"],
                    "seed": int(ev["seed"]),
                    "selection_mode": st.get("selection_mode", ""),
                    "selected_epoch": st.get("selected_epoch", ev.get("selected_epoch", "")),
                    "TP": int(ev["TP"]),
                    "FP": int(ev["FP"]),
                    "Precision": float(ev["Precision"]),
                    "Recall": float(ev["Recall"]),
                    "F1": float(ev["F1"]),
                    "MCC": float(ev["MCC"]),
                    "n_scenarios_detected": int(ev["n_scenarios_detected"]),
                    "n_scenarios_total": int(ev["n_scenarios_total"]),
                    "adp_pidsmaker": float(ev["adp_pidsmaker"]) if ev.get("adp_pidsmaker") not in (None, "") else float("nan"),
                    "ap_full": float(ev["ap_full"]) if ev.get("ap_full") not in (None, "") else float("nan"),
                })
            except Exception:
                continue
    # Also include reused_b1_identical cells from dispatch.json for tuned comparison
    disp_p = ALL8_TUNED_DIR / "dispatch.json"
    tuned_keys = {(r["method"], r["dataset"], r["seed"]) for r in tuned_cells}
    if disp_p.exists():
        try:
            disp = read_json(disp_p)
            unt_idx = {(r["method"], r["dataset"], int(r["seed"])): r for r in untuned_cells}
            for x in disp:
                if x.get("source") == "reused_b1_identical":
                    m, d, s = x["method"], x["dataset"], int(x["seed"])
                    if (m, d, s) not in tuned_keys:
                        u_key = ("VELOX_UNIFIED" if m == "VELOX" else m, d, s)
                        ur = unt_idx.get(u_key)
                        if ur is not None:
                            tuned_cells.append({
                                "method": m, "dataset": d, "seed": s,
                                "selection_mode": "reused_b1_identical",
                                "selected_epoch": "",
                                "TP": int(ur["TP"]), "FP": int(ur["FP"]),
                                "Precision": float(ur["Precision"]), "Recall": float(ur["Recall"]),
                                "F1": float(ur["F1"]), "MCC": float(ur["MCC"]),
                                "n_scenarios_detected": int(ur["n_scenarios_detected"]),
                                "n_scenarios_total": int(ur["n_scenarios_total"]),
                                "adp_pidsmaker": float(ur["adp_pidsmaker"]) if ur.get("adp_pidsmaker") else float("nan"),
                                "ap_full": float(ur["ap_full"]) if ur.get("ap_full") else float("nan"),
                            })
                            tuned_keys.add((m, d, s))
        except Exception:
            pass

    return {
        "untuned_cells": untuned_cells,
        "untuned_summary": untuned_summary,
        "tuned_cells": tuned_cells,
    }


def _load_completed_p1_cells() -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int], dict[str, Any]], dict[str, dict[str, Any]]]:
    evals: dict[tuple[str, int], dict[str, Any]] = {}
    trains: dict[tuple[str, int], dict[str, Any]] = {}
    caches: dict[str, dict[str, Any]] = {}
    for ds in CANONICAL_DS_ORDER:
        cmf = CACHE_ROOT / ds / "cache_manifest.json"
        if cmf.exists():
            caches[ds] = read_json(cmf)
        for sd in SEEDS_5:
            ep = EVAL_ROOT / ds / f"s{sd}" / "eval_result.json"
            if ep.exists():
                evals[(ds, sd)] = read_json(ep)
            tp = MODELS_ROOT / ds / f"s{sd}" / "train_summary.json"
            if tp.exists():
                trains[(ds, sd)] = read_json(tp)
    return evals, trains, caches


def _build_cells_rows(
    evals: dict[tuple[str, int], dict[str, Any]],
    trains: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cname in CONFIGS_6:
        for ds in CANONICAL_DS_ORDER:
            for sd in SEEDS_5:
                ev = evals.get((ds, sd))
                if ev is None:
                    continue
                m = ev["metrics_by_config"][cname]
                tr = trains.get((ds, sd), {})
                rows.append({
                    "config": cname,
                    "dataset": ds,
                    "seed": sd,
                    "eval_universe": m["eval_universe"],
                    "n_gt_active": m["n_gt_active"],
                    "covered_eval_nodes": m["covered_eval_nodes"],
                    "uuid_coverage_rate": m["uuid_coverage_rate"],
                    "TP": m["TP"],
                    "FP": m["FP"],
                    "FN": m["FN"],
                    "TN": m["TN"],
                    "alerts_in_eval": m["alerts_in_eval"],
                    "alerts_outside_eval": m["alerts_outside_eval"],
                    "Precision": m["Precision"],
                    "Recall": m["Recall"],
                    "F1": m["F1"],
                    "MCC": m["MCC"],
                    "adp_pidsmaker": m["adp_pidsmaker"],
                    "adp_tie_safe": m["adp_tie_safe"],
                    "ap_full": m["ap_full"],
                    "oracle_mcc": m["oracle_mcc"],
                    "adp_online_queue_q0": m["adp_online_queue_q0"],
                    "adp_online_queue_q1": m["adp_online_queue_q1"],
                    "n_scenarios_detected": m["n_scenarios_detected"],
                    "n_scenarios_total": m["n_scenarios_total"],
                    "scenarios_detected": m["scenarios_detected"],
                    "subj_TP": m["subj_TP"],
                    "subj_FP": m["subj_FP"],
                    "file_TP": m["file_TP"],
                    "file_FP": m["file_FP"],
                    "net_TP": m["net_TP"],
                    "net_FP": m["net_FP"],
                    "t1_TP": m["t1_TP"],
                    "t1_FP": m["t1_FP"],
                    "t2_TP": m["t2_TP"],
                    "t2_FP": m["t2_FP"],
                    "thr": round(float(m["thr"]), 6),
                    "tau": round(float(m["tau"]), 6),
                    "tw": round(float(m["tw"]), 6),
                    "max_co_test": round(float(m["max_co_test"]), 6),
                    "max_si_test": round(float(m["max_si_test"]), 6),
                    "n_candidates_corrob": m["n_candidates_corrob"],
                    "all_zero_pred": m["all_zero_pred"],
                    "zero_tp_run": m["zero_tp_run"],
                    "train_wall_sec": tr.get("train_wall_sec", ""),
                    "val_infer_sec": tr.get("val_infer_sec", ""),
                    "test_infer_sec": tr.get("test_infer_sec", ""),
                    "val_cal_wall_s": m.get("val_cal_wall_s", ""),
                    "stream_eval_wall_s": m.get("stream_eval_wall_s", ""),
                    "train_peak_vram_res_mib": tr.get("train_peak_vram_res_mib", ""),
                    "infer_peak_vram_res_mib": tr.get("infer_peak_vram_res_mib", ""),
                    "train_peak_rss_mib": tr.get("train_peak_rss_mib", ""),
                    "eval_peak_rss_mib": m.get("eval_peak_rss_mib", ""),
                    "measurement_scope": "single_process_isolated_train_gpu_and_eval_cpu_subprocs",
                    "alerts_sha256": m["alerts_sha256"],
                })
    return rows


def _build_summary_rows(
    cell_rows: list[dict[str, Any]],
    ref9g: dict[str, Any],
) -> list[dict[str, Any]]:
    by_cfg: dict[str, list[dict[str, Any]]] = {c: [] for c in CONFIGS_6}
    for r in cell_rows:
        by_cfg[r["config"]].append(r)

    cells9 = ref9g["cells"]
    out_rows: list[dict[str, Any]] = []

    def _agg_subset(
        row_type: str,
        cfg: str,
        ds_label: str,
        subset_ds: tuple[str, ...],
        crows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        lookup = {(r["dataset"], int(r["seed"])): r for r in crows}
        complete_seeds = [s for s in SEEDS_5 if all((d, s) in lookup for d in subset_ds)]

        def _seed_macro(key: str) -> tuple[float, float]:
            vals = [float(np.mean([float(lookup[(d, s)][key]) for d in subset_ds])) for s in complete_seeds]
            return _mean_std(vals)

        mcc_m, mcc_sd = _seed_macro("MCC")
        p_m, p_sd = _seed_macro("Precision")
        r_m, r_sd = _seed_macro("Recall")
        f1_m, f1_sd = _seed_macro("F1")
        adp_m, adp_sd = _seed_macro("adp_pidsmaker")
        ts_m, ts_sd = _seed_macro("adp_tie_safe")
        ap_m, ap_sd = _seed_macro("ap_full")
        oq_m, oq_sd = _seed_macro("adp_online_queue_q0")

        sub_list = [lookup[(d, s)] for s in complete_seeds for d in subset_ds] if complete_seeds else [r for r in crows if r["dataset"] in subset_ds]
        tp_sum = sum(int(r["TP"]) for r in sub_list)
        fp_sum = sum(int(r["FP"]) for r in sub_list)
        pooled_p = (tp_sum / float(tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else 0.0
        worst_r = max(sub_list, key=lambda r: int(r["FP"])) if sub_list else None
        hit_cells = sum(1 for r in sub_list if int(r["TP"]) > 0)
        sc_hit = sum(int(r["n_scenarios_detected"]) for r in sub_list)
        sc_tot = sum(int(r["n_scenarios_total"]) for r in sub_list)

        # Paired dMCC vs 9G Main & LowFP on complete_seeds
        paired_main_vals, paired_low_vals = [], []
        w_m = t_m = l_m = 0
        w_l = t_l = l_l = 0
        for s in complete_seeds:
            m_cfg = float(np.mean([float(lookup[(d, s)]["MCC"]) for d in subset_ds]))
            m_9m = float(np.mean([float(cells9[("M+G4_pair+G3_L", d, s)]["MCC"]) for d in subset_ds]))
            m_9l = float(np.mean([float(cells9[("B+G4_pair+G3_L", d, s)]["MCC"]) for d in subset_ds]))
            dm = m_cfg - m_9m
            dl = m_cfg - m_9l
            paired_main_vals.append(dm)
            paired_low_vals.append(dl)
            if dm > 1e-12: w_m += 1
            elif dm < -1e-12: l_m += 1
            else: t_m += 1
            if dl > 1e-12: w_l += 1
            elif dl < -1e-12: l_l += 1
            else: t_l += 1

        dm_mu, dm_sd = _mean_std(paired_main_vals)
        dl_mu, dl_sd = _mean_std(paired_low_vals)

        return {
            "row_type": row_type,
            "config": cfg,
            "dataset": ds_label,
            "cells_done": f"{len(sub_list)}/{len(subset_ds)*5}",
            "complete_seeds": f"{len(complete_seeds)}/5",
            "MCC_mean": round(mcc_m, 6),
            "MCC_std": round(mcc_sd, 6),
            "Precision_mean": round(p_m, 6),
            "Precision_std": round(p_sd, 6),
            "Recall_mean": round(r_m, 6),
            "Recall_std": round(r_sd, 6),
            "F1_mean": round(f1_m, 6),
            "F1_std": round(f1_sd, 6),
            "ADP_mean": round(adp_m, 6),
            "ADP_std": round(adp_sd, 6),
            "TieSafe_ADP_mean": round(ts_m, 6),
            "TieSafe_ADP_std": round(ts_sd, 6),
            "AP_mean": round(ap_m, 6),
            "AP_std": round(ap_sd, 6),
            "OnlineQueue_ADP_mean": round(oq_m, 6),
            "OnlineQueue_ADP_std": round(oq_sd, 6),
            "TP_sum": tp_sum,
            "FP_sum": fp_sum,
            "pooled_Precision": round(pooled_p, 6),
            "worst_FP": int(worst_r["FP"]) if worst_r else 0,
            "worst_FP_cell": f"{worst_r['dataset']}:S{worst_r['seed']}" if worst_r else "",
            "hit_cells": f"{hit_cells}/{len(sub_list)}",
            "scenes_hit": f"{sc_hit}/{sc_tot}",
            "paired_dMCC_vs_9G_Main_mean": round(dm_mu, 6) if paired_main_vals else "",
            "paired_dMCC_vs_9G_Main_std": round(dm_sd, 6) if paired_main_vals else "",
            "wtl_vs_9G_Main": f"{w_m}/{t_m}/{l_m}" if paired_main_vals else "",
            "paired_dMCC_vs_9G_LowFP_mean": round(dl_mu, 6) if paired_low_vals else "",
            "paired_dMCC_vs_9G_LowFP_std": round(dl_sd, 6) if paired_low_vals else "",
            "wtl_vs_9G_LowFP": f"{w_l}/{t_l}/{l_l}" if paired_low_vals else "",
        }

    ds_no_theia_e3 = tuple(d for d in CANONICAL_DS_ORDER if d != "THEIA_E3")
    ds_no_cs_e3 = tuple(d for d in CANONICAL_DS_ORDER if d != "CLEARSCOPE_E3")

    for cfg in CONFIGS_6:
        crows = by_cfg[cfg]
        if not crows:
            continue
        out_rows.append(_agg_subset("macro_6ds_5seed", cfg, "MACRO_6DS", CANONICAL_DS_ORDER, crows))
        out_rows.append(_agg_subset("macro_5ds_no_THEIA_E3", cfg, "MACRO_5DS_NO_THEIA_E3", ds_no_theia_e3, crows))
        out_rows.append(_agg_subset("macro_5ds_no_CLEARSCOPE_E3", cfg, "MACRO_5DS_NO_CLEARSCOPE_E3", ds_no_cs_e3, crows))
        for ds in CANONICAL_DS_ORDER:
            out_rows.append(_agg_subset("per_dataset_5seed", cfg, ds, (ds,), crows))

    return out_rows


def write_pilot_s0_md(
    evals: dict[tuple[str, int], dict[str, Any]],
    trains: dict[tuple[str, int], dict[str, Any]],
    caches: dict[str, dict[str, Any]],
    ref9g: dict[str, Any],
) -> None:
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    done_s0 = [ds for ds in S0_DATASET_ORDER if (ds, 0) in evals]
    lines = [
        "# Pilot S0 快报｜TC6 统一协议下 F2/P1 vs MSTC 9G（Seed 0 逐集对账）",
        "",
        f"> **更新时间**：`{now_s}`｜**S0 完成进度**：`{len(done_s0)}/6`（顺序：`{' → '.join(S0_DATASET_ORDER)}`）",
        "> **说明**：S0 计入正式 30 格，看到 S0 后不改方法；系统自动续跑 S1–S4。",
        "",
        "## 1. S0 逐集核心对比（主系统 `P1/H-no-floor`、`P0/H-no-floor`、`P1(frozen-P0-thr)` vs 9G Main / LowFP）",
        "",
        "| 数据集 (S0) | `P1/H-no-floor` TP/FP (MCC / Sc / ADP) | `P0/H-no-floor` TP/FP (MCC / Sc) | `P1(frz-P0)` TP/FP (MCC) | `P1/H` TP/FP (MCC) | `P1/S4_rob` TP/FP (MCC) | 9G Main TP/FP (MCC / Sc) | 9G LowFP TP/FP (MCC / Sc) | ΔMCC (`P1/H-nf − 9G Main`) |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    cells9 = ref9g["cells"]
    p1_mccs, p0_mccs, g9m_mccs, g9l_mccs = [], [], [], []
    p1_tp = p1_fp = p0_tp = p0_fp = g9m_tp = g9m_fp = g9l_tp = g9l_fp = 0
    for ds in S0_DATASET_ORDER:
        r9m = cells9[("M+G4_pair+G3_L", ds, 0)]
        r9l = cells9[("B+G4_pair+G3_L", ds, 0)]
        if (ds, 0) not in evals:
            lines.append(
                f"| `{ds}` | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | "
                f"`{r9m['TP']}/{r9m['FP']}` (`{float(r9m['MCC']):.4f}`, `{r9m['scenes']}/{r9m['scenes_total']}`) | "
                f"`{r9l['TP']}/{r9l['FP']}` (`{float(r9l['MCC']):.4f}`, `{r9l['scenes']}/{r9l['scenes_total']}`) | — |"
            )
            continue
        ms = evals[(ds, 0)]["metrics_by_config"]
        m1 = ms["P1/H-no-floor"]
        m0 = ms["P0/H-no-floor"]
        mf = ms["P1/H-no-floor(frozen-P0-thr)"]
        mh = ms["P1/H"]
        m4 = ms["P1/S4_robust"]
        dm = float(m1["MCC"]) - float(r9m["MCC"])
        p1_mccs.append(float(m1["MCC"])); p0_mccs.append(float(m0["MCC"]))
        g9m_mccs.append(float(r9m["MCC"])); g9l_mccs.append(float(r9l["MCC"]))
        p1_tp += int(m1["TP"]); p1_fp += int(m1["FP"])
        p0_tp += int(m0["TP"]); p0_fp += int(m0["FP"])
        g9m_tp += int(r9m["TP"]); g9m_fp += int(r9m["FP"])
        g9l_tp += int(r9l["TP"]); g9l_fp += int(r9l["FP"])
        lines.append(
            f"| `{ds}` | `{m1['TP']}/{m1['FP']}` (`{m1['MCC']:.4f}`, `{m1['n_scenarios_detected']}/{m1['n_scenarios_total']}`, `{m1['adp_pidsmaker']:.3f}`) | "
            f"`{m0['TP']}/{m0['FP']}` (`{m0['MCC']:.4f}`, `{m0['n_scenarios_detected']}/{m0['n_scenarios_total']}`) | "
            f"`{mf['TP']}/{mf['FP']}` (`{mf['MCC']:.4f}`) | "
            f"`{mh['TP']}/{mh['FP']}` (`{mh['MCC']:.4f}`) | "
            f"`{m4['TP']}/{m4['FP']}` (`{m4['MCC']:.4f}`) | "
            f"`{r9m['TP']}/{r9m['FP']}` (`{float(r9m['MCC']):.4f}`, `{r9m['scenes']}/{r9m['scenes_total']}`) | "
            f"`{r9l['TP']}/{r9l['FP']}` (`{float(r9l['MCC']):.4f}`, `{r9l['scenes']}/{r9l['scenes_total']}`) | "
            f"`{dm:+.4f}` |"
        )
    if done_s0:
        lines.append(
            f"| **已完成 {len(done_s0)}/6 宏均/累计** | `{p1_tp}/{p1_fp}` (`{np.mean(p1_mccs):.4f}`) | "
            f"`{p0_tp}/{p0_fp}` (`{np.mean(p0_mccs):.4f}`) | — | — | — | "
            f"`{g9m_tp}/{g9m_fp}` (`{np.mean(g9m_mccs):.4f}`) | "
            f"`{g9l_tp}/{g9l_fp}` (`{np.mean(g9l_mccs):.4f}`) | `{np.mean(p1_mccs)-np.mean(g9m_mccs):+.4f}` |"
        )

    lines.extend(["", "## 2. `THEIA_E3 S0` 未来截断前缀因果一致性验证", ""])
    if ("THEIA_E3", 0) in evals and evals[("THEIA_E3", 0)].get("prefix_causality_audit"):
        pa = evals[("THEIA_E3", 0)]["prefix_causality_audit"]
        lines.append(f"- **状态**：`all_passed = {pa['all_passed']}`（共 `{pa['n_checks']}` 项检查）")
        lines.append("")
        lines.append("| 截断点 | 配置 | 全流≤T告警数 | 前缀告警数 | 缺/多告警 | 未闭窗强刷 | 时间戳差 | 层级差 | 最大分数误差 | 通过 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for ck in pa["checks"]:
            lines.append(
                f"| `{ck['cutoff_label']}` | `{ck['config']}` | `{ck['n_full_le_cutoff']}` | `{ck['n_prefix']}` | "
                f"`{ck['missing']}/{ck['extra']}` | `{ck['unclosed_force_flush']}` | `{ck['ts_diffs']}` | "
                f"`{ck['tier_diffs']}` | `{ck['max_score_err']:.2e}` | `{ck['passed']}` |"
            )
    else:
        lines.append("- *PENDING (`THEIA_E3 S0` 尚未完成)*")

    lines.extend(["", "## 3. POT 边样本规模与校准诊断（重点核查 `CLEARSCOPE_E5`）", ""])
    lines.append("| 数据集 (S0) | 校准项 | 折/块 | `lower_arg` | 拟合边数 `n` | 超阈尾部 `n_tail` | `raw_sigma` | `eff_sigma` | 下界绑定 | 回退 | `tw` | `thr(P1)` | `tau` |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in S0_DATASET_ORDER:
        if (ds, 0) not in evals:
            continue
        cd = evals[(ds, 0)]["cal_diag"]
        for ck in ("H-no-floor", "H"):
            thr_p1 = cd[ck].get("thr_P1", "")
            tau_v = cd[ck].get("tau", "")
            for fd in cd[ck]["folds"]:
                lines.append(
                    f"| `{ds}` | `{ck}` | `{fd['fold']}` | `{fd['lower_arg']}` | `{fd['n_edges_fit']:,}` | "
                    f"`{fd['n_tail_exceed']:,}` | `{fd['raw_sigma']:.5f}` | `{fd['effective_sigma']:.5f}` | "
                    f"`{fd['floor_hit']}` | `{fd['used_fallback']}` | `{fd['weak']:.4f}` | `{thr_p1:.4f}` | `{tau_v:.4f}` |"
                )
        for blk in cd["S4_robust"]["blocks"]:
            lines.append(
                f"| `{ds}` | `S4_robust` | `b{blk['block']}` | `{blk['lower_arg']}` | `{blk['n_edges_fit']:,}` | "
                f"`{blk['n_tail_exceed']:,}` | `{blk['raw_sigma']:.5f}` | `{blk['effective_sigma']:.5f}` | "
                f"`{blk['floor_hit']}` | `{blk['used_fallback']}` | `{blk['weak']:.4f}` | "
                f"`{cd['S4_robust']['thr_P1']:.4f}` | `{cd['S4_robust']['tau']:.4f}` |"
            )

    lines.extend(["", "## 4. R10-M 维度、参数量与自环过滤对账（S0）", ""])
    lines.append("| 数据集 | F2 `in/out` 维 | 参数量 | View C 维 | TEST 移除自环数 | 仅自环节点(全/GT) | P1 覆盖 `eval_universe` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for ds in S0_DATASET_ORDER:
        tr = trains.get((ds, 0))
        cmf = caches.get(ds)
        ev = evals.get((ds, 0))
        if not cmf:
            continue
        rec = cmf["p3_reconciliation"]
        sl_gt = ev["self_loop_only_test_audit"]["n_self_loop_only_gt"] if ev else "PENDING"
        sl_tot = cmf["duckdb_interval"]["splits"]["test"]["self_loop_only_nodes"]
        sl_drop = cmf["duckdb_interval"]["splits"]["test"]["dropped_self_loops"]
        dim_s = f"{tr['mlp_in_dim']}/{tr['mlp_out_dim']}" if tr else "392/10"
        np_s = f"{tr['num_params']:,}" if tr else "PENDING"
        lines.append(
            f"| `{ds}` | `{dim_s}` | `{np_s}` | `{cmf['features_and_views']['viewc_dim']}` | "
            f"`{sl_drop:,}` | `{sl_tot:,}` / `{sl_gt}` | `{rec['test_node_overlap']['p1_coverage_of_eval_universe']:.6f}` |"
        )

    (OUT_ROOT / "pilot_s0.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report_zh_md(
    cell_rows: list[dict[str, Any]],
    sum_rows: list[dict[str, Any]],
    evals: dict[tuple[str, int], dict[str, Any]],
    trains: dict[tuple[str, int], dict[str, Any]],
    caches: dict[str, dict[str, Any]],
    ref9g: dict[str, Any],
    ext_bl: dict[str, Any],
) -> None:
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_cells_done = len(evals)
    sum_map = {(r["row_type"], r["config"], r["dataset"]): r for r in sum_rows}
    m9_main = ref9g["macro"]["M+G4_pair+G3_L"]
    m9_low = ref9g["macro"]["B+G4_pair+G3_L"]

    def _fmt_ms(r: dict[str, Any] | None, k: str) -> str:
        if not r:
            return "PENDING"
        return f"{float(r[k + '_mean']):.6f} ± {float(r[k + '_std']):.6f}"

    r_p1 = sum_map.get(("macro_6ds_5seed", "P1/H-no-floor", "MACRO_6DS"))
    r_p0 = sum_map.get(("macro_6ds_5seed", "P0/H-no-floor", "MACRO_6DS"))
    r_p1_no_te3 = sum_map.get(("macro_5ds_no_THEIA_E3", "P1/H-no-floor", "MACRO_5DS_NO_THEIA_E3"))
    r_p0_no_te3 = sum_map.get(("macro_5ds_no_THEIA_E3", "P0/H-no-floor", "MACRO_5DS_NO_THEIA_E3"))
    r_p1_no_cse3 = sum_map.get(("macro_5ds_no_CLEARSCOPE_E3", "P1/H-no-floor", "MACRO_5DS_NO_CLEARSCOPE_E3"))
    r_p0_no_cse3 = sum_map.get(("macro_5ds_no_CLEARSCOPE_E3", "P0/H-no-floor", "MACRO_5DS_NO_CLEARSCOPE_E3"))
    r_frz = sum_map.get(("macro_6ds_5seed", "P1/H-no-floor(frozen-P0-thr)", "MACRO_6DS"))
    r_p1_h = sum_map.get(("macro_6ds_5seed", "P1/H", "MACRO_6DS"))
    r_p0_h = sum_map.get(("macro_6ds_5seed", "P0/H", "MACRO_6DS"))
    r_p1_s4 = sum_map.get(("macro_6ds_5seed", "P1/S4_robust", "MACRO_6DS"))

    # Compute P1 vs P0 paired dMCC on full 6ds and without CLEARSCOPE_E3
    def _paired_cfg(c_a: str, c_b: str, ds_subset: tuple[str, ...]) -> tuple[str, str]:
        lk = {(r["config"], r["dataset"], int(r["seed"])): r for r in cell_rows}
        cs = [s for s in SEEDS_5 if all((c_a, d, s) in lk and (c_b, d, s) in lk for d in ds_subset)]
        if not cs:
            return "PENDING", "—"
        diffs = []
        w = t = l = 0
        for s in cs:
            va = float(np.mean([float(lk[(c_a, d, s)]["MCC"]) for d in ds_subset]))
            vb = float(np.mean([float(lk[(c_b, d, s)]["MCC"]) for d in ds_subset]))
            d = va - vb
            diffs.append(d)
            if d > 1e-12: w += 1
            elif d < -1e-12: l += 1
            else: t += 1
        mu, sd = _mean_std(diffs)
        return f"{mu:+.6f} ± {sd:.6f}", f"{w}/{t}/{l}"

    d_p1_p0_6, wtl_p1_p0_6 = _paired_cfg("P1/H-no-floor", "P0/H-no-floor", CANONICAL_DS_ORDER)
    d_p1_p0_5, wtl_p1_p0_5 = _paired_cfg("P1/H-no-floor", "P0/H-no-floor", tuple(d for d in CANONICAL_DS_ORDER if d != "CLEARSCOPE_E3"))
    d_frz_p0_6, wtl_frz_p0_6 = _paired_cfg("P1/H-no-floor(frozen-P0-thr)", "P0/H-no-floor", CANONICAL_DS_ORDER)
    d_p1_frz_6, wtl_p1_frz_6 = _paired_cfg("P1/H-no-floor", "P1/H-no-floor(frozen-P0-thr)", CANONICAL_DS_ORDER)

    # Automatic route recommendation based strictly on observed numbers once >= 30 cells done
    if n_cells_done < 30 or not (r_p1 and r_p0 and r_p1_no_te3 and r_frz):
        route_rec = f"实验进行中（当前完成 `{n_cells_done}/30` 格），待全部 30 格完成后自动给出最终路线结论。"
    else:
        p1_beats_9g = float(r_p1["MCC_mean"]) > float(m9_main["MCC_macro_mean"]) and r_p1["wtl_vs_9G_Main"].startswith(("4/", "5/"))
        p0_beats_9g = float(r_p0["MCC_mean"]) > float(m9_main["MCC_macro_mean"]) and r_p0["wtl_vs_9G_Main"].startswith(("4/", "5/"))
        p1_no_te3_adv = r_p1_no_te3["paired_dMCC_vs_9G_Main_mean"] != "" and float(r_p1_no_te3["paired_dMCC_vs_9G_Main_mean"]) > 0.0
        p1_beats_p0_no_cs = (float(r_p1_no_cse3["MCC_mean"]) > float(r_p0_no_cse3["MCC_mean"])) if (r_p1_no_cse3 and r_p0_no_cse3) else False
        s4_better = bool(r_p1_s4 and float(r_p1_s4["MCC_mean"]) > float(r_p1["MCC_mean"]) + 0.01)
        if p1_beats_9g and p1_no_te3_adv and p1_beats_p0_no_cs:
            route_rec = "**建议路线：保留 `F2+P1`**（`P1/H-no-floor` 相对 9G Main/LowFP 在 6 集及去 `THEIA_E3` 5 集均稳定领先，且 `P1` 在去 `CLEARSCOPE_E3` 后仍对 `P0` 保持正向增益）。"
        elif (p1_beats_9g or p0_beats_9g) and not p1_beats_p0_no_cs:
            route_rec = "**建议路线：保留 `F2` 但重定位 `D1`**（`F2` 骨干相对 9G 具竞争力，但 `D1` 去掉 `CLEARSCOPE_E3` 后未展现稳定净增益或存在阈值下移副作用，应结合 `frozen-P0-thr` 拆解重定位 `D1`）。"
        elif s4_better and float(r_p1_s4["MCC_mean"]) > float(m9_main["MCC_macro_mean"]):
            route_rec = "**建议路线：保留 `F2` 改校准**（`F2` 骨干在 `S4_robust` 稳健折外校准下明显优于 `H-no-floor` 并领先 9G）。"
        else:
            route_rec = "**建议路线：恢复 `MSTC`（9G 主系统 / 低误报工作点）**（在统一 TC6 协议下，重训的 `F2+P1/P0` 未能相对 9G Main/LowFP 形成稳定全面优势，或在去掉 `THEIA_E3` 后优势消失/误报代价过高）。"

    lines = [
        "# TC6 统一协议下 F2/P1 重训与对标 MSTC 9G 终版实验报告",
        "",
        f"> **更新时间**：`{now_s}`｜**完成进度**：`{n_cells_done}/30` 格（6 集 × 5 种子，纯节点级检测）",
        f"> **隔离输出目录**：`{OUT_ROOT}`",
        "",
        "## 0. 首屏核心结论与路线建议",
        "",
        f"- **路线建议**：{route_rec}",
        "",
        "### ① `P1/H-no-floor` 与 `P0/H-no-floor` 相对 MSTC 9G Main / LowFP 是否稳定领先？去掉 `THEIA_E3` 后如何？代价在哪？",
        "",
    ]

    if r_p1 and r_p0:
        lines.extend([
            f"- **6 集 5 种子等权宏均 MCC**：",
            f"  - `P1/H-no-floor`：**`{_fmt_ms(r_p1, 'MCC')}`**（累计 `TP/FP = {r_p1['TP_sum']}/{r_p1['FP_sum']}`，最差格 FP=`{r_p1['worst_FP']}` `{r_p1['worst_FP_cell']}`，命中格 `{r_p1['hit_cells']}`，场景 `{r_p1['scenes_hit']}`，ADP=`{r_p1['ADP_mean']:.4f}`）。",
            f"  - `P0/H-no-floor`：**`{_fmt_ms(r_p0, 'MCC')}`**（累计 `TP/FP = {r_p0['TP_sum']}/{r_p0['FP_sum']}`，最差格 FP=`{r_p0['worst_FP']}` `{r_p0['worst_FP_cell']}`，命中格 `{r_p0['hit_cells']}`，场景 `{r_p0['scenes_hit']}`）。",
            f"  - 对照 **9G Main (`M+G4_pair+G3_L`)**：`{float(m9_main['MCC_macro_mean']):.6f} ± {float(m9_main['MCC_macro_std']):.6f}`（`260/838`，最差 FP=`125`，`30/30` 格，`54/60` 场景）；**9G LowFP (`B+G4_pair+G3_L`)**：`{float(m9_low['MCC_macro_mean']):.6f} ± {float(m9_low['MCC_macro_std']):.6f}`（`217/544`，最差 FP=`39`，`30/30` 格，`54/60` 场景）。",
            f"  - 5 种子配对 `ΔMCC`：`P1/H-no-floor` vs 9G Main = **`{r_p1['paired_dMCC_vs_9G_Main_mean']} ± {r_p1['paired_dMCC_vs_9G_Main_std']}`** (`W/T/L={r_p1['wtl_vs_9G_Main']}`)；vs 9G LowFP = **`{r_p1['paired_dMCC_vs_9G_LowFP_mean']} ± {r_p1['paired_dMCC_vs_9G_LowFP_std']}`** (`W/T/L={r_p1['wtl_vs_9G_LowFP']}`)。",
            f"  - 5 种子配对 `ΔMCC`：`P0/H-no-floor` vs 9G Main = **`{r_p0['paired_dMCC_vs_9G_Main_mean']} ± {r_p0['paired_dMCC_vs_9G_Main_std']}`** (`W/T/L={r_p0['wtl_vs_9G_Main']}`)；vs 9G LowFP = **`{r_p0['paired_dMCC_vs_9G_LowFP_mean']} ± {r_p0['paired_dMCC_vs_9G_LowFP_std']}`** (`W/T/L={r_p0['wtl_vs_9G_LowFP']}`)。",
            f"- **去掉 `THEIA_E3`（其余 5 集宏均）**：",
            f"  - `P1/H-no-floor`：`{_fmt_ms(r_p1_no_te3, 'MCC')}`（相对 9G Main `ΔMCC = {r_p1_no_te3['paired_dMCC_vs_9G_Main_mean']} ± {r_p1_no_te3['paired_dMCC_vs_9G_Main_std']}`，`W/T/L={r_p1_no_te3['wtl_vs_9G_Main']}`；相对 9G LowFP `ΔMCC = {r_p1_no_te3['paired_dMCC_vs_9G_LowFP_mean']} ± {r_p1_no_te3['paired_dMCC_vs_9G_LowFP_std']}`，`W/T/L={r_p1_no_te3['wtl_vs_9G_LowFP']}`）。",
            f"  - `P0/H-no-floor`：`{_fmt_ms(r_p0_no_te3, 'MCC')}`（相对 9G Main `ΔMCC = {r_p0_no_te3['paired_dMCC_vs_9G_Main_mean']} ± {r_p0_no_te3['paired_dMCC_vs_9G_Main_std']}`，`W/T/L={r_p0_no_te3['wtl_vs_9G_Main']}`）。",
        ])
    else:
        lines.append("- *等待全部 6 集完成至少 1 个完整种子后自动填充。*")

    lines.extend([
        "",
        "### ② 同校准下 `P1` 相对 `P0` 去掉 `CLEARSCOPE_E3` 后是否仍有稳定增益？`D1` 直接抑噪 vs 阈值下移拆解",
        "",
        f"- **全 6 集 `P1/H-no-floor` vs `P0/H-no-floor`**：配对 `ΔMCC = {d_p1_p0_6}` (`W/T/L={wtl_p1_p0_6}`)。",
        f"- **去掉 `CLEARSCOPE_E3`（5 集）`P1/H-no-floor` vs `P0/H-no-floor`**：配对 `ΔMCC = {d_p1_p0_5}` (`W/T/L={wtl_p1_p0_5}`)。",
    ])
    if r_p0 and r_frz and r_p1:
        lines.extend([
            f"- **严格双阶段拆解（借助 `P1/H-no-floor(frozen-P0-thr)` 全流式重放）**：",
            f"  1. **`D1` 纯直接抑噪效应**（`P1(frozen-P0-thr)` vs `P0/H-no-floor`，同阈值）：TP/FP `{r_p0['TP_sum']}/{r_p0['FP_sum']} → {r_frz['TP_sum']}/{r_frz['FP_sum']}`（`ΔTP={r_frz['TP_sum']-r_p0['TP_sum']:+d}, ΔFP={r_frz['FP_sum']-r_p0['FP_sum']:+d}`），配对 `ΔMCC = {d_frz_p0_6}` (`W/T/L={wtl_frz_p0_6}`)。",
            f"  2. **VAL 阈值迁移副作用**（`P1/H-no-floor` vs `P1(frozen-P0-thr)`，同 `D1` 仅阈值重拟合）：TP/FP `{r_frz['TP_sum']}/{r_frz['FP_sum']} → {r_p1['TP_sum']}/{r_p1['FP_sum']}`（`ΔTP={r_p1['TP_sum']-r_frz['TP_sum']:+d}, ΔFP={r_p1['FP_sum']-r_frz['FP_sum']:+d}`），配对 `ΔMCC = {d_p1_frz_6}` (`W/T/L={wtl_p1_frz_6}`)。",
        ])

    # Table 1: 6-config summary + 9G Main/LowFP
    lines.extend([
        "",
        "## 1. 六组共享分数配置总表 vs MSTC 9G（6 集 × 5 种子）",
        "",
        "| 方法 / 配置 | 完成格 | 6 集宏均 MCC (5s) | 累计 TP/FP | 汇总 P | 最差格 FP | 命中格 | 场景 | 全期 ADP / TieSafe / AP | 在线队列 ADP | 配对 ΔMCC vs 9G Main (W/T/L) | 配对 ΔMCC vs 9G LowFP (W/T/L) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **MSTC 9G Main** (`M+G4+G3`) | `30/30` | `{float(m9_main['MCC_macro_mean']):.6f} ± {float(m9_main['MCC_macro_std']):.6f}` | `260/838` | `0.2368` | `125` (`CADETS_E5:S1`) | `30/30` | `54/60` | `0.5197 / 0.5187 / 0.0558` | — | — | — |",
        f"| **MSTC 9G LowFP** (`B+G4+G3`) | `30/30` | `{float(m9_low['MCC_macro_mean']):.6f} ± {float(m9_low['MCC_macro_std']):.6f}` | `217/544` | `0.2852` | `39` (`THEIA_E5:S0`) | `30/30` | `54/60` | `0.5197 / 0.5187 / 0.0558` | — | — | — |",
    ])
    for cfg in CONFIGS_6:
        r = sum_map.get(("macro_6ds_5seed", cfg, "MACRO_6DS"))
        if not r:
            continue
        lines.append(
            f"| `{cfg}` | `{r['cells_done']}` | `{r['MCC_mean']:.6f} ± {r['MCC_std']:.6f}` | "
            f"`{r['TP_sum']}/{r['FP_sum']}` | `{r['pooled_Precision']:.4f}` | `{r['worst_FP']}` (`{r['worst_FP_cell']}`) | "
            f"`{r['hit_cells']}` | `{r['scenes_hit']}` | "
            f"`{r['ADP_mean']:.4f} / {r['TieSafe_ADP_mean']:.4f} / {r['AP_mean']:.4f}` | `{r['OnlineQueue_ADP_mean']:.4f}` | "
            f"`{r['paired_dMCC_vs_9G_Main_mean']}` (`{r['wtl_vs_9G_Main']}`) | "
            f"`{r['paired_dMCC_vs_9G_LowFP_mean']}` (`{r['wtl_vs_9G_LowFP']}`) |"
        )

    # Table 2: Per-dataset breakdown for P1/H-no-floor, P0/H-no-floor, P1(frz), 9G Main, 9G LowFP
    lines.extend([
        "",
        "## 2. 逐数据集 5 种子结果对账",
        "",
        "| 数据集 | `P1/H-no-floor` MCC (TP/FP, Sc) | `P0/H-no-floor` MCC (TP/FP, Sc) | `P1(frz-P0)` MCC (TP/FP) | `P1/H` MCC (TP/FP) | `P1/S4_rob` MCC (TP/FP) | 9G Main MCC (TP/FP, Sc) | 9G LowFP MCC (TP/FP, Sc) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for ds in CANONICAL_DS_ORDER:
        def _ds_str(cfg: str, with_sc: bool = False) -> str:
            r = sum_map.get(("per_dataset_5seed", cfg, ds))
            if not r:
                return "PENDING"
            if with_sc:
                return f"`{r['MCC_mean']:.4f}±{r['MCC_std']:.4f}` (`{r['TP_sum']}/{r['FP_sum']}`, `{r['scenes_hit']}`)"
            return f"`{r['MCC_mean']:.4f}` (`{r['TP_sum']}/{r['FP_sum']}`)"
        c9m = [ref9g["cells"][("M+G4_pair+G3_L", ds, s)] for s in SEEDS_5]
        c9l = [ref9g["cells"][("B+G4_pair+G3_L", ds, s)] for s in SEEDS_5]
        m9m_mu, m9m_sd = _mean_std([float(x["MCC"]) for x in c9m])
        m9l_mu, m9l_sd = _mean_std([float(x["MCC"]) for x in c9l])
        tp9m, fp9m = sum(int(x["TP"]) for x in c9m), sum(int(x["FP"]) for x in c9m)
        tp9l, fp9l = sum(int(x["TP"]) for x in c9l), sum(int(x["FP"]) for x in c9l)
        sc9m = f"{sum(int(x['scenes']) for x in c9m)}/{sum(int(x['scenes_total']) for x in c9m)}"
        sc9l = f"{sum(int(x['scenes']) for x in c9l)}/{sum(int(x['scenes_total']) for x in c9l)}"
        lines.append(
            f"| `{ds}` | {_ds_str('P1/H-no-floor', True)} | {_ds_str('P0/H-no-floor', True)} | "
            f"{_ds_str('P1/H-no-floor(frozen-P0-thr)')} | {_ds_str('P1/H')} | {_ds_str('P1/S4_robust')} | "
            f"`{m9m_mu:.4f}±{m9m_sd:.4f}` (`{tp9m}/{fp9m}`, `{sc9m}`) | "
            f"`{m9l_mu:.4f}±{m9l_sd:.4f}` (`{tp9l}/{fp9l}`, `{sc9l}`) |"
        )

    # Table 3: Input alignment reconciliation table
    lines.extend([
        "",
        "## 3. 输入对齐对账表（TC6 P3 `R10-M` vs F2/P1 区间缓存）",
        "",
        "| 数据集 | 节点数一致 | 关系映射 | F2 `in/out` (参数量) | View C 维 | TRAIN 原始R10M/区间边 (自环移除) | VAL 原始R10M/区间边 (自环移除) | TEST 原始R10M/区间边 (P3尾窗差 / 自环移除) | TEST 仅自环节点(总/eval/GT) | TEST `eval_universe` 覆盖率 |",
        "|---|---|---|---|---:|---|---|---|---|---:|",
    ])
    for ds in CANONICAL_DS_ORDER:
        cmf = caches.get(ds)
        if not cmf:
            continue
        di = cmf["duckdb_interval"]
        rec = cmf["p3_reconciliation"]
        ov = rec["test_node_overlap"]
        tr_s0 = trains.get((ds, 0), {})
        ev_s0 = evals.get((ds, 0), {})
        sl_gt = ev_s0.get("self_loop_only_test_audit", {}).get("n_self_loop_only_gt", "NA")
        s_tr, s_va, s_te = di["splits"]["train"], di["splits"]["val"], di["splits"]["test"]
        r_te = rec["splits"]["test"]
        lines.append(
            f"| `{ds}` | `{rec['num_nodes_match']}` (`{di['num_nodes']:,}`) | `R10-M` (`FORK→CLONE`, fork={s_tr['raw_fork_events_mapped_to_clone']+s_va['raw_fork_events_mapped_to_clone']+s_te['raw_fork_events_mapped_to_clone']:,}) | "
            f"`{tr_s0.get('mlp_in_dim', 392)}/{tr_s0.get('mlp_out_dim', 10)}` (`{tr_s0.get('num_params', 'NA')}`) | `{cmf['features_and_views']['viewc_dim']}` | "
            f"`{s_tr['raw_r10m_events']:,}` / `{s_tr['interval_edges']:,}` (`-{s_tr['dropped_self_loops']:,}`) | "
            f"`{s_va['raw_r10m_events']:,}` / `{s_va['interval_edges']:,}` (`-{s_va['dropped_self_loops']:,}`) | "
            f"`{s_te['raw_r10m_events']:,}` / `{s_te['interval_edges']:,}` (尾窗差 `+{r_te['p3_tail_dropped_raw_events']:,}` / `-{s_te['dropped_self_loops']:,}`) | "
            f"`{ov['self_loop_only_total']}` / `{ov['self_loop_only_in_p3_eval_universe']}` / `{sl_gt}` | `{ov['p1_coverage_of_eval_universe']:.6f}` |"
        )

    # Table 4: Zero-detection cells list
    lines.extend([
        "",
        "## 4. 零检出格清单（`TP == 0` 或 `alerts == 0`，如实保留）",
        "",
        "| 配置 | 数据集 | 种子 | TP/FP | `max_co_test` | `max_si_test` | `thr` | `tau` | `tw` | 候选协作节点数 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    zero_rows = [r for r in cell_rows if int(r["zero_tp_run"]) == 1 or int(r["all_zero_pred"]) == 1]
    if zero_rows:
        for r in zero_rows:
            lines.append(
                f"| `{r['config']}` | `{r['dataset']}` | `S{r['seed']}` | `{r['TP']}/{r['FP']}` | "
                f"`{r['max_co_test']:.4f}` | `{r['max_si_test']:.4f}` | `{r['thr']:.4f}` | "
                f"`{r['tau']:.4f}` | `{r['tw']:.4f}` | `{r['n_candidates_corrob']}` |"
            )
    else:
        lines.append("| *无零检出格* | — | — | — | — | — | — | — | — | — |")

    # Table 5: Calibration sensitivity (H vs H-no-floor vs S4_robust) + floor binding stats
    lines.extend([
        "",
        "## 5. 校准敏感性表（`H` vs `H-no-floor` vs `S4_robust`）与下界绑定/回退统计",
        "",
        "| 配置 | 校准机制 | `lower` 参数 | 6 集 MCC (5s) | 累计 TP/FP | 最差 FP | 命中格 | 场景 | 跨全部已完成格下界绑定次数 / 回退次数 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cfg, mech, low_s, ck_diag in (
        ("P1/H-no-floor", "2-fold diurnal OOF", "explicit `None`", "H-no-floor"),
        ("P1/H", "2-fold diurnal OOF + shared floor", "`cal_full_std.sigma_tail_`", "H"),
        ("P1/S4_robust", "4-block chronological Winsorized POT", "explicit `None`", "S4_robust"),
        ("P0/H-no-floor", "2-fold diurnal OOF (D0)", "explicit `None`", "H-no-floor"),
        ("P0/H", "2-fold diurnal OOF + shared floor (D0)", "`cal_full_std.sigma_tail_`", "H"),
    ):
        r = sum_map.get(("macro_6ds_5seed", cfg, "MACRO_6DS"))
        if not r:
            continue
        fh_cnt = fb_cnt = tot_f = 0
        for ev in evals.values():
            cd = ev["cal_diag"][ck_diag]
            items = cd.get("folds", cd.get("blocks", []))
            for it in items:
                tot_f += 1
                fh_cnt += int(it.get("floor_hit", 0))
                fb_cnt += int(it.get("used_fallback", 0))
        lines.append(
            f"| `{cfg}` | {mech} | {low_s} | `{r['MCC_mean']:.6f} ± {r['MCC_std']:.6f}` | "
            f"`{r['TP_sum']}/{r['FP_sum']}` | `{r['worst_FP']}` | `{r['hit_cells']}` | `{r['scenes_hit']}` | "
            f"`{fh_cnt}/{tot_f}` / `{fb_cnt}/{tot_f}` |"
        )

    # Table 6: 7 External Baselines (Untuned 30/30 vs Tuned Completed Common-Cells)
    lines.extend([
        "",
        "## 6. 外部 7 基线对照分表（严格区分 `untuned` 与 `tuned` 口径，不等待、不补零）",
        "",
        "### 6.1 Untuned 统一零泄露 30/30 完整基线（来源：`20261221_5baselines_s1_s4/all8_5seed_summary.csv`）",
        "",
        "| 基线 (`untuned` / 统一预算零泄露) | 完成格 | 6 集宏均 MCC (5s) | 累计 TP/FP | 最差 FP | 命中格 | 场景 | ADP (PM6) / TieSafe / AP |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in ext_bl["untuned_summary"]:
        if r["method"] in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX_UNIFIED"):
            lines.append(
                f"| `{r['method']}` | `{r['cells_done']}` | `{float(r['MCC_mean']):.6f} ± {float(r['MCC_std']):.6f}` | "
                f"`{r['TP_sum']}/{r['FP_sum']}` | `{r['worst_FP']}` (`{r['worst_FP_cell']}`) | `{r['hit_cells']}` | "
                f"`{r['scenes_hit']}/{r['scenes_total']}` | "
                f"`{float(r['ADP_PM6_mean']):.4f} / {float(r['ADP_TieSafe_mean']):.4f} / {float(r['AP_mean']):.4f}` |"
            )

    lines.extend([
        "",
        "### 6.2 Tuned 队列已完成格共同格对比（来源：`20261222_all7_tuned_5seed/cells/` 快照，仅比较双方均已完成之共同格）",
        "",
        "> **口径标注**：`tuned` 队列为 PIDSMaker `--tuned` 配置（部分数据集含官方调优超参，与零泄露统一默认 `untuned` 分表列示；仅统计当前已完成格，缺失格不等待、不补零）。",
        "",
        "| 基线 (`tuned`) | 已完成格数 | 共同格数 (vs `P1/H-no-floor`) | Tuned 共同格均 MCC (TP/FP) | `P1/H-no-floor` 同格均 MCC (TP/FP) | 9G Main 同格均 MCC (TP/FP) |",
        "|---|---:|---:|---|---|---|",
    ])
    p1_lk = {(r["dataset"], int(r["seed"])): r for r in cell_rows if r["config"] == "P1/H-no-floor"}
    by_tm: dict[str, list[dict[str, Any]]] = {}
    for tc in ext_bl["tuned_cells"]:
        by_tm.setdefault(tc["method"], []).append(tc)
    for bl_name in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX"):
        tlist = by_tm.get(bl_name, [])
        common = [tc for tc in tlist if (tc["dataset"], int(tc["seed"])) in p1_lk]
        if not tlist:
            lines.append(f"| `{bl_name}` | `0/30` | `0` | — | — | — |")
        elif not common:
            tmcc = float(np.mean([x["MCC"] for x in tlist]))
            lines.append(
                f"| `{bl_name}` | `{len(tlist)}/30` | `0` | `{tmcc:.4f}` (`{sum(x['TP'] for x in tlist)}/{sum(x['FP'] for x in tlist)}`) | *待 P1 对应格完成* | — |"
            )
        else:
            tmcc = float(np.mean([x["MCC"] for x in common]))
            p1_c = [p1_lk[(x["dataset"], int(x["seed"]))] for x in common]
            g9_c = [ref9g["cells"][("M+G4_pair+G3_L", x["dataset"], int(x["seed"]))] for x in common]
            lines.append(
                f"| `{bl_name}` | `{len(tlist)}/30` | `{len(common)}` | "
                f"`{tmcc:.4f}` (`{sum(x['TP'] for x in common)}/{sum(x['FP'] for x in common)}`) | "
                f"`{np.mean([float(x['MCC']) for x in p1_c]):.4f}` (`{sum(int(x['TP']) for x in p1_c)}/{sum(int(x['FP']) for x in p1_c)}`) | "
                f"`{np.mean([float(x['MCC']) for x in g9_c]):.4f}` (`{sum(int(x['TP']) for x in g9_c)}/{sum(int(x['FP']) for x in g9_c)}`) |"
            )

    lines.extend([
        "",
        "## 7. 断点恢复与监控命令",
        "",
        "```bash",
        "# 查看 tmux 实时运行窗口",
        "tmux attach -t p1_tc6",
        "",
        "# 查看主日志与断点状态",
        f"tail -n 50 {OUT_ROOT}/logs/runner.log",
        f"cat {OUT_ROOT}/state.json",
        "",
        "# 若因磁盘红线或意外中断，原位断点续跑（已完成的 cache/train/eval 自动跳过）",
        f"tmux new-session -d -s p1_tc6 'python -u {OUT_ROOT}/scripts/run_p1_tc6_queue.py >> {OUT_ROOT}/logs/runner.log 2>&1'",
        "```",
    ])
    (OUT_ROOT / "REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compile_all(*, pilot_only: bool = False) -> None:
    evals, trains, caches = _load_completed_p1_cells()
    ref9g = _load_9g_reference()
    write_pilot_s0_md(evals, trains, caches, ref9g)
    if pilot_only:
        log(f"[REPORT] Updated {OUT_ROOT / 'pilot_s0.md'} (S0 done: {sum(1 for d in S0_DATASET_ORDER if (d, 0) in evals)}/6)")
        return

    cell_rows = _build_cells_rows(evals, trains)
    sum_rows = _build_summary_rows(cell_rows, ref9g)
    ext_bl = _load_external_baselines_completed()

    write_csv(OUT_ROOT / "cells.csv", cell_rows)
    write_csv(OUT_ROOT / "summary.csv", sum_rows)
    write_report_zh_md(cell_rows, sum_rows, evals, trains, caches, ref9g, ext_bl)
    log(
        f"[REPORT] Compiled pilot_s0.md, cells.csv ({len(cell_rows)} rows), "
        f"summary.csv ({len(sum_rows)} rows), REPORT_ZH.md ({len(evals)}/30 cells done)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile TC6 F2/P1 vs 9G reports.")
    ap.add_argument("--pilot-only", action="store_true")
    args = ap.parse_args()
    compile_all(pilot_only=args.pilot_only)


if __name__ == "__main__":
    main()
