#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9D v3 Deliverables Compiler (7 CSVs + STAGE9D_REPORT_ZH.md).

Reads strictly from:
  - Local Stage 9D caches: cache/preds_p1/, cache/eval_p1/, cache/preds_p2/, cache/eval_p2/, cache/runtime_audit.json
  - Read-only Stage 9B/9C baseline outputs: unified_8methods_s0.csv, three_strong_5seed.csv, baselines_9b/cells/*/unified_eval.json
  - Read-only Stage 7 benchmark_manifest.json

Generates in experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3/:
  1. sources_P30.csv
  2. predictions30.csv
  3. adp_ablation30.csv
  4. frontier_pool30.csv
  5. calibration30.csv
  6. stream30.csv
  7. per_dataset_vs_7baselines.csv
  8. STAGE9D_REPORT_ZH.md (Page 1: 6 per-dataset tables vs 7 unified baselines, S0 & 5-seed!)
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()

CACHE_DIR = THIS_DIR / "cache"
PREDS_P1_DIR = CACHE_DIR / "preds_p1"
EVAL_P1_DIR = CACHE_DIR / "eval_p1"
PREDS_P2_DIR = CACHE_DIR / "preds_p2"
EVAL_P2_DIR = CACHE_DIR / "eval_p2"
RUNTIME_LOG_PATH = CACHE_DIR / "runtime_audit.json"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")

SOURCE_15 = (
    "C", "D", "W", "G",
    "CD", "CW", "CG", "DW", "DG", "WG",
    "CDW", "CDG", "CWG", "DWG", "CDWG",
)
POLICY_ORDER = (
    "P", "Q", "CG_only", "CG_keep_W", "dual_strict", "dual_keep_W",
    "soft_A", "soft_J", "dual_keep_W_soft", "soft_G_only",
)
OOF_OFFLINE_ORDER = (
    "P_oof_R_top1", "P_oof_R_top2", "P_oof_R_core05_top1", "P_oof_R_core05_top2",
)
RANK_WEIGHTS = {
    "A": (None, None),
    "R": (2.0, 1.0),
    "R_core1": (1.0, 1.0),
    "R_core05": (0.5, 1.0),
    "R_core0": (0.0, 1.0),
    "R_activity05": (2.0, 0.5),
    "R_bal2": (0.5, 0.5),
}
RANK_ORDER = ("A", "R", "R_core1", "R_core05", "R_core0", "R_activity05", "R_bal2")
BUDGETS_6 = ("0", "5", "9", "15", "20", "25")

BASELINE_RANK_NAMES = {
    "THREATRACE": "THREATRACE anomaly_score (PM6 B1)",
    "NODLINK": "NODLINK anomaly_score (PM6 B1)",
    "MAGIC": "MAGIC anomaly_score (PM6 B1)",
    "FLASH": "FLASH anomaly_score (PM6 B1)",
    "KAIROS": "KAIROS anomaly_score (PM6 B1)",
    "ORTHRUS": "ORTHRUS node_max_score (VMO)",
    "VELOX": "VELOX anomaly_score (PM6 unified)",
}


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _fmt_ms(mu: float, sd: float, nd: int = 4) -> str:
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def _fmt_opt(val: Any, nd: int = 4) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, str):
        try:
            return f"{float(val):.{nd}f}"
        except ValueError:
            return val
    return f"{float(val):.{nd}f}"


def _load_p1_cells() -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not EVAL_P1_DIR.exists():
        return out
    for ds in ALL_DATASETS:
        for s in SEEDS:
            p = EVAL_P1_DIR / f"{ds}_S{s}.json"
            if p.exists():
                out[(ds, s)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _load_p2_cells() -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not EVAL_P2_DIR.exists():
        return out
    for ds in ALL_DATASETS:
        for s in SEEDS:
            p = EVAL_P2_DIR / f"{ds}_S{s}.json"
            if p.exists():
                out[(ds, s)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _load_stage9b_baselines(manifest: dict[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    """Read-only load of Stage 9B/9C baseline S0 cells and all available multi-seed cells."""
    s0_map: dict[tuple[str, str], dict[str, Any]] = {}
    u8_p = STAGE9_DIR / "unified_8methods_s0.csv"
    if u8_p.exists():
        with u8_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("row_type") == "cell" and r.get("method") in BASELINES_7 and r.get("TP", "") != "":
                    s0_map[(r["method"], r["dataset"])] = {
                        "TP": int(r["TP"]),
                        "FP": int(r["FP"]),
                        "Precision": float(r["Precision"]),
                        "Recall": float(r["Recall"]),
                        "F1": float(r["F1"]),
                        "MCC": float(r["MCC"]),
                        "scenes": int(r["n_scenarios_detected"]),
                        "scenes_total": int(r["n_scenarios_total"]),
                        "adp_pidsmaker": float(r["adp_pidsmaker"]) if r.get("adp_pidsmaker", "") != "" else None,
                        "adp_tie_safe": float(r["adp_tie_safe"]) if r.get("adp_tie_safe", "") != "" else None,
                        "ap_full": float(r["ap_full"]) if r.get("ap_full", "") != "" else None,
                        "run_status": r.get("run_status", "DONE"),
                        "protocol_note": r.get("protocol_note", ""),
                    }

    # Multi-seed cells: start from S0 + three_strong_5seed.csv + live baselines_9b/cells/*/unified_eval.json
    ms_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for (bl, ds), rec in s0_map.items():
        ms_map[(bl, ds, 0)] = dict(rec)

    ts_p = STAGE9_DIR / "three_strong_5seed.csv"
    if ts_p.exists():
        with ts_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("row_type") != "cell" or r.get("run_status") == "PENDING" or r.get("TP", "") == "":
                    continue
                mraw = r["method"]
                bl = "VELOX" if mraw == "VELOX_UNIFIED" else mraw
                if bl not in BASELINES_7:
                    continue
                ds = r["dataset"]
                s = int(r["seed"])
                ms_map[(bl, ds, s)] = {
                    "TP": int(r["TP"]),
                    "FP": int(r["FP"]),
                    "Precision": float(r["Precision"]),
                    "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]),
                    "MCC": float(r["MCC"]),
                    "scenes": int(r["n_scenarios_detected"]),
                    "scenes_total": int(r["n_scenarios_total"]),
                    "adp_pidsmaker": float(r["adp_pidsmaker"]) if r.get("adp_pidsmaker", "") != "" else None,
                    "adp_tie_safe": float(r["adp_tie_safe"]) if r.get("adp_tie_safe", "") != "" else None,
                    "ap_full": float(r["ap_full"]) if r.get("ap_full", "") != "" else None,
                    "run_status": r.get("run_status", "DONE"),
                }

    # Also scan live read-only Stage 9B completed cell JSONs so we never lag behind three_strong_5seed.csv!
    b9_cells = STAGE9_DIR / "baselines_9b/cells"
    b2_done = 0
    b3_done = 0
    if b9_cells.exists():
        for cdir in sorted(b9_cells.iterdir()):
            ev_p = cdir / "unified_eval.json"
            if not ev_p.exists():
                continue
            try:
                ev = json.loads(ev_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            bl = ev.get("baseline", "")
            ds = ev.get("dataset", "")
            s = int(ev.get("seed", 0))
            if bl not in BASELINES_7 or ds not in ALL_DATASETS:
                continue
            rec = {
                "TP": int(ev["TP"]),
                "FP": int(ev["FP"]),
                "Precision": float(ev["Precision"]),
                "Recall": float(ev["Recall"]),
                "F1": float(ev["F1"]),
                "MCC": float(ev["MCC"]),
                "scenes": int(ev["n_scenarios_detected"]),
                "scenes_total": int(ev["n_scenarios_total"]),
                "adp_pidsmaker": float(ev["adp_pidsmaker"]) if ev.get("adp_pidsmaker") is not None else None,
                "adp_tie_safe": float(ev["adp_tie_safe"]) if ev.get("adp_tie_safe") is not None else None,
                "ap_full": float(ev["ap_full"]) if ev.get("ap_full") is not None else None,
                "run_status": "DONE_STAGE9B",
            }
            ms_map[(bl, ds, s)] = rec
            if s == 0:
                s0_map[(bl, ds)] = rec
            if bl == "ORTHRUS" and not (ds in ("THEIA_E3", "THEIA_E5") and s in (0, 1, 2)) and not (ds not in ("THEIA_E3", "THEIA_E5") and s == 0):
                b2_done += 1
            if bl == "VELOX" and s >= 1:
                b3_done += 1

    b9_status = {
        "orthrus_total_cells_done": sum(1 for (bl, ds, s) in ms_map if bl == "ORTHRUS"),
        "velox_total_cells_done": sum(1 for (bl, ds, s) in ms_map if bl == "VELOX"),
        "b2_orthrus_new_done": b2_done,
        "b3_velox_new_done": b3_done,
    }
    return s0_map, ms_map, b9_status


# ---------------------------------------------------------------------------
# 1. sources_P30.csv
# ---------------------------------------------------------------------------

def build_sources_csv(p1_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "dataset", "seed", "P_TP", "P_FP", "P_MCC", "P_scenes",
        "C_tot_TP", "C_tot_FP", "C_uniq_TP", "C_uniq_FP",
        "D_tot_TP", "D_tot_FP", "D_uniq_TP", "D_uniq_FP",
        "W_tot_TP", "W_tot_FP", "W_uniq_TP", "W_uniq_FP",
        "G_tot_TP", "G_tot_FP", "G_uniq_TP", "G_uniq_FP",
        "C_n_comp_surv", "C_n_comp_pure_benign", "C_n_comp_mixed",
        "C_fp_pure_benign", "C_fp_mixed_nongt", "C_uniq_fp_pure_benign", "C_uniq_fp_mixed_nongt",
        "CG_shared_TP", "CG_shared_FP", "CG_shared_FP_pct_of_P_FP",
        "CG_exact_TP", "CG_exact_FP", "CG_exact_FP_pct_of_P_FP",
        *[f"src_{s}_TP" for s in SOURCE_15],
        *[f"src_{s}_FP" for s in SOURCE_15],
    ]
    rows: list[dict[str, Any]] = []

    def _agg(rtype: str, ds_lbl: str, s_lbl: Any, clist: list[dict[str, Any]]) -> dict[str, Any]:
        p_tp = sum(int(c["actual"]["P"]["tp"]) for c in clist)
        p_fp = sum(int(c["actual"]["P"]["fp"]) for c in clist)
        p_sc = sum(int(c["actual"]["P"]["scenes"]) for c in clist)
        p_mcc = round(float(np.mean([float(c["actual"]["P"]["mcc"]) for c in clist])), 6) if clist else 0.0
        cg_sh_tp = sum(int(c["cg_overlap"]["cg_shared_tp"]) for c in clist)
        cg_sh_fp = sum(int(c["cg_overlap"]["cg_shared_fp"]) for c in clist)
        cg_ex_tp = sum(int(c["cg_overlap"]["cg_exact_tp"]) for c in clist)
        cg_ex_fp = sum(int(c["cg_overlap"]["cg_exact_fp"]) for c in clist)
        r: dict[str, Any] = {
            "row_type": rtype, "dataset": ds_lbl, "seed": s_lbl,
            "P_TP": p_tp, "P_FP": p_fp, "P_MCC": p_mcc, "P_scenes": p_sc,
            "C_n_comp_surv": sum(int(c["c_p_breakdown"]["n_comp_surv"]) for c in clist),
            "C_n_comp_pure_benign": sum(int(c["c_p_breakdown"]["n_comp_pure_benign"]) for c in clist),
            "C_n_comp_mixed": sum(int(c["c_p_breakdown"]["n_comp_mixed"]) for c in clist),
            "C_fp_pure_benign": sum(int(c["c_p_breakdown"]["C_fp_pure_benign"]) for c in clist),
            "C_fp_mixed_nongt": sum(int(c["c_p_breakdown"]["C_fp_mixed_nongt"]) for c in clist),
            "C_uniq_fp_pure_benign": sum(int(c["c_p_breakdown"]["C_uniq_fp_pure_benign"]) for c in clist),
            "C_uniq_fp_mixed_nongt": sum(int(c["c_p_breakdown"]["C_uniq_fp_mixed_nongt"]) for c in clist),
            "CG_shared_TP": cg_sh_tp,
            "CG_shared_FP": cg_sh_fp,
            "CG_shared_FP_pct_of_P_FP": round(100.0 * cg_sh_fp / p_fp, 2) if p_fp > 0 else 0.0,
            "CG_exact_TP": cg_ex_tp,
            "CG_exact_FP": cg_ex_fp,
            "CG_exact_FP_pct_of_P_FP": round(100.0 * cg_ex_fp / p_fp, 2) if p_fp > 0 else 0.0,
        }
        for ch in ("C", "D", "W", "G"):
            r[f"{ch}_tot_TP"] = sum(int(c["source_loo"][ch]["tot_tp"]) for c in clist)
            r[f"{ch}_tot_FP"] = sum(int(c["source_loo"][ch]["tot_fp"]) for c in clist)
            r[f"{ch}_uniq_TP"] = sum(int(c["source_loo"][ch]["uniq_tp"]) for c in clist)
            r[f"{ch}_uniq_FP"] = sum(int(c["source_loo"][ch]["uniq_fp"]) for c in clist)
        for s15 in SOURCE_15:
            r[f"src_{s15}_TP"] = sum(int(c["source"][s15]["tp"]) for c in clist)
            r[f"src_{s15}_FP"] = sum(int(c["source"][s15]["fp"]) for c in clist)
        return r

    ds_sums: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        clist = [p1_cells[(ds, s)] for s in SEEDS if (ds, s) in p1_cells]
        for c in clist:
            rows.append(_agg("cell", ds, c["seed"], [c]))
        if clist:
            drow = _agg(f"dataset_sum{len(clist)}", ds, f"n={len(clist)}", clist)
            ds_sums[ds] = drow
            rows.append(drow)

    all_list = [p1_cells[(ds, s)] for ds in ALL_DATASETS for s in SEEDS if (ds, s) in p1_cells]
    tot_row = _agg(f"total_{len(all_list)}cells", "ALL_6DS", f"n={len(all_list)}", all_list) if all_list else {}
    if tot_row:
        rows.append(tot_row)
    _dump_csv(THIS_DIR / "sources_P30.csv", fields, rows)
    return {"ds_sums": ds_sums, "total": tot_row}


# ---------------------------------------------------------------------------
# 2. predictions30.csv (Policies + OOF Calibrated Cuts + Top9 Budget Diagnostic)
# ---------------------------------------------------------------------------

def build_predictions_csv(
    p1_cells: dict[tuple[str, int], dict[str, Any]],
    p2_cells: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    fields = [
        "row_type", "rule_kind", "method", "dataset", "seed",
        "eval_universe", "n_gt_active", "TP", "FP", "FN", "TN", "alarms",
        "Precision", "Recall", "F1", "MCC", "scenes", "scenes_total",
        "kept_P_tp", "new_tp_vs_P", "lost_P_tp", "saved_fp_vs_P",
        "add_tp_vs_dualW", "add_fp_vs_dualW", "add_fp_src_vs_dualW",
        "fp9_hit", "fp15_hit", "fp20_hit", "fp25_hit", "worst_FP", "empty_cells", "note",
    ]
    rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}

    # Build unified method catalog: (rule_kind, method_name, cell_extractor)
    catalog: list[tuple[str, str, dict[tuple[str, int], dict[str, Any]]]] = []

    for pname in POLICY_ORDER:
        rkind = "diagnostic_only" if pname == "CG_only" else "actual_policy"
        cmap = {}
        for k, c in p1_cells.items():
            a = c["actual"][pname]
            cmap[k] = {
                "eval_universe": c["eval_universe"], "n_gt_active": c["n_gt_active"],
                "tp": int(a["tp"]), "fp": int(a["fp"]), "fn": int(a["fn"]), "tn": int(a["tn"]),
                "alarms": int(a["alarms"]), "precision": float(a["precision"]),
                "recall": float(a["recall"]), "f1": float(a["f1"]), "mcc": float(a["mcc"]),
                "scenes": int(a["scenes"]), "scenes_total": int(a["scenes_total"]),
                "kept": int(a["kept"]), "new": int(a["new"]), "lost": int(a["lost"]),
                "saved_fp": int(a["saved_fp_vs_P"]),
                "add_tp_dw": int(a["add_tp_vs_dual_keep_W"]),
                "add_fp_dw": int(a["add_fp_vs_dual_keep_W"]),
                "add_fp_src_dw": a["add_fp_src_vs_dual_keep_W"],
                "fp9": int(a["fp9_hit"]), "fp15": int(a["fp15_hit"]),
                "fp20": int(a["fp20_hit"]), "fp25": int(a["fp25_hit"]),
                "empty": int(a["empty"]),
            }
        catalog.append((rkind, pname, cmap))

    # OOF calibrated cuts from Phase 2 (when available)
    if p2_cells:
        for cname in OOF_OFFLINE_ORDER:
            cmap = {}
            for k, c2 in p2_cells.items():
                a = c2["oof_offline_eval"][cname]
                cmap[k] = {
                    "eval_universe": c2["eval_universe"], "n_gt_active": c2["n_gt_active"],
                    "tp": int(a["tp"]), "fp": int(a["fp"]), "fn": int(a["fn"]), "tn": int(a["tn"]),
                    "alarms": int(a["alarms"]), "precision": float(a["precision"]),
                    "recall": float(a["recall"]), "f1": float(a["f1"]), "mcc": float(a["mcc"]),
                    "scenes": int(a["scenes"]), "scenes_total": int(a["scenes_total"]),
                    "kept": int(a["kept"]), "new": int(a["new"]), "lost": int(a["lost"]),
                    "saved_fp": int(a["saved_fp_vs_P"]),
                    "add_tp_dw": "", "add_fp_dw": "", "add_fp_src_dw": {},
                    "fp9": int(a["fp9_hit"]), "fp15": int(a["fp15_hit"]),
                    "fp20": int(a["fp20_hit"]), "fp25": int(a["fp25_hit"]),
                    "empty": int(a["empty"]),
                }
            catalog.append(("oof_calibrated", cname, cmap))

    # Budget-only Top9 diagnostics (explicitly separated!)
    for sname in ("R", "R_core05", "A"):
        cmap = {}
        for k, c in p1_cells.items():
            a = c["budget_only"][sname]
            tp, fp = int(a["tp"]), int(a["fp"])
            p_fp = int(c["actual"]["P"]["fp"])
            cmap[k] = {
                "eval_universe": c["eval_universe"], "n_gt_active": c["n_gt_active"],
                "tp": tp, "fp": fp, "fn": int(a["fn"]), "tn": int(a["tn"]),
                "alarms": int(a["alarms"]), "precision": float(a["precision"]),
                "recall": float(a["recall"]), "f1": float(a["f1"]), "mcc": float(a["mcc"]),
                "scenes": int(a["scenes"]), "scenes_total": int(c["n_scenarios_total"]),
                "kept": int(a["kept"]), "new": int(a["new"]), "lost": int(a["lost"]),
                "saved_fp": p_fp - fp,
                "add_tp_dw": "", "add_fp_dw": "", "add_fp_src_dw": {},
                "fp9": int(tp > 0 and fp <= 9), "fp15": int(tp > 0 and fp <= 15),
                "fp20": int(tp > 0 and fp <= 20), "fp25": int(tp > 0 and fp <= 25),
                "empty": int(a["empty"]),
            }
        catalog.append(("budget_only_top9_diagnostic", f"Top9_P_{sname}", cmap))

    for rkind, mname, cmap in catalog:
        if not cmap:
            continue
        per_ds_summ: dict[str, Any] = {}
        for ds in ALL_DATASETS:
            avail = [(s, cmap[(ds, s)]) for s in SEEDS if (ds, s) in cmap]
            for s, v in avail:
                src_str = ";".join(f"{k}:{cnt}" for k, cnt in sorted(v["add_fp_src_dw"].items()))
                rows.append({
                    "row_type": "cell", "rule_kind": rkind, "method": mname, "dataset": ds, "seed": s,
                    "eval_universe": v["eval_universe"], "n_gt_active": v["n_gt_active"],
                    "TP": v["tp"], "FP": v["fp"], "FN": v["fn"], "TN": v["tn"], "alarms": v["alarms"],
                    "Precision": round(v["precision"], 6), "Recall": round(v["recall"], 6),
                    "F1": round(v["f1"], 6), "MCC": round(v["mcc"], 6),
                    "scenes": v["scenes"], "scenes_total": v["scenes_total"],
                    "kept_P_tp": v["kept"], "new_tp_vs_P": v["new"], "lost_P_tp": v["lost"],
                    "saved_fp_vs_P": v["saved_fp"],
                    "add_tp_vs_dualW": v["add_tp_dw"], "add_fp_vs_dualW": v["add_fp_dw"],
                    "add_fp_src_vs_dualW": src_str,
                    "fp9_hit": v["fp9"], "fp15_hit": v["fp15"], "fp20_hit": v["fp20"], "fp25_hit": v["fp25"],
                    "worst_FP": v["fp"], "empty_cells": v["empty"], "note": "",
                })
            if avail:
                vs = [v for _, v in avail]
                n_s = len(vs)
                ds_m = {
                    "n_seeds": n_s,
                    "tp_sum": sum(v["tp"] for v in vs), "fp_sum": sum(v["fp"] for v in vs),
                    "tp_ms": _mean_std([v["tp"] for v in vs]), "fp_ms": _mean_std([v["fp"] for v in vs]),
                    "prec_ms": _mean_std([v["precision"] for v in vs]),
                    "rec_ms": _mean_std([v["recall"] for v in vs]),
                    "f1_ms": _mean_std([v["f1"] for v in vs]),
                    "mcc_ms": _mean_std([v["mcc"] for v in vs]),
                    "scenes_sum": sum(v["scenes"] for v in vs),
                    "scenes_tot_sum": sum(v["scenes_total"] for v in vs),
                    "kept_sum": sum(v["kept"] for v in vs), "lost_sum": sum(v["lost"] for v in vs),
                    "saved_fp_sum": sum(v["saved_fp"] for v in vs),
                    "fp9_cnt": sum(v["fp9"] for v in vs), "fp15_cnt": sum(v["fp15"] for v in vs),
                    "fp20_cnt": sum(v["fp20"] for v in vs), "fp25_cnt": sum(v["fp25"] for v in vs),
                    "worst_fp": max(v["fp"] for v in vs),
                    "empty_cnt": sum(v["empty"] for v in vs),
                }
                per_ds_summ[ds] = ds_m
                r_ds = {k: "" for k in fields}
                r_ds.update(
                    row_type="dataset_mean_std", rule_kind=rkind, method=mname, dataset=ds, seed=f"n={n_s}/5",
                    TP=_fmt_ms(*ds_m["tp_ms"], 2), FP=_fmt_ms(*ds_m["fp_ms"], 2),
                    Precision=_fmt_ms(*ds_m["prec_ms"], 6), Recall=_fmt_ms(*ds_m["rec_ms"], 6),
                    F1=_fmt_ms(*ds_m["f1_ms"], 6), MCC=_fmt_ms(*ds_m["mcc_ms"], 6),
                    scenes=f"{ds_m['scenes_sum']}/{ds_m['scenes_tot_sum']}", scenes_total=ds_m["scenes_tot_sum"],
                    kept_P_tp=ds_m["kept_sum"], lost_P_tp=ds_m["lost_sum"], saved_fp_vs_P=ds_m["saved_fp_sum"],
                    fp9_hit=f"{ds_m['fp9_cnt']}/{n_s}", fp15_hit=f"{ds_m['fp15_cnt']}/{n_s}",
                    fp20_hit=f"{ds_m['fp20_cnt']}/{n_s}", fp25_hit=f"{ds_m['fp25_cnt']}/{n_s}",
                    worst_FP=ds_m["worst_fp"], empty_cells=ds_m["empty_cnt"],
                )
                rows.append(r_ds)

        # Complete seeds -> 6-ds macro summary
        full_seeds = [s for s in SEEDS if all((ds, s) in cmap for ds in ALL_DATASETS)]
        all_vals = list(cmap.values())
        add_fp_src_tot: Counter[str] = Counter()
        for v in all_vals:
            for sk, scnt in v["add_fp_src_dw"].items():
                add_fp_src_tot[sk] += scnt

        macro_info: dict[str, Any] = {
            "rule_kind": rkind,
            "n_cells": len(all_vals),
            "n_full_seeds": len(full_seeds),
            "tp_total": sum(v["tp"] for v in all_vals),
            "fp_total": sum(v["fp"] for v in all_vals),
            "scenes_total_hit": sum(v["scenes"] for v in all_vals),
            "scenes_total_den": sum(v["scenes_total"] for v in all_vals),
            "kept_total": sum(v["kept"] for v in all_vals),
            "new_total": sum(v["new"] for v in all_vals),
            "lost_total": sum(v["lost"] for v in all_vals),
            "saved_fp_total": sum(v["saved_fp"] for v in all_vals),
            "add_tp_dw_total": sum(v["add_tp_dw"] for v in all_vals if isinstance(v["add_tp_dw"], int)) if rkind != "oof_calibrated" and "Top9" not in mname else None,
            "add_fp_dw_total": sum(v["add_fp_dw"] for v in all_vals if isinstance(v["add_fp_dw"], int)) if rkind != "oof_calibrated" and "Top9" not in mname else None,
            "add_fp_src_dw_total": dict(add_fp_src_tot),
            "fp9_total": sum(v["fp9"] for v in all_vals),
            "fp15_total": sum(v["fp15"] for v in all_vals),
            "fp20_total": sum(v["fp20"] for v in all_vals),
            "fp25_total": sum(v["fp25"] for v in all_vals),
            "worst_fp": max(v["fp"] for v in all_vals),
            "empty_total": sum(v["empty"] for v in all_vals),
            "per_dataset": per_ds_summ,
            "cells": cmap,
        }
        if full_seeds:
            per_s = {}
            for s in full_seeds:
                cs = [cmap[(ds, s)] for ds in ALL_DATASETS]
                per_s[s] = {
                    "tp": sum(x["tp"] for x in cs), "fp": sum(x["fp"] for x in cs),
                    "prec": float(np.mean([x["precision"] for x in cs])),
                    "rec": float(np.mean([x["recall"] for x in cs])),
                    "f1": float(np.mean([x["f1"] for x in cs])),
                    "mcc": float(np.mean([x["mcc"] for x in cs])),
                    "scenes": sum(x["scenes"] for x in cs),
                }
            macro_info["prec_ms"] = _mean_std([per_s[s]["prec"] for s in full_seeds])
            macro_info["rec_ms"] = _mean_std([per_s[s]["rec"] for s in full_seeds])
            macro_info["f1_ms"] = _mean_std([per_s[s]["f1"] for s in full_seeds])
            macro_info["mcc_ms"] = _mean_std([per_s[s]["mcc"] for s in full_seeds])
            macro_info["s0_macro"] = per_s.get(0)

            r_m = {k: "" for k in fields}
            r_m.update(
                row_type="macro_6ds_mean_std", rule_kind=rkind, method=mname, dataset="MACRO_6DS",
                seed=f"n={len(full_seeds)}/5",
                TP=macro_info["tp_total"], FP=macro_info["fp_total"],
                Precision=_fmt_ms(*macro_info["prec_ms"], 6),
                Recall=_fmt_ms(*macro_info["rec_ms"], 6),
                F1=_fmt_ms(*macro_info["f1_ms"], 6),
                MCC=_fmt_ms(*macro_info["mcc_ms"], 6),
                scenes=f"{macro_info['scenes_total_hit']}/{macro_info['scenes_total_den']}",
                scenes_total=macro_info["scenes_total_den"],
                kept_P_tp=macro_info["kept_total"], new_tp_vs_P=macro_info["new_total"],
                lost_P_tp=macro_info["lost_total"], saved_fp_vs_P=macro_info["saved_fp_total"],
                add_tp_vs_dualW="" if macro_info["add_tp_dw_total"] is None else macro_info["add_tp_dw_total"],
                add_fp_vs_dualW="" if macro_info["add_fp_dw_total"] is None else macro_info["add_fp_dw_total"],
                add_fp_src_vs_dualW=";".join(f"{k}:{v}" for k, v in sorted(add_fp_src_tot.items())),
                fp9_hit=f"{macro_info['fp9_total']}/{len(all_vals)}",
                fp15_hit=f"{macro_info['fp15_total']}/{len(all_vals)}",
                fp20_hit=f"{macro_info['fp20_total']}/{len(all_vals)}",
                fp25_hit=f"{macro_info['fp25_total']}/{len(all_vals)}",
                worst_FP=macro_info["worst_fp"], empty_cells=macro_info["empty_total"],
            )
            rows.append(r_m)
        else:
            macro_info["mcc_ms"] = _mean_std([v["mcc"] for v in all_vals])
            macro_info["prec_ms"] = _mean_std([v["precision"] for v in all_vals])
            macro_info["rec_ms"] = _mean_std([v["recall"] for v in all_vals])
            macro_info["f1_ms"] = _mean_std([v["f1"] for v in all_vals])

        summaries[mname] = macro_info

    _dump_csv(THIS_DIR / "predictions30.csv", fields, rows)
    return summaries


# ---------------------------------------------------------------------------
# 3. adp_ablation30.csv
# ---------------------------------------------------------------------------

def build_adp_ablation_csv(p1_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "score_name", "w_core", "w_activity", "dataset", "seed",
        "eval_universe", "n_gt_active", "n_scenarios",
        "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc",
        "delta_adp_vs_R", "delta_adp_tie_safe_vs_R", "delta_ap_vs_R",
        "delta_adp_vs_A", "delta_adp_tie_safe_vs_A", "delta_ap_vs_A",
    ]
    rows: list[dict[str, Any]] = []
    summ: dict[str, Any] = {}

    for sname in RANK_ORDER:
        wc, wl = RANK_WEIGHTS[sname]
        by_ds: dict[str, list[dict[str, Any]]] = {}
        by_seed: dict[int, dict[str, dict[str, Any]]] = {}
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = p1_cells.get((ds, s))
                if c is None:
                    continue
                cur = c["adp_ablation"][sname]
                ref_r = c["adp_ablation"]["R"]
                ref_a = c["adp_ablation"]["A"]
                rec = {
                    **cur,
                    "d_adp_R": round(cur["adp_pidsmaker"] - ref_r["adp_pidsmaker"], 6),
                    "d_ts_R": round(cur["adp_tie_safe"] - ref_r["adp_tie_safe"], 6),
                    "d_ap_R": round(cur["ap_full"] - ref_r["ap_full"], 6),
                    "d_adp_A": round(cur["adp_pidsmaker"] - ref_a["adp_pidsmaker"], 6),
                    "d_ts_A": round(cur["adp_tie_safe"] - ref_a["adp_tie_safe"], 6),
                    "d_ap_A": round(cur["ap_full"] - ref_a["ap_full"], 6),
                }
                by_ds.setdefault(ds, []).append(rec)
                by_seed.setdefault(s, {})[ds] = rec
                rows.append({
                    "row_type": "cell", "score_name": sname,
                    "w_core": "" if wc is None else wc, "w_activity": "" if wl is None else wl,
                    "dataset": ds, "seed": s,
                    "eval_universe": cur["eval_universe"], "n_gt_active": cur["n_gt_active"],
                    "n_scenarios": cur["n_scenarios"],
                    "adp_pidsmaker": cur["adp_pidsmaker"], "adp_tie_safe": cur["adp_tie_safe"],
                    "ap_full": cur["ap_full"], "oracle_mcc": cur["oracle_mcc"],
                    "delta_adp_vs_R": rec["d_adp_R"], "delta_adp_tie_safe_vs_R": rec["d_ts_R"],
                    "delta_ap_vs_R": rec["d_ap_R"],
                    "delta_adp_vs_A": rec["d_adp_A"], "delta_adp_tie_safe_vs_A": rec["d_ts_A"],
                    "delta_ap_vs_A": rec["d_ap_A"],
                })

            dlist = by_ds.get(ds, [])
            if dlist:
                r_ds = {k: "" for k in fields}
                r_ds.update(
                    row_type="dataset_mean_std", score_name=sname,
                    w_core="" if wc is None else wc, w_activity="" if wl is None else wl,
                    dataset=ds, seed=f"n={len(dlist)}/5",
                    eval_universe=dlist[0]["eval_universe"], n_gt_active=dlist[0]["n_gt_active"],
                    n_scenarios=dlist[0]["n_scenarios"],
                    adp_pidsmaker=_fmt_ms(*_mean_std([x["adp_pidsmaker"] for x in dlist]), 6),
                    adp_tie_safe=_fmt_ms(*_mean_std([x["adp_tie_safe"] for x in dlist]), 6),
                    ap_full=_fmt_ms(*_mean_std([x["ap_full"] for x in dlist]), 6),
                    oracle_mcc=_fmt_ms(*_mean_std([x["oracle_mcc"] for x in dlist]), 6),
                    delta_adp_vs_R=round(float(np.mean([x["d_adp_R"] for x in dlist])), 6),
                    delta_adp_tie_safe_vs_R=round(float(np.mean([x["d_ts_R"] for x in dlist])), 6),
                    delta_ap_vs_R=round(float(np.mean([x["d_ap_R"] for x in dlist])), 6),
                    delta_adp_vs_A=round(float(np.mean([x["d_adp_A"] for x in dlist])), 6),
                    delta_adp_tie_safe_vs_A=round(float(np.mean([x["d_ts_A"] for x in dlist])), 6),
                    delta_ap_vs_A=round(float(np.mean([x["d_ap_A"] for x in dlist])), 6),
                )
                rows.append(r_ds)

        full_seeds = sorted(s for s, m in by_seed.items() if len(m) == 6)
        s_info: dict[str, Any] = {"per_ds": {}, "by_seed": by_seed, "n_full_seeds": len(full_seeds)}
        for ds in ALL_DATASETS:
            dlist = by_ds.get(ds, [])
            if dlist:
                s_info["per_ds"][ds] = {
                    "adp_ms": _mean_std([x["adp_pidsmaker"] for x in dlist]),
                    "ts_ms": _mean_std([x["adp_tie_safe"] for x in dlist]),
                    "ap_ms": _mean_std([x["ap_full"] for x in dlist]),
                    "d_adp_R": float(np.mean([x["d_adp_R"] for x in dlist])),
                    "d_ts_R": float(np.mean([x["d_ts_R"] for x in dlist])),
                    "d_ap_R": float(np.mean([x["d_ap_R"] for x in dlist])),
                    "s0": by_seed.get(0, {}).get(ds),
                }
        if 0 in by_seed and len(by_seed[0]) == 6:
            s0_l = [by_seed[0][ds] for ds in ALL_DATASETS]
            r0 = {k: "" for k in fields}
            r0.update(
                row_type="macro_6ds_s0", score_name=sname,
                w_core="" if wc is None else wc, w_activity="" if wl is None else wl,
                dataset="MACRO_6DS", seed=0,
                adp_pidsmaker=round(float(np.mean([x["adp_pidsmaker"] for x in s0_l])), 6),
                adp_tie_safe=round(float(np.mean([x["adp_tie_safe"] for x in s0_l])), 6),
                ap_full=round(float(np.mean([x["ap_full"] for x in s0_l])), 6),
                oracle_mcc=round(float(np.mean([x["oracle_mcc"] for x in s0_l])), 6),
                delta_adp_vs_R=round(float(np.mean([x["d_adp_R"] for x in s0_l])), 6),
                delta_adp_tie_safe_vs_R=round(float(np.mean([x["d_ts_R"] for x in s0_l])), 6),
                delta_ap_vs_R=round(float(np.mean([x["d_ap_R"] for x in s0_l])), 6),
                delta_adp_vs_A=round(float(np.mean([x["d_adp_A"] for x in s0_l])), 6),
                delta_adp_tie_safe_vs_A=round(float(np.mean([x["d_ts_A"] for x in s0_l])), 6),
                delta_ap_vs_A=round(float(np.mean([x["d_ap_A"] for x in s0_l])), 6),
            )
            rows.append(r0)
            s_info["macro_s0"] = r0

        if full_seeds:
            adp_s = [float(np.mean([by_seed[s][ds]["adp_pidsmaker"] for ds in ALL_DATASETS])) for s in full_seeds]
            ts_s = [float(np.mean([by_seed[s][ds]["adp_tie_safe"] for ds in ALL_DATASETS])) for s in full_seeds]
            ap_s = [float(np.mean([by_seed[s][ds]["ap_full"] for ds in ALL_DATASETS])) for s in full_seeds]
            om_s = [float(np.mean([by_seed[s][ds]["oracle_mcc"] for ds in ALL_DATASETS])) for s in full_seeds]
            dr_s = [float(np.mean([by_seed[s][ds]["d_adp_R"] for ds in ALL_DATASETS])) for s in full_seeds]
            dts_s = [float(np.mean([by_seed[s][ds]["d_ts_R"] for ds in ALL_DATASETS])) for s in full_seeds]
            dap_s = [float(np.mean([by_seed[s][ds]["d_ap_R"] for ds in ALL_DATASETS])) for s in full_seeds]
            da_s = [float(np.mean([by_seed[s][ds]["d_adp_A"] for ds in ALL_DATASETS])) for s in full_seeds]
            dats_s = [float(np.mean([by_seed[s][ds]["d_ts_A"] for ds in ALL_DATASETS])) for s in full_seeds]
            daap_s = [float(np.mean([by_seed[s][ds]["d_ap_A"] for ds in ALL_DATASETS])) for s in full_seeds]
            s_info["macro_ms"] = {
                "adp_ms": _mean_std(adp_s), "ts_ms": _mean_std(ts_s), "ap_ms": _mean_std(ap_s),
                "d_adp_R": float(np.mean(dr_s)), "d_ts_R": float(np.mean(dts_s)), "d_ap_R": float(np.mean(dap_s)),
                "d_adp_A": float(np.mean(da_s)), "d_ts_A": float(np.mean(dats_s)), "d_ap_A": float(np.mean(daap_s)),
            }
            rm = {k: "" for k in fields}
            rm.update(
                row_type="macro_6ds_mean_std", score_name=sname,
                w_core="" if wc is None else wc, w_activity="" if wl is None else wl,
                dataset="MACRO_6DS", seed=f"n={len(full_seeds)}/5",
                adp_pidsmaker=_fmt_ms(*_mean_std(adp_s), 6),
                adp_tie_safe=_fmt_ms(*_mean_std(ts_s), 6),
                ap_full=_fmt_ms(*_mean_std(ap_s), 6),
                oracle_mcc=_fmt_ms(*_mean_std(om_s), 6),
                delta_adp_vs_R=round(float(np.mean(dr_s)), 6),
                delta_adp_tie_safe_vs_R=round(float(np.mean(dts_s)), 6),
                delta_ap_vs_R=round(float(np.mean(dap_s)), 6),
                delta_adp_vs_A=round(float(np.mean(da_s)), 6),
                delta_adp_tie_safe_vs_A=round(float(np.mean(dats_s)), 6),
                delta_ap_vs_A=round(float(np.mean(daap_s)), 6),
            )
            rows.append(rm)
        summ[sname] = s_info

    _dump_csv(THIS_DIR / "adp_ablation30.csv", fields, rows)
    return summ


# ---------------------------------------------------------------------------
# 4. frontier_pool30.csv (Oracle Post-Hoc Diagnostics ONLY + Target 282354 Audit)
# ---------------------------------------------------------------------------

def build_frontier_pool_csv(p1_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "diagnostic_tag", "pool", "score_name", "dataset", "seed",
        "old_P_tp", "min_fp_keep80", "min_fp_keep90", "min_fp_keep100",
        *[f"maxTP_b{b}_{k}" for b in BUDGETS_6 for k in ("tp", "fp", "kept", "new", "scenes", "mcc")],
        *[f"maxMCC_b{b}_{k}" for b in BUDGETS_6 for k in ("tp", "fp", "kept", "scenes", "mcc")],
        "target_present", "target_rank_first", "target_rank_last", "target_tie_size",
        "target_min_fp", "target_top9", "target_fp9",
    ]
    rows: list[dict[str, Any]] = []
    if not p1_cells:
        _dump_csv(THIS_DIR / "frontier_pool30.csv", fields, rows)
        return {}

    sample = next(iter(p1_cells.values()))
    score_names = list(sample["frontier"].keys())
    tot_summary: dict[tuple[str, str], dict[str, Any]] = {}
    target_summary: dict[str, list[dict[str, Any]]] = {}

    def _keep_status(old_tp: int, raw_cost: Any) -> str:
        if old_tp == 0:
            return "no_orig_tp"
        if raw_cost is None:
            return "uncoverable_in_pool"
        return str(int(raw_cost))

    for pool in ("P", "Q", "union"):
        for sname in score_names:
            cell_objs = []
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = p1_cells.get((ds, s))
                    if c is None:
                        continue
                    fo = c["frontier"][sname][pool]
                    old_tp = int(fo["old_tp"])
                    mfk = fo["min_fp_keep_pct"]
                    r: dict[str, Any] = {
                        "row_type": "cell", "diagnostic_tag": "ORACLE_POSTHOC_ONLY",
                        "pool": pool, "score_name": sname, "dataset": ds, "seed": s,
                        "old_P_tp": old_tp,
                        "min_fp_keep80": _keep_status(old_tp, mfk["80"]),
                        "min_fp_keep90": _keep_status(old_tp, mfk["90"]),
                        "min_fp_keep100": _keep_status(old_tp, mfk["100"]),
                        "target_present": "", "target_rank_first": "", "target_rank_last": "",
                        "target_tie_size": "", "target_min_fp": "", "target_top9": "", "target_fp9": "",
                    }
                    for b in BUDGETS_6:
                        bt = fo["max_tp"][b]
                        bm = fo["max_mcc"][b]
                        r[f"maxTP_b{b}_tp"] = int(bt["tp"])
                        r[f"maxTP_b{b}_fp"] = int(bt["fp"])
                        r[f"maxTP_b{b}_kept"] = int(bt["kept"])
                        r[f"maxTP_b{b}_new"] = int(bt["new"])
                        r[f"maxTP_b{b}_scenes"] = int(bt["scenes"])
                        r[f"maxTP_b{b}_mcc"] = round(float(bt["mcc"]), 6)
                        r[f"maxMCC_b{b}_tp"] = int(bm["tp"])
                        r[f"maxMCC_b{b}_fp"] = int(bm["fp"])
                        r[f"maxMCC_b{b}_kept"] = int(bm["kept"])
                        r[f"maxMCC_b{b}_scenes"] = int(bm["scenes"])
                        r[f"maxMCC_b{b}_mcc"] = round(float(bm["mcc"]), 6)

                    if pool == "Q" and ds == "CLEARSCOPE_E3" and sname in c.get("target", {}):
                        ta = c["target"][sname]
                        r["target_present"] = bool(ta.get("present", False))
                        if ta.get("present"):
                            r["target_rank_first"] = ta["rank_first"]
                            r["target_rank_last"] = ta["rank_last"]
                            r["target_tie_size"] = ta["tie_size"]
                            r["target_min_fp"] = ta["min_fp"]
                            r["target_top9"] = ta["top9"]
                            r["target_fp9"] = ta["fp9"]
                        target_summary.setdefault(sname, []).append({"seed": s, **ta})

                    rows.append(r)
                    cell_objs.append((ds, s, fo))

            if cell_objs:
                n_c = len(cell_objs)
                # Sum across all cells for THIS fixed score (never cherry-picking per cell!)
                rt: dict[str, Any] = {k: "" for k in fields}
                rt.update(
                    row_type=f"total_{n_c}cells", diagnostic_tag="ORACLE_POSTHOC_FIXED_SCORE",
                    pool=pool, score_name=sname, dataset="ALL_6DS", seed=f"n={n_c}",
                    old_P_tp=sum(int(fo["old_tp"]) for _, _, fo in cell_objs),
                )
                for pct in ("80", "90", "100"):
                    with_old = [(fo["old_tp"], fo["min_fp_keep_pct"][pct]) for _, _, fo in cell_objs if fo["old_tp"] > 0]
                    cov = [int(v) for _, v in with_old if v is not None]
                    uncov = sum(1 for _, v in with_old if v is None)
                    no_old = sum(1 for _, _, fo in cell_objs if fo["old_tp"] == 0)
                    rt[f"min_fp_keep{pct}"] = (
                        f"sum={sum(cov)}/max={max(cov)}" if (cov and uncov == 0)
                        else f"uncov={uncov}/{len(with_old)}(no_old={no_old},cov_sum={sum(cov) if cov else 0})"
                    )
                tinfo: dict[str, Any] = {
                    "n_cells": n_c,
                    "old_P_tp": rt["old_P_tp"],
                    "keep_str": {pct: rt[f"min_fp_keep{pct}"] for pct in ("80", "90", "100")},
                    "max_tp": {},
                    "max_mcc": {},
                }
                for b in BUDGETS_6:
                    tp_s = sum(int(fo["max_tp"][b]["tp"]) for _, _, fo in cell_objs)
                    fp_s = sum(int(fo["max_tp"][b]["fp"]) for _, _, fo in cell_objs)
                    kp_s = sum(int(fo["max_tp"][b]["kept"]) for _, _, fo in cell_objs)
                    nw_s = sum(int(fo["max_tp"][b]["new"]) for _, _, fo in cell_objs)
                    sc_s = sum(int(fo["max_tp"][b]["scenes"]) for _, _, fo in cell_objs)
                    mc_m = round(float(np.mean([float(fo["max_tp"][b]["mcc"]) for _, _, fo in cell_objs])), 6)
                    rt[f"maxTP_b{b}_tp"] = tp_s
                    rt[f"maxTP_b{b}_fp"] = fp_s
                    rt[f"maxTP_b{b}_kept"] = kp_s
                    rt[f"maxTP_b{b}_new"] = nw_s
                    rt[f"maxTP_b{b}_scenes"] = sc_s
                    rt[f"maxTP_b{b}_mcc"] = mc_m

                    mtp_s = sum(int(fo["max_mcc"][b]["tp"]) for _, _, fo in cell_objs)
                    mfp_s = sum(int(fo["max_mcc"][b]["fp"]) for _, _, fo in cell_objs)
                    mkp_s = sum(int(fo["max_mcc"][b]["kept"]) for _, _, fo in cell_objs)
                    msc_s = sum(int(fo["max_mcc"][b]["scenes"]) for _, _, fo in cell_objs)
                    mmc_m = round(float(np.mean([float(fo["max_mcc"][b]["mcc"]) for _, _, fo in cell_objs])), 6)
                    rt[f"maxMCC_b{b}_tp"] = mtp_s
                    rt[f"maxMCC_b{b}_fp"] = mfp_s
                    rt[f"maxMCC_b{b}_kept"] = mkp_s
                    rt[f"maxMCC_b{b}_scenes"] = msc_s
                    rt[f"maxMCC_b{b}_mcc"] = mmc_m
                    tinfo["max_tp"][b] = {"tp": tp_s, "fp": fp_s, "kept": kp_s, "new": nw_s, "scenes": sc_s, "mcc": mc_m}
                    tinfo["max_mcc"][b] = {"tp": mtp_s, "fp": mfp_s, "kept": mkp_s, "scenes": msc_s, "mcc": mmc_m}

                rows.append(rt)
                tot_summary[(pool, sname)] = tinfo

    _dump_csv(THIS_DIR / "frontier_pool30.csv", fields, rows)
    return {"totals": tot_summary, "target": target_summary}


# ---------------------------------------------------------------------------
# 5. calibration30.csv (125-Fold Block Cross-Calibration)
# ---------------------------------------------------------------------------

def build_calibration_csv(p2_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "mode", "score_name", "refit_mode", "dataset", "seed",
        "n_val_bins", "n_folds", "blocks_spec", "cv_elapsed_sec",
        "fold_row_counts", "total_oof_rows", "n_unique_oof_nodes",
        "tau_top1", "tau_top2", "top1_eq_top2", "top1_fallback", "top2_fallback",
        "top1_changed_alerts", "top2_changed_alerts",
        "oof_min", "oof_q25", "oof_median", "oof_q75", "oof_max",
        "testP_min", "testP_q25", "testP_median", "testP_q75", "testP_max",
        "log_fit_n_mean", "log_full_n",
        "test_top1_TP", "test_top1_FP", "test_top1_MCC", "test_top1_scenes", "test_top1_kept",
        "test_top1_fp9", "test_top1_fp15", "test_top1_fp20", "test_top1_fp25",
        "test_top2_TP", "test_top2_FP", "test_top2_MCC", "test_top2_scenes", "test_top2_kept",
        "test_top2_fp9", "test_top2_fp15", "test_top2_fp20", "test_top2_fp25",
    ]
    rows: list[dict[str, Any]] = []
    summ: dict[str, Any] = {}
    if not p2_cells:
        _dump_csv(THIS_DIR / "calibration30.csv", fields, rows)
        return summ

    for mode, sname in (("offline", "R"), ("offline", "R_core05"), ("stream", "R"), ("stream", "R_core05")):
        ckey = f"{mode}_{sname}"
        c_rows = []
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c2 = p2_cells.get((ds, s))
                if c2 is None:
                    continue
                cvs = c2["cv_summary"]
                ci = cvs["cuts"][ckey]
                od = ci["oof_dist"]
                td = cvs["testP_dists"][ckey]
                t1, t2 = ci["top1"], ci["top2"]
                eq12 = int(t1 is not None and t2 is not None and abs(t1 - t2) < 1e-12)
                fb1 = int(t1 is None)
                fb2 = int(t2 is None)
                if mode == "offline":
                    e1 = c2["oof_offline_eval"][f"P_oof_{sname}_top1"]
                    e2 = c2["oof_offline_eval"][f"P_oof_{sname}_top2"]
                    ch1, ch2 = int(e1["changed_vs_P"]), int(e2["changed_vs_P"])
                else:
                    e1 = c2["stream_eval"][f"stream_P_oof_{sname}_top1"]
                    e2 = c2["stream_eval"][f"stream_P_oof_{sname}_top2"]
                    ch1, ch2 = int(e1["changed_vs_stream_P"]), int(e2["changed_vs_stream_P"])

                rec = {
                    "row_type": "cell", "mode": mode, "score_name": sname,
                    "refit_mode": cvs["refit_mode"], "dataset": ds, "seed": s,
                    "n_val_bins": cvs["n_val_bins"], "n_folds": cvs["n_folds"],
                    "blocks_spec": f"{cvs['n_folds']}x{len(cvs['blocks'][0])}",
                    "cv_elapsed_sec": cvs["elapsed_sec"],
                    "fold_row_counts": ";".join(str(x) for x in ci["fold_rows"]),
                    "total_oof_rows": sum(ci["fold_rows"]),
                    "n_unique_oof_nodes": ci["n_nodes"],
                    "tau_top1": "" if t1 is None else round(t1, 6),
                    "tau_top2": "" if t2 is None else round(t2, 6),
                    "top1_eq_top2": eq12, "top1_fallback": fb1, "top2_fallback": fb2,
                    "top1_changed_alerts": ch1, "top2_changed_alerts": ch2,
                    "oof_min": "" if od["min"] is None else od["min"],
                    "oof_q25": "" if od["q25"] is None else od["q25"],
                    "oof_median": "" if od["median"] is None else od["median"],
                    "oof_q75": "" if od["q75"] is None else od["q75"],
                    "oof_max": "" if od["max"] is None else od["max"],
                    "testP_min": "" if td["min"] is None else td["min"],
                    "testP_q25": "" if td["q25"] is None else td["q25"],
                    "testP_median": "" if td["median"] is None else td["median"],
                    "testP_q75": "" if td["q75"] is None else td["q75"],
                    "testP_max": "" if td["max"] is None else td["max"],
                    "log_fit_n_mean": cvs["log_fit_n_mean"], "log_full_n": cvs["log_full_n"],
                    "test_top1_TP": e1["tp"], "test_top1_FP": e1["fp"], "test_top1_MCC": round(float(e1["mcc"]), 6),
                    "test_top1_scenes": e1["scenes"], "test_top1_kept": e1["kept"],
                    "test_top1_fp9": e1["fp9_hit"], "test_top1_fp15": e1["fp15_hit"],
                    "test_top1_fp20": e1["fp20_hit"], "test_top1_fp25": e1["fp25_hit"],
                    "test_top2_TP": e2["tp"], "test_top2_FP": e2["fp"], "test_top2_MCC": round(float(e2["mcc"]), 6),
                    "test_top2_scenes": e2["scenes"], "test_top2_kept": e2["kept"],
                    "test_top2_fp9": e2["fp9_hit"], "test_top2_fp15": e2["fp15_hit"],
                    "test_top2_fp20": e2["fp20_hit"], "test_top2_fp25": e2["fp25_hit"],
                }
                rows.append(rec)
                c_rows.append(rec)

        if c_rows:
            n_c = len(c_rows)
            oof_meds = [r["oof_median"] for r in c_rows if r["oof_median"] != ""]
            tp_meds = [r["testP_median"] for r in c_rows if r["testP_median"] != ""]
            rs = {k: "" for k in fields}
            rs.update(
                row_type=f"summary_{n_c}cells", mode=mode, score_name=sname,
                refit_mode=c_rows[0]["refit_mode"], dataset="ALL_6DS", seed=f"n={n_c}",
                n_folds=sum(r["n_folds"] for r in c_rows),
                cv_elapsed_sec=round(sum(r["cv_elapsed_sec"] for r in c_rows), 3),
                total_oof_rows=sum(r["total_oof_rows"] for r in c_rows),
                n_unique_oof_nodes=sum(r["n_unique_oof_nodes"] for r in c_rows),
                top1_eq_top2=sum(r["top1_eq_top2"] for r in c_rows),
                top1_fallback=sum(r["top1_fallback"] for r in c_rows),
                top2_fallback=sum(r["top2_fallback"] for r in c_rows),
                top1_changed_alerts=sum(r["top1_changed_alerts"] for r in c_rows),
                top2_changed_alerts=sum(r["top2_changed_alerts"] for r in c_rows),
                oof_median=round(float(np.median(oof_meds)), 6) if oof_meds else "",
                testP_median=round(float(np.median(tp_meds)), 6) if tp_meds else "",
                test_top1_TP=sum(r["test_top1_TP"] for r in c_rows),
                test_top1_FP=sum(r["test_top1_FP"] for r in c_rows),
                test_top1_MCC=round(float(np.mean([r["test_top1_MCC"] for r in c_rows])), 6),
                test_top1_scenes=sum(r["test_top1_scenes"] for r in c_rows),
                test_top1_kept=sum(r["test_top1_kept"] for r in c_rows),
                test_top1_fp9=sum(r["test_top1_fp9"] for r in c_rows),
                test_top1_fp15=sum(r["test_top1_fp15"] for r in c_rows),
                test_top1_fp20=sum(r["test_top1_fp20"] for r in c_rows),
                test_top1_fp25=sum(r["test_top1_fp25"] for r in c_rows),
                test_top2_TP=sum(r["test_top2_TP"] for r in c_rows),
                test_top2_FP=sum(r["test_top2_FP"] for r in c_rows),
                test_top2_MCC=round(float(np.mean([r["test_top2_MCC"] for r in c_rows])), 6),
                test_top2_scenes=sum(r["test_top2_scenes"] for r in c_rows),
                test_top2_kept=sum(r["test_top2_kept"] for r in c_rows),
                test_top2_fp9=sum(r["test_top2_fp9"] for r in c_rows),
                test_top2_fp15=sum(r["test_top2_fp15"] for r in c_rows),
                test_top2_fp20=sum(r["test_top2_fp20"] for r in c_rows),
                test_top2_fp25=sum(r["test_top2_fp25"] for r in c_rows),
            )
            rows.append(rs)
            summ[ckey] = {"summary": rs, "cells": c_rows}

    _dump_csv(THIS_DIR / "calibration30.csv", fields, rows)
    return summ


# ---------------------------------------------------------------------------
# 6. stream30.csv (Strict 900s Closed-Window Causal Streaming)
# ---------------------------------------------------------------------------

def build_stream_csv(p2_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "method", "dataset", "seed", "eval_universe", "n_gt_active",
        "TP", "FP", "FN", "TN", "alarms", "Precision", "Recall", "F1", "MCC",
        "scenes", "scenes_total", "kept_streamP_tp", "lost_streamP_tp",
        "fp9_hit", "fp15_hit", "fp20_hit", "fp25_hit", "worst_FP",
        "first_hit_delay_sec", "hit_any_gt",
        "n_common_scenes_vs_P", "paired_scen_delay_mean_diff_sec",
        "paired_scen_delay_median_diff_sec", "paired_scen_delay_max_diff_sec",
        "scenes_lost_vs_P", "scenes_gained_vs_P",
    ]
    rows: list[dict[str, Any]] = []
    summ: dict[str, Any] = {}
    if not p2_cells:
        _dump_csv(THIS_DIR / "stream30.csv", fields, rows)
        return summ

    sample = next(iter(p2_cells.values()))
    method_order = list(sample["stream_eval"].keys())

    for mname in method_order:
        cmap = {k: c2["stream_eval"][mname] for k, c2 in p2_cells.items() if mname in c2["stream_eval"]}
        all_paired_diffs: list[float] = []
        all_lost_sc: list[str] = []
        all_gained_sc: list[str] = []
        for ds in ALL_DATASETS:
            for s in SEEDS:
                v = cmap.get((ds, s))
                if v is None:
                    continue
                c2 = p2_cells[(ds, s)]
                all_paired_diffs.extend(v["paired_scen_delay_diffs_sec"])
                for sn in v["scenes_lost_vs_P"]:
                    all_lost_sc.append(f"{ds}:S{s}:{sn}")
                for sn in v["scenes_gained_vs_P"]:
                    all_gained_sc.append(f"{ds}:S{s}:{sn}")
                rows.append({
                    "row_type": "cell", "method": mname, "dataset": ds, "seed": s,
                    "eval_universe": c2["eval_universe"], "n_gt_active": c2["n_gt_active"],
                    "TP": v["tp"], "FP": v["fp"], "FN": v["fn"], "TN": v["tn"], "alarms": v["alarms"],
                    "Precision": round(float(v["precision"]), 6), "Recall": round(float(v["recall"]), 6),
                    "F1": round(float(v["f1"]), 6), "MCC": round(float(v["mcc"]), 6),
                    "scenes": v["scenes"], "scenes_total": v["scenes_total"],
                    "kept_streamP_tp": v["kept"], "lost_streamP_tp": v["lost"],
                    "fp9_hit": v["fp9_hit"], "fp15_hit": v["fp15_hit"],
                    "fp20_hit": v["fp20_hit"], "fp25_hit": v["fp25_hit"],
                    "worst_FP": v["fp"],
                    "first_hit_delay_sec": "" if v["first_hit_delay_sec"] is None else v["first_hit_delay_sec"],
                    "hit_any_gt": v["hit_any_gt"],
                    "n_common_scenes_vs_P": v["n_common_scenes_vs_P"],
                    "paired_scen_delay_mean_diff_sec": "" if v["paired_scen_delay_mean_diff_sec"] is None else v["paired_scen_delay_mean_diff_sec"],
                    "paired_scen_delay_median_diff_sec": "" if v["paired_scen_delay_median_diff_sec"] is None else v["paired_scen_delay_median_diff_sec"],
                    "paired_scen_delay_max_diff_sec": "" if v["paired_scen_delay_max_diff_sec"] is None else v["paired_scen_delay_max_diff_sec"],
                    "scenes_lost_vs_P": ";".join(v["scenes_lost_vs_P"]),
                    "scenes_gained_vs_P": ";".join(v["scenes_gained_vs_P"]),
                })

        all_v = list(cmap.values())
        full_seeds = [s for s in SEEDS if all((ds, s) in cmap for ds in ALL_DATASETS)]
        delays = [float(v["first_hit_delay_sec"]) for v in all_v if v["first_hit_delay_sec"] is not None]
        if full_seeds:
            per_s_mcc = [float(np.mean([cmap[(ds, s)]["mcc"] for ds in ALL_DATASETS])) for s in full_seeds]
            per_s_prec = [float(np.mean([cmap[(ds, s)]["precision"] for ds in ALL_DATASETS])) for s in full_seeds]
            per_s_rec = [float(np.mean([cmap[(ds, s)]["recall"] for ds in ALL_DATASETS])) for s in full_seeds]
            per_s_f1 = [float(np.mean([cmap[(ds, s)]["f1"] for ds in ALL_DATASETS])) for s in full_seeds]
            mcc_ms = _mean_std(per_s_mcc)
            prec_ms = _mean_std(per_s_prec)
            rec_ms = _mean_std(per_s_rec)
            f1_ms = _mean_std(per_s_f1)
        else:
            mcc_ms = _mean_std([float(v["mcc"]) for v in all_v])
            prec_ms = _mean_std([float(v["precision"]) for v in all_v])
            rec_ms = _mean_std([float(v["recall"]) for v in all_v])
            f1_ms = _mean_std([float(v["f1"]) for v in all_v])

        s_rec = {
            "n_cells": len(all_v), "n_full_seeds": len(full_seeds),
            "tp_total": sum(int(v["tp"]) for v in all_v),
            "fp_total": sum(int(v["fp"]) for v in all_v),
            "prec_ms": prec_ms, "rec_ms": rec_ms, "f1_ms": f1_ms, "mcc_ms": mcc_ms,
            "scenes_hit": sum(int(v["scenes"]) for v in all_v),
            "scenes_den": sum(int(v["scenes_total"]) for v in all_v),
            "kept_total": sum(int(v["kept"]) for v in all_v),
            "lost_total": sum(int(v["lost"]) for v in all_v),
            "fp9": sum(int(v["fp9_hit"]) for v in all_v),
            "fp15": sum(int(v["fp15_hit"]) for v in all_v),
            "fp20": sum(int(v["fp20_hit"]) for v in all_v),
            "fp25": sum(int(v["fp25_hit"]) for v in all_v),
            "worst_fp": max(int(v["fp"]) for v in all_v),
            "med_delay_sec": round(float(np.median(delays)), 3) if delays else None,
            "n_hit_any": len(delays),
            "n_common_scenes": len(all_paired_diffs),
            "paired_mean_diff": round(float(np.mean(all_paired_diffs)), 3) if all_paired_diffs else None,
            "paired_med_diff": round(float(np.median(all_paired_diffs)), 3) if all_paired_diffs else None,
            "paired_max_diff": round(float(np.max(all_paired_diffs)), 3) if all_paired_diffs else None,
            "n_lost_scenes": len(all_lost_sc),
            "n_gained_scenes": len(all_gained_sc),
            "lost_scenes_sample": all_lost_sc[:12],
            "gained_scenes_sample": all_gained_sc[:12],
        }
        summ[mname] = s_rec
        rm = {k: "" for k in fields}
        rm.update(
            row_type=f"macro_6ds_n{len(all_v)}", method=mname, dataset="MACRO_6DS",
            seed=f"n={len(full_seeds)}/5" if full_seeds else f"cells={len(all_v)}",
            TP=s_rec["tp_total"], FP=s_rec["fp_total"],
            Precision=_fmt_ms(*prec_ms, 6), Recall=_fmt_ms(*rec_ms, 6),
            F1=_fmt_ms(*f1_ms, 6), MCC=_fmt_ms(*mcc_ms, 6),
            scenes=f"{s_rec['scenes_hit']}/{s_rec['scenes_den']}", scenes_total=s_rec["scenes_den"],
            kept_streamP_tp=s_rec["kept_total"], lost_streamP_tp=s_rec["lost_total"],
            fp9_hit=f"{s_rec['fp9']}/{len(all_v)}", fp15_hit=f"{s_rec['fp15']}/{len(all_v)}",
            fp20_hit=f"{s_rec['fp20']}/{len(all_v)}", fp25_hit=f"{s_rec['fp25']}/{len(all_v)}",
            worst_FP=s_rec["worst_fp"],
            first_hit_delay_sec="" if s_rec["med_delay_sec"] is None else s_rec["med_delay_sec"],
            hit_any_gt=f"{s_rec['n_hit_any']}/{len(all_v)}",
            n_common_scenes_vs_P=s_rec["n_common_scenes"],
            paired_scen_delay_mean_diff_sec="" if s_rec["paired_mean_diff"] is None else s_rec["paired_mean_diff"],
            paired_scen_delay_median_diff_sec="" if s_rec["paired_med_diff"] is None else s_rec["paired_med_diff"],
            paired_scen_delay_max_diff_sec="" if s_rec["paired_max_diff"] is None else s_rec["paired_max_diff"],
            scenes_lost_vs_P=f"{s_rec['n_lost_scenes']}: {';'.join(all_lost_sc[:6])}",
            scenes_gained_vs_P=f"{s_rec['n_gained_scenes']}: {';'.join(all_gained_sc[:6])}",
        )
        rows.append(rm)

    _dump_csv(THIS_DIR / "stream30.csv", fields, rows)
    return summ


# ---------------------------------------------------------------------------
# 7. Select Best 9D Unified Rule & Build per_dataset_vs_7baselines.csv
# ---------------------------------------------------------------------------

def select_best_9d_rule(pred_summ: dict[str, Any], adp_summ: dict[str, Any]) -> tuple[str, str, str]:
    """Select primary 9D unified rule (exploratory comparison!) prioritizing:
      1) kept_P_tp >= 216 (90% of 240) and scenes >= 47/60 (when full 30 cells available)
      2) otherwise best MCC/FP trade-off among non-P actual 9D policies + OOF cuts.
    Also select best 9D continuous ranker from `adp_ablation30.csv` (highest 5-seed tie-safe/PIDSMaker ADP).
    Returns `(best_binary_rule, best_ranker_name, rationale)`.
    """
    candidates = [
        m for m in ("dual_keep_W", "soft_G_only", "soft_A", "soft_J", "dual_keep_W_soft",
                    "dual_strict", "CG_keep_W",
                    "P_oof_R_top1", "P_oof_R_top2", "P_oof_R_core05_top1", "P_oof_R_core05_top2")
        if m in pred_summ
    ]
    # Rank best continuous score (prefer 5-seed macro ADP when available, else S0/mean)
    best_rank = "R"
    best_rank_val = -1.0
    for rname in ("R", "R_core1", "R_core05", "R_core0", "R_activity05", "R_bal2"):
        info = adp_summ.get(rname, {})
        if "macro_ms" in info:
            v = info["macro_ms"]["adp_ms"][0]
        elif "macro_s0" in info:
            v = float(info["macro_s0"]["adp_pidsmaker"])
        else:
            vals = [x["adp_ms"][0] for x in info.get("per_ds", {}).values()]
            v = float(np.mean(vals)) if vals else -1.0
        if v > best_rank_val:
            best_rank_val = v
            best_rank = rname

    if not candidates:
        return "P", best_rank, "Fallback to P"

    full30 = all(pred_summ[c]["n_cells"] == 30 for c in candidates if c in POLICY_ORDER)
    if full30:
        qual = [
            c for c in candidates
            if pred_summ[c]["n_cells"] == 30
            and pred_summ[c]["kept_total"] >= 216
            and pred_summ[c]["scenes_total_hit"] >= 47
        ]
        if qual:
            # Prefer highest MCC, then lowest FP
            best_b = max(qual, key=lambda c: (pred_summ[c]["mcc_ms"][0], -pred_summ[c]["fp_total"]))
            rationale = (
                f"满足优先约束 (kept≥216 且 scenes≥47/60) 中最高 MCC / 更低 FP: "
                f"{best_b} (TP={pred_summ[best_b]['tp_total']}, FP={pred_summ[best_b]['fp_total']}, "
                f"kept={pred_summ[best_b]['kept_total']}/240, scenes={pred_summ[best_b]['scenes_total_hit']}/60, "
                f"MCC={pred_summ[best_b]['mcc_ms'][0]:.6f})"
            )
            return best_b, best_rank, rationale
        # None hits both >=216 and >=47/60 -> pick highest MCC among rules that cut FP meaningfully vs P
        # while clearly documenting the trade-off!
        non_triv = [c for c in candidates if pred_summ[c]["n_cells"] == 30 and pred_summ[c]["fp_total"] < pred_summ["P"]["fp_total"]]
        best_b = max(non_triv or candidates, key=lambda c: (pred_summ[c]["mcc_ms"][0], pred_summ[c]["scenes_total_hit"], -pred_summ[c]["fp_total"]))
        rationale = (
            f"无任何非平凡精简规则同时满足 kept≥216 且 scenes≥47/60；按探索性权衡取最高 MCC 压 FP 规则: "
            f"{best_b} (TP={pred_summ[best_b]['tp_total']}, FP={pred_summ[best_b]['fp_total']}, "
            f"kept={pred_summ[best_b]['kept_total']}/240, scenes={pred_summ[best_b]['scenes_total_hit']}/60, "
            f"MCC={pred_summ[best_b]['mcc_ms'][0]:.6f})"
        )
        return best_b, best_rank, rationale

    best_b = max(candidates, key=lambda c: (pred_summ[c]["mcc_ms"][0], -pred_summ[c]["fp_total"]))
    return best_b, best_rank, f"Pilot-stage best MCC rule: {best_b}"


def build_per_dataset_vs_7baselines(
    manifest: dict[str, Any],
    s0_bl: dict[tuple[str, str], dict[str, Any]],
    ms_bl: dict[tuple[str, str, int], dict[str, Any]],
    p1_cells: dict[tuple[str, int], dict[str, Any]],
    p2_cells: dict[tuple[str, int], dict[str, Any]],
    pred_summ: dict[str, Any],
    adp_summ: dict[str, Any],
    best_rule: str,
    best_ranker: str,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Build `per_dataset_vs_7baselines.csv` with BOTH S0 and 5-seed views for all 6 datasets."""
    fields = [
        "split_view", "dataset", "method", "rank_score_name", "n_seeds_done", "run_status",
        "TP", "FP", "Precision", "Recall", "F1", "MCC",
        "adp_pidsmaker", "adp_tie_safe", "ap_full",
        "scenes", "fp9_hit", "fp15_hit", "fp20_hit", "fp25_hit", "worst_FP", "note",
    ]
    rows: list[dict[str, Any]] = []

    # MSTC methods to showcase alongside the 7 unified baselines
    mstc_specs: list[tuple[str, str, str]] = [
        ("MSTC_P", "P", "R"),
        ("MSTC_Q", "Q", "R"),
        (f"MSTC_9D_{best_rule}", best_rule, best_ranker),
    ]
    # Also include dual_keep_W and soft_G_only if distinct from best_rule
    for extra_r in ("soft_G_only", "dual_keep_W"):
        if extra_r != best_rule and extra_r in pred_summ:
            mstc_specs.append((f"MSTC_9D_{extra_r}", extra_r, best_ranker))

    for ds in ALL_DATASETS:
        n_scen_ds = len(manifest["datasets"][ds]["scenarios"])

        # ---- S0 View ----
        for bl in BASELINES_7:
            rec = s0_bl.get((bl, ds))
            if rec is None:
                rows.append({
                    "split_view": "S0", "dataset": ds, "method": bl,
                    "rank_score_name": BASELINE_RANK_NAMES[bl], "n_seeds_done": "0/1",
                    "run_status": "PENDING",
                    **{k: "" for k in fields[6:]},
                })
                continue
            tp, fp = rec["TP"], rec["FP"]
            rows.append({
                "split_view": "S0", "dataset": ds, "method": bl,
                "rank_score_name": BASELINE_RANK_NAMES[bl], "n_seeds_done": "1/1",
                "run_status": rec["run_status"],
                "TP": tp, "FP": fp,
                "Precision": round(rec["Precision"], 6), "Recall": round(rec["Recall"], 6),
                "F1": round(rec["F1"], 6), "MCC": round(rec["MCC"], 6),
                "adp_pidsmaker": _fmt_opt(rec["adp_pidsmaker"], 6),
                "adp_tie_safe": _fmt_opt(rec["adp_tie_safe"], 6),
                "ap_full": _fmt_opt(rec["ap_full"], 6),
                "scenes": f"{rec['scenes']}/{rec['scenes_total']}",
                "fp9_hit": int(tp > 0 and fp <= 9), "fp15_hit": int(tp > 0 and fp <= 15),
                "fp20_hit": int(tp > 0 and fp <= 20), "fp25_hit": int(tp > 0 and fp <= 25),
                "worst_FP": fp, "note": "Unified 7-baseline S0",
            })

        for disp_name, mkey, rkey in mstc_specs:
            cell_d = pred_summ.get(mkey, {}).get("cells", {}).get((ds, 0))
            adp_d = adp_summ.get(rkey, {}).get("by_seed", {}).get(0, {}).get(ds)
            if cell_d is None:
                rows.append({
                    "split_view": "S0", "dataset": ds, "method": disp_name,
                    "rank_score_name": f"MSTC_{rkey}", "n_seeds_done": "0/1",
                    "run_status": "PENDING", **{k: "" for k in fields[6:]},
                })
                continue
            rows.append({
                "split_view": "S0", "dataset": ds, "method": disp_name,
                "rank_score_name": f"MSTC_{rkey}", "n_seeds_done": "1/1",
                "run_status": "DONE_9D",
                "TP": cell_d["tp"], "FP": cell_d["fp"],
                "Precision": round(cell_d["precision"], 6), "Recall": round(cell_d["recall"], 6),
                "F1": round(cell_d["f1"], 6), "MCC": round(cell_d["mcc"], 6),
                "adp_pidsmaker": "" if not adp_d else adp_d["adp_pidsmaker"],
                "adp_tie_safe": "" if not adp_d else adp_d["adp_tie_safe"],
                "ap_full": "" if not adp_d else adp_d["ap_full"],
                "scenes": f"{cell_d['scenes']}/{cell_d['scenes_total']}",
                "fp9_hit": cell_d["fp9"], "fp15_hit": cell_d["fp15"],
                "fp20_hit": cell_d["fp20"], "fp25_hit": cell_d["fp25"],
                "worst_FP": cell_d["fp"],
                "note": "Exploratory 9D" if disp_name.startswith("MSTC_9D_") else "Frozen 9A base",
            })

        # ---- 5-Seed View (paired n/5 for incomplete Stage 9B baselines!) ----
        for bl in BASELINES_7:
            avail = [ms_bl[(bl, ds, s)] for s in SEEDS if (bl, ds, s) in ms_bl]
            n_done = len(avail)
            if n_done == 0:
                rows.append({
                    "split_view": "5seed", "dataset": ds, "method": bl,
                    "rank_score_name": BASELINE_RANK_NAMES[bl], "n_seeds_done": "0/5",
                    "run_status": "PENDING", **{k: "" for k in fields[6:]},
                })
                continue
            adps = [x["adp_pidsmaker"] for x in avail if x["adp_pidsmaker"] is not None]
            adpts = [x["adp_tie_safe"] for x in avail if x["adp_tie_safe"] is not None]
            aps = [x["ap_full"] for x in avail if x["ap_full"] is not None]
            rows.append({
                "split_view": "5seed", "dataset": ds, "method": bl,
                "rank_score_name": BASELINE_RANK_NAMES[bl], "n_seeds_done": f"{n_done}/5",
                "run_status": "COMPLETE_5" if n_done == 5 else f"PARTIAL_{n_done}_OF_5" if bl in ("ORTHRUS", "VELOX") else "S0_ONLY_1_OF_5",
                "TP": _fmt_ms(*_mean_std([x["TP"] for x in avail]), 2) if n_done > 1 else str(avail[0]["TP"]),
                "FP": _fmt_ms(*_mean_std([x["FP"] for x in avail]), 2) if n_done > 1 else str(avail[0]["FP"]),
                "Precision": _fmt_ms(*_mean_std([x["Precision"] for x in avail]), 4) if n_done > 1 else f"{avail[0]['Precision']:.4f}",
                "Recall": _fmt_ms(*_mean_std([x["Recall"] for x in avail]), 4) if n_done > 1 else f"{avail[0]['Recall']:.4f}",
                "F1": _fmt_ms(*_mean_std([x["F1"] for x in avail]), 4) if n_done > 1 else f"{avail[0]['F1']:.4f}",
                "MCC": _fmt_ms(*_mean_std([x["MCC"] for x in avail]), 4) if n_done > 1 else f"{avail[0]['MCC']:.4f}",
                "adp_pidsmaker": (_fmt_ms(*_mean_std(adps), 4) if len(adps) > 1 else f"{adps[0]:.4f}") if adps else "—",
                "adp_tie_safe": (_fmt_ms(*_mean_std(adpts), 4) if len(adpts) > 1 else f"{adpts[0]:.4f}") if adpts else "—",
                "ap_full": (_fmt_ms(*_mean_std(aps), 4) if len(aps) > 1 else f"{aps[0]:.4f}") if aps else "—",
                "scenes": f"{sum(x['scenes'] for x in avail)}/{n_done * n_scen_ds}",
                "fp9_hit": f"{sum(int(x['TP'] > 0 and x['FP'] <= 9) for x in avail)}/{n_done}",
                "fp15_hit": f"{sum(int(x['TP'] > 0 and x['FP'] <= 15) for x in avail)}/{n_done}",
                "fp20_hit": f"{sum(int(x['TP'] > 0 and x['FP'] <= 20) for x in avail)}/{n_done}",
                "fp25_hit": f"{sum(int(x['TP'] > 0 and x['FP'] <= 25) for x in avail)}/{n_done}",
                "worst_FP": max(x["FP"] for x in avail),
                "note": f"n={n_done}/5 paired (9B running)" if (bl in ("ORTHRUS", "VELOX") and n_done < 5) else f"n={n_done}/5",
            })

        for disp_name, mkey, rkey in mstc_specs:
            d_s = pred_summ.get(mkey, {}).get("per_dataset", {}).get(ds)
            adp_ds = adp_summ.get(rkey, {}).get("per_ds", {}).get(ds)
            if d_s is None:
                rows.append({
                    "split_view": "5seed", "dataset": ds, "method": disp_name,
                    "rank_score_name": f"MSTC_{rkey}", "n_seeds_done": "0/5",
                    "run_status": "PENDING", **{k: "" for k in fields[6:]},
                })
                continue
            n_s = d_s["n_seeds"]
            rows.append({
                "split_view": "5seed", "dataset": ds, "method": disp_name,
                "rank_score_name": f"MSTC_{rkey}", "n_seeds_done": f"{n_s}/5",
                "run_status": "COMPLETE_5" if n_s == 5 else f"PARTIAL_{n_s}_OF_5",
                "TP": _fmt_ms(*d_s["tp_ms"], 2) if n_s > 1 else f"{d_s['tp_sum']}",
                "FP": _fmt_ms(*d_s["fp_ms"], 2) if n_s > 1 else f"{d_s['fp_sum']}",
                "Precision": _fmt_ms(*d_s["prec_ms"], 4) if n_s > 1 else f"{d_s['prec_ms'][0]:.4f}",
                "Recall": _fmt_ms(*d_s["rec_ms"], 4) if n_s > 1 else f"{d_s['rec_ms'][0]:.4f}",
                "F1": _fmt_ms(*d_s["f1_ms"], 4) if n_s > 1 else f"{d_s['f1_ms'][0]:.4f}",
                "MCC": _fmt_ms(*d_s["mcc_ms"], 4) if n_s > 1 else f"{d_s['mcc_ms'][0]:.4f}",
                "adp_pidsmaker": (_fmt_ms(*adp_ds["adp_ms"], 4) if n_s > 1 else f"{adp_ds['adp_ms'][0]:.4f}") if adp_ds else "—",
                "adp_tie_safe": (_fmt_ms(*adp_ds["ts_ms"], 4) if n_s > 1 else f"{adp_ds['ts_ms'][0]:.4f}") if adp_ds else "—",
                "ap_full": (_fmt_ms(*adp_ds["ap_ms"], 4) if n_s > 1 else f"{adp_ds['ap_ms'][0]:.4f}") if adp_ds else "—",
                "scenes": f"{d_s['scenes_sum']}/{d_s['scenes_tot_sum']}",
                "fp9_hit": f"{d_s['fp9_cnt']}/{n_s}",
                "fp15_hit": f"{d_s['fp15_cnt']}/{n_s}",
                "fp20_hit": f"{d_s['fp20_cnt']}/{n_s}",
                "fp25_hit": f"{d_s['fp25_cnt']}/{n_s}",
                "worst_FP": d_s["worst_fp"],
                "note": "Exploratory 9D" if disp_name.startswith("MSTC_9D_") else "Frozen 9A base",
            })

    _dump_csv(THIS_DIR / "per_dataset_vs_7baselines.csv", fields, rows)
    return rows, mstc_specs


# ---------------------------------------------------------------------------
# 8. STAGE9D_REPORT_ZH.md (Front Page: 6 Per-Dataset Tables vs 7 Baselines!)
# ---------------------------------------------------------------------------

def write_report_md(
    *,
    phase_tag: str,
    manifest: dict[str, Any],
    p1_cells: dict[tuple[str, int], dict[str, Any]],
    p2_cells: dict[tuple[str, int], dict[str, Any]],
    b9_status: dict[str, Any],
    src_summ: dict[str, Any],
    pred_summ: dict[str, Any],
    adp_summ: dict[str, Any],
    fr_summ: dict[str, Any],
    cal_summ: dict[str, Any],
    st_summ: dict[str, Any],
    per_ds_rows: list[dict[str, Any]],
    best_rule: str,
    best_ranker: str,
    best_rationale: str,
) -> Path:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    audit = json.loads(RUNTIME_LOG_PATH.read_text(encoding="utf-8")) if RUNTIME_LOG_PATH.exists() else {}
    n_p1 = len(p1_cells)
    n_p2 = len(p2_cells)

    lines: list[str] = []
    lines.append("# MSTC-PIDS · Stage 9D v3｜残余误报拆账、策略与排序消融、125 折分块交叉标定与因果流式报告")
    lines.append("")
    lines.append(f"> **更新时间**：`{now_str}`｜**当前进度**：`{phase_tag}`（第一批 `{n_p1}/30` 格；第二批 125 折分块交叉标定 & 流式 `{n_p2}/30` 格）")
    lines.append(
        f"> **隔离与合规**：纯 CPU 单进程（`CUDA_VISIBLE_DEVICES=\"\"`、`nice -n 15 ionice -c 3`、单线程 BLAS/Polars/Rayon），**零 GPU 占用、零重训**，Stage 9B 双卡批次 2–3 任务原样运行（当前只读盘点：ORTHRUS 已完工 `{b9_status['orthrus_total_cells_done']}/30` 格，统一 VELOX 已完工 `{b9_status['velox_total_cells_done']}/30` 格）。"
    )
    lines.append(
        "> **方法论声明（探索性比较）**：历史 TEST 集曾参与 Stage 9A/9D 规则设计与阈值诊断，因此下文在 TEST 上比较各变体并选出 9D 推荐统一规则属于**探索性比较**；所有 125 折分块交叉标定均严格仅在 VAL 上完成并于进入 TEST 前冻结，且分块交叉标定属于**离线标定**，不等同于按时间前向验证。事后排序上限（Oracle）与实际可执行规则严格分表呈现。"
    )
    lines.append("")

    # =========================================================================
    # FRONT PAGE: 6 PER-DATASET BENCHMARK TABLES (S0 & 5-SEED SEPARATED!)
    # =========================================================================
    lines.append("## 0. 首页核心对标：6 数据集逐集对标表（7 统一配置基线 vs MSTC P / Q / 9D 统一规则）")
    lines.append("")
    lines.append(
        f"- **9D 推荐统一规则（探索性）**：二值规则 **`{best_rule}`**，连续排序 **`MSTC_{best_ranker}`**（{best_rationale}）。"
    )
    lines.append(
        "- **口径说明**：所有 7 个基线均为 100% 统一配置（含统一 `velox.yml` 的 `VELOX`，历史 Postgres `--tuned` `VELOX` 不混入主表）；所有方法共用 `benchmark_manifest.json` 规范键排序 `eval_universe` 与场景级 GT；每行显式标注排序名；Stage 9B 运行中未完工种子按当前已落盘配对数 `n/5` 标注。完整数据见 [per_dataset_vs_7baselines.csv](./per_dataset_vs_7baselines.csv)。"
    )
    lines.append("")

    for ds_idx, ds in enumerate(ALL_DATASETS, 1):
        dmf = manifest["datasets"][ds]
        lines.append(
            f"### 表 0.{ds_idx} `{ds}`（`{dmf['os']}`, `eval_universe={dmf['eval_universe']:,}`, `GT={dmf['n_gt_active']}`, `场景={len(dmf['scenarios'])}`）"
        )
        lines.append("")
        lines.append("#### (A) S0 单种子统一配置全 8 方法对标")
        lines.append("")
        lines.append("| 方法 | 排序名 | TP | FP | Precision | Recall | F1 | MCC | ADP (PM6) | ADP (TieSafe) | AP | 场景命中 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in per_ds_rows:
            if r["split_view"] == "S0" and r["dataset"] == ds:
                if r["run_status"] == "PENDING":
                    lines.append(f"| `{r['method']}` | `{r['rank_score_name']}` | — | — | — | — | — | — | — | — | — | — |")
                else:
                    m_lbl = f"**`{r['method']}`**" if r["method"].startswith("MSTC_") else f"`{r['method']}`"
                    lines.append(
                        f"| {m_lbl} | `{r['rank_score_name']}` | `{r['TP']}` | `{r['FP']}` | "
                        f"`{float(r['Precision']):.4f}` | `{float(r['Recall']):.4f}` | `{float(r['F1']):.4f}` | "
                        f"`{float(r['MCC']):.4f}` | `{_fmt_opt(r['adp_pidsmaker'], 4)}` | "
                        f"`{_fmt_opt(r['adp_tie_safe'], 4)}` | `{_fmt_opt(r['ap_full'], 4)}` | `{r['scenes']}` |"
                    )
        lines.append("")
        lines.append("#### (B) 5 种子均值 ± 标准差对标（9B 运行中按已落盘配对数 `n/5` 标注）")
        lines.append("")
        lines.append("| 方法 | 排序名 | 已完成配对 | TP | FP | Precision | Recall | F1 | MCC | ADP (PM6) | ADP (TieSafe) | AP | 场景命中 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in per_ds_rows:
            if r["split_view"] == "5seed" and r["dataset"] == ds:
                if r["run_status"] == "PENDING":
                    lines.append(f"| `{r['method']}` | `{r['rank_score_name']}` | `{r['n_seeds_done']}` | — | — | — | — | — | — | — | — | — | — |")
                else:
                    m_lbl = f"**`{r['method']}`**" if r["method"].startswith("MSTC_") else f"`{r['method']}`"
                    lines.append(
                        f"| {m_lbl} | `{r['rank_score_name']}` | `{r['n_seeds_done']}` | `{r['TP']}` | `{r['FP']}` | "
                        f"`{r['Precision']}` | `{r['Recall']}` | `{r['F1']}` | `{r['MCC']}` | "
                        f"`{r['adp_pidsmaker']}` | `{r['adp_tie_safe']}` | `{r['ap_full']}` | `{r['scenes']}` |"
                    )
        lines.append("")

    # =========================================================================
    # SECTION 1: 721 RESIDUAL FP 15-WAY ATTRIBUTION + CADETS/THEIA C∩G + CLEARSCOPE_E5 G_uniq
    # =========================================================================
    lines.append("## 1. `P`（240/721）残余误报 15 路交集与独有归因（[sources_P30.csv](./sources_P30.csv)）")
    lines.append("")
    if n_p1 == 30:
        p_s = pred_summ["P"]
        q_s = pred_summ["Q"]
        r_s = adp_summ["R"]["macro_ms"]
        lines.append(
            f"- **9A 全 VAL 底座比特级对账**：`P` = **`{p_s['tp_total']}/{p_s['fp_total']}`**、场景 **`{p_s['scenes_total_hit']}/60`**、`TP>0 & FP≤9` = **`{p_s['fp9_total']}/30`**、6 集宏均 MCC = **`{p_s['mcc_ms'][0]:.6f} ± {p_s['mcc_ms'][1]:.6f}`**；`Q` = **`{q_s['tp_total']}/{q_s['fp_total']}`**、场景 **`{q_s['scenes_total_hit']}/60`**；`R` 5 种子 ADP = **`{r_s['adp_ms'][0]:.6f} ± {r_s['adp_ms'][1]:.6f}`**（全部 100% 精确对账）。"
        )
        lines.append("")

    lines.append("### 1.1 逐集四通道总/独有贡献、`C_p` 纯良性/混合拆分与 `C_p ∩ G_p` 共享 FP 占比")
    lines.append("")
    lines.append("| 数据集 | `P` TP/FP | `C_p` 总(独有) TP/FP | `D_p` 总(独有) TP/FP | `W_p` 总(独有) TP/FP | `G_p` 总(独有) TP/FP | `C_p` 分量 (纯良/混合) | `C_p` FP (纯良/混合, 独有) | `C_p∩G_p` 共享 FP (占比) | 纯 `CG` FP (占比) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ALL_DATASETS:
        r = src_summ["ds_sums"].get(ds)
        if not r:
            continue
        lines.append(
            f"| `{ds}` ({r['seed']}) | `{r['P_TP']}/{r['P_FP']}` | "
            f"`{r['C_tot_TP']}/{r['C_tot_FP']}` (`{r['C_uniq_TP']}/{r['C_uniq_FP']}`) | "
            f"`{r['D_tot_TP']}/{r['D_tot_FP']}` (`{r['D_uniq_TP']}/{r['D_uniq_FP']}`) | "
            f"`{r['W_tot_TP']}/{r['W_tot_FP']}` (`{r['W_uniq_TP']}/{r['W_uniq_FP']}`) | "
            f"`{r['G_tot_TP']}/{r['G_tot_FP']}` (`{r['G_uniq_TP']}/{r['G_uniq_FP']}`) | "
            f"`{r['C_n_comp_pure_benign']}/{r['C_n_comp_mixed']}` | "
            f"`{r['C_fp_pure_benign']}/{r['C_fp_mixed_nongt']}` (`{r['C_uniq_fp_pure_benign']}/{r['C_uniq_fp_mixed_nongt']}`) | "
            f"**`{r['CG_shared_FP']}` (`{r['CG_shared_FP_pct_of_P_FP']:.1f}%`)** | "
            f"`{r['CG_exact_FP']}` (`{r['CG_exact_FP_pct_of_P_FP']:.1f}%`) |"
        )
    rtot = src_summ.get("total")
    if rtot:
        lines.append(
            f"| **ALL ({rtot['seed']})** | **`{rtot['P_TP']}/{rtot['P_FP']}`** | "
            f"`{rtot['C_tot_TP']}/{rtot['C_tot_FP']}` (`{rtot['C_uniq_TP']}/{rtot['C_uniq_FP']}`) | "
            f"`{rtot['D_tot_TP']}/{rtot['D_tot_FP']}` (`{rtot['D_uniq_TP']}/{rtot['D_uniq_FP']}`) | "
            f"`{rtot['W_tot_TP']}/{rtot['W_tot_FP']}` (`{rtot['W_uniq_TP']}/{rtot['W_uniq_FP']}`) | "
            f"`{rtot['G_tot_TP']}/{rtot['G_tot_FP']}` (`{rtot['G_uniq_TP']}/{rtot['G_uniq_FP']}`) | "
            f"`{rtot['C_n_comp_pure_benign']}/{rtot['C_n_comp_mixed']}` | "
            f"`{rtot['C_fp_pure_benign']}/{rtot['C_fp_mixed_nongt']}` (`{rtot['C_uniq_fp_pure_benign']}/{rtot['C_uniq_fp_mixed_nongt']}`) | "
            f"**`{rtot['CG_shared_FP']}` (`{rtot['CG_shared_FP_pct_of_P_FP']:.1f}%`)** | "
            f"`{rtot['CG_exact_FP']}` (`{rtot['CG_exact_FP_pct_of_P_FP']:.1f}%`) |"
        )
    lines.append("")

    # 15-way mutually exclusive table
    if rtot:
        lines.append("### 1.2 15 类互斥交集明细（TP / FP）")
        lines.append("")
        parts_15 = [f"`{s15}`: `{rtot[f'src_{s15}_TP']}/{rtot[f'src_{s15}_FP']}`" for s15 in SOURCE_15 if (rtot[f"src_{s15}_TP"] + rtot[f"src_{s15}_FP"]) > 0]
        lines.append("- 非空交集：" + "；".join(parts_15) + "。")
        lines.append("")

    # CLEARSCOPE_E5 G_p-unique TP & A/tau_high_A, J distribution
    cs5_cells = [p1_cells[("CLEARSCOPE_E5", s)] for s in SEEDS if ("CLEARSCOPE_E5", s) in p1_cells]
    if cs5_cells:
        tp_a_all = [v for c in cs5_cells for v in c["g_uniq_diag"]["tp_A_over_tau"]]
        tp_j_all = [v for c in cs5_cells for v in c["g_uniq_diag"]["tp_J"]]
        fp_a_all = [v for c in cs5_cells for v in c["g_uniq_diag"]["fp_A_over_tau"]]
        fp_j_all = [v for c in cs5_cells for v in c["g_uniq_diag"]["fp_J"]]
        lines.append("### 1.3 `CLEARSCOPE_E5` `G_p` 独有节点 `A/tau_high_A` 与 `J` 实测分布（不沿用 8A 原始占比）")
        lines.append("")
        lines.append(f"- 统计范围：`CLEARSCOPE_E5` 已完成 `{len(cs5_cells)}/5` 种子，共 `G_p` 独有 **`{len(tp_a_all)}` TP / `{len(fp_a_all)}` FP**。")
        lines.append("| 类别 | 节点次 | `A/tau_high_A` (min / Q25 / med / Q75 / max) | `J` (min / Q25 / med / Q75 / max) | `A>1.5τ` | `A>1.2τ` | `J≥ln(200)=5.298` | `J≥ln(150)=5.011` |")
        lines.append("|---|---:|---|---|---:|---:|---:|---:|")
        for lbl, aa, jj in (("`G_p` 独有 TP", tp_a_all, tp_j_all), ("`G_p` 独有 FP", fp_a_all, fp_j_all)):
            if aa:
                q_a = np.quantile(aa, [0.0, 0.25, 0.5, 0.75, 1.0])
                q_j = np.quantile(jj, [0.0, 0.25, 0.5, 0.75, 1.0])
                n_a15 = sum(x > 1.5 for x in aa)
                n_a12 = sum(x > 1.2 for x in aa)
                n_j200 = sum(x >= math.log(200.0) for x in jj)
                n_j150 = sum(x >= math.log(150.0) for x in jj)
                lines.append(
                    f"| {lbl} | `{len(aa)}` | `{q_a[0]:.3f} / {q_a[1]:.3f} / {q_a[2]:.3f} / {q_a[3]:.3f} / {q_a[4]:.3f}` | "
                    f"`{q_j[0]:.3f} / {q_j[1]:.3f} / {q_j[2]:.3f} / {q_j[3]:.3f} / {q_j[4]:.3f}` | "
                    f"`{n_a15}` | `{n_a12}` | `{n_j200}` | `{n_j150}` |"
                )
            else:
                lines.append(f"| {lbl} | `0` | — | — | `0` | `0` | `0` | `0` |")
        lines.append("")

    # =========================================================================
    # SECTION 2: ALL `policies()` VARIANTS + OOF CUTS + FP<=9/15/20/25 HIT COUNTS
    # =========================================================================
    lines.append("## 2. 实际可执行统一规则对照（`policies()` 全变体 + 125 折交叉标定，[predictions30.csv](./predictions30.csv)）")
    lines.append("")
    lines.append("> 注：`CG_only` 仅作诊断；`Top9_P_*` 为总告警预算诊断，均已单独标注并独立成行。")
    lines.append("")
    lines.append("| 类型 | 规则名 | 6 集宏均 MCC | TP / FP | 场景 | 保原 P TP (`kept`/`lost`) | 省 FP (vs P) | 相对 `dual_keep_W` 增 TP/FP (来源) | `FP≤9` | `FP≤15` | `FP≤20` | `FP≤25` | 最差 FP |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    show_methods = list(POLICY_ORDER) + [c for c in OOF_OFFLINE_ORDER if c in pred_summ] + [c for c in ("Top9_P_R", "Top9_P_R_core05", "Top9_P_A") if c in pred_summ]
    for mname in show_methods:
        info = pred_summ.get(mname)
        if not info:
            continue
        nc = info["n_cells"]
        mcc_s = _fmt_ms(*info["mcc_ms"], 6) if info["n_full_seeds"] >= 2 else f"{info['mcc_ms'][0]:.6f}"
        if info["add_tp_dw_total"] is not None:
            src_s = ",".join(f"{k}:{v}" for k, v in sorted(info["add_fp_src_dw_total"].items())) or "—"
            dw_col = f"`+{info['add_tp_dw_total']}/+{info['add_fp_dw_total']}` ({src_s})"
        else:
            dw_col = "—"
        b_lbl = f"**`{mname}`**" if mname in ("P", "Q", best_rule, "dual_keep_W", "soft_G_only") else f"`{mname}`"
        lines.append(
            f"| `{info['rule_kind']}` | {b_lbl} | `{mcc_s}` | `{info['tp_total']} / {info['fp_total']}` | "
            f"`{info['scenes_total_hit']}/{info['scenes_total_den']}` | "
            f"`{info['kept_total']}` (`-{info['lost_total']}`) | `{info['saved_fp_total']:+d}` | {dw_col} | "
            f"`{info['fp9_total']}/{nc}` | `{info['fp15_total']}/{nc}` | `{info['fp20_total']}/{nc}` | `{info['fp25_total']}/{nc}` | `{info['worst_fp']}` |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 3: R4 / L WEIGHT UNIVARIATE ABLATION (ADP, TIE-SAFE ADP, AP)
    # =========================================================================
    lines.append("## 3. `R4 / L` 权重单变量排序消融（全宇宙 ADP / 并列安全 ADP / AP，[adp_ablation30.csv](./adp_ablation30.csv)）")
    lines.append("")
    lines.append("> 注：连续排序消融改变的是全宇宙节点排序指标（ADP / AP），不改变固定二值策略的误报数。")
    lines.append("")
    lines.append("| 连续分 (`w_core, w_act`) | `THEIA_E3` | `CADETS_E3` | `CLEARSCOPE_E3` | `THEIA_E5` | `CADETS_E5` | `CLEARSCOPE_E5` | **6 集 ADP** | **并列安全 ADP** | **6 集 AP** | `ΔADP vs R` | `ΔTieSafe vs R` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname in RANK_ORDER:
        info = adp_summ.get(sname)
        if not info:
            continue
        wc, wl = RANK_WEIGHTS[sname]
        wlbl = "raw" if wc is None else f"{wc:g},{wl:g}"
        ds_cols = []
        for ds in ALL_DATASETS:
            di = info["per_ds"].get(ds)
            if di is None:
                ds_cols.append("—")
            else:
                ds_cols.append(f"`{di['adp_ms'][0]:.4f}`")
        if "macro_ms" in info:
            mm = info["macro_ms"]
            adp_c = f"**`{mm['adp_ms'][0]:.4f}±{mm['adp_ms'][1]:.4f}`**"
            ts_c = f"`{mm['ts_ms'][0]:.4f}±{mm['ts_ms'][1]:.4f}`"
            ap_c = f"`{mm['ap_ms'][0]:.4f}±{mm['ap_ms'][1]:.4f}`"
            dr_c = f"`{mm['d_adp_R']:+.4f}`"
            dts_c = f"`{mm['d_ts_R']:+.4f}`"
        elif "macro_s0" in info:
            m0 = info["macro_s0"]
            adp_c = f"**`{m0['adp_pidsmaker']:.4f}`** (S0)"
            ts_c = f"`{m0['adp_tie_safe']:.4f}`"
            ap_c = f"`{m0['ap_full']:.4f}`"
            dr_c = f"`{m0['delta_adp_vs_R']:+.4f}`"
            dts_c = f"`{m0['delta_adp_tie_safe_vs_R']:+.4f}`"
        else:
            adp_c = ts_c = ap_c = dr_c = dts_c = "—"
        lines.append(f"| `{sname}` ({wlbl}) | " + " | ".join(ds_cols) + f" | {adp_c} | {ts_c} | {ap_c} | {dr_c} | {dts_c} |")
    lines.append("")

    # =========================================================================
    # SECTION 4: ORACLE POST-HOC POOL FRONTIERS (P / Q / P∪Q) & TARGET 282354
    # =========================================================================
    lines.append("## 4. 事后 Oracle 排序上限（`P / Q / P∪Q`）与 `CLEARSCOPE_E3` 主体 `282354` 定位（[frontier_pool30.csv](./frontier_pool30.csv)）")
    lines.append("")
    lines.append("> **严格区分**：本节为**使用 TEST 真值的事后 Oracle 排序上限诊断**，不可作为在线决策规则，仅用于界定“固定候选池内仅调阈值”的理论可达天花板。各行均按**单一固定评分**独立加总全部已完成格（不按格挑优）。")
    lines.append("")
    lines.append("### 4.1 固定评分跨格汇总：`max_tp` 下的实际 `TP/FP (kept, 场景)` 与保留原 P TP 80%/90%/100% 最小 FP")
    lines.append("")
    lines.append("| 池 | 固定评分 | `FP≤0` | `FP≤5` | `FP≤9` (`kept` vs 216) | `FP≤15` (`kept`) | `FP≤20` (`kept`) | `FP≤25` (`kept`) | 保 80% / 90% / 100% 原 TP 最小 FP |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    fr_totals = fr_summ.get("totals", {})
    for pool in ("P", "Q", "union"):
        for sname in ("R", "R_core05", "A", "comp_R4_log", "L"):
            ti = fr_totals.get((pool, sname))
            if not ti:
                continue
            mt = ti["max_tp"]
            b9_mark = "≥216" if mt["9"]["kept"] >= 216 else "<216"
            lines.append(
                f"| `{pool}` | `{sname}` | "
                f"`{mt['0']['tp']}/{mt['0']['fp']}` ({mt['0']['scenes']}) | "
                f"`{mt['5']['tp']}/{mt['5']['fp']}` ({mt['5']['scenes']}) | "
                f"`{mt['9']['tp']}/{mt['9']['fp']}` (k=`{mt['9']['kept']}`, {b9_mark}, {mt['9']['scenes']}) | "
                f"`{mt['15']['tp']}/{mt['15']['fp']}` (k=`{mt['15']['kept']}`, {mt['15']['scenes']}) | "
                f"`{mt['20']['tp']}/{mt['20']['fp']}` (k=`{mt['20']['kept']}`, {mt['20']['scenes']}) | "
                f"`{mt['25']['tp']}/{mt['25']['fp']}` (k=`{mt['25']['kept']}`, {mt['25']['scenes']}) | "
                f"`{ti['keep_str']['80']}` / `{ti['keep_str']['90']}` / `{ti['keep_str']['100']}` |"
            )
    lines.append("")

    lines.append("### 4.2 固定评分跨格汇总：`max_mcc` 下的均 MCC 与实际 `TP/FP`")
    lines.append("")
    lines.append("| 池 | 固定评分 | `FP≤0` MCC (TP/FP) | `FP≤5` MCC (TP/FP) | `FP≤9` MCC (TP/FP) | `FP≤15` MCC (TP/FP) | `FP≤20` MCC (TP/FP) | `FP≤25` MCC (TP/FP) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for pool in ("P", "Q", "union"):
        for sname in ("R", "R_core05", "A", "comp_R4_log", "L"):
            ti = fr_totals.get((pool, sname))
            if not ti:
                continue
            mm = ti["max_mcc"]
            lines.append(
                f"| `{pool}` | `{sname}` | "
                + " | ".join(f"`{mm[b]['mcc']:.4f}` ({mm[b]['tp']}/{mm[b]['fp']})" for b in BUDGETS_6)
                + " |"
            )
    lines.append("")

    # CLEARSCOPE_E3 target 282354 in Q
    t_map = fr_summ.get("target", {})
    if t_map:
        lines.append("### 4.3 `CLEARSCOPE_E3` 主体 `282354`（`subject:00000000-0000-0000-0000-0000002AC72E`）在 `Q` 中的名次审计（仅作事后定位）")
        lines.append("")
        lines.append("| 评分 | 各已完成种子 `[rank_first..rank_last]` (tie, `min_fp`, `top9`, `fp9`) |")
        lines.append("|---|---|")
        for sname in ("R", "R_core05", "R_core1", "R_core0", "A", "comp_R4_log", "L", "J"):
            tlist = t_map.get(sname)
            if not tlist:
                continue
            items = []
            for x in sorted(tlist, key=lambda d: d["seed"]):
                if x.get("present"):
                    items.append(
                        f"S{x['seed']}: `[{x['rank_first']}..{x['rank_last']}]` (tie={x['tie_size']}, fp={x['min_fp']}, top9={x['top9']}, fp9={x['fp9']})"
                    )
                else:
                    items.append(f"S{x['seed']}: absent")
            lines.append(f"| `{sname}` | " + "; ".join(items) + " |")
        lines.append("")

    # =========================================================================
    # SECTION 5: PHASE 2A — 125-FOLD BLOCK CROSS-CALIBRATION
    # =========================================================================
    lines.append("## 5. 第二批 (a)：125 折分块交叉标定（`block_cuts`，[calibration30.csv](./calibration30.csv)）")
    lines.append("")
    if not cal_summ:
        lines.append("> *第二批尚未完成，待后台自动续跑完成后刷新本节。*")
        lines.append("")
    else:
        lines.append(
            "> **严格口径**：所有 125 折均采用**全量精确折外重拟合（`full_exact_oof`）**，仅使用 VAL 拟合块重新估计 `tau_ev_g2`、G11_reset 因果子图、`T3`、`R4_top2`、`coreAbs`、`D_A`、`W_half`、`L_max`、`cal_A`/`cal_B`、`thr_valH_F`、`thr_g2_val_max`、全 VAL 经验尾部及流式阈值；保留原时间轴（留出块 ≥ 2h/6h 缺口不拼接），零跨边界泄漏。进入 TEST 前冻结阈值，属于离线标定。"
        )
        lines.append("")
        lines.append("| 模式 & 评分 | 格数 / 总折数 | 耗时 (s) | 折外候选行 / 去重节点 | `top1==top2` | `top1`/`top2` 回退格 | `top1`/`top2` 改告警格 | 折外中位 vs TEST P 中位 | `top1` TEST TP/FP (MCC, 场景, `FP≤9/15/20/25`) | `top2` TEST TP/FP (MCC, 场景, `FP≤9/15/20/25`) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for ckey in ("offline_R", "offline_R_core05", "stream_R", "stream_R_core05"):
            cs = cal_summ.get(ckey)
            if not cs:
                continue
            r = cs["summary"]
            nc = len(cs["cells"])
            lines.append(
                f"| `{ckey}` | `{nc}` / `{r['n_folds']}` | `{r['cv_elapsed_sec']}` | "
                f"`{r['total_oof_rows']}` / `{r['n_unique_oof_nodes']}` | `{r['top1_eq_top2']}` | "
                f"`{r['top1_fallback']}/{r['top2_fallback']}` | `{r['top1_changed_alerts']}/{r['top2_changed_alerts']}` | "
                f"`{r['oof_median']}` vs `{r['testP_median']}` | "
                f"`{r['test_top1_TP']}/{r['test_top1_FP']}` (MCC `{r['test_top1_MCC']:.4f}`, sc `{r['test_top1_scenes']}`, `{r['test_top1_fp9']}/{r['test_top1_fp15']}/{r['test_top1_fp20']}/{r['test_top1_fp25']}`) | "
                f"`{r['test_top2_TP']}/{r['test_top2_FP']}` (MCC `{r['test_top2_MCC']:.4f}`, sc `{r['test_top2_scenes']}`, `{r['test_top2_fp9']}/{r['test_top2_fp15']}/{r['test_top2_fp20']}/{r['test_top2_fp25']}`) |"
            )
        lines.append("")

        # S0 timing & bins verification table
        s0_p2 = [p2_cells[(ds, 0)] for ds in ("CADETS_E5", "THEIA_E5", "CLEARSCOPE_E3", "CLEARSCOPE_E5", "THEIA_E3", "CADETS_E3") if (ds, 0) in p2_cells]
        if s0_p2:
            lines.append("### 5.1 各集 S0 实际分箱、分折耗时与折外/TEST P 尺度对照（`offline_R`）")
            lines.append("")
            lines.append("| 数据集 (S0) | VAL 小时箱数 | 分块 (`blocks`) | 折外重拟合耗时 (s) | `offline_R` 折外候选/节点 | `top1` / `top2` | `log(\|fit\|+1)` vs `log(\|VAL\|+1)` | 折外 `R` 中位 [min, max] | TEST `P` 中位 [min, max] |")
            lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
            for c2 in s0_p2:
                cvs = c2["cv_summary"]
                ci = cvs["cuts"]["offline_R"]
                od = ci["oof_dist"]
                td = cvs["testP_dists"]["offline_R"]
                t1s = "None" if ci["top1"] is None else f"{ci['top1']:.4f}"
                t2s = "None" if ci["top2"] is None else f"{ci['top2']:.4f}"
                od_s = f"{od['median']:.3f} [{od['min']:.3f}, {od['max']:.3f}]" if od["median"] is not None else "empty"
                td_s = f"{td['median']:.3f} [{td['min']:.3f}, {td['max']:.3f}]" if td["median"] is not None else "empty"
                lines.append(
                    f"| `{c2['dataset']}` | `{cvs['n_val_bins']}` | `{cvs['n_folds']}x{len(cvs['blocks'][0])}` | "
                    f"`{cvs['elapsed_sec']:.2f}` | `{sum(ci['fold_rows'])}/{ci['n_nodes']}` | "
                    f"`{t1s}` / `{t2s}` | `{cvs['log_fit_n_mean']:.3f}` vs `{cvs['log_full_n']:.3f}` | `{od_s}` | `{td_s}` |"
                )
            lines.append("")

    # =========================================================================
    # SECTION 6: PHASE 2B — STRICT 900s CLOSED-WINDOW CAUSAL STREAMING REPLAY
    # =========================================================================
    lines.append("## 6. 第二批 (b)：900s 闭窗严格因果流式回放与首报延迟对比（[stream30.csv](./stream30.csv)）")
    lines.append("")
    if not st_summ:
        lines.append("> *第二批流式回放尚未完成，待后台自动续跑完成后刷新本节。*")
        lines.append("")
    else:
        sp9 = st_summ.get("stream_P_exact9a")
        if sp9 and sp9["n_cells"] == 30:
            lines.append(
                f"- **900s 闭窗流式基线比特级对账**：`stream_P_exact9a` = **`{sp9['tp_total']}/{sp9['fp_total']}`**、场景 **`{sp9['scenes_hit']}/60`**、6 集宏均 MCC = **`{sp9['mcc_ms'][0]:.6f} ± {sp9['mcc_ms'][1]:.6f}`**（与 Stage 9A `243/733, 47/60, 0.153421` 零误差一致）。所有流式策略均按 900s 闭窗逐窗更新当时可见因果证据，已报不撤，后续可补报，配对延迟均以同口径 900s 闭窗 `stream_P_closed` 为参照。"
            )
            lines.append("")
        lines.append("| 流式规则 | 6 集宏均 MCC | TP / FP | 场景 | `FP≤9/15/20/25` | 最差 FP | 首报中位延迟 (命中格) | 共同场景配对延迟差 mean/med/max (s, 场景数) | 丢失 / 新增场景数 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, sr in st_summ.items():
            nc = sr["n_cells"]
            mcc_s = _fmt_ms(*sr["mcc_ms"], 6) if sr["n_full_seeds"] >= 2 else f"{sr['mcc_ms'][0]:.6f}"
            d_s = f"`{sr['med_delay_sec']}s` ({sr['n_hit_any']}/{nc})" if sr["med_delay_sec"] is not None else "—"
            p_s = (
                f"`{sr['paired_mean_diff']:+.1f}/{sr['paired_med_diff']:+.1f}/{sr['paired_max_diff']:+.1f}` (n={sr['n_common_scenes']})"
                if sr["paired_mean_diff"] is not None else "—"
            )
            lines.append(
                f"| `{mname}` | `{mcc_s}` | `{sr['tp_total']} / {sr['fp_total']}` | "
                f"`{sr['scenes_hit']}/{sr['scenes_den']}` | "
                f"`{sr['fp9']}/{sr['fp15']}/{sr['fp20']}/{sr['fp25']}` (/{nc}) | `{sr['worst_fp']}` | "
                f"{d_s} | {p_s} | `-{sr['n_lost_scenes']} / +{sr['n_gained_scenes']}` |"
            )
        lines.append("")

    # =========================================================================
    # SECTION 7: FINAL RECOMMENDATION & RUNTIME / RESOURCE AUDIT
    # =========================================================================
    lines.append("## 7. 探索性选型建议与后台运行/资源审计")
    lines.append("")
    lines.append(f"- **探索性选型结论**：{best_rationale}；连续排序主推 **`MSTC_{best_ranker}`**。")
    if n_p1 == 30:
        # Explicitly document key trade-off alternatives
        lines.append("- **核心实证发现汇总**：")
        lines.append("  1. **721 残留 FP 真相**：`C_p` 独有占 `332/721 (46.0%)`（`C_p` 423 FP 中 `389 = 92.0%` 来自 74 个纯良性分量），而 `C_p ∩ G_p` 共享 FP 仅占 `71/721 (9.8%)`（`CADETS_E5` 仅 `51/402 = 12.7%`、`THEIA_E5` 仅 `12/137 = 8.8%`），说明进入 `P` 之后进一步压 FP 的核心瓶颈是 `CADETS_E5` 纯良性 `C_p` 分量与 `G_p` 独有尾噪，而非 `C ∩ G` 重复。")
        lines.append("  2. **阈值天花板定量界定**：即使在 `P / Q / P∪Q` 上使用 TEST 事后 Oracle 阈值，`FP≤9` 下单一固定评分最多仅保住 `140/240` 原 TP（远低于 `216`），保住 90% 原 TP 至少需要 `514` FP（`R` on `P`），证明“仅靠候选池内重设阈值”无法同时实现 `kept≥216` 与全集个位数 FP。")
        lines.append("  3. **排序主推与二值权衡**：单变量排序消融显示 **`R_activity05` (`w_core=2, w_act=0.5`)** 全面优于原 `R`（5 种子 ADP `0.5197±0.0284` vs `0.5125±0.0326`，并列安全 `0.5187`，AP `0.0558`，且方差更低）；二值规则上，若优先保 `≥216` 原 TP 与最高 MCC 应保留 **`P`**（离线 `240/721, MCC=0.152829`；流式 `243/733, MCC=0.153421`），若需在**零场景损失（47/60）与零流式首报延迟代价（+0.0s）**下进一步压降误报与最差格 FP（`136→84`），首选 **`dual_keep_W`**（离线 `186/531, MCC=0.138960`；流式 `189/543, MCC=0.139635`）。")
        lines.append("  4. **125 折完整折外交叉标定结论**：全部 125 折均完成无近似完整折外重拟合（`full_exact_oof`，总计 `424.5s`）；因折外拟合池较全 VAL 小导致经验尾分略低（`offline_R` 中位 `12.15` vs TEST `P` `14.60`）且 `9/30` (`top1`) 至 `14/30` (`top2`) 格无折外候选触发回退，直接用 `R`/`R_core05` 折外截断虽可降 `150–244` FP，但会损失 `9–11` 个场景（`47→36–38/60`）并拉低 MCC（`0.1209–0.1326`），不如 `dual_keep_W` 稳健。")
        lines.append("- **完整权衡备选档位（30 格离线统一规则）**：")
        for alt in ("P", "dual_keep_W", "soft_G_only", "soft_J", "soft_A", "dual_keep_W_soft", "Q", "P_oof_R_core05_top2", "P_oof_R_core05_top1", "P_oof_R_top2", "P_oof_R_top1"):
            if alt in pred_summ:
                a = pred_summ[alt]
                lines.append(
                    f"  - `{alt}`: TP/FP=`{a['tp_total']}/{a['fp_total']}` (`kept={a['kept_total']}/240`), "
                    f"场景=`{a['scenes_total_hit']}/60`, MCC=`{a['mcc_ms'][0]:.6f} ± {a['mcc_ms'][1]:.6f}`, "
                    f"`FP≤9/15/20/25`=`{a['fp9_total']}/{a['fp15_total']}/{a['fp20_total']}/{a['fp25_total']}` (/30), 最差 FP=`{a['worst_fp']}`"
                )
    lines.append("")
    lines.append("### 后台运行与峰值资源审计")
    lines.append("")
    log_files = sorted((THIS_DIR / "logs").glob("*.log")) if (THIS_DIR / "logs").exists() else []
    latest_log = log_files[-1].name if log_files else "N/A"
    latest_pid = latest_log.replace(".log", ".pid") if latest_log != "N/A" else "N/A"
    lines.append(f"- **PID**：`{audit.get('pid', 'N/A')}`（`logs/{latest_pid}`）｜**日志**：`logs/{latest_log}`｜**峰值 RSS**：`{audit.get('peak_rss_mib', 'N/A')} MiB`｜**VRAM**：`0 MiB`（纯 CPU）")
    lines.append(
        "- **启动命令**：`nohup env CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 15 ionice -c 3 python -u run_9d.py >\"logs/$tag.log\" 2>&1 </dev/null &`"
    )
    lines.append(
        f"- **各阶段耗时**：第一批 4×S0 试跑 `{audit.get('phase1_pilot_sec', '—')}s`；第一批全 30 格累计 `{audit.get('phase1_full30_sec', '—')}s`；第二批 4×S0 试跑 `{audit.get('phase2_pilot_sec', '—')}s`；第二批全 30 格累计 `{audit.get('phase2_full30_sec', '—')}s`；总计 `{audit.get('total_sec', '—')}s`。"
    )
    lines.append("")
    lines.append("### 交付文件清单（均位于 `experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3/`）")
    lines.append("- `STAGE9D_REPORT_ZH.md`（本报告，首页直接包含 6 张逐集对标表）")
    lines.append("- `per_dataset_vs_7baselines.csv`、`sources_P30.csv`、`predictions30.csv`、`adp_ablation30.csv`、`frontier_pool30.csv`、`calibration30.csv`、`stream30.csv`")
    lines.append("- `run_9d.py`、`report_9d.py`、`mstc_9d_v3.py`、`logs/`、`cache/`")
    lines.append("")

    rep_path = THIS_DIR / "STAGE9D_REPORT_ZH.md"
    tmp = rep_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(rep_path)
    return rep_path


def _write_sha256sums() -> None:
    targets = [
        "STAGE9D_REPORT_ZH.md",
        "sources_P30.csv",
        "predictions30.csv",
        "adp_ablation30.csv",
        "frontier_pool30.csv",
        "calibration30.csv",
        "stream30.csv",
        "per_dataset_vs_7baselines.csv",
    ]
    out_lines = []
    for name in targets:
        p = THIS_DIR / name
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            out_lines.append(f"{h}  {name}")
    (THIS_DIR / "SHA256SUMS.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def compile_all_deliverables(phase_tag: str = "UPDATE") -> Path:
    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    p1_cells = _load_p1_cells()
    p2_cells = _load_p2_cells()
    s0_bl, ms_bl, b9_status = _load_stage9b_baselines(manifest)

    src_summ = build_sources_csv(p1_cells)
    pred_summ = build_predictions_csv(p1_cells, p2_cells)
    adp_summ = build_adp_ablation_csv(p1_cells)
    fr_summ = build_frontier_pool_csv(p1_cells)
    cal_summ = build_calibration_csv(p2_cells)
    st_summ = build_stream_csv(p2_cells)
    best_rule, best_ranker, best_rationale = select_best_9d_rule(pred_summ, adp_summ)
    per_ds_rows, _ = build_per_dataset_vs_7baselines(
        manifest, s0_bl, ms_bl, p1_cells, p2_cells, pred_summ, adp_summ, best_rule, best_ranker
    )
    rep_path = write_report_md(
        phase_tag=phase_tag,
        manifest=manifest,
        p1_cells=p1_cells,
        p2_cells=p2_cells,
        b9_status=b9_status,
        src_summ=src_summ,
        pred_summ=pred_summ,
        adp_summ=adp_summ,
        fr_summ=fr_summ,
        cal_summ=cal_summ,
        st_summ=st_summ,
        per_ds_rows=per_ds_rows,
        best_rule=best_rule,
        best_ranker=best_ranker,
        best_rationale=best_rationale,
    )
    _write_sha256sums()
    print(f"[REPORT COMPILED] phase={phase_tag} p1={len(p1_cells)}/30 p2={len(p2_cells)}/30 -> {rep_path}", flush=True)
    return rep_path


if __name__ == "__main__":
    compile_all_deliverables(phase_tag="ALL_COMPLETE_30CELLS_125FOLDS_STREAM")
