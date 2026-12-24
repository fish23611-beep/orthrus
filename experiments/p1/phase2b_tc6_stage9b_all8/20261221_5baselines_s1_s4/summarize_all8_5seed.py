#!/usr/bin/env python3
"""Mutex-Protected All-8 Methods x 6 Datasets x 5 Seeds Final Table & Report Compiler.

Protected by `fcntl.flock` (`summarize.lock`) so concurrent GPU 0 / GPU 1 triggers never collide.
Uses temp-file + atomic `os.replace` for all outputs.
Strictly READ-ONLY on all historical directories (Stage 7, 8B, 9B, 9G_freeze, PM6 Repro, P3).

Merges:
  - 5 PM6 Baselines S0 (Stage 9B unified_8methods_s0.csv + 9G_freeze efficiency.csv)
  - 5 PM6 Baselines S1..S4 (this directory's cells/<BL>_<DS>_S<seed>/)
  - ORTHRUS 30/30 & VELOX_UNIFIED 30/30 (Stage 9B three_strong_5seed.csv + 9G_freeze efficiency.csv)
  - MSTC 3 frozen operating points: \\methodMain (M+G4_pair+G3_L), \\methodLowFP (B+G4_pair+G3_L), B+G3_L
    (Stage 9G_freeze cells.csv + ranking.csv + efficiency.csv)

Outputs in experiments/p1/phase2b_tc6_stage9b_all8/20261221_5baselines_s1_s4/:
  1. all8_5seed_cells.csv
  2. all8_5seed_summary.csv
  3. all8_5seed.tex
  4. all8_efficiency_5seed.csv
  5. ALL8_5SEED_REPORT_ZH.md
  6. SHA256SUMS.txt
"""
from __future__ import annotations

import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
CELLS_DIR = OUT_DIR / "cells"
LOCK_PATH = OUT_DIR / "summarize.lock"

MSTC_ROOT = (Path(__file__).resolve().parents[4] / "experiments/p1")
STAGE7_DIR = MSTC_ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
STAGE9_DIR = MSTC_ROOT / "phase2b_tc6_stage9/20261221_stage9_v1"
FREEZE_DIR = MSTC_ROOT / "phase2b_tc6_stage9g/20261221_stage9g_freeze"

ALL_DATASETS = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
DS_SHORT = {
    "THEIA_E3": "THEIA-E3",
    "CADETS_E3": "CADETS-E3",
    "CLEARSCOPE_E3": "CLEAR-E3",
    "THEIA_E5": "THEIA-E5",
    "CADETS_E5": "CADETS-E5",
    "CLEARSCOPE_E5": "CLEAR-E5",
}
SEEDS = (0, 1, 2, 3, 4)

BASELINES_5 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS")
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX_UNIFIED")
MSTC_3 = ("M+G4_pair+G3_L", "B+G4_pair+G3_L", "B+G3_L")
ALL_METHODS_10 = BASELINES_7 + MSTC_3
MAIN_TABLE_9 = BASELINES_7 + ("M+G4_pair+G3_L", "B+G4_pair+G3_L")

TEX_DISP = {
    "THREATRACE": "THREATRACE",
    "NODLINK": "NODLINK",
    "MAGIC": "MAGIC",
    "FLASH": "FLASH",
    "KAIROS": "KAIROS",
    "ORTHRUS": "ORTHRUS",
    "VELOX_UNIFIED": r"VELOX$^\dagger$",
    "M+G4_pair+G3_L": r"\methodMain{}",
    "B+G4_pair+G3_L": r"\methodLowFP{}",
    "B+G3_L": r"$B+\mathrm{G3\_L}$",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _nz(v: float, nd: int = 4) -> float:
    return 0.0 if abs(v) < 0.5 * (10.0 ** (-nd)) else v


def _fmt_ms(mu: float, sd: float, nd: int = 4) -> str:
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def _fmt_ms_tex(mu: float, sd: float, nd: int = 4, n_seeds: int = 5) -> str:
    if n_seeds <= 0:
        return "---"
    if n_seeds == 1:
        return f"{_nz(mu, nd):.{nd}f}"
    return f"{_nz(mu, nd):.{nd}f}$\\pm${_nz(sd, nd):.{nd}f}"


def _fmt_signed_ms_tex(mu: float, sd: float, nd: int = 4, n_seeds: int = 5) -> str:
    if n_seeds <= 0:
        return "---"
    v = _nz(mu, nd)
    s = f"{v:.{nd}f}" if v == 0.0 else f"{v:+.{nd}f}"
    if n_seeds == 1:
        return s
    return f"{s}$\\pm${_nz(sd, nd):.{nd}f}"


def _wtl(diffs: list[float], tol: float = 1e-12) -> tuple[int, int, int]:
    w = sum(1 for d in diffs if d > tol)
    t = sum(1 for d in diffs if abs(d) <= tol)
    l = sum(1 for d in diffs if d < -tol)
    return w, t, l


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def load_all_cells_and_efficiency() -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[tuple[str, str, int], dict[str, Any]]]:
    """Load all 10 methods x 6 datasets x 5 seeds strictly read-only from historical + current outputs."""
    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    eff_cells: dict[tuple[str, str, int], dict[str, Any]] = {}

    # 1. Load historical efficiency.csv from Stage 9G Freeze (5 PM6 S0, ORTHRUS 5s, VELOX 5s, MSTC S0 deployed & P3)
    freeze_eff: dict[tuple[str, str], dict[str, Any]] = {}
    with (FREEZE_DIR / "efficiency.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            freeze_eff[(r["method"], r["dataset"])] = r

    # 2. Load 5 PM6 Baselines S0 from Stage 9B unified_8methods_s0.csv
    with (STAGE9_DIR / "unified_8methods_s0.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["method"] in BASELINES_5 and int(r["seed"]) == 0:
                bl, ds = r["method"], r["dataset"]
                ef = freeze_eff.get((bl, ds), {})
                cells[(bl, ds, 0)] = {
                    "method": bl, "dataset": ds, "seed": 0,
                    "run_status": "DONE", "source": str(r.get("run_status", "S0_HISTORICAL")),
                    "eval_universe": int(r["eval_universe"]), "n_gt_active": int(r["n_gt_active"]),
                    "TP": int(r["TP"]), "FP": int(r["FP"]), "FN": int(r["FN"]), "TN": int(r["TN"]),
                    "Precision": float(r["Precision"]), "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]), "MCC": float(r["MCC"]),
                    "n_scenarios_detected": int(r["n_scenarios_detected"]),
                    "n_scenarios_total": int(r["n_scenarios_total"]),
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": _safe_float(r.get("oracle_mcc")),
                    "preprocess_sec": _safe_float(ef.get("preprocess_sec")),
                    "train_time_sec": _safe_float(ef.get("train_time_sec")),
                    "e2e_infer_time_sec": _safe_float(ef.get("e2e_infer_time_sec")),
                    "wall_sec": _safe_float(ef.get("e2e_total_wall_sec")),
                    "peak_rss_mib": _safe_float(ef.get("peak_rss_mib")),
                    "peak_vram_mib": _safe_float(ef.get("peak_vram_mib")),
                }
                eff_cells[(bl, ds, 0)] = cells[(bl, ds, 0)]

    # 3. Load 5 PM6 Baselines S1..S4 from this execution directory (OUT_DIR/cells/)
    for bl in BASELINES_5:
        for ds in ALL_DATASETS:
            ds_mf = manifest["datasets"][ds]
            for s in (1, 2, 3, 4):
                cdir = CELLS_DIR / f"{bl}_{ds}_S{s}"
                st_p = cdir / "STATUS.json"
                ev_p = cdir / "unified_eval.json"
                res_p = cdir / "resources.json"
                pt_p = cdir / "phase_telemetry.json"
                if st_p.exists() and ev_p.exists():
                    st = json.loads(st_p.read_text(encoding="utf-8"))
                    if st.get("status") == "DONE":
                        ev = json.loads(ev_p.read_text(encoding="utf-8"))
                        rd = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {}
                        pt = json.loads(pt_p.read_text(encoding="utf-8")) if pt_p.exists() else {}
                        tt = pt.get("task_times_s", {})
                        rss_mib = _safe_float(rd.get("peak_rss_mib"))
                        if rss_mib is None and _safe_float(rd.get("peak_rss_gib")) is not None:
                            rss_mib = float(rd["peak_rss_gib"]) * 1024.0
                        rec = {
                            "method": bl, "dataset": ds, "seed": s,
                            "run_status": "DONE", "source": "ALL8_5SEED_S1_S4",
                            "eval_universe": int(ev["eval_universe"]), "n_gt_active": int(ev["n_gt_active"]),
                            "TP": int(ev["TP"]), "FP": int(ev["FP"]), "FN": int(ev["FN"]), "TN": int(ev["TN"]),
                            "Precision": float(ev["Precision"]), "Recall": float(ev["Recall"]),
                            "F1": float(ev["F1"]), "MCC": float(ev["MCC"]),
                            "n_scenarios_detected": int(ev["n_scenarios_detected"]),
                            "n_scenarios_total": int(ev["n_scenarios_total"]),
                            "adp_pidsmaker": float(ev["adp_pidsmaker"]),
                            "adp_tie_safe": float(ev["adp_tie_safe"]),
                            "ap_full": float(ev["ap_full"]),
                            "oracle_mcc": _safe_float(ev.get("oracle_mcc")),
                            "preprocess_sec": _safe_float(tt.get("time_preprocess_total")),
                            "train_time_sec": _safe_float(tt.get("time_training")),
                            "e2e_infer_time_sec": _safe_float(tt.get("time_evaluation")),
                            "wall_sec": _safe_float(rd.get("wall_sec")),
                            "peak_rss_mib": None if rss_mib is None else round(rss_mib, 1),
                            "peak_vram_mib": _safe_float(rd.get("peak_vram_mib")),
                        }
                        cells[(bl, ds, s)] = rec
                        eff_cells[(bl, ds, s)] = rec
                        continue
                status_tag = "PENDING"
                if st_p.exists():
                    try:
                        status_tag = str(json.loads(st_p.read_text(encoding="utf-8")).get("status", "PENDING"))
                    except Exception:
                        status_tag = "FAILED"
                cells[(bl, ds, s)] = {
                    "method": bl, "dataset": ds, "seed": s,
                    "run_status": status_tag, "source": "ALL8_5SEED_S1_S4",
                    "eval_universe": int(ds_mf["eval_universe"]), "n_gt_active": int(ds_mf["n_gt_active"]),
                    "n_scenarios_total": len(ds_mf["scenarios"]),
                }

    # 4. Load ORTHRUS (30/30) & VELOX_UNIFIED (30/30) from Stage 9B three_strong_5seed.csv
    adp_oracle: dict[tuple[str, str, int], float] = {}
    with (STAGE9_DIR / "adp.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and _safe_float(r.get("oracle_mcc")) is not None:
                adp_oracle[(r["method"], r["dataset"], int(r["seed"]))] = float(r["oracle_mcc"])

    with (STAGE9_DIR / "three_strong_5seed.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["method"] in ("ORTHRUS", "VELOX_UNIFIED") and r["TP"] != "":
                m, ds, s = r["method"], r["dataset"], int(r["seed"])
                tp, fp = int(r["TP"]), int(r["FP"])
                n_u, n_g = int(r["eval_universe"]), int(r["n_gt_active"])
                cells[(m, ds, s)] = {
                    "method": m, "dataset": ds, "seed": s,
                    "run_status": "DONE", "source": "STAGE9B_30OF30",
                    "eval_universe": n_u, "n_gt_active": n_g,
                    "TP": tp, "FP": fp, "FN": n_g - tp, "TN": n_u - n_g - fp,
                    "Precision": float(r["Precision"]), "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]), "MCC": float(r["MCC"]),
                    "n_scenarios_detected": int(r["n_scenarios_detected"]),
                    "n_scenarios_total": int(r["n_scenarios_total"]),
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": adp_oracle.get((m, ds, s)),
                }

    # 5. Load MSTC 3 frozen operating points from Stage 9G Freeze (cells.csv + ranking.csv)
    mstc_rk: dict[tuple[str, int], dict[str, float]] = {}
    with (FREEZE_DIR / "ranking.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["method"] == "MSTC_R_activity05":
                mstc_rk[(r["dataset"], int(r["seed"]))] = {
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": _safe_float(r.get("oracle_mcc")),
                }

    with (FREEZE_DIR / "cells.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] in MSTC_3:
                m, ds, s = r["method"], r["dataset"], int(r["seed"])
                rk = mstc_rk[(ds, s)]
                cells[(m, ds, s)] = {
                    "method": m, "dataset": ds, "seed": s,
                    "run_status": "DONE", "source": "STAGE9G_FREEZE_30OF30",
                    "eval_universe": int(r["eval_universe"]), "n_gt_active": int(r["n_gt_active"]),
                    "TP": int(r["TP"]), "FP": int(r["FP"]), "FN": int(r["FN"]), "TN": int(r["TN"]),
                    "Precision": float(r["Precision"]), "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]), "MCC": float(r["MCC"]),
                    "n_scenarios_detected": int(r["scenes"]),
                    "n_scenarios_total": int(r["scenes_total"]),
                    "adp_pidsmaker": rk["adp_pidsmaker"],
                    "adp_tie_safe": rk["adp_tie_safe"],
                    "ap_full": rk["ap_full"],
                    "oracle_mcc": rk["oracle_mcc"],
                }

    return cells, eff_cells


def compute_method_summaries(cells: dict[tuple[str, str, int], dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for m in ALL_METHODS_10:
        done_cells = [cells[(m, ds, s)] for ds in ALL_DATASETS for s in SEEDS if cells[(m, ds, s)]["run_status"] == "DONE"]
        n_done = len(done_cells)
        per_ds: dict[str, dict[str, Any]] = {}
        for ds in ALL_DATASETS:
            ds_done = [cells[(m, ds, s)] for s in SEEDS if cells[(m, ds, s)]["run_status"] == "DONE"]
            n_ds = len(ds_done)
            per_ds[ds] = {
                "n_seeds": n_ds,
                "mcc_ms": _mean_std([x["MCC"] for x in ds_done]),
                "prec_ms": _mean_std([x["Precision"] for x in ds_done]),
                "rec_ms": _mean_std([x["Recall"] for x in ds_done]),
                "f1_ms": _mean_std([x["F1"] for x in ds_done]),
                "adp_ms": _mean_std([x["adp_pidsmaker"] for x in ds_done]),
                "ts_ms": _mean_std([x["adp_tie_safe"] for x in ds_done]),
                "ap_ms": _mean_std([x["ap_full"] for x in ds_done]),
                "tp_sum": sum(x["TP"] for x in ds_done),
                "fp_sum": sum(x["FP"] for x in ds_done),
                "worst_fp": max((x["FP"] for x in ds_done), default=0),
                "scenes_hit": sum(x["n_scenarios_detected"] for x in ds_done),
                "scenes_total": sum(x["n_scenarios_total"] for x in ds_done),
            }

        # Complete seeds where all 6 datasets are DONE
        complete_seeds = [
            s for s in SEEDS
            if all(cells[(m, ds, s)]["run_status"] == "DONE" for ds in ALL_DATASETS)
        ]
        seed_mcc = {s: float(np.mean([cells[(m, ds, s)]["MCC"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_prec = {s: float(np.mean([cells[(m, ds, s)]["Precision"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_rec = {s: float(np.mean([cells[(m, ds, s)]["Recall"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_f1 = {s: float(np.mean([cells[(m, ds, s)]["F1"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_adp = {s: float(np.mean([cells[(m, ds, s)]["adp_pidsmaker"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_ts = {s: float(np.mean([cells[(m, ds, s)]["adp_tie_safe"] for ds in ALL_DATASETS])) for s in complete_seeds}
        seed_ap = {s: float(np.mean([cells[(m, ds, s)]["ap_full"] for ds in ALL_DATASETS])) for s in complete_seeds}

        tp_tot = sum(x["TP"] for x in done_cells)
        fp_tot = sum(x["FP"] for x in done_cells)
        pooled_p = (tp_tot / float(tp_tot + fp_tot)) if (tp_tot + fp_tot) > 0 else 0.0
        worst_fp = 0
        worst_fp_cell = ""
        for x in done_cells:
            if x["FP"] > worst_fp or not worst_fp_cell:
                worst_fp = x["FP"]
                worst_fp_cell = f"{x['dataset']}:S{x['seed']}"

        summaries[m] = {
            "method": m,
            "n_done_cells": n_done,
            "complete_seeds": complete_seeds,
            "n_complete_seeds": len(complete_seeds),
            "per_ds": per_ds,
            "seed_mcc": seed_mcc,
            "mcc_ms": _mean_std([seed_mcc[s] for s in complete_seeds]),
            "prec_ms": _mean_std([seed_prec[s] for s in complete_seeds]),
            "rec_ms": _mean_std([seed_rec[s] for s in complete_seeds]),
            "f1_ms": _mean_std([seed_f1[s] for s in complete_seeds]),
            "adp_ms": _mean_std([seed_adp[s] for s in complete_seeds]),
            "ts_ms": _mean_std([seed_ts[s] for s in complete_seeds]),
            "ap_ms": _mean_std([seed_ap[s] for s in complete_seeds]),
            "tp_total": tp_tot,
            "fp_total": fp_tot,
            "pooled_precision": pooled_p,
            "worst_fp": worst_fp,
            "worst_fp_cell": worst_fp_cell,
            "hit_cells": sum(1 for x in done_cells if x["TP"] > 0),
            "scenes_hit": sum(x["n_scenarios_detected"] for x in done_cells),
            "scenes_total": sum(x["n_scenarios_total"] for x in done_cells),
        }
    return summaries


def build_efficiency_5seed(eff_cells: dict[tuple[str, str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    """Build all8_efficiency_5seed.csv merging 5-seed PM6 runs + Stage 9G Freeze efficiency."""
    freeze_eff: dict[tuple[str, str], dict[str, Any]] = {}
    with (FREEZE_DIR / "efficiency.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            freeze_eff[(r["method"], r["dataset"])] = r

    fields = [
        "row_type", "method", "dataset", "seed_coverage",
        "preprocess_sec_mean", "train_time_sec_mean", "e2e_infer_time_sec_mean",
        "e2e_total_wall_sec_mean", "e2e_total_wall_sec_std",
        "peak_rss_mib_max", "peak_vram_mib_max",
        "source", "note",
    ]
    rows: list[dict[str, Any]] = []

    def _agg_list(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(float(np.mean(clean)), 2) if clean else None

    # 1. 5 PM6 Baselines (combine S0 + completed S1..S4)
    for bl in BASELINES_5:
        ds_wall_means, ds_inf_means, ds_tr_means, ds_pr_means, ds_rss, ds_vram = [], [], [], [], [], []
        n_tot_cells = 0
        for ds in ALL_DATASETS:
            recs = [eff_cells[(bl, ds, s)] for s in SEEDS if (bl, ds, s) in eff_cells]
            n_tot_cells += len(recs)
            w_vals = [r["wall_sec"] for r in recs if r.get("wall_sec") is not None]
            w_mu, w_sd = _mean_std(w_vals) if w_vals else (0.0, 0.0)
            pr_mu = _agg_list([r.get("preprocess_sec") for r in recs])
            tr_mu = _agg_list([r.get("train_time_sec") for r in recs])
            in_mu = _agg_list([r.get("e2e_infer_time_sec") for r in recs])
            rss_mx = max((r["peak_rss_mib"] for r in recs if r.get("peak_rss_mib") is not None), default=None)
            vrm_mx = max((r["peak_vram_mib"] for r in recs if r.get("peak_vram_mib") is not None), default=None)
            if w_vals:
                ds_wall_means.append(w_mu)
            if in_mu is not None:
                ds_inf_means.append(in_mu)
            if tr_mu is not None:
                ds_tr_means.append(tr_mu)
            if pr_mu is not None:
                ds_pr_means.append(pr_mu)
            if rss_mx is not None:
                ds_rss.append(rss_mx)
            if vrm_mx is not None:
                ds_vram.append(vrm_mx)
            rows.append({
                "row_type": "dataset", "method": bl, "dataset": ds, "seed_coverage": f"{len(recs)}/5",
                "preprocess_sec_mean": "" if pr_mu is None else pr_mu,
                "train_time_sec_mean": "" if tr_mu is None else tr_mu,
                "e2e_infer_time_sec_mean": "" if in_mu is None else in_mu,
                "e2e_total_wall_sec_mean": round(w_mu, 2) if w_vals else "",
                "e2e_total_wall_sec_std": round(w_sd, 2) if len(w_vals) >= 2 else "",
                "peak_rss_mib_max": "" if rss_mx is None else round(rss_mx, 1),
                "peak_vram_mib_max": "" if vrm_mx is None else round(vrm_mx, 1),
                "source": "S0 (Stage8B/PM6) + S1..S4 (All8 Queue)",
                "note": "PM6 6.0.0 no-leak B1 untuned; RTX 4090 (24GiB) + i9-13900K (125GiB RAM).",
            })
        rows.append({
            "row_type": "macro_6ds", "method": bl, "dataset": "MACRO_6DS", "seed_coverage": f"{n_tot_cells}/30",
            "preprocess_sec_mean": round(float(np.mean(ds_pr_means)), 2) if ds_pr_means else "",
            "train_time_sec_mean": round(float(np.mean(ds_tr_means)), 2) if ds_tr_means else "",
            "e2e_infer_time_sec_mean": round(float(np.mean(ds_inf_means)), 2) if ds_inf_means else "",
            "e2e_total_wall_sec_mean": round(float(np.mean(ds_wall_means)), 2) if ds_wall_means else "",
            "e2e_total_wall_sec_std": "",
            "peak_rss_mib_max": round(max(ds_rss), 1) if ds_rss else "",
            "peak_vram_mib_max": round(max(ds_vram), 1) if ds_vram else "",
            "source": "S0 + S1..S4",
            "note": "6-dataset equal-weight mean time; worst-case peak RSS/VRAM across all completed cells.",
        })

    # 2. ORTHRUS, VELOX_UNIFIED, and MSTC Deployed S0 from Stage 9G Freeze efficiency.csv
    for src_m, out_m, cov_ds, cov_tot in (
        ("ORTHRUS", "ORTHRUS", "5/5", "30/30"),
        ("VELOX_UNIFIED", "VELOX_UNIFIED", "5/5", "30/30"),
        ("MSTC_Main_Deployed_Online", "M+G4_pair+G3_L", "1/5 (S0 deployed; P3 5/5)", "6/30 (deployed stream S0)"),
        ("MSTC_LowFP_Deployed_Online", "B+G4_pair+G3_L", "1/5 (S0 deployed; P3 5/5)", "6/30 (deployed stream S0)"),
        ("MSTC_B_G3_L_Deployed_Online", "B+G3_L", "1/5 (S0 deployed; P3 5/5)", "6/30 (deployed stream S0)"),
    ):
        ds_w, ds_i, ds_t, ds_p, ds_r, ds_v = [], [], [], [], [], []
        for ds in ALL_DATASETS:
            fr = freeze_eff.get((src_m, ds), {})
            pr = _safe_float(fr.get("preprocess_sec"))
            tr = _safe_float(fr.get("train_time_sec"))
            inf = _safe_float(fr.get("e2e_infer_time_sec"))
            wl = _safe_float(fr.get("e2e_total_wall_sec"))
            rs = _safe_float(fr.get("peak_rss_mib"))
            vr = _safe_float(fr.get("peak_vram_mib"))
            if pr is not None: ds_p.append(pr)
            if tr is not None: ds_t.append(tr)
            if inf is not None: ds_i.append(inf)
            if wl is not None: ds_w.append(wl)
            if rs is not None: ds_r.append(rs)
            if vr is not None: ds_v.append(vr)
            rows.append({
                "row_type": "dataset", "method": out_m, "dataset": ds, "seed_coverage": cov_ds,
                "preprocess_sec_mean": "" if pr is None else round(pr, 2),
                "train_time_sec_mean": "" if tr is None else round(tr, 2),
                "e2e_infer_time_sec_mean": "" if inf is None else round(inf, 2),
                "e2e_total_wall_sec_mean": "" if wl is None else round(wl, 2),
                "e2e_total_wall_sec_std": "",
                "peak_rss_mib_max": "" if rs is None else round(rs, 1),
                "peak_vram_mib_max": "" if vr is None else round(vr, 1),
                "source": fr.get("stage_source", "Stage 9G Freeze efficiency.csv"),
                "note": fr.get("note", ""),
            })
        rows.append({
            "row_type": "macro_6ds", "method": out_m, "dataset": "MACRO_6DS", "seed_coverage": cov_tot,
            "preprocess_sec_mean": round(float(np.mean(ds_p)), 2) if ds_p else "",
            "train_time_sec_mean": round(float(np.mean(ds_t)), 2) if ds_t else "",
            "e2e_infer_time_sec_mean": round(float(np.mean(ds_i)), 2) if ds_i else "",
            "e2e_total_wall_sec_mean": round(float(np.mean(ds_w)), 2) if ds_w else "",
            "e2e_total_wall_sec_std": "",
            "peak_rss_mib_max": round(max(ds_r), 1) if ds_r else "",
            "peak_vram_mib_max": round(max(ds_v), 1) if ds_v else "",
            "source": "Stage 9G Freeze efficiency.csv",
            "note": "6-dataset equal-weight mean; worst-case peak RSS/VRAM.",
        })

    _dump_csv(OUT_DIR / "all8_efficiency_5seed.csv", fields, rows)
    return rows


def recompute_sha256sums() -> Path:
    files: list[Path] = []
    for p in sorted(OUT_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT_DIR)
        if rel.parts[0] in ("logs", "work_art", "tmp", "__pycache__"):
            continue
        if rel.name == "SHA256SUMS.txt" or rel.suffix in (".tmp", ".lock") or ".tmp." in rel.name:
            continue
        # Only hash top-level deliverables + compact cell JSONs (skip multi-MB node_preds.npz? No, hash compact summary files & scripts)
        if rel.parts[0] == "cells" and rel.name in ("run.stdout.log", "run.stderr.log", "CLAIM.lock"):
            continue
        files.append(p)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT_DIR).as_posix()}"
        for p in files
    ]
    sha_path = OUT_DIR / "SHA256SUMS.txt"
    _atomic_write_text(sha_path, "\n".join(lines) + "\n")
    return sha_path


def run_summarize() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            _run_summarize_locked()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _run_summarize_locked() -> None:
    cells, eff_cells = load_all_cells_and_efficiency()
    summaries = compute_method_summaries(cells)

    # 1. Write all8_5seed_cells.csv
    cell_fields = [
        "method", "dataset", "seed", "run_status", "source",
        "eval_universe", "n_gt_active", "TP", "FP", "FN", "TN",
        "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total",
        "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc",
        "wall_sec", "peak_rss_mib", "peak_vram_mib",
    ]
    cell_rows: list[dict[str, Any]] = []
    for m in ALL_METHODS_10:
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = cells[(m, ds, s)]
                cell_rows.append({k: c.get(k, "") for k in cell_fields})
    _dump_csv(OUT_DIR / "all8_5seed_cells.csv", cell_fields, cell_rows)

    # 2. Compute paired stats: MSTC operating points vs EVERY ONE of the 7 baselines
    paired: dict[tuple[str, str], dict[str, Any]] = {}
    for m_ours in MSTC_3:
        so = summaries[m_ours]
        for bl in BASELINES_7:
            sb = summaries[bl]
            common_s = sorted(set(so["complete_seeds"]) & set(sb["complete_seeds"]))
            if common_s:
                diffs = [so["seed_mcc"][s] - sb["seed_mcc"][s] for s in common_s]
                ours_mu = float(np.mean([so["seed_mcc"][s] for s in common_s]))
                bl_mu = float(np.mean([sb["seed_mcc"][s] for s in common_s]))
                ratio = (ours_mu / bl_mu) if bl_mu > 1e-12 else float("inf")
                paired[(m_ours, bl)] = {
                    "n_seeds": len(common_s),
                    "common_seeds": common_s,
                    "dmcc_ms": _mean_std(diffs),
                    "ratio": ratio,
                    "wtl": _wtl(diffs),
                }
            else:
                paired[(m_ours, bl)] = {
                    "n_seeds": 0, "common_seeds": [], "dmcc_ms": (0.0, 0.0), "ratio": float("nan"), "wtl": (0, 0, 0)
                }

    # 3. Write all8_5seed_summary.csv
    sum_fields = [
        "row_type", "method", "ref_baseline", "dataset", "cells_done", "complete_seeds",
        "MCC_mean", "MCC_std", "Precision_mean", "Precision_std", "Recall_mean", "Recall_std",
        "F1_mean", "F1_std", "TP_sum", "FP_sum", "pooled_Precision", "worst_FP", "worst_FP_cell",
        "hit_cells", "scenes_hit", "scenes_total",
        "ADP_PM6_mean", "ADP_PM6_std", "ADP_TieSafe_mean", "ADP_TieSafe_std", "AP_mean", "AP_std",
        "paired_dMCC_mean", "paired_dMCC_std", "mcc_ratio", "seed_wtl",
    ]
    sum_rows: list[dict[str, Any]] = []
    for m in ALL_METHODS_10:
        sm = summaries[m]
        for ds in ALL_DATASETS:
            pd = sm["per_ds"][ds]
            r = {k: "" for k in sum_fields}
            r.update(
                row_type="dataset_5seed", method=m, dataset=ds,
                cells_done=f"{pd['n_seeds']}/5", complete_seeds=pd["n_seeds"],
                MCC_mean=round(pd["mcc_ms"][0], 6) if pd["n_seeds"] else "",
                MCC_std=round(pd["mcc_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                Precision_mean=round(pd["prec_ms"][0], 6) if pd["n_seeds"] else "",
                Precision_std=round(pd["prec_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                Recall_mean=round(pd["rec_ms"][0], 6) if pd["n_seeds"] else "",
                Recall_std=round(pd["rec_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                F1_mean=round(pd["f1_ms"][0], 6) if pd["n_seeds"] else "",
                F1_std=round(pd["f1_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                TP_sum=pd["tp_sum"], FP_sum=pd["fp_sum"],
                pooled_Precision=round(pd["tp_sum"] / float(pd["tp_sum"] + pd["fp_sum"]), 6) if (pd["tp_sum"] + pd["fp_sum"]) > 0 else 0.0,
                worst_FP=pd["worst_fp"], scenes_hit=pd["scenes_hit"], scenes_total=pd["scenes_total"],
                ADP_PM6_mean=round(pd["adp_ms"][0], 6) if pd["n_seeds"] else "",
                ADP_PM6_std=round(pd["adp_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                ADP_TieSafe_mean=round(pd["ts_ms"][0], 6) if pd["n_seeds"] else "",
                ADP_TieSafe_std=round(pd["ts_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
                AP_mean=round(pd["ap_ms"][0], 6) if pd["n_seeds"] else "",
                AP_std=round(pd["ap_ms"][1], 6) if pd["n_seeds"] >= 2 else "",
            )
            sum_rows.append(r)
        rm = {k: "" for k in sum_fields}
        nc = sm["n_complete_seeds"]
        rm.update(
            row_type="macro_6ds_5seed", method=m, dataset="MACRO_6DS",
            cells_done=f"{sm['n_done_cells']}/30", complete_seeds=f"{nc}/5",
            MCC_mean=round(sm["mcc_ms"][0], 6) if nc else "",
            MCC_std=round(sm["mcc_ms"][1], 6) if nc >= 2 else "",
            Precision_mean=round(sm["prec_ms"][0], 6) if nc else "",
            Precision_std=round(sm["prec_ms"][1], 6) if nc >= 2 else "",
            Recall_mean=round(sm["rec_ms"][0], 6) if nc else "",
            Recall_std=round(sm["rec_ms"][1], 6) if nc >= 2 else "",
            F1_mean=round(sm["f1_ms"][0], 6) if nc else "",
            F1_std=round(sm["f1_ms"][1], 6) if nc >= 2 else "",
            TP_sum=sm["tp_total"], FP_sum=sm["fp_total"],
            pooled_Precision=round(sm["pooled_precision"], 6),
            worst_FP=sm["worst_fp"], worst_FP_cell=sm["worst_fp_cell"],
            hit_cells=f"{sm['hit_cells']}/{sm['n_done_cells']}",
            scenes_hit=sm["scenes_hit"], scenes_total=sm["scenes_total"],
            ADP_PM6_mean=round(sm["adp_ms"][0], 6) if nc else "",
            ADP_PM6_std=round(sm["adp_ms"][1], 6) if nc >= 2 else "",
            ADP_TieSafe_mean=round(sm["ts_ms"][0], 6) if nc else "",
            ADP_TieSafe_std=round(sm["ts_ms"][1], 6) if nc >= 2 else "",
            AP_mean=round(sm["ap_ms"][0], 6) if nc else "",
            AP_std=round(sm["ap_ms"][1], 6) if nc >= 2 else "",
        )
        sum_rows.append(rm)

    for m_ours in MSTC_3:
        for bl in BASELINES_7:
            pr = paired[(m_ours, bl)]
            rp = {k: "" for k in sum_fields}
            ns = pr["n_seeds"]
            rp.update(
                row_type="paired_vs_baseline", method=m_ours, ref_baseline=bl, dataset="MACRO_6DS",
                cells_done=f"{ns*6}/30", complete_seeds=f"{ns}/5",
                paired_dMCC_mean=round(pr["dmcc_ms"][0], 6) if ns else "",
                paired_dMCC_std=round(pr["dmcc_ms"][1], 6) if ns >= 2 else "",
                mcc_ratio=round(pr["ratio"], 3) if (ns and math.isfinite(pr["ratio"])) else "",
                seed_wtl=f"{pr['wtl'][0]}/{pr['wtl'][1]}/{pr['wtl'][2]}" if ns else "",
            )
            sum_rows.append(rp)

    _dump_csv(OUT_DIR / "all8_5seed_summary.csv", sum_fields, sum_rows)

    # 4. Write all8_5seed.tex (Full 8-method 9-row x 6-dataset x 5-seed main table!)
    all_done_240 = all(summaries[m]["n_done_cells"] == 30 for m in MAIN_TABLE_9)
    best_ds_mcc = [
        max((summaries[m]["per_ds"][ds]["mcc_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["per_ds"][ds]["n_seeds"] > 0), default=-1.0)
        for ds in ALL_DATASETS
    ]
    best_macro = max((summaries[m]["mcc_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)
    best_adp = max((summaries[m]["adp_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)
    best_ap = max((summaries[m]["ap_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)

    tex = [
        f"% Auto-generated by summarize_all8_5seed.py ({'COMPLETE 240/240' if all_done_240 else 'INTERIM SNAPSHOT'})",
        "% Required packages: booktabs",
        r"\providecommand{\methodMain}{MSTC-PIDS}",
        r"\providecommand{\methodLowFP}{MSTC-PIDS-LowFP}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 8-method (9-row) node-level attack detection across all 6 DARPA TC datasets $\times$ 5 seeds (240 cells, 60 attack scenarios; strict-forward manifest splits, identical canonical \texttt{eval\_universe}). Panel (a) reports per-dataset 5-seed MCC (mean$\pm$std), 6-dataset equal-weight macro MCC (mean$\pm$cross-seed std), cumulative TP/FP, scenario hits (/60), and 5-seed continuous ranking ADP (PIDSMaker 6.0.0) and AP. Panel (b) reports paired 5-seed $\Delta\mathrm{MCC}$, multiplicative gain, and 5-seed W/T/L of \methodMain{} and \methodLowFP{} against every external baseline.}",
        r"\label{tab:all8_5seed}",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{12}{l}{\textbf{(a) Per-Dataset 5-Seed MCC (mean$\pm$std), 6-Dataset Macro MCC, Cumulative TP/FP, Scenarios, and 5-Seed ADP/AP}} \\",
        r"\midrule",
        r"Method & THEIA-E3 & CADETS-E3 & CLEAR-E3 & THEIA-E5 & CADETS-E5 & CLEAR-E5 & Macro MCC & $\sum$TP/$\sum$FP & Sc. & 5s ADP & 5s AP \\",
        r"\midrule",
    ]
    for idx, m in enumerate(MAIN_TABLE_9):
        if idx == 7:
            tex.append(r"\midrule")
        sm = summaries[m]
        nc = sm["n_complete_seeds"]
        ds_cells = []
        for di, ds in enumerate(ALL_DATASETS):
            pd = sm["per_ds"][ds]
            s_v = _fmt_ms_tex(*pd["mcc_ms"], 4, pd["n_seeds"])
            if pd["n_seeds"] > 0 and abs(pd["mcc_ms"][0] - best_ds_mcc[di]) < 1e-9:
                s_v = r"\textbf{" + s_v + "}"
            ds_cells.append(s_v)
        m_s = _fmt_ms_tex(*sm["mcc_ms"], 4, nc)
        if nc > 0 and abs(sm["mcc_ms"][0] - best_macro) < 1e-9:
            m_s = r"\textbf{" + m_s + "}"
        adp_s = _fmt_ms_tex(*sm["adp_ms"], 4, nc)
        if nc > 0 and abs(sm["adp_ms"][0] - best_adp) < 1e-9:
            adp_s = r"\textbf{" + adp_s + "}"
        ap_s = _fmt_ms_tex(*sm["ap_ms"], 4, nc)
        if nc > 0 and abs(sm["ap_ms"][0] - best_ap) < 1e-9:
            ap_s = r"\textbf{" + ap_s + "}"
        sc_tot = sm["scenes_total"] if sm["scenes_total"] > 0 else 60
        cov_tag = "" if sm["n_done_cells"] == 30 else f" ({sm['n_done_cells']}/30)"
        tex.append(
            f"{TEX_DISP[m]}{cov_tag} & " + " & ".join(ds_cells)
            + f" & {m_s} & {sm['tp_total']}/{sm['fp_total']} & {sm['scenes_hit']}/{sc_tot} & {adp_s} & {ap_s} \\\\"
        )

    tex.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textbf{(b) Paired 5-Seed Gains of \methodMain{} and \methodLowFP{} Against All 7 External Baselines}} \\",
        r"\midrule",
        r"Baseline & Seeds & \multicolumn{5}{c}{\methodMain{} vs.\ Baseline ($\Delta$MCC / Ratio / W-T-L)} & \multicolumn{5}{c}{\methodLowFP{} vs.\ Baseline ($\Delta$MCC / Ratio / W-T-L)} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r" & & \multicolumn{3}{c}{Paired $\Delta$MCC} & Ratio & W/T/L & \multicolumn{3}{c}{Paired $\Delta$MCC} & Ratio & W/T/L \\",
        r"\midrule",
    ])
    for bl in BASELINES_7:
        pm = paired[("M+G4_pair+G3_L", bl)]
        pl = paired[("B+G4_pair+G3_L", bl)]
        ns = pm["n_seeds"]
        rm_s = f"{pm['ratio']:.2f}$\\times$" if (ns and math.isfinite(pm["ratio"])) else "---"
        rl_s = f"{pl['ratio']:.2f}$\\times$" if (ns and math.isfinite(pl["ratio"])) else "---"
        wm_s = f"{pm['wtl'][0]}/{pm['wtl'][1]}/{pm['wtl'][2]}" if ns else "---"
        wl_s = f"{pl['wtl'][0]}/{pl['wtl'][1]}/{pl['wtl'][2]}" if ns else "---"
        tex.append(
            f"{TEX_DISP[bl]} & {ns}/5 & "
            f"\\multicolumn{{3}}{{c}}{{{_fmt_signed_ms_tex(*pm['dmcc_ms'], 4, ns)}}} & {rm_s} & {wm_s} & "
            f"\\multicolumn{{3}}{{c}}{{{_fmt_signed_ms_tex(*pl['dmcc_ms'], 4, ns)}}} & {rl_s} & {wl_s} \\\\"
        )
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^\dagger$Unified PIDSMaker 6.0.0 \texttt{velox.yml} (30/30 cells, untuned, 8 epochs, \texttt{min\_val\_loss}, train-only 128d W2V, \texttt{max\_val\_loss}, \texttt{use\_kmeans=False}). All five other PM6 baselines use identical no-leak B1 untuned protocol across S0--S4 (THREATRACE/MAGIC/FLASH: \texttt{last\_epoch}; NODLINK/KAIROS: \texttt{min\_val\_loss}). \methodMain{} and \methodLowFP{} share continuous ranking $R_{\text{act05}}$.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    _atomic_write_text(OUT_DIR / "all8_5seed.tex", "\n".join(tex))

    # 5. Build all8_efficiency_5seed.csv
    eff_rows = build_efficiency_5seed(eff_cells)

    # 6. Build ALL8_5SEED_REPORT_ZH.md
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_new_done = sum(1 for bl in BASELINES_5 for ds in ALL_DATASETS for s in (1, 2, 3, 4) if cells[(bl, ds, s)]["run_status"] == "DONE")
    n_new_fail = sum(1 for bl in BASELINES_5 for ds in ALL_DATASETS for s in (1, 2, 3, 4) if cells[(bl, ds, s)]["run_status"] == "FAILED")
    n_all8_done = sum(summaries[m]["n_done_cells"] for m in BASELINES_7) + summaries["M+G4_pair+G3_L"]["n_done_cells"]

    rep = [
        f"# MSTC-PIDS · 全 8 方法 × 6 集 × 5 种子（240 格）终版汇总报告",
        "",
        f"> **更新时间**：`{now_s}`｜**补齐进度**：5 外部基线 `S1–S4` 已完成 **`{n_new_done}/120`**（失败 `{n_new_fail}`）；全 8 方法覆盖 **`{n_all8_done}/240`** 格（状态：`{'100% 全齐' if n_new_done == 120 else '进行中快照'}`）。",
        f"> **执行目录**：`{OUT_DIR}`（历史目录 Stage 7/8B/9B/9G/9G_freeze 严格只读未改）。",
        "",
        "## 1. 全 8 方法九行 × 6 集 × 5 种子核心汇总（[all8_5seed_summary.csv](./all8_5seed_summary.csv) / [all8_5seed.tex](./all8_5seed.tex)）",
        "",
        "| 方法 | 覆盖格 | 6 集宏均 MCC (跨种子均值±std) | 累计 TP/FP | 汇总 P | 最差格 FP | 场景命中 | 5s ADP (PM6) | 5s ADP (TieSafe) | 5s AP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ALL_METHODS_10:
        sm = summaries[m]
        nc = sm["n_complete_seeds"]
        mcc_s = _fmt_ms(*sm["mcc_ms"], 6) if nc >= 2 else (f"{sm['mcc_ms'][0]:.6f} (n={nc})" if nc == 1 else "PENDING")
        adp_s = _fmt_ms(*sm["adp_ms"], 4) if nc >= 2 else (f"{sm['adp_ms'][0]:.4f}" if nc == 1 else "—")
        ts_s = _fmt_ms(*sm["ts_ms"], 4) if nc >= 2 else (f"{sm['ts_ms'][0]:.4f}" if nc == 1 else "—")
        ap_s = _fmt_ms(*sm["ap_ms"], 4) if nc >= 2 else (f"{sm['ap_ms'][0]:.4f}" if nc == 1 else "—")
        rep.append(
            f"| `{m}` | `{sm['n_done_cells']}/30` | `{mcc_s}` | `{sm['tp_total']}/{sm['fp_total']}` | "
            f"`{sm['pooled_precision']:.4f}` | `{sm['worst_fp']}` | `{sm['scenes_hit']}/{sm['scenes_total']}` | "
            f"`{adp_s}` | `{ts_s}` | `{ap_s}` |"
        )

    rep.extend([
        "",
        "## 2. 本方法（`\\methodMain` & `\\methodLowFP`）相对全部 7 个外部基线的配对增益",
        "",
        "| 外部基线 | 共同完整种子 | `\\methodMain` ΔMCC (±std) / 倍率 / W-T-L | `\\methodLowFP` ΔMCC (±std) / 倍率 / W-T-L |",
        "|---|---:|---|---|",
    ])
    for bl in BASELINES_7:
        pm = paired[("M+G4_pair+G3_L", bl)]
        pl = paired[("B+G4_pair+G3_L", bl)]
        ns = pm["n_seeds"]
        rm_s = f"{pm['ratio']:.2f}×" if (ns and math.isfinite(pm["ratio"])) else "—"
        rl_s = f"{pl['ratio']:.2f}×" if (ns and math.isfinite(pl["ratio"])) else "—"
        ms_m = f"`{pm['dmcc_ms'][0]:+.6f} ± {pm['dmcc_ms'][1]:.6f}` / **`{rm_s}`** / `{pm['wtl'][0]}/{pm['wtl'][1]}/{pm['wtl'][2]}`" if ns else "—"
        ms_l = f"`{pl['dmcc_ms'][0]:+.6f} ± {pl['dmcc_ms'][1]:.6f}` / **`{rl_s}`** / `{pl['wtl'][0]}/{pl['wtl'][1]}/{pl['wtl'][2]}`" if ns else "—"
        rep.append(f"| `{bl}` | `{ns}/5` | {ms_m} | {ms_l} |")

    rep.extend([
        "",
        "## 3. 全 8 方法 5 种子效率汇总（[all8_efficiency_5seed.csv](./all8_efficiency_5seed.csv)）",
        "",
        "| 方法 | 覆盖 | 6 集均预处理 (s) | 6 集均训练 (s) | 6 集均推理 (s) | 6 集均端到端 (s) | 最大峰值 RSS (MiB) | 最大峰值 VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for er in eff_rows:
        if er["row_type"] == "macro_6ds":
            rep.append(
                f"| `{er['method']}` | `{er['seed_coverage']}` | `{er['preprocess_sec_mean']}` | "
                f"`{er['train_time_sec_mean']}` | `{er['e2e_infer_time_sec_mean']}` | `{er['e2e_total_wall_sec_mean']}` | "
                f"`{er['peak_rss_mib_max']}` | `{er['peak_vram_mib_max']}` |"
            )

    rep.extend([
        "",
        "## 4. 交付产物绝对路径",
        "",
        f"- `{OUT_DIR / 'all8_5seed_cells.csv'}`",
        f"- `{OUT_DIR / 'all8_5seed_summary.csv'}`",
        f"- `{OUT_DIR / 'all8_5seed.tex'}`",
        f"- `{OUT_DIR / 'all8_efficiency_5seed.csv'}`",
        f"- `{OUT_DIR / 'ALL8_5SEED_REPORT_ZH.md'}`",
        f"- `{OUT_DIR / 'SHA256SUMS.txt'}`",
        "",
    ])
    _atomic_write_text(OUT_DIR / "ALL8_5SEED_REPORT_ZH.md", "\n".join(rep))

    sha_p = recompute_sha256sums()
    print(
        f"[SUMMARIZE OK] new_s1_s4={n_new_done}/120 (fail={n_new_fail}) all8={n_all8_done}/240 "
        f"sha256={sha_p}",
        flush=True,
    )


if __name__ == "__main__":
    run_summarize()
