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
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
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
    "VELOX": r"VELOX",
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

    # 1. Write all8_tuned_5seed_cells.csv
    cell_fields = [
        "method", "dataset", "seed", "run_status", "source", "selection_mode", "selected_epoch", "total_epochs", "configured_epochs","num_submodels","threshold_method","threshold_native","source_artifact",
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
    _dump_csv(OUT_DIR / "all8_tuned_5seed_cells.csv", cell_fields, cell_rows)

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

    # 3. Write all8_tuned_5seed_summary.csv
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

    _dump_csv(OUT_DIR / "all8_tuned_5seed_summary.csv", sum_fields, sum_rows)

    # 4. Write all8_tuned_5seed.tex (Full 8-method 9-row x 6-dataset x 5-seed main table!)
    all_done_240 = all(summaries[m]["n_done_cells"] == 30 for m in MAIN_TABLE_9)
    best_ds_mcc = [
        max((summaries[m]["per_ds"][ds]["mcc_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["per_ds"][ds]["n_seeds"] > 0), default=-1.0)
        for ds in ALL_DATASETS
    ]
    best_macro = max((summaries[m]["mcc_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)
    best_adp = max((summaries[m]["adp_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)
    best_ap = max((summaries[m]["ap_ms"][0] for m in MAIN_TABLE_9 if summaries[m]["n_complete_seeds"] > 0), default=-1.0)

    tex = [
        f"% Auto-generated by summarize_all8_tuned_5seed.py ({'COMPLETE 240/240' if all_done_240 else 'INTERIM SNAPSHOT'})",
        "% Required packages: booktabs",
        r"\providecommand{\methodMain}{MSTC-PIDS}",
        r"\providecommand{\methodLowFP}{MSTC-PIDS-LowFP}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Table B. Fixed tuned configurations. 8-method (9-row) node-level attack detection across all 6 DARPA TC datasets $\times$ 5 seeds (240 cells, 60 attack scenarios; strict-forward manifest splits, identical canonical \texttt{eval\_universe}). Panel (a) reports per-dataset 5-seed MCC (mean$\pm$std), 6-dataset equal-weight macro MCC (mean$\pm$cross-seed std), cumulative TP/FP, scenario hits (/60), and 5-seed continuous ranking ADP (PIDSMaker 6.0.0) and AP. Panel (b) reports paired 5-seed $\Delta\mathrm{MCC}$, multiplicative gain, and 5-seed W/T/L of \methodMain{} and \methodLowFP{} against every external baseline.}",
        r"\label{tab:all8_tuned_5seed}",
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
        r"PM6 published tuned configurations. CADETS\_E5 uses default configurations. ORTHRUS uses PM6 (12 epochs) versus native VMO (6) in Table A. VELOX uses 12 epochs versus 8. Selection uses validation loss only, with final-epoch fallback. Top-line scores use all canonical nodes.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    _atomic_write_text(OUT_DIR / "all8_tuned_5seed.tex", "\n".join(tex))
    supplements(cells,eff_cells,summaries)

from protocol import D,A,G,P,read,sha,plan,Counter
from statistics import mean
def rows(f):
 with f.open() as h:return list(csv.DictReader(h))
def dump(name,a):
 _dump_csv(D/(name+'.csv'),list(dict.fromkeys(k for r in a for k in r)),a)
def key(r):return r['method'].replace('VELOX_UNIFIED','VELOX'),r['dataset'],int(r['seed'])
old={key(r):r for r in rows(A/'all8_5seed_cells.csv')}
main=MSTC_3[0]
paths=[]
def load_all_cells_and_efficiency():
 data={};eff=[]
 frozen={key(r):r for r in rows(G/'cells.csv') if r['method'] in MSTC_3}
 scores={(r['dataset'],int(r['seed'])):r for r in rows(P/'b1_threshold_free_audit_cells.csv') if r['method']=='MSTC'}
 for i,b in old.items():
  m,d,s=i
  if m not in MSTC_3:continue
  a=b.copy()
  for k in ['TP','FP','TN','FN','n_scenarios_detected','n_scenarios_total']:a[k]=int(a[k])
  for k in ['MCC','Precision','Recall','F1','adp_pidsmaker','adp_tie_safe','ap_full','oracle_mcc']:a[k]=float(a[k])
  assert all(abs(a[k]-float(frozen[i][k]))<2e-6 for k in ('TP','FP','MCC'))
  a['selection_mode']='frozen'
  for k in (20,50,100):a['tp'+str(k)]=float(scores[d,s]['TP@'+str(k)])
  data[i]=a
 for x in read(D/'dispatch.json'):
  m,d,s=i=key(x)
  c=D/'cells'/x['cell_id']
  try:h=read(c/'STATUS.json')
  except (FileNotFoundError,ValueError):h={}
  a=data[i]=dict(method=m,dataset=d,seed=s,run_status=h.get('status','PENDING'),source=x['source'])
  if a['run_status']!='DONE':continue
  p=Path(h['path'])
  a.update(read(c/'unified_eval.json'))
  a.update({k:h[k] for k in ('selection_mode','selected_epoch','total_epochs','configured_epochs','num_submodels')})
  t=read(p/'phase_telemetry.json');res=read(p/'resources.json')
  if 'peak_rss_mib' not in res and res.get('peak_rss_gib') is not None:res['peak_rss_mib']=res['peak_rss_gib']*1024
  q=t.get('task_times_s',{});inf=t['inference']['test_selected']
  a.update({k:res.get(k) for k in ['wall_sec','peak_rss_mib','peak_vram_mib']})
  eff.append(dict(method=m,dataset=d,seed=s,source=h['source'],train_sec=q.get('time_training'),train_pure_sec=t['training'].get('train_pure_s'),test_infer_sec=inf.get('wall_s'),test_pure_sec=inf.get('pure_infer_s'),val_sec=t['training'].get('val_selection_total_wall_s'),wall_sec=a['wall_sec'],peak_rss_mib=a['peak_rss_mib'],peak_vram_mib=a['peak_vram_mib']))
  paths.extend(f for f in c.iterdir() if f.suffix in ('.json','.npz','.yml'))
 return data,eff
def supplements(cells,eff,sm):
 data={i:r for i,r in cells.items() if r['run_status']=='DONE'}
 cov=[r for r in rows(P/'coverage_audit_8methods.csv') if r['method']=='MSTC']
 common=read(D/'frozen_common68.json')
 for (m,d,s),z in data.items():
  if m in MSTC_3:continue
  cov.append(dict(method=m,dataset=d,seed=s,eval_universe=z['eval_universe'],total_gt=z['n_gt_active'],covered_uuids=z['covered_eval_nodes'],covered_gt=z['covered_gt_nodes'],score_source=z['source_artifact'],missing_gt_uuids=json.dumps(z.get('missing_gt'))))
  if 'common68' in z:common.append(dict(method=m,dataset=d,seed=s,**z['common68']))
 for r in cov:
  for k,n,den in [('uuid','covered_uuids','eval_universe'),('gt','covered_gt','total_gt')]:r[k+'_coverage_pct']=100*int(r[n])/int(r[den])
 audit=[r for r in cov if r['dataset']=='CADETS_E3' and r['method'] in BASELINES_7 and r['method']!='ORTHRUS']
 missing={r['uuid'] for r in rows(P/'cadets_e3_missing_gt_trace.csv')}
 ok=len(audit)==30 and all(set(json.loads(r['missing_gt_uuids']))==missing for r in audit)
 metrics=['MCC','adp_pidsmaker','adp_tie_safe','ap_full']
 for r in common:
  r['verified_common_6x5']=ok
  for k in metrics:r['full_'+k]=data[key(r)][k]
 dump('cadets_e3_common68_sensitivity',common)
 dump('coverage_audit_tuned_8methods',cov)
 for m in BASELINES_7:
  for d in ALL_DATASETS:
   group=[r for r in eff if r['method']==m and r['dataset']==d]
   if group:eff.append(dict(method=m,dataset=d,seed='mean',n=len(group),**{k:_mean_std([float(r[k]) for r in group if r[k]!=None])[0] if any(r[k]!=None for r in group) else '' for k in ('train_sec','test_infer_sec','wall_sec','peak_rss_mib','peak_vram_mib')}))
 eff.extend(r for r in rows(G/'efficiency.csv') if r['method'].startswith('MSTC'))
 dump('all8_tuned_efficiency_5seed',eff)
 plans={key(x):x for x in plan}
 upper=metrics[1:]+['tp20','tp50','tp100','oracle_mcc']
 bounds=[];delta=[]
 tex=[r'\begin{table*}\centering\caption{Threshold-free ranking. Top-K counts true positives. Oracle MCC uses test labels retrospectively.}',r'\begin{tabular}{lrrrrrrr}\hline Method & ADP & TieSafe & AP & Top20 & Top50 & Top100 & Oracle MCC \\\hline']
 for m in BASELINES_7+(main,):
  for d in list(ALL_DATASETS)+['macro']:
   ds=ALL_DATASETS if d=='macro' else [d]
   seeds=[s for s in SEEDS if all((m,g,s) in data for g in ds)]
   group=[(m,g,s) for g in ds for s in seeds]
   r=dict(method=m,dataset=d,n_seeds=len(seeds))
   parts=['MSTC' if m==main else m]
   for k in upper:
    v=[mean(float(data[m,g,s][k]) for g in ds) for s in seeds]
    vals=_mean_std(v)
    r[k],r[k+'_std']=vals if v else ('','')
    parts.append(_fmt_ms_tex(*vals,4,len(v)))
   if d=='macro':tex.append(' & '.join(parts)+r' \\')
   bounds.append(r)
   q=dict(method=m,dataset=d,n_pairs=len(group),A_budget={'ORTHRUS':'native VMO 6','VELOX':'PM6 8'}.get(m,'Table A'),B_budget='PM6 12' if m in ('ORTHRUS','VELOX') else ('frozen' if m==main else 'PM6 native'))
   if group:
    for k in metrics:
     q['A_'+k]=mean(float(old[i][k]) for i in group)
     q['B_'+k]=mean(float(data[i][k]) for i in group)
     q['delta_'+k]=q['B_'+k]-q['A_'+k]
    if m in ('ORTHRUS','VELOX'):
     prev=[]
     for i in group:
      f=Path(plans[i]['existing_score']).parent/'unified_eval.json'
      if not f.exists() and m=='ORTHRUS':f=STAGE9_DIR/'cache/adp_cells'/f'ORTHRUS_LEGACY_{i[1]}_S{i[2]}.json'
      prev.append(read(f).get('selected_epoch','NA') if f.exists() else 'NA')
     q['A_selected_epoch_hist']=json.dumps(Counter(prev))
     q['B_selected_epoch_hist']=json.dumps(Counter(data[i]['selected_epoch'] for i in group))
   delta.append(q)
 dump('untuned_vs_tuned_delta',delta)
 dump('threshold_free_upper_bound_5seed',bounds)
 _atomic_write_text(D/'threshold_free_upper_bound.tex','\n'.join(tex+[r'\hline\end{tabular}\end{table*}']))
 n=len(data)-90
 report=['# 表 B  固定 PM6 配置与冻结 MSTC 的五种子对照','',f'{datetime.datetime.now():%F %T}  外部基线 {n}/210，含复用 15 格、重跑 {n-15}/195。主口径 {n+30}/240，另列两个冻结工作点。','','公开调优 YAML 在实验前固定，部分上游配置按 ADP 选取，无法确认上游调参完全无泄露。本轮按 manifest 前向划分，仅依据验证损失选轮，无有效损失取末轮。PM6 轮次从 0 计，THREATRACE 单次集成单独记录。','','CADETS_E5 使用默认配置。ORTHRUS 从表 A 的原生 VMO 6 轮改为 PM6 12 轮，VELOX 从 8 轮改为 12 轮。差额同时包含实现或预算变化。FLASH 和 THREATRACE 导出后按良性验证节点最大分数判定，其他沿用 PM6 原生验证统计。关闭 K-means。','','宏均先对完整种子的六集等权平均，再计算种子均值和样本标准差。Top-K 为命中数，Oracle MCC 使用测试标签，仅作回顾性上限。缺失 UUID 排在最低有限分减一。','','|方法|格数|宏 MCC|TP/FP|场景|ADP|AP|','|---|---:|---:|---:|---:|---:|---:|']
 for m,r in sm.items():
  report.append('|'+ '|'.join(map(str,[m,r['n_done_cells'],_fmt_ms(*r['mcc_ms']) if r['complete_seeds'] else '-',str(r['tp_total'])+'/'+str(r['fp_total']),str(r['scenes_hit'])+'/'+str(r['scenes_total']),*[_fmt_ms(*r[k]) if r['complete_seeds'] else '-' for k in ['adp_ms','ap_ms']]]))+'|')
 report+=['','共同 68 GT 分析删除四个未覆盖正例，保留全部良性节点，沿用冻结告警和连续排序。六方法五种子交集核验'+('通过。' if ok else '尚未通过，结果暂不可作结论。')]
 if ok and len(common)==20:
  for k in metrics[:3]:
   means=[mean(r[k] for r in common if r['method']==m) for m in [main,'ORTHRUS']]
   report.append(f'共同 68 GT 的 {k}，MSTC 主方法 {means[0]:.6f}，ORTHRUS {means[1]:.6f}，差额 {means[0]-means[1]:+.6f}。')
 _atomic_write_text(D/'ALL8_TUNED_5SEED_REPORT_ZH.md','\n'.join(report)+'\n')
 paths.extend(f for f in D.iterdir() if f.suffix in ('.md','.py','.sh','.csv','.tex','.json'))
 _atomic_write_text(D/'SHA256SUMS.txt',''.join(f'{sha(f)}  {f.relative_to(D)}\n' for f in sorted(paths)))
 print('SUMMARY',n,'/210',n+30,'/240')
if __name__=='__main__':run_summarize()
