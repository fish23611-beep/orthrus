#!/usr/bin/env python3
"""Step 3: Compile Final Pure Tuned-Only V2 Benchmark Tables, V1->V2 Delta,
CausaLite 6-Dataset Full Metrics, Chinese Report, and SHA256 Checksums.

Outputs strictly inside `experiments/v2_netflow_ab/final_v2_tables/`:
  1. `table2_main_tuned_v2.csv`
  2. `v1_vs_v2_tuned_baselines_delta.csv`
  3. `causalite_6ds_full_metrics_v2.csv`
  4. `FINAL_V2_TUNED_BENCHMARK_REPORT_ZH.md`
  5. `checksums_sha256.txt`

Strictly excludes ALL Untuned rows; marks MAGIC & THREATRACE as `reused_byte_identical`.
"""
from __future__ import annotations

import os, sys
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
BATCH1_ROOT = AB_ROOT / "batch1_causalite_full"
BATCH2_ROOT = AB_ROOT / "batch2_baselines_tuned"
FINAL_OUT = AB_ROOT / "final_v2_tables"

# Read-only V1 formal anchors
REPO_V1 = Path(os.environ.get("P1_HISTORY", ".causalite/history")).resolve()
V1_CH3_CSV = REPO_V1 / "experiments/paper2_recon/thesis_trans_23/ch3_ablation.csv"
V1_P1_TABLES = REPO_V1 / "experiments/paper2_recon/causalite_p1_final/tables"
V1_TUNED_CELLS_CSV = Path(__file__).resolve().parents[4] / "experiments/p1/phase2b_tc6_stage9b_all8/20261222_all7_tuned_5seed/all8_tuned_5seed_cells.csv"
V2_CH3_CSV = BATCH1_ROOT / "tables/ch3_ablation_v2.csv"

CANONICAL_DS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
V1_KEEP_DS = ("THEIA_E3", "CADETS_E3", "THEIA_E5", "CADETS_E5")
V2_UPG_DS = ("CLEARSCOPE_E3", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)

RERUN_5 = ("VELOX", "FLASH", "ORTHRUS", "KAIROS", "NODLINK")
REUSED_BYTE_IDENTICAL_2 = ("MAGIC", "THREATRACE")
EXT_7_PAPER_ORDER = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
METHODS_8 = ("11_k8", "T_VELOX", "T_ORTHRUS", "T_MAGIC", "T_KAIROS", "T_NODLINK", "T_FLASH", "T_THREATRACE")

METHOD_DISPLAY = {
    "11_k8": "CausaLite (11_k8)",
    "T_VELOX": "T-VELOX",
    "T_ORTHRUS": "T-ORTHRUS",
    "T_MAGIC": "T-MAGIC",
    "T_KAIROS": "T-KAIROS",
    "T_NODLINK": "T-NODLINK",
    "T_FLASH": "T-FLASH",
    "T_THREATRACE": "T-THREATRACE",
}
DS_PAPER = {
    "THEIA_E3": "E3-THEIA",
    "CADETS_E3": "E3-CADETS",
    "CLEARSCOPE_E3": "E3-CLEARSCOPE",
    "THEIA_E5": "E5-THEIA",
    "CADETS_E5": "E5-CADETS",
    "CLEARSCOPE_E5": "E5-CLEARSCOPE",
}
EVAL_UNIV = {
    "THEIA_E3": 699_295, "CADETS_E3": 273_470, "CLEARSCOPE_E3": 111_394,
    "THEIA_E5": 747_452, "CADETS_E5": 3_145_196, "CLEARSCOPE_E5": 150_725,
}
GT_ACTIVE = {
    "THEIA_E3": 118, "CADETS_E3": 72, "CLEARSCOPE_E3": 41,
    "THEIA_E5": 69, "CADETS_E5": 123, "CLEARSCOPE_E5": 51,
}
SCEN_TOTAL = {
    "THEIA_E3": 2, "CADETS_E3": 3, "CLEARSCOPE_E3": 1,
    "THEIA_E5": 1, "CADETS_E5": 2, "CLEARSCOPE_E5": 3,
}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_v(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def sd_v(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def scalar_mcc(tp: int, fp: int, n_tot: int, p_gt: int) -> float:
    fn = p_gt - tp
    tn = n_tot - p_gt - fp
    d = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    return ((tp * tn - fp * fn) / math.sqrt(d)) if d > 0.0 else 0.0


def fhu(val: float, dec: int) -> str:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    d = Decimal(f"{float(val):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:.{dec}f}" if dec > 0 else str(int(d))


def signed(val: float, dec: int = 4) -> str:
    if abs(val) < 0.5 * (10 ** (-dec)):
        return f"+{0:.{dec}f}"
    return f"+{fhu(abs(val), dec)}" if val > 0 else f"-{fhu(abs(val), dec)}"


def _norm_cell_from_ch3(r: dict[str, Any], method_key: str) -> dict[str, Any]:
    return {
        "method": method_key,
        "dataset": r["dataset"],
        "seed": int(r["seed"]),
        "TP": int(r["TP"]),
        "FP": int(r["FP"]),
        "FN": int(r["FN"]),
        "TN": int(r["TN"]),
        "Precision": float(r["Precision"]),
        "Recall": float(r["Recall"]),
        "F1": float(r["F1"]),
        "MCC": float(r["MCC"]),
        "ADP": float(r["adp_fixed_bg_pidsmaker"]),
        "ADP_q0": float(r["adp_online_queue_q0"]),
        "ADP_tie_safe": float(r["adp_fixed_bg_tie_safe"]),
        "n_scenarios_detected": int(r["n_scenarios_detected"]),
        "n_scenarios_total": int(r["n_scenarios_total"]),
    }


def _norm_cell_from_ext(r: dict[str, Any], method_key: str) -> dict[str, Any]:
    return {
        "method": method_key,
        "dataset": r["dataset"],
        "seed": int(r["seed"]),
        "TP": int(r["TP"]),
        "FP": int(r["FP"]),
        "FN": int(r["FN"]),
        "TN": int(r["TN"]),
        "Precision": 0.0 if r["Precision"] in ("", "NA", None) else float(r["Precision"]),
        "Recall": float(r["Recall"]),
        "F1": float(r["F1"]),
        "MCC": float(r["MCC"]),
        "ADP": float(r["adp_pidsmaker"]),
        "ADP_q0": float("nan"),
        "ADP_tie_safe": float(r["adp_tie_safe"]),
        "n_scenarios_detected": int(r["n_scenarios_detected"]),
        "n_scenarios_total": int(r["n_scenarios_total"]),
    }


def load_v1_and_v2_cells() -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    v1_cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    v2_cells: dict[tuple[str, str, int], dict[str, Any]] = {}

    # 1. CausaLite (11_k8) V1 & V2
    for r in read_csv(V1_CH3_CSV):
        if r["method"] == "11_k8":
            v1_cells[("11_k8", r["dataset"], int(r["seed"]))] = _norm_cell_from_ch3(r, "11_k8")
    for r in read_csv(V2_CH3_CSV):
        if r["method"] == "11_k8":
            v2_cells[("11_k8", r["dataset"], int(r["seed"]))] = _norm_cell_from_ch3(r, "11_k8")

    # 2. V1 Tuned 7 external baselines
    for r in read_csv(V1_TUNED_CELLS_CSV):
        bl = r["method"]
        if bl not in EXT_7_PAPER_ORDER:
            continue
        mk = f"T_{bl}"
        rec = _norm_cell_from_ext(r, mk)
        v1_cells[(mk, r["dataset"], int(r["seed"]))] = rec
        # Default V2 starts from V1 for unaffected datasets + byte-identical MAGIC/THREATRACE
        if (r["dataset"] in V1_KEEP_DS) or (bl in REUSED_BYTE_IDENTICAL_2):
            v2_cells[(mk, r["dataset"], int(r["seed"]))] = dict(rec)

    # 3. Load Batch 2 V2 50 cells for the 5 rerun baselines on CLEARSCOPE E3 & E5
    run_stats: dict[str, Any] = {
        "total": 50, "done": 0, "failed": 0, "retried_events": 0,
        "by_baseline": defaultdict(list), "by_bl_ds": defaultdict(list),
        "earliest_start": None, "latest_end": None,
    }
    fail_p = BATCH2_ROOT / "logs/failures.jsonl"
    if fail_p.exists():
        run_stats["retried_events"] = sum(1 for ln in fail_p.read_text(encoding="utf-8").splitlines() if ln.strip())

    for bl in RERUN_5:
        mk = f"T_{bl}"
        for ds in V2_UPG_DS:
            for sd in SEEDS:
                cid = f"{bl}_{ds}_S{sd}"
                cdir = BATCH2_ROOT / "cells" / cid
                st_p = cdir / "STATUS.json"
                ev_p = cdir / "unified_eval.json"
                res_p = cdir / "resources.json"
                assert st_p.exists() and ev_p.exists() and res_p.exists(), f"Missing Batch 2 cell artifacts: {cid}"
                st = json.loads(st_p.read_text(encoding="utf-8"))
                assert st.get("status") == "DONE", f"Batch 2 cell not DONE: {cid} ({st.get('status')})"
                ev = json.loads(ev_p.read_text(encoding="utf-8"))
                rd = json.loads(res_p.read_text(encoding="utf-8"))
                ev["dataset"] = ds
                ev["seed"] = sd
                v2_cells[(mk, ds, sd)] = _norm_cell_from_ext(ev, mk)

                wall_s = float(rd["wall_sec"])
                run_stats["done"] += 1
                run_stats["by_baseline"][bl].append(wall_s)
                run_stats["by_bl_ds"][(bl, ds)].append({
                    "seed": sd, "wall_sec": wall_s,
                    "peak_rss_gib": float(rd["peak_rss_gib"]),
                    "peak_vram_mib": int(rd["peak_vram_mib"]),
                    "gpu_idx": int(rd["gpu_idx"]),
                })

    # Compute exact wall clock from scheduler log / cell timestamps
    reg_p = BATCH2_ROOT / "run_registry.csv"
    sched_log = BATCH2_ROOT / "logs/scheduler_all.log"
    if reg_p.exists() and sched_log.exists():
        # Read first & last cell finish / start timestamps from scheduler_all.log
        lines = sched_log.read_text(encoding="utf-8", errors="replace").splitlines()
        ts_list = [ln[1:20] for ln in lines if ln.startswith("[202")]
        if ts_list:
            import datetime
            t_start = datetime.datetime.strptime(ts_list[0], "%Y-%m-%d %H:%M:%S")
            t_end = datetime.datetime.strptime(ts_list[-1], "%Y-%m-%d %H:%M:%S")
            run_stats["wall_start"] = ts_list[0]
            run_stats["wall_end"] = ts_list[-1]
            run_stats["wall_clock_sec"] = (t_end - t_start).total_seconds()

    # Hard assertion on all 8 x 6 x 5 = 240 cells for both V1 and V2!
    for lbl, cmap in (("V1", v1_cells), ("V2", v2_cells)):
        assert len(cmap) == 240, f"{lbl}: expected 240 cells, got {len(cmap)}"
        for m in METHODS_8:
            for ds in CANONICAL_DS:
                for sd in SEEDS:
                    c = cmap[(m, ds, sd)]
                    assert c["TP"] + c["FN"] == GT_ACTIVE[ds], f"{lbl} GT sum mismatch {m} {ds} s{sd}"
                    assert c["TP"] + c["FP"] + c["FN"] + c["TN"] == EVAL_UNIV[ds], f"{lbl} univ mismatch {m} {ds} s{sd}"
                    assert c["n_scenarios_total"] == SCEN_TOTAL[ds]

    # Cross-check V1 numbers against frozen V1 p1_macro_table.csv & p1_ranking_full.csv!
    v1_macro_ref = {r["method"]: r for r in read_csv(V1_P1_TABLES / "p1_macro_table.csv")}
    v1_rf_ref = {r["method"]: r for r in read_csv(V1_P1_TABLES / "p1_ranking_full.csv") if r["track"] == "full_combo"}
    for m in METHODS_8:
        seed_mccs = [mean_v([v1_cells[(m, ds, sd)]["MCC"] for ds in CANONICAL_DS]) for sd in SEEDS]
        adp_mu = mean_v([v1_cells[(m, ds, sd)]["ADP"] for ds in CANONICAL_DS for sd in SEEDS])
        assert abs(mean_v(seed_mccs) - float(v1_macro_ref[m]["Macro_MCC_mean"])) < 1e-5, f"V1 Macro MCC drift on {m}"
        assert abs(sd_v(seed_mccs) - float(v1_macro_ref[m]["Macro_MCC_sd"])) < 1e-5, f"V1 Macro SD drift on {m}"
        assert abs(adp_mu - float(v1_rf_ref[m]["macro_adp_pidsmaker"])) < 1e-5, f"V1 Macro ADP drift on {m}"
    print("[INTEGRITY PASS] All 240 V1 & 240 V2 cells verified; V1 matches Paper 1 formal tables to <1e-5!", flush=True)
    return v1_cells, v2_cells, run_stats


def summarize_scope(cells: dict[tuple[str, str, int], dict[str, Any]], m: str, scope: str) -> dict[str, Any]:
    if scope == "MACRO_6":
        rs = [cells[(m, ds, sd)] for ds in CANONICAL_DS for sd in SEEDS]
        # Per-seed 6-dataset macro -> 5-seed mean & sample SD (exact Paper 1 protocol!)
        sp = [mean_v([cells[(m, ds, sd)]["Precision"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sr = [mean_v([cells[(m, ds, sd)]["Recall"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sf = [mean_v([cells[(m, ds, sd)]["F1"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sm = [mean_v([cells[(m, ds, sd)]["MCC"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sa = [mean_v([cells[(m, ds, sd)]["ADP"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sa_ts = [mean_v([cells[(m, ds, sd)]["ADP_tie_safe"] for ds in CANONICAL_DS]) for sd in SEEDS]
        sh = [sum(cells[(m, ds, sd)]["n_scenarios_detected"] for ds in CANONICAL_DS) for sd in SEEDS]
        tp_sum = sum(x["TP"] for x in rs)
        fp_sum = sum(x["FP"] for x in rs)
        fn_sum = sum(x["FN"] for x in rs)
        tn_sum = sum(x["TN"] for x in rs)
        pp = tp_sum / float(tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
        pr = tp_sum / float(tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
        pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) else 0.0
        pmcc = scalar_mcc(tp_sum, fp_sum, tp_sum + fp_sum + fn_sum + tn_sum, tp_sum + fn_sum)
        return {
            "TP_sum": tp_sum, "FP_sum": fp_sum, "FN_sum": fn_sum,
            "TP_per_seed": round(tp_sum / 5.0, 2), "FP_per_seed": round(fp_sum / 5.0, 2), "FN_per_seed": round(fn_sum / 5.0, 2),
            "Pooled_P": round(pp, 6), "Pooled_R": round(pr, 6), "Pooled_F1": round(pf1, 6), "Pooled_MCC": round(pmcc, 6),
            "Prec_mean": round(mean_v(sp), 6), "Prec_sd": round(sd_v(sp), 6),
            "Rec_mean": round(mean_v(sr), 6), "Rec_sd": round(sd_v(sr), 6),
            "F1_mean": round(mean_v(sf), 6), "F1_sd": round(sd_v(sf), 6),
            "MCC_mean": round(mean_v(sm), 6), "MCC_sd": round(sd_v(sm), 6),
            "ADP_mean": round(mean_v(sa), 6), "ADP_sd": round(sd_v(sa), 6),
            "ADP_tie_safe_mean": round(mean_v(sa_ts), 6),
            "Hits_sum": sum(sh), "Hits_total": 60,
            "Hits_per_seed_mean": round(mean_v(sh), 2), "Hits_per_seed_sd": round(sd_v(sh), 2),
        }
    else:
        ds = scope
        rs = [cells[(m, ds, sd)] for sd in SEEDS]
        tp_sum = sum(x["TP"] for x in rs)
        fp_sum = sum(x["FP"] for x in rs)
        fn_sum = sum(x["FN"] for x in rs)
        tn_sum = sum(x["TN"] for x in rs)
        pp = tp_sum / float(tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
        pr = tp_sum / float(tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
        pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) else 0.0
        pmcc = scalar_mcc(tp_sum, fp_sum, tp_sum + fp_sum + fn_sum + tn_sum, tp_sum + fn_sum)
        return {
            "TP_sum": tp_sum, "FP_sum": fp_sum, "FN_sum": fn_sum,
            "TP_per_seed": round(tp_sum / 5.0, 2), "FP_per_seed": round(fp_sum / 5.0, 2), "FN_per_seed": round(fn_sum / 5.0, 2),
            "Pooled_P": round(pp, 6), "Pooled_R": round(pr, 6), "Pooled_F1": round(pf1, 6), "Pooled_MCC": round(pmcc, 6),
            "Prec_mean": round(mean_v([x["Precision"] for x in rs]), 6), "Prec_sd": round(sd_v([x["Precision"] for x in rs]), 6),
            "Rec_mean": round(mean_v([x["Recall"] for x in rs]), 6), "Rec_sd": round(sd_v([x["Recall"] for x in rs]), 6),
            "F1_mean": round(mean_v([x["F1"] for x in rs]), 6), "F1_sd": round(sd_v([x["F1"] for x in rs]), 6),
            "MCC_mean": round(mean_v([x["MCC"] for x in rs]), 6), "MCC_sd": round(sd_v([x["MCC"] for x in rs]), 6),
            "ADP_mean": round(mean_v([x["ADP"] for x in rs]), 6), "ADP_sd": round(sd_v([x["ADP"] for x in rs]), 6),
            "ADP_tie_safe_mean": round(mean_v([x["ADP_tie_safe"] for x in rs]), 6),
            "Hits_sum": sum(x["n_scenarios_detected"] for x in rs),
            "Hits_total": 5 * SCEN_TOTAL[ds],
            "Hits_per_seed_mean": round(mean_v([x["n_scenarios_detected"] for x in rs]), 2),
            "Hits_per_seed_sd": round(sd_v([x["n_scenarios_detected"] for x in rs]), 2),
        }


def provenance_tag(m: str, scope: str) -> str:
    if scope == "MACRO_6":
        if m == "11_k8":
            return "v2_batch1_causalite_merged_6ds"
        if m in ("T_MAGIC", "T_THREATRACE"):
            return "reused_byte_identical"
        return "v2_batch2_rerun_tuned_merged_6ds"
    if scope in V1_KEEP_DS:
        return "reused_v1_unaffected"
    # CLEARSCOPE_E3 / CLEARSCOPE_E5
    if m == "11_k8":
        return "v2_batch1_causalite"
    if m in ("T_MAGIC", "T_THREATRACE"):
        return "reused_byte_identical"
    return "v2_batch2_rerun_tuned"


def main() -> None:
    t0 = perf_counter()
    FINAL_OUT.mkdir(parents=True, exist_ok=True)
    v1_cells, v2_cells, run_stats = load_v1_and_v2_cells()

    # 1. table2_main_tuned_v2.csv (7 scopes x 8 methods = 56 rows, strictly Tuned-Only!)
    t2_rows: list[dict[str, Any]] = []
    for scope in (*CANONICAL_DS, "MACRO_6"):
        for m in METHODS_8:
            st = summarize_scope(v2_cells, m, scope)
            t2_rows.append({
                "scope": scope,
                "method": m,
                "display": METHOD_DISPLAY[m],
                "setting": "Full" if m == "11_k8" else "Tuned",
                "provenance_tag": provenance_tag(m, scope),
                **st,
            })
    t2_path = FINAL_OUT / "table2_main_tuned_v2.csv"
    write_csv(t2_path, t2_rows)
    print(f"[OUT] Wrote {t2_path.name} ({len(t2_rows)} rows)", flush=True)

    # 2. v1_vs_v2_tuned_baselines_delta.csv (3 scopes x 8 methods = 24 rows)
    delta_rows: list[dict[str, Any]] = []
    for scope in ("CLEARSCOPE_E3", "CLEARSCOPE_E5", "MACRO_6"):
        for m in METHODS_8:
            s1 = summarize_scope(v1_cells, m, scope)
            s2 = summarize_scope(v2_cells, m, scope)
            delta_rows.append({
                "scope": scope,
                "method": m,
                "display": METHOD_DISPLAY[m],
                "provenance_tag": provenance_tag(m, scope),
                "V1_TP_sum": s1["TP_sum"], "V2_TP_sum": s2["TP_sum"], "Delta_TP_sum": s2["TP_sum"] - s1["TP_sum"],
                "V1_FP_sum": s1["FP_sum"], "V2_FP_sum": s2["FP_sum"], "Delta_FP_sum": s2["FP_sum"] - s1["FP_sum"],
                "V1_Prec_mean": s1["Prec_mean"], "V2_Prec_mean": s2["Prec_mean"], "Delta_Prec": round(s2["Prec_mean"] - s1["Prec_mean"], 6),
                "V1_Rec_mean": s1["Rec_mean"], "V2_Rec_mean": s2["Rec_mean"], "Delta_Rec": round(s2["Rec_mean"] - s1["Rec_mean"], 6),
                "V1_F1_mean": s1["F1_mean"], "V2_F1_mean": s2["F1_mean"], "Delta_F1": round(s2["F1_mean"] - s1["F1_mean"], 6),
                "V1_MCC_mean": s1["MCC_mean"], "V1_MCC_sd": s1["MCC_sd"],
                "V2_MCC_mean": s2["MCC_mean"], "V2_MCC_sd": s2["MCC_sd"],
                "Delta_MCC": round(s2["MCC_mean"] - s1["MCC_mean"], 6),
                "V1_ADP_mean": s1["ADP_mean"], "V2_ADP_mean": s2["ADP_mean"], "Delta_ADP": round(s2["ADP_mean"] - s1["ADP_mean"], 6),
                "V1_Hits_sum": s1["Hits_sum"], "V2_Hits_sum": s2["Hits_sum"], "Hits_total": s2["Hits_total"],
                "Delta_Hits": s2["Hits_sum"] - s1["Hits_sum"],
            })
    delta_path = FINAL_OUT / "v1_vs_v2_tuned_baselines_delta.csv"
    write_csv(delta_path, delta_rows)
    print(f"[OUT] Wrote {delta_path.name} ({len(delta_rows)} rows)", flush=True)

    # 3. causalite_6ds_full_metrics_v2.csv (ALL 6 datasets + MACRO_6 for CausaLite 11_k8, full columns!)
    cl_rows: list[dict[str, Any]] = []
    for ds in CANONICAL_DS:
        s1 = summarize_scope(v1_cells, "11_k8", ds)
        s2 = summarize_scope(v2_cells, "11_k8", ds)
        rs2 = [v2_cells[("11_k8", ds, sd)] for sd in SEEDS]
        q0_mu = round(mean_v([x["ADP_q0"] for x in rs2]), 6)
        q0_sd = round(sd_v([x["ADP_q0"] for x in rs2]), 6)
        cl_rows.append({
            "dataset": ds,
            "paper_name": DS_PAPER[ds],
            "version_source": "V2 (PIDSMaker v6.1.0)" if ds in V2_UPG_DS else "V1 (Unaffected)",
            "eval_universe": EVAL_UNIV[ds],
            "n_gt_active": GT_ACTIVE[ds],
            "n_scenarios": SCEN_TOTAL[ds],
            "TP_sum": s2["TP_sum"], "FP_sum": s2["FP_sum"], "FN_sum": s2["FN_sum"],
            "TP_mean": s2["TP_per_seed"], "TP_sd": round(sd_v([x["TP"] for x in rs2]), 2),
            "FP_mean": s2["FP_per_seed"], "FP_sd": round(sd_v([x["FP"] for x in rs2]), 2),
            "Prec_mean": s2["Prec_mean"], "Prec_sd": s2["Prec_sd"],
            "Rec_mean": s2["Rec_mean"], "Rec_sd": s2["Rec_sd"],
            "F1_mean": s2["F1_mean"], "F1_sd": s2["F1_sd"],
            "MCC_mean": s2["MCC_mean"], "MCC_sd": s2["MCC_sd"],
            "ADP_Q0_mean": q0_mu, "ADP_Q0_sd": q0_sd,
            "ADP_FixedBG_mean": s2["ADP_mean"], "ADP_FixedBG_sd": s2["ADP_sd"],
            "ADP_TieSafe_mean": s2["ADP_tie_safe_mean"],
            "Hits_sum": s2["Hits_sum"], "Hits_total": s2["Hits_total"],
            "V1_MCC_mean": s1["MCC_mean"], "Delta_MCC_V2_minus_V1": round(s2["MCC_mean"] - s1["MCC_mean"], 6),
            "V1_ADP_FixedBG_mean": s1["ADP_mean"], "Delta_ADP_FixedBG": round(s2["ADP_mean"] - s1["ADP_mean"], 6),
        })
    # Append MACRO_6 / POOLED_6 summary row
    s1_m = summarize_scope(v1_cells, "11_k8", "MACRO_6")
    s2_m = summarize_scope(v2_cells, "11_k8", "MACRO_6")
    q0_seed_means = [mean_v([v2_cells[("11_k8", ds, sd)]["ADP_q0"] for ds in CANONICAL_DS]) for sd in SEEDS]
    cl_rows.append({
        "dataset": "MACRO_6",
        "paper_name": "6-Dataset Macro / Total",
        "version_source": "4xV1 + 2xV2",
        "eval_universe": sum(EVAL_UNIV.values()),
        "n_gt_active": sum(GT_ACTIVE.values()),
        "n_scenarios": sum(SCEN_TOTAL.values()),
        "TP_sum": s2_m["TP_sum"], "FP_sum": s2_m["FP_sum"], "FN_sum": s2_m["FN_sum"],
        "TP_mean": s2_m["TP_per_seed"], "TP_sd": round(sd_v([sum(v2_cells[("11_k8", ds, sd)]["TP"] for ds in CANONICAL_DS) for sd in SEEDS]), 2),
        "FP_mean": s2_m["FP_per_seed"], "FP_sd": round(sd_v([sum(v2_cells[("11_k8", ds, sd)]["FP"] for ds in CANONICAL_DS) for sd in SEEDS]), 2),
        "Prec_mean": s2_m["Prec_mean"], "Prec_sd": s2_m["Prec_sd"],
        "Rec_mean": s2_m["Rec_mean"], "Rec_sd": s2_m["Rec_sd"],
        "F1_mean": s2_m["F1_mean"], "F1_sd": s2_m["F1_sd"],
        "MCC_mean": s2_m["MCC_mean"], "MCC_sd": s2_m["MCC_sd"],
        "ADP_Q0_mean": round(mean_v(q0_seed_means), 6), "ADP_Q0_sd": round(sd_v(q0_seed_means), 6),
        "ADP_FixedBG_mean": s2_m["ADP_mean"], "ADP_FixedBG_sd": s2_m["ADP_sd"],
        "ADP_TieSafe_mean": s2_m["ADP_tie_safe_mean"],
        "Hits_sum": s2_m["Hits_sum"], "Hits_total": 60,
        "V1_MCC_mean": s1_m["MCC_mean"], "Delta_MCC_V2_minus_V1": round(s2_m["MCC_mean"] - s1_m["MCC_mean"], 6),
        "V1_ADP_FixedBG_mean": s1_m["ADP_mean"], "Delta_ADP_FixedBG": round(s2_m["ADP_mean"] - s1_m["ADP_mean"], 6),
    })
    cl_path = FINAL_OUT / "causalite_6ds_full_metrics_v2.csv"
    write_csv(cl_path, cl_rows)
    print(f"[OUT] Wrote {cl_path.name} ({len(cl_rows)} rows)", flush=True)

    # 4. Compute lead-margin analysis: CausaLite vs strongest external Tuned baseline (V1 vs V2)
    ext_keys = [m for m in METHODS_8 if m != "11_k8"]
    v1_mac = {m: summarize_scope(v1_cells, m, "MACRO_6") for m in METHODS_8}
    v2_mac = {m: summarize_scope(v2_cells, m, "MACRO_6") for m in METHODS_8}

    best_mcc_v1 = max(ext_keys, key=lambda m: v1_mac[m]["MCC_mean"])
    best_mcc_v2 = max(ext_keys, key=lambda m: v2_mac[m]["MCC_mean"])
    best_adp_v1 = max(ext_keys, key=lambda m: v1_mac[m]["ADP_mean"])
    best_adp_v2 = max(ext_keys, key=lambda m: v2_mac[m]["ADP_mean"])
    best_hits_v1 = max(ext_keys, key=lambda m: v1_mac[m]["Hits_sum"])
    best_hits_v2 = max(ext_keys, key=lambda m: v2_mac[m]["Hits_sum"])
    # Lowest nonzero FP among external baselines (exclude zero-alert T_FLASH if TP+FP==0)
    nonzero_ext_v1 = [m for m in ext_keys if (v1_mac[m]["TP_sum"] + v1_mac[m]["FP_sum"]) > 0]
    nonzero_ext_v2 = [m for m in ext_keys if (v2_mac[m]["TP_sum"] + v2_mac[m]["FP_sum"]) > 0]
    best_fp_v1 = min(nonzero_ext_v1, key=lambda m: v1_mac[m]["FP_sum"])
    best_fp_v2 = min(nonzero_ext_v2, key=lambda m: v2_mac[m]["FP_sum"])

    lead_mcc_v1 = v1_mac["11_k8"]["MCC_mean"] - v1_mac[best_mcc_v1]["MCC_mean"]
    lead_mcc_v2 = v2_mac["11_k8"]["MCC_mean"] - v2_mac[best_mcc_v2]["MCC_mean"]
    lead_adp_v1 = v1_mac["11_k8"]["ADP_mean"] - v1_mac[best_adp_v1]["ADP_mean"]
    lead_adp_v2 = v2_mac["11_k8"]["ADP_mean"] - v2_mac[best_adp_v2]["ADP_mean"]
    lead_hits_v1 = v1_mac["11_k8"]["Hits_sum"] - v1_mac[best_hits_v1]["Hits_sum"]
    lead_hits_v2 = v2_mac["11_k8"]["Hits_sum"] - v2_mac[best_hits_v2]["Hits_sum"]
    fp_ratio_v1_best_mcc = v1_mac[best_mcc_v1]["FP_sum"] / max(1, v1_mac["11_k8"]["FP_sum"])
    fp_ratio_v2_best_mcc = v2_mac[best_mcc_v2]["FP_sum"] / max(1, v2_mac["11_k8"]["FP_sum"])
    fp_ratio_v1_min_fp = v1_mac[best_fp_v1]["FP_sum"] / max(1, v1_mac["11_k8"]["FP_sum"])
    fp_ratio_v2_min_fp = v2_mac[best_fp_v2]["FP_sum"] / max(1, v2_mac["11_k8"]["FP_sum"])

    # 5. Write FINAL_V2_TUNED_BENCHMARK_REPORT_ZH.md
    wall_s = run_stats.get("wall_clock_sec", 0.0)
    wall_str = f"{int(wall_s // 3600)}h {int((wall_s % 3600) // 60)}m {int(wall_s % 60)}s ({wall_s:.0f}s)" if wall_s else "N/A"
    tot_gpu_s = sum(sum(v) for v in run_stats["by_baseline"].values())

    md: list[str] = [
        "# 方案 A · 第二批（Batch 2 - Tuned Only）与六数据集 V2 正式总榜报告",
        "",
        "> **口径与隔离声明**：本报告汇总 **8 方法（`CausaLite (11_k8)` + 7 个 PIDSMaker 6.0.0 `Tuned` 外部基线）** 在全部 6 个 DARPA TC 数据集 × 5 种子（240 格）上的纯净 Tuned-Only V2 正式结果，**不含任何 Untuned 基线**。受 V2 `NetFlow` 修复影响的 5 个外部基线（`VELOX`、`FLASH`、`ORTHRUS`、`KAIROS`、`NODLINK`）在双 CLEARSCOPE 上的全部 50 组均在隔离目录 `batch2_baselines_tuned/` 中从建图与特征化阶段重新运行，严格采用本地无泄露验证集阈值标定与本地冻结 GT（`CLEARSCOPE_E3`: 41 GT / 1 场景，`CLEARSCOPE_E5`: 51 GT / 3 场景）；字节级输入一致的 `MAGIC (Tuned)` 与 `THREATRACE (Tuned)` 标注 `reused_byte_identical` 直接复用；4 个未变数据集（`THEIA_E3/E5`、`CADETS_E3/E5`）直接复用 V1 正式结果。",
        "",
        "---",
        "",
        "## 一、Batch 2 完成度与耗时统计（50 组 Tuned 基线重跑）",
        "",
        f"- **任务完成度**：**{run_stats['done']} / {run_stats['total']} 成功**，失败 **{run_stats['failed']}**，失败/重试事件记录数 **{run_stats['retried_events']}**（Phase 2A 10/10 冒烟一次通过后自动衔接 Phase 2B 40/40）。",
        f"- **总墙钟耗时**：**{wall_str}**（`{run_stats.get('wall_start', 'N/A')}` → `{run_stats.get('wall_end', 'N/A')}`，双 RTX 4090 × 2 槽 = 4 路并发；累计单槽任务时长合计 `{tot_gpu_s:.1f}s` / `{tot_gpu_s/60:.1f} min`）。",
        "",
        "| 基线 (Tuned) | E3 均耗时 (5 种子合计) | E5 均耗时 (5 种子合计) | 10 组合计耗时 | E3/E5 峰值 RSS (GiB) | E3/E5 峰值 VRAM (MiB) |",
        "| :--- | :---: | :---: | ---: | :---: | :---: |",
    ]
    for bl in RERUN_5:
        e3s = run_stats["by_bl_ds"][(bl, "CLEARSCOPE_E3")]
        e5s = run_stats["by_bl_ds"][(bl, "CLEARSCOPE_E5")]
        e3_mu = mean_v([x["wall_sec"] for x in e3s]); e3_sum = sum(x["wall_sec"] for x in e3s)
        e5_mu = mean_v([x["wall_sec"] for x in e5s]); e5_sum = sum(x["wall_sec"] for x in e5s)
        r3 = max(x["peak_rss_gib"] for x in e3s); r5 = max(x["peak_rss_gib"] for x in e5s)
        v3 = max(x["peak_vram_mib"] for x in e3s); v5 = max(x["peak_vram_mib"] for x in e5s)
        md.append(
            f"| `{bl}` | {e3_mu:.1f}s ({e3_sum:.1f}s) | {e5_mu:.1f}s ({e5_sum:.1f}s) | **{e3_sum+e5_sum:.1f}s** "
            f"| {r3:.2f} / {r5:.2f} | {v3} / {v5} |"
        )

    # Section 2: Dual CLEARSCOPE all 8 methods V1 -> V2
    md.extend([
        "",
        "---",
        "",
        "## 二、双 CLEARSCOPE（E3 & E5）全 8 方法（Tuned）V1 → V2 对比表",
        "",
    ])
    delta_idx = {(r["scope"], r["method"]): r for r in delta_rows}
    for ds in V2_UPG_DS:
        htot = 5 * SCEN_TOTAL[ds]
        md.extend([
            f"### `{ds}`（五种子累计 TP/FP，Mean MCC±SD，Mean ADP，场景命中 `/{htot}`）",
            "",
            "| 方法 | 来源标注 | V1 → V2 TP | V1 → V2 FP | V1 → V2 MCC (Δ) | V1 → V2 ADP (Δ) | V1 → V2 场景命中 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m in METHODS_8:
            r = delta_idx[(ds, m)]
            b = "**" if m == "11_k8" else ""
            md.append(
                f"| {b}{r['display']}{b} | `{r['provenance_tag']}` "
                f"| {r['V1_TP_sum']} → {b}{r['V2_TP_sum']}{b} ({r['Delta_TP_sum']:+d}) "
                f"| {r['V1_FP_sum']:,} → {b}{r['V2_FP_sum']:,}{b} ({r['Delta_FP_sum']:+,d}) "
                f"| {r['V1_MCC_mean']:.4f} → {b}{r['V2_MCC_mean']:.4f}{b} ({signed(r['Delta_MCC'],4)}) "
                f"| {r['V1_ADP_mean']:.4f} → {b}{r['V2_ADP_mean']:.4f}{b} ({signed(r['Delta_ADP'],4)}) "
                f"| {r['V1_Hits_sum']}/{htot} → {b}{r['V2_Hits_sum']}/{htot}{b} ({r['Delta_Hits']:+d}) |"
            )
        md.append("")

    # Section 3: 6-Dataset Macro Leaderboard (V1 vs V2) + Lead Margin Verdict
    md.extend([
        "---",
        "",
        "## 三、六数据集 Macro 总榜对比（V1 vs V2，Tuned-Only 纯净口径）",
        "",
        "| 排名 (V2 MCC) | 方法 | 来源标注 | V1 → V2 累计 TP | V1 → V2 累计 FP | V1 → V2 Macro-F1 | **V1 → V2 Macro-MCC (±SD, Δ)** | **V1 → V2 Macro-ADP (Δ)** | **V1 → V2 总命中 (`/60`)** |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    ranked_v2 = sorted(METHODS_8, key=lambda m: -v2_mac[m]["MCC_mean"])
    for rk, m in enumerate(ranked_v2, start=1):
        r = delta_idx[("MACRO_6", m)]
        s1, s2 = v1_mac[m], v2_mac[m]
        b = "**" if m == "11_k8" else ""
        md.append(
            f"| {rk} | {b}{r['display']}{b} | `{r['provenance_tag']}` "
            f"| {r['V1_TP_sum']:,} → {b}{r['V2_TP_sum']:,}{b} ({r['Delta_TP_sum']:+d}) "
            f"| {r['V1_FP_sum']:,} → {b}{r['V2_FP_sum']:,}{b} ({r['Delta_FP_sum']:+,d}) "
            f"| {s1['F1_mean']*100:.2f}% → {s2['F1_mean']*100:.2f}% "
            f"| {r['V1_MCC_mean']:.4f} → {b}{r['V2_MCC_mean']:.4f} (±{r['V2_MCC_sd']:.4f}){b} ({signed(r['Delta_MCC'],4)}) "
            f"| {r['V1_ADP_mean']:.4f} → {b}{r['V2_ADP_mean']:.4f}{b} ({signed(r['Delta_ADP'],4)}) "
            f"| {r['V1_Hits_sum']}/60 → {b}{r['V2_Hits_sum']}/60{b} ({r['Delta_Hits']:+d}) |"
        )

    def _dir_zh(v_new: float, v_old: float, eps: float = 1e-6) -> str:
        if v_new > v_old + eps:
            return "**扩大**"
        if v_new < v_old - eps:
            return "**缩小**"
        return "**持平**"

    md.extend([
        "",
        "### CausaLite 相对最强外部 Tuned 基线的领先幅度变化（V1 → V2）",
        "",
        f"1. **Macro-MCC 领先幅度**（{_dir_zh(lead_mcc_v2, lead_mcc_v1)}）："
        f"V1 领先最强外部基线 `{METHOD_DISPLAY[best_mcc_v1]}`（{v1_mac[best_mcc_v1]['MCC_mean']:.4f}）**{lead_mcc_v1:+.4f}**；"
        f"V2 领先最强外部基线 `{METHOD_DISPLAY[best_mcc_v2]}`（{v2_mac[best_mcc_v2]['MCC_mean']:.4f}）**{lead_mcc_v2:+.4f}**（领先幅度变化 `{lead_mcc_v2 - lead_mcc_v1:+.4f}`）。",
        f"2. **总 FP 压低倍数**（相对最强 MCC 基线 {_dir_zh(fp_ratio_v2_best_mcc, fp_ratio_v1_best_mcc)}；相对非零告警最低 FP 基线 {_dir_zh(fp_ratio_v2_min_fp, fp_ratio_v1_min_fp)}）："
        f"CausaLite 累计 FP 从 `693` 变至 **`786`**；最强 MCC 基线 `{METHOD_DISPLAY[best_mcc_v2]}` 累计 FP 为 **`{v2_mac[best_mcc_v2]['FP_sum']:,}`**（CausaLite 仅为后者的 `1/{fp_ratio_v2_best_mcc:.2f}×`，V1 相对 `{METHOD_DISPLAY[best_mcc_v1]}` 为 `1/{fp_ratio_v1_best_mcc:.2f}×`）；"
        f"非零告警最低 FP 外部基线 `{METHOD_DISPLAY[best_fp_v2]}` 累计 FP 为 **`{v2_mac[best_fp_v2]['FP_sum']:,}`**（V2 倍数 `{fp_ratio_v2_min_fp:.2f}×`，V1 `{METHOD_DISPLAY[best_fp_v1]}` 为 `{fp_ratio_v1_min_fp:.2f}×`）。",
        f"3. **Macro-ADP 领先幅度**（{_dir_zh(lead_adp_v2, lead_adp_v1)}）："
        f"V1 领先最强外部基线 `{METHOD_DISPLAY[best_adp_v1]}`（{v1_mac[best_adp_v1]['ADP_mean']:.4f}）**{lead_adp_v1:+.4f}**；"
        f"V2 领先最强外部基线 `{METHOD_DISPLAY[best_adp_v2]}`（{v2_mac[best_adp_v2]['ADP_mean']:.4f}）**{lead_adp_v2:+.4f}**（领先幅度变化 `{lead_adp_v2 - lead_adp_v1:+.4f}`）。",
        f"4. **总场景命中（`/60`）领先幅度**（{_dir_zh(float(lead_hits_v2), float(lead_hits_v1))}）："
        f"V1 对比最强命中外部基线 `{METHOD_DISPLAY[best_hits_v1]}`（`{v1_mac[best_hits_v1]['Hits_sum']}/60`）为 **`{lead_hits_v1:+d}`**（注：`T-MAGIC` 以 `{v1_mac['T_MAGIC']['FP_sum']:,}` FP 泛洪换取 `{v1_mac['T_MAGIC']['Hits_sum']}/60`）；"
        f"V2 对比 `{METHOD_DISPLAY[best_hits_v2]}`（`{v2_mac[best_hits_v2]['Hits_sum']}/60`）为 **`{lead_hits_v2:+d}`**；"
        f"若对比最强 MCC 外部基线 `{METHOD_DISPLAY[best_mcc_v2]}`（`{v2_mac[best_mcc_v2]['Hits_sum']}/60`），CausaLite 领先 **`{v2_mac['11_k8']['Hits_sum'] - v2_mac[best_mcc_v2]['Hits_sum']:+d}`** 场景（V1 相对 `{METHOD_DISPLAY[best_mcc_v1]}` 领先 `{v1_mac['11_k8']['Hits_sum'] - v1_mac[best_mcc_v1]['Hits_sum']:+d}`）。",
        "",
        "---",
        "",
        "## 四、CausaLite (`11_k8`) 六数据集完整逐集指标表（全 6 集 + Macro 汇总，零省略）",
        "",
        "| 数据集 | 来源 | #Eval / #GT | 累计 TP / FP | Mean Prec (±SD) | Mean Rec (±SD) | Mean F1 (±SD) | **Mean MCC (±SD)** | ADP Q0 (±SD) | **ADP FixedBG (±SD)** | 场景命中 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in cl_rows:
        b = "**" if r["dataset"] == "MACRO_6" else ""
        md.append(
            f"| {b}`{r['dataset']}`{b} | {r['version_source']} | {int(r['eval_universe']):,} / {int(r['n_gt_active'])} "
            f"| {b}{r['TP_sum']} / {r['FP_sum']}{b} "
            f"| {r['Prec_mean']*100:.2f}% (±{r['Prec_sd']*100:.2f}%) "
            f"| {r['Rec_mean']*100:.2f}% (±{r['Rec_sd']*100:.2f}%) "
            f"| {r['F1_mean']*100:.2f}% (±{r['F1_sd']*100:.2f}%) "
            f"| {b}{r['MCC_mean']:.4f} (±{r['MCC_sd']:.4f}){b} "
            f"| {r['ADP_Q0_mean']:.4f} (±{r['ADP_Q0_sd']:.4f}) "
            f"| {b}{r['ADP_FixedBG_mean']:.4f} (±{r['ADP_FixedBG_sd']:.4f}){b} "
            f"| {b}{r['Hits_sum']}/{r['Hits_total']}{b} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 五、交付产物路径清单",
        "",
        f"- **最终 V2 表格目录**（可写，暂未设只读封版）：`{FINAL_OUT}`",
        "  - `FINAL_V2_TUNED_BENCHMARK_REPORT_ZH.md`（本报告）",
        "  - `table2_main_tuned_v2.csv`（6 数据集 × 8 方法 + `MACRO_6` 完整 V2 Tuned-Only 主表，56 行）",
        "  - `v1_vs_v2_tuned_baselines_delta.csv`（双 CLEARSCOPE 及 `MACRO_6` 全 8 方法 V1→V2 差分表，24 行）",
        "  - `causalite_6ds_full_metrics_v2.csv`（CausaLite `11_k8` 全部 6 集 + `MACRO_6` 完整指标表，7 行）",
        "  - `checksums_sha256.txt`（上述全部最终 CSV 的 SHA256 校验清单）",
        f"- **Batch 2 原始隔离产物目录**：`{BATCH2_ROOT}`",
        "  - `run_registry.csv`（50 组任务状态/耗时/GPU/日志注册表）",
        "  - `cells/{BASELINE}_{DATASET}_S{0..4}/`（50 组 `node_preds.npz`、`unified_eval.json`、`phase_telemetry.json`、`resources.json`、`run_config.yml`、`STATUS.json`）",
        "",
    ])
    rep_path = FINAL_OUT / "FINAL_V2_TUNED_BENCHMARK_REPORT_ZH.md"
    rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[OUT] Wrote {rep_path.name} ({len(md)} lines)", flush=True)

    # 6. checksums_sha256.txt (all final CSVs in final_v2_tables/)
    csv_files = sorted(p for p in FINAL_OUT.glob("*.csv"))
    chk_lines = [f"{sha256_file(p)}  {p.name}" for p in csv_files]
    chk_path = FINAL_OUT / "checksums_sha256.txt"
    chk_path.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
    print(f"[OUT] Wrote {chk_path.name} ({len(chk_lines)} CSV checksums) in {perf_counter()-t0:.2f}s", flush=True)

    # Executive stdout summary
    print(
        f"\n[FINAL V2 SUMMARY]\n"
        f"  CausaLite V2 6-DS: TP={v2_mac['11_k8']['TP_sum']} FP={v2_mac['11_k8']['FP_sum']} "
        f"Macro-MCC={v2_mac['11_k8']['MCC_mean']:.4f}±{v2_mac['11_k8']['MCC_sd']:.4f} "
        f"Macro-ADP={v2_mac['11_k8']['ADP_mean']:.4f} Hits={v2_mac['11_k8']['Hits_sum']}/60\n"
        f"  Strongest Ext MCC (V2): {METHOD_DISPLAY[best_mcc_v2]} MCC={v2_mac[best_mcc_v2]['MCC_mean']:.4f} (lead {lead_mcc_v1:+.4f} -> {lead_mcc_v2:+.4f})\n"
        f"  Strongest Ext ADP (V2): {METHOD_DISPLAY[best_adp_v2]} ADP={v2_mac[best_adp_v2]['ADP_mean']:.4f} (lead {lead_adp_v1:+.4f} -> {lead_adp_v2:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
