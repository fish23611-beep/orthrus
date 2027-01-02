#!/usr/bin/env python3
"""Stage 2 Compiler:
  1. Merges per-dataset root shards into `$D/inputs/unified_alert_roots.parquet` + index
  2. Runs `review_tc6.py` on Paper 1 main manifest (`$D/review/out/`) & internal MSTC manifest (`$D/review/out_internal/`)
  3. Runs mandatory `check_k50.py --curves $D/review/out/curves.csv --track queue_offline --method 11_k8`
  4. Compiles ALL Stage 2 tables:
     - `tables/p1_macro_table.{csv,tex}` (Table 1: 16 Paper 1 methods ONLY, ZERO MSTC)
     - `tables/p1_pooled_table.{csv,tex}` (Table 2: 16 Paper 1 methods ONLY, ZERO MSTC)
     - `tables/p1_per_dataset.csv`
     - `tables/p1_scenario_matrix.csv`
     - `tables/p1_internal_mstc.csv` (Internal-only MSTC Main/LowFP vs 11_k8/Base-C)
     - `tables/p1_inspection_cost.{csv,tex}` (+ `tables/seed_cost.csv`, `tables/pair_cost.csv`)
     - `tables/p1_ranking_full.{csv,tex}`
     - `tables/p1_ablation.{csv,tex}` (12-row complete ablation + step deltas + 2x2 FP interaction)
     - `tables/collateral_fp_audit.csv` (Zero-rerun U2 -> 11_k8 net -340 FP decomposition)
  5. Writes Stage 2 fast report `$W/P1_FAST_ZH.md`!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import duckdb
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import p1_common as pc  # noqa: E402

PY = sys.executable
FULL_ROOTS_CUTOFF = 1000


def _tex_esc(s: str) -> str:
    return s.replace("\\", "\\textbackslash ").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_pm_pct(mu: float, sd: float, dec: int = 2) -> str:
    return f"{mu*100:.{dec}f}% ± {sd*100:.{dec}f}%"


def _fmt_pm_pct_tex(mu: float, sd: float, dec: int = 2) -> str:
    return f"${mu*100:.{dec}f} \\pm {sd*100:.{dec}f}$"


def _fmt_pm(mu: float, sd: float, dec: int = 4) -> str:
    return f"{mu:.{dec}f} ± {sd:.{dec}f}"


def _fmt_pm_tex(mu: float, sd: float, dec: int = 4) -> str:
    return f"${mu:.{dec}f} \\pm {sd:.{dec}f}$"


def _merge_unified_roots_parquet() -> dict[str, Any]:
    """Merge per-dataset root shards + any cbg_abl full roots (if missed during extract) into
    `$D/inputs/unified_alert_roots.parquet` and `$D/inputs/unified_alert_roots_index.{parquet,csv}`."""
    shards_dir = pc.D_INPUTS / "shards"
    idx_rows: list[dict[str, Any]] = []
    have_keys: set[tuple[str, int, str, str]] = set()
    for ds in pc.ALL_DATASETS:
        for r in pc.read_csv(shards_dir / f"index_{ds}.csv"):
            idx_rows.append(r)
            have_keys.add((r["dataset"], int(r["seed"]), r["method"], r["track"]))

    # Ensure Base-C full_native/full_combo & 11_k8 full_combo are included even if cbg finished after extract!
    extra_rows: list[tuple] = []
    for ds in pc.ALL_DATASETS:
        tr = pc.load_canonical_truth(ds)
        n_univ = int(tr["eval_universe"])
        for sd in pc.SEEDS:
            cbg_p = pc.D_CACHE / f"cbg_abl_{ds}_s{sd}.json"
            if not cbg_p.exists():
                continue
            cbg = json.loads(cbg_p.read_text(encoding="utf-8"))
            for rlist, m_n, trk, okind in (
                (cbg["roots_c_full"], "Base-C", "full_native", "c_score_desc"),
                (cbg["roots_c_combo"], "Base-C", "full_combo", "c_score_desc"),
                (cbg["roots_k11_combo"], "11_k8", "full_combo", "fixed_c_bg_11k8_promoted_desc"),
            ):
                if (ds, sd, m_n, trk) in have_keys:
                    continue
                for r in rlist:
                    extra_rows.append((
                        r["dataset"], int(r["seed"]), r["method"], r["track"],
                        r["entity_key"], r["entity_type"], int(r["available_time"]),
                        int(r["rank"]), int(r["tie_block"]), okind, int(r["cutoff"]),
                    ))
                idx_rows.append({
                    "dataset": ds, "seed": sd, "method": m_n, "track": trk,
                    "queue_len": n_univ, "is_empty": 0,
                    "eval_universe": n_univ, "cutoff": FULL_ROOTS_CUTOFF, "order_kind": okind,
                })
                have_keys.add((ds, sd, m_n, trk))

    extra_pq = shards_dir / "roots_extra_cbg.parquet"
    if extra_rows:
        tmp_csv = shards_dir / "roots_extra_cbg.tmp.csv"
        cols = ["dataset", "seed", "method", "track", "entity_key", "entity_type", "available_time", "rank", "tie_block", "order_kind", "cutoff"]
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(cols); w.writerows(extra_rows)
        con = duckdb.connect()
        con.execute(f"""
            COPY (
                SELECT CAST(dataset AS VARCHAR) AS dataset, CAST(seed AS INTEGER) AS seed,
                       CAST(method AS VARCHAR) AS method, CAST(track AS VARCHAR) AS track,
                       CAST(entity_key AS VARCHAR) AS entity_key, CAST(entity_type AS VARCHAR) AS entity_type,
                       CAST(available_time AS BIGINT) AS available_time, CAST(rank AS INTEGER) AS rank,
                       CAST(tie_block AS INTEGER) AS tie_block, CAST(order_kind AS VARCHAR) AS order_kind,
                       CAST(cutoff AS INTEGER) AS cutoff
                FROM read_csv('{tmp_csv}', header=true)
            ) TO '{extra_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        con.close()
        tmp_csv.unlink(missing_ok=True)
    elif extra_pq.exists():
        extra_pq.unlink()

    out_pq = pc.D_INPUTS / "unified_alert_roots.parquet"
    tmp_pq = out_pq.with_suffix(".tmp.parquet")
    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT * FROM read_parquet('{shards_dir}/roots_*.parquet')
            ORDER BY method, track, dataset, seed, rank
        ) TO '{tmp_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n_tot = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{tmp_pq}')").fetchone()[0])
    tracks = [r[0] for r in con.execute(f"SELECT DISTINCT track FROM read_parquet('{tmp_pq}') ORDER BY track").fetchall()]
    methods = [r[0] for r in con.execute(f"SELECT DISTINCT method FROM read_parquet('{tmp_pq}') ORDER BY method").fetchall()]
    os.replace(tmp_pq, out_pq)

    idx_csv = pc.D_INPUTS / "unified_alert_roots_index.csv"
    idx_pq = pc.D_INPUTS / "unified_alert_roots_index.parquet"
    idx_rows.sort(key=lambda r: (r["method"], r["track"], r["dataset"], int(r["seed"])))
    pc.write_csv(idx_csv, idx_rows)
    con.execute(f"COPY (SELECT * FROM read_csv('{idx_csv}', header=true)) TO '{idx_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.close()
    assert not any(m.startswith("MSTC") for m in methods), f"Internal MSTC leaked into unified_alert_roots.parquet: {methods}"
    return {
        "parquet_path": str(out_pq), "index_csv": str(idx_csv), "index_parquet": str(idx_pq),
        "n_rows": n_tot, "n_index_rows": len(idx_rows), "tracks": tracks, "n_methods": len(methods),
    }


def _run_review_tc6_and_check_k50() -> tuple[str, dict[str, Any]]:
    # 1. Build Paper 1 main manifest (strictly 16 Paper 1 methods, ZERO internal MSTC!)
    main_mf_rows = []
    for m in pc.PAPER_METHODS_16:
        tracks = ["queue_offline"]
        if m in ("11_k8", "Base-C"):
            tracks.append("queue_online")
        if m != "11_k8":
            tracks.append("full_native")
        tracks.append("full_combo")
        for trk in tracks:
            for ds in pc.ALL_DATASETS:
                for sd in pc.SEEDS:
                    rel_p = f"cells/{trk}/{m}/{ds}_S{sd}.json"
                    assert (pc.D_REVIEW / rel_p).exists(), f"Missing review json: {pc.D_REVIEW / rel_p}"
                    main_mf_rows.append({"method": m, "track": trk, "dataset": ds, "seed": sd, "path": rel_p})

    main_mf_p = pc.D_REVIEW / "manifest_main.csv"
    pc.write_csv(main_mf_p, main_mf_rows)
    out_main = pc.D_REVIEW / "out"
    subprocess.run([PY, str(pc.CODE_DIR / "review_tc6.py"), str(main_mf_p), str(out_main)], check=True)

    # 2. Hard cross-check via embedded check_k50.py!
    chk_out = subprocess.check_output(
        [PY, str(pc.CODE_DIR / "check_k50.py"), "--curves", str(out_main / "curves.csv"), "--track", "queue_offline", "--method", "11_k8"],
        text=True,
    )
    print("=== CHECK_K50 CROSS-CHECK PASS ===\n" + chk_out, flush=True)

    # Copy seed_cost.csv & pair_cost.csv into $W/tables/ for direct thesis access
    shutil.copy2(out_main / "seed_cost.csv", pc.TABLES_DIR / "seed_cost.csv")
    shutil.copy2(out_main / "pair_cost.csv", pc.TABLES_DIR / "pair_cost.csv")

    # 3. Internal MSTC review manifest (strictly isolated in out_internal/)
    int_mf_rows = []
    for m, sub in (("11_k8", "cells"), ("Base-C", "cells"), ("MSTC_Main", "cells_internal"), ("MSTC_LowFP", "cells_internal")):
        for trk in ("queue_offline", "queue_online"):
            for ds in pc.ALL_DATASETS:
                for sd in pc.SEEDS:
                    rel_p = f"{sub}/{trk}/{m}/{ds}_S{sd}.json"
                    assert (pc.D_REVIEW / rel_p).exists(), f"Missing internal review json: {pc.D_REVIEW / rel_p}"
                    int_mf_rows.append({"method": m, "track": trk, "dataset": ds, "seed": sd, "path": rel_p})
    int_mf_p = pc.D_REVIEW / "manifest_internal_mstc.csv"
    pc.write_csv(int_mf_p, int_mf_rows)
    out_int = pc.D_REVIEW / "out_internal"
    subprocess.run([PY, str(pc.CODE_DIR / "review_tc6.py"), str(int_mf_p), str(out_int)], check=True)
    return chk_out.strip(), {"main_cells": len(main_mf_rows), "internal_cells": len(int_mf_rows)}


def _compile_operating_point_tables(all_cells: list[dict[str, Any]], all_lat: list[dict[str, Any]]) -> dict[str, Any]:
    by_m = defaultdict(list)
    by_md = defaultdict(list)
    by_ms = defaultdict(list)
    for r in all_cells:
        by_m[r["method"]].append(r)
        by_md[(r["method"], r["dataset"])].append(r)
        by_ms[(r["method"], int(r["seed"]))].append(r)

    # Verify Table 1 & Table 2 strictly exclude internal MSTC!
    macro_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    per_ds_rows: list[dict[str, Any]] = []
    scen_matrix_rows: list[dict[str, Any]] = []

    # Canonical 12 scenario order
    sc12_order: list[tuple[str, str]] = []
    for ds in pc.ALL_DATASETS:
        tr = pc.load_canonical_truth(ds)
        for sn in tr["scen_names"]:
            sc12_order.append((ds, sn))

    for m in pc.PAPER_METHODS_16:
        rs = by_m[m]
        assert len(rs) == 30, f"{m}: expected 30 cells, got {len(rs)}"
        # Per-seed 6-dataset macro (exact protocol: same-seed 6-ds mean -> 5-seed mean +- sample SD!)
        seed_p = [pc.mean_val([float(x["Precision"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_r = [pc.mean_val([float(x["Recall"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_f1 = [pc.mean_val([float(x["F1"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_mcc = [pc.mean_val([float(x["MCC"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        # Non-empty cells Precision sensitivity
        ne_cells = [float(x["Precision"]) for x in rs if int(x["n_alerts"]) > 0]
        p_nonempty_mean = pc.mean_val(ne_cells) if ne_cells else 0.0
        # Hits/60, Subject-Hits/60, Exclusive-GT Hits/60
        hits60 = sum(int(x["n_scenarios_detected"]) for x in rs)
        subj_hits60 = sum(int(x["n_scenarios_subj"]) for x in rs)
        excl_hits60 = sum(int(x["n_scenarios_excl"]) for x in rs)
        seed_hits = [sum(int(x["n_scenarios_detected"]) for x in by_ms[(m, sd)]) for sd in pc.SEEDS]
        # PM6 CADETS_E3 68/72 sensitivity
        c3_rs = by_md[(m, "CADETS_E3")]
        c68_f1_mu = pc.mean_val([float(x["c68_F1"]) for x in c3_rs])
        c68_mcc_mu = pc.mean_val([float(x["c68_MCC"]) for x in c3_rs])
        c68_hits = sum(int(x["c68_scenes"]) for x in c3_rs)
        c72_f1_mu = pc.mean_val([float(x["F1"]) for x in c3_rs])
        c72_mcc_mu = pc.mean_val([float(x["MCC"]) for x in c3_rs])
        # Macro with CADETS_E3 swapped to 68/72
        seed_f1_68 = [
            pc.mean_val([float(x["c68_F1"] if x["dataset"] == "CADETS_E3" else x["F1"]) for x in by_ms[(m, sd)]])
            for sd in pc.SEEDS
        ]
        seed_mcc_68 = [
            pc.mean_val([float(x["c68_MCC"] if x["dataset"] == "CADETS_E3" else x["MCC"]) for x in by_ms[(m, sd)]])
            for sd in pc.SEEDS
        ]

        macro_rows.append({
            "method": m, "display": pc.METHOD_DISPLAY[m], "group": rs[0]["group"],
            "Macro_P_mean": round(pc.mean_val(seed_p), 6), "Macro_P_sd": round(pc.sd_val(seed_p), 6),
            "Macro_R_mean": round(pc.mean_val(seed_r), 6), "Macro_R_sd": round(pc.sd_val(seed_r), 6),
            "Macro_F1_mean": round(pc.mean_val(seed_f1), 6), "Macro_F1_sd": round(pc.sd_val(seed_f1), 6),
            "Macro_MCC_mean": round(pc.mean_val(seed_mcc), 6), "Macro_MCC_sd": round(pc.sd_val(seed_mcc), 6),
            "NonEmpty_Cells": len(ne_cells), "NonEmpty_P_mean": round(p_nonempty_mean, 6),
            "Hits_60": hits60, "Hits_per_seed_mean": round(pc.mean_val(seed_hits), 4), "Hits_per_seed_sd": round(pc.sd_val(seed_hits), 4),
            "Subject_Hits_60": subj_hits60, "ExclGT_Hits_60": excl_hits60,
            "CADETS_E3_72_F1": round(c72_f1_mu, 6), "CADETS_E3_68_F1": round(c68_f1_mu, 6),
            "CADETS_E3_72_MCC": round(c72_mcc_mu, 6), "CADETS_E3_68_MCC": round(c68_mcc_mu, 6),
            "CADETS_E3_68_Hits15": c68_hits,
            "Macro_F1_c68": round(pc.mean_val(seed_f1_68), 6), "Macro_MCC_c68": round(pc.mean_val(seed_mcc_68), 6),
        })

        # Table 2: Pooled 30-cell + workload burden
        tp30 = sum(int(x["TP"]) for x in rs); fp30 = sum(int(x["FP"]) for x in rs)
        fn30 = sum(int(x["FN"]) for x in rs); tn30 = sum(int(x["TN"]) for x in rs)
        n30 = tp30 + fp30 + fn30 + tn30
        p30 = tp30 + fn30
        pp = tp30 / float(tp30 + fp30) if (tp30 + fp30) > 0 else 0.0
        pr = tp30 / float(p30) if p30 > 0 else 0.0
        pf1 = 2.0 * pp * pr / (pp + pr) if (pp + pr) > 0 else 0.0
        pmcc = pc.scalar_mcc(tp30, fp30, n30, p30)
        tot_al = tp30 + fp30
        empty_c = sum(int(x["is_empty"]) for x in rs)
        pooled_rows.append({
            "method": m, "display": pc.METHOD_DISPLAY[m], "group": rs[0]["group"],
            "Pooled_TP": tp30, "Pooled_FP": fp30, "Pooled_Alerts": tot_al,
            "Pooled_P": round(pp, 6), "Pooled_R": round(pr, 6),
            "Pooled_F1": round(pf1, 6), "Pooled_MCC": round(pmcc, 6),
            "Mean_Alerts_per_cell": round(tot_al / 30.0, 2),
            "Empty_Cells_of_30": empty_c,
            "Hits_60": hits60,
            "Subject_SC_rate": round(subj_hits60 / 60.0, 6),
            "Subject_Hits_60": subj_hits60,
            "Alerts_per_Hit": round(tot_al / float(hits60), 2) if hits60 > 0 else "",
            "FP_per_Hit": round(fp30 / float(hits60), 2) if hits60 > 0 else "",
            "TP_per_Hit": round(tp30 / float(hits60), 2) if hits60 > 0 else "",
        })

        # Per-dataset rows
        for ds in pc.ALL_DATASETS:
            drs = sorted(by_md[(m, ds)], key=lambda x: int(x["seed"]))
            d_tp = sum(int(x["TP"]) for x in drs); d_fp = sum(int(x["FP"]) for x in drs)
            d_al = [float(x["n_alerts"]) for x in drs]
            per_ds_rows.append({
                "method": m, "display": pc.METHOD_DISPLAY[m], "group": rs[0]["group"], "dataset": ds,
                "TP_sum": d_tp, "FP_sum": d_fp,
                "TP_mean": round(pc.mean_val([float(x["TP"]) for x in drs]), 2), "TP_sd": round(pc.sd_val([float(x["TP"]) for x in drs]), 2),
                "FP_mean": round(pc.mean_val([float(x["FP"]) for x in drs]), 2), "FP_sd": round(pc.sd_val([float(x["FP"]) for x in drs]), 2),
                "Mean_Alerts": round(pc.mean_val(d_al), 2), "Alerts_sd": round(pc.sd_val(d_al), 2),
                "Empty_of_5": sum(int(x["is_empty"]) for x in drs),
                "P_mean": round(pc.mean_val([float(x["Precision"]) for x in drs]), 6), "P_sd": round(pc.sd_val([float(x["Precision"]) for x in drs]), 6),
                "R_mean": round(pc.mean_val([float(x["Recall"]) for x in drs]), 6), "R_sd": round(pc.sd_val([float(x["Recall"]) for x in drs]), 6),
                "F1_mean": round(pc.mean_val([float(x["F1"]) for x in drs]), 6), "F1_sd": round(pc.sd_val([float(x["F1"]) for x in drs]), 6),
                "MCC_mean": round(pc.mean_val([float(x["MCC"]) for x in drs]), 6), "MCC_sd": round(pc.sd_val([float(x["MCC"]) for x in drs]), 6),
                "Hits_sum": sum(int(x["n_scenarios_detected"]) for x in drs),
                "Hits_total": sum(int(x["n_scenarios_total"]) for x in drs),
            })

        # 12-scenario matrix row (n/5)
        sm_r: dict[str, Any] = {"method": m, "display": pc.METHOD_DISPLAY[m], "group": rs[0]["group"], "Hits_60": hits60, "ExclGT_Hits_60": excl_hits60}
        for ds, sn in sc12_order:
            cnt = sum(int(x["sc_hits"][sn]) for x in by_md[(m, ds)])
            sm_r[f"{ds}:{sn}"] = f"{cnt}/5"
        scen_matrix_rows.append(sm_r)

    # Hard check anchor numbers from prompt!
    m11 = next(r for r in macro_rows if r["method"] == "11_k8")
    p11 = next(r for r in pooled_rows if r["method"] == "11_k8")
    mtt = next(r for r in macro_rows if r["method"] == "T_THREATRACE")
    assert abs(m11["Macro_F1_mean"] * 100 - 28.06) < 0.015 and abs(m11["Macro_MCC_mean"] - 0.3028) < 0.0002, m11
    assert p11["Pooled_TP"] == 634 and p11["Pooled_FP"] == 693 and m11["Hits_60"] == 54, p11
    assert abs(mtt["Macro_F1_mean"] * 100 - 0.58) < 0.02 and abs(mtt["Macro_MCC_mean"] - 0.0063) < 0.0002, mtt

    pc.write_csv(pc.TABLES_DIR / "p1_macro_table.csv", macro_rows)
    pc.write_csv(pc.TABLES_DIR / "p1_pooled_table.csv", pooled_rows)
    pc.write_csv(pc.TABLES_DIR / "p1_per_dataset.csv", per_ds_rows)
    pc.write_csv(pc.TABLES_DIR / "p1_scenario_matrix.csv", scen_matrix_rows)

    # Emit LaTeX Table 1 (`p1_macro_table.tex`)
    tex1 = [
        "% Table 1: Macro-averaged operating-point comparison (6 DARPA TC datasets x 5 seeds).",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Macro-averaged detection performance across 6 DARPA TC datasets $\\times$ 5 seeds (same-seed 6-dataset macro $\\rightarrow$ 5-seed mean $\\pm$ sample SD).}",
        "\\label{tab:p1_macro}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}", "\\toprule",
        "Method & Macro Prec (\\%) & Non-Empty P (\\%) & Macro Rec (\\%) & Macro F1 (\\%) & Macro MCC & Hits (/60) & Excl-GT Hits (/60) & PM6-68 Macro MCC \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(macro_rows):
        if r["method"] in ("U_THREATRACE", "T_THREATRACE"):
            tex1.append("\\midrule")
        bf = (r["method"] == "11_k8")
        nm = f"\\textbf{{{_tex_esc(r['display'])}}}" if bf else _tex_esc(r["display"])
        tex1.append(
            f"{nm} & {_fmt_pm_pct_tex(r['Macro_P_mean'], r['Macro_P_sd'])} "
            f"& {r['NonEmpty_P_mean']*100:.2f} ({r['NonEmpty_Cells']}/30) "
            f"& {_fmt_pm_pct_tex(r['Macro_R_mean'], r['Macro_R_sd'])} "
            f"& {_fmt_pm_pct_tex(r['Macro_F1_mean'], r['Macro_F1_sd'])} "
            f"& {_fmt_pm_tex(r['Macro_MCC_mean'], r['Macro_MCC_sd'])} "
            f"& {r['Hits_60']}/60 & {r['ExclGT_Hits_60']}/60 & {r['Macro_MCC_c68']:.4f} \\\\"
        )
    tex1.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_macro_table.tex", "\n".join(tex1))

    # Emit LaTeX Table 2 (`p1_pooled_table.tex`)
    tex2 = [
        "% Table 2: 30-cell pooled confusion metrics & operational alert burden.",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{30-cell pooled detection metrics and operational alert burden across 6 DARPA TC datasets $\\times$ 5 seeds.}",
        "\\label{tab:p1_pooled}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}", "\\toprule",
        "Method & Cum TP/FP & Pooled P/R (\\%) & Pooled F1 (\\%) & Pooled MCC & Alerts/Cell & Empty (/30) & Subj-SC (\\%) & Alerts/Hit $\\downarrow$ & FP/Hit $\\downarrow$ & TP/Hit $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for r in pooled_rows:
        if r["method"] in ("U_THREATRACE", "T_THREATRACE"):
            tex2.append("\\midrule")
        bf = (r["method"] == "11_k8")
        nm = f"\\textbf{{{_tex_esc(r['display'])}}}" if bf else _tex_esc(r["display"])
        ah = f"{r['Alerts_per_Hit']:.1f}" if r["Alerts_per_Hit"] != "" else "NA"
        fh = f"{r['FP_per_Hit']:.1f}" if r["FP_per_Hit"] != "" else "NA"
        th = f"{r['TP_per_Hit']:.2f}" if r["TP_per_Hit"] != "" else "NA"
        tex2.append(
            f"{nm} & {r['Pooled_TP']:,}/{r['Pooled_FP']:,} "
            f"& {r['Pooled_P']*100:.2f}/{r['Pooled_R']*100:.2f} "
            f"& {r['Pooled_F1']*100:.2f} & {r['Pooled_MCC']:.4f} "
            f"& {r['Mean_Alerts_per_cell']:,.1f} & {r['Empty_Cells_of_30']}/30 "
            f"& {r['Subject_SC_rate']*100:.1f} & {ah} & {fh} & {th} \\\\"
        )
    tex2.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_pooled_table.tex", "\n".join(tex2))

    # Internal-only MSTC CSV (`tables/p1_internal_mstc.csv`)
    inv_int = pc.read_csv(pc.D_REVIEW / "out_internal/inverse.csv")
    cur_int = pc.read_csv(pc.D_REVIEW / "out_internal/curves.csv")
    int_rows = []
    for m in ("11_k8", "Base-C", "MSTC_Main", "MSTC_LowFP"):
        rs = by_m[m]
        seed_f1 = [pc.mean_val([float(x["F1"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_mcc = [pc.mean_val([float(x["MCC"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_p = [pc.mean_val([float(x["Precision"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        seed_r = [pc.mean_val([float(x["Recall"]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
        tp30 = sum(int(x["TP"]) for x in rs); fp30 = sum(int(x["FP"]) for x in rs)
        fn30 = sum(int(x["FN"]) for x in rs); tn30 = sum(int(x["TN"]) for x in rs)
        pp = tp30 / float(tp30 + fp30) if (tp30 + fp30) > 0 else 0.0
        pr = tp30 / float(tp30 + fn30) if (tp30 + fn30) > 0 else 0.0
        pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) > 0 else 0.0
        pmcc = pc.scalar_mcc(tp30, fp30, tp30 + fp30 + fn30 + tn30, tp30 + fn30)
        hits60 = sum(int(x["n_scenarios_detected"]) for x in rs)
        c50 = next((r for r in cur_int if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "expected" and int(r["K"]) == 50), {})
        k80 = next((r for r in inv_int if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "expected" and int(r["goal"]) == 48), {})
        k90 = next((r for r in inv_int if r["method"] == m and r["track"] == "queue_offline" and r["mode"] == "expected" and int(r["goal"]) == 54), {})
        int_rows.append({
            "note": "INTERNAL_ONLY_DO_NOT_INCLUDE_IN_P1_MAIN",
            "method": m, "display": pc.METHOD_DISPLAY[m],
            "Macro_P_mean": round(pc.mean_val(seed_p), 6), "Macro_R_mean": round(pc.mean_val(seed_r), 6),
            "Macro_F1_mean": round(pc.mean_val(seed_f1), 6), "Macro_F1_sd": round(pc.sd_val(seed_f1), 6),
            "Macro_MCC_mean": round(pc.mean_val(seed_mcc), 6), "Macro_MCC_sd": round(pc.sd_val(seed_mcc), 6),
            "Pooled_TP": tp30, "Pooled_FP": fp30, "Pooled_F1": round(pf1, 6), "Pooled_MCC": round(pmcc, 6),
            "Hits_60": hits60, "Alerts_per_Hit": round((tp30 + fp30) / float(hits60), 2) if hits60 else "",
            "SC_at_50_exp": c50.get("SC", ""), "K80_exp": k80.get("K", "NA"), "K90_exp": k90.get("K", "NA"),
            "K80_checked_per_seed": k80.get("checked_per_seed", "NA"),
        })
    pc.write_csv(pc.TABLES_DIR / "p1_internal_mstc.csv", int_rows)
    return {"macro_rows": macro_rows, "pooled_rows": pooled_rows, "per_ds_rows": per_ds_rows, "internal_rows": int_rows}


def _compile_inspection_cost_and_full_ranking(all_cells: list[dict[str, Any]], all_lat: list[dict[str, Any]]) -> dict[str, Any]:
    curves = pc.read_csv(pc.D_REVIEW / "out/curves.csv")
    inv = pc.read_csv(pc.D_REVIEW / "out/inverse.csv")
    cur_idx = {(r["method"], r["track"], r["mode"], int(r["K"])): r for r in curves}
    inv_idx = {(r["method"], r["track"], r["mode"], int(r["goal"])): r for r in inv}

    # 1. Main Inspection Cost Table (`queue_offline`, 16 Paper 1 methods)
    ic_rows: list[dict[str, Any]] = []
    # Reference 11_k8 checked_per_seed at each goal (expected) for savings computation
    ref_chk_exp = {}
    for g in (30, 45, 48, 50, 54, 55, 60):
        ri = inv_idx.get(("11_k8", "queue_offline", "expected", g), {})
        ref_chk_exp[g] = float(ri["checked_per_seed"]) if ri.get("checked_per_seed") not in (None, "", "NA") else None

    for m in pc.PAPER_METHODS_16:
        row: dict[str, Any] = {"method": m, "display": pc.METHOD_DISPLAY[m]}
        for k_v in (10, 20, 50, 100):
            ce = cur_idx.get((m, "queue_offline", "expected", k_v), {})
            cs = cur_idx.get((m, "queue_offline", "stored", k_v), {})
            cg = cur_idx.get((m, "queue_offline", "guaranteed", k_v), {})
            row[f"SC@{k_v}_exp"] = round(float(ce["SC"]), 6) if ce else ""
            row[f"SC@{k_v}_stored"] = round(float(cs["SC"]), 6) if cs else ""
            row[f"SC@{k_v}_guar"] = round(float(cg["SC"]), 6) if cg else ""
            row[f"checked@{k_v}"] = int(float(ce["checked"])) if ce else ""
            if k_v == 50 and ce:
                row["TP@50_exp"] = round(float(ce["TP"]), 2)
                row["FP@50_exp"] = round(float(ce["FP"]), 2)
                row["Precision@50_exp"] = round(float(ce["precision"]), 6) if ce["precision"] != "NA" else 0.0
                row["SC3@50_exp"] = round(float(ce["SC3"]), 6)
                row["Subject_SC@50_exp"] = round(float(ce["Subject_SC"]), 6)

        for g, glbl in ((30, "50"), (45, "75"), (48, "80"), (50, "83p3"), (54, "90"), (55, "91p7"), (60, "100")):
            for md in ("stored", "expected", "guaranteed"):
                ri = inv_idx.get((m, "queue_offline", md, g), {})
                row[f"K{glbl}_{md}"] = ri.get("K", "NA")
            re = inv_idx.get((m, "queue_offline", "expected", g), {})
            row[f"K{glbl}_chk_seed"] = round(float(re["checked_per_seed"]), 2) if re.get("checked_per_seed") not in (None, "", "NA") else "NA"
            row[f"K{glbl}_TP"] = round(float(re["TP"]), 2) if re.get("TP") not in (None, "", "NA") else "NA"
            row[f"K{glbl}_FP"] = round(float(re["FP"]), 2) if re.get("FP") not in (None, "", "NA") else "NA"
            if ref_chk_exp[g] is not None and row[f"K{glbl}_chk_seed"] != "NA" and m != "11_k8":
                b_c = float(row[f"K{glbl}_chk_seed"])
                row[f"K{glbl}_11k8_save_pct"] = round((1.0 - ref_chk_exp[g] / b_c) * 100.0, 2) if b_c > 0 else "NA"
            else:
                row[f"K{glbl}_11k8_save_pct"] = "0.0" if (m == "11_k8" and ref_chk_exp[g] is not None) else "NA"
        ic_rows.append(row)

    pc.write_csv(pc.TABLES_DIR / "p1_inspection_cost.csv", ic_rows)

    # LaTeX table for Inspection Cost (`p1_inspection_cost.tex`)
    tex_ic = [
        "% Table 3: Same-scenario-coverage inspection cost (`queue_offline`, exact review_tc6.py).",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Offline alert-queue inspection cost (\\texttt{queue\\_offline}): fixed-budget coverage ($K\\in\\{10,20,50,100\\}$) and exact minimum $K$ (stored/expected/guaranteed) to reach 50\\%/75\\%/80\\%/90\\% scenario coverage.}",
        "\\label{tab:p1_inspection}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccccc}", "\\toprule",
        "Method & SC@10/20/50/100 (\\%) & TP/FP@50 & P@50 (\\%) & SC3@50 (\\%) & Subj@50 (\\%) & $K_{50}$ (s/e/g) & $K_{75}$ (s/e/g) & $K_{80}$ (s/e/g) & $K_{90}$ (s/e/g) & Chk/Seed@$K_{80}$ & Chk/Seed@$K_{90}$ \\\\",
        "\\midrule",
    ]
    for r in ic_rows:
        if r["method"] in ("U_THREATRACE", "T_THREATRACE"):
            tex_ic.append("\\midrule")
        bf = (r["method"] == "11_k8")
        nm = f"\\textbf{{{_tex_esc(r['display'])}}}" if bf else _tex_esc(r["display"])
        scs = f"{r['SC@10_exp']*100:.1f}/{r['SC@20_exp']*100:.1f}/{r['SC@50_exp']*100:.1f}/{r['SC@100_exp']*100:.1f}"
        def _kg(gl):
            s, e, g_v = r[f"K{gl}_stored"], r[f"K{gl}_expected"], r[f"K{gl}_guaranteed"]
            return "NA" if e == "NA" else (f"{e}" if (s == e == g_v) else f"{s}/{e}/{g_v}")
        tex_ic.append(
            f"{nm} & {scs} & {r['TP@50_exp']:.0f}/{r['FP@50_exp']:.0f} & {r['Precision@50_exp']*100:.1f} "
            f"& {r['SC3@50_exp']*100:.1f} & {r['Subject_SC@50_exp']*100:.1f} "
            f"& {_kg('50')} & {_kg('75')} & {_kg('80')} & {_kg('90')} "
            f"& {r['K80_chk_seed']} & {r['K90_chk_seed']} \\\\"
        )
    tex_ic.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_inspection_cost.tex", "\n".join(tex_ic))

    # 2. Online Queue & Latency Summary (`tables/p1_online_latency.csv`)
    lat_rows = [r for r in all_lat if r["method"] in ("11_k8", "Base-C")]
    pc.write_csv(pc.TABLES_DIR / "p1_online_latency.csv", lat_rows)

    # 3. Full-Node Continuous Ranking Supplementary Table (`tables/p1_ranking_full.{csv,tex}`)
    by_m_cells = defaultdict(list)
    for r in all_cells:
        by_m_cells[r["method"]].append(r)

    rf_rows: list[dict[str, Any]] = []
    for trk in ("full_native", "full_combo"):
        for m in pc.PAPER_METHODS_16:
            if trk == "full_native" and m == "11_k8":
                continue
            rs = by_m_cells[m]
            cov_m = pc.mean_val([float(x["score_cov_rate"]) for x in rs])
            adp_pm = pc.mean_val([float(x["adp_pidsmaker"]) for x in rs])
            adp_ts = pc.mean_val([float(x["adp_tie_safe"]) for x in rs])
            row = {
                "track": trk, "method": m, "display": pc.METHOD_DISPLAY[m],
                "node_score_cov_rate": round(cov_m, 6),
                "macro_adp_pidsmaker": round(adp_pm, 6),
                "macro_adp_tie_safe": round(adp_ts, 6),
            }
            for k_v in (20, 50, 100, 1000):
                ce = cur_idx.get((m, trk, "expected", k_v), {})
                row[f"SC@{k_v}_exp"] = round(float(ce["SC"]), 6) if ce else ""
                if k_v == 50 and ce:
                    row["TP@50_exp"] = round(float(ce["TP"]), 2)
                    row["P@50_exp"] = round(float(ce["precision"]), 6) if ce["precision"] != "NA" else 0.0
            for g, gl in ((48, "80"), (54, "90"), (60, "100")):
                re = inv_idx.get((m, trk, "expected", g), {})
                rg = inv_idx.get((m, trk, "guaranteed", g), {})
                row[f"K{gl}_exp"] = re.get("K", "NA")
                row[f"K{gl}_guar"] = rg.get("K", "NA")
                row[f"K{gl}_chk_seed"] = round(float(re["checked_per_seed"]), 1) if re.get("checked_per_seed") not in (None, "", "NA") else "NA"
            rf_rows.append(row)
    pc.write_csv(pc.TABLES_DIR / "p1_ranking_full.csv", rf_rows)

    tex_rf = [
        "% Supplementary Table: Full-node continuous ranking (`full_native` & `full_combo`, disk-only scores).",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Full-node continuous-score retrieval (\\texttt{full\\_native} and fair alert-promoted \\texttt{full\\_combo}; disk-only frozen scores, zero external re-inference).}",
        "\\label{tab:p1_full_ranking}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccc}", "\\toprule",
        "Track & Method & Score Cov (\\%) & Macro $\\mathrm{ADP}_{\\mathrm{PM}}$ & Macro $\\mathrm{ADP}_{\\mathrm{TS}}$ & SC@20/50/100/1k (\\%) & TP@50 & $K_{80}$ (e/g) & $K_{90}$ (e/g) & $K_{100}$ (e/g) \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(rf_rows):
        if i > 0 and r["track"] != rf_rows[i - 1]["track"]:
            tex_rf.append("\\midrule")
        scs = f"{r['SC@20_exp']*100:.1f}/{r['SC@50_exp']*100:.1f}/{r['SC@100_exp']*100:.1f}/{r['SC@1000_exp']*100:.1f}"
        tex_rf.append(
            f"\\texttt{{{_tex_esc(r['track'])}}} & {_tex_esc(r['display'])} & {r['node_score_cov_rate']*100:.2f} "
            f"& {r['macro_adp_pidsmaker']:.4f} & {r['macro_adp_tie_safe']:.4f} "
            f"& {scs} & {r['TP@50_exp']:.1f} "
            f"& {r['K80_exp']}/{r['K80_guar']} & {r['K90_exp']}/{r['K90_guar']} & {r['K100_exp']}/{r['K100_guar']} \\\\"
        )
    tex_rf.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_ranking_full.tex", "\n".join(tex_rf))
    return {"ic_rows": ic_rows, "rf_rows": rf_rows, "lat_rows": lat_rows}


def _compile_ablation_and_fp_audit() -> dict[str, Any]:
    # 1. Load v2.3 ch3_ablation.csv + 4 extra ablation rows from cbg_abl_<DS>_s<sd>.json
    v23_rows = pc.read_csv(pc.REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/ch3_ablation_v2.csv")
    extra_rows = []
    for ds in pc.ALL_DATASETS:
        for sd in pc.SEEDS:
            cbg = json.loads((pc.D_CACHE / f"cbg_abl_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            extra_rows.extend(cbg["extra_ablation_rows"])

    # Normalize method names to the exact 12-row Paper 1 ablation order
    name_map = {"C": "Base-C", "00": "U2 (00)"}
    all_abl = []
    for r in v23_rows + extra_rows:
        m = name_map.get(r["method"], r["method"])
        all_abl.append({**r, "method": m})

    abl_order = [
        "Base-C", "S_sh", "C_u_J_act_k8", "S_u_J_act_k8", "S_sh_u_J2_k8",
        "U2 (00)", "01", "11_sh", "11_sh_F", "11_rank", "11_k8", "11_sh+P_max",
    ]
    abl_disp = {
        "Base-C": "Base-C (orig C)",
        "S_sh": "S_sh (C U C_res_sh)",
        "C_u_J_act_k8": "C U J_act_k8",
        "S_u_J_act_k8": "S U J_act_k8",
        "S_sh_u_J2_k8": "S_sh U J2_k8",
        "U2 (00)": "U2 (00 = S U J2)",
        "01": "01 (S U J_act)",
        "11_sh": "11_sh (S_sh U J_act)",
        "11_sh_F": "11_sh_F (Fixed-VAL F)",
        "11_rank": "11_rank (Rank-smooth)",
        "11_k8": "11_k8 (S_sh U J_act_k8, Final)",
        "11_sh+P_max": "11_sh+P_max (Appendix 1-hop)",
    }
    by_m = defaultdict(list); by_md = defaultdict(list); by_ms = defaultdict(list)
    for r in all_abl:
        by_m[r["method"]].append(r)
        by_md[(r["method"], r["dataset"])].append(r)
        by_ms[(r["method"], int(r["seed"]))].append(r)

    abl_table_rows: list[dict[str, Any]] = []
    abl_macro_map: dict[str, dict[str, Any]] = {}
    m_keys = ["TP", "FP", "Precision", "Recall", "F1", "MCC", "adp_online_queue_q0", "adp_fixed_bg_pidsmaker", "adp_fixed_bg_tie_safe"]

    for m in abl_order:
        rs = by_m[m]
        assert len(rs) == 30, f"Ablation {m}: got {len(rs)} rows"
        for ds in pc.ALL_DATASETS:
            drs = sorted(by_md[(m, ds)], key=lambda x: int(x["seed"]))
            row = {"scope": ds, "method": m, "display": abl_disp[m]}
            for k in m_keys:
                vs = [float(x[k]) for x in drs]
                row[f"{k}_mean"] = round(pc.mean_val(vs), 6)
                row[f"{k}_sd"] = round(pc.sd_val(vs), 6)
            row["Hits_sum"] = sum(int(x["n_scenarios_detected"]) for x in drs)
            row["Hits_total"] = sum(int(x["n_scenarios_total"]) for x in drs)
            tp_s = sum(int(x["TP"]) for x in drs); fp_s = sum(int(x["FP"]) for x in drs)
            fn_s = sum(int(x["FN"]) for x in drs); tn_s = sum(int(x["TN"]) for x in drs)
            pp = tp_s / float(tp_s + fp_s) if (tp_s + fp_s) else 0.0
            pr = tp_s / float(tp_s + fn_s) if (tp_s + fn_s) else 0.0
            row.update({"cum_TP": tp_s, "cum_FP": fp_s, "cum_P": round(pp, 6), "cum_R": round(pr, 6),
                        "cum_F1": round(2 * pp * pr / (pp + pr) if (pp + pr) else 0.0, 6),
                        "cum_MCC": round(pc.scalar_mcc(tp_s, fp_s, tp_s + fp_s + fn_s + tn_s, tp_s + fn_s), 6)})
            abl_table_rows.append(row)

        mac = {"scope": "MACRO_6", "method": m, "display": abl_disp[m]}
        for k in m_keys:
            per_sd = [pc.mean_val([float(x[k]) for x in by_ms[(m, sd)]]) for sd in pc.SEEDS]
            mac[f"{k}_mean"] = round(pc.mean_val(per_sd), 6)
            mac[f"{k}_sd"] = round(pc.sd_val(per_sd), 6)
        per_sd_h = [sum(int(x["n_scenarios_detected"]) for x in by_ms[(m, sd)]) for sd in pc.SEEDS]
        mac["Hits_sum"] = sum(int(x["n_scenarios_detected"]) for x in rs)
        mac["Hits_total"] = 60
        mac["Hits_per_seed_mean"] = round(pc.mean_val(per_sd_h), 4)
        mac["Hits_per_seed_sd"] = round(pc.sd_val(per_sd_h), 4)
        tp30 = sum(int(x["TP"]) for x in rs); fp30 = sum(int(x["FP"]) for x in rs)
        fn30 = sum(int(x["FN"]) for x in rs); tn30 = sum(int(x["TN"]) for x in rs)
        pp = tp30 / float(tp30 + fp30) if (tp30 + fp30) else 0.0
        pr = tp30 / float(tp30 + fn30) if (tp30 + fn30) else 0.0
        mac.update({
            "cum_TP": tp30, "cum_FP": fp30, "cum_P": round(pp, 6), "cum_R": round(pr, 6),
            "cum_F1": round(2 * pp * pr / (pp + pr) if (pp + pr) else 0.0, 6),
            "cum_MCC": round(pc.scalar_mcc(tp30, fp30, tp30 + fp30 + fn30 + tn30, tp30 + fn30), 6),
        })
        abl_table_rows.append(mac)
        abl_macro_map[m] = mac

    pc.write_csv(pc.TABLES_DIR / "p1_ablation.csv", abl_table_rows)

    tex_ab = [
        "% Complete 12-row CausaLite module ablation table.",
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Complete component ablation of CausaLite (6 DARPA TC datasets $\\times$ 5 seeds; zero F2 retraining).}",
        "\\label{tab:p1_ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}", "\\toprule",
        "Variant & Cum TP/FP & Pooled P/R/F1/MCC & Macro P (\\%) & Macro R (\\%) & Macro F1 (\\%) & Macro MCC & $\\mathrm{ADP}_{\\mathrm{Q0}}$ & $\\mathrm{ADP}_{\\mathrm{PM}}^{\\dagger}$ & $\\mathrm{ADP}_{\\mathrm{TS}}^{\\dagger}$ & Hits (/60) \\\\",
        "\\midrule",
    ]
    for m in abl_order:
        r = abl_macro_map[m]
        if m in ("U2 (00)", "11_k8", "11_sh+P_max"):
            tex_ab.append("\\midrule")
        bf = (m == "11_k8")
        nm = f"\\textbf{{{_tex_esc(r['display'])}}}" if bf else _tex_esc(r["display"])
        ps = f"{r['cum_P']*100:.1f}/{r['cum_R']*100:.1f}/{r['cum_F1']*100:.2f}/{r['cum_MCC']:.4f}"
        tex_ab.append(
            f"{nm} & {r['cum_TP']}/{r['cum_FP']} & {ps} "
            f"& {_fmt_pm_pct_tex(r['Precision_mean'], r['Precision_sd'])} "
            f"& {_fmt_pm_pct_tex(r['Recall_mean'], r['Recall_sd'])} "
            f"& {_fmt_pm_pct_tex(r['F1_mean'], r['F1_sd'])} "
            f"& {_fmt_pm_tex(r['MCC_mean'], r['MCC_sd'])} "
            f"& {_fmt_pm_tex(r['adp_online_queue_q0_mean'], r['adp_online_queue_q0_sd'])} "
            f"& {_fmt_pm_tex(r['adp_fixed_bg_pidsmaker_mean'], r['adp_fixed_bg_pidsmaker_sd'])} "
            f"& {_fmt_pm_tex(r['adp_fixed_bg_tie_safe_mean'], r['adp_fixed_bg_tie_safe_sd'])} "
            f"& {r['Hits_sum']}/60 \\\\"
        )
    tex_ab.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    pc.atomic_write_text(pc.TABLES_DIR / "p1_ablation.tex", "\n".join(tex_ab))

    # 2. Zero-rerun FP Source Audit (`tables/collateral_fp_audit.csv`): U2 (00) -> 11_k8 exact decomposition!
    # Also compute step-by-step bidirectional set diffs 00 -> 01 -> 11_sh -> 11_k8 + 2x2 FP interaction!
    fp_audit_rows: list[dict[str, Any]] = []
    step_diffs = {k: {"add_TP": 0, "add_FP": 0, "rem_TP": 0, "rem_FP": 0} for k in ("00->01", "01->11_sh", "11_sh->11_k8", "00->11_k8")}
    fp_cat_counter: Counter[tuple[str, str, str]] = Counter()  # (dataset, suppress_mech, entity_type)

    # Load j2_activity.csv for exact confirmation-window native event counts!
    j2_act_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in pc.read_csv(pc.V23_DIR / "j2_activity.csv"):
        j2_act_map[(r["dataset"], int(r["seed"]), pc.norm_u(r["uuid"]))] = r

    for ds in pc.ALL_DATASETS:
        tr = pc.load_canonical_truth(ds)
        eval_u = tr["eval_uuids"]; gt_u = tr["gt_uuids"]; u2p = tr["uuid_to_pos"]; ntypes = tr["node_types"]
        jtr = json.loads((pc.D23 / f"cells/j_traj_{ds}.json").read_text(encoding="utf-8"))
        # Load cached test agg topology once per dataset to attach incident anomalous edge stats (zero rerun!)
        cdir_ds = pc.P1_VS_9G_DIR / "cache" / ds
        with np.load(cdir_ds / "active_vt_uuids.npz", allow_pickle=False) as au:
            u2nid_ds = {pc.norm_u(u): int(nid) for nid, u in zip(au["nids"].tolist(), au["uuids"].tolist())}
        with np.load(cdir_ds / "events_test.npz", allow_pickle=False) as zte:
            te_src_ds = np.asarray(zte["src"], dtype=np.int32)
            te_dst_ds = np.asarray(zte["dst"], dtype=np.int32)
            te_cnt_ds = np.asarray(zte["count"], dtype=np.int32)

        for sd in pc.SEEDS:
            fe00 = json.loads((pc.D23 / f"cells/FE_00_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            fe11 = json.loads((pc.D23 / f"cells/FE_11_sh_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            ents16 = jtr["seeds"][str(sd)]["k16"]["entities"]
            ents8 = jtr["seeds"][str(sd)]["k8"]["entities"]

            s_base = {pc.norm_u(u) for u in fe00["s_uuids"]} & eval_u
            s_sh = {pc.norm_u(u) for u in fe11["s_uuids"]} & eval_u
            j2_16 = {pc.norm_u(u) for u, v in ents16.items() if pc.norm_u(u) in eval_u and v["j2_emit_ns"] is not None}
            jact_16 = {pc.norm_u(u) for u, v in ents16.items() if pc.norm_u(u) in eval_u and v["j_act_emit_ns"] is not None}
            jact_8 = {pc.norm_u(u) for u, v in ents8.items() if pc.norm_u(u) in eval_u and v["j_act_emit_ns"] is not None}

            u00 = s_base | j2_16
            u01 = s_base | jact_16
            u11 = s_sh | jact_16
            uk8 = s_sh | jact_8

            for lbl, a_s, b_s in (("00->01", u00, u01), ("01->11_sh", u01, u11), ("11_sh->11_k8", u11, uk8), ("00->11_k8", u00, uk8)):
                add_s = b_s - a_s; rem_s = a_s - b_s
                step_diffs[lbl]["add_TP"] += len(add_s & gt_u)
                step_diffs[lbl]["add_FP"] += len(add_s - gt_u)
                step_diffs[lbl]["rem_TP"] += len(rem_s & gt_u)
                step_diffs[lbl]["rem_FP"] += len(rem_s - gt_u)

            rem_fps = sorted((u00 - uk8) - gt_u)
            add_fps = sorted((uk8 - u00) - gt_u)
            targ_uuids = rem_fps + add_fps
            edge_feat_by_u: dict[str, dict[str, Any]] = {}
            if targ_uuids:
                targ_nids = np.array([u2nid_ds[u] for u in targ_uuids if u in u2nid_ds], dtype=np.int32)
                if targ_nids.size > 0:
                    te_s0_sd = np.load(pc.P1_VS_9G_DIR / f"models/{ds}/s{sd}/test_S2_mean.npy", mmap_mode="r")
                    te_ctx_sd = np.load(pc.D1 / f"agg_heads/{ds}/s{sd}/test_ctx_agg.npy", mmap_mode="r")
                    te_cm_sd = np.load(pc.D1 / f"agg_heads/{ds}/s{sd}/test_ctx_mask_agg.npy", mmap_mode="r")
                    m_inc = np.isin(te_src_ds, targ_nids) | np.isin(te_dst_ds, targ_nids)
                    inc_idx = np.flatnonzero(m_inc)
                    if inc_idx.size > 0:
                        isrc = te_src_ds[inc_idx]; idst = te_dst_ds[inc_idx]; icnt = te_cnt_ds[inc_idx]
                        is0 = np.asarray(te_s0_sd[inc_idx], dtype=np.float32)
                        ictx = np.asarray(te_ctx_sd[inc_idx], dtype=np.float32)
                        icm = np.asarray(te_cm_sd[inc_idx], dtype=np.uint8)
                        nid_to_u = {u2nid_ds[u]: u for u in targ_uuids if u in u2nid_ds}
                        acc: dict[str, list] = defaultdict(lambda: [0, 0, 0, -1e9, -1e9])  # [agg_e, raw_e, ctx_e, max_s0, max_ctx]
                        for s_n, d_n, c_v, v_s0, v_c, v_m in zip(isrc.tolist(), idst.tolist(), icnt.tolist(), is0.tolist(), ictx.tolist(), icm.tolist()):
                            for ep in (s_n, d_n):
                                uu = nid_to_u.get(ep)
                                if uu is not None:
                                    st = acc[uu]
                                    st[0] += 1; st[1] += c_v
                                    if v_m > 0:
                                        st[2] += 1
                                        if v_c > st[4]:
                                            st[4] = v_c
                                    if v_s0 > st[3]:
                                        st[3] = v_s0
                        for uu, st in acc.items():
                            edge_feat_by_u[uu] = {
                                "inc_agg_edges": st[0],
                                "inc_raw_events": st[1],
                                "inc_ctx_valid_edges": st[2],
                                "max_inc_s0": round(st[3], 4) if st[3] > -1e8 else "",
                                "max_inc_ctx": round(st[4], 4) if st[4] > -1e8 else "",
                            }

            for u in rem_fps:
                nt = pc.NTYPE_ID_TO_NAME[int(ntypes[u2p[u]])]
                in_s0 = u in s_base; in_j2 = u in j2_16; in_ja16 = u in jact_16
                if in_s0 and (not in_j2):
                    mech = "residual_shrink_only"
                elif in_s0 and in_j2 and (not in_ja16):
                    mech = "interaction_res_and_silent"
                elif in_s0 and in_ja16:
                    mech = "interaction_res_and_k8"
                elif (not in_s0) and in_j2 and (not in_ja16):
                    mech = "silent_confirm_only"
                else:
                    mech = "top8_width_only"
                fp_cat_counter[(ds, mech, nt)] += 1
                ja = j2_act_map.get((ds, sd, u), {})
                ef = edge_feat_by_u.get(u, {})
                e16_info = ents16.get(u, {})
                fp_audit_rows.append({
                    "dataset": ds, "seed": sd, "direction": "REMOVED_FP", "uuid": u, "entity_type": nt,
                    "suppression_mechanism": mech,
                    "was_in_S": int(in_s0), "was_in_J2": int(in_j2), "in_J_act_k16": int(in_ja16),
                    "w2_active_native_events": ja.get("w2_native_events", ""),
                    "j2_w2_rank_k16": e16_info.get("j2_h_rank", ""),
                    "u00_conf": round(float(fe00["alert_conf"].get(u, 0.0)), 4),
                    "u00_first_src": fe00["first_emit_source"].get(u, ""),
                    "inc_agg_edges": ef.get("inc_agg_edges", 0),
                    "inc_raw_events": ef.get("inc_raw_events", 0),
                    "inc_ctx_valid_edges": ef.get("inc_ctx_valid_edges", 0),
                    "max_inc_s0": ef.get("max_inc_s0", ""),
                    "max_inc_ctx": ef.get("max_inc_ctx", ""),
                })
            for u in add_fps:
                nt = pc.NTYPE_ID_TO_NAME[int(ntypes[u2p[u]])]
                fp_cat_counter[(ds, "recal_T_added_FP", nt)] += 1
                ef = edge_feat_by_u.get(u, {})
                fp_audit_rows.append({
                    "dataset": ds, "seed": sd, "direction": "ADDED_FP_BY_T_RECAL", "uuid": u, "entity_type": nt,
                    "suppression_mechanism": "recal_T_added_FP",
                    "was_in_S": 0, "was_in_J2": 0, "in_J_act_k16": 0,
                    "w2_active_native_events": "",
                    "j2_w2_rank_k16": "",
                    "u00_conf": "", "u00_first_src": "",
                    "inc_agg_edges": ef.get("inc_agg_edges", 0),
                    "inc_raw_events": ef.get("inc_raw_events", 0),
                    "inc_ctx_valid_edges": ef.get("inc_ctx_valid_edges", 0),
                    "max_inc_s0": ef.get("max_inc_s0", ""),
                    "max_inc_ctx": ef.get("max_inc_ctx", ""),
                })

    pc.write_csv(pc.TABLES_DIR / "collateral_fp_audit.csv", fp_audit_rows)

    # Verify exact net -340 FP (1033 -> 693) and 2x2 FP interaction (-13)!
    net_fp = step_diffs["00->11_k8"]["add_FP"] - step_diffs["00->11_k8"]["rem_FP"]
    assert net_fp == -340, f"Expected net -340 FP from 00->11_k8, got {net_fp}"
    # 2x2 FP interaction for (00, 01, 10_sh, 11_sh)
    f00 = abl_macro_map["U2 (00)"]["cum_FP"]
    f01 = abl_macro_map["01"]["cum_FP"]
    f11 = abl_macro_map["11_sh"]["cum_FP"]
    f10 = sum(int(r["FP"]) for r in v23_rows if r["method"] == "10_sh")
    interact_fp = f11 - f10 - f01 + f00
    assert interact_fp == -13, f"Expected 2x2 FP interaction == -13, got {interact_fp}"

    mech_totals = Counter()
    ntype_totals = Counter()
    for (_ds, mech, nt), cnt in fp_cat_counter.items():
        mech_totals[mech] += cnt
        if mech != "recal_T_added_FP":
            ntype_totals[nt] += cnt
    return {
        "abl_macro_map": abl_macro_map,
        "step_diffs": step_diffs,
        "interact_fp": interact_fp,
        "mech_totals": dict(mech_totals),
        "ntype_totals": dict(ntype_totals),
        "n_audit_rows": len(fp_audit_rows),
    }


def _write_fast_report(
    pq_info: dict[str, Any],
    chk_k50_out: str,
    op_info: dict[str, Any],
    ic_info: dict[str, Any],
    abl_info: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# CausaLite（新版 `11_k8`）第一篇小论文第一阶段快报（`P1_FAST_ZH.md`）\n")
    lines.append(
        "> 本快报由纯 CPU 缓存复用产出，全程零重训 F2、历史目录严格只读。主表严格排除内部 `MSTC`（`MSTC` 仅写入独立内部对比表 `tables/p1_internal_mstc.csv`）。\n"
        f"> 统一无标签告警根表已导出至 `{pq_info['parquet_path']}`（`{pq_info['n_rows']:,}` 行，轨道 `{pq_info['tracks']}`，覆盖全部 `{pq_info['n_methods']}` 组投稿对比方法，索引 `{pq_info['n_index_rows']}` 格）。\n"
    )

    lines.append("## 1. 优先快报对比（`11_k8`、`Base-C`、`U/T MAGIC`、`U/T NODLINK` + 全部 16 组投稿主表）\n")
    lines.append("### Table 1（宏均主表，不含内部 `MSTC`）\n")
    lines.append("| 方法 | 宏均 Prec (±SD) | 非空格 P (格数) | 宏均 Rec (±SD) | **宏均 F1 (±SD)** | **宏均 MCC (±SD)** | Hits (/60) | 独占 GT Hits (/60) | PM6-68 宏均 MCC |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in op_info["macro_rows"]:
        lines.append(
            f"| `{r['display']}` | {_fmt_pm_pct(r['Macro_P_mean'], r['Macro_P_sd'])} | {r['NonEmpty_P_mean']*100:.2f}% ({r['NonEmpty_Cells']}/30) "
            f"| {_fmt_pm_pct(r['Macro_R_mean'], r['Macro_R_sd'])} "
            f"| **{_fmt_pm_pct(r['Macro_F1_mean'], r['Macro_F1_sd'])}** | **{_fmt_pm(r['Macro_MCC_mean'], r['Macro_MCC_sd'])}** "
            f"| **{r['Hits_60']}/60** | {r['ExclGT_Hits_60']}/60 | {r['Macro_MCC_c68']:.4f} |"
        )
    lines.append("")

    lines.append("### Table 2（30 格累计与工作点负载主表，不含内部 `MSTC`）\n")
    lines.append("| 方法 | 30 格累计 `TP/FP` | 累计 `P / R` | **累计 F1** | **累计 MCC** | 每格均告警量 | 空告警格 | `Subject-SC` | `Alerts/Hit ↓` | `FP/Hit ↓` | `TP/Hit ↑` |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in op_info["pooled_rows"]:
        lines.append(
            f"| `{r['display']}` | {r['Pooled_TP']:,}/{r['Pooled_FP']:,} | {r['Pooled_P']*100:.2f}% / {r['Pooled_R']*100:.2f}% "
            f"| **{r['Pooled_F1']*100:.2f}%** | **{r['Pooled_MCC']:.4f}** | {r['Mean_Alerts_per_cell']:,.1f} | {r['Empty_Cells_of_30']}/30 "
            f"| {r['Subject_SC_rate']*100:.1f}% | {r['Alerts_per_Hit'] if r['Alerts_per_Hit']!='' else 'NA'} "
            f"| {r['FP_per_Hit'] if r['FP_per_Hit']!='' else 'NA'} | {r['TP_per_Hit'] if r['TP_per_Hit']!='' else 'NA'} |"
        )
    lines.append("")

    lines.append("## 2. 同场景覆盖核查成本（`queue_offline`）与 `check_k50.py` 硬校验\n")
    lines.append("```text\n" + chk_k50_out + "\n```\n")
    lines.append("| 方法 | `SC@10 / 20 / 50 / 100` (exp) | `TP / FP@50` (`P@50`) | `SC3@50` / `Subj@50` | `K50` (s/e/g) | `K75` (s/e/g) | `K80` (s/e/g) | `K90` (s/e/g) | `Chk/Seed@K80` | `Chk/Seed@K90` | `11_k8` 省检率@K80/K90 |")
    lines.append("|:---|:---:|---:|:---:|:---:|:---:|:---:|:---:|---:|---:|:---:|")
    for r in ic_info["ic_rows"]:
        def _kg(gl):
            s, e, g = r[f"K{gl}_stored"], r[f"K{gl}_expected"], r[f"K{gl}_guaranteed"]
            return "NA" if e == "NA" else (f"{e}" if s == e == g else f"{s}/{e}/{g}")
        sv80 = f"{r['K80_11k8_save_pct']}%" if r["K80_11k8_save_pct"] != "NA" else "NA"
        sv90 = f"{r['K90_11k8_save_pct']}%" if r["K90_11k8_save_pct"] != "NA" else "NA"
        lines.append(
            f"| `{r['display']}` | {r['SC@10_exp']*100:.1f}% / {r['SC@20_exp']*100:.1f}% / {r['SC@50_exp']*100:.1f}% / {r['SC@100_exp']*100:.1f}% "
            f"| {r['TP@50_exp']:.0f} / {r['FP@50_exp']:.0f} ({r['Precision@50_exp']*100:.1f}%) "
            f"| {r['SC3@50_exp']*100:.1f}% / {r['Subject_SC@50_exp']*100:.1f}% "
            f"| {_kg('50')} | {_kg('75')} | {_kg('80')} | {_kg('90')} "
            f"| {r['K80_chk_seed']} | {r['K90_chk_seed']} | {sv80} / {sv90} |"
        )
    lines.append("")

    lines.append("## 3. 完整 12 行模块消融与 `U2 → 11_k8` 净减 340 例 FP 归因（零重跑审计）\n")
    sd = abl_info["step_diffs"]
    lines.append(
        f"- **逐步演进双向增删（`00 → 01 → 11_sh → 11_k8`）**：\n"
        f"  - `00 → 01`（+活跃确认）：增 `+{sd['00->01']['add_TP']} TP / +{sd['00->01']['add_FP']} FP`，删 `-{sd['00->01']['rem_TP']} TP / -{sd['00->01']['rem_FP']} FP`；\n"
        f"  - `01 → 11_sh`（+残差收缩）：增 `+{sd['01->11_sh']['add_TP']} TP / +{sd['01->11_sh']['add_FP']} FP`，删 `-{sd['01->11_sh']['rem_TP']} TP / -{sd['01->11_sh']['rem_FP']} FP`（2×2 FP 交互项 **`{abl_info['interact_fp']:+d}`**）；\n"
        f"  - `11_sh → 11_k8`（Top-16→Top-8）：增 `+{sd['11_sh->11_k8']['add_TP']} TP / +{sd['11_sh->11_k8']['add_FP']} FP`，删 `-{sd['11_sh->11_k8']['rem_TP']} TP / -{sd['11_sh->11_k8']['rem_FP']} FP`；\n"
        f"  - 端到端 `00 → 11_k8`：净减 **`340` 例 FP**（移除 `{sd['00->11_k8']['rem_FP']}`，重标定新增 `{sd['00->11_k8']['add_FP']}`；机制拆解 `{abl_info['mech_totals']}`；移除 FP 按节点类型 `{abl_info['ntype_totals']}`）。\n"
    )

    lines.append("## 4. 内部参照摘要（`tables/p1_internal_mstc.csv`，严禁进入第一篇投稿主表与主图）\n")
    lines.append("| 内部参照方法 | 宏均 F1 (±SD) | 宏均 MCC (±SD) | 30 格累计 TP/FP | Hits (/60) | Alerts/Hit | SC@50 (exp) | `K80` / `K90` (exp) |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|:---:|")
    for r in op_info["internal_rows"]:
        sc50_s = f"{float(r['SC_at_50_exp'])*100:.1f}%" if r["SC_at_50_exp"] != "" else "NA"
        lines.append(
            f"| `{r['display']}` | {_fmt_pm_pct(r['Macro_F1_mean'], r['Macro_F1_sd'])} | {_fmt_pm(r['Macro_MCC_mean'], r['Macro_MCC_sd'])} "
            f"| {r['Pooled_TP']}/{r['Pooled_FP']} | {r['Hits_60']}/60 | {r['Alerts_per_Hit']} | {sc50_s} | {r['K80_exp']} / {r['K90_exp']} |"
        )
    lines.append("")

    pc.atomic_write_text(pc.W_DIR / "P1_FAST_ZH.md", "\n".join(lines))
    print(f"[STAGE2-COMPILE] Wrote {pc.W_DIR / 'P1_FAST_ZH.md'}", flush=True)


def compile_stage2() -> dict[str, Any]:
    all_cells: list[dict[str, Any]] = []
    all_lat: list[dict[str, Any]] = []
    for ds in pc.ALL_DATASETS:
        st = json.loads((pc.D_CACHE / f"cell_stats_{ds}.json").read_text(encoding="utf-8"))
        all_cells.extend(st["cell_records"])
        all_lat.extend(st["latency_records"])

    pq_info = _merge_unified_roots_parquet()
    chk_k50_out, rev_info = _run_review_tc6_and_check_k50()
    op_info = _compile_operating_point_tables(all_cells, all_lat)
    ic_info = _compile_inspection_cost_and_full_ranking(all_cells, all_lat)
    abl_info = _compile_ablation_and_fp_audit()
    _write_fast_report(pq_info, chk_k50_out, op_info, ic_info, abl_info)

    summary = {
        "parquet": pq_info,
        "review": rev_info,
        "check_k50_out": chk_k50_out,
        "step_diffs": abl_info["step_diffs"],
        "interact_fp": abl_info["interact_fp"],
        "fp_mech_totals": abl_info["mech_totals"],
        "fp_ntype_totals": abl_info["ntype_totals"],
    }
    pc.atomic_write_json(pc.D_CACHE / "stage2_summary.json", summary, indent=2)
    print("[STAGE2-COMPILE ALL DONE]", json.dumps({"parquet_rows": pq_info["n_rows"], "review": rev_info, "fp_mech": abl_info["mech_totals"]}), flush=True)
    return summary


def main() -> None:
    compile_stage2()


if __name__ == "__main__":
    main()
