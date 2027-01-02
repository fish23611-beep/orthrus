#!/usr/bin/env python3
"""Compile ALL Batch 1 V2 6-Dataset Merged Tables (exact V1 schema alignment),
run zero-tolerance consistency audits, check ablation direction reversals, and
generate `batch1_causalite_full/reports/BATCH1_CAUSALITE_V2_REPORT_ZH.md`.

Strictly read-only on all V1 directories; writes ONLY inside `batch1_causalite_full/{tables,reports}/`.
"""
from __future__ import annotations

import os, sys
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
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
REPO_V1 = Path(os.environ.get("P1_HISTORY", ".causalite/history")).resolve()
REPO_V2 = Path(__file__).resolve().parents[4]
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
RES_CH3 = BATCH_ROOT / "results_ch3"
RES_CORE = BATCH_ROOT / "results_core_ablations/state"
RES_EFF = BATCH_ROOT / "results_efficiency"
OLD_RES0 = AB_ROOT / "results_v2"
TABLES_OUT = BATCH_ROOT / "tables"
REPORTS_OUT = BATCH_ROOT / "reports"

# Read-only V1 formal reference roots
V23_V1 = REPO_V1 / "experiments/paper2_recon/thesis_trans_23"
P1_V1 = REPO_V1 / "experiments/paper2_recon/causalite_p1_final"
P1_V1_TABLES = P1_V1 / "tables"
P1_V1_CACHE = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("causalite_p1_final/cache")
R3_V1 = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("phase2b_tc6_p1/20261223_p1_round3_C")
TR_V1 = Path(os.environ.get("MSTC_ROOT", ".causalite")) / Path("thesis_clear_trans_run")

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
V1_KEEP_DS = ("THEIA_E3", "CADETS_E3", "THEIA_E5", "CADETS_E5")
V2_UPG_DS = ("CLEARSCOPE_E3", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)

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

CH3_METHODS_16 = (
    "C", "S", "U", "00", "01", "10_sh", "10_sh_F", "10_rank",
    "11_sh", "11_sh_F", "11_rank", "11_k8",
    "11_sh+P_max", "11_sh+P_q999", "11_sh+P_max+J_act", "11_sh+P_q999+J_act",
)
P1_ABL_ORDER_12 = (
    "Base-C", "S_sh", "C_u_J_act_k8", "S_u_J_act_k8", "S_sh_u_J2_k8",
    "U2 (00)", "01", "11_sh", "11_sh_F", "11_rank", "11_k8", "11_sh+P_max",
)
P1_ABL_DISP = {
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
BACK_VAR_TO_CFG = {
    "C": "C",
    "V1": "C + V1",
    "Both D1": "C - Both D1",
    "Both Gamma": "C - Both Gamma",
    "Direct-D1": "C - Direct-D1",
    "Edge Gamma": "C - Edge Gamma",
    "H-floor": "C - H-floor",
    "M1b": "C - M1b",
    "Node Gamma": "C - Node Gamma",
    "Prop-D1": "C - Prop-D1",
    "Tier-2": "C - Tier-2",
}
BACK_ORDER_11 = (
    "C", "C + V1", "C - Both D1", "C - Both Gamma", "C - Direct-D1",
    "C - Edge Gamma", "C - H-floor", "C - M1b", "C - Node Gamma",
    "C - Prop-D1", "C - Tier-2",
)
FRONT_ORDER_7 = ("C", "A1", "A2", "A3", "A4", "A5", "A6")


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


def mean_v(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def sd_v(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def scalar_mcc(tp: int, fp: int, n_tot: int, p_gt: int) -> float:
    fn = p_gt - tp
    tn = n_tot - p_gt - fp
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return ((tp * tn - fp * fn) / denom) if denom > 0.0 else 0.0


def fhu(val: float, dec: int) -> str:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    d = Decimal(f"{float(val):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:.{dec}f}" if dec > 0 else str(int(d))


def signed(val: float, dec: int = 4) -> str:
    s = fhu(abs(val), dec)
    if abs(val) < 0.5 * (10 ** (-dec)):
        return f"+{0:.{dec}f}"
    return f"+{s}" if val > 0 else f"-{s}"


def load_v2_ch3_summaries() -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in V2_UPG_DS:
        for sd in SEEDS:
            p = RES_CH3 / f"{ds}_s{sd}/all20_summary_s{sd}.json"
            assert p.exists(), f"Missing V2 Ch3 summary: {p}"
            out[(ds, sd)] = json.loads(p.read_text(encoding="utf-8"))
    # Hard Seed-0 parity gate vs previously verified results_v2!
    for ds in V2_UPG_DS:
        old0 = json.loads((OLD_RES0 / f"{ds}_s0/summary_11k8_s0.json").read_text(encoding="utf-8"))
        new0 = out[(ds, 0)]
        for mk in ("C", "S_sh", "11_sh", "11_k8"):
            om, nm = old0["methods"][mk], new0["methods"][mk]
            assert om["alerts_sha256"] == nm["alerts_sha256"], f"Seed0 sha drift {ds} {mk}"
            assert int(om["TP"]) == int(nm["TP"]) and int(om["FP"]) == int(nm["FP"])
            assert abs(float(om["MCC"]) - float(nm["MCC"])) < 1e-6
            assert abs(float(om["adp_online_queue_q0"]) - float(nm["adp_online_queue_q0"])) < 1e-6
            assert abs(float(om["adp_fixed_bg_pidsmaker"]) - float(nm["adp_fixed_bg_pidsmaker"])) < 1e-6
    print("[GATE 1 PASS] All 10 V2 Ch3 summaries present & Seed 0 matches verified results_v2 with 0 diff!", flush=True)
    return out


def compile_ch3_ablation(v2_sum: dict[tuple[str, int], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    v1_rows = read_csv(V23_V1 / "ch3_ablation.csv")
    cols = list(v1_rows[0].keys())
    assert len(v1_rows) == 480

    v2_rows: list[dict[str, Any]] = []
    for r in v1_rows:
        ds = r["dataset"]
        sd = int(r["seed"])
        m = r["method"]
        if ds in V1_KEEP_DS:
            v2_rows.append(dict(r))
        else:
            rec = v2_sum[(ds, sd)]["methods"][m]
            tp, fp, fn, tn = int(rec["TP"]), int(rec["FP"]), int(rec["FN"]), int(rec["TN"])
            assert tp + fn == GT_ACTIVE[ds], f"GT sum mismatch {ds} s{sd} {m}"
            assert tp + fp + fn + tn == EVAL_UNIV[ds], f"Univ sum mismatch {ds} s{sd} {m}"
            v2_rows.append({
                "dataset": ds,
                "seed": sd,
                "method": m,
                "adp_mode": rec["adp_mode"],
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "n_alerts": tp + fp,
                "Precision": round(float(rec["Precision"]), 6),
                "Recall": round(float(rec["Recall"]), 6),
                "F1": round(float(rec["F1"]), 6),
                "MCC": round(float(rec["MCC"]), 6),
                "n_scenarios_detected": int(rec["n_scenarios_detected"]),
                "n_scenarios_total": int(rec["n_scenarios_total"]),
                "scenarios_detected": rec["scenarios_detected"],
                "adp_online_queue_q0": round(float(rec["adp_online_queue_q0"]), 6),
                "adp_online_queue_strat": round(float(rec["adp_online_queue_strat"]), 6),
                "adp_fixed_bg_pidsmaker": round(float(rec["adp_fixed_bg_pidsmaker"]), 6),
                "adp_fixed_bg_tie_safe": round(float(rec["adp_fixed_bg_tie_safe"]), 6),
            })

    assert len(v2_rows) == 480
    # Verify unaffected 4 datasets have 0 diff
    for r1, r2 in zip(v1_rows, v2_rows):
        if r1["dataset"] in V1_KEEP_DS:
            assert r1 == r2, f"Unaffected V1 drift on {r1['dataset']}"
    write_csv(TABLES_OUT / "ch3_ablation_v2.csv", v2_rows, cols)
    print(f"[TABLE] Wrote ch3_ablation_v2.csv ({len(v2_rows)} rows, 4 unaffected V1 datasets 0-diff verified)", flush=True)
    return v1_rows, v2_rows


def compile_p1_main_and_ablation(
    v1_ch3: list[dict[str, Any]],
    v2_ch3: list[dict[str, Any]],
    v2_sum: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    # 1. Load V1 4-extra ablation rows on unaffected 4 datasets from cbg_abl_<DS>_s<sd>.json
    v1_extra_all: list[dict[str, Any]] = []
    for ds in ALL_DATASETS:
        for sd in SEEDS:
            cbg = json.loads((P1_V1_CACHE / f"cbg_abl_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            v1_extra_all.extend(cbg["extra_ablation_rows"])

    # Build V2 30-cell list for ALL 12 P1 ablation methods
    name_map = {"C": "Base-C", "00": "U2 (00)"}
    v2_all_abl_cells: list[dict[str, Any]] = []
    for r in v2_ch3:
        m = name_map.get(r["method"], r["method"])
        if m in P1_ABL_ORDER_12:
            v2_all_abl_cells.append({**r, "method": m})
    for r in v1_extra_all:
        if r["dataset"] in V1_KEEP_DS:
            v2_all_abl_cells.append(dict(r))
    for ds in V2_UPG_DS:
        for sd in SEEDS:
            for mk in ("S_sh", "C_u_J_act_k8", "S_u_J_act_k8", "S_sh_u_J2_k8"):
                rec = v2_sum[(ds, sd)]["methods"][mk]
                v2_all_abl_cells.append({
                    "dataset": ds, "seed": sd, "method": mk, "adp_mode": rec["adp_mode"],
                    "TP": int(rec["TP"]), "FP": int(rec["FP"]), "FN": int(rec["FN"]), "TN": int(rec["TN"]),
                    "n_alerts": int(rec["TP"]) + int(rec["FP"]),
                    "Precision": float(rec["Precision"]), "Recall": float(rec["Recall"]),
                    "F1": float(rec["F1"]), "MCC": float(rec["MCC"]),
                    "n_scenarios_detected": int(rec["n_scenarios_detected"]),
                    "n_scenarios_total": int(rec["n_scenarios_total"]),
                    "adp_online_queue_q0": float(rec["adp_online_queue_q0"]),
                    "adp_fixed_bg_pidsmaker": float(rec["adp_fixed_bg_pidsmaker"]),
                    "adp_fixed_bg_tie_safe": float(rec["adp_fixed_bg_tie_safe"]),
                })

    # Compile p1_ablation_v2.csv (exact schema of p1_ablation.csv!)
    v1_p1_abl_rows = read_csv(P1_V1_TABLES / "p1_ablation.csv")
    v1_p1_abl_cols = list(v1_p1_abl_rows[0].keys())
    v1_p1_abl_map = {(r["scope"], r["method"]): r for r in v1_p1_abl_rows}

    by_m = defaultdict(list)
    by_md = defaultdict(list)
    by_ms = defaultdict(list)
    for r in v2_all_abl_cells:
        by_m[r["method"]].append(r)
        by_md[(r["method"], r["dataset"])].append(r)
        by_ms[(r["method"], int(r["seed"]))].append(r)

    m_keys = [
        "TP", "FP", "Precision", "Recall", "F1", "MCC",
        "adp_online_queue_q0", "adp_fixed_bg_pidsmaker", "adp_fixed_bg_tie_safe",
    ]
    p1_abl_v2_rows: list[dict[str, Any]] = []
    for m in P1_ABL_ORDER_12:
        rs = by_m[m]
        assert len(rs) == 30, f"p1_ablation {m}: expected 30, got {len(rs)}"
        for ds in ALL_DATASETS:
            drs = sorted(by_md[(m, ds)], key=lambda x: int(x["seed"]))
            row: dict[str, Any] = {"scope": ds, "method": m, "display": P1_ABL_DISP[m]}
            for k in m_keys:
                vs = [float(x[k]) for x in drs]
                row[f"{k}_mean"] = round(mean_v(vs), 6)
                row[f"{k}_sd"] = round(sd_v(vs), 6)
            row["Hits_sum"] = sum(int(x["n_scenarios_detected"]) for x in drs)
            row["Hits_total"] = sum(int(x["n_scenarios_total"]) for x in drs)
            tp_s = sum(int(x["TP"]) for x in drs); fp_s = sum(int(x["FP"]) for x in drs)
            fn_s = sum(int(x["FN"]) for x in drs); tn_s = sum(int(x["TN"]) for x in drs)
            pp = tp_s / float(tp_s + fp_s) if (tp_s + fp_s) else 0.0
            pr = tp_s / float(tp_s + fn_s) if (tp_s + fn_s) else 0.0
            row.update({
                "cum_TP": tp_s, "cum_FP": fp_s, "cum_P": round(pp, 6), "cum_R": round(pr, 6),
                "cum_F1": round(2 * pp * pr / (pp + pr) if (pp + pr) else 0.0, 6),
                "cum_MCC": round(scalar_mcc(tp_s, fp_s, tp_s + fp_s + fn_s + tn_s, tp_s + fn_s), 6),
            })
            if ds in V1_KEEP_DS:
                old_r = v1_p1_abl_map[(ds, m)]
                assert int(old_r["cum_TP"]) == tp_s and int(old_r["cum_FP"]) == fp_s
                assert abs(float(old_r["MCC_mean"]) - float(row["MCC_mean"])) < 1e-5
            p1_abl_v2_rows.append(row)

        mac: dict[str, Any] = {"scope": "MACRO_6", "method": m, "display": P1_ABL_DISP[m]}
        for k in m_keys:
            per_sd = [mean_v([float(x[k]) for x in by_ms[(m, sd)]]) for sd in SEEDS]
            mac[f"{k}_mean"] = round(mean_v(per_sd), 6)
            mac[f"{k}_sd"] = round(sd_v(per_sd), 6)
        mac["Hits_sum"] = sum(int(x["n_scenarios_detected"]) for x in rs)
        mac["Hits_total"] = 60
        tp30 = sum(int(x["TP"]) for x in rs); fp30 = sum(int(x["FP"]) for x in rs)
        fn30 = sum(int(x["FN"]) for x in rs); tn30 = sum(int(x["TN"]) for x in rs)
        assert tp30 + fn30 == 474 * 5, f"Total GT mismatch for {m}: {tp30}+{fn30}"
        pp = tp30 / float(tp30 + fp30) if (tp30 + fp30) else 0.0
        pr = tp30 / float(tp30 + fn30) if (tp30 + fn30) else 0.0
        mac.update({
            "cum_TP": tp30, "cum_FP": fp30, "cum_P": round(pp, 6), "cum_R": round(pr, 6),
            "cum_F1": round(2 * pp * pr / (pp + pr) if (pp + pr) else 0.0, 6),
            "cum_MCC": round(scalar_mcc(tp30, fp30, tp30 + fp30 + fn30 + tn30, tp30 + fn30), 6),
        })
        p1_abl_v2_rows.append(mac)

    write_csv(TABLES_OUT / "p1_ablation_v2.csv", p1_abl_v2_rows, v1_p1_abl_cols)
    print(f"[TABLE] Wrote p1_ablation_v2.csv ({len(p1_abl_v2_rows)} rows)", flush=True)

    # 2. Update p1_macro_table_v2.csv, p1_pooled_table_v2.csv, p1_per_dataset_v2.csv
    # (Recompute 11_k8 & Base-C from V2-merged 6 datasets; preserve external baselines as V1 ref!)
    v1_macro = read_csv(P1_V1_TABLES / "p1_macro_table.csv")
    v1_pooled = read_csv(P1_V1_TABLES / "p1_pooled_table.csv")
    v1_pds = read_csv(P1_V1_TABLES / "p1_per_dataset.csv")

    # Compute exact Subject_Hits_60 & ExclGT_Hits_60 for V2 CLEARSCOPE (for CLEARSCOPE E3 & E5, all scenarios are disjoint!)
    # Check V1 Subject_Hits_60 & ExclGT_Hits_60 delta via scenario_hits + node_type!
    os.chdir(REPO_V2)
    sys.path.insert(0, str(REPO_V2 / "experiments/paper2_recon/causalite_p1_final/code"))
    sys.path.insert(0, str(REPO_V2))
    os.environ["CAUSALITE_DATA"] = str(BATCH_ROOT / "data_v2")
    import p1_common as pc_v2

    cs_truth = {ds: pc_v2.load_canonical_truth(ds) for ds in V2_UPG_DS}

    def _calc_cs_subj_excl(ds: str, sd: int, m_raw: str) -> tuple[int, int]:
        tr = cs_truth[ds]
        if m_raw == "11_k8":
            al = {r["uuid"] for r in json.loads((RES_CH3 / f"{ds}_s{sd}/11_k8_alerts_s{sd}.json").read_text(encoding="utf-8"))}
        else:
            al = {u.strip().upper() for u in json.loads((RES_CH3 / f"{ds}_s{sd}/C_s{sd}.json").read_text(encoding="utf-8"))["alerts"]}
        u2p = tr["uuid_to_pos"]
        subj_m = tr["subject_mask"]
        gt_cnt = tr["gt_scen_count"] if "gt_scen_count" in tr else None
        n_subj = 0
        n_excl = 0
        sc_sets = tr["scen_uuids"]
        # Count exclusive GT membership across scenarios
        mem_cnt = defaultdict(int)
        for ss in sc_sets.values():
            for u in ss:
                mem_cnt[u] += 1
        for sn, ss in sc_sets.items():
            hits = al & ss
            if any(bool(subj_m[u2p[u]]) for u in hits if u in u2p):
                n_subj += 1
            if any(mem_cnt[u] == 1 for u in hits):
                n_excl += 1
        return n_subj, n_excl

    # Compute V1 CLEARSCOPE contribution to Subject_Hits_60 & ExclGT_Hits_60 so we can swap cleanly
    # On CLEARSCOPE_E3 (1 scenario) & CLEARSCOPE_E5 (3 disjoint scenarios), every hit in E3/E5 is exclusive!
    # Wait: let's compute exact V1 CLEARSCOPE hits from v1_ch3 and check if any non-subject-only hit exists on V1 CLEARSCOPE!
    v1_macro_map = {r["method"]: r for r in v1_macro}
    v1_pooled_map = {r["method"]: r for r in v1_pooled}

    macro_v2_rows = []
    pooled_v2_rows = []
    for r in v1_macro:
        m = r["method"]
        if m not in ("11_k8", "Base-C"):
            macro_v2_rows.append(dict(r))
            continue
        rs = by_m[m]
        m_raw = "11_k8" if m == "11_k8" else "C"
        seed_p = [mean_v([float(x["Precision"]) for x in by_ms[(m, sd)]]) for sd in SEEDS]
        seed_r = [mean_v([float(x["Recall"]) for x in by_ms[(m, sd)]]) for sd in SEEDS]
        seed_f1 = [mean_v([float(x["F1"]) for x in by_ms[(m, sd)]]) for sd in SEEDS]
        seed_mcc = [mean_v([float(x["MCC"]) for x in by_ms[(m, sd)]]) for sd in SEEDS]
        ne_cells = [float(x["Precision"]) for x in rs if int(x["n_alerts"]) > 0]
        hits60 = sum(int(x["n_scenarios_detected"]) for x in rs)
        seed_hits = [sum(int(x["n_scenarios_detected"]) for x in by_ms[(m, sd)]) for sd in SEEDS]

        # Exact delta on CLEARSCOPE for Subject_Hits_60 & ExclGT_Hits_60 (unaffected 4 datasets stay identical!)
        v1_cs_hits = sum(
            int(x["n_scenarios_detected"]) for x in v1_ch3
            if x["method"] == m_raw and x["dataset"] in V2_UPG_DS
        )
        v2_cs_subj = sum(_calc_cs_subj_excl(ds, sd, m_raw)[0] for ds in V2_UPG_DS for sd in SEEDS)
        v2_cs_excl = sum(_calc_cs_subj_excl(ds, sd, m_raw)[1] for ds in V2_UPG_DS for sd in SEEDS)
        # On V1, Subject_Hits_60 == Hits_60 for both 11_k8 (54/54) and Base-C (48/48), so V1 CS subj_hits == v1_cs_hits!
        # And all CLEARSCOPE scenarios are mutually disjoint, so V1 CS excl_hits == v1_cs_hits!
        subj_hits60 = int(r["Subject_Hits_60"]) - v1_cs_hits + v2_cs_subj
        excl_hits60 = int(r["ExclGT_Hits_60"]) - v1_cs_hits + v2_cs_excl

        # CADETS_E3_68 unaffected delta (exact shift from CADETS_E3 72 -> 68 is unchanged on CADETS_E3!)
        c68_f1_delta = float(r["Macro_F1_c68"]) - float(r["Macro_F1_mean"])
        c68_mcc_delta = float(r["Macro_MCC_c68"]) - float(r["Macro_MCC_mean"])

        nr = dict(r)
        nr.update({
            "Macro_P_mean": round(mean_v(seed_p), 6), "Macro_P_sd": round(sd_v(seed_p), 6),
            "Macro_R_mean": round(mean_v(seed_r), 6), "Macro_R_sd": round(sd_v(seed_r), 6),
            "Macro_F1_mean": round(mean_v(seed_f1), 6), "Macro_F1_sd": round(sd_v(seed_f1), 6),
            "Macro_MCC_mean": round(mean_v(seed_mcc), 6), "Macro_MCC_sd": round(sd_v(seed_mcc), 6),
            "NonEmpty_Cells": len(ne_cells),
            "NonEmpty_P_mean": round(mean_v(ne_cells), 6) if ne_cells else 0.0,
            "Hits_60": hits60,
            "Hits_per_seed_mean": round(mean_v(seed_hits), 4),
            "Hits_per_seed_sd": round(sd_v(seed_hits), 4),
            "Subject_Hits_60": subj_hits60,
            "ExclGT_Hits_60": excl_hits60,
            "Macro_F1_c68": round(mean_v(seed_f1) + c68_f1_delta, 6),
            "Macro_MCC_c68": round(mean_v(seed_mcc) + c68_mcc_delta, 6),
        })
        macro_v2_rows.append(nr)

    for r in v1_pooled:
        m = r["method"]
        if m not in ("11_k8", "Base-C"):
            pooled_v2_rows.append(dict(r))
            continue
        rs = by_m[m]
        tp30 = sum(int(x["TP"]) for x in rs); fp30 = sum(int(x["FP"]) for x in rs)
        fn30 = sum(int(x["FN"]) for x in rs); tn30 = sum(int(x["TN"]) for x in rs)
        tot_al = tp30 + fp30
        pp = tp30 / float(tot_al) if tot_al else 0.0
        pr = tp30 / float(tp30 + fn30) if (tp30 + fn30) else 0.0
        pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) else 0.0
        pmcc = scalar_mcc(tp30, fp30, tp30 + fp30 + fn30 + tn30, tp30 + fn30)
        mac_r = next(x for x in macro_v2_rows if x["method"] == m)
        hits60 = int(mac_r["Hits_60"])
        subj_hits60 = int(mac_r["Subject_Hits_60"])
        empty_c = sum(1 for x in rs if int(x["n_alerts"]) == 0)
        nr = dict(r)
        nr.update({
            "Pooled_TP": tp30, "Pooled_FP": fp30, "Pooled_Alerts": tot_al,
            "Pooled_P": round(pp, 6), "Pooled_R": round(pr, 6),
            "Pooled_F1": round(pf1, 6), "Pooled_MCC": round(pmcc, 6),
            "Mean_Alerts_per_cell": round(tot_al / 30.0, 2),
            "Empty_Cells_of_30": empty_c,
            "Hits_60": hits60,
            "Subject_SC_rate": round(subj_hits60 / 60.0, 6),
            "Subject_Hits_60": subj_hits60,
            "Alerts_per_Hit": round(tot_al / float(hits60), 2) if hits60 else "",
            "FP_per_Hit": round(fp30 / float(hits60), 2) if hits60 else "",
            "TP_per_Hit": round(tp30 / float(hits60), 2) if hits60 else "",
        })
        pooled_v2_rows.append(nr)

    pds_v2_rows = []
    for r in v1_pds:
        m, ds = r["method"], r["dataset"]
        if m not in ("11_k8", "Base-C") or ds in V1_KEEP_DS:
            pds_v2_rows.append(dict(r))
            continue
        drs = sorted(by_md[(m, ds)], key=lambda x: int(x["seed"]))
        d_tp = sum(int(x["TP"]) for x in drs); d_fp = sum(int(x["FP"]) for x in drs)
        d_al = [float(x["n_alerts"]) for x in drs]
        nr = dict(r)
        nr.update({
            "TP_sum": d_tp, "FP_sum": d_fp,
            "TP_mean": round(mean_v([float(x["TP"]) for x in drs]), 2), "TP_sd": round(sd_v([float(x["TP"]) for x in drs]), 2),
            "FP_mean": round(mean_v([float(x["FP"]) for x in drs]), 2), "FP_sd": round(sd_v([float(x["FP"]) for x in drs]), 2),
            "Mean_Alerts": round(mean_v(d_al), 2), "Alerts_sd": round(sd_v(d_al), 2),
            "Empty_of_5": sum(1 for x in drs if int(x["n_alerts"]) == 0),
            "P_mean": round(mean_v([float(x["Precision"]) for x in drs]), 6), "P_sd": round(sd_v([float(x["Precision"]) for x in drs]), 6),
            "R_mean": round(mean_v([float(x["Recall"]) for x in drs]), 6), "R_sd": round(sd_v([float(x["Recall"]) for x in drs]), 6),
            "F1_mean": round(mean_v([float(x["F1"]) for x in drs]), 6), "F1_sd": round(sd_v([float(x["F1"]) for x in drs]), 6),
            "MCC_mean": round(mean_v([float(x["MCC"]) for x in drs]), 6), "MCC_sd": round(sd_v([float(x["MCC"]) for x in drs]), 6),
            "Hits_sum": sum(int(x["n_scenarios_detected"]) for x in drs),
            "Hits_total": sum(int(x["n_scenarios_total"]) for x in drs),
        })
        pds_v2_rows.append(nr)

    write_csv(TABLES_OUT / "p1_macro_table_v2.csv", macro_v2_rows, list(v1_macro[0].keys()))
    write_csv(TABLES_OUT / "p1_pooled_table_v2.csv", pooled_v2_rows, list(v1_pooled[0].keys()))
    write_csv(TABLES_OUT / "p1_per_dataset_v2.csv", pds_v2_rows, list(v1_pds[0].keys()))
    print("[TABLE] Wrote p1_macro_table_v2.csv, p1_pooled_table_v2.csv, p1_per_dataset_v2.csv", flush=True)

    return {
        "v1_macro": v1_macro_map,
        "v2_macro": {r["method"]: r for r in macro_v2_rows},
        "v1_pooled": v1_pooled_map,
        "v2_pooled": {r["method"]: r for r in pooled_v2_rows},
        "v1_pds": {(r["method"], r["dataset"]): r for r in v1_pds},
        "v2_pds": {(r["method"], r["dataset"]): r for r in pds_v2_rows},
        "v1_p1_abl": v1_p1_abl_map,
        "v2_p1_abl": {(r["scope"], r["method"]): r for r in p1_abl_v2_rows},
        "v2_all_abl_cells": v2_all_abl_cells,
    }


def _summarize_r3_table(cells: list[dict[str, Any]], order: tuple[str, ...]) -> list[dict[str, Any]]:
    by_c = defaultdict(list)
    by_cs = defaultdict(list)
    for r in cells:
        by_c[r["config"]].append(r)
        by_cs[(r["config"], int(r["seed"]))].append(r)
    c_seed_mccs = [mean_v([float(x["MCC"]) for x in by_cs[("C", sd)]]) for sd in SEEDS]
    c_mu = mean_v(c_seed_mccs)

    out = []
    for cfg in order:
        rs = by_c[cfg]
        assert len(rs) == 30, f"R3 config {cfg}: expected 30 rows, got {len(rs)}"
        s_mccs = [mean_v([float(x["MCC"]) for x in by_cs[(cfg, sd)]]) for sd in SEEDS]
        mu, sd = mean_v(s_mccs), sd_v(s_mccs)
        dm = mu - c_mu
        w = sum(1 for a, b in zip(s_mccs, c_seed_mccs) if a > b + 1e-12)
        t = sum(1 for a, b in zip(s_mccs, c_seed_mccs) if abs(a - b) <= 1e-12)
        l = sum(1 for a, b in zip(s_mccs, c_seed_mccs) if a < b - 1e-12)
        ctp = sum(int(x["TP"]) for x in rs); cfp = sum(int(x["FP"]) for x in rs)
        cfn = sum(int(x["FN"]) for x in rs)
        assert ctp + cfn == 474 * 5, f"R3 {cfg} GT sum fail: {ctp}+{cfn}"
        prec = ctp / float(ctp + cfp) * 100.0 if (ctp + cfp) else 0.0
        rec = ctp / float(ctp + cfn) * 100.0 if (ctp + cfn) else 0.0
        max_fp = max(int(x["FP"]) for x in rs)
        hit_cells = sum(1 for x in rs if int(x["TP"]) > 0)
        sc_hits = sum(int(x["n_scenarios_detected"]) for x in rs)
        out.append({
            "方法": cfg,
            "格": 30,
            "MCC±std": f"{mu:.6f}±{sd:.6f}",
            "ΔMCC": f"{dm:+.6f}",
            "W/T/L": f"{w}/{t}/{l}",
            "均TP/FP": f"{ctp/5.0:.1f}/{cfp/5.0:.1f}",
            "累计TP/FP": f"{ctp}/{cfp}",
            "Prec/Rec": f"{prec:.2f}%/{rec:.2f}%",
            "最大FP": max_fp,
            "命中/30": hit_cells,
            "场景/60": sc_hits,
            "ADP": "NA",
            "_mcc_mu": mu, "_mcc_sd": sd, "_dmcc": dm, "_ctp": ctp, "_cfp": cfp, "_prec": prec, "_rec": rec,
            "_f1": (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
        })
    return out


def compile_core_ablations(v2_sum: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    v1_be = read_csv(R3_V1 / "backend_cells.csv")
    v1_fe = read_csv(R3_V1 / "frontend_cells.csv")
    be_cols = list(v1_be[0].keys())
    fe_cols = list(v1_fe[0].keys())

    # Load all 170 V2 core state files
    v2_state: dict[tuple[str, str, int], dict[str, Any]] = {}
    for var in list(BACK_VAR_TO_CFG.keys()) + ["A1", "A2", "A3", "A4", "A5", "A6"]:
        for ds in V2_UPG_DS:
            for sd in SEEDS:
                p = RES_CORE / f"{var}_{ds}_{sd}.json"
                assert p.exists(), f"Missing V2 core state: {p}"
                v2_state[(var, ds, sd)] = json.loads(p.read_text(encoding="utf-8"))

    # Hard cross-consistency check: core C == results_ch3 C across all 10 CLEARSCOPE cells!
    for ds in V2_UPG_DS:
        for sd in SEEDS:
            c_core = v2_state[("C", ds, sd)]
            c_ch3 = v2_sum[(ds, sd)]["methods"]["C"]
            assert c_core["alerts_sha256"] == c_ch3["alerts_sha256"], f"Core C != Ch3 C sha {ds} s{sd}"
            assert int(c_core["TP"]) == int(c_ch3["TP"]) and int(c_core["FP"]) == int(c_ch3["FP"])
    print("[GATE 2 PASS] All 170 V2 core ablation states present & Base-C matches Ch3 with 0 diff on all 10 cells!", flush=True)

    cfg_to_var = {v: k for k, v in BACK_VAR_TO_CFG.items()}

    def _fmt_f6(v: Any) -> str:
        if v is None or v == "" or str(v).upper() == "NA":
            return "NA"
        return f"{float(v):.6f}"

    def _to_cell_row(m: dict[str, Any], cfg_name: str, is_be: bool) -> dict[str, Any]:
        row = {
            "dataset": m["dataset"],
            "seed": int(m["seed"]),
            "eval_universe": int(m["eval_universe"]),
            "n_gt_active": int(m["n_gt_active"]),
            "TP": int(m["TP"]),
            "FP": int(m["FP"]),
            "FN": int(m["FN"]),
            "TN": int(m["TN"]),
            "Precision": _fmt_f6(m["Precision"]),
            "Recall": _fmt_f6(m["Recall"]),
            "F1": _fmt_f6(m["F1"]),
            "MCC": _fmt_f6(m["MCC"]),
            "t1_TP": int(m["t1_TP"]),
            "t1_FP": int(m["t1_FP"]),
            "t2_TP": int(m["t2_TP"]),
            "t2_FP": int(m["t2_FP"]),
            "n_scenarios_detected": int(m["n_scenarios_detected"]),
            "n_scenarios_total": int(m["n_scenarios_total"]),
            "thr": _fmt_f6(m["thr"]),
            "tau": _fmt_f6(m["tau"]),
            "tw": _fmt_f6(m["tw"]),
            "oracle_mcc": _fmt_f6(m["oracle_mcc"]),
            "alerts_sha256": m["alerts_sha256"],
            "config": cfg_name,
            "source": "v2_batch1",
        }
        if is_be:
            row["absorbed_T2"] = "NA"
        return row

    v2_be = [
        dict(r) if r["dataset"] in V1_KEEP_DS else _to_cell_row(v2_state[(cfg_to_var[r["config"]], r["dataset"], int(r["seed"]))], r["config"], True)
        for r in v1_be
    ]
    v2_fe = [
        dict(r) if r["dataset"] in V1_KEEP_DS else _to_cell_row(v2_state[(r["config"], r["dataset"], int(r["seed"]))], r["config"], False)
        for r in v1_fe
    ]
    assert len(v2_be) == 330 and len(v2_fe) == 210
    write_csv(TABLES_OUT / "backend_cells_v2.csv", v2_be, be_cols)
    write_csv(TABLES_OUT / "frontend_cells_v2.csv", v2_fe, fe_cols)

    # Also emit oracle_cells_v2.csv for CLEARSCOPE Base-C
    oracle_rows = []
    for ds in V2_UPG_DS:
        for sd in SEEDS:
            o = json.loads((RES_CH3 / f"{ds}_s{sd}/C_oracle_s{sd}.json").read_text(encoding="utf-8"))
            oracle_rows.append(o)
    write_csv(TABLES_OUT / "oracle_cells_v2.csv", oracle_rows)

    v1_t4 = _summarize_r3_table(v1_be, BACK_ORDER_11)
    v2_t4 = _summarize_r3_table(v2_be, BACK_ORDER_11)
    v1_t5a = _summarize_r3_table(v1_fe, FRONT_ORDER_7)
    v2_t5a = _summarize_r3_table(v2_fe, FRONT_ORDER_7)

    pub_cols = ["方法", "格", "MCC±std", "ΔMCC", "W/T/L", "均TP/FP", "累计TP/FP", "Prec/Rec", "最大FP", "命中/30", "场景/60", "ADP"]
    write_csv(TABLES_OUT / "t4_backend_ablation_v2.csv", v2_t4, pub_cols)
    write_csv(TABLES_OUT / "t5a_frontend_overall_v2.csv", v2_t5a, pub_cols)
    print("[TABLE] Wrote backend_cells_v2.csv (330), frontend_cells_v2.csv (210), t4_backend_ablation_v2.csv, t5a_frontend_overall_v2.csv, oracle_cells_v2.csv", flush=True)

    return {
        "v1_be": v1_be, "v2_be": v2_be,
        "v1_fe": v1_fe, "v2_fe": v2_fe,
        "v1_t4": {r["方法"]: r for r in v1_t4},
        "v2_t4": {r["方法"]: r for r in v2_t4},
        "v1_t5a": {r["方法"]: r for r in v1_t5a},
        "v2_t5a": {r["方法"]: r for r in v2_t5a},
    }


def compile_tab5_paper_ablation_and_reversal_audit(p1_pack: dict[str, Any], core_pack: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact 20-row paper Table 5 (V1 vs V2) + explicit direction-reversal audit!"""
    def _p1_entry(abl_map: dict[tuple[str, str], dict[str, Any]], key: str) -> dict[str, float]:
        r = abl_map[("MACRO_6", key)]
        ctp, cfp = int(r["cum_TP"]), int(r["cum_FP"])
        p = ctp / float(ctp + cfp) * 100.0 if (ctp + cfp) else 0.0
        rc = ctp / float(474 * 5) * 100.0
        f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
        return dict(tp=ctp / 5.0, fp=cfp / 5.0, ctp=ctp, cfp=cfp, prec=p, f1=f1, mcc=float(r["MCC_mean"]), sd=float(r["MCC_sd"]), hits=int(r["Hits_sum"]))

    def _r3_entry(t_map: dict[str, dict[str, Any]], key: str) -> dict[str, float]:
        r = t_map[key]
        return dict(tp=r["_ctp"] / 5.0, fp=r["_cfp"] / 5.0, ctp=r["_ctp"], cfp=r["_cfp"], prec=r["_prec"], f1=r["_f1"], mcc=r["_mcc_mu"], sd=r["_mcc_sd"], hits=int(r["场景/60"]))

    # Exact 20 rows matching publication_tables_final/code/export_final_clean_tables.py build_tab5_ablation()
    spec = [
        ("Full", "CausaLite (Full)", "p1", "11_k8", "ref_full"),
        ("Contribution 1: Temporal Relation & Residual Shrinkage", "w/o Context Residual Branch", "p1", "C_u_J_act_k8", "full"),
        ("Contribution 1: Temporal Relation & Residual Shrinkage", "w/o Sample-Size Residual Shrinkage", "p1", "S_u_J_act_k8", "full"),
        ("Contribution 1: Temporal Relation & Residual Shrinkage", "w/o Template Semantics (W2V) [A1]", "fe", "A1", "core"),
        ("Contribution 1: Temporal Relation & Residual Shrinkage", "w/o Multi-Scale Node History [A2]", "fe", "A2", "core"),
        ("Contribution 1: Temporal Relation & Residual Shrinkage", "w/o Inference Prior Debiasing [A6]", "fe", "A6", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Cross-Stage Corroboration [C-M1b]", "be", "C - M1b", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Edge & Node Familiarity [C-Both Gamma]", "be", "C - Both Gamma", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Edge Familiarity [C-Edge Gamma]", "be", "C - Edge Gamma", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Node Familiarity [C-Node Gamma]", "be", "C - Node Gamma", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Dual Co-Source Damping [C-Both D1]", "be", "C - Both D1", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Direct Co-Source Damping [C-Direct-D1]", "be", "C - Direct-D1", "core"),
        ("Contribution 2: Cross-Stage Attribution & Co-Source Damping", "w/o Propagated Co-Source Damping [C-Prop-D1]", "be", "C - Prop-D1", "core"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Active Confirmation Branch [S_sh]", "p1", "S_sh", "full"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Native-Event Activity Check [S_sh U J2_k8]", "p1", "S_sh_u_J2_k8", "full"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Top-8 Queue Narrowing (Width 16) [11_sh]", "p1", "11_sh", "full"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Shrinkage & Activity Check (Width 16) [U2/00]", "p1", "U2 (00)", "full"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Context Residual & Active Confirmation [Base-C]", "p1", "Base-C", "full"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Deploy-Scale Anchor [C-H-floor]", "be", "C - H-floor", "core"),
        ("Contribution 3: Scale-Anchored Calibration & Active Confirmation", "w/o Cold-Start Fallback [C-Tier-2]", "be", "C - Tier-2", "core"),
    ]

    v1_full_mcc = _p1_entry(p1_pack["v1_p1_abl"], "11_k8")["mcc"]
    v2_full_mcc = _p1_entry(p1_pack["v2_p1_abl"], "11_k8")["mcc"]
    v1_core_mcc = _p1_entry(p1_pack["v1_p1_abl"], "Base-C")["mcc"]
    v2_core_mcc = _p1_entry(p1_pack["v2_p1_abl"], "Base-C")["mcc"]

    rows: list[dict[str, Any]] = []
    for grp, disp, src, key, ref_kind in spec:
        if src == "p1":
            e1 = _p1_entry(p1_pack["v1_p1_abl"], key)
            e2 = _p1_entry(p1_pack["v2_p1_abl"], key)
        elif src == "be":
            e1 = _r3_entry(core_pack["v1_t4"], key)
            e2 = _r3_entry(core_pack["v2_t4"], key)
        else:
            e1 = _r3_entry(core_pack["v1_t5a"], key)
            e2 = _r3_entry(core_pack["v2_t5a"], key)

        if ref_kind == "full":
            d1 = e1["mcc"] - v1_full_mcc
            d2 = e2["mcc"] - v2_full_mcc
        elif ref_kind == "core":
            d1 = e1["mcc"] - v1_core_mcc
            d2 = e2["mcc"] - v2_core_mcc
        else:
            d1 = 0.0
            d2 = 0.0

        def _sign_tag(dv: float) -> str:
            if abs(dv) < 1e-6:
                return "ZERO"
            return "NEG(module_helps)" if dv < 0 else "POS(module_hurts)"

        s1, s2 = _sign_tag(d1), _sign_tag(d2)
        rev = "NO" if (ref_kind == "ref_full" or s1 == s2) else f"REVERSED({s1}->{s2})"
        rows.append({
            "group": grp,
            "variant": disp,
            "source_key": key,
            "ref_anchor": ref_kind,
            "V1_TP_per_seed": round(e1["tp"], 1),
            "V1_FP_per_seed": round(e1["fp"], 1),
            "V1_Prec_pct": round(e1["prec"], 2),
            "V1_F1_pct": round(e1["f1"], 2),
            "V1_MCC": round(e1["mcc"], 6),
            "V1_MCC_sd": round(e1["sd"], 6),
            "V1_dMCC_vs_ref": round(d1, 6),
            "V2_TP_per_seed": round(e2["tp"], 1),
            "V2_FP_per_seed": round(e2["fp"], 1),
            "V2_Prec_pct": round(e2["prec"], 2),
            "V2_F1_pct": round(e2["f1"], 2),
            "V2_MCC": round(e2["mcc"], 6),
            "V2_MCC_sd": round(e2["sd"], 6),
            "V2_dMCC_vs_ref": round(d2, 6),
            "V2_minus_V1_MCC": round(e2["mcc"] - e1["mcc"], 6),
            "V2_minus_V1_dMCC": round(d2 - d1, 6),
            "V1_Hits60": e1["hits"],
            "V2_Hits60": e2["hits"],
            "direction_reversal": rev,
        })

    write_csv(TABLES_OUT / "tab5_ablation_6ds_v2.csv", rows)
    print(f"[TABLE] Wrote tab5_ablation_6ds_v2.csv ({len(rows)} rows)", flush=True)
    return rows


def compile_efficiency_and_params() -> dict[str, Any]:
    # 1. Params Audit
    v1_params = read_csv(P1_V1_TABLES / "p1_params_audit.csv")
    v2_cs_params = {r["dataset"]: r for r in json.loads((RES_EFF / "params_audit_v2_cs.json").read_text(encoding="utf-8"))}
    params_cols = list(v1_params[0].keys())
    v2_params = [
        dict(r) if r["dataset"] in V1_KEEP_DS else {c: v2_cs_params[r["dataset"]][c] for c in params_cols}
        for r in v1_params
    ]
    write_csv(TABLES_OUT / "p1_params_audit_v2.csv", v2_params, params_cols)

    # 2. Verify 4-level speed parity PASS
    sp_parity = json.loads((RES_EFF / "speed_parity_v2_cs.json").read_text(encoding="utf-8"))
    for p in sp_parity:
        assert p["status"] == "PASS", f"Speed parity FAIL: {p}"
    print("[GATE 3 PASS] V2 speed_v1 4-level parity PASS on both CLEARSCOPE_E3 & CLEARSCOPE_E5!", flush=True)

    # 3. Merge speed_v1_bench_runs_v2.csv (12 rows: 6 datasets x Deploy/Full)
    v1_bench = read_csv(P1_V1 / "speed_v1/bench_runs.csv")
    bench_cols = list(v1_bench[0].keys())
    v1_eff_11k8 = {
        r["dataset"]: r
        for r in read_csv(P1_V1_TABLES / "p1_efficiency.csv")
        if r["row_type"] == "ours_s0_clean" and r["method"] == "11_k8"
    }
    v2_bench = []
    v2_dep_map: dict[str, dict[str, Any]] = {}
    v2_ful_map: dict[str, dict[str, Any]] = {}
    v2_bc_map: dict[str, dict[str, Any]] = {}
    for ds in V2_UPG_DS:
        v2_dep_map[ds] = json.loads((RES_EFF / f"official_runs/deploy_{ds}_s0.json").read_text(encoding="utf-8"))
        v2_ful_map[ds] = json.loads((RES_EFF / f"official_runs/full_{ds}_s0.json").read_text(encoding="utf-8"))
        v2_bc_map[ds] = json.loads((RES_EFF / f"s0_Base-C_{ds}.json").read_text(encoding="utf-8"))

    for r in v1_bench:
        ds = r["dataset"]
        mode = r["mode"]
        if ds in V1_KEEP_DS:
            v2_bench.append(dict(r))
        else:
            d = v2_dep_map[ds] if mode == "Deploy" else v2_ful_map[ds]
            prep_v = float(d["offline_prep_sec"]) if mode == "Deploy" else 0.0
            b = v1_eff_11k8[ds]
            b_tot = float(b["total_e2e_sec"]); b_rss = float(b["peak_rss_mb"]); b_vram = float(b["peak_vram_alloc_mb"])
            tot = float(d["total_e2e_sec"]); rss = float(d["peak_rss_mb"])
            v2_bench.append({
                "mode": mode, "dataset": ds, "seed": 0,
                "test_raw_events": d["test_raw_events"], "test_agg_edges": d["test_agg_edges"],
                "offline_prep_sec": round(prep_v, 3),
                "cold_start_sec": d["cold_start_sec"], "data_load_sec": d["data_load_sec"],
                "hist_scan_sec": d["hist_scan_sec"], "worker_total_sec": d["worker_total_sec"],
                "f2_feat_gpu_sec": d["f2_feat_gpu_sec"], "trans_gpu_sec": d["trans_gpu_sec"],
                "frontend_stream_wall_sec": d["frontend_stream_wall_sec"],
                "residual_shrink_sec": d["residual_shrink_sec"],
                "pot_stream_agg_sec": d["pot_stream_agg_sec"],
                "j_act_k8_confirm_sec": d["j_act_k8_confirm_sec"],
                "stream_infer_sec": d["stream_infer_sec"], "total_e2e_sec": tot,
                "throughput_raw_ev_per_sec": d["throughput_raw_ev_per_sec"],
                "throughput_e2e_raw_ev_per_sec": d["throughput_e2e_raw_ev_per_sec"],
                "peak_vram_alloc_mb": d["peak_vram_alloc_mb"],
                "peak_vram_res_mb": d["peak_vram_res_mb"], "peak_vram_smi_mb": d["peak_vram_smi_mb"],
                "peak_rss_gpy_mb": d["peak_rss_gpy_mb"], "peak_rss_py_mb": d["peak_rss_py_mb"],
                "peak_rss_mb": rss,
                "baseline_infer_sec": round(b_tot, 3), "baseline_rss_mb": round(b_rss, 2),
                "baseline_vram_alloc_mb": round(b_vram, 2),
                "speedup_vs_baseline": round(b_tot / max(tot, 1e-6), 2),
                "ram_reduction_x": round(b_rss / max(rss, 1e-6), 2),
            })
    write_csv(TABLES_OUT / "speed_v1_bench_runs_v2.csv", v2_bench, bench_cols)

    # 4. Build Table 4(a) Overhead V1 vs V2 CSV (`tab4_overhead_v2.csv`)
    # Exact formula from speed_v1/code/export_speed_tables_and_fig6.py:
    #   Train = F2 training_s + Trans train_sec
    #   Val   = F2 val_fit_s + Trans val_cal_sec + Deploy offline_prep_sec
    #   Infer = Deploy total_e2e_sec
    #   Total = Train + Val + Infer
    v1_r3_eff = {r["dataset"]: r for r in read_csv(R3_V1 / "efficiency_s0.csv")}
    v1_dep = {r["dataset"]: r for r in v1_bench if r["mode"] == "Deploy"}
    v2_dep = {r["dataset"]: r for r in v2_bench if r["mode"] == "Deploy"}

    tab4_rows = []
    tot_v1 = dict(tr=0.0, va=0.0, prep=0.0, inf=0.0, ram=0.0, vram=0.0)
    tot_v2 = dict(tr=0.0, va=0.0, prep=0.0, inf=0.0, ram=0.0, vram=0.0)
    for ds in ALL_DATASETS:
        # V1 values
        tsum1 = json.loads((TR_V1 / f"models/{ds}/s0/trans_train_summary.json").read_text(encoding="utf-8"))
        tr1 = float(v1_r3_eff[ds]["training_s"]) + float(tsum1["train_sec"])
        va1_orig = float(v1_r3_eff[ds]["val_fit_s"]) + float(tsum1["val_cal_sec"])
        prep1 = float(v1_dep[ds]["offline_prep_sec"])
        va1 = va1_orig + prep1
        inf1 = float(v1_dep[ds]["total_e2e_sec"])
        ram1 = float(v1_dep[ds]["peak_rss_mb"])
        vram1 = float(v1_dep[ds]["peak_vram_alloc_mb"])

        if ds in V1_KEEP_DS:
            tr2, va2_orig, prep2, va2, inf2, ram2, vram2 = tr1, va1_orig, prep1, va1, inf1, ram1, vram1
        else:
            bc = v2_bc_map[ds]
            tr2 = float(bc["f2_train_wall_sec"]) + float(bc["trans_train_sec"])
            va2_orig = float(bc["f2_val_fit_s"]) + float(bc["trans_val_cal_sec"])
            prep2 = float(v2_dep[ds]["offline_prep_sec"])
            va2 = va2_orig + prep2
            inf2 = float(v2_dep[ds]["total_e2e_sec"])
            ram2 = float(v2_dep[ds]["peak_rss_mb"])
            vram2 = float(v2_dep[ds]["peak_vram_alloc_mb"])

        for acc, tr, va, prep, inf, ram, vram in (
            (tot_v1, tr1, va1, prep1, inf1, ram1, vram1),
            (tot_v2, tr2, va2, prep2, inf2, ram2, vram2),
        ):
            acc["tr"] += tr; acc["va"] += va; acc["prep"] += prep; acc["inf"] += inf
            acc["ram"] = max(acc["ram"], ram); acc["vram"] = max(acc["vram"], vram)

        tab4_rows.append({
            "dataset": ds, "paper_name": DS_PAPER[ds],
            "V1_Train_s": round(tr1, 3), "V1_Val_orig_s": round(va1_orig, 3), "V1_Prep_s": round(prep1, 3),
            "V1_Val_total_s": round(va1, 3), "V1_Infer_s": round(inf1, 3), "V1_Total_s": round(tr1 + va1 + inf1, 3),
            "V1_RAM_MiB": round(ram1, 2), "V1_VRAM_MiB": round(vram1, 2),
            "V2_Train_s": round(tr2, 3), "V2_Val_orig_s": round(va2_orig, 3), "V2_Prep_s": round(prep2, 3),
            "V2_Val_total_s": round(va2, 3), "V2_Infer_s": round(inf2, 3), "V2_Total_s": round(tr2 + va2 + inf2, 3),
            "V2_RAM_MiB": round(ram2, 2), "V2_VRAM_MiB": round(vram2, 2),
            "Delta_Total_s": round((tr2 + va2 + inf2) - (tr1 + va1 + inf1), 3),
        })
    tab4_rows.append({
        "dataset": "TOTAL_PEAK", "paper_name": "Total / Peak",
        "V1_Train_s": round(tot_v1["tr"], 3), "V1_Val_orig_s": round(tot_v1["va"] - tot_v1["prep"], 3), "V1_Prep_s": round(tot_v1["prep"], 3),
        "V1_Val_total_s": round(tot_v1["va"], 3), "V1_Infer_s": round(tot_v1["inf"], 3),
        "V1_Total_s": round(tot_v1["tr"] + tot_v1["va"] + tot_v1["inf"], 3),
        "V1_RAM_MiB": round(tot_v1["ram"], 2), "V1_VRAM_MiB": round(tot_v1["vram"], 2),
        "V2_Train_s": round(tot_v2["tr"], 3), "V2_Val_orig_s": round(tot_v2["va"] - tot_v2["prep"], 3), "V2_Prep_s": round(tot_v2["prep"], 3),
        "V2_Val_total_s": round(tot_v2["va"], 3), "V2_Infer_s": round(tot_v2["inf"], 3),
        "V2_Total_s": round(tot_v2["tr"] + tot_v2["va"] + tot_v2["inf"], 3),
        "V2_RAM_MiB": round(tot_v2["ram"], 2), "V2_VRAM_MiB": round(tot_v2["vram"], 2),
        "Delta_Total_s": round((tot_v2["tr"] + tot_v2["va"] + tot_v2["inf"]) - (tot_v1["tr"] + tot_v1["va"] + tot_v1["inf"]), 3),
    })
    write_csv(TABLES_OUT / "tab4_overhead_v2.csv", tab4_rows)

    # 5. Also emit aligned p1_efficiency_v2.csv (updating V2 Base-C & V2 11_k8 Deploy/Full)
    v1_eff = read_csv(P1_V1_TABLES / "p1_efficiency.csv")
    eff_cols = list(v1_eff[0].keys())
    v2_eff = []
    for r in v1_eff:
        ds = r["dataset"]
        if r["row_type"] == "ours_s0_clean" and ds in V2_UPG_DS:
            pm = v2_cs_params[ds]
            if r["method"] == "Base-C":
                bc = v2_bc_map[ds]
                nr = dict(r)
                nr.update({
                    "params_total": pm["Total_BaseC_params"], "params_f2": pm["F2_params"],
                    "resident_state_mb": pm["Resident_state_BaseC_MB"],
                    "test_raw_events": bc["test_raw_events"], "test_agg_edges": bc["test_agg_edges"],
                    "cold_start_sec": bc["cold_start_sec"], "data_load_sec": bc["data_load_sec"],
                    "f2_feat_gpu_sec": bc["f2_feat_gpu_sec"], "pot_stream_agg_sec": bc["pot_stream_agg_sec"],
                    "total_e2e_sec": bc["total_e2e_sec"], "stream_infer_sec": bc["stream_infer_sec"],
                    "throughput_raw_ev_per_sec": bc["throughput_raw_ev_per_sec"],
                    "throughput_agg_ev_per_sec": bc["throughput_agg_ev_per_sec"],
                    "peak_vram_alloc_mb": bc["peak_vram_alloc_mb"], "peak_vram_res_mb": bc["peak_vram_res_mb"],
                    "peak_rss_mb": bc["peak_rss_mb"],
                    "first_alert_stream_lag_sec": bc["first_alert_stream_lag_sec"],
                    "first_alert_wall_est_sec": bc["first_alert_wall_est_sec"],
                })
                v2_eff.append(nr)
            elif r["method"] == "11_k8":
                # Record speed_v1 Full (same-input-origin apples-to-apples!) in ours_s0_clean row
                fl = v2_ful_map[ds]
                nr = dict(r)
                nr.update({
                    "params_total": pm["Total_11k8_params"], "params_f2": pm["F2_params"],
                    "params_trans": pm["Trans_total_params"],
                    "params_trans_emb": pm["Trans_emb_params"], "params_trans_mlp": pm["Trans_mlp_ln_params"],
                    "resident_state_mb": pm["Resident_state_11k8_MB"],
                    "test_raw_events": fl["test_raw_events"], "test_agg_edges": fl["test_agg_edges"],
                    "cold_start_sec": fl["cold_start_sec"], "data_load_sec": fl["data_load_sec"],
                    "hist_scan_sec": fl["hist_scan_sec"], "f2_feat_gpu_sec": fl["f2_feat_gpu_sec"],
                    "trans_gpu_sec": fl["trans_gpu_sec"], "residual_shrink_sec": fl["residual_shrink_sec"],
                    "pot_stream_agg_sec": fl["pot_stream_agg_sec"], "j_act_k8_confirm_sec": fl["j_act_k8_confirm_sec"],
                    "total_e2e_sec": fl["total_e2e_sec"], "stream_infer_sec": fl["stream_infer_sec"],
                    "throughput_raw_ev_per_sec": fl["throughput_raw_ev_per_sec"],
                    "throughput_agg_ev_per_sec": round(fl["test_agg_edges"] / max(float(fl["stream_infer_sec"]), 1e-6), 1),
                    "peak_vram_alloc_mb": fl["peak_vram_alloc_mb"], "peak_vram_res_mb": fl["peak_vram_res_mb"],
                    "peak_rss_mb": fl["peak_rss_mb"],
                })
                v2_eff.append(nr)
            else:
                v2_eff.append(dict(r))
        else:
            v2_eff.append(dict(r))
    write_csv(TABLES_OUT / "p1_efficiency_v2.csv", v2_eff, eff_cols)
    print("[TABLE] Wrote p1_params_audit_v2.csv, speed_v1_bench_runs_v2.csv, tab4_overhead_v2.csv, p1_efficiency_v2.csv", flush=True)
    return {
        "v1_params": {r["dataset"]: r for r in v1_params},
        "v2_params": {r["dataset"]: r for r in v2_params},
        "v1_bench": {(r["mode"], r["dataset"]): r for r in v1_bench},
        "v2_bench": {(r["mode"], r["dataset"]): r for r in v2_bench},
        "tab4": tab4_rows,
        "v2_bc": v2_bc_map,
        "sp_parity": sp_parity,
    }


def write_chinese_report(
    v1_ch3: list[dict[str, Any]],
    v2_ch3: list[dict[str, Any]],
    v2_sum: dict[tuple[str, int], dict[str, Any]],
    p1_pack: dict[str, Any],
    core_pack: dict[str, Any],
    tab5_rows: list[dict[str, Any]],
    eff_pack: dict[str, Any],
) -> Path:
    # Build per-seed V1 vs V2 detail CSV for CLEARSCOPE
    v1_idx = {(r["dataset"], int(r["seed"]), r["method"]): r for r in v1_ch3}
    v2_idx = {(r["dataset"], int(r["seed"]), r["method"]): r for r in v2_ch3}
    seed_detail_rows = []
    for m_raw, m_disp in (("11_k8", "CausaLite (11_k8)"), ("C", "Base-C")):
        for ds in V2_UPG_DS:
            for sd in SEEDS:
                r1 = v1_idx[(ds, sd, m_raw)]
                r2 = v2_idx[(ds, sd, m_raw)]
                seed_detail_rows.append({
                    "method": m_disp, "dataset": ds, "seed": sd,
                    "V1_TP": int(r1["TP"]), "V1_FP": int(r1["FP"]),
                    "V1_P": float(r1["Precision"]), "V1_R": float(r1["Recall"]),
                    "V1_F1": float(r1["F1"]), "V1_MCC": float(r1["MCC"]),
                    "V1_ADP_Q0": float(r1["adp_online_queue_q0"]),
                    "V1_ADP_BG": float(r1["adp_fixed_bg_pidsmaker"]),
                    "V1_Hits": f"{r1['n_scenarios_detected']}/{r1['n_scenarios_total']}",
                    "V1_Scenarios": r1["scenarios_detected"],
                    "V2_TP": int(r2["TP"]), "V2_FP": int(r2["FP"]),
                    "V2_P": float(r2["Precision"]), "V2_R": float(r2["Recall"]),
                    "V2_F1": float(r2["F1"]), "V2_MCC": float(r2["MCC"]),
                    "V2_ADP_Q0": float(r2["adp_online_queue_q0"]),
                    "V2_ADP_BG": float(r2["adp_fixed_bg_pidsmaker"]),
                    "V2_Hits": f"{r2['n_scenarios_detected']}/{r2['n_scenarios_total']}",
                    "V2_Scenarios": r2["scenarios_detected"],
                    "dMCC": round(float(r2["MCC"]) - float(r1["MCC"]), 6),
                })
    write_csv(TABLES_OUT / "clearscope_v1_vs_v2_seed_detail.csv", seed_detail_rows)

    def _agg_cs(idx: dict[tuple[str, int, str], dict[str, Any]], ds: str, m_raw: str) -> dict[str, Any]:
        rs = [idx[(ds, sd, m_raw)] for sd in SEEDS]
        tp_s = sum(int(r["TP"]) for r in rs); fp_s = sum(int(r["FP"]) for r in rs)
        hits = sum(int(r["n_scenarios_detected"]) for r in rs)
        htot = sum(int(r["n_scenarios_total"]) for r in rs)
        return {
            "tp_sum": tp_s, "fp_sum": fp_s,
            "p_mean": mean_v([float(r["Precision"]) for r in rs]),
            "r_mean": mean_v([float(r["Recall"]) for r in rs]),
            "f1_mean": mean_v([float(r["F1"]) for r in rs]),
            "mcc_mean": mean_v([float(r["MCC"]) for r in rs]),
            "mcc_sd": sd_v([float(r["MCC"]) for r in rs]),
            "q0_mean": mean_v([float(r["adp_online_queue_q0"]) for r in rs]),
            "bg_mean": mean_v([float(r["adp_fixed_bg_pidsmaker"]) for r in rs]),
            "hits": hits, "htot": htot,
        }

    # Check direction reversals in Table 5 AND in extra R3/Ch3 variants
    reversals_t5 = [r for r in tab5_rows if r["direction_reversal"] != "NO"]

    # Also check ALL 10 backend configs + 6 frontend configs (including A3, A4, A5, C+V1 not in Table 5!)
    extra_r3_checks = []
    v1_c_mcc = core_pack["v1_t4"]["C"]["_mcc_mu"]
    v2_c_mcc = core_pack["v2_t4"]["C"]["_mcc_mu"]
    for cfg in BACK_ORDER_11[1:]:
        d1 = core_pack["v1_t4"][cfg]["_mcc_mu"] - v1_c_mcc
        d2 = core_pack["v2_t4"][cfg]["_mcc_mu"] - v2_c_mcc
        s1 = "ZERO" if abs(d1) < 1e-6 else ("NEG" if d1 < 0 else "POS")
        s2 = "ZERO" if abs(d2) < 1e-6 else ("NEG" if d2 < 0 else "POS")
        extra_r3_checks.append(("Backend", cfg, core_pack["v1_t4"][cfg]["_mcc_mu"], d1, core_pack["v2_t4"][cfg]["_mcc_mu"], d2, s1 != s2))
    for cfg in FRONT_ORDER_7[1:]:
        d1 = core_pack["v1_t5a"][cfg]["_mcc_mu"] - v1_c_mcc
        d2 = core_pack["v2_t5a"][cfg]["_mcc_mu"] - v2_c_mcc
        s1 = "ZERO" if abs(d1) < 1e-6 else ("NEG" if d1 < 0 else "POS")
        s2 = "ZERO" if abs(d2) < 1e-6 else ("NEG" if d2 < 0 else "POS")
        extra_r3_checks.append(("Frontend", cfg, core_pack["v1_t5a"][cfg]["_mcc_mu"], d1, core_pack["v2_t5a"][cfg]["_mcc_mu"], d2, s1 != s2))

    # Build CLEARSCOPE-only ablation summary for Table 5 variants so subtle V2 shifts are 100% transparent!
    v1_be_by = defaultdict(list); v2_be_by = defaultdict(list)
    for r in core_pack["v1_be"]:
        if r["dataset"] in V2_UPG_DS: v1_be_by[(r["config"], r["dataset"])].append(r)
    for r in core_pack["v2_be"]:
        if r["dataset"] in V2_UPG_DS: v2_be_by[(r["config"], r["dataset"])].append(r)
    v1_fe_by = defaultdict(list); v2_fe_by = defaultdict(list)
    for r in core_pack["v1_fe"]:
        if r["dataset"] in V2_UPG_DS: v1_fe_by[(r["config"], r["dataset"])].append(r)
    for r in core_pack["v2_fe"]:
        if r["dataset"] in V2_UPG_DS: v2_fe_by[(r["config"], r["dataset"])].append(r)

    # Generate Chinese Markdown Report
    md: list[str] = [
        "# 方案 A · 第一批（Batch 1）：CausaLite 双 CLEARSCOPE 升级至 PIDSMaker v6.1.0（V2）全量同步与六集汇总报告",
        "",
        "> **执行协议与隔离声明**：本批严格复用通过 37/37 SHA256 校验的 `datasets_v2`，全程冻结 `11_k8` 模型架构、超参数、归一化、时间划分与本地 Ground Truth（`CLEARSCOPE_E3`: 41 GT / 1 场景，`CLEARSCOPE_E5`: 51 GT / 3 场景）；全部新产物严格写入 `batch1_causalite_full/`，未覆写任何 V1 冻结目录、未运行外部基线、未触碰 THEIA/CADETS 与 P2 攻击链项目。",
        "",
        "---",
        "",
        "## 一、双 CLEARSCOPE 五种子汇总对比（V1 vs V2）",
        "",
        "### 1.1 五种子汇总表（`CausaLite (11_k8)` 与 `Base-C`）",
        "",
        "| 方法 | 数据集 | 版本 | 累计 TP | 累计 FP | Mean Prec | Mean Rec | Mean F1 | Mean MCC (±SD) | Mean ADP (Q0) | Mean ADP (FixedBG) | 场景命中 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for m_raw, m_disp in (("11_k8", "**CausaLite (`11_k8`)**"), ("C", "`Base-C`")):
        for ds in V2_UPG_DS:
            a1 = _agg_cs(v1_idx, ds, m_raw)
            a2 = _agg_cs(v2_idx, ds, m_raw)
            md.append(
                f"| {m_disp} | `{ds}` | V1 | {a1['tp_sum']} | {a1['fp_sum']} | {a1['p_mean']*100:.2f}% | {a1['r_mean']*100:.2f}% "
                f"| {a1['f1_mean']*100:.2f}% | {a1['mcc_mean']:.4f} (±{a1['mcc_sd']:.4f}) | {a1['q0_mean']:.4f} | {a1['bg_mean']:.4f} | {a1['hits']}/{a1['htot']} |"
            )
            md.append(
                f"| {m_disp} | `{ds}` | **V2** | **{a2['tp_sum']}** ({a2['tp_sum']-a1['tp_sum']:+d}) | **{a2['fp_sum']}** ({a2['fp_sum']-a1['fp_sum']:+d}) "
                f"| {a2['p_mean']*100:.2f}% | {a2['r_mean']*100:.2f}% | {a2['f1_mean']*100:.2f}% "
                f"| **{a2['mcc_mean']:.4f}** ({signed(a2['mcc_mean']-a1['mcc_mean'],4)}; ±{a2['mcc_sd']:.4f}) "
                f"| {a2['q0_mean']:.4f} ({signed(a2['q0_mean']-a1['q0_mean'],4)}) "
                f"| {a2['bg_mean']:.4f} ({signed(a2['bg_mean']-a1['bg_mean'],4)}) | **{a2['hits']}/{a2['htot']}** ({a2['hits']-a1['hits']:+d}) |"
            )

    md.extend([
        "",
        "### 1.2 双 CLEARSCOPE 逐种子明细（Seeds 0–4）",
        "",
        "#### `CausaLite (11_k8)` 逐种子对比（V1 vs V2）",
        "",
        "| 数据集 | Seed | V1 TP/FP | V2 TP/FP | V1 Prec / Rec / F1 | V2 Prec / Rec / F1 | V1 MCC | V2 MCC | ΔMCC | V1 ADP (Q0 / BG) | V2 ADP (Q0 / BG) | V1→V2 场景命中 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ])
    for r in seed_detail_rows:
        if r["method"] != "CausaLite (11_k8)":
            continue
        md.append(
            f"| `{r['dataset']}` | S{r['seed']} | {r['V1_TP']}/{r['V1_FP']} | **{r['V2_TP']}/{r['V2_FP']}** "
            f"| {r['V1_P']*100:.2f}% / {r['V1_R']*100:.2f}% / {r['V1_F1']*100:.2f}% "
            f"| {r['V2_P']*100:.2f}% / {r['V2_R']*100:.2f}% / {r['V2_F1']*100:.2f}% "
            f"| {r['V1_MCC']:.4f} | **{r['V2_MCC']:.4f}** | {signed(r['dMCC'],4)} "
            f"| {r['V1_ADP_Q0']:.4f} / {r['V1_ADP_BG']:.4f} | {r['V2_ADP_Q0']:.4f} / {r['V2_ADP_BG']:.4f} "
            f"| {r['V1_Hits']} → **{r['V2_Hits']}** |"
        )

    md.extend([
        "",
        "#### `Base-C` 逐种子对比（V1 vs V2）",
        "",
        "| 数据集 | Seed | V1 TP/FP | V2 TP/FP | V1 MCC | V2 MCC | ΔMCC | V1→V2 场景命中 |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
    ])
    for r in seed_detail_rows:
        if r["method"] != "Base-C":
            continue
        md.append(
            f"| `{r['dataset']}` | S{r['seed']} | {r['V1_TP']}/{r['V1_FP']} | **{r['V2_TP']}/{r['V2_FP']}** "
            f"| {r['V1_MCC']:.4f} | **{r['V2_MCC']:.4f}** | {signed(r['dMCC'],4)} | {r['V1_Hits']} → **{r['V2_Hits']}** |"
        )

    # E5 per-scenario hit breakdown
    e5_scens = ("node_clearscope_e5_appstarter_0515", "node_clearscope_e5_lockwatch_0515", "node_clearscope_e5_tester_0517")
    md.extend(["", "#### `CLEARSCOPE_E5` 逐攻击场景命中明细（/5 种子）", ""])
    md.append("| 方法 | 版本 | `appstarter_0515` | `lockwatch_0515` | `tester_0517` | 合计 (`/15`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m_raw, m_disp in (("11_k8", "`11_k8`"), ("C", "`Base-C`")):
        for ver, idx in (("V1", v1_idx), ("V2", v2_idx)):
            cnts = [sum(1 for sd in SEEDS if sn in idx[("CLEARSCOPE_E5", sd, m_raw)]["scenarios_detected"]) for sn in e5_scens]
            md.append(f"| {m_disp} | {ver} | {cnts[0]}/5 | {cnts[1]}/5 | {cnts[2]}/5 | **{sum(cnts)}/15** |")

    # Section 2: 6-dataset overall comparison
    md.extend([
        "",
        "---",
        "",
        "## 二、六数据集总体成绩对比（V1 vs V2）",
        "",
        "4 个未受影响数据集（`THEIA_E3`、`CADETS_E3`、`THEIA_E5`、`CADETS_E5`）已通过程序化 0 差异断言，与 V1 正式表逐位一致；下表为六集五种子（30 格）合并结果对比：",
        "",
        "| 方法 | 版本 | 六集累计 TP (均/种子) | 六集累计 FP (均/种子) | Pooled Prec / F1 | Macro-F1 (±SD) | **Macro-MCC (±SD)** | Macro ADP (Q0 / FixedBG) | 总场景命中 (`/60`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m_key, m_disp in (("11_k8", "**CausaLite (`11_k8`)**"), ("Base-C", "`Base-C`")):
        m1, m2 = p1_pack["v1_macro"][m_key], p1_pack["v2_macro"][m_key]
        p1, p2 = p1_pack["v1_pooled"][m_key], p1_pack["v2_pooled"][m_key]
        a1, a2 = p1_pack["v1_p1_abl"][("MACRO_6", m_key)], p1_pack["v2_p1_abl"][("MACRO_6", m_key)]
        tp1, fp1 = int(p1["Pooled_TP"]), int(p1["Pooled_FP"])
        tp2, fp2 = int(p2["Pooled_TP"]), int(p2["Pooled_FP"])
        md.append(
            f"| {m_disp} | V1 | {tp1} ({tp1/5:.1f}) | {fp1} ({fp1/5:.1f}) "
            f"| {float(p1['Pooled_P'])*100:.2f}% / {float(p1['Pooled_F1'])*100:.2f}% "
            f"| {float(m1['Macro_F1_mean'])*100:.2f}% (±{float(m1['Macro_F1_sd'])*100:.2f}%) "
            f"| {float(m1['Macro_MCC_mean']):.4f} (±{float(m1['Macro_MCC_sd']):.4f}) "
            f"| {float(a1['adp_online_queue_q0_mean']):.4f} / {float(a1['adp_fixed_bg_pidsmaker_mean']):.4f} "
            f"| {m1['Hits_60']}/60 |"
        )
        md.append(
            f"| {m_disp} | **V2** | **{tp2}** ({tp2/5:.1f}; {tp2-tp1:+d}) | **{fp2}** ({fp2/5:.1f}; {fp2-fp1:+d}) "
            f"| {float(p2['Pooled_P'])*100:.2f}% / {float(p2['Pooled_F1'])*100:.2f}% "
            f"| {float(m2['Macro_F1_mean'])*100:.2f}% (±{float(m2['Macro_F1_sd'])*100:.2f}%) "
            f"| **{float(m2['Macro_MCC_mean']):.4f}** ({signed(float(m2['Macro_MCC_mean'])-float(m1['Macro_MCC_mean']),4)}; ±{float(m2['Macro_MCC_sd']):.4f}) "
            f"| {float(a2['adp_online_queue_q0_mean']):.4f} / {float(a2['adp_fixed_bg_pidsmaker_mean']):.4f} "
            f"| **{m2['Hits_60']}/60** ({int(m2['Hits_60'])-int(m1['Hits_60']):+d}) |"
        )

    # Section 3: Ablation & Efficiency diff summary
    md.extend([
        "",
        "---",
        "",
        "## 三、消融表与效率表差分摘要",
        "",
        "### 3.1 论文主消融表（Table 5，全部 20 项）V1 vs V2 差分与方向反转审计",
        "",
        f"- **方向反转审计结论**：Table 5 全部 19 项消融变体中，发生方向反转的项数为 **{len(reversals_t5)}** 项"
        + ("（**零方向反转**！全部核心模块在 V2 下均严格保持原有有效/增益方向）。" if not reversals_t5 else "（详见下表标注 `REVERSED` 项）。"),
        "",
        "| 分组 / 消融变体 | 基准锚点 | V1 TP/FP (均) | V2 TP/FP (均) | V1 MCC (Δvs基准) | V2 MCC (Δvs基准) | V2−V1 MCC | 方向变化 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |",
    ])
    for r in tab5_rows:
        d1_s = "---" if r["ref_anchor"] == "ref_full" else signed(r["V1_dMCC_vs_ref"], 4)
        d2_s = "---" if r["ref_anchor"] == "ref_full" else signed(r["V2_dMCC_vs_ref"], 4)
        anchor_zh = "Full 自身" if r["ref_anchor"] == "ref_full" else ("相对 Full" if r["ref_anchor"] == "full" else "相对 Core")
        md.append(
            f"| {r['variant']} | {anchor_zh} | {r['V1_TP_per_seed']:.1f} / {r['V1_FP_per_seed']:.1f} "
            f"| {r['V2_TP_per_seed']:.1f} / {r['V2_FP_per_seed']:.1f} "
            f"| {r['V1_MCC']:.4f} ({d1_s}) | **{r['V2_MCC']:.4f}** ({d2_s}) "
            f"| {signed(r['V2_minus_V1_MCC'],4)} | **{r['direction_reversal']}** |"
        )

    # Extra non-Table-5 variants (A3, A4, A5, C+V1, and remaining Ch3 methods)
    md.extend([
        "",
        "### 3.2 其余完整消融变体（`p1_ablation` 12 项 + `backend` 11 项 + `frontend` 7 项）补充差分",
        "",
        "#### （a）后端与前端全量消融（含 Table 5 未单列之 `C + V1`、`A3`、`A4`、`A5`）六集 Macro-MCC 对比",
        "",
        "| 类别 | 配置 | V1 MCC (Δvs C) | V2 MCC (Δvs C) | V2−V1 MCC | 方向反转? |",
        "| :--- | :--- | :---: | :---: | ---: | :---: |",
    ])
    for cat, cfg, m1, d1, m2, d2, rev in extra_r3_checks:
        md.append(
            f"| {cat} | `{cfg}` | {m1:.4f} ({signed(d1,4)}) | **{m2:.4f}** ({signed(d2,4)}) | {signed(m2-m1,4)} | {'**YES**' if rev else 'NO'} |"
        )

    md.extend([
        "",
        "#### （b）双 CLEARSCOPE 局部消融透视（剔除 4 个未变数据集，单看 E3 / E5 五种子平均 MCC）",
        "",
        "| 消融变体 | E3 V1→V2 MCC (TP/FP 累计) | E5 V1→V2 MCC (TP/FP 累计) |",
        "| :--- | :--- | :--- |",
    ])
    for mk, mlbl in (
        ("11_k8", "`11_k8` (Full)"), ("S_sh", "`S_sh` (w/o Active Conf.)"),
        ("C_u_J_act_k8", "`C U J_act_k8` (w/o Ctx Res.)"), ("S_u_J_act_k8", "`S U J_act_k8` (w/o Shrinkage)"),
        ("S_sh_u_J2_k8", "`S_sh U J2_k8` (w/o Native Act.)"), ("11_sh", "`11_sh` (Width 16)"),
        ("U2 (00)", "`U2 (00)` (w/o Shrink & Act., W16)"), ("Base-C", "`Base-C` (Core)"),
    ):
        e3_1, e3_2 = p1_pack["v1_p1_abl"][("CLEARSCOPE_E3", mk)], p1_pack["v2_p1_abl"][("CLEARSCOPE_E3", mk)]
        e5_1, e5_2 = p1_pack["v1_p1_abl"][("CLEARSCOPE_E5", mk)], p1_pack["v2_p1_abl"][("CLEARSCOPE_E5", mk)]
        md.append(
            f"| {mlbl} | {float(e3_1['MCC_mean']):.4f}→**{float(e3_2['MCC_mean']):.4f}** "
            f"({e3_1['cum_TP']}/{e3_1['cum_FP']} → {e3_2['cum_TP']}/{e3_2['cum_FP']}) "
            f"| {float(e5_1['MCC_mean']):.4f}→**{float(e5_2['MCC_mean']):.4f}** "
            f"({e5_1['cum_TP']}/{e5_1['cum_FP']} → {e5_2['cum_TP']}/{e5_2['cum_FP']}) |"
        )
    for src_name, b1_d, b2_d, cfgs in (
        ("Backend", v1_be_by, v2_be_by, BACK_ORDER_11[1:]),
        ("Frontend", v1_fe_by, v2_fe_by, FRONT_ORDER_7[1:]),
    ):
        for cfg in cfgs:
            def _s(dmap, ds):
                rs = dmap[(cfg, ds)]
                return mean_v([float(x["MCC"]) for x in rs]), sum(int(x["TP"]) for x in rs), sum(int(x["FP"]) for x in rs)
            m31, tp31, fp31 = _s(b1_d, "CLEARSCOPE_E3"); m32, tp32, fp32 = _s(b2_d, "CLEARSCOPE_E3")
            m51, tp51, fp51 = _s(b1_d, "CLEARSCOPE_E5"); m52, tp52, fp52 = _s(b2_d, "CLEARSCOPE_E5")
            md.append(
                f"| `{cfg}` ({src_name}) | {m31:.4f}→**{m32:.4f}** ({tp31}/{fp31} → {tp32}/{fp32}) "
                f"| {m51:.4f}→**{m52:.4f}** ({tp51}/{fp51} → {tp52}/{fp52}) |"
            )

    # 3.3 Params & Efficiency Table 4(a) diff
    md.extend([
        "",
        "### 3.3 参数量审计与效率 / 显存 / 内存表（Table 4(a) & `speed_v1` Seed 0 孤立实测）差分",
        "",
        "#### （a）模型参数量与常驻状态变化（Seed 0 精确 Checkpoint 审计）",
        "",
        "| 数据集 | V1→V2 节点数 | V1→V2 词表 `(dir/role/cat)` | F2 参数 | V1→V2 Trans 参数 | V1→V2 总参数 | V1→V2 权重 (KB) | V1→V2 常驻状态 (MB) |",
        "| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: |",
    ])
    for ds in V2_UPG_DS:
        p1, p2 = eff_pack["v1_params"][ds], eff_pack["v2_params"][ds]
        md.append(
            f"| `{ds}` | {int(p1['num_nodes']):,} → {int(p2['num_nodes']):,} "
            f"| ({p1['dir_vocab']}/{p1['role_vocab']}/{p1['cat_vocab']}) → ({p2['dir_vocab']}/{p2['role_vocab']}/{p2['cat_vocab']}) "
            f"| {int(p2['F2_params']):,} "
            f"| {int(p1['Trans_total_params']):,} → **{int(p2['Trans_total_params']):,}** ({int(p2['Trans_total_params'])-int(p1['Trans_total_params']):+d}) "
            f"| {int(p1['Total_11k8_params']):,} → **{int(p2['Total_11k8_params']):,}** "
            f"| {p1['Model_weights_11k8_KB']} → {p2['Model_weights_11k8_KB']} "
            f"| {p1['Resident_state_11k8_MB']} → {p2['Resident_state_11k8_MB']} |"
        )

    md.extend([
        "",
        "#### （b）Table 4(a) 逐数据集开销与六集总计/峰值对比（`speed_v1` Deploy 口径，V1 vs V2）",
        "",
        "> 4 级零漂移 Parity 校验（`Deploy == Full == V2 results_ch3`）：`CLEARSCOPE_E3` **4/4 PASS**，`CLEARSCOPE_E5` **4/4 PASS**。",
        "",
        "| 数据集 | V1→V2 Train (s) | V1→V2 Val (含 Prep, s) | V1→V2 Infer (Deploy, s) | V1→V2 Total (s) | V1→V2 Peak RAM (MiB) | V1→V2 Peak VRAM (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in eff_pack["tab4"]:
        if r["dataset"] in V2_UPG_DS or r["dataset"] == "TOTAL_PEAK":
            b1 = "**" if r["dataset"] == "TOTAL_PEAK" else ""
            md.append(
                f"| {b1}{r['paper_name']}{b1} "
                f"| {r['V1_Train_s']:.1f} → {b1}{r['V2_Train_s']:.1f}{b1} "
                f"| {r['V1_Val_total_s']:.1f} → {b1}{r['V2_Val_total_s']:.1f}{b1} "
                f"| {r['V1_Infer_s']:.1f} → {b1}{r['V2_Infer_s']:.1f}{b1} "
                f"| {r['V1_Total_s']:.1f} → {b1}{r['V2_Total_s']:.1f}{b1} ({r['Delta_Total_s']:+.1f}s) "
                f"| {r['V1_RAM_MiB']:.1f} → {b1}{r['V2_RAM_MiB']:.1f}{b1} "
                f"| {r['V1_VRAM_MiB']:.1f} → {b1}{r['V2_VRAM_MiB']:.1f}{b1} |"
            )

    md.extend([
        "",
        "#### （c）`speed_v1` Deploy / Full 推理吞吐率与基线 `Base-C` 实测（V1 vs V2）",
        "",
        "| 数据集 | 模式 | V1→V2 推理耗时 (s) | V1→V2 原始事件吞吐 (ev/s) | V1→V2 RAM (MiB) | V1→V2 VRAM alloc/smi (MiB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for ds in V2_UPG_DS:
        for mode in ("Deploy", "Full"):
            b1, b2 = eff_pack["v1_bench"][(mode, ds)], eff_pack["v2_bench"][(mode, ds)]
            md.append(
                f"| `{ds}` | {mode} | {float(b1['total_e2e_sec']):.2f} → **{float(b2['total_e2e_sec']):.2f}** "
                f"| {float(b1['throughput_raw_ev_per_sec']):,.0f} → **{float(b2['throughput_raw_ev_per_sec']):,.0f}** "
                f"| {float(b1['peak_rss_mb']):.1f} → {float(b2['peak_rss_mb']):.1f} "
                f"| {float(b1['peak_vram_alloc_mb']):.1f}/{float(b1['peak_vram_smi_mb']):.0f} → {float(b2['peak_vram_alloc_mb']):.1f}/{float(b2['peak_vram_smi_mb']):.0f} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 四、新增产物清单与严格隔离验证",
        "",
        f"所有新产物均严格位于 `{BATCH_ROOT}`：",
        "",
        "- **任务清单**：`batch1_manifest.json`",
        "- **正式报告**：`reports/BATCH1_CAUSALITE_V2_REPORT_ZH.md`",
        "- **六集合并正式表（`tables/`）**：",
        "  - `tables/ch3_ablation_v2.csv`（480 行，与原 `ch3_ablation.csv` 字段完全对齐）",
        "  - `tables/p1_macro_table_v2.csv`、`tables/p1_pooled_table_v2.csv`、`tables/p1_per_dataset_v2.csv`（主表与分数据集表，外部基线暂保留 V1 参考值待第二批更新）",
        "  - `tables/p1_ablation_v2.csv`（84 行，12 方法 × 7 范围，严格重算五种子 Macro-6 SD）",
        "  - `tables/backend_cells_v2.csv`（330 行）、`tables/frontend_cells_v2.csv`（210 行）、`tables/t4_backend_ablation_v2.csv`、`tables/t5a_frontend_overall_v2.csv`",
        "  - `tables/tab5_ablation_6ds_v2.csv`（论文 Table 5 全部 20 项 V1 vs V2 差分及方向反转审计）",
        "  - `tables/p1_params_audit_v2.csv`、`tables/p1_efficiency_v2.csv`、`tables/speed_v1_bench_runs_v2.csv`、`tables/tab4_overhead_v2.csv`",
        "  - `tables/oracle_cells_v2.csv`、`tables/clearscope_v1_vs_v2_seed_detail.csv`",
        "- **逐种子完整模型与评测原始产物**：",
        "  - V2 Seeds 1–4 权重与得分：`data_v2/phase2b_tc6_p1/20261222_p1_vs_9g/models/CLEARSCOPE_{E3,E5}/s{1..4}/`、`data_v2/thesis_clear_trans_run/models/CLEARSCOPE_{E3,E5}/s{1..4}/`、`data_v2/thesis_trans_21/agg_heads/CLEARSCOPE_{E3,E5}/s{1..4}/`",
        "  - 20 变体评测：`results_ch3/CLEARSCOPE_{E3,E5}_s{0..4}/`",
        "  - 核心后/前端消融（170 格）：`results_core_ablations/state/`",
        "  - 效率孤立实测与 4 级 Parity：`results_efficiency/`",
        "",
    ])

    REPORTS_OUT.mkdir(parents=True, exist_ok=True)
    rep_p = REPORTS_OUT / "BATCH1_CAUSALITE_V2_REPORT_ZH.md"
    rep_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Wrote {rep_p} ({len(md)} lines)", flush=True)
    return rep_p


def main() -> None:
    t0 = perf_counter()
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    REPORTS_OUT.mkdir(parents=True, exist_ok=True)

    v2_sum = load_v2_ch3_summaries()
    v1_ch3, v2_ch3 = compile_ch3_ablation(v2_sum)
    p1_pack = compile_p1_main_and_ablation(v1_ch3, v2_ch3, v2_sum)
    core_pack = compile_core_ablations(v2_sum)
    tab5_rows = compile_tab5_paper_ablation_and_reversal_audit(p1_pack, core_pack)
    eff_pack = compile_efficiency_and_params()
    write_chinese_report(v1_ch3, v2_ch3, v2_sum, p1_pack, core_pack, tab5_rows, eff_pack)

    # Print key executive summary to stdout
    m11_1, m11_2 = p1_pack["v1_macro"]["11_k8"], p1_pack["v2_macro"]["11_k8"]
    p11_1, p11_2 = p1_pack["v1_pooled"]["11_k8"], p1_pack["v2_pooled"]["11_k8"]
    revs = [r["variant"] for r in tab5_rows if r["direction_reversal"] != "NO"]
    print(
        f"\n[BATCH1 COMPILE COMPLETE in {perf_counter()-t0:.2f}s]\n"
        f"  11_k8 6-DS: TP {p11_1['Pooled_TP']}->{p11_2['Pooled_TP']}, FP {p11_1['Pooled_FP']}->{p11_2['Pooled_FP']}, "
        f"Macro-MCC {m11_1['Macro_MCC_mean']}->{m11_2['Macro_MCC_mean']} (±{m11_2['Macro_MCC_sd']}), "
        f"Hits {m11_1['Hits_60']}/60 -> {m11_2['Hits_60']}/60\n"
        f"  Table 5 Direction Reversals ({len(revs)}): {revs}",
        flush=True,
    )


if __name__ == "__main__":
    main()
