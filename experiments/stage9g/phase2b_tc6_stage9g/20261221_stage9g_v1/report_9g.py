#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9G v1 Deliverables Compiler.

Reads strictly from:
  - Local Stage 9G caches: cache/preds/, cache/eval/, cache/runtime_audit.json
  - Read-only Stage 9D adp_ablation30.csv (reuses R_activity05 ADP/AP!)
  - Read-only Stage 9B latest baseline outputs via report_9d._load_stage9b_baselines
  - Read-only Stage 7 benchmark_manifest.json & P3 node_types.npy (for GT canonical keys in Oracle DP)

Generates in experiments/stage9g/phase2b_tc6_stage9g/20261221_stage9g_v1/:
  1. pool_diff30.csv
  2. gate_loss30.csv
  3. oracle_recall_budget.csv
  4. stream_rescue30.csv
  5. STAGE9G_REPORT_ZH.md
  6. SHA256SUMS.txt
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
STAGE9D_DIR = Path("experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3").resolve()
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()

for _p in (str(THIS_DIR), str(STAGE9D_DIR), str(STAGE9_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9g as m  # noqa: E402
import report_9d as rep9d  # noqa: E402
from stage9b_eval_and_adp import NODE_TYPE_ID_TO_NAME, load_dataset_truth  # noqa: E402

CACHE_DIR = THIS_DIR / "cache"
PREDS_DIR = CACHE_DIR / "preds"
EVAL_DIR = CACHE_DIR / "eval"
RUNTIME_AUDIT = CACHE_DIR / "runtime_audit.json"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
POOL_ORDER = ("U", "Q_stream", "wq1", "G1_raw", "G4_pool", "G1_x1", "union5_stream", "Q_off9d")
ORACLE_POOLS = ("U", "Q_stream", "wq1", "G1_raw", "G4_pool", "G1_x1", "union5_stream", "Q_off9d")
ORACLE_RANKINGS = ("R_activity05", "R", "A", "J")
GATE_ORDER = ("R4_top2", "coreAbs", "W_resSafe", "G_agree", "peer", "D_only_drop")
BUDGET_LIMITS = (0, 30, 60, 100, 150)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _fmt_ms(mu: float, sd: float, nd: int = 4) -> str:
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def _fmt_signed_ms(mu: float, sd: float, nd: int = 6) -> str:
    return f"{mu:+.{nd}f} ± {sd:.{nd}f}"


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _load_9d_adp_lookup() -> dict[tuple[str, str, int], dict[str, float]]:
    out: dict[tuple[str, str, int], dict[str, float]] = {}
    p = STAGE9D_DIR / "adp_ablation30.csv"
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("row_type") == "cell":
                out[(r["score_name"], r["dataset"], int(r["seed"]))] = {
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                }
    return out


def _load_gt_and_scenes_keys(ds: str, manifest: dict[str, Any]) -> tuple[int, set[str], tuple[set[str], ...]]:
    truth = load_dataset_truth(ds, manifest)
    nt = np.load(P3_ROOT / "cache" / ds / "node_types.npy")
    nids = truth["nids"]
    uuids = truth["uuids"]
    gt_mask = truth["gt_mask"]
    gt_keys = {
        f"{NODE_TYPE_ID_TO_NAME[int(nt[int(n)])]}:{u}"
        for n, u, isg in zip(nids.tolist(), uuids, gt_mask.tolist())
        if isg
    }
    scen_tup = tuple(
        {
            f"{NODE_TYPE_ID_TO_NAME[int(nt[int(nids[truth['uuid_to_pos'][u]])])]}:{u}"
            for u in truth["scen_uuids"][sn]
        }
        for sn in truth["scen_names"]
    )
    return int(truth["eval_universe"]), gt_keys, scen_tup


# ---------------------------------------------------------------------------
# 1. pool_diff30.csv
# ---------------------------------------------------------------------------

def build_pool_diff30_csv(eval_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "base", "pool", "dataset", "seed",
        "pool_size", "inc_total", "inc_TP", "inc_FP", "inc_Precision",
        "uniq_TP_among5", "n_new_scenes", "new_scenes", "note",
    ]
    rows: list[dict[str, Any]] = []
    summ: dict[str, dict[str, Any]] = {"M": {}, "B": {}}
    g1_cls_summ: dict[str, dict[str, dict[str, dict[str, int]]]] = {"M": {}, "B": {}}

    for bname in ("M", "B"):
        for pname in POOL_ORDER:
            tot_sz = tot_inc = tot_tp = tot_fp = tot_nsc = 0
            tot_utp = 0 if pname in ("U", "Q_stream", "wq1", "G1_raw", "G4_pool") else None
            all_new_sc: list[str] = []
            per_ds_p: dict[str, dict[str, Any]] = {}
            for ds in ALL_DATASETS:
                d_sz = d_inc = d_tp = d_fp = d_nsc = d_nc = 0
                d_utp = 0 if tot_utp is not None else None
                d_sc_l: list[str] = []
                for s in SEEDS:
                    c = eval_cells.get((ds, s))
                    if not c:
                        continue
                    pa = c["pool_diff_audit"][bname][pname]
                    d_nc += 1
                    d_sz += int(pa["pool_size"])
                    d_inc += int(pa["inc_total"])
                    d_tp += int(pa["inc_tp"])
                    d_fp += int(pa["inc_fp"])
                    d_nsc += int(pa["n_new_scenes"])
                    if d_utp is not None and pa["uniq_tp_among5"] is not None:
                        d_utp += int(pa["uniq_tp_among5"])
                    for sn in pa["new_scenes"]:
                        d_sc_l.append(f"S{s}:{sn}")
                        all_new_sc.append(f"{ds}:S{s}:{sn}")
                    rows.append({
                        "row_type": "cell", "base": bname, "pool": pname, "dataset": ds, "seed": s,
                        "pool_size": pa["pool_size"], "inc_total": pa["inc_total"],
                        "inc_TP": pa["inc_tp"], "inc_FP": pa["inc_fp"],
                        "inc_Precision": pa["inc_precision"],
                        "uniq_TP_among5": "" if pa["uniq_tp_among5"] is None else pa["uniq_tp_among5"],
                        "n_new_scenes": pa["n_new_scenes"],
                        "new_scenes": ";".join(pa["new_scenes"]),
                        "note": "OFFLINE_9D_CONTROL" if pname == "Q_off9d" else "",
                    })
                if d_nc > 0:
                    d_prec = round(d_tp / (d_tp + d_fp), 6) if (d_tp + d_fp) > 0 else 0.0
                    per_ds_p[ds] = {
                        "n_cells": d_nc, "inc_tp": d_tp, "inc_fp": d_fp, "inc_prec": d_prec,
                        "uniq_tp": d_utp, "n_new_scenes": d_nsc,
                    }
                    rows.append({
                        "row_type": "dataset_sum", "base": bname, "pool": pname, "dataset": ds, "seed": f"n={d_nc}/5",
                        "pool_size": d_sz, "inc_total": d_inc, "inc_TP": d_tp, "inc_FP": d_fp,
                        "inc_Precision": d_prec,
                        "uniq_TP_among5": "" if d_utp is None else d_utp,
                        "n_new_scenes": d_nsc, "new_scenes": ";".join(d_sc_l),
                        "note": "OFFLINE_9D_CONTROL" if pname == "Q_off9d" else "",
                    })
                    tot_sz += d_sz; tot_inc += d_inc; tot_tp += d_tp; tot_fp += d_fp; tot_nsc += d_nsc
                    if tot_utp is not None and d_utp is not None:
                        tot_utp += d_utp
            tot_prec = round(tot_tp / (tot_tp + tot_fp), 6) if (tot_tp + tot_fp) > 0 else 0.0
            summ[bname][pname] = {
                "n_cells": len(eval_cells), "pool_size": tot_sz, "inc_total": tot_inc,
                "inc_tp": tot_tp, "inc_fp": tot_fp, "inc_prec": tot_prec,
                "uniq_tp": tot_utp, "n_new_scenes": tot_nsc, "new_scenes": all_new_sc,
                "per_ds": per_ds_p,
            }
            rows.append({
                "row_type": f"total_n{len(eval_cells)}", "base": bname, "pool": pname,
                "dataset": "ALL_6DS", "seed": f"n={len(eval_cells)}",
                "pool_size": tot_sz, "inc_total": tot_inc, "inc_TP": tot_tp, "inc_FP": tot_fp,
                "inc_Precision": tot_prec,
                "uniq_TP_among5": "" if tot_utp is None else tot_utp,
                "n_new_scenes": tot_nsc, "new_scenes": ";".join(all_new_sc[:10]),
                "note": "OFFLINE_9D_CONTROL" if pname == "Q_off9d" else "",
            })

        # G1 3-class breakdown rows
        for gp in ("G1_raw", "G1_x1"):
            cls_tot = {c: {"tp": 0, "fp": 0} for c in ("isolated_pair", "unqualified_comp", "qualified_not_emitted")}
            for (ds, s), c in sorted(eval_cells.items()):
                ca = c["g1_class_audit"][bname][gp]
                for cls_n, d_c in ca.items():
                    cls_tot[cls_n]["tp"] += int(d_c["tp"])
                    cls_tot[cls_n]["fp"] += int(d_c["fp"])
            g1_cls_summ[bname][gp] = cls_tot
            for cls_n, d_c in cls_tot.items():
                t_c, f_c = d_c["tp"], d_c["fp"]
                rows.append({
                    "row_type": "g1_3class_total", "base": bname, "pool": f"{gp}__{cls_n}",
                    "dataset": "ALL_6DS", "seed": f"n={len(eval_cells)}",
                    "pool_size": t_c + f_c, "inc_total": t_c + f_c, "inc_TP": t_c, "inc_FP": f_c,
                    "inc_Precision": round(t_c / (t_c + f_c), 6) if (t_c + f_c) > 0 else 0.0,
                    "uniq_TP_among5": "", "n_new_scenes": "", "new_scenes": "",
                    "note": f"G1 3-class split: {cls_n}",
                })

    _dump_csv(THIS_DIR / "pool_diff30.csv", fields, rows)
    return {"pools": summ, "g1_class": g1_cls_summ}


# ---------------------------------------------------------------------------
# 2. gate_loss30.csv
# ---------------------------------------------------------------------------

def build_gate_loss30_csv(eval_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "dataset", "seed",
        "U_minus_M_TP", "U_minus_M_FP", "M_minus_U_TP", "M_minus_U_FP",
        "multi_raw8a_TP", "multi_raw8a_FP",
        *[f"prim_{g}_TP" for g in GATE_ORDER],
        *[f"prim_{g}_FP" for g in GATE_ORDER],
        *[f"any_{g}_TP" for g in GATE_ORDER],
        *[f"any_{g}_FP" for g in GATE_ORDER],
        *[f"raw_{b}_TP" for b in ("C_orig", "D_A", "W_gated", "G2_A")],
        *[f"raw_{b}_FP" for b in ("C_orig", "D_A", "W_gated", "G2_A")],
    ]
    rows: list[dict[str, Any]] = []

    def _agg_gl(rtype: str, ds_lbl: str, s_lbl: Any, clist: list[dict[str, Any]]) -> dict[str, Any]:
        r: dict[str, Any] = {
            "row_type": rtype, "dataset": ds_lbl, "seed": s_lbl,
            "U_minus_M_TP": sum(int(c["gate_loss"]["u_minus_m_total_tp"]) for c in clist),
            "U_minus_M_FP": sum(int(c["gate_loss"]["u_minus_m_total_fp"]) for c in clist),
            "M_minus_U_TP": sum(int(c["gate_loss"]["m_minus_u_total_tp"]) for c in clist),
            "M_minus_U_FP": sum(int(c["gate_loss"]["m_minus_u_total_fp"]) for c in clist),
            "multi_raw8a_TP": sum(int(c["gate_loss"]["multi_path_um"]["tp"]) for c in clist),
            "multi_raw8a_FP": sum(int(c["gate_loss"]["multi_path_um"]["fp"]) for c in clist),
        }
        for g in GATE_ORDER:
            r[f"prim_{g}_TP"] = sum(int(c["gate_loss"]["primary_gate"][g]["tp"]) for c in clist)
            r[f"prim_{g}_FP"] = sum(int(c["gate_loss"]["primary_gate"][g]["fp"]) for c in clist)
            r[f"any_{g}_TP"] = sum(int(c["gate_loss"]["any_branch_gate"][g]["tp"]) for c in clist)
            r[f"any_{g}_FP"] = sum(int(c["gate_loss"]["any_branch_gate"][g]["fp"]) for c in clist)
        for b in ("C_orig", "D_A", "W_gated", "G2_A"):
            r[f"raw_{b}_TP"] = sum(int(c["gate_loss"]["raw_branch_counts"][b]["tp"]) for c in clist)
            r[f"raw_{b}_FP"] = sum(int(c["gate_loss"]["raw_branch_counts"][b]["fp"]) for c in clist)
        return r

    ds_rows: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        clist = [eval_cells[(ds, s)] for s in SEEDS if (ds, s) in eval_cells]
        for c in clist:
            rows.append(_agg_gl("cell", ds, c["seed"], [c]))
        if clist:
            dr = _agg_gl("dataset_sum", ds, f"n={len(clist)}/5", clist)
            ds_rows[ds] = dr
            rows.append(dr)

    all_c = [eval_cells[(ds, s)] for ds in ALL_DATASETS for s in SEEDS if (ds, s) in eval_cells]
    tot_r = _agg_gl(f"total_n{len(all_c)}", "ALL_6DS", f"n={len(all_c)}", all_c) if all_c else {}
    if tot_r:
        rows.append(tot_r)
    _dump_csv(THIS_DIR / "gate_loss30.csv", fields, rows)
    return {"ds": ds_rows, "total": tot_r}


# ---------------------------------------------------------------------------
# 3. oracle_recall_budget.csv (Exact DP over Budgets 0/30/60/100/150)
# ---------------------------------------------------------------------------

def build_oracle_recall_budget_csv(
    manifest: dict[str, Any],
    eval_cells: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    fields = [
        "base", "pool", "ranking", "grouping", "n_groups", "objective", "budget_dFP",
        "n_cells", "inc_TP", "inc_FP", "inc_Precision",
        "final_TP", "final_FP", "macro_MCC", "delta_MCC",
        "final_scenes", "delta_scenes", "meets_tp24_fp100_mcc0165", "cuts_preview",
    ]
    rows: list[dict[str, Any]] = []
    avail_pairs = [(ds, s) for ds in ALL_DATASETS for s in SEEDS if (ds, s) in eval_cells and (PREDS_DIR / f"{ds}_S{s}.json").exists()]
    if not avail_pairs:
        _dump_csv(THIS_DIR / "oracle_recall_budget.csv", fields, rows)
        return {}

    gt_by_ds: dict[str, tuple[int, set[str], tuple[set[str], ...]]] = {}
    for ds in {d for d, _ in avail_pairs}:
        gt_by_ds[ds] = _load_gt_and_scenes_keys(ds, manifest)

    preds_cache = {
        (ds, s): json.loads((PREDS_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
        for ds, s in avail_pairs
    }
    n_c = len(avail_pairs)

    # Pre-build index lists for the 3 groupings: per_cell (n_c groups), by_dataset (<=6 groups), global (1 group)
    ds_present = [ds for ds in ALL_DATASETS if any(d == ds for d, _ in avail_pairs)]
    groupings_spec = [
        ("per_cell_30", [[i] for i in range(n_c)]),
        ("by_dataset_6", [[i for i, (d, _) in enumerate(avail_pairs) if d == ds] for ds in ds_present]),
        ("global_1", [list(range(n_c))]),
    ]

    summary: dict[tuple[str, str, str, str, str, int], dict[str, Any]] = {}
    for bname in ("M", "B"):
        base_tp = sum(int(eval_cells[p]["eval_by_base"][bname]["BASE"]["tp"]) for p in avail_pairs)
        base_fp = sum(int(eval_cells[p]["eval_by_base"][bname]["BASE"]["fp"]) for p in avail_pairs)
        base_sc = sum(int(eval_cells[p]["eval_by_base"][bname]["BASE"]["scenes"]) for p in avail_pairs)
        base_mcc = float(np.mean([float(eval_cells[p]["eval_by_base"][bname]["BASE"]["mcc"]) for p in avail_pairs]))

        for pname in ORACLE_POOLS:
            pool_field = "pools_M" if bname == "M" else "pools_B"
            for rname in ORACLE_RANKINGS:
                cells_all: list[m.Cell] = []
                for ds, s in avail_pairs:
                    pr = preds_cache[(ds, s)]
                    n_u, gt_k, scen_t = gt_by_ds[ds]
                    b_set = set(pr["bases"][bname].keys())
                    sc_all = pr["pool_scores"][rname]
                    p_scores = {k: float(sc_all[k]) for k in pr[pool_field][pname] if k not in b_set}
                    cells_all.append(m.Cell(n_u, gt_k, b_set, scen_t, p_scores))

                for gname, g_indices in groupings_spec:
                    # Materialize curves ONCE per (base, pool, ranking, grouping) and reuse across 3 objectives!
                    mat_curves = [list(m.curve([cells_all[i] for i in idxs], cap=max(BUDGET_LIMITS))) for idxs in g_indices]
                    # Exact cut=None base MCC parity assert on full 30 cells!
                    if n_c == 30:
                        ref_m0 = 0.155496 if bname == "M" else 0.150197
                        base_m0 = sum(c[0].total_mcc for c in mat_curves) / 30.0
                        assert abs(base_m0 - ref_m0) < 1e-5, (
                            f"Base cut=None MCC drift for {bname}: {base_m0} vs {ref_m0}"
                        )
                    for obj in ("tp", "mcc", "scenes"):
                        res = m.budgets(mat_curves, limits=BUDGET_LIMITS, objective=obj)
                        for lim in BUDGET_LIMITS:
                            pt = res[lim]
                            if pt is None:
                                continue
                            mmcc = pt.total_mcc / float(n_c)
                            dmcc = mmcc - base_mcc
                            dtp, dfp = int(pt.tp), int(pt.fp)
                            inc_p = round(dtp / (dtp + dfp), 6) if (dtp + dfp) > 0 else 0.0
                            meets = bool(dtp >= 24 and dfp <= 100 and mmcc >= 0.165)
                            cuts_s = ";".join("B" if c is None else f"{float(c):.4f}" for c in pt.cuts[:6])
                            if len(pt.cuts) > 6:
                                cuts_s += f";...({len(pt.cuts)})"
                            rec = {
                                "base": bname, "pool": pname, "ranking": rname,
                                "grouping": gname, "n_groups": len(g_indices),
                                "objective": obj, "budget_dFP": lim, "n_cells": n_c,
                                "inc_TP": dtp, "inc_FP": dfp, "inc_Precision": inc_p,
                                "final_TP": base_tp + dtp, "final_FP": base_fp + dfp,
                                "macro_MCC": round(mmcc, 6), "delta_MCC": round(dmcc, 6),
                                "final_scenes": int(pt.scenes), "delta_scenes": int(pt.scenes) - base_sc,
                                "meets_tp24_fp100_mcc0165": int(meets),
                                "cuts_preview": cuts_s,
                            }
                            rows.append(rec)
                            summary[(bname, pname, rname, gname, obj, lim)] = rec

    _dump_csv(THIS_DIR / "oracle_recall_budget.csv", fields, rows)
    return summary


# ---------------------------------------------------------------------------
# 4. stream_rescue30.csv
# ---------------------------------------------------------------------------

def _agg_rescue_rule(
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    bname: str,
    rname: str,
) -> dict[str, Any]:
    cmap = {k: c["eval_by_base"][bname][rname] for k, c in eval_cells.items() if rname in c["eval_by_base"][bname]}
    n_c = len(cmap)
    if n_c == 0:
        return {}
    per_ds: dict[str, Any] = {}
    for ds in ALL_DATASETS:
        ds_v = [cmap[(ds, s)] for s in SEEDS if (ds, s) in cmap]
        if not ds_v:
            continue
        ns = len(ds_v)
        dtp_s = sum(int(x["dtp"]) for x in ds_v)
        dfp_s = sum(int(x["dfp"]) for x in ds_v)
        per_ds[ds] = {
            "n_seeds": ns,
            "tp_sum": sum(int(x["tp"]) for x in ds_v),
            "fp_sum": sum(int(x["fp"]) for x in ds_v),
            "dtp_sum": dtp_s,
            "dfp_sum": dfp_s,
            "inc_prec": round(dtp_s / (dtp_s + dfp_s), 6) if (dtp_s + dfp_s) > 0 else 0.0,
            "tp_ms": _mean_std([float(x["tp"]) for x in ds_v]),
            "fp_ms": _mean_std([float(x["fp"]) for x in ds_v]),
            "prec_ms": _mean_std([float(x["precision"]) for x in ds_v]),
            "rec_ms": _mean_std([float(x["recall"]) for x in ds_v]),
            "f1_ms": _mean_std([float(x["f1"]) for x in ds_v]),
            "mcc_ms": _mean_std([float(x["mcc"]) for x in ds_v]),
            "mcc_diff_ms": _mean_std([float(x["mcc_diff_vs_base"]) for x in ds_v]),
            "scenes_hit": sum(int(x["scenes"]) for x in ds_v),
            "scenes_den": sum(int(x["scenes_total"]) for x in ds_v),
            "hit_cells": sum(int(x["hit_any_gt"]) for x in ds_v),
            "worst_fp": max(int(x["fp"]) for x in ds_v),
        }

    full_s = [s for s in SEEDS if all((ds, s) in cmap for ds in ALL_DATASETS)]
    all_v = list(cmap.values())
    if full_s:
        seed_mccs = [float(np.mean([cmap[(ds, s)]["mcc"] for ds in ALL_DATASETS])) for s in full_s]
        seed_ref = [float(np.mean([eval_cells[(ds, s)]["eval_by_base"][bname]["BASE"]["mcc"] for ds in ALL_DATASETS])) for s in full_s]
        seed_diffs = [a - b for a, b in zip(seed_mccs, seed_ref)]
        mcc_ms = _mean_std(seed_mccs)
        mcc_diff_seed_ms = _mean_std(seed_diffs)
        prec_ms = _mean_std([float(np.mean([cmap[(ds, s)]["precision"] for ds in ALL_DATASETS])) for s in full_s])
        rec_ms = _mean_std([float(np.mean([cmap[(ds, s)]["recall"] for ds in ALL_DATASETS])) for s in full_s])
        f1_ms = _mean_std([float(np.mean([cmap[(ds, s)]["f1"] for ds in ALL_DATASETS])) for s in full_s])
        seed_wtl = (
            sum(1 for d in seed_diffs if d > 1e-12),
            sum(1 for d in seed_diffs if abs(d) <= 1e-12),
            sum(1 for d in seed_diffs if d < -1e-12),
        )
    else:
        mcc_ms = _mean_std([float(x["mcc"]) for x in all_v])
        mcc_diff_seed_ms = _mean_std([float(x["mcc_diff_vs_base"]) for x in all_v])
        prec_ms = _mean_std([float(x["precision"]) for x in all_v])
        rec_ms = _mean_std([float(x["recall"]) for x in all_v])
        f1_ms = _mean_std([float(x["f1"]) for x in all_v])
        seed_wtl = (0, 0, 0)

    cell_diffs = [float(x["mcc_diff_vs_base"]) for x in all_v]
    cell_wtl = (
        sum(1 for d in cell_diffs if d > 1e-12),
        sum(1 for d in cell_diffs if abs(d) <= 1e-12),
        sum(1 for d in cell_diffs if d < -1e-12),
    )

    dtp_tot = sum(int(x["dtp"]) for x in all_v)
    dfp_tot = sum(int(x["dfp"]) for x in all_v)
    diffs_d, lost_s, gain_s, delays_all = [], [], [], []
    fp_anc = {"fp_from_fp": 0, "fp_from_tp": 0, "fp_from_mix": 0, "tp_from_tp": 0, "tp_from_fp": 0}
    has_g1_anc = False
    for (ds, s), v in sorted(cmap.items()):
        diffs_d.extend(v["paired_delay_diffs"])
        for sn in v["scenes_lost"]:
            lost_s.append(f"{ds}:S{s}:{sn}")
        for sn in v["scenes_gained"]:
            gain_s.append(f"{ds}:S{s}:{sn}")
        if v["first_hit_delay_sec"] is not None:
            delays_all.append(float(v["first_hit_delay_sec"]))
        ga = eval_cells[(ds, s)]["g1_anchor_audit"][bname].get(rname)
        if ga is not None:
            has_g1_anc = True
            fp_anc["fp_from_fp"] += int(ga["fp_from_fp_anchor"])
            fp_anc["fp_from_tp"] += int(ga["fp_from_tp_anchor"])
            fp_anc["fp_from_mix"] += int(ga["fp_from_mixed_anchor"])
            fp_anc["tp_from_tp"] += int(ga["tp_from_tp_anchor"])
            fp_anc["tp_from_fp"] += int(ga["tp_from_fp_anchor"])

    worst_fp = max(int(x["fp"]) for x in all_v)
    meets_goal = bool(dtp_tot >= 24 and dfp_tot <= 100 and mcc_ms[0] >= 0.165)
    return {
        "base": bname, "rule": rname, "n_cells": n_c, "n_full_seeds": len(full_s),
        "tp_total": sum(int(x["tp"]) for x in all_v),
        "fp_total": sum(int(x["fp"]) for x in all_v),
        "dtp_total": dtp_tot, "dfp_total": dfp_tot,
        "inc_prec": round(dtp_tot / (dtp_tot + dfp_tot), 6) if (dtp_tot + dfp_tot) > 0 else 0.0,
        "scenes_hit": sum(int(x["scenes"]) for x in all_v),
        "scenes_den": sum(int(x["scenes_total"]) for x in all_v),
        "hit_cells": sum(int(x["hit_any_gt"]) for x in all_v),
        "worst_fp": worst_fp,
        "b_keeps_le33": int(worst_fp <= 33) if bname == "B" else "",
        "meets_goal": int(meets_goal),
        "mcc_ms": mcc_ms, "mcc_diff_seed_ms": mcc_diff_seed_ms,
        "prec_ms": prec_ms, "rec_ms": rec_ms, "f1_ms": f1_ms,
        "seed_wtl": seed_wtl, "cell_wtl": cell_wtl,
        "med_delay_sec": round(float(np.median(delays_all)), 3) if delays_all else None,
        "n_common_scenes": len(diffs_d),
        "paired_delay_mean": round(float(np.mean(diffs_d)), 3) if diffs_d else None,
        "paired_delay_med": round(float(np.median(diffs_d)), 3) if diffs_d else None,
        "paired_delay_max": round(float(np.max(diffs_d)), 3) if diffs_d else None,
        "scenes_lost": lost_s, "scenes_gained": gain_s,
        "g1_anc": fp_anc if has_g1_anc else None,
        "per_ds": per_ds,
    }


def build_stream_rescue30_csv(eval_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fields = [
        "row_type", "base", "rule", "dataset", "seed",
        "TP", "FP", "dTP", "dFP", "inc_Precision",
        "Precision", "Recall", "F1", "MCC", "paired_mcc_diff_vs_base",
        "seed_wtl_vs_base", "cell_wtl_vs_base",
        "scenes", "scenes_total", "hit_cells", "worst_FP",
        "B_keeps_le33", "meets_tp24_fp100_mcc0165",
        "first_hit_delay_sec", "n_common_scenes", "paired_delay_mean", "paired_delay_med", "paired_delay_max",
        "scenes_gained", "scenes_lost",
        "g1_fp_from_fp_anc", "g1_fp_from_tp_anc", "g1_fp_from_mix_anc", "g1_tp_from_tp_anc", "g1_tp_from_fp_anc",
    ]
    rows: list[dict[str, Any]] = []
    summ: dict[str, dict[str, Any]] = {"M": {}, "B": {}}
    if not eval_cells:
        _dump_csv(THIS_DIR / "stream_rescue30.csv", fields, rows)
        return summ

    sample = next(iter(eval_cells.values()))
    rule_order = list(sample["eval_by_base"]["M"].keys())

    for bname in ("M", "B"):
        for rname in rule_order:
            ag = _agg_rescue_rule(eval_cells, bname, rname)
            summ[bname][rname] = ag
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = eval_cells.get((ds, s))
                    if not c:
                        continue
                    v = c["eval_by_base"][bname][rname]
                    ga = c["g1_anchor_audit"][bname].get(rname)
                    rows.append({
                        "row_type": "cell", "base": bname, "rule": rname, "dataset": ds, "seed": s,
                        "TP": v["tp"], "FP": v["fp"], "dTP": v["dtp"], "dFP": v["dfp"],
                        "inc_Precision": v["inc_precision"],
                        "Precision": round(v["precision"], 6), "Recall": round(v["recall"], 6),
                        "F1": round(v["f1"], 6), "MCC": round(v["mcc"], 6),
                        "paired_mcc_diff_vs_base": v["mcc_diff_vs_base"],
                        "seed_wtl_vs_base": "", "cell_wtl_vs_base": "",
                        "scenes": v["scenes"], "scenes_total": v["scenes_total"],
                        "hit_cells": v["hit_any_gt"], "worst_FP": v["fp"],
                        "B_keeps_le33": int(v["fp"] <= 33) if bname == "B" else "",
                        "meets_tp24_fp100_mcc0165": "",
                        "first_hit_delay_sec": "" if v["first_hit_delay_sec"] is None else v["first_hit_delay_sec"],
                        "n_common_scenes": v["n_common_scenes"],
                        "paired_delay_mean": "" if v["paired_delay_mean"] is None else v["paired_delay_mean"],
                        "paired_delay_med": "" if v["paired_delay_med"] is None else v["paired_delay_med"],
                        "paired_delay_max": "" if v["paired_delay_max"] is None else v["paired_delay_max"],
                        "scenes_gained": ";".join(v["scenes_gained"]),
                        "scenes_lost": ";".join(v["scenes_lost"]),
                        "g1_fp_from_fp_anc": ga["fp_from_fp_anchor"] if ga else "",
                        "g1_fp_from_tp_anc": ga["fp_from_tp_anchor"] if ga else "",
                        "g1_fp_from_mix_anc": ga["fp_from_mixed_anchor"] if ga else "",
                        "g1_tp_from_tp_anc": ga["tp_from_tp_anchor"] if ga else "",
                        "g1_tp_from_fp_anc": ga["tp_from_fp_anchor"] if ga else "",
                    })
                dms = ag["per_ds"].get(ds)
                if dms:
                    ns = dms["n_seeds"]
                    r_ds = {k: "" for k in fields}
                    r_ds.update(
                        row_type="dataset_mean_std", base=bname, rule=rname, dataset=ds, seed=f"n={ns}/5",
                        TP=f"{dms['tp_sum']} ({dms['tp_ms'][0]:.2f}±{dms['tp_ms'][1]:.2f})",
                        FP=f"{dms['fp_sum']} ({dms['fp_ms'][0]:.2f}±{dms['fp_ms'][1]:.2f})",
                        dTP=dms["dtp_sum"], dFP=dms["dfp_sum"], inc_Precision=dms["inc_prec"],
                        Precision=_fmt_ms(*dms["prec_ms"], 6), Recall=_fmt_ms(*dms["rec_ms"], 6),
                        F1=_fmt_ms(*dms["f1_ms"], 6), MCC=_fmt_ms(*dms["mcc_ms"], 6),
                        paired_mcc_diff_vs_base=_fmt_signed_ms(*dms["mcc_diff_ms"], 6),
                        scenes=f"{dms['scenes_hit']}/{dms['scenes_den']}", scenes_total=dms["scenes_den"],
                        hit_cells=f"{dms['hit_cells']}/{ns}", worst_FP=dms["worst_fp"],
                        B_keeps_le33=int(dms["worst_fp"] <= 33) if bname == "B" else "",
                    )
                    rows.append(r_ds)
            nc = ag["n_cells"]
            ga_t = ag["g1_anc"]
            rm = {k: "" for k in fields}
            rm.update(
                row_type=f"macro_6ds_n{nc}", base=bname, rule=rname, dataset="MACRO_6DS", seed=f"n={ag['n_full_seeds']}/5",
                TP=ag["tp_total"], FP=ag["fp_total"], dTP=ag["dtp_total"], dFP=ag["dfp_total"],
                inc_Precision=ag["inc_prec"],
                Precision=_fmt_ms(*ag["prec_ms"], 6), Recall=_fmt_ms(*ag["rec_ms"], 6),
                F1=_fmt_ms(*ag["f1_ms"], 6), MCC=_fmt_ms(*ag["mcc_ms"], 6),
                paired_mcc_diff_vs_base=_fmt_signed_ms(*ag["mcc_diff_seed_ms"], 6),
                seed_wtl_vs_base=f"{ag['seed_wtl'][0]}/{ag['seed_wtl'][1]}/{ag['seed_wtl'][2]}",
                cell_wtl_vs_base=f"{ag['cell_wtl'][0]}/{ag['cell_wtl'][1]}/{ag['cell_wtl'][2]}",
                scenes=f"{ag['scenes_hit']}/{ag['scenes_den']}", scenes_total=ag["scenes_den"],
                hit_cells=f"{ag['hit_cells']}/{nc}", worst_FP=ag["worst_fp"],
                B_keeps_le33=ag["b_keeps_le33"],
                meets_tp24_fp100_mcc0165=ag["meets_goal"],
                first_hit_delay_sec="" if ag["med_delay_sec"] is None else ag["med_delay_sec"],
                n_common_scenes=ag["n_common_scenes"],
                paired_delay_mean="" if ag["paired_delay_mean"] is None else ag["paired_delay_mean"],
                paired_delay_med="" if ag["paired_delay_med"] is None else ag["paired_delay_med"],
                paired_delay_max="" if ag["paired_delay_max"] is None else ag["paired_delay_max"],
                scenes_gained=f"{len(ag['scenes_gained'])}: {';'.join(ag['scenes_gained'][:6])}",
                scenes_lost=f"{len(ag['scenes_lost'])}: {';'.join(ag['scenes_lost'][:6])}",
                g1_fp_from_fp_anc=ga_t["fp_from_fp"] if ga_t else "",
                g1_fp_from_tp_anc=ga_t["fp_from_tp"] if ga_t else "",
                g1_fp_from_mix_anc=ga_t["fp_from_mix"] if ga_t else "",
                g1_tp_from_tp_anc=ga_t["tp_from_tp"] if ga_t else "",
                g1_tp_from_fp_anc=ga_t["tp_from_fp"] if ga_t else "",
            )
            rows.append(rm)

    _dump_csv(THIS_DIR / "stream_rescue30.csv", fields, rows)
    return summ


# ---------------------------------------------------------------------------
# 5. STAGE9G_REPORT_ZH.md
# ---------------------------------------------------------------------------

def write_report_md(
    *,
    phase_tag: str,
    manifest: dict[str, Any],
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    pool_res: dict[str, Any],
    gate_res: dict[str, Any],
    dp_summ: dict[tuple[str, str, str, str, str, int], dict[str, Any]],
    st_summ: dict[str, dict[str, Any]],
    ms_bl: dict[tuple[str, str, int], dict[str, Any]],
    b9_status: dict[str, Any],
    adp_9d: dict[tuple[str, str, int], dict[str, float]],
) -> Path:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    audit = json.loads(RUNTIME_AUDIT.read_text(encoding="utf-8")) if RUNTIME_AUDIT.exists() else {}
    n_done = len(eval_cells)
    is_full = (n_done == 30)

    lines: list[str] = []
    lines.append("# MSTC-PIDS · Stage 9G v1｜节点级攻击检测增检实验（五池差分、8A 逐门损失、固定 ΔFP 预算 DP 上限与流式增检规则报告）")
    lines.append("")
    lines.append(f"> **更新时间**：`{now_str}`｜**阶段进度**：`{phase_tag}`（已完成 **`{n_done}/30`** 格）")
    lines.append(
        f"> **隔离与复用**：纯 CPU 单进程（`CUDA_VISIBLE_DEVICES=\"\"`、`nice -n 15 ionice -c 3`、单线程 BLAS/Polars/Rayon），零重训、不重复 125 折标定、直接复用 9D `R_activity05` ADP/AP 及 9F/9E/9D/9A/8A/6C/7 冻结缓存（严格只读）；Stage 9B 双卡任务原样运行（当前只读盘点：ORTHRUS **`{b9_status['orthrus_total_cells_done']}/30`** 格，统一 VELOX **`{b9_status['velox_total_cells_done']}/30`** 格）。"
    )
    lines.append(
        "> **模块增强与闭窗对齐**：`mstc_9g.py` 已补齐 `G2_A_high` / `G2_AJ_high` 与 `combo14_pair` / `combo1234_pair` 并通过自测；上游 `_window_slices` 原生为半开区间 `[start, end)`（`width=900s` 整数纳秒），与 `mstc_9g.Replay` 零舍入精确对齐；每格先落盘 `cache/preds/` 再读 GT 评估。"
    )
    lines.append("")

    # =========================================================================
    # SECTION 0 (FRONT PAGE): 3 REQUIRED EXECUTIVE SUMMARIES
    # =========================================================================
    lines.append("## 0. 首页核心结论")
    lines.append("")

    # --- 0.1 Five-pool diff, 8A gate loss, and Oracle DP ceilings ---
    lines.append("### 0.1 双底座与 8A 对账、五池净增 TP/FP、`R_8A` 逐门损失拆解及固定 ΔFP 预算精确 Oracle 上限")
    lines.append("")
    m_base = st_summ["M"].get("BASE")
    b_base = st_summ["B"].get("BASE")
    gt_tot = gate_res.get("total", {})
    if m_base and b_base and gt_tot:
        u_tp = sum(c["reconcile"]["U"]["tp"] for c in eval_cells.values())
        u_fp = sum(c["reconcile"]["U"]["fp"] for c in eval_cells.values())
        u_sc = sum(c["reconcile"]["U"]["scenes"] for c in eval_cells.values())
        lines.append(
            f"- **三基线精确对账（`{n_done}/30` 格）**：主底座 `M = B ∪ (C ∩ peer)` = **`{m_base['tp_total']}/{m_base['fp_total']}`**（`{m_base['scenes_hit']}/{m_base['scenes_den']}`，MCC **`{m_base['mcc_ms'][0]:.6f}`**）；低误报底座 `B = W ∪ G ∪ wq_2win` = **`{b_base['tp_total']}/{b_base['fp_total']}`**（`{b_base['scenes_hit']}/{b_base['scenes_den']}`，MCC **`{b_base['mcc_ms'][0]:.6f}`**，最差 FP **`{b_base['worst_fp']}`**）；8A 原始流式 `U` = **`{u_tp}/{u_fp}`**（`{u_sc}/{m_base['scenes_den']}`）；双向差 `diff(U, M)`：`U \\ M = +{gt_tot['U_minus_M_TP']} TP / +{gt_tot['U_minus_M_FP']} FP`，`M \\ U = {gt_tot['M_minus_U_TP']} TP / {gt_tot['M_minus_U_FP']} FP`（净差 `+{u_tp - m_base['tp_total']} TP / +{u_fp - m_base['fp_total']} FP`）。"
        )
    lines.append("")
    lines.append("#### (A) 五类候选池（含 `G1_x1`、流式五池并集及 9D 离线 `Q` 对照）净增 TP / FP 对比（[pool_diff30.csv](./pool_diff30.csv)）")
    lines.append("")
    lines.append("| 候选池 | 相对 `M` 净增 TP/FP (精确率) | `M` 独有 TP (五池中) | `M` 新增场景 | 相对 `B` 净增 TP/FP (精确率) | `B` 独有 TP (五池中) | `B` 新增场景 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for pn in POOL_ORDER:
        pm = pool_res["pools"]["M"].get(pn)
        pb = pool_res["pools"]["B"].get(pn)
        if not pm or not pb:
            continue
        um_s = "—" if pm["uniq_tp"] is None else f"`{pm['uniq_tp']}`"
        ub_s = "—" if pb["uniq_tp"] is None else f"`{pb['uniq_tp']}`"
        tag = " (离线对照，不入并集)" if pn == "Q_off9d" else ""
        lines.append(
            f"| `{pn}`{tag} | `+{pm['inc_tp']}/+{pm['inc_fp']}` (`{pm['inc_prec']:.4f}`) | {um_s} | `+{pm['n_new_scenes']}` | "
            f"`+{pb['inc_tp']}/+{pb['inc_fp']}` (`{pb['inc_prec']:.4f}`) | {ub_s} | `+{pb['n_new_scenes']}` |"
        )
    lines.append("")

    if gt_tot:
        lines.append("#### (B) `R_8A` (`U \\ M`) 按独立原始支路拆解的逐门拦截损失（[gate_loss30.csv](./gate_loss30.csv)）")
        lines.append("")
        lines.append("| 失败门 | 首个失败门独占归因 TP / FP | 任意支路命中该门 TP / FP | 备注 |")
        lines.append("|---|---:|---:|---|")
        gate_notes = {
            "R4_top2": "8A `C_orig` (`R3 > cut`) 经 9A `R4_top2` 拦截",
            "coreAbs": "过 `R4_top2` 但 `d[v] <= abs_core_floor` 拦截",
            "W_resSafe": "8A `W_gated` 被 `L <= val_L_max 且 A <= tau_high_A` 拦截",
            "G_agree": "8A `G2_A` 被 `J < ln(100)` 拦截",
            "peer": "过 `R4_top2 + coreAbs` 但无 `D|W|G` 同分量对端拦截",
            "D_only_drop": "8A `D_A` 仅作内部对端状态保留、不独有发报",
        }
        for g in GATE_ORDER:
            lines.append(
                f"| `{g}` | `{gt_tot[f'prim_{g}_TP']} / {gt_tot[f'prim_{g}_FP']}` | `{gt_tot[f'any_{g}_TP']} / {gt_tot[f'any_{g}_FP']}` | {gate_notes[g]} |"
            )
        lines.append(
            f"| **合计 (`U \\ M`)** | **`{gt_tot['U_minus_M_TP']} / {gt_tot['U_minus_M_FP']}`** | 多支路 (`≥2` 原始 8A 支路): **`{gt_tot['multi_raw8a_TP']} / {gt_tot['multi_raw8a_FP']}`** | 原始支路 `C_orig={gt_tot['raw_C_orig_TP']}/{gt_tot['raw_C_orig_FP']}`, `D_A={gt_tot['raw_D_A_TP']}/{gt_tot['raw_D_A_FP']}`, `W_gated={gt_tot['raw_W_gated_TP']}/{gt_tot['raw_W_gated_FP']}`, `G2_A={gt_tot['raw_G2_A_TP']}/{gt_tot['raw_G2_A_FP']}` |"
        )
        lines.append("")

    # (C) Oracle DP exact ceilings at ΔFP <= 0/30/60/100/150 on union5_stream (+ best single pool)
    lines.append("#### (C) 固定 ΔFP 预算（`≤ 0 / 30 / 60 / 100 / 150`）精确 Oracle DP 上限（流式五池并集 `union5_stream`，[oracle_recall_budget.csv](./oracle_recall_budget.csv)）")
    lines.append("")
    lines.append("| 底座 | 分组 | 目标 | 最佳排序 (ΔFP≤100) | `ΔFP≤0` (TP / MCC / sc) | `ΔFP≤30` | `ΔFP≤60` | `ΔFP≤100` (达标?) | `ΔFP≤150` |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for bname in ("M", "B"):
        for gname in ("per_cell_30", "by_dataset_6", "global_1"):
            for obj in ("tp", "mcc", "scenes"):
                # Pick best ranking at budget=100 for this (bname, union5_stream, gname, obj)
                cands_r = [
                    (rn, dp_summ[(bname, "union5_stream", rn, gname, obj, 100)])
                    for rn in ORACLE_RANKINGS
                    if (bname, "union5_stream", rn, gname, obj, 100) in dp_summ
                ]
                if not cands_r:
                    continue
                def _okey(item: tuple[str, dict[str, Any]]) -> tuple[float, ...]:
                    r = item[1]
                    if obj == "tp":
                        return (r["inc_TP"], -r["inc_FP"], r["macro_MCC"], r["final_scenes"])
                    if obj == "mcc":
                        return (r["macro_MCC"], r["inc_TP"], -r["inc_FP"], r["final_scenes"])
                    return (r["final_scenes"], r["inc_TP"], -r["inc_FP"], r["macro_MCC"])
                best_rn, _ = max(cands_r, key=_okey)
                cols = []
                for lim in BUDGET_LIMITS:
                    r = dp_summ[(bname, "union5_stream", best_rn, gname, obj, lim)]
                    s_c = f"`+{r['inc_TP']}/+{r['inc_FP']}`, `{r['macro_MCC']:.4f}`, `{r['final_scenes']}`"
                    if lim == 100:
                        s_c += " (**达标**)" if r["meets_tp24_fp100_mcc0165"] else " (未达)"
                    cols.append(s_c)
                lines.append(f"| `{bname}` | `{gname}` | `{obj}` | `{best_rn}` | " + " | ".join(cols) + " |")
    lines.append("")

    # --- 0.2 All streaming rules on M and B ---
    lines.append("### 0.2 全量流式增检规则（含预设组合）在 `M` 与 `B` 双底座上的 30 格实测总表（[stream_rescue30.csv](./stream_rescue30.csv)）")
    lines.append("")
    for bname, b_desc in (
        ("M", "主底座 `M = B ∪ (C ∩ peer)`（基准 `246/800`, `53/60`, MCC `0.155496`）"),
        ("B", "低误报底座 `B = W ∪ G ∪ wq_2win`（基准 `203/506`, `53/60`, MCC `0.150197`, 最差 FP `33`）"),
    ):
        lines.append(f"#### 底座 `{bname}`：{b_desc}")
        lines.append("")
        extra_col = " `B≤33` |" if bname == "B" else ""
        extra_sep = "---:|" if bname == "B" else ""
        lines.append(
            f"| 规则 | ΔTP / ΔFP | 增量精确率 | 6集宏均 Precision | Recall | F1 | MCC (±std, 配对ΔMCC, 5种子W/T/L) | 场景 (`/60`) | 命中格 (`/30`) | 最差FP |{extra_col} 共同场景首报延迟差 mean/med/max (s) | 达标 (`≥24 & ≤100 & ≥0.165`) |"
        )
        lines.append(f"|---|---:|---:|---:|---:|---:|---|---:|---:|---:|{extra_sep}---:|---:|")
        # Show BASE first, then sorted by (meets_goal desc, mcc desc, dtp desc, -dfp desc)
        rkeys = list(st_summ[bname].keys())
        ordered_r = ["BASE"] + sorted(
            [k for k in rkeys if k != "BASE"],
            key=lambda k: (-st_summ[bname][k]["meets_goal"], -st_summ[bname][k]["mcc_ms"][0], -st_summ[bname][k]["dtp_total"], st_summ[bname][k]["dfp_total"], k),
        )
        for rn in ordered_r:
            ag = st_summ[bname][rn]
            nc = ag["n_cells"]
            wtl = f"{ag['seed_wtl'][0]}/{ag['seed_wtl'][1]}/{ag['seed_wtl'][2]}" if is_full else f"c:{ag['cell_wtl'][0]}/{ag['cell_wtl'][1]}/{ag['cell_wtl'][2]}"
            p_del = (
                f"`{ag['paired_delay_mean']:+.1f}/{ag['paired_delay_med']:+.1f}/{ag['paired_delay_max']:+.1f}` (n={ag['n_common_scenes']})"
                if ag["paired_delay_mean"] is not None else "—"
            )
            b33_s = f" `{'Y' if ag['worst_fp'] <= 33 else 'N'}` |" if bname == "B" else ""
            goal_s = "**`YES`**" if ag["meets_goal"] else "`NO`"
            lines.append(
                f"| `{rn}` | `+{ag['dtp_total']}/+{ag['dfp_total']}` | `{ag['inc_prec']:.4f}` | `{ag['prec_ms'][0]:.4f}` | `{ag['rec_ms'][0]:.4f}` | `{ag['f1_ms'][0]:.4f}` | "
                f"`{_fmt_ms(*ag['mcc_ms'], 6)}` (`{ag['mcc_diff_seed_ms'][0]:+.6f}`, {wtl}) | `{ag['scenes_hit']}/{ag['scenes_den']}` | `{ag['hit_cells']}/{nc}` | `{ag['worst_fp']}` |{b33_s} {p_del} | {goal_s} |"
            )
        lines.append("")

    # --- 0.3 THEIA_E5 S2 comp 300 4-GT-node recovery audit + Stage 9B VELOX latest progress ---
    lines.append("### 0.3 `THEIA_E5 S2` 分量 `300` 四节点恢复核查明细与 Stage 9B VELOX 最新盘点")
    lines.append("")
    c_te2 = eval_cells.get(("THEIA_E5", 2))
    if c_te2 and c_te2.get("comp300_audit"):
        c3 = c_te2["comp300_audit"]
        lines.append(
            f"- **`THEIA_E5 S2` 分量 `300` 几何与门槛参数**：`n = {len(c3['nodes'])}`（满足 `3 ≤ n ≤ 6`），`R3 = {c3['R3']:.6f}`，`R4 = {c3['R4']:.6f}`，`R4_top2 cut = {c3['cut']:.6f}`（满足 `R4 ≤ cut < R3`），闭窗结算时刻 `t_settle = {c3['settle_t_rel_sec']}s`（数据集首 GT 时刻 `{c3['ds_first_gt_rel_sec']}s`）。"
        )
        lines.append("")
        lines.append("| 节点 ID | 规范键 | 类型 | GT | 分量内 `a_v` | 结算时 `J` (`≥ln100`?) | 最终 `J` / `A` / `R_act05` | `M` 底座 `G4_pool/node/pair/mean` 首报 (s) | `B` 底座 `G4_pair` / `combo1234_pair` 首报 (s) |")
        lines.append("|---:|---|---|---|---:|---:|---|---:|---:|")
        for nd in c3["nodes"]:
            j_st = f"{nd['J_settle']:.4f}" if nd["J_settle"] is not None else "None"
            fm = nd["first_emit_M_sec"]
            fb = nd["first_emit_B_sec"]
            fm_s = f"{fm['G4_pool']} / {fm['G4_node']} / {fm['G4_pair']} / {fm['G4_mean']}"
            fb_s = f"{fb['G4_pair']} / {fb['combo1234_pair']}"
            lines.append(
                f"| `{nd['nid']}` | `{nd['key']}` | `{nd['node_type']}` | `{'TP' if nd['is_gt'] else 'FP'}` | `{nd['a_comp']:.4f}` | `{j_st}` (`{'Y' if nd['high_J_settle'] else 'N'}`) | `{nd['J_final']:.4f}` / `{nd['A_final']:.4f}` / `{nd['R_activity05_final']:.4f}` | `{fm_s}` | `{fb_s}` |"
            )
        lines.append("")

    velox_by_ds = {ds: sorted(s for (bl, d, s) in ms_bl if bl == "VELOX" and d == ds) for ds in ALL_DATASETS}
    lines.append(
        f"- **Stage 9B 只读最新进度**：`ORTHRUS` **`{b9_status['orthrus_total_cells_done']}/30`** 格（6 集全齐 5 种子）；统一 `VELOX` **`{b9_status['velox_total_cells_done']}/30`** 格（"
        + "，".join(f"`{ds}` `{len(velox_by_ds[ds])}/5` {velox_by_ds[ds]}" for ds in ALL_DATASETS)
        + "）。"
    )
    lines.append("")

    # Compact 6-dataset comparison vs 7 baselines for best M and B 9G rules!
    best_m_rn = max(
        [k for k in st_summ["M"] if k != "BASE"],
        key=lambda k: (st_summ["M"][k]["meets_goal"], st_summ["M"][k]["mcc_ms"][0], -st_summ["M"][k]["dfp_total"]),
    )
    best_b_rn = max(
        [k for k in st_summ["B"] if k != "BASE"],
        key=lambda k: (st_summ["B"][k]["worst_fp"] <= 33, st_summ["B"][k]["mcc_ms"][0], -st_summ["B"][k]["dfp_total"]),
    )
    mstc_spec = [
        ("MSTC_M (9E peer+wq2)", "M", "BASE"),
        (f"MSTC_9G_M+{best_m_rn}", "M", best_m_rn),
        ("MSTC_9G_M+combo14_pair", "M", "combo14_pair"),
        ("MSTC_9G_M+combo1234_pair", "M", "combo1234_pair"),
        ("MSTC_B (9F W∪G∪wq2)", "B", "BASE"),
        (f"MSTC_9G_B+{best_b_rn}", "B", best_b_rn),
    ]
    # Deduplicate same (base, rule)
    seen_sp = set()
    mstc_spec_uniq = []
    for item in mstc_spec:
        if (item[1], item[2]) not in seen_sp:
            seen_sp.add((item[1], item[2]))
            mstc_spec_uniq.append(item)

    lines.append("#### 六集逐集对标七基线最新总表（ADP/AP 直接复用 9D `R_activity05`）")
    lines.append("")
    for ds_idx, ds in enumerate(ALL_DATASETS, 1):
        dmf = manifest["datasets"][ds]
        n_sc_ds = len(dmf["scenarios"])
        lines.append(f"##### 表 0.{ds_idx} `{ds}`（`{dmf['os']}`, `U={dmf['eval_universe']:,}`, `GT={dmf['n_gt_active']}`, `场景={n_sc_ds}`）")
        lines.append("")
        lines.append("| 方法 | 排序名 | 已完工配对 | TP | FP | Precision | Recall | F1 | MCC | ADP (PM6) | ADP (TieSafe) | AP | 场景命中 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bl in BASELINES_7:
            avail = [ms_bl[(bl, ds, s)] for s in SEEDS if (bl, ds, s) in ms_bl]
            nd = len(avail)
            if nd == 0:
                continue
            rname_b = rep9d.BASELINE_RANK_NAMES[bl]
            adps = [x["adp_pidsmaker"] for x in avail if x["adp_pidsmaker"] is not None]
            adpts = [x["adp_tie_safe"] for x in avail if x["adp_tie_safe"] is not None]
            aps = [x["ap_full"] for x in avail if x["ap_full"] is not None]
            tp_s = _fmt_ms(*_mean_std([x["TP"] for x in avail]), 2) if nd > 1 else f"{avail[0]['TP']}"
            fp_s = _fmt_ms(*_mean_std([x["FP"] for x in avail]), 2) if nd > 1 else f"{avail[0]['FP']}"
            pr_s = _fmt_ms(*_mean_std([x["Precision"] for x in avail]), 4) if nd > 1 else f"{avail[0]['Precision']:.4f}"
            rc_s = _fmt_ms(*_mean_std([x["Recall"] for x in avail]), 4) if nd > 1 else f"{avail[0]['Recall']:.4f}"
            f1_s = _fmt_ms(*_mean_std([x["F1"] for x in avail]), 4) if nd > 1 else f"{avail[0]['F1']:.4f}"
            mc_s = _fmt_ms(*_mean_std([x["MCC"] for x in avail]), 4) if nd > 1 else f"{avail[0]['MCC']:.4f}"
            adp_s = (_fmt_ms(*_mean_std(adps), 4) if len(adps) > 1 else f"{adps[0]:.4f}") if adps else "—"
            ats_s = (_fmt_ms(*_mean_std(adpts), 4) if len(adpts) > 1 else f"{adpts[0]:.4f}") if adpts else "—"
            ap_s = (_fmt_ms(*_mean_std(aps), 4) if len(aps) > 1 else f"{aps[0]:.4f}") if aps else "—"
            sc_s = f"{sum(x['scenes'] for x in avail)}/{nd * n_sc_ds}"
            lines.append(f"| `{bl}` | `{rname_b}` | `{nd}/5` | `{tp_s}` | `{fp_s}` | `{pr_s}` | `{rc_s}` | `{f1_s}` | `{mc_s}` | `{adp_s}` | `{ats_s}` | `{ap_s}` | `{sc_s}` |")

        for disp_n, bn, rn in mstc_spec_uniq:
            dms = st_summ[bn].get(rn, {}).get("per_ds", {}).get(ds)
            if not dms:
                continue
            ns = dms["n_seeds"]
            adp_vals = [adp_9d[("R_activity05", ds, s)]["adp_pidsmaker"] for s in SEEDS if ("R_activity05", ds, s) in adp_9d]
            ats_vals = [adp_9d[("R_activity05", ds, s)]["adp_tie_safe"] for s in SEEDS if ("R_activity05", ds, s) in adp_9d]
            ap_vals = [adp_9d[("R_activity05", ds, s)]["ap_full"] for s in SEEDS if ("R_activity05", ds, s) in adp_9d]
            adp_s = _fmt_ms(*_mean_std(adp_vals), 4) if adp_vals else "—"
            ats_s = _fmt_ms(*_mean_std(ats_vals), 4) if ats_vals else "—"
            ap_s = _fmt_ms(*_mean_std(ap_vals), 4) if ap_vals else "—"
            lines.append(
                f"| **`{disp_n}`** | `MSTC_R_activity05` (复用9D) | `{ns}/5` | `{_fmt_ms(*dms['tp_ms'], 2)}` | `{_fmt_ms(*dms['fp_ms'], 2)}` | "
                f"`{_fmt_ms(*dms['prec_ms'], 4)}` | `{_fmt_ms(*dms['rec_ms'], 4)}` | `{_fmt_ms(*dms['f1_ms'], 4)}` | `{_fmt_ms(*dms['mcc_ms'], 4)}` | "
                f"`{adp_s}` | `{ats_s}` | `{ap_s}` | `{dms['scenes_hit']}/{dms['scenes_den']}` |"
            )
        lines.append("")

    # =========================================================================
    # SECTION 1: G1 ANCHOR ATTRIBUTION & 3-CLASS BREAKDOWN
    # =========================================================================
    lines.append("## 1. `G1` 误报锚点归因与候选池三分类审计")
    lines.append("")
    lines.append("### 1.1 `G1_raw` 与 `G1_x1` 候选池三分类（孤立双节点 / 未过资格分量 / 已过资格未输出）")
    lines.append("")
    lines.append("| 底座 | 候选池 | 孤立双节点 (`isolated_pair`) TP/FP | 未过资格分量 (`unqualified_comp`) TP/FP | 已过资格未输出 (`qualified_not_emitted`) TP/FP |")
    lines.append("|---|---|---:|---:|---:|")
    for bname in ("M", "B"):
        for gp in ("G1_raw", "G1_x1"):
            d = pool_res["g1_class"][bname][gp]
            lines.append(
                f"| `{bname}` | `{gp}` | `{d['isolated_pair']['tp']}/{d['isolated_pair']['fp']}` | "
                f"`{d['unqualified_comp']['tp']}/{d['unqualified_comp']['fp']}` | "
                f"`{d['qualified_not_emitted']['tp']}/{d['qualified_not_emitted']['fp']}` |"
            )
    lines.append("")

    lines.append("### 1.2 `G1` 各规则误报锚点致新增 FP 统计（主底座 `M` 与低误报底座 `B`）")
    lines.append("")
    lines.append("| 底座 | `G1` 规则 | ΔTP / ΔFP | FP 来自误报锚点 (`fp_anc`) | FP 来自真阳锚点 (`tp_anc`) | FP 混合锚点 | 误报锚点占新增 FP 比例 | TP 来自真阳/误报锚点 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    g1_show = [
        "G1_same_raw", "G1_same_x1", "G1_same_x1_J", "G1_same_x15_J", "G1_same_x2_J", "G1_same_halfA_J",
        "G1_post_raw", "G1_post_x1", "G1_post_x1_J", "G1_post_x15_J", "G1_post_x2_J", "G1_post_halfA_J",
        "G1_both_x1_J",
    ]
    for bname in ("M", "B"):
        for rn in g1_show:
            ag = st_summ[bname].get(rn)
            if not ag or not ag["g1_anc"]:
                continue
            ga = ag["g1_anc"]
            dfp = ag["dfp_total"]
            pct = f"{100.0 * ga['fp_from_fp'] / dfp:.1f}%" if dfp > 0 else "—"
            lines.append(
                f"| `{bname}` | `{rn}` | `+{ag['dtp_total']}/+{dfp}` | `{ga['fp_from_fp']}` | `{ga['fp_from_tp']}` | `{ga['fp_from_mix']}` | `{pct}` | `{ga['tp_from_tp']}/{ga['tp_from_fp']}` |"
            )
    lines.append("")

    # =========================================================================
    # SECTION 2: PER-DATASET GATE LOSS & ORACLE DP DETAIL BY POOL/RANKING
    # =========================================================================
    lines.append("## 2. 逐集 `R_8A` 逐门损失与各池 Oracle DP 上限对比")
    lines.append("")
    lines.append("### 2.1 `U \\ M` 逐集首个失败门分布（`TP/FP`）")
    lines.append("")
    lines.append("| 数据集 | `U \\ M` | `M \\ U` | `R4_top2` | `coreAbs` | `W_resSafe` | `G_agree` | `peer` | `D_only_drop` | 多支路 (`≥2`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ALL_DATASETS:
        dr = gate_res["ds"].get(ds)
        if not dr:
            continue
        lines.append(
            f"| `{ds}` | `{dr['U_minus_M_TP']}/{dr['U_minus_M_FP']}` | `{dr['M_minus_U_TP']}/{dr['M_minus_U_FP']}` | "
            + " | ".join(f"`{dr[f'prim_{g}_TP']}/{dr[f'prim_{g}_FP']}`" for g in GATE_ORDER)
            + f" | `{dr['multi_raw8a_TP']}/{dr['multi_raw8a_FP']}` |"
        )
    lines.append("")

    lines.append("### 2.2 各单一池与五池并集在 `ΔFP ≤ 100` 下的 Oracle DP 上限对比（底座 `M`，`R_activity05` vs `J`）")
    lines.append("")
    lines.append("| 池 | 排序 | `per_cell_30` (TP / MCC / sc) | `by_dataset_6` (TP / MCC / sc) | `global_1` (TP / MCC / sc) |")
    lines.append("|---|---|---|---|---|")
    for pn in ORACLE_POOLS:
        for rn in ("R_activity05", "J"):
            cols = []
            for gn in ("per_cell_30", "by_dataset_6", "global_1"):
                r_tp = dp_summ.get(("M", pn, rn, gn, "tp", 100))
                r_mc = dp_summ.get(("M", pn, rn, gn, "mcc", 100))
                r_sc = dp_summ.get(("M", pn, rn, gn, "scenes", 100))
                if r_tp and r_mc and r_sc:
                    cols.append(f"`+{r_tp['inc_TP']}` (fp={r_tp['inc_FP']}) / `{r_mc['macro_MCC']:.4f}` / `{r_sc['final_scenes']}`")
                else:
                    cols.append("—")
            lines.append(f"| `{pn}` | `{rn}` | " + " | ".join(cols) + " |")
    lines.append("")

    # =========================================================================
    # SECTION 3: RUNTIME & DELIVERABLES AUDIT
    # =========================================================================
    lines.append("## 3. 运行审计与交付物清单")
    lines.append("")
    log_files = sorted((THIS_DIR / "logs").glob("*.log")) if (THIS_DIR / "logs").exists() else []
    latest_log = log_files[-1].name if log_files else "N/A"
    cell_cpu_sec = round(sum(float(c["pred_elapsed_sec"]) + float(c["eval_elapsed_sec"]) for c in eval_cells.values()), 2)
    max_rss = max((float(c["peak_rss_mib"]) for c in eval_cells.values()), default=0.0)
    lines.append(
        f"- **PID**：`{audit.get('pid', 'N/A')}`｜**日志**：`logs/{latest_log}`｜**峰值 RSS**：`{max_rss:.1f} MiB`｜**VRAM**：`0 MiB`（纯 CPU）"
    )
    lines.append(
        f"- **耗时**：首批 15 格（含 `THEIA_E5 S2`、`THEIA_E3`、`CLEARSCOPE_E5`）`{audit.get('pilot_sec', '—')}s`；全量 30 格单格计算合计 `{cell_cpu_sec}s`（总墙钟 `{audit.get('total_sec', '—')}s`）。"
    )
    lines.append(
        "- **交付文件（`experiments/stage9g/phase2b_tc6_stage9g/20261221_stage9g_v1/`）**：`STAGE9G_REPORT_ZH.md`、`pool_diff30.csv`、`gate_loss30.csv`、`oracle_recall_budget.csv`、`stream_rescue30.csv`、`SHA256SUMS.txt`、`mstc_9g.py`、`run_9g.py`、`report_9g.py`、`logs/`、`cache/`。"
    )
    lines.append("")

    rep_path = THIS_DIR / "STAGE9G_REPORT_ZH.md"
    tmp = rep_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(rep_path)
    return rep_path


def _write_sha256sums() -> None:
    targets = ["STAGE9G_REPORT_ZH.md", "pool_diff30.csv", "gate_loss30.csv", "oracle_recall_budget.csv", "stream_rescue30.csv"]
    out = []
    for name in targets:
        p = THIS_DIR / name
        if p.exists():
            out.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}")
    (THIS_DIR / "SHA256SUMS.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def compile_all_deliverables(phase_tag: str = "UPDATE") -> Path:
    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    eval_cells = {
        (ds, s): json.loads((EVAL_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
        for ds in ALL_DATASETS for s in SEEDS if (EVAL_DIR / f"{ds}_S{s}.json").exists()
    }
    _, ms_bl, b9_status = rep9d._load_stage9b_baselines(manifest)
    adp_9d = _load_9d_adp_lookup()

    pool_res = build_pool_diff30_csv(eval_cells)
    gate_res = build_gate_loss30_csv(eval_cells)
    dp_summ = build_oracle_recall_budget_csv(manifest, eval_cells)
    st_summ = build_stream_rescue30_csv(eval_cells)
    rep_path = write_report_md(
        phase_tag=phase_tag, manifest=manifest, eval_cells=eval_cells,
        pool_res=pool_res, gate_res=gate_res, dp_summ=dp_summ, st_summ=st_summ,
        ms_bl=ms_bl, b9_status=b9_status, adp_9d=adp_9d,
    )
    _write_sha256sums()
    print(f"[9G REPORT COMPILED] phase={phase_tag} cells={len(eval_cells)}/30 -> {rep_path}", flush=True)
    return rep_path


if __name__ == "__main__":
    compile_all_deliverables(phase_tag="ALL_COMPLETE_9G_V1_30CELLS")
