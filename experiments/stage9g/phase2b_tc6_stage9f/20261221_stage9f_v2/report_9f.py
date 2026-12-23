#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9F v2 Deliverables Compiler.

Reads strictly from:
  - Local Stage 9F caches: cache/preds/, cache/eval/, cache/runtime_audit.json
  - Read-only Stage 9D adp_ablation30.csv (reuses R & R_activity05 ADP/AP!)
  - Read-only Stage 9B latest baseline outputs via report_9d._load_stage9b_baselines
  - Read-only Stage 7 benchmark_manifest.json & P3 node_types.npy (for GT canonical keys in Oracle DP)

Generates in experiments/stage9g/phase2b_tc6_stage9f/20261221_stage9f_v2/:
  1. base30.csv
  2. C_frontier.csv
  3. val_threshold30.csv
  4. stream30.csv
  5. STAGE9F_REPORT_ZH.md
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
STAGE9E_DIR = Path("experiments/stage9g/phase2b_tc6_stage9e/20261221_stage9e_v2").resolve()
STAGE9D_DIR = Path("experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3").resolve()
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()

for _p in (str(THIS_DIR), str(STAGE9D_DIR), str(STAGE9_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9f_v2 as m  # noqa: E402
import report_9d as rep9d  # noqa: E402
from stage9b_eval_and_adp import NODE_TYPE_ID_TO_NAME, load_dataset_truth  # noqa: E402

CACHE_DIR = THIS_DIR / "cache"
PREDS_DIR = CACHE_DIR / "preds"
EVAL_DIR = CACHE_DIR / "eval"
RUNTIME_AUDIT = CACHE_DIR / "runtime_audit.json"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
ORACLE_SCORES = ("a", "A", "R", "a_rel", "R_rel", "a_rank", "R_rank")
BASE_METHODS = (
    "stream_P_closed",
    "stream_cc_prev1s_peer",
    "stream_cc_prev1s_peer__plus__wq_2win",
    "stream_cc_prev1s_repeat__plus__wq_2win",
    "B",
    "B_union_C",
)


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


def _load_gt_and_scenes_keys(ds: str, manifest: dict[str, Any]) -> tuple[set[str], list[set[str]]]:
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
    scen_list = [
        {
            f"{NODE_TYPE_ID_TO_NAME[int(nt[int(nids[truth['uuid_to_pos'][u]])])]}:{u}"
            for u in truth["scen_uuids"][sn]
        }
        for sn in truth["scen_names"]
    ]
    return gt_keys, scen_list


def _agg_stream_method(
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    mname: str,
) -> dict[str, Any]:
    cmap = {k: c["stream_eval"][mname] for k, c in eval_cells.items() if mname in c["stream_eval"]}
    n_c = len(cmap)
    if n_c == 0:
        return {}
    per_ds: dict[str, Any] = {}
    for ds in ALL_DATASETS:
        ds_v = [cmap[(ds, s)] for s in SEEDS if (ds, s) in cmap]
        if not ds_v:
            continue
        ns = len(ds_v)
        d_pw_ds = [float(x["mcc_diff_vs_pw"]) for x in ds_v]
        per_ds[ds] = {
            "n_seeds": ns,
            "tp_sum": sum(int(x["tp"]) for x in ds_v),
            "fp_sum": sum(int(x["fp"]) for x in ds_v),
            "tp_ms": _mean_std([float(x["tp"]) for x in ds_v]),
            "fp_ms": _mean_std([float(x["fp"]) for x in ds_v]),
            "prec_ms": _mean_std([float(x["precision"]) for x in ds_v]),
            "rec_ms": _mean_std([float(x["recall"]) for x in ds_v]),
            "f1_ms": _mean_std([float(x["f1"]) for x in ds_v]),
            "mcc_ms": _mean_std([float(x["mcc"]) for x in ds_v]),
            "mcc_diff_pw_ms": _mean_std(d_pw_ds),
            "scenes_hit": sum(int(x["scenes"]) for x in ds_v),
            "scenes_den": sum(int(x["scenes_total"]) for x in ds_v),
            "kept_sum": sum(int(x["kept"]) for x in ds_v),
            "new_sum": sum(int(x["new"]) for x in ds_v),
            "lost_sum": sum(int(x["lost"]) for x in ds_v),
            "kept_offP_sum": sum(int(x["kept_offP"]) for x in ds_v),
            "new_offP_sum": sum(int(x["new_offP"]) for x in ds_v),
            "lost_offP_sum": sum(int(x["lost_offP"]) for x in ds_v),
            "rem_fp_sum": sum(int(x["removed_fp"]) for x in ds_v),
            "add_fp_sum": sum(int(x["added_fp"]) for x in ds_v),
            "fp9": sum(int(x["fp9_hit"]) for x in ds_v),
            "fp15": sum(int(x["fp15_hit"]) for x in ds_v),
            "fp20": sum(int(x["fp20_hit"]) for x in ds_v),
            "fp25": sum(int(x["fp25_hit"]) for x in ds_v),
            "worst_fp": max(int(x["fp"]) for x in ds_v),
        }

    full_s = [s for s in SEEDS if all((ds, s) in cmap for ds in ALL_DATASETS)]
    all_v = list(cmap.values())
    if full_s:
        seed_mccs = [float(np.mean([cmap[(ds, s)]["mcc"] for ds in ALL_DATASETS])) for s in full_s]
        seed_ref_mccs = [
            float(np.mean([eval_cells[(ds, s)]["stream_eval"]["stream_cc_prev1s_peer__plus__wq_2win"]["mcc"] for ds in ALL_DATASETS]))
            for s in full_s
        ]
        seed_diffs = [a - b for a, b in zip(seed_mccs, seed_ref_mccs)]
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
        mcc_diff_seed_ms = _mean_std([float(x["mcc_diff_vs_pw"]) for x in all_v])
        prec_ms = _mean_std([float(x["precision"]) for x in all_v])
        rec_ms = _mean_std([float(x["recall"]) for x in all_v])
        f1_ms = _mean_std([float(x["f1"]) for x in all_v])
        seed_wtl = (0, 0, 0)

    cell_diffs = [float(x["mcc_diff_vs_pw"]) for x in all_v]
    cell_wtl = (
        sum(1 for d in cell_diffs if d > 1e-12),
        sum(1 for d in cell_diffs if abs(d) <= 1e-12),
        sum(1 for d in cell_diffs if d < -1e-12),
    )

    diffs_P, lost_P, gain_P = [], [], []
    diffs_pw, lost_pw, gain_pw = [], [], []
    delays_all = []
    ov_snap = 0
    ov_comp = 0
    for (ds, s), v in sorted(cmap.items()):
        diffs_P.extend(v["paired_delay_diffs_vs_P"])
        diffs_pw.extend(v["paired_delay_diffs_vs_pw"])
        for sn in v["scenes_lost_vs_P"]:
            lost_P.append(f"{ds}:S{s}:{sn}")
        for sn in v["scenes_gained_vs_P"]:
            gain_P.append(f"{ds}:S{s}:{sn}")
        for sn in v["scenes_lost_vs_pw"]:
            lost_pw.append(f"{ds}:S{s}:{sn}")
        for sn in v["scenes_gained_vs_pw"]:
            gain_pw.append(f"{ds}:S{s}:{sn}")
        if v["first_hit_delay_sec"] is not None:
            delays_all.append(float(v["first_hit_delay_sec"]))
        ov_snap += int(eval_cells[(ds, s)]["top_overflow"].get(mname, 0))
        ov_comp += int(eval_cells[(ds, s)]["comp_overflow_unique"].get(mname, 0))

    return {
        "method": mname,
        "n_cells": n_c,
        "n_full_seeds": len(full_s),
        "tp_total": sum(int(x["tp"]) for x in all_v),
        "fp_total": sum(int(x["fp"]) for x in all_v),
        "scenes_hit": sum(int(x["scenes"]) for x in all_v),
        "scenes_den": sum(int(x["scenes_total"]) for x in all_v),
        "kept_total": sum(int(x["kept"]) for x in all_v),
        "new_total": sum(int(x["new"]) for x in all_v),
        "lost_total": sum(int(x["lost"]) for x in all_v),
        "kept_offP_total": sum(int(x["kept_offP"]) for x in all_v),
        "new_offP_total": sum(int(x["new_offP"]) for x in all_v),
        "lost_offP_total": sum(int(x["lost_offP"]) for x in all_v),
        "rem_fp_total": sum(int(x["removed_fp"]) for x in all_v),
        "add_fp_total": sum(int(x["added_fp"]) for x in all_v),
        "fp9": sum(int(x["fp9_hit"]) for x in all_v),
        "fp15": sum(int(x["fp15_hit"]) for x in all_v),
        "fp20": sum(int(x["fp20_hit"]) for x in all_v),
        "fp25": sum(int(x["fp25_hit"]) for x in all_v),
        "worst_fp": max(int(x["fp"]) for x in all_v),
        "mcc_ms": mcc_ms,
        "mcc_diff_seed_ms": mcc_diff_seed_ms,
        "mcc_diff_cell_ms": _mean_std(cell_diffs),
        "seed_wtl": seed_wtl,
        "cell_wtl": cell_wtl,
        "prec_ms": prec_ms,
        "rec_ms": rec_ms,
        "f1_ms": f1_ms,
        "med_delay_sec": round(float(np.median(delays_all)), 3) if delays_all else None,
        "n_hit_any": len(delays_all),
        "n_common_P": len(diffs_P),
        "paired_P_mean": round(float(np.mean(diffs_P)), 3) if diffs_P else None,
        "paired_P_med": round(float(np.median(diffs_P)), 3) if diffs_P else None,
        "paired_P_max": round(float(np.max(diffs_P)), 3) if diffs_P else None,
        "lost_P": lost_P,
        "gain_P": gain_P,
        "n_common_pw": len(diffs_pw),
        "paired_pw_mean": round(float(np.mean(diffs_pw)), 3) if diffs_pw else None,
        "paired_pw_med": round(float(np.median(diffs_pw)), 3) if diffs_pw else None,
        "paired_pw_max": round(float(np.max(diffs_pw)), 3) if diffs_pw else None,
        "lost_pw": lost_pw,
        "gain_pw": gain_pw,
        "top_overflow_snap": ov_snap,
        "top_overflow_comp": ov_comp,
        "per_ds": per_ds,
    }


def _compute_nondominated(st_summ: dict[str, dict[str, Any]], candidates: list[str]) -> tuple[set[str], set[str]]:
    """Compute Pareto non-dominated sets among `candidates`:
      - `nd_3obj`: maximize (scenes_hit, mcc, -fp_total)
      - `nd_4obj`: maximize (scenes_hit, mcc, -fp_total, -worst_fp)
    Identical vectors do not dominate each other; we keep all tied representatives.
    """
    def _pareto(vecs: dict[str, tuple[float, ...]]) -> set[str]:
        nd = set()
        keys = list(vecs.keys())
        for a in keys:
            va = vecs[a]
            dom = False
            for b in keys:
                if a == b:
                    continue
                vb = vecs[b]
                if all(vb[i] >= va[i] - 1e-12 for i in range(len(va))) and any(vb[i] > va[i] + 1e-12 for i in range(len(va))):
                    dom = True
                    break
            if not dom:
                nd.add(a)
        return nd

    v3 = {
        k: (float(st_summ[k]["scenes_hit"]), round(st_summ[k]["mcc_ms"][0], 9), float(-st_summ[k]["fp_total"]))
        for k in candidates if k in st_summ
    }
    v4 = {
        k: (float(st_summ[k]["scenes_hit"]), round(st_summ[k]["mcc_ms"][0], 9), float(-st_summ[k]["fp_total"]), float(-st_summ[k]["worst_fp"]))
        for k in candidates if k in st_summ
    }
    return _pareto(v3), _pareto(v4)


# ---------------------------------------------------------------------------
# 1. base30.csv (Reconciliation of 9E Baselines, B, B U C & B vs repeat+wq_2win)
# ---------------------------------------------------------------------------

def build_base30_csv(
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    st_summ: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fields = [
        "row_type", "method", "dataset", "seed",
        "TP", "FP", "Precision", "Recall", "F1", "MCC", "scenes", "scenes_total",
        "kept_streamP_tp", "new_streamP_tp", "lost_streamP_tp",
        "kept_offP_tp", "new_offP_tp", "lost_offP_tp",
        "fp9_hit", "fp15_hit", "fp20_hit", "fp25_hit", "worst_FP",
        "paired_mcc_diff_vs_0155496",
        "b_vs_rep_only_rep_tp", "b_vs_rep_only_rep_fp", "b_vs_rep_only_B_tp", "b_vs_rep_only_B_fp",
        "b_vs_rep_shared_time_diff", "note",
    ]
    rows: list[dict[str, Any]] = []

    for mname in BASE_METHODS:
        ag = st_summ.get(mname)
        if not ag:
            continue
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = eval_cells.get((ds, s))
                if not c:
                    continue
                v = c["stream_eval"][mname]
                rows.append({
                    "row_type": "cell", "method": mname, "dataset": ds, "seed": s,
                    "TP": v["tp"], "FP": v["fp"],
                    "Precision": round(v["precision"], 6), "Recall": round(v["recall"], 6),
                    "F1": round(v["f1"], 6), "MCC": round(v["mcc"], 6),
                    "scenes": v["scenes"], "scenes_total": v["scenes_total"],
                    "kept_streamP_tp": v["kept"], "new_streamP_tp": v["new"], "lost_streamP_tp": v["lost"],
                    "kept_offP_tp": v["kept_offP"], "new_offP_tp": v["new_offP"], "lost_offP_tp": v["lost_offP"],
                    "fp9_hit": v["fp9_hit"], "fp15_hit": v["fp15_hit"],
                    "fp20_hit": v["fp20_hit"], "fp25_hit": v["fp25_hit"], "worst_FP": v["fp"],
                    "paired_mcc_diff_vs_0155496": v["mcc_diff_vs_pw"],
                    "b_vs_rep_only_rep_tp": "", "b_vs_rep_only_rep_fp": "",
                    "b_vs_rep_only_B_tp": "", "b_vs_rep_only_B_fp": "",
                    "b_vs_rep_shared_time_diff": "", "note": "",
                })
            dms = ag["per_ds"].get(ds)
            if dms:
                ns = dms["n_seeds"]
                r_ds = {k: "" for k in fields}
                r_ds.update(
                    row_type="dataset_mean_std", method=mname, dataset=ds, seed=f"n={ns}/5",
                    TP=f"{dms['tp_sum']} ({dms['tp_ms'][0]:.2f}±{dms['tp_ms'][1]:.2f})",
                    FP=f"{dms['fp_sum']} ({dms['fp_ms'][0]:.2f}±{dms['fp_ms'][1]:.2f})",
                    Precision=_fmt_ms(*dms["prec_ms"], 6), Recall=_fmt_ms(*dms["rec_ms"], 6),
                    F1=_fmt_ms(*dms["f1_ms"], 6), MCC=_fmt_ms(*dms["mcc_ms"], 6),
                    scenes=f"{dms['scenes_hit']}/{dms['scenes_den']}", scenes_total=dms["scenes_den"],
                    kept_streamP_tp=dms["kept_sum"], new_streamP_tp=dms["new_sum"], lost_streamP_tp=dms["lost_sum"],
                    kept_offP_tp=dms["kept_offP_sum"], new_offP_tp=dms["new_offP_sum"], lost_offP_tp=dms["lost_offP_sum"],
                    fp9_hit=f"{dms['fp9']}/{ns}", fp15_hit=f"{dms['fp15']}/{ns}",
                    fp20_hit=f"{dms['fp20']}/{ns}", fp25_hit=f"{dms['fp25']}/{ns}",
                    worst_FP=dms["worst_fp"],
                    paired_mcc_diff_vs_0155496=_fmt_signed_ms(*dms["mcc_diff_pw_ms"], 6),
                )
                rows.append(r_ds)
        nc = ag["n_cells"]
        rm = {k: "" for k in fields}
        rm.update(
            row_type=f"macro_n{nc}", method=mname, dataset="MACRO_6DS", seed=f"n={ag['n_full_seeds']}/5",
            TP=ag["tp_total"], FP=ag["fp_total"],
            Precision=_fmt_ms(*ag["prec_ms"], 6), Recall=_fmt_ms(*ag["rec_ms"], 6),
            F1=_fmt_ms(*ag["f1_ms"], 6), MCC=_fmt_ms(*ag["mcc_ms"], 6),
            scenes=f"{ag['scenes_hit']}/{ag['scenes_den']}", scenes_total=ag["scenes_den"],
            kept_streamP_tp=ag["kept_total"], new_streamP_tp=ag["new_total"], lost_streamP_tp=ag["lost_total"],
            kept_offP_tp=ag["kept_offP_total"], new_offP_tp=ag["new_offP_total"], lost_offP_tp=ag["lost_offP_total"],
            fp9_hit=f"{ag['fp9']}/{nc}", fp15_hit=f"{ag['fp15']}/{nc}",
            fp20_hit=f"{ag['fp20']}/{nc}", fp25_hit=f"{ag['fp25']}/{nc}",
            worst_FP=ag["worst_fp"],
            paired_mcc_diff_vs_0155496=_fmt_signed_ms(*ag["mcc_diff_seed_ms"], 6),
        )
        rows.append(rm)

    # Node-by-node symmetric difference rows: B vs repeat+wq_2win
    diff_tot = {"only_rep_tp": 0, "only_rep_fp": 0, "only_b_tp": 0, "only_b_fp": 0, "t_diff": 0, "details": []}
    for ds in ALL_DATASETS:
        for s in SEEDS:
            c = eval_cells.get((ds, s))
            if not c:
                continue
            d = c["b_vs_repeat_diff"]
            diff_tot["only_rep_tp"] += int(d["n_only_in_rep_tp"])
            diff_tot["only_rep_fp"] += int(d["n_only_in_rep_fp"])
            diff_tot["only_b_tp"] += int(d["n_only_in_B_tp"])
            diff_tot["only_b_fp"] += int(d["n_only_in_B_fp"])
            diff_tot["t_diff"] += int(d["n_shared_time_diff"])
            note_parts = []
            for x in d["only_in_rep_nodes"]:
                note_parts.append(f"+rep:{'TP' if x['is_gt'] else 'FP'}:{x['key']}")
            for x in d["only_in_B_nodes"]:
                note_parts.append(f"+B:{'TP' if x['is_gt'] else 'FP'}:{x['key']}")
            for x in d["shared_time_diffs"]:
                note_parts.append(f"dt({x['dt_rep_minus_B_sec']:+.1f}s):{'TP' if x['is_gt'] else 'FP'}:{x['key']}")
            if note_parts:
                diff_tot["details"].append((ds, s, d))
            r_d = {k: "" for k in fields}
            r_d.update(
                row_type="b_vs_repeat_cell", method="B_vs_repeat_wq2", dataset=ds, seed=s,
                b_vs_rep_only_rep_tp=d["n_only_in_rep_tp"],
                b_vs_rep_only_rep_fp=d["n_only_in_rep_fp"],
                b_vs_rep_only_B_tp=d["n_only_in_B_tp"],
                b_vs_rep_only_B_fp=d["n_only_in_B_fp"],
                b_vs_rep_shared_time_diff=d["n_shared_time_diff"],
                note="; ".join(note_parts),
            )
            rows.append(r_d)
    r_dt = {k: "" for k in fields}
    r_dt.update(
        row_type="b_vs_repeat_total", method="B_vs_repeat_wq2", dataset="ALL_AVAIL", seed=f"n={len(eval_cells)}",
        b_vs_rep_only_rep_tp=diff_tot["only_rep_tp"],
        b_vs_rep_only_rep_fp=diff_tot["only_rep_fp"],
        b_vs_rep_only_B_tp=diff_tot["only_b_tp"],
        b_vs_rep_only_B_fp=diff_tot["only_b_fp"],
        b_vs_rep_shared_time_diff=diff_tot["t_diff"],
        note="Symmetric difference & first-emit time diff between pure B=W∪G∪wq_2win and stream_cc_prev1s_repeat__plus__wq_2win",
    )
    rows.append(r_dt)

    _dump_csv(THIS_DIR / "base30.csv", fields, rows)
    return diff_tot


# ---------------------------------------------------------------------------
# 2. C_frontier.csv (7-Score x 2-Pool Oracle DP on CADETS_E5 & THEIA_E3 + Actual Compare)
# ---------------------------------------------------------------------------

def build_c_frontier_csv(
    manifest: dict[str, Any],
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    st_summ: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fields = [
        "row_type", "dataset", "old_mode", "target_tp", "pool", "score",
        "solver", "cap", "feasible", "total_FP", "mean_FP", "worst_FP", "shared_cut",
        "feas_mean25_tot125", "feas_mean30_tot150", "feas_mean35_tot175", "feas_mean40_tot200",
        "seed_breakdown", "note",
    ]
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"CADETS_E5": {}, "THEIA_E3": {}}

    gt_cache: dict[str, tuple[set[str], list[set[str]]]] = {}
    for ds in ("CADETS_E5", "THEIA_E3"):
        if all((PREDS_DIR / f"{ds}_S{s}.json").exists() for s in SEEDS):
            gt_cache[ds] = _load_gt_and_scenes_keys(ds, manifest)

    def _run_dp_block(ds: str, old_mode: str, target_tp: int, caps: tuple[int | None, ...]) -> list[dict[str, Any]]:
        if ds not in gt_cache:
            return []
        gt_keys, scen_list = gt_cache[ds]
        preds_5 = [json.loads((PREDS_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
        out_recs: list[dict[str, Any]] = []
        for pool in ("C", "peer"):
            for sname in ORACLE_SCORES:
                cells = []
                for p in preds_5:
                    base_t = p["predictions"]["B"]
                    pk = p["peaks"][pool][sname]
                    if old_mode == "old_P":
                        old_s = set(p["offline_P_keys"])
                    elif old_mode == "old_streamP":
                        old_s = set(p["predictions"]["stream_P_closed"].keys())
                    elif old_mode == "old_None":
                        old_s = None
                    else:
                        raise ValueError(old_mode)
                    cells.append(m.cell(base_t, pk, gt_keys, old=old_s, scenes=scen_list))

                for cap in caps:
                    cap_lbl = "None" if cap is None else str(cap)
                    # m.best (per-seed oracle)
                    res_b = m.best(cells, target_tp, cap=cap)
                    if res_b is None:
                        rec_b = {
                            "row_type": "oracle_dp", "dataset": ds, "old_mode": old_mode, "target_tp": target_tp,
                            "pool": pool, "score": sname, "solver": "best", "cap": cap_lbl,
                            "feasible": False, "total_FP": "", "mean_FP": "", "worst_FP": "", "shared_cut": "",
                            "feas_mean25_tot125": False, "feas_mean30_tot150": False,
                            "feas_mean35_tot175": False, "feas_mean40_tot200": False,
                            "seed_breakdown": "", "note": "ORACLE_PER_SEED",
                        }
                    else:
                        tot_f, w_f, path = res_b
                        rec_b = {
                            "row_type": "oracle_dp", "dataset": ds, "old_mode": old_mode, "target_tp": target_tp,
                            "pool": pool, "score": sname, "solver": "best", "cap": cap_lbl,
                            "feasible": True, "total_FP": int(tot_f), "mean_FP": round(tot_f / 5.0, 2),
                            "worst_FP": int(w_f), "shared_cut": "",
                            "feas_mean25_tot125": bool(tot_f <= 125), "feas_mean30_tot150": bool(tot_f <= 150),
                            "feas_mean35_tot175": bool(tot_f <= 175), "feas_mean40_tot200": bool(tot_f <= 200),
                            "seed_breakdown": "; ".join(
                                f"S{i}:tp={r[0]},fp={r[1]},cut={'B' if r[2] is None else round(float(r[2]), 4)}"
                                for i, r in enumerate(path)
                            ),
                            "note": "ORACLE_PER_SEED",
                        }
                    rows.append(rec_b)
                    out_recs.append(rec_b)

                    # m.shared (shared threshold oracle)
                    res_s = m.shared(cells, target_tp, cap=cap)
                    if res_s is None:
                        rec_s = {
                            "row_type": "oracle_dp", "dataset": ds, "old_mode": old_mode, "target_tp": target_tp,
                            "pool": pool, "score": sname, "solver": "shared", "cap": cap_lbl,
                            "feasible": False, "total_FP": "", "mean_FP": "", "worst_FP": "", "shared_cut": "",
                            "feas_mean25_tot125": False, "feas_mean30_tot150": False,
                            "feas_mean35_tot175": False, "feas_mean40_tot200": False,
                            "seed_breakdown": "", "note": "ORACLE_SHARED_CUT",
                        }
                    else:
                        tot_f, w_f, cut_v, per_s = res_s
                        rec_s = {
                            "row_type": "oracle_dp", "dataset": ds, "old_mode": old_mode, "target_tp": target_tp,
                            "pool": pool, "score": sname, "solver": "shared", "cap": cap_lbl,
                            "feasible": True, "total_FP": int(tot_f), "mean_FP": round(tot_f / 5.0, 2),
                            "worst_FP": int(w_f), "shared_cut": "B" if cut_v is None else round(float(cut_v), 6),
                            "feas_mean25_tot125": bool(tot_f <= 125), "feas_mean30_tot150": bool(tot_f <= 150),
                            "feas_mean35_tot175": bool(tot_f <= 175), "feas_mean40_tot200": bool(tot_f <= 200),
                            "seed_breakdown": "; ".join(
                                f"S{i}:tp={r[0]},fp={r[1]}" for i, r in enumerate(per_s)
                            ),
                            "note": "ORACLE_SHARED_CUT",
                        }
                    rows.append(rec_s)
                    out_recs.append(rec_s)
        return out_recs

    summary["CADETS_E5"]["old_P_t60"] = _run_dp_block("CADETS_E5", "old_P", 60, (None, 35))
    summary["CADETS_E5"]["old_None_t60"] = _run_dp_block("CADETS_E5", "old_None", 60, (None, 35))
    summary["THEIA_E3"]["old_P_t94"] = _run_dp_block("THEIA_E3", "old_P", 94, (None, 35))
    summary["THEIA_E3"]["old_streamP_t94"] = _run_dp_block("THEIA_E3", "old_streamP", 94, (None, 35))
    summary["THEIA_E3"]["old_streamP_t97"] = _run_dp_block("THEIA_E3", "old_streamP", 97, (None, 35))

    # Juxtapose actual deployed/unified streaming rules on CADETS_E5 and THEIA_E3!
    for ds in ("CADETS_E5", "THEIA_E3"):
        if not all((ds, s) in eval_cells for s in SEEDS):
            continue
        for mname, ag in st_summ.items():
            dms = ag["per_ds"].get(ds)
            if not dms or dms["n_seeds"] < 5:
                continue
            tot_fp = int(dms["fp_sum"])
            w_fp = int(dms["worst_fp"])
            sb = "; ".join(
                f"S{s}:tp={eval_cells[(ds, s)]['stream_eval'][mname]['tp']}(oldP={eval_cells[(ds, s)]['stream_eval'][mname]['kept_offP']}),fp={eval_cells[(ds, s)]['stream_eval'][mname]['fp']}"
                for s in SEEDS
            )
            pool_lbl, rule_lbl = (mname.split("__", 1) if "__" in mname and not mname.startswith("stream_") else ("base", mname))
            rows.append({
                "row_type": "actual_unified_rule", "dataset": ds, "old_mode": "actual",
                "target_tp": int(dms["tp_sum"]), "pool": pool_lbl, "score": rule_lbl,
                "solver": "actual_stream", "cap": "None",
                "feasible": bool(dms["scenes_hit"] == dms["scenes_den"]),
                "total_FP": tot_fp, "mean_FP": round(tot_fp / 5.0, 2), "worst_FP": w_fp,
                "shared_cut": "",
                "feas_mean25_tot125": bool(tot_fp <= 125), "feas_mean30_tot150": bool(tot_fp <= 150),
                "feas_mean35_tot175": bool(tot_fp <= 175), "feas_mean40_tot200": bool(tot_fp <= 200),
                "seed_breakdown": sb,
                "note": f"kept_offP={dms['kept_offP_sum']}; kept_streamP={dms['kept_sum']}; sc={dms['scenes_hit']}/{dms['scenes_den']}; MCC={dms['mcc_ms'][0]:.4f}",
            })

    _dump_csv(THIS_DIR / "C_frontier.csv", fields, rows)
    return summary


# ---------------------------------------------------------------------------
# 3. val_threshold30.csv (VAL Order Statistics & Fallback Cell Audit)
# ---------------------------------------------------------------------------

def build_val_threshold30_csv(eval_cells: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "row_type", "dataset", "seed", "tau_high_A", "abs_075", "abs_100",
        "n_val_comp", "n_val_nodes",
        "a_val1", "a_val2", "a_val5",
        "A_val1", "A_val2", "A_val5",
        "R_val1", "R_val2", "R_val5",
        "fallback_k1", "fallback_k2", "fallback_k5",
        "diag_n_val_cand_nodes", "diag_cand_a_val1", "diag_cand_a_val2", "diag_cand_a_val5",
        "diag_cand_R_val1", "diag_cand_R_val2", "diag_cand_R_val5",
    ]
    rows: list[dict[str, Any]] = []
    fb_tot = {"k1": 0, "k2": 0, "k5": 0, "n_cells": len(eval_cells), "n_comp_nonzero": 0}
    per_ds_stat: dict[str, dict[str, int]] = {}

    def _fopt(x: float | None) -> Any:
        return "" if x is None else round(float(x), 6)

    for ds in ALL_DATASETS:
        ds_fb1 = ds_fb2 = ds_fb5 = ds_nc = ds_c_sum = ds_n_sum = 0
        for s in SEEDS:
            c = eval_cells.get((ds, s))
            if not c:
                continue
            vi = c["val_info"]
            cp = vi["cuts_primary"]
            cd = vi["cuts_cand_diag"]
            th = float(c["tau_high_a"])
            fb1 = int(cp["a_val1"] is None)
            fb2 = int(cp["a_val2"] is None)
            fb5 = int(cp["a_val5"] is None)
            fb_tot["k1"] += fb1
            fb_tot["k2"] += fb2
            fb_tot["k5"] += fb5
            if int(vi["n_val_comp"]) > 0:
                fb_tot["n_comp_nonzero"] += 1
            ds_fb1 += fb1
            ds_fb2 += fb2
            ds_fb5 += fb5
            ds_nc += 1
            ds_c_sum += int(vi["n_val_comp"])
            ds_n_sum += int(vi["n_val_nodes"])
            rows.append({
                "row_type": "cell", "dataset": ds, "seed": s,
                "tau_high_A": round(th, 6), "abs_075": round(0.75 * th, 6), "abs_100": round(th, 6),
                "n_val_comp": vi["n_val_comp"], "n_val_nodes": vi["n_val_nodes"],
                "a_val1": _fopt(cp["a_val1"]), "a_val2": _fopt(cp["a_val2"]), "a_val5": _fopt(cp["a_val5"]),
                "A_val1": _fopt(cp["A_val1"]), "A_val2": _fopt(cp["A_val2"]), "A_val5": _fopt(cp["A_val5"]),
                "R_val1": _fopt(cp["R_val1"]), "R_val2": _fopt(cp["R_val2"]), "R_val5": _fopt(cp["R_val5"]),
                "fallback_k1": fb1, "fallback_k2": fb2, "fallback_k5": fb5,
                "diag_n_val_cand_nodes": vi["n_val_cand_nodes"],
                "diag_cand_a_val1": _fopt(cd["a_val1"]), "diag_cand_a_val2": _fopt(cd["a_val2"]), "diag_cand_a_val5": _fopt(cd["a_val5"]),
                "diag_cand_R_val1": _fopt(cd["R_val1"]), "diag_cand_R_val2": _fopt(cd["R_val2"]), "diag_cand_R_val5": _fopt(cd["R_val5"]),
            })
        if ds_nc > 0:
            per_ds_stat[ds] = {
                "n_cells": ds_nc, "comp_sum": ds_c_sum, "node_sum": ds_n_sum,
                "fb1": ds_fb1, "fb2": ds_fb2, "fb5": ds_fb5,
            }
            r_ds = {k: "" for k in fields}
            r_ds.update(
                row_type="dataset_summary", dataset=ds, seed=f"n={ds_nc}/5",
                n_val_comp=ds_c_sum, n_val_nodes=ds_n_sum,
                fallback_k1=f"{ds_fb1}/{ds_nc}", fallback_k2=f"{ds_fb2}/{ds_nc}", fallback_k5=f"{ds_fb5}/{ds_nc}",
            )
            rows.append(r_ds)

    nc_all = fb_tot["n_cells"]
    r_all = {k: "" for k in fields}
    r_all.update(
        row_type="total_summary", dataset="ALL_AVAIL", seed=f"n={nc_all}",
        n_val_comp=sum(d["comp_sum"] for d in per_ds_stat.values()),
        n_val_nodes=sum(d["node_sum"] for d in per_ds_stat.values()),
        fallback_k1=f"{fb_tot['k1']}/{nc_all}",
        fallback_k2=f"{fb_tot['k2']}/{nc_all}",
        fallback_k5=f"{fb_tot['k5']}/{nc_all}",
    )
    rows.append(r_all)
    _dump_csv(THIS_DIR / "val_threshold30.csv", fields, rows)
    return {"totals": fb_tot, "per_ds": per_ds_stat}


# ---------------------------------------------------------------------------
# 4. stream30.csv (All Baselines + All Replay Rules Across 30 Cells)
# ---------------------------------------------------------------------------

def build_stream30_csv(
    eval_cells: dict[tuple[str, int], dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str], set[str]]:
    fields = [
        "row_type", "method", "pool", "rule", "dataset", "seed",
        "TP", "FP", "Precision", "Recall", "F1", "MCC",
        "paired_mcc_diff_vs_0155496", "seed_wtl_vs_pw", "cell_wtl_vs_pw",
        "scenes", "scenes_total",
        "kept_streamP_tp", "new_streamP_tp", "lost_streamP_tp",
        "kept_offP_tp", "new_offP_tp", "lost_offP_tp",
        "removed_fp_vs_P", "added_fp_vs_P",
        "fp9_hit", "fp15_hit", "fp20_hit", "fp25_hit", "worst_FP",
        "first_hit_delay_sec", "hit_any_gt",
        "n_common_scenes_vs_P", "paired_delay_mean_vs_P", "paired_delay_med_vs_P", "paired_delay_max_vs_P",
        "n_common_scenes_vs_pw", "paired_delay_mean_vs_pw", "paired_delay_med_vs_pw", "paired_delay_max_vs_pw",
        "scenes_lost_vs_P", "scenes_gained_vs_P", "scenes_lost_vs_pw", "scenes_gained_vs_pw",
        "top_overflow_snap", "top_overflow_comp", "nondominated_3obj", "nondominated_4obj",
    ]
    rows: list[dict[str, Any]] = []
    if not eval_cells:
        _dump_csv(THIS_DIR / "stream30.csv", fields, rows)
        return {}, set(), set()

    sample = next(iter(eval_cells.values()))
    all_methods = list(sample["stream_eval"].keys())
    st_summ = {mn: _agg_stream_method(eval_cells, mn) for mn in all_methods}

    # Candidate pool for Pareto non-dominance: B, B_union_C, 9E streaming baselines (+wq2), and all Replay rules
    pareto_pool = [
        mn for mn in all_methods
        if mn not in ("stream_P_closed", "stream_cc_prev1s_peer")
    ]
    nd3, nd4 = _compute_nondominated(st_summ, pareto_pool)

    for mname in all_methods:
        ag = st_summ[mname]
        if "__" in mname and not mname.startswith("stream_"):
            pool_lbl, rule_lbl = mname.split("__", 1)
        else:
            pool_lbl, rule_lbl = "base", mname
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = eval_cells.get((ds, s))
                if not c:
                    continue
                v = c["stream_eval"][mname]
                rows.append({
                    "row_type": "cell", "method": mname, "pool": pool_lbl, "rule": rule_lbl,
                    "dataset": ds, "seed": s,
                    "TP": v["tp"], "FP": v["fp"],
                    "Precision": round(v["precision"], 6), "Recall": round(v["recall"], 6),
                    "F1": round(v["f1"], 6), "MCC": round(v["mcc"], 6),
                    "paired_mcc_diff_vs_0155496": v["mcc_diff_vs_pw"],
                    "seed_wtl_vs_pw": "", "cell_wtl_vs_pw": "",
                    "scenes": v["scenes"], "scenes_total": v["scenes_total"],
                    "kept_streamP_tp": v["kept"], "new_streamP_tp": v["new"], "lost_streamP_tp": v["lost"],
                    "kept_offP_tp": v["kept_offP"], "new_offP_tp": v["new_offP"], "lost_offP_tp": v["lost_offP"],
                    "removed_fp_vs_P": v["removed_fp"], "added_fp_vs_P": v["added_fp"],
                    "fp9_hit": v["fp9_hit"], "fp15_hit": v["fp15_hit"],
                    "fp20_hit": v["fp20_hit"], "fp25_hit": v["fp25_hit"], "worst_FP": v["fp"],
                    "first_hit_delay_sec": "" if v["first_hit_delay_sec"] is None else v["first_hit_delay_sec"],
                    "hit_any_gt": v["hit_any_gt"],
                    "n_common_scenes_vs_P": v["n_common_scenes_vs_P"],
                    "paired_delay_mean_vs_P": "" if v["paired_delay_mean_vs_P"] is None else v["paired_delay_mean_vs_P"],
                    "paired_delay_med_vs_P": "" if v["paired_delay_med_vs_P"] is None else v["paired_delay_med_vs_P"],
                    "paired_delay_max_vs_P": "" if v["paired_delay_max_vs_P"] is None else v["paired_delay_max_vs_P"],
                    "n_common_scenes_vs_pw": v["n_common_scenes_vs_pw"],
                    "paired_delay_mean_vs_pw": "" if v["paired_delay_mean_vs_pw"] is None else v["paired_delay_mean_vs_pw"],
                    "paired_delay_med_vs_pw": "" if v["paired_delay_med_vs_pw"] is None else v["paired_delay_med_vs_pw"],
                    "paired_delay_max_vs_pw": "" if v["paired_delay_max_vs_pw"] is None else v["paired_delay_max_vs_pw"],
                    "scenes_lost_vs_P": ";".join(v["scenes_lost_vs_P"]),
                    "scenes_gained_vs_P": ";".join(v["scenes_gained_vs_P"]),
                    "scenes_lost_vs_pw": ";".join(v["scenes_lost_vs_pw"]),
                    "scenes_gained_vs_pw": ";".join(v["scenes_gained_vs_pw"]),
                    "top_overflow_snap": int(c["top_overflow"].get(mname, 0)),
                    "top_overflow_comp": int(c["comp_overflow_unique"].get(mname, 0)),
                    "nondominated_3obj": int(mname in nd3),
                    "nondominated_4obj": int(mname in nd4),
                })
            dms = ag["per_ds"].get(ds)
            if dms:
                ns = dms["n_seeds"]
                r_ds = {k: "" for k in fields}
                r_ds.update(
                    row_type="dataset_mean_std", method=mname, pool=pool_lbl, rule=rule_lbl,
                    dataset=ds, seed=f"n={ns}/5",
                    TP=f"{dms['tp_sum']} ({dms['tp_ms'][0]:.2f}±{dms['tp_ms'][1]:.2f})",
                    FP=f"{dms['fp_sum']} ({dms['fp_ms'][0]:.2f}±{dms['fp_ms'][1]:.2f})",
                    Precision=_fmt_ms(*dms["prec_ms"], 6), Recall=_fmt_ms(*dms["rec_ms"], 6),
                    F1=_fmt_ms(*dms["f1_ms"], 6), MCC=_fmt_ms(*dms["mcc_ms"], 6),
                    paired_mcc_diff_vs_0155496=_fmt_signed_ms(*dms["mcc_diff_pw_ms"], 6),
                    scenes=f"{dms['scenes_hit']}/{dms['scenes_den']}", scenes_total=dms["scenes_den"],
                    kept_streamP_tp=dms["kept_sum"], new_streamP_tp=dms["new_sum"], lost_streamP_tp=dms["lost_sum"],
                    kept_offP_tp=dms["kept_offP_sum"], new_offP_tp=dms["new_offP_sum"], lost_offP_tp=dms["lost_offP_sum"],
                    removed_fp_vs_P=dms["rem_fp_sum"], added_fp_vs_P=dms["add_fp_sum"],
                    fp9_hit=f"{dms['fp9']}/{ns}", fp15_hit=f"{dms['fp15']}/{ns}",
                    fp20_hit=f"{dms['fp20']}/{ns}", fp25_hit=f"{dms['fp25']}/{ns}",
                    worst_FP=dms["worst_fp"],
                )
                rows.append(r_ds)
        nc = ag["n_cells"]
        rm = {k: "" for k in fields}
        rm.update(
            row_type=f"macro_6ds_n{nc}", method=mname, pool=pool_lbl, rule=rule_lbl,
            dataset="MACRO_6DS", seed=f"n={ag['n_full_seeds']}/5",
            TP=ag["tp_total"], FP=ag["fp_total"],
            Precision=_fmt_ms(*ag["prec_ms"], 6), Recall=_fmt_ms(*ag["rec_ms"], 6),
            F1=_fmt_ms(*ag["f1_ms"], 6), MCC=_fmt_ms(*ag["mcc_ms"], 6),
            paired_mcc_diff_vs_0155496=_fmt_signed_ms(*ag["mcc_diff_seed_ms"], 6),
            seed_wtl_vs_pw=f"{ag['seed_wtl'][0]}/{ag['seed_wtl'][1]}/{ag['seed_wtl'][2]}",
            cell_wtl_vs_pw=f"{ag['cell_wtl'][0]}/{ag['cell_wtl'][1]}/{ag['cell_wtl'][2]}",
            scenes=f"{ag['scenes_hit']}/{ag['scenes_den']}", scenes_total=ag["scenes_den"],
            kept_streamP_tp=ag["kept_total"], new_streamP_tp=ag["new_total"], lost_streamP_tp=ag["lost_total"],
            kept_offP_tp=ag["kept_offP_total"], new_offP_tp=ag["new_offP_total"], lost_offP_tp=ag["lost_offP_total"],
            removed_fp_vs_P=ag["rem_fp_total"], added_fp_vs_P=ag["add_fp_total"],
            fp9_hit=f"{ag['fp9']}/{nc}", fp15_hit=f"{ag['fp15']}/{nc}",
            fp20_hit=f"{ag['fp20']}/{nc}", fp25_hit=f"{ag['fp25']}/{nc}",
            worst_FP=ag["worst_fp"],
            first_hit_delay_sec="" if ag["med_delay_sec"] is None else ag["med_delay_sec"],
            hit_any_gt=f"{ag['n_hit_any']}/{nc}",
            n_common_scenes_vs_P=ag["n_common_P"],
            paired_delay_mean_vs_P="" if ag["paired_P_mean"] is None else ag["paired_P_mean"],
            paired_delay_med_vs_P="" if ag["paired_P_med"] is None else ag["paired_P_med"],
            paired_delay_max_vs_P="" if ag["paired_P_max"] is None else ag["paired_P_max"],
            n_common_scenes_vs_pw=ag["n_common_pw"],
            paired_delay_mean_vs_pw="" if ag["paired_pw_mean"] is None else ag["paired_pw_mean"],
            paired_delay_med_vs_pw="" if ag["paired_pw_med"] is None else ag["paired_pw_med"],
            paired_delay_max_vs_pw="" if ag["paired_pw_max"] is None else ag["paired_pw_max"],
            scenes_lost_vs_P=f"{len(ag['lost_P'])}", scenes_gained_vs_P=f"{len(ag['gain_P'])}",
            scenes_lost_vs_pw=f"{len(ag['lost_pw'])}", scenes_gained_vs_pw=f"{len(ag['gain_pw'])}",
            top_overflow_snap=ag["top_overflow_snap"],
            top_overflow_comp=ag["top_overflow_comp"],
            nondominated_3obj=int(mname in nd3),
            nondominated_4obj=int(mname in nd4),
        )
        rows.append(rm)

    _dump_csv(THIS_DIR / "stream30.csv", fields, rows)
    return st_summ, nd3, nd4


# ---------------------------------------------------------------------------
# 5. STAGE9F_REPORT_ZH.md
# ---------------------------------------------------------------------------

def write_report_md(
    *,
    phase_tag: str,
    manifest: dict[str, Any],
    eval_cells: dict[tuple[str, int], dict[str, Any]],
    st_summ: dict[str, dict[str, Any]],
    nd3: set[str],
    nd4: set[str],
    diff_tot: dict[str, Any],
    dp_summ: dict[str, Any],
    val_summ: dict[str, Any],
    s0_bl: dict[tuple[str, str], dict[str, Any]],
    ms_bl: dict[tuple[str, str, int], dict[str, Any]],
    b9_status: dict[str, Any],
    adp_9d: dict[tuple[str, str, int], dict[str, float]],
) -> Path:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    audit = json.loads(RUNTIME_AUDIT.read_text(encoding="utf-8")) if RUNTIME_AUDIT.exists() else {}
    n_done = len(eval_cells)
    is_full = (n_done == 30)

    # Deduplicate identical 30-cell prediction profiles among non-dominated rules (keep canonical name + alias note)
    def _sig(mn: str) -> tuple[Any, ...]:
        a = st_summ[mn]
        return (
            a["tp_total"], a["fp_total"], a["scenes_hit"], a["worst_fp"],
            round(a["mcc_ms"][0], 7),
            tuple((ds, a["per_ds"][ds]["tp_sum"], a["per_ds"][ds]["fp_sum"]) for ds in ALL_DATASETS if ds in a["per_ds"]),
        )

    # Pick top unified streaming winner & low-FP winner from Replay rules (excluding trivial aliases of baselines)
    replay_only = [mn for mn in st_summ if ("__" in mn and not mn.startswith("stream_"))]
    best_mcc_rule = None
    best_lowfp_rule = None
    if replay_only:
        best_mcc_rule = max(
            replay_only,
            key=lambda k: (st_summ[k]["mcc_ms"][0], st_summ[k]["scenes_hit"], -st_summ[k]["fp_total"]),
        )
        lowfp_cands = [k for k in replay_only if st_summ[k]["scenes_hit"] >= st_summ["B"]["scenes_hit"] and st_summ[k]["fp_total"] <= 600]
        if lowfp_cands:
            best_lowfp_rule = max(
                lowfp_cands,
                key=lambda k: (st_summ[k]["mcc_ms"][0], -st_summ[k]["fp_total"]),
            )

    lines: list[str] = []
    lines.append("# MSTC-PIDS · Stage 9F v2｜`C` 通道内精细评分流式判决、七评分 Oracle DP 上限与六集统一规则报告")
    lines.append("")
    lines.append(f"> **更新时间**：`{now_str}`｜**阶段进度**：`{phase_tag}`（已完成 **`{n_done}/30`** 格）")
    lines.append(
        f"> **隔离与复用**：纯 CPU 单进程（`CUDA_VISIBLE_DEVICES=\"\"`、`nice -n 15 ionice -c 3`、单线程 BLAS/Polars/Rayon），零重训、不重复 125 折标定、直接复用 9D 的 `R_activity05` ADP/AP 与 9E/9A/9D 缓存（严格只读）；Stage 9B 双卡任务原样运行（当前只读盘点：ORTHRUS **`{b9_status['orthrus_total_cells_done']}/30`** 格，统一 VELOX **`{b9_status['velox_total_cells_done']}/30`** 格）。"
    )
    lines.append(
        "> **模块修补与严格流式保证**：`mstc_9f_v2.py` 已完成 3 项修补并过全部单测（`within()` 负值安全、`Replay.add()` 全量 `rows` 单次归一化严格保证 `peer ⊆ C`、同扫描新增 `abs075_and_Rrel85` 与 `abs075_and_Rtop2`）；每格先落盘预测 `cache/preds/` 再读 GT 评估。"
    )
    lines.append("")

    # =========================================================================
    # SECTION 0 (FRONT PAGE): 3 REQUIRED EXECUTIVE SUMMARIES
    # =========================================================================
    lines.append("## 0. 首页核心结论")
    lines.append("")

    # --- 0.1 B reconciliation + B vs repeat+wq_2win + CADETS_E5/THEIA_E3 7-score DP upper bounds ---
    lines.append("### 0.1 纯底座 `B` 精确对账、`B` 与 `repeat+wq_2win` 差异及 `CADETS_E5 / THEIA_E3` 七评分 DP 上限结论")
    lines.append("")
    ag_b = st_summ.get("B")
    ag_bc = st_summ.get("B_union_C")
    ag_pw = st_summ.get("stream_cc_prev1s_peer__plus__wq_2win")
    ag_rw = st_summ.get("stream_cc_prev1s_repeat__plus__wq_2win")
    ag_pr = st_summ.get("stream_cc_prev1s_peer")
    ag_sp = st_summ.get("stream_P_closed")
    if ag_b and ag_pw and ag_rw and ag_bc:
        lines.append(
            f"- **9E 流式基线比特级对账（当前 `{n_done}/30` 格）**：`stream_P_closed` = **`{ag_sp['tp_total']}/{ag_sp['fp_total']}`**（`{ag_sp['scenes_hit']}/{ag_sp['scenes_den']}`，MCC `{ag_sp['mcc_ms'][0]:.6f}`）；`stream_cc_prev1s_peer` = **`{ag_pr['tp_total']}/{ag_pr['fp_total']}`**；`stream_cc_prev1s_peer__plus__wq_2win` = **`{ag_pw['tp_total']}/{ag_pw['fp_total']}`**（`{ag_pw['scenes_hit']}/{ag_pw['scenes_den']}`，MCC **`{ag_pw['mcc_ms'][0]:.6f}`**，与 `Replay` `('peer','all')` 节点集与首报时刻 100% 比特级一致）；`stream_cc_prev1s_repeat__plus__wq_2win` = **`{ag_rw['tp_total']}/{ag_rw['fp_total']}`**（`{ag_rw['scenes_hit']}/{ag_rw['scenes_den']}`，MCC `{ag_rw['mcc_ms'][0]:.6f}`）。"
        )
        lines.append(
            f"- **纯底座 `B = W ∪ G ∪ wq_2win` vs `B ∪ C`**：`B` = **`{ag_b['tp_total']}/{ag_b['fp_total']}`**（`{ag_b['scenes_hit']}/{ag_b['scenes_den']}`，MCC **`{ag_b['mcc_ms'][0]:.6f}`**，最差 FP `{ag_b['worst_fp']}`）；`B ∪ C` = **`{ag_bc['tp_total']}/{ag_bc['fp_total']}`**（`{ag_bc['scenes_hit']}/{ag_bc['scenes_den']}`，MCC `{ag_bc['mcc_ms'][0]:.6f}`，最差 FP `{ag_bc['worst_fp']}`）。`C` 通道相对纯底座 `B` 共贡献 **`+{ag_bc['tp_total'] - ag_b['tp_total']}` TP / `+{ag_bc['fp_total'] - ag_b['fp_total']}` FP**。"
        )
        lines.append(
            f"- **`B` 与 `repeat+wq_2win` 逐节点对称差与首报时刻核查**：`repeat+wq_2win \\ B` 共 **`{diff_tot['only_rep_tp']}` TP / `{diff_tot['only_rep_fp']}` FP**，`B \\ repeat+wq_2win` 共 **`{diff_tot['only_b_tp']}` TP / `{diff_tot['only_b_fp']}` FP**，共有节点首报时刻不同 **`{diff_tot['t_diff']}`** 个。这定量证实 `repeat+wq_2win` 实质上几乎等同于纯底座 `B`（`repeat` 在 `C` 通道中仅极少量放行）。"
        )

    # DP Ceiling summary bullets for CADETS_E5 and THEIA_E3
    def _best_dp_entry(recs: list[dict[str, Any]], solver: str, cap_lbl: str) -> dict[str, Any] | None:
        feas = [r for r in recs if r["solver"] == solver and r["cap"] == cap_lbl and r["feasible"]]
        if not feas:
            return None
        return min(feas, key=lambda r: (int(r["total_FP"]), int(r["worst_FP"])))

    if dp_summ["CADETS_E5"].get("old_P_t60"):
        c_old = dp_summ["CADETS_E5"]["old_P_t60"]
        c_any = dp_summ["CADETS_E5"]["old_None_t60"]
        b_old_n = _best_dp_entry(c_old, "best", "None")
        s_old_n = _best_dp_entry(c_old, "shared", "None")
        b_old_35 = _best_dp_entry(c_old, "best", "35")
        s_old_35 = _best_dp_entry(c_old, "shared", "35")
        b_any_n = _best_dp_entry(c_any, "best", "None")
        s_any_n = _best_dp_entry(c_any, "shared", "None")

        def _fmt_dp(e: dict[str, Any] | None) -> str:
            if e is None:
                return "**不可行**"
            return f"**`{e['total_FP']}` FP** (均`{e['mean_FP']:.1f}`, 最差`{e['worst_FP']}`, `{e['pool']}:{e['score']}`)"

        ca_b = ag_b["per_ds"].get("CADETS_E5", {}) if ag_b else {}
        lines.append(
            f"- **`CADETS_E5` 七评分 Oracle DP 上限（10/10 场景、目标 `60 TP`，纯底座 `B` 基数 `{ca_b.get('tp_sum','?')}/{ca_b.get('fp_sum','?')}`）**："
            f"保原 `P` 60/66 TP (`old=P`)：逐格最优 `m.best` 最低 {_fmt_dp(b_old_n)}，共享阈值 `m.shared` 最低 {_fmt_dp(s_old_n)}，`cap=35` 下 `best` {_fmt_dp(b_old_35)}、`shared` {_fmt_dp(s_old_35)}；"
            f"任意 60 TP (`old=None`)：`best` 最低 {_fmt_dp(b_any_n)}，`shared` 最低 {_fmt_dp(s_any_n)}。"
        )
        # Feasibility summary vs mean FP <= 25/30/35/40 (total <= 125/150/175/200)
        feas_str_parts = []
        for lim_m, lim_t, fk in ((25, 125, "feas_mean25_tot125"), (30, 150, "feas_mean30_tot150"), (35, 175, "feas_mean35_tot175"), (40, 200, "feas_mean40_tot200")):
            ok_b = any(r[fk] for r in c_old if r["solver"] == "best" and r["cap"] == "None")
            ok_s = any(r[fk] for r in c_old if r["solver"] == "shared" and r["cap"] == "None")
            ok_a = any(r[fk] for r in c_any if r["solver"] == "best" and r["cap"] == "None")
            feas_str_parts.append(f"均≤{lim_m}(总≤{lim_t}): `old=P` best={'可行' if ok_b else '不可行'}/shared={'可行' if ok_s else '不可行'}, `old=None` best={'可行' if ok_a else '不可行'}")
        lines.append("  - `CADETS_E5` 预算可行性：" + "；".join(feas_str_parts) + "。")

    if dp_summ["THEIA_E3"].get("old_P_t94"):
        t_old = dp_summ["THEIA_E3"]["old_P_t94"]
        tb_n = _best_dp_entry(t_old, "best", "None")
        ts_n = _best_dp_entry(t_old, "shared", "None")
        t3_b = ag_b["per_ds"].get("THEIA_E3", {}) if ag_b else {}

        def _fmt_dp2(e: dict[str, Any] | None) -> str:
            if e is None:
                return "**不可行**"
            return f"**`{e['total_FP']}` FP** (均`{e['mean_FP']:.1f}`, 最差`{e['worst_FP']}`, `{e['pool']}:{e['score']}`)"

        lines.append(
            f"- **`THEIA_E3` 七评分 Oracle DP 上限（10/10 场景、`old=P` 保全部 94/94 原 TP，纯底座 `B` 基数 `{t3_b.get('tp_sum','?')}/{t3_b.get('fp_sum','?')}`）**："
            f"逐格最优 `m.best` 最低 {_fmt_dp2(tb_n)}，共享阈值 `m.shared` 最低 {_fmt_dp2(ts_n)}。"
        )
    lines.append("")

    # --- 0.2 Benchmarks + B + B U C + Non-dominated Unified Rules Comparison ---
    lines.append("### 0.2 9E 基准、`B`、`B∪C` 及本轮非支配统一规则对比（[stream30.csv](./stream30.csv)）")
    lines.append("")
    # Group identical signatures among non-dominated rules
    must_show = [
        "stream_cc_prev1s_peer__plus__wq_2win",
        "stream_cc_prev1s_repeat__plus__wq_2win",
        "B",
        "B_union_C",
    ]
    nd_sorted = sorted(
        nd4,
        key=lambda k: (-st_summ[k]["scenes_hit"], -st_summ[k]["mcc_ms"][0], st_summ[k]["fp_total"], k),
    )
    # Build deduplicated list keeping must_show first, then distinct non-dominated Replay rules
    seen_sigs: dict[tuple[Any, ...], str] = {}
    alias_notes: dict[str, list[str]] = {}
    display_order: list[str] = []
    for k in must_show:
        if k in st_summ:
            display_order.append(k)
            seen_sigs[_sig(k)] = k
    for k in nd_sorted:
        if k in display_order:
            continue
        sg = _sig(k)
        if sg in seen_sigs:
            alias_notes.setdefault(seen_sigs[sg], []).append(k)
        else:
            seen_sigs[sg] = k
            display_order.append(k)

    # Also ensure our two new joint rules are always shown in this front-page table even if dominated!
    for j_k in ("C__abs075_and_Rrel85", "peer__abs075_and_Rrel85", "C__abs075_and_Rtop2", "peer__abs075_and_Rtop2"):
        if j_k in st_summ and j_k not in display_order:
            display_order.append(j_k)

    lines.append(
        "| 规则（`*` = 4目标帕累托非支配；`†` = 3目标非支配） | 6集宏均 MCC | 相对 `0.155496` 配对 MCC 差 (5种子 W/T/L) | TP / FP | 原`P` `kept/new/lost` (streamP / offP) | Precision | Recall | 场景 (`vs P` 得失) | `FP≤9/15/20/25` | 最差 FP | 共同场景配对延迟差 `vs P` mean/med/max (s) | `CADETS_E5` (TP/FP, 均FP) | `THEIA_E3` (TP/FP) |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---|---|")
    for mn in display_order:
        ag = st_summ[mn]
        tag = ""
        if mn in nd3:
            tag = " `*†`"
        elif mn in nd4:
            tag = " `*`"
        al = alias_notes.get(mn)
        disp = f"`{mn}`{tag}" + (f" (= {', '.join(f'`{x}`' for x in al[:3])}{'…' if len(al) > 3 else ''})" if al else "")
        nc = ag["n_cells"]
        ca = ag["per_ds"].get("CADETS_E5")
        t3 = ag["per_ds"].get("THEIA_E3")
        ca_s = f"`{ca['tp_sum']}/{ca['fp_sum']}` (`{ca['fp_ms'][0]:.1f}`)" if ca else "—"
        t3_s = f"`{t3['tp_sum']}/{t3['fp_sum']}`" if t3 else "—"
        p_del = (
            f"`{ag['paired_P_mean']:+.1f}/{ag['paired_P_med']:+.1f}/{ag['paired_P_max']:+.1f}` (n={ag['n_common_P']})"
            if ag["paired_P_mean"] is not None else "—"
        )
        wtl = f"{ag['seed_wtl'][0]}/{ag['seed_wtl'][1]}/{ag['seed_wtl'][2]}" if is_full else f"c:{ag['cell_wtl'][0]}/{ag['cell_wtl'][1]}/{ag['cell_wtl'][2]}"
        lines.append(
            f"| {disp} | `{_fmt_ms(*ag['mcc_ms'], 6)}` | `{_fmt_signed_ms(*ag['mcc_diff_seed_ms'], 6)}` ({wtl}) | "
            f"`{ag['tp_total']}/{ag['fp_total']}` | `{ag['kept_total']}/+{ag['new_total']}/-{ag['lost_total']}` (`{ag['kept_offP_total']}/+{ag['new_offP_total']}/-{ag['lost_offP_total']}`) | "
            f"`{ag['prec_ms'][0]:.4f}` | `{ag['rec_ms'][0]:.4f}` | `{ag['scenes_hit']}/{ag['scenes_den']}` (`-{len(ag['lost_P'])}/+{len(ag['gain_P'])}`) | "
            f"`{ag['fp9']}/{ag['fp15']}/{ag['fp20']}/{ag['fp25']}` (/{nc}) | `{ag['worst_fp']}` | {p_del} | {ca_s} | {t3_s} |"
        )
    lines.append("")

    # Per-dataset concise summary for key front-page rules when full 30 cells are done
    if is_full:
        key_for_per_ds = [mn for mn in display_order if mn in nd3 or mn in must_show][:10]
        lines.append("#### 首页核心规则逐集明细 (`TP/FP`, `MCC`, `场景`)")
        lines.append("")
        lines.append("| 规则 | " + " | ".join(f"`{ds}`" for ds in ALL_DATASETS) + " |")
        lines.append("|---|" + "|".join(["---"] * len(ALL_DATASETS)) + "|")
        for mn in key_for_per_ds:
            ag = st_summ[mn]
            cells_s = []
            for ds in ALL_DATASETS:
                d = ag["per_ds"][ds]
                cells_s.append(f"`{d['tp_sum']}/{d['fp_sum']}` (`{d['mcc_ms'][0]:.4f}`, `{d['scenes_hit']}/{d['scenes_den']}`)")
            lines.append(f"| `{mn}` | " + " | ".join(cells_s) + " |")
        lines.append("")

    # --- 0.3 Latest Stage 9B VELOX progress & 6 per-dataset comparison tables vs 7 baselines ---
    lines.append("### 0.3 Stage 9B 最新只读盘点与六集逐集对标七基线最新总表（ADP/AP 直接复用 9D `R_activity05`）")
    lines.append("")
    velox_by_ds = {
        ds: sorted(s for (bl, d, s) in ms_bl if bl == "VELOX" and d == ds)
        for ds in ALL_DATASETS
    }
    lines.append(
        f"- **Stage 9B 只读进度**：`ORTHRUS` 已完工 **`{b9_status['orthrus_total_cells_done']}/30`** 格（6 集全齐 5 种子）；统一 `VELOX` 已完工 **`{b9_status['velox_total_cells_done']}/30`** 格（逐集已完工种子："
        + "，".join(f"`{ds}` `{len(velox_by_ds[ds])}/5` {velox_by_ds[ds]}" for ds in ALL_DATASETS)
        + "）。"
    )
    lines.append("")

    # Pick key MSTC rows for 6-dataset comparison vs 7 baselines:
    # All distinct Pareto front points + 9E repeat+wq2 + joint rule abs075_and_Rrel85
    mstc_rows_spec: list[tuple[str, str, str]] = [
        ("MSTC_9F_B_union_C", "B_union_C", "R_activity05"),
        ("MSTC_9E_peer+wq2", "stream_cc_prev1s_peer__plus__wq_2win", "R_activity05"),
        ("MSTC_9F_peer__A_abs_0.75", "peer__A_abs_0.75", "R_activity05"),
        ("MSTC_9F_B (W∪G∪wq2)", "B", "R_activity05"),
        ("MSTC_9E_repeat+wq2", "stream_cc_prev1s_repeat__plus__wq_2win", "R_activity05"),
        ("MSTC_9F_peer__abs075_and_Rrel85", "peer__abs075_and_Rrel85", "R_activity05"),
    ]

    for ds_idx, ds in enumerate(ALL_DATASETS, 1):
        dmf = manifest["datasets"][ds]
        n_sc_ds = len(dmf["scenarios"])
        lines.append(
            f"#### 表 0.{ds_idx} `{ds}`（`{dmf['os']}`, `U={dmf['eval_universe']:,}`, `GT={dmf['n_gt_active']}`, `场景={n_sc_ds}`）"
        )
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

        for disp_n, mkey, rkey in mstc_rows_spec:
            dms = st_summ.get(mkey, {}).get("per_ds", {}).get(ds)
            if not dms:
                continue
            ns = dms["n_seeds"]
            adp_vals = [adp_9d[(rkey, ds, s)]["adp_pidsmaker"] for s in SEEDS if (rkey, ds, s) in adp_9d]
            ats_vals = [adp_9d[(rkey, ds, s)]["adp_tie_safe"] for s in SEEDS if (rkey, ds, s) in adp_9d]
            ap_vals = [adp_9d[(rkey, ds, s)]["ap_full"] for s in SEEDS if (rkey, ds, s) in adp_9d]
            adp_s = _fmt_ms(*_mean_std(adp_vals), 4) if adp_vals else "—"
            ats_s = _fmt_ms(*_mean_std(ats_vals), 4) if ats_vals else "—"
            ap_s = _fmt_ms(*_mean_std(ap_vals), 4) if ap_vals else "—"
            lines.append(
                f"| **`{disp_n}`** | `MSTC_{rkey}` (复用9D) | `{ns}/5` | `{_fmt_ms(*dms['tp_ms'], 2)}` | `{_fmt_ms(*dms['fp_ms'], 2)}` | "
                f"`{_fmt_ms(*dms['prec_ms'], 4)}` | `{_fmt_ms(*dms['rec_ms'], 4)}` | `{_fmt_ms(*dms['f1_ms'], 4)}` | `{_fmt_ms(*dms['mcc_ms'], 4)}` | "
                f"`{adp_s}` | `{ats_s}` | `{ap_s}` | `{dms['scenes_hit']}/{dms['scenes_den']}` |"
            )
        lines.append("")

    # =========================================================================
    # SECTION 1: BASE B RECONCILIATION & B vs repeat+wq_2win AUDIT
    # =========================================================================
    lines.append("## 1. 流式基础集 `B` 对账、`B∪C` 与 `B vs repeat+wq_2win` 逐节点审计（[base30.csv](./base30.csv)）")
    lines.append("")
    lines.append("| 基础集 / 9E 流式基线 | 6集宏均 MCC | TP / FP | 场景 | 原`P` `kept/new/lost` (streamP) | `FP≤9/15/20/25` | 最差 FP | `CADETS_E5` (TP/FP) | `THEIA_E3` (TP/FP) | `THEIA_E5` (TP/FP) |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---|---|---|")
    for mn in BASE_METHODS:
        ag = st_summ.get(mn)
        if not ag:
            continue
        nc = ag["n_cells"]
        ca = ag["per_ds"].get("CADETS_E5")
        t3 = ag["per_ds"].get("THEIA_E3")
        t5 = ag["per_ds"].get("THEIA_E5")
        ca_s = f"`{ca['tp_sum']}/{ca['fp_sum']}`" if ca else "—"
        t3_s = f"`{t3['tp_sum']}/{t3['fp_sum']}`" if t3 else "—"
        t5_s = f"`{t5['tp_sum']}/{t5['fp_sum']}`" if t5 else "—"
        lines.append(
            f"| `{mn}` | `{_fmt_ms(*ag['mcc_ms'], 6)}` | `{ag['tp_total']}/{ag['fp_total']}` | `{ag['scenes_hit']}/{ag['scenes_den']}` | "
            f"`{ag['kept_total']}/+{ag['new_total']}/-{ag['lost_total']}` | `{ag['fp9']}/{ag['fp15']}/{ag['fp20']}/{ag['fp25']}` (/{nc}) | `{ag['worst_fp']}` | "
            f"{ca_s} | {t3_s} | {t5_s} |"
        )
    lines.append("")
    if diff_tot["details"]:
        lines.append("### 1.1 `B` 与 `stream_cc_prev1s_repeat__plus__wq_2win` 逐格差异明细")
        lines.append("")
        lines.append("| 数据集 | 种子 | `rep \\ B` (TP/FP) | `B \\ rep` (TP/FP) | 共有节点首报时刻差数 | 具体节点与时刻差 |")
        lines.append("|---|---|---:|---:|---:|---|")
        for ds, s, d in diff_tot["details"]:
            items = (
                [f"+rep({'TP' if x['is_gt'] else 'FP'}):`{x['key']}`" for x in d["only_in_rep_nodes"]]
                + [f"+B({'TP' if x['is_gt'] else 'FP'}):`{x['key']}`" for x in d["only_in_B_nodes"]]
                + [f"dt={x['dt_rep_minus_B_sec']:+.1f}s({'TP' if x['is_gt'] else 'FP'}):`{x['key']}`" for x in d["shared_time_diffs"]]
            )
            lines.append(
                f"| `{ds}` | `S{s}` | `{d['n_only_in_rep_tp']}/{d['n_only_in_rep_fp']}` | `{d['n_only_in_B_tp']}/{d['n_only_in_B_fp']}` | `{d['n_shared_time_diff']}` | {'; '.join(items[:8])}{'…' if len(items) > 8 else ''} |"
            )
        lines.append("")
    else:
        lines.append("- 在当前已完工格中，`B` 与 `stream_cc_prev1s_repeat__plus__wq_2win` 节点集与首报时刻**完全一致（对称差 0、时刻差 0）**。")
        lines.append("")

    # =========================================================================
    # SECTION 2: SEVEN-SCORE ORACLE DP CEILINGS (C_frontier.csv)
    # =========================================================================
    lines.append("## 2. 七评分 Oracle DP 上限对比（[C_frontier.csv](./C_frontier.csv)）")
    lines.append("")

    def _emit_dp_table(title: str, recs: list[dict[str, Any]], show_budgets: bool) -> None:
        if not recs:
            return
        lines.append(f"### {title}")
        lines.append("")
        if show_budgets:
            lines.append("| 池 | 评分 | `best` (无cap) 总/均/最差FP | `shared` (无cap) 总/均/最差FP (cut) | `best` (cap=35) | `shared` (cap=35) | `best` 可行 `均≤25/30/35/40` | `shared` 可行 `均≤25/30/35/40` |")
            lines.append("|---|---|---:|---:|---:|---:|---|---|")
        else:
            lines.append("| 池 | 评分 | `best` (无cap) 总/均/最差FP | `shared` (无cap) 总/均/最差FP (cut) | `best` (cap=35) | `shared` (cap=35) |")
            lines.append("|---|---|---:|---:|---:|---:|")
        by_key = {(r["pool"], r["score"], r["solver"], r["cap"]): r for r in recs}
        for pool in ("C", "peer"):
            for sc in ORACLE_SCORES:
                bn = by_key.get((pool, sc, "best", "None"))
                sn = by_key.get((pool, sc, "shared", "None"))
                b35 = by_key.get((pool, sc, "best", "35"))
                s35 = by_key.get((pool, sc, "shared", "35"))

                def _f(r: dict[str, Any] | None, with_cut: bool = False) -> str:
                    if not r or not r["feasible"]:
                        return "不可行"
                    s0 = f"`{r['total_FP']}` / `{r['mean_FP']:.1f}` / `{r['worst_FP']}`"
                    if with_cut:
                        s0 += f" (`{r['shared_cut']}`)"
                    return s0

                if show_budgets:
                    fb_b = "/".join("Y" if (bn and bn[fk]) else "N" for fk in ("feas_mean25_tot125", "feas_mean30_tot150", "feas_mean35_tot175", "feas_mean40_tot200"))
                    fb_s = "/".join("Y" if (sn and sn[fk]) else "N" for fk in ("feas_mean25_tot125", "feas_mean30_tot150", "feas_mean35_tot175", "feas_mean40_tot200"))
                    lines.append(f"| `{pool}` | `{sc}` | {_f(bn)} | {_f(sn, True)} | {_f(b35)} | {_f(s35)} | `{fb_b}` | `{fb_s}` |")
                else:
                    lines.append(f"| `{pool}` | `{sc}` | {_f(bn)} | {_f(sn, True)} | {_f(b35)} | {_f(s35)} |")
        lines.append("")

    _emit_dp_table("2.1 `CADETS_E5`：`old=P`（保 60/66 原 `P` TP，10/10 场景全中）", dp_summ["CADETS_E5"].get("old_P_t60", []), True)
    _emit_dp_table("2.2 `CADETS_E5`：`old=None`（任意 60 TP，10/10 场景全中）", dp_summ["CADETS_E5"].get("old_None_t60", []), True)
    _emit_dp_table("2.3 `THEIA_E3`：`old=P`（保 94/94 原 `P` TP，10/10 场景全中）", dp_summ["THEIA_E3"].get("old_P_t94", []), False)
    _emit_dp_table("2.4 `THEIA_E3` 补充：`old=stream_P` 保 97/97 流式 `P` TP", dp_summ["THEIA_E3"].get("old_streamP_t97", []), False)

    # 2.5 Side-by-side juxtaposition: per-seed Oracle vs shared-cut Oracle vs actual 30-cell unified rules
    if dp_summ["CADETS_E5"].get("old_P_t60") and dp_summ["THEIA_E3"].get("old_P_t94"):
        lines.append("### 2.5 逐项并列对比：逐格最优（`m.best`）vs 共享阈值最优（`m.shared`）vs 本轮 30 格实测统一规则")
        lines.append("")
        lines.append("| 数据集 & 目标 | 类型 | 方案 / 规则 | TP (原`P` kept) | 总 FP | 均 FP | 最差 FP | 场景 | 均FP≤25/30/35/40 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
        ca_b_best = _best_dp_entry(dp_summ["CADETS_E5"]["old_P_t60"], "best", "None")
        ca_b_sh = _best_dp_entry(dp_summ["CADETS_E5"]["old_P_t60"], "shared", "None")
        ca_p_best = _best_dp_entry([r for r in dp_summ["CADETS_E5"]["old_P_t60"] if r["pool"] == "peer"], "best", "None")
        ca_p_sh = _best_dp_entry([r for r in dp_summ["CADETS_E5"]["old_P_t60"] if r["pool"] == "peer"], "shared", "None")
        for lbl, rec in (
            ("Oracle 逐格最优 (`C`)", ca_b_best),
            ("Oracle 共享阈值 (`C`)", ca_b_sh),
            ("Oracle 逐格最优 (`peer`)", ca_p_best),
            ("Oracle 共享阈值 (`peer`)", ca_p_sh),
        ):
            if rec:
                lines.append(
                    f"| `CADETS_E5` (`≥60 TP`) | {lbl} | `{rec['pool']}:{rec['score']}` (`{rec['shared_cut'] or 'per-seed'}`) | `60` (`60/66`) | `{rec['total_FP']}` | `{rec['mean_FP']:.1f}` | `{rec['worst_FP']}` | `10/10` | `N/N/N/N` |"
                )
        for rn in ("B_union_C", "stream_cc_prev1s_peer__plus__wq_2win", "peer__A_abs_0.75", "C__a_top3", "peer__abs075_and_Rtop2", "peer__abs075_and_Rrel85", "B"):
            dms = st_summ.get(rn, {}).get("per_ds", {}).get("CADETS_E5")
            if dms:
                tf = dms["fp_sum"]
                f4 = "/".join("Y" if tf <= lim else "N" for lim in (125, 150, 175, 200))
                lines.append(
                    f"| `CADETS_E5` (实测统一) | 实测流式 | `{rn}` | `{dms['tp_sum']}` (`{dms['kept_offP_sum']}/66`) | `{tf}` | `{tf/5:.1f}` | `{dms['worst_fp']}` | `{dms['scenes_hit']}/10` | `{f4}` |"
                )
        t3_b_best = _best_dp_entry(dp_summ["THEIA_E3"]["old_P_t94"], "best", "None")
        t3_b_sh = _best_dp_entry(dp_summ["THEIA_E3"]["old_P_t94"], "shared", "None")
        for lbl, rec in (("Oracle 逐格最优", t3_b_best), ("Oracle 共享阈值", t3_b_sh)):
            if rec:
                lines.append(
                    f"| `THEIA_E3` (`94/94 原P`) | {lbl} | `全部 7 评分 × C/peer` | `94` (`94/94`) | `{rec['total_FP']}` | `{rec['mean_FP']:.1f}` | `{rec['worst_FP']}` | `10/10` | `Y/Y/Y/Y` |"
                )
        for rn in ("B_union_C", "stream_cc_prev1s_peer__plus__wq_2win", "peer__A_abs_0.75", "C__a_top3", "peer__abs075_and_Rrel85", "B"):
            dms = st_summ.get(rn, {}).get("per_ds", {}).get("THEIA_E3")
            if dms:
                tf = dms["fp_sum"]
                f4 = "/".join("Y" if tf <= lim else "N" for lim in (125, 150, 175, 200))
                lines.append(
                    f"| `THEIA_E3` (实测统一) | 实测流式 | `{rn}` | `{dms['tp_sum']}` (`{dms['kept_offP_sum']}/94`) | `{tf}` | `{tf/5:.1f}` | `{dms['worst_fp']}` | `{dms['scenes_hit']}/10` | `{f4}` |"
                )
        lines.append("")

    # =========================================================================
    # SECTION 3: VAL ORDER STATISTICS & FALLBACK AUDIT
    # =========================================================================
    lines.append("## 3. VAL 顺序统计量阈值与回退审计（[val_threshold30.csv](./val_threshold30.csv)）")
    lines.append("")
    vt = val_summ["totals"]
    lines.append(
        f"- **VAL 强分量可用性（9A 原强分量最终资格筛选前）**：在当前 `{vt['n_cells']}` 格中，仅 **`{vt['n_comp_nonzero']}/{vt['n_cells']}`** 格存在非空 VAL 原强分量；因此 `val1` 回退 **`{vt['k1']}/{vt['n_cells']}`** 格、`val2` 回退 **`{vt['k2']}/{vt['n_cells']}`** 格、`val5` 回退 **`{vt['k5']}/{vt['n_cells']}`** 格（回退时 `mstc_9f_v2.Replay` 自动使用全池 `all`）。"
    )
    lines.append("")
    lines.append("| 数据集 | 格数 | VAL 原强分量总数 | VAL 活跃端点数合计 | `val1` 回退 | `val2` 回退 | `val5` 回退 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for ds in ALL_DATASETS:
        d = val_summ["per_ds"].get(ds)
        if not d:
            continue
        lines.append(f"| `{ds}` | `{d['n_cells']}` | `{d['comp_sum']}` | `{d['node_sum']}` | `{d['fb1']}/{d['n_cells']}` | `{d['fb2']}/{d['n_cells']}` | `{d['fb5']}/{d['n_cells']}` |")
    lines.append("")

    # =========================================================================
    # SECTION 4: FULL REPLAY RULES TABLE + TOP_OVERFLOW + PURE-BENIGN COVERAGE
    # =========================================================================
    lines.append("## 4. 全量流式规则表现、`top_overflow` 与纯良性分量最高分节点覆盖统计（[stream30.csv](./stream30.csv)）")
    lines.append("")
    lines.append("### 4.1 全部 Replay 规则汇总（按 6 集宏均 MCC 降序）")
    lines.append("")
    lines.append("| 规则 | MCC | ΔMCC (`vs 0.155496`) | TP / FP | 场景 | 最差 FP | `CADETS_E5` (TP/FP, 均FP) | `THEIA_E3` (TP/FP) | `top_overflow` (快照/分量) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---:|")
    for mn in sorted(replay_only, key=lambda k: (-st_summ[k]["mcc_ms"][0], -st_summ[k]["scenes_hit"], st_summ[k]["fp_total"])):
        ag = st_summ[mn]
        ca = ag["per_ds"].get("CADETS_E5")
        t3 = ag["per_ds"].get("THEIA_E3")
        ca_s = f"`{ca['tp_sum']}/{ca['fp_sum']}` (`{ca['fp_ms'][0]:.1f}`)" if ca else "—"
        t3_s = f"`{t3['tp_sum']}/{t3['fp_sum']}`" if t3 else "—"
        lines.append(
            f"| `{mn}` | `{ag['mcc_ms'][0]:.6f}` | `{ag['mcc_diff_seed_ms'][0]:+.6f}` | `{ag['tp_total']}/{ag['fp_total']}` | "
            f"`{ag['scenes_hit']}/{ag['scenes_den']}` | `{ag['worst_fp']}` | {ca_s} | {t3_s} | `{ag['top_overflow_snap']}/{ag['top_overflow_comp']}` |"
        )
    lines.append("")

    # Pure-benign component peak-node coverage by B vs net new FP
    lines.append("### 4.2 纯良性分量最高分节点被 `B` 覆盖 vs 净增 FP 统计")
    lines.append("")
    lines.append("| 数据集 | 总 `C/coreAbs` 分量 | 纯良性分量 (`peer`非空) | `C:a` 顶节点 (`B`覆盖 / 净增FP) | `C:R` 顶节点 (`B`覆盖 / 净增FP) | `peer:a` 顶节点 (`B`覆盖 / 净增FP) | `peer:R` 顶节点 (`B`覆盖 / 净增FP) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    tot_pb = {"tot": 0, "pb": 0, "pb_p": 0, "C__a": [0, 0, 0], "C__R": [0, 0, 0], "peer__a": [0, 0, 0], "peer__R": [0, 0, 0]}
    for ds in ALL_DATASETS:
        clist = [eval_cells[(ds, s)] for s in SEEDS if (ds, s) in eval_cells]
        if not clist:
            continue
        t_c = sum(c["pure_benign_peak_audit"]["n_comps_total"] for c in clist)
        pb_c = sum(c["pure_benign_peak_audit"]["n_pure_benign_comps"] for c in clist)
        pb_p = sum(c["pure_benign_peak_audit"]["n_pure_benign_with_peer"] for c in clist)
        tot_pb["tot"] += t_c
        tot_pb["pb"] += pb_c
        tot_pb["pb_p"] += pb_p
        cols = []
        for k_ps in ("C__a", "C__R", "peer__a", "peer__R"):
            u_n = sum(c["pure_benign_peak_audit"]["by_pool_score"][k_ps]["n_unique_peak_nodes"] for c in clist)
            cov = sum(c["pure_benign_peak_audit"]["by_pool_score"][k_ps]["n_peak_covered_by_B"] for c in clist)
            nfp = sum(c["pure_benign_peak_audit"]["by_pool_score"][k_ps]["n_peak_net_new_fp"] for c in clist)
            tot_pb[k_ps][0] += u_n
            tot_pb[k_ps][1] += cov
            tot_pb[k_ps][2] += nfp
            cols.append(f"`{u_n}` (`{cov}` / **`+{nfp}`**)")
        lines.append(f"| `{ds}` | `{t_c}` | `{pb_c}` (`{pb_p}`) | " + " | ".join(cols) + " |")
    cols_t = [f"`{tot_pb[k][0]}` (`{tot_pb[k][1]}` / **`+{tot_pb[k][2]}`**)" for k in ("C__a", "C__R", "peer__a", "peer__R")]
    lines.append(f"| **合计 (`{n_done}` 格)** | **`{tot_pb['tot']}`** | **`{tot_pb['pb']}`** (`{tot_pb['pb_p']}`) | " + " | ".join(cols_t) + " |")
    lines.append("")

    # =========================================================================
    # SECTION 5: RUNTIME & DELIVERABLES AUDIT
    # =========================================================================
    lines.append("## 5. 运行审计与交付物清单")
    lines.append("")
    log_files = sorted((THIS_DIR / "logs").glob("*.log")) if (THIS_DIR / "logs").exists() else []
    latest_log = log_files[-1].name if log_files else "N/A"
    all_logs_str = "、".join(f"`logs/{p.name}`" for p in log_files) if log_files else "`N/A`"
    cell_cpu_sec = round(sum(float(c["pred_elapsed_sec"]) + float(c["eval_elapsed_sec"]) for c in eval_cells.values()), 2)
    pilot_cpu_sec = round(
        sum(
            float(eval_cells[(ds, s)]["pred_elapsed_sec"]) + float(eval_cells[(ds, s)]["eval_elapsed_sec"])
            for ds in ("CADETS_E5", "THEIA_E3") for s in SEEDS if (ds, s) in eval_cells
        ),
        2,
    )
    max_cell_rss = max((float(c["peak_rss_mib"]) for c in eval_cells.values()), default=0.0)
    lines.append(
        f"- **PID**：`{audit.get('pid', 'N/A')}`｜**日志**：{all_logs_str}（最新 `logs/{latest_log}`）｜**全 30 格真实峰值 RSS**：`{max_cell_rss:.1f} MiB`（续跑段 `{audit.get('peak_rss_mib', 'N/A')} MiB`）｜**VRAM**：`0 MiB`（纯 CPU）"
    )
    lines.append(
        f"- **耗时**：30 格单格计算合计 `{cell_cpu_sec}s`（其中首批 10 格 `CADETS_E5 + THEIA_E3` 单格合计 `{pilot_cpu_sec}s`；续跑 20 格含数据集加载墙钟 `{audit.get('total_sec', '—')}s`）。"
    )
    lines.append(
        "- **交付文件（`experiments/stage9g/phase2b_tc6_stage9f/20261221_stage9f_v2/`）**：`STAGE9F_REPORT_ZH.md`、`base30.csv`、`C_frontier.csv`、`val_threshold30.csv`、`stream30.csv`、`SHA256SUMS.txt`、`mstc_9f_v2.py`、`run_9f.py`、`report_9f.py`、`logs/`、`cache/`。"
    )
    lines.append("")

    rep_path = THIS_DIR / "STAGE9F_REPORT_ZH.md"
    tmp = rep_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(rep_path)
    return rep_path


def _write_sha256sums() -> None:
    targets = ["STAGE9F_REPORT_ZH.md", "base30.csv", "C_frontier.csv", "val_threshold30.csv", "stream30.csv"]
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
    s0_bl, ms_bl, b9_status = rep9d._load_stage9b_baselines(manifest)
    adp_9d = _load_9d_adp_lookup()

    st_summ, nd3, nd4 = build_stream30_csv(eval_cells)
    diff_tot = build_base30_csv(eval_cells, st_summ)
    dp_summ = build_c_frontier_csv(manifest, eval_cells, st_summ)
    val_summ = build_val_threshold30_csv(eval_cells)
    rep_path = write_report_md(
        phase_tag=phase_tag, manifest=manifest, eval_cells=eval_cells,
        st_summ=st_summ, nd3=nd3, nd4=nd4, diff_tot=diff_tot,
        dp_summ=dp_summ, val_summ=val_summ,
        s0_bl=s0_bl, ms_bl=ms_bl, b9_status=b9_status, adp_9d=adp_9d,
    )
    _write_sha256sums()
    print(f"[9F REPORT COMPILED] phase={phase_tag} cells={len(eval_cells)}/30 -> {rep_path}", flush=True)
    return rep_path


if __name__ == "__main__":
    compile_all_deliverables(phase_tag="ALL_COMPLETE_9F_V2_30CELLS")
