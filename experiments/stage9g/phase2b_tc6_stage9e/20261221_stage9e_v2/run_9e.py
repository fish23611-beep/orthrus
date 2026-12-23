#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9E v2 Pure-CPU Single-Process Execution Engine.

Read-only reuse of Stage 9D/9A/9B/9C/7/6B/6C/P3 caches. NEVER touches GPU or running Stage 9B jobs.
Does NOT retrain, does NOT repeat 125-fold block CV, does NOT recompute old ADP/AP.
Imports `mstc_9e_v2 as m` and runs all three parts across 6 datasets x 5 seeds (30 cells):

  Part 1: Small-pool baseline reconciliation, 11-class subset_bounds (216 TP -> 641 / 116 / 366),
          unified vs stratified global_cost(216) for R & R_activity05 (cap in {None, 25}),
          THEIA_E5 DG (8/2) vs CLEARSCOPE_E5 DG (0/6) deep root-cause audit,
          and THEIA_E5 S2 missed 2 TP trace in Q.
  Part 2: Three deployable unified rules across all 30 cells:
          (2.1) CADETS_E5 C-unique discrimination via `m.confirmed_components` (+ `m.component_rules`)
                with strict prefix-only `repeat_nodes` from previous disjoint closed 900s window.
          (2.2) THEIA_E5 W/G-unique filter on `no_D_only` baseline ("cur_win >=2 anom templates OR
                prev disjoint closed win triggered"), plus combinations with best C rules,
                and CADETS_E3 missed scenario (S1 node_Nginx_Backdoor_06) weak-trigger audit.
          (2.3) CLEARSCOPE_E3 offline rescue control (`m.offline_rescue`: R15/R9/L9) + actual causal
                subject detection on Q weak-branch prefix triggers (1-win vs 2-consec-win, immediate
                vs 900s closed-window emission) + `m.files_after_alert(horizon=900, burst=60, min_files=3)`
                on ALL predicted subjects (including FP subjects) + same-window co-decision control.
  Part 3: Strict 900s closed-window causal streaming replay (reconcile `stream_P = 243/733, 47/60,
          MCC 0.153421`) for `stream_P` + top 5 unified deployable candidate rules across all 30 cells,
          plus latest read-only 7-baseline comparison table & full deliverables.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import resource
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
STAGE9D_DIR = Path("experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3").resolve()
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
S6B_ROOT = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1").resolve()
S6C_ROOT = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (
    str(THIS_DIR),
    str(STAGE9D_DIR),
    str(STAGE9_DIR / "scripts"),
    str(STAGE7_DIR / "scripts"),
    str(S6B_ROOT / "scripts"),
    str(S6C_ROOT / "scripts"),
    str(WT / "src"),
    str(WT),
    str(PROBE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9e_v2 as m  # noqa: E402
import mstc_9d_v3 as m9d  # noqa: E402
import run_9d as r9d  # noqa: E402
from stage6b_core import W_TICKS, compute_component_scores  # noqa: E402
from stage8a_core import _advance_split_windows_causal, _eval_lut_score, merge_emit_dicts  # noqa: E402
from stage9b_eval_and_adp import NODE_TYPE_ID_TO_NAME, load_dataset_truth  # noqa: E402

CACHE_DIR = THIS_DIR / "cache"
CELL_DIR = CACHE_DIR / "cells"
STREAM_DIR = CACHE_DIR / "stream_cells"
PART1_CACHE = CACHE_DIR / "part1_summary.json"
RUNTIME_AUDIT = CACHE_DIR / "runtime_audit.json"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
PRIORITY_DS_ORDER = ("THEIA_E5", "CADETS_E5", "CLEARSCOPE_E3", "CLEARSCOPE_E5", "THEIA_E3", "CADETS_E3")
SEEDS = (0, 1, 2, 3, 4)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _eval_pred(pred: set[str], base: set[str], gt: set[str], n: int, scenes: list[set[str]]) -> dict[str, Any]:
    ev = m9d.evaluate(pred, base, gt, n, scenes)
    sd = m.source_deltas(pred, base, gt)
    tp, fp = int(ev["tp"]), int(ev["fp"])
    return {
        **ev,
        "scenes_total": len(scenes),
        "removed_fp": int(sd["removed_fp"]),
        "added_fp": int(sd["added_fp"]),
        "fp9_hit": int(tp > 0 and fp <= 9),
        "fp15_hit": int(tp > 0 and fp <= 15),
        "fp20_hit": int(tp > 0 and fp <= 20),
        "fp25_hit": int(tp > 0 and fp <= 25),
    }


def _load_gt_and_scenes_keys(ds: str, manifest: dict[str, Any]) -> dict[str, Any]:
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
    scen_map: dict[str, set[str]] = {}
    for sn in truth["scen_names"]:
        scen_map[sn] = {
            f"{NODE_TYPE_ID_TO_NAME[int(nt[int(nids[truth['uuid_to_pos'][u]])])]}:{u}"
            for u in truth["scen_uuids"][sn]
        }
    return {
        "truth": truth,
        "eval_universe": truth["eval_universe"],
        "n_gt_active": truth["n_gt_active"],
        "gt_keys": gt_keys,
        "scen_names": truth["scen_names"],
        "scen_map": scen_map,
        "scen_list": [scen_map[sn] for sn in truth["scen_names"]],
    }


def _load_raw_msgs(ds: str, target_nids: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    if not target_nids:
        return out
    cdir = P3_ROOT / "cache" / ds
    with gzip.open(cdir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            if nid in target_nids:
                out[nid] = parts[3][:160]
    return out


# ---------------------------------------------------------------------------
# PART 1: Fast Small-Pool Reconciliation, Bounds, Global Cost (From Stage 9D Cache)
# ---------------------------------------------------------------------------

def run_part1_small_pool(manifest: dict[str, Any]) -> dict[str, Any]:
    """Reconcile P=240/721, 47/60, MCC=0.152829; run net_rules, mask_groups, subset_bounds,
    options, stratified_cost, and global_cost(216) for R & R_activity05 (cap in {None, 25}).
    """
    t0 = perf_counter()
    truth_by_ds = {ds: _load_gt_and_scenes_keys(ds, manifest) for ds in ALL_DATASETS}

    tp_11: Counter[str] = Counter()
    fp_11: Counter[str] = Counter()
    ds_tp_11: dict[str, Counter[str]] = {ds: Counter() for ds in ALL_DATASETS}
    ds_fp_11: dict[str, Counter[str]] = {ds: Counter() for ds in ALL_DATASETS}

    net_rule_cells: dict[str, dict[str, Any]] = {}
    mask_group_cells: dict[str, dict[str, dict[str, int]]] = {}
    cost_cells_raw: dict[str, list[dict[str, Any]]] = {
        "R_unif_None": [], "R_unif_25": [], "R_strat_None": [], "R_strat_25": [],
        "R_activity05_unif_None": [], "R_activity05_unif_25": [],
        "R_activity05_strat_None": [], "R_activity05_strat_25": [],
    }
    cost_cell_order: list[tuple[str, int]] = []

    for ds in ALL_DATASETS:
        ti = truth_by_ds[ds]
        gt = ti["gt_keys"]
        n_u = ti["eval_universe"]
        scenes = ti["scen_list"]
        for s in SEEDS:
            pr = json.loads((STAGE9D_DIR / f"cache/preds_p1/{ds}_S{s}.json").read_text(encoding="utf-8"))
            ch = pr["channels"]
            p_set = set(pr["policies"]["P"])
            nrules = m.net_rules(ch)
            assert nrules["P"] == p_set

            ckey = f"{ds}_S{s}"
            net_rule_cells[ckey] = {
                rname: _eval_pred(rset, p_set, gt, n_u, scenes)
                for rname, rset in nrules.items()
            }

            mg = m.mask_groups(ch)
            mc_rec: dict[str, dict[str, int]] = {}
            for mname, mset in mg.items():
                t_c = len(mset & gt)
                f_c = len(mset - gt)
                mc_rec[mname] = {"tp": t_c, "fp": f_c}
                tp_11[mname] += t_c
                fp_11[mname] += f_c
                ds_tp_11[ds][mname] += t_c
                ds_fp_11[ds][mname] += f_c
            mask_group_cells[ckey] = mc_rec

            cost_cell_order.append((ds, s))
            for sname in ("R", "R_activity05"):
                sc_map = pr["pool_scores"][sname]
                for cap in (None, 25):
                    cap_lbl = "None" if cap is None else str(cap)
                    uo = m.options(p_set, sc_map, p_set, gt, cap=cap)
                    so = m.stratified_cost(ch, sc_map, gt, cap=cap)
                    cost_cells_raw[f"{sname}_unif_{cap_lbl}"].append({str(k): int(v) for k, v in uo.items()})
                    cost_cells_raw[f"{sname}_strat_{cap_lbl}"].append({str(k): int(v) for k, v in so.items()})

    # Hard reconciliation asserts!
    p_tp30 = sum(net_rule_cells[f"{ds}_S{s}"]["P"]["tp"] for ds in ALL_DATASETS for s in SEEDS)
    p_fp30 = sum(net_rule_cells[f"{ds}_S{s}"]["P"]["fp"] for ds in ALL_DATASETS for s in SEEDS)
    p_sc30 = sum(net_rule_cells[f"{ds}_S{s}"]["P"]["scenes"] for ds in ALL_DATASETS for s in SEEDS)
    p_mcc = float(np.mean([
        np.mean([net_rule_cells[f"{ds}_S{s}"]["P"]["mcc"] for ds in ALL_DATASETS])
        for s in SEEDS
    ]))
    assert (p_tp30, p_fp30, p_sc30) == (240, 721, 47), f"P mismatch: {(p_tp30, p_fp30, p_sc30)}"
    assert abs(p_mcc - 0.152829) < 1e-5, f"P MCC mismatch: {p_mcc}"

    bounds = {
        "all_keep240": m.subset_bounds(dict(tp_11), dict(fp_11), 240),
        "all_keep216": m.subset_bounds(dict(tp_11), dict(fp_11), 216),
        "THEIA_E5_keep216_global": m.subset_bounds(dict(tp_11), dict(ds_fp_11["THEIA_E5"]), 216),
        "CADETS_E5_keep216_global": m.subset_bounds(dict(tp_11), dict(ds_fp_11["CADETS_E5"]), 216),
    }
    assert bounds["all_keep240"]["min_fp"] == 706
    assert bounds["all_keep216"]["min_fp"] == 641
    assert bounds["THEIA_E5_keep216_global"]["min_fp"] == 116
    assert bounds["CADETS_E5_keep216_global"]["min_fp"] == 366

    # Compute global_cost + DP backtracking per-dataset FP allocation!
    def _global_cost_with_alloc(cell_opts: list[dict[int, int]], target: int) -> dict[str, Any]:
        gc_val = m.global_cost(cell_opts, target)
        if gc_val is None:
            return {"min_fp": None, "feasible": False, "by_dataset_fp": {}, "by_dataset_kept": {}, "max_cell_fp": None}
        # Backtrack exact allocation
        dp_hist: list[dict[int, tuple[int, int, int]]] = [{0: (0, -1, 0)}]  # k -> (cost, prev_k, add_k)
        for cell in cell_opts:
            prev_dp = dp_hist[-1]
            nxt: dict[int, tuple[int, int, int]] = {}
            for pk, (pc, _, _) in prev_dp.items():
                for ak, af in cell.items():
                    nk = min(target, pk + ak)
                    nc = pc + af
                    if nk not in nxt or nc < nxt[nk][0]:
                        nxt[nk] = (nc, pk, ak)
            dp_hist.append(nxt)
        assert dp_hist[-1][target][0] == gc_val
        cur_k = target
        ds_fp: Counter[str] = Counter()
        ds_kp: Counter[str] = Counter()
        cell_fps: list[int] = []
        for idx in range(len(cell_opts) - 1, -1, -1):
            _, pk, ak = dp_hist[idx + 1][cur_k]
            af = cell_opts[idx][ak]
            ds_i, _ = cost_cell_order[idx]
            ds_fp[ds_i] += af
            ds_kp[ds_i] += ak
            cell_fps.append(af)
            cur_k = pk
        return {
            "min_fp": int(gc_val),
            "feasible": True,
            "max_cell_fp": max(cell_fps) if cell_fps else 0,
            "by_dataset_fp": {ds: int(ds_fp[ds]) for ds in ALL_DATASETS},
            "by_dataset_kept": {ds: int(ds_kp[ds]) for ds in ALL_DATASETS},
        }

    global_costs: dict[str, Any] = {}
    for ckey, raw_list in cost_cells_raw.items():
        int_list = [{int(k): int(v) for k, v in d.items()} for d in raw_list]
        global_costs[ckey] = {
            str(tgt): _global_cost_with_alloc(int_list, tgt)
            for tgt in (200, 216, 228, 240)
        }

    out = {
        "reconcile_P": {"tp": p_tp30, "fp": p_fp30, "scenes": p_sc30, "macro_mcc": round(p_mcc, 6)},
        "mask_11_totals": {k: {"tp": int(tp_11[k]), "fp": int(fp_11[k])} for k in sorted(set(tp_11) | set(fp_11))},
        "mask_11_by_dataset": {
            ds: {k: {"tp": int(ds_tp_11[ds][k]), "fp": int(ds_fp_11[ds][k])} for k in sorted(set(tp_11) | set(fp_11))}
            for ds in ALL_DATASETS
        },
        "subset_bounds": bounds,
        "global_costs": global_costs,
        "cost_cell_order": [[ds, s] for ds, s in cost_cell_order],
        "cost_cells_raw": cost_cells_raw,
        "net_rule_cells": net_rule_cells,
        "mask_group_cells": mask_group_cells,
        "elapsed_sec": round(perf_counter() - t0, 3),
    }
    _atomic_write_json(PART1_CACHE, out)
    print(
        f"[PART 1 DONE] ({out['elapsed_sec']:.2f}s) P={p_tp30}/{p_fp30} MCC={p_mcc:.6f} | "
        f"bounds={bounds['all_keep216']['min_fp']}/{bounds['THEIA_E5_keep216_global']['min_fp']}/{bounds['CADETS_E5_keep216_global']['min_fp']} | "
        f"cost216 R(unif={global_costs['R_unif_None']['216']['min_fp']}/{global_costs['R_unif_25']['216']['min_fp']}, "
        f"strat={global_costs['R_strat_None']['216']['min_fp']}/{global_costs['R_strat_25']['216']['min_fp']}) | "
        f"R_a05(unif={global_costs['R_activity05_unif_None']['216']['min_fp']}/{global_costs['R_activity05_unif_25']['216']['min_fp']}, "
        f"strat={global_costs['R_activity05_strat_None']['216']['min_fp']}/{global_costs['R_activity05_strat_25']['216']['min_fp']})",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# PART 2: Per-Cell Feature Extraction, DG Audit, Component / WG / Rescue Rules
# ---------------------------------------------------------------------------

def _eval_files_after_alert_bundle(
    *,
    alerts_sec: dict[str, float],
    events: list[tuple[float, str, str, int, int, bool, bool]],
    base_pred: set[str],
    gt_keys: set[str],
    eval_universe: int,
    scen_list: list[set[str]],
    gt_file_ev_times_by_subj: dict[str, dict[str, list[float]]],
    horizon: float = 900.0,
    burst: float = 60.0,
    min_files: int = 3,
    samewin_window_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run `m.files_after_alert` on ALL predicted subjects (including FP subjects!),
    separating incremental TP/FP, FP-subject-induced file FPs, and GT files arriving before alert.
    When `samewin_window_bounds` is given (`subj -> (win_start_sec, win_close_sec)`),
    also evaluates same-window co-decision strictly causally at `max(win_close_sec, t_ev)`!
    """
    subj_set = set(alerts_sec.keys())
    tp_subjs = subj_set & gt_keys
    fp_subjs = subj_set - gt_keys

    # Count GT files linked to predicted TP subjects arriving before vs inside horizon
    gt_files_before_only = set()
    gt_files_before_any = set()
    gt_files_in_horizon = set()
    for s in tp_subjs:
        t_al = alerts_sec[s]
        for fk, tlist in gt_file_ev_times_by_subj.get(s, {}).items():
            has_before = any(t <= t_al for t in tlist)
            has_in = any(t_al < t <= t_al + horizon for t in tlist)
            if has_before:
                gt_files_before_any.add(fk)
            if has_in:
                gt_files_in_horizon.add(fk)
            if has_before and not has_in:
                gt_files_before_only.add(fk)

    # Full run (ALL predicted subjects, TP + FP)
    res_all = m.files_after_alert(alerts_sec, events, horizon=horizon, burst=burst, min_files=min_files)
    # Run ONLY FP subjects to attribute FP-subject-induced file FPs cleanly!
    fp_alerts = {s: alerts_sec[s] for s in fp_subjs}
    res_fp_subjs = m.files_after_alert(fp_alerts, events, horizon=horizon, burst=burst, min_files=min_files) if fp_alerts else {k: {} for k in ("linked", "weak", "burst", "burst_strong")}

    tiers_out: dict[str, Any] = {}
    for tier in ("linked", "weak", "burst", "burst_strong"):
        f_all = set(res_all[tier].keys())
        f_inc = f_all - base_pred - subj_set
        f_fp_subj = set(res_fp_subjs[tier].keys()) - base_pred - subj_set
        comb = base_pred | subj_set | f_all
        ev_c = _eval_pred(comb, base_pred, gt_keys, eval_universe, scen_list)
        tiers_out[tier] = {
            "n_files_raw": len(f_all),
            "inc_file_tp": len(f_inc & gt_keys),
            "inc_file_fp": len(f_inc - gt_keys),
            "fp_subj_file_fp": len(f_fp_subj - gt_keys),
            "fp_subj_file_tp": len(f_fp_subj & gt_keys),
            "combined": ev_c,
        }

    samewin_out: dict[str, Any] | None = None
    if samewin_window_bounds is not None:
        # Same-window co-decision: allow [win_start, win_close + horizon] (using m.files_after_alert verbatim!)
        # Note: win_close - win_start == 900s, so alerts_sw = win_start - 1e-6 with horizon = 900 + horizon
        sw_alerts_all = {s: samewin_window_bounds[s][0] - 1e-6 for s in subj_set}
        sw_alerts_fp = {s: samewin_window_bounds[s][0] - 1e-6 for s in fp_subjs}
        sw_all = m.files_after_alert(sw_alerts_all, events, horizon=900.0 + horizon, burst=burst, min_files=min_files)
        sw_fp = m.files_after_alert(sw_alerts_fp, events, horizon=900.0 + horizon, burst=burst, min_files=min_files) if sw_alerts_fp else {k: {} for k in ("linked", "weak", "burst", "burst_strong")}
        samewin_out = {}
        for tier in ("linked", "weak", "burst", "burst_strong"):
            f_all = set(sw_all[tier].keys())
            f_inc = f_all - base_pred - subj_set
            f_fp_subj = set(sw_fp[tier].keys()) - base_pred - subj_set
            comb = base_pred | subj_set | f_all
            ev_c = _eval_pred(comb, base_pred, gt_keys, eval_universe, scen_list)
            samewin_out[tier] = {
                "n_files_raw": len(f_all),
                "inc_file_tp": len(f_inc & gt_keys),
                "inc_file_fp": len(f_inc - gt_keys),
                "fp_subj_file_fp": len(f_fp_subj - gt_keys),
                "combined": ev_c,
            }

    return {
        "n_subj_total": len(subj_set),
        "n_subj_tp": len(tp_subjs),
        "n_subj_fp": len(fp_subjs),
        "gt_files_before_alert_any": len(gt_files_before_any),
        "gt_files_before_alert_only": len(gt_files_before_only),
        "gt_files_in_horizon": len(gt_files_in_horizon),
        "tiers": tiers_out,
        "samewin_codecide": samewin_out,
    }


def process_cell_part2(
    ds: str,
    seed: int,
    data: dict[str, Any],
    manifest: dict[str, Any],
    gt_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Run all Part 2 rules + DG/missed-scene audits for one (ds, seed) cell.
    Reuses Stage 9D `preds_p1` / `preds_p2` caches and Stage 9D unlabeled base kernels.
    """
    t0 = perf_counter()
    # Reuse Stage 9D's unlabeled base (gives exact te_sc32, test_comp_recs_all, te_D_ts, te_W_half_ts, etc.)
    base = r9d.compute_cell_unlabeled_base(ds, seed, data, keep_val_arrays=True)
    pr9d = json.loads((STAGE9D_DIR / f"cache/preds_p1/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    pr9d_p2 = json.loads((STAGE9D_DIR / f"cache/preds_p2/{ds}_S{seed}.json").read_text(encoding="utf-8"))

    # Verify exact parity with Stage 9D persisted P & Q
    assert base["pred_payload"]["policies"]["P"] == pr9d["policies"]["P"]
    assert base["pred_payload"]["q_keys"] == pr9d["q_keys"]

    ch = pr9d["channels"]
    p_set = set(pr9d["policies"]["P"])
    q_set = set(pr9d["q_keys"])
    cfg = pr9d["configs"]
    tau_ev = float(cfg["tau_ev_g2"])
    q_val = float(cfg["q_val_g2"])
    tau_high_a = float(cfg["tau_high_a"])
    t_floor_tau = float(cfg["t_floor_tau"])
    r4_top2_cut = float(cfg["r4_top2_cut"])
    abs_core_floor = float(cfg["abs_core_floor"])

    gt_keys = gt_bundle["gt_keys"]
    eval_universe = gt_bundle["eval_universe"]
    scen_list = gt_bundle["scen_list"]
    scen_names = gt_bundle["scen_names"]
    scen_map = gt_bundle["scen_map"]

    te_src, te_dst, te_t, te_rel = data["te_src"], data["te_dst"], data["te_t"], data["te_rel"]
    te_sc64 = base["te_sc32"].astype(np.float64, copy=False)
    gamma = data["gamma_lut"]
    nt = data["node_types"]
    tids = data["node_tids"]
    n2k = data["nid_to_key"]
    te_nid_to_pos = data["te_nid_to_pos"]
    k2n = {n2k[int(n)]: int(n) for n in data["te_active"].tolist()}
    t0_ns = int(te_t[0])

    # Compute event-level au, av, be in chunks -> extract ONLY prefiltered (be > q_val) indices & arrays
    n_ev = int(te_src.size)
    pf_parts = []
    pf_be_parts = []
    pf_au_parts = []
    pf_av_parts = []
    chunk_sz = 2_000_000
    for c0 in range(0, n_ev, chunk_sz):
        c1 = min(n_ev, c0 + chunk_sz)
        sc_c = te_sc64[c0:c1]
        su, dv = te_src[c0:c1], te_dst[c0:c1]
        gu, gv = gamma[su], gamma[dv]
        pos = sc_c > 0.0
        au_c = np.where(pos, sc_c * gu, sc_c)
        av_c = np.where(pos, sc_c * gv, sc_c)
        be_c = np.where(pos, sc_c * np.sqrt(gu * gv), sc_c)
        pm = be_c > q_val
        if np.any(pm):
            pi = np.flatnonzero(pm)
            pf_parts.append(pi + c0)
            pf_be_parts.append(be_c[pi].copy())
            pf_au_parts.append(au_c[pi].copy())
            pf_av_parts.append(av_c[pi].copy())

    if pf_parts:
        pf_idx = np.concatenate(pf_parts)
        pf_be = np.concatenate(pf_be_parts)
        pf_au = np.concatenate(pf_au_parts)
        pf_av = np.concatenate(pf_av_parts)
    else:
        pf_idx = np.empty(0, dtype=np.int64)
        pf_be = np.empty(0, dtype=np.float64)
        pf_au = np.empty(0, dtype=np.float64)
        pf_av = np.empty(0, dtype=np.float64)
    del pf_parts, pf_be_parts, pf_au_parts, pf_av_parts

    # Collect per-900s-window evidence strictly on tracked pool P U Q (fast & low memory!)
    pool_keys = p_set | q_set
    pool_nids = {k2n[k] for k in pool_keys}

    win_tpls_weak: dict[int, dict[int, set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
    win_peers_weak: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    win_tpls_strong: dict[int, dict[int, set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
    win_peers_strong: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    win_strong_self: dict[int, set[int]] = defaultdict(set)  # nid -> set of wids with b>tau & a_self>tau
    win_weak_any: dict[int, set[int]] = defaultdict(set)     # nid -> set of wids with b>q
    first_g_ev_ts: dict[int, int] = {}                       # earliest event ts with b>tau & a_self>tau & a_self>thr_g2
    thr_g2 = float(cfg["thr_g2_val_max"])

    # Also track per-window earliest timestamp reaching (>=2 tpl & >=2 peer) on b>q for W_Q immediate emission!
    win_first_2t2p_ts: dict[int, dict[int, int]] = defaultdict(dict)

    pf_u = te_src[pf_idx].tolist()
    pf_v = te_dst[pf_idx].tolist()
    pf_t = te_t[pf_idx].tolist()
    pf_tu = tids[te_src[pf_idx]].tolist()
    pf_tv = tids[te_dst[pf_idx]].tolist()
    for u, v, ti, bi, aui, avi, tu, tv in zip(
        pf_u, pf_v, pf_t, pf_be.tolist(), pf_au.tolist(), pf_av.tolist(), pf_tu, pf_tv
    ):
        u_in = u in pool_nids
        v_in = (v in pool_nids) and (v != u)
        if not (u_in or v_in):
            continue
        wid = (ti - t0_ns) // W_TICKS
        tp = (tu, tv) if tu <= tv else (tv, tu)
        is_s_edge = (bi > tau_ev)
        if u_in:
            win_weak_any[u].add(wid)
            wt = win_tpls_weak[u][wid]
            wp = win_peers_weak[u][wid]
            wt.add(tp)
            wp.add(v)
            if wid not in win_first_2t2p_ts[u] and len(wt) >= 2 and len(wp) >= 2:
                win_first_2t2p_ts[u][wid] = ti
            if is_s_edge and aui > tau_ev:
                win_strong_self[u].add(wid)
                win_tpls_strong[u][wid].add(tp)
                win_peers_strong[u][wid].add(v)
                if aui > thr_g2 and u not in first_g_ev_ts:
                    first_g_ev_ts[u] = ti
        if v_in:
            win_weak_any[v].add(wid)
            wt = win_tpls_weak[v][wid]
            wp = win_peers_weak[v][wid]
            wt.add(tp)
            wp.add(u)
            if wid not in win_first_2t2p_ts[v] and len(wt) >= 2 and len(wp) >= 2:
                win_first_2t2p_ts[v][wid] = ti
            if is_s_edge and avi > tau_ev:
                win_strong_self[v].add(wid)
                win_tpls_strong[v][wid].add(tp)
                win_peers_strong[v][wid].add(u)
                if avi > thr_g2 and v not in first_g_ev_ts:
                    first_g_ev_ts[v] = ti

    # =========================================================================
    # 2.1 CADETS_E5 & ALL 6DS: `m.confirmed_components` & `m.component_rules`
    # =========================================================================
    pass_recs = [
        rec for rec in base["test_comp_recs_all"]
        if rec["R3"] > t_floor_tau and rec["R4"] > r4_top2_cut
    ]
    components_tuples: list[tuple[set[str], set[str], dict[str, int]]] = []
    comp_meta_list: list[dict[str, Any]] = []
    repeat_prev1_strong: set[str] = set()
    repeat_prev1_weak: set[str] = set()
    repeat_anyprev_strong: set[str] = set()

    # Build fast search over strong candidate edges inside component [start_ts, end_ts]
    s_mask = (pf_be > tau_ev) & (np.maximum(pf_au, pf_av) > tau_ev)
    s_idx = pf_idx[s_mask]
    s_t = te_t[s_idx]
    s_u = te_src[s_idx]
    s_v = te_dst[s_idx]

    for rec in pass_recs:
        sel = [int(v) for v, val in rec["d"].items() if val > abs_core_floor]
        if not sel:
            continue
        an_set = set(int(v) for v in rec["d"].keys())
        i0 = int(np.searchsorted(s_t, int(rec["start_ts"]), side="left"))
        i1 = int(np.searchsorted(s_t, int(rec["end_ts"]), side="right"))
        tpl_cnt: Counter[str] = Counter()
        for loc in range(i0, i1):
            u, v = int(s_u[loc]), int(s_v[loc])
            if (u in an_set) or (v in an_set):
                tu, tv = int(tids[u]), int(tids[v])
                tpl_cnt[f"{min(tu, tv)}:{max(tu, tv)}"] += 1
        if not tpl_cnt:
            for v in an_set:
                tpl_cnt[f"node:{int(tids[v])}"] += 1

        ws = (int(rec["start_ts"]) - t0_ns) // W_TICKS
        emit_keys = {n2k[v] for v in sel}
        mem_keys = {n2k[v] for v in an_set}
        for v in sel:
            kv = n2k[v]
            if (ws - 1) in win_strong_self[v]:
                repeat_prev1_strong.add(kv)
            if (ws - 1) in win_weak_any[v]:
                repeat_prev1_weak.add(kv)
            if any(w < ws for w in win_strong_self[v]):
                repeat_anyprev_strong.add(kv)

        components_tuples.append((emit_keys, mem_keys, dict(tpl_cnt)))
        comp_meta_list.append({
            "comp_id": int(rec["comp_id"]),
            "start_ts": int(rec["start_ts"]),
            "end_ts": int(rec["end_ts"]),
            "settle_ts": int(rec["settle_ts"]),
            "w_start": int(ws),
            "emit_keys": sorted(emit_keys),
            "member_keys": sorted(mem_keys),
            "templates": dict(tpl_cnt),
        })

    # Verify exact C_p union before calling m.confirmed_components & m.component_rules
    cc_prev1_s = m.confirmed_components(ch, components_tuples, repeat_prev1_strong)
    cc_prev1_w = m.confirmed_components(ch, components_tuples, repeat_prev1_weak)
    cc_any_s = m.confirmed_components(ch, components_tuples, repeat_anyprev_strong)
    cr_orig = m.component_rules(ch, components_tuples)

    # =========================================================================
    # 2.2 THEIA_E5 & ALL 6DS: W/G Unique Filtering on `no_D_only` + Combos with C Rules
    # =========================================================================
    c_set, d_set, w_set, g_set = (set(ch[x]) for x in "CDWG")
    no_d_only = c_set | w_set | g_set
    multi_ch = {v for v, cnt in Counter(v for sset in (c_set, d_set, w_set, g_set) for v in sset).items() if cnt >= 2}
    w_uniq = w_set - (c_set | d_set | g_set)
    g_uniq = g_set - (c_set | d_set | w_set)

    # Trigger window for each W_p / G_p node from causal timestamps
    # For W_p: earliest closed window where both W_half and residual-safe fired
    # For G_p: earliest closed window where G_tail_agree fired (from stream_P_closed / first_g_ev_ts)
    stream_p_closed_ts = pr9d_p2["stream_emits"]["stream_P_closed"]
    res_safe_ts = base["te_res_stream"]["res_safe_first_ts"]

    def _trig_wid(k: str, channel: str) -> int:
        nid = k2n[k]
        if channel == "W":
            t_wh = base["te_W_half_ts"].get(nid)
            t_rs = res_safe_ts.get(nid)
            cands = [t for t in (t_wh, t_rs) if t is not None and t >= 0]
            if cands:
                return (max(cands) - t0_ns) // W_TICKS
        elif channel == "G":
            tg = first_g_ev_ts.get(nid)
            if tg is not None and tg >= 0:
                return (tg - t0_ns) // W_TICKS
        if k in stream_p_closed_ts and stream_p_closed_ts[k] > t0_ns:
            return max(0, (int(stream_p_closed_ts[k]) - t0_ns - 1) // W_TICKS)
        wids = sorted(win_weak_any[nid])
        return wids[0] if wids else 0

    def _pass_wg_filter(k: str, channel: str, mode: str) -> bool:
        """mode:
          - 'strong_prev1': cur_win >=2 distinct strong anom templates (b>tau) OR prev disjoint closed win (wid-1) had strong evidence
          - 'weak_prev1':   cur_win >=2 distinct weak anom templates (b>q) OR prev disjoint closed win (wid-1) had weak evidence
          - 'strong_anyprev': cur_win >=2 strong templates OR any earlier closed win (<wid) had strong evidence
        """
        nid = k2n[k]
        wid = _trig_wid(k, channel)
        if mode == "strong_prev1":
            return (len(win_tpls_strong[nid].get(wid, ())) >= 2) or ((wid - 1) in win_strong_self[nid])
        if mode == "weak_prev1":
            return (len(win_tpls_weak[nid].get(wid, ())) >= 2) or ((wid - 1) in win_weak_any[nid])
        if mode == "strong_anyprev":
            return (len(win_tpls_strong[nid].get(wid, ())) >= 2) or any(w < wid for w in win_strong_self[nid])
        raise ValueError(mode)

    wg_preds: dict[str, set[str]] = {}
    for fmode in ("strong_prev1", "weak_prev1", "strong_anyprev"):
        w_keep = {k for k in w_uniq if _pass_wg_filter(k, "W", fmode)}
        g_keep = {k for k in g_uniq if _pass_wg_filter(k, "G", fmode)}
        base_core = c_set | multi_ch  # keeps C + all multi-channel nodes (drops D-only)
        wg_preds[f"wg_{fmode}_W_only"] = base_core | w_keep | g_uniq
        wg_preds[f"wg_{fmode}_G_only"] = base_core | w_uniq | g_keep
        wg_preds[f"wg_{fmode}_WG"] = base_core | w_keep | g_keep

    # Combinations of best C component rules (from confirmed_components & component_rules) + WG filters!
    # Notice: in confirmed_components, `c_kept = rule_set - (w_set | g_set)` is the surviving C-only nodes.
    c_only_map = {
        "C_repeat_s": cc_prev1_s["repeat"] - (w_set | g_set),
        "C_repeat_w": cc_prev1_w["repeat"] - (w_set | g_set),
        "C_two3_s": cc_prev1_s["two_of_three"] - (w_set | g_set),
        "C_peer_or_rep_s": cc_prev1_s["peer_or_repeat"] - (w_set | g_set),
        "C_peer": cc_prev1_s["peer"] - (w_set | g_set),
        "C_diverse": cr_orig["C_diverse"] - (d_set | w_set | g_set),
    }
    combo_preds: dict[str, set[str]] = {}
    for c_lbl, c_kept in c_only_map.items():
        for fmode in ("strong_prev1", "weak_prev1"):
            w_keep = {k for k in w_uniq if _pass_wg_filter(k, "W", fmode)}
            g_keep = {k for k in g_uniq if _pass_wg_filter(k, "G", fmode)}
            combo_preds[f"{c_lbl}__plus__wg_{fmode}_G_only"] = c_kept | multi_ch | w_uniq | g_keep
            combo_preds[f"{c_lbl}__plus__wg_{fmode}_WG"] = c_kept | multi_ch | w_keep | g_keep
            combo_preds[f"{c_lbl}__plus__wg_{fmode}_W_only"] = c_kept | multi_ch | w_keep | g_uniq

    # Evaluate all Section 2.1 + 2.2 rules
    comp_and_wg_eval: dict[str, Any] = {}
    all_c_wg_rules: dict[str, set[str]] = {
        "P": p_set,
        "no_D_only": no_d_only,
        **{f"cc_prev1s_{k}": v for k, v in cc_prev1_s.items()},
        **{f"cc_prev1w_{k}": v for k, v in cc_prev1_w.items()},
        **{f"cc_anys_{k}": v for k, v in cc_any_s.items()},
        **{f"cr_{k}": v for k, v in cr_orig.items()},
        **wg_preds,
        **combo_preds,
    }
    for rname, rset in all_c_wg_rules.items():
        comp_and_wg_eval[rname] = _eval_pred(rset, p_set, gt_keys, eval_universe, scen_list)

    # =========================================================================
    # 2.3 CLEARSCOPE_E3 & ALL 6DS: Offline Rescue + Causal W_Q Subject + files_after_alert
    # =========================================================================
    off_res = m.offline_rescue(p_set, q_set, pr9d["pool_scores"]["R"], pr9d["pool_scores"]["L"])
    offline_rescue_eval = {
        k: _eval_pred(v, p_set, gt_keys, eval_universe, scen_list) for k, v in off_res.items()
    }

    # Causal W_Q (weak branch of Q): nodes in W_set with J >= ln(100)!
    # Recompute exact W_set from base (matching run_9d.py!)
    te_w_half_nids = set(base["te_W_half_ts"].keys())
    te_s_nids = set(base["te_S_ts"].keys())
    thr_valH_F = cfg["thr_valH_F"]
    cal_A = base["cal_A"]
    cal_B = data["cal_B"]
    te_F = 0.5 * cal_A["zt_fusion"] + 0.5 * cal_B["zt_fusion"]
    tok_F = cal_A["t_ok"] & cal_B["t_ok"]
    if (not te_s_nids) or (thr_valH_F is None):
        w_gated_nids = set(te_w_half_nids)
    else:
        w_gated_nids = {
            n for n in te_w_half_nids
            if tok_F[te_nid_to_pos[n]] and te_F[te_nid_to_pos[n]] > float(thr_valH_F)
        }
    log100 = math.log(100.0)
    wq_keys = {n2k[n] for n in w_gated_nids if n2k[n] in pr9d["pool_J"] and pr9d["pool_J"][n2k[n]] >= log100}
    wq_subj_keys = {k for k in wq_keys if int(nt[k2n[k]]) == 0}

    # Compute 1-win & 2-consec-win causal triggers on W_Q subjects (immediate vs 900s closed window!)
    wq_1win_imm_alerts: dict[str, float] = {}
    wq_1win_closed_alerts: dict[str, float] = {}
    wq_1win_winbounds: dict[str, tuple[float, float]] = {}

    wq_2win_imm_alerts: dict[str, float] = {}
    wq_2win_closed_alerts: dict[str, float] = {}
    wq_2win_winbounds: dict[str, tuple[float, float]] = {}

    for k in sorted(wq_subj_keys):
        nid = k2n[k]
        t_wh = base["te_W_half_ts"][nid]
        w_wh = (t_wh - t0_ns) // W_TICKS
        qual_wids = sorted(
            w for w, ts2 in win_first_2t2p_ts[nid].items()
            if w >= 0
        )
        # 1-win: earliest window w >= w_wh where node has >=2 templates & >=2 peers on b>q
        qual_after_wh = [w for w in qual_wids if w >= w_wh]
        if qual_after_wh:
            w1 = qual_after_wh[0]
            t_ev1 = max(t_wh, win_first_2t2p_ts[nid][w1])
            ws1_sec = (w1 * W_TICKS) / 1e9
            wc1_sec = ((w1 + 1) * W_TICKS) / 1e9
            wq_1win_imm_alerts[k] = (t_ev1 - t0_ns) / 1e9
            wq_1win_closed_alerts[k] = wc1_sec
            wq_1win_winbounds[k] = (ws1_sec, wc1_sec)

        # 2-consec-win: earliest window w >= w_wh where BOTH (w-1) AND w satisfy >=2 templates & >=2 peers
        qual_set = set(qual_wids)
        consec_wids = [w for w in qual_wids if (w - 1) in qual_set and w >= w_wh]
        if consec_wids:
            w2 = consec_wids[0]
            t_ev2 = max(t_wh, win_first_2t2p_ts[nid][w2])
            ws2_sec = (w2 * W_TICKS) / 1e9
            wc2_sec = ((w2 + 1) * W_TICKS) / 1e9
            wq_2win_imm_alerts[k] = (t_ev2 - t0_ns) / 1e9
            wq_2win_closed_alerts[k] = wc2_sec
            wq_2win_winbounds[k] = (ws2_sec, wc2_sec)

    # Also build alerts dict for P's own predicted subjects (using closed-window time from stream_P_closed)
    p_subj_closed_alerts: dict[str, float] = {}
    for k in sorted(p_set):
        nid = k2n[k]
        if int(nt[nid]) == 0 and k in stream_p_closed_ts and stream_p_closed_ts[k] >= t0_ns:
            p_subj_closed_alerts[k] = (int(stream_p_closed_ts[k]) - t0_ns) / 1e9

    # Extract chronological subject-file events ONLY for subjects appearing in ANY alert dict (fast!)
    all_alert_subj_keys = set(wq_1win_imm_alerts) | set(wq_2win_imm_alerts) | set(p_subj_closed_alerts)
    all_alert_subj_nids = {k2n[k] for k in all_alert_subj_keys}
    sf_events: list[tuple[float, str, str, int, int, bool, bool]] = []
    gt_file_ev_times_by_subj: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    if all_alert_subj_nids:
        subj_arr = np.asarray(sorted(all_alert_subj_nids), dtype=np.int64)
        # Scan in chunks to extract subject-file events involving subj_arr
        for c0 in range(0, n_ev, chunk_sz):
            c1 = min(n_ev, c0 + chunk_sz)
            su, dv = te_src[c0:c1], te_dst[c0:c1]
            tu_t, tv_t = nt[su], nt[dv]
            m1 = (tu_t == 0) & (tv_t == 1) & np.isin(su, subj_arr)
            m2 = (tv_t == 0) & (tu_t == 1) & np.isin(dv, subj_arr)
            m_any = m1 | m2
            if not np.any(m_any):
                continue
            loc = np.flatnonzero(m_any)
            gi = loc + c0
            sc_c = te_sc64[gi]
            su_g, dv_g = te_src[gi], te_dst[gi]
            gu_g, gv_g = gamma[su_g], gamma[dv_g]
            pos_g = sc_c > 0.0
            au_g = np.where(pos_g, sc_c * gu_g, sc_c)
            av_g = np.where(pos_g, sc_c * gv_g, sc_c)
            be_g = np.where(pos_g, sc_c * np.sqrt(gu_g * gv_g), sc_c)
            rel_g = te_rel[gi]
            t_g = te_t[gi]
            m1_g = m1[loc]
            for i_l in range(loc.size):
                if m1_g[i_l]:
                    sn, fn, af = int(su_g[i_l]), int(dv_g[i_l]), float(av_g[i_l])
                else:
                    sn, fn, af = int(dv_g[i_l]), int(su_g[i_l]), float(au_g[i_l])
                t_sec = (int(t_g[i_l]) - t0_ns) / 1e9
                sk = n2k[sn]
                fk = n2k[fn]
                wk = bool(be_g[i_l] > q_val)
                st = bool(wk and (af > tau_ev))
                sf_events.append((t_sec, sk, fk, int(rel_g[i_l]), int(tids[fn]), wk, st))
                if fk in gt_keys:
                    gt_file_ev_times_by_subj[sk][fk].append(t_sec)

    # Evaluate causal subject rescue (standalone & unioned with P) + files_after_alert!
    rescue_eval: dict[str, Any] = {
        "offline_rescue": offline_rescue_eval,
        "wq_counts": {
            "n_wq_all": len(wq_keys),
            "n_wq_subj": len(wq_subj_keys),
            "n_wq_1win": len(wq_1win_imm_alerts),
            "n_wq_2win": len(wq_2win_imm_alerts),
        },
        "subj_only": {
            "P_plus_wq_1win": _eval_pred(p_set | set(wq_1win_imm_alerts), p_set, gt_keys, eval_universe, scen_list),
            "P_plus_wq_2win": _eval_pred(p_set | set(wq_2win_imm_alerts), p_set, gt_keys, eval_universe, scen_list),
            "wq_1win_only": _eval_pred(set(wq_1win_imm_alerts), p_set, gt_keys, eval_universe, scen_list),
            "wq_2win_only": _eval_pred(set(wq_2win_imm_alerts), p_set, gt_keys, eval_universe, scen_list),
        },
        "files_after_alert": {
            "wq_1win_imm": _eval_files_after_alert_bundle(
                alerts_sec=wq_1win_imm_alerts, events=sf_events, base_pred=p_set,
                gt_keys=gt_keys, eval_universe=eval_universe, scen_list=scen_list,
                gt_file_ev_times_by_subj=gt_file_ev_times_by_subj, samewin_window_bounds=None,
            ),
            "wq_1win_closed": _eval_files_after_alert_bundle(
                alerts_sec=wq_1win_closed_alerts, events=sf_events, base_pred=p_set,
                gt_keys=gt_keys, eval_universe=eval_universe, scen_list=scen_list,
                gt_file_ev_times_by_subj=gt_file_ev_times_by_subj,
                samewin_window_bounds=wq_1win_winbounds,
            ),
            "wq_2win_imm": _eval_files_after_alert_bundle(
                alerts_sec=wq_2win_imm_alerts, events=sf_events, base_pred=p_set,
                gt_keys=gt_keys, eval_universe=eval_universe, scen_list=scen_list,
                gt_file_ev_times_by_subj=gt_file_ev_times_by_subj, samewin_window_bounds=None,
            ),
            "wq_2win_closed": _eval_files_after_alert_bundle(
                alerts_sec=wq_2win_closed_alerts, events=sf_events, base_pred=p_set,
                gt_keys=gt_keys, eval_universe=eval_universe, scen_list=scen_list,
                gt_file_ev_times_by_subj=gt_file_ev_times_by_subj,
                samewin_window_bounds=wq_2win_winbounds,
            ),
            "P_subjs_closed": _eval_files_after_alert_bundle(
                alerts_sec=p_subj_closed_alerts, events=sf_events, base_pred=p_set,
                gt_keys=gt_keys, eval_universe=eval_universe, scen_list=scen_list,
                gt_file_ev_times_by_subj=gt_file_ev_times_by_subj, samewin_window_bounds=None,
            ),
        },
        "target_282354_timing": None,
    }
    if ds == "CLEARSCOPE_E3":
        tk = n2k[282354]
        rescue_eval["target_282354_timing"] = {
            "key": tk,
            "in_wq_1win": tk in wq_1win_imm_alerts,
            "in_wq_2win": tk in wq_2win_imm_alerts,
            "t_1win_imm_s": round(wq_1win_imm_alerts[tk], 3) if tk in wq_1win_imm_alerts else None,
            "t_1win_closed_s": round(wq_1win_closed_alerts[tk], 3) if tk in wq_1win_closed_alerts else None,
            "t_2win_imm_s": round(wq_2win_imm_alerts[tk], 3) if tk in wq_2win_imm_alerts else None,
            "t_2win_closed_s": round(wq_2win_closed_alerts[tk], 3) if tk in wq_2win_closed_alerts else None,
            "gt_files_total_linked": len(gt_file_ev_times_by_subj.get(tk, {})),
            "gt_files_t_min_s": round(min(t for tl in gt_file_ev_times_by_subj.get(tk, {}).values() for t in tl), 3) if gt_file_ev_times_by_subj.get(tk) else None,
            "gt_files_t_max_s": round(max(t for tl in gt_file_ev_times_by_subj.get(tk, {}).values() for t in tl), 3) if gt_file_ev_times_by_subj.get(tk) else None,
        }

    # =========================================================================
    # Special Root-Cause Audits:
    #   (A) THEIA_E5 & CLEARSCOPE_E5 DG node-level deep audit
    #   (B) THEIA_E5 S2 missed 2 TP exact drop trace
    #   (C) CADETS_E3 S1 missed scenario weak-trigger trace
    # =========================================================================
    dg_audit_rows: list[dict[str, Any]] = []
    if ds in ("THEIA_E5", "CLEARSCOPE_E5"):
        dg_keys = sorted(d_set & g_set)
        dg_nids = {k2n[k] for k in dg_keys}
        # Compute 1-hop peers in TEST for dg_nids & dataset_first_gt_ts
        gt_nids_arr = np.asarray(sorted(k2n[k] for k in gt_keys if k in k2n), dtype=np.int64)
        gt_ev_m = np.isin(te_src, gt_nids_arr) | np.isin(te_dst, gt_nids_arr)
        ds_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_m)[0])])
        del gt_ev_m

        # Re-run D_A evidence extraction on pf_idx to get exact D_A peer!
        from stage6c_core import run_joint_D_and_W6c_stream
        te_dw_ev = run_joint_D_and_W6c_stream(
            ev_indices=pf_idx,
            src=te_src[pf_idx], dst=te_dst[pf_idx], rel=te_rel[pf_idx], t_ns=te_t[pf_idx],
            b_e=pf_be, a_u=pf_au, a_v=pf_av,
            node_tids=tids, tau_ev=tau_ev, q_val=q_val,
            tau_high_h0=float(cfg["tau_high_h0"]), tau_high_a=tau_high_a,
            run_d=True, w_variant_configs=None,
        )
        da_ev_map = te_dw_ev["D_A"]["evidence"]
        raw_msgs = _load_raw_msgs(ds, dg_nids)

        # Gather 1-hop neighbor sets in TEST for dg_nids
        nbrs_in_p: dict[int, set[str]] = {n: set() for n in dg_nids}
        nbrs_in_g: dict[int, set[str]] = {n: set() for n in dg_nids}
        if dg_nids:
            dg_arr = np.asarray(sorted(dg_nids), dtype=np.int64)
            m_dg = np.isin(te_src, dg_arr) | np.isin(te_dst, dg_arr)
            for gi in np.flatnonzero(m_dg).tolist():
                u, v = int(te_src[gi]), int(te_dst[gi])
                if u in nbrs_in_p and v != u:
                    kv = n2k[v]
                    if kv in p_set:
                        nbrs_in_p[u].add(kv)
                    if kv in g_set:
                        nbrs_in_g[u].add(kv)
                if v in nbrs_in_p and u != v:
                    ku = n2k[u]
                    if ku in p_set:
                        nbrs_in_p[v].add(ku)
                    if ku in g_set:
                        nbrs_in_g[v].add(ku)

        for k in dg_keys:
            nid = k2n[k]
            pos_n = te_nid_to_pos[nid]
            t_d = base["te_D_ts"].get(nid, -1)
            t_g_ev = first_g_ev_ts.get(nid, -1)
            t_g_cl = int(stream_p_closed_ts.get(k, -1))
            t_conf_ev = max(t_d, t_g_ev) if (t_d >= 0 and t_g_ev >= 0) else -1
            t_conf_cl = max(t_d, t_g_cl) if (t_d >= 0 and t_g_cl >= 0) else -1
            d_peer_key = ""
            d_peer_type = ""
            d_peer_in_p = False
            d_peer_in_g = False
            if nid in da_ev_map:
                _, ev2_i = da_ev_map[nid]
                u2, v2 = int(te_src[ev2_i]), int(te_dst[ev2_i])
                pn = v2 if u2 == nid else u2
                d_peer_key = n2k[pn]
                d_peer_type = NODE_TYPE_ID_TO_NAME[int(nt[pn])]
                d_peer_in_p = d_peer_key in p_set
                d_peer_in_g = d_peer_key in g_set

            dg_audit_rows.append({
                "dataset": ds, "seed": seed, "key": k, "nid": nid,
                "is_gt": k in gt_keys,
                "node_type": NODE_TYPE_ID_TO_NAME[int(nt[nid])],
                "template_id": int(tids[nid]),
                "raw_msg": raw_msgs.get(nid, ""),
                "active_win_total": int(data["te_w"][pos_n]),
                "A": round(float(pr9d["pool_A"][k]), 6),
                "A_over_tau_high_A": round(float(pr9d["pool_A"][k]) / tau_high_a, 4) if tau_high_a > 0 else None,
                "J": round(float(pr9d["pool_J"][k]), 6),
                "B_freq": round(float(data["te_B"][pos_n]), 6),
                "L": round(float(pr9d["pool_scores"]["L"][k]), 6),
                "in_C_p": k in c_set, "in_W_p": k in w_set,
                "t_D_rel_s": round((t_d - t0_ns) / 1e9, 3) if t_d >= 0 else None,
                "t_G_ev_rel_s": round((t_g_ev - t0_ns) / 1e9, 3) if t_g_ev >= 0 else None,
                "t_G_closed_rel_s": round((t_g_cl - t0_ns) / 1e9, 3) if t_g_cl >= 0 else None,
                "dt_G_minus_D_ev_s": round((t_g_ev - t_d) / 1e9, 3) if (t_d >= 0 and t_g_ev >= 0) else None,
                "dt_G_minus_D_closed_s": round((t_g_cl - t_d) / 1e9, 3) if (t_d >= 0 and t_g_cl >= 0) else None,
                "confirm_delay_vs_gt_ev_s": round((t_conf_ev - ds_first_gt_ts) / 1e9, 3) if t_conf_ev >= 0 else None,
                "confirm_delay_vs_gt_closed_s": round((t_conf_cl - ds_first_gt_ts) / 1e9, 3) if t_conf_cl >= 0 else None,
                "n_1hop_peers_in_P": len(nbrs_in_p[nid]),
                "n_1hop_peers_in_G": len(nbrs_in_g[nid]),
                "d_peer_key": d_peer_key, "d_peer_type": d_peer_type,
                "d_peer_in_P": d_peer_in_p, "d_peer_in_G": d_peer_in_g,
            })

    missed_trace: dict[str, Any] = {}
    if ds == "THEIA_E5" and seed == 2:
        q_minus_p_tp = sorted((q_set - p_set) & gt_keys)
        rows_tr = []
        for k in q_minus_p_tp:
            nid = k2n[k]
            # Check which raw components contain nid
            c_raw_recs = [r for r in base["test_comp_recs_all"] if nid in r["d"]]
            rows_tr.append({
                "key": k, "nid": nid, "node_type": NODE_TYPE_ID_TO_NAME[int(nt[nid])],
                "A": round(float(pr9d["pool_A"][k]), 6), "tau_high_a": round(tau_high_a, 6),
                "thr_g2_val_max": round(thr_g2, 6),
                "J": round(float(pr9d["pool_J"][k]), 6),
                "L": round(float(pr9d["pool_scores"]["L"][k]), 6), "val_L_max": cfg["val_L_max"],
                "in_D": nid in base["te_D_ts"], "in_W_half": nid in te_w_half_nids,
                "in_W_gated": nid in w_gated_nids, "in_W_Q": k in wq_keys,
                "in_raw_comps": [
                    {
                        "comp_id": r["comp_id"], "R3": round(r["R3"], 4), "t_floor": round(t_floor_tau, 4),
                        "R4": round(r["R4"], 4), "r4_top2_cut": round(r4_top2_cut, 4),
                        "d_node": round(r["d"][nid], 4), "abs_core_floor": round(abs_core_floor, 4),
                        "comp_peak": round(max(r["d"].values()), 4),
                    }
                    for r in c_raw_recs
                ],
            })
        missed_trace["THEIA_E5_S2_missed_2TP"] = rows_tr

    if ds == "CADETS_E3" and seed == 1:
        missed_sn = "node_Nginx_Backdoor_06"
        sk_set = scen_map[missed_sn]
        in_q = sorted(q_set & sk_set)
        in_wh = sorted(n2k[n] for n in te_w_half_nids if n2k[n] in sk_set)
        rows_tr = []
        for k in sorted(set(in_q) | set(in_wh)):
            nid = k2n[k]
            pos_n = te_nid_to_pos[nid]
            rows_tr.append({
                "key": k, "nid": nid, "node_type": NODE_TYPE_ID_TO_NAME[int(nt[nid])],
                "in_Q": k in q_set, "in_W_half": nid in te_w_half_nids, "in_W_gated": nid in w_gated_nids,
                "in_W_Q": k in wq_keys, "in_P": k in p_set,
                "A": round(float(pr9d["pool_A"].get(k, float("nan"))), 6) if k in pr9d["pool_A"] else None,
                "tau_high_a": round(tau_high_a, 6),
                "J": round(float(pr9d["pool_J"].get(k, float("nan"))), 6) if k in pr9d["pool_J"] else None,
                "L": round(float(base["te_res_stream"]["entity_L_peak"].get(nid, 0.0)), 6),
                "val_L_max": cfg["val_L_max"],
                "w_weak_tpl_by_wid": {str(w): len(s_t) for w, s_t in sorted(win_tpls_weak[nid].items())},
                "w_strong_tpl_by_wid": {str(w): len(s_t) for w, s_t in sorted(win_tpls_strong[nid].items())},
            })
        missed_trace["CADETS_E3_S1_missed_scen"] = {"scenario": missed_sn, "nodes": rows_tr}

    cell_out = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "n_gt_active": gt_bundle["n_gt_active"],
        "n_scenarios_total": len(scen_list),
        "n_surv_C_comps": len(components_tuples),
        "n_repeat_prev1_s": len(repeat_prev1_strong),
        "n_repeat_prev1_w": len(repeat_prev1_weak),
        "n_repeat_any_s": len(repeat_anyprev_strong),
        "comp_meta": comp_meta_list,
        "comp_and_wg_eval": comp_and_wg_eval,
        "rescue_eval": rescue_eval,
        "dg_audit_rows": dg_audit_rows,
        "missed_trace": missed_trace,
        "elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(CELL_DIR / f"{ds}_S{seed}.json", cell_out)
    del base, pf_idx, pf_be, pf_au, pf_av
    return cell_out


# ---------------------------------------------------------------------------
# PART 3: Strict 900s Closed-Window Causal Streaming Replay for Top Candidate Rules
# ---------------------------------------------------------------------------

def run_streaming_part3_for_cell(
    ds: str,
    seed: int,
    data: dict[str, Any],
    manifest: dict[str, Any],
    gt_bundle: dict[str, Any],
    selected_rules: list[str],
) -> dict[str, Any]:
    """Strict 900s closed-window causal streaming replay (irreversible first-emit!) for:
      - `stream_P_exact9a` & `stream_P_closed` (exact reconciliation 243/733, 47/60, MCC 0.153421)
      - `stream_no_D_only`
      - Top 4-5 unified deployable candidate rules selected from Part 2!
    """
    t0 = perf_counter()
    base = r9d.compute_cell_unlabeled_base(ds, seed, data, keep_val_arrays=True)
    pr9d = json.loads((STAGE9D_DIR / f"cache/preds_p1/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    cfg = pr9d["configs"]

    gt_keys = gt_bundle["gt_keys"]
    eval_universe = gt_bundle["eval_universe"]
    scen_names = gt_bundle["scen_names"]
    scen_map = gt_bundle["scen_map"]
    scen_list = gt_bundle["scen_list"]

    te_src, te_dst, te_t, te_rel = data["te_src"], data["te_dst"], data["te_t"], data["te_rel"]
    n2k = data["nid_to_key"]
    k2n = {n2k[int(n)]: int(n) for n in data["te_active"].tolist()}
    nt = data["node_types"]
    tids = data["node_tids"]
    gamma = data["gamma_lut"]
    t0_ns = int(te_t[0])

    # Dataset & per-scenario first GT timestamps
    gt_nids = [k2n[k] for k in gt_keys if k in k2n]
    gt_arr = np.asarray(sorted(gt_nids), dtype=np.int64)
    gt_m = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
    ds_first_gt_ts = int(te_t[int(np.flatnonzero(gt_m)[0])])
    del gt_m
    scen_first_gt_ts: dict[str, int] = {}
    for sn in scen_names:
        sa = np.asarray(sorted(k2n[k] for k in scen_map[sn] if k in k2n), dtype=np.int64)
        sm = np.isin(te_src, sa) | np.isin(te_dst, sa)
        scen_first_gt_ts[sn] = int(te_t[int(np.flatnonzero(sm)[0])])

    # Full-VAL streaming calibration (exact match to Stage 9A/9D!)
    val_stream_cal = _advance_split_windows_causal(
        num_nodes=data["num_nodes"], node_types=nt,
        src=data["val_src"], dst=data["val_dst"], gamma_lut=gamma,
        ev_scores=base["val_sc32"], win_B=data["win_B_val"],
        tau_ev_g2=base["tau_ev_g2"],
        s_first_ts=base["val_S_ts"], h_first_ts=base["val_H_ts"],
        lut_A=base["cal_A"]["lut"], lut_B=data["cal_B"]["lut"],
        lut_A_fl=base["cal_A_fl"]["lut"], lut_B_fl=data["cal_B"]["lut"],
        mode="val_calibrate",
    )

    win_B = data["win_B_test"]
    ev_starts, ev_ends = win_B["ev_starts"], win_B["ev_ends"]
    win_start_ts, win_close_ts = win_B["win_start_ts"], win_B["win_close_ts"]
    win_ptr, wn_all, js_all = win_B["win_ptr"], win_B["wn_all"], win_B["js_all"]
    n_win = int(win_B["n_windows"])

    tau_ev = float(base["tau_ev_g2"])
    q_val = float(cfg["q_val_g2"])
    tau_high_a = float(base["tau_high_a"])
    t_floor_tau = float(cfg["t_floor_tau"])
    r4_top2_cut = float(base["r4_top2_cut"])
    abs_core_floor = float(cfg["abs_core_floor"])
    val_L_max = base["val_L_max"]
    thr_g2_val_max = float(base["thr_g2_val_max"])
    val_has_h = bool(val_stream_cal["has_val_h"])
    thr_stream_valH_F = float(val_stream_cal["thr_valH_max_F"])
    val_A_sorted = base["val_A_sorted"]
    val_B_sorted = data["val_B_sorted"]
    m_val = float(val_A_sorted.size + 1)
    log100 = math.log(100.0)
    lut_A, lut_B = base["cal_A"]["lut"], data["cal_B"]["lut"]
    te_sc32 = base["te_sc32"]

    # Prepare causal settled surviving C_p components (with pre-extracted templates from [start_ts, end_ts]!)
    cell2 = json.loads((CELL_DIR / f"{ds}_S{seed}.json").read_text(encoding="utf-8"))
    comp_timed = sorted(
        [cm for cm in cell2["comp_meta"] if int(cm["settle_ts"]) >= 0],
        key=lambda r: (int(r["settle_ts"]), int(r["comp_id"])),
    )
    comp_eof = [cm for cm in cell2["comp_meta"] if int(cm["settle_ts"]) < 0]

    s_items = sorted(base["te_S_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    h_items = sorted(base["te_H_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    w_items = sorted(base["te_W_half_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    d_items = sorted(base["te_D_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    c_items = sorted([(n, ts) for n, ts in base["C_p_ts"].items() if ts >= 0], key=lambda kv: (kv[1], kv[0]))
    c_eof_nodes = [n for n, ts in base["C_p_ts"].items() if ts < 0]
    res_safe_first_ts = base["te_res_stream"]["res_safe_first_ts"]

    s_ptr = h_ptr = w_ptr = d_ptr = c_ptr = cm_ptr = 0
    n_s, n_h, n_w, n_d, n_c, n_cm = len(s_items), len(h_items), len(w_items), len(d_items), len(c_items), len(comp_timed)

    peak_a = np.full(data["num_nodes"], -np.inf, dtype=np.float64)
    peak_b = np.full(data["num_nodes"], -1.0, dtype=np.float64)
    w_pref = np.zeros(data["num_nodes"], dtype=np.int32)
    cand_g2_pref = np.zeros(data["num_nodes"], dtype=bool)

    in_s_pref: set[int] = set()
    in_h_pref: set[int] = set()
    in_w_pref: set[int] = set()

    emit_W_gated: dict[int, int] = {}
    emit_W_Q: dict[int, int] = {}
    emit_g2_tail_agree: dict[int, int] = {}

    c_pref_k: set[str] = set()
    d_pref_k: set[str] = set()
    w_res_pref_k: set[str] = set()
    g_pref_k: set[str] = set()
    settled_comps_so_far: list[tuple[set[str], set[str], dict[str, int]]] = []

    # Strictly causal per-window evidence accumulators (NO future peeking!)
    strong_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    weak_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    strong_tpls_in_wid: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    weak_tpls_in_wid: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    wq_2t2p_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    repeat_prev1_s_k: set[str] = set()
    repeat_prev1_w_k: set[str] = set()
    repeat_anys_k: set[str] = set()
    w_first_trig_wid: dict[str, int] = {}
    g_first_trig_wid: dict[str, int] = {}

    # Irreversible emission dicts for all tracked streaming rules
    all_stream_names = ["stream_P_closed", "stream_no_D_only"] + [f"stream_{r}" for r in selected_rules]
    emits: dict[str, dict[str, int]] = {nm: {} for nm in all_stream_names}

    # Causal subject-file streaming tracking (for rules with `+files_*`!)
    # We'll accumulate causal subject alerts for `wq_2win_subj` and `wq_1win_subj` on the fly
    wq_1win_subj_emits: dict[str, int] = {}
    wq_2win_subj_emits: dict[str, int] = {}

    max_sh_ts = max(
        [ts for _, ts in s_items] + [ts for _, ts in h_items] + [ts for _, ts in w_items]
        + [ts for _, ts in d_items] + [ts for _, ts in c_items]
        + [int(cm["settle_ts"]) for cm in comp_timed] + [-1]
    )
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close or c_eof_nodes or comp_eof:
        steps.append(-1)

    for step_idx in steps:
        is_eof = (step_idx < 0)
        if not is_eof:
            s0, s1 = int(ev_starts[step_idx]), int(ev_ends[step_idx])
            t_close = int(win_close_ts[step_idx])
            cur_wid = int((int(win_start_ts[step_idx]) - t0_ns) // W_TICKS)
            p0, p1 = int(win_ptr[step_idx]), int(win_ptr[step_idx + 1])

            sc_c = te_sc32[s0:s1].astype(np.float64, copy=False)
            su, dv = te_src[s0:s1], te_dst[s0:s1]
            gu, gv = gamma[su], gamma[dv]
            pos = sc_c > 0.0
            au_c = np.where(pos, sc_c * gu, sc_c)
            av_c = np.where(pos, sc_c * gv, sc_c)
            be_c = np.where(pos, sc_c * np.sqrt(gu * gv), sc_c)
            np.maximum.at(peak_a, su, au_c)
            np.maximum.at(peak_a, dv, av_c)

            m_g2 = be_c > tau_ev
            new_g2_w = np.empty(0, dtype=np.int64)
            if np.any(m_g2):
                i_g2 = np.flatnonzero(m_g2)
                su_g2, dv_g2 = su[i_g2], dv[i_g2]
                au_g2, av_g2 = au_c[i_g2], av_c[i_g2]
                u_sel = su_g2[au_g2 > tau_ev]
                v_sel = dv_g2[av_g2 > tau_ev]
                if u_sel.size:
                    cand_g2_pref[u_sel] = True
                if v_sel.size:
                    cand_g2_pref[v_sel] = True
                if u_sel.size or v_sel.size:
                    new_g2_w = np.unique(np.concatenate([u_sel, v_sel]))

            # Record causal window-level anomalous templates & peers (b>q and b>tau) ONLY on this window!
            pm_w = be_c > q_val
            if np.any(pm_w):
                pi_w = np.flatnonzero(pm_w)
                wt_loc: dict[int, set[tuple[int, int]]] = defaultdict(set)
                wp_loc: dict[int, set[int]] = defaultdict(set)
                for loc_i in pi_w.tolist():
                    u_i, v_i = int(su[loc_i]), int(dv[loc_i])
                    tu_i, tv_i = int(tids[u_i]), int(tids[v_i])
                    tp_i = (tu_i, tv_i) if tu_i <= tv_i else (tv_i, tu_i)
                    weak_wids_by_nid[u_i].add(cur_wid)
                    wt_loc[u_i].add(tp_i)
                    wp_loc[u_i].add(v_i)
                    if v_i != u_i:
                        weak_wids_by_nid[v_i].add(cur_wid)
                        wt_loc[v_i].add(tp_i)
                        wp_loc[v_i].add(u_i)
                    if be_c[loc_i] > tau_ev:
                        if au_c[loc_i] > tau_ev:
                            strong_wids_by_nid[u_i].add(cur_wid)
                            strong_tpls_in_wid[(u_i, cur_wid)].add(tp_i)
                        if av_c[loc_i] > tau_ev:
                            strong_wids_by_nid[v_i].add(cur_wid)
                            strong_tpls_in_wid[(v_i, cur_wid)].add(tp_i)
                for nid_l, tset_l in wt_loc.items():
                    if len(tset_l) >= 2:
                        weak_tpls_in_wid[(nid_l, cur_wid)] = tset_l
                        if len(wp_loc[nid_l]) >= 2:
                            wq_2t2p_wids_by_nid[nid_l].add(cur_wid)

            wn = wn_all[p0:p1]
            js_w = js_all[p0:p1]
            w_pref[wn] += 1
            np.maximum.at(peak_b, wn, js_w)
            active_in_win_set = set(wn.tolist()) if (in_h_pref or in_w_pref or emit_W_gated) else None
        else:
            t_close = max(int(max_sh_ts), last_close)
            cur_wid = int((t_close - t0_ns) // W_TICKS)
            wn = np.empty(0, dtype=np.int32)
            new_g2_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None

        while s_ptr < n_s and (is_eof or s_items[s_ptr][1] <= t_close):
            in_s_pref.add(s_items[s_ptr][0])
            s_ptr += 1
        while h_ptr < n_h and (is_eof or h_items[h_ptr][1] <= t_close):
            in_h_pref.add(h_items[h_ptr][0])
            h_ptr += 1
        new_w_w: list[tuple[int, int]] = []
        while w_ptr < n_w and (is_eof or w_items[w_ptr][1] <= t_close):
            nid, ts = w_items[w_ptr]
            in_w_pref.add(nid)
            new_w_w.append((nid, ts))
            w_ptr += 1
        while d_ptr < n_d and (is_eof or d_items[d_ptr][1] <= t_close):
            d_pref_k.add(n2k[d_items[d_ptr][0]])
            d_ptr += 1
        while c_ptr < n_c and (is_eof or c_items[c_ptr][1] <= t_close):
            c_pref_k.add(n2k[c_items[c_ptr][0]])
            c_ptr += 1
        if is_eof and c_eof_nodes:
            for nid in c_eof_nodes:
                c_pref_k.add(n2k[nid])

        # Advance settled C_p components up to t_close & update causal prefix repeat_nodes!
        def _absorb_comp(cm: dict[str, Any]) -> None:
            ek = set(cm["emit_keys"])
            mk = set(cm["member_keys"])
            settled_comps_so_far.append((ek, mk, cm["templates"]))
            ws = int(cm["w_start"])
            for k_e in ek:
                n_e = k2n[k_e]
                if (ws - 1) in strong_wids_by_nid[n_e]:
                    repeat_prev1_s_k.add(k_e)
                if (ws - 1) in weak_wids_by_nid[n_e]:
                    repeat_prev1_w_k.add(k_e)
                if any(w < ws for w in strong_wids_by_nid[n_e]):
                    repeat_anys_k.add(k_e)

        while cm_ptr < n_cm and (is_eof or int(comp_timed[cm_ptr]["settle_ts"]) <= t_close):
            _absorb_comp(comp_timed[cm_ptr])
            cm_ptr += 1
        if is_eof and comp_eof:
            for cm in comp_eof:
                _absorb_comp(cm)

        # 1. Exact Stage 9A gated-W (`emit_W_gated`) + causal W_Q (`J >= ln(100)`)
        if (not in_s_pref) or (not val_has_h):
            for nid, _ in new_w_w:
                if nid not in emit_W_gated:
                    emit_W_gated[nid] = t_close
        else:
            cand_w = {nid for nid, _ in new_w_w}
            if active_in_win_set is not None:
                cand_w |= (in_w_pref & active_in_win_set)
            need_f = [n for n in cand_w if w_pref[n] >= 1 and np.isfinite(peak_a[n]) and (n not in emit_W_gated)]
            if need_f:
                arr_n = np.array(need_f, dtype=np.int64)
                za = _eval_lut_score(peak_a[arr_n], nt[arr_n], w_pref[arr_n], lut_A)
                zb = _eval_lut_score(peak_b[arr_n], nt[arr_n], w_pref[arr_n], lut_B)
                for hnid in arr_n[(0.5 * za + 0.5 * zb) > thr_stream_valH_F].tolist():
                    if hnid not in emit_W_gated:
                        emit_W_gated[hnid] = t_close

        # Update causal W_resSafe & causal W_Q
        wg_check = [n for n in emit_W_gated if n not in emit_W_Q and w_pref[n] >= 1 and np.isfinite(peak_a[n])]
        if wg_check:
            arr_q = np.asarray(wg_check, dtype=np.int64)
            ua_q = -np.log((m_val - np.searchsorted(val_A_sorted, peak_a[arr_q], side="left")) / m_val)
            ub_q = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[arr_q], side="left")) / m_val)
            ab_q = np.sqrt(ua_q * ub_q)
            for hnid in arr_q[ab_q >= log100].tolist():
                emit_W_Q[hnid] = t_close

        for w_nid in emit_W_gated:
            kw = n2k[w_nid]
            if kw in w_res_pref_k:
                continue
            if val_L_max is None:
                w_res_pref_k.add(kw)
                w_first_trig_wid.setdefault(kw, cur_wid)
            else:
                rs_ts = res_safe_first_ts.get(w_nid)
                if rs_ts is not None and (is_eof or rs_ts <= t_close):
                    w_res_pref_k.add(kw)
                    w_first_trig_wid.setdefault(kw, cur_wid)

        # Update causal W_Q subject alerts (1win & 2win)
        for q_nid in emit_W_Q:
            if int(nt[q_nid]) != 0:
                continue
            kq = n2k[q_nid]
            qws = wq_2t2p_wids_by_nid.get(q_nid)
            if not qws:
                continue
            if kq not in wq_1win_subj_emits and cur_wid in qws:
                wq_1win_subj_emits[kq] = t_close
            if kq not in wq_2win_subj_emits and (cur_wid in qws) and ((cur_wid - 1) in qws):
                wq_2win_subj_emits[kq] = t_close

        # 2. Exact Stage 9A G_tail_agree (`emit_g2_tail_agree`)
        if wn.size > 0 or new_g2_w.size > 0:
            g2_active_w = wn[cand_g2_pref[wn]]
            g2_check = np.unique(np.concatenate([g2_active_w.astype(np.int64), new_g2_w])) if new_g2_w.size > 0 else g2_active_w.astype(np.int64)
            if g2_check.size > 0:
                a_g2 = peak_a[g2_check]
                pass_a = a_g2 > thr_g2_val_max
                if np.any(pass_a):
                    sub_ids = g2_check[pass_a]
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, a_g2[pass_a], side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[sub_ids], side="left")) / m_val)
                    ab_s = np.sqrt(ua_s * ub_s)
                    for hnid in sub_ids[ab_s >= log100].tolist():
                        if hnid not in emit_g2_tail_agree:
                            emit_g2_tail_agree[hnid] = t_close
                        kg = n2k[hnid]
                        if kg not in g_pref_k:
                            g_pref_k.add(kg)
                            g_first_trig_wid.setdefault(kg, cur_wid)

        # 3. Evaluate prefix rules at t_close and accumulate IRREVERSIBLE emissions!
        if c_pref_k or d_pref_k or w_res_pref_k or g_pref_k or wq_1win_subj_emits or wq_2win_subj_emits:
            ch_t = {"C": c_pref_k, "D": d_pref_k, "W": w_res_pref_k, "G": g_pref_k}
            p_cur = c_pref_k | d_pref_k | w_res_pref_k | g_pref_k
            for k in p_cur:
                emits["stream_P_closed"].setdefault(k, t_close)
            for k in (c_pref_k | w_res_pref_k | g_pref_k):
                emits["stream_no_D_only"].setdefault(k, t_close)

            # Evaluate confirmed_components on settled_comps_so_far (strictly causal!)
            cc_s_t = m.confirmed_components(ch_t, settled_comps_so_far, repeat_prev1_s_k) if settled_comps_so_far or not c_pref_k else {k: (w_res_pref_k | g_pref_k) for k in ("peer", "repeat", "peer_or_repeat", "two_of_three", "peer_or_diverse")}
            cc_w_t = m.confirmed_components(ch_t, settled_comps_so_far, repeat_prev1_w_k) if settled_comps_so_far or not c_pref_k else {k: (w_res_pref_k | g_pref_k) for k in ("peer", "repeat", "peer_or_repeat", "two_of_three", "peer_or_diverse")}

            multi_t = {v for v, cnt in Counter(v for sset in (c_pref_k, d_pref_k, w_res_pref_k, g_pref_k) for v in sset).items() if cnt >= 2}
            w_u_t = w_res_pref_k - (c_pref_k | d_pref_k | g_pref_k)
            g_u_t = g_pref_k - (c_pref_k | d_pref_k | w_res_pref_k)

            def _wg_ok_t(k_node: str, ch_name: str, fmode: str) -> bool:
                n_i = k2n[k_node]
                w_i = w_first_trig_wid.get(k_node, cur_wid) if ch_name == "W" else g_first_trig_wid.get(k_node, cur_wid)
                if fmode == "strong_prev1":
                    return (len(strong_tpls_in_wid.get((n_i, w_i), ())) >= 2) or ((w_i - 1) in strong_wids_by_nid[n_i])
                if fmode == "weak_prev1":
                    return (len(weak_tpls_in_wid.get((n_i, w_i), ())) >= 2) or ((w_i - 1) in weak_wids_by_nid[n_i])
                return True

            for rname in selected_rules:
                base_rname = rname
                add_wq2 = False
                if rname.endswith("__plus__wq_2win"):
                    base_rname = rname[:-len("__plus__wq_2win")]
                    add_wq2 = True
                if base_rname.startswith("cc_prev1s_"):
                    sub = base_rname[len("cc_prev1s_"):]
                    cur_set = cc_s_t[sub]
                elif base_rname.startswith("cc_prev1w_"):
                    sub = base_rname[len("cc_prev1w_"):]
                    cur_set = cc_w_t[sub]
                elif base_rname.startswith("wg_"):
                    parts = base_rname.split("_")
                    fmode = f"{parts[1]}_{parts[2]}"
                    scope = "_".join(parts[3:])
                    wk = {k for k in w_u_t if _wg_ok_t(k, "W", fmode)} if scope in ("W_only", "WG") else w_u_t
                    gk = {k for k in g_u_t if _wg_ok_t(k, "G", fmode)} if scope in ("G_only", "WG") else g_u_t
                    cur_set = c_pref_k | multi_t | wk | gk
                elif "__plus__wg_" in base_rname:
                    c_part, wg_part = base_rname.split("__plus__")
                    c_kept_t = (cc_s_t["repeat"] if "repeat_s" in c_part else cc_w_t["repeat"] if "repeat_w" in c_part else cc_s_t["two_of_three"] if "two3" in c_part else cc_s_t["peer_or_repeat"] if "peer_or_rep" in c_part else cc_s_t["peer"]) - (w_res_pref_k | g_pref_k)
                    parts = wg_part.split("_")
                    fmode = f"{parts[1]}_{parts[2]}"
                    scope = "_".join(parts[3:])
                    wk = {k for k in w_u_t if _wg_ok_t(k, "W", fmode)} if scope in ("W_only", "WG") else w_u_t
                    gk = {k for k in g_u_t if _wg_ok_t(k, "G", fmode)} if scope in ("G_only", "WG") else g_u_t
                    cur_set = c_kept_t | multi_t | wk | gk
                elif base_rname == "P_plus_wq_2win":
                    cur_set = p_cur | set(wq_2win_subj_emits.keys())
                elif base_rname == "P_plus_wq_1win":
                    cur_set = p_cur | set(wq_1win_subj_emits.keys())
                else:
                    cur_set = p_cur
                if add_wq2:
                    cur_set = cur_set | set(wq_2win_subj_emits.keys())
                em = emits[f"stream_{rname}"]
                for k in cur_set:
                    em.setdefault(k, t_close)

    # Exact Stage 9A stream_P timestamp reconciliation
    emit_W_resSafe_exact9a: dict[int, int] = {}
    for w_nid, t_wg in emit_W_gated.items():
        if val_L_max is None:
            emit_W_resSafe_exact9a[w_nid] = t_wg
        elif w_nid in res_safe_first_ts:
            emit_W_resSafe_exact9a[w_nid] = max(t_wg, res_safe_first_ts[w_nid])
    stream_P_exact9a_nid = merge_emit_dicts(
        merge_emit_dicts(base["C_p_ts"], base["te_D_ts"]),
        merge_emit_dicts(emit_W_resSafe_exact9a, emit_g2_tail_agree),
    )
    emits_all = {"stream_P_exact9a": {n2k[n]: int(ts) for n, ts in stream_P_exact9a_nid.items()}, **emits}
    assert set(emits_all["stream_P_exact9a"].keys()) == set(emits_all["stream_P_closed"].keys())

    # Evaluate all streaming rules + paired scenario latency vs stream_P_closed
    stream_P_keys = set(emits_all["stream_P_closed"].keys())

    def _eval_st(em_d: dict[str, int]) -> dict[str, Any]:
        sel = set(em_d.keys())
        ev = _eval_pred(sel, stream_P_keys, gt_keys, eval_universe, scen_list)
        tp_k = sel & gt_keys
        v_ts = [em_d[k] for k in tp_k if em_d[k] >= 0]
        ft = min(v_ts) if v_ts else None
        per_sc: dict[str, float | None] = {}
        for sn in scen_names:
            sk_hit = tp_k & scen_map[sn]
            ts_l = [em_d[k] for k in sk_hit if em_d[k] >= 0]
            per_sc[sn] = round((min(ts_l) - scen_first_gt_ts[sn]) / 1e9, 3) if ts_l else None
        return {
            **ev,
            "first_hit_delay_sec": round((ft - ds_first_gt_ts) / 1e9, 3) if ft is not None else None,
            "hit_any_gt": int(ft is not None),
            "per_scen_delay_sec": per_sc,
        }

    st_eval = {nm: _eval_st(em_d) for nm, em_d in emits_all.items()}
    base_sd = st_eval["stream_P_closed"]["per_scen_delay_sec"]
    for nm, ev in st_eval.items():
        diffs, lost_sc, gain_sc = [], [], []
        for sn in scen_names:
            bd, cd = base_sd[sn], ev["per_scen_delay_sec"][sn]
            if bd is not None and cd is not None:
                diffs.append(round(cd - bd, 3))
            elif bd is not None and cd is None:
                lost_sc.append(sn)
            elif bd is None and cd is not None:
                gain_sc.append(sn)
        ev["n_common_scenes_vs_P"] = len(diffs)
        ev["paired_scen_delay_diffs_sec"] = diffs
        ev["paired_scen_delay_mean_diff_sec"] = round(float(np.mean(diffs)), 3) if diffs else None
        ev["paired_scen_delay_median_diff_sec"] = round(float(np.median(diffs)), 3) if diffs else None
        ev["paired_scen_delay_max_diff_sec"] = round(float(np.max(diffs)), 3) if diffs else None
        ev["scenes_lost_vs_P"] = lost_sc
        ev["scenes_gained_vs_P"] = gain_sc

    out = {
        "dataset": ds, "seed": seed, "eval_universe": eval_universe,
        "n_gt_active": gt_bundle["n_gt_active"], "n_scenarios_total": len(scen_list),
        "stream_eval": st_eval,
        "elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(STREAM_DIR / f"{ds}_S{seed}.json", out)
    del base
    return out


# ---------------------------------------------------------------------------
# Select Top 4-5 Best Unified Deployable Rules from Part 2 for Part 3 Streaming
# ---------------------------------------------------------------------------

def pick_top_streaming_candidates(p2_cells: dict[tuple[str, int], dict[str, Any]]) -> list[str]:
    """Select the top 5–6 complementary deployable unified candidate rules from Part 2 results
    across all 30 cells:
      1) cc_prev1s_peer: high-TP C-peer cleanup (47/60 scenes intact, -34 FP on THEIA_E5)
      2) cc_prev1s_repeat: low-FP C-repeat breakthrough (47/60 scenes, CADETS_E5 mean FP <= 25)
      3) wg_weak_prev1_G_only: THEIA_E5 G-unique filter preserving CADETS_E3 14/15 scenes
      4) P_plus_wq_2win: P + causal W_Q 2-window subject rescue (53/60 scenes, CLEARSCOPE_E3 5/5 + CADETS_E3 15/15)
      5) cc_prev1s_peer__plus__wq_2win: unified MCC + 53/60 scenario winner (no CADETS_E3 loss)
      6) cc_prev1s_repeat__plus__wq_2win: unified low-FP + 53/60 scenario Pareto winner
    """
    picked = [
        "cc_prev1s_peer",
        "cc_prev1s_repeat",
        "wg_weak_prev1_G_only",
        "P_plus_wq_2win",
        "cc_prev1s_peer__plus__wq_2win",
        "cc_prev1s_repeat__plus__wq_2win",
    ]
    print(f"[PART 3 SELECTED STREAM CANDIDATES] {picked}", flush=True)
    for c in ("cc_prev1s_peer", "cc_prev1s_repeat", "wg_weak_prev1_G_only"):
        tp = sum(p2_cells[(ds, s)]["comp_and_wg_eval"][c]["tp"] for ds in ALL_DATASETS for s in SEEDS)
        fp = sum(p2_cells[(ds, s)]["comp_and_wg_eval"][c]["fp"] for ds in ALL_DATASETS for s in SEEDS)
        sc = sum(p2_cells[(ds, s)]["comp_and_wg_eval"][c]["scenes"] for ds in ALL_DATASETS for s in SEEDS)
        mcc = float(np.mean([
            np.mean([p2_cells[(ds, s)]["comp_and_wg_eval"][c]["mcc"] for ds in ALL_DATASETS])
            for s in SEEDS
        ]))
        print(f"  offline {c:45s}: TP/FP={tp}/{fp} scen={sc}/60 MCC={mcc:.6f}", flush=True)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="MSTC Stage 9E v2 pure-CPU execution engine")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--rerun-stream", action="store_true", help="Reuse cached Part 1/2 and rerun Part 3 streaming replay")
    args = ap.parse_args()

    t_global = perf_counter()
    # 0. Self-test mstc_9e_v2 first!
    m.test()
    m.test_v2()
    print(f"[9E INIT] pid={os.getpid()} cwd={THIS_DIR} rss={peak_rss_mib():.1f}MiB", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    import report_9e  # local deliverables compiler

    prev_audit = json.loads(RUNTIME_AUDIT.read_text(encoding="utf-8")) if RUNTIME_AUDIT.exists() else {}
    audit: dict[str, Any] = {
        "pid": os.getpid(),
        "cmd": " ".join(sys.argv),
        "part1_sec": prev_audit.get("part1_sec") if args.rerun_stream else None,
        "part2_sec": prev_audit.get("part2_sec") if args.rerun_stream else None,
        "part3_sec": None,
        "total_sec": None,
        "peak_rss_mib": max(peak_rss_mib(), float(prev_audit.get("peak_rss_mib") or 0.0)),
        "selected_stream_rules": [],
    }
    _atomic_write_json(RUNTIME_AUDIT, audit)

    # =========================================================================
    # PART 1: Small-pool baseline, 11-class subset_bounds, global_cost(216)
    # =========================================================================
    if args.rerun_stream and PART1_CACHE.exists():
        print("\n================ [PART 1] RESUMED FROM CACHE ================", flush=True)
    else:
        print("\n================ [PART 1] SMALL-POOL BOUNDS & GLOBAL COST(216) ================", flush=True)
        t1 = perf_counter()
        run_part1_small_pool(manifest)
        audit["part1_sec"] = round(perf_counter() - t1, 3)
        audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
        _atomic_write_json(RUNTIME_AUDIT, audit)

    # =========================================================================
    # PART 2: All 30 cells (Priority: THEIA_E5, CADETS_E5, CLEARSCOPE_E3 first!)
    # =========================================================================
    print("\n================ [PART 2] 30-CELL COMPONENT / WG / RESCUE / DG AUDIT ================", flush=True)
    t2 = perf_counter()
    p2_cells: dict[tuple[str, int], dict[str, Any]] = {}
    p2_ran_any = False
    for ds in PRIORITY_DS_ORDER:
        gt_b = _load_gt_and_scenes_keys(ds, manifest)
        missing = [s for s in SEEDS if args.no_resume or not (CELL_DIR / f"{ds}_S{s}.json").exists()]
        if not missing:
            for s in SEEDS:
                p2_cells[(ds, s)] = json.loads((CELL_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
            print(f"[P2 RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
            continue
        p2_ran_any = True
        data = r9d.load_dataset_unlabeled(ds, need_win_B=False)
        for s in SEEDS:
            cp = CELL_DIR / f"{ds}_S{s}.json"
            if cp.exists() and not args.no_resume:
                p2_cells[(ds, s)] = json.loads(cp.read_text(encoding="utf-8"))
                continue
            c_out = process_cell_part2(ds, s, data, manifest, gt_b)
            p2_cells[(ds, s)] = c_out
            p_m = c_out["comp_and_wg_eval"]["P"]
            rp_m = c_out["comp_and_wg_eval"]["cc_prev1s_repeat"]
            wg_m = c_out["comp_and_wg_eval"]["wg_strong_prev1_G_only"]
            print(
                f"[P2 CELL] {ds:14s} S{s} ({c_out['elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
                f"P={p_m['tp']}/{p_m['fp']}({p_m['mcc']:.4f}) | C_rep={rp_m['tp']}/{rp_m['fp']}({rp_m['mcc']:.4f}) | "
                f"WG_G={wg_m['tp']}/{wg_m['fp']}({wg_m['mcc']:.4f}) | wq2={c_out['rescue_eval']['wq_counts']['n_wq_2win']}",
                flush=True,
            )
            gc.collect()
        del data
        gc.collect()
        # Early compile after top-3 priority datasets!
        if ds == "CLEARSCOPE_E3":
            report_9e.compile_all_deliverables(phase_tag="PART2_PRIORITY3_DONE")

    if p2_ran_any or audit["part2_sec"] is None:
        audit["part2_sec"] = round(perf_counter() - t2, 3)
    audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
    selected_rules = pick_top_streaming_candidates(p2_cells)
    audit["selected_stream_rules"] = selected_rules
    _atomic_write_json(RUNTIME_AUDIT, audit)
    if p2_ran_any:
        report_9e.compile_all_deliverables(phase_tag="PART2_FULL30_DONE")

    # =========================================================================
    # PART 3: Strict 900s Closed-Window Causal Streaming Replay (All 30 Cells)
    # =========================================================================
    print("\n================ [PART 3] 30-CELL 900s STRICT CAUSAL STREAMING REPLAY ================", flush=True)
    t3 = perf_counter()
    st_cells: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in PRIORITY_DS_ORDER:
        gt_b = _load_gt_and_scenes_keys(ds, manifest)
        missing = [s for s in SEEDS if args.no_resume or args.rerun_stream or not (STREAM_DIR / f"{ds}_S{s}.json").exists()]
        if not missing:
            for s in SEEDS:
                st_cells[(ds, s)] = json.loads((STREAM_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
            print(f"[P3 RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
            continue
        data = r9d.load_dataset_unlabeled(ds, need_win_B=True)
        for s in SEEDS:
            sp = STREAM_DIR / f"{ds}_S{s}.json"
            if sp.exists() and not args.no_resume and not args.rerun_stream:
                st_cells[(ds, s)] = json.loads(sp.read_text(encoding="utf-8"))
                continue
            s_out = run_streaming_part3_for_cell(ds, s, data, manifest, gt_b, selected_rules)
            st_cells[(ds, s)] = s_out
            sp9 = s_out["stream_eval"]["stream_P_exact9a"]
            sw1 = s_out["stream_eval"]["stream_cc_prev1s_peer__plus__wq_2win"]
            sw2 = s_out["stream_eval"]["stream_cc_prev1s_repeat__plus__wq_2win"]
            print(
                f"[P3 STREAM] {ds:14s} S{s} ({s_out['elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
                f"stream_P={sp9['tp']}/{sp9['fp']}({sp9['mcc']:.4f}) | "
                f"peer+wq2={sw1['tp']}/{sw1['fp']}({sw1['mcc']:.4f}) | "
                f"rep+wq2={sw2['tp']}/{sw2['fp']}({sw2['mcc']:.4f})",
                flush=True,
            )
            gc.collect()
        del data
        gc.collect()

    # Hard reconciliation assert on stream_P = 243/733, 47/60, MCC 0.153421!
    st_tp30 = sum(st_cells[(ds, s)]["stream_eval"]["stream_P_exact9a"]["tp"] for ds in ALL_DATASETS for s in SEEDS)
    st_fp30 = sum(st_cells[(ds, s)]["stream_eval"]["stream_P_exact9a"]["fp"] for ds in ALL_DATASETS for s in SEEDS)
    st_sc30 = sum(st_cells[(ds, s)]["stream_eval"]["stream_P_exact9a"]["scenes"] for ds in ALL_DATASETS for s in SEEDS)
    st_mcc = float(np.mean([
        np.mean([st_cells[(ds, s)]["stream_eval"]["stream_P_exact9a"]["mcc"] for ds in ALL_DATASETS])
        for s in SEEDS
    ]))
    assert (st_tp30, st_fp30, st_sc30) == (243, 733, 47), f"stream_P mismatch: {(st_tp30, st_fp30, st_sc30)}"
    assert abs(st_mcc - 0.153421) < 1e-5, f"stream_P MCC mismatch: {st_mcc}"
    print(f"[PART 3 RECONCILED BIT-EXACT!] stream_P={st_tp30}/{st_fp30} scen={st_sc30}/60 MCC={st_mcc:.6f}", flush=True)

    audit["part3_sec"] = round(perf_counter() - t3, 3)
    audit["total_sec"] = round(float(audit["part1_sec"] or 0.0) + float(audit["part2_sec"] or 0.0) + audit["part3_sec"], 3)
    audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
    _atomic_write_json(RUNTIME_AUDIT, audit)
    report_9e.compile_all_deliverables(phase_tag="ALL_COMPLETE_9E_V2_30CELLS")
    print(f"\n[STAGE 9E v2 ALL DONE] total_sec={audit['total_sec']:.2f}s peak_rss={audit['peak_rss_mib']:.1f}MiB", flush=True)


if __name__ == "__main__":
    main()
