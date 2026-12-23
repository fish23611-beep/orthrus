#!/usr/bin/env python3
"""Phase 2B · Stage 6B — Full 30-cell (6 datasets x 5 seeds) joint CPU-only replay.

Executes:
- Synthetic self-test verification (abort on any failure)
- Section 1: H0, A, R2, R3, R4, R4_log online fixed-threshold evaluation + VAL calibration audit +
             post-hoc ranking (R0/R2/R3/R4/R4_log: Top-1, Top-3, FP<=0/5/9/20/50) + R3 vs R4/R4_log diff
- Section 2: Single-pass joint D (D_H0, D_A) + W (W_raw, W_max 1.00/1.05, W_joint, W_joint2) replay,
             exact first-alert-ts merging for all requested combinations, net increments & overlaps,
             Seed 0 cross-checks against Stage 6A weak_temporal_probe.csv, CLEARSCOPE_E3 40-file dissection
- Section 3: E_gap single-variable breakpoint audit on all 30 cells + G11_reset native C replay ONLY on
             threshold-changed cells (evaluating H0, A, R3, R4, R4_log paired vs E0, no D/W)

Outputs in experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/:
- results_30.csv
- ranking_posthoc.csv
- candidate_and_alert_delta.csv
- calibration.csv
- stage6b_details.json
- cache_egap/<DS>_seed<S>.json
"""
from __future__ import annotations

import csv
import gc
import gzip
import json
import math
import os
import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

from mstc.causal_co_anomaly import (
    CausalStreamingCoAnomalyDetector,
    make_default_phase2b_detector,
)
from mstc.tc6_protocol import ID_TO_REL10, NODE_TYPE_ID_TO_NAME, unescape_tsv_field

from stage6b_core import (
    ONLINE_COMP_RANKERS,
    RANKERS,
    W_TICKS,
    WIN1H_TICKS,
    calibrate_val_A_and_B,
    compute_component_scores,
    compute_metrics,
    detect_egap_breakpoint,
    run_joint_D_and_W_stream,
    run_synthetic_self_tests,
)

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6A_ROOT = ROOT / "phase2b_tc6_6a_fast/20261220_stage6a_fast_v1"
OUT_DIR = ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)
POSTHOC_BUDGETS = (0, 5, 9, 20, 50)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def build_gamma_lut(
    node_types: np.ndarray,
    node_tids: np.ndarray,
    train_tpl_counts: dict[int, int],
    beta: float = 1.0,
) -> np.ndarray:
    num_nodes = int(node_types.size)
    max_tid = int(node_tids.max()) + 1 if node_tids.size > 0 else 1
    tpl_cnt_lut = np.zeros(max_tid, dtype=np.int64)
    for k, v in train_tpl_counts.items():
        ki = int(k)
        if 0 <= ki < max_tid:
            tpl_cnt_lut[ki] = int(v)
    node_c_tr = tpl_cnt_lut[node_tids]
    is_passive = (node_types == 1) | (node_types == 2)
    gamma = np.ones(num_nodes, dtype=np.float64)
    passive_seen = is_passive & (node_c_tr > 0)
    if np.any(passive_seen):
        gamma[passive_seen] = 1.0 / (1.0 + beta * np.log1p(node_c_tr[passive_seen].astype(np.float64)))
    return gamma


def load_chunked_scores(scores_dir: Path) -> np.ndarray:
    mf = json.loads((scores_dir / "scores_manifest.json").read_text(encoding="utf-8"))
    n_ev = int(mf["num_events"])
    out = np.empty(n_ev, dtype=np.float32)
    for ch in mf["chunks"]:
        with np.load(scores_dir / ch["file"]) as z:
            out[int(ch["start"]) : int(ch["end"])] = z["loss_type"]
    return out


def load_nodes_meta_subset(meta_tsv_gz: Path, target_nids: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not target_nids:
        return out
    with gzip.open(meta_tsv_gz, "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            if nid in target_nids:
                out[nid] = {
                    "type_name": NODE_TYPE_ID_TO_NAME[int(parts[1])],
                    "uuid": parts[2],
                    "raw_msg": unescape_tsv_field(parts[3]),
                }
    return out


def compute_dup_index(t: np.ndarray, src: np.ndarray, dst: np.ndarray, rel: np.ndarray, idx: int) -> int:
    ti = int(t[idx])
    si = int(src[idx])
    di = int(dst[idx])
    ri = int(rel[idx])
    lo = int(np.searchsorted(t, ti, side="left"))
    dup = 0
    for j in range(lo, idx):
        if int(src[j]) == si and int(dst[j]) == di and int(rel[j]) == ri:
            dup += 1
    return dup


def format_stable_key(
    split: str,
    idx: int,
    t: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    meta_map: dict[int, dict[str, Any]],
) -> str:
    u = int(src[idx])
    v = int(dst[idx])
    r = int(rel[idx])
    ti = int(t[idx])
    dup = compute_dup_index(t, src, dst, rel, idx)
    mu = meta_map.get(u, {"type_name": "?", "uuid": "?"})
    mv = meta_map.get(v, {"type_name": "?", "uuid": "?"})
    return f"{split}|{ti}|{mu['type_name']}:{mu['uuid']}->{mv['type_name']}:{mv['uuid']}|{ID_TO_REL10[r]}|dup={dup}"


def make_g11_detector() -> CausalStreamingCoAnomalyDetector:
    return CausalStreamingCoAnomalyDetector(
        beta=1.0,
        window_seconds=900.0,
        max_component_span_sec=900.0,
        hub_train_count_threshold=1000,
        hub_degree_threshold=200,
        bridge_max_deg=5,
        bridge_subject_or_unseen_only=True,
        enable_causal_bridge=True,
        min_unique_edges=2,
        min_active_nodes=3,
        energy_top_m=2,
        energy_eta=0.25,
        energy_c_max=10,
        peak_anchor_alpha=1.05,
        time_scale=1_000_000_000,
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=True,
        guard_cn_bridge_recheck_at_merge=True,
    )


def comp_alerts_from_subgraphs(
    subgraphs: list[dict[str, Any]],
    score_key: str,
    threshold: float,
) -> tuple[dict[int, int], dict[int, float], int]:
    """Return (node_first_ts, node_settlement_delay_sec, n_alert_sg) for subgraphs with score > threshold."""
    first_ts: dict[int, int] = {}
    settle_delay: dict[int, float] = {}
    n_al = 0
    for sg in subgraphs:
        sc = compute_component_scores(sg)[score_key]
        if sc > threshold:
            n_al += 1
            sts = int(sg["settle_ts"]) if sg.get("settle_ts") is not None else -1
            sdel = float(sg.get("settlement_delay_sec", float("nan")))
            for w in sg["active_nodes"]:
                wi = int(w)
                if sts >= 0:
                    prev = first_ts.get(wi)
                    if prev is None or sts < prev:
                        first_ts[wi] = sts
                        settle_delay[wi] = sdel
                else:
                    if wi not in first_ts:
                        first_ts[wi] = -1
                        settle_delay[wi] = float("nan")
    return first_ts, settle_delay, n_al


def merge_alert_channels(
    channels: list[tuple[str, dict[int, int], dict[int, float] | None]],
) -> tuple[dict[int, int], dict[int, str], dict[int, float]]:
    """Merge multiple (source_name, first_ts_dict, optional_settle_delay_dict) taking earliest alert ts."""
    merged_ts: dict[int, int] = {}
    merged_src: dict[int, str] = {}
    merged_sdel: dict[int, float] = {}
    for src_name, ts_map, sdel_map in channels:
        for w, ts in ts_map.items():
            sdel = float(sdel_map[w]) if (sdel_map is not None and w in sdel_map) else 0.0
            prev = merged_ts.get(w)
            if prev is None:
                merged_ts[w] = ts
                merged_src[w] = src_name
                merged_sdel[w] = sdel
            elif ts >= 0 and (prev < 0 or ts < prev):
                merged_ts[w] = ts
                merged_src[w] = src_name
                merged_sdel[w] = sdel
            elif ts == prev and src_name not in merged_src[w].split("+"):
                merged_src[w] = merged_src[w] + "+" + src_name
                if sdel < merged_sdel[w]:
                    merged_sdel[w] = sdel
    return merged_ts, merged_src, merged_sdel


def evaluate_alert_dict(
    *,
    first_ts: dict[int, int],
    first_src: dict[int, str],
    settle_delay_map: dict[int, float],
    gt_nids: set[int],
    scen_sets: dict[str, set[int]],
    eval_universe: int,
    n_gt_active: int,
    h0_tp_set: set[int],
    h0_fp_count: int,
    h0_mcc: float,
    h0_scen_detected: set[str],
    h0_first_tp_ts: int | None,
    dataset_first_gt_ts: int,
) -> dict[str, Any]:
    al_nodes = set(first_ts.keys())
    tp_set = al_nodes & gt_nids
    fp_set = al_nodes - gt_nids
    tp = len(tp_set)
    fp = len(fp_set)
    m = compute_metrics(tp, fp, eval_universe, n_gt_active)

    scen_det = {sn for sn, ss in scen_sets.items() if (tp_set & ss)}
    scen_gained = sorted(scen_det - h0_scen_detected)
    scen_lost = sorted(h0_scen_detected - scen_det)

    valid_all_ts = [ts for ts in first_ts.values() if ts >= 0]
    first_al_ts = min(valid_all_ts) if valid_all_ts else None

    first_tp_ts = None
    first_tp_src = ""
    first_tp_sdel = None
    for w in tp_set:
        ts = first_ts[w]
        if ts >= 0 and (first_tp_ts is None or ts < first_tp_ts):
            first_tp_ts = ts
            first_tp_src = first_src.get(w, "")
            first_tp_sdel = settle_delay_map.get(w, 0.0)

    first_hit_delay_sec = (
        round((first_tp_ts - dataset_first_gt_ts) / 1e9, 3) if first_tp_ts is not None else ""
    )
    first_hit_sdel_sec = (
        round(first_tp_sdel, 3) if (first_tp_sdel is not None and math.isfinite(first_tp_sdel)) else ""
    )
    delta_first_tp_sec = (
        round((first_tp_ts - h0_first_tp_ts) / 1e9, 3)
        if (first_tp_ts is not None and h0_first_tp_ts is not None) else ""
    )

    return {
        **m,
        "fp_le_9": bool(fp <= 9),
        "retained_h0_tp": len(tp_set & h0_tp_set),
        "lost_h0_tp": len(h0_tp_set - tp_set),
        "new_tp_vs_h0": len(tp_set - h0_tp_set),
        "delta_tp_vs_h0": tp - len(h0_tp_set),
        "delta_fp_vs_h0": fp - h0_fp_count,
        "delta_mcc_vs_h0": round(m["MCC"] - h0_mcc, 6),
        "n_scenarios_total": len(scen_sets),
        "n_scenarios_detected": len(scen_det),
        "scenarios_detected": ";".join(sorted(scen_det)),
        "scenarios_gained_vs_h0": ";".join(scen_gained),
        "scenarios_lost_vs_h0": ";".join(scen_lost),
        "first_alert_ts_ns": first_al_ts if first_al_ts is not None else "",
        "first_tp_alert_ts_ns": first_tp_ts if first_tp_ts is not None else "",
        "first_tp_source": first_tp_src,
        "first_hit_delay_sec": first_hit_delay_sec,
        "first_hit_settlement_delay_sec": first_hit_sdel_sec,
        "delta_first_tp_sec_vs_h0": delta_first_tp_sec,
        "_tp_set": tp_set,
        "_fp_set": fp_set,
        "_scen_det": scen_det,
    }


def evaluate_posthoc_ranker(
    subgraphs: list[dict[str, Any]],
    ranker: str,
    gt_nids: set[int],
    h0_tp_set: set[int],
    scen_sets: dict[str, set[int]],
    eval_universe: int,
    n_gt_active: int,
) -> dict[str, Any]:
    """Post-hoc component ranking (atomic tie-groups, unique node dedup, empty set included)."""
    groups: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for sg in subgraphs:
        sc = compute_component_scores(sg)[ranker]
        groups[sc].append(sg)
    sorted_scores = sorted(groups.keys(), reverse=True)

    prefixes = [{
        "n_comps": 0,
        "nodes": set(),
        "tp": 0,
        "fp": 0,
        "mcc": 0.0,
    }]
    cum_nodes: set[int] = set()
    cum_comps = 0
    first_gt_rank: int | None = None
    first_gt_tie_sz: int | None = None
    min_fp_retain_h0: int | None = None
    min_fp_retain_h0_dual: int | None = None
    top1_prefix = None
    top3_prefix = None

    scen_list = list(scen_sets.values())

    for sc in sorted_scores:
        grp = groups[sc]
        prev_cum = cum_comps
        grp_has_gt = False
        for sg in grp:
            for w in sg["active_nodes"]:
                wi = int(w)
                cum_nodes.add(wi)
                if wi in gt_nids:
                    grp_has_gt = True
        if grp_has_gt and first_gt_rank is None:
            first_gt_rank = prev_cum + 1
            first_gt_tie_sz = len(grp)
        cum_comps += len(grp)
        tp = len(cum_nodes & gt_nids)
        fp = len(cum_nodes) - tp
        mcc = compute_metrics(tp, fp, eval_universe, n_gt_active)["MCC"]
        rec = {"n_comps": cum_comps, "nodes": set(cum_nodes), "tp": tp, "fp": fp, "mcc": mcc}
        prefixes.append(rec)

        if top1_prefix is None:
            top1_prefix = rec
        if prev_cum < 3:
            top3_prefix = rec

        if h0_tp_set and min_fp_retain_h0 is None and h0_tp_set.issubset(cum_nodes):
            min_fp_retain_h0 = fp
        if (
            h0_tp_set
            and min_fp_retain_h0_dual is None
            and h0_tp_set.issubset(cum_nodes)
            and all(len(cum_nodes & ss) > 0 for ss in scen_list)
        ):
            min_fp_retain_h0_dual = fp

    if top1_prefix is None:
        top1_prefix = prefixes[0]
    if top3_prefix is None:
        top3_prefix = prefixes[-1]

    budget_res: dict[int, dict[str, Any]] = {}
    for b in POSTHOC_BUDGETS:
        feas = [p for p in prefixes if p["fp"] <= b]
        best = max(feas, key=lambda p: (p["tp"], -p["fp"]))
        budget_res[b] = {"TP": best["tp"], "FP": best["fp"], "MCC": best["mcc"]}

    return {
        "n_qual_sg": len(subgraphs),
        "first_gt_rank": first_gt_rank,
        "first_gt_tie_size": first_gt_tie_sz,
        "top1_n_comps": top1_prefix["n_comps"],
        "top1_TP": top1_prefix["tp"],
        "top1_FP": top1_prefix["fp"],
        "top1_MCC": top1_prefix["mcc"],
        "top3_n_comps": top3_prefix["n_comps"],
        "top3_TP": top3_prefix["tp"],
        "top3_FP": top3_prefix["fp"],
        "top3_MCC": top3_prefix["mcc"],
        "min_fp_retain_h0_tp": min_fp_retain_h0,
        "min_fp_retain_h0_tp_and_all_scen": min_fp_retain_h0_dual,
        "budgets": budget_res,
    }


def sample_mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return round(m, 6), round(s, 6)


def main() -> None:
    t_global = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cache_egap").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)

    # 0. Synthetic self-tests (must pass 100%)
    st_res = run_synthetic_self_tests()
    print(f"[Stage 6B Synthetic Self-Test PASS] {st_res}", flush=True)

    # Load P3 results_30.csv, gt_funnel.csv, and Stage 6A weak_temporal_probe.csv for exact verification
    p3_res30: dict[tuple[str, int], dict[str, Any]] = {}
    with (P3_ROOT / "results_30.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p3_res30[(row["dataset"], int(row["seed"]))] = row

    p3_funnel: dict[tuple[str, int], dict[str, Any]] = {}
    with (P3_ROOT / "gt_funnel.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p3_funnel[(row["dataset"], int(row["seed"]))] = row

    s6a_probe_s0: dict[str, dict[str, Any]] = {}
    with (S6A_ROOT / "weak_temporal_probe.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s6a_probe_s0[row["dataset"]] = row

    det_ref = make_default_phase2b_detector()

    results_cell_rows: list[dict[str, Any]] = []
    ranking_cell_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    calib_rows: list[dict[str, Any]] = []

    details: dict[str, Any] = {
        "synthetic_self_test": st_res,
        "per_dataset_timing": {},
        "r3_vs_size_penalty_diffs": [],
        "cadets_e5_gt_comp_ranks": [],
        "theia_e3_gt_vs_qt_clusters": [],
        "clearscope_e5_core_vs_font_clusters": [],
        "clearscope_e3_wjoint2_dissection": [],
        "s0_wmax_vs_6a_tau_acc_ev_check": [],
        "egap_replayed_cells": [],
        "egap_clearscope_e5_b22_b23": [],
    }

    for ds in ALL_DATASETS:
        ds_t0 = perf_counter()
        cdir = P3_ROOT / "cache" / ds
        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
        eval_universe = int(gt_info["fused_test_active_universe_size"])
        n_gt_active = len(gt_nids)
        scen_sets = {
            Path(sn).stem: set(int(x) for x in sinfo["in_fused_test_nids"])
            for sn, sinfo in gt_info["scenarios"].items()
        }

        node_types = np.load(cdir / "node_types.npy")
        node_tids = np.load(cdir / "node_template_ids.npy")
        tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
        train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}
        gamma_lut = build_gamma_lut(node_types, node_tids, train_tpl_counts, beta=1.0)

        with np.load(cdir / "compact_val.npz") as va:
            val_src = va["src"].astype(np.int64, copy=False)
            val_dst = va["dst"].astype(np.int64, copy=False)
            val_t = va["t"].astype(np.int64, copy=False)
            val_rel = va["edge_type_index"].astype(np.int8, copy=False)

        with np.load(cdir / "compact_test.npz") as te:
            te_src = te["src"].astype(np.int64, copy=False)
            te_dst = te["dst"].astype(np.int64, copy=False)
            te_t = te["t"].astype(np.int64, copy=False)
            te_rel = te["edge_type_index"].astype(np.int8, copy=False)

        # Compute earliest TEST event touching any active GT node (consistent reference for first_hit_delay_sec)
        gt_arr = np.array(sorted(gt_nids), dtype=np.int64)
        gt_ev_mask = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
        dataset_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_mask)[0])])
        del gt_ev_mask

        # Precompute VAL gamma slices (reused across all 5 seeds!)
        val_gu = gamma_lut[val_src]
        val_gv = gamma_lut[val_dst]
        val_sqrt_g = np.sqrt(val_gu * val_gv)

        # Track node IDs needing metadata enrichment at end of dataset
        meta_needed: set[int] = set(gt_nids)
        ds_pending_calib: list[dict[str, Any]] = []
        ds_pending_r3_diffs: list[dict[str, Any]] = []
        ds_pending_clusters: list[dict[str, Any]] = []

        for seed in SEEDS:
            cell_t0 = perf_counter()
            rdir = P3_ROOT / "runs" / ds / f"seed_{seed}"
            met = json.loads((rdir / "eval/eval_metrics.json").read_text(encoding="utf-8"))
            cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
            fg = json.loads((rdir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
            cal = cal_mf["calibration"]
            sgs = fg["subgraphs_sorted_by_peak"]
            val_qual_sgs = cal["val_subgraphs"]
            assert len(sgs) == int(fg["n_qualifying_subgraphs"])

            r30_ref = p3_res30[(ds, seed)]
            fun_ref = p3_funnel[(ds, seed)]
            tau_ev = float(cal["tau_ev"])
            k_val = int(cal["tau_ev_meta"]["val_k_budget"])
            tau_high_h0 = float(cal["tau_high"])
            val_win1h_top2_h0 = float(cal["val_win1h_top2"])
            val_comp_peak_h0 = float(cal["val_comp_peak"]) if cal["val_comp_peak"] is not None else None

            # --- 1. H0 reproduction & bit-exact check ---
            h0_ts, h0_sdel, h0_n_al = comp_alerts_from_subgraphs(sgs, "R0", tau_high_h0)
            h0_tp_set = set(h0_ts.keys()) & gt_nids
            h0_fp_set = set(h0_ts.keys()) - gt_nids
            assert len(h0_tp_set) == int(r30_ref["TP"]) and len(h0_fp_set) == int(r30_ref["FP"])
            assert h0_n_al == int(r30_ref["n_alert_sg"])
            assert h0_tp_set == set(int(x) for x in met["tp_nids"])
            h0_mcc = float(r30_ref["MCC"])
            h0_scen_det = {sn for sn, ss in scen_sets.items() if (h0_tp_set & ss)}
            h0_first_tp_ts = min((h0_ts[w] for w in h0_tp_set if h0_ts[w] >= 0), default=None)
            if met["first_tp_alert_ts_ns"] is not None:
                assert h0_first_tp_ts == int(met["first_tp_alert_ts_ns"]), (
                    f"{ds} S{seed} H0 first_tp_ts mismatch: {h0_first_tp_ts} vs {met['first_tp_alert_ts_ns']}"
                )

            # --- 2. Load VAL scores ONCE -> A, B, T_j, E_gap, and VAL D+W pass ---
            val_sc32 = load_chunked_scores(rdir / "eval/val_scores")
            val_sc64 = val_sc32.astype(np.float64, copy=False)
            val_pos = val_sc64 > 0.0
            val_au = np.where(val_pos, val_sc64 * val_gu, val_sc64)
            val_av = np.where(val_pos, val_sc64 * val_gv, val_sc64)
            val_b = np.where(val_pos, val_sc64 * val_sqrt_g, val_sc64)

            p99_val_b = float(np.quantile(val_b, 0.99))
            q_val = min(p99_val_b, tau_ev)

            # Verify tau_ev bit-exact
            tau_ev_chk, _ = det_ref._compute_val_threshold(val_b, val_t)
            assert abs(tau_ev_chk - tau_ev) < 1e-12

            # Section 1: VAL calibration for A, B, T_R2, T_R3, T_R4, T_R4_log
            ab_cal = calibrate_val_A_and_B(
                val_t=val_t,
                val_b=val_b,
                val_au=val_au,
                val_av=val_av,
                tau_ev=tau_ev,
                tau_high_h0=tau_high_h0,
                val_qual_subgraphs=val_qual_sgs,
            )
            tau_high_a = float(ab_cal["A"]["tau"])

            # Section 3: E_gap breakpoint detection on VAL b(e)
            egap_info = detect_egap_breakpoint(val_b, tau_ev, k_val, p99_val_b)
            if ds == "CLEARSCOPE_E5":
                details["egap_clearscope_e5_b22_b23"].append({
                    "seed": seed,
                    "k_val": k_val,
                    "b_22": round(egap_info["b_22"], 6) if egap_info["b_22"] is not None else None,
                    "b_23": round(egap_info["b_23"], 6) if egap_info["b_23"] is not None else None,
                    "best_i": egap_info["best_i"],
                    "max_ratio": round(egap_info["max_ratio"], 4) if egap_info["max_ratio"] is not None else None,
                    "p99_val_b": round(p99_val_b, 6),
                    "tau_ev_e0": round(tau_ev, 6),
                    "tau_ev_gap": round(egap_info["tau_ev_gap"], 6),
                    "triggered": egap_info["triggered"],
                })

            # Stage-2 self-active VAL entities (k_ent) & VAL D+W joint single pass
            val_cand_mask = (val_b > tau_ev) & (np.maximum(val_au, val_av) > tau_ev)
            vc_idx = np.flatnonzero(val_cand_mask)
            val_self_set: set[int] = set()
            if vc_idx.size > 0:
                val_self_set.update(val_src[vc_idx[val_au[vc_idx] > tau_ev]].tolist())
                val_self_set.update(val_dst[vc_idx[val_av[vc_idx] > tau_ev]].tolist())
            k_ent_val = len(val_self_set)

            val_pf_idx = np.flatnonzero(val_b > q_val)
            val_dw = run_joint_D_and_W_stream(
                ev_indices=val_pf_idx,
                src=val_src[val_pf_idx],
                dst=val_dst[val_pf_idx],
                rel=val_rel[val_pf_idx],
                t_ns=val_t[val_pf_idx],
                b_e=val_b[val_pf_idx],
                a_u=val_au[val_pf_idx],
                a_v=val_av[val_pf_idx],
                node_tids=node_tids,
                tau_ev=tau_ev,
                q_val=q_val,
                tau_high_h0=tau_high_h0,
                tau_high_a=tau_high_a,
                w_thresholds=None,
                w_enabled=True,
            )

            val_A_peaks = np.sort(
                np.fromiter(val_dw["W"]["entity_A_peak"].values(), dtype=np.float64)
            )[::-1]
            n_val_valid_ent = int(val_A_peaks.size)
            val_A_max = float(val_A_peaks[0]) if n_val_valid_ent > 0 else 0.0
            w_enabled = n_val_valid_ent > 0
            w_degraded = n_val_valid_ent < k_ent_val
            if not w_enabled:
                tau_acc_ent_raw = 0.0
                tau_acc_ent_eff = float("inf")
                tau_wmax_100 = float("inf")
                tau_wmax_105 = float("inf")
            else:
                tau_acc_ent_raw = 0.0 if w_degraded else float(val_A_peaks[max(0, k_ent_val - 1)])
                # Stage 6B rule: on degradation, replace degraded 0.0 with VAL max positive entity peak for joint rules
                tau_acc_ent_eff = val_A_max if w_degraded else tau_acc_ent_raw
                tau_wmax_100 = 1.00 * val_A_max
                tau_wmax_105 = 1.05 * val_A_max

            # Save controlling VAL event nodes for metadata resolution
            for ctrl_ev_i in (ab_cal["A"]["ctrl_ev_idx"], ab_cal["B"]["ev_idx"]):
                if ctrl_ev_i is not None:
                    meta_needed.add(int(val_src[ctrl_ev_i]))
                    meta_needed.add(int(val_dst[ctrl_ev_i]))

            # Keep val_sc64 ONLY if E_gap triggered (avoid extra RAM otherwise)
            if not egap_info["threshold_changed"]:
                del val_sc32, val_sc64
            del val_pos, val_au, val_av, val_b, val_cand_mask, vc_idx, val_pf_idx

            # --- 3. TEST chunked scan ONCE -> extract Stage-1/2 sets + pre-filtered b > q_val ---
            te_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
            te_n_ev = int(te_mf["num_events"])
            assert te_n_ev == int(te_src.size)

            keep_te_scores = bool(egap_info["threshold_changed"])
            te_sc32_full = np.empty(te_n_ev, dtype=np.float32) if keep_te_scores else None

            orig_self_nodes: set[int] = set()
            orig_ep_nodes: set[int] = set()
            pf_idx_parts: list[np.ndarray] = []
            pf_b_parts: list[np.ndarray] = []
            pf_au_parts: list[np.ndarray] = []
            pf_av_parts: list[np.ndarray] = []

            for ch in te_mf["chunks"]:
                c0 = int(ch["start"])
                c1 = int(ch["end"])
                with np.load(rdir / "eval/test_scores" / ch["file"]) as z:
                    sc32_c = z["loss_type"]
                if te_sc32_full is not None:
                    te_sc32_full[c0:c1] = sc32_c
                sc64_c = sc32_c.astype(np.float64, copy=False)
                su = te_src[c0:c1]
                dv = te_dst[c0:c1]
                gu = gamma_lut[su]
                gv = gamma_lut[dv]
                pos = sc64_c > 0.0
                au_c = np.where(pos, sc64_c * gu, sc64_c)
                av_c = np.where(pos, sc64_c * gv, sc64_c)
                be_c = np.where(pos, sc64_c * np.sqrt(gu * gv), sc64_c)

                cm = (be_c > tau_ev) & (np.maximum(au_c, av_c) > tau_ev)
                if np.any(cm):
                    ci = np.flatnonzero(cm)
                    cu = su[ci]
                    cv = dv[ci]
                    orig_ep_nodes.update(cu.tolist())
                    orig_ep_nodes.update(cv.tolist())
                    orig_self_nodes.update(cu[au_c[ci] > tau_ev].tolist())
                    orig_self_nodes.update(cv[av_c[ci] > tau_ev].tolist())

                pm = be_c > q_val
                if np.any(pm):
                    pi = np.flatnonzero(pm)
                    pf_idx_parts.append(pi + c0)
                    pf_b_parts.append(be_c[pi].copy())
                    pf_au_parts.append(au_c[pi].copy())
                    pf_av_parts.append(av_c[pi].copy())

            # Verify exact match with Stage 4-5 gt_funnel.csv!
            assert len(orig_self_nodes & gt_nids) == int(fun_ref["gt_stage2_self_attr"])
            assert len(orig_self_nodes) == int(fun_ref["all_self_attr_nodes"])
            assert len(orig_ep_nodes & gt_nids) == int(fun_ref["gt_stage1_cand_ep"])
            assert len(orig_ep_nodes) == int(fun_ref["all_cand_ep_nodes"])

            if pf_idx_parts:
                te_pf_idx = np.concatenate(pf_idx_parts)
                te_pf_b = np.concatenate(pf_b_parts)
                te_pf_au = np.concatenate(pf_au_parts)
                te_pf_av = np.concatenate(pf_av_parts)
            else:
                te_pf_idx = np.empty(0, dtype=np.int64)
                te_pf_b = np.empty(0, dtype=np.float64)
                te_pf_au = np.empty(0, dtype=np.float64)
                te_pf_av = np.empty(0, dtype=np.float64)
            del pf_idx_parts, pf_b_parts, pf_au_parts, pf_av_parts

            # Single-pass joint D + W on TEST
            track_peers = {282354} if ds == "CLEARSCOPE_E3" else None
            te_dw = run_joint_D_and_W_stream(
                ev_indices=te_pf_idx,
                src=te_src[te_pf_idx],
                dst=te_dst[te_pf_idx],
                rel=te_rel[te_pf_idx],
                t_ns=te_t[te_pf_idx],
                b_e=te_pf_b,
                a_u=te_pf_au,
                a_v=te_pf_av,
                node_tids=node_tids,
                tau_ev=tau_ev,
                q_val=q_val,
                tau_high_h0=tau_high_h0,
                tau_high_a=tau_high_a,
                w_thresholds={
                    "w_raw": tau_acc_ent_raw,
                    "w_max_100": tau_wmax_100,
                    "w_max_105": tau_wmax_105,
                    "w_joint": tau_acc_ent_eff,
                },
                w_enabled=w_enabled,
                track_window_peers_for_nids=track_peers,
            )

            # Seed 0 bit-exact cross-check vs Stage 6A weak_temporal_probe.csv + W_max vs tau_acc_ev subset check
            orig_gt = orig_self_nodes & gt_nids
            orig_nongt = orig_self_nodes - gt_nids
            w_raw_nodes = set(te_dw["W"]["W_raw"]["first_ts"].keys())
            w_m100_nodes = set(te_dw["W"]["W_max_100"]["first_ts"].keys())
            w_m105_nodes = set(te_dw["W"]["W_max_105"]["first_ts"].keys())
            w_j_nodes = set(te_dw["W"]["W_joint"]["first_ts"].keys())
            w_j2_nodes = set(te_dw["W"]["W_joint2"]["first_ts"].keys())
            d_h0_nodes = set(te_dw["D_H0"]["first_ts"].keys())
            d_a_nodes = set(te_dw["D_A"]["first_ts"].keys())

            if seed == 0:
                ref6a = s6a_probe_s0[ds]
                assert n_val_valid_ent == int(ref6a["val_n_valid_acc_ent"])
                assert str(w_degraded) == str(ref6a["val_ent_calib_degraded"])
                assert abs(tau_acc_ent_raw - float(ref6a["tau_acc_ent"])) < 1e-5
                assert len((w_raw_nodes & gt_nids) - orig_gt) == int(ref6a["acc_new_cand_gt_ent"])
                assert len((w_raw_nodes - gt_nids) - orig_nongt) == int(ref6a["acc_new_cand_nongt_ent"])

                # Subset check: alerts(W_max 1.05) <= alerts(W_max 1.00) <= alerts(6A tau_acc_ev)
                tau_ev_6a = float(ref6a["tau_acc_ev"])
                ev6a_nodes = {w for w, pk in te_dw["W"]["entity_A_peak"].items() if pk > tau_ev_6a}
                assert w_m105_nodes.issubset(w_m100_nodes)
                subset_ok = w_m100_nodes.issubset(ev6a_nodes)
                details["s0_wmax_vs_6a_tau_acc_ev_check"].append({
                    "dataset": ds,
                    "tau_acc_ev_6a": tau_ev_6a,
                    "tau_wmax_100": round(tau_wmax_100, 6),
                    "tau_wmax_105": round(tau_wmax_105, 6),
                    "n_6a_tau_acc_ev_nodes": len(ev6a_nodes),
                    "n_wmax_100_nodes": len(w_m100_nodes),
                    "n_wmax_105_nodes": len(w_m105_nodes),
                    "n_6a_tau_acc_ev_gt": len(ev6a_nodes & gt_nids),
                    "n_wmax_100_gt": len(w_m100_nodes & gt_nids),
                    "n_wmax_105_gt": len(w_m105_nodes & gt_nids),
                    "wmax105_subset_wmax100": w_m105_nodes.issubset(w_m100_nodes),
                    "wmax100_subset_6a_tau_acc_ev": subset_ok,
                })

            # CLEARSCOPE_E3 W_joint2 detailed dissection (center 282354 + 40 files)
            if ds == "CLEARSCOPE_E3":
                subj_nid = 282354
                file_gt_set = gt_nids - {subj_nid}
                wj_hit_282354 = subj_nid in w_j_nodes
                wj_ev_282354 = te_dw["W"]["W_joint"]["evidence"].get(subj_nid)
                pw_info = te_dw["W"]["W_joint2"]["peer_win_at_first_hit"].get(subj_nid)
                inv_282354 = te_dw["W"]["W_joint2"]["investigation"].get(subj_nid, set())
                # All b>q peers of 282354 across entire TEST
                m_282_u = te_src[te_pf_idx] == subj_nid
                m_282_v = te_dst[te_pf_idx] == subj_nid
                all_test_bq_peers_282 = set(te_dst[te_pf_idx][m_282_u].tolist()) | set(te_src[te_pf_idx][m_282_v].tolist())
                all_test_bq_peers_282.discard(subj_nid)
                win_bq_peers = set(pw_info["all_900s_bq_peers"]) if pw_info else set()
                tpl_win_peers = set(pw_info["active_tpl_winner_peers"]) if pw_info else set()
                details["clearscope_e3_wjoint2_dissection"].append({
                    "seed": seed,
                    "tau_ev": round(tau_ev, 6),
                    "q_val": round(q_val, 6),
                    "tau_acc_ent_eff": round(tau_acc_ent_eff, 6),
                    "center_282354_recalled_W_joint": wj_hit_282354,
                    "center_282354_hit_ts_ns": wj_ev_282354["t_ns"] if wj_ev_282354 else None,
                    "center_282354_A_v": wj_ev_282354["A_v"] if wj_ev_282354 else None,
                    "center_282354_win_max_av": wj_ev_282354["win_max_av"] if wj_ev_282354 else None,
                    "w_joint_alert_gt": len(w_j_nodes & gt_nids),
                    "w_joint_alert_nongt": len(w_j_nodes - gt_nids),
                    "w_joint2_alert_gt": len(w_j2_nodes & gt_nids),
                    "w_joint2_alert_file_gt": len(w_j2_nodes & file_gt_set),
                    "w_joint2_alert_nongt": len(w_j2_nodes - gt_nids),
                    "inv_active_tpl_winners_file_gt": len(inv_282354 & file_gt_set),
                    "inv_active_tpl_winners_nongt": len(inv_282354 - gt_nids),
                    "inv_all_active_tpl_peers_file_gt": len(tpl_win_peers & file_gt_set),
                    "inv_900s_bq_window_file_gt": len(win_bq_peers & file_gt_set),
                    "inv_900s_bq_window_nongt": len(win_bq_peers - gt_nids),
                    "all_test_bq_peers_file_gt": len(all_test_bq_peers_282 & file_gt_set),
                    "all_test_bq_peers_nongt": len(all_test_bq_peers_282 - gt_nids),
                })

            del te_pf_idx, te_pf_b, te_pf_au, te_pf_av

            # --- 4. Section 1 standalone component rules (H0, A, R2, R3, R4, R4_log) ---
            a_ts, a_sdel, a_n_al = comp_alerts_from_subgraphs(sgs, "R0", tau_high_a)
            comp_rule_maps: dict[str, tuple[dict[int, int], dict[int, float], int]] = {
                "H0": (h0_ts, h0_sdel, h0_n_al),
                "A": (a_ts, a_sdel, a_n_al),
            }
            for rk in ONLINE_COMP_RANKERS:
                tj = ab_cal["T"][rk]
                if tj["fallback_h0"]:
                    comp_rule_maps[rk] = (h0_ts, h0_sdel, h0_n_al)
                else:
                    comp_rule_maps[rk] = comp_alerts_from_subgraphs(sgs, rk, float(tj["tau"]))

            # Compute first GT component margin relative to threshold for each rule
            gt_sgs = [sg for sg in sgs if (set(int(w) for w in sg["active_nodes"]) & gt_nids)]
            def _gt_margin(score_key: str, thr: float | None) -> float | None:
                if not gt_sgs or thr is None:
                    return None
                return round(max(compute_component_scores(g)[score_key] for g in gt_sgs) - thr, 6)

            # Compare R3 vs R4 and R3 vs R4_log lost/recovered nodes
            r3_nodes = set(comp_rule_maps["R3"][0].keys())
            for pen_name in ("R4", "R4_log"):
                pen_nodes = set(comp_rule_maps[pen_name][0].keys())
                lost_gt = sorted((r3_nodes - pen_nodes) & gt_nids)
                rec_gt = sorted((pen_nodes - r3_nodes) & gt_nids)
                lost_fp = sorted((r3_nodes - pen_nodes) - gt_nids)
                rec_fp = sorted((pen_nodes - r3_nodes) - gt_nids)
                if lost_gt or rec_gt or lost_fp or rec_fp:
                    meta_needed.update(lost_gt)
                    meta_needed.update(rec_gt)
                    meta_needed.update(lost_fp[:10])
                    meta_needed.update(rec_fp[:10])
                    # Find components that flipped status between R3 and pen_name
                    t_r3 = float(ab_cal["T"]["R3"]["tau"]) if not ab_cal["T"]["R3"]["fallback_h0"] else tau_high_h0
                    t_pen = float(ab_cal["T"][pen_name]["tau"]) if not ab_cal["T"][pen_name]["fallback_h0"] else tau_high_h0
                    flipped_comps = []
                    for sg in sgs:
                        sc = compute_component_scores(sg)
                        in_r3 = sc["R3"] > t_r3
                        in_pen = sc[pen_name] > t_pen
                        if in_r3 != in_pen:
                            act_s = set(int(w) for w in sg["active_nodes"])
                            flipped_comps.append({
                                "comp_id": int(sg["comp_id"]),
                                "direction": "lost_by_penalty" if in_r3 else "gained_by_penalty",
                                "n_active": int(sg["n_active_nodes"]),
                                "n_tpl": int(sg["n_template_edges"]),
                                "n_gt": len(act_s & gt_nids),
                                "n_fp": len(act_s - gt_nids),
                                "R3": round(sc["R3"], 6),
                                "T_R3": round(t_r3, 6),
                                pen_name: round(sc[pen_name], 6),
                                f"T_{pen_name}": round(t_pen, 6),
                            })
                    ds_pending_r3_diffs.append({
                        "dataset": ds,
                        "seed": seed,
                        "compared": f"R3_vs_{pen_name}",
                        "lost_gt_count": len(lost_gt),
                        "lost_gt_nids": lost_gt,
                        "recovered_gt_count": len(rec_gt),
                        "recovered_gt_nids": rec_gt,
                        "pruned_fp_count": len(lost_fp),
                        "added_fp_count": len(rec_fp),
                        "flipped_comps": flipped_comps,
                    })

            # --- 5. Merge ALL requested combinations (exact first_ts union, zero extra event scan!) ---
            d_h0_ts = te_dw["D_H0"]["first_ts"]
            d_a_ts = te_dw["D_A"]["first_ts"]
            w_raw_ts = te_dw["W"]["W_raw"]["first_ts"]
            w_m100_ts = te_dw["W"]["W_max_100"]["first_ts"]
            w_m105_ts = te_dw["W"]["W_max_105"]["first_ts"]
            w_j_ts = te_dw["W"]["W_joint"]["first_ts"]
            w_j2_ts = te_dw["W"]["W_joint2"]["first_ts"]

            rule_specs: list[tuple[str, str, list[tuple[str, dict[int, int], dict[int, float] | None]], int]] = [
                ("E0_formal", "H0", [("comp", h0_ts, h0_sdel)], h0_n_al),
                ("E0_formal", "A", [("comp", a_ts, a_sdel)], a_n_al),
                ("E0_formal", "R2", [("comp", comp_rule_maps["R2"][0], comp_rule_maps["R2"][1])], comp_rule_maps["R2"][2]),
                ("E0_formal", "R3", [("comp", comp_rule_maps["R3"][0], comp_rule_maps["R3"][1])], comp_rule_maps["R3"][2]),
                ("E0_formal", "R4", [("comp", comp_rule_maps["R4"][0], comp_rule_maps["R4"][1])], comp_rule_maps["R4"][2]),
                ("E0_formal", "R4_log", [("comp", comp_rule_maps["R4_log"][0], comp_rule_maps["R4_log"][1])], comp_rule_maps["R4_log"][2]),
                ("E0_formal", "H0+D_H0", [("comp", h0_ts, h0_sdel), ("D_H0", d_h0_ts, None)], h0_n_al),
                ("E0_formal", "A+D_A", [("comp", a_ts, a_sdel), ("D_A", d_a_ts, None)], a_n_al),
                ("E0_formal", "A+W_max(1.00)", [("comp", a_ts, a_sdel), ("W_max_100", w_m100_ts, None)], a_n_al),
                ("E0_formal", "A+W_max(1.05)", [("comp", a_ts, a_sdel), ("W_max_105", w_m105_ts, None)], a_n_al),
                ("E0_formal", "A+W_joint", [("comp", a_ts, a_sdel), ("W_joint", w_j_ts, None)], a_n_al),
                ("E0_formal", "A+W_joint2", [("comp", a_ts, a_sdel), ("W_joint2", w_j2_ts, None)], a_n_al),
                ("E0_W_raw_control", "H0+W_raw", [("comp", h0_ts, h0_sdel), ("W_raw", w_raw_ts, None)], h0_n_al),
            ]
            for xname in ("R3", "R4", "R4_log"):
                x_ts, x_sdel, x_nal = comp_rule_maps[xname]
                rule_specs.extend([
                    ("E0_formal", f"{xname}+D_A", [("comp", x_ts, x_sdel), ("D_A", d_a_ts, None)], x_nal),
                    ("E0_formal", f"{xname}+W_joint", [("comp", x_ts, x_sdel), ("W_joint", w_j_ts, None)], x_nal),
                    ("E0_formal", f"{xname}+D_A+W_joint", [("comp", x_ts, x_sdel), ("D_A", d_a_ts, None), ("W_joint", w_j_ts, None)], x_nal),
                    ("E0_formal", f"{xname}+D_A+W_max(1.05)", [("comp", x_ts, x_sdel), ("D_A", d_a_ts, None), ("W_max_105", w_m105_ts, None)], x_nal),
                ])

            cell_elapsed = round(perf_counter() - cell_t0, 3)
            cur_rss = peak_rss_mib()

            eval_cache: dict[str, dict[str, Any]] = {}
            for track, rname, chans, n_al_sg in rule_specs:
                mts, msrc, msdel = merge_alert_channels(chans)
                ev_res = evaluate_alert_dict(
                    first_ts=mts,
                    first_src=msrc,
                    settle_delay_map=msdel,
                    gt_nids=gt_nids,
                    scen_sets=scen_sets,
                    eval_universe=eval_universe,
                    n_gt_active=n_gt_active,
                    h0_tp_set=h0_tp_set,
                    h0_fp_count=len(h0_fp_set),
                    h0_mcc=h0_mcc,
                    h0_scen_detected=h0_scen_det,
                    h0_first_tp_ts=h0_first_tp_ts,
                    dataset_first_gt_ts=dataset_first_gt_ts,
                )
                eval_cache[rname] = ev_res
                row_clean = {k: v for k, v in ev_res.items() if not k.startswith("_")}
                results_cell_rows.append({
                    "row_type": "cell",
                    "track": track,
                    "dataset": ds,
                    "seed": seed,
                    "best_epoch": int(met["best_epoch"]),
                    "rule": rname,
                    "eval_universe": eval_universe,
                    "n_gt_active": n_gt_active,
                    "egap_replayed": False,
                    "n_alert_sg": n_al_sg,
                    **row_clean,
                    "cell_elapsed_sec": cell_elapsed,
                    "peak_rss_mib": cur_rss,
                })

            # --- 6. candidate_and_alert_delta.csv rows (D, W, W_joint filtering, net increments & overlaps) ---
            wj_c1 = te_dw["W"]["W_joint"]["ever_cond1"]
            wj_c2 = te_dw["W"]["W_joint"]["ever_cond2"]
            wj_c2_any = te_dw["W"]["W_joint"]["ever_cond2_any_bq"]

            # Row 1: Channel-level standalone diagnostics (D_H0, D_A, W_raw, W_max 1.00/1.05, W_joint, W_joint2)
            for cname, cnodes, val_n_trig, extra_dict in (
                ("D_H0", d_h0_nodes, len(val_dw["D_H0"]["first_ts"]), {"val_trigger_events": val_dw["D_H0"]["n_trigger_events"], "test_trigger_events": te_dw["D_H0"]["n_trigger_events"]}),
                ("D_A", d_a_nodes, len(val_dw["D_A"]["first_ts"]), {"val_trigger_events": val_dw["D_A"]["n_trigger_events"], "test_trigger_events": te_dw["D_A"]["n_trigger_events"]}),
                ("W_raw", w_raw_nodes, int(np.sum(val_A_peaks > tau_acc_ent_raw)) if w_enabled else 0, {"degraded": w_degraded}),
                ("W_max(1.00)", w_m100_nodes, 0, {"degraded": w_degraded}),
                ("W_max(1.05)", w_m105_nodes, 0, {"degraded": w_degraded}),
                ("W_joint", w_j_nodes, "", {
                    "cond1_gt": len(wj_c1 & gt_nids),
                    "cond1_nongt": len(wj_c1 - gt_nids),
                    "cond2_valid_gt": len(wj_c2 & gt_nids),
                    "cond2_valid_nongt": len(wj_c2 - gt_nids),
                    "cond2_any_bq_gt": len(wj_c2_any & gt_nids),
                    "cond2_any_bq_nongt": len(wj_c2_any - gt_nids),
                    "filtered_by_cond2_gt": len((wj_c1 - w_j_nodes) & gt_nids),
                    "filtered_by_cond2_nongt": len((wj_c1 - w_j_nodes) - gt_nids),
                    "filtered_by_cond1_gt": len((wj_c2 - w_j_nodes) & gt_nids),
                    "filtered_by_cond1_nongt": len((wj_c2 - w_j_nodes) - gt_nids),
                    "same_win_miss_gt": len(((wj_c1 & wj_c2) - w_j_nodes) & gt_nids),
                    "same_win_miss_nongt": len(((wj_c1 & wj_c2) - w_j_nodes) - gt_nids),
                }),
                ("W_joint2", w_j2_nodes, "", {
                    "inv_total_peers": len(set().union(*te_dw["W"]["W_joint2"]["investigation"].values())) if te_dw["W"]["W_joint2"]["investigation"] else 0,
                    "inv_gt_peers": len((set().union(*te_dw["W"]["W_joint2"]["investigation"].values()) if te_dw["W"]["W_joint2"]["investigation"] else set()) & gt_nids),
                }),
            ):
                c_gt = cnodes & gt_nids
                c_nongt = cnodes - gt_nids
                delta_rows.append({
                    "row_kind": "channel_standalone",
                    "dataset": ds,
                    "seed": seed,
                    "base": "NONE",
                    "channel": cname,
                    "val_triggered_entities": val_n_trig,
                    "orig_stage2_gt": len(orig_gt),
                    "orig_stage2_nongt": len(orig_nongt),
                    "channel_total_gt": len(c_gt),
                    "channel_total_nongt": len(c_nongt),
                    "new_gt_vs_stage2": len(c_gt - orig_gt),
                    "new_nongt_vs_stage2": len(c_nongt - orig_nongt),
                    "burden_mult_nongt_vs_stage2": round((len(orig_nongt) + len(c_nongt - orig_nongt)) / float(max(len(orig_nongt), 1)), 4),
                    "new_tp_vs_base": len(c_gt - h0_tp_set),
                    "new_fp_vs_base": len(c_nongt - h0_fp_set),
                    "overlap_d_w_gt": "",
                    "overlap_d_w_nongt": "",
                    "new_tp_vs_h0": len(c_gt - h0_tp_set),
                    "new_fp_vs_h0": len(c_nongt - h0_fp_set),
                    "extra_json": json.dumps(extra_dict, ensure_ascii=False),
                })

            # Row 2: Net increments & D/W overlaps relative to each base (H0, A, R3, R4, R4_log)
            base_combos_audit = [
                ("H0", "D_H0", d_h0_nodes, None),
                ("H0", "W_raw", w_raw_nodes, None),
                ("A", "D_A", d_a_nodes, None),
                ("A", "W_max(1.00)", w_m100_nodes, None),
                ("A", "W_max(1.05)", w_m105_nodes, None),
                ("A", "W_joint", w_j_nodes, None),
                ("A", "W_joint2", w_j2_nodes, None),
            ]
            for xn in ("R3", "R4", "R4_log"):
                base_combos_audit.extend([
                    (xn, "D_A", d_a_nodes, None),
                    (xn, "W_joint", w_j_nodes, None),
                    (xn, "D_A+W_joint", d_a_nodes | w_j_nodes, (d_a_nodes, w_j_nodes)),
                    (xn, "D_A+W_max(1.05)", d_a_nodes | w_m105_nodes, (d_a_nodes, w_m105_nodes)),
                ])
            for bname, cname, cnodes, pair_dw in base_combos_audit:
                b_tp = eval_cache[bname]["_tp_set"]
                b_fp = eval_cache[bname]["_fp_set"]
                b_all = b_tp | b_fp
                net_new = cnodes - b_all
                net_gt = net_new & gt_nids
                net_fp = net_new - gt_nids
                union_all = b_all | cnodes
                ov_gt = ""
                ov_fp = ""
                if pair_dw is not None:
                    d_net = pair_dw[0] - b_all
                    w_net = pair_dw[1] - b_all
                    ov = d_net & w_net
                    ov_gt = len(ov & gt_nids)
                    ov_fp = len(ov - gt_nids)
                delta_rows.append({
                    "row_kind": "base_net_increment",
                    "dataset": ds,
                    "seed": seed,
                    "base": bname,
                    "channel": cname,
                    "val_triggered_entities": "",
                    "orig_stage2_gt": len(orig_gt),
                    "orig_stage2_nongt": len(orig_nongt),
                    "channel_total_gt": len(cnodes & gt_nids),
                    "channel_total_nongt": len(cnodes - gt_nids),
                    "new_gt_vs_stage2": len((cnodes & gt_nids) - orig_gt),
                    "new_nongt_vs_stage2": len((cnodes - gt_nids) - orig_nongt),
                    "burden_mult_nongt_vs_stage2": "",
                    "new_tp_vs_base": len(net_gt),
                    "new_fp_vs_base": len(net_fp),
                    "overlap_d_w_gt": ov_gt,
                    "overlap_d_w_nongt": ov_fp,
                    "new_tp_vs_h0": len((union_all & gt_nids) - h0_tp_set),
                    "new_fp_vs_h0": len((union_all - gt_nids) - h0_fp_set),
                    "extra_json": "",
                })

            # --- 7. Post-hoc component ranking (R0, R2, R3, R4, R4_log) ---
            for rk in RANKERS:
                ph = evaluate_posthoc_ranker(
                    sgs, rk, gt_nids, h0_tp_set, scen_sets, eval_universe, n_gt_active
                )
                ph_row: dict[str, Any] = {
                    "row_type": "cell",
                    "scope": "POSTHOC_RANKING_ONLY_SEPARATE_FROM_ONLINE",
                    "dataset": ds,
                    "seed": seed,
                    "ranker": rk,
                    "n_qual_sg": ph["n_qual_sg"],
                    "first_gt_rank": ph["first_gt_rank"] if ph["first_gt_rank"] is not None else "",
                    "first_gt_tie_size": ph["first_gt_tie_size"] if ph["first_gt_tie_size"] is not None else "",
                    "top1_n_comps": ph["top1_n_comps"],
                    "top1_TP": ph["top1_TP"],
                    "top1_FP": ph["top1_FP"],
                    "top1_MCC": ph["top1_MCC"],
                    "top3_n_comps": ph["top3_n_comps"],
                    "top3_TP": ph["top3_TP"],
                    "top3_FP": ph["top3_FP"],
                    "top3_MCC": ph["top3_MCC"],
                    "min_fp_retain_h0_tp": ph["min_fp_retain_h0_tp"] if ph["min_fp_retain_h0_tp"] is not None else "",
                    "min_fp_retain_h0_tp_and_all_scen": (
                        ph["min_fp_retain_h0_tp_and_all_scen"] if ph["min_fp_retain_h0_tp_and_all_scen"] is not None else ""
                    ),
                }
                for b in POSTHOC_BUDGETS:
                    ph_row[f"TP@FP<={b}"] = ph["budgets"][b]["TP"]
                    ph_row[f"FP@FP<={b}"] = ph["budgets"][b]["FP"]
                    ph_row[f"MCC@FP<={b}"] = ph["budgets"][b]["MCC"]
                ranking_cell_rows.append(ph_row)

            # Detailed cluster ranks for CADETS_E5, THEIA_E3, CLEARSCOPE_E5
            if ds in ("CADETS_E5", "THEIA_E3", "CLEARSCOPE_E5") and sgs:
                rmaps: dict[str, dict[int, int]] = {}
                for rk in RANKERS:
                    scored = sorted([(compute_component_scores(g)[rk], int(g["comp_id"])) for g in sgs], key=lambda x: -x[0])
                    rm: dict[int, int] = {}
                    prev_v = None
                    cur_r = 0
                    for idx_s, (sv, cid) in enumerate(scored, start=1):
                        if prev_v is None or sv < prev_v:
                            cur_r = idx_s
                            prev_v = sv
                        rm[cid] = cur_r
                    rmaps[rk] = rm

                if ds == "CADETS_E5":
                    gt_union_all = set()
                    fp_union_all = set()
                    c_recs = []
                    for g in sgs:
                        act = set(int(w) for w in g["active_nodes"])
                        gi = sorted(act & gt_nids)
                        if not gi:
                            continue
                        gt_union_all.update(gi)
                        fp_union_all.update(act - gt_nids)
                        cid = int(g["comp_id"])
                        sc = compute_component_scores(g)
                        scens_here = sorted(sn for sn, ss in scen_sets.items() if (act & ss))
                        c_recs.append({
                            "comp_id": cid,
                            "n_active": int(g["n_active_nodes"]),
                            "n_tpl": int(g["n_template_edges"]),
                            "n_gt": len(gi),
                            "n_fp": len(act - gt_nids),
                            "gt_nids": gi,
                            "scenarios": scens_here,
                            "P": round(sc["P"], 6),
                            "E": round(sc["E"], 6),
                            "M": round(sc["M"], 6),
                            "R2": round(sc["R2"], 6),
                            "R3": round(sc["R3"], 6),
                            "R4": round(sc["R4"], 6),
                            "R4_log": round(sc["R4_log"], 6),
                            "ranks": {rk: rmaps[rk][cid] for rk in RANKERS},
                        })
                    details["cadets_e5_gt_comp_ranks"].append({
                        "seed": seed,
                        "union_gt_tp": len(gt_union_all),
                        "union_gt_comp_fp": len(fp_union_all),
                        "gt_components": c_recs,
                    })
                else:
                    # Pick all GT comps (top 4 by R0 + top 2 by R3) + top 4 pure benign comps by R0 + top 2 by R3
                    gt_c = [g for g in sgs if (set(int(w) for w in g["active_nodes"]) & gt_nids)]
                    ben_c = [g for g in sgs if not (set(int(w) for w in g["active_nodes"]) & gt_nids)]
                    picked: list[tuple[str, dict[str, Any]]] = []
                    seen_c: set[int] = set()
                    for g in sorted(gt_c, key=lambda x: -compute_component_scores(x)["R0"])[:4]:
                        if int(g["comp_id"]) not in seen_c:
                            picked.append(("gt", g))
                            seen_c.add(int(g["comp_id"]))
                    for g in sorted(gt_c, key=lambda x: -compute_component_scores(x)["R3"])[:3]:
                        if int(g["comp_id"]) not in seen_c:
                            picked.append(("gt", g))
                            seen_c.add(int(g["comp_id"]))
                    for g in sorted(ben_c, key=lambda x: -compute_component_scores(x)["R0"])[:4]:
                        if int(g["comp_id"]) not in seen_c:
                            picked.append(("benign", g))
                            seen_c.add(int(g["comp_id"]))
                    for g in sorted(ben_c, key=lambda x: -compute_component_scores(x)["R3"])[:2]:
                        if int(g["comp_id"]) not in seen_c:
                            picked.append(("benign", g))
                            seen_c.add(int(g["comp_id"]))
                    for role_c, g in picked:
                        cid = int(g["comp_id"])
                        act = [int(w) for w in g["active_nodes"]]
                        meta_needed.update(act[:5])
                        sc = compute_component_scores(g)
                        n_gt_c = sum(1 for w in act if w in gt_nids)
                        ds_pending_clusters.append({
                            "dataset": ds,
                            "seed": seed,
                            "role": role_c,
                            "comp_id": cid,
                            "n_active": int(g["n_active_nodes"]),
                            "n_tpl": int(g["n_template_edges"]),
                            "n_gt": n_gt_c,
                            "n_fp": int(g["n_active_nodes"]) - n_gt_c,
                            "P": round(sc["P"], 6),
                            "E": round(sc["E"], 6),
                            "M": round(sc["M"], 6),
                            "R0": round(sc["R0"], 6),
                            "R2": round(sc["R2"], 6),
                            "R3": round(sc["R3"], 6),
                            "R4": round(sc["R4"], 6),
                            "R4_log": round(sc["R4_log"], 6),
                            "ranks": {rk: rmaps[rk][cid] for rk in RANKERS},
                            "sample_nids": act[:5],
                        })

            # Save calibration record (will resolve event keys after meta_map is loaded)
            ds_pending_calib.append({
                "dataset": ds,
                "seed": seed,
                "tau_ev_e0": round(tau_ev, 6),
                "k_val": k_val,
                "p99_val_b": round(p99_val_b, 6),
                "egap_best_i": egap_info["best_i"],
                "egap_b_i": round(egap_info["b_i"], 6) if egap_info["b_i"] is not None else "",
                "egap_b_i_plus_1": round(egap_info["b_i_plus_1"], 6) if egap_info["b_i_plus_1"] is not None else "",
                "egap_max_ratio": round(egap_info["max_ratio"], 4) if egap_info["max_ratio"] is not None else "",
                "egap_triggered": egap_info["triggered"],
                "egap_threshold_changed": egap_info["threshold_changed"],
                "tau_ev_gap": round(egap_info["tau_ev_gap"], 6),
                "cs_e5_b_22": round(egap_info["b_22"], 6) if (ds == "CLEARSCOPE_E5" and egap_info["b_22"] is not None) else "",
                "cs_e5_b_23": round(egap_info["b_23"], 6) if (ds == "CLEARSCOPE_E5" and egap_info["b_23"] is not None) else "",
                "tau_high_H0": round(tau_high_h0, 6),
                "H0_first_gt_margin": _gt_margin("R0", tau_high_h0),
                "tau_high_A": round(tau_high_a, 6),
                "A_ctrl_type": ab_cal["A"]["ctrl_type"],
                "A_ctrl_bin": ab_cal["A"]["ctrl_bin"] if ab_cal["A"]["ctrl_bin"] is not None else "",
                "A_ctrl_ev_idx": ab_cal["A"]["ctrl_ev_idx"],
                "A_ctrl_comp_id": ab_cal["A"]["ctrl_comp_id"] if ab_cal["A"]["ctrl_comp_id"] is not None else "",
                "A_first_gt_margin": _gt_margin("R0", tau_high_a),
                "B_val": round(ab_cal["B"]["val"], 6) if ab_cal["B"]["val"] is not None else "",
                "B_ctrl_bin": ab_cal["B"]["bin_id"] if ab_cal["B"]["bin_id"] is not None else "",
                "B_ctrl_ev_idx": ab_cal["B"]["ev_idx"],
                "T_R2": round(ab_cal["T"]["R2"]["tau"], 6) if ab_cal["T"]["R2"]["tau"] is not None else "",
                "R2_ctrl_type": ab_cal["T"]["R2"]["ctrl_type"],
                "R2_ctrl_comp_id": ab_cal["T"]["R2"]["ctrl_comp_id"] if ab_cal["T"]["R2"]["ctrl_comp_id"] is not None else "",
                "R2_first_gt_margin": _gt_margin("R2", ab_cal["T"]["R2"]["tau"]),
                "T_R3": round(ab_cal["T"]["R3"]["tau"], 6) if ab_cal["T"]["R3"]["tau"] is not None else "",
                "R3_ctrl_type": ab_cal["T"]["R3"]["ctrl_type"],
                "R3_ctrl_comp_id": ab_cal["T"]["R3"]["ctrl_comp_id"] if ab_cal["T"]["R3"]["ctrl_comp_id"] is not None else "",
                "R3_first_gt_margin": _gt_margin("R3", ab_cal["T"]["R3"]["tau"]),
                "T_R4": round(ab_cal["T"]["R4"]["tau"], 6) if ab_cal["T"]["R4"]["tau"] is not None else "",
                "R4_ctrl_type": ab_cal["T"]["R4"]["ctrl_type"],
                "R4_ctrl_comp_id": ab_cal["T"]["R4"]["ctrl_comp_id"] if ab_cal["T"]["R4"]["ctrl_comp_id"] is not None else "",
                "R4_first_gt_margin": _gt_margin("R4", ab_cal["T"]["R4"]["tau"]),
                "T_R4_log": round(ab_cal["T"]["R4_log"]["tau"], 6) if ab_cal["T"]["R4_log"]["tau"] is not None else "",
                "R4_log_ctrl_type": ab_cal["T"]["R4_log"]["ctrl_type"],
                "R4_log_ctrl_comp_id": ab_cal["T"]["R4_log"]["ctrl_comp_id"] if ab_cal["T"]["R4_log"]["ctrl_comp_id"] is not None else "",
                "R4_log_first_gt_margin": _gt_margin("R4_log", ab_cal["T"]["R4_log"]["tau"]),
                "W_q_val": round(q_val, 6),
                "W_k_ent": k_ent_val,
                "W_n_val_valid_ent": n_val_valid_ent,
                "W_degraded": w_degraded,
                "W_enabled": w_enabled,
                "W_tau_acc_ent_raw": round(tau_acc_ent_raw, 6),
                "W_tau_acc_ent_eff": round(tau_acc_ent_eff, 6) if math.isfinite(tau_acc_ent_eff) else "NA",
                "W_val_A_max": round(val_A_max, 6),
                "W_tau_wmax_100": round(tau_wmax_100, 6) if math.isfinite(tau_wmax_100) else "NA",
                "W_tau_wmax_105": round(tau_wmax_105, 6) if math.isfinite(tau_wmax_105) else "NA",
            })

            # --- 8. Section 3: E_gap single-variable G11_reset replay (ONLY on threshold-changed cells!) ---
            if egap_info["threshold_changed"]:
                eg_t0 = perf_counter()
                tau_ev_g = float(egap_info["tau_ev_gap"])
                det_g = make_g11_detector()
                assert te_sc32_full is not None

                # Replay VAL G11_reset under tau_ev_gap
                val_res_g = det_g.run_stream(
                    src=val_src,
                    dst=val_dst,
                    t_ns=val_t,
                    event_scores=val_sc64,
                    node_types=node_types,
                    node_template_ids=node_tids,
                    train_tpl_counts=train_tpl_counts,
                    tau_ev=tau_ev_g,
                    tau_high=None,
                    batch_size=2048,
                    flush_at_end=True,
                    use_native_degree_tracker=True,
                )
                val_sgs_g = val_res_g["subgraphs"]
                val_comp_peak_g = (
                    float(max(g["max_active_node_score"] for g in val_sgs_g)) if val_sgs_g else None
                )
                tau_high_h0_g = 1.05 * max(val_comp_peak_g if val_comp_peak_g is not None else 0.0, val_win1h_top2_h0)

                val_pos_g = val_sc64 > 0.0
                val_au_g = np.where(val_pos_g, val_sc64 * val_gu, val_sc64)
                val_av_g = np.where(val_pos_g, val_sc64 * val_gv, val_sc64)
                val_b_g = np.where(val_pos_g, val_sc64 * val_sqrt_g, val_sc64)
                ab_cal_g = calibrate_val_A_and_B(
                    val_t=val_t,
                    val_b=val_b_g,
                    val_au=val_au_g,
                    val_av=val_av_g,
                    tau_ev=tau_ev_g,
                    tau_high_h0=tau_high_h0_g,
                    val_qual_subgraphs=val_sgs_g,
                )
                del val_pos_g, val_au_g, val_av_g, val_b_g, val_sc32, val_sc64

                # Replay TEST G11_reset under tau_ev_gap
                te_sc64_g = te_sc32_full.astype(np.float64, copy=False)
                te_res_g = det_g.run_stream(
                    src=te_src,
                    dst=te_dst,
                    t_ns=te_t,
                    event_scores=te_sc64_g,
                    node_types=node_types,
                    node_template_ids=node_tids,
                    train_tpl_counts=train_tpl_counts,
                    tau_ev=tau_ev_g,
                    tau_high=tau_high_h0_g,
                    batch_size=2048,
                    flush_at_end=True,
                    use_native_degree_tracker=True,
                )
                te_sgs_g = te_res_g["subgraphs"]

                # Compute TEST E_gap candidate GT funnel (Stage 1 / Stage 2 / Stage 3)
                eg_s1_nodes: set[int] = set()
                eg_s2_nodes: set[int] = set()
                chunk_sz = 1_000_000
                for k0 in range(0, te_n_ev, chunk_sz):
                    k1 = min(te_n_ev, k0 + chunk_sz)
                    sc_c = te_sc64_g[k0:k1]
                    su_c = te_src[k0:k1]
                    dv_c = te_dst[k0:k1]
                    gu_c = gamma_lut[su_c]
                    gv_c = gamma_lut[dv_c]
                    p_c = sc_c > 0.0
                    au_c = np.where(p_c, sc_c * gu_c, sc_c)
                    av_c = np.where(p_c, sc_c * gv_c, sc_c)
                    be_c = np.where(p_c, sc_c * np.sqrt(gu_c * gv_c), sc_c)
                    cm = (be_c > tau_ev_g) & (np.maximum(au_c, av_c) > tau_ev_g)
                    if np.any(cm):
                        ci = np.flatnonzero(cm)
                        eg_s1_nodes.update(su_c[ci].tolist())
                        eg_s1_nodes.update(dv_c[ci].tolist())
                        eg_s2_nodes.update(su_c[ci][au_c[ci] > tau_ev_g].tolist())
                        eg_s2_nodes.update(dv_c[ci][av_c[ci] > tau_ev_g].tolist())

                eg_s3_nodes = {int(w) for g in te_sgs_g for w in g["active_nodes"]}
                # Core cluster check (CLEARSCOPE_E5 busybox/sh 3-GT core: {144564, 144568, ...} or top E0 R3 GT comp!)
                e0_top_r3_gt_nodes: set[int] = set()
                if gt_sgs:
                    best_e0_gt_sg = max(gt_sgs, key=lambda g: compute_component_scores(g)["R3"])
                    e0_top_r3_gt_nodes = set(int(w) for w in best_e0_gt_sg["active_nodes"]) & gt_nids
                core_retained_sg = None
                for g in te_sgs_g:
                    act_g = set(int(w) for w in g["active_nodes"])
                    if e0_top_r3_gt_nodes and e0_top_r3_gt_nodes.issubset(act_g):
                        core_retained_sg = {
                            "comp_id": int(g["comp_id"]),
                            "n_active": int(g["n_active_nodes"]),
                            "n_gt": len(act_g & gt_nids),
                            "n_fp": len(act_g - gt_nids),
                            "scores": {k: round(v, 6) for k, v in compute_component_scores(g).items()},
                        }
                        break

                eg_elapsed = round(perf_counter() - eg_t0, 3)
                eg_rss = peak_rss_mib()

                # Evaluate E_gap rules: H0, A, R3, R4, R4_log (NO D/W)
                eg_h0_ts, eg_h0_sdel, eg_h0_nal = comp_alerts_from_subgraphs(te_sgs_g, "R0", tau_high_h0_g)
                eg_a_ts, eg_a_sdel, eg_a_nal = comp_alerts_from_subgraphs(te_sgs_g, "R0", float(ab_cal_g["A"]["tau"]))
                eg_rule_maps: dict[str, tuple[dict[int, int], dict[int, float], int]] = {
                    "H0": (eg_h0_ts, eg_h0_sdel, eg_h0_nal),
                    "A": (eg_a_ts, eg_a_sdel, eg_a_nal),
                }
                for rk in ("R3", "R4", "R4_log"):
                    tj_g = ab_cal_g["T"][rk]
                    if tj_g["fallback_h0"]:
                        eg_rule_maps[rk] = (eg_h0_ts, eg_h0_sdel, eg_h0_nal)
                    else:
                        eg_rule_maps[rk] = comp_alerts_from_subgraphs(te_sgs_g, rk, float(tj_g["tau"]))

                eg_rule_summary = {}
                for rname_g in ("H0", "A", "R3", "R4", "R4_log"):
                    gts, gsdel, gnal = eg_rule_maps[rname_g]
                    mts, msrc, msdel = merge_alert_channels([("comp_egap", gts, gsdel)])
                    ev_g = evaluate_alert_dict(
                        first_ts=mts,
                        first_src=msrc,
                        settle_delay_map=msdel,
                        gt_nids=gt_nids,
                        scen_sets=scen_sets,
                        eval_universe=eval_universe,
                        n_gt_active=n_gt_active,
                        h0_tp_set=h0_tp_set,
                        h0_fp_count=len(h0_fp_set),
                        h0_mcc=h0_mcc,
                        h0_scen_detected=h0_scen_det,
                        h0_first_tp_ts=h0_first_tp_ts,
                        dataset_first_gt_ts=dataset_first_gt_ts,
                    )
                    row_clean = {k: v for k, v in ev_g.items() if not k.startswith("_")}
                    results_cell_rows.append({
                        "row_type": "cell",
                        "track": "E_gap_single_var",
                        "dataset": ds,
                        "seed": seed,
                        "best_epoch": int(met["best_epoch"]),
                        "rule": rname_g,
                        "eval_universe": eval_universe,
                        "n_gt_active": n_gt_active,
                        "egap_replayed": True,
                        "n_alert_sg": gnal,
                        **row_clean,
                        "cell_elapsed_sec": eg_elapsed,
                        "peak_rss_mib": eg_rss,
                    })
                    eg_rule_summary[rname_g] = {
                        "E0_TP": eval_cache[rname_g]["TP"],
                        "E0_FP": eval_cache[rname_g]["FP"],
                        "E0_MCC": eval_cache[rname_g]["MCC"],
                        "Egap_TP": ev_g["TP"],
                        "Egap_FP": ev_g["FP"],
                        "Egap_MCC": ev_g["MCC"],
                        "tau": (
                            round(tau_high_h0_g, 6) if rname_g == "H0"
                            else round(float(ab_cal_g["A"]["tau"]), 6) if rname_g == "A"
                            else (round(float(ab_cal_g["T"][rname_g]["tau"]), 6) if not ab_cal_g["T"][rname_g]["fallback_h0"] else round(tau_high_h0_g, 6))
                        ),
                    }

                eg_record = {
                    "dataset": ds,
                    "seed": seed,
                    "tau_ev_e0": round(tau_ev, 6),
                    "tau_ev_gap": round(tau_ev_g, 6),
                    "e0_n_cand_edges": int(r30_ref["n_cand_edges"]),
                    "egap_n_cand_edges": int(te_res_g["n_candidate_edges"]),
                    "e0_gt_stage1": int(fun_ref["gt_stage1_cand_ep"]),
                    "egap_gt_stage1": len(eg_s1_nodes & gt_nids),
                    "e0_gt_stage2": int(fun_ref["gt_stage2_self_attr"]),
                    "egap_gt_stage2": len(eg_s2_nodes & gt_nids),
                    "e0_gt_stage3": int(fun_ref["gt_stage3_qual_comp"]),
                    "egap_gt_stage3": len(eg_s3_nodes & gt_nids),
                    "e0_n_qual_sg": len(sgs),
                    "egap_n_qual_sg": len(te_sgs_g),
                    "egap_val_n_cand_edges": int(val_res_g["n_candidate_edges"]),
                    "egap_val_n_qual_sg": len(val_sgs_g),
                    "core_gt_nids_checked": sorted(e0_top_r3_gt_nodes),
                    "core_cluster_retained": core_retained_sg is not None,
                    "core_cluster_egap": core_retained_sg,
                    "rules_paired": eg_rule_summary,
                    "replay_elapsed_sec": eg_elapsed,
                    "peak_rss_mib": eg_rss,
                }
                details["egap_replayed_cells"].append(eg_record)
                # Cache replayed E_gap subgraphs & summary
                (OUT_DIR / "cache_egap" / f"{ds}_seed{seed}.json").write_text(
                    json.dumps({
                        "summary": eg_record,
                        "val_subgraphs": val_sgs_g,
                        "test_subgraphs": te_sgs_g,
                    }, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                del te_sc32_full, te_sc64_g, val_res_g, te_res_g
            else:
                # Unchanged cell -> E_gap identical to E0 for H0, A, R3, R4, R4_log
                for rname_g in ("H0", "A", "R3", "R4", "R4_log"):
                    ev_e0 = eval_cache[rname_g]
                    row_clean = {k: v for k, v in ev_e0.items() if not k.startswith("_")}
                    results_cell_rows.append({
                        "row_type": "cell",
                        "track": "E_gap_single_var",
                        "dataset": ds,
                        "seed": seed,
                        "best_epoch": int(met["best_epoch"]),
                        "rule": rname_g,
                        "eval_universe": eval_universe,
                        "n_gt_active": n_gt_active,
                        "egap_replayed": False,
                        "n_alert_sg": comp_rule_maps[rname_g][2],
                        **row_clean,
                        "cell_elapsed_sec": 0.0,
                        "peak_rss_mib": cur_rss,
                    })

            del val_dw, te_dw
            gc.collect()

            print(
                f"  [6B {ds} S{seed}] {perf_counter()-cell_t0:.2f}s | "
                f"H0={eval_cache['H0']['TP']}/{eval_cache['H0']['FP']}({eval_cache['H0']['MCC']:.4f}) "
                f"A={eval_cache['A']['TP']}/{eval_cache['A']['FP']}({eval_cache['A']['MCC']:.4f}) "
                f"R3={eval_cache['R3']['TP']}/{eval_cache['R3']['FP']}({eval_cache['R3']['MCC']:.4f}) "
                f"R4={eval_cache['R4']['TP']}/{eval_cache['R4']['FP']}({eval_cache['R4']['MCC']:.4f}) "
                f"R4log={eval_cache['R4_log']['TP']}/{eval_cache['R4_log']['FP']}({eval_cache['R4_log']['MCC']:.4f}) "
                f"R4log+D+Wj={eval_cache['R4_log+D_A+W_joint']['TP']}/{eval_cache['R4_log+D_A+W_joint']['FP']}({eval_cache['R4_log+D_A+W_joint']['MCC']:.4f}) "
                f"egap_chg={egap_info['threshold_changed']} | rss={peak_rss_mib():.0f}MiB",
                flush=True,
            )

        # Load nodes_meta ONCE per dataset to enrich calibration keys, R3 diffs, and cluster descriptions
        meta_map = load_nodes_meta_subset(cdir / "nodes_meta.tsv.gz", meta_needed)
        for cr in ds_pending_calib:
            a_evi = cr.pop("A_ctrl_ev_idx")
            b_evi = cr.pop("B_ctrl_ev_idx")
            cr["A_ctrl_event_key"] = (
                format_stable_key("VAL", a_evi, val_t, val_src, val_dst, val_rel, meta_map)
                if a_evi is not None else ""
            )
            cr["B_ctrl_event_key"] = (
                format_stable_key("VAL", b_evi, val_t, val_src, val_dst, val_rel, meta_map)
                if b_evi is not None else ""
            )
            calib_rows.append(cr)

        for dr in ds_pending_r3_diffs:
            dr["lost_gt_entities"] = [
                f"{w}({meta_map.get(w, {}).get('type_name','?')}:{meta_map.get(w, {}).get('raw_msg','')[:80]})"
                for w in dr["lost_gt_nids"]
            ]
            dr["recovered_gt_entities"] = [
                f"{w}({meta_map.get(w, {}).get('type_name','?')}:{meta_map.get(w, {}).get('raw_msg','')[:80]})"
                for w in dr["recovered_gt_nids"]
            ]
            details["r3_vs_size_penalty_diffs"].append(dr)

        for cl in ds_pending_clusters:
            nids = cl.pop("sample_nids")
            cl["sample_entities"] = [
                f"{w}({meta_map.get(w, {}).get('type_name','?')}:{meta_map.get(w, {}).get('raw_msg','')[:90]})"
                for w in nids
            ]
            if ds == "THEIA_E3":
                details["theia_e3_gt_vs_qt_clusters"].append(cl)
            elif ds == "CLEARSCOPE_E5":
                details["clearscope_e5_core_vs_font_clusters"].append(cl)

        ds_elapsed = round(perf_counter() - ds_t0, 2)
        details["per_dataset_timing"][ds] = {
            "elapsed_sec": ds_elapsed,
            "peak_rss_mib": peak_rss_mib(),
        }
        print(f"[Dataset {ds} DONE] {ds_elapsed:.2f}s | peak_rss={peak_rss_mib():.1f} MiB", flush=True)

        del val_src, val_dst, val_t, val_rel, te_src, te_dst, te_t, te_rel, val_gu, val_gv, val_sqrt_g
        del node_types, node_tids, gamma_lut, meta_map
        gc.collect()

    # -----------------------------------------------------------------------
    # Aggregate dataset_mean_std & 6-dataset equal-weight macro rows for results_30.csv
    # -----------------------------------------------------------------------
    # Group cell rows by (track, rule)
    track_rule_order: list[tuple[str, str]] = []
    seen_tr: set[tuple[str, str]] = set()
    by_tr_ds: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results_cell_rows:
        tr = (row["track"], row["rule"])
        if tr not in seen_tr:
            seen_tr.add(tr)
            track_rule_order.append(tr)
        by_tr_ds[(row["track"], row["rule"], row["dataset"])].append(row)

    agg_rows: list[dict[str, Any]] = []
    macro_summary_json: list[dict[str, Any]] = []

    for track, rule in track_rule_order:
        ds_means_mcc = []
        ds_means_tp = []
        ds_means_fp = []
        ds_means_prec = []
        ds_means_rec = []
        ds_means_f1 = []
        ds_means_dtp = []
        ds_means_dfp = []
        ds_means_dmcc = []
        total_w = 0
        total_t = 0
        total_l = 0
        total_fp_le_9 = 0
        total_zero = 0
        total_ret_h0 = 0
        total_new_tp = 0
        total_scen_gained = 0
        total_scen_lost = 0

        for ds in ALL_DATASETS:
            rows_d = by_tr_ds[(track, rule, ds)]
            assert len(rows_d) == 5
            tp_m, tp_s = sample_mean_std([r["TP"] for r in rows_d])
            fp_m, fp_s = sample_mean_std([r["FP"] for r in rows_d])
            pr_m, pr_s = sample_mean_std([r["Precision"] for r in rows_d])
            rc_m, rc_s = sample_mean_std([r["Recall"] for r in rows_d])
            f1_m, f1_s = sample_mean_std([r["F1"] for r in rows_d])
            mcc_m, mcc_s = sample_mean_std([r["MCC"] for r in rows_d])
            dtp_m, _ = sample_mean_std([r["delta_tp_vs_h0"] for r in rows_d])
            dfp_m, _ = sample_mean_std([r["delta_fp_vs_h0"] for r in rows_d])
            dmcc_m, _ = sample_mean_std([r["delta_mcc_vs_h0"] for r in rows_d])

            w_cnt = sum(1 for r in rows_d if r["delta_mcc_vs_h0"] > 1e-9)
            l_cnt = sum(1 for r in rows_d if r["delta_mcc_vs_h0"] < -1e-9)
            t_cnt = 5 - w_cnt - l_cnt
            fp9_cnt = sum(1 for r in rows_d if r["fp_le_9"])
            z_cnt = sum(1 for r in rows_d if r["zero_alert"])
            ret_h0_sum = sum(int(r["retained_h0_tp"]) for r in rows_d)
            new_tp_sum = sum(int(r["new_tp_vs_h0"]) for r in rows_d)
            sg_cnt = sum(len(r["scenarios_gained_vs_h0"].split(";")) if r["scenarios_gained_vs_h0"] else 0 for r in rows_d)
            sl_cnt = sum(len(r["scenarios_lost_vs_h0"].split(";")) if r["scenarios_lost_vs_h0"] else 0 for r in rows_d)

            total_w += w_cnt
            total_t += t_cnt
            total_l += l_cnt
            total_fp_le_9 += fp9_cnt
            total_zero += z_cnt
            total_ret_h0 += ret_h0_sum
            total_new_tp += new_tp_sum
            total_scen_gained += sg_cnt
            total_scen_lost += sl_cnt

            ds_means_mcc.append(mcc_m)
            ds_means_tp.append(tp_m)
            ds_means_fp.append(fp_m)
            ds_means_prec.append(pr_m)
            ds_means_rec.append(rc_m)
            ds_means_f1.append(f1_m)
            ds_means_dtp.append(dtp_m)
            ds_means_dfp.append(dfp_m)
            ds_means_dmcc.append(dmcc_m)

            agg_rows.append({
                "row_type": "dataset_mean_std",
                "track": track,
                "dataset": ds,
                "seed": f"W/T/L={w_cnt}/{t_cnt}/{l_cnt}",
                "best_epoch": "",
                "rule": rule,
                "eval_universe": rows_d[0]["eval_universe"],
                "n_gt_active": rows_d[0]["n_gt_active"],
                "egap_replayed": sum(1 for r in rows_d if r["egap_replayed"]),
                "n_alert_sg": round(float(np.mean([r["n_alert_sg"] for r in rows_d])), 2),
                "TP": f"{tp_m:.2f} ± {tp_s:.2f}",
                "FP": f"{fp_m:.2f} ± {fp_s:.2f}",
                "FN": "",
                "TN": "",
                "Precision": f"{pr_m:.4f} ± {pr_s:.4f}",
                "Recall": f"{rc_m:.4f} ± {rc_s:.4f}",
                "F1": f"{f1_m:.4f} ± {f1_s:.4f}",
                "MCC": f"{mcc_m:.4f} ± {mcc_s:.4f}",
                "precision_defined": sum(1 for r in rows_d if r["precision_defined"]),
                "mcc_defined": sum(1 for r in rows_d if r["mcc_defined"]),
                "zero_alert": z_cnt,
                "fp_le_9": fp9_cnt,
                "retained_h0_tp": ret_h0_sum,
                "lost_h0_tp": sum(int(r["lost_h0_tp"]) for r in rows_d),
                "new_tp_vs_h0": new_tp_sum,
                "delta_tp_vs_h0": round(dtp_m, 3),
                "delta_fp_vs_h0": round(dfp_m, 3),
                "delta_mcc_vs_h0": round(dmcc_m, 6),
                "n_scenarios_total": rows_d[0]["n_scenarios_total"],
                "n_scenarios_detected": round(float(np.mean([r["n_scenarios_detected"] for r in rows_d])), 2),
                "scenarios_detected": "",
                "scenarios_gained_vs_h0": sg_cnt,
                "scenarios_lost_vs_h0": sl_cnt,
                "first_alert_ts_ns": "",
                "first_tp_alert_ts_ns": "",
                "first_tp_source": "",
                "first_hit_delay_sec": "",
                "first_hit_settlement_delay_sec": "",
                "delta_first_tp_sec_vs_h0": "",
                "cell_elapsed_sec": "",
                "peak_rss_mib": "",
            })

        # 6-dataset equal-weight macro average
        m_mcc, s_mcc = sample_mean_std(ds_means_mcc)
        m_tp, s_tp = sample_mean_std(ds_means_tp)
        m_fp, s_fp = sample_mean_std(ds_means_fp)
        m_pr, s_pr = sample_mean_std(ds_means_prec)
        m_rc, s_rc = sample_mean_std(ds_means_rec)
        m_f1, s_f1 = sample_mean_std(ds_means_f1)
        m_dtp = round(float(np.mean(ds_means_dtp)), 3)
        m_dfp = round(float(np.mean(ds_means_dfp)), 3)
        m_dmcc = round(float(np.mean(ds_means_dmcc)), 6)

        all_rule_cells = [r for ds in ALL_DATASETS for r in by_tr_ds[(track, rule, ds)]]
        total_scen_all = sum(int(r["n_scenarios_total"]) for r in all_rule_cells)
        total_scen_det = sum(int(r["n_scenarios_detected"]) for r in all_rule_cells)
        hit_delays = [float(r["first_hit_delay_sec"]) for r in all_rule_cells if r["first_hit_delay_sec"] != ""]
        settle_delays = [float(r["first_hit_settlement_delay_sec"]) for r in all_rule_cells if r["first_hit_settlement_delay_sec"] != ""]
        med_hit_delay = round(float(np.median(hit_delays)), 3) if hit_delays else ""
        mean_settle_delay = round(float(np.mean(settle_delays)), 3) if settle_delays else ""

        agg_rows.append({
            "row_type": "macro_6ds",
            "track": track,
            "dataset": "MACRO_6DS",
            "seed": f"W/T/L={total_w}/{total_t}/{total_l}",
            "best_epoch": "",
            "rule": rule,
            "eval_universe": "",
            "n_gt_active": "",
            "egap_replayed": sum(1 for r in all_rule_cells if r["egap_replayed"]),
            "n_alert_sg": "",
            "TP": f"{m_tp:.2f} ± {s_tp:.2f}",
            "FP": f"{m_fp:.2f} ± {s_fp:.2f}",
            "FN": "",
            "TN": "",
            "Precision": f"{m_pr:.4f} ± {s_pr:.4f}",
            "Recall": f"{m_rc:.4f} ± {s_rc:.4f}",
            "F1": f"{m_f1:.4f} ± {s_f1:.4f}",
            "MCC": f"{m_mcc:.4f} ± {s_mcc:.4f}",
            "precision_defined": 30 - total_zero,
            "mcc_defined": 30 - total_zero,
            "zero_alert": total_zero,
            "fp_le_9": total_fp_le_9,
            "retained_h0_tp": total_ret_h0,
            "lost_h0_tp": sum(int(r["lost_h0_tp"]) for r in all_rule_cells),
            "new_tp_vs_h0": total_new_tp,
            "delta_tp_vs_h0": m_dtp,
            "delta_fp_vs_h0": m_dfp,
            "delta_mcc_vs_h0": m_dmcc,
            "n_scenarios_total": total_scen_all,
            "n_scenarios_detected": total_scen_det,
            "scenarios_detected": f"{total_scen_det}/{total_scen_all}",
            "scenarios_gained_vs_h0": total_scen_gained,
            "scenarios_lost_vs_h0": total_scen_lost,
            "first_alert_ts_ns": "",
            "first_tp_alert_ts_ns": "",
            "first_tp_source": "",
            "first_hit_delay_sec": med_hit_delay,
            "first_hit_settlement_delay_sec": mean_settle_delay,
            "delta_first_tp_sec_vs_h0": "",
            "cell_elapsed_sec": "",
            "peak_rss_mib": "",
        })
        macro_summary_json.append({
            "track": track,
            "rule": rule,
            "macro_mcc": m_mcc,
            "macro_mcc_std": s_mcc,
            "macro_tp": m_tp,
            "macro_fp": m_fp,
            "macro_prec": m_pr,
            "macro_rec": m_rc,
            "macro_f1": m_f1,
            "wtl_vs_h0": f"{total_w}/{total_t}/{total_l}",
            "delta_tp": m_dtp,
            "delta_fp": m_dfp,
            "delta_mcc": m_dmcc,
            "fp_le_9_cells": total_fp_le_9,
            "zero_alert_cells": total_zero,
            "retained_h0_tp_sum": total_ret_h0,
            "new_tp_vs_h0_sum": total_new_tp,
            "scen_gained": total_scen_gained,
            "scen_lost": total_scen_lost,
            "per_ds_mcc": {ds: round(ds_means_mcc[i], 4) for i, ds in enumerate(ALL_DATASETS)},
        })

    # Post-hoc dataset means & 6-dataset macro for ranking_posthoc.csv
    ranking_agg_rows: list[dict[str, Any]] = []
    for ds in ALL_DATASETS:
        for rk in RANKERS:
            sub = [r for r in ranking_cell_rows if r["dataset"] == ds and r["ranker"] == rk]
            fgr = [r["first_gt_rank"] for r in sub if r["first_gt_rank"] != ""]
            mfr = [r["min_fp_retain_h0_tp"] for r in sub if r["min_fp_retain_h0_tp"] != ""]
            mfr_d = [r["min_fp_retain_h0_tp_and_all_scen"] for r in sub if r["min_fp_retain_h0_tp_and_all_scen"] != ""]
            row_m: dict[str, Any] = {
                "row_type": "dataset_mean",
                "scope": "POSTHOC_RANKING_ONLY_SEPARATE_FROM_ONLINE",
                "dataset": ds,
                "seed": "mean_5seeds",
                "ranker": rk,
                "n_qual_sg": round(float(np.mean([r["n_qual_sg"] for r in sub])), 2),
                "first_gt_rank": round(float(np.mean(fgr)), 2) if fgr else "",
                "first_gt_tie_size": "",
                "top1_n_comps": round(float(np.mean([r["top1_n_comps"] for r in sub])), 2),
                "top1_TP": round(float(np.mean([r["top1_TP"] for r in sub])), 2),
                "top1_FP": round(float(np.mean([r["top1_FP"] for r in sub])), 2),
                "top1_MCC": round(float(np.mean([r["top1_MCC"] for r in sub])), 6),
                "top3_n_comps": round(float(np.mean([r["top3_n_comps"] for r in sub])), 2),
                "top3_TP": round(float(np.mean([r["top3_TP"] for r in sub])), 2),
                "top3_FP": round(float(np.mean([r["top3_FP"] for r in sub])), 2),
                "top3_MCC": round(float(np.mean([r["top3_MCC"] for r in sub])), 6),
                "min_fp_retain_h0_tp": round(float(np.mean(mfr)), 2) if mfr else "",
                "min_fp_retain_h0_tp_and_all_scen": round(float(np.mean(mfr_d)), 2) if mfr_d else "",
            }
            for b in POSTHOC_BUDGETS:
                row_m[f"TP@FP<={b}"] = round(float(np.mean([r[f"TP@FP<={b}"] for r in sub])), 2)
                row_m[f"FP@FP<={b}"] = round(float(np.mean([r[f"FP@FP<={b}"] for r in sub])), 2)
                row_m[f"MCC@FP<={b}"] = round(float(np.mean([r[f"MCC@FP<={b}"] for r in sub])), 6)
            ranking_agg_rows.append(row_m)

    for rk in RANKERS:
        sub_m = [r for r in ranking_agg_rows if r["row_type"] == "dataset_mean" and r["ranker"] == rk]
        macro_r: dict[str, Any] = {
            "row_type": "macro_6ds",
            "scope": "POSTHOC_RANKING_ONLY_SEPARATE_FROM_ONLINE",
            "dataset": "MACRO_6DS",
            "seed": "macro_6ds",
            "ranker": rk,
            "n_qual_sg": round(float(np.mean([r["n_qual_sg"] for r in sub_m])), 2),
            "first_gt_rank": "",
            "first_gt_tie_size": "",
            "top1_n_comps": round(float(np.mean([r["top1_n_comps"] for r in sub_m])), 2),
            "top1_TP": round(float(np.mean([r["top1_TP"] for r in sub_m])), 2),
            "top1_FP": round(float(np.mean([r["top1_FP"] for r in sub_m])), 2),
            "top1_MCC": round(float(np.mean([r["top1_MCC"] for r in sub_m])), 6),
            "top3_n_comps": round(float(np.mean([r["top3_n_comps"] for r in sub_m])), 2),
            "top3_TP": round(float(np.mean([r["top3_TP"] for r in sub_m])), 2),
            "top3_FP": round(float(np.mean([r["top3_FP"] for r in sub_m])), 2),
            "top3_MCC": round(float(np.mean([r["top3_MCC"] for r in sub_m])), 6),
            "min_fp_retain_h0_tp": "",
            "min_fp_retain_h0_tp_and_all_scen": "",
        }
        for b in POSTHOC_BUDGETS:
            macro_r[f"TP@FP<={b}"] = round(float(np.mean([r[f"TP@FP<={b}"] for r in sub_m])), 2)
            macro_r[f"FP@FP<={b}"] = round(float(np.mean([r[f"FP@FP<={b}"] for r in sub_m])), 2)
            macro_r[f"MCC@FP<={b}"] = round(float(np.mean([r[f"MCC@FP<={b}"] for r in sub_m])), 6)
        ranking_agg_rows.append(macro_r)

    # Write CSV deliverables
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT_DIR / "results_30.csv", results_cell_rows + agg_rows)
    _write_csv(OUT_DIR / "ranking_posthoc.csv", ranking_cell_rows + ranking_agg_rows)
    _write_csv(OUT_DIR / "candidate_and_alert_delta.csv", delta_rows)
    _write_csv(OUT_DIR / "calibration.csv", calib_rows)

    total_elapsed = round(perf_counter() - t_global, 2)
    final_rss = peak_rss_mib()
    details["macro_summary"] = macro_summary_json
    details["total_elapsed_sec"] = total_elapsed
    details["peak_rss_mib"] = final_rss
    (OUT_DIR / "stage6b_details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[STAGE 6B ALL 30 CELLS DONE] elapsed={total_elapsed}s peak_rss={final_rss} MiB", flush=True)


if __name__ == "__main__":
    main()
