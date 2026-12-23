#!/usr/bin/env python3
"""MSTC-PIDS · Stage 7 Mainline 1: Six-Dataset 5-Seed Node Behavior Distribution Probe (Pure CPU).

Runs:
  --mode pilot : THEIA_E3 S0 + CLEARSCOPE_E5 S0 (throughput, memory & full 30-cell ETA validation)
  --mode full  : All 6 datasets x 5 seeds (S0..S4) with per-dataset disk checkpointing & resume

Reuses read-only frozen artifacts from:
  - P3: experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1/
  - 6B: experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/
  - 6C: experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1/
  - Upstream kernels: experiments/stage9g/mstc_stage7_probe.py (via stage7_probe_core.py)

Writes under experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1/:
  - cache/signal_B_<DS>.npz & signal_B_<DS>_meta.json  (computed once per dataset, reused across 5 seeds)
  - cache/probe_ds_<DS>.json                            (per-dataset 5-seed checkpoint for resume)
  - cache/pilot_summary.json                            (pilot throughput & ETA)
  - probe_30.csv                                        (all 30-cell rows + 3-tier summaries)
  - stage7_probe_details.json                           (complete structured diagnostics & audits)
"""
from __future__ import annotations

import argparse
import csv
import gc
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
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

# Read-only code paths
WT = Path(".").resolve()
S6B_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/scripts").resolve()
S6C_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1/scripts").resolve()
SCRIPT_DIR = Path(__file__).resolve().parent

for _p in (str(WT / "src"), str(WT), str(S6B_SCRIPTS), str(S6C_SCRIPTS), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_stage6b_all30 import (  # noqa: E402
    ALL_DATASETS,
    SEEDS,
    build_gamma_lut,
    comp_alerts_from_subgraphs,
    load_chunked_scores,
    merge_alert_channels,
)
from stage6c_core import (  # noqa: E402
    calibrate_val_A_and_B,
    detect_egap_g2,
    run_joint_D_and_W6c_stream,
)
from stage7_probe_core import (  # noqa: E402
    binary_metrics_full,
    boundary_tie_signatures,
    calibrate_channel_safe,
    compute_signal_A_from_arrays,
    fit_signal_B_train,
    fp_pruning_report,
    mcc,
    rank_report,
    run_stage7_core_self_tests,
    score_signal_B_split,
    val_cut,
)

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6B_ROOT = ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"
S6C_ROOT = ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"
OUT_DIR = ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
CACHE_DIR = OUT_DIR / "cache"

SCORE_NAMES_6 = ("A", "B", "ZA", "ZB", "F", "F_log")
SCORE_NAMES_CAL4 = ("ZA", "ZB", "F", "F_log")
BUDGET_NAMES = ("k_ent", "val_1e3", "val_1e4")
WEAK_CHOICES = ("None", "W0", "W_half", "W_ent", "W_select")
STRONG_THRS = ("T3", "T_floor")


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def load_reference_tables() -> tuple[dict[tuple[str, str, str, int], dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    s6c_cells: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    with (S6C_ROOT / "results_30.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["row_type"] == "cell":
                s6c_cells[(row["track"], row["rule"], row["dataset"], int(row["seed"]))] = row
    p3_funnel: dict[tuple[str, int], dict[str, Any]] = {}
    with (P3_ROOT / "gt_funnel.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p3_funnel[(row["dataset"], int(row["seed"]))] = row
    return s6c_cells, p3_funnel


def get_or_compute_signal_B(
    *,
    ds: str,
    cdir: Path,
    node_types: np.ndarray,
    node_tids: np.ndarray,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_rel: np.ndarray,
    val_t: np.ndarray,
    val_active: np.ndarray,
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_rel: np.ndarray,
    te_t: np.ndarray,
    te_active: np.ndarray,
    force_recompute: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute Signal B ONCE per dataset (after verifying cross-seed template & stream invariance)
    and persist to cache/signal_B_<DS>.npz for reuse across all 5 seeds and resumed runs.
    """
    npz_path = CACHE_DIR / f"signal_B_{ds}.npz"
    meta_path = CACHE_DIR / f"signal_B_{ds}_meta.json"
    if npz_path.exists() and meta_path.exists() and not force_recompute:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as z:
            data = {k: z[k] for k in z.files}
        assert data["val_B"].size == val_active.size and data["test_B"].size == te_active.size
        print(f"[Signal B CACHE HIT] {ds} | n_vocab={meta['n_vocab']} n_tr_ctx={meta['n_tr_ctx']}", flush=True)
        return data, meta

    t0 = perf_counter()
    with np.load(cdir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
        tr_rel = tr["edge_type_index"].astype(np.int8, copy=False)
        tr_t = tr["t"].astype(np.int64, copy=False)
    n_tr_ev = int(tr_src.size)

    t_fit0 = perf_counter()
    mod_B = fit_signal_B_train(
        tr_src=tr_src, tr_dst=tr_dst, tr_rel=tr_rel, tr_t=tr_t,
        node_types=node_types, node_tids=node_tids,
    )
    t_fit = perf_counter() - t_fit0
    del tr_src, tr_dst, tr_rel, tr_t
    gc.collect()

    t_va0 = perf_counter()
    val_B = score_signal_B_split(
        src=val_src, dst=val_dst, rel=val_rel, t_ns=val_t,
        node_types=node_types, node_tids=node_tids,
        active_nodes=val_active, model_B=mod_B,
    )
    t_va = perf_counter() - t_va0

    t_te0 = perf_counter()
    te_B = score_signal_B_split(
        src=te_src, dst=te_dst, rel=te_rel, t_ns=te_t,
        node_types=node_types, node_tids=node_tids,
        active_nodes=te_active, model_B=mod_B,
    )
    t_te = perf_counter() - t_te0
    t_tot = perf_counter() - t0

    tot_ev = n_tr_ev + int(val_src.size) + int(te_src.size)
    meta = {
        "dataset": ds,
        "n_vocab": int(mod_B["n_vocab"]),
        "obs_raw_y": [int(x) for x in mod_B["obs_raw_y"].tolist()],
        "n_tr_ctx": int(mod_B["n_tr_ctx"]),
        "n_tr_windows": int(mod_B["n_tr_windows"]),
        "n_tr_nonempty_node_wins": int(mod_B["n_tr_nonempty_node_wins"]),
        "n_val_windows": int(val_B["n_windows"]),
        "n_val_nonempty_node_wins": int(val_B["n_nonempty_node_wins"]),
        "n_val_unk_dedup_mass": int(val_B["n_unk_dedup_mass"]),
        "n_test_windows": int(te_B["n_windows"]),
        "n_test_nonempty_node_wins": int(te_B["n_nonempty_node_wins"]),
        "n_test_unk_dedup_mass": int(te_B["n_unk_dedup_mass"]),
        "n_tr_events": n_tr_ev,
        "n_val_events": int(val_src.size),
        "n_test_events": int(te_src.size),
        "elapsed_fit_sec": round(t_fit, 3),
        "elapsed_val_sec": round(t_va, 3),
        "elapsed_test_sec": round(t_te, 3),
        "elapsed_total_sec": round(t_tot, 3),
        "throughput_ev_per_sec": round(tot_ev / max(1e-6, t_tot), 1),
        "peak_rss_mib": peak_rss_mib(),
    }

    data = {
        "val_B": val_B["B"],
        "val_w": val_B["active_wins"],
        "val_peak_win_ts": val_B["peak_win_ts"],
        "val_peak_h_mass": val_B["peak_h_mass"],
        "test_B": te_B["B"],
        "test_w": te_B["active_wins"],
        "test_peak_win_ts": te_B["peak_win_ts"],
        "test_peak_h_mass": te_B["peak_h_mass"],
        "test_peak_sig1": te_B["peak_sig1"],
        "test_peak_sig2": te_B["peak_sig2"],
    }
    np.savez(npz_path, **data)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del mod_B, val_B, te_B
    gc.collect()
    print(
        f"[Signal B BUILT] {ds} | ev={tot_ev:,} elapsed={t_tot:.2f}s ({meta['throughput_ev_per_sec']:,.0f} ev/s) "
        f"| n_vocab={meta['n_vocab']} n_tr_ctx={meta['n_tr_ctx']:,} unk_te={meta['n_test_unk_dedup_mass']:,} "
        f"rss={meta['peak_rss_mib']:.1f} MiB",
        flush=True,
    )
    return data, meta


def reconstruct_track_6c(
    *,
    tau_ev: float,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_t: np.ndarray,
    val_rel: np.ndarray,
    val_b: np.ndarray,
    val_au: np.ndarray,
    val_av: np.ndarray,
    val_qual_sgs: list[dict[str, Any]],
    val_win1h_top2_h0: float,
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_t: np.ndarray,
    te_rel: np.ndarray,
    te_pf_idx: np.ndarray,
    te_pf_b: np.ndarray,
    te_pf_au: np.ndarray,
    te_pf_av: np.ndarray,
    test_sgs: list[dict[str, Any]],
    node_tids: np.ndarray,
    p99_val_b: float,
) -> dict[str, Any]:
    """Exact Stage 6C calibration + single-pass D_A & W reconstruction for one track (E0 or G2),
    also recording VAL-side H alerts (H_val = comp(R3 > T_floor) | D_A_val | W_half_val) for Section 3.3.
    """
    val_comp_peak = float(max(g["max_active_node_score"] for g in val_qual_sgs)) if val_qual_sgs else None
    tau_high_h0 = 1.05 * max(val_comp_peak if val_comp_peak is not None else 0.0, val_win1h_top2_h0)

    ab_cal = calibrate_val_A_and_B(
        val_t=val_t, val_b=val_b, val_au=val_au, val_av=val_av,
        tau_ev=tau_ev, tau_high_h0=tau_high_h0, val_qual_subgraphs=val_qual_sgs,
    )
    tau_high_a = float(ab_cal["A"]["tau"])
    t3_info = ab_cal["T"]["R3"]
    t3_tau = tau_high_h0 if t3_info["fallback_h0"] else float(t3_info["tau"])
    t_floor_tau = max(t3_tau, 0.5 * tau_high_a)
    select_cond = bool(tau_ev > 0.5 * tau_high_a)

    val_cand_mask = (val_b > tau_ev) & (np.maximum(val_au, val_av) > tau_ev)
    vc_idx = np.flatnonzero(val_cand_mask)
    val_self_set: set[int] = set()
    if vc_idx.size > 0:
        val_self_set.update(val_src[vc_idx[val_au[vc_idx] > tau_ev]].tolist())
        val_self_set.update(val_dst[vc_idx[val_av[vc_idx] > tau_ev]].tolist())
    k_ent = len(val_self_set)

    q_val = min(p99_val_b, tau_ev)
    val_pf_idx = np.flatnonzero(val_b > q_val)

    val_dw1 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], rel=val_rel[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, tau_ev=tau_ev, q_val=q_val,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=True, w_variant_configs=None,
    )
    ent_A_val = val_dw1["W"]["entity_A_peak"]
    ent_U_val = val_dw1["W"]["entity_U_valid_peak"]
    n_valid = len(ent_A_val)

    val_A_desc = np.sort(np.fromiter(ent_A_val.values(), dtype=np.float64))[::-1] if n_valid > 0 else np.empty(0)
    val_U_desc = np.sort(np.fromiter(ent_U_val.values(), dtype=np.float64))[::-1] if n_valid > 0 else np.empty(0)
    val_A_max = float(val_A_desc[0]) if n_valid > 0 else 0.0
    val_U_max = float(val_U_desc[0]) if n_valid > 0 else 0.0

    sparse_val = bool((n_valid < k_ent) or (k_ent == 0))
    h_w0 = float(tau_ev)
    h_whalf = max(float(tau_ev), 0.5 * tau_high_a)

    if not sparse_val:
        tau_acc_ent_run = float(val_A_desc[k_ent - 1])
        u_k = float(val_U_desc[k_ent - 1])
        h_went_run = max(float(tau_ev), u_k)
    else:
        tau_acc_ent_run = val_A_max if n_valid > 0 else float("inf")
        h_went_run = max(float(tau_ev), val_U_max)

    w_cfgs = {
        "W0": (tau_acc_ent_run, h_w0),
        "W_half": (tau_acc_ent_run, h_whalf),
        "W_ent": (tau_acc_ent_run, h_went_run),
    }

    # VAL Pass 2: exact VAL-side H alerts (needed for Section 3.3 in-H VAL threshold reference!)
    val_dw2 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], rel=val_rel[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, tau_ev=tau_ev, q_val=q_val,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=False, w_variant_configs={"W_half": w_cfgs["W_half"]},
    )
    val_comp_tf_ts, _, _ = comp_alerts_from_subgraphs(val_qual_sgs, "R3", t_floor_tau)
    val_da_nids = set(val_dw1["D_A"]["first_ts"].keys())
    val_whalf_nids = set(val_dw2["W"]["variants"]["W_half"]["first_ts"].keys()) if not sparse_val else set()
    val_H_nids = set(val_comp_tf_ts.keys()) | val_da_nids | val_whalf_nids

    # TEST single-pass D_A + shared W
    if te_pf_b.size > 0 and float(np.min(te_pf_b)) <= q_val:
        pm = te_pf_b > q_val
        t_idx, t_b, t_au, t_av = te_pf_idx[pm], te_pf_b[pm], te_pf_au[pm], te_pf_av[pm]
    else:
        t_idx, t_b, t_au, t_av = te_pf_idx, te_pf_b, te_pf_au, te_pf_av

    te_dw = run_joint_D_and_W6c_stream(
        ev_indices=t_idx,
        src=te_src[t_idx], dst=te_dst[t_idx], rel=te_rel[t_idx], t_ns=te_t[t_idx],
        b_e=t_b, a_u=t_au, a_v=t_av,
        node_tids=node_tids, tau_ev=tau_ev, q_val=q_val,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=True, w_variant_configs=w_cfgs,
    )

    d_a_ts = te_dw["D_A"]["first_ts"]
    w_raw_ts = {vn: te_dw["W"]["variants"][vn]["first_ts"] for vn in ("W0", "W_half", "W_ent")}
    if not sparse_val:
        w_direct_ts = {
            "None": {},
            "W0": w_raw_ts["W0"],
            "W_half": w_raw_ts["W_half"],
            "W_ent": w_raw_ts["W_ent"],
            "W_select": w_raw_ts["W0"] if select_cond else {},
        }
    else:
        w_direct_ts = {k: {} for k in WEAK_CHOICES}

    t3_ts, t3_sdel, _ = comp_alerts_from_subgraphs(test_sgs, "R3", t3_tau)
    tf_ts, tf_sdel, _ = comp_alerts_from_subgraphs(test_sgs, "R3", t_floor_tau)

    return {
        "tau_ev": tau_ev,
        "k_ent": k_ent,
        "n_valid": n_valid,
        "sparse_val": sparse_val,
        "val_H_nids": val_H_nids,
        "val_whalf_nids": val_whalf_nids,
        "comp_T3": set(t3_ts.keys()),
        "comp_T_floor": set(tf_ts.keys()),
        "D_A": set(d_a_ts.keys()),
        "W_direct": {k: set(v.keys()) for k, v in w_direct_ts.items()},
        "W_raw_W0": set(w_raw_ts["W0"].keys()),
    }


def _to_active_mask(node_set: set[int], active_nodes: np.ndarray) -> np.ndarray:
    if not node_set:
        return np.zeros(active_nodes.size, dtype=bool)
    arr = np.fromiter(node_set, dtype=np.int64)
    pos = np.searchsorted(active_nodes, arr)
    ok = (pos < active_nodes.size) & (active_nodes[np.minimum(pos, active_nodes.size - 1)] == arr)
    mask = np.zeros(active_nodes.size, dtype=bool)
    mask[pos[ok]] = True
    return mask


def _expected_seg_hits_at_k(
    scores: np.ndarray,
    gt_seg_mask: np.ndarray,
    ks: tuple[int, ...] = (20, 50, 100),
) -> dict[str, float]:
    """Expected hits of a specific GT subset (e.g. CLEARSCOPE_E5 segment or CLEARSCOPE_E3 40 files)
    inside full-universe Top-K (respecting exact ties identically to rank_report)."""
    order = np.argsort(scores, kind="stable")[::-1]
    s = scores[order]
    z = gt_seg_mask[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]) + 1, s.size]
    out: dict[str, float] = {}
    for k in ks:
        used = min(k, s.size)
        j = int(np.searchsorted(ends, used))
        l = int(ends[j - 1]) if j else 0
        r = int(ends[j])
        exp_val = float(z[:l].sum() + (used - l) / (r - l) * z[l:r].sum())
        out[f"tp{k}"] = round(exp_val, 6)
    return out


def _best_and_median_rank_of_subset(scores: np.ndarray, sub_mask: np.ndarray) -> dict[str, Any]:
    """Compute exact 1-based tie-averaged (midrank) & strict-greater rank stats of sub_mask in full universe."""
    idx = np.flatnonzero(sub_mask)
    if idx.size == 0:
        return {"n": 0}
    s_sub = scores[idx]
    # For each node in sub_mask: strictly greater count + 1 .. greater-or-equal count
    # Efficient via sorting full scores once
    s_sorted = np.sort(scores)  # ascending
    n = int(scores.size)
    gt_cnt = n - np.searchsorted(s_sorted, s_sub, side="right")
    ge_cnt = n - np.searchsorted(s_sorted, s_sub, side="left")
    mid_rank = gt_cnt + 0.5 * (ge_cnt - gt_cnt + 1.0)
    tie_sz = ge_cnt - gt_cnt
    return {
        "n": int(idx.size),
        "best_strict_rank": int(np.min(gt_cnt) + 1),
        "best_mid_rank": round(float(np.min(mid_rank)), 2),
        "median_mid_rank": round(float(np.median(mid_rank)), 2),
        "worst_mid_rank": round(float(np.max(mid_rank)), 2),
        "max_tie_block_among_sub": int(np.max(tie_sz)),
        "median_tie_block_among_sub": round(float(np.median(tie_sz)), 2),
        "n_in_top100_strict": int(np.sum(ge_cnt <= 100)),
        "n_in_top1000_mid": int(np.sum(mid_rank <= 1000.0)),
    }


def run_dataset_probe(
    *,
    ds: str,
    seeds: tuple[int, ...],
    s6c_cells: dict[tuple[str, str, str, int], dict[str, Any]],
    p3_funnel: dict[tuple[str, int], dict[str, Any]],
    save_ds_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run Signal B (once per dataset) + Signal A + Stage 6C mask parity + 6-score calibration
    + 3 ranking experiments + binary detection for the specified seeds of dataset `ds`.
    """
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
    num_nodes = int(node_types.size)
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

    val_active = np.unique(np.concatenate([val_src, val_dst]))
    te_active = np.unique(np.concatenate([te_src, te_dst]))
    assert int(te_active.size) == eval_universe
    n_val_active = int(val_active.size)

    val_types = node_types[val_active]
    te_types = node_types[te_active]
    gt_mask = _to_active_mask(gt_nids, te_active)
    assert int(gt_mask.sum()) == n_gt_active
    scen_masks = {sn: _to_active_mask(s_nids, te_active) for sn, s_nids in scen_sets.items()}

    # Cross-seed invariance verification: all seeds read identical compact_val/test & node_template_ids
    for s_chk in SEEDS:
        rdir_chk = P3_ROOT / "runs" / ds / f"seed_{s_chk}"
        vmf = json.loads((rdir_chk / "eval/val_scores/scores_manifest.json").read_text(encoding="utf-8"))
        tmf = json.loads((rdir_chk / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
        assert int(vmf["num_events"]) == int(val_src.size), f"{ds} S{s_chk} VAL event count drift!"
        assert int(tmf["num_events"]) == int(te_src.size), f"{ds} S{s_chk} TEST event count drift!"

    # Signal B (once per dataset, cached to disk)
    sigB_data, sigB_meta = get_or_compute_signal_B(
        ds=ds, cdir=cdir, node_types=node_types, node_tids=node_tids,
        val_src=val_src, val_dst=val_dst, val_rel=val_rel, val_t=val_t, val_active=val_active,
        te_src=te_src, te_dst=te_dst, te_rel=te_rel, te_t=te_t, te_active=te_active,
    )
    val_B = sigB_data["val_B"]
    val_w = sigB_data["val_w"]
    te_B = sigB_data["test_B"]
    te_w = sigB_data["test_w"]
    te_sig1 = sigB_data["test_peak_sig1"]
    te_sig2 = sigB_data["test_peak_sig2"]

    # Calibrate Signal B ONCE per dataset (it is identical across all 5 seeds!)
    cal_B = calibrate_channel_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=te_B, t_test=te_types, w_test=te_w, min_n=100,
    )
    assert np.all(cal_B["v_ok"]) and np.all(cal_B["t_ok"])
    cal_B_audit_summary = Counter(a["source"] for a in cal_B["audit"])

    # Special CLEARSCOPE_E3 40 single-template GT files metadata
    cs3_static_info: dict[str, Any] = {}
    cs3_gt_file_mask = np.zeros(eval_universe, dtype=bool)
    cs3_subj_mask = np.zeros(eval_universe, dtype=bool)
    if ds == "CLEARSCOPE_E3":
        subj_nid = 282354
        file_gt_nids = sorted(gt_nids - {subj_nid})
        cs3_gt_file_mask = _to_active_mask(set(file_gt_nids), te_active)
        cs3_subj_mask = _to_active_mask({subj_nid}, te_active)
        assert int(cs3_gt_file_mask.sum()) == 40 and int(cs3_subj_mask.sum()) == 1
        f_tids = node_tids[np.array(file_gt_nids, dtype=np.int64)]
        tid_cnt = Counter(int(x) for x in f_tids.tolist())
        dominant_tids = sorted(tid_cnt.keys())
        te_tids = node_tids[te_active]
        same_tpl_all = np.isin(te_tids, dominant_tids)
        # Also inspect B and active window count of the 40 GT files
        cs3_static_info = {
            "n_gt_files": len(file_gt_nids),
            "unique_template_ids_among_40_files": {str(k): int(v) for k, v in tid_cnt.items()},
            "n_test_active_nodes_sharing_those_templates": int(same_tpl_all.sum()),
            "n_non_gt_nodes_sharing_those_templates": int((same_tpl_all & ~gt_mask).sum()),
            "gt_files_active_wins_hist": {str(k): int(v) for k, v in Counter(te_w[cs3_gt_file_mask].tolist()).items()},
            "gt_files_peak_h_mass_hist": {str(k): int(v) for k, v in Counter(sigB_data["test_peak_h_mass"][cs3_gt_file_mask].tolist()).items()},
            "gt_files_B_min_med_max": [
                round(float(np.min(te_B[cs3_gt_file_mask])), 6),
                round(float(np.median(te_B[cs3_gt_file_mask])), 6),
                round(float(np.max(te_B[cs3_gt_file_mask])), 6),
            ],
            "gt_files_ZB_min_med_max": [
                round(float(np.min(cal_B["zt_rank"][cs3_gt_file_mask])), 6),
                round(float(np.median(cal_B["zt_rank"][cs3_gt_file_mask])), 6),
                round(float(np.max(cal_B["zt_rank"][cs3_gt_file_mask])), 6),
            ],
            "gt_files_unique_B_signatures": int(
                np.unique(
                    np.core.records.fromarrays([te_sig1[cs3_gt_file_mask], te_sig2[cs3_gt_file_mask]], names="a,b")
                ).size
            ),
            "subj_282354_B": round(float(te_B[cs3_subj_mask][0]), 6),
            "subj_282354_ZB": round(float(cal_B["zt_rank"][cs3_subj_mask][0]), 6),
            "subj_282354_active_wins": int(te_w[cs3_subj_mask][0]),
        }

    val_gu = gamma_lut[val_src]
    val_gv = gamma_lut[val_dst]
    val_sqrt_g = np.sqrt(val_gu * val_gv)

    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        cell_t0 = perf_counter()
        rdir = P3_ROOT / "runs" / ds / f"seed_{seed}"
        cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
        fg = json.loads((rdir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
        cal = cal_mf["calibration"]
        sgs_e0 = fg["subgraphs_sorted_by_peak"]
        val_qual_sgs_e0 = cal["val_subgraphs"]
        tau_ev_e0 = float(cal["tau_ev"])
        k_val = int(cal["tau_ev_meta"]["val_k_budget"])
        val_win1h_top2_h0 = float(cal["val_win1h_top2"])

        # 1. VAL scores -> Signal A_val, logA_val, val_b, val_au, val_av
        val_sc32 = load_chunked_scores(rdir / "eval/val_scores")
        val_sc64 = val_sc32.astype(np.float64, copy=False)
        val_pos = val_sc64 > 0.0
        val_au = np.where(val_pos, val_sc64 * val_gu, val_sc64)
        val_av = np.where(val_pos, val_sc64 * val_gv, val_sc64)
        val_b = np.where(val_pos, val_sc64 * val_sqrt_g, val_sc64)
        val_A, val_logA = compute_signal_A_from_arrays(
            src=val_src, dst=val_dst, sc32_or_64=val_sc64,
            gamma_lut=gamma_lut, num_nodes=num_nodes, active_nodes=val_active,
        )
        p99_val_b = float(np.quantile(val_b, 0.99))
        g2_info = detect_egap_g2(val_b, tau_ev_e0, k_val, p99_val_b)
        tau_ev_g2 = float(g2_info["tau_ev_g2"])
        q_scan = min(min(p99_val_b, tau_ev_e0), min(p99_val_b, tau_ev_g2))
        g2_changed = bool(g2_info["threshold_changed_vs_e0"])

        # 2. SINGLE PASS over TEST scores -> Signal A_test + logA_test + cand_e0 + cand_g2 + prefilter for 6C D_A/W
        te_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
        peak_a_te = np.full(num_nodes, -np.inf, dtype=np.float64)
        cand_e0_nodes = np.zeros(num_nodes, dtype=bool)
        cand_g2_nodes = np.zeros(num_nodes, dtype=bool)

        pf_idx_parts: list[np.ndarray] = []
        pf_b_parts: list[np.ndarray] = []
        pf_au_parts: list[np.ndarray] = []
        pf_av_parts: list[np.ndarray] = []

        for ch in te_mf["chunks"]:
            c0, c1 = int(ch["start"]), int(ch["end"])
            with np.load(rdir / "eval/test_scores" / ch["file"]) as z:
                sc64_c = z["loss_type"].astype(np.float64, copy=False)
            su = te_src[c0:c1]
            dv = te_dst[c0:c1]
            gu = gamma_lut[su]
            gv = gamma_lut[dv]
            pos = sc64_c > 0.0
            au_c = np.where(pos, sc64_c * gu, sc64_c)
            av_c = np.where(pos, sc64_c * gv, sc64_c)
            be_c = np.where(pos, sc64_c * np.sqrt(gu * gv), sc64_c)

            # Signal A: STRICT per-endpoint self-attribution (ZERO cross-endpoint copy!)
            np.maximum.at(peak_a_te, su, au_c)
            np.maximum.at(peak_a_te, dv, av_c)

            # Stage-2 self-attributed candidate masks (E0 and G2)
            m_e0 = be_c > tau_ev_e0
            if np.any(m_e0):
                i_e0 = np.flatnonzero(m_e0)
                su_e0, dv_e0 = su[i_e0], dv[i_e0]
                au_e0, av_e0 = au_c[i_e0], av_c[i_e0]
                cand_e0_nodes[su_e0[au_e0 > tau_ev_e0]] = True
                cand_e0_nodes[dv_e0[av_e0 > tau_ev_e0]] = True
            if g2_changed:
                m_g2 = be_c > tau_ev_g2
                if np.any(m_g2):
                    i_g2 = np.flatnonzero(m_g2)
                    su_g2, dv_g2 = su[i_g2], dv[i_g2]
                    au_g2, av_g2 = au_c[i_g2], av_c[i_g2]
                    cand_g2_nodes[su_g2[au_g2 > tau_ev_g2]] = True
                    cand_g2_nodes[dv_g2[av_g2 > tau_ev_g2]] = True

            # Prefilter for Stage 6C D_A & W reconstruction
            pm = be_c > q_scan
            if np.any(pm):
                pi = np.flatnonzero(pm)
                pf_idx_parts.append(pi + c0)
                pf_b_parts.append(be_c[pi].copy())
                pf_au_parts.append(au_c[pi].copy())
                pf_av_parts.append(av_c[pi].copy())

        te_A = peak_a_te[te_active]
        te_logA = np.where(np.isfinite(te_A), np.log1p(np.maximum(0.0, te_A)), np.nan)
        cand_e0_mask = cand_e0_nodes[te_active]
        cand_g2_mask = cand_g2_nodes[te_active] if g2_changed else cand_e0_mask.copy()
        del peak_a_te, cand_e0_nodes, cand_g2_nodes

        # Verify Stage-2 E0 candidate parity against P3 gt_funnel.csv!
        fun_ref = p3_funnel[(ds, seed)]
        assert int(cand_e0_mask.sum()) == int(fun_ref["all_self_attr_nodes"]), (
            f"{ds} S{seed} cand_e0 size mismatch: {cand_e0_mask.sum()} vs {fun_ref['all_self_attr_nodes']}"
        )
        assert int((cand_e0_mask & gt_mask).sum()) == int(fun_ref["gt_stage2_self_attr"]), (
            f"{ds} S{seed} cand_e0 GT mismatch: {(cand_e0_mask & gt_mask).sum()} vs {fun_ref['gt_stage2_self_attr']}"
        )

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

        # 3. Reconstruct exact Stage 6C masks (E0 & G2, using frozen cache_egap & cache_g2!)
        e0_rec = reconstruct_track_6c(
            tau_ev=tau_ev_e0,
            val_src=val_src, val_dst=val_dst, val_t=val_t, val_rel=val_rel,
            val_b=val_b, val_au=val_au, val_av=val_av,
            val_qual_sgs=val_qual_sgs_e0, val_win1h_top2_h0=val_win1h_top2_h0,
            te_src=te_src, te_dst=te_dst, te_t=te_t, te_rel=te_rel,
            te_pf_idx=te_pf_idx, te_pf_b=te_pf_b, te_pf_au=te_pf_au, te_pf_av=te_pf_av,
            test_sgs=sgs_e0, node_tids=node_tids, p99_val_b=p99_val_b,
        )
        if not g2_changed:
            g2_rec = e0_rec
        else:
            if g2_info["tau_ev_source"] == "G1":
                cp = S6B_ROOT / "cache_egap" / f"{ds}_seed{seed}.json"
            else:
                cp = S6C_ROOT / "cache_g2" / f"{ds}_seed{seed}.json"
            cached = json.loads(cp.read_text(encoding="utf-8"))
            g2_rec = reconstruct_track_6c(
                tau_ev=tau_ev_g2,
                val_src=val_src, val_dst=val_dst, val_t=val_t, val_rel=val_rel,
                val_b=val_b, val_au=val_au, val_av=val_av,
                val_qual_sgs=cached["val_subgraphs"], val_win1h_top2_h0=val_win1h_top2_h0,
                te_src=te_src, te_dst=te_dst, te_t=te_t, te_rel=te_rel,
                te_pf_idx=te_pf_idx, te_pf_b=te_pf_b, te_pf_au=te_pf_au, te_pf_av=te_pf_av,
                test_sgs=cached["test_subgraphs"], node_tids=node_tids, p99_val_b=p99_val_b,
            )
        del val_sc32, val_sc64, val_pos, val_au, val_av, val_b
        del te_pf_idx, te_pf_b, te_pf_au, te_pf_av

        # Build exact TEST boolean masks for S, H, H \ S, All_6B, Union20
        S_nids = g2_rec["comp_T_floor"] | g2_rec["D_A"]
        H_nids = S_nids | g2_rec["W_direct"]["W_half"]
        all6b_nids = e0_rec["comp_T3"] | e0_rec["D_A"] | e0_rec["W_raw_W0"]
        union20_nids: set[int] = set()
        for tr_r in (e0_rec, g2_rec):
            union20_nids |= tr_r["comp_T3"] | tr_r["comp_T_floor"] | tr_r["D_A"]
            for wch in WEAK_CHOICES:
                union20_nids |= tr_r["W_direct"][wch]

        S_mask = _to_active_mask(S_nids, te_active)
        H_mask = _to_active_mask(H_nids, te_active)
        HmS_mask = H_mask & ~S_mask
        all6b_mask = _to_active_mask(all6b_nids, te_active)
        union20_mask = _to_active_mask(union20_nids, te_active)
        new_gt_mask = gt_mask & ~union20_mask

        # Strict bit-exact verification against Stage 6C results_30.csv!
        ref_S = s6c_cells[("G2", "R3(T_floor)+D_A", ds, seed)]
        ref_H = s6c_cells[("G2", "R3(T_floor)+D_A+W_half", ds, seed)]
        ref_All = s6c_cells[("E0_6B_ref", "All", ds, seed)]
        m_S = binary_metrics_full(pred_mask=S_mask, gt_mask=gt_mask, scen_masks=scen_masks)
        m_H = binary_metrics_full(pred_mask=H_mask, gt_mask=gt_mask, scen_masks=scen_masks)
        m_All = binary_metrics_full(pred_mask=all6b_mask, gt_mask=gt_mask, scen_masks=scen_masks)
        assert m_S["TP"] == int(ref_S["TP"]) and m_S["FP"] == int(ref_S["FP"]), f"{ds} S{seed} S mismatch: {m_S} vs {ref_S}"
        assert m_H["TP"] == int(ref_H["TP"]) and m_H["FP"] == int(ref_H["FP"]), f"{ds} S{seed} H mismatch: {m_H} vs {ref_H}"
        assert m_All["TP"] == int(ref_All["TP"]) and m_All["FP"] == int(ref_All["FP"]), f"{ds} S{seed} All mismatch"

        # 4. Unbiased grouped calibration for A & logA (B already calibrated once per dataset!)
        cal_A = calibrate_channel_safe(
            x_val=val_A, t_val=val_types, w_val=val_w,
            x_test=te_A, t_test=te_types, w_test=te_w, min_n=100,
        )
        cal_logA = calibrate_channel_safe(
            x_val=val_logA, t_val=val_types, w_val=val_w,
            x_test=te_logA, t_test=te_types, w_test=te_w, min_n=100,
        )
        assert np.all(cal_A["v_ok"]) and np.all(cal_A["t_ok"])
        assert np.all(cal_logA["v_ok"]) and np.all(cal_logA["t_ok"])

        zv_ZA = cal_A["zv_valid"]
        zv_ZlogA = cal_logA["zv_valid"]
        zv_ZB = cal_B["zv_valid"]
        zv_F = 0.5 * zv_ZA + 0.5 * zv_ZB
        zv_F_log = 0.5 * zv_ZlogA + 0.5 * zv_ZB

        zt_ZA = cal_A["zt_rank"]
        zt_ZB = cal_B["zt_rank"]
        zt_F = 0.5 * cal_A["zt_fusion"] + 0.5 * cal_B["zt_fusion"]
        zt_F_log = 0.5 * cal_logA["zt_fusion"] + 0.5 * cal_B["zt_fusion"]

        # Ensure strictly finite ranking vectors (sentinel guard for raw A/B if ever needed)
        def _safe_raw(x: np.ndarray) -> np.ndarray:
            ok = np.isfinite(x)
            if np.all(ok):
                return x
            y = x.astype(np.float64, copy=True)
            mv = float(np.min(y[ok])) if np.any(ok) else 0.0
            y[~ok] = mv - 1.0
            return y

        scores_test: dict[str, np.ndarray] = {
            "A": _safe_raw(te_A),
            "B": _safe_raw(te_B),
            "ZA": zt_ZA,
            "ZB": zt_ZB,
            "F": zt_F,
            "F_log": zt_F_log,
        }
        scores_val_cal: dict[str, np.ndarray] = {
            "ZA": zv_ZA,
            "ZB": zv_ZB,
            "F": zv_F,
            "F_log": zv_F_log,
        }
        valid_test_cal: dict[str, np.ndarray] = {
            "ZA": cal_A["t_ok"],
            "ZB": cal_B["t_ok"],
            "F": cal_A["t_ok"] & cal_B["t_ok"],
            "F_log": cal_logA["t_ok"] & cal_B["t_ok"],
        }

        # 5. Three ranking experiments via upstream rank_report(..., ks=(20, 50, 100))
        pools: dict[str, np.ndarray | None] = {
            "full": None,
            "cand_e0": cand_e0_mask,
            "cand_g2": cand_g2_mask,
            "H": H_mask,
            "H_minus_S": HmS_mask,
        }
        ranking_res: dict[str, dict[str, Any]] = {}
        for pname, pmask in pools.items():
            ranking_res[pname] = {}
            for sname in SCORE_NAMES_6:
                sc_vec = scores_test[sname]
                rr = rank_report(sc_vec, gt_mask, candidate=pmask, new_gt=new_gt_mask, ks=(20, 50, 100))
                rec_r = {k: (round(v, 6) if isinstance(v, float) else int(v)) for k, v in rr.items()}
                # Tie signature count audit for B & ZB (and F/F_log if ties > 1)
                if sname in ("B", "ZB") or any(rec_r[f"tie{k}"] > 1 for k in (20, 50, 100)):
                    tsig = boundary_tie_signatures(sc_vec, pmask, te_sig1, te_sig2, ks=(20, 50, 100))
                    rec_r.update(tsig)
                else:
                    for k in (20, 50, 100):
                        rec_r[f"tie_sig{k}"] = 1
                # FP pruning operating points inside H and H \ S
                if pname == "H":
                    rec_r["fp_pruning"] = fp_pruning_report(
                        scores=sc_vec, gt=gt_mask, pool_mask=H_mask, fixed_base_mask=None,
                    )
                elif pname == "H_minus_S":
                    rec_r["fp_pruning"] = fp_pruning_report(
                        scores=sc_vec, gt=gt_mask, pool_mask=HmS_mask, fixed_base_mask=S_mask,
                    )
                ranking_res[pname][sname] = rec_r

        # Special dissection 1: CLEARSCOPE_E3 40 single-template GT files
        cs3_seed_audit: dict[str, Any] = {}
        if ds == "CLEARSCOPE_E3":
            for sname in SCORE_NAMES_6:
                sc_vec = scores_test[sname]
                rr_f = rank_report(sc_vec, cs3_gt_file_mask, candidate=None, new_gt=cs3_gt_file_mask & ~union20_mask, ks=(20, 50, 100))
                cs3_seed_audit[sname] = {
                    "files_ap_full": round(float(rr_f["ap_full_denom"]), 6),
                    "files_tp20": round(float(rr_f["tp20"]), 6),
                    "files_tp50": round(float(rr_f["tp50"]), 6),
                    "files_tp100": round(float(rr_f["tp100"]), 6),
                    "files_tie100": int(rr_f["tie100"]),
                    "files_rank_stats": _best_and_median_rank_of_subset(sc_vec, cs3_gt_file_mask),
                    "subj_282354_rank_stats": _best_and_median_rank_of_subset(sc_vec, cs3_subj_mask),
                }

        # Special dissection 2: CLEARSCOPE_E5 3-segment breakdown (G2_in / E0_minus_G2 / E0_out)
        cs5_seed_audit: dict[str, Any] = {}
        if ds == "CLEARSCOPE_E5":
            seg_masks = {
                "G2_in": cand_g2_mask,
                "E0_minus_G2": cand_e0_mask & ~cand_g2_mask,
                "E0_out": ~cand_e0_mask,
            }
            cs5_seed_audit["segment_counts"] = {
                seg: {
                    "size": int(sm.sum()),
                    "gt_count": int((sm & gt_mask).sum()),
                    "new_gt_count": int((sm & new_gt_mask).sum()),
                }
                for seg, sm in seg_masks.items()
            }
            cs5_seed_audit["by_score"] = {}
            for sname in SCORE_NAMES_6:
                sc_vec = scores_test[sname]
                seg_rep = {}
                for seg, sm in seg_masks.items():
                    rr_s = rank_report(sc_vec, gt_mask, candidate=sm, new_gt=new_gt_mask, ks=(20, 50, 100))
                    full_hits = _expected_seg_hits_at_k(sc_vec, gt_mask & sm, ks=(20, 50, 100))
                    seg_rep[seg] = {
                        "size": int(rr_s["size"]),
                        "covered": int(rr_s["covered"]),
                        "ap_pool": round(float(rr_s["ap_pool"]), 6),
                        "ap_full_denom": round(float(rr_s["ap_full_denom"]), 6),
                        "oracle_mcc": round(float(rr_s["oracle_mcc"]), 6),
                        "pool_tp20": round(float(rr_s["tp20"]), 6),
                        "pool_tp50": round(float(rr_s["tp50"]), 6),
                        "pool_tp100": round(float(rr_s["tp100"]), 6),
                        "full_top20_hits_from_seg": full_hits["tp20"],
                        "full_top50_hits_from_seg": full_hits["tp50"],
                        "full_top100_hits_from_seg": full_hits["tp100"],
                    }
                cs5_seed_audit["by_score"][sname] = seg_rep

        # 6. Same-budget binary detection on full universe via upstream val_cut (strict >)
        k_ent_g2 = int(g2_rec["k_ent"])
        k_1e3 = int(math.floor(n_val_active * 0.001))
        k_1e4 = int(math.floor(n_val_active * 0.0001))
        budgets = {"k_ent": k_ent_g2, "val_1e3": k_1e3, "val_1e4": k_1e4}

        binary_full_res: dict[str, dict[str, Any]] = {}
        for bname, k_b in budgets.items():
            binary_full_res[bname] = {}
            for sname in SCORE_NAMES_CAL4:
                thr, val_n_gt = val_cut(scores_val_cal[sname], k_b)
                pred = valid_test_cal[sname] & (scores_test[sname] > thr)
                bm = binary_metrics_full(pred_mask=pred, gt_mask=gt_mask, scen_masks=scen_masks)
                bm["k_budget"] = k_b
                bm["val_threshold"] = "INF" if not math.isfinite(thr) else round(float(thr), 6)
                bm["val_above_cut"] = int(val_n_gt)
                bm["delta_TP_vs_H"] = bm["TP"] - m_H["TP"]
                bm["delta_FP_vs_H"] = bm["FP"] - m_H["FP"]
                bm["delta_MCC_vs_H"] = round(bm["MCC"] - m_H["MCC"], 6)
                bm["delta_scen_vs_H"] = bm["n_scenarios_detected"] - m_H["n_scenarios_detected"]
                binary_full_res[bname][sname] = bm

        # 7. In-H and In-(H \ S) re-filtering using H's VAL-selected nodes (H_val) as threshold reference
        val_H_mask = _to_active_mask(g2_rec["val_H_nids"], val_active)
        val_H_idx = np.flatnonzero(val_H_mask)
        n_val_H = int(val_H_idx.size)
        val_H_sufficient = bool(n_val_H >= 5)

        h_val_ref_res: dict[str, Any] = {
            "n_val_H": n_val_H,
            "n_val_whalf": len(g2_rec["val_whalf_nids"]),
            "val_H_sufficient": val_H_sufficient,
            "by_score": {},
        }
        for sname in SCORE_NAMES_CAL4:
            vs_h = scores_val_cal[sname][val_H_idx] if n_val_H > 0 else np.empty(0, dtype=np.float64)
            ts = scores_test[sname]
            tok = valid_test_cal[sname]
            s_entry: dict[str, Any] = {
                "status": "ok" if val_H_sufficient else "insufficient_val_H_conditional_rank_only",
            }
            if n_val_H >= 1:
                thr_max = float(np.max(vs_h))
                # Re-filter all of H vs only weak increment H \ S (preserving S)
                p_H_max = H_mask & tok & (ts > thr_max)
                p_SHmS_max = S_mask | (HmS_mask & tok & (ts > thr_max))
                m_hm = binary_metrics_full(pred_mask=p_H_max, gt_mask=gt_mask, scen_masks=scen_masks)
                m_shm = binary_metrics_full(pred_mask=p_SHmS_max, gt_mask=gt_mask, scen_masks=scen_masks)
                for mm in (m_hm, m_shm):
                    mm["val_H_thr"] = round(thr_max, 6)
                    mm["delta_TP_vs_H"] = mm["TP"] - m_H["TP"]
                    mm["delta_FP_vs_H"] = mm["FP"] - m_H["FP"]
                    mm["delta_MCC_vs_H"] = round(mm["MCC"] - m_H["MCC"], 6)
                s_entry["H_filter_valH_max"] = m_hm
                s_entry["S_plus_HmS_filter_valH_max"] = m_shm
            if val_H_sufficient:
                thr_p50 = float(np.median(vs_h))
                p_H_p50 = H_mask & tok & (ts > thr_p50)
                p_SHmS_p50 = S_mask | (HmS_mask & tok & (ts > thr_p50))
                m_h50 = binary_metrics_full(pred_mask=p_H_p50, gt_mask=gt_mask, scen_masks=scen_masks)
                m_sh50 = binary_metrics_full(pred_mask=p_SHmS_p50, gt_mask=gt_mask, scen_masks=scen_masks)
                for mm in (m_h50, m_sh50):
                    mm["val_H_thr"] = round(thr_p50, 6)
                    mm["delta_TP_vs_H"] = mm["TP"] - m_H["TP"]
                    mm["delta_FP_vs_H"] = mm["FP"] - m_H["FP"]
                    mm["delta_MCC_vs_H"] = round(mm["MCC"] - m_H["MCC"], 6)
                s_entry["H_filter_valH_p50"] = m_h50
                s_entry["S_plus_HmS_filter_valH_p50"] = m_sh50
            h_val_ref_res["by_score"][sname] = s_entry

        cell_elapsed = round(perf_counter() - cell_t0, 3)
        cell_rec = {
            "dataset": ds,
            "seed": seed,
            "eval_universe": eval_universe,
            "n_val_active": n_val_active,
            "n_gt_active": n_gt_active,
            "n_scenarios_total": len(scen_masks),
            "tau_ev_e0": round(tau_ev_e0, 6),
            "tau_ev_g2": round(tau_ev_g2, 6),
            "tau_ev_source_g2": g2_info["tau_ev_source"],
            "k_ent_e0": int(e0_rec["k_ent"]),
            "k_ent_g2": k_ent_g2,
            "k_1e3": k_1e3,
            "k_1e4": k_1e4,
            "sparse_val_g2": bool(g2_rec["sparse_val"]),
            "mask_counts": {
                "cand_e0_size": int(cand_e0_mask.sum()),
                "cand_e0_gt": int((cand_e0_mask & gt_mask).sum()),
                "cand_g2_size": int(cand_g2_mask.sum()),
                "cand_g2_gt": int((cand_g2_mask & gt_mask).sum()),
                "all_6b_size": int(all6b_mask.sum()),
                "all_6b_gt": int((all6b_mask & gt_mask).sum()),
                "union20_size": int(union20_mask.sum()),
                "union20_gt": int((union20_mask & gt_mask).sum()),
                "new_gt_total": int(new_gt_mask.sum()),
                "S_size": int(S_mask.sum()),
                "S_gt": m_S["TP"],
                "H_size": int(H_mask.sum()),
                "H_gt": m_H["TP"],
                "H_minus_S_size": int(HmS_mask.sum()),
                "H_minus_S_gt": int((HmS_mask & gt_mask).sum()),
            },
            "ref_6c": {"S": m_S, "H": m_H, "All_6B": m_All},
            "calibration_audit": {
                "A_inactive": cal_A["global_inactive"],
                "A_sources": dict(Counter(a["source"] for a in cal_A["audit"])),
                "logA_inactive": cal_logA["global_inactive"],
                "logA_sources": dict(Counter(a["source"] for a in cal_logA["audit"])),
                "B_inactive": cal_B["global_inactive"],
                "B_sources": dict(cal_B_audit_summary),
            },
            "ranking": ranking_res,
            "binary_full": binary_full_res,
            "h_val_ref": h_val_ref_res,
            "cs3_40files_audit": cs3_seed_audit,
            "cs5_3seg_audit": cs5_seed_audit,
            "cell_elapsed_sec": cell_elapsed,
            "peak_rss_mib": peak_rss_mib(),
        }
        seed_results.append(cell_rec)
        print(
            f"[CELL DONE] {ds:14s} S{seed} | elapsed={cell_elapsed:.2f}s rss={cell_rec['peak_rss_mib']:.1f} MiB | "
            f"S={m_S['TP']}/{m_S['FP']}({m_S['MCC']:.4f}) H={m_H['TP']}/{m_H['FP']}({m_H['MCC']:.4f}) U20_GT={cell_rec['mask_counts']['union20_gt']} | "
            f"Full AP(ZA/ZB/F/Flog)={ranking_res['full']['ZA']['ap_full_denom']:.4f}/{ranking_res['full']['ZB']['ap_full_denom']:.4f}/"
            f"{ranking_res['full']['F']['ap_full_denom']:.4f}/{ranking_res['full']['F_log']['ap_full_denom']:.4f} | "
            f"Full new100(ZA/ZB/F/Flog)={ranking_res['full']['ZA']['new100']:.1f}/{ranking_res['full']['ZB']['new100']:.1f}/"
            f"{ranking_res['full']['F']['new100']:.1f}/{ranking_res['full']['F_log']['new100']:.1f}",
            flush=True,
        )

    ds_out = {
        "dataset": ds,
        "seeds_completed": list(seeds),
        "signal_B_meta": sigB_meta,
        "cs3_static_info": cs3_static_info,
        "cells": seed_results,
        "dataset_elapsed_sec": round(perf_counter() - ds_t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    if save_ds_checkpoint and tuple(seeds) == SEEDS:
        ckpt_p = CACHE_DIR / f"probe_ds_{ds}.json"
        ckpt_p.write_text(json.dumps(ds_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DS CHECKPOINT SAVED] {ckpt_p} ({ds_out['dataset_elapsed_sec']:.2f}s)", flush=True)
    return ds_out


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _fmt_ms(vals: list[float], nd: int = 6) -> str:
    mu, sd = _mean_std(vals)
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def build_probe_30_and_summaries(all_ds_out: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build complete probe_30.csv rows + 3-tier aggregation summaries:
       1. 5-seed mean +- std (per dataset & 6-dataset equal-weight macro with cross-seed std across S0..S4)
       2. Best global single seed (single seed maximizing 6-dataset equal-weight macro)
       3. Best per-dataset seed (per-dataset argmax + mean of per-dataset bests)
    Also asserts exact Stage 6C global 30-cell parity!
    """
    cells_by_ds_seed: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        for c in all_ds_out[ds]["cells"]:
            cells_by_ds_seed[(ds, int(c["seed"]))] = c

    assert len(cells_by_ds_seed) == 30

    # Global 30-cell Stage 6C parity assertions!
    tot_S_tp = sum(c["ref_6c"]["S"]["TP"] for c in cells_by_ds_seed.values())
    tot_S_fp = sum(c["ref_6c"]["S"]["FP"] for c in cells_by_ds_seed.values())
    tot_H_tp = sum(c["ref_6c"]["H"]["TP"] for c in cells_by_ds_seed.values())
    tot_H_fp = sum(c["ref_6c"]["H"]["FP"] for c in cells_by_ds_seed.values())
    tot_All_tp = sum(c["ref_6c"]["All_6B"]["TP"] for c in cells_by_ds_seed.values())
    tot_All_fp = sum(c["ref_6c"]["All_6B"]["FP"] for c in cells_by_ds_seed.values())
    tot_u20_gt = sum(c["mask_counts"]["union20_gt"] for c in cells_by_ds_seed.values())
    macro_S_mcc = float(np.mean([np.mean([cells_by_ds_seed[(ds, s)]["ref_6c"]["S"]["MCC"] for s in SEEDS]) for ds in ALL_DATASETS]))
    macro_H_mcc = float(np.mean([np.mean([cells_by_ds_seed[(ds, s)]["ref_6c"]["H"]["MCC"] for s in SEEDS]) for ds in ALL_DATASETS]))

    assert tot_S_tp == 148 and tot_S_fp == 996, f"S total mismatch: {tot_S_tp}/{tot_S_fp}"
    assert tot_H_tp == 244 and tot_H_fp == 3133, f"H total mismatch: {tot_H_tp}/{tot_H_fp}"
    assert tot_All_tp == 284 and tot_All_fp == 77974, f"All_6B total mismatch: {tot_All_tp}/{tot_All_fp}"
    assert tot_u20_gt == 247, f"Union20 GT total mismatch: {tot_u20_gt}"
    assert abs(macro_S_mcc - 0.075405) < 2e-6, f"S macro MCC mismatch: {macro_S_mcc}"
    assert abs(macro_H_mcc - 0.099031) < 2e-6, f"H macro MCC mismatch: {macro_H_mcc}"

    parity_check = {
        "S_total_tp": tot_S_tp, "S_total_fp": tot_S_fp, "S_macro_mcc": round(macro_S_mcc, 6),
        "H_total_tp": tot_H_tp, "H_total_fp": tot_H_fp, "H_macro_mcc": round(macro_H_mcc, 6),
        "All_6B_total_tp": tot_All_tp, "All_6B_total_fp": tot_All_fp,
        "Union20_total_gt_instances": tot_u20_gt,
        "ALL_STAGE6C_PARITY_ASSERTIONS_PASSED": True,
    }
    print(f"[GLOBAL 6C PARITY PASS] {parity_check}", flush=True)

    # Flatten all cell rows into a uniform CSV schema covering:
    # - experiment="rank:<pool>" for pool in (full, cand_e0, cand_g2, H, H_minus_S), score in 6 scores
    # - experiment="binary_full:<budget>" for budget in (k_ent, val_1e3, val_1e4), score in 4 cal scores
    # - experiment="ref_6c" for score in (S, H, All_6B)
    # - experiment="h_val_filter:<mode>" for mode in (H_filter_valH_max, S_plus_HmS_filter_valH_max)
    csv_rows: list[dict[str, Any]] = []
    field_keys = [
        "row_type", "experiment", "pool_or_budget", "score_name", "dataset", "seed",
        "eval_universe", "n_gt_active", "pool_size", "pool_covered_gt",
        "ap_pool", "ap_full_denom", "oracle_mcc", "oracle_alerts",
        "tp20", "tp50", "tp100", "new20", "new50", "new100",
        "tie20", "tie50", "tie100", "tie_sig20", "tie_sig50", "tie_sig100",
        "fp_pruned_0loss", "fp_pruned_0loss_pct", "mcc_0loss",
        "fp_pruned_1loss", "fp_pruned_1loss_pct", "mcc_1loss",
        "fp_pruned_10pct_loss", "fp_pruned_10pct_loss_pct", "mcc_10pct_loss",
        "best_combined_mcc", "best_combined_tp", "best_combined_fp",
        "k_budget", "val_threshold", "TP", "FP", "FN", "TN",
        "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total",
        "delta_TP_vs_H", "delta_FP_vs_H", "delta_MCC_vs_H",
        "note",
    ]

    def _blank_row(**kw: Any) -> dict[str, Any]:
        r = {k: "" for k in field_keys}
        r.update(kw)
        return r

    # Helper to append 3-tier summaries for a series of (ds, seed) -> numeric dict
    structured_summaries: dict[str, Any] = {"parity_check": parity_check, "ranking": {}, "binary_full": {}, "ref_6c": {}, "h_val_filter": {}}

    def _summarize_series(
        *,
        experiment: str,
        pool_or_budget: str,
        score_name: str,
        cell_extract: dict[tuple[str, int], dict[str, Any]],
        primary_metric: str,
        agg_metrics: list[str],
        sum_metrics: list[str],
    ) -> dict[str, Any]:
        # Per-dataset 5-seed mean+-std & per-dataset best seed
        per_ds_summary: dict[str, Any] = {}
        best_per_ds_rows: dict[str, dict[str, Any]] = {}
        for ds in ALL_DATASETS:
            d_list = [cell_extract[(ds, s)] for s in SEEDS]
            ds_m: dict[str, Any] = {}
            row_ms = _blank_row(
                row_type="dataset_mean_std", experiment=experiment,
                pool_or_budget=pool_or_budget, score_name=score_name, dataset=ds, seed="S0..S4",
            )
            for mk in agg_metrics:
                vals = [float(d[mk]) for d in d_list]
                mu, sd = _mean_std(vals)
                ds_m[mk] = {"mean": round(mu, 6), "std": round(sd, 6)}
                nd = 2 if mk in ("TP", "FP", "FN", "TN", "pool_size", "pool_covered_gt", "tp20", "tp50", "tp100", "new20", "new50", "new100", "fp_pruned_0loss", "fp_pruned_1loss", "fp_pruned_10pct_loss", "n_scenarios_detected", "delta_TP_vs_H", "delta_FP_vs_H") else 6
                row_ms[mk] = f"{mu:.{nd}f} ± {sd:.{nd}f}"
            for mk in sum_metrics:
                ds_m[f"{mk}_sum5"] = round(float(sum(float(d[mk]) for d in d_list)), 4)
            csv_rows.append(row_ms)

            best_s = max(SEEDS, key=lambda s: (float(cell_extract[(ds, s)][primary_metric]), float(cell_extract[(ds, s)].get("TP", cell_extract[(ds, s)].get("tp100", 0.0))), -float(cell_extract[(ds, s)].get("FP", 0.0))))
            best_d = cell_extract[(ds, best_s)]
            best_per_ds_rows[ds] = {"seed": best_s, **{mk: best_d[mk] for mk in agg_metrics}}
            row_bd = _blank_row(
                row_type="best_per_dataset_seed", experiment=experiment,
                pool_or_budget=pool_or_budget, score_name=score_name, dataset=ds, seed=f"S{best_s}",
                note=f"Best seed on {ds} by {primary_metric}",
            )
            for mk in agg_metrics:
                row_bd[mk] = best_d[mk]
            csv_rows.append(row_bd)
            per_ds_summary[ds] = {"mean_std": ds_m, "best_seed": best_s, "best_vals": best_per_ds_rows[ds]}

        # 6-dataset equal-weight macro per seed s in 0..4 (for true cross-seed std!)
        per_seed_macro: dict[int, dict[str, float]] = {}
        for s in SEEDS:
            pm: dict[str, float] = {}
            for mk in agg_metrics:
                pm[mk] = float(np.mean([float(cell_extract[(ds, s)][mk]) for ds in ALL_DATASETS]))
            for mk in sum_metrics:
                pm[f"{mk}_sum6"] = float(sum(float(cell_extract[(ds, s)][mk]) for ds in ALL_DATASETS))
            per_seed_macro[s] = pm

        macro_mean_std: dict[str, Any] = {}
        row_mac = _blank_row(
            row_type="macro_6ds_mean_std", experiment=experiment,
            pool_or_budget=pool_or_budget, score_name=score_name, dataset="MACRO_6DS", seed="S0..S4",
            note="6-ds equal-weight macro; std computed across the 5 same-numbered seeds S0..S4",
        )
        for mk in agg_metrics:
            vals = [per_seed_macro[s][mk] for s in SEEDS]
            mu, sd = _mean_std(vals)
            macro_mean_std[mk] = {"mean": round(mu, 6), "std": round(sd, 6)}
            nd = 2 if mk in ("pool_size", "pool_covered_gt", "tp20", "tp50", "tp100", "new20", "new50", "new100", "fp_pruned_0loss", "fp_pruned_1loss", "fp_pruned_10pct_loss", "n_scenarios_detected", "TP", "FP", "FN", "TN", "delta_TP_vs_H", "delta_FP_vs_H") else 6
            row_mac[mk] = f"{mu:.{nd}f} ± {sd:.{nd}f}"
        for mk in sum_metrics:
            vals_s6 = [per_seed_macro[s][f"{mk}_sum6"] for s in SEEDS]
            mu6, sd6 = _mean_std(vals_s6)
            tot30 = float(sum(vals_s6))
            macro_mean_std[f"{mk}_sum6_per_seed"] = {"mean": round(mu6, 4), "std": round(sd6, 4), "total_30cells": round(tot30, 4)}
        csv_rows.append(row_mac)

        # Best global single seed (maximizing 6-ds macro of primary_metric)
        best_gs = max(SEEDS, key=lambda s: (per_seed_macro[s][primary_metric], per_seed_macro[s].get("TP_sum6", per_seed_macro[s].get("tp100_sum6", 0.0))))
        row_bg = _blank_row(
            row_type="best_global_seed", experiment=experiment,
            pool_or_budget=pool_or_budget, score_name=score_name, dataset="MACRO_6DS", seed=f"S{best_gs}",
            note=f"Best single global seed S{best_gs} by 6-ds macro {primary_metric}",
        )
        best_global_vals: dict[str, Any] = {"seed": best_gs}
        for mk in agg_metrics:
            v = round(per_seed_macro[best_gs][mk], 6)
            row_bg[mk] = v
            best_global_vals[mk] = v
        for mk in sum_metrics:
            best_global_vals[f"{mk}_sum6"] = round(per_seed_macro[best_gs][f"{mk}_sum6"], 4)
        csv_rows.append(row_bg)

        # Per-dataset best seed macro (mean across 6 datasets of each dataset's best seed)
        bpd_macro: dict[str, Any] = {"seeds": {ds: best_per_ds_rows[ds]["seed"] for ds in ALL_DATASETS}}
        row_bpd = _blank_row(
            row_type="best_per_dataset_macro", experiment=experiment,
            pool_or_budget=pool_or_budget, score_name=score_name, dataset="MACRO_6DS",
            seed=",".join(f"{ds[:3]}:S{best_per_ds_rows[ds]['seed']}" for ds in ALL_DATASETS),
            note=f"Mean of per-dataset best seeds by {primary_metric} (NOT a single global seed)",
        )
        for mk in agg_metrics:
            v = round(float(np.mean([float(best_per_ds_rows[ds][mk]) for ds in ALL_DATASETS])), 6)
            row_bpd[mk] = v
            bpd_macro[mk] = v
        for mk in sum_metrics:
            bpd_macro[f"{mk}_sum6"] = round(float(sum(float(best_per_ds_rows[ds][mk]) for ds in ALL_DATASETS)), 4)
        csv_rows.append(row_bpd)

        return {
            "primary_metric": primary_metric,
            "per_dataset": per_ds_summary,
            "macro_6ds_mean_std": macro_mean_std,
            "per_seed_macro": {str(s): {k: round(v, 6) for k, v in pm.items()} for s, pm in per_seed_macro.items()},
            "best_global_seed": best_global_vals,
            "best_per_dataset_macro": bpd_macro,
        }

    # 1. Reference 6C binary rows (S, H, All_6B)
    bin_agg = ["TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "MCC", "n_scenarios_detected", "delta_TP_vs_H", "delta_FP_vs_H", "delta_MCC_vs_H"]
    bin_sum = ["TP", "FP", "n_scenarios_detected", "delta_TP_vs_H", "delta_FP_vs_H"]
    for ref_name in ("S", "H", "All_6B"):
        ce: dict[tuple[str, int], dict[str, Any]] = {}
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = cells_by_ds_seed[(ds, s)]
                m = dict(c["ref_6c"][ref_name])
                mh = c["ref_6c"]["H"]
                m["delta_TP_vs_H"] = m["TP"] - mh["TP"]
                m["delta_FP_vs_H"] = m["FP"] - mh["FP"]
                m["delta_MCC_vs_H"] = round(m["MCC"] - mh["MCC"], 6)
                ce[(ds, s)] = m
                csv_rows.append(_blank_row(
                    row_type="cell", experiment="ref_6c", pool_or_budget="ref_6c", score_name=ref_name,
                    dataset=ds, seed=s, eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                    **{k: m[k] for k in bin_agg}, n_scenarios_total=m["n_scenarios_total"],
                ))
        structured_summaries["ref_6c"][ref_name] = _summarize_series(
            experiment="ref_6c", pool_or_budget="ref_6c", score_name=ref_name,
            cell_extract=ce, primary_metric="MCC", agg_metrics=bin_agg, sum_metrics=bin_sum,
        )

    # 2. Ranking experiments across 5 pools x 6 scores
    rank_agg_base = ["pool_size", "pool_covered_gt", "ap_pool", "ap_full_denom", "oracle_mcc", "tp20", "tp50", "tp100", "new20", "new50", "new100"]
    rank_sum_base = ["tp20", "tp50", "tp100", "new20", "new50", "new100"]
    prune_agg = ["fp_pruned_0loss", "fp_pruned_0loss_pct", "mcc_0loss", "fp_pruned_1loss", "fp_pruned_1loss_pct", "mcc_1loss", "fp_pruned_10pct_loss", "fp_pruned_10pct_loss_pct", "mcc_10pct_loss", "best_combined_mcc"]
    prune_sum = ["fp_pruned_0loss", "fp_pruned_1loss", "fp_pruned_10pct_loss"]

    for pname in ("full", "cand_e0", "cand_g2", "H", "H_minus_S"):
        structured_summaries["ranking"][pname] = {}
        has_prune = pname in ("H", "H_minus_S")
        agg_m = rank_agg_base + (prune_agg if has_prune else [])
        sum_m = rank_sum_base + (prune_sum if has_prune else [])
        prim = "best_combined_mcc" if pname == "H_minus_S" else ("oracle_mcc" if pname == "H" else "ap_full_denom")
        for sname in SCORE_NAMES_6:
            ce = {}
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells_by_ds_seed[(ds, s)]
                    rr = c["ranking"][pname][sname]
                    flat = {
                        "pool_size": rr["size"], "pool_covered_gt": rr["covered"],
                        "ap_pool": rr["ap_pool"], "ap_full_denom": rr["ap_full_denom"],
                        "oracle_mcc": rr["oracle_mcc"], "oracle_alerts": rr["oracle_alerts"],
                        "tp20": rr["tp20"], "tp50": rr["tp50"], "tp100": rr["tp100"],
                        "new20": rr["new20"], "new50": rr["new50"], "new100": rr["new100"],
                        "tie20": rr["tie20"], "tie50": rr["tie50"], "tie100": rr["tie100"],
                        "tie_sig20": rr["tie_sig20"], "tie_sig50": rr["tie_sig50"], "tie_sig100": rr["tie_sig100"],
                    }
                    if has_prune:
                        fp = rr["fp_pruning"]
                        for pk in prune_agg + ["best_combined_tp", "best_combined_fp"]:
                            flat[pk] = fp[pk]
                    ce[(ds, s)] = flat
                    csv_rows.append(_blank_row(
                        row_type="cell", experiment=f"rank:{pname}", pool_or_budget=pname, score_name=sname,
                        dataset=ds, seed=s, eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        **flat,
                    ))
            structured_summaries["ranking"][pname][sname] = _summarize_series(
                experiment=f"rank:{pname}", pool_or_budget=pname, score_name=sname,
                cell_extract=ce, primary_metric=prim, agg_metrics=agg_m, sum_metrics=sum_m,
            )

    # 3. Same-budget binary detection on full universe (3 budgets x 4 calibrated/fused scores)
    for bname in BUDGET_NAMES:
        structured_summaries["binary_full"][bname] = {}
        for sname in SCORE_NAMES_CAL4:
            ce = {}
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells_by_ds_seed[(ds, s)]
                    bm = c["binary_full"][bname][sname]
                    ce[(ds, s)] = bm
                    csv_rows.append(_blank_row(
                        row_type="cell", experiment="binary_full", pool_or_budget=bname, score_name=sname,
                        dataset=ds, seed=s, eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        k_budget=bm["k_budget"], val_threshold=bm["val_threshold"],
                        **{k: bm[k] for k in bin_agg}, n_scenarios_total=bm["n_scenarios_total"],
                    ))
            structured_summaries["binary_full"][bname][sname] = _summarize_series(
                experiment="binary_full", pool_or_budget=bname, score_name=sname,
                cell_extract=ce, primary_metric="MCC", agg_metrics=bin_agg, sum_metrics=bin_sum,
            )

    # 4. In-H VAL-referenced filtering (where n_val_H >= 1; CLEARSCOPE_E5 has n_val_H == 0 -> keep H unchanged or note insufficient)
    for mode_name in ("H_filter_valH_max", "S_plus_HmS_filter_valH_max"):
        structured_summaries["h_val_filter"][mode_name] = {}
        for sname in SCORE_NAMES_CAL4:
            ce = {}
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells_by_ds_seed[(ds, s)]
                    hv = c["h_val_ref"]
                    se = hv["by_score"][sname]
                    if mode_name in se:
                        bm = dict(se[mode_name])
                        note = f"n_val_H={hv['n_val_H']} ({se['status']})"
                        thr_v = bm["val_H_thr"]
                    else:
                        # n_val_H == 0 (CLEARSCOPE_E5 sparse VAL): no VAL H nodes -> keep H unchanged (or conditional rank only)
                        bm = dict(c["ref_6c"]["H"])
                        bm["delta_TP_vs_H"] = 0
                        bm["delta_FP_vs_H"] = 0
                        bm["delta_MCC_vs_H"] = 0.0
                        note = "n_val_H=0 (insufficient_val_H -> fallback unchanged H; report conditional ranking)"
                        thr_v = "NA_VAL_H_EMPTY"
                    ce[(ds, s)] = bm
                    csv_rows.append(_blank_row(
                        row_type="cell", experiment="h_val_filter", pool_or_budget=mode_name, score_name=sname,
                        dataset=ds, seed=s, eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        val_threshold=thr_v, **{k: bm[k] for k in bin_agg},
                        n_scenarios_total=bm["n_scenarios_total"], note=note,
                    ))
            structured_summaries["h_val_filter"][mode_name][sname] = _summarize_series(
                experiment="h_val_filter", pool_or_budget=mode_name, score_name=sname,
                cell_extract=ce, primary_metric="MCC", agg_metrics=bin_agg, sum_metrics=bin_sum,
            )

    return csv_rows, structured_summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--force", action="store_true", help="Ignore existing per-dataset checkpoints")
    args = parser.parse_args()

    t_global = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Always run self-tests first
    st_res = run_stage7_core_self_tests()
    print(f"[Stage 7 Self-Tests PASS] {st_res}", flush=True)
    s6c_cells, p3_funnel = load_reference_tables()

    if args.mode == "pilot":
        pilot_res = {}
        for ds in ("THEIA_E3", "CLEARSCOPE_E5"):
            pilot_res[ds] = run_dataset_probe(
                ds=ds, seeds=(0,), s6c_cells=s6c_cells, p3_funnel=p3_funnel, save_ds_checkpoint=False,
            )
        # Estimate full 6-dataset x 5-seed runtime linearly by event counts!
        # Signal B scales with (tr+val+te) events; per-seed A+6C scales with (val+te) events
        ev_b_pilot = sum(
            pilot_res[d]["signal_B_meta"]["n_tr_events"]
            + pilot_res[d]["signal_B_meta"]["n_val_events"]
            + pilot_res[d]["signal_B_meta"]["n_test_events"]
            for d in ("THEIA_E3", "CLEARSCOPE_E5")
        )
        t_b_pilot = sum(pilot_res[d]["signal_B_meta"]["elapsed_total_sec"] for d in ("THEIA_E3", "CLEARSCOPE_E5"))
        ev_seed_pilot = sum(
            pilot_res[d]["signal_B_meta"]["n_val_events"] + pilot_res[d]["signal_B_meta"]["n_test_events"]
            for d in ("THEIA_E3", "CLEARSCOPE_E5")
        )
        t_seed_pilot = sum(pilot_res[d]["cells"][0]["cell_elapsed_sec"] for d in ("THEIA_E3", "CLEARSCOPE_E5"))
        # Total events across all 6 datasets (known from manifest/P3)
        tot_ev_all6 = 165_225_351  # sum(tr+val+te) across all 6 datasets
        tot_valte_all6 = 91_941_783  # sum(val+te) across all 6 datasets
        est_b_rem = (tot_ev_all6 - ev_b_pilot) / max(1.0, ev_b_pilot / max(1e-6, t_b_pilot))
        est_seeds_all30 = 5.0 * tot_valte_all6 / max(1.0, ev_seed_pilot / max(1e-6, t_seed_pilot))
        eta_full_sec = round(est_b_rem + est_seeds_all30, 1)

        summary = {
            "mode": "pilot",
            "self_tests": st_res,
            "pilot_datasets": pilot_res,
            "pilot_elapsed_sec": round(perf_counter() - t_global, 3),
            "peak_rss_mib": peak_rss_mib(),
            "signal_B_throughput_ev_per_sec": round(ev_b_pilot / max(1e-6, t_b_pilot), 1),
            "per_seed_throughput_ev_per_sec": round(ev_seed_pilot / max(1e-6, t_seed_pilot), 1),
            "estimated_full_30cell_remaining_sec": eta_full_sec,
            "estimated_full_30cell_remaining_min": round(eta_full_sec / 60.0, 2),
        }
        (CACHE_DIR / "pilot_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[PILOT DONE] elapsed={summary['pilot_elapsed_sec']:.2f}s peak_rss={summary['peak_rss_mib']:.1f} MiB | "
            f"SigB={summary['signal_B_throughput_ev_per_sec']:,.0f} ev/s | "
            f"Seed={summary['per_seed_throughput_ev_per_sec']:,.0f} ev/s | "
            f"Est full 30-cell remaining={summary['estimated_full_30cell_remaining_min']:.2f} min ({eta_full_sec:.0f}s)",
            flush=True,
        )
        return

    # Full 6 datasets x 5 seeds with per-dataset checkpoint resume!
    all_ds_out: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        ckpt_p = CACHE_DIR / f"probe_ds_{ds}.json"
        if ckpt_p.exists() and not args.force:
            ds_out = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if len(ds_out.get("cells", [])) == 5:
                print(f"[DS CHECKPOINT RESUME] {ds} (5/5 seeds loaded)", flush=True)
                all_ds_out[ds] = ds_out
                continue
        all_ds_out[ds] = run_dataset_probe(
            ds=ds, seeds=SEEDS, s6c_cells=s6c_cells, p3_funnel=p3_funnel, save_ds_checkpoint=True,
        )
        gc.collect()

    csv_rows, summaries = build_probe_30_and_summaries(all_ds_out)

    csv_path = OUT_DIR / "probe_30.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    details_doc = {
        "stage": "MSTC-PIDS Stage 7",
        "self_tests": st_res,
        "total_elapsed_sec": round(perf_counter() - t_global, 3),
        "peak_rss_mib": peak_rss_mib(),
        "summaries": summaries,
        "datasets": all_ds_out,
    }
    (OUT_DIR / "stage7_probe_details.json").write_text(
        json.dumps(details_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[FULL STAGE 7 PROBE DONE] elapsed={details_doc['total_elapsed_sec']:.2f}s "
        f"peak_rss={details_doc['peak_rss_mib']:.1f} MiB | csv_rows={len(csv_rows)} | "
        f"wrote probe_30.csv & stage7_probe_details.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
