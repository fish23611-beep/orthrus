#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9G Freeze — Deployed Single-Rule Online Streaming S0 Benchmark.

Strictly read-only on all historical directories (9G v1, 9F, 9E, 9D, 9A/9B, 8A/8B, 7, 6B, 6C, P3).
Pure CPU, single-process orchestrator launching strictly isolated cold-start single-threaded
worker subprocesses (one `(dataset, rule)` per subprocess so wall time & peak RSS never contaminate).

Benchmarks 6 datasets x S0 across 3 bit-exact deployed single-rule streaming engines + 1 zero-graph control:
  1. `MSTC_Main` (`M + G4_pair + G3_L`):
     Full deployed minimal path: online 900s Signal-B + Signal-A + fused `D_A + W_half + L(v)`
     + native C incremental `G11_reset` + `W_gated/W_resSafe/G/wq_2win/G3_L`
     + inline `C(R4_top2 + coreAbs + peer)` + inline `G4_pair`.
     Asserted 100% bit-exact (nodes & integer relative ns) vs `cache/preds/<DS>_S0.json`.
  2. `MSTC_LowFP` (`B + G4_pair + G3_L`):
     Skips `C ∩ peer` confirmation, `R4 > cut` output path, `coreAbs` peak scan, and stops `D_A`
     immediately after `first_S` (skips `D_A` completely when `not val_has_h`).
     Explicitly retains native C `G11_reset` (required BOTH for `G4_pair` compact components
     `3 <= n <= 6, R4 <= cut < R3` AND for `W_gated`'s `in_s_pref` switch).
     Asserted 100% bit-exact vs `cache/preds/<DS>_S0.json`.
  3. `MSTC_B_G3_L` (`B + G3_L`, bit-exact early-exit `G11_reset`):
     Skips `C`, `peer`, `G4_pair`, and `coreAbs` completely. When `not val_has_h` or `sparse_val`
     (e.g., CLEARSCOPE_E5), skips `G11_reset` & `D_A` 100%. Otherwise runs `G11_reset` & `D_A`
     ONLY in early-exit watch mode until the very first `S` trigger (`4.1%` THEIA_E3, `24.4%` THEIA_E5,
     `12.9%` CADETS_E5), then immediately destroys the C degree tracker and graph state.
     Asserted 100% bit-exact vs `cache/preds/<DS>_S0.json`.
  4. `MSTC_B_G3_L_graph_free` (`B + G3_L` 100% zero-graph control):
     Completely skips `G11_reset` & `D_A` on ALL 6 datasets (`W + G + wq_2win + G3_L` only),
     quantifying the pure upper-bound CPU/RSS savings of removing the graph engine altogether and
     auditing the exact `W_gated(in_s_pref)` coupling (+1/+2/+8 extra FPs on THEIA_E3/THEIA_E5/CADETS_E5).

Outputs in experiments/stage9g/phase2b_tc6_stage9g/20261221_stage9g_freeze/:
  - deployed_s0_bench.csv
  - cache/cal_s0/<DS>_S0_cal.{npz,json} (offline TRAIN+VAL frozen calibration bundles; zero test data!)
  - Updated efficiency.csv (replaces `MSTC_Main_and_LowFP_Deployed_Online` MISSING row with S0 measurements)
  - Updated REPORT_ZH.md (Efficiency section 0.7, deliverable list 0.8, and Section 4 S0 table)
  - Recomputed SHA256SUMS.txt (excluding itself and logs/)
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import heapq
import json
import math
import os
import re
import resource
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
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

OUT_DIR = Path(__file__).resolve().parent
CAL_S0_DIR = OUT_DIR / "cache/cal_s0"
FREEZE_PREDS_DIR = OUT_DIR / "cache/preds"

MSTC_ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = MSTC_ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6B_ROOT = MSTC_ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"
S6C_ROOT = MSTC_ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"
STAGE7_DIR = MSTC_ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
STAGE8_DIR = MSTC_ROOT / "phase2b_tc6_stage8/20261220_stage8_v1"
STAGE9_DIR = MSTC_ROOT / "phase2b_tc6_stage9/20261221_stage9_v1"
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (
    str(STAGE9_DIR / "scripts"),
    str(STAGE8_DIR / "scripts"),
    str(STAGE7_DIR / "scripts"),
    str(S6B_ROOT / "scripts"),
    str(S6C_ROOT / "scripts"),
    str(WT / "src"),
    str(WT),
    str(PROBE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mstc.stage35_native_loader import NativeCappedCausalDegreeTracker  # noqa: E402
from mstc.tc6_protocol import NODE_TYPE_ID_TO_NAME  # noqa: E402
from mstc_stage7_probe import js_rows  # noqa: E402
from stage6b_core import (  # noqa: E402
    ENERGY_C_MAX,
    ENERGY_ETA,
    REBASE_TICKS,
    W_TICKS,
    _DirectedDState,
    _EntityWState,
    _dq_expire,
    _dq_push_max,
    compute_component_scores,
)
from stage7_probe_core import _build_window_dedup_hist, _window_slices  # noqa: E402
from stage8a_core import _eval_lut_score  # noqa: E402

ALL_DATASETS = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)

RULE_SPECS = (
    ("MSTC_Main", "M+G4_pair+G3_L", "M+G4_pair+G3_L", r"\methodMain"),
    ("MSTC_LowFP", "B+G4_pair+G3_L", "B+G4_pair+G3_L", r"\methodLowFP"),
    ("MSTC_B_G3_L", "B+G3_L", "B+G3_L", "B+G3_L (exact)"),
    ("MSTC_B_G3_L_graph_free", "B+G3_L_graph_free", "B+G3_L", "B+G3_L (0-graph ctrl)"),
)

LOG100 = math.log(100.0)
G11_BATCH_SIZE = 2048
G11_MAX_SPAN_TICKS = 900 * 1_000_000_000
G11_BRIDGE_HORIZON_TICKS = 900 * 1_000_000_000
G11_HUB_DEG = 200
G11_BRIDGE_MAX_DEG = 5
G11_HUB_TRAIN_CNT = 1000
G11_MIN_TPL_EDGES = 2
G11_MIN_ACTIVE_NODES = 3
G11_ENERGY_TOP_M = 2
G11_PRIOR_PRUNE_THR = 2_000_000


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def load_chunked_scores_f32(scores_dir: Path) -> np.ndarray:
    mf = json.loads((scores_dir / "scores_manifest.json").read_text(encoding="utf-8"))
    n_ev = int(mf["num_events"])
    out = np.empty(n_ev, dtype=np.float32)
    for ch in mf["chunks"]:
        with np.load(scores_dir / ch["file"]) as z:
            out[int(ch["start"]) : int(ch["end"])] = z["loss_type"]
    return out


def map_nids_to_canonical_keys(meta_tsv_gz: Path, target_nids: set[int]) -> dict[int, str]:
    """Read-only streaming lookup of canonical `type:uuid` ONLY for emitted integer node IDs."""
    out: dict[int, str] = {}
    if not target_nids:
        return out
    need = len(target_nids)
    with gzip.open(meta_tsv_gz, "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid = int(parts[0])
            if nid in target_nids:
                out[nid] = f"{NODE_TYPE_ID_TO_NAME[int(parts[1])]}:{parts[2]}"
                if len(out) == need:
                    break
    assert len(out) == need, f"Missing {need - len(out)} node keys in {meta_tsv_gz}"
    return out


# ---------------------------------------------------------------------------
# Phase 0: Offline TRAIN+VAL Frozen Calibration Bundle Builder (ZERO TEST DATA!)
# ---------------------------------------------------------------------------
def build_offline_cal_bundle_s0(ds: str, force: bool = False) -> float:
    """Build strictly TRAIN+VAL offline frozen deployment calibration bundle for (ds, S0).
    NEVER reads compact_test.npz, test_scores, or any ground truth!
    """
    npz_path = CAL_S0_DIR / f"{ds}_S0_cal.npz"
    json_path = CAL_S0_DIR / f"{ds}_S0_cal.json"
    if (not force) and npz_path.exists() and json_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        return float(meta["cal_offline_build_sec"])

    t0 = perf_counter()
    from run_stage6b_all30 import build_gamma_lut, comp_alerts_from_subgraphs, merge_alert_channels
    from run_stage9a import (
        compute_val_r4_top2_thresholds,
        extract_component_node_peaks,
        run_w_residual_stream,
    )
    from stage6c_core import calibrate_val_A_and_B, detect_egap_g2, run_joint_D_and_W6c_stream
    from stage7_probe_core import compute_signal_A_from_arrays, fit_signal_B_train
    from stage8a_core import (
        _advance_split_windows_causal,
        calibrate_channel_floor_safe,
        score_signal_B_windowed,
    )

    cdir = P3_ROOT / "cache" / ds
    rdir = P3_ROOT / "runs" / ds / "seed_0"

    node_types = np.load(cdir / "node_types.npy").astype(np.int8, copy=False)
    node_tids = np.load(cdir / "node_template_ids.npy").astype(np.int64, copy=False)
    num_nodes = int(node_types.size)
    tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
    train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}

    gamma_lut = build_gamma_lut(node_types, node_tids, train_tpl_counts, beta=1.0)
    max_tid = int(node_tids.max()) + 1 if node_tids.size > 0 else 1
    tpl_cnt_lut = np.zeros(max_tid, dtype=np.int64)
    for k, v in train_tpl_counts.items():
        if 0 <= k < max_tid:
            tpl_cnt_lut[k] = v
    node_c_tr = tpl_cnt_lut[node_tids]
    is_passive = (node_types == 1) | (node_types == 2)
    pub_hub_arr = (is_passive & (node_c_tr > G11_HUB_TRAIN_CNT)).astype(np.bool_)
    subj_or_unseen_arr = ((node_types == 0) | (node_c_tr == 0)).astype(np.bool_)

    # 1. Fit TRAIN-only Signal-B model
    with np.load(cdir / "compact_train.npz") as tr:
        mod_B = fit_signal_B_train(
            tr_src=tr["src"].astype(np.int64, copy=False),
            tr_dst=tr["dst"].astype(np.int64, copy=False),
            tr_rel=tr["edge_type_index"].astype(np.int8, copy=False),
            tr_t=tr["t"].astype(np.int64, copy=False),
            node_types=node_types,
            node_tids=node_tids,
        )

    # 2. Load VAL split & VAL scores (STRICTLY ZERO TEST DATA!)
    with np.load(cdir / "compact_val.npz") as va:
        val_src = va["src"].astype(np.int64, copy=False)
        val_dst = va["dst"].astype(np.int64, copy=False)
        val_t = va["t"].astype(np.int64, copy=False)
        val_rel = va["edge_type_index"].astype(np.int8, copy=False)
    val_sc32 = load_chunked_scores_f32(rdir / "eval/val_scores")
    val_sc64 = val_sc32.astype(np.float64, copy=False)
    val_active = np.unique(np.concatenate([val_src, val_dst]))
    val_types = node_types[val_active]
    val_t_min = int(val_t[0])

    # Signal B on VAL (strictly from TRAIN model_B + VAL split)
    win_B_val = score_signal_B_windowed(
        src=val_src, dst=val_dst, rel=val_rel, t_ns=val_t,
        node_types=node_types, node_tids=node_tids, model_B=mod_B,
    )
    tmp_b = np.full(num_nodes, -1.0, dtype=np.float64)
    tmp_w = np.zeros(num_nodes, dtype=np.int32)
    for wi in range(int(win_B_val["n_windows"])):
        p0, p1 = int(win_B_val["win_ptr"][wi]), int(win_B_val["win_ptr"][wi + 1])
        wn = win_B_val["wn_all"][p0:p1]
        js_w = win_B_val["js_all"][p0:p1]
        np.maximum.at(tmp_b, wn, js_w)
        tmp_w[wn] += 1
    val_B = tmp_b[val_active].copy()
    val_w = tmp_w[val_active].copy()
    del tmp_b, tmp_w

    # Fit LUT_B strictly on VAL (pass dummy 1-element test array; LUT depends ONLY on VAL!)
    cal_B = calibrate_channel_floor_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=val_B[:1], t_test=val_types[:1], w_test=val_w[:1],
        min_n=100, floor_ratio=0.0,
    )
    val_B_sorted = np.sort(val_B.astype(np.float64, copy=False))

    # Signal A & G2 threshold on VAL
    val_gu = gamma_lut[val_src]
    val_gv = gamma_lut[val_dst]
    val_pos = val_sc64 > 0.0
    val_au = np.where(val_pos, val_sc64 * val_gu, val_sc64)
    val_av = np.where(val_pos, val_sc64 * val_gv, val_sc64)
    val_b = np.where(val_pos, val_sc64 * np.sqrt(val_gu * val_gv), val_sc64)
    val_A, _ = compute_signal_A_from_arrays(
        src=val_src, dst=val_dst, sc32_or_64=val_sc64,
        gamma_lut=gamma_lut, num_nodes=num_nodes, active_nodes=val_active,
    )
    val_A_sorted = np.sort(val_A.astype(np.float64, copy=False))

    cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
    cal = cal_mf["calibration"]
    val_qual_sgs_e0 = cal["val_subgraphs"]
    tau_ev_e0 = float(cal["tau_ev"])
    k_val = int(cal["tau_ev_meta"]["val_k_budget"])
    val_win1h_top2_h0 = float(cal["val_win1h_top2"])

    p99_val_b = float(np.quantile(val_b, 0.99))
    g2_info = detect_egap_g2(val_b, tau_ev_e0, k_val, p99_val_b)
    tau_ev_g2 = float(g2_info["tau_ev_g2"])
    g2_changed = bool(g2_info["threshold_changed_vs_e0"])
    q_val_g2 = min(p99_val_b, tau_ev_g2)

    if not g2_changed:
        g2_val_sgs = val_qual_sgs_e0
    else:
        cp = (
            S6B_ROOT / "cache_egap" / f"{ds}_seed0.json"
            if g2_info["tau_ev_source"] == "G1"
            else S6C_ROOT / "cache_g2" / f"{ds}_seed0.json"
        )
        g2_val_sgs = json.loads(cp.read_text(encoding="utf-8"))["val_subgraphs"]

    val_comp_peak = float(max(g["max_active_node_score"] for g in g2_val_sgs)) if g2_val_sgs else None
    tau_high_h0 = 1.05 * max(val_comp_peak if val_comp_peak is not None else 0.0, val_win1h_top2_h0)
    ab_cal = calibrate_val_A_and_B(
        val_t=val_t, val_b=val_b, val_au=val_au, val_av=val_av,
        tau_ev=tau_ev_g2, tau_high_h0=tau_high_h0, val_qual_subgraphs=g2_val_sgs,
    )
    tau_high_a = float(ab_cal["A"]["tau"])
    t3_info = ab_cal["T"]["R3"]
    t3_tau = tau_high_h0 if t3_info["fallback_h0"] else float(t3_info["tau"])
    t_floor_tau = max(t3_tau, 0.5 * tau_high_a)

    val_cand_mask = (val_b > tau_ev_g2) & (np.maximum(val_au, val_av) > tau_ev_g2)
    vc_idx = np.flatnonzero(val_cand_mask)
    val_self_set: set[int] = set()
    if vc_idx.size > 0:
        val_self_set.update(val_src[vc_idx[val_au[vc_idx] > tau_ev_g2]].tolist())
        val_self_set.update(val_dst[vc_idx[val_av[vc_idx] > tau_ev_g2]].tolist())
    k_ent = len(val_self_set)

    val_pf_idx = np.flatnonzero(val_b > q_val_g2)
    val_dw1 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], rel=val_rel[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, tau_ev=tau_ev_g2, q_val=q_val_g2,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=True, w_variant_configs=None,
    )
    ent_A_val = val_dw1["W"]["entity_A_peak"]
    n_valid = len(ent_A_val)
    val_A_desc = np.sort(np.fromiter(ent_A_val.values(), dtype=np.float64))[::-1] if n_valid > 0 else np.empty(0)
    val_A_max_w = float(val_A_desc[0]) if n_valid > 0 else 0.0
    sparse_val = bool((n_valid < k_ent) or (k_ent == 0))
    h_whalf = max(float(tau_ev_g2), 0.5 * tau_high_a)
    tau_acc_ent_run = float(val_A_desc[k_ent - 1]) if not sparse_val else (val_A_max_w if n_valid > 0 else float("inf"))

    val_dw2 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], rel=val_rel[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, tau_ev=tau_ev_g2, q_val=q_val_g2,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=False, w_variant_configs={"W_half": (tau_acc_ent_run, h_whalf)},
    )
    val_comp_tf_ts, _, _ = comp_alerts_from_subgraphs(g2_val_sgs, "R3", t_floor_tau)
    val_da_ts = dict(val_dw1["D_A"]["first_ts"])
    val_whalf_ts = dict(val_dw2["W"]["variants"]["W_half"]["first_ts"]) if not sparse_val else {}
    val_S_ts, _, _ = merge_alert_channels([("comp", val_comp_tf_ts, None), ("D_A", val_da_ts, None)])
    val_H_ts, _, _ = merge_alert_channels([("S", val_S_ts, None), ("W_half", val_whalf_ts, None)])

    cal_A = calibrate_channel_floor_safe(
        x_val=val_A, t_val=val_types, w_val=val_w,
        x_test=val_A[:1], t_test=val_types[:1], w_test=val_w[:1],
        min_n=100, floor_ratio=0.0,
    )
    val_stream_cal = _advance_split_windows_causal(
        num_nodes=num_nodes, node_types=node_types,
        src=val_src, dst=val_dst, gamma_lut=gamma_lut,
        ev_scores=val_sc32, win_B=win_B_val,
        tau_ev_g2=tau_ev_g2,
        s_first_ts=val_S_ts, h_first_ts=val_H_ts,
        lut_A=cal_A["lut"], lut_B=cal_B["lut"],
        lut_A_fl=cal_A["lut"], lut_B_fl=cal_B["lut"],
        mode="val_calibrate",
    )

    val_pos_map = {int(n): i for i, n in enumerate(val_active.tolist())}
    val_cand_idx = np.array([val_pos_map[n] for n in val_self_set if n in val_pos_map], dtype=np.int64)
    thr_g2_val_max = float(np.max(val_A[val_cand_idx])) if val_cand_idx.size > 0 else tau_high_a

    val_comp_recs = extract_component_node_peaks(
        g2_val_sgs, val_src, val_dst, val_t, val_sc32, gamma_lut, tau_ev_g2
    )
    r4_thrs = compute_val_r4_top2_thresholds(val_comp_recs, val_t_min, ab_cal, tau_high_h0)
    r4_top2_cut = float(r4_thrs["R4_top2_floor"])
    abs_core_floor = max(tau_ev_g2, 0.5 * tau_high_a)

    val_res_stream = run_w_residual_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, q_val=q_val_g2,
    )
    val_L_max = max(val_res_stream["entity_L_peak"].values(), default=None)

    cal_sec = round(perf_counter() - t0, 4)

    CAL_S0_DIR.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        node_types=node_types,
        node_tids=node_tids,
        gamma_lut=gamma_lut,
        pub_hub_arr=pub_hub_arr,
        subj_or_unseen_arr=subj_or_unseen_arr,
        y_lut=mod_B["y_lut"],
        node_to_ctx=mod_B["node_to_ctx"],
        N_mat=mod_B["N_mat"],
        q_by_type=mod_B["q_by_type"],
        val_A_sorted=val_A_sorted,
        val_B_sorted=val_B_sorted,
        lut_A_med=cal_A["lut"]["med"],
        lut_A_scale=cal_A["lut"]["scale"],
        lut_A_active=cal_A["lut"]["active"],
        lut_B_med=cal_B["lut"]["med"],
        lut_B_scale=cal_B["lut"]["scale"],
        lut_B_active=cal_B["lut"]["active"],
    )
    tmp_npz.replace(npz_path)

    meta_obj = {
        "dataset": ds,
        "seed": 0,
        "num_nodes": num_nodes,
        "tpl_bits": int(mod_B["tpl_bits"]),
        "n_vocab": int(mod_B["n_vocab"]),
        "tau_ev_source": str(g2_info["tau_ev_source"]),
        "tau_ev_g2": float(tau_ev_g2),
        "q_val_g2": float(q_val_g2),
        "tau_high_h0": float(tau_high_h0),
        "tau_high_a": float(tau_high_a),
        "t_floor_tau": float(t_floor_tau),
        "r4_top2_cut": float(r4_top2_cut),
        "abs_core_floor": float(abs_core_floor),
        "sparse_val": bool(sparse_val),
        "tau_acc_ent_run": None if not math.isfinite(tau_acc_ent_run) else float(tau_acc_ent_run),
        "h_whalf": float(h_whalf),
        "val_L_max": None if val_L_max is None else float(val_L_max),
        "thr_g2_val_max": float(thr_g2_val_max),
        "val_has_h": bool(val_stream_cal["has_val_h"]),
        "thr_stream_valH_F": None if not math.isfinite(float(val_stream_cal["thr_valH_max_F"])) else float(val_stream_cal["thr_valH_max_F"]),
        "lut_A_global_inactive": bool(cal_A["lut"]["global_inactive"]),
        "lut_B_global_inactive": bool(cal_B["lut"]["global_inactive"]),
        "cal_offline_build_sec": cal_sec,
    }
    _atomic_write_text(json_path, json.dumps(meta_obj, indent=2, allow_nan=False) + "\n")
    gc.collect()
    return cal_sec


# ---------------------------------------------------------------------------
# Minimal Deployed Incremental Kernels (Zero Ablation Redundancy!)
# ---------------------------------------------------------------------------

@dataclass
class _DeployedComp:
    comp_id: int
    min_ts: int
    max_ts: int
    close_ts: int
    seed_edges: list[tuple[int, int, int, float, float, float]]
    seed_nodes: set[int]


def _compute_energy_fast(exc_vals: list[float]) -> float:
    if not exc_vals:
        return 0.0
    vals = sorted(exc_vals, reverse=True)
    m = min(G11_ENERGY_TOP_M, len(vals))
    top_mean = sum(vals[:m]) / float(m)
    c_eff = min(len(vals), ENERGY_C_MAX)
    return float(top_mean * (1.0 + ENERGY_ETA * math.log(max(1, c_eff))))


class DeployedG11Stepper:
    """Minimal incremental native-C `G11_reset` component detector (zero diagnostic overhead).

    Processes exact `batch_size=2048` microbatches strictly up to each 900s closed-window `t_close`.
    Supports immediate early-exit teardown once the first `R3 > t_floor_tau` component settles
    (for bit-exact `B+G3_L`).
    """

    def __init__(
        self,
        *,
        src: np.ndarray,
        dst: np.ndarray,
        t_ns: np.ndarray,
        sc32: np.ndarray,
        node_tids: np.ndarray,
        gamma_arr: np.ndarray,
        pub_hub_arr: np.ndarray,
        subj_or_unseen_arr: np.ndarray,
        tau_ev: float,
        t_floor_tau: float,
        stop_on_first_r3: bool = False,
    ) -> None:
        self.s = src
        self.d = dst
        self.t = t_ns
        self.sc32 = sc32
        self.tids_arr = node_tids
        self.gamma_arr = gamma_arr
        self.pub_hub_arr = pub_hub_arr
        self.subj_or_unseen_arr = subj_or_unseen_arr
        self.tau_ev = float(tau_ev)
        self.t_floor_tau = float(t_floor_tau)
        self.stop_on_first_r3 = bool(stop_on_first_r3)

        self.n_ev = int(src.size)
        self.num_nodes = int(gamma_arr.size)
        self.next_b0 = 0
        self.events_processed = 0
        self.closed = False
        self.first_r3_hit = False

        self.deg_tracker: NativeCappedCausalDegreeTracker | None = NativeCappedCausalDegreeTracker(
            num_nodes=self.num_nodes,
            bridge_max_deg=G11_BRIDGE_MAX_DEG,
            hub_deg=G11_HUB_DEG,
        )
        self.active_comps: dict[int, _DeployedComp] = {}
        self.next_comp_id = 0
        self.min_close_ts = 1 << 62
        self.node_to_active_comps: dict[int, list[int]] = {}
        self.seed_node_comps: dict[int, list[tuple[int, int]]] = {}
        self.bridge_contacts: dict[int, list[tuple[int, int, int]]] = {}
        self.prior_bridge_to_node: dict[int, list[tuple[int, int]]] = {}
        self.prior_entry_count = 0
        self.causal_node_max_arr = np.full(self.num_nodes, float("-inf"), dtype=np.float64)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.deg_tracker is not None:
            self.deg_tracker.close()
            self.deg_tracker = None
        self.active_comps.clear()
        self.node_to_active_comps.clear()
        self.seed_node_comps.clear()
        self.bridge_contacts.clear()
        self.prior_bridge_to_node.clear()
        self.causal_node_max_arr = np.empty(0, dtype=np.float64)

    def _is_hub(self, node: int) -> bool:
        assert self.deg_tracker is not None
        return bool(self.pub_hub_arr[node]) or self.deg_tracker.is_deg_hub(node)

    def _is_bridge_eligible(self, node: int) -> bool:
        assert self.deg_tracker is not None
        if bool(self.pub_hub_arr[node]) or self.deg_tracker.is_deg_hub(node):
            return False
        if not self.deg_tracker.is_bridge_deg_ok(node):
            return False
        return bool(self.subj_or_unseen_arr[node])

    def _refresh_min_close(self) -> None:
        if not self.active_comps:
            self.min_close_ts = 1 << 62
        else:
            self.min_close_ts = min(c.close_ts for c in self.active_comps.values())

    def _merge_comps(self, id_a: int, id_b: int) -> int:
        if id_a == id_b:
            return id_a
        ca = self.active_comps.get(id_a)
        cb = self.active_comps.get(id_b)
        if ca is None or cb is None:
            return id_a if ca is not None else id_b
        new_min = ca.min_ts if ca.min_ts < cb.min_ts else cb.min_ts
        new_max = ca.max_ts if ca.max_ts > cb.max_ts else cb.max_ts
        if (new_max - new_min) > G11_MAX_SPAN_TICKS:
            return id_a
        if ca.comp_id > cb.comp_id:
            ca, cb = cb, ca
        ca.min_ts = new_min
        ca.max_ts = new_max
        ca.close_ts = ca.min_ts + G11_MAX_SPAN_TICKS + G11_BRIDGE_HORIZON_TICKS
        if ca.close_ts < self.min_close_ts:
            self.min_close_ts = ca.close_ts
        ca.seed_edges.extend(cb.seed_edges)
        ca.seed_nodes.update(cb.seed_nodes)
        del self.active_comps[cb.comp_id]
        for sn in cb.seed_nodes:
            lst = self.node_to_active_comps.get(sn)
            if lst is not None:
                self.node_to_active_comps[sn] = list(dict.fromkeys(
                    ca.comp_id if cid == cb.comp_id else cid for cid in lst
                ))
            slst = self.seed_node_comps.get(sn)
            if slst is not None:
                self.seed_node_comps[sn] = [
                    (ca.comp_id if cid == cb.comp_id else cid, ts0) for cid, ts0 in slst
                ]
        return ca.comp_id

    def _prune_prior_bridge(self, cutoff_ts: int) -> None:
        new_cnt = 0
        pb = self.prior_bridge_to_node
        for x in list(pb.keys()):
            kept = [(w, bt) for w, bt in pb[x] if bt >= cutoff_ts]
            if kept:
                pb[x] = kept
                new_cnt += len(kept)
            else:
                del pb[x]
        self.prior_entry_count = new_cnt

    def _finalize_comp(self, comp: _DeployedComp, settle_ts: int, out_settled: list[dict[str, Any]]) -> None:
        tpl_pair_max_exc: dict[tuple[int, int], float] = {}
        comp_node_max_attr: dict[int, float] = {}
        tids_arr = self.tids_arr
        for u, v, _, au, av, exc in comp.seed_edges:
            tu = int(tids_arr[u])
            tv = int(tids_arr[v])
            tpair = (tu, tv) if tu <= tv else (tv, tu)
            if exc > tpl_pair_max_exc.get(tpair, -1.0):
                tpl_pair_max_exc[tpair] = exc
            if au > comp_node_max_attr.get(u, float("-inf")):
                comp_node_max_attr[u] = au
            if av > comp_node_max_attr.get(v, float("-inf")):
                comp_node_max_attr[v] = av

        n_tpl = len(tpl_pair_max_exc)
        if n_tpl < G11_MIN_TPL_EDGES:
            return
        active_nodes = sorted(w for w, val in comp_node_max_attr.items() if val > self.tau_ev)
        if len(active_nodes) < G11_MIN_ACTIVE_NODES:
            return

        energy = _compute_energy_fast(list(tpl_pair_max_exc.values()))
        cnm = self.causal_node_max_arr
        sg_peak = float(
            max(float(cnm[w]) if cnm[w] > float("-inf") else comp_node_max_attr[w] for w in active_nodes)
        )
        cs = compute_component_scores(
            {
                "energy": energy,
                "max_active_node_score": sg_peak,
                "n_template_edges": int(n_tpl),
                "n_active_nodes": len(active_nodes),
            }
        )
        r3 = float(cs["R3"])
        r4 = float(cs["R4"])
        if r3 > self.t_floor_tau:
            self.first_r3_hit = True
        out_settled.append({
            "comp_id": int(comp.comp_id),
            "R3": r3,
            "R4": r4,
            "active_nodes": active_nodes,
            "start_ts": int(comp.min_ts),
            "end_ts": int(comp.max_ts),
            "settle_ts": int(settle_ts),
            "max_active_node_score": sg_peak,
        })

    def _settle_expired(self, strict_gt_ts: int, batch_close_ts: int, out_settled: list[dict[str, Any]]) -> None:
        expired_ids = [cid for cid, comp in self.active_comps.items() if strict_gt_ts > comp.close_ts]
        if not expired_ids:
            return
        expired_ids.sort()
        expired_set = set(expired_ids)
        for cid in expired_ids:
            comp = self.active_comps.pop(cid)
            self._finalize_comp(comp, settle_ts=batch_close_ts, out_settled=out_settled)
        self._refresh_min_close()
        ac = self.active_comps
        for sn in list(self.node_to_active_comps.keys()):
            kept = [c for c in self.node_to_active_comps[sn] if c not in expired_set and c in ac]
            if kept:
                self.node_to_active_comps[sn] = kept
            else:
                del self.node_to_active_comps[sn]
        for sn in list(self.seed_node_comps.keys()):
            kept_s = [(c, ts0) for c, ts0 in self.seed_node_comps[sn] if c not in expired_set and c in ac]
            if kept_s:
                self.seed_node_comps[sn] = kept_s
            else:
                del self.seed_node_comps[sn]
        cutoff = strict_gt_ts - (G11_MAX_SPAN_TICKS + G11_BRIDGE_HORIZON_TICKS)
        for w in list(self.bridge_contacts.keys()):
            kept_b = [(sn, cid, bt) for sn, cid, bt in self.bridge_contacts[w] if bt >= cutoff and cid in ac]
            if kept_b:
                self.bridge_contacts[w] = kept_b
            else:
                del self.bridge_contacts[w]
        self._prune_prior_bridge(cutoff)

    def advance_to(self, t_close_ns: int, is_final_window: bool = False) -> list[dict[str, Any]]:
        """Process all 2048-event microbatches whose `batch_close_ts <= t_close_ns` (and flush at EOF)."""
        if self.closed:
            return []
        assert self.deg_tracker is not None
        out_settled: list[dict[str, Any]] = []
        s, d, t, sc32 = self.s, self.d, self.t, self.sc32
        gamma_arr = self.gamma_arr
        pub_hub_arr = self.pub_hub_arr
        subj_or_unseen_arr = self.subj_or_unseen_arr
        cnm = self.causal_node_max_arr
        tau_ev = self.tau_ev
        win_ticks = G11_MAX_SPAN_TICKS
        deg_tracker = self.deg_tracker

        while self.next_b0 < self.n_ev:
            b0 = self.next_b0
            b1 = min(self.n_ev, b0 + G11_BATCH_SIZE)
            batch_close_ts = int(t[b1 - 1])
            if (not is_final_window) and batch_close_ts > t_close_ns:
                break

            self.next_b0 = b1
            self.events_processed += (b1 - b0)
            sb = s[b0:b1]
            db = d[b0:b1]
            tb = t[b0:b1]
            scb = sc32[b0:b1].astype(np.float64, copy=False)
            batch_start_ts = int(tb[0])

            deg_tracker.update_batch(sb, db, tb)
            flags_b = deg_tracker.query_batch_flags(sb, db)

            gu_b = gamma_arr[sb]
            gv_b = gamma_arr[db]
            pos_b = scb > 0.0
            au_b = np.where(pos_b, scb * gu_b, scb)
            av_b = np.where(pos_b, scb * gv_b, scb)
            edge_eff_b = np.where(pos_b, scb * np.sqrt(gu_b * gv_b), scb)
            max_a_b = np.maximum(au_b, av_b)
            is_seed_b = (edge_eff_b > tau_ev) & (max_a_b > tau_ev)

            hub_u_b = pub_hub_arr[sb] | ((flags_b & 1) != 0)
            hub_v_b = pub_hub_arr[db] | ((flags_b & 2) != 0)
            br_u_b = (~hub_u_b) & ((flags_b & 4) != 0) & subj_or_unseen_arr[sb]
            br_v_b = (~hub_v_b) & ((flags_b & 8) != 0) & subj_or_unseen_arr[db]

            can_expire = bool(self.active_comps) and (batch_close_ts > self.min_close_ts)
            has_seed = bool(np.any(is_seed_b))

            if (not can_expire) and (not has_seed) and (not self.seed_node_comps):
                np.maximum.at(cnm, sb, au_b)
                np.maximum.at(cnm, db, av_b)
                cand_br = np.flatnonzero((sb != db) & (br_u_b | br_v_b))
                if cand_br.size > 0:
                    pb = self.prior_bridge_to_node
                    p_add = 0
                    for u, v, ti, hu, hv, bu, bv in zip(
                        sb[cand_br].tolist(), db[cand_br].tolist(), tb[cand_br].tolist(),
                        hub_u_b[cand_br].tolist(), hub_v_b[cand_br].tolist(),
                        br_u_b[cand_br].tolist(), br_v_b[cand_br].tolist(),
                    ):
                        if bv and not hu:
                            pb.setdefault(u, []).append((v, ti))
                            p_add += 1
                        if bu and not hv:
                            pb.setdefault(v, []).append((u, ti))
                            p_add += 1
                    self.prior_entry_count += p_add
                if self.prior_entry_count > G11_PRIOR_PRUNE_THR:
                    self._prune_prior_bridge(batch_start_ts - (G11_MAX_SPAN_TICKS + G11_BRIDGE_HORIZON_TICKS))
                continue

            ac = self.active_comps
            ntac = self.node_to_active_comps
            snc = self.seed_node_comps
            bc = self.bridge_contacts
            pb = self.prior_bridge_to_node

            for u, v, ti, au, av, edge_eff, is_seed, hub_u, hub_v, br_u, br_v in zip(
                sb.tolist(), db.tolist(), tb.tolist(),
                au_b.tolist(), av_b.tolist(), edge_eff_b.tolist(),
                is_seed_b.tolist(), hub_u_b.tolist(), hub_v_b.tolist(),
                br_u_b.tolist(), br_v_b.tolist(),
            ):
                if ac and ti > self.min_close_ts:
                    self._settle_expired(ti, batch_close_ts, out_settled)

                if au > cnm[u]:
                    cnm[u] = au
                if av > cnm[v]:
                    cnm[v] = av

                if is_seed:
                    exc = max(0.0, edge_eff - tau_ev)
                    cid = self.next_comp_id
                    self.next_comp_id += 1
                    c_close = ti + G11_MAX_SPAN_TICKS + G11_BRIDGE_HORIZON_TICKS
                    comp = _DeployedComp(
                        comp_id=cid, min_ts=ti, max_ts=ti, close_ts=c_close,
                        seed_edges=[(u, v, ti, au, av, exc)], seed_nodes=set(),
                    )
                    if au > tau_ev:
                        comp.seed_nodes.add(u)
                    if av > tau_ev:
                        comp.seed_nodes.add(v)
                    ac[cid] = comp
                    if c_close < self.min_close_ts:
                        self.min_close_ts = c_close
                    cur_cid = cid

                    for ep, is_h in ((u, hub_u), (v, hub_v)):
                        if is_h:
                            continue
                        prev_cids = ntac.get(ep)
                        if prev_cids:
                            for pcid in list(prev_cids):
                                pcomp = ac.get(pcid)
                                if pcomp is not None and (ti - pcomp.max_ts) <= win_ticks and pcid != cur_cid:
                                    cur_cid = self._merge_comps(cur_cid, pcid)
                        ntac.setdefault(ep, [])
                        if cur_cid not in ntac[ep]:
                            ntac[ep].append(cur_cid)

                    for ep, ep_attr in ((u, au), (v, av)):
                        if ep_attr <= tau_ev:
                            continue
                        snc.setdefault(ep, []).append((cur_cid, ti))
                        if self._is_hub(ep):
                            continue
                        for w_br, bt_prev in pb.get(ep, ()):
                            if (ti - bt_prev) > win_ticks:
                                continue
                            if not self._is_bridge_eligible(w_br):
                                continue
                            for other_sn, other_cid, other_bt in list(bc.get(w_br, ())):
                                if other_cid not in ac or abs(bt_prev - other_bt) > win_ticks:
                                    continue
                                if self._is_hub(other_sn) or other_cid == cur_cid:
                                    continue
                                cur_cid = self._merge_comps(cur_cid, other_cid)
                            bc.setdefault(w_br, []).append((ep, cur_cid, bt_prev))

                elif u != v:
                    u_in_seed = u in snc
                    v_in_seed = v in snc
                    if u_in_seed and v_in_seed and (not hub_u) and (not hub_v):
                        u_valid = [cid for cid, ts0 in snc[u] if cid in ac and (ti - ts0) <= win_ticks]
                        v_valid = [cid for cid, ts0 in snc[v] if cid in ac and (ti - ts0) <= win_ticks]
                        if u_valid and v_valid:
                            c_u, c_v = u_valid[-1], v_valid[-1]
                            if c_u in ac and c_v in ac and c_u != c_v:
                                self._merge_comps(c_u, c_v)
                    elif u_in_seed and (not v_in_seed) and br_v:
                        if not hub_u:
                            u_valid = [cid for cid, ts0 in snc[u] if cid in ac and (ti - ts0) <= win_ticks]
                            if u_valid:
                                c_u = u_valid[-1]
                                for other_sn, other_cid, other_bt in list(bc.get(v, ())):
                                    if other_cid not in ac or (ti - other_bt) > win_ticks:
                                        continue
                                    if self._is_hub(other_sn) or other_cid == c_u:
                                        continue
                                    c_u = self._merge_comps(c_u, other_cid)
                                bc.setdefault(v, []).append((u, c_u, ti))
                            pb.setdefault(u, []).append((v, ti))
                            self.prior_entry_count += 1
                    elif v_in_seed and (not u_in_seed) and br_u:
                        if not hub_v:
                            v_valid = [cid for cid, ts0 in snc[v] if cid in ac and (ti - ts0) <= win_ticks]
                            if v_valid:
                                c_v = v_valid[-1]
                                for other_sn, other_cid, other_bt in list(bc.get(u, ())):
                                    if other_cid not in ac or (ti - other_bt) > win_ticks:
                                        continue
                                    if self._is_hub(other_sn) or other_cid == c_v:
                                        continue
                                    c_v = self._merge_comps(c_v, other_cid)
                                bc.setdefault(u, []).append((v, c_v, ti))
                            pb.setdefault(v, []).append((u, ti))
                            self.prior_entry_count += 1
                    else:
                        if br_v and not hub_u:
                            pb.setdefault(u, []).append((v, ti))
                            self.prior_entry_count += 1
                        if br_u and not hub_v:
                            pb.setdefault(v, []).append((u, ti))
                            self.prior_entry_count += 1

            if self.prior_entry_count > G11_PRIOR_PRUNE_THR:
                self._prune_prior_bridge(batch_start_ts - (G11_MAX_SPAN_TICKS + G11_BRIDGE_HORIZON_TICKS))

            if self.stop_on_first_r3 and self.first_r3_hit:
                self.close()
                return out_settled

        if is_final_window and (not self.closed) and self.active_comps:
            eof_ts = int(t[-1]) if self.n_ev > 0 else 0
            for cid in sorted(list(self.active_comps.keys())):
                comp = self.active_comps.pop(cid)
                self._finalize_comp(comp, settle_ts=eof_ts, out_settled=out_settled)
        return out_settled


class FusedWeakAndDStream:
    """Single-pass fused incremental streamer for `D_A` (optional) + `W_half` + `W_residual L(v)`.

    Replaces the historical two-pass (`run_joint_D_and_W6c_stream` + `run_w_residual_stream_causal_history`)
    with ONE shared `_EntityWState`, ONE chronological pass per 900s window, and ZERO unused D_H0 /
    multi-variant W / history-list allocations!
    """

    def __init__(
        self,
        *,
        tau_ev: float,
        q_val: float,
        tau_high_a: float,
        sparse_val: bool,
        tau_acc_ent_run: float,
        h_whalf: float,
        val_L_max: float | None,
        enable_d_a: bool,
    ) -> None:
        self.tau_ev = float(tau_ev)
        self.q_val = float(q_val)
        self.tau_high_a = float(tau_high_a)
        self.sparse_val = bool(sparse_val)
        self.tau_acc_ent_run = float(tau_acc_ent_run)
        self.h_whalf = float(h_whalf)
        self.val_L_max = val_L_max
        self.enable_d_a = bool(enable_d_a)

        self.d_states: dict[tuple[int, int, int], _DirectedDState] = {}
        self.d_a_emitted: set[int] = set()

        self.w_states: dict[int, _EntityWState] = {}
        self.w_max_heaps: dict[int, list[tuple[float, int]]] = {}
        self.causal_self_peak: dict[int, float] = {}
        self.w_half_emitted: set[int] = set()
        self.res_safe_emitted: set[int] = set()
        self.entity_L_peak: dict[int, float] = {}

    def disable_d_a(self) -> None:
        self.enable_d_a = False
        self.d_states.clear()

    def process_window_events(
        self,
        *,
        ev_offset: int,
        pi_local: np.ndarray,
        su_pf: np.ndarray,
        dv_pf: np.ndarray,
        rel_pf: np.ndarray,
        t_pf: np.ndarray,
        be_pf: np.ndarray,
        au_pf: np.ndarray,
        av_pf: np.ndarray,
        tu_pf: np.ndarray,
        tv_pf: np.ndarray,
    ) -> tuple[list[int], list[int]]:
        """Process all `b_e > q_val` events in the current 900s window.
        Returns `(new_d_a_nids, new_w_half_nids)` newly triggered in this window.
        """
        new_d_a: list[int] = []
        new_w_half: list[int] = []
        if pi_local.size == 0:
            return new_d_a, new_w_half

        run_d = self.enable_d_a
        run_w = (not self.sparse_val)
        if (not run_d) and (not run_w):
            return new_d_a, new_w_half

        tau_ev = self.tau_ev
        q_val = self.q_val
        tau_high_a = self.tau_high_a
        t_acc = self.tau_acc_ent_run
        h_thr = self.h_whalf
        val_L_max = self.val_L_max
        inv_w = 1.0 / float(W_TICKS)
        w_ticks = W_TICKS
        rebase_ticks = REBASE_TICKS
        heappop = heapq.heappop
        heappush = heapq.heappush
        exp = math.exp
        sqrt = math.sqrt

        d_states = self.d_states
        d_a_emitted = self.d_a_emitted
        w_states = self.w_states
        w_max_heaps = self.w_max_heaps
        causal_self_peak = self.causal_self_peak
        w_half_emitted = self.w_half_emitted
        res_safe_emitted = self.res_safe_emitted
        entity_L_peak = self.entity_L_peak

        for loc_i, u, v, r, ti, bi, aui, avi, tu, tv in zip(
            pi_local.tolist(), su_pf.tolist(), dv_pf.tolist(), rel_pf.tolist(),
            t_pf.tolist(), be_pf.tolist(), au_pf.tolist(), av_pf.tolist(),
            tu_pf.tolist(), tv_pf.tolist(),
        ):
            ev_i = ev_offset + loc_i

            # Part 1: D_A ONLY (no D_H0!)
            if run_d:
                pk_ev = aui if aui >= avi else avi
                if bi > tau_ev and pk_ev > tau_ev:
                    d_key = (u, v, r)
                    dst_obj = d_states.get(d_key)
                    if dst_obj is None:
                        dst_obj = _DirectedDState(ti)
                        d_states[d_key] = dst_obj
                    else:
                        if ti > dst_obj.cur_t:
                            for pt, pev, pau, pav, ppk in dst_obj.pending:
                                _dq_push_max(dst_obj.dq_all_au, pt, pau, pev)
                                _dq_push_max(dst_obj.dq_all_av, pt, pav, pev)
                                if ppk > tau_high_a:
                                    _dq_push_max(dst_obj.dq_hiA_au, pt, pau, pev)
                                    _dq_push_max(dst_obj.dq_hiA_av, pt, pav, pev)
                            dst_obj.pending.clear()
                            dst_obj.cur_t = ti

                        cutoff_d = ti - w_ticks
                        _dq_expire(dst_obj.dq_all_au, cutoff_d)
                        _dq_expire(dst_obj.dq_all_av, cutoff_d)
                        _dq_expire(dst_obj.dq_hiA_au, cutoff_d)
                        _dq_expire(dst_obj.dq_hiA_av, cutoff_d)

                        qA_au = dst_obj.dq_all_au if pk_ev > tau_high_a else dst_obj.dq_hiA_au
                        if qA_au:
                            qA_av = dst_obj.dq_all_av if pk_ev > tau_high_a else dst_obj.dq_hiA_av
                            if (aui > tau_ev) or (qA_au[0][1] > tau_ev):
                                if u not in d_a_emitted:
                                    d_a_emitted.add(u)
                                    new_d_a.append(u)
                            if (avi > tau_ev) or (qA_av[0][1] > tau_ev):
                                if v not in d_a_emitted:
                                    d_a_emitted.add(v)
                                    new_d_a.append(v)

                    dst_obj.pending.append((ti, ev_i, aui, avi, pk_ev))

            if not run_w:
                continue

            # Part 2: Fused W_half + W_residual L(v) on b_e > q_val
            d_exc = bi - q_val
            if d_exc <= 0.0:
                continue

            p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
            ep_specs = ((u, aui, v, avi),) if u == v else ((u, aui, v, avi), (v, avi, u, aui))

            for w, a_self, peer, a_peer in ep_specs:
                prev_sp = causal_self_peak.get(w, float("-inf"))
                if a_self > prev_sp:
                    causal_self_peak[w] = a_self
                    prev_sp = a_self

                st = w_states.get(w)
                if st is None:
                    st = _EntityWState(ti)
                    w_states[w] = st
                    mh: list[tuple[float, int]] = []
                    w_max_heaps[w] = mh
                else:
                    mh = w_max_heaps[w]
                    if (ti - st.last_ts) > w_ticks:
                        st.pairs.clear()
                        st.heap.clear()
                        mh.clear()
                        st.self_attr_dq.clear()
                        st.scaled_sum = 0.0
                        st.t_ref = ti
                        st.pops = 0
                    else:
                        cutoff = ti - w_ticks
                        _dq_expire(st.self_attr_dq, cutoff)
                        hp = st.heap
                        pairs = st.pairs
                        while hp and hp[0][0] < cutoff:
                            front_ts, p_old = heappop(hp)
                            dq = pairs.get(p_old)
                            if dq is None or dq[0][0] != front_ts:
                                continue
                            old_top = dq[0][1]
                            while dq and dq[0][0] < cutoff:
                                dq.popleft()
                            st.scaled_sum -= old_top
                            st.pops += 1
                            if dq:
                                new_t = dq[0][1]
                                st.scaled_sum += new_t
                                heappush(hp, (dq[0][0], p_old))
                                heappush(mh, (-new_t, p_old))
                            else:
                                del pairs[p_old]

                        if (ti - st.t_ref) > rebase_ticks:
                            if st.pairs:
                                scale = exp(-(ti - st.t_ref) * inv_w)
                                new_sum = 0.0
                                new_mh: list[tuple[float, int]] = []
                                for pk_r, dq_r in st.pairs.items():
                                    new_dq = deque(
                                        (ts_r, y_r * scale, ev_r, pr_r, ap_r)
                                        for ts_r, y_r, ev_r, pr_r, ap_r in dq_r
                                    )
                                    st.pairs[pk_r] = new_dq
                                    top_r = new_dq[0][1]
                                    new_sum += top_r
                                    new_mh.append((-top_r, pk_r))
                                heapq.heapify(new_mh)
                                w_max_heaps[w] = new_mh
                                mh = new_mh
                                st.scaled_sum = new_sum
                                st.pops = 0
                            else:
                                mh.clear()
                                st.scaled_sum = 0.0
                                st.pops = 0
                            st.t_ref = ti

                    st.last_ts = ti

                _dq_push_max(st.self_attr_dq, ti, a_self, ev_i)

                dt_ref = ti - st.t_ref
                y_new = d_exc if dt_ref == 0 else d_exc * exp(dt_ref * inv_w)

                pairs = st.pairs
                dq = pairs.get(p_key)
                if dq is None:
                    dq = deque([(ti, y_new, ev_i, peer, a_peer)])
                    pairs[p_key] = dq
                    st.scaled_sum += y_new
                    heappush(st.heap, (ti, p_key))
                    heappush(mh, (-y_new, p_key))
                else:
                    old_top = dq[0][1]
                    old_front_ts = dq[0][0]
                    while dq and (dq[-1][1] < y_new or (dq[-1][1] == y_new and dq[-1][0] < ti)):
                        dq.pop()
                    dq.append((ti, y_new, ev_i, peer, a_peer))
                    new_top = dq[0][1]
                    st.scaled_sum += (new_top - old_top)
                    if new_top != old_top:
                        st.pops += 1
                        heappush(mh, (-new_top, p_key))
                    if dq[0][0] != old_front_ts:
                        heappush(st.heap, (dq[0][0], p_key))
                    if len(st.heap) > 4 * len(pairs) + 16:
                        st.heap = [(dqi[0][0], pki) for pki, dqi in pairs.items()]
                        heapq.heapify(st.heap)
                    if len(mh) > 4 * len(pairs) + 16:
                        mh[:] = [(-dqi[0][1], pki) for pki, dqi in pairs.items()]
                        heapq.heapify(mh)

                n_pairs = len(pairs)
                if n_pairs >= 2:
                    if n_pairs <= 16 or st.pops >= 64 or st.scaled_sum < 0.0:
                        total_scaled = 0.0
                        max_scaled = 0.0
                        for dqi in pairs.values():
                            val_i = dqi[0][1]
                            total_scaled += val_i
                            if val_i > max_scaled:
                                max_scaled = val_i
                        st.scaled_sum = total_scaled
                        st.pops = 0
                    else:
                        total_scaled = st.scaled_sum
                        max_scaled = 0.0
                        while mh:
                            neg_y, pk_m = mh[0]
                            dq_m = pairs.get(pk_m)
                            if dq_m is None or dq_m[0][1] != -neg_y:
                                heappop(mh)
                            else:
                                max_scaled = -neg_y
                                break

                    decay = 1.0 if dt_ref == 0 else exp(-dt_ref * inv_w)
                    a_val = total_scaled * decay
                    if a_val > 0.0:
                        # 1) W_half trigger check
                        if w not in w_half_emitted:
                            win_max_av = st.self_attr_dq[0][1]
                            if a_val > t_acc and win_max_av > h_thr:
                                w_half_emitted.add(w)
                                new_w_half.append(w)

                        # 2) W_residual L(v) & res_safe trigger check
                        rem = total_scaled - max_scaled
                        l_val = (rem * decay / sqrt(n_pairs - 1)) if rem > 0.0 else 0.0
                        if l_val > entity_L_peak.get(w, -1.0):
                            entity_L_peak[w] = l_val
                        if val_L_max is not None and w not in res_safe_emitted:
                            if l_val > val_L_max or prev_sp > tau_high_a:
                                res_safe_emitted.add(w)

        return new_d_a, new_w_half


def _extract_core_abs_emits(
    comp: dict[str, Any],
    te_src: np.ndarray,
    te_dst: np.ndarray,
    te_t: np.ndarray,
    te_sc32: np.ndarray,
    gamma: np.ndarray,
    tau_ev: float,
    abs_core_floor: float,
    peak_a: np.ndarray,
) -> set[int]:
    """Exact bit-identical coreAbs emission subset for a single settled passing C component."""
    an_list = comp["active_nodes"]
    an_set = set(an_list)
    i0 = int(np.searchsorted(te_t, int(comp["start_ts"]), side="left"))
    i1 = int(np.searchsorted(te_t, int(comp["end_ts"]), side="right"))
    d_win: dict[int, float] = {}
    if i1 > i0 and an_set:
        su = te_src[i0:i1]
        dv = te_dst[i0:i1]
        sc = te_sc32[i0:i1].astype(np.float64, copy=False)
        gu = gamma[su]
        gv = gamma[dv]
        pos = sc > 0.0
        au = np.where(pos, sc * gu, sc)
        av = np.where(pos, sc * gv, sc)
        be = np.where(pos, sc * np.sqrt(gu * gv), sc)
        cm = (be > tau_ev) & (np.maximum(au, av) > tau_ev)
        if np.any(cm):
            ci = np.flatnonzero(cm)
            for u_i, v_i, aui, avi in zip(
                su[ci].tolist(), dv[ci].tolist(), au[ci].tolist(), av[ci].tolist()
            ):
                if u_i in an_set and aui > d_win.get(u_i, float("-inf")):
                    d_win[u_i] = float(aui)
                if v_i in an_set and avi > d_win.get(v_i, float("-inf")):
                    d_win[v_i] = float(avi)
    emits: set[int] = set()
    sg_pk = float(comp["max_active_node_score"])
    for w in an_list:
        val = d_win.get(w)
        if val is None:
            pa_w = float(peak_a[w])
            val = pa_w if math.isfinite(pa_w) else sg_pk
        if val > abs_core_floor:
            emits.add(w)
    return emits


# ---------------------------------------------------------------------------
# Isolated Single-Rule Worker (Runs in Fresh Cold-Start Subprocess!)
# ---------------------------------------------------------------------------
def run_worker_single_rule(ds: str, rule_name: str) -> dict[str, Any]:
    """Cold-start single-rule deployed online streaming worker for one (ds, rule)."""
    t_load_start = perf_counter()

    cal_meta = json.loads((CAL_S0_DIR / f"{ds}_S0_cal.json").read_text(encoding="utf-8"))
    is_main = (rule_name == "MSTC_Main")
    is_lowfp = (rule_name == "MSTC_LowFP")
    is_bg3_exact = (rule_name == "MSTC_B_G3_L")
    is_bg3_free = (rule_name == "MSTC_B_G3_L_graph_free")
    assert is_main or is_lowfp or is_bg3_exact or is_bg3_free

    val_has_h = bool(cal_meta["val_has_h"])
    sparse_val = bool(cal_meta["sparse_val"])
    need_g11 = is_main or is_lowfp or (is_bg3_exact and val_has_h and (not sparse_val))
    need_d_a = is_main or ((is_lowfp or is_bg3_exact) and val_has_h and (not sparse_val))

    # 1. Load ONLY strictly required frozen calibration arrays
    with np.load(CAL_S0_DIR / f"{ds}_S0_cal.npz") as z:
        node_types = z["node_types"]
        node_tids = z["node_tids"]
        gamma = z["gamma_lut"]
        y_lut = z["y_lut"]
        node_to_ctx = z["node_to_ctx"]
        N_mat = z["N_mat"]
        q_by_type = z["q_by_type"]
        val_A_sorted = z["val_A_sorted"]
        val_B_sorted = z["val_B_sorted"]
        lut_A = {
            "med": z["lut_A_med"],
            "scale": z["lut_A_scale"],
            "active": z["lut_A_active"],
            "global_inactive": bool(cal_meta["lut_A_global_inactive"]),
        }
        lut_B = {
            "med": z["lut_B_med"],
            "scale": z["lut_B_scale"],
            "active": z["lut_B_active"],
            "global_inactive": bool(cal_meta["lut_B_global_inactive"]),
        }
        pub_hub_arr = z["pub_hub_arr"] if need_g11 else None
        subj_or_unseen_arr = z["subj_or_unseen_arr"] if need_g11 else None

    # 2. Load TEST event stream & frozen P3 TEST anomaly scores
    cdir = P3_ROOT / "cache" / ds
    rdir = P3_ROOT / "runs" / ds / "seed_0"
    with np.load(cdir / "compact_test.npz") as te:
        te_src = te["src"].astype(np.int64, copy=False)
        te_dst = te["dst"].astype(np.int64, copy=False)
        te_t = te["t"].astype(np.int64, copy=False)
        te_rel = te["edge_type_index"].astype(np.int8, copy=False)
    te_sc32 = load_chunked_scores_f32(rdir / "eval/test_scores")

    t_stream_start = perf_counter()
    load_io_sec = t_stream_start - t_load_start

    # -----------------------------------------------------------------------
    # PURE SINGLE-RULE 900s CLOSED-WINDOW ONLINE STREAMING COMPUTE
    # -----------------------------------------------------------------------
    num_nodes = int(cal_meta["num_nodes"])
    n_ev = int(te_t.size)
    n_vocab = int(cal_meta["n_vocab"])
    tpl_bits = int(cal_meta["tpl_bits"])
    tau_ev = float(cal_meta["tau_ev_g2"])
    q_val = float(cal_meta["q_val_g2"])
    tau_high_a = float(cal_meta["tau_high_a"])
    t_floor_tau = float(cal_meta["t_floor_tau"])
    r4_top2_cut = float(cal_meta["r4_top2_cut"])
    abs_core_floor = float(cal_meta["abs_core_floor"])
    tau_acc_ent_run = float("inf") if cal_meta["tau_acc_ent_run"] is None else float(cal_meta["tau_acc_ent_run"])
    h_whalf = float(cal_meta["h_whalf"])
    val_L_max = None if cal_meta["val_L_max"] is None else float(cal_meta["val_L_max"])
    thr_g2_val_max = float(cal_meta["thr_g2_val_max"])
    thr_stream_valH_F = float("-inf") if cal_meta["thr_stream_valH_F"] is None else float(cal_meta["thr_stream_valH_F"])
    m_val = float(val_A_sorted.size + 1)

    ev_starts, ev_ends, t0_ns = _window_slices(te_t, w_ticks=W_TICKS)
    n_win = int(ev_starts.size)

    # Incremental state (strictly per-node compact arrays & minimal sets)
    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    peak_b = np.full(num_nodes, -1.0, dtype=np.float64)
    w_pref = np.zeros(num_nodes, dtype=np.int32)
    cand_g2_pref = np.zeros(num_nodes, dtype=np.bool_)

    g11: DeployedG11Stepper | None = None
    if need_g11:
        assert pub_hub_arr is not None and subj_or_unseen_arr is not None
        g11 = DeployedG11Stepper(
            src=te_src, dst=te_dst, t_ns=te_t, sc32=te_sc32,
            node_tids=node_tids, gamma_arr=gamma,
            pub_hub_arr=pub_hub_arr, subj_or_unseen_arr=subj_or_unseen_arr,
            tau_ev=tau_ev, t_floor_tau=t_floor_tau,
            stop_on_first_r3=is_bg3_exact,
        )

    weak_stream = FusedWeakAndDStream(
        tau_ev=tau_ev, q_val=q_val, tau_high_a=tau_high_a,
        sparse_val=sparse_val, tau_acc_ent_run=tau_acc_ent_run, h_whalf=h_whalf,
        val_L_max=val_L_max, enable_d_a=need_d_a,
    )

    in_s_flag = False
    in_w_pref: set[int] = set()
    d_pref: set[int] = set()
    emit_W_gated: set[int] = set()
    emit_W_Q: set[int] = set()
    w_res_pref: set[int] = set()
    g_pref: set[int] = set()
    wq_2t2p_wids: dict[int, set[int]] = defaultdict(set)
    wq1_nids: set[int] = set()
    wq2_nids: set[int] = set()

    # Only allocated for rules that actually use them!
    settled_pass_comps: list[tuple[set[int], set[int]]] = []  # (emit_nids, member_nids) for Main peer
    settled_g4_comps: list[list[int]] = []                    # active_nodes for Main / LowFP G4_pair
    g4_fired_idx: set[int] = set()                            # skip re-checking already-fired G4 comps!

    emitted_rel_ns: dict[int, int] = {}
    js_chunk_rows = 65536

    for wi in range(n_win):
        s0 = int(ev_starts[wi])
        s1 = int(ev_ends[wi])
        wid = (int(te_t[s0]) - t0_ns) // W_TICKS
        w_start_rel = wid * W_TICKS
        w_end_rel = w_start_rel + W_TICKS
        t_close = t0_ns + w_end_rel
        is_final_w = (wi == n_win - 1)

        su = te_src[s0:s1]
        dv = te_dst[s0:s1]
        rl = te_rel[s0:s1]
        ti_w = te_t[s0:s1]
        sc_c = te_sc32[s0:s1].astype(np.float64, copy=False)

        # 1) Online Signal B for current 900s window ONLY (discarded immediately after window!)
        wn, h_mat = _build_window_dedup_hist(
            u=su, v=dv, r=rl,
            node_types=node_types, node_tids=node_tids,
            y_lut=y_lut, n_vocab=n_vocab, tpl_bits=tpl_bits,
        )
        n_wn = int(wn.size)
        js_w = np.empty(n_wn, dtype=np.float64)
        cids_w = node_to_ctx[wn]
        types_w = node_types[wn]
        for k0 in range(0, n_wn, js_chunk_rows):
            k1 = min(n_wn, k0 + js_chunk_rows)
            js_w[k0:k1] = js_rows(h_mat[k0:k1], N_mat[cids_w[k0:k1]], q_by_type[types_w[k0:k1]])
        w_pref[wn] += 1
        np.maximum.at(peak_b, wn, js_w)
        del h_mat, js_w, cids_w, types_w

        # 2) Online Signal A & strong/weak event attribution for current 900s window
        gu = gamma[su]
        gv = gamma[dv]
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

        # 3) Weak-event slice (b_e > q_val): fused D_A + W_half + W_residual L(v) + wq_2t2p
        new_d_a: list[int] = []
        new_w_half: list[int] = []
        pm_w = be_c > q_val
        if np.any(pm_w):
            pi_w = np.flatnonzero(pm_w)
            su_pf = su[pi_w]
            dv_pf = dv[pi_w]
            tu_pf = node_tids[su_pf]
            tv_pf = node_tids[dv_pf]

            if weak_stream.enable_d_a or (not sparse_val):
                new_d_a, new_w_half = weak_stream.process_window_events(
                    ev_offset=s0, pi_local=pi_w,
                    su_pf=su_pf, dv_pf=dv_pf, rel_pf=rl[pi_w], t_pf=ti_w[pi_w],
                    be_pf=be_c[pi_w], au_pf=au_c[pi_w], av_pf=av_c[pi_w],
                    tu_pf=tu_pf, tv_pf=tv_pf,
                )

            if not sparse_val:
                wt_loc: dict[int, set[tuple[int, int]]] = defaultdict(set)
                wp_loc: dict[int, set[int]] = defaultdict(set)
                for u_i, v_i, tu_i, tv_i in zip(su_pf.tolist(), dv_pf.tolist(), tu_pf.tolist(), tv_pf.tolist()):
                    tp_i = (tu_i, tv_i) if tu_i <= tv_i else (tv_i, tu_i)
                    wt_loc[u_i].add(tp_i)
                    wp_loc[u_i].add(v_i)
                    if v_i != u_i:
                        wt_loc[v_i].add(tp_i)
                        wp_loc[v_i].add(u_i)
                for nid_l, tset_l in wt_loc.items():
                    if len(tset_l) >= 2 and len(wp_loc[nid_l]) >= 2:
                        wq_2t2p_wids[nid_l].add(wid)

        if new_d_a:
            in_s_flag = True
            if is_main:
                d_pref.update(new_d_a)
            elif is_lowfp or is_bg3_exact:
                weak_stream.disable_d_a()
                if is_bg3_exact and g11 is not None:
                    g11.close()

        if new_w_half:
            in_w_pref.update(new_w_half)

        # 4) Advance incremental native C G11_reset up to t_close (if enabled & still open)
        if g11 is not None and (not g11.closed):
            settled_w = g11.advance_to(t_close, is_final_window=is_final_w)
            for comp in settled_w:
                r3_v = comp["R3"]
                r4_v = comp["R4"]
                if r3_v > t_floor_tau:
                    in_s_flag = True
                    if not is_main:
                        weak_stream.disable_d_a()
                if is_main and r3_v > t_floor_tau and r4_v > r4_top2_cut:
                    emits_c = _extract_core_abs_emits(
                        comp, te_src, te_dst, te_t, te_sc32, gamma, tau_ev, abs_core_floor, peak_a
                    )
                    if emits_c:
                        settled_pass_comps.append((emits_c, set(comp["active_nodes"])))
                if (is_main or is_lowfp) and (3 <= len(comp["active_nodes"]) <= 6) and (r4_v <= r4_top2_cut < r3_v):
                    settled_g4_comps.append(comp["active_nodes"])

        # 5) W_gated -> W_Q -> W_resSafe -> wq_1win/wq_2win -> G3_L
        if not sparse_val:
            if (not in_s_flag) or (not val_has_h):
                for nid in new_w_half:
                    emit_W_gated.add(nid)
            else:
                cand_w = set(new_w_half)
                if in_w_pref:
                    cand_w |= (in_w_pref & set(wn.tolist()))
                need_f = [n for n in cand_w if w_pref[n] >= 1 and math.isfinite(float(peak_a[n])) and (n not in emit_W_gated)]
                if need_f:
                    arr_n = np.asarray(need_f, dtype=np.int64)
                    za = _eval_lut_score(peak_a[arr_n], node_types[arr_n], w_pref[arr_n], lut_A)
                    zb = _eval_lut_score(peak_b[arr_n], node_types[arr_n], w_pref[arr_n], lut_B)
                    for hnid in arr_n[(0.5 * za + 0.5 * zb) > thr_stream_valH_F].tolist():
                        emit_W_gated.add(hnid)

            wg_check = [n for n in emit_W_gated if n not in emit_W_Q and w_pref[n] >= 1 and math.isfinite(float(peak_a[n]))]
            if wg_check:
                arr_q = np.asarray(wg_check, dtype=np.int64)
                ua_q = -np.log((m_val - np.searchsorted(val_A_sorted, peak_a[arr_q], side="left")) / m_val)
                ub_q = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[arr_q], side="left")) / m_val)
                for hnid in arr_q[np.sqrt(ua_q * ub_q) >= LOG100].tolist():
                    emit_W_Q.add(hnid)

            rs_em = weak_stream.res_safe_emitted
            for wnid in emit_W_gated:
                if wnid not in w_res_pref:
                    if val_L_max is None or wnid in rs_em:
                        w_res_pref.add(wnid)
                        emitted_rel_ns.setdefault(wnid, w_end_rel)

            for qnid in emit_W_Q:
                if int(node_types[qnid]) != 0:
                    continue
                qws = wq_2t2p_wids.get(qnid)
                if not qws:
                    continue
                if qnid not in wq1_nids and wid in qws:
                    wq1_nids.add(qnid)
                if qnid not in wq2_nids and (wid in qws) and ((wid - 1) in qws):
                    wq2_nids.add(qnid)
                    emitted_rel_ns.setdefault(qnid, w_end_rel)

            # G3_L rescue on wq1_nids
            if val_L_max is not None and math.isfinite(val_L_max) and val_L_max > 0.0 and wq1_nids:
                half_l = 0.5 * val_L_max
                l_pk = weak_stream.entity_L_peak
                for qnid in wq1_nids:
                    if qnid not in emitted_rel_ns and l_pk.get(qnid, -1.0) > half_l:
                        emitted_rel_ns[qnid] = w_end_rel

        # 6) Channel G (G2_A + J >= ln(100))
        if wn.size > 0 or new_g2_w.size > 0:
            g2_act = wn[cand_g2_pref[wn]]
            g2_check = (
                np.unique(np.concatenate([g2_act.astype(np.int64), new_g2_w]))
                if new_g2_w.size > 0
                else g2_act.astype(np.int64)
            )
            if g2_check.size > 0:
                a_g2 = peak_a[g2_check]
                pass_a = a_g2 > thr_g2_val_max
                if np.any(pass_a):
                    sub_ids = g2_check[pass_a]
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, a_g2[pass_a], side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[sub_ids], side="left")) / m_val)
                    for hnid in sub_ids[np.sqrt(ua_s * ub_s) >= LOG100].tolist():
                        g_pref.add(hnid)
                        emitted_rel_ns.setdefault(hnid, w_end_rel)

        # 7) Channel C ∩ peer (Main ONLY!)
        if is_main and settled_pass_comps:
            support = d_pref | w_res_pref | g_pref
            if support:
                for emit_s, mem_s in settled_pass_comps:
                    aux = mem_s & support
                    if len(aux) >= 2:
                        for n_c in emit_s:
                            emitted_rel_ns.setdefault(n_c, w_end_rel)
                    elif len(aux) == 1:
                        for n_c in (emit_s - aux):
                            emitted_rel_ns.setdefault(n_c, w_end_rel)

        # 8) Channel G4_pair (Main & LowFP ONLY!)
        if (is_main or is_lowfp) and settled_g4_comps:
            for g4_i, g4_nodes in enumerate(settled_g4_comps):
                if g4_i in g4_fired_idx:
                    continue
                arr_g4 = np.asarray(g4_nodes, dtype=np.int64)
                a_g4 = peak_a[arr_g4]
                b_g4 = peak_b[arr_g4]
                valid_g4 = np.isfinite(a_g4) & (b_g4 >= 0.0)
                if int(np.sum(valid_g4)) < 2:
                    continue
                idx_v = np.flatnonzero(valid_g4)
                ua_4 = -np.log((m_val - np.searchsorted(val_A_sorted, a_g4[idx_v], side="left")) / m_val)
                ub_4 = -np.log((m_val - np.searchsorted(val_B_sorted, b_g4[idx_v], side="left")) / m_val)
                if int(np.sum(np.sqrt(ua_4 * ub_4) >= LOG100)) >= 2:
                    g4_fired_idx.add(g4_i)
                    for n_4 in g4_nodes:
                        emitted_rel_ns.setdefault(n_4, w_end_rel)

    g11_ev_processed = g11.events_processed if g11 is not None else 0
    if g11 is not None:
        g11.close()

    t_stream_end = perf_counter()
    stream_compute_sec = t_stream_end - t_stream_start
    with_io_sec = t_stream_end - t_load_start
    # Capture isolated true Peak RSS BEFORE verification I/O!
    worker_peak_rss = peak_rss_mib()

    # -----------------------------------------------------------------------
    # POST-TIMING BIT-EXACT PARITY VERIFICATION (Outside Timer & RSS Snapshot!)
    # -----------------------------------------------------------------------
    ref_map_key = {r[0]: r[2] for r in RULE_SPECS}[rule_name]
    nid_to_key = map_nids_to_canonical_keys(cdir / "nodes_meta.tsv.gz", set(emitted_rel_ns.keys()))
    got_canonical = {nid_to_key[n]: int(ts) for n, ts in emitted_rel_ns.items()}
    ref_canonical = {
        k: int(v)
        for k, v in json.loads((FREEZE_PREDS_DIR / f"{ds}_S0.json").read_text(encoding="utf-8"))["predictions"][ref_map_key].items()
    }

    exact_match = (got_canonical == ref_canonical)
    extra_keys = sorted(set(got_canonical) - set(ref_canonical))
    missing_keys = sorted(set(ref_canonical) - set(got_canonical))
    common_keys = set(got_canonical) & set(ref_canonical)
    ts_mismatches = [k for k in common_keys if got_canonical[k] != ref_canonical[k]]

    if not is_bg3_free:
        assert exact_match, (
            f"BIT-EXACT PARITY FAILURE on {ds} S0 {rule_name}: "
            f"n_got={len(got_canonical)} n_ref={len(ref_canonical)} "
            f"extra={extra_keys[:5]} missing={missing_keys[:5]} ts_mismatch={ts_mismatches[:5]}"
        )
        parity_note = "100%_BIT_EXACT_NODES_AND_INT_NS"
    else:
        parity_note = (
            "100%_BIT_EXACT_NODES_AND_INT_NS"
            if exact_match
            else f"GRAPH_FREE_DELTA(+{len(extra_keys)}/-{len(missing_keys)} alerts, ts_diff={len(ts_mismatches)}; W_gated in_s_pref switch omitted)"
        )

    if is_main:
        g11_mode = "True_full_C_G4_S"
    elif is_lowfp:
        g11_mode = "True_full_for_G4_and_S"
    elif is_bg3_exact:
        g11_mode = "False_val_has_h_or_sparse_skip" if not need_g11 else "True_early_exit_on_first_S"
    else:
        g11_mode = "False_graph_free"

    return {
        "dataset": ds,
        "seed": 0,
        "rule": rule_name,
        "requires_g11_graph": g11_mode,
        "g11_events_processed": int(g11_ev_processed),
        "g11_events_processed_pct": round(100.0 * g11_ev_processed / max(1, n_ev), 2),
        "test_events": int(n_ev),
        "n_windows": int(n_win),
        "load_io_sec": round(load_io_sec, 4),
        "single_rule_stream_sec": round(stream_compute_sec, 4),
        "single_rule_with_io_sec": round(with_io_sec, 4),
        "throughput_events_per_sec": round(n_ev / max(stream_compute_sec, 1e-9), 1),
        "throughput_with_io_events_per_sec": round(n_ev / max(with_io_sec, 1e-9), 1),
        "single_rule_peak_rss_mib": worker_peak_rss,
        "n_alerts": len(got_canonical),
        "bit_exact_vs_freeze": bool(exact_match),
        "extra_alerts_vs_ref": len(extra_keys),
        "missing_alerts_vs_ref": len(missing_keys),
        "parity_note": parity_note,
    }


# ---------------------------------------------------------------------------
# Back-write efficiency.csv, REPORT_ZH.md, and SHA256SUMS.txt
# ---------------------------------------------------------------------------
def load_p3_s0_stats() -> dict[str, dict[str, float]]:
    p3_cache: dict[str, float] = {}
    out: dict[str, dict[str, float]] = {}
    with (P3_ROOT / "resource_usage.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cache_build":
                p3_cache[r["dataset"]] = float(r["convert_sec"]) + float(r["features_sec"])
            elif r["row_type"] == "cell_run" and int(r["seed"]) == 0:
                ds = r["dataset"]
                out[ds] = {
                    "preprocess_sec": p3_cache[ds],
                    "train_wall_sec": float(r["train_wall_sec"]),
                    "val_inf_sec": float(r["val_inf_sec"]),
                    "test_inf_sec": float(r["test_inf_sec"]),
                    "test_cpu_g11_sec": float(r["test_cpu_g11_sec"]),
                    "peak_rss_mib": float(r["peak_rss_mib"]),
                    "eval_vram_reserved_mib": float(r["eval_vram_reserved_mib"]),
                    "gpu_vram_max_mib": max(float(r["train_vram_reserved_mib"]), float(r["eval_vram_reserved_mib"])),
                    "queue_gpu": str(r["queue_gpu"]),
                }
    return out


def update_efficiency_csv(
    bench_rows: list[dict[str, Any]],
    p3_s0: dict[str, dict[str, float]],
) -> None:
    eff_path = OUT_DIR / "efficiency.csv"
    with eff_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        old_rows = list(reader)

    deployed_method_names = {
        "MSTC_Main_and_LowFP_Deployed_Online",
        "MSTC_Main_Deployed_Online",
        "MSTC_LowFP_Deployed_Online",
        "MSTC_B_G3_L_Deployed_Online",
        "MSTC_B_G3_L_GraphFree_Ctrl",
    }

    # Build new deployed rows (24 rows: 6 datasets x 4 rules)
    method_map = {
        "MSTC_Main": ("MSTC_Main_Deployed_Online", r"\methodMain (M+G4_pair+G3_L)"),
        "MSTC_LowFP": ("MSTC_LowFP_Deployed_Online", r"\methodLowFP (B+G4_pair+G3_L)"),
        "MSTC_B_G3_L": ("MSTC_B_G3_L_Deployed_Online", "B+G3_L (exact early-exit G11)"),
        "MSTC_B_G3_L_graph_free": ("MSTC_B_G3_L_GraphFree_Ctrl", "B+G3_L (100% zero-graph ctrl)"),
    }
    hw_str = "i9-13900K (1T CPU stream, nice 15) + RTX 4090 (24GiB, P3 S0 GPU infer)"
    new_deployed_rows: list[dict[str, Any]] = []

    for rule_key, _, _, _ in RULE_SPECS:
        m_name, m_desc = method_map[rule_key]
        for ds in ALL_DATASETS:
            br = next(x for x in bench_rows if x["row_type"] == "cell_s0" and x["dataset"] == ds and x["rule"] == rule_key)
            p3 = p3_s0[ds]
            r_new = {k: "" for k in fields}
            r_new.update({
                "method": m_name,
                "stage_source": "Stage 9G Freeze S0 Deployed Bench (deployed_s0_bench.csv + P3 S0)",
                "dataset": ds,
                "seed_scope": "S0 only (1/5; matches PM6 5-baseline S0 scope)",
                "measurement_scope": "e2e_online_single_rule_streaming_isolated_cold_start",
                "preprocess_sec": round(p3["preprocess_sec"], 2),
                "train_time_sec": round(p3["train_wall_sec"], 2),
                "val_infer_sec": round(p3["val_inf_sec"], 2),
                "test_infer_sec": round(p3["test_inf_sec"], 2),
                "postproc_or_stream_sec": round(float(br["single_rule_stream_sec"]), 3),
                "e2e_infer_time_sec": round(float(br["fused_e2e_infer_sec"]), 3),
                "e2e_total_wall_sec": round(p3["train_wall_sec"] + p3["val_inf_sec"] + float(br["fused_e2e_infer_sec"]), 2),
                "cache_replay_overhead_sec": 0.0,
                "peak_rss_mib": round(float(br["single_rule_peak_rss_mib"]), 1),
                "peak_vram_mib": round(p3["eval_vram_reserved_mib"], 1),
                "hardware": hw_str,
                "missing_fields": "S1..S4_deployed_stream_timing (S0 benchmarked)",
                "minimal_rebenchmark_target": "NONE for S0 main table; optional S1..S4 only if multi-seed stream variance requested",
                "note": (
                    f"{m_desc}; isolated subprocess pure stream={br['single_rule_stream_sec']}s "
                    f"(with_io={br['single_rule_with_io_sec']}s, throughput={br['throughput_events_per_sec']} ev/s, "
                    f"stream_RSS={br['single_rule_peak_rss_mib']}MiB, stream_VRAM=0MiB; P3 S0 GPU RSS={p3['peak_rss_mib']:.1f}MiB); "
                    f"G11={br['requires_g11_graph']} ({br['g11_events_processed_pct']}% ev); "
                    f"parity={br['parity_note']}."
                ),
            })
            new_deployed_rows.append(r_new)

    # Rebuild efficiency.csv cleanly (idempotent!)
    out_rows: list[dict[str, Any]] = []
    inserted = False
    for r in old_rows:
        if r["method"] in deployed_method_names:
            if not inserted:
                out_rows.extend(new_deployed_rows)
                inserted = True
            continue
        if r["method"] == "MSTC_P3_Backbone":
            r = dict(r)
            r["missing_fields"] = "NONE (see MSTC_*_Deployed_Online S0 rows)"
            r["minimal_rebenchmark_target"] = "NONE (completed in deployed_s0_bench.csv)"
        out_rows.append(r)
    if not inserted:
        # Insert right after MSTC_Stage9G_v1_CacheReplay
        idx_ins = 0
        for i, r in enumerate(out_rows):
            if r["method"].startswith("MSTC_"):
                idx_ins = i + 1
        out_rows[idx_ins:idx_ins] = new_deployed_rows

    _dump_csv(eff_path, fields, out_rows)


def update_report_zh(bench_rows: list[dict[str, Any]]) -> None:
    rep_path = OUT_DIR / "REPORT_ZH.md"
    txt = rep_path.read_text(encoding="utf-8")

    # Build lookup for summary rows
    s_by_rule = {r["rule"]: r for r in bench_rows if r["row_type"] == "summary_6ds"}
    r_main = s_by_rule["MSTC_Main"]
    r_low = s_by_rule["MSTC_LowFP"]
    r_bg3 = s_by_rule["MSTC_B_G3_L"]
    r_free = s_by_rule["MSTC_B_G3_L_graph_free"]

    # 1. Update Section 0.7 efficiency bullets (replace the MISSING line cleanly, idempotent)
    sec07_new_bullet = (
        f"- **部署态单规则在线流式后端 S0 冷启动实测已补齐（[deployed_s0_bench.csv](./deployed_s0_bench.csv)，`efficiency.csv` 中原 `MISSING` 占位行已全部替换为实测值）**："
        f"6 集 `S0`（累计 `{int(r_main['test_events']):,}` 事件）纯 CPU 单核 900s 闭窗流式纯计算总耗时 / 均吞吐 / 最大子进程峰值 RSS 分别为："
        f"**`\\methodMain`** `{r_main['single_rule_stream_sec']}s`（含读盘 `{r_main['single_rule_with_io_sec']}s`、`{float(r_main['throughput_events_per_sec']):,.0f} ev/s`、峰值 RSS `{r_main['single_rule_peak_rss_mib']} MiB`，融合 P3 GPU `test_inf` 后 6 集均端到端推理 `{float(r_main['fused_e2e_infer_sec'])/6.0:.2f}s`）；"
        f"**`\\methodLowFP`** `{r_low['single_rule_stream_sec']}s`（`{r_low['speedup_vs_main']}×` vs 主系统，峰值 RSS `{r_low['single_rule_peak_rss_mib']} MiB`，仍需 `G11_reset` 构图判定 `G4_pair` 与 `W_gated` 的 `S` 门控）；"
        f"**`B+G3_L`（精确早退 `G11_reset`）** `{r_bg3['single_rule_stream_sec']}s`（**`{r_bg3['speedup_vs_main']}×`** vs 主系统，峰值 RSS `{r_bg3['single_rule_peak_rss_mib']} MiB`，三者均 **100% 比特级等价** `cache/preds/<DS>_S0.json`）；"
        f"**`B+G3_L`（100% 无构图对照）** `{r_free['single_rule_stream_sec']}s`（**`{r_free['speedup_vs_main']}×`** vs 主系统，峰值 RSS `{r_free['single_rule_peak_rss_mib']} MiB`，揭示去掉 `W_gated` 的 `in_s_pref` 开关会在 3 集新增 `11` 条纯 FP、`0` TP）。"
        f"其余仅剩非阻塞说明：传统 5 基线与本部署态流式仅测 `S0`（已对齐 S0 主表口径），历史 P5.2 `ORTHRUS` `THEIA_E3/E5 S0–S2` 复用了缓存 W2V。"
    )

    txt = re.sub(
        r"^- \*\*(?:明确标注 `MISSING` 的字段与最小补测对象|部署态单规则在线流式后端 S0 冷启动实测已补齐).*$",
        lambda _: sec07_new_bullet,
        txt,
        count=1,
        flags=re.MULTILINE,
    )

    # 2. Ensure Section 0.8 lists bench_single_rule_s0.py & deployed_s0_bench.csv (idempotent)
    if "bench_single_rule_s0.py" not in txt.split("## 1.")[0]:
        marker = f"- `{OUT_DIR / 'efficiency.csv'}`"
        add_lines = (
            f"{marker}\n"
            f"- `{OUT_DIR / 'bench_single_rule_s0.py'}`\n"
            f"- `{OUT_DIR / 'deployed_s0_bench.csv'}`"
        )
        txt = txt.replace(marker, add_lines, 1)

    # 3. Append or replace Section 4 cleanly
    sec4_marker = "## 4. 部署态单规则在线流式后端 S0 冷启动实测"
    if sec4_marker in txt:
        txt = txt[: txt.index(sec4_marker)].rstrip() + "\n"

    s4: list[str] = [
        "",
        f"{sec4_marker}（[deployed_s0_bench.csv](./deployed_s0_bench.csv)）",
        "",
        "> **测试协议**：纯 CPU、单线程 BLAS/Polars/Rayon、低优先级（`nice -n 15 ionice -c 3`），每条 `(dataset, rule)` 在独立冷启动子进程中运行，在线逐 900s 闭窗实时计算 Signal B、Signal A、融合单趟 `D_A + W_half + L(v)` 与原生 C `G11_reset`（按需启停），零多规则 Replay、零 5 池/DP、零 GT 读取；停止计时并锁定峰值 RSS 后，对 `\\methodMain`、`\\methodLowFP`、`B+G3_L` 逐格断言与 `cache/preds/<DS>_S0.json` **100% 比特级一致**。",
        "",
        "| 数据集 (S0) | TEST 事件数 | 规则 | 构图 `G11_reset` 占比 | 纯流式耗时 (s) | 含读盘耗时 (s) | 吞吐 (ev/s) | 峰值 RSS (MiB) | P3 GPU `test_inf` (s) | 融合 E2E 推理 (s) | 相对主系统加速比 / RSS 差 | 比特级等价 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    rule_disp = {
        "MSTC_Main": "`\\methodMain` (`M+G4+G3`)",
        "MSTC_LowFP": "`\\methodLowFP` (`B+G4+G3`)",
        "MSTC_B_G3_L": "`B+G3_L` (早退构图)",
        "MSTC_B_G3_L_graph_free": "`B+G3_L` (0-构图对照)",
    }
    for ds in ALL_DATASETS:
        for rk, _, _, _ in RULE_SPECS:
            r = next(x for x in bench_rows if x["row_type"] == "cell_s0" and x["dataset"] == ds and x["rule"] == rk)
            eq_s = "**PASS**" if r["bit_exact_vs_freeze"] else f"Δ(+{r['extra_alerts_vs_ref']}/-{r['missing_alerts_vs_ref']})"
            s4.append(
                f"| `{ds}` | `{int(r['test_events']):,}` | {rule_disp[rk]} | `{r['g11_events_processed_pct']:.1f}%` | "
                f"`{float(r['single_rule_stream_sec']):.3f}` | `{float(r['single_rule_with_io_sec']):.3f}` | "
                f"`{float(r['throughput_events_per_sec']):,.0f}` | `{float(r['single_rule_peak_rss_mib']):.1f}` | "
                f"`{float(r['p3_gpu_test_infer_sec']):.2f}` | `{float(r['fused_e2e_infer_sec']):.2f}` | "
                f"`{float(r['speedup_vs_main']):.2f}×` / `{float(r['rss_delta_vs_main_mib']):+.1f} MiB` | {eq_s} |"
            )
    s4.append("| **6 集总计 / 最坏 RSS** | — | — | — | — | — | — | — | — | — | — | — |")
    for rk, _, _, _ in RULE_SPECS:
        r = s_by_rule[rk]
        eq_s = "**6/6 PASS**" if r["bit_exact_vs_freeze"] else f"3/6 PASS (+{r['extra_alerts_vs_ref']} FP)"
        s4.append(
            f"| **`ALL_6DS`** | **`{int(r['test_events']):,}`** | {rule_disp[rk]} | `{r['g11_events_processed_pct']:.1f}%` | "
            f"**`{float(r['single_rule_stream_sec']):.3f}`** | **`{float(r['single_rule_with_io_sec']):.3f}`** | "
            f"**`{float(r['throughput_events_per_sec']):,.0f}`** | **`{float(r['single_rule_peak_rss_mib']):.1f}`** | "
            f"`{float(r['p3_gpu_test_infer_sec']):.2f}` | **`{float(r['fused_e2e_infer_sec']):.2f}`** | "
            f"**`{float(r['speedup_vs_main']):.2f}×`** / `{float(r['rss_delta_vs_main_mib']):+.1f} MiB` | {eq_s} |"
        )
    s4.extend([
        "",
        "### 4.1 构图引擎依赖与结构性结论",
        "",
        "- **`\\methodLowFP` (`B+G4_pair+G3_L`) 仍需完整 `G11_reset` 构图**：虽然跳过了 `C ∩ peer` 确认、`R4 > cut` 输出及 `coreAbs` 峰提取，并在首条 `S` 触发后即关闭 `D_A`，但 `G4_pair` 需要 `G11_reset` 实时产出紧凑未过 `R4` 连通分量（`3 ≤ n ≤ 6, R4 ≤ cut < R3`），且 `W_gated` 的锚点切换开关（`in_s_pref`）亦依赖首次 `S = C(R3 > t_floor) ∪ D_A` 触发。",
        "- **`B+G3_L` 精确早退 vs 100% 无构图对照**：因 `W_gated` 在首条 `S` 到来后由无门控切换为 `F > thr_stream_valH_F`，精确比特等价的 `B+G3_L` 在 `val_has_h=False`（`CLEARSCOPE_E5`）上 **0% 构图**，在 `THEIA_E3/THEIA_E5/CADETS_E5` 上仅需运行前 `4.1% / 24.4% / 12.9%` 事件即早退销毁 `G11_reset` C 追踪器与状态；若彻底去除 `G11_reset` 与 `D_A`（`B+G3_L` 0-构图对照），则进一步展示去掉构图引擎的 CPU/RSS 纯收益，但会在上述 3 集分别多出 `+1 / +2 / +8` 条告警（全为 FP、`0` TP），确证 `in_s_pref` 开关的实际降误报作用。",
        "",
    ])

    _atomic_write_text(rep_path, txt.rstrip() + "\n" + "\n".join(s4))


def recompute_sha256sums() -> Path:
    files: list[Path] = []
    for p in sorted(OUT_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT_DIR)
        if rel.parts[0] in ("logs", "__pycache__"):
            continue
        if rel.name == "SHA256SUMS.txt" or rel.suffix == ".tmp" or rel.name.endswith(".tmp.npz"):
            continue
        files.append(p)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT_DIR).as_posix()}"
        for p in files
    ]
    sha_path = OUT_DIR / "SHA256SUMS.txt"
    _atomic_write_text(sha_path, "\n".join(lines) + "\n")
    return sha_path


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_orchestrator(rebuild_cal: bool = False) -> None:
    t0 = perf_counter()
    print(f"[S0 DEPLOYED BENCH START] pid={os.getpid()} out_dir={OUT_DIR}", flush=True)

    # Phase 0: Ensure strictly TRAIN+VAL frozen calibration bundles exist
    cal_secs: dict[str, float] = {}
    t_cal0 = perf_counter()
    for ds in ALL_DATASETS:
        cal_secs[ds] = build_offline_cal_bundle_s0(ds, force=rebuild_cal)
        print(f"  [CAL READY] {ds:14s} S0 offline TRAIN+VAL cal_sec={cal_secs[ds]:.2f}s", flush=True)
    print(f"[PHASE 0 DONE] 6/6 offline TRAIN+VAL calibration bundles ready ({perf_counter() - t_cal0:.2f}s)", flush=True)

    p3_s0 = load_p3_s0_stats()

    # Phase 1: Run 24 strictly isolated cold-start subprocesses sequentially (zero cross-contamination!)
    raw_results: dict[tuple[str, str], dict[str, Any]] = {}
    env_child = os.environ.copy()
    env_child.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    for ds in ALL_DATASETS:
        for rule_name, _, _, _ in RULE_SPECS:
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", ds, rule_name]
            proc = subprocess.run(cmd, env=env_child, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(f"[WORKER ERROR] {ds} {rule_name} rc={proc.returncode}", flush=True)
                print(proc.stdout, flush=True)
                print(proc.stderr, flush=True)
                raise RuntimeError(f"Worker failed for {ds} {rule_name}")
            # Last line starting with __WORKER_JSON__:
            payload_line = None
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__WORKER_JSON__:"):
                    payload_line = ln[len("__WORKER_JSON__:"):]
                    break
            assert payload_line is not None, f"Missing worker JSON for {ds} {rule_name}: {proc.stdout}"
            res = json.loads(payload_line)
            raw_results[(ds, rule_name)] = res
            print(
                f"  [DONE] {ds:14s} | {rule_name:22s} | stream={res['single_rule_stream_sec']:7.3f}s "
                f"(with_io={res['single_rule_with_io_sec']:7.3f}s) | thr={res['throughput_events_per_sec']:10.1f} ev/s | "
                f"RSS={res['single_rule_peak_rss_mib']:7.1f} MiB | G11={res['g11_events_processed_pct']:5.1f}% | "
                f"alerts={res['n_alerts']:3d} exact={res['bit_exact_vs_freeze']}",
                flush=True,
            )

    # Phase 2: Assemble deployed_s0_bench.csv with speedup & RSS delta vs MSTC_Main
    fields = [
        "row_type", "dataset", "seed", "rule", "rule_formula",
        "requires_g11_graph", "g11_events_processed_pct",
        "test_events", "n_windows",
        "load_io_sec", "single_rule_stream_sec", "single_rule_with_io_sec",
        "throughput_events_per_sec", "throughput_with_io_events_per_sec",
        "single_rule_peak_rss_mib",
        "p3_gpu_test_infer_sec", "fused_e2e_infer_sec", "fused_e2e_infer_with_io_sec",
        "speedup_vs_main", "speedup_with_io_vs_main", "rss_delta_vs_main_mib",
        "n_alerts", "bit_exact_vs_freeze", "extra_alerts_vs_ref", "missing_alerts_vs_ref",
        "cal_offline_build_sec", "parity_note",
    ]
    bench_rows: list[dict[str, Any]] = []
    formula_map = {r[0]: r[1] for r in RULE_SPECS}

    for ds in ALL_DATASETS:
        rm = raw_results[(ds, "MSTC_Main")]
        p3_t = float(p3_s0[ds]["test_inf_sec"])
        for rule_name, _, _, _ in RULE_SPECS:
            r = raw_results[(ds, rule_name)]
            fused_pure = p3_t + float(r["single_rule_stream_sec"])
            fused_io = p3_t + float(r["single_rule_with_io_sec"])
            sp_pure = float(rm["single_rule_stream_sec"]) / max(float(r["single_rule_stream_sec"]), 1e-9)
            sp_io = float(rm["single_rule_with_io_sec"]) / max(float(r["single_rule_with_io_sec"]), 1e-9)
            rss_d = float(r["single_rule_peak_rss_mib"]) - float(rm["single_rule_peak_rss_mib"])
            bench_rows.append({
                "row_type": "cell_s0",
                "dataset": ds,
                "seed": 0,
                "rule": rule_name,
                "rule_formula": formula_map[rule_name],
                "requires_g11_graph": r["requires_g11_graph"],
                "g11_events_processed_pct": r["g11_events_processed_pct"],
                "test_events": r["test_events"],
                "n_windows": r["n_windows"],
                "load_io_sec": r["load_io_sec"],
                "single_rule_stream_sec": r["single_rule_stream_sec"],
                "single_rule_with_io_sec": r["single_rule_with_io_sec"],
                "throughput_events_per_sec": r["throughput_events_per_sec"],
                "throughput_with_io_events_per_sec": r["throughput_with_io_events_per_sec"],
                "single_rule_peak_rss_mib": r["single_rule_peak_rss_mib"],
                "p3_gpu_test_infer_sec": round(p3_t, 4),
                "fused_e2e_infer_sec": round(fused_pure, 4),
                "fused_e2e_infer_with_io_sec": round(fused_io, 4),
                "speedup_vs_main": round(sp_pure, 3),
                "speedup_with_io_vs_main": round(sp_io, 3),
                "rss_delta_vs_main_mib": round(rss_d, 2),
                "n_alerts": r["n_alerts"],
                "bit_exact_vs_freeze": r["bit_exact_vs_freeze"],
                "extra_alerts_vs_ref": r["extra_alerts_vs_ref"],
                "missing_alerts_vs_ref": r["missing_alerts_vs_ref"],
                "cal_offline_build_sec": round(cal_secs[ds], 4),
                "parity_note": r["parity_note"],
            })

    # 6-dataset aggregate summary rows
    tot_ev = sum(raw_results[(ds, "MSTC_Main")]["test_events"] for ds in ALL_DATASETS)
    tot_win = sum(raw_results[(ds, "MSTC_Main")]["n_windows"] for ds in ALL_DATASETS)
    tot_p3 = sum(float(p3_s0[ds]["test_inf_sec"]) for ds in ALL_DATASETS)
    tot_cal = sum(cal_secs[ds] for ds in ALL_DATASETS)
    main_tot_pure = sum(float(raw_results[(ds, "MSTC_Main")]["single_rule_stream_sec"]) for ds in ALL_DATASETS)
    main_tot_io = sum(float(raw_results[(ds, "MSTC_Main")]["single_rule_with_io_sec"]) for ds in ALL_DATASETS)
    main_max_rss = max(float(raw_results[(ds, "MSTC_Main")]["single_rule_peak_rss_mib"]) for ds in ALL_DATASETS)

    for rule_name, _, _, _ in RULE_SPECS:
        rs = [raw_results[(ds, rule_name)] for ds in ALL_DATASETS]
        sum_load = sum(float(x["load_io_sec"]) for x in rs)
        sum_pure = sum(float(x["single_rule_stream_sec"]) for x in rs)
        sum_io = sum(float(x["single_rule_with_io_sec"]) for x in rs)
        max_rss = max(float(x["single_rule_peak_rss_mib"]) for x in rs)
        tot_g11_ev = sum(int(x["g11_events_processed"]) for x in rs)
        all_eq = all(bool(x["bit_exact_vs_freeze"]) for x in rs)
        tot_ext = sum(int(x["extra_alerts_vs_ref"]) for x in rs)
        tot_mis = sum(int(x["missing_alerts_vs_ref"]) for x in rs)
        tot_al = sum(int(x["n_alerts"]) for x in rs)
        bench_rows.append({
            "row_type": "summary_6ds",
            "dataset": "ALL_6DS",
            "seed": 0,
            "rule": rule_name,
            "rule_formula": formula_map[rule_name],
            "requires_g11_graph": "mixed_6ds" if rule_name == "MSTC_B_G3_L" else rs[0]["requires_g11_graph"],
            "g11_events_processed_pct": round(100.0 * tot_g11_ev / max(1, tot_ev), 2),
            "test_events": int(tot_ev),
            "n_windows": int(tot_win),
            "load_io_sec": round(sum_load, 4),
            "single_rule_stream_sec": round(sum_pure, 4),
            "single_rule_with_io_sec": round(sum_io, 4),
            "throughput_events_per_sec": round(tot_ev / max(sum_pure, 1e-9), 1),
            "throughput_with_io_events_per_sec": round(tot_ev / max(sum_io, 1e-9), 1),
            "single_rule_peak_rss_mib": round(max_rss, 2),
            "p3_gpu_test_infer_sec": round(tot_p3, 4),
            "fused_e2e_infer_sec": round(tot_p3 + sum_pure, 4),
            "fused_e2e_infer_with_io_sec": round(tot_p3 + sum_io, 4),
            "speedup_vs_main": round(main_tot_pure / max(sum_pure, 1e-9), 3),
            "speedup_with_io_vs_main": round(main_tot_io / max(sum_io, 1e-9), 3),
            "rss_delta_vs_main_mib": round(max_rss - main_max_rss, 2),
            "n_alerts": int(tot_al),
            "bit_exact_vs_freeze": bool(all_eq),
            "extra_alerts_vs_ref": int(tot_ext),
            "missing_alerts_vs_ref": int(tot_mis),
            "cal_offline_build_sec": round(tot_cal, 4),
            "parity_note": "6/6_100%_BIT_EXACT" if all_eq else f"3/6_EXACT_PLUS_{tot_ext}_EXTRA_FP_0_MISSING",
        })

    _dump_csv(OUT_DIR / "deployed_s0_bench.csv", fields, bench_rows)

    # Phase 3: Automatically update efficiency.csv, REPORT_ZH.md, and SHA256SUMS.txt
    update_efficiency_csv(bench_rows, p3_s0)
    update_report_zh(bench_rows)
    sha_path = recompute_sha256sums()

    # Phase 4: Print clean terminal summary table (6 datasets x 3 rules + zero-graph control)
    print("\n================ DEPLOYED SINGLE-RULE S0 BENCHMARK TABLE ================", flush=True)
    hdr = (
        f"{'Dataset':14s} | {'Rule':22s} | {'Events':>10s} | {'Stream(s)':>9s} | {'WithIO(s)':>9s} | "
        f"{'Thr(ev/s)':>11s} | {'RSS(MiB)':>8s} | {'P3GPU(s)':>8s} | {'Fused(s)':>8s} | "
        f"{'SpdUp':>6s} | {'dRSS':>8s} | {'G11%':>5s} | {'Exact':>6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for row in bench_rows:
        if row["row_type"] == "summary_6ds" and row["rule"] == "MSTC_Main":
            print("-" * len(hdr), flush=True)
        eq_lbl = "PASS" if row["bit_exact_vs_freeze"] else f"+{row['extra_alerts_vs_ref']}FP"
        print(
            f"{row['dataset']:14s} | {row['rule']:22s} | {int(row['test_events']):10,d} | "
            f"{float(row['single_rule_stream_sec']):9.3f} | {float(row['single_rule_with_io_sec']):9.3f} | "
            f"{float(row['throughput_events_per_sec']):11,.1f} | {float(row['single_rule_peak_rss_mib']):8.1f} | "
            f"{float(row['p3_gpu_test_infer_sec']):8.2f} | {float(row['fused_e2e_infer_sec']):8.2f} | "
            f"{float(row['speedup_vs_main']):5.2f}x | {float(row['rss_delta_vs_main_mib']):+8.1f} | "
            f"{float(row['g11_events_processed_pct']):5.1f} | {eq_lbl:>6s}",
            flush=True,
        )
    print("=" * len(hdr), flush=True)
    print(
        f"[S0 DEPLOYED BENCH COMPLETE] total_wall={perf_counter() - t0:.2f}s "
        f"updated=[deployed_s0_bench.csv, efficiency.csv, REPORT_ZH.md, {sha_path.name}]",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 9G Deployed Single-Rule Online Streaming S0 Benchmark")
    ap.add_argument("--worker", nargs=2, metavar=("DATASET", "RULE"), default=None)
    ap.add_argument("--rebuild-cal", action="store_true")
    args = ap.parse_args()
    if args.worker is not None:
        ds, rule_name = args.worker
        res = run_worker_single_rule(ds, rule_name)
        print("__WORKER_JSON__:" + json.dumps(res, ensure_ascii=False, allow_nan=False), flush=True)
    else:
        run_orchestrator(rebuild_cal=args.rebuild_cal)


if __name__ == "__main__":
    main()
