#!/usr/bin/env python3
"""MSTC-PIDS · Stage 8A Runner (Pure CPU, Single-Thread BLAS, Resumable Per Dataset).

Executes:
  1. Parity check against Stage 8 `check30.csv` & Stage 7 `benchmark_manifest.json` canonical keys.
  2. First-Table Exact Node-Level Dedup Replay (6 datasets x 5 seeds = 30 cells):
     - Base references: S, H, anchor_ZA, anchor_F, anchor_ZB, anchor_F_log
     - Fixed-budget supplement control via imported `replay_masks`:
         anchor_ZA_plus_Top20G2, anchor_F_plus_Top20G2
     - Leak-free VAL-calibrated supplement rules (on cand_g2, fallback to tau_high_A if VAL_cand_g2 empty):
         anchor_ZA_plus_G2_val_max, anchor_F_plus_G2_val_max,
         anchor_ZA_plus_G2_val_q99, anchor_F_plus_G2_val_q99
  3. Independent Control 1 — Scale Floor Fix (`scale_eff = max(scale_group, 0.25 * scale_global)`):
     - Recomputes ZA_floor, ZB_floor, F_floor, F_log_floor (full/cand_e0/cand_g2 ranking,
       anchored filtering, unions with Top20/G2_val_max/G2_val_q99, and CLEARSCOPE_E5/E3 diagnostics).
  4. Independent Control 2 — Strict Streaming Online Control (900s closed-window causal prefix,
     same-pipeline VAL calibration, irreversible alert emission before S appears):
     - Evaluates online TP/FP/MCC, scenarios, first-hit delay, and pre-S irreversibility stats.

Outputs under experiments/stage9g/phase2b_tc6_stage8/20261220_stage8_v1/:
  - replay30.csv
  - dataset_summary.csv
  - stage8a_floor_and_stream.csv
  - cache/stage8a_ds_<DS>.json
  - cache/stage8a_details.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import os
import resource
import sys
from collections import Counter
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

STAGE8_DIR = Path("experiments/stage9g/phase2b_tc6_stage8/20261220_stage8_v1").resolve()
STAGE8_SCRIPTS = STAGE8_DIR / "scripts"
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
STAGE7_SCRIPTS = STAGE7_DIR / "scripts"
S6B_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/scripts").resolve()
S6C_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1/scripts").resolve()
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (str(STAGE8_SCRIPTS), str(STAGE7_SCRIPTS), str(S6B_SCRIPTS), str(S6C_SCRIPTS), str(WT / "src"), str(WT), str(PROBE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mstc_stage8_replay import mcc as scalar_mcc, replay_masks  # noqa: E402
from mstc_stage7_probe import rank_report  # noqa: E402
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
    compute_signal_A_from_arrays,
    fit_signal_B_train,
)
from run_stage7_probe import (  # noqa: E402
    WEAK_CHOICES,
    _best_and_median_rank_of_subset,
    _expected_seg_hits_at_k,
    _to_active_mask,
    load_reference_tables,
)
from stage8a_core import (  # noqa: E402
    _advance_split_windows_causal,
    calibrate_channel_floor_safe,
    merge_emit_dicts,
    run_stage8a_self_tests,
    score_signal_B_windowed,
)

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6B_ROOT = ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"
S6C_ROOT = ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"
CACHE_DIR = STAGE8_DIR / "cache"
NODE_TYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

FIRST_TABLE_METHODS = (
    "S",
    "H",
    "anchor_ZA",
    "anchor_F",
    "anchor_ZB",
    "anchor_F_log",
    "anchor_ZA_plus_Top20G2",
    "anchor_F_plus_Top20G2",
    "anchor_ZA_plus_G2_val_max",
    "anchor_F_plus_G2_val_max",
    "anchor_ZA_plus_G2_val_q99",
    "anchor_F_plus_G2_val_q99",
)

FLOOR_BINARY_METHODS = (
    "anchor_ZA_floor",
    "anchor_F_floor",
    "anchor_ZB_floor",
    "anchor_F_log_floor",
    "anchor_ZA_floor_plus_Top20G2",
    "anchor_F_floor_plus_Top20G2",
    "anchor_ZA_floor_plus_G2_val_max",
    "anchor_F_floor_plus_G2_val_max",
    "anchor_ZA_floor_plus_G2_val_q99",
    "anchor_F_floor_plus_G2_val_q99",
)

STREAM_METHODS = (
    "stream_S",
    "stream_H",
    "stream_anchor_ZA",
    "stream_anchor_F",
    "stream_anchor_ZA_floor",
    "stream_anchor_F_floor",
    "stream_anchor_ZA_plus_G2_val_max",
    "stream_anchor_F_plus_G2_val_max",
    "stream_anchor_ZA_plus_G2_val_q99",
    "stream_anchor_F_plus_G2_val_q99",
    "stream_anchor_ZA_floor_plus_G2_val_max",
    "stream_anchor_F_floor_plus_G2_val_max",
    "stream_anchor_ZA_floor_plus_G2_val_q99",
    "stream_anchor_F_floor_plus_G2_val_q99",
)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for s in lines:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_check30() -> dict[tuple[str, int], dict[str, Any]]:
    p = STAGE8_DIR / "check30.csv"
    assert p.exists(), f"Missing {p}; run mstc_stage8_replay.py first."
    out: dict[tuple[str, int], dict[str, Any]] = {}
    with p.open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[(row["dataset"], int(row["seed"]))] = row
    assert len(out) == 30
    return out


def load_canonical_stable_keys(cdir: Path, te_active: np.ndarray, expected_sha: str) -> np.ndarray:
    """Return canonical `entity_type:uuid` array aligned 1-to-1 with `te_active`."""
    te_set = set(te_active.tolist())
    nid_to_key: dict[int, str] = {}
    with gzip.open(cdir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid = int(parts[0])
            if nid in te_set:
                nid_to_key[nid] = f"{NODE_TYPE_ID_TO_NAME[int(parts[1])]}:{parts[2]}"
    assert len(nid_to_key) == int(te_active.size)
    got_sha = sha256_lines(sorted(nid_to_key.values()))
    assert got_sha == expected_sha, f"Stable key SHA mismatch: {got_sha} vs {expected_sha}"
    return np.asarray([nid_to_key[int(n)] for n in te_active.tolist()], dtype=str)


def reconstruct_track_6c_with_ts(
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
    """Exact Stage 6C calibration + D_A & W reconstruction, ALSO returning exact first_ts dicts
    for both VAL and TEST so strict streaming online control has exact S/H arrival timestamps!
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

    val_dw2 = run_joint_D_and_W6c_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], rel=val_rel[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, tau_ev=tau_ev, q_val=q_val,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=False, w_variant_configs={"W_half": w_cfgs["W_half"]},
    )
    val_comp_tf_ts, _, _ = comp_alerts_from_subgraphs(val_qual_sgs, "R3", t_floor_tau)
    val_da_ts = dict(val_dw1["D_A"]["first_ts"])
    val_whalf_ts = dict(val_dw2["W"]["variants"]["W_half"]["first_ts"]) if not sparse_val else {}
    val_S_ts, _, _ = merge_alert_channels([("comp", val_comp_tf_ts, None), ("D_A", val_da_ts, None)])
    val_H_ts, _, _ = merge_alert_channels([("S", val_S_ts, None), ("W_half", val_whalf_ts, None)])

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

    d_a_ts = dict(te_dw["D_A"]["first_ts"])
    w_raw_ts = {vn: dict(te_dw["W"]["variants"][vn]["first_ts"]) for vn in ("W0", "W_half", "W_ent")}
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

    t3_ts, _, _ = comp_alerts_from_subgraphs(test_sgs, "R3", t3_tau)
    tf_ts, _, _ = comp_alerts_from_subgraphs(test_sgs, "R3", t_floor_tau)
    te_S_ts, _, _ = merge_alert_channels([("comp", tf_ts, None), ("D_A", d_a_ts, None)])
    te_H_ts, _, _ = merge_alert_channels([("S", te_S_ts, None), ("W_half", w_direct_ts["W_half"], None)])

    return {
        "tau_ev": tau_ev,
        "tau_high_a": tau_high_a,
        "k_ent": k_ent,
        "n_valid": n_valid,
        "sparse_val": sparse_val,
        "val_cand_self_set": val_self_set,
        "val_H_nids": set(val_H_ts.keys()),
        "val_S_ts": val_S_ts,
        "val_H_ts": val_H_ts,
        "comp_T3": set(t3_ts.keys()),
        "comp_T_floor": set(tf_ts.keys()),
        "D_A": set(d_a_ts.keys()),
        "W_direct": {k: set(v.keys()) for k, v in w_direct_ts.items()},
        "W_raw_W0": set(w_raw_ts["W0"].keys()),
        "te_S_ts": te_S_ts,
        "te_H_ts": te_H_ts,
    }


def eval_mask_extended(
    *,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    union20_mask: np.ndarray,
    anchor_za_mask: np.ndarray,
    scen_masks: dict[str, np.ndarray],
    m_H: dict[str, Any],
    m_anchor_ZA: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = binary_metrics_full(pred_mask=pred_mask, gt_mask=gt_mask, scen_masks=scen_masks)
    m["n_alerts"] = int(pred_mask.sum())
    m["new_gt_vs_union20"] = int((pred_mask & gt_mask & ~union20_mask).sum())
    m["new_gt_vs_anchor_ZA"] = int((pred_mask & gt_mask & ~anchor_za_mask).sum())
    m["delta_TP_vs_H"] = int(m["TP"] - m_H["TP"])
    m["delta_FP_vs_H"] = int(m["FP"] - m_H["FP"])
    m["delta_MCC_vs_H"] = round(float(m["MCC"] - m_H["MCC"]), 6)
    m["delta_scen_vs_H"] = int(m["n_scenarios_detected"] - m_H["n_scenarios_detected"])
    ref_za = m if m_anchor_ZA is None else m_anchor_ZA
    m["delta_TP_vs_anchor_ZA"] = int(m["TP"] - ref_za["TP"])
    m["delta_FP_vs_anchor_ZA"] = int(m["FP"] - ref_za["FP"])
    m["delta_MCC_vs_anchor_ZA"] = round(float(m["MCC"] - ref_za["MCC"]), 6)
    m["delta_scen_vs_anchor_ZA"] = int(m["n_scenarios_detected"] - ref_za["n_scenarios_detected"])
    if extra:
        m.update(extra)
    return m


def eval_stream_dict(
    *,
    emit_ts: dict[int, int],
    te_active: np.ndarray,
    gt_mask: np.ndarray,
    gt_nids: set[int],
    union20_mask: np.ndarray,
    anchor_za_mask: np.ndarray,
    scen_masks: dict[str, np.ndarray],
    m_H: dict[str, Any],
    m_anchor_ZA: dict[str, Any],
    dataset_first_gt_ts: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pred_mask = _to_active_mask(set(emit_ts.keys()), te_active)
    tp_nids = set(emit_ts.keys()) & gt_nids
    first_tp_ts = min((emit_ts[w] for w in tp_nids if emit_ts[w] >= 0), default=None)
    delay_sec = round((first_tp_ts - dataset_first_gt_ts) / 1e9, 3) if first_tp_ts is not None else float("nan")
    ex = {
        "first_tp_ts_ns": int(first_tp_ts) if first_tp_ts is not None else None,
        "first_hit_delay_sec": None if math.isnan(delay_sec) else delay_sec,
        "hit_any_gt": bool(first_tp_ts is not None),
    }
    if extra:
        ex.update(extra)
    return eval_mask_extended(
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        union20_mask=union20_mask,
        anchor_za_mask=anchor_za_mask,
        scen_masks=scen_masks,
        m_H=m_H,
        m_anchor_ZA=m_anchor_ZA,
        extra=ex,
    )


def run_dataset_stage8a(
    *,
    ds: str,
    manifest: dict[str, Any],
    check30: dict[tuple[str, int], dict[str, Any]],
    s6c_cells: dict[tuple[str, str, str, int], dict[str, Any]],
    p3_funnel: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    ds_t0 = perf_counter()
    cdir = P3_ROOT / "cache" / ds
    ds_mf = manifest["datasets"][ds]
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

    # Earliest TEST event touching any active GT node (consistent with Stage 6B/6C)
    gt_arr = np.array(sorted(gt_nids), dtype=np.int64)
    gt_ev_mask = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
    dataset_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_mask)[0])])
    del gt_ev_mask

    # Canonical stable keys `entity_type:uuid` verified against benchmark_manifest.json SHA256!
    stable_keys = load_canonical_stable_keys(cdir, te_active, ds_mf["eval_universe_stable_keys_sha256"])

    val_types = node_types[val_active]
    te_types = node_types[te_active]
    gt_mask = _to_active_mask(gt_nids, te_active)
    assert int(gt_mask.sum()) == n_gt_active
    scen_masks = {sn: _to_active_mask(s_nids, te_active) for sn, s_nids in scen_sets.items()}

    # Load frozen Stage 7 Signal B cache for end-of-split parity & compute windowed Signal B ONCE per dataset!
    with np.load(STAGE7_DIR / "cache" / f"signal_B_{ds}.npz") as z:
        val_B = z["val_B"]
        val_w = z["val_w"]
        te_B = z["test_B"]
        te_w = z["test_w"]

    t_wb0 = perf_counter()
    with np.load(cdir / "compact_train.npz") as tr:
        mod_B = fit_signal_B_train(
            tr_src=tr["src"].astype(np.int64, copy=False),
            tr_dst=tr["dst"].astype(np.int64, copy=False),
            tr_rel=tr["edge_type_index"].astype(np.int8, copy=False),
            tr_t=tr["t"].astype(np.int64, copy=False),
            node_types=node_types,
            node_tids=node_tids,
        )
    win_B_val = score_signal_B_windowed(
        src=val_src, dst=val_dst, rel=val_rel, t_ns=val_t,
        node_types=node_types, node_tids=node_tids, model_B=mod_B,
    )
    win_B_test = score_signal_B_windowed(
        src=te_src, dst=te_dst, rel=te_rel, t_ns=te_t,
        node_types=node_types, node_tids=node_tids, model_B=mod_B,
    )
    del mod_B
    gc.collect()

    # Verify windowed Signal B reconstructs Stage 7 cached peak B & active_wins bit-for-bit!
    chk_pk = np.full(num_nodes, -1.0, dtype=np.float64)
    chk_w = np.zeros(num_nodes, dtype=np.int32)
    np.maximum.at(chk_pk, win_B_test["wn_all"], win_B_test["js_all"])
    np.add.at(chk_w, win_B_test["wn_all"], 1)
    assert np.allclose(chk_pk[te_active], te_B, atol=1e-12) and np.array_equal(chk_w[te_active], te_w)
    del chk_pk, chk_w
    t_wb = round(perf_counter() - t_wb0, 3)
    print(f"[Windowed B READY] {ds} | elapsed={t_wb:.2f}s n_win(va/te)={win_B_val['n_windows']}/{win_B_test['n_windows']}", flush=True)

    # Calibrate Signal B ONCE per dataset (both original and 0.25 scale-floor)
    cal_B = calibrate_channel_floor_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=te_B, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
    )
    cal_B_fl = calibrate_channel_floor_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=te_B, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.25,
    )

    # Special masks for CLEARSCOPE_E3 & CLEARSCOPE_E5 diagnostics
    cs3_gt_file_mask = np.zeros(eval_universe, dtype=bool)
    cs3_subj_mask = np.zeros(eval_universe, dtype=bool)
    if ds == "CLEARSCOPE_E3":
        subj_nid = 282354
        cs3_gt_file_mask = _to_active_mask(gt_nids - {subj_nid}, te_active)
        cs3_subj_mask = _to_active_mask({subj_nid}, te_active)

    val_gu = gamma_lut[val_src]
    val_gv = gamma_lut[val_dst]
    val_sqrt_g = np.sqrt(val_gu * val_gv)

    seed_results: list[dict[str, Any]] = []
    for seed in SEEDS:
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

        # 1. VAL scores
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

        # 2. Load TEST scores (float32 compact array for both offline & streaming passes)
        te_sc32 = load_chunked_scores(rdir / "eval/test_scores")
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
            sc64_c = te_sc32[c0:c1].astype(np.float64, copy=False)
            su = te_src[c0:c1]
            dv = te_dst[c0:c1]
            gu = gamma_lut[su]
            gv = gamma_lut[dv]
            pos = sc64_c > 0.0
            au_c = np.where(pos, sc64_c * gu, sc64_c)
            av_c = np.where(pos, sc64_c * gv, sc64_c)
            be_c = np.where(pos, sc64_c * np.sqrt(gu * gv), sc64_c)

            np.maximum.at(peak_a_te, su, au_c)
            np.maximum.at(peak_a_te, dv, av_c)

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

        fun_ref = p3_funnel[(ds, seed)]
        assert int(cand_e0_mask.sum()) == int(fun_ref["all_self_attr_nodes"])
        assert int((cand_e0_mask & gt_mask).sum()) == int(fun_ref["gt_stage2_self_attr"])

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

        # 3. Exact 6C reconstruction with timestamps (E0 & G2)
        e0_rec = reconstruct_track_6c_with_ts(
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
            cp = (
                S6B_ROOT / "cache_egap" / f"{ds}_seed{seed}.json"
                if g2_info["tau_ev_source"] == "G1"
                else S6C_ROOT / "cache_g2" / f"{ds}_seed{seed}.json"
            )
            cached = json.loads(cp.read_text(encoding="utf-8"))
            g2_rec = reconstruct_track_6c_with_ts(
                tau_ev=tau_ev_g2,
                val_src=val_src, val_dst=val_dst, val_t=val_t, val_rel=val_rel,
                val_b=val_b, val_au=val_au, val_av=val_av,
                val_qual_sgs=cached["val_subgraphs"], val_win1h_top2_h0=val_win1h_top2_h0,
                te_src=te_src, te_dst=te_dst, te_t=te_t, te_rel=te_rel,
                te_pf_idx=te_pf_idx, te_pf_b=te_pf_b, te_pf_au=te_pf_au, te_pf_av=te_pf_av,
                test_sgs=cached["test_subgraphs"], node_tids=node_tids, p99_val_b=p99_val_b,
            )
        del val_sc64, val_pos, val_au, val_av, val_b
        del te_pf_idx, te_pf_b, te_pf_au, te_pf_av

        S_nids = g2_rec["comp_T_floor"] | g2_rec["D_A"]
        H_nids = S_nids | g2_rec["W_direct"]["W_half"]
        union20_nids: set[int] = set()
        for tr_r in (e0_rec, g2_rec):
            union20_nids |= tr_r["comp_T3"] | tr_r["comp_T_floor"] | tr_r["D_A"]
            for wch in WEAK_CHOICES:
                union20_nids |= tr_r["W_direct"][wch]

        S_mask = _to_active_mask(S_nids, te_active)
        H_mask = _to_active_mask(H_nids, te_active)
        HmS_mask = H_mask & ~S_mask
        union20_mask = _to_active_mask(union20_nids, te_active)
        new_gt_mask = gt_mask & ~union20_mask

        # 4. Calibrate A and logA: BOTH original (floor_ratio=0.0) and scale-floor (floor_ratio=0.25)
        cal_A = calibrate_channel_floor_safe(
            x_val=val_A, t_val=val_types, w_val=val_w,
            x_test=te_A, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
        )
        cal_logA = calibrate_channel_floor_safe(
            x_val=val_logA, t_val=val_types, w_val=val_w,
            x_test=te_logA, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
        )
        cal_A_fl = calibrate_channel_floor_safe(
            x_val=val_A, t_val=val_types, w_val=val_w,
            x_test=te_A, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.25,
        )
        cal_logA_fl = calibrate_channel_floor_safe(
            x_val=val_logA, t_val=val_types, w_val=val_w,
            x_test=te_logA, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.25,
        )

        # Build calibrated score dicts (original + floor)
        val_sc_orig = {
            "ZA": cal_A["zv_valid"],
            "ZB": cal_B["zv_valid"],
            "F": 0.5 * cal_A["zv_valid"] + 0.5 * cal_B["zv_valid"],
            "F_log": 0.5 * cal_logA["zv_valid"] + 0.5 * cal_B["zv_valid"],
        }
        te_sc_orig = {
            "ZA": cal_A["zt_rank"],
            "ZB": cal_B["zt_rank"],
            "F": 0.5 * cal_A["zt_fusion"] + 0.5 * cal_B["zt_fusion"],
            "F_log": 0.5 * cal_logA["zt_fusion"] + 0.5 * cal_B["zt_fusion"],
        }
        tok_orig = {
            "ZA": cal_A["t_ok"],
            "ZB": cal_B["t_ok"],
            "F": cal_A["t_ok"] & cal_B["t_ok"],
            "F_log": cal_logA["t_ok"] & cal_B["t_ok"],
        }

        val_sc_fl = {
            "ZA_floor": cal_A_fl["zv_valid"],
            "ZB_floor": cal_B_fl["zv_valid"],
            "F_floor": 0.5 * cal_A_fl["zv_valid"] + 0.5 * cal_B_fl["zv_valid"],
            "F_log_floor": 0.5 * cal_logA_fl["zv_valid"] + 0.5 * cal_B_fl["zv_valid"],
        }
        te_sc_fl = {
            "ZA_floor": cal_A_fl["zt_rank"],
            "ZB_floor": cal_B_fl["zt_rank"],
            "F_floor": 0.5 * cal_A_fl["zt_fusion"] + 0.5 * cal_B_fl["zt_fusion"],
            "F_log_floor": 0.5 * cal_logA_fl["zt_fusion"] + 0.5 * cal_B_fl["zt_fusion"],
        }
        tok_fl = {
            "ZA_floor": cal_A_fl["t_ok"],
            "ZB_floor": cal_B_fl["t_ok"],
            "F_floor": cal_A_fl["t_ok"] & cal_B_fl["t_ok"],
            "F_log_floor": cal_logA_fl["t_ok"] & cal_B_fl["t_ok"],
        }

        # 5. Construct Stage 7 S_plus_HmS_filter_valH_max masks -> filtered_* & anchor_*
        val_H_mask = _to_active_mask(g2_rec["val_H_nids"], val_active)
        val_H_idx = np.flatnonzero(val_H_mask)
        n_val_H = int(val_H_idx.size)

        filtered_orig: dict[str, np.ndarray] = {}
        anchor_orig: dict[str, np.ndarray] = {}
        valH_thr_orig: dict[str, float | None] = {}
        for sname in ("ZA", "ZB", "F", "F_log"):
            if n_val_H >= 1:
                thr = float(np.max(val_sc_orig[sname][val_H_idx]))
                fl_m = S_mask | (HmS_mask & tok_orig[sname] & (te_sc_orig[sname] > thr))
                valH_thr_orig[sname] = thr
            else:
                fl_m = H_mask.copy()
                valH_thr_orig[sname] = None
            filtered_orig[sname] = fl_m
            anchor_orig[sname] = fl_m if bool(S_mask.any()) else H_mask.copy()

        # Bit-exact parity check against Stage 8 check30.csv!
        chk = check30[(ds, seed)]
        assert int(S_mask.any()) == int(chk["S_nonempty"])
        m_H_chk = binary_metrics_full(pred_mask=H_mask, gt_mask=gt_mask, scen_masks=scen_masks)
        assert m_H_chk["TP"] == int(chk["H_TP"]) and m_H_chk["FP"] == int(chk["H_FP"]), f"H parity fail {ds} S{seed}"
        for sname in ("ZA", "F", "ZB", "F_log"):
            m_a = binary_metrics_full(pred_mask=anchor_orig[sname], gt_mask=gt_mask, scen_masks=scen_masks)
            assert m_a["TP"] == int(chk[f"{sname}_TP"]) and m_a["FP"] == int(chk[f"{sname}_FP"]), (
                f"anchor_{sname} parity fail {ds} S{seed}: {m_a} vs {chk}"
            )
            assert abs(m_a["MCC"] - float(chk[f"{sname}_MCC"])) < 1e-5

        # 6. First Table: Exact Node-Level Dedup Replay via imported `replay_masks` + VAL supplement rules!
        base_za, top20_za, union_za_top20 = replay_masks(
            S_mask, H_mask, filtered_orig["ZA"], cand_g2_mask, te_A, stable_keys, 20
        )
        base_f, top20_f, union_f_top20 = replay_masks(
            S_mask, H_mask, filtered_orig["F"], cand_g2_mask, te_A, stable_keys, 20
        )
        assert np.array_equal(base_za, anchor_orig["ZA"]) and np.array_equal(base_f, anchor_orig["F"])
        assert np.array_equal(top20_za, top20_f)

        # Verify against check30.csv theoretical bounds!
        tp_u_za = int((union_za_top20 & gt_mask).sum())
        fp_u_za = int((union_za_top20 & ~gt_mask).sum())
        assert tp_u_za >= int(chk["union_TP_lower"]), f"Exact TP {tp_u_za} < lower bound {chk['union_TP_lower']}"
        assert fp_u_za <= int(chk["union_FP_upper"]), f"Exact FP {fp_u_za} > upper bound {chk['union_FP_upper']}"

        # Leak-free VAL-calibrated supplement rules on cand_g2 (fallback to tau_high_A if VAL_cand_g2 empty)
        val_cand_g2_mask = _to_active_mask(g2_rec["val_cand_self_set"], val_active)
        n_val_cand_g2 = int(val_cand_g2_mask.sum())
        tau_high_a_g2 = float(g2_rec["tau_high_a"])
        if n_val_cand_g2 > 0:
            val_cand_g2_A = val_A[val_cand_g2_mask]
            thr_g2_val_max = float(np.max(val_cand_g2_A))
            thr_g2_val_q99 = float(np.quantile(val_cand_g2_A, 0.99))
            g2_val_fallback = False
        else:
            thr_g2_val_max = tau_high_a_g2
            thr_g2_val_q99 = tau_high_a_g2
            g2_val_fallback = True

        supp_g2_val_max = cand_g2_mask & (te_A > thr_g2_val_max)
        supp_g2_val_q99 = cand_g2_mask & (te_A > thr_g2_val_q99)

        m_H = eval_mask_extended(
            pred_mask=H_mask, gt_mask=gt_mask, union20_mask=union20_mask,
            anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk,
        )
        m_anchor_ZA = eval_mask_extended(
            pred_mask=base_za, gt_mask=gt_mask, union20_mask=union20_mask,
            anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk,
            extra={"val_threshold": valH_thr_orig["ZA"], "supp_size": 0, "overlap_with_anchor": 0},
        )
        # Back-fill delta vs anchor_ZA on H now that m_anchor_ZA exists
        m_H["delta_TP_vs_anchor_ZA"] = int(m_H["TP"] - m_anchor_ZA["TP"])
        m_H["delta_FP_vs_anchor_ZA"] = int(m_H["FP"] - m_anchor_ZA["FP"])
        m_H["delta_MCC_vs_anchor_ZA"] = round(float(m_H["MCC"] - m_anchor_ZA["MCC"]), 6)
        m_H["delta_scen_vs_anchor_ZA"] = int(m_H["n_scenarios_detected"] - m_anchor_ZA["n_scenarios_detected"])

        first_table_res: dict[str, dict[str, Any]] = {
            "S": eval_mask_extended(
                pred_mask=S_mask, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "H": m_H,
            "anchor_ZA": m_anchor_ZA,
            "anchor_F": eval_mask_extended(
                pred_mask=base_f, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_orig["F"], "supp_size": 0, "overlap_with_anchor": 0},
            ),
            "anchor_ZB": eval_mask_extended(
                pred_mask=anchor_orig["ZB"], gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_orig["ZB"], "supp_size": 0, "overlap_with_anchor": 0},
            ),
            "anchor_F_log": eval_mask_extended(
                pred_mask=anchor_orig["F_log"], gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_orig["F_log"], "supp_size": 0, "overlap_with_anchor": 0},
            ),
            "anchor_ZA_plus_Top20G2": eval_mask_extended(
                pred_mask=union_za_top20, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "supp_size": int(top20_za.sum()),
                    "supp_gt": int((top20_za & gt_mask).sum()),
                    "overlap_with_anchor": int((base_za & top20_za).sum()),
                    "overlap_gt_with_anchor": int((base_za & top20_za & gt_mask).sum()),
                    "net_added_nodes": int((top20_za & ~base_za).sum()),
                    "net_added_gt": int((top20_za & ~base_za & gt_mask).sum()),
                    "net_added_fp": int((top20_za & ~base_za & ~gt_mask).sum()),
                    "check30_new20_lower": int(chk["new20_lower"]),
                    "check30_union_TP_lower": int(chk["union_TP_lower"]),
                    "check30_union_FP_upper": int(chk["union_FP_upper"]),
                    "check30_union_MCC_lower": round(float(chk["union_MCC_lower"]), 6),
                },
            ),
            "anchor_F_plus_Top20G2": eval_mask_extended(
                pred_mask=union_f_top20, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "supp_size": int(top20_f.sum()),
                    "supp_gt": int((top20_f & gt_mask).sum()),
                    "overlap_with_anchor": int((base_f & top20_f).sum()),
                    "overlap_gt_with_anchor": int((base_f & top20_f & gt_mask).sum()),
                    "net_added_nodes": int((top20_f & ~base_f).sum()),
                    "net_added_gt": int((top20_f & ~base_f & gt_mask).sum()),
                    "net_added_fp": int((top20_f & ~base_f & ~gt_mask).sum()),
                },
            ),
            "anchor_ZA_plus_G2_val_max": eval_mask_extended(
                pred_mask=base_za | supp_g2_val_max, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "val_threshold": round(thr_g2_val_max, 6),
                    "n_val_cand_g2": n_val_cand_g2,
                    "fallback_used": g2_val_fallback,
                    "supp_size": int(supp_g2_val_max.sum()),
                    "supp_gt": int((supp_g2_val_max & gt_mask).sum()),
                    "overlap_with_anchor": int((base_za & supp_g2_val_max).sum()),
                    "net_added_nodes": int((supp_g2_val_max & ~base_za).sum()),
                    "net_added_gt": int((supp_g2_val_max & ~base_za & gt_mask).sum()),
                    "net_added_fp": int((supp_g2_val_max & ~base_za & ~gt_mask).sum()),
                },
            ),
            "anchor_F_plus_G2_val_max": eval_mask_extended(
                pred_mask=base_f | supp_g2_val_max, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "val_threshold": round(thr_g2_val_max, 6),
                    "n_val_cand_g2": n_val_cand_g2,
                    "fallback_used": g2_val_fallback,
                    "supp_size": int(supp_g2_val_max.sum()),
                    "supp_gt": int((supp_g2_val_max & gt_mask).sum()),
                    "overlap_with_anchor": int((base_f & supp_g2_val_max).sum()),
                    "net_added_nodes": int((supp_g2_val_max & ~base_f).sum()),
                    "net_added_gt": int((supp_g2_val_max & ~base_f & gt_mask).sum()),
                    "net_added_fp": int((supp_g2_val_max & ~base_f & ~gt_mask).sum()),
                },
            ),
            "anchor_ZA_plus_G2_val_q99": eval_mask_extended(
                pred_mask=base_za | supp_g2_val_q99, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "val_threshold": round(thr_g2_val_q99, 6),
                    "n_val_cand_g2": n_val_cand_g2,
                    "fallback_used": g2_val_fallback,
                    "supp_size": int(supp_g2_val_q99.sum()),
                    "supp_gt": int((supp_g2_val_q99 & gt_mask).sum()),
                    "overlap_with_anchor": int((base_za & supp_g2_val_q99).sum()),
                    "net_added_nodes": int((supp_g2_val_q99 & ~base_za).sum()),
                    "net_added_gt": int((supp_g2_val_q99 & ~base_za & gt_mask).sum()),
                    "net_added_fp": int((supp_g2_val_q99 & ~base_za & ~gt_mask).sum()),
                },
            ),
            "anchor_F_plus_G2_val_q99": eval_mask_extended(
                pred_mask=base_f | supp_g2_val_q99, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={
                    "val_threshold": round(thr_g2_val_q99, 6),
                    "n_val_cand_g2": n_val_cand_g2,
                    "fallback_used": g2_val_fallback,
                    "supp_size": int(supp_g2_val_q99.sum()),
                    "supp_gt": int((supp_g2_val_q99 & gt_mask).sum()),
                    "overlap_with_anchor": int((base_f & supp_g2_val_q99).sum()),
                    "net_added_nodes": int((supp_g2_val_q99 & ~base_f).sum()),
                    "net_added_gt": int((supp_g2_val_q99 & ~base_f & gt_mask).sum()),
                    "net_added_fp": int((supp_g2_val_q99 & ~base_f & ~gt_mask).sum()),
                },
            ),
        }

        # 7. Independent Control 1: Scale Floor Fix (`0.25 * scale_global`)
        filtered_fl: dict[str, np.ndarray] = {}
        anchor_fl: dict[str, np.ndarray] = {}
        valH_thr_fl: dict[str, float | None] = {}
        for sname in ("ZA_floor", "ZB_floor", "F_floor", "F_log_floor"):
            if n_val_H >= 1:
                thr = float(np.max(val_sc_fl[sname][val_H_idx]))
                fl_m = S_mask | (HmS_mask & tok_fl[sname] & (te_sc_fl[sname] > thr))
                valH_thr_fl[sname] = thr
            else:
                fl_m = H_mask.copy()
                valH_thr_fl[sname] = None
            filtered_fl[sname] = fl_m
            anchor_fl[sname] = fl_m if bool(S_mask.any()) else H_mask.copy()

        base_za_fl, top20_za_fl, union_za_fl_top20 = replay_masks(
            S_mask, H_mask, filtered_fl["ZA_floor"], cand_g2_mask, te_A, stable_keys, 20
        )
        base_f_fl, top20_f_fl, union_f_fl_top20 = replay_masks(
            S_mask, H_mask, filtered_fl["F_floor"], cand_g2_mask, te_A, stable_keys, 20
        )
        floor_binary_res: dict[str, dict[str, Any]] = {
            "anchor_ZA_floor": eval_mask_extended(
                pred_mask=base_za_fl, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_fl["ZA_floor"]},
            ),
            "anchor_F_floor": eval_mask_extended(
                pred_mask=base_f_fl, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_fl["F_floor"]},
            ),
            "anchor_ZB_floor": eval_mask_extended(
                pred_mask=anchor_fl["ZB_floor"], gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_fl["ZB_floor"]},
            ),
            "anchor_F_log_floor": eval_mask_extended(
                pred_mask=anchor_fl["F_log_floor"], gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
                extra={"val_threshold": valH_thr_fl["F_log_floor"]},
            ),
            "anchor_ZA_floor_plus_Top20G2": eval_mask_extended(
                pred_mask=union_za_fl_top20, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "anchor_F_floor_plus_Top20G2": eval_mask_extended(
                pred_mask=union_f_fl_top20, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "anchor_ZA_floor_plus_G2_val_max": eval_mask_extended(
                pred_mask=base_za_fl | supp_g2_val_max, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "anchor_F_floor_plus_G2_val_max": eval_mask_extended(
                pred_mask=base_f_fl | supp_g2_val_max, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "anchor_ZA_floor_plus_G2_val_q99": eval_mask_extended(
                pred_mask=base_za_fl | supp_g2_val_q99, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
            "anchor_F_floor_plus_G2_val_q99": eval_mask_extended(
                pred_mask=base_f_fl | supp_g2_val_q99, gt_mask=gt_mask, union20_mask=union20_mask,
                anchor_za_mask=base_za, scen_masks=scen_masks, m_H=m_H_chk, m_anchor_ZA=m_anchor_ZA,
            ),
        }

        # Ranking comparison: original vs scale-floor on full, cand_e0, cand_g2
        floor_rank_res: dict[str, dict[str, Any]] = {}
        all_rank_scores = {
            **te_sc_orig,
            **te_sc_fl,
        }
        for pname, pmask in (("full", None), ("cand_e0", cand_e0_mask), ("cand_g2", cand_g2_mask)):
            floor_rank_res[pname] = {}
            for sname, svec in all_rank_scores.items():
                rr = rank_report(svec, gt_mask, candidate=pmask, new_gt=new_gt_mask, ks=(20, 50, 100))
                floor_rank_res[pname][sname] = {
                    k: (round(v, 6) if isinstance(v, float) else int(v)) for k, v in rr.items()
                }

        # Specific CLEARSCOPE_E5 netflow explosion & CLEARSCOPE_E3 subject rank diagnostics
        cs5_diag: dict[str, Any] = {}
        if ds == "CLEARSCOPE_E5":
            nf_mask = te_types == 2
            subj_mask = te_types == 0
            file_mask = te_types == 1
            for sname in ("ZA", "ZA_floor", "ZB", "ZB_floor", "F", "F_floor", "F_log", "F_log_floor"):
                sv = all_rank_scores[sname]
                top100_idx = np.argsort(sv, kind="stable")[::-1][:100]
                top20_idx = top100_idx[:20]
                cs5_diag[sname] = {
                    "netflow_max_score": round(float(np.max(sv[nf_mask])), 4) if np.any(nf_mask) else None,
                    "subject_max_score": round(float(np.max(sv[subj_mask])), 4) if np.any(subj_mask) else None,
                    "file_max_score": round(float(np.max(sv[file_mask])), 4) if np.any(file_mask) else None,
                    "gt_max_score": round(float(np.max(sv[gt_mask])), 4),
                    "top20_netflow_count": int(np.sum(te_types[top20_idx] == 2)),
                    "top100_netflow_count": int(np.sum(te_types[top100_idx] == 2)),
                    "full_ap": floor_rank_res["full"][sname]["ap_full_denom"],
                    "full_tp20": floor_rank_res["full"][sname]["tp20"],
                    "full_tp100": floor_rank_res["full"][sname]["tp100"],
                    "full_new100": floor_rank_res["full"][sname]["new100"],
                    "cand_g2_ap_pool": floor_rank_res["cand_g2"][sname]["ap_pool"],
                    "cand_g2_tp20": floor_rank_res["cand_g2"][sname]["tp20"],
                    "cand_g2_tp100": floor_rank_res["cand_g2"][sname]["tp100"],
                    "cand_g2_new100": floor_rank_res["cand_g2"][sname]["new100"],
                }
            if seed == 0:
                cs5_diag["scale_audit_A_floor"] = [
                    a for a in cal_A_fl["audit"] if a["floor_applied"] or a["node_type"] == 2
                ]

        cs3_diag: dict[str, Any] = {}
        if ds == "CLEARSCOPE_E3":
            for sname, sv in [("A", te_A), *all_rank_scores.items()]:
                cs3_diag[sname] = {
                    "subj_282354_rank": _best_and_median_rank_of_subset(sv, cs3_subj_mask),
                    "files_40_rank": _best_and_median_rank_of_subset(sv, cs3_gt_file_mask),
                    "full_ap": round(float(rank_report(sv, gt_mask, ks=(20, 50, 100))["ap_full_denom"]), 6),
                }

        # 8. Independent Control 2: Strict Streaming Online Control (900s closed windows)
        val_stream_cal = _advance_split_windows_causal(
            num_nodes=num_nodes, node_types=node_types,
            src=val_src, dst=val_dst, gamma_lut=gamma_lut, ev_scores=val_sc32,
            win_B=win_B_val, tau_ev_g2=tau_ev_g2,
            s_first_ts=g2_rec["val_S_ts"], h_first_ts=g2_rec["val_H_ts"],
            lut_A=cal_A["lut"], lut_B=cal_B["lut"],
            lut_A_fl=cal_A_fl["lut"], lut_B_fl=cal_B_fl["lut"],
            mode="val_calibrate",
        )
        assert val_stream_cal["n_val_h_seen"] == n_val_H, (
            f"Streaming VAL H count mismatch {ds} S{seed}: {val_stream_cal['n_val_h_seen']} vs {n_val_H}"
        )
        assert val_stream_cal["n_val_cand_g2"] == n_val_cand_g2, (
            f"Streaming VAL cand_g2 count mismatch {ds} S{seed}: {val_stream_cal['n_val_cand_g2']} vs {n_val_cand_g2}"
        )
        if val_stream_cal["n_val_cand_g2"] > 0:
            st_thr_g2_max = float(np.max(val_stream_cal["val_cand_g2_A"]))
            st_thr_g2_q99 = float(np.quantile(val_stream_cal["val_cand_g2_A"], 0.99))
            assert abs(st_thr_g2_max - thr_g2_val_max) < 1e-12
            assert abs(st_thr_g2_q99 - thr_g2_val_q99) < 1e-12
        else:
            st_thr_g2_max = tau_high_a_g2
            st_thr_g2_q99 = tau_high_a_g2

        val_stream_thrs = {
            "has_val_h": val_stream_cal["has_val_h"],
            "thr_valH_max_ZA": val_stream_cal["thr_valH_max_ZA"],
            "thr_valH_max_F": val_stream_cal["thr_valH_max_F"],
            "thr_valH_max_ZA_floor": val_stream_cal["thr_valH_max_ZA_floor"],
            "thr_valH_max_F_floor": val_stream_cal["thr_valH_max_F_floor"],
            "thr_G2_val_max": st_thr_g2_max,
            "thr_G2_val_q99": st_thr_g2_q99,
        }

        te_stream = _advance_split_windows_causal(
            num_nodes=num_nodes, node_types=node_types,
            src=te_src, dst=te_dst, gamma_lut=gamma_lut, ev_scores=te_sc32,
            win_B=win_B_test, tau_ev_g2=tau_ev_g2,
            s_first_ts=g2_rec["te_S_ts"], h_first_ts=g2_rec["te_H_ts"],
            lut_A=cal_A["lut"], lut_B=cal_B["lut"],
            lut_A_fl=cal_A_fl["lut"], lut_B_fl=cal_B_fl["lut"],
            mode="test_detect",
            val_thresholds=val_stream_thrs,
        )
        del val_sc32, te_sc32

        # Assert streaming S and H match offline S and H sets bit-for-bit!
        assert set(te_stream["emit_S"].keys()) == S_nids
        assert set(te_stream["emit_H"].keys()) == H_nids

        # Also check how many pre-S H alerts would have been pruned offline by anchor_ZA
        pre_s_mask = _to_active_mask(te_stream["pre_S_H_nodes"], te_active)
        pre_s_pruned_offline_za = int((pre_s_mask & ~base_za).sum())

        stream_meta = {
            "n_pre_S_H_emitted": int(te_stream["n_pre_S_H_emitted"]),
            "n_pre_S_H_would_prune_offline_ZA": pre_s_pruned_offline_za,
            "same_win_w_before_s": int(te_stream["same_win_w_before_s"]),
            "s_first_win_idx": te_stream["s_first_win_idx"],
            "thr_stream_valH_ZA": round(val_stream_thrs["thr_valH_max_ZA"], 6) if val_stream_thrs["has_val_h"] else None,
            "thr_offline_valH_ZA": round(valH_thr_orig["ZA"], 6) if valH_thr_orig["ZA"] is not None else None,
        }

        em_anc = te_stream["emit_anchor"]
        em_g2_max = te_stream["emit_g2_max"]
        em_g2_q99 = te_stream["emit_g2_q99"]

        stream_dict_map = {
            "stream_S": te_stream["emit_S"],
            "stream_H": te_stream["emit_H"],
            "stream_anchor_ZA": em_anc["ZA"],
            "stream_anchor_F": em_anc["F"],
            "stream_anchor_ZA_floor": em_anc["ZA_floor"],
            "stream_anchor_F_floor": em_anc["F_floor"],
            "stream_anchor_ZA_plus_G2_val_max": merge_emit_dicts(em_anc["ZA"], em_g2_max),
            "stream_anchor_F_plus_G2_val_max": merge_emit_dicts(em_anc["F"], em_g2_max),
            "stream_anchor_ZA_plus_G2_val_q99": merge_emit_dicts(em_anc["ZA"], em_g2_q99),
            "stream_anchor_F_plus_G2_val_q99": merge_emit_dicts(em_anc["F"], em_g2_q99),
            "stream_anchor_ZA_floor_plus_G2_val_max": merge_emit_dicts(em_anc["ZA_floor"], em_g2_max),
            "stream_anchor_F_floor_plus_G2_val_max": merge_emit_dicts(em_anc["F_floor"], em_g2_max),
            "stream_anchor_ZA_floor_plus_G2_val_q99": merge_emit_dicts(em_anc["ZA_floor"], em_g2_q99),
            "stream_anchor_F_floor_plus_G2_val_q99": merge_emit_dicts(em_anc["F_floor"], em_g2_q99),
        }
        stream_res: dict[str, dict[str, Any]] = {}
        for sm_name, sm_dict in stream_dict_map.items():
            stream_res[sm_name] = eval_stream_dict(
                emit_ts=sm_dict,
                te_active=te_active,
                gt_mask=gt_mask,
                gt_nids=gt_nids,
                union20_mask=union20_mask,
                anchor_za_mask=base_za,
                scen_masks=scen_masks,
                m_H=m_H_chk,
                m_anchor_ZA=m_anchor_ZA,
                dataset_first_gt_ts=dataset_first_gt_ts,
                extra={"n_pre_S_H_emitted": stream_meta["n_pre_S_H_emitted"]},
            )

        cell_elapsed = round(perf_counter() - cell_t0, 3)
        cell_rec = {
            "dataset": ds,
            "seed": seed,
            "eval_universe": eval_universe,
            "n_gt_active": n_gt_active,
            "n_scenarios_total": len(scen_masks),
            "S_nonempty": int(S_mask.any()),
            "cand_g2_size": int(cand_g2_mask.sum()),
            "cand_g2_gt": int((cand_g2_mask & gt_mask).sum()),
            "n_val_H": n_val_H,
            "n_val_cand_g2": n_val_cand_g2,
            "g2_val_fallback": g2_val_fallback,
            "thr_g2_val_max": round(thr_g2_val_max, 6),
            "thr_g2_val_q99": round(thr_g2_val_q99, 6),
            "tau_high_a_g2": round(tau_high_a_g2, 6),
            "first_table": first_table_res,
            "floor_binary": floor_binary_res,
            "floor_ranking": floor_rank_res,
            "cs5_floor_diag": cs5_diag,
            "cs3_floor_diag": cs3_diag,
            "stream_meta": stream_meta,
            "stream_binary": stream_res,
            "cell_elapsed_sec": cell_elapsed,
            "peak_rss_mib": peak_rss_mib(),
        }
        seed_results.append(cell_rec)

        ft_za20 = first_table_res["anchor_ZA_plus_Top20G2"]
        ft_zmax = first_table_res["anchor_ZA_plus_G2_val_max"]
        ft_zq99 = first_table_res["anchor_ZA_plus_G2_val_q99"]
        st_za = stream_res["stream_anchor_ZA"]
        print(
            f"[8A CELL] {ds:14s} S{seed} ({cell_elapsed:.2f}s, {cell_rec['peak_rss_mib']:.0f}MiB) | "
            f"aZA={m_anchor_ZA['TP']}/{m_anchor_ZA['FP']}({m_anchor_ZA['MCC']:.4f}) | "
            f"+Top20={ft_za20['TP']}/{ft_za20['FP']}({ft_za20['MCC']:.4f},newU20={ft_za20['new_gt_vs_union20']}) | "
            f"+Vmax={ft_zmax['TP']}/{ft_zmax['FP']}({ft_zmax['MCC']:.4f}) | "
            f"+Vq99={ft_zq99['TP']}/{ft_zq99['FP']}({ft_zq99['MCC']:.4f}) | "
            f"st_aZA={st_za['TP']}/{st_za['FP']}({st_za['MCC']:.4f},preS={stream_meta['n_pre_S_H_emitted']})",
            flush=True,
        )

    del win_B_val, win_B_test
    gc.collect()
    ds_out = {
        "dataset": ds,
        "windowed_B_elapsed_sec": t_wb,
        "dataset_elapsed_sec": round(perf_counter() - ds_t0, 3),
        "peak_rss_mib": peak_rss_mib(),
        "cells": seed_results,
    }
    ckpt = CACHE_DIR / f"stage8a_ds_{ds}.json"
    ckpt.write_text(json.dumps(ds_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[8A DS SAVED] {ckpt} ({ds_out['dataset_elapsed_sec']:.2f}s)", flush=True)
    return ds_out


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def build_three_tier_summary(
    *,
    method_name: str,
    cell_map: dict[tuple[str, int], dict[str, Any]],
    primary_metric: str,
    agg_keys: list[str],
    sum_keys: list[str],
    delay_key: str | None = None,
) -> dict[str, Any]:
    """Unified 3-tier summary:
      1. 5-seed mean +- std (per dataset AND 6-ds equal-weight macro with std across S0..S4)
      2. Best global single seed (single seed maximizing 6-ds equal-weight macro)
      3. Per-dataset best seed (per-dataset argmax + mean of per-dataset bests)
    """
    per_ds: dict[str, Any] = {}
    best_per_ds: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        d_list = [cell_map[(ds, s)] for s in SEEDS]
        ms_ds: dict[str, Any] = {}
        for k in agg_keys:
            mu, sd = _mean_std([float(d[k]) for d in d_list])
            ms_ds[k] = {"mean": round(mu, 6), "std": round(sd, 6)}
        for k in sum_keys:
            ms_ds[f"{k}_sum5"] = round(float(sum(float(d[k]) for d in d_list)), 4)
        if delay_key:
            d_vals = [float(d[delay_key]) for d in d_list if d.get(delay_key) is not None]
            ms_ds[delay_key] = {
                "n_hit": len(d_vals),
                "mean": round(float(np.mean(d_vals)), 3) if d_vals else None,
                "median": round(float(np.median(d_vals)), 3) if d_vals else None,
            }
        bs = max(SEEDS, key=lambda s: (float(cell_map[(ds, s)][primary_metric]), float(cell_map[(ds, s)].get("TP", 0)), -float(cell_map[(ds, s)].get("FP", 0))))
        best_per_ds[ds] = {"seed": bs, **{k: cell_map[(ds, bs)][k] for k in agg_keys}}
        per_ds[ds] = {"mean_std": ms_ds, "best_seed": bs, "best_vals": best_per_ds[ds]}

    per_seed_macro: dict[int, dict[str, float]] = {}
    for s in SEEDS:
        pm: dict[str, float] = {}
        for k in agg_keys:
            pm[k] = float(np.mean([float(cell_map[(ds, s)][k]) for ds in ALL_DATASETS]))
        for k in sum_keys:
            pm[f"{k}_sum6"] = float(sum(float(cell_map[(ds, s)][k]) for ds in ALL_DATASETS))
        per_seed_macro[s] = pm

    macro_ms: dict[str, Any] = {}
    for k in agg_keys:
        mu, sd = _mean_std([per_seed_macro[s][k] for s in SEEDS])
        macro_ms[k] = {"mean": round(mu, 6), "std": round(sd, 6)}
    for k in sum_keys:
        v6 = [per_seed_macro[s][f"{k}_sum6"] for s in SEEDS]
        mu6, sd6 = _mean_std(v6)
        macro_ms[f"{k}_sum6_per_seed"] = {"mean": round(mu6, 4), "std": round(sd6, 4), "total_30cells": round(float(sum(v6)), 4)}
    if delay_key:
        all_d = [float(cell_map[(ds, s)][delay_key]) for ds in ALL_DATASETS for s in SEEDS if cell_map[(ds, s)].get(delay_key) is not None]
        macro_ms[delay_key] = {
            "n_hit_cells": len(all_d),
            "mean": round(float(np.mean(all_d)), 3) if all_d else None,
            "median": round(float(np.median(all_d)), 3) if all_d else None,
        }

    best_gs = max(SEEDS, key=lambda s: (per_seed_macro[s][primary_metric], per_seed_macro[s].get("TP_sum6", 0.0)))
    best_global = {
        "seed": best_gs,
        **{k: round(per_seed_macro[best_gs][k], 6) for k in agg_keys},
        **{f"{k}_sum6": round(per_seed_macro[best_gs][f"{k}_sum6"], 4) for k in sum_keys},
    }
    best_per_ds_macro = {
        "seeds": {ds: best_per_ds[ds]["seed"] for ds in ALL_DATASETS},
        **{k: round(float(np.mean([float(best_per_ds[ds][k]) for ds in ALL_DATASETS])), 6) for k in agg_keys},
        **{f"{k}_sum6": round(float(sum(float(best_per_ds[ds][k]) for ds in ALL_DATASETS)), 4) for k in sum_keys},
    }
    return {
        "method": method_name,
        "primary_metric": primary_metric,
        "per_dataset": per_ds,
        "macro_6ds_mean_std": macro_ms,
        "per_seed_macro": {str(s): {k: round(v, 6) for k, v in pm.items()} for s, pm in per_seed_macro.items()},
        "best_global_seed": best_global,
        "best_per_dataset_macro": best_per_ds_macro,
    }


def write_outputs(all_ds: dict[str, dict[str, Any]], self_tests: dict[str, Any], elapsed_total: float) -> None:
    cells: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        for c in all_ds[ds]["cells"]:
            cells[(ds, int(c["seed"]))] = c
    assert len(cells) == 30

    bin_agg = [
        "TP", "FP", "FN", "TN", "n_alerts",
        "Precision", "Recall", "F1", "MCC", "n_scenarios_detected",
        "new_gt_vs_union20", "new_gt_vs_anchor_ZA",
        "delta_TP_vs_H", "delta_FP_vs_H", "delta_MCC_vs_H",
        "delta_TP_vs_anchor_ZA", "delta_FP_vs_anchor_ZA", "delta_MCC_vs_anchor_ZA",
    ]
    bin_sum = [
        "TP", "FP", "n_alerts", "n_scenarios_detected",
        "new_gt_vs_union20", "new_gt_vs_anchor_ZA",
        "delta_TP_vs_H", "delta_FP_vs_H", "delta_TP_vs_anchor_ZA", "delta_FP_vs_anchor_ZA",
    ]

    # 1. replay30.csv & dataset_summary.csv (First Table ONLY — never mix controls!)
    replay_fields = [
        "row_type", "method", "dataset", "seed",
        "eval_universe", "n_gt_active", "S_nonempty", "cand_g2_size", "n_val_H", "n_val_cand_g2",
        "val_threshold", "fallback_used", "supp_size", "overlap_with_anchor", "net_added_nodes", "net_added_gt", "net_added_fp",
        "TP", "FP", "FN", "TN", "n_alerts",
        "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total",
        "new_gt_vs_union20", "new_gt_vs_anchor_ZA",
        "delta_TP_vs_H", "delta_FP_vs_H", "delta_MCC_vs_H",
        "delta_TP_vs_anchor_ZA", "delta_FP_vs_anchor_ZA", "delta_MCC_vs_anchor_ZA",
        "note",
    ]
    replay_rows: list[dict[str, Any]] = []
    ds_summary_rows: list[dict[str, Any]] = []
    ft_summaries: dict[str, Any] = {}

    def _fmt(ms: dict[str, float], nd: int = 6) -> str:
        return f"{ms['mean']:.{nd}f} ± {ms['std']:.{nd}f}"

    int_like = {"TP", "FP", "FN", "TN", "n_alerts", "n_scenarios_detected", "new_gt_vs_union20", "new_gt_vs_anchor_ZA", "delta_TP_vs_H", "delta_FP_vs_H", "delta_TP_vs_anchor_ZA", "delta_FP_vs_anchor_ZA"}

    for mname in FIRST_TABLE_METHODS:
        cmap = {(ds, s): cells[(ds, s)]["first_table"][mname] for ds in ALL_DATASETS for s in SEEDS}
        for ds in ALL_DATASETS:
            for s in SEEDS:
                c = cells[(ds, s)]
                m = cmap[(ds, s)]
                row = {k: "" for k in replay_fields}
                row.update(
                    row_type="cell", method=mname, dataset=ds, seed=s,
                    eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                    S_nonempty=c["S_nonempty"], cand_g2_size=c["cand_g2_size"],
                    n_val_H=c["n_val_H"], n_val_cand_g2=c["n_val_cand_g2"],
                    val_threshold=m.get("val_threshold", ""),
                    fallback_used=m.get("fallback_used", ""),
                    supp_size=m.get("supp_size", ""),
                    overlap_with_anchor=m.get("overlap_with_anchor", ""),
                    net_added_nodes=m.get("net_added_nodes", ""),
                    net_added_gt=m.get("net_added_gt", ""),
                    net_added_fp=m.get("net_added_fp", ""),
                    n_scenarios_total=m["n_scenarios_total"],
                )
                for k in bin_agg:
                    row[k] = m[k]
                replay_rows.append(row)

        summ = build_three_tier_summary(
            method_name=mname, cell_map=cmap, primary_metric="MCC",
            agg_keys=bin_agg, sum_keys=bin_sum,
        )
        ft_summaries[mname] = summ

        # Append per-dataset and 6-dataset summary rows into dataset_summary.csv (and macro rows into replay30.csv)
        for ds in ALL_DATASETS:
            dms = summ["per_dataset"][ds]["mean_std"]
            dbest_s = summ["per_dataset"][ds]["best_seed"]
            dbest_v = summ["per_dataset"][ds]["best_vals"]
            r_ms = {k: "" for k in replay_fields}
            r_ms.update(row_type="dataset_mean_std", method=mname, dataset=ds, seed="S0..S4")
            for k in bin_agg:
                r_ms[k] = _fmt(dms[k], 2 if k in int_like else 6)
            ds_summary_rows.append(r_ms)

            r_bd = {k: "" for k in replay_fields}
            r_bd.update(row_type="best_per_dataset_seed", method=mname, dataset=ds, seed=f"S{dbest_s}", note=f"Best seed on {ds} by MCC")
            for k in bin_agg:
                r_bd[k] = dbest_v[k]
            ds_summary_rows.append(r_bd)

        mms = summ["macro_6ds_mean_std"]
        r_mac = {k: "" for k in replay_fields}
        r_mac.update(
            row_type="macro_6ds_mean_std", method=mname, dataset="MACRO_6DS", seed="S0..S4",
            note=(
                f"30-cell totals: TP={int(round(mms['TP_sum6_per_seed']['total_30cells']))}, "
                f"FP={int(round(mms['FP_sum6_per_seed']['total_30cells']))}, "
                f"scen={int(round(mms['n_scenarios_detected_sum6_per_seed']['total_30cells']))}/60, "
                f"newU20={int(round(mms['new_gt_vs_union20_sum6_per_seed']['total_30cells']))}"
            ),
        )
        for k in bin_agg:
            r_mac[k] = _fmt(mms[k], 2 if k in int_like else 6)
        ds_summary_rows.append(r_mac)
        replay_rows.append(r_mac)

        bg = summ["best_global_seed"]
        r_bg = {k: "" for k in replay_fields}
        r_bg.update(
            row_type="best_global_seed", method=mname, dataset="MACRO_6DS", seed=f"S{bg['seed']}",
            note=f"Best single global seed S{bg['seed']} (sum6 TP={int(round(bg['TP_sum6']))}, FP={int(round(bg['FP_sum6']))}, scen={int(round(bg['n_scenarios_detected_sum6']))}/12)",
        )
        for k in bin_agg:
            r_bg[k] = bg[k]
        ds_summary_rows.append(r_bg)
        replay_rows.append(r_bg)

        bpd = summ["best_per_dataset_macro"]
        r_bpd = {k: "" for k in replay_fields}
        r_bpd.update(
            row_type="best_per_dataset_macro", method=mname, dataset="MACRO_6DS",
            seed=",".join(f"{ds[:3]}:S{bpd['seeds'][ds]}" for ds in ALL_DATASETS),
            note=f"Mean of per-dataset best seeds (sum6 TP={int(round(bpd['TP_sum6']))}, FP={int(round(bpd['FP_sum6']))})",
        )
        for k in bin_agg:
            r_bpd[k] = bpd[k]
        ds_summary_rows.append(r_bpd)
        replay_rows.append(r_bpd)

    # 2. stage8a_floor_and_stream.csv (Independent Controls 1 & 2, strictly separated from first table!)
    ctrl_fields = [
        "control_track", "row_type", "pool_or_mode", "method", "dataset", "seed",
        "eval_universe", "n_gt_active",
        "TP", "FP", "FN", "TN", "n_alerts", "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total",
        "new_gt_vs_union20", "new_gt_vs_anchor_ZA",
        "delta_TP_vs_H", "delta_FP_vs_H", "delta_MCC_vs_H",
        "delta_TP_vs_anchor_ZA", "delta_FP_vs_anchor_ZA", "delta_MCC_vs_anchor_ZA",
        "first_hit_delay_sec", "n_pre_S_H_emitted",
        "ap_pool", "ap_full_denom", "oracle_mcc", "tp20", "tp50", "tp100", "new20", "new50", "new100", "tie20", "tie100",
        "note",
    ]
    ctrl_rows: list[dict[str, Any]] = []
    floor_bin_summaries: dict[str, Any] = {}
    floor_rank_summaries: dict[str, dict[str, Any]] = {}
    stream_summaries: dict[str, Any] = {}

    def _append_bin_control(track_tag: str, mode_tag: str, mlist: tuple[str, ...], extract_key: str, out_dict: dict[str, Any], delay_key: str | None = None) -> None:
        for mname in mlist:
            cmap = {(ds, s): cells[(ds, s)][extract_key][mname] for ds in ALL_DATASETS for s in SEEDS}
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells[(ds, s)]
                    m = cmap[(ds, s)]
                    row = {k: "" for k in ctrl_fields}
                    row.update(
                        control_track=track_tag, row_type="cell", pool_or_mode=mode_tag,
                        method=mname, dataset=ds, seed=s,
                        eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        n_scenarios_total=m["n_scenarios_total"],
                        first_hit_delay_sec=m.get("first_hit_delay_sec", "") if m.get("first_hit_delay_sec") is not None else "",
                        n_pre_S_H_emitted=m.get("n_pre_S_H_emitted", ""),
                    )
                    for k in bin_agg:
                        row[k] = m[k]
                    ctrl_rows.append(row)
            summ = build_three_tier_summary(
                method_name=mname, cell_map=cmap, primary_metric="MCC",
                agg_keys=bin_agg, sum_keys=bin_sum, delay_key=delay_key,
            )
            out_dict[mname] = summ

            for ds in ALL_DATASETS:
                dms = summ["per_dataset"][ds]["mean_std"]
                r_ms = {k: "" for k in ctrl_fields}
                r_ms.update(control_track=track_tag, row_type="dataset_mean_std", pool_or_mode=mode_tag, method=mname, dataset=ds, seed="S0..S4")
                for k in bin_agg:
                    r_ms[k] = _fmt(dms[k], 2 if k in int_like else 6)
                if delay_key and dms.get(delay_key, {}).get("median") is not None:
                    r_ms["first_hit_delay_sec"] = f"med={dms[delay_key]['median']}s (hit {dms[delay_key]['n_hit']}/5)"
                ctrl_rows.append(r_ms)

            mms = summ["macro_6ds_mean_std"]
            r_mac = {k: "" for k in ctrl_fields}
            note_parts = [
                f"30-cell TP={int(round(mms['TP_sum6_per_seed']['total_30cells']))}",
                f"FP={int(round(mms['FP_sum6_per_seed']['total_30cells']))}",
                f"scen={int(round(mms['n_scenarios_detected_sum6_per_seed']['total_30cells']))}/60",
                f"newU20={int(round(mms['new_gt_vs_union20_sum6_per_seed']['total_30cells']))}",
            ]
            if delay_key and mms.get(delay_key, {}).get("median") is not None:
                note_parts.append(f"delay_med={mms[delay_key]['median']}s ({mms[delay_key]['n_hit_cells']}/30 hit)")
            r_mac.update(
                control_track=track_tag, row_type="macro_6ds_mean_std", pool_or_mode=mode_tag,
                method=mname, dataset="MACRO_6DS", seed="S0..S4", note="; ".join(note_parts),
            )
            for k in bin_agg:
                r_mac[k] = _fmt(mms[k], 2 if k in int_like else 6)
            ctrl_rows.append(r_mac)

            bg = summ["best_global_seed"]
            r_bg = {k: "" for k in ctrl_fields}
            r_bg.update(
                control_track=track_tag, row_type="best_global_seed", pool_or_mode=mode_tag,
                method=mname, dataset="MACRO_6DS", seed=f"S{bg['seed']}",
                note=f"Best global seed S{bg['seed']} (sum6 TP={int(round(bg['TP_sum6']))}, FP={int(round(bg['FP_sum6']))})",
            )
            for k in bin_agg:
                r_bg[k] = bg[k]
            ctrl_rows.append(r_bg)

            bpd = summ["best_per_dataset_macro"]
            r_bpd = {k: "" for k in ctrl_fields}
            r_bpd.update(
                control_track=track_tag, row_type="best_per_dataset_macro", pool_or_mode=mode_tag,
                method=mname, dataset="MACRO_6DS",
                seed=",".join(f"{ds[:3]}:S{bpd['seeds'][ds]}" for ds in ALL_DATASETS),
            )
            for k in bin_agg:
                r_bpd[k] = bpd[k]
            ctrl_rows.append(r_bpd)

    _append_bin_control("scale_floor_025", "binary", FLOOR_BINARY_METHODS, "floor_binary", floor_bin_summaries)
    _append_bin_control("strict_streaming_online", "stream_900s", STREAM_METHODS, "stream_binary", stream_summaries, delay_key="first_hit_delay_sec")

    # Ranking rows for scale_floor_025 vs original (full, cand_e0, cand_g2)
    rk_agg = ["ap_pool", "ap_full_denom", "oracle_mcc", "tp20", "tp50", "tp100", "new20", "new50", "new100"]
    rk_sum = ["tp20", "tp50", "tp100", "new20", "new50", "new100"]
    rk_scores = ("ZA", "ZA_floor", "ZB", "ZB_floor", "F", "F_floor", "F_log", "F_log_floor")
    for pname in ("full", "cand_e0", "cand_g2"):
        floor_rank_summaries[pname] = {}
        for sname in rk_scores:
            cmap = {(ds, s): cells[(ds, s)]["floor_ranking"][pname][sname] for ds in ALL_DATASETS for s in SEEDS}
            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells[(ds, s)]
                    rr = cmap[(ds, s)]
                    row = {k: "" for k in ctrl_fields}
                    row.update(
                        control_track="scale_floor_025_rank", row_type="cell", pool_or_mode=pname,
                        method=sname, dataset=ds, seed=s,
                        eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        tie20=rr["tie20"], tie100=rr["tie100"],
                    )
                    for k in rk_agg:
                        row[k] = rr[k]
                    ctrl_rows.append(row)
            summ = build_three_tier_summary(
                method_name=sname, cell_map=cmap, primary_metric="ap_full_denom",
                agg_keys=rk_agg, sum_keys=rk_sum,
            )
            floor_rank_summaries[pname][sname] = summ
            mms = summ["macro_6ds_mean_std"]
            r_mac = {k: "" for k in ctrl_fields}
            r_mac.update(
                control_track="scale_floor_025_rank", row_type="macro_6ds_mean_std", pool_or_mode=pname,
                method=sname, dataset="MACRO_6DS", seed="S0..S4",
                note=f"30-cell TP100={mms['tp100_sum6_per_seed']['total_30cells']:.1f}, NEW100={mms['new100_sum6_per_seed']['total_30cells']:.1f}",
            )
            for k in rk_agg:
                r_mac[k] = _fmt(mms[k], 2 if k.startswith(("tp", "new")) else 6)
            ctrl_rows.append(r_mac)

    def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    _dump_csv(STAGE8_DIR / "replay30.csv", replay_fields, replay_rows)
    _dump_csv(STAGE8_DIR / "dataset_summary.csv", replay_fields, ds_summary_rows)
    _dump_csv(STAGE8_DIR / "stage8a_floor_and_stream.csv", ctrl_fields, ctrl_rows)

    details = {
        "stage": "MSTC-PIDS Stage 8A",
        "self_tests": self_tests,
        "total_elapsed_sec": round(elapsed_total, 3),
        "peak_rss_mib": peak_rss_mib(),
        "first_table_summaries": ft_summaries,
        "floor_binary_summaries": floor_bin_summaries,
        "floor_ranking_summaries": floor_rank_summaries,
        "stream_summaries": stream_summaries,
        "datasets": all_ds,
    }
    (CACHE_DIR / "stage8a_details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n================ STAGE 8A FIRST TABLE MACRO SUMMARY ================", flush=True)
    for mname in FIRST_TABLE_METHODS:
        mms = ft_summaries[mname]["macro_6ds_mean_std"]
        bg = ft_summaries[mname]["best_global_seed"]
        bpd = ft_summaries[mname]["best_per_dataset_macro"]
        print(
            f"{mname:28s} | MCC={mms['MCC']['mean']:.6f}±{mms['MCC']['std']:.6f} "
            f"| bestG=S{bg['seed']}:{bg['MCC']:.6f} | bestDS={bpd['MCC']:.6f} "
            f"| 30c TP/FP={int(round(mms['TP_sum6_per_seed']['total_30cells']))}/{int(round(mms['FP_sum6_per_seed']['total_30cells']))} "
            f"| scen={int(round(mms['n_scenarios_detected_sum6_per_seed']['total_30cells']))}/60 "
            f"| newU20={int(round(mms['new_gt_vs_union20_sum6_per_seed']['total_30cells']))}",
            flush=True,
        )
    print(f"[STAGE 8A COMPLETE] elapsed={elapsed_total:.2f}s peak_rss={peak_rss_mib():.1f} MiB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Ignore existing per-dataset checkpoints")
    args = ap.parse_args()

    t0 = perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    st = run_stage8a_self_tests()
    print(f"[Stage 8A Self-Tests PASS] {st}", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    check30 = load_check30()
    s6c_cells, p3_funnel = load_reference_tables()

    all_ds: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        ckpt = CACHE_DIR / f"stage8a_ds_{ds}.json"
        if ckpt.exists() and not args.force:
            ds_out = json.loads(ckpt.read_text(encoding="utf-8"))
            if len(ds_out.get("cells", [])) == 5:
                print(f"[8A CHECKPOINT RESUME] {ds} (5/5 seeds)", flush=True)
                all_ds[ds] = ds_out
                continue
        all_ds[ds] = run_dataset_stage8a(
            ds=ds, manifest=manifest, check30=check30, s6c_cells=s6c_cells, p3_funnel=p3_funnel,
        )
        gc.collect()

    write_outputs(all_ds, st, perf_counter() - t0)


if __name__ == "__main__":
    main()
