#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9D v3 Pure-CPU Single-Process Execution Engine.

Strictly read-only on Stage 7/8/9/6B/6C/P3 caches; NEVER touches GPU or running Stage 9B jobs.
Reuses `mstc_9d_v3.py` (`import mstc_9d_v3 as m`) and upstream Stage 9A/9C pure-CPU kernels.

Two-phase delivery (resumable per cell, persists predictions & configs BEFORE reading test GT):
  Phase 1 (Fast decision tables):
    1) Pilot 4 S0 cells: CADETS_E5, THEIA_E5, CLEARSCOPE_E3, CLEARSCOPE_E5 -> immediate report/CSVs.
    2) Remaining 26 cells -> full 6 datasets x 5 seeds (30 cells):
       - Reconcile P (240/721, 47/60, 7/30 FP<=9, MCC=0.152829), Q (217/1130, 54/60), R (ADP=0.512514).
       - 15-way mutually exclusive source breakdown of P (C_p, D_p, W_p, G_p), C_p pure-benign vs mixed,
         CADETS_E5/THEIA_E5 C_p∩G_p shared FP %, CLEARSCOPE_E5 G_p-unique TP & A/tau_high_A, J stats.
       - All `m.policies()` variants (incl. soft_G_only), FP<=9/15/20/25 (TP>0) hit counts & worst FP,
         delta vs dual_keep_W and vs P.
       - Full-universe ADP, tie-safe ADP, AP ablation for A, R, R_core1, R_core05, R_core0, R_activity05, R_bal2.
       - `m.small_cell()` oracle ranking frontiers on P / Q / P∪Q for FP<=0/5/9/15/20/25 (max_tp & max_mcc),
         min FP to retain 80%/90%/100% original P TP, fixed-score 30-cell kept sum, Top-9 budget diagnostic,
         and CLEARSCOPE_E3 subject 282354 rank in Q.

  Phase 2 (Automatic continuation):
    1) 125-fold block cross-calibration via `m.block_cuts(hours, replay_fold)` (pilot 4 S0 first for timing,
       then remaining 26 cells): full leak-free out-of-fold refit on VAL clock-hour blocks (10->5x2, 24->4x6)
       for R and R_core05 (both offline and causal streaming), `m.apply_cut(P, scores, tau)` strict >,
       scale distribution comparison (OOF vs TEST P), fallback/tie/change audits.
    2) Strict 900s closed-window causal streaming replay (reconcile 243/733, 47/60, MCC=0.153421),
       window-by-window irreversible `m.policies()` and VAL-frozen calibrated cuts, paired latency on
       common detected scenarios + lost/gained scenario audit.

Outputs under experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3/:
  - STAGE9D_REPORT_ZH.md (Page 1: 6 per-dataset tables vs 7 unified baselines, S0 & 5-seed)
  - sources_P30.csv, predictions30.csv, adp_ablation30.csv, frontier_pool30.csv,
    calibration30.csv, stream30.csv, per_dataset_vs_7baselines.csv
  - cache/preds_p1/, cache/eval_p1/, cache/preds_p2/, cache/eval_p2/
"""
from __future__ import annotations

import argparse
import gc
import gzip
import heapq
import json
import math
import os
import resource
import sys
from collections import deque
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
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE9_SCRIPTS = STAGE9_DIR / "scripts"
STAGE8_DIR = Path("experiments/stage9g/phase2b_tc6_stage8/20261220_stage8_v1").resolve()
STAGE8_SCRIPTS = STAGE8_DIR / "scripts"
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
STAGE7_SCRIPTS = STAGE7_DIR / "scripts"
S6B_ROOT = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1").resolve()
S6C_ROOT = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (
    str(THIS_DIR),
    str(STAGE9_SCRIPTS),
    str(STAGE8_SCRIPTS),
    str(STAGE7_SCRIPTS),
    str(S6B_ROOT / "scripts"),
    str(S6C_ROOT / "scripts"),
    str(WT / "src"),
    str(WT),
    str(PROBE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9d_v3 as m  # noqa: E402
import mstc_stage9_cpu_v2 as s9v2  # noqa: E402
from run_stage9a import (  # noqa: E402
    compute_val_r4_top2_thresholds,
    extract_component_node_peaks,
    prune_components_custom,
    run_w_residual_stream,
    tail_score_vectorized,
)
from stage9b_eval_and_adp import (  # noqa: E402
    NODE_TYPE_ID_TO_NAME,
    compute_pidsmaker_adp_exact,
    load_dataset_truth,
)
from run_stage6b_all30 import (  # noqa: E402
    ALL_DATASETS,
    SEEDS,
    build_gamma_lut,
    comp_alerts_from_subgraphs,
    load_chunked_scores,
    make_g11_detector,
    merge_alert_channels,
)
from stage6b_core import (  # noqa: E402
    ONLINE_COMP_RANKERS,
    REBASE_TICKS,
    W_TICKS,
    WIN1H_TICKS,
    _EntityWState,
    compute_component_scores,
)
from stage6c_core import (  # noqa: E402
    calibrate_val_A_and_B,
    detect_egap_g2,
    run_joint_D_and_W6c_stream,
)
from stage7_probe_core import (  # noqa: E402
    compute_signal_A_from_arrays,
    fit_signal_B_train,
)
from run_stage7_probe import _to_active_mask  # noqa: E402
from stage8a_core import (  # noqa: E402
    _advance_split_windows_causal,
    _eval_lut_score,
    calibrate_channel_floor_safe,
    merge_emit_dicts,
    score_signal_B_windowed,
)

CACHE_DIR = THIS_DIR / "cache"
PREDS_P1_DIR = CACHE_DIR / "preds_p1"
EVAL_P1_DIR = CACHE_DIR / "eval_p1"
PREDS_P2_DIR = CACHE_DIR / "preds_p2"
EVAL_P2_DIR = CACHE_DIR / "eval_p2"
RUNTIME_LOG_PATH = CACHE_DIR / "runtime_audit.json"

PILOT_4_DS = ("CADETS_E5", "THEIA_E5", "CLEARSCOPE_E3", "CLEARSCOPE_E5")
FULL_DS_ORDER = ("CADETS_E5", "THEIA_E5", "CLEARSCOPE_E3", "CLEARSCOPE_E5", "THEIA_E3", "CADETS_E3")
CLEARSCOPE_E3_TARGET_NID = 282354
BUDGETS_6 = (0, 5, 9, 15, 20, 25)
FP_THRESHOLDS_4 = (9, 15, 20, 25)

POLICY_NAMES = (
    "P",
    "CG_only",
    "CG_keep_W",
    "dual_strict",
    "dual_keep_W",
    "soft_A",
    "soft_J",
    "dual_keep_W_soft",
    "soft_G_only",
)
RANK_ABLATION_NAMES = ("A", "R", "R_core1", "R_core05", "R_core0", "R_activity05", "R_bal2")
SMALL_POOL_SCORE_NAMES = (
    "A",
    "R",
    "comp_R4_log",
    "L",
    "R_core1",
    "R_core05",
    "R_core0",
    "R_activity05",
    "R_bal2",
    "J",
    "comp_R4",
)
CALIB_MODES_SCORES = (
    ("offline", "R"),
    ("offline", "R_core05"),
    ("stream", "R"),
    ("stream", "R_core05"),
)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _quantiles_dict(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "q25": round(float(q25), 6),
        "median": round(float(med), 6),
        "q75": round(float(q75), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
    }


def load_all_node_canonical_keys(ds: str, num_nodes: int) -> list[str]:
    """Load canonical stable keys `type:uuid` for all nodes in dataset graph (read-only)."""
    cdir = P3_ROOT / "cache" / ds
    keys: list[str] = [""] * num_nodes
    with gzip.open(cdir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid = int(parts[0])
            if 0 <= nid < num_nodes:
                keys[nid] = f"{NODE_TYPE_ID_TO_NAME[int(parts[1])]}:{parts[2]}"
    return keys


# ---------------------------------------------------------------------------
# Anchored VAL Calibration (Exact Clock-Hour Bins, Bit-Identical on Full VAL)
# ---------------------------------------------------------------------------

def calibrate_val_A_and_B_anchored(
    *,
    val_t: np.ndarray,
    val_b: np.ndarray,
    val_au: np.ndarray,
    val_av: np.ndarray,
    tau_ev: float,
    tau_high_h0: float,
    val_qual_subgraphs: list[dict[str, Any]],
    val_t_min: int,
) -> dict[str, Any]:
    """Identical to `stage6b_core.calibrate_val_A_and_B`, except uses explicit `val_t_min`
    so fold sub-splits preserve original VAL clock-hour bins without boundary shifting.
    """
    max_attr = np.maximum(val_au, val_av)
    cand_mask = (val_b > tau_ev) & (max_attr > tau_ev)
    cand_idx = np.flatnonzero(cand_mask)

    val_comp_peaks: dict[str, tuple[float, int] | None] = {k: None for k in ("R0", "R2", "R3", "R4", "R4_log")}
    for sg in val_qual_subgraphs:
        sc = compute_component_scores(sg)
        cid = int(sg["comp_id"])
        for k in ("R0", "R2", "R3", "R4", "R4_log"):
            prev = val_comp_peaks[k]
            if prev is None or sc[k] > prev[0]:
                val_comp_peaks[k] = (sc[k], cid)

    def _win1h_second_nonempty(ev_indices: np.ndarray, vals: np.ndarray) -> dict[str, Any]:
        if ev_indices.size == 0:
            return {"defined": False, "n_nonempty_bins": 0, "val": None, "bin_id": None, "ev_idx": None}
        bins = (val_t[ev_indices] - val_t_min) // WIN1H_TICKS
        uniq_b, inv_b = np.unique(bins, return_inverse=True)
        b_max = np.full(uniq_b.size, float("-inf"), dtype=np.float64)
        np.maximum.at(b_max, inv_b, vals)
        order = sorted(range(int(uniq_b.size)), key=lambda bi: (-float(b_max[bi]), int(uniq_b[bi])))
        chosen_pos = order[1] if len(order) >= 2 else order[0]
        chosen_bin = int(uniq_b[chosen_pos])
        chosen_val = float(b_max[chosen_pos])
        in_bin = np.flatnonzero(inv_b == chosen_pos)
        best_local = in_bin[int(np.flatnonzero(vals[in_bin] == chosen_val)[0])]
        best_ev_idx = int(ev_indices[int(best_local)])
        return {
            "defined": True,
            "n_nonempty_bins": int(uniq_b.size),
            "val": chosen_val,
            "bin_id": chosen_bin,
            "ev_idx": best_ev_idx,
            "top1_val": float(b_max[order[0]]),
            "top1_bin_id": int(uniq_b[order[0]]),
        }

    cand_attr = max_attr[cand_idx]
    a_win = _win1h_second_nonempty(cand_idx, cand_attr)
    vc_r0 = val_comp_peaks["R0"]
    if not a_win["defined"]:
        tau_high_A = tau_high_h0
    elif vc_r0 is not None and vc_r0[0] > a_win["val"]:
        tau_high_A = 1.05 * vc_r0[0]
    else:
        tau_high_A = 1.05 * a_win["val"]

    cand_r = np.sqrt(np.maximum(cand_attr, 0.0) * np.maximum(val_b[cand_idx] - tau_ev, 0.0))
    b_win = _win1h_second_nonempty(cand_idx, cand_r)

    tj_map: dict[str, dict[str, Any]] = {}
    for rk in ONLINE_COMP_RANKERS:
        vc_rk = val_comp_peaks[rk]
        b_def = b_win["defined"]
        if (not b_def) and (vc_rk is None):
            tj_map[rk] = {"tau": None, "fallback_h0": True}
        elif b_def and (vc_rk is None or b_win["val"] >= vc_rk[0]):
            tj_map[rk] = {"tau": 1.05 * float(b_win["val"]), "fallback_h0": False}
        else:
            assert vc_rk is not None
            tj_map[rk] = {"tau": 1.05 * float(vc_rk[0]), "fallback_h0": False}

    return {
        "n_val_cand_edges": int(cand_idx.size),
        "A": {"tau": float(tau_high_A), "fallback_h0": not a_win["defined"]},
        "B": b_win,
        "T": tj_map,
    }


# ---------------------------------------------------------------------------
# Weak Residual Stream WITH Exact Causal Peak History for Streaming R / R_core05
# ---------------------------------------------------------------------------

def run_w_residual_stream_causal_history(
    *,
    ev_indices: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    b_e: np.ndarray,
    a_u: np.ndarray,
    a_v: np.ndarray,
    node_tids: np.ndarray,
    q_val: float,
    val_L_max: float | None = None,
    tau_high_a: float | None = None,
) -> dict[str, Any]:
    """Exact parity with `run_stage9a.run_w_residual_stream`, PLUS records monotonic
    `(t_ns, new_L_peak)` history per node so exact causal `L(v, t_close)` is O(1) per window!
    """
    inv_w = 1.0 / float(W_TICKS)
    w_ticks = W_TICKS
    rebase_ticks = REBASE_TICKS
    heappop = heapq.heappop
    heappush = heapq.heappush
    exp = math.exp
    sqrt = math.sqrt

    w_states: dict[int, _EntityWState] = {}
    w_max_heaps: dict[int, list[tuple[float, int]]] = {}
    entity_A_peak: dict[int, float] = {}
    entity_L_peak: dict[int, float] = {}
    entity_L_history: dict[int, list[tuple[int, float]]] = {}
    res_first_ts: dict[int, int] = {}
    res_safe_first_ts: dict[int, int] = {}
    causal_self_peak: dict[int, float] = {}

    ev_list = ev_indices.tolist()
    u_list = src.tolist()
    v_list = dst.tolist()
    t_list = t_ns.tolist()
    b_list = b_e.tolist()
    au_list = a_u.tolist()
    av_list = a_v.tolist()
    tu_list = node_tids[src].tolist()
    tv_list = node_tids[dst].tolist()

    for ev_i, u, v, ti, bi, aui, avi, tu, tv in zip(
        ev_list, u_list, v_list, t_list, b_list, au_list, av_list, tu_list, tv_list
    ):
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
                    if a_val > entity_A_peak.get(w, 0.0):
                        entity_A_peak[w] = a_val
                    rem = total_scaled - max_scaled
                    l_val = (rem * decay / sqrt(n_pairs - 1)) if rem > 0.0 else 0.0
                    if l_val > entity_L_peak.get(w, -1.0):
                        entity_L_peak[w] = l_val
                        entity_L_history.setdefault(w, []).append((ti, l_val))
                    if val_L_max is not None:
                        if l_val > val_L_max and w not in res_first_ts:
                            res_first_ts[w] = ti
                        if (
                            (l_val > val_L_max or (tau_high_a is not None and prev_sp > tau_high_a))
                            and w not in res_safe_first_ts
                        ):
                            res_safe_first_ts[w] = ti

    return {
        "entity_A_peak": entity_A_peak,
        "entity_L_peak": entity_L_peak,
        "entity_L_history": entity_L_history,
        "res_first_ts": res_first_ts,
        "res_safe_first_ts": res_safe_first_ts,
    }


# ---------------------------------------------------------------------------
# Dataset Loader (No Ground Truth Passed to Prediction Functions!)
# ---------------------------------------------------------------------------

def load_dataset_unlabeled(ds: str, need_win_B: bool = False) -> dict[str, Any]:
    """Load unlabeled graph/event/Signal-B arrays for one dataset (ZERO test GT loaded here)."""
    cdir = P3_ROOT / "cache" / ds
    node_types = np.load(cdir / "node_types.npy")
    node_tids = np.load(cdir / "node_template_ids.npy")
    num_nodes = int(node_types.size)
    tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
    train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}
    gamma_lut = build_gamma_lut(node_types, node_tids, train_tpl_counts, beta=1.0)
    nid_to_key = load_all_node_canonical_keys(ds, num_nodes)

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
    val_t_min = int(val_t[0]) if val_t.size > 0 else 0
    val_t_max = int(val_t[-1]) if val_t.size > 0 else 0
    n_val_bins = int((val_t_max - val_t_min) // WIN1H_TICKS) + 1 if val_t.size > 0 else 0
    val_hours = tuple(range(n_val_bins))

    # Contiguous event index slices [start, end) per VAL clock hour h in 0..n_val_bins-1
    val_bin_bounds = val_t_min + np.arange(n_val_bins + 1, dtype=np.int64) * WIN1H_TICKS
    val_hour_ev_starts = np.searchsorted(val_t, val_bin_bounds[:-1], side="left")
    val_hour_ev_ends = np.searchsorted(val_t, val_bin_bounds[1:], side="left")
    val_hour_ev_ends[-1] = val_t.size

    with np.load(STAGE7_DIR / "cache" / f"signal_B_{ds}.npz") as z:
        val_B = z["val_B"]
        val_w = z["val_w"]
        te_B = z["test_B"]
        te_w = z["test_w"]

    val_types = node_types[val_active]
    te_types = node_types[te_active]
    cal_B = calibrate_channel_floor_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=te_B, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
    )

    data: dict[str, Any] = {
        "dataset": ds,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_tids": node_tids,
        "train_tpl_counts": train_tpl_counts,
        "gamma_lut": gamma_lut,
        "nid_to_key": nid_to_key,
        "val_src": val_src,
        "val_dst": val_dst,
        "val_t": val_t,
        "val_rel": val_rel,
        "val_active": val_active,
        "val_types": val_types,
        "val_t_min": val_t_min,
        "val_t_max": val_t_max,
        "val_hours": val_hours,
        "val_hour_ev_starts": val_hour_ev_starts,
        "val_hour_ev_ends": val_hour_ev_ends,
        "val_gu": gamma_lut[val_src],
        "val_gv": gamma_lut[val_dst],
        "val_sqrt_g": np.sqrt(gamma_lut[val_src] * gamma_lut[val_dst]),
        "te_src": te_src,
        "te_dst": te_dst,
        "te_t": te_t,
        "te_rel": te_rel,
        "te_active": te_active,
        "te_types": te_types,
        "te_nid_to_pos": {int(n): i for i, n in enumerate(te_active.tolist())},
        "val_B": val_B,
        "val_w": val_w,
        "te_B": te_B,
        "te_w": te_w,
        "cal_B": cal_B,
        "val_B_sorted": np.sort(val_B.astype(np.float64, copy=False)),
        "win_B_val": None,
        "win_B_test": None,
        "val_hour_B_stats": None,
    }
    if need_win_B:
        attach_windowed_signal_B(data)
    return data


def attach_windowed_signal_B(data: dict[str, Any]) -> None:
    """Attach 900s windowed Signal B for VAL & TEST plus exact per-hour VAL Signal-B sufficient stats."""
    if data["win_B_val"] is not None:
        return
    ds = data["dataset"]
    cdir = P3_ROOT / "cache" / ds
    with np.load(cdir / "compact_train.npz") as tr:
        mod_B = fit_signal_B_train(
            tr_src=tr["src"].astype(np.int64, copy=False),
            tr_dst=tr["dst"].astype(np.int64, copy=False),
            tr_rel=tr["edge_type_index"].astype(np.int8, copy=False),
            tr_t=tr["t"].astype(np.int64, copy=False),
            node_types=data["node_types"],
            node_tids=data["node_tids"],
        )
    win_B_val = score_signal_B_windowed(
        src=data["val_src"], dst=data["val_dst"], rel=data["val_rel"], t_ns=data["val_t"],
        node_types=data["node_types"], node_tids=data["node_tids"], model_B=mod_B,
    )
    win_B_test = score_signal_B_windowed(
        src=data["te_src"], dst=data["te_dst"], rel=data["te_rel"], t_ns=data["te_t"],
        node_types=data["node_types"], node_tids=data["node_tids"], model_B=mod_B,
    )
    del mod_B
    gc.collect()

    # Exact per-hour sufficient statistics for Signal B on VAL (each 1h = 4 exact 900s windows!)
    val_t_min = data["val_t_min"]
    n_bins = len(data["val_hours"])
    win_hours = (win_B_val["win_start_ts"] - val_t_min) // WIN1H_TICKS
    # Verify ZERO cross-hour overlap: every window's events lie strictly within one clock hour
    for wi in range(int(win_B_val["n_windows"])):
        s0, s1 = int(win_B_val["ev_starts"][wi]), int(win_B_val["ev_ends"][wi])
        h_s = int((data["val_t"][s0] - val_t_min) // WIN1H_TICKS)
        h_e = int((data["val_t"][s1 - 1] - val_t_min) // WIN1H_TICKS)
        assert h_s == h_e == int(win_hours[wi]), f"Window {wi} crossed hour boundary: {h_s} vs {h_e}"

    num_nodes = data["num_nodes"]
    tmp_b = np.full(num_nodes, -1.0, dtype=np.float64)
    tmp_w = np.zeros(num_nodes, dtype=np.int32)
    hour_B_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    hour_win_indices: list[list[int]] = [[] for _ in range(n_bins)]
    for wi, h in enumerate(win_hours.tolist()):
        hour_win_indices[h].append(wi)

    for h in range(n_bins):
        wis = hour_win_indices[h]
        if not wis:
            hour_B_stats.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)))
            continue
        touched_parts = []
        for wi in wis:
            p0, p1 = int(win_B_val["win_ptr"][wi]), int(win_B_val["win_ptr"][wi + 1])
            wn = win_B_val["wn_all"][p0:p1].astype(np.int64, copy=False)
            js_w = win_B_val["js_all"][p0:p1]
            np.maximum.at(tmp_b, wn, js_w)
            tmp_w[wn] += 1
            touched_parts.append(wn)
        un = np.unique(np.concatenate(touched_parts))
        hb = tmp_b[un].copy()
        hw = tmp_w[un].copy()
        tmp_b[un] = -1.0
        tmp_w[un] = 0
        hour_B_stats.append((un, hb, hw))

    # Bit-exact verification that per-hour stats reconstruct full VAL (val_B, val_w) identically!
    chk_b = np.full(num_nodes, -1.0, dtype=np.float64)
    chk_w = np.zeros(num_nodes, dtype=np.int32)
    for un, hb, hw in hour_B_stats:
        if un.size:
            np.maximum.at(chk_b, un, hb)
            chk_w[un] += hw
    va = data["val_active"]
    assert np.allclose(chk_b[va], data["val_B"], atol=1e-12), f"{ds}: hour_B_stats val_B mismatch"
    assert np.array_equal(chk_w[va], data["val_w"]), f"{ds}: hour_B_stats val_w mismatch"

    data["win_B_val"] = win_B_val
    data["win_B_test"] = win_B_test
    data["val_win_hours"] = win_hours
    data["val_hour_win_indices"] = hour_win_indices
    data["val_hour_B_stats"] = hour_B_stats


def _slice_win_B_by_hours(win_B_val: dict[str, Any], hour_win_indices: list[list[int]], hour_ids: tuple[int, ...]) -> dict[str, Any]:
    """Build a lightweight sub-view of `win_B_val` restricted strictly to windows in `hour_ids`."""
    sel_wis: list[int] = []
    for h in hour_ids:
        sel_wis.extend(hour_win_indices[h])
    sel_wis.sort()
    n_w = len(sel_wis)
    if n_w == 0:
        return {
            "n_windows": 0,
            "ev_starts": np.empty(0, dtype=np.int64),
            "ev_ends": np.empty(0, dtype=np.int64),
            "win_start_ts": np.empty(0, dtype=np.int64),
            "win_close_ts": np.empty(0, dtype=np.int64),
            "win_ptr": np.zeros(1, dtype=np.int64),
            "wn_all": np.empty(0, dtype=np.int32),
            "js_all": np.empty(0, dtype=np.float64),
        }
    sel_arr = np.asarray(sel_wis, dtype=np.int64)
    ev_starts = win_B_val["ev_starts"][sel_arr]
    ev_ends = win_B_val["ev_ends"][sel_arr]
    win_start_ts = win_B_val["win_start_ts"][sel_arr]
    win_close_ts = win_B_val["win_close_ts"][sel_arr]

    win_ptr = np.zeros(n_w + 1, dtype=np.int64)
    wn_parts = []
    js_parts = []
    off = 0
    for idx_i, wi in enumerate(sel_wis):
        p0, p1 = int(win_B_val["win_ptr"][wi]), int(win_B_val["win_ptr"][wi + 1])
        wn_parts.append(win_B_val["wn_all"][p0:p1])
        js_parts.append(win_B_val["js_all"][p0:p1])
        off += (p1 - p0)
        win_ptr[idx_i + 1] = off
    return {
        "n_windows": n_w,
        "ev_starts": ev_starts,
        "ev_ends": ev_ends,
        "win_start_ts": win_start_ts,
        "win_close_ts": win_close_ts,
        "win_ptr": win_ptr,
        "wn_all": np.concatenate(wn_parts) if wn_parts else np.empty(0, dtype=np.int32),
        "js_all": np.concatenate(js_parts) if js_parts else np.empty(0, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Phase 1: Pure-Unlabeled Prediction Computation (Persists BEFORE Reading GT)
# ---------------------------------------------------------------------------

def compute_cell_unlabeled_base(ds: str, seed: int, data: dict[str, Any], keep_val_arrays: bool = False) -> dict[str, Any]:
    """Compute full-VAL frozen Stage 9A base masks (C_p, D_p, W_p, G_p -> P, plus Q)
    and full-universe ranking arrays (`A`, `J`, `L`, `comp_R4`, `comp_R4_log`, `u_A_ext`, `log_core`, `log_activity`,
    and all 6 `m.rank_variants`). Uses ZERO test labels!
    """
    rdir = P3_ROOT / "runs" / ds / f"seed_{seed}"
    cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
    fg = json.loads((rdir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
    cal = cal_mf["calibration"]
    sgs_e0 = fg["subgraphs_sorted_by_peak"]
    val_qual_sgs_e0 = cal["val_subgraphs"]
    tau_ev_e0 = float(cal["tau_ev"])
    k_val = int(cal["tau_ev_meta"]["val_k_budget"])
    val_win1h_top2_h0 = float(cal["val_win1h_top2"])

    num_nodes = data["num_nodes"]
    node_types = data["node_types"]
    node_tids = data["node_tids"]
    gamma_lut = data["gamma_lut"]
    nid_to_key = data["nid_to_key"]
    val_src, val_dst, val_t, val_rel = data["val_src"], data["val_dst"], data["val_t"], data["val_rel"]
    te_src, te_dst, te_t, te_rel = data["te_src"], data["te_dst"], data["te_t"], data["te_rel"]
    val_active, te_active = data["val_active"], data["te_active"]
    val_types, te_types = data["val_types"], data["te_types"]
    val_B, val_w, te_B, te_w = data["val_B"], data["val_w"], data["te_B"], data["te_w"]
    cal_B = data["cal_B"]
    te_nid_to_pos = data["te_nid_to_pos"]
    eval_universe = int(te_active.size)

    # 1. VAL scores & G2 track
    val_sc32 = load_chunked_scores(rdir / "eval/val_scores")
    val_sc64 = val_sc32.astype(np.float64, copy=False)
    val_pos = val_sc64 > 0.0
    val_au = np.where(val_pos, val_sc64 * data["val_gu"], val_sc64)
    val_av = np.where(val_pos, val_sc64 * data["val_gv"], val_sc64)
    val_b = np.where(val_pos, val_sc64 * data["val_sqrt_g"], val_sc64)
    val_A, _ = compute_signal_A_from_arrays(
        src=val_src, dst=val_dst, sc32_or_64=val_sc64,
        gamma_lut=gamma_lut, num_nodes=num_nodes, active_nodes=val_active,
    )
    p99_val_b = float(np.quantile(val_b, 0.99))
    g2_info = detect_egap_g2(val_b, tau_ev_e0, k_val, p99_val_b)
    tau_ev_g2 = float(g2_info["tau_ev_g2"])
    g2_changed = bool(g2_info["threshold_changed_vs_e0"])
    q_val_g2 = min(p99_val_b, tau_ev_g2)

    if not g2_changed:
        g2_val_sgs = val_qual_sgs_e0
        g2_test_sgs = sgs_e0
    else:
        cp = (
            S6B_ROOT / "cache_egap" / f"{ds}_seed{seed}.json"
            if g2_info["tau_ev_source"] == "G1"
            else S6C_ROOT / "cache_g2" / f"{ds}_seed{seed}.json"
        )
        cached = json.loads(cp.read_text(encoding="utf-8"))
        g2_val_sgs = cached["val_subgraphs"]
        g2_test_sgs = cached["test_subgraphs"]

    # 2. TEST scores -> te_A, cand_g2, prefiltered events
    te_sc32 = load_chunked_scores(rdir / "eval/test_scores")
    te_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
    peak_a_te = np.full(num_nodes, -np.inf, dtype=np.float64)
    cand_g2_nodes = np.zeros(num_nodes, dtype=bool)
    pf_idx_parts, pf_b_parts, pf_au_parts, pf_av_parts = [], [], [], []
    for ch in te_mf["chunks"]:
        c0, c1 = int(ch["start"]), int(ch["end"])
        sc64_c = te_sc32[c0:c1].astype(np.float64, copy=False)
        su, dv = te_src[c0:c1], te_dst[c0:c1]
        gu, gv = gamma_lut[su], gamma_lut[dv]
        pos = sc64_c > 0.0
        au_c = np.where(pos, sc64_c * gu, sc64_c)
        av_c = np.where(pos, sc64_c * gv, sc64_c)
        be_c = np.where(pos, sc64_c * np.sqrt(gu * gv), sc64_c)
        np.maximum.at(peak_a_te, su, au_c)
        np.maximum.at(peak_a_te, dv, av_c)
        m_g2 = be_c > tau_ev_g2
        if np.any(m_g2):
            i_g2 = np.flatnonzero(m_g2)
            su_g2, dv_g2 = su[i_g2], dv[i_g2]
            au_g2, av_g2 = au_c[i_g2], av_c[i_g2]
            cand_g2_nodes[su_g2[au_g2 > tau_ev_g2]] = True
            cand_g2_nodes[dv_g2[av_g2 > tau_ev_g2]] = True
        pm = be_c > q_val_g2
        if np.any(pm):
            pi = np.flatnonzero(pm)
            pf_idx_parts.append(pi + c0)
            pf_b_parts.append(be_c[pi].copy())
            pf_au_parts.append(au_c[pi].copy())
            pf_av_parts.append(av_c[pi].copy())

    te_A = peak_a_te[te_active]
    cand_g2_mask = cand_g2_nodes[te_active]
    del peak_a_te, cand_g2_nodes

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

    # 3. 6C calibration & D_A / W_half
    val_comp_peak = float(max(g["max_active_node_score"] for g in g2_val_sgs)) if g2_val_sgs else None
    tau_high_h0 = 1.05 * max(val_comp_peak if val_comp_peak is not None else 0.0, val_win1h_top2_h0)
    ab_cal = calibrate_val_A_and_B(
        val_t=val_t, val_b=val_b, val_au=val_au, val_av=val_av,
        tau_ev=tau_ev_g2, tau_high_h0=tau_high_h0, val_qual_subgraphs=g2_val_sgs,
    )
    # Sanity parity check for anchored helper on full VAL
    ab_cal_chk = calibrate_val_A_and_B_anchored(
        val_t=val_t, val_b=val_b, val_au=val_au, val_av=val_av,
        tau_ev=tau_ev_g2, tau_high_h0=tau_high_h0, val_qual_subgraphs=g2_val_sgs,
        val_t_min=data["val_t_min"],
    )
    assert abs(ab_cal["A"]["tau"] - ab_cal_chk["A"]["tau"]) < 1e-12
    assert (ab_cal["T"]["R3"]["fallback_h0"] == ab_cal_chk["T"]["R3"]["fallback_h0"])
    if not ab_cal["T"]["R3"]["fallback_h0"]:
        assert abs(ab_cal["T"]["R3"]["tau"] - ab_cal_chk["T"]["R3"]["tau"]) < 1e-12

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

    te_dw = run_joint_D_and_W6c_stream(
        ev_indices=te_pf_idx,
        src=te_src[te_pf_idx], dst=te_dst[te_pf_idx], rel=te_rel[te_pf_idx], t_ns=te_t[te_pf_idx],
        b_e=te_pf_b, a_u=te_pf_au, a_v=te_pf_av,
        node_tids=node_tids, tau_ev=tau_ev_g2, q_val=q_val_g2,
        tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        run_d=True, w_variant_configs={"W_half": (tau_acc_ent_run, h_whalf)},
    )
    te_D_ts = dict(te_dw["D_A"]["first_ts"])
    te_W_half_ts = dict(te_dw["W"]["variants"]["W_half"]["first_ts"]) if not sparse_val else {}
    te_C_ts, _, _ = comp_alerts_from_subgraphs(g2_test_sgs, "R3", t_floor_tau)
    te_S_ts, _, _ = merge_alert_channels([("comp", te_C_ts, None), ("D_A", te_D_ts, None)])
    te_H_ts, _, _ = merge_alert_channels([("S", te_S_ts, None), ("W_half", te_W_half_ts, None)])

    # 4. Calibrate Signal A -> exact W_set, G_set
    cal_A = calibrate_channel_floor_safe(
        x_val=val_A, t_val=val_types, w_val=val_w,
        x_test=te_A, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
    )
    cal_A_fl = calibrate_channel_floor_safe(
        x_val=val_A, t_val=val_types, w_val=val_w,
        x_test=te_A, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.25,
    )
    val_F = 0.5 * cal_A["zv_valid"] + 0.5 * cal_B["zv_valid"]
    te_F = 0.5 * cal_A["zt_fusion"] + 0.5 * cal_B["zt_fusion"]
    tok_F = cal_A["t_ok"] & cal_B["t_ok"]

    val_H_mask = _to_active_mask(set(val_H_ts.keys()), val_active)
    val_H_idx = np.flatnonzero(val_H_mask)
    thr_valH_F = float(np.max(val_F[val_H_idx])) if val_H_idx.size >= 1 else None

    C_set = set(te_C_ts.keys())
    D_set = set(te_D_ts.keys())
    S_set = C_set | D_set
    W_half_set = set(te_W_half_ts.keys())
    if (not S_set) or (thr_valH_F is None):
        W_set = set(W_half_set)
    else:
        W_set = {
            w for w in W_half_set
            if tok_F[te_nid_to_pos[w]] and te_F[te_nid_to_pos[w]] > thr_valH_F
        }

    val_cand_g2_mask = _to_active_mask(val_self_set, val_active)
    n_val_cand_g2 = int(val_cand_g2_mask.sum())
    if n_val_cand_g2 > 0:
        thr_g2_val_max = float(np.max(val_A[val_cand_g2_mask]))
    else:
        thr_g2_val_max = tau_high_a

    supp_g2_mask = cand_g2_mask & (te_A > thr_g2_val_max)
    G_set = set(te_active[supp_g2_mask].tolist())

    # 5. Component peaks, R4_top2, coreAbs, coreRel
    te_A_map = {int(n): float(v) for n, v in zip(te_active.tolist(), te_A.tolist())}
    val_comp_recs = extract_component_node_peaks(
        g2_val_sgs, val_src, val_dst, val_t, val_sc32, gamma_lut, tau_ev_g2
    )
    test_comp_recs_all = extract_component_node_peaks(
        g2_test_sgs, te_src, te_dst, te_t, te_sc32, gamma_lut, tau_ev_g2, fallback_A_by_nid=te_A_map
    )
    test_comp_recs_pass = [rec for rec in test_comp_recs_all if rec["R3"] > t_floor_tau]
    assert (set().union(*(set(r["d"].keys()) for r in test_comp_recs_pass)) if test_comp_recs_pass else set()) == C_set

    r4_thrs = compute_val_r4_top2_thresholds(val_comp_recs, data["val_t_min"], ab_cal, tau_high_h0)
    abs_core_floor = max(tau_ev_g2, 0.5 * tau_high_a)
    r4_max_cut = None if math.isnan(r4_thrs["R4_val_comp_max"]) else r4_thrs["R4_val_comp_max"]
    r4_top2_cut = r4_thrs["R4_top2_floor"]

    C_r4m_rel, _ = prune_components_custom(
        test_comp_recs_pass, mode="R4", cut=r4_max_cut, core_rule="rel", abs_floor=abs_core_floor
    )
    C_p_nids, C_p_ts = prune_components_custom(
        test_comp_recs_pass, mode="R4", cut=r4_top2_cut, core_rule="abs", abs_floor=abs_core_floor
    )

    # Track surviving C_p components (R3>t_floor & R4>r4_top2_cut & >=1 coreAbs node) for pure-benign/mixed breakdown
    c_p_surviving_comps: list[dict[str, Any]] = []
    for rec in test_comp_recs_pass:
        if rec["R4"] <= r4_top2_cut:
            continue
        sel_nodes = [int(v) for v, val in rec["d"].items() if val > abs_core_floor]
        if sel_nodes:
            c_p_surviving_comps.append({
                "comp_id": rec["comp_id"],
                "R4": rec["R4"],
                "kept_keys": [nid_to_key[v] for v in sel_nodes],
                "all_keys": [nid_to_key[int(v)] for v in rec["d"].keys()],
            })

    # 6. Weak residual L(v) on VAL & TEST (with causal peak history for Phase 2!)
    val_res_stream = run_w_residual_stream(
        ev_indices=val_pf_idx,
        src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], t_ns=val_t[val_pf_idx],
        b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
        node_tids=node_tids, q_val=q_val_g2,
    )
    val_residual = val_res_stream["entity_L_peak"]
    val_L_max = max(val_residual.values(), default=None)

    te_res_stream = run_w_residual_stream_causal_history(
        ev_indices=te_pf_idx,
        src=te_src[te_pf_idx], dst=te_dst[te_pf_idx], t_ns=te_t[te_pf_idx],
        b_e=te_pf_b, a_u=te_pf_au, a_v=te_pf_av,
        node_tids=node_tids, q_val=q_val_g2,
        val_L_max=val_L_max, tau_high_a=tau_high_a,
    )
    test_residual = te_res_stream["entity_L_peak"]
    W_p_nids = (
        set(W_set)
        if val_L_max is None
        else {w for w in W_set if (test_residual.get(w, 0.0) > val_L_max) or (te_A_map[w] > tau_high_a)}
    )

    # 7. Tail scores -> G_p, Q, P
    ua_vec, ab_vec = tail_score_vectorized(val_A, val_B, te_A, te_B)
    log100 = math.log(100.0)
    G_p_nids = {w for w in G_set if float(ab_vec[te_nid_to_pos[w]]) >= log100}
    D_p_nids = set(D_set)

    # Exact Q = joint_agree = C_r4m_rel | D_set | {v in W_set|G_set : J(v) >= ln(100)}
    Q_nids = C_r4m_rel | D_set | {w for w in (W_set | G_set) if float(ab_vec[te_nid_to_pos[w]]) >= log100}
    P_nids = C_p_nids | D_p_nids | W_p_nids | G_p_nids

    # 8. Continuous ranking arrays (EXACT 9A/9C formula + m.rank_variants!)
    L_vec = np.zeros(eval_universe, dtype=np.float64)
    for nid, lval in test_residual.items():
        pos_n = te_nid_to_pos.get(nid)
        if pos_n is not None:
            L_vec[pos_n] = float(lval)

    comp_R4_vec = np.zeros(eval_universe, dtype=np.float64)
    comp_R4log_vec = np.zeros(eval_universe, dtype=np.float64)
    comp_R4_core_ratio = np.zeros(eval_universe, dtype=np.float64)
    denom_r4 = max(r4_top2_cut, 1e-6)
    for rec in test_comp_recs_all:
        d_map = rec["d"]
        if not d_map:
            continue
        pk_g = max(d_map.values())
        r4_v = float(rec["R4"])
        r4l_v = float(rec["R4_log"])
        for nid, dv in d_map.items():
            pos_n = te_nid_to_pos.get(nid)
            if pos_n is not None:
                if r4_v > comp_R4_vec[pos_n]:
                    comp_R4_vec[pos_n] = r4_v
                if r4l_v > comp_R4log_vec[pos_n]:
                    comp_R4log_vec[pos_n] = r4l_v
                cr = (r4_v / denom_r4) * (dv / pk_g if pk_g > 0 else 1.0)
                if cr > comp_R4_core_ratio[pos_n]:
                    comp_R4_core_ratio[pos_n] = cr

    val_A_max_all = float(np.max(val_A))
    l_scale = float(val_L_max) if (val_L_max is not None and val_L_max > 1e-9) else 1.0
    l_ratio = (L_vec / l_scale) if (val_L_max is not None and val_L_max > 1e-9) else np.zeros_like(L_vec)
    u_A_ext = ua_vec + np.log1p(np.maximum(0.0, te_A - val_A_max_all) / max(tau_ev_g2, 1e-6))
    log_core = np.log1p(comp_R4_core_ratio)
    log_activity = np.log1p(l_ratio)

    rank_vecs: dict[str, np.ndarray] = {"A": te_A}
    for rname, rvec in m.rank_variants(u_A_ext, ab_vec, log_core, log_activity):
        rank_vecs[rname] = rvec
    # Bit-exact parity check vs Stage 9A formula for R
    mstc_9a_rank_ref = u_A_ext + 0.5 * ab_vec + 2.0 * log_core + log_activity
    assert np.allclose(rank_vecs["R"], mstc_9a_rank_ref, atol=1e-12)

    all_score_vecs: dict[str, np.ndarray] = {
        **rank_vecs,
        "J": ab_vec,
        "L": L_vec,
        "comp_R4": comp_R4_vec,
        "comp_R4_log": comp_R4log_vec,
    }

    # 9. Build canonical-key small-pool structures & run `m.policies()` BEFORE touching any GT!
    channels_keys = {
        "C": sorted(nid_to_key[n] for n in C_p_nids),
        "D": sorted(nid_to_key[n] for n in D_p_nids),
        "W": sorted(nid_to_key[n] for n in W_p_nids),
        "G": sorted(nid_to_key[n] for n in G_p_nids),
    }
    q_keys = sorted(nid_to_key[n] for n in Q_nids)
    union_nids = sorted(P_nids | Q_nids)

    pool_A: dict[str, float] = {}
    pool_J: dict[str, float] = {}
    pool_scores: dict[str, dict[str, float]] = {sn: {} for sn in SMALL_POOL_SCORE_NAMES}
    for nid in union_nids:
        k = nid_to_key[nid]
        pos_n = te_nid_to_pos[nid]
        pool_A[k] = float(te_A[pos_n])
        pool_J[k] = float(ab_vec[pos_n])
        for sn in SMALL_POOL_SCORE_NAMES:
            pool_scores[sn][k] = float(all_score_vecs[sn][pos_n])

    policy_preds = m.policies(channels_keys, pool_A, pool_J, tau_high_a)
    assert policy_preds["P"] == {nid_to_key[n] for n in P_nids}

    pred_payload = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "configs": {
            "tau_ev_e0": round(tau_ev_e0, 8),
            "tau_ev_g2": round(tau_ev_g2, 8),
            "tau_ev_source": g2_info["tau_ev_source"],
            "q_val_g2": round(q_val_g2, 8),
            "tau_high_h0": round(tau_high_h0, 8),
            "tau_high_a": round(tau_high_a, 8),
            "t_floor_tau": round(t_floor_tau, 8),
            "abs_core_floor": round(abs_core_floor, 8),
            "r4_max_cut": None if r4_max_cut is None else round(r4_max_cut, 8),
            "r4_top2_cut": round(r4_top2_cut, 8),
            "val_L_max": None if val_L_max is None else round(val_L_max, 8),
            "val_A_max_all": round(val_A_max_all, 8),
            "thr_valH_F": None if thr_valH_F is None else round(thr_valH_F, 8),
            "thr_g2_val_max": round(thr_g2_val_max, 8),
            "n_val_active": int(val_active.size),
            "n_val_cand_g2": n_val_cand_g2,
            "n_val_comp": len(val_comp_recs),
        },
        "channels": channels_keys,
        "q_keys": q_keys,
        "c_p_surviving_comps": c_p_surviving_comps,
        "policies": {pname: sorted(pkeys) for pname, pkeys in policy_preds.items()},
        "pool_A": pool_A,
        "pool_J": pool_J,
        "pool_scores": pool_scores,
    }
    # Persist predictions & configs BEFORE reading any test ground truth!
    _atomic_write_json(PREDS_P1_DIR / f"{ds}_S{seed}.json", pred_payload)

    extra_state: dict[str, Any] = {
        "pred_payload": pred_payload,
        "rank_vecs": rank_vecs,
        "P_nids": P_nids,
        "C_p_nids": C_p_nids,
        "D_p_nids": D_p_nids,
        "W_p_nids": W_p_nids,
        "G_p_nids": G_p_nids,
    }
    if keep_val_arrays:
        extra_state.update({
            "val_sc32": val_sc32,
            "val_au": val_au,
            "val_av": val_av,
            "val_b": val_b,
            "val_A": val_A,
            "val_A_sorted": np.sort(val_A.astype(np.float64, copy=False)),
            "te_sc32": te_sc32,
            "cal_A": cal_A,
            "cal_A_fl": cal_A_fl,
            "val_S_ts": val_S_ts,
            "val_H_ts": val_H_ts,
            "te_S_ts": te_S_ts,
            "te_H_ts": te_H_ts,
            "te_D_ts": te_D_ts,
            "te_W_half_ts": te_W_half_ts,
            "C_p_ts": C_p_ts,
            "test_comp_recs_all": test_comp_recs_all,
            "te_res_stream": te_res_stream,
            "tau_ev_g2": tau_ev_g2,
            "tau_high_a": tau_high_a,
            "r4_top2_cut": r4_top2_cut,
            "val_L_max": val_L_max,
            "val_A_max_all": val_A_max_all,
            "thr_g2_val_max": thr_g2_val_max,
            "k_val": k_val,
        })
    else:
        del val_sc32, val_sc64, val_pos, val_au, val_av, val_b, te_sc32
        del te_pf_idx, te_pf_b, te_pf_au, te_pf_av
    return extra_state


# ---------------------------------------------------------------------------
# Phase 1: Test Evaluation (Reads Test GT Strictly AFTER Prediction Persistence)
# ---------------------------------------------------------------------------

def evaluate_cell_phase1(
    ds: str,
    seed: int,
    data: dict[str, Any],
    base_state: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Read test ground truth AFTER predictions were persisted; run `m.small_cell`,
    compute FP<=9/15/20/25 hits, delta vs dual_keep_W, C_p pure-benign/mixed split,
    CLEARSCOPE_E5 G_p-unique distributions, and full-universe 7-score ADP/AP ablation.
    """
    t0 = perf_counter()
    pred_payload = base_state["pred_payload"]
    rank_vecs = base_state["rank_vecs"]
    te_active = data["te_active"]
    nid_to_key = data["nid_to_key"]

    truth = load_dataset_truth(ds, manifest)
    eval_universe = truth["eval_universe"]
    assert eval_universe == pred_payload["eval_universe"]

    # Map te_active order -> canonical truth order for full-universe ADP/AP
    canon_perm = np.searchsorted(te_active, truth["nids"])
    assert np.array_equal(te_active[canon_perm], truth["nids"])

    # Canonical string keys for GT & scenarios
    gt_keys = {nid_to_key[int(n)] for n, is_gt in zip(truth["nids"].tolist(), truth["gt_mask"].tolist()) if is_gt}
    assert len(gt_keys) == truth["n_gt_active"]
    scen_keys_map: dict[str, set[str]] = {}
    for sn in truth["scen_names"]:
        scen_keys_map[sn] = {
            nid_to_key[int(truth["nids"][truth["uuid_to_pos"][u]])]
            for u in truth["scen_uuids"][sn]
        }
    scen_list_keys = [scen_keys_map[sn] for sn in truth["scen_names"]]

    target_key: str | None = None
    if ds == "CLEARSCOPE_E3":
        target_key = nid_to_key[CLEARSCOPE_E3_TARGET_NID]
        assert target_key in gt_keys, f"Target {target_key} not in CLEARSCOPE_E3 GT!"

    channels = pred_payload["channels"]
    q_keys = pred_payload["q_keys"]
    pool_A = pred_payload["pool_A"]
    pool_J = pred_payload["pool_J"]
    pool_scores = pred_payload["pool_scores"]
    tau_high_a = float(pred_payload["configs"]["tau_high_a"])

    # 1. `m.small_cell` (15-way source breakdown, actual policies, frontiers on P/Q/union, target audit, Top9 budget)
    sc_out = m.small_cell(
        channels=channels,
        q=q_keys,
        A=pool_A,
        J=pool_J,
        tau_high_A=tau_high_a,
        scores=pool_scores,
        gt=gt_keys,
        n=eval_universe,
        scenes=scen_list_keys,
        target=target_key,
    )

    # Augment `actual` with FP<=9/15/20/25 hits, saved_FP vs P, and delta vs dual_keep_W (+ source attribution)
    p_set = set(pred_payload["policies"]["P"])
    dualw_set = set(pred_payload["policies"]["dual_keep_W"])
    c_set = set(channels["C"])
    d_set = set(channels["D"])
    w_set = set(channels["W"])
    g_set = set(channels["G"])

    def _chan_label(k: str) -> str:
        lbl = ""
        if k in c_set:
            lbl += "C"
        if k in d_set:
            lbl += "D"
        if k in w_set:
            lbl += "W"
        if k in g_set:
            lbl += "G"
        return lbl or "NONE"

    p_fp = int(sc_out["actual"]["P"]["fp"])
    actual_ext: dict[str, Any] = {}
    for pname, row in sc_out["actual"].items():
        tp, fp = int(row["tp"]), int(row["fp"])
        pset_cur = set(q_keys) if pname == "Q" else set(pred_payload["policies"][pname])
        add_vs_dw = pset_cur - dualw_set
        rem_vs_dw = dualw_set - pset_cur
        add_tp_src: dict[str, int] = {}
        add_fp_src: dict[str, int] = {}
        for k in add_vs_dw:
            cl = _chan_label(k)
            if k in gt_keys:
                add_tp_src[cl] = add_tp_src.get(cl, 0) + 1
            else:
                add_fp_src[cl] = add_fp_src.get(cl, 0) + 1
        actual_ext[pname] = {
            **row,
            "scenes_total": len(scen_list_keys),
            "saved_fp_vs_P": p_fp - fp,
            "add_tp_vs_dual_keep_W": len(add_vs_dw & gt_keys),
            "add_fp_vs_dual_keep_W": len(add_vs_dw - gt_keys),
            "rem_tp_vs_dual_keep_W": len(rem_vs_dw & gt_keys),
            "rem_fp_vs_dual_keep_W": len(rem_vs_dw - gt_keys),
            "add_tp_src_vs_dual_keep_W": add_tp_src,
            "add_fp_src_vs_dual_keep_W": add_fp_src,
            "fp9_hit": int(tp > 0 and fp <= 9),
            "fp15_hit": int(tp > 0 and fp <= 15),
            "fp20_hit": int(tp > 0 and fp <= 20),
            "fp25_hit": int(tp > 0 and fp <= 25),
        }

    # 2. Per-channel leave-one-out + C_p pure-benign vs mixed component breakdown
    ch_sets = {"C": c_set, "D": d_set, "W": w_set, "G": g_set}
    source_loo: dict[str, dict[str, int]] = {}
    for sn in ("C", "D", "W", "G"):
        others = set().union(*(ch_sets[k] for k in ("C", "D", "W", "G") if k != sn))
        uniq = ch_sets[sn] - others
        source_loo[sn] = {
            "tot_tp": len(ch_sets[sn] & gt_keys),
            "tot_fp": len(ch_sets[sn] - gt_keys),
            "uniq_tp": len(uniq & gt_keys),
            "uniq_fp": len(uniq - gt_keys),
        }

    c_mixed_keys: set[str] = set()
    n_comp_pure = 0
    n_comp_mixed = 0
    for comp in pred_payload["c_p_surviving_comps"]:
        ak = set(comp["all_keys"])
        kk = set(comp["kept_keys"])
        if ak & gt_keys:
            n_comp_mixed += 1
            c_mixed_keys |= kk
        else:
            n_comp_pure += 1
    c_fp_all = c_set - gt_keys
    c_uniq_fp = (c_set - (d_set | w_set | g_set)) - gt_keys
    c_p_breakdown = {
        "n_comp_surv": len(pred_payload["c_p_surviving_comps"]),
        "n_comp_pure_benign": n_comp_pure,
        "n_comp_mixed": n_comp_mixed,
        "C_fp_pure_benign": len(c_fp_all - c_mixed_keys),
        "C_fp_mixed_nongt": len(c_fp_all & c_mixed_keys),
        "C_uniq_fp_pure_benign": len(c_uniq_fp - c_mixed_keys),
        "C_uniq_fp_mixed_nongt": len(c_uniq_fp & c_mixed_keys),
    }

    # C_p ∩ G_p shared FP (both total C∩G including CDG/CWG/CDWG AND exact CG-only)
    cg_shared = c_set & g_set
    cg_shared_tp = len(cg_shared & gt_keys)
    cg_shared_fp = len(cg_shared - gt_keys)
    cg_exact_tp = int(sc_out["source"]["CG"]["tp"])
    cg_exact_fp = int(sc_out["source"]["CG"]["fp"])

    # G_p-unique A/tau_high_A & J distributions (especially crucial for CLEARSCOPE_E5)
    g_uniq = g_set - (c_set | d_set | w_set)
    g_uniq_tp_keys = sorted(g_uniq & gt_keys)
    g_uniq_fp_keys = sorted(g_uniq - gt_keys)
    g_uniq_diag = {
        "n_tp": len(g_uniq_tp_keys),
        "n_fp": len(g_uniq_fp_keys),
        "tp_A_over_tau": [round(pool_A[k] / tau_high_a, 6) for k in g_uniq_tp_keys] if tau_high_a > 0 else [],
        "tp_J": [round(pool_J[k], 6) for k in g_uniq_tp_keys],
        "fp_A_over_tau": [round(pool_A[k] / tau_high_a, 6) for k in g_uniq_fp_keys] if tau_high_a > 0 else [],
        "fp_J": [round(pool_J[k], 6) for k in g_uniq_fp_keys],
        "tp_A_over_tau_summary": _quantiles_dict([pool_A[k] / tau_high_a for k in g_uniq_tp_keys] if tau_high_a > 0 else []),
        "tp_J_summary": _quantiles_dict([pool_J[k] for k in g_uniq_tp_keys]),
        "fp_A_over_tau_summary": _quantiles_dict([pool_A[k] / tau_high_a for k in g_uniq_fp_keys] if tau_high_a > 0 else []),
        "fp_J_summary": _quantiles_dict([pool_J[k] for k in g_uniq_fp_keys]),
    }

    # 3. Full-universe ADP, tie-safe ADP, AP ablation for 7 scores (A + 6 rank_variants)
    adp_ablation: dict[str, dict[str, Any]] = {}
    for sname in RANK_ABLATION_NAMES:
        s_canon = rank_vecs[sname][canon_perm]
        adp_m = compute_pidsmaker_adp_exact(
            s_canon, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
        adp_ablation[sname] = {
            "dataset": ds,
            "seed": seed,
            "score_name": sname,
            "eval_universe": eval_universe,
            "n_gt_active": truth["n_gt_active"],
            "n_scenarios": truth["n_scenarios"],
            **adp_m,
        }

    # Serialize frontier keys cleanly as strings for JSON
    frontier_json: dict[str, Any] = {}
    for sname, pmap in sc_out["frontier"].items():
        frontier_json[sname] = {}
        for pool_name, fobj in pmap.items():
            frontier_json[sname][pool_name] = {
                "old_tp": int(fobj["old_tp"]),
                "min_fp_keep_pct": {str(r): v for r, v in fobj["min_fp_keep_pct"].items()},
                "max_tp": {str(b): v for b, v in fobj["max_tp"].items()},
                "max_mcc": {str(b): v for b, v in fobj["max_mcc"].items()},
            }

    eval_out = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "n_gt_active": truth["n_gt_active"],
        "n_scenarios_total": truth["n_scenarios"],
        "target_key": target_key,
        "source": sc_out["source"],
        "source_loo": source_loo,
        "c_p_breakdown": c_p_breakdown,
        "cg_overlap": {
            "cg_shared_tp": cg_shared_tp,
            "cg_shared_fp": cg_shared_fp,
            "cg_exact_tp": cg_exact_tp,
            "cg_exact_fp": cg_exact_fp,
        },
        "g_uniq_diag": g_uniq_diag,
        "actual": actual_ext,
        "frontier": frontier_json,
        "target": sc_out["target"],
        "budget_only": sc_out["budget_only"],
        "adp_ablation": adp_ablation,
        "eval_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(EVAL_P1_DIR / f"{ds}_S{seed}.json", eval_out)
    return eval_out


# ---------------------------------------------------------------------------
# Phase 2: Causal 900s Closed-Window Streaming Engine (Used on Both HELD Folds & TEST)
# ---------------------------------------------------------------------------

def run_causal_900s_streaming_9d(
    *,
    num_nodes: int,
    node_types: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    gamma_lut: np.ndarray,
    ev_scores: np.ndarray,
    win_B: dict[str, Any],
    tau_ev_g2: float,
    tau_high_a: float,
    s_first_ts: dict[int, int],
    h_first_ts: dict[int, int],
    d_first_ts: dict[int, int],
    w_half_first_ts: dict[int, int],
    c_p_first_ts: dict[int, int],
    comp_recs_all: list[dict[str, Any]],
    res_safe_first_ts: dict[int, int],
    entity_L_history: dict[int, list[tuple[int, float]]],
    lut_A: dict[str, Any],
    lut_B: dict[str, Any],
    val_has_h: bool,
    thr_stream_valH_F: float,
    thr_g2_val_max: float,
    val_A_sorted: np.ndarray,
    val_B_sorted: np.ndarray,
    val_A_max_all: float,
    r4_top2_cut: float,
    val_L_max: float | None,
    nid_to_key: list[str],
    run_policies: bool = True,
    calibrated_cuts: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Strict 900s closed-window causal progression:
      - Reproduces Stage 9A `stream_P` (`stream_R4_top2_coreAbs_W_resSafe_G_agree`) bit-for-bit!
      - Evaluates causal `R(v, t_close)` and `R_core05(v, t_close)` strictly from events/settled components
        at or before `t_close`.
      - When `run_policies=True`, invokes `m.policies()` window-by-window on currently visible causal
        evidence and irreversibly records first closed-window emission timestamp per node.
      - When `calibrated_cuts` is provided (`{rule_name: (score_name, tau)}`), applies strict `score(v,t) > tau`
        (fallback to `P` when `tau is None`) window-by-window irreversibly.
    """
    ev_starts = win_B["ev_starts"]
    ev_ends = win_B["ev_ends"]
    win_close_ts = win_B["win_close_ts"]
    win_ptr = win_B["win_ptr"]
    wn_all = win_B["wn_all"]
    js_all = win_B["js_all"]
    n_win = int(win_B["n_windows"])

    s_items = sorted(s_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    h_items = sorted(h_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    w_items = sorted(w_half_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    d_items = sorted(d_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    c_items = sorted(
        [(n, ts) for n, ts in c_p_first_ts.items() if ts >= 0],
        key=lambda kv: (kv[1], kv[0]),
    )
    c_eof_nodes = [n for n, ts in c_p_first_ts.items() if ts < 0]

    # Sort all components by causal settle_ts (negative settle_ts = EOF flush)
    comp_timed = sorted(
        [rec for rec in comp_recs_all if int(rec["settle_ts"]) >= 0],
        key=lambda r: (int(r["settle_ts"]), int(r["comp_id"])),
    )
    comp_eof = [rec for rec in comp_recs_all if int(rec["settle_ts"]) < 0]

    # Flatten monotonic L peak updates across nodes sorted by timestamp for O(1) causal advance
    l_updates: list[tuple[int, int, float]] = []
    for wnid, hist in entity_L_history.items():
        for ts_l, lv in hist:
            l_updates.append((ts_l, wnid, lv))
    l_updates.sort(key=lambda x: x[0])

    s_ptr = h_ptr = w_ptr = d_ptr = c_ptr = comp_ptr = l_ptr = 0
    n_s, n_h, n_w, n_d, n_c = len(s_items), len(h_items), len(w_items), len(d_items), len(c_items)
    n_comp, n_lu = len(comp_timed), len(l_updates)

    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    peak_b = np.full(num_nodes, -1.0, dtype=np.float64)
    w_pref = np.zeros(num_nodes, dtype=np.int32)
    cand_g2_pref = np.zeros(num_nodes, dtype=bool)
    causal_r4_core: dict[int, float] = {}
    causal_L: dict[int, float] = {}

    in_s_pref: set[int] = set()
    in_h_pref: set[int] = set()
    in_w_pref: set[int] = set()

    emit_W_gated: dict[int, int] = {}
    emit_g2_tail_agree: dict[int, int] = {}
    emit_W_resSafe_closed: dict[int, int] = {}

    c_pref: set[int] = set()
    d_pref: set[int] = set()
    w_res_pref: set[int] = set()
    g_pref: set[int] = set()

    emit_policies_closed: dict[str, dict[int, int]] = {pn: {} for pn in POLICY_NAMES} if run_policies else {}
    emit_calib_closed: dict[str, dict[int, int]] = {cn: {} for cn in calibrated_cuts} if calibrated_cuts else {}

    m_val = float(val_A_sorted.size + 1)
    log100 = math.log(100.0)
    denom_r4 = max(r4_top2_cut, 1e-6)
    denom_a = max(tau_ev_g2, 1e-6)
    has_l_scale = (val_L_max is not None and val_L_max > 1e-9)
    l_scale = float(val_L_max) if has_l_scale else 1.0

    # Determine if an extra post-EOF flush step is needed (matching run_stage9a.py!)
    all_ts_cands = (
        [ts for _, ts in s_items]
        + [ts for _, ts in h_items]
        + [ts for _, ts in w_items]
        + [ts for _, ts in d_items]
        + [ts for _, ts in c_items]
        + [int(r["settle_ts"]) for r in comp_timed]
        + [-1]
    )
    max_sh_ts = max(all_ts_cands)
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close or c_eof_nodes or comp_eof:
        steps.append(-1)

    for step_idx in steps:
        is_eof = (step_idx < 0)
        if not is_eof:
            s0, s1 = int(ev_starts[step_idx]), int(ev_ends[step_idx])
            t_close = int(win_close_ts[step_idx])
            p0, p1 = int(win_ptr[step_idx]), int(win_ptr[step_idx + 1])

            sc_c = ev_scores[s0:s1].astype(np.float64, copy=False)
            su, dv = src[s0:s1], dst[s0:s1]
            gu, gv = gamma_lut[su], gamma_lut[dv]
            pos = sc_c > 0.0
            au_c = np.where(pos, sc_c * gu, sc_c)
            av_c = np.where(pos, sc_c * gv, sc_c)
            be_c = np.where(pos, sc_c * np.sqrt(gu * gv), sc_c)
            np.maximum.at(peak_a, su, au_c)
            np.maximum.at(peak_a, dv, av_c)

            m_g2 = be_c > tau_ev_g2
            new_g2_w = np.empty(0, dtype=np.int64)
            if np.any(m_g2):
                i_g2 = np.flatnonzero(m_g2)
                su_g2, dv_g2 = su[i_g2], dv[i_g2]
                au_g2, av_g2 = au_c[i_g2], av_c[i_g2]
                u_sel = su_g2[au_g2 > tau_ev_g2]
                v_sel = dv_g2[av_g2 > tau_ev_g2]
                if u_sel.size:
                    cand_g2_pref[u_sel] = True
                if v_sel.size:
                    cand_g2_pref[v_sel] = True
                if u_sel.size or v_sel.size:
                    new_g2_w = np.unique(np.concatenate([u_sel, v_sel]))

            wn = wn_all[p0:p1]
            js_w = js_all[p0:p1]
            w_pref[wn] += 1
            np.maximum.at(peak_b, wn, js_w)
            active_in_win_set = set(wn.tolist()) if (in_h_pref or in_w_pref or c_pref or d_pref or w_res_pref or g_pref) else None
        else:
            t_close = max(int(max_sh_ts), last_close)
            wn = np.empty(0, dtype=np.int32)
            new_g2_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None

        # Advance S, H, W_half, D_p, C_p, settled components, and causal L peaks up to t_close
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

        p_changed = False
        while d_ptr < n_d and (is_eof or d_items[d_ptr][1] <= t_close):
            nid = d_items[d_ptr][0]
            if nid not in d_pref:
                d_pref.add(nid)
                p_changed = True
            d_ptr += 1

        while c_ptr < n_c and (is_eof or c_items[c_ptr][1] <= t_close):
            nid = c_items[c_ptr][0]
            if nid not in c_pref:
                c_pref.add(nid)
                p_changed = True
            c_ptr += 1
        if is_eof and c_eof_nodes:
            for nid in c_eof_nodes:
                if nid not in c_pref:
                    c_pref.add(nid)
                    p_changed = True

        score_changed_nodes: set[int] = set()
        while comp_ptr < n_comp and (is_eof or int(comp_timed[comp_ptr]["settle_ts"]) <= t_close):
            rec = comp_timed[comp_ptr]
            d_map = rec["d"]
            if d_map:
                pk_g = max(d_map.values())
                r4_v = float(rec["R4"])
                for nid_c, dv_c in d_map.items():
                    cr = (r4_v / denom_r4) * (dv_c / pk_g if pk_g > 0 else 1.0)
                    if cr > causal_r4_core.get(nid_c, 0.0):
                        causal_r4_core[nid_c] = cr
                        score_changed_nodes.add(nid_c)
            comp_ptr += 1
        if is_eof and comp_eof:
            for rec in comp_eof:
                d_map = rec["d"]
                if d_map:
                    pk_g = max(d_map.values())
                    r4_v = float(rec["R4"])
                    for nid_c, dv_c in d_map.items():
                        cr = (r4_v / denom_r4) * (dv_c / pk_g if pk_g > 0 else 1.0)
                        if cr > causal_r4_core.get(nid_c, 0.0):
                            causal_r4_core[nid_c] = cr
                            score_changed_nodes.add(nid_c)

        while l_ptr < n_lu and (is_eof or l_updates[l_ptr][0] <= t_close):
            _, wnid, lv = l_updates[l_ptr]
            if lv > causal_L.get(wnid, 0.0):
                causal_L[wnid] = lv
                score_changed_nodes.add(wnid)
            l_ptr += 1

        # 1. Exact Stage 9A gated-W emission (`emit_W_gated`)
        if (not in_s_pref) or (not val_has_h):
            for nid, _ in new_w_w:
                if nid not in emit_W_gated:
                    emit_W_gated[nid] = t_close
        else:
            cand_w = {nid for nid, _ in new_w_w}
            if active_in_win_set is not None:
                cand_w |= (in_w_pref & active_in_win_set)
            need_f = [
                n for n in cand_w
                if w_pref[n] >= 1 and np.isfinite(peak_a[n]) and (n not in emit_W_gated)
            ]
            if need_f:
                arr_n = np.array(need_f, dtype=np.int64)
                za = _eval_lut_score(peak_a[arr_n], node_types[arr_n], w_pref[arr_n], lut_A)
                zb = _eval_lut_score(peak_b[arr_n], node_types[arr_n], w_pref[arr_n], lut_B)
                f_sc = 0.5 * za + 0.5 * zb
                for hnid in arr_n[f_sc > thr_stream_valH_F].tolist():
                    if hnid not in emit_W_gated:
                        emit_W_gated[hnid] = t_close

        # Update causal W_resSafe at t_close: both W_gated AND residual-safe condition met by t_close!
        for w_nid, t_wg in emit_W_gated.items():
            if w_nid in w_res_pref:
                continue
            if val_L_max is None:
                w_res_pref.add(w_nid)
                emit_W_resSafe_closed[w_nid] = t_close
                p_changed = True
            else:
                rs_ts = res_safe_first_ts.get(w_nid)
                if rs_ts is not None and (is_eof or rs_ts <= t_close):
                    w_res_pref.add(w_nid)
                    emit_W_resSafe_closed[w_nid] = t_close
                    p_changed = True

        # 2. Exact Stage 9A G_tail_agree (`emit_g2_tail_agree`)
        if wn.size > 0 or new_g2_w.size > 0:
            g2_active_w = wn[cand_g2_pref[wn]]
            if new_g2_w.size > 0:
                g2_check = np.unique(np.concatenate([g2_active_w.astype(np.int64), new_g2_w]))
            else:
                g2_check = g2_active_w.astype(np.int64)
            if g2_check.size > 0:
                a_g2 = peak_a[g2_check]
                pass_a = a_g2 > thr_g2_val_max
                if np.any(pass_a):
                    sub_ids = g2_check[pass_a]
                    sub_a = a_g2[pass_a]
                    sub_b = peak_b[sub_ids]
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, sub_a, side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, sub_b, side="left")) / m_val)
                    ab_s = np.sqrt(ua_s * ub_s)
                    for hnid in sub_ids[ab_s >= log100].tolist():
                        if hnid not in emit_g2_tail_agree:
                            emit_g2_tail_agree[hnid] = t_close
                        if hnid not in g_pref:
                            g_pref.add(hnid)
                            p_changed = True

        # 3. Window-by-window `m.policies()` and calibrated cuts on currently visible causal P(t_close)
        if (run_policies or calibrated_cuts) and (c_pref or d_pref or w_res_pref or g_pref):
            p_cur = c_pref | d_pref | w_res_pref | g_pref
            need_eval = p_changed or (active_in_win_set is not None and not p_cur.isdisjoint(active_in_win_set)) or (not p_cur.isdisjoint(score_changed_nodes))
            if need_eval:
                p_list = sorted(p_cur)
                p_arr = np.asarray(p_list, dtype=np.int64)
                a_p = peak_a[p_arr]
                b_p = peak_b[p_arr]
                # Guard: any node in P has finite peak_a and peak_b >= 0
                ua_p = -np.log((m_val - np.searchsorted(val_A_sorted, a_p, side="left")) / m_val)
                ub_p = -np.log((m_val - np.searchsorted(val_B_sorted, b_p, side="left")) / m_val)
                j_p = np.sqrt(ua_p * ub_p)

                if run_policies:
                    A_t = {nid: float(av) for nid, av in zip(p_list, a_p.tolist())}
                    J_t = {nid: float(jv) for nid, jv in zip(p_list, j_p.tolist())}
                    pol_t = m.policies({"C": c_pref, "D": d_pref, "W": w_res_pref, "G": g_pref}, A_t, J_t, tau_high_a)
                    for pname, pset_t in pol_t.items():
                        em = emit_policies_closed[pname]
                        for nid_p in pset_t:
                            if nid_p not in em:
                                em[nid_p] = t_close

                if calibrated_cuts:
                    u_a_ext_p = ua_p + np.log1p(np.maximum(0.0, a_p - val_A_max_all) / denom_a)
                    lc_p = np.log1p(np.array([causal_r4_core.get(nid, 0.0) for nid in p_list], dtype=np.float64))
                    la_p = np.log1p(
                        np.array([causal_L.get(nid, 0.0) / l_scale if has_l_scale else 0.0 for nid in p_list], dtype=np.float64)
                    )
                    r_base = u_a_ext_p + 0.5 * j_p
                    r_full = r_base + 2.0 * lc_p + la_p
                    r_c05 = r_base + 0.5 * lc_p + la_p
                    sc_map = {
                        "R": {nid: float(v) for nid, v in zip(p_list, r_full.tolist())},
                        "R_core05": {nid: float(v) for nid, v in zip(p_list, r_c05.tolist())},
                    }
                    for cname, (sname, tau) in calibrated_cuts.items():
                        sel_c = m.apply_cut(p_cur, sc_map[sname], tau)
                        em_c = emit_calib_closed[cname]
                        for nid_c in sel_c:
                            if nid_c not in em_c:
                                em_c[nid_c] = t_close

    # Exact Stage 9A timestamp assembly for stream_P reconciliation
    emit_W_resSafe_exact9a: dict[int, int] = {}
    for w_nid, t_wg in emit_W_gated.items():
        if val_L_max is None:
            emit_W_resSafe_exact9a[w_nid] = t_wg
        elif w_nid in res_safe_first_ts:
            emit_W_resSafe_exact9a[w_nid] = max(t_wg, res_safe_first_ts[w_nid])

    stream_P_exact9a = merge_emit_dicts(
        merge_emit_dicts(c_p_first_ts, d_first_ts),
        merge_emit_dicts(emit_W_resSafe_exact9a, emit_g2_tail_agree),
    )

    # Final causal R and R_core05 scores on all nodes in stream_P (used by block_cuts!)
    stream_P_nids = sorted(stream_P_exact9a.keys())
    stream_scores_R: list[tuple[str, float]] = []
    stream_scores_Rc05: list[tuple[str, float]] = []
    if stream_P_nids:
        p_arr = np.asarray(stream_P_nids, dtype=np.int64)
        a_p = peak_a[p_arr]
        b_p = peak_b[p_arr]
        ua_p = -np.log((m_val - np.searchsorted(val_A_sorted, a_p, side="left")) / m_val)
        ub_p = -np.log((m_val - np.searchsorted(val_B_sorted, b_p, side="left")) / m_val)
        j_p = np.sqrt(ua_p * ub_p)
        u_a_ext_p = ua_p + np.log1p(np.maximum(0.0, a_p - val_A_max_all) / denom_a)
        lc_p = np.log1p(np.array([causal_r4_core.get(nid, 0.0) for nid in stream_P_nids], dtype=np.float64))
        la_p = np.log1p(
            np.array([causal_L.get(nid, 0.0) / l_scale if has_l_scale else 0.0 for nid in stream_P_nids], dtype=np.float64)
        )
        r_base = u_a_ext_p + 0.5 * j_p
        r_full = r_base + 2.0 * lc_p + la_p
        r_c05 = r_base + 0.5 * lc_p + la_p
        for nid, rv, rc5v in zip(stream_P_nids, r_full.tolist(), r_c05.tolist()):
            k = nid_to_key[nid]
            stream_scores_R.append((k, float(rv)))
            stream_scores_Rc05.append((k, float(rc5v)))

    return {
        "stream_P_exact9a": stream_P_exact9a,
        "emit_policies_closed": emit_policies_closed,
        "emit_calib_closed": emit_calib_closed,
        "stream_scores_R": stream_scores_R,
        "stream_scores_Rc05": stream_scores_Rc05,
    }


# ---------------------------------------------------------------------------
# Phase 2A: Full Leak-Free 125-Fold Block Cross-Calibration via `m.block_cuts`
# ---------------------------------------------------------------------------

def run_block_cv_for_cell(ds: str, seed: int, data: dict[str, Any], base_state: dict[str, Any]) -> dict[str, Any]:
    """Run FULL out-of-fold refit via `m.block_cuts(hours, replay_fold)` on VAL clock-hour blocks.
    Returns exact `block_cuts` output + per-fold timing + OOF score distributions + log(|fit_A|+1) stats.
    Zero TEST labels or TEST data touched!
    """
    t0 = perf_counter()
    num_nodes = data["num_nodes"]
    node_types = data["node_types"]
    node_tids = data["node_tids"]
    train_tpl_counts = data["train_tpl_counts"]
    gamma_lut = data["gamma_lut"]
    nid_to_key = data["nid_to_key"]
    val_src, val_dst, val_t, val_rel = data["val_src"], data["val_dst"], data["val_t"], data["val_rel"]
    val_sc32 = base_state["val_sc32"]
    val_sc64 = val_sc32.astype(np.float64, copy=False)
    val_au, val_av, val_b = base_state["val_au"], base_state["val_av"], base_state["val_b"]
    val_t_min = data["val_t_min"]
    hours = data["val_hours"]
    n_bins = len(hours)
    h_starts = data["val_hour_ev_starts"]
    h_ends = data["val_hour_ev_ends"]
    hour_B_stats = data["val_hour_B_stats"]
    win_B_val = data["win_B_val"]
    hour_win_indices = data["val_hour_win_indices"]

    # Precompute per-hour Signal-A sufficient stats ONCE per (ds, seed)
    tmp_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    hour_A_stats: list[tuple[np.ndarray, np.ndarray]] = []
    hour_max_attr: list[float | None] = []
    for h in range(n_bins):
        s0, s1 = int(h_starts[h]), int(h_ends[h])
        if s1 <= s0:
            hour_A_stats.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)))
            hour_max_attr.append(None)
            continue
        su, dv = val_src[s0:s1], val_dst[s0:s1]
        au_h, av_h = val_au[s0:s1], val_av[s0:s1]
        np.maximum.at(tmp_a, su, au_h)
        np.maximum.at(tmp_a, dv, av_h)
        un = np.unique(np.concatenate([su, dv]))
        ha = tmp_a[un].copy()
        tmp_a[un] = -np.inf
        hour_A_stats.append((un, ha))
        hour_max_attr.append(float(np.max(ha)))

    # Bit-exact check: per-hour A stats reconstruct full val_A
    chk_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    for un, ha in hour_A_stats:
        if un.size:
            np.maximum.at(chk_a, un, ha)
    assert np.allclose(chk_a[data["val_active"]], base_state["val_A"], atol=1e-12)
    del chk_a

    def _assemble_ABW(hour_ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ta = np.full(num_nodes, -np.inf, dtype=np.float64)
        tb = np.full(num_nodes, -1.0, dtype=np.float64)
        tw = np.zeros(num_nodes, dtype=np.int32)
        n_parts = []
        for h in hour_ids:
            una, ha = hour_A_stats[h]
            if una.size:
                np.maximum.at(ta, una, ha)
                n_parts.append(una)
            unb, hb, hw = hour_B_stats[h]
            if unb.size:
                np.maximum.at(tb, unb, hb)
                tw[unb] += hw
        act = np.unique(np.concatenate(n_parts)) if n_parts else np.empty(0, dtype=np.int64)
        return act, ta[act], tb[act], tw[act]

    def _concat_hour_slices(arr: np.ndarray, hour_ids: tuple[int, ...]) -> np.ndarray:
        # Group contiguous hour runs into minimal slices (at most 2 for fit, 1 for held!)
        if not hour_ids:
            return arr[:0]
        segs = []
        rs = hour_ids[0]
        re = hour_ids[0]
        for h in hour_ids[1:]:
            if h == re + 1:
                re = h
            else:
                segs.append((int(h_starts[rs]), int(h_ends[re])))
                rs = re = h
        segs.append((int(h_starts[rs]), int(h_ends[re])))
        parts = [arr[a:b] for a, b in segs if b > a]
        if not parts:
            return arr[:0]
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts)

    fold_audit: list[dict[str, Any]] = []
    oof_peaks_raw: dict[str, dict[str, float]] = {
        "offline_R": {},
        "offline_R_core05": {},
        "stream_R": {},
        "stream_R_core05": {},
    }

    def replay_fold(fit_ids: tuple[int, ...], held_ids: tuple[int, ...]) -> dict[str, list[tuple[str, float]]]:
        tf0 = perf_counter()
        # 1. Slice raw VAL arrays strictly for fit_ids and held_ids (preserving original timestamps!)
        f_src = _concat_hour_slices(val_src, fit_ids)
        f_dst = _concat_hour_slices(val_dst, fit_ids)
        f_t = _concat_hour_slices(val_t, fit_ids)
        f_rel = _concat_hour_slices(val_rel, fit_ids)
        f_sc32 = _concat_hour_slices(val_sc32, fit_ids)
        f_sc64 = _concat_hour_slices(val_sc64, fit_ids)
        f_au = _concat_hour_slices(val_au, fit_ids)
        f_av = _concat_hour_slices(val_av, fit_ids)
        f_b = _concat_hour_slices(val_b, fit_ids)

        h_src = _concat_hour_slices(val_src, held_ids)
        h_dst = _concat_hour_slices(val_dst, held_ids)
        h_t = _concat_hour_slices(val_t, held_ids)
        h_rel = _concat_hour_slices(val_rel, held_ids)
        h_sc32 = _concat_hour_slices(val_sc32, held_ids)
        h_sc64 = _concat_hour_slices(val_sc64, held_ids)
        h_au = _concat_hour_slices(val_au, held_ids)
        h_av = _concat_hour_slices(val_av, held_ids)
        h_b = _concat_hour_slices(val_b, held_ids)

        empty_ret = {"offline_R": [], "offline_R_core05": [], "stream_R": [], "stream_R_core05": []}
        if f_t.size <= 30 or h_t.size == 0:
            fold_audit.append({"fit_ids": list(fit_ids), "held_ids": list(held_ids), "elapsed_sec": round(perf_counter() - tf0, 3), "empty": True})
            return empty_ret

        # 2. Refit tau_ev (E0 + G2) strictly on fit_ids
        # Compute fit duration across contiguous fit segments (never counting removed held gap)
        fit_hours_span = float(len(fit_ids))
        k_fit = max(1, min(int(f_b.size) - 1, max(30, int(round(fit_hours_span)))))
        tau_ev_e0_fit = float(np.partition(f_b, int(f_b.size) - k_fit)[int(f_b.size) - k_fit])
        p99_fit = float(np.quantile(f_b, 0.99))
        g2_fit = detect_egap_g2(f_b, tau_ev_e0_fit, k_fit, p99_fit)
        tau_ev_g2_fit = float(g2_fit["tau_ev_g2"])
        q_val_fit = min(p99_fit, tau_ev_g2_fit)

        # 3. Full native G11_reset subgraph extraction on fit (original timestamps -> gap >= 2h) & held (fresh!)
        det_fit = make_g11_detector()
        fit_sg_res = det_fit.run_stream(
            src=f_src, dst=f_dst, t_ns=f_t, event_scores=f_sc64,
            node_types=node_types, node_template_ids=node_tids,
            train_tpl_counts=train_tpl_counts,
            tau_ev=tau_ev_g2_fit, tau_high=None,
            batch_size=2048, flush_at_end=True, use_native_degree_tracker=True,
        )
        fit_sgs = fit_sg_res["subgraphs"]

        det_held = make_g11_detector()
        held_sg_res = det_held.run_stream(
            src=h_src, dst=h_dst, t_ns=h_t, event_scores=h_sc64,
            node_types=node_types, node_template_ids=node_tids,
            train_tpl_counts=train_tpl_counts,
            tau_ev=tau_ev_g2_fit, tau_high=None,
            batch_size=2048, flush_at_end=True, use_native_degree_tracker=True,
        )
        held_sgs = held_sg_res["subgraphs"]

        # 4. Refit tau_high_h0, tau_high_a, T3 (t_floor_tau), R4_top2, coreAbs strictly on fit_ids
        fit_h_maxes = sorted((hour_max_attr[h] for h in fit_ids if hour_max_attr[h] is not None), reverse=True)
        val_win1h_top2_fit = float(fit_h_maxes[1]) if len(fit_h_maxes) >= 2 else float(fit_h_maxes[0])
        fit_comp_peak = float(max(g["max_active_node_score"] for g in fit_sgs)) if fit_sgs else None
        tau_high_h0_fit = 1.05 * max(fit_comp_peak if fit_comp_peak is not None else 0.0, val_win1h_top2_fit)

        ab_cal_fit = calibrate_val_A_and_B_anchored(
            val_t=f_t, val_b=f_b, val_au=f_au, val_av=f_av,
            tau_ev=tau_ev_g2_fit, tau_high_h0=tau_high_h0_fit,
            val_qual_subgraphs=fit_sgs, val_t_min=val_t_min,
        )
        tau_high_a_fit = float(ab_cal_fit["A"]["tau"])
        t3_fit_info = ab_cal_fit["T"]["R3"]
        t3_tau_fit = tau_high_h0_fit if t3_fit_info["fallback_h0"] else float(t3_fit_info["tau"])
        t_floor_tau_fit = max(t3_tau_fit, 0.5 * tau_high_a_fit)

        fit_comp_recs = extract_component_node_peaks(
            fit_sgs, f_src, f_dst, f_t, f_sc32, gamma_lut, tau_ev_g2_fit
        )
        r4_thrs_fit = compute_val_r4_top2_thresholds(fit_comp_recs, val_t_min, ab_cal_fit, tau_high_h0_fit)
        r4_top2_cut_fit = r4_thrs_fit["R4_top2_floor"]
        abs_core_floor_fit = max(tau_ev_g2_fit, 0.5 * tau_high_a_fit)

        # 5. Assemble per-hour (A, B, w) sufficient stats for fit & held
        fit_active, fit_A, fit_B, fit_w = _assemble_ABW(fit_ids)
        held_active, held_A, held_B, held_w = _assemble_ABW(held_ids)
        if fit_active.size == 0 or held_active.size == 0:
            fold_audit.append({"fit_ids": list(fit_ids), "held_ids": list(held_ids), "elapsed_sec": round(perf_counter() - tf0, 3), "empty": True})
            return empty_ret

        fit_types = node_types[fit_active]
        held_types = node_types[held_active]
        held_nid_to_pos = {int(n): i for i, n in enumerate(held_active.tolist())}
        held_A_map = {int(n): float(v) for n, v in zip(held_active.tolist(), held_A.tolist())}

        # 6. Refit D_A, W_half, L_max on fit -> evaluate on held
        f_cand_mask = (f_b > tau_ev_g2_fit) & (np.maximum(f_au, f_av) > tau_ev_g2_fit)
        f_cidx = np.flatnonzero(f_cand_mask)
        fit_self_set: set[int] = set()
        if f_cidx.size > 0:
            fit_self_set.update(f_src[f_cidx[f_au[f_cidx] > tau_ev_g2_fit]].tolist())
            fit_self_set.update(f_dst[f_cidx[f_av[f_cidx] > tau_ev_g2_fit]].tolist())
        k_ent_fit = len(fit_self_set)

        f_pf = np.flatnonzero(f_b > q_val_fit)
        fit_dw1 = run_joint_D_and_W6c_stream(
            ev_indices=f_pf,
            src=f_src[f_pf], dst=f_dst[f_pf], rel=f_rel[f_pf], t_ns=f_t[f_pf],
            b_e=f_b[f_pf], a_u=f_au[f_pf], a_v=f_av[f_pf],
            node_tids=node_tids, tau_ev=tau_ev_g2_fit, q_val=q_val_fit,
            tau_high_h0=tau_high_h0_fit, tau_high_a=tau_high_a_fit,
            run_d=True, w_variant_configs=None,
        )
        ent_A_fit = fit_dw1["W"]["entity_A_peak"]
        n_valid_fit = len(ent_A_fit)
        fit_A_desc = np.sort(np.fromiter(ent_A_fit.values(), dtype=np.float64))[::-1] if n_valid_fit > 0 else np.empty(0)
        fit_A_max_w = float(fit_A_desc[0]) if n_valid_fit > 0 else 0.0
        sparse_fit = bool((n_valid_fit < k_ent_fit) or (k_ent_fit == 0))
        h_whalf_fit = max(float(tau_ev_g2_fit), 0.5 * tau_high_a_fit)
        tau_acc_fit = float(fit_A_desc[k_ent_fit - 1]) if not sparse_fit else (fit_A_max_w if n_valid_fit > 0 else float("inf"))

        fit_dw2 = run_joint_D_and_W6c_stream(
            ev_indices=f_pf,
            src=f_src[f_pf], dst=f_dst[f_pf], rel=f_rel[f_pf], t_ns=f_t[f_pf],
            b_e=f_b[f_pf], a_u=f_au[f_pf], a_v=f_av[f_pf],
            node_tids=node_tids, tau_ev=tau_ev_g2_fit, q_val=q_val_fit,
            tau_high_h0=tau_high_h0_fit, tau_high_a=tau_high_a_fit,
            run_d=False, w_variant_configs={"W_half": (tau_acc_fit, h_whalf_fit)},
        )
        fit_comp_tf_ts, _, _ = comp_alerts_from_subgraphs(fit_sgs, "R3", t_floor_tau_fit)
        fit_da_ts = dict(fit_dw1["D_A"]["first_ts"])
        fit_whalf_ts = dict(fit_dw2["W"]["variants"]["W_half"]["first_ts"]) if not sparse_fit else {}
        fit_S_ts, _, _ = merge_alert_channels([("comp", fit_comp_tf_ts, None), ("D_A", fit_da_ts, None)])
        fit_H_ts, _, _ = merge_alert_channels([("S", fit_S_ts, None), ("W_half", fit_whalf_ts, None)])

        fit_res = run_w_residual_stream(
            ev_indices=f_pf,
            src=f_src[f_pf], dst=f_dst[f_pf], t_ns=f_t[f_pf],
            b_e=f_b[f_pf], a_u=f_au[f_pf], a_v=f_av[f_pf],
            node_tids=node_tids, q_val=q_val_fit,
        )
        fit_L_max = max(fit_res["entity_L_peak"].values(), default=None)

        # Evaluate held D, W_half, L, C_p
        h_pf = np.flatnonzero(h_b > q_val_fit)
        held_dw = run_joint_D_and_W6c_stream(
            ev_indices=h_pf,
            src=h_src[h_pf], dst=h_dst[h_pf], rel=h_rel[h_pf], t_ns=h_t[h_pf],
            b_e=h_b[h_pf], a_u=h_au[h_pf], a_v=h_av[h_pf],
            node_tids=node_tids, tau_ev=tau_ev_g2_fit, q_val=q_val_fit,
            tau_high_h0=tau_high_h0_fit, tau_high_a=tau_high_a_fit,
            run_d=True, w_variant_configs={"W_half": (tau_acc_fit, h_whalf_fit)},
        )
        held_D_ts = dict(held_dw["D_A"]["first_ts"])
        held_W_half_ts = dict(held_dw["W"]["variants"]["W_half"]["first_ts"]) if not sparse_fit else {}
        held_C_ts, _, _ = comp_alerts_from_subgraphs(held_sgs, "R3", t_floor_tau_fit)
        held_S_ts, _, _ = merge_alert_channels([("comp", held_C_ts, None), ("D_A", held_D_ts, None)])
        held_H_ts, _, _ = merge_alert_channels([("S", held_S_ts, None), ("W_half", held_W_half_ts, None)])

        held_res = run_w_residual_stream_causal_history(
            ev_indices=h_pf,
            src=h_src[h_pf], dst=h_dst[h_pf], t_ns=h_t[h_pf],
            b_e=h_b[h_pf], a_u=h_au[h_pf], a_v=h_av[h_pf],
            node_tids=node_tids, q_val=q_val_fit,
            val_L_max=fit_L_max, tau_high_a=tau_high_a_fit,
        )
        held_L_map = held_res["entity_L_peak"]

        # 7. Refit cal_A, cal_B, thr_fitH_F, thr_g2_fit_max, tail_score on fit -> score held
        cal_A_fit = calibrate_channel_floor_safe(
            x_val=fit_A, t_val=fit_types, w_val=fit_w,
            x_test=held_A, t_test=held_types, w_test=held_w, min_n=100, floor_ratio=0.0,
        )
        cal_B_fit = calibrate_channel_floor_safe(
            x_val=fit_B, t_val=fit_types, w_val=fit_w,
            x_test=held_B, t_test=held_types, w_test=held_w, min_n=100, floor_ratio=0.0,
        )
        fit_F = 0.5 * cal_A_fit["zv_valid"] + 0.5 * cal_B_fit["zv_valid"]
        held_F = 0.5 * cal_A_fit["zt_fusion"] + 0.5 * cal_B_fit["zt_fusion"]
        held_tok_F = cal_A_fit["t_ok"] & cal_B_fit["t_ok"]

        fit_H_mask = _to_active_mask(set(fit_H_ts.keys()), fit_active)
        fit_H_idx = np.flatnonzero(fit_H_mask)
        thr_fitH_F = float(np.max(fit_F[fit_H_idx])) if fit_H_idx.size >= 1 else None

        held_C_set = set(held_C_ts.keys())
        held_D_set = set(held_D_ts.keys())
        held_S_set = held_C_set | held_D_set
        held_W_half_set = set(held_W_half_ts.keys())
        if (not held_S_set) or (thr_fitH_F is None):
            held_W_set = set(held_W_half_set)
        else:
            held_W_set = {
                w for w in held_W_half_set
                if held_tok_F[held_nid_to_pos[w]] and held_F[held_nid_to_pos[w]] > thr_fitH_F
            }
        held_W_p = (
            set(held_W_set)
            if fit_L_max is None
            else {w for w in held_W_set if (held_L_map.get(w, 0.0) > fit_L_max) or (held_A_map[w] > tau_high_a_fit)}
        )

        fit_cand_g2_mask = _to_active_mask(fit_self_set, fit_active)
        thr_g2_fit_max = float(np.max(fit_A[fit_cand_g2_mask])) if np.any(fit_cand_g2_mask) else tau_high_a_fit

        h_m_g2 = h_b > tau_ev_g2_fit
        held_cand_g2_set: set[int] = set()
        if np.any(h_m_g2):
            hi_g2 = np.flatnonzero(h_m_g2)
            held_cand_g2_set.update(h_src[hi_g2[h_au[hi_g2] > tau_ev_g2_fit]].tolist())
            held_cand_g2_set.update(h_dst[hi_g2[h_av[hi_g2] > tau_ev_g2_fit]].tolist())

        ua_h, ab_h = tail_score_vectorized(fit_A, fit_B, held_A, held_B)
        log100 = math.log(100.0)
        held_G_p = {
            w for w in held_cand_g2_set
            if held_A_map[w] > thr_g2_fit_max and float(ab_h[held_nid_to_pos[w]]) >= log100
        }

        held_comp_recs_all = extract_component_node_peaks(
            held_sgs, h_src, h_dst, h_t, h_sc32, gamma_lut, tau_ev_g2_fit, fallback_A_by_nid=held_A_map
        )
        held_comp_recs_pass = [rec for rec in held_comp_recs_all if rec["R3"] > t_floor_tau_fit]
        held_C_p, held_C_p_ts = prune_components_custom(
            held_comp_recs_pass, mode="R4", cut=r4_top2_cut_fit, core_rule="abs", abs_floor=abs_core_floor_fit
        )

        # Offline held P candidates + R & R_core05
        held_P_off = held_C_p | held_D_set | held_W_p | held_G_p
        fit_A_max_all = float(np.max(fit_A))
        denom_r4_f = max(r4_top2_cut_fit, 1e-6)
        denom_a_f = max(tau_ev_g2_fit, 1e-6)
        has_l_f = (fit_L_max is not None and fit_L_max > 1e-9)
        l_scale_f = float(fit_L_max) if has_l_f else 1.0

        held_r4_core: dict[int, float] = {}
        for rec in held_comp_recs_all:
            d_map = rec["d"]
            if not d_map:
                continue
            pk_g = max(d_map.values())
            r4_v = float(rec["R4"])
            for nid_c, dv_c in d_map.items():
                cr = (r4_v / denom_r4_f) * (dv_c / pk_g if pk_g > 0 else 1.0)
                if cr > held_r4_core.get(nid_c, 0.0):
                    held_r4_core[nid_c] = cr

        off_R_pairs: list[tuple[str, float]] = []
        off_Rc05_pairs: list[tuple[str, float]] = []
        for nid in sorted(held_P_off):
            pos_n = held_nid_to_pos[nid]
            u_a_ext = float(ua_h[pos_n]) + math.log1p(max(0.0, float(held_A[pos_n]) - fit_A_max_all) / denom_a_f)
            j_v = float(ab_h[pos_n])
            lc_v = math.log1p(held_r4_core.get(nid, 0.0))
            la_v = math.log1p(held_L_map.get(nid, 0.0) / l_scale_f) if has_l_f else 0.0
            rb = u_a_ext + 0.5 * j_v
            rv = rb + 2.0 * lc_v + la_v
            rc5 = rb + 0.5 * lc_v + la_v
            k = nid_to_key[nid]
            off_R_pairs.append((k, rv))
            off_Rc05_pairs.append((k, rc5))

        # 8. Streaming held P candidates + causal R & R_core05 (sharing fold refit!)
        win_B_fit = _slice_win_B_by_hours(win_B_val, hour_win_indices, fit_ids)
        win_B_held = _slice_win_B_by_hours(win_B_val, hour_win_indices, held_ids)
        fit_stream_cal = _advance_split_windows_causal(
            num_nodes=num_nodes, node_types=node_types,
            src=val_src, dst=val_dst, gamma_lut=gamma_lut, ev_scores=val_sc32,
            win_B=win_B_fit, tau_ev_g2=tau_ev_g2_fit,
            s_first_ts=fit_S_ts, h_first_ts=fit_H_ts,
            lut_A=cal_A_fit["lut"], lut_B=cal_B_fit["lut"],
            lut_A_fl=cal_A_fit["lut"], lut_B_fl=cal_B_fit["lut"],
            mode="val_calibrate",
        )
        fit_A_sorted = np.sort(fit_A.astype(np.float64, copy=False))
        fit_B_sorted = np.sort(fit_B.astype(np.float64, copy=False))
        held_stream_res = run_causal_900s_streaming_9d(
            num_nodes=num_nodes, node_types=node_types,
            src=val_src, dst=val_dst, gamma_lut=gamma_lut, ev_scores=val_sc32,
            win_B=win_B_held, tau_ev_g2=tau_ev_g2_fit, tau_high_a=tau_high_a_fit,
            s_first_ts=held_S_ts, h_first_ts=held_H_ts, d_first_ts=held_D_ts,
            w_half_first_ts=held_W_half_ts, c_p_first_ts=held_C_p_ts,
            comp_recs_all=held_comp_recs_all,
            res_safe_first_ts=held_res["res_safe_first_ts"],
            entity_L_history=held_res["entity_L_history"],
            lut_A=cal_A_fit["lut"], lut_B=cal_B_fit["lut"],
            val_has_h=bool(fit_stream_cal["has_val_h"]),
            thr_stream_valH_F=float(fit_stream_cal["thr_valH_max_F"]),
            thr_g2_val_max=thr_g2_fit_max,
            val_A_sorted=fit_A_sorted, val_B_sorted=fit_B_sorted,
            val_A_max_all=fit_A_max_all, r4_top2_cut=r4_top2_cut_fit, val_L_max=fit_L_max,
            nid_to_key=nid_to_key, run_policies=False, calibrated_cuts=None,
        )
        st_R_pairs = held_stream_res["stream_scores_R"]
        st_Rc05_pairs = held_stream_res["stream_scores_Rc05"]

        ret = {
            "offline_R": off_R_pairs,
            "offline_R_core05": off_Rc05_pairs,
            "stream_R": st_R_pairs,
            "stream_R_core05": st_Rc05_pairs,
        }
        for rkey, pairs in ret.items():
            d_pk = oof_peaks_raw[rkey]
            for nk, sv in pairs:
                d_pk[nk] = max(d_pk.get(nk, sv), sv)

        fold_audit.append({
            "fit_ids": list(fit_ids),
            "held_ids": list(held_ids),
            "elapsed_sec": round(perf_counter() - tf0, 3),
            "n_fit_active": int(fit_active.size),
            "log_fit_n": round(math.log(fit_active.size + 1.0), 6),
            "tau_ev_g2_fit": round(tau_ev_g2_fit, 6),
            "tau_high_a_fit": round(tau_high_a_fit, 6),
            "r4_top2_cut_fit": round(r4_top2_cut_fit, 6),
            "fit_L_max": None if fit_L_max is None else round(fit_L_max, 6),
            "n_held_off_P": len(off_R_pairs),
            "n_held_stream_P": len(st_R_pairs),
        })
        return ret

    # Call `m.block_cuts(hours, replay_fold)` directly!
    cuts = m.block_cuts(hours, replay_fold)
    total_elapsed = round(perf_counter() - t0, 3)

    # Convert blocks tuples to lists for JSON serialization + compute OOF score distributions
    cuts_out: dict[str, Any] = {}
    for name, cobj in cuts.items():
        vals_list = list(oof_peaks_raw[name].values())
        cuts_out[name] = {
            "n_nodes": int(cobj["n_nodes"]),
            "fold_rows": [int(x) for x in cobj["fold_rows"]],
            "blocks": [list(b) for b in cobj["blocks"]],
            "top1": None if cobj["top1"] is None else float(cobj["top1"]),
            "top2": None if cobj["top2"] is None else float(cobj["top2"]),
            "oof_dist": _quantiles_dict(vals_list),
        }

    log_fit_ns = [f["log_fit_n"] for f in fold_audit if "log_fit_n" in f]
    return {
        "refit_mode": "full_exact_oof",
        "n_val_bins": n_bins,
        "n_folds": len(fold_audit),
        "blocks": [list(b) for b in m.blocks(hours)],
        "elapsed_sec": total_elapsed,
        "log_fit_n_mean": round(float(np.mean(log_fit_ns)), 6) if log_fit_ns else None,
        "log_full_n": round(math.log(data["val_active"].size + 1.0), 6),
        "folds": fold_audit,
        "cuts": cuts_out,
    }


# ---------------------------------------------------------------------------
# Phase 2: Predict & Persist (BEFORE Reading Test GT), Then Evaluate
# ---------------------------------------------------------------------------

def predict_cell_phase2(ds: str, seed: int, data: dict[str, Any], base_state: dict[str, Any]) -> dict[str, Any]:
    """Run Phase 2A (block CV on VAL) + Phase 2B (strict 900s closed-window causal streaming on TEST),
    apply VAL-frozen thresholds strictly before reading TEST GT, and persist predictions to disk!
    """
    t0 = perf_counter()
    pred_p1 = base_state["pred_payload"]
    nid_to_key = data["nid_to_key"]

    # 1. 125-fold block cross-calibration strictly on VAL
    cv_res = run_block_cv_for_cell(ds, seed, data, base_state)

    # 2. Apply offline VAL-frozen cuts to TEST P via `m.apply_cut(P, scores, tau)` (ZERO GT!)
    p_keys = set(pred_p1["policies"]["P"])
    pool_scores = pred_p1["pool_scores"]
    oof_offline_preds: dict[str, list[str]] = {}
    testP_dists: dict[str, Any] = {}
    for sname in ("R", "R_core05"):
        cname = f"offline_{sname}"
        cinfo = cv_res["cuts"][cname]
        s_map = pool_scores[sname]
        testP_dists[cname] = _quantiles_dict([s_map[k] for k in p_keys])
        for rank_k in ("top1", "top2"):
            tau = cinfo[rank_k]
            sel = m.apply_cut(p_keys, s_map, tau)
            oof_offline_preds[f"P_oof_{sname}_{rank_k}"] = sorted(sel)

    # 3. Full-VAL streaming calibration + strict 900s closed-window causal streaming on TEST
    t_st0 = perf_counter()
    val_stream_cal = _advance_split_windows_causal(
        num_nodes=data["num_nodes"], node_types=data["node_types"],
        src=data["val_src"], dst=data["val_dst"], gamma_lut=data["gamma_lut"],
        ev_scores=base_state["val_sc32"], win_B=data["win_B_val"],
        tau_ev_g2=base_state["tau_ev_g2"],
        s_first_ts=base_state["val_S_ts"], h_first_ts=base_state["val_H_ts"],
        lut_A=base_state["cal_A"]["lut"], lut_B=data["cal_B"]["lut"],
        lut_A_fl=base_state["cal_A_fl"]["lut"], lut_B_fl=data["cal_B"]["lut"],
        mode="val_calibrate",
    )
    stream_calib_cuts = {
        "stream_P_oof_R_top1": ("R", cv_res["cuts"]["stream_R"]["top1"]),
        "stream_P_oof_R_top2": ("R", cv_res["cuts"]["stream_R"]["top2"]),
        "stream_P_oof_R_core05_top1": ("R_core05", cv_res["cuts"]["stream_R_core05"]["top1"]),
        "stream_P_oof_R_core05_top2": ("R_core05", cv_res["cuts"]["stream_R_core05"]["top2"]),
    }
    te_stream_res = run_causal_900s_streaming_9d(
        num_nodes=data["num_nodes"], node_types=data["node_types"],
        src=data["te_src"], dst=data["te_dst"], gamma_lut=data["gamma_lut"],
        ev_scores=base_state["te_sc32"], win_B=data["win_B_test"],
        tau_ev_g2=base_state["tau_ev_g2"], tau_high_a=base_state["tau_high_a"],
        s_first_ts=base_state["te_S_ts"], h_first_ts=base_state["te_H_ts"],
        d_first_ts=base_state["te_D_ts"], w_half_first_ts=base_state["te_W_half_ts"],
        c_p_first_ts=base_state["C_p_ts"], comp_recs_all=base_state["test_comp_recs_all"],
        res_safe_first_ts=base_state["te_res_stream"]["res_safe_first_ts"],
        entity_L_history=base_state["te_res_stream"]["entity_L_history"],
        lut_A=base_state["cal_A"]["lut"], lut_B=data["cal_B"]["lut"],
        val_has_h=bool(val_stream_cal["has_val_h"]),
        thr_stream_valH_F=float(val_stream_cal["thr_valH_max_F"]),
        thr_g2_val_max=base_state["thr_g2_val_max"],
        val_A_sorted=base_state["val_A_sorted"], val_B_sorted=data["val_B_sorted"],
        val_A_max_all=base_state["val_A_max_all"],
        r4_top2_cut=base_state["r4_top2_cut"], val_L_max=base_state["val_L_max"],
        nid_to_key=nid_to_key, run_policies=True, calibrated_cuts=stream_calib_cuts,
    )
    stream_elapsed = round(perf_counter() - t_st0, 3)

    # Record TEST stream_P score distributions for scale comparison
    testP_dists["stream_R"] = _quantiles_dict([v for _, v in te_stream_res["stream_scores_R"]])
    testP_dists["stream_R_core05"] = _quantiles_dict([v for _, v in te_stream_res["stream_scores_Rc05"]])

    # Convert emit dicts to canonical-key -> int timestamp
    stream_emits_keys: dict[str, dict[str, int]] = {
        "stream_P_exact9a": {nid_to_key[n]: int(ts) for n, ts in te_stream_res["stream_P_exact9a"].items()},
    }
    for pn, em in te_stream_res["emit_policies_closed"].items():
        lbl = "stream_P_closed" if pn == "P" else f"stream_{pn}"
        stream_emits_keys[lbl] = {nid_to_key[n]: int(ts) for n, ts in em.items()}
    for cn, em in te_stream_res["emit_calib_closed"].items():
        stream_emits_keys[cn] = {nid_to_key[n]: int(ts) for n, ts in em.items()}

    # Verify exact node-set identity between stream_P_exact9a and stream_P_closed!
    assert set(stream_emits_keys["stream_P_exact9a"].keys()) == set(stream_emits_keys["stream_P_closed"].keys()), (
        f"stream_P node set mismatch on {ds} S{seed}!"
    )

    pred_p2 = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": pred_p1["eval_universe"],
        "cv": cv_res,
        "testP_dists": testP_dists,
        "oof_offline_preds": oof_offline_preds,
        "stream_emits": stream_emits_keys,
        "stream_elapsed_sec": stream_elapsed,
        "phase2_pred_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(PREDS_P2_DIR / f"{ds}_S{seed}.json", pred_p2)
    return pred_p2


def evaluate_cell_phase2(
    ds: str,
    seed: int,
    data: dict[str, Any],
    pred_p1: dict[str, Any],
    pred_p2: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Read test ground truth AFTER Phase 2 predictions were persisted; score offline OOF cuts
    and streaming policies/cuts, including paired scenario-level latency vs stream_P_closed!
    """
    truth = load_dataset_truth(ds, manifest)
    nid_to_key = data["nid_to_key"]
    te_src, te_dst, te_t = data["te_src"], data["te_dst"], data["te_t"]
    eval_universe = truth["eval_universe"]

    gt_nids = [int(n) for n, is_gt in zip(truth["nids"].tolist(), truth["gt_mask"].tolist()) if is_gt]
    gt_keys = {nid_to_key[n] for n in gt_nids}
    gt_arr = np.asarray(sorted(gt_nids), dtype=np.int64)
    gt_ev_mask = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
    dataset_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_mask)[0])])
    del gt_ev_mask

    scen_names = truth["scen_names"]
    scen_keys_map: dict[str, set[str]] = {}
    scen_first_gt_ts: dict[str, int] = {}
    for sn in scen_names:
        s_nids = [int(truth["nids"][truth["uuid_to_pos"][u]]) for u in truth["scen_uuids"][sn]]
        scen_keys_map[sn] = {nid_to_key[n] for n in s_nids}
        s_arr = np.asarray(sorted(s_nids), dtype=np.int64)
        sm = np.isin(te_src, s_arr) | np.isin(te_dst, s_arr)
        scen_first_gt_ts[sn] = int(te_t[int(np.flatnonzero(sm)[0])])
    scen_list_keys = [scen_keys_map[sn] for sn in scen_names]

    p_keys = set(pred_p1["policies"]["P"])
    p_fp = len(p_keys - gt_keys)

    # 1. Evaluate offline OOF calibrated cuts
    oof_offline_eval: dict[str, Any] = {}
    for cname, sel_list in pred_p2["oof_offline_preds"].items():
        sel = set(sel_list)
        ev = m.evaluate(sel, p_keys, gt_keys, eval_universe, scen_list_keys)
        tp, fp = int(ev["tp"]), int(ev["fp"])
        oof_offline_eval[cname] = {
            **ev,
            "scenes_total": len(scen_list_keys),
            "saved_fp_vs_P": p_fp - fp,
            "changed_vs_P": int(sel != p_keys),
            "fp9_hit": int(tp > 0 and fp <= 9),
            "fp15_hit": int(tp > 0 and fp <= 15),
            "fp20_hit": int(tp > 0 and fp <= 20),
            "fp25_hit": int(tp > 0 and fp <= 25),
        }

    # 2. Evaluate all streaming rules + exact per-scenario first-hit latency
    stream_P_keys = set(pred_p2["stream_emits"]["stream_P_closed"].keys())

    def _eval_stream_dict(em_keys: dict[str, int]) -> dict[str, Any]:
        sel = set(em_keys.keys())
        ev = m.evaluate(sel, stream_P_keys, gt_keys, eval_universe, scen_list_keys)
        tp, fp = int(ev["tp"]), int(ev["fp"])
        tp_keys = sel & gt_keys
        valid_tp_ts = [em_keys[k] for k in tp_keys if em_keys[k] >= 0]
        first_tp_ts = min(valid_tp_ts) if valid_tp_ts else None
        delay_sec = round((first_tp_ts - dataset_first_gt_ts) / 1e9, 3) if first_tp_ts is not None else None
        per_scen_delay: dict[str, float | None] = {}
        for sn in scen_names:
            sk_hit = tp_keys & scen_keys_map[sn]
            ts_list = [em_keys[k] for k in sk_hit if em_keys[k] >= 0]
            if ts_list:
                per_scen_delay[sn] = round((min(ts_list) - scen_first_gt_ts[sn]) / 1e9, 3)
            else:
                per_scen_delay[sn] = None
        return {
            **ev,
            "scenes_total": len(scen_list_keys),
            "changed_vs_stream_P": int(sel != stream_P_keys),
            "fp9_hit": int(tp > 0 and fp <= 9),
            "fp15_hit": int(tp > 0 and fp <= 15),
            "fp20_hit": int(tp > 0 and fp <= 20),
            "fp25_hit": int(tp > 0 and fp <= 25),
            "first_tp_ts_ns": first_tp_ts,
            "first_hit_delay_sec": delay_sec,
            "hit_any_gt": int(first_tp_ts is not None),
            "per_scen_delay_sec": per_scen_delay,
        }

    stream_eval: dict[str, Any] = {}
    for mname, em_keys in pred_p2["stream_emits"].items():
        stream_eval[mname] = _eval_stream_dict(em_keys)

    # Paired scenario-level latency comparison vs `stream_P_closed` (apples-to-apples 900s closed window!)
    base_sd = stream_eval["stream_P_closed"]["per_scen_delay_sec"]
    for mname, mev in stream_eval.items():
        cur_sd = mev["per_scen_delay_sec"]
        diffs = []
        common_sc = []
        lost_sc = []
        gained_sc = []
        for sn in scen_names:
            b_d = base_sd[sn]
            c_d = cur_sd[sn]
            if b_d is not None and c_d is not None:
                common_sc.append(sn)
                diffs.append(round(c_d - b_d, 3))
            elif b_d is not None and c_d is None:
                lost_sc.append(sn)
            elif b_d is None and c_d is not None:
                gained_sc.append(sn)
        mev["n_common_scenes_vs_P"] = len(common_sc)
        mev["common_scenes_vs_P"] = common_sc
        mev["paired_scen_delay_diffs_sec"] = diffs
        mev["paired_scen_delay_mean_diff_sec"] = round(float(np.mean(diffs)), 3) if diffs else None
        mev["paired_scen_delay_median_diff_sec"] = round(float(np.median(diffs)), 3) if diffs else None
        mev["paired_scen_delay_max_diff_sec"] = round(float(np.max(diffs)), 3) if diffs else None
        mev["scenes_lost_vs_P"] = lost_sc
        mev["scenes_gained_vs_P"] = gained_sc

    eval_p2 = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "n_gt_active": truth["n_gt_active"],
        "n_scenarios_total": truth["n_scenarios"],
        "cv_summary": {
            "refit_mode": pred_p2["cv"]["refit_mode"],
            "n_val_bins": pred_p2["cv"]["n_val_bins"],
            "n_folds": pred_p2["cv"]["n_folds"],
            "blocks": pred_p2["cv"]["blocks"],
            "elapsed_sec": pred_p2["cv"]["elapsed_sec"],
            "log_fit_n_mean": pred_p2["cv"]["log_fit_n_mean"],
            "log_full_n": pred_p2["cv"]["log_full_n"],
            "cuts": pred_p2["cv"]["cuts"],
            "testP_dists": pred_p2["testP_dists"],
        },
        "oof_offline_eval": oof_offline_eval,
        "stream_eval": stream_eval,
        "stream_elapsed_sec": pred_p2["stream_elapsed_sec"],
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(EVAL_P2_DIR / f"{ds}_S{seed}.json", eval_p2)
    return eval_p2


# ---------------------------------------------------------------------------
# Main Orchestrator (Two-Phase Non-Blocking Delivery + Automatic Resume)
# ---------------------------------------------------------------------------

def _update_runtime_audit(audit: dict[str, Any]) -> None:
    audit["peak_rss_mib"] = peak_rss_mib()
    _atomic_write_json(RUNTIME_LOG_PATH, audit)


def main() -> None:
    ap = argparse.ArgumentParser(description="MSTC Stage 9D v3 CPU-only execution engine")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--phase1-only", action="store_true")
    args = ap.parse_args()

    t_global = perf_counter()
    # 0. Run upstream mstc_9d_v3 self-test first!
    m.test()
    print(f"[9D INIT] pid={os.getpid()} cwd={THIS_DIR} rss={peak_rss_mib():.1f}MiB", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    import report_9d  # local report & CSV builder

    audit: dict[str, Any] = {
        "pid": os.getpid(),
        "cmd": " ".join(sys.argv),
        "start_epoch": int(os.times().elapsed),
        "phase1_pilot_sec": None,
        "phase1_full30_sec": None,
        "phase2_pilot_sec": None,
        "phase2_full30_sec": None,
        "total_sec": None,
        "peak_rss_mib": peak_rss_mib(),
        "phase1_cells_done": 0,
        "phase2_cells_done": 0,
    }
    _update_runtime_audit(audit)

    # =========================================================================
    # PHASE 1A: Fast Pilot on 4 S0 Cells (CADETS_E5, THEIA_E5, CLEARSCOPE_E3, CLEARSCOPE_E5)
    # =========================================================================
    print("\n================ [PHASE 1A] 4-DATASET S0 PILOT ================", flush=True)
    t_p1a = perf_counter()
    for ds in PILOT_4_DS:
        ev_p = EVAL_P1_DIR / f"{ds}_S0.json"
        if ev_p.exists() and not args.no_resume:
            ev1 = json.loads(ev_p.read_text(encoding="utf-8"))
            print(f"[P1 RESUME] {ds:14s} S0 | P={ev1['actual']['P']['tp']}/{ev1['actual']['P']['fp']} MCC={ev1['actual']['P']['mcc']:.6f}", flush=True)
            continue
        t_c = perf_counter()
        data = load_dataset_unlabeled(ds, need_win_B=False)
        base = compute_cell_unlabeled_base(ds, 0, data, keep_val_arrays=False)
        ev1 = evaluate_cell_phase1(ds, 0, data, base, manifest)
        p_m = ev1["actual"]["P"]
        dw_m = ev1["actual"]["dual_keep_W"]
        sg_m = ev1["actual"]["soft_G_only"]
        adp_r = ev1["adp_ablation"]["R"]["adp_pidsmaker"]
        adp_c05 = ev1["adp_ablation"]["R_core05"]["adp_pidsmaker"]
        print(
            f"[P1 PILOT] {ds:14s} S0 ({perf_counter()-t_c:.2f}s, {peak_rss_mib():.0f}MiB) | "
            f"P={p_m['tp']}/{p_m['fp']}({p_m['mcc']:.4f}) | dualW={dw_m['tp']}/{dw_m['fp']}({dw_m['mcc']:.4f}) | "
            f"softG={sg_m['tp']}/{sg_m['fp']}({sg_m['mcc']:.4f}) | ADP(R/c05)={adp_r:.4f}/{adp_c05:.4f}",
            flush=True,
        )
        del base, data
        gc.collect()

    audit["phase1_pilot_sec"] = round(perf_counter() - t_p1a, 3)
    audit["phase1_cells_done"] = len(list(EVAL_P1_DIR.glob("*.json")))
    _update_runtime_audit(audit)
    report_9d.compile_all_deliverables(phase_tag="PHASE1_PILOT_4S0")
    print(f"[PHASE 1A DELIVERED] elapsed={audit['phase1_pilot_sec']:.2f}s rss={peak_rss_mib():.1f}MiB", flush=True)

    # =========================================================================
    # PHASE 1B: Complete Remaining 26 Cells -> Full 6 Datasets x 5 Seeds (30 Cells)
    # =========================================================================
    print("\n================ [PHASE 1B] FULL 30 CELLS (6 DATASETS x 5 SEEDS) ================", flush=True)
    for ds in FULL_DS_ORDER:
        missing_seeds = [
            s for s in SEEDS
            if args.no_resume or not (EVAL_P1_DIR / f"{ds}_S{s}.json").exists()
        ]
        if not missing_seeds:
            print(f"[P1 RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
            continue
        data = load_dataset_unlabeled(ds, need_win_B=False)
        for s in missing_seeds:
            t_c = perf_counter()
            base = compute_cell_unlabeled_base(ds, s, data, keep_val_arrays=False)
            ev1 = evaluate_cell_phase1(ds, s, data, base, manifest)
            p_m = ev1["actual"]["P"]
            dw_m = ev1["actual"]["dual_keep_W"]
            sg_m = ev1["actual"]["soft_G_only"]
            adp_r = ev1["adp_ablation"]["R"]["adp_pidsmaker"]
            adp_c05 = ev1["adp_ablation"]["R_core05"]["adp_pidsmaker"]
            print(
                f"[P1 CELL]  {ds:14s} S{s} ({perf_counter()-t_c:.2f}s, {peak_rss_mib():.0f}MiB) | "
                f"P={p_m['tp']}/{p_m['fp']}({p_m['mcc']:.4f}) | dualW={dw_m['tp']}/{dw_m['fp']}({dw_m['mcc']:.4f}) | "
                f"softG={sg_m['tp']}/{sg_m['fp']}({sg_m['mcc']:.4f}) | ADP(R/c05)={adp_r:.4f}/{adp_c05:.4f}",
                flush=True,
            )
            del base
            gc.collect()
        del data
        gc.collect()

    # Phase 1 Hard Reconciliation Assertions across 30 cells!
    p1_all = [json.loads((EVAL_P1_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8")) for ds in ALL_DATASETS for s in SEEDS]
    p_tp30 = sum(int(x["actual"]["P"]["tp"]) for x in p1_all)
    p_fp30 = sum(int(x["actual"]["P"]["fp"]) for x in p1_all)
    p_sc30 = sum(int(x["actual"]["P"]["scenes"]) for x in p1_all)
    p_fp9_30 = sum(int(x["actual"]["P"]["fp9_hit"]) for x in p1_all)
    p_mcc_per_seed = [float(np.mean([x["actual"]["P"]["mcc"] for x in p1_all if x["seed"] == s])) for s in SEEDS]
    p_macro_mcc = float(np.mean(p_mcc_per_seed))
    q_tp30 = sum(int(x["actual"]["Q"]["tp"]) for x in p1_all)
    q_fp30 = sum(int(x["actual"]["Q"]["fp"]) for x in p1_all)
    q_sc30 = sum(int(x["actual"]["Q"]["scenes"]) for x in p1_all)
    r_adp_per_seed = [float(np.mean([x["adp_ablation"]["R"]["adp_pidsmaker"] for x in p1_all if x["seed"] == s])) for s in SEEDS]
    r_macro_adp = float(np.mean(r_adp_per_seed))

    assert (p_tp30, p_fp30, p_sc30, p_fp9_30) == (240, 721, 47, 7), f"P mismatch: {(p_tp30, p_fp30, p_sc30, p_fp9_30)}"
    assert abs(p_macro_mcc - 0.152829) < 1e-5, f"P macro MCC mismatch: {p_macro_mcc}"
    assert (q_tp30, q_fp30, q_sc30) == (217, 1130, 54), f"Q mismatch: {(q_tp30, q_fp30, q_sc30)}"
    assert abs(r_macro_adp - 0.512514) < 1e-5, f"R macro ADP mismatch: {r_macro_adp}"
    print(
        f"[PHASE 1 RECONCILED BIT-EXACT!] P={p_tp30}/{p_fp30} scen={p_sc30}/60 fp9={p_fp9_30}/30 MCC={p_macro_mcc:.6f} | "
        f"Q={q_tp30}/{q_fp30} scen={q_sc30}/60 | R ADP={r_macro_adp:.6f}",
        flush=True,
    )

    audit["phase1_full30_sec"] = round(perf_counter() - t_global, 3)
    audit["phase1_cells_done"] = 30
    _update_runtime_audit(audit)
    report_9d.compile_all_deliverables(phase_tag="PHASE1_FULL30_DONE")
    print(f"[PHASE 1 FULL 30 DELIVERED] elapsed={audit['phase1_full30_sec']:.2f}s rss={peak_rss_mib():.1f}MiB", flush=True)

    if args.phase1_only:
        return

    # =========================================================================
    # PHASE 2A: Pilot 4 S0 Cells (Block CV Timing + 900s Closed-Window Streaming)
    # =========================================================================
    print("\n================ [PHASE 2A] 4-DATASET S0 BLOCK CV & STREAMING PILOT ================", flush=True)
    t_p2a = perf_counter()
    for ds in PILOT_4_DS:
        ev2_p = EVAL_P2_DIR / f"{ds}_S0.json"
        if ev2_p.exists() and not args.no_resume:
            ev2 = json.loads(ev2_p.read_text(encoding="utf-8"))
            print(f"[P2 RESUME] {ds:14s} S0 | cv={ev2['cv_summary']['elapsed_sec']}s stream_P={ev2['stream_eval']['stream_P_exact9a']['tp']}/{ev2['stream_eval']['stream_P_exact9a']['fp']}", flush=True)
            continue
        t_c = perf_counter()
        data = load_dataset_unlabeled(ds, need_win_B=True)
        base = compute_cell_unlabeled_base(ds, 0, data, keep_val_arrays=True)
        pred_p2 = predict_cell_phase2(ds, 0, data, base)
        ev2 = evaluate_cell_phase2(ds, 0, data, base["pred_payload"], pred_p2, manifest)
        c_r = ev2["cv_summary"]["cuts"]["offline_R"]
        sp = ev2["stream_eval"]["stream_P_exact9a"]
        print(
            f"[P2 PILOT] {ds:14s} S0 ({perf_counter()-t_c:.2f}s, cv={ev2['cv_summary']['elapsed_sec']:.2f}s, "
            f"stream={ev2['stream_elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
            f"bins={ev2['cv_summary']['n_val_bins']} folds={ev2['cv_summary']['n_folds']} "
            f"oof_R(n={c_r['n_nodes']}, top1={c_r['top1']}, top2={c_r['top2']}) | "
            f"stream_P={sp['tp']}/{sp['fp']}({sp['mcc']:.4f})",
            flush=True,
        )
        del base, data
        gc.collect()

    audit["phase2_pilot_sec"] = round(perf_counter() - t_p2a, 3)
    audit["phase2_cells_done"] = len(list(EVAL_P2_DIR.glob("*.json")))
    _update_runtime_audit(audit)
    report_9d.compile_all_deliverables(phase_tag="PHASE2_PILOT_4S0")
    print(f"[PHASE 2A PILOT DELIVERED] elapsed={audit['phase2_pilot_sec']:.2f}s rss={peak_rss_mib():.1f}MiB", flush=True)

    # =========================================================================
    # PHASE 2B: Complete Remaining 26 Cells -> All 125 Folds + All 30 Streaming Cells
    # =========================================================================
    print("\n================ [PHASE 2B] FULL 30 CELLS (125 FOLDS + STREAMING) ================", flush=True)
    for ds in FULL_DS_ORDER:
        missing_seeds = [
            s for s in SEEDS
            if args.no_resume or not (EVAL_P2_DIR / f"{ds}_S{s}.json").exists()
        ]
        if not missing_seeds:
            print(f"[P2 RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
            continue
        data = load_dataset_unlabeled(ds, need_win_B=True)
        for s in missing_seeds:
            t_c = perf_counter()
            base = compute_cell_unlabeled_base(ds, s, data, keep_val_arrays=True)
            pred_p2 = predict_cell_phase2(ds, s, data, base)
            ev2 = evaluate_cell_phase2(ds, s, data, base["pred_payload"], pred_p2, manifest)
            c_r = ev2["cv_summary"]["cuts"]["offline_R"]
            sp = ev2["stream_eval"]["stream_P_exact9a"]
            print(
                f"[P2 CELL]  {ds:14s} S{s} ({perf_counter()-t_c:.2f}s, cv={ev2['cv_summary']['elapsed_sec']:.2f}s, "
                f"stream={ev2['stream_elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
                f"oof_R(n={c_r['n_nodes']}, top1={c_r['top1']}, top2={c_r['top2']}) | "
                f"stream_P={sp['tp']}/{sp['fp']}({sp['mcc']:.4f})",
                flush=True,
            )
            del base
            gc.collect()
        del data
        gc.collect()

    # Phase 2 Hard Reconciliation Assertions across 30 cells!
    p2_all = [json.loads((EVAL_P2_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8")) for ds in ALL_DATASETS for s in SEEDS]
    total_folds = sum(int(x["cv_summary"]["n_folds"]) for x in p2_all)
    st_tp30 = sum(int(x["stream_eval"]["stream_P_exact9a"]["tp"]) for x in p2_all)
    st_fp30 = sum(int(x["stream_eval"]["stream_P_exact9a"]["fp"]) for x in p2_all)
    st_sc30 = sum(int(x["stream_eval"]["stream_P_exact9a"]["scenes"]) for x in p2_all)
    st_mcc_per_seed = [float(np.mean([x["stream_eval"]["stream_P_exact9a"]["mcc"] for x in p2_all if x["seed"] == s])) for s in SEEDS]
    st_macro_mcc = float(np.mean(st_mcc_per_seed))
    assert total_folds == 125, f"Total folds mismatch: {total_folds} != 125"
    assert (st_tp30, st_fp30, st_sc30) == (243, 733, 47), f"stream_P mismatch: {(st_tp30, st_fp30, st_sc30)}"
    assert abs(st_macro_mcc - 0.153421) < 1e-5, f"stream_P macro MCC mismatch: {st_macro_mcc}"
    print(
        f"[PHASE 2 RECONCILED BIT-EXACT!] total_folds={total_folds}/125 | "
        f"stream_P={st_tp30}/{st_fp30} scen={st_sc30}/60 MCC={st_macro_mcc:.6f}",
        flush=True,
    )

    audit["phase2_full30_sec"] = round(perf_counter() - t_p2a, 3)
    audit["phase2_cells_done"] = 30
    audit["total_sec"] = round(perf_counter() - t_global, 3)
    _update_runtime_audit(audit)
    report_9d.compile_all_deliverables(phase_tag="ALL_COMPLETE_30CELLS_125FOLDS_STREAM")
    print(
        f"\n[STAGE 9D v3 ALL DONE] total_sec={audit['total_sec']:.2f}s peak_rss={peak_rss_mib():.1f}MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
