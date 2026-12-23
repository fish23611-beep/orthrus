#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9A CPU Engine (Pure CPU, Single-Thread BLAS, Resumable Per Dataset).

Implements:
  1. Bit-exact reconciliation against Stage 8A offline & streaming baselines:
       S (148/996), anchor_F (228/1737), anchor_F U G2_val_max (offline 320/2175, 0.141663;
       streaming 321/2473, 0.137740), plus THEIA_E5 5-seed mean verification (0.0438 vs S2 0.0813).
  2. Exact 4-source overlapping mask accounting (C, D, W, G -> 15 non-empty intersections,
     leave-one-out unique TP/FP per source, and C pure-benign vs mixed-component FP split).
  3. Three-channel fixed FP-pruning ablations across all 6 datasets x 5 seeds (30 cells),
     reusing `mstc_stage9_cpu_v2.py` verbatim PLUS 3 mandatory anti-degradation controls:
       - Channel 1 (C): R4 & R4_log with BOTH R4_max (top-1 VAL comp) and R4_top2 (T3-consistent
         VAL 2nd-highest 1h peak + 0.5*tau_high_A floor); core pruning comparing core_rel
         (d[v] >= 0.5*peak for n>3) vs core_abs (d[v] > max(tau_ev, 0.5*tau_high_A)).
       - Channel 2 (W): 6C native 900s deduped decayed multi-template residual L(v), comparing
         W_residual (L > val_L_max) vs W_residual_safe (L > val_L_max or A > tau_high_A).
       - Channel 3 (G): tail_score variants (joint_A / joint_AB / joint_agree), G2_val_max(B_freq)
         replacement, and cand_g2 pool dual-view gate G_dual (B_freq > Q95 or max on VAL_cand_g2).
  4. Combined 3-channel offline & strict 900s closed-window causal streaming controls
     (first-hit delay, TP/FP, Precision, MCC, scenarios, TP>0 & FP<=9 cells, worst FP, 3-tier summaries).
  5. Post-hoc FP <= 0/5/9/20 frontier (tie-respecting via `diagnostic`) on A, ZA_floor, B_freq,
     J, L, comp_R4, comp_R4_log, and lightweight 3-channel continuous ranking scores (MSTC_9A_rank).
  6. Unified 9C PIDSMaker ADP & full-universe AP for all MSTC continuous scores across 30 cells.

Outputs under experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/:
  - source_overlap30.csv
  - ablation30.csv
  - fp9_frontier.csv
  - stream30.csv
  - cache/stage9a_ds_<DS>.json
  - cache/mstc_adp30.json
  - cache/stage9a_details.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import heapq
import json
import math
import os
import resource
import sys
from collections import deque
from itertools import groupby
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

STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE9_SCRIPTS = STAGE9_DIR / "scripts"
STAGE8_DIR = Path("experiments/stage9g/phase2b_tc6_stage8/20261220_stage8_v1").resolve()
STAGE8_SCRIPTS = STAGE8_DIR / "scripts"
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
STAGE7_SCRIPTS = STAGE7_DIR / "scripts"
S6B_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/scripts").resolve()
S6C_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1/scripts").resolve()
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (
    str(STAGE9_SCRIPTS),
    str(STAGE8_SCRIPTS),
    str(STAGE7_SCRIPTS),
    str(S6B_SCRIPTS),
    str(S6C_SCRIPTS),
    str(WT / "src"),
    str(WT),
    str(PROBE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_stage9_cpu_v2 as s9v2  # noqa: E402
from stage9b_eval_and_adp import (  # noqa: E402
    compute_pidsmaker_adp_exact,
    load_dataset_truth,
)
from run_stage6b_all30 import (  # noqa: E402
    ALL_DATASETS,
    SEEDS,
    build_gamma_lut,
    comp_alerts_from_subgraphs,
    load_chunked_scores,
    merge_alert_channels,
)
from stage6b_core import (  # noqa: E402
    REBASE_TICKS,
    W_TICKS,
    WIN1H_TICKS,
    _EntityWState,
    _dq_expire,
    _dq_push_max,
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

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6B_ROOT = ROOT / "phase2b_tc6_6b/20261220_stage6b_v1"
S6C_ROOT = ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"
CACHE_DIR = STAGE9_DIR / "cache"

PILOT_DATASETS = ("CADETS_E5", "CLEARSCOPE_E3", "THEIA_E5")
SOURCE_BITS = (
    (1, "C"),
    (2, "D"),
    (4, "W"),
    (8, "G"),
    (3, "C&D"),
    (5, "C&W"),
    (9, "C&G"),
    (6, "D&W"),
    (10, "D&G"),
    (12, "W&G"),
    (7, "C&D&W"),
    (11, "C&D&G"),
    (13, "C&W&G"),
    (14, "D&W&G"),
    (15, "C&D&W&G"),
)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


# ---------------------------------------------------------------------------
# Component In-Group Peak Extractor & Anti-Degradation Component Pruning
# ---------------------------------------------------------------------------

def extract_component_node_peaks(
    subgraphs: list[dict[str, Any]],
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    sc32: np.ndarray,
    gamma_lut: np.ndarray,
    tau_ev: float,
    fallback_A_by_nid: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """For each subgraph, extract `{nid: unsmoothed self-attribution peak in [start_ts, end_ts]}`
    over candidate edges `(b_e > tau_ev) & (max(au, av) > tau_ev)`, matching `CausalStreamingCoAnomalyDetector`'s
    `comp_node_max_attr` within the component.
    """
    records: list[dict[str, Any]] = []
    for sg in subgraphs:
        an = [int(x) for x in sg["active_nodes"]]
        an_set = set(an)
        cs = compute_component_scores(sg)
        r3 = float(cs["R3"])
        r4 = float(cs["R4"])
        r4_log = float(cs["R4_log"])

        i0 = int(np.searchsorted(t_ns, int(sg["start_ts"]), side="left"))
        i1 = int(np.searchsorted(t_ns, int(sg["end_ts"]), side="right"))
        d_win: dict[int, float] = {}
        if i1 > i0 and an_set:
            su = src[i0:i1]
            dv = dst[i0:i1]
            sc = sc32[i0:i1].astype(np.float64, copy=False)
            gu = gamma_lut[su]
            gv = gamma_lut[dv]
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
        for w in an:
            if w not in d_win:
                if fallback_A_by_nid is not None and w in fallback_A_by_nid:
                    d_win[w] = float(fallback_A_by_nid[w])
                else:
                    d_win[w] = float(sg["max_active_node_score"])

        # Sanity parity against mstc_stage9_cpu_v2.component_score
        assert abs(s9v2.component_score(r3, len(d_win), "R4") - r4) < 1e-11
        assert abs(s9v2.component_score(r3, len(d_win), "R4_log") - r4_log) < 1e-11

        records.append(
            {
                "comp_id": int(sg["comp_id"]),
                "R3": r3,
                "R4": r4,
                "R4_log": r4_log,
                "n": len(d_win),
                "d": d_win,
                "start_ts": int(sg["start_ts"]),
                "end_ts": int(sg["end_ts"]),
                "settle_ts": int(sg["settle_ts"]) if sg.get("settle_ts") is not None else -1,
                "max_active_node_score": float(sg["max_active_node_score"]),
            }
        )
    return records


def compute_val_r4_top2_thresholds(
    val_records: list[dict[str, Any]],
    val_t_min: int,
    ab_cal: dict[str, Any],
    tau_high_h0: float,
) -> dict[str, float]:
    """Compute T3-consistent VAL 2nd-highest 1h peak thresholds for R4 and R4_log:
      - Group VAL eligible components into 1h bins (by start_ts from val_t_min).
      - If >= 2 non-empty component hours exist, take 2nd-highest hour max; else 0.0
        (immune to top-1 benign VAL spike!).
      - Combine with VAL candidate edge `B_top2` (`ab_cal["B"]["val"]`, exact T3 basis) * 1.05,
        and apply `0.5 * tau_high_A` floor (matching Stage 6C `T_floor`).
      - Also returns pure Stage 6B `T4_floor` = max(ab_cal["T"]["R4"]["tau"], 0.5*tau_high_A).
    """
    tau_high_a = float(ab_cal["A"]["tau"])
    b_info = ab_cal["B"]
    b_top2 = float(b_info["val"]) if b_info.get("defined") and b_info.get("val") is not None else None

    out: dict[str, float] = {}
    for mode in ("R4", "R4_log"):
        by_bin: dict[int, float] = {}
        for rec in val_records:
            bid = (rec["start_ts"] - val_t_min) // WIN1H_TICKS
            sc = float(rec[mode])
            if bid not in by_bin or sc > by_bin[bid]:
                by_bin[bid] = sc
        bin_vals = sorted(by_bin.values(), reverse=True)
        comp_h2 = float(bin_vals[1]) if len(bin_vals) >= 2 else 0.0
        comp_h1 = float(bin_vals[0]) if len(bin_vals) >= 1 else None

        if b_top2 is None and comp_h2 == 0.0:
            base_top2 = float(tau_high_h0)
        else:
            ref_top2 = max(b_top2 if b_top2 is not None else 0.0, comp_h2)
            base_top2 = 1.05 * ref_top2
        out[f"{mode}_top2_raw"] = base_top2
        out[f"{mode}_top2_floor"] = max(base_top2, 0.5 * tau_high_a)

        tj_info = ab_cal["T"][mode]
        tj_val = float(tau_high_h0) if tj_info["fallback_h0"] else float(tj_info["tau"])
        out[f"{mode}_T6b_floor"] = max(tj_val, 0.5 * tau_high_a)
        out[f"{mode}_val_comp_max"] = comp_h1 if comp_h1 is not None else float("nan")
        out[f"{mode}_val_comp_h2"] = comp_h2
    return out


def prune_components_custom(
    test_records: list[dict[str, Any]],
    *,
    mode: str,
    cut: float | None,
    core_rule: str,
    abs_floor: float,
) -> tuple[set[int], dict[int, int]]:
    """Filter TEST components by `score(mode) > cut` (if cut is not None) and apply core pruning:
      - core_rule == 'none': keep all active nodes in surviving components
      - core_rule == 'rel': original `mstc_stage9_cpu_v2` rule (`d[v] >= 0.5 * peak` when n > 3)
      - core_rule == 'abs': absolute core floor (`d[v] > max(tau_ev, 0.5 * tau_high_A)` for all surviving)
      - core_rule == 'abs_gt3': absolute core floor only when n > 3 (else keep all)
    Returns `(kept_nodes_set, first_settle_ts_by_node)` — 100% causal at `settle_ts`!
    """
    keep: set[int] = set()
    first_ts: dict[int, int] = {}
    for rec in test_records:
        d = rec["d"]
        if not d:
            continue
        sc = float(rec[mode])
        if cut is not None and sc <= cut:
            continue
        n = len(d)
        peak = max(d.values())
        if core_rule == "none":
            sel = list(d.keys())
        elif core_rule == "rel":
            if n > 3 and peak > 0.0:
                sel = [v for v, val in d.items() if val >= 0.5 * peak]
            else:
                sel = list(d.keys())
        elif core_rule == "abs":
            sel = [v for v, val in d.items() if val > abs_floor]
        elif core_rule == "abs_gt3":
            if n > 3:
                sel = [v for v, val in d.items() if val > abs_floor]
            else:
                sel = list(d.keys())
        else:
            raise ValueError(core_rule)

        sts = int(rec["settle_ts"])
        for v in sel:
            keep.add(v)
            prev = first_ts.get(v)
            if prev is None or (sts >= 0 and (prev < 0 or sts < prev)):
                first_ts[v] = sts
    return keep, first_ts


# ---------------------------------------------------------------------------
# 6C Native 900s Multi-Template Weak Residual Stream L(v)
# ---------------------------------------------------------------------------

def run_w_residual_stream(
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
    """Single chronological pass over `b_e > q_val` computing EXACT 6C 900s sliding-window
    deduplicated decayed per-template-pair contributions and multi-template residual:
        L(v, t) = (sum(u_i) - max(u_i)) / sqrt(d - 1)   (0.0 if d < 2)
    on every eligible update (`len(pairs) >= 2` and `A_v(t) > 0`).

    When `val_L_max` is provided (TEST mode), ALSO records exact causal first timestamps:
      - `res_first_ts[w]`: earliest t when L(w, t) > val_L_max
      - `res_safe_first_ts[w]`: earliest t when L(w, t) > val_L_max OR causal A_pref(w, t) > tau_high_a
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
        "res_first_ts": res_first_ts,
        "res_safe_first_ts": res_safe_first_ts,
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Tail Score & Tie-Respecting FP Frontier Diagnostic
# ---------------------------------------------------------------------------

def tail_score_vectorized(
    val_a: np.ndarray, val_b: np.ndarray, te_a: np.ndarray, te_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized equivalent of `mstc_stage9_cpu_v2.tail_score` over all active TEST nodes."""
    va = np.sort(np.asarray(val_a, dtype=np.float64))
    vb = np.sort(np.asarray(val_b, dtype=np.float64))
    assert va.size > 0 and va.size == vb.size
    assert np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
    assert np.all(np.isfinite(te_a)) and np.all(np.isfinite(te_b))
    m = float(va.size + 1)
    idx_a = np.searchsorted(va, te_a, side="left")
    idx_b = np.searchsorted(vb, te_b, side="left")
    ua = -np.log((m - idx_a) / m)
    ub = -np.log((m - idx_b) / m)
    ab = np.sqrt(ua * ub)
    return ua, ab


def diagnostic_fast_with_scenarios(
    scores: np.ndarray,
    gt_mask: np.ndarray,
    scen_masks: dict[str, np.ndarray],
    budgets: tuple[int, ...] = (0, 5, 9, 20),
) -> dict[int, dict[str, int]]:
    """Exact tie-respecting equivalent of `mstc_stage9_cpu_v2.diagnostic` returning `(TP, FP, scenarios)`
    at each FP budget `k in budgets`. Accepts all tied nodes together atomically.
    """
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(gt_mask, dtype=bool)
    assert np.all(np.isfinite(sc))
    order = np.argsort(sc, kind="stable")[::-1]
    s_ord = sc[order]
    y_ord = y[order]

    max_b = max(budgets)
    best: dict[int, dict[str, int]] = {k: {"TP": 0, "FP": 0, "scenes": 0} for k in budgets}
    scen_names = list(scen_masks.keys())
    scen_ord = {sn: scen_masks[sn][order] for sn in scen_names}
    scen_hit = {sn: False for sn in scen_names}

    n = int(s_ord.size)
    t = 0
    f = 0
    i = 0
    while i < n:
        v = s_ord[i]
        j = i + 1
        while j < n and s_ord[j] == v:
            j += 1
        t += int(np.sum(y_ord[i:j]))
        f += (j - i) - int(np.sum(y_ord[i:j]))
        for sn in scen_names:
            if not scen_hit[sn] and bool(np.any(scen_ord[sn][i:j])):
                scen_hit[sn] = True
        if f > max_b:
            break
        n_sc = sum(1 for hit in scen_hit.values() if hit)
        for k in budgets:
            if f <= k and t > best[k]["TP"]:
                best[k] = {"TP": int(t), "FP": int(f), "scenes": int(n_sc)}
        i = j
    return best


# ---------------------------------------------------------------------------
# Strict Causal 900s Streaming Engine for Stage 9A Variants
# ---------------------------------------------------------------------------

def run_stage9a_streaming_variants(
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
    te_S_ts: dict[int, int],
    te_H_ts: dict[int, int],
    te_D_ts: dict[int, int],
    te_W_half_ts: dict[int, int],
    lut_A: dict[str, Any],
    lut_B: dict[str, Any],
    val_has_h: bool,
    thr_stream_valH_F: float,
    thr_g2_val_max: float,
    thr_B_q95: float,
    thr_B_max: float,
    val_A_sorted: np.ndarray,
    val_B_sorted: np.ndarray,
    val_L_max: float | None,
    res_first_ts: dict[int, int],
    res_safe_first_ts: dict[int, int],
    comp_ts_map: dict[str, dict[int, int]],
) -> dict[str, dict[int, int]]:
    """Strict 900s closed-window causal progression producing irreversible alert timestamp dicts
    for Stage 8A streaming baselines (S, anchor_F, anchor_F|G2) AND all Stage 9A 3-channel streaming variants!
    """
    ev_starts = win_B["ev_starts"]
    ev_ends = win_B["ev_ends"]
    win_close_ts = win_B["win_close_ts"]
    win_ptr = win_B["win_ptr"]
    wn_all = win_B["wn_all"]
    js_all = win_B["js_all"]
    n_win = int(win_B["n_windows"])

    s_items = sorted(te_S_ts.items(), key=lambda kv: (kv[1], kv[0]))
    h_items = sorted(te_H_ts.items(), key=lambda kv: (kv[1], kv[0]))
    w_items = sorted(te_W_half_ts.items(), key=lambda kv: (kv[1], kv[0]))
    s_ptr = h_ptr = w_ptr = 0
    n_s, n_h, n_w = len(s_items), len(h_items), len(w_items)

    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    peak_b = np.full(num_nodes, -1.0, dtype=np.float64)
    w_pref = np.zeros(num_nodes, dtype=np.int32)
    cand_g2_pref = np.zeros(num_nodes, dtype=bool)
    in_s_pref: set[int] = set()
    in_h_pref: set[int] = set()
    in_w_pref: set[int] = set()

    emit_S: dict[int, int] = {}
    emit_anchor_F: dict[int, int] = {}
    emit_W_gated: dict[int, int] = {}  # overlapping gated-W in stream_anchor_F
    emit_g2_A: dict[int, int] = {}
    emit_g2_Bfreq: dict[int, int] = {}
    emit_g2_dual_q95: dict[int, int] = {}
    emit_g2_dual_max: dict[int, int] = {}
    emit_g2_tail_AB: dict[int, int] = {}
    emit_g2_tail_agree: dict[int, int] = {}

    m_val = float(val_A_sorted.size + 1)
    log1000 = math.log(1000.0)
    log100 = math.log(100.0)

    max_sh_ts = max([ts for _, ts in s_items] + [ts for _, ts in h_items] + [ts for _, ts in w_items] + [-1])
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close:
        steps.append(-1)

    for step_idx in steps:
        if step_idx >= 0:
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
            active_in_win_set = set(wn.tolist()) if (in_h_pref or in_w_pref) else None
        else:
            t_close = int(max_sh_ts)
            wn = np.empty(0, dtype=np.int32)
            new_g2_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None

        new_s_w: list[tuple[int, int]] = []
        while s_ptr < n_s and s_items[s_ptr][1] <= t_close:
            nid, ts = s_items[s_ptr]
            in_s_pref.add(nid)
            new_s_w.append((nid, ts))
            s_ptr += 1

        new_h_w: list[tuple[int, int]] = []
        while h_ptr < n_h and h_items[h_ptr][1] <= t_close:
            nid, ts = h_items[h_ptr]
            in_h_pref.add(nid)
            new_h_w.append((nid, ts))
            h_ptr += 1

        new_w_w: list[tuple[int, int]] = []
        while w_ptr < n_w and w_items[w_ptr][1] <= t_close:
            nid, ts = w_items[w_ptr]
            in_w_pref.add(nid)
            new_w_w.append((nid, ts))
            w_ptr += 1

        # 1. Exact Stage 8A stream_S & stream_anchor_F
        for nid, ts in new_s_w:
            if nid not in emit_S:
                emit_S[nid] = ts
            if nid not in emit_anchor_F:
                emit_anchor_F[nid] = ts

        if (not in_s_pref) or (not val_has_h):
            for nid, ts in new_h_w:
                if nid not in emit_anchor_F:
                    emit_anchor_F[nid] = t_close
            for nid, ts in new_w_w:
                if nid not in emit_W_gated:
                    emit_W_gated[nid] = t_close
        else:
            cand_h = {nid for nid, _ in new_h_w}
            cand_w = {nid for nid, _ in new_w_w}
            if active_in_win_set is not None:
                cand_h |= (in_h_pref & active_in_win_set)
                cand_w |= (in_w_pref & active_in_win_set)
            need_f = [
                n for n in (cand_h | cand_w)
                if w_pref[n] >= 1 and np.isfinite(peak_a[n])
                and ((n not in in_s_pref and n not in emit_anchor_F) or (n in in_w_pref and n not in emit_W_gated))
            ]
            if need_f:
                arr_n = np.array(need_f, dtype=np.int64)
                za = _eval_lut_score(peak_a[arr_n], node_types[arr_n], w_pref[arr_n], lut_A)
                zb = _eval_lut_score(peak_b[arr_n], node_types[arr_n], w_pref[arr_n], lut_B)
                f_sc = 0.5 * za + 0.5 * zb
                hits = arr_n[f_sc > thr_stream_valH_F]
                for hnid in hits.tolist():
                    if hnid in in_h_pref and hnid not in in_s_pref and hnid not in emit_anchor_F:
                        emit_anchor_F[hnid] = t_close
                    if hnid in in_w_pref and hnid not in emit_W_gated:
                        emit_W_gated[hnid] = t_close

        # 2. Causal G2 supplement channels at closed window t_close
        if wn.size > 0 or new_g2_w.size > 0:
            g2_active_w = wn[cand_g2_pref[wn]]
            if new_g2_w.size > 0:
                g2_check = np.unique(np.concatenate([g2_active_w.astype(np.int64), new_g2_w]))
            else:
                g2_check = g2_active_w.astype(np.int64)
            if g2_check.size > 0:
                a_g2 = peak_a[g2_check]
                b_g2 = peak_b[g2_check]
                pass_a = a_g2 > thr_g2_val_max
                pass_b_max = b_g2 > thr_B_max
                pass_b_q95 = b_g2 > thr_B_q95

                for hnid in g2_check[pass_a].tolist():
                    if hnid not in emit_g2_A:
                        emit_g2_A[hnid] = t_close
                for hnid in g2_check[pass_b_max].tolist():
                    if hnid not in emit_g2_Bfreq:
                        emit_g2_Bfreq[hnid] = t_close
                for hnid in g2_check[pass_a & pass_b_q95].tolist():
                    if hnid not in emit_g2_dual_q95:
                        emit_g2_dual_q95[hnid] = t_close
                for hnid in g2_check[pass_a & pass_b_max].tolist():
                    if hnid not in emit_g2_dual_max:
                        emit_g2_dual_max[hnid] = t_close

                if np.any(pass_a):
                    sub_ids = g2_check[pass_a]
                    sub_a = a_g2[pass_a]
                    sub_b = b_g2[pass_a]
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, sub_a, side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, sub_b, side="left")) / m_val)
                    ab_s = np.sqrt(ua_s * ub_s)
                    for hnid in sub_ids[(ua_s >= log1000) | (ab_s >= log100)].tolist():
                        if hnid not in emit_g2_tail_AB:
                            emit_g2_tail_AB[hnid] = t_close
                    for hnid in sub_ids[ab_s >= log100].tolist():
                        if hnid not in emit_g2_tail_agree:
                            emit_g2_tail_agree[hnid] = t_close

    # 3. Causal Weak residual gating on emit_W_gated:
    #    An alert in W_gated emits at max(ts_W_gated, ts_residual_condition_first_met)!
    #    (Strictly causal: neither event is known before both conditions have fired!)
    emit_W_res: dict[int, int] = {}
    emit_W_resSafe: dict[int, int] = {}
    for w, t_wg in emit_W_gated.items():
        if val_L_max is None:
            emit_W_res[w] = t_wg
            emit_W_resSafe[w] = t_wg
        else:
            if w in res_first_ts:
                emit_W_res[w] = max(t_wg, res_first_ts[w])
            if w in res_safe_first_ts:
                emit_W_resSafe[w] = max(t_wg, res_safe_first_ts[w])

    # 4. Assemble streaming variants (exact earliest timestamp across active channels!)
    def _u(*dicts: dict[int, int]) -> dict[int, int]:
        out: dict[int, int] = {}
        for d in dicts:
            out = merge_emit_dicts(out, d)
        return out

    C_orig = comp_ts_map["C_orig"]
    C_r4m = comp_ts_map["C_R4_max"]
    C_r4m_rel = comp_ts_map["C_R4_max_coreRel"]
    C_r4m_abs = comp_ts_map["C_R4_max_coreAbs"]
    C_r4t2 = comp_ts_map["C_R4_top2"]
    C_r4t2_rel = comp_ts_map["C_R4_top2_coreRel"]
    C_r4t2_abs = comp_ts_map["C_R4_top2_coreAbs"]
    C_r4log_t2_abs = comp_ts_map["C_R4_log_top2_coreAbs"]

    return {
        # Exact Stage 8A streaming baselines
        "stream_S": emit_S,
        "stream_anchor_F": emit_anchor_F,
        "stream_anchor_F_plus_G2_val_max": _u(emit_anchor_F, emit_g2_A),
        # Single-channel streaming controls
        "stream_C_R4_top2": _u(C_r4t2, te_D_ts, emit_W_gated, emit_g2_A),
        "stream_C_R4_top2_coreAbs": _u(C_r4t2_abs, te_D_ts, emit_W_gated, emit_g2_A),
        "stream_W_residual": _u(C_orig, te_D_ts, emit_W_res, emit_g2_A),
        "stream_W_residual_safe": _u(C_orig, te_D_ts, emit_W_resSafe, emit_g2_A),
        "stream_G_Bfreq": _u(C_orig, te_D_ts, emit_W_gated, emit_g2_Bfreq),
        "stream_G_dual_q95": _u(C_orig, te_D_ts, emit_W_gated, emit_g2_dual_q95),
        "stream_G_dual_max": _u(C_orig, te_D_ts, emit_W_gated, emit_g2_dual_max),
        # Combined 3-channel streaming variants
        "stream_R4_core_W_residual_G": _u(C_r4m_rel, te_D_ts, emit_W_res, emit_g2_tail_AB),
        "stream_R4_max_coreAbs_W_resSafe_G_dual_q95": _u(C_r4m_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_q95),
        "stream_R4_max_coreAbs_W_resSafe_G_dual_max": _u(C_r4m_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_max),
        "stream_R4_max_coreRel_W_resSafe_G_dual_q95": _u(C_r4m_rel, te_D_ts, emit_W_resSafe, emit_g2_dual_q95),
        "stream_R4_max_coreRel_W_resSafe_G_dual_max": _u(C_r4m_rel, te_D_ts, emit_W_resSafe, emit_g2_dual_max),
        "stream_R4_top2_coreAbs_W_resSafe_G_dual_q95": _u(C_r4t2_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_q95),
        "stream_R4_top2_coreAbs_W_resSafe_G_dual_max": _u(C_r4t2_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_max),
        "stream_R4_top2_coreRel_W_resSafe_G_dual_q95": _u(C_r4t2_rel, te_D_ts, emit_W_resSafe, emit_g2_dual_q95),
        "stream_R4_top2_coreRel_W_resSafe_G_dual_max": _u(C_r4t2_rel, te_D_ts, emit_W_resSafe, emit_g2_dual_max),
        "stream_R4_top2_coreAbs_W_res_G_dual_max": _u(C_r4t2_abs, te_D_ts, emit_W_res, emit_g2_dual_max),
        "stream_R4_log_top2_coreAbs_W_resSafe_G_dual_q95": _u(C_r4log_t2_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_q95),
        "stream_R4_log_top2_coreAbs_W_resSafe_G_dual_max": _u(C_r4log_t2_abs, te_D_ts, emit_W_resSafe, emit_g2_dual_max),
        "stream_R4_top2_coreAbs_W_resSafe_G_Bfreq": _u(C_r4t2_abs, te_D_ts, emit_W_resSafe, emit_g2_Bfreq),
        "stream_R4_top2_coreAbs_W_resSafe_G_agree": _u(C_r4t2_abs, te_D_ts, emit_W_resSafe, emit_g2_tail_agree),
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Tests for Stage 9A Extensions
# ---------------------------------------------------------------------------

def run_stage9a_self_tests() -> dict[str, Any]:
    # 1. Verify tail_score_vectorized == mstc_stage9_cpu_v2.tail_score bit-for-bit
    rng = np.random.default_rng(202612219)
    va = rng.uniform(0.0, 10.0, size=500)
    vb = rng.uniform(0.0, 1.0, size=500)
    ta = rng.uniform(0.0, 12.0, size=80)
    tb = rng.uniform(0.0, 1.2, size=80)
    # Include exact ties with VAL
    ta[:5] = va[:5]
    tb[:5] = vb[:5]
    ua_v, ab_v = tail_score_vectorized(va, vb, ta, tb)
    ua_ref, ab_ref = s9v2.tail_score(
        va.tolist(), vb.tolist(),
        {i: float(ta[i]) for i in range(80)},
        {i: float(tb[i]) for i in range(80)},
        list(range(80)),
    )
    for i in range(80):
        assert abs(ua_v[i] - ua_ref[i]) < 1e-12
        assert abs(ab_v[i] - ab_ref[i]) < 1e-12

    # 2. Verify diagnostic_fast_with_scenarios == mstc_stage9_cpu_v2.diagnostic bit-for-bit
    sc_d = np.array([10.0, 8.0, 8.0, 5.0, 5.0, 5.0, 1.0, 0.0], dtype=np.float64)
    gt_d = np.array([True, True, False, True, False, False, True, False], dtype=bool)
    sc_m = {"s0": np.array([True, False, False, False, False, False, False, False]),
            "s1": np.array([False, True, False, True, False, False, True, False])}
    d_ref = s9v2.diagnostic({i: float(sc_d[i]) for i in range(8)}, {0, 1, 3, 6}, budgets=(0, 1, 3, 5))
    d_fast = diagnostic_fast_with_scenarios(sc_d, gt_d, sc_m, budgets=(0, 1, 3, 5))
    for k in (0, 1, 3, 5):
        assert (d_fast[k]["TP"], d_fast[k]["FP"]) == d_ref[k], f"diag mismatch at {k}: {d_fast[k]} vs {d_ref[k]}"

    # 3. Verify run_w_residual_stream matches mstc_stage9_cpu_v2.weak_residual bit-for-bit!
    t0 = 1_550_000_000_000_000_000
    tids = np.array([1, 2, 3, 4], dtype=np.int64)
    evs_s = np.array([0, 0, 0], dtype=np.int64)
    evs_d = np.array([1, 2, 3], dtype=np.int64)
    evs_t = np.array([t0, t0 + 100 * 1_000_000_000, t0 + 200 * 1_000_000_000], dtype=np.int64)
    evs_b = np.array([4.0, 3.0, 2.0], dtype=np.float64)  # q=1.0 -> exc=[3, 2, 1]
    res_w = run_w_residual_stream(
        ev_indices=np.arange(3, dtype=np.int64),
        src=evs_s, dst=evs_d, t_ns=evs_t, b_e=evs_b, a_u=evs_b, a_v=evs_b,
        node_tids=tids, q_val=1.0, val_L_max=0.5, tau_high_a=5.0,
    )
    # At t2 (dt=200s from t0, 100s from t1): contribs for node 0 are [3*exp(-200/900), 2*exp(-100/900), 1.0]
    c_t1 = [3.0 * math.exp(-100.0 / 900.0), 2.0]
    c_t2 = [3.0 * math.exp(-200.0 / 900.0), 2.0 * math.exp(-100.0 / 900.0), 1.0]
    expected_L = max(s9v2.weak_residual(c_t1), s9v2.weak_residual(c_t2))
    assert abs(res_w["entity_L_peak"][0] - expected_L) < 1e-12
    assert res_w["res_first_ts"][0] == int(evs_t[1])

    # 4. Fuzz test lazy max-heap branch (n_pairs > 16) vs brute-force weak_residual!
    n_f = 120
    tids_f = np.arange(40, dtype=np.int64)
    f_src = np.zeros(n_f, dtype=np.int64)
    f_dst = rng.integers(1, 35, size=n_f, dtype=np.int64)
    f_t = t0 + np.cumsum(rng.integers(0, 30, size=n_f, dtype=np.int64)) * 1_000_000_000
    f_b = rng.uniform(1.1, 8.0, size=n_f)
    res_f = run_w_residual_stream(
        ev_indices=np.arange(n_f, dtype=np.int64),
        src=f_src, dst=f_dst, t_ns=f_t, b_e=f_b, a_u=f_b, a_v=f_b,
        node_tids=tids_f, q_val=1.0,
    )
    bf_max_L = 0.0
    for i in range(n_f):
        ti = int(f_t[i])
        pair_best: dict[int, float] = {}
        for j in range(i + 1):
            dt = ti - int(f_t[j])
            if dt <= W_TICKS:
                c = math.exp(-dt / float(W_TICKS)) * (float(f_b[j]) - 1.0)
                pk = int(f_dst[j])
                if pk not in pair_best or c > pair_best[pk]:
                    pair_best[pk] = c
        if len(pair_best) >= 2:
            bf_max_L = max(bf_max_L, s9v2.weak_residual(list(pair_best.values())))
    assert abs(res_f["entity_L_peak"][0] - bf_max_L) < 1e-11, f"Fuzz L mismatch: {res_f['entity_L_peak'][0]} vs {bf_max_L}"

    return {
        "tail_score_vectorized_parity": True,
        "diagnostic_fast_parity": True,
        "w_residual_stream_parity": True,
        "w_residual_maxheap_fuzz_parity": True,
    }


# ---------------------------------------------------------------------------
# Stage 8A Reference Loader (for Bit-Exact Reconciliation)
# ---------------------------------------------------------------------------

def load_stage8a_refs() -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[tuple[str, str, int], dict[str, Any]]]:
    r_off: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (STAGE8_DIR / "replay30.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["row_type"] == "cell":
                r_off[(row["method"], row["dataset"], int(row["seed"]))] = row
    r_st: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (STAGE8_DIR / "stage8a_floor_and_stream.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["row_type"] == "cell" and row["control_track"] == "strict_streaming_online":
                r_st[(row["method"], row["dataset"], int(row["seed"]))] = row
    return r_off, r_st


# ---------------------------------------------------------------------------
# Per-Dataset Execution Engine
# ---------------------------------------------------------------------------

def eval_set_full(
    pred_nids: set[int],
    gt_nids: set[int],
    eval_universe: int,
    scen_list: list[set[int]],
) -> dict[str, Any]:
    ev = s9v2.evaluate(pred_nids, gt_nids, eval_universe, scen_list)
    p = ev["precision"]
    r = ev["recall"]
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    return {
        "TP": int(ev["TP"]),
        "FP": int(ev["FP"]),
        "FN": int(ev["FN"]),
        "TN": int(ev["TN"]),
        "n_alerts": int(ev["TP"] + ev["FP"]),
        "Precision": round(float(p), 6),
        "Recall": round(float(r), 6),
        "F1": round(float(f1), 6),
        "MCC": round(float(ev["MCC"]), 6),
        "n_scenarios_detected": int(ev["scenes"]),
        "n_scenarios_total": len(scen_list),
        "nonempty_fp9": int(ev["nonempty_fp9"]),
    }


def eval_stream_full(
    emit_ts: dict[int, int],
    gt_nids: set[int],
    eval_universe: int,
    scen_list: list[set[int]],
    dataset_first_gt_ts: int,
) -> dict[str, Any]:
    m = eval_set_full(set(emit_ts.keys()), gt_nids, eval_universe, scen_list)
    tp_nids = set(emit_ts.keys()) & gt_nids
    first_tp_ts = min((emit_ts[w] for w in tp_nids if emit_ts[w] >= 0), default=None)
    delay_sec = round((first_tp_ts - dataset_first_gt_ts) / 1e9, 3) if first_tp_ts is not None else None
    m["first_tp_ts_ns"] = int(first_tp_ts) if first_tp_ts is not None else None
    m["first_hit_delay_sec"] = delay_sec
    m["hit_any_gt"] = int(first_tp_ts is not None)
    return m


def run_dataset_stage9a(
    *,
    ds: str,
    seeds_to_run: tuple[int, ...],
    manifest: dict[str, Any],
    s8_off: dict[tuple[str, str, int], dict[str, Any]],
    s8_st: dict[tuple[str, str, int], dict[str, Any]],
    save_ckpt: bool = True,
) -> dict[str, Any]:
    ds_t0 = perf_counter()
    cdir = P3_ROOT / "cache" / ds
    truth = load_dataset_truth(ds, manifest)
    gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
    gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
    eval_universe = int(gt_info["fused_test_active_universe_size"])
    n_gt_active = len(gt_nids)
    scen_sets = {
        Path(sn).stem: set(int(x) for x in sinfo["in_fused_test_nids"])
        for sn, sinfo in gt_info["scenarios"].items()
    }
    scen_list = [scen_sets[sn] for sn in sorted(scen_sets.keys())]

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
    val_t_min = int(val_t[0]) if val_t.size > 0 else 0

    # Permutation mapping te_active order -> canonical truth["nids"] order for unified ADP!
    canon_perm = np.searchsorted(te_active, truth["nids"])
    assert np.array_equal(te_active[canon_perm], truth["nids"])

    gt_arr = np.array(sorted(gt_nids), dtype=np.int64)
    gt_ev_mask = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
    dataset_first_gt_ts = int(te_t[int(np.flatnonzero(gt_ev_mask)[0])])
    del gt_ev_mask

    val_types = node_types[val_active]
    te_types = node_types[te_active]
    gt_mask = _to_active_mask(gt_nids, te_active)
    scen_masks = {sn: _to_active_mask(s_nids, te_active) for sn, s_nids in scen_sets.items()}

    # Load frozen Stage 7 Signal B (B_freq) & compute windowed Signal B ONCE per dataset for streaming
    with np.load(STAGE7_DIR / "cache" / f"signal_B_{ds}.npz") as z:
        val_B = z["val_B"]
        val_w = z["val_w"]
        te_B = z["test_B"]
        te_w = z["test_w"]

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

    cal_B = calibrate_channel_floor_safe(
        x_val=val_B, t_val=val_types, w_val=val_w,
        x_test=te_B, t_test=te_types, w_test=te_w, min_n=100, floor_ratio=0.0,
    )

    val_gu = gamma_lut[val_src]
    val_gv = gamma_lut[val_dst]
    val_sqrt_g = np.sqrt(val_gu * val_gv)
    val_B_sorted = np.sort(val_B.astype(np.float64, copy=False))
    te_nid_to_pos = {int(n): i for i, n in enumerate(te_active.tolist())}

    seed_results: list[dict[str, Any]] = []
    for seed in seeds_to_run:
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

        # 1. VAL scores & G2 track
        val_sc32 = load_chunked_scores(rdir / "eval/val_scores")
        val_sc64 = val_sc32.astype(np.float64, copy=False)
        val_pos = val_sc64 > 0.0
        val_au = np.where(val_pos, val_sc64 * val_gu, val_sc64)
        val_av = np.where(val_pos, val_sc64 * val_gv, val_sc64)
        val_b = np.where(val_pos, val_sc64 * val_sqrt_g, val_sc64)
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

        # 2. TEST scores -> te_A, cand_g2, prefiltered events (b_e > q_val_g2)
        te_sc32 = load_chunked_scores(rdir / "eval/test_scores")
        te_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))
        peak_a_te = np.full(num_nodes, -np.inf, dtype=np.float64)
        cand_g2_nodes = np.zeros(num_nodes, dtype=bool)
        pf_idx_parts: list[np.ndarray] = []
        pf_b_parts: list[np.ndarray] = []
        pf_au_parts: list[np.ndarray] = []
        pf_av_parts: list[np.ndarray] = []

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

        # 3. Exact 6C calibration & D_A / W_half reconstruction (G2 track)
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
        ent_U_val = val_dw1["W"]["entity_U_valid_peak"]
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

        # 4. Calibrate Signal A (original & 0.25-floor) -> exact anchor_F & overlapping W, G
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
        n_val_H = int(val_H_idx.size)
        thr_valH_F = float(np.max(val_F[val_H_idx])) if n_val_H >= 1 else None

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
        anchor_F_set = C_set | D_set | W_set

        # G2_val_max(A) & pool B_freq thresholds (on VAL_cand_g2)
        val_cand_g2_mask = _to_active_mask(val_self_set, val_active)
        n_val_cand_g2 = int(val_cand_g2_mask.sum())
        if n_val_cand_g2 > 0:
            thr_g2_val_max = float(np.max(val_A[val_cand_g2_mask]))
            thr_B_q95 = float(np.quantile(val_B[val_cand_g2_mask], 0.95))
            thr_B_max = float(np.max(val_B[val_cand_g2_mask]))
        else:
            thr_g2_val_max = tau_high_a
            thr_B_q95 = float(np.quantile(val_B, 0.95))
            thr_B_max = float(np.max(val_B))

        supp_g2_mask = cand_g2_mask & (te_A > thr_g2_val_max)
        G_set = set(te_active[supp_g2_mask].tolist())
        ref_set = anchor_F_set | G_set

        # BIT-EXACT STAGE 8A RECONCILIATION ASSERTS!
        for mkey, pset in (
            ("S", S_set),
            ("anchor_F", anchor_F_set),
            ("anchor_F_plus_G2_val_max", ref_set),
        ):
            ev_chk = eval_set_full(pset, gt_nids, eval_universe, scen_list)
            ref8 = s8_off[(mkey, ds, seed)]
            assert ev_chk["TP"] == int(ref8["TP"]) and ev_chk["FP"] == int(ref8["FP"]), (
                f"Stage 8A offline parity fail {ds} S{seed} {mkey}: got {ev_chk['TP']}/{ev_chk['FP']} vs {ref8['TP']}/{ref8['FP']}"
            )
            assert abs(ev_chk["MCC"] - float(ref8["MCC"])) < 1e-5

        # 5. Four-source overlapping accounting + C pure benign vs mixed split
        bitmask_counts: dict[str, dict[str, int]] = {}
        for bm, bname in SOURCE_BITS:
            bitmask_counts[bname] = {"TP": 0, "FP": 0, "total": 0}
        for w in ref_set:
            bm = (1 if w in C_set else 0) | (2 if w in D_set else 0) | (4 if w in W_set else 0) | (8 if w in G_set else 0)
            bname = dict(SOURCE_BITS)[bm]
            is_gt = w in gt_nids
            bitmask_counts[bname]["TP" if is_gt else "FP"] += 1
            bitmask_counts[bname]["total"] += 1

        # Unique TP/FP when turning off ONLY each source (leave-one-out)
        src_sets = {"C": C_set, "D": D_set, "W": W_set, "G": G_set}
        source_loo: dict[str, dict[str, int]] = {}
        for sn in ("C", "D", "W", "G"):
            others = set().union(*(src_sets[k] for k in ("C", "D", "W", "G") if k != sn))
            uniq = src_sets[sn] - others
            source_loo[sn] = {
                "total_TP": len(src_sets[sn] & gt_nids),
                "total_FP": len(src_sets[sn] - gt_nids),
                "unique_TP": len(uniq & gt_nids),
                "unique_FP": len(uniq - gt_nids),
            }

        # Split C into pure benign components (0 GT in component) vs mixed components (>=1 GT)
        passed_sgs = [sg for sg in g2_test_sgs if compute_component_scores(sg)["R3"] > t_floor_tau]
        c_mixed_nodes: set[int] = set()
        c_pure_benign_nodes: set[int] = set()
        n_comp_pure_benign = 0
        n_comp_mixed = 0
        for sg in passed_sgs:
            an_s = {int(x) for x in sg["active_nodes"]}
            if an_s & gt_nids:
                n_comp_mixed += 1
                c_mixed_nodes |= an_s
            else:
                n_comp_pure_benign += 1
                c_pure_benign_nodes |= an_s
        c_fp_all = C_set - gt_nids
        c_fp_mixed = c_fp_all & c_mixed_nodes
        c_fp_pure = c_fp_all - c_mixed_nodes  # exclusively in pure benign components
        c_uniq_fp = (C_set - (D_set | W_set | G_set)) - gt_nids
        c_breakdown = {
            "n_comp_passed_R3": len(passed_sgs),
            "n_comp_pure_benign": n_comp_pure_benign,
            "n_comp_mixed": n_comp_mixed,
            "C_fp_total": len(c_fp_all),
            "C_fp_pure_benign": len(c_fp_pure),
            "C_fp_mixed_nongt": len(c_fp_mixed),
            "C_unique_fp_pure_benign": len(c_uniq_fp - c_mixed_nodes),
            "C_unique_fp_mixed_nongt": len(c_uniq_fp & c_mixed_nodes),
        }

        # 6. Component in-group node peaks + R4_max / R4_top2 / core_rel / core_abs
        te_A_map = {int(n): float(v) for n, v in zip(te_active.tolist(), te_A.tolist())}
        te_B_map = {int(n): float(v) for n, v in zip(te_active.tolist(), te_B.tolist())}
        val_comp_recs = extract_component_node_peaks(
            g2_val_sgs, val_src, val_dst, val_t, val_sc32, gamma_lut, tau_ev_g2
        )
        test_comp_recs_all = extract_component_node_peaks(
            g2_test_sgs, te_src, te_dst, te_t, te_sc32, gamma_lut, tau_ev_g2, fallback_A_by_nid=te_A_map
        )
        test_comp_recs_pass = [rec for rec in test_comp_recs_all if rec["R3"] > t_floor_tau]
        assert set().union(*(set(r["d"].keys()) for r in test_comp_recs_pass)) == C_set

        val_groups_v2 = [(r["R3"], r["d"]) for r in val_comp_recs]
        test_groups_v2 = [(r["R3"], r["d"]) for r in test_comp_recs_pass]
        r4_thrs = compute_val_r4_top2_thresholds(val_comp_recs, val_t_min, ab_cal, tau_high_h0)
        abs_core_floor = max(tau_ev_g2, 0.5 * tau_high_a)

        r4_max_cut = None if math.isnan(r4_thrs["R4_val_comp_max"]) else r4_thrs["R4_val_comp_max"]
        r4log_max_cut = None if math.isnan(r4_thrs["R4_log_val_comp_max"]) else r4_thrs["R4_log_val_comp_max"]
        r4_top2_cut = r4_thrs["R4_top2_floor"]
        r4log_top2_cut = r4_thrs["R4_log_top2_floor"]
        r4_top2_raw_cut = r4_thrs["R4_top2_raw"]

        # Build pruned component sets + causal settlement timestamps
        C_orig_s, C_orig_ts = prune_components_custom(test_comp_recs_pass, mode="R3", cut=None, core_rule="none", abs_floor=abs_core_floor)
        C_r4m, C_r4m_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_max_cut, core_rule="none", abs_floor=abs_core_floor)
        C_r4m_rel, C_r4m_rel_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_max_cut, core_rule="rel", abs_floor=abs_core_floor)
        C_r4m_abs, C_r4m_abs_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_max_cut, core_rule="abs", abs_floor=abs_core_floor)
        C_r4m_abs3, _ = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_max_cut, core_rule="abs_gt3", abs_floor=abs_core_floor)
        C_core_abs, _ = prune_components_custom(test_comp_recs_pass, mode="R3", cut=None, core_rule="abs", abs_floor=abs_core_floor)
        C_r4t2, C_r4t2_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_top2_cut, core_rule="none", abs_floor=abs_core_floor)
        C_r4t2_raw, _ = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_top2_raw_cut, core_rule="none", abs_floor=abs_core_floor)
        C_r4t2_rel, C_r4t2_rel_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_top2_cut, core_rule="rel", abs_floor=abs_core_floor)
        C_r4t2_abs, C_r4t2_abs_ts = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_top2_cut, core_rule="abs", abs_floor=abs_core_floor)
        C_r4t2_abs3, _ = prune_components_custom(test_comp_recs_pass, mode="R4", cut=r4_top2_cut, core_rule="abs_gt3", abs_floor=abs_core_floor)
        C_r4log_t2, _ = prune_components_custom(test_comp_recs_pass, mode="R4_log", cut=r4log_top2_cut, core_rule="none", abs_floor=abs_core_floor)
        C_r4log_t2_abs, C_r4log_t2_abs_ts = prune_components_custom(test_comp_recs_pass, mode="R4_log", cut=r4log_top2_cut, core_rule="abs", abs_floor=abs_core_floor)

        # 7. Weak multi-template residual L(v) on VAL & TEST
        val_res_stream = run_w_residual_stream(
            ev_indices=val_pf_idx,
            src=val_src[val_pf_idx], dst=val_dst[val_pf_idx], t_ns=val_t[val_pf_idx],
            b_e=val_b[val_pf_idx], a_u=val_au[val_pf_idx], a_v=val_av[val_pf_idx],
            node_tids=node_tids, q_val=q_val_g2,
        )
        # Sanity parity: entity_A_peak from residual stream must match Stage 6C ent_A_val!
        assert set(val_res_stream["entity_A_peak"].keys()) == set(ent_A_val.keys())
        val_residual = val_res_stream["entity_L_peak"]
        val_L_max = max(val_residual.values(), default=None)

        te_res_stream = run_w_residual_stream(
            ev_indices=te_pf_idx,
            src=te_src[te_pf_idx], dst=te_dst[te_pf_idx], t_ns=te_t[te_pf_idx],
            b_e=te_pf_b, a_u=te_pf_au, a_v=te_pf_av,
            node_tids=node_tids, q_val=q_val_g2,
            val_L_max=val_L_max, tau_high_a=tau_high_a,
        )
        test_residual = te_res_stream["entity_L_peak"]
        # Ensure every node in W has an entry in test_residual (0.0 if missing)
        test_residual_for_v2 = {w: float(test_residual.get(w, 0.0)) for w in (W_set | set(test_residual.keys()))}

        W_res_set = set(W_set) if val_L_max is None else {w for w in W_set if test_residual.get(w, 0.0) > val_L_max}
        W_resSafe_set = (
            set(W_set)
            if val_L_max is None
            else {w for w in W_set if (test_residual.get(w, 0.0) > val_L_max) or (te_A_map[w] > tau_high_a)}
        )

        # 8. Tail scores + original mstc_stage9_cpu_v2 variants() & weak_extra() + G_dual / G_Bfreq
        ua_vec, ab_vec = tail_score_vectorized(val_A, val_B, te_A, te_B)
        wg_ids = sorted(W_set | G_set)
        ua_wg, ab_wg = s9v2.tail_score(val_A.tolist(), val_B.tolist(), te_A_map, te_B_map, wg_ids)
        for nid in wg_ids:
            pos_n = te_nid_to_pos[nid]
            assert abs(ua_wg[nid] - float(ua_vec[pos_n])) < 1e-12
            assert abs(ab_wg[nid] - float(ab_vec[pos_n])) < 1e-12

        v2_runs, v2_r4_thr = s9v2.variants(test_groups_v2, val_groups_v2, D_set, W_set, G_set, ua_wg, ab_wg)
        v2_extra, v2_L_cut = s9v2.weak_extra(
            test_groups_v2, val_groups_v2, D_set, W_set, G_set, ua_wg, ab_wg, val_residual, test_residual_for_v2
        )
        assert v2_runs["reference"] == ref_set
        assert v2_runs["component_R4"] == (C_r4m | D_set | W_set | G_set)
        assert v2_runs["component_R4_core"] == (C_r4m_rel | D_set | W_set | G_set)
        assert v2_extra["W_residual"] == (C_set | D_set | W_res_set | G_set)

        # Channel 3 controls: G2_val_max(B_freq) replacement & G_dual inside G
        G_Bfreq_set = set(te_active[cand_g2_mask & (te_B > thr_B_max)].tolist())
        G_dual_q95_set = {w for w in G_set if te_B_map[w] > thr_B_q95}
        G_dual_max_set = {w for w in G_set if te_B_map[w] > thr_B_max}
        G_tail_agree = {w for w in G_set if ab_wg[w] >= math.log(100.0)}

        # Assemble FULL offline ablation map (all v2 original + all 3 mandatory controls + joint combinations)
        ablation_sets: dict[str, set[int]] = {
            # Reference baselines
            "S": S_set,
            "anchor_F": anchor_F_set,
            # Original mstc_stage9_cpu_v2 variants() (10)
            **v2_runs,
            # Original mstc_stage9_cpu_v2 weak_extra() (3)
            **v2_extra,
            # Control 1: Strong channel R4_top2 / R4_log_top2 / core_abs
            "C_R4_top2": C_r4t2 | D_set | W_set | G_set,
            "C_R4_top2_raw": C_r4t2_raw | D_set | W_set | G_set,
            "C_R4_log_top2": C_r4log_t2 | D_set | W_set | G_set,
            "C_core_abs": C_core_abs | D_set | W_set | G_set,
            "C_R4_max_coreAbs": C_r4m_abs | D_set | W_set | G_set,
            "C_R4_max_coreAbs_gt3": C_r4m_abs3 | D_set | W_set | G_set,
            "C_R4_top2_coreRel": C_r4t2_rel | D_set | W_set | G_set,
            "C_R4_top2_coreAbs": C_r4t2_abs | D_set | W_set | G_set,
            "C_R4_top2_coreAbs_gt3": C_r4t2_abs3 | D_set | W_set | G_set,
            "C_R4_log_top2_coreAbs": C_r4log_t2_abs | D_set | W_set | G_set,
            # Control 2: Weak channel safe residual
            "W_residual_safe": C_set | D_set | W_resSafe_set | G_set,
            # Control 3: G2 channel replacement & dual-view pool gates
            "G_Bfreq_replace": C_set | D_set | W_set | G_Bfreq_set,
            "G_dual_q95": C_set | D_set | W_set | G_dual_q95_set,
            "G_dual_max": C_set | D_set | W_set | G_dual_max_set,
            "G_tail_agree": C_set | D_set | W_set | G_tail_agree,
            # Combined 3-channel solutions (all key pairings)
            "R4_max_coreAbs_W_resSafe_G_dual_q95": C_r4m_abs | D_set | W_resSafe_set | G_dual_q95_set,
            "R4_max_coreAbs_W_resSafe_G_dual_max": C_r4m_abs | D_set | W_resSafe_set | G_dual_max_set,
            "R4_max_coreRel_W_resSafe_G_dual_q95": C_r4m_rel | D_set | W_resSafe_set | G_dual_q95_set,
            "R4_max_coreRel_W_resSafe_G_dual_max": C_r4m_rel | D_set | W_resSafe_set | G_dual_max_set,
            "R4_top2_coreAbs_W_resSafe_G_dual_q95": C_r4t2_abs | D_set | W_resSafe_set | G_dual_q95_set,
            "R4_top2_coreAbs_W_resSafe_G_dual_max": C_r4t2_abs | D_set | W_resSafe_set | G_dual_max_set,
            "R4_top2_coreRel_W_resSafe_G_dual_q95": C_r4t2_rel | D_set | W_resSafe_set | G_dual_q95_set,
            "R4_top2_coreRel_W_resSafe_G_dual_max": C_r4t2_rel | D_set | W_resSafe_set | G_dual_max_set,
            "R4_top2_coreAbs_W_res_G_dual_max": C_r4t2_abs | D_set | W_res_set | G_dual_max_set,
            "R4_log_top2_coreAbs_W_resSafe_G_dual_q95": C_r4log_t2_abs | D_set | W_resSafe_set | G_dual_q95_set,
            "R4_log_top2_coreAbs_W_resSafe_G_dual_max": C_r4log_t2_abs | D_set | W_resSafe_set | G_dual_max_set,
            "R4_top2_coreAbs_W_resSafe_G_Bfreq": C_r4t2_abs | D_set | W_resSafe_set | G_Bfreq_set,
            "R4_top2_coreAbs_W_resSafe_G_agree": C_r4t2_abs | D_set | W_resSafe_set | G_tail_agree,
        }
        ablation_metrics = {
            mname: eval_set_full(pset, gt_nids, eval_universe, scen_list)
            for mname, pset in ablation_sets.items()
        }

        # 9. Continuous scores -> Post-hoc FP <= 0/5/9/20 frontier + 9C Unified ADP/AP!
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

        # Lightweight leak-free 3-channel continuous ranking scores (zero training, purely VAL-scaled):
        #   - u_A_ext preserves tail resolution strictly above max(val_A)
        #   - J = sqrt(u_A * u_B) adds cross-view behavioral agreement
        #   - log1p(comp_R4_core_ratio) elevates core nodes of R4 components
        #   - log1p(L / val_L_max) elevates multi-template weak-channel hubs
        val_A_max_all = float(np.max(val_A))
        l_scale = float(val_L_max) if (val_L_max is not None and val_L_max > 1e-9) else 1.0
        l_ratio = (L_vec / l_scale) if (val_L_max is not None and val_L_max > 1e-9) else np.zeros_like(L_vec)
        u_A_ext = ua_vec + np.log1p(np.maximum(0.0, te_A - val_A_max_all) / max(tau_ev_g2, 1e-6))
        mstc_9a_rank = u_A_ext + 0.5 * ab_vec + 2.0 * np.log1p(comp_R4_core_ratio) + np.log1p(l_ratio)
        mstc_9a_rank_rawA = (
            np.log1p(np.maximum(0.0, te_A) / max(tau_ev_g2, 1e-6))
            + 0.25 * ab_vec
            + 2.0 * np.log1p(comp_R4_core_ratio)
            + np.log1p(l_ratio)
        )

        cont_scores: dict[str, np.ndarray] = {
            "A": te_A,
            "ZA_floor": cal_A_fl["zt_rank"],
            "B_freq": te_B,
            "J": ab_vec,
            "L": L_vec,
            "comp_R4": comp_R4_vec,
            "comp_R4_log": comp_R4log_vec,
            "MSTC_9A_rank": mstc_9a_rank,
            "MSTC_9A_rank_rawA": mstc_9a_rank_rawA,
        }

        fp_frontier: dict[str, dict[int, dict[str, int]]] = {}
        adp_cell_records: list[dict[str, Any]] = []
        for sname, svec in cont_scores.items():
            fp_frontier[sname] = diagnostic_fast_with_scenarios(svec, gt_mask, scen_masks, budgets=(0, 5, 9, 20))
            if sname in ("A", "ZA_floor", "B_freq", "J", "L", "comp_R4", "MSTC_9A_rank", "MSTC_9A_rank_rawA"):
                s_canon = svec[canon_perm]
                adp_m = compute_pidsmaker_adp_exact(
                    s_canon, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
                )
                adp_cell_records.append(
                    {
                        "score_name": sname,
                        "dataset": ds,
                        "seed": seed,
                        "eval_universe": eval_universe,
                        "n_gt_active": n_gt_active,
                        "n_scenarios": len(scen_list),
                        "score_available": True,
                        "uuid_coverage_rate": 1.0,
                        **adp_m,
                    }
                )

        # 10. Strict 900s Closed-Window Causal Streaming Control
        val_stream_cal = _advance_split_windows_causal(
            num_nodes=num_nodes, node_types=node_types,
            src=val_src, dst=val_dst, gamma_lut=gamma_lut, ev_scores=val_sc32,
            win_B=win_B_val, tau_ev_g2=tau_ev_g2,
            s_first_ts=val_S_ts, h_first_ts=val_H_ts,
            lut_A=cal_A["lut"], lut_B=cal_B["lut"],
            lut_A_fl=cal_A_fl["lut"], lut_B_fl=cal_B["lut"],
            mode="val_calibrate",
        )
        val_A_sorted = np.sort(val_A.astype(np.float64, copy=False))
        comp_ts_map = {
            "C_orig": C_orig_ts,
            "C_R4_max": C_r4m_ts,
            "C_R4_max_coreRel": C_r4m_rel_ts,
            "C_R4_max_coreAbs": C_r4m_abs_ts,
            "C_R4_top2": C_r4t2_ts,
            "C_R4_top2_coreRel": C_r4t2_rel_ts,
            "C_R4_top2_coreAbs": C_r4t2_abs_ts,
            "C_R4_log_top2_coreAbs": C_r4log_t2_abs_ts,
        }
        stream_emits = run_stage9a_streaming_variants(
            num_nodes=num_nodes, node_types=node_types,
            src=te_src, dst=te_dst, gamma_lut=gamma_lut, ev_scores=te_sc32,
            win_B=win_B_test, tau_ev_g2=tau_ev_g2, tau_high_a=tau_high_a,
            te_S_ts=te_S_ts, te_H_ts=te_H_ts, te_D_ts=te_D_ts, te_W_half_ts=te_W_half_ts,
            lut_A=cal_A["lut"], lut_B=cal_B["lut"],
            val_has_h=bool(val_stream_cal["has_val_h"]),
            thr_stream_valH_F=float(val_stream_cal["thr_valH_max_F"]),
            thr_g2_val_max=thr_g2_val_max,
            thr_B_q95=thr_B_q95, thr_B_max=thr_B_max,
            val_A_sorted=val_A_sorted, val_B_sorted=val_B_sorted,
            val_L_max=val_L_max,
            res_first_ts=te_res_stream["res_first_ts"],
            res_safe_first_ts=te_res_stream["res_safe_first_ts"],
            comp_ts_map=comp_ts_map,
        )
        del val_sc32, val_sc64, val_pos, val_au, val_av, val_b, te_sc32
        del te_pf_idx, te_pf_b, te_pf_au, te_pf_av

        stream_metrics = {
            sm: eval_stream_full(em_d, gt_nids, eval_universe, scen_list, dataset_first_gt_ts)
            for sm, em_d in stream_emits.items()
        }
        # BIT-EXACT STAGE 8A STREAMING RECONCILIATION ASSERTS!
        for sm_key in ("stream_S", "stream_anchor_F", "stream_anchor_F_plus_G2_val_max"):
            st_ref = s8_st[(sm_key, ds, seed)]
            got_st = stream_metrics[sm_key]
            assert got_st["TP"] == int(st_ref["TP"]) and got_st["FP"] == int(st_ref["FP"]), (
                f"Stage 8A stream parity fail {ds} S{seed} {sm_key}: got {got_st['TP']}/{got_st['FP']} vs {st_ref['TP']}/{st_ref['FP']}"
            )

        cell_elapsed = round(perf_counter() - cell_t0, 3)
        cell_rec = {
            "dataset": ds,
            "seed": seed,
            "eval_universe": eval_universe,
            "n_gt_active": n_gt_active,
            "n_scenarios_total": len(scen_list),
            "thresholds": {
                "tau_ev_g2": round(tau_ev_g2, 6),
                "tau_high_a": round(tau_high_a, 6),
                "t_floor_tau": round(t_floor_tau, 6),
                "abs_core_floor": round(abs_core_floor, 6),
                "r4_max_cut": None if r4_max_cut is None else round(r4_max_cut, 6),
                "r4_top2_cut": round(r4_top2_cut, 6),
                "r4log_top2_cut": round(r4log_top2_cut, 6),
                "val_L_max": None if val_L_max is None else round(val_L_max, 6),
                "thr_g2_val_max": round(thr_g2_val_max, 6),
                "thr_B_q95": round(thr_B_q95, 6),
                "thr_B_max": round(thr_B_max, 6),
                "n_val_cand_g2": n_val_cand_g2,
                "n_val_comp": len(val_comp_recs),
            },
            "source_bitmasks": bitmask_counts,
            "source_loo": source_loo,
            "c_breakdown": c_breakdown,
            "ablations": ablation_metrics,
            "fp_frontier": {sn: {str(k): v for k, v in fv.items()} for sn, fv in fp_frontier.items()},
            "stream": stream_metrics,
            "adp_records": adp_cell_records,
            "cell_elapsed_sec": cell_elapsed,
            "peak_rss_mib": peak_rss_mib(),
        }
        seed_results.append(cell_rec)

        m_ref = ablation_metrics["reference"]
        m_j1 = ablation_metrics["R4_top2_coreAbs_W_resSafe_G_dual_q95"]
        m_j2 = ablation_metrics["R4_top2_coreAbs_W_resSafe_G_dual_max"]
        m_v2 = ablation_metrics["R4_core_W_residual_G"]
        adp_a = next(x["adp_pidsmaker"] for x in adp_cell_records if x["score_name"] == "A")
        adp_9 = next(x["adp_pidsmaker"] for x in adp_cell_records if x["score_name"] == "MSTC_9A_rank")
        print(
            f"[9A CELL] {ds:14s} S{seed} ({cell_elapsed:.2f}s, {cell_rec['peak_rss_mib']:.0f}MiB) | "
            f"ref={m_ref['TP']}/{m_ref['FP']}({m_ref['MCC']:.4f}) | "
            f"v2={m_v2['TP']}/{m_v2['FP']}({m_v2['MCC']:.4f}) | "
            f"t2Abs+q95={m_j1['TP']}/{m_j1['FP']}({m_j1['MCC']:.4f}) | "
            f"t2Abs+max={m_j2['TP']}/{m_j2['FP']}({m_j2['MCC']:.4f}) | "
            f"ADP(A->9A)={adp_a:.4f}->{adp_9:.4f} | "
            f"uniqFP(C/D/W/G)={source_loo['C']['unique_FP']}/{source_loo['D']['unique_FP']}/{source_loo['W']['unique_FP']}/{source_loo['G']['unique_FP']}",
            flush=True,
        )

    del win_B_val, win_B_test
    gc.collect()
    ds_out = {
        "dataset": ds,
        "seeds": list(seeds_to_run),
        "dataset_elapsed_sec": round(perf_counter() - ds_t0, 3),
        "peak_rss_mib": peak_rss_mib(),
        "cells": seed_results,
    }
    if save_ckpt and tuple(seeds_to_run) == tuple(SEEDS):
        ckpt = CACHE_DIR / f"stage9a_ds_{ds}.json"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps(ds_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[9A DS SAVED] {ckpt} ({ds_out['dataset_elapsed_sec']:.2f}s)", flush=True)
    return ds_out


# ---------------------------------------------------------------------------
# Aggregation & CSV Writers
# ---------------------------------------------------------------------------

def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_three_tier_metrics(
    cell_map: dict[tuple[str, int], dict[str, Any]],
    delay_key: str | None = None,
) -> dict[str, Any]:
    per_ds: dict[str, Any] = {}
    best_per_ds: dict[str, dict[str, Any]] = {}
    agg_keys = ("TP", "FP", "Precision", "Recall", "F1", "MCC", "n_scenarios_detected", "nonempty_fp9")
    for ds in ALL_DATASETS:
        dlist = [cell_map[(ds, s)] for s in SEEDS]
        ms = {}
        for k in agg_keys:
            mu, sd = _mean_std([float(x[k]) for x in dlist])
            ms[k] = {"mean": round(mu, 6), "std": round(sd, 6)}
        ms["TP_sum5"] = sum(int(x["TP"]) for x in dlist)
        ms["FP_sum5"] = sum(int(x["FP"]) for x in dlist)
        ms["worst_FP"] = max(int(x["FP"]) for x in dlist)
        ms["nonempty_fp9_cnt"] = sum(int(x["nonempty_fp9"]) for x in dlist)
        ms["scen_sum5"] = sum(int(x["n_scenarios_detected"]) for x in dlist)
        if delay_key:
            dvs = [float(x[delay_key]) for x in dlist if x.get(delay_key) is not None]
            ms[delay_key] = {
                "n_hit": len(dvs),
                "mean": round(float(np.mean(dvs)), 3) if dvs else None,
                "median": round(float(np.median(dvs)), 3) if dvs else None,
            }
        bs = max(SEEDS, key=lambda s: (float(cell_map[(ds, s)]["MCC"]), int(cell_map[(ds, s)]["TP"]), -int(cell_map[(ds, s)]["FP"])))
        best_per_ds[ds] = {"seed": bs, **cell_map[(ds, bs)]}
        per_ds[ds] = {"mean_std": ms, "best_seed": bs, "best_vals": best_per_ds[ds]}

    per_seed = {}
    for s in SEEDS:
        cs = [cell_map[(ds, s)] for ds in ALL_DATASETS]
        per_seed[s] = {
            "TP_sum6": sum(int(x["TP"]) for x in cs),
            "FP_sum6": sum(int(x["FP"]) for x in cs),
            "Precision": float(np.mean([float(x["Precision"]) for x in cs])),
            "Recall": float(np.mean([float(x["Recall"]) for x in cs])),
            "F1": float(np.mean([float(x["F1"]) for x in cs])),
            "MCC": float(np.mean([float(x["MCC"]) for x in cs])),
            "scen_sum6": sum(int(x["n_scenarios_detected"]) for x in cs),
            "nonempty_fp9_sum6": sum(int(x["nonempty_fp9"]) for x in cs),
        }

    macro = {}
    for k in ("Precision", "Recall", "F1", "MCC"):
        mu, sd = _mean_std([per_seed[s][k] for s in SEEDS])
        macro[k] = {"mean": round(mu, 6), "std": round(sd, 6)}
    macro["TP_total30"] = sum(per_seed[s]["TP_sum6"] for s in SEEDS)
    macro["FP_total30"] = sum(per_seed[s]["FP_sum6"] for s in SEEDS)
    macro["worst_FP_30"] = max(int(cell_map[(ds, s)]["FP"]) for ds in ALL_DATASETS for s in SEEDS)
    macro["scen_total30"] = sum(per_seed[s]["scen_sum6"] for s in SEEDS)
    macro["nonempty_fp9_total30"] = sum(per_seed[s]["nonempty_fp9_sum6"] for s in SEEDS)
    if delay_key:
        all_d = [float(cell_map[(ds, s)][delay_key]) for ds in ALL_DATASETS for s in SEEDS if cell_map[(ds, s)].get(delay_key) is not None]
        macro[delay_key] = {
            "n_hit_30": len(all_d),
            "mean": round(float(np.mean(all_d)), 3) if all_d else None,
            "median": round(float(np.median(all_d)), 3) if all_d else None,
        }

    bgs = max(SEEDS, key=lambda s: (per_seed[s]["MCC"], per_seed[s]["TP_sum6"], -per_seed[s]["FP_sum6"]))
    best_global = {"seed": bgs, **{k: round(v, 6) if isinstance(v, float) else v for k, v in per_seed[bgs].items()}}
    best_pds_macro = {
        "seeds": {ds: best_per_ds[ds]["seed"] for ds in ALL_DATASETS},
        "TP_sum6": sum(int(best_per_ds[ds]["TP"]) for ds in ALL_DATASETS),
        "FP_sum6": sum(int(best_per_ds[ds]["FP"]) for ds in ALL_DATASETS),
        "Precision": round(float(np.mean([float(best_per_ds[ds]["Precision"]) for ds in ALL_DATASETS])), 6),
        "Recall": round(float(np.mean([float(best_per_ds[ds]["Recall"]) for ds in ALL_DATASETS])), 6),
        "F1": round(float(np.mean([float(best_per_ds[ds]["F1"]) for ds in ALL_DATASETS])), 6),
        "MCC": round(float(np.mean([float(best_per_ds[ds]["MCC"]) for ds in ALL_DATASETS])), 6),
        "scen_sum6": sum(int(best_per_ds[ds]["n_scenarios_detected"]) for ds in ALL_DATASETS),
        "nonempty_fp9_sum6": sum(int(best_per_ds[ds]["nonempty_fp9"]) for ds in ALL_DATASETS),
    }
    return {
        "per_dataset": per_ds,
        "macro_6ds": macro,
        "best_global_seed": best_global,
        "best_per_dataset_macro": best_pds_macro,
    }


def write_all_stage9a_outputs(
    all_ds: dict[str, dict[str, Any]], self_tests: dict[str, Any], elapsed_total: float
) -> None:
    cells: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        for c in all_ds[ds]["cells"]:
            cells[(ds, int(c["seed"]))] = c
    assert len(cells) == 30

    # Global Stage 8A total reconciliation asserts!
    def _tot30(section: str, m: str) -> tuple[int, int]:
        return (
            sum(int(cells[(ds, s)][section][m]["TP"]) for ds in ALL_DATASETS for s in SEEDS),
            sum(int(cells[(ds, s)][section][m]["FP"]) for ds in ALL_DATASETS for s in SEEDS),
        )

    assert _tot30("ablations", "S") == (148, 996), f"S total mismatch: {_tot30('ablations', 'S')}"
    assert _tot30("ablations", "anchor_F") == (228, 1737), f"anchor_F mismatch: {_tot30('ablations', 'anchor_F')}"
    assert _tot30("ablations", "reference") == (320, 2175), f"ref mismatch: {_tot30('ablations', 'reference')}"
    assert _tot30("stream", "stream_anchor_F_plus_G2_val_max") == (321, 2473)

    # ------------------------------------------------------------------
    # 1. source_overlap30.csv
    # ------------------------------------------------------------------
    ov_fields = [
        "row_type", "dataset", "seed", "ref_TP", "ref_FP",
        "C_tot_TP", "C_tot_FP", "C_uniq_TP", "C_uniq_FP",
        "D_tot_TP", "D_tot_FP", "D_uniq_TP", "D_uniq_FP",
        "W_tot_TP", "W_tot_FP", "W_uniq_TP", "W_uniq_FP",
        "G_tot_TP", "G_tot_FP", "G_uniq_TP", "G_uniq_FP",
        "n_comp_R3", "n_comp_pure_benign", "n_comp_mixed",
        "C_fp_pure_benign", "C_fp_mixed_nongt", "C_uniq_fp_pure_benign", "C_uniq_fp_mixed_nongt",
        *[f"bm_{bname}_TP" for _, bname in SOURCE_BITS],
        *[f"bm_{bname}_FP" for _, bname in SOURCE_BITS],
    ]
    ov_rows: list[dict[str, Any]] = []

    def _make_ov_row(rtype: str, ds_lbl: str, s_lbl: Any, clist: list[dict[str, Any]]) -> dict[str, Any]:
        r: dict[str, Any] = {"row_type": rtype, "dataset": ds_lbl, "seed": s_lbl}
        r["ref_TP"] = sum(int(c["ablations"]["reference"]["TP"]) for c in clist)
        r["ref_FP"] = sum(int(c["ablations"]["reference"]["FP"]) for c in clist)
        for sn in ("C", "D", "W", "G"):
            r[f"{sn}_tot_TP"] = sum(int(c["source_loo"][sn]["total_TP"]) for c in clist)
            r[f"{sn}_tot_FP"] = sum(int(c["source_loo"][sn]["total_FP"]) for c in clist)
            r[f"{sn}_uniq_TP"] = sum(int(c["source_loo"][sn]["unique_TP"]) for c in clist)
            r[f"{sn}_uniq_FP"] = sum(int(c["source_loo"][sn]["unique_FP"]) for c in clist)
        r["n_comp_R3"] = sum(int(c["c_breakdown"]["n_comp_passed_R3"]) for c in clist)
        r["n_comp_pure_benign"] = sum(int(c["c_breakdown"]["n_comp_pure_benign"]) for c in clist)
        r["n_comp_mixed"] = sum(int(c["c_breakdown"]["n_comp_mixed"]) for c in clist)
        r["C_fp_pure_benign"] = sum(int(c["c_breakdown"]["C_fp_pure_benign"]) for c in clist)
        r["C_fp_mixed_nongt"] = sum(int(c["c_breakdown"]["C_fp_mixed_nongt"]) for c in clist)
        r["C_uniq_fp_pure_benign"] = sum(int(c["c_breakdown"]["C_unique_fp_pure_benign"]) for c in clist)
        r["C_uniq_fp_mixed_nongt"] = sum(int(c["c_breakdown"]["C_unique_fp_mixed_nongt"]) for c in clist)
        for _, bname in SOURCE_BITS:
            r[f"bm_{bname}_TP"] = sum(int(c["source_bitmasks"][bname]["TP"]) for c in clist)
            r[f"bm_{bname}_FP"] = sum(int(c["source_bitmasks"][bname]["FP"]) for c in clist)
        return r

    for ds in ALL_DATASETS:
        for s in SEEDS:
            ov_rows.append(_make_ov_row("cell", ds, s, [cells[(ds, s)]]))
        ov_rows.append(_make_ov_row("dataset_sum5", ds, "S0..S4", [cells[(ds, s)] for s in SEEDS]))
    ov_rows.append(_make_ov_row("total_30cells", "ALL_6DS", "30cells", [cells[(ds, s)] for ds in ALL_DATASETS for s in SEEDS]))
    _dump_csv(STAGE9_DIR / "source_overlap30.csv", ov_fields, ov_rows)

    # ------------------------------------------------------------------
    # 2. ablation30.csv & 3. stream30.csv
    # ------------------------------------------------------------------
    def _write_method_table(
        *,
        out_path: Path,
        section_key: str,
        delay_key: str | None = None,
    ) -> dict[str, Any]:
        sample_c = cells[(ALL_DATASETS[0], 0)]
        method_names = list(sample_c[section_key].keys())
        fields = [
            "row_type", "method", "dataset", "seed",
            "eval_universe", "n_gt_active",
            "TP", "FP", "FN", "TN", "n_alerts",
            "Precision", "Recall", "F1", "MCC",
            "n_scenarios_detected", "n_scenarios_total",
            "nonempty_fp9", "worst_FP",
        ]
        if delay_key:
            fields.extend(["first_hit_delay_sec", "hit_any_gt"])
        fields.append("note")

        rows: list[dict[str, Any]] = []
        summaries: dict[str, Any] = {}
        for mname in method_names:
            cmap = {(ds, s): cells[(ds, s)][section_key][mname] for ds in ALL_DATASETS for s in SEEDS}
            summ = build_three_tier_metrics(cmap, delay_key=delay_key)
            summaries[mname] = summ

            for ds in ALL_DATASETS:
                for s in SEEDS:
                    c = cells[(ds, s)]
                    m = cmap[(ds, s)]
                    r = {k: "" for k in fields}
                    r.update(
                        row_type="cell", method=mname, dataset=ds, seed=s,
                        eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        TP=m["TP"], FP=m["FP"], FN=m["FN"], TN=m["TN"], n_alerts=m["n_alerts"],
                        Precision=m["Precision"], Recall=m["Recall"], F1=m["F1"], MCC=m["MCC"],
                        n_scenarios_detected=m["n_scenarios_detected"],
                        n_scenarios_total=m["n_scenarios_total"],
                        nonempty_fp9=m["nonempty_fp9"], worst_FP=m["FP"],
                    )
                    if delay_key:
                        r["first_hit_delay_sec"] = "" if m[delay_key] is None else m[delay_key]
                        r["hit_any_gt"] = m["hit_any_gt"]
                    rows.append(r)

                dms = summ["per_dataset"][ds]["mean_std"]
                r_ds = {k: "" for k in fields}
                r_ds.update(
                    row_type="dataset_mean_std", method=mname, dataset=ds, seed="S0..S4",
                    TP=f"{dms['TP']['mean']:.2f} ± {dms['TP']['std']:.2f}",
                    FP=f"{dms['FP']['mean']:.2f} ± {dms['FP']['std']:.2f}",
                    Precision=f"{dms['Precision']['mean']:.6f} ± {dms['Precision']['std']:.6f}",
                    Recall=f"{dms['Recall']['mean']:.6f} ± {dms['Recall']['std']:.6f}",
                    F1=f"{dms['F1']['mean']:.6f} ± {dms['F1']['std']:.6f}",
                    MCC=f"{dms['MCC']['mean']:.6f} ± {dms['MCC']['std']:.6f}",
                    n_scenarios_detected=f"{dms['scen_sum5']}/{5*cells[(ds,0)]['n_scenarios_total']}",
                    nonempty_fp9=f"{dms['nonempty_fp9_cnt']}/5",
                    worst_FP=dms["worst_FP"],
                    note=f"best=S{summ['per_dataset'][ds]['best_seed']}:{summ['per_dataset'][ds]['best_vals']['MCC']:.6f}",
                )
                if delay_key and dms[delay_key]["median"] is not None:
                    r_ds["first_hit_delay_sec"] = f"med={dms[delay_key]['median']}s ({dms[delay_key]['n_hit']}/5)"
                rows.append(r_ds)

            mm = summ["macro_6ds"]
            bg = summ["best_global_seed"]
            bpd = summ["best_per_dataset_macro"]
            r_m = {k: "" for k in fields}
            r_m.update(
                row_type="macro_6ds_mean_std", method=mname, dataset="MACRO_6DS", seed="S0..S4",
                TP=mm["TP_total30"], FP=mm["FP_total30"],
                Precision=f"{mm['Precision']['mean']:.6f} ± {mm['Precision']['std']:.6f}",
                Recall=f"{mm['Recall']['mean']:.6f} ± {mm['Recall']['std']:.6f}",
                F1=f"{mm['F1']['mean']:.6f} ± {mm['F1']['std']:.6f}",
                MCC=f"{mm['MCC']['mean']:.6f} ± {mm['MCC']['std']:.6f}",
                n_scenarios_detected=f"{mm['scen_total30']}/60", n_scenarios_total=60,
                nonempty_fp9=f"{mm['nonempty_fp9_total30']}/30", worst_FP=mm["worst_FP_30"],
                note=f"30-cell TP/FP={mm['TP_total30']}/{mm['FP_total30']}, bestG=S{bg['seed']}:{bg['MCC']:.6f}, bestDS={bpd['MCC']:.6f}",
            )
            if delay_key and mm[delay_key]["median"] is not None:
                r_m["first_hit_delay_sec"] = f"med={mm[delay_key]['median']}s ({mm[delay_key]['n_hit_30']}/30)"
            rows.append(r_m)

            r_bg = {k: "" for k in fields}
            r_bg.update(
                row_type="best_global_seed", method=mname, dataset="MACRO_6DS", seed=f"S{bg['seed']}",
                TP=bg["TP_sum6"], FP=bg["FP_sum6"],
                Precision=bg["Precision"], Recall=bg["Recall"], F1=bg["F1"], MCC=bg["MCC"],
                n_scenarios_detected=f"{bg['scen_sum6']}/12", n_scenarios_total=12,
                nonempty_fp9=f"{bg['nonempty_fp9_sum6']}/6",
            )
            rows.append(r_bg)

            r_bpd = {k: "" for k in fields}
            r_bpd.update(
                row_type="best_per_dataset_macro", method=mname, dataset="MACRO_6DS",
                seed=",".join(f"{ds[:3]}:S{bpd['seeds'][ds]}" for ds in ALL_DATASETS),
                TP=bpd["TP_sum6"], FP=bpd["FP_sum6"],
                Precision=bpd["Precision"], Recall=bpd["Recall"], F1=bpd["F1"], MCC=bpd["MCC"],
                n_scenarios_detected=f"{bpd['scen_sum6']}/12", n_scenarios_total=12,
                nonempty_fp9=f"{bpd['nonempty_fp9_sum6']}/6",
            )
            rows.append(r_bpd)

        _dump_csv(out_path, fields, rows)
        return summaries

    ab_summaries = _write_method_table(out_path=STAGE9_DIR / "ablation30.csv", section_key="ablations")
    st_summaries = _write_method_table(
        out_path=STAGE9_DIR / "stream30.csv", section_key="stream", delay_key="first_hit_delay_sec"
    )

    # ------------------------------------------------------------------
    # 4. fp9_frontier.csv (Post-hoc tie-respecting FP <= 0 / 5 / 9 / 20)
    # ------------------------------------------------------------------
    fp_fields = [
        "row_type", "score_name", "dataset", "seed",
        "TP_fp0", "FP_fp0", "scen_fp0",
        "TP_fp5", "FP_fp5", "scen_fp5",
        "TP_fp9", "FP_fp9", "scen_fp9",
        "TP_fp20", "FP_fp20", "scen_fp20",
        "nonempty_fp9_cells",
    ]
    fp_rows: list[dict[str, Any]] = []
    score_names = list(cells[(ALL_DATASETS[0], 0)]["fp_frontier"].keys())
    fp_summary: dict[str, Any] = {}
    for sname in score_names:
        for ds in ALL_DATASETS:
            for s in SEEDS:
                fr = cells[(ds, s)]["fp_frontier"][sname]
                fp_rows.append(
                    {
                        "row_type": "cell", "score_name": sname, "dataset": ds, "seed": s,
                        "TP_fp0": fr["0"]["TP"], "FP_fp0": fr["0"]["FP"], "scen_fp0": fr["0"]["scenes"],
                        "TP_fp5": fr["5"]["TP"], "FP_fp5": fr["5"]["FP"], "scen_fp5": fr["5"]["scenes"],
                        "TP_fp9": fr["9"]["TP"], "FP_fp9": fr["9"]["FP"], "scen_fp9": fr["9"]["scenes"],
                        "TP_fp20": fr["20"]["TP"], "FP_fp20": fr["20"]["FP"], "scen_fp20": fr["20"]["scenes"],
                        "nonempty_fp9_cells": int(fr["9"]["TP"] > 0),
                    }
                )
            ds_c = [cells[(ds, s)]["fp_frontier"][sname] for s in SEEDS]
            fp_rows.append(
                {
                    "row_type": "dataset_sum5", "score_name": sname, "dataset": ds, "seed": "S0..S4",
                    "TP_fp0": sum(x["0"]["TP"] for x in ds_c), "FP_fp0": sum(x["0"]["FP"] for x in ds_c), "scen_fp0": sum(x["0"]["scenes"] for x in ds_c),
                    "TP_fp5": sum(x["5"]["TP"] for x in ds_c), "FP_fp5": sum(x["5"]["FP"] for x in ds_c), "scen_fp5": sum(x["5"]["scenes"] for x in ds_c),
                    "TP_fp9": sum(x["9"]["TP"] for x in ds_c), "FP_fp9": sum(x["9"]["FP"] for x in ds_c), "scen_fp9": sum(x["9"]["scenes"] for x in ds_c),
                    "TP_fp20": sum(x["20"]["TP"] for x in ds_c), "FP_fp20": sum(x["20"]["FP"] for x in ds_c), "scen_fp20": sum(x["20"]["scenes"] for x in ds_c),
                    "nonempty_fp9_cells": f"{sum(int(x['9']['TP'] > 0) for x in ds_c)}/5",
                }
            )
        all_c = [cells[(ds, s)]["fp_frontier"][sname] for ds in ALL_DATASETS for s in SEEDS]
        tot_r = {
            "row_type": "total_30cells", "score_name": sname, "dataset": "ALL_6DS", "seed": "30cells",
            "TP_fp0": sum(x["0"]["TP"] for x in all_c), "FP_fp0": sum(x["0"]["FP"] for x in all_c), "scen_fp0": sum(x["0"]["scenes"] for x in all_c),
            "TP_fp5": sum(x["5"]["TP"] for x in all_c), "FP_fp5": sum(x["5"]["FP"] for x in all_c), "scen_fp5": sum(x["5"]["scenes"] for x in all_c),
            "TP_fp9": sum(x["9"]["TP"] for x in all_c), "FP_fp9": sum(x["9"]["FP"] for x in all_c), "scen_fp9": sum(x["9"]["scenes"] for x in all_c),
            "TP_fp20": sum(x["20"]["TP"] for x in all_c), "FP_fp20": sum(x["20"]["FP"] for x in all_c), "scen_fp20": sum(x["20"]["scenes"] for x in all_c),
            "nonempty_fp9_cells": f"{sum(int(x['9']['TP'] > 0) for x in all_c)}/30",
        }
        fp_summary[sname] = tot_r
        fp_rows.append(tot_r)
    _dump_csv(STAGE9_DIR / "fp9_frontier.csv", fp_fields, fp_rows)

    # ------------------------------------------------------------------
    # 5. cache/mstc_adp30.json & cache/stage9a_details.json
    # ------------------------------------------------------------------
    mstc_adp_all: list[dict[str, Any]] = []
    for ds in ALL_DATASETS:
        for s in SEEDS:
            mstc_adp_all.extend(cells[(ds, s)]["adp_records"])
    (CACHE_DIR / "mstc_adp30.json").write_text(json.dumps(mstc_adp_all, indent=2) + "\n", encoding="utf-8")

    details = {
        "stage": "MSTC-PIDS Stage 9A",
        "self_tests": self_tests,
        "total_elapsed_sec": round(elapsed_total, 3),
        "peak_rss_mib": peak_rss_mib(),
        "theia_e5_audit": {
            "anchor_F_5seed_mean_MCC": ab_summaries["anchor_F"]["per_dataset"]["THEIA_E5"]["mean_std"]["MCC"],
            "anchor_F_S2_MCC": cells[("THEIA_E5", 2)]["ablations"]["anchor_F"]["MCC"],
            "ref_5seed_mean_MCC": ab_summaries["reference"]["per_dataset"]["THEIA_E5"]["mean_std"]["MCC"],
            "ref_S2_MCC": cells[("THEIA_E5", 2)]["ablations"]["reference"]["MCC"],
        },
        "source_overlap_total30": ov_rows[-1],
        "ablation_summaries": ab_summaries,
        "stream_summaries": st_summaries,
        "fp9_frontier_summary": fp_summary,
    }
    (CACHE_DIR / "stage9a_details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ STAGE 9A OFFLINE ABLATION SUMMARY (30 CELLS) ================", flush=True)
    for mname, summ in ab_summaries.items():
        mm = summ["macro_6ds"]
        bg = summ["best_global_seed"]
        print(
            f"{mname:42s} | MCC={mm['MCC']['mean']:.6f}±{mm['MCC']['std']:.6f} "
            f"| bestG=S{bg['seed']}:{bg['MCC']:.6f} | TP/FP={mm['TP_total30']:3d}/{mm['FP_total30']:4d} "
            f"| maxFP={mm['worst_FP_30']:3d} | fp<=9:{mm['nonempty_fp9_total30']:2d}/30 | scen={mm['scen_total30']:2d}/60",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-only", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    t0 = perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    st_res = run_stage9a_self_tests()
    print(f"[STAGE 9A SELF-TESTS PASS] {st_res}", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    s8_off, s8_st = load_stage8a_refs()

    # Step 1: Pilot on CADETS_E5, CLEARSCOPE_E3, THEIA_E5 (S0)
    print("\n================ STAGE 9A PILOT (CADETS_E5, CLEARSCOPE_E3, THEIA_E5 S0) ================", flush=True)
    for ds in PILOT_DATASETS:
        run_dataset_stage9a(
            ds=ds, seeds_to_run=(0,), manifest=manifest, s8_off=s8_off, s8_st=s8_st, save_ckpt=False
        )
    print(f"[PILOT COMPLETE] elapsed={perf_counter()-t0:.2f}s rss={peak_rss_mib():.1f}MiB", flush=True)
    if args.pilot_only:
        return

    # Step 2: Full 6 datasets x 5 seeds (30 cells, resumable per dataset)
    print("\n================ STAGE 9A FULL 30 CELLS (6 DATASETS x 5 SEEDS) ================", flush=True)
    all_ds: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        ckpt = CACHE_DIR / f"stage9a_ds_{ds}.json"
        if ckpt.exists() and not args.no_resume:
            print(f"[9A RESUME] Loading {ckpt}", flush=True)
            all_ds[ds] = json.loads(ckpt.read_text(encoding="utf-8"))
        else:
            all_ds[ds] = run_dataset_stage9a(
                ds=ds, seeds_to_run=SEEDS, manifest=manifest, s8_off=s8_off, s8_st=s8_st, save_ckpt=True
            )

    write_all_stage9a_outputs(all_ds, st_res, perf_counter() - t0)
    print(f"\n[STAGE 9A ALL DONE] total_elapsed={perf_counter()-t0:.2f}s peak_rss={peak_rss_mib():.1f}MiB", flush=True)


if __name__ == "__main__":
    main()
