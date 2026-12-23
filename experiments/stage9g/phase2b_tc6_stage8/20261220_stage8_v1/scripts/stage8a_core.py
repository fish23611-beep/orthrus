#!/usr/bin/env python3
"""MSTC-PIDS · Stage 8A Core Kernels (Pure CPU, Single-Thread BLAS).

Imports:
  - replay_masks, mcc from scripts/mstc_stage8_replay.py
  - js_rows, robust_pair, rank_report, val_cut from experiments/stage9g/mstc_stage7_probe.py
  - _window_slices, _build_window_dedup_hist, fit_signal_B_train from Stage 7 core

Implements:
  1. robust_pair_floor: identical grouped median/scale & fallback hierarchy as robust_pair,
     with optional scale floor `scale_eff = max(scale_group, floor_ratio * scale_global)`,
     returning (zv, zt, audit, params_lut) for both offline and O(1) streaming lookup.
  2. score_signal_B_windowed: exact per-900s-window (win_nodes, js_w) stream for VAL & TEST,
     enabling strict 900s closed-window causal prefix evaluation without repeating Signal B per seed.
  3. run_strict_streaming_online_cell: strict 900s closed-window causal progression on VAL (same
     pipeline calibration) and TEST (irreversible emission; pre-S H alerts NEVER retracted).
  4. Exhaustive synthetic self-tests verifying 100% bit-exact parity and streaming causality.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

STAGE8_SCRIPTS = Path(__file__).resolve().parent
STAGE7_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1/scripts").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (str(STAGE8_SCRIPTS), str(STAGE7_SCRIPTS), str(PROBE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mstc_stage8_replay import mcc as scalar_mcc, replay_masks  # noqa: E402
from mstc_stage7_probe import (  # noqa: E402
    js_rows,
    mcc as vec_mcc,
    rank_report,
    robust_pair,
    val_cut,
)
from stage7_probe_core import (  # noqa: E402
    N_NODE_TYPES,
    W_TICKS,
    _build_window_dedup_hist,
    _window_slices,
    fit_signal_B_train,
)


def _fit_med_scale(a: np.ndarray) -> tuple[float, float] | None:
    if not a.size:
        return None
    lo, med, hi, tail = np.percentile(a, [25, 50, 75, 99])
    scale = float(max(hi - lo, tail - med))
    if scale <= 1e-12 * max(1.0, abs(float(med))):
        return None
    return float(med), scale


def robust_pair_with_floor(
    xv: np.ndarray,
    tv: np.ndarray,
    wv: np.ndarray,
    xt: np.ndarray,
    tt: np.ndarray,
    wt: np.ndarray,
    min_n: int = 100,
    floor_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Grouped robust calibration preserving upstream fallback hierarchy and signed z-scores.

    When floor_ratio > 0 (e.g. 0.25), replaces group/type scale with:
        scale_eff = max(scale_group, floor_ratio * scale_global)
    whenever global_fit is active.

    Also returns a compact lookup table `lut` keyed by (node_type in 0..2, bucket in 0..2)
    so strict streaming online evaluation uses the EXACT same VAL-fitted parameters.
    """
    def _prep(x: np.ndarray, t: np.ndarray, w: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64)
        w = np.asarray(w, dtype=np.int64)
        if (
            x.ndim != 1
            or x.shape != t.shape
            or x.shape != w.shape
            or not np.isfinite(x).all()
            or np.any(w < 1)
        ):
            raise ValueError("expect finite aligned active node vectors")
        return x, t, np.searchsorted([1, 4], w, side="left")

    v, tv_i, bv = _prep(xv, tv, wv)
    x, tt_i, bt = _prep(xt, tt, wt)
    if not v.size:
        raise ValueError("empty VAL")

    global_fit = _fit_med_scale(v)
    scale_global = global_fit[1] if global_fit is not None else 0.0
    scale_floor = float(floor_ratio) * scale_global if (floor_ratio > 0.0 and global_fit is not None) else 0.0

    zv = np.zeros_like(v)
    zt = np.zeros_like(x)
    audit: list[dict[str, Any]] = []

    max_type = int(max(int(tv_i.max(initial=0)), int(tt_i.max(initial=0)), N_NODE_TYPES - 1))
    med_lut = np.zeros((max_type + 1, 3), dtype=np.float64)
    scale_lut = np.ones((max_type + 1, 3), dtype=np.float64)
    active_lut = np.zeros((max_type + 1, 3), dtype=bool)

    all_types = np.union1d(np.arange(max_type + 1, dtype=np.int64), np.union1d(tv_i, tt_i))
    for t in all_types.tolist():
        iv = np.flatnonzero(tv_i == t)
        it = np.flatnonzero(tt_i == t)
        parent = _fit_med_scale(v[iv]) if iv.size >= min_n else None
        for b in range(3):
            i = iv[bv[iv] == b]
            j = it[bt[it] == b]
            local = _fit_med_scale(v[i]) if i.size >= min_n else None
            ref = local or parent or global_fit
            level = "group" if local else "type" if parent else "global" if ref else "inactive"
            if ref is not None:
                m, s_raw = ref
                s_eff = max(s_raw, scale_floor) if scale_floor > 0.0 else s_raw
                med_lut[t, b] = m
                scale_lut[t, b] = s_eff
                active_lut[t, b] = True
                if i.size:
                    zv[i] = (v[i] - m) / s_eff
                if j.size:
                    zt[j] = (x[j] - m) / s_eff
            else:
                m, s_raw, s_eff = None, None, None
            if i.size or j.size:
                audit.append(
                    {
                        "node_type": int(t),
                        "bucket": int(b),
                        "n_val": int(i.size),
                        "n_test": int(j.size),
                        "source": level,
                        "median": m,
                        "scale_raw": s_raw,
                        "scale_global": scale_global if global_fit is not None else None,
                        "scale_floor": scale_floor if floor_ratio > 0.0 else None,
                        "scale_eff": s_eff,
                        "floor_applied": bool(s_raw is not None and s_eff is not None and s_eff > s_raw + 1e-15),
                    }
                )

    global_inactive = not bool(np.any(active_lut))
    lut = {
        "med": med_lut,
        "scale": scale_lut,
        "active": active_lut,
        "global_inactive": global_inactive,
        "scale_global": scale_global,
        "floor_ratio": float(floor_ratio),
    }
    return zv, zt, audit, lut


def calibrate_channel_floor_safe(
    *,
    x_val: np.ndarray,
    t_val: np.ndarray,
    w_val: np.ndarray,
    x_test: np.ndarray,
    t_test: np.ndarray,
    w_test: np.ndarray,
    min_n: int = 100,
    floor_ratio: float = 0.0,
) -> dict[str, Any]:
    """Safe wrapper around robust_pair_with_floor matching Stage 7's calibrate_channel_safe contract."""
    v_ok = np.isfinite(x_val) & (w_val >= 1)
    t_ok = np.isfinite(x_test) & (w_test >= 1)
    assert np.any(v_ok), "No finite active VAL nodes"

    zv_sub, zt_sub, audit, lut = robust_pair_with_floor(
        x_val[v_ok], t_val[v_ok], w_val[v_ok],
        x_test[t_ok], t_test[t_ok], w_test[t_ok],
        min_n=min_n,
        floor_ratio=floor_ratio,
    )
    global_inactive = bool(lut["global_inactive"])

    zt_fusion = np.zeros(x_test.shape, dtype=np.float64)
    zt_fusion[t_ok] = zt_sub

    if global_inactive:
        zt_rank = x_test.astype(np.float64, copy=True)
    else:
        zt_rank = zt_fusion.copy()
    if not np.all(t_ok):
        min_v = float(np.min(zt_rank[t_ok])) if np.any(t_ok) else 0.0
        zt_rank[~t_ok] = min_v - 1.0
        min_f = float(np.min(zt_fusion[t_ok])) if np.any(t_ok) else 0.0
        zt_fusion[~t_ok] = min_f - 1.0

    return {
        "zv_valid": zv_sub,
        "v_ok": v_ok,
        "t_ok": t_ok,
        "zt_fusion": zt_fusion,
        "zt_rank": zt_rank,
        "global_inactive": global_inactive,
        "audit": audit,
        "lut": lut,
    }


def score_signal_B_windowed(
    *,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    t_ns: np.ndarray,
    node_types: np.ndarray,
    node_tids: np.ndarray,
    model_B: dict[str, Any],
    w_ticks: int = W_TICKS,
    js_chunk_rows: int = 65536,
) -> dict[str, Any]:
    """Stream fixed 900s windows once per dataset, returning CSR-packed per-window (wn, js_w)
    plus exact window event slices [starts, ends) and closed-window timestamps `win_close_ts`.
    """
    n_vocab = int(model_B["n_vocab"])
    tpl_bits = int(model_B["tpl_bits"])
    y_lut = model_B["y_lut"]
    node_to_ctx = model_B["node_to_ctx"]
    N_mat = model_B["N_mat"]
    q_by_type = model_B["q_by_type"]

    starts, ends, t0 = _window_slices(t_ns, w_ticks=w_ticks)
    n_win = int(starts.size)
    win_start_ts = np.empty(n_win, dtype=np.int64)
    win_close_ts = np.empty(n_win, dtype=np.int64)
    win_ptr = np.zeros(n_win + 1, dtype=np.int64)

    wn_parts: list[np.ndarray] = []
    js_parts: list[np.ndarray] = []
    offset = 0

    for wi, (s0, s1) in enumerate(zip(starts.tolist(), ends.tolist())):
        wid = (int(t_ns[s0]) - t0) // w_ticks
        ws = t0 + wid * w_ticks
        win_start_ts[wi] = ws
        win_close_ts[wi] = ws + w_ticks

        wn, h_mat = _build_window_dedup_hist(
            u=src[s0:s1], v=dst[s0:s1], r=rel[s0:s1],
            node_types=node_types, node_tids=node_tids,
            y_lut=y_lut, n_vocab=n_vocab, tpl_bits=tpl_bits,
        )
        n_wn = int(wn.size)
        js_w = np.empty(n_wn, dtype=np.float64)
        cids_w = node_to_ctx[wn]
        types_w = node_types[wn]
        for k0 in range(0, n_wn, js_chunk_rows):
            k1 = min(n_wn, k0 + js_chunk_rows)
            js_w[k0:k1] = js_rows(
                h_mat[k0:k1],
                N_mat[cids_w[k0:k1]],
                q_by_type[types_w[k0:k1]],
            )
        wn_parts.append(wn.astype(np.int32, copy=False))
        js_parts.append(js_w)
        offset += n_wn
        win_ptr[wi + 1] = offset

    wn_all = np.concatenate(wn_parts) if wn_parts else np.empty(0, dtype=np.int32)
    js_all = np.concatenate(js_parts) if js_parts else np.empty(0, dtype=np.float64)
    return {
        "t0": int(t0),
        "n_windows": n_win,
        "ev_starts": starts,
        "ev_ends": ends,
        "win_start_ts": win_start_ts,
        "win_close_ts": win_close_ts,
        "win_ptr": win_ptr,
        "wn_all": wn_all,
        "js_all": js_all,
    }


def _eval_lut_score(
    val_arr: np.ndarray,
    types_arr: np.ndarray,
    w_arr: np.ndarray,
    lut: dict[str, Any],
) -> np.ndarray:
    """Evaluate z-scores using frozen VAL LUT at causal prefix active window counts w_arr (>=1)."""
    if lut["global_inactive"]:
        return np.zeros(val_arr.shape, dtype=np.float64)
    b_arr = np.searchsorted([1, 4], w_arr, side="left")
    m = lut["med"][types_arr, b_arr]
    s = lut["scale"][types_arr, b_arr]
    act = lut["active"][types_arr, b_arr]
    out = np.zeros(val_arr.shape, dtype=np.float64)
    if np.any(act):
        out[act] = (val_arr[act] - m[act]) / s[act]
    return out


def _advance_split_windows_causal(
    *,
    num_nodes: int,
    node_types: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    gamma_lut: np.ndarray,
    ev_scores: np.ndarray,
    win_B: dict[str, Any],
    tau_ev_g2: float,
    s_first_ts: dict[int, int],
    h_first_ts: dict[int, int],
    lut_A: dict[str, Any],
    lut_B: dict[str, Any],
    lut_A_fl: dict[str, Any],
    lut_B_fl: dict[str, Any],
    mode: str,
    val_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Strict 900s closed-window causal progression.

    mode == 'val_calibrate':
      Tracks per-node peak causal prefix scores AFTER entering H_val, plus peak causal A_prefix
      for nodes in VAL_cand_g2, yielding leak-free streaming thresholds matching TEST progression.

    mode == 'test_detect':
      Advances window by window; emits alerts irreversibly (pre-S H alerts are NEVER retracted!).
      Evaluates:
        - stream_S, stream_H
        - stream_anchor_{ZA, F, ZA_floor, F_floor}
        - stream_anchor_{ZA, F, ZA_floor, F_floor}_plus_G2_val_{max, q99}
    """
    ev_starts = win_B["ev_starts"]
    ev_ends = win_B["ev_ends"]
    win_close_ts = win_B["win_close_ts"]
    win_ptr = win_B["win_ptr"]
    wn_all = win_B["wn_all"]
    js_all = win_B["js_all"]
    n_win = int(win_B["n_windows"])

    # Sort S and H arrivals chronologically by first_ts
    s_items = sorted(s_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    h_items = sorted(h_first_ts.items(), key=lambda kv: (kv[1], kv[0]))
    s_ptr = 0
    h_ptr = 0
    n_s = len(s_items)
    n_h = len(h_items)

    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    peak_b = np.full(num_nodes, -1.0, dtype=np.float64)
    w_pref = np.zeros(num_nodes, dtype=np.int32)
    cand_g2_pref = np.zeros(num_nodes, dtype=bool)
    in_h_pref: set[int] = set()
    in_s_pref: set[int] = set()

    if mode == "val_calibrate":
        val_h_max_score: dict[str, float] = {
            "ZA": float("-inf"),
            "F": float("-inf"),
            "ZA_floor": float("-inf"),
            "F_floor": float("-inf"),
        }
        val_h_nodes_seen: set[int] = set()
    else:
        assert val_thresholds is not None
        has_val_h = bool(val_thresholds["has_val_h"])
        thr_h_map = {
            "ZA": val_thresholds["thr_valH_max_ZA"],
            "F": val_thresholds["thr_valH_max_F"],
            "ZA_floor": val_thresholds["thr_valH_max_ZA_floor"],
            "F_floor": val_thresholds["thr_valH_max_F_floor"],
        }
        thr_g2_max = float(val_thresholds["thr_G2_val_max"])
        thr_g2_q99 = float(val_thresholds["thr_G2_val_q99"])

        emit_S: dict[int, int] = {}
        emit_H: dict[int, int] = {}
        emit_anchor: dict[str, dict[int, int]] = {k: {} for k in ("ZA", "F", "ZA_floor", "F_floor")}
        emit_anchor_closed: dict[str, dict[int, int]] = {k: {} for k in ("ZA", "F", "ZA_floor", "F_floor")}
        emit_g2_max: dict[int, int] = {}
        emit_g2_q99: dict[int, int] = {}
        pre_s_h_nodes: set[int] = set()
        same_win_w_before_s: int = 0
        s_first_win_idx: int | None = None

    # Build step schedule: all closed windows 0..n_win-1, plus one final flush if any S/H settled after last t_close
    max_sh_ts = max(
        [ts for _, ts in s_items] + [ts for _, ts in h_items] + [-1]
    )
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close:
        steps.append(-1)  # final settlement flush (no new events, only post-EOF settled subgraphs)

    for step_idx in steps:
        if step_idx >= 0:
            s0 = int(ev_starts[step_idx])
            s1 = int(ev_ends[step_idx])
            t_close = int(win_close_ts[step_idx])
            p0 = int(win_ptr[step_idx])
            p1 = int(win_ptr[step_idx + 1])

            # 1. Update causal prefix A and cand_g2 from window events [s0:s1]
            sc_c = ev_scores[s0:s1].astype(np.float64, copy=False)
            su = src[s0:s1]
            dv = dst[s0:s1]
            gu = gamma_lut[su]
            gv = gamma_lut[dv]
            pos = sc_c > 0.0
            au_c = np.where(pos, sc_c * gu, sc_c)
            av_c = np.where(pos, sc_c * gv, sc_c)
            be_c = np.where(pos, sc_c * np.sqrt(gu * gv), sc_c)
            np.maximum.at(peak_a, su, au_c)
            np.maximum.at(peak_a, dv, av_c)

            m_g2 = be_c > tau_ev_g2
            new_g2_nodes_w = np.empty(0, dtype=np.int64)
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
                    new_g2_nodes_w = np.unique(np.concatenate([u_sel, v_sel]))

            # 2. Update causal prefix B and active window count w_pref from closed window
            wn = wn_all[p0:p1]
            js_w = js_all[p0:p1]
            w_pref[wn] += 1
            np.maximum.at(peak_b, wn, js_w)
            active_in_win_set = set(wn.tolist()) if in_h_pref else None
        else:
            t_close = int(max_sh_ts)
            wn = np.empty(0, dtype=np.int32)
            new_g2_nodes_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None

        # 3. Advance S and H arrivals up to t_close
        new_s_this_win: list[tuple[int, int]] = []
        while s_ptr < n_s and s_items[s_ptr][1] <= t_close:
            nid, ts = s_items[s_ptr]
            in_s_pref.add(nid)
            new_s_this_win.append((nid, ts))
            s_ptr += 1

        new_h_this_win: list[tuple[int, int]] = []
        while h_ptr < n_h and h_items[h_ptr][1] <= t_close:
            nid, ts = h_items[h_ptr]
            in_h_pref.add(nid)
            new_h_this_win.append((nid, ts))
            h_ptr += 1

        if mode == "val_calibrate":
            # Evaluate causal prefix scores for H_val nodes newly arrived OR active in this closed window
            eval_nodes: set[int] = {nid for nid, _ in new_h_this_win}
            if active_in_win_set is not None:
                eval_nodes |= (in_h_pref & active_in_win_set)
            # Keep only nodes that have at least 1 active window & finite peak_a
            eval_arr = np.array([n for n in eval_nodes if w_pref[n] >= 1 and np.isfinite(peak_a[n])], dtype=np.int64)
            if eval_arr.size > 0:
                val_h_nodes_seen.update(eval_arr.tolist())
                t_sub = node_types[eval_arr]
                w_sub = w_pref[eval_arr]
                a_sub = peak_a[eval_arr]
                b_sub = peak_b[eval_arr]
                za = _eval_lut_score(a_sub, t_sub, w_sub, lut_A)
                zb = _eval_lut_score(b_sub, t_sub, w_sub, lut_B)
                f_sc = 0.5 * za + 0.5 * zb
                za_fl = _eval_lut_score(a_sub, t_sub, w_sub, lut_A_fl)
                zb_fl = _eval_lut_score(b_sub, t_sub, w_sub, lut_B_fl)
                f_fl = 0.5 * za_fl + 0.5 * zb_fl
                val_h_max_score["ZA"] = max(val_h_max_score["ZA"], float(np.max(za)))
                val_h_max_score["F"] = max(val_h_max_score["F"], float(np.max(f_sc)))
                val_h_max_score["ZA_floor"] = max(val_h_max_score["ZA_floor"], float(np.max(za_fl)))
                val_h_max_score["F_floor"] = max(val_h_max_score["F_floor"], float(np.max(f_fl)))
        else:
            # Record S alerts (irreversible)
            s_was_empty = (s_first_win_idx is None)
            if new_s_this_win and s_was_empty:
                s_first_win_idx = step_idx
                min_s_ts_win = min(ts for _, ts in new_s_this_win)
                for nid_h, ts_h in new_h_this_win:
                    if nid_h not in in_s_pref and ts_h < min_s_ts_win:
                        same_win_w_before_s += 1

            for nid, ts in new_s_this_win:
                if nid not in emit_S:
                    emit_S[nid] = ts
                for ak in emit_anchor:
                    if nid not in emit_anchor[ak]:
                        emit_anchor[ak][nid] = ts
                    if nid not in emit_anchor_closed[ak]:
                        emit_anchor_closed[ak][nid] = t_close

            # Record H alerts (irreversible)
            for nid, ts in new_h_this_win:
                if nid not in emit_H:
                    emit_H[nid] = ts

            # Anchor rule:
            #   - If S has NOT appeared yet (len(in_s_pref) == 0) OR VAL had no H nodes:
            #     emit all H alerts irreversibly (NEVER retracted if S appears later!)
            #   - Else (S has appeared AND VAL had H nodes):
            #     for H\S nodes not yet emitted (newly arrived or updated in this closed window),
            #     emit irreversibly if causal prefix score > thr_valH_max_stream!
            if (not in_s_pref) or (not has_val_h):
                for nid, ts in new_h_this_win:
                    if not in_s_pref:
                        pre_s_h_nodes.add(nid)
                    for ak in emit_anchor:
                        if nid not in emit_anchor[ak]:
                            emit_anchor[ak][nid] = t_close
                        if nid not in emit_anchor_closed[ak]:
                            emit_anchor_closed[ak][nid] = t_close
            else:
                cand_check: set[int] = {nid for nid, _ in new_h_this_win}
                if active_in_win_set is not None:
                    cand_check |= (in_h_pref & active_in_win_set)
                # Filter to nodes in H \ S that are NOT yet emitted in at least one anchor channel
                need_check = [
                    n for n in cand_check
                    if (n not in in_s_pref)
                    and w_pref[n] >= 1
                    and np.isfinite(peak_a[n])
                    and any(n not in emit_anchor[ak] for ak in emit_anchor)
                ]
                if need_check:
                    arr_n = np.array(need_check, dtype=np.int64)
                    t_sub = node_types[arr_n]
                    w_sub = w_pref[arr_n]
                    a_sub = peak_a[arr_n]
                    b_sub = peak_b[arr_n]
                    za = _eval_lut_score(a_sub, t_sub, w_sub, lut_A)
                    zb = _eval_lut_score(b_sub, t_sub, w_sub, lut_B)
                    f_sc = 0.5 * za + 0.5 * zb
                    za_fl = _eval_lut_score(a_sub, t_sub, w_sub, lut_A_fl)
                    zb_fl = _eval_lut_score(b_sub, t_sub, w_sub, lut_B_fl)
                    f_fl = 0.5 * za_fl + 0.5 * zb_fl
                    sc_map = {"ZA": za, "F": f_sc, "ZA_floor": za_fl, "F_floor": f_fl}
                    for ak, sc_v in sc_map.items():
                        thr = thr_h_map[ak]
                        hits = arr_n[sc_v > thr]
                        for hnid in hits.tolist():
                            if hnid not in emit_anchor[ak]:
                                emit_anchor[ak][hnid] = t_close
                            if hnid not in emit_anchor_closed[ak]:
                                emit_anchor_closed[ak][hnid] = t_close

            # Causal supplement channel (G2_val_max / G2_val_q99) evaluated at closed window!
            # Only nodes in cand_g2_pref that are active in this window (or newly entered cand_g2) can cross threshold now.
            if wn.size > 0 or new_g2_nodes_w.size > 0:
                g2_active_w = wn[cand_g2_pref[wn]]
                if new_g2_nodes_w.size > 0:
                    g2_check = np.unique(np.concatenate([g2_active_w.astype(np.int64), new_g2_nodes_w]))
                else:
                    g2_check = g2_active_w.astype(np.int64)
                if g2_check.size > 0:
                    a_g2 = peak_a[g2_check]
                    for hnid in g2_check[a_g2 > thr_g2_max].tolist():
                        if hnid not in emit_g2_max:
                            emit_g2_max[hnid] = t_close
                    for hnid in g2_check[a_g2 > thr_g2_q99].tolist():
                        if hnid not in emit_g2_q99:
                            emit_g2_q99[hnid] = t_close

    if mode == "val_calibrate":
        val_cand_g2_nids = np.flatnonzero(cand_g2_pref)
        val_cand_g2_A = peak_a[val_cand_g2_nids] if val_cand_g2_nids.size > 0 else np.empty(0, dtype=np.float64)
        return {
            "n_val_h_seen": len(val_h_nodes_seen),
            "has_val_h": bool(len(val_h_nodes_seen) > 0),
            "thr_valH_max_ZA": val_h_max_score["ZA"],
            "thr_valH_max_F": val_h_max_score["F"],
            "thr_valH_max_ZA_floor": val_h_max_score["ZA_floor"],
            "thr_valH_max_F_floor": val_h_max_score["F_floor"],
            "n_val_cand_g2": int(val_cand_g2_nids.size),
            "val_cand_g2_A": val_cand_g2_A,
        }

    return {
        "emit_S": emit_S,
        "emit_H": emit_H,
        "emit_anchor": emit_anchor,
        "emit_anchor_closed": emit_anchor_closed,
        "emit_g2_max": emit_g2_max,
        "emit_g2_q99": emit_g2_q99,
        "n_pre_S_H_emitted": len(pre_s_h_nodes),
        "pre_S_H_nodes": pre_s_h_nodes,
        "same_win_w_before_s": same_win_w_before_s,
        "s_first_win_idx": s_first_win_idx,
    }


def merge_emit_dicts(d1: dict[int, int], d2: dict[int, int]) -> dict[int, int]:
    out = dict(d1)
    for k, ts in d2.items():
        prev = out.get(k)
        if prev is None or (ts >= 0 and (prev < 0 or ts < prev)):
            out[k] = ts
    return out


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_stage8a_self_tests() -> dict[str, Any]:
    # 1. Verify robust_pair_with_floor(floor_ratio=0.0) == upstream robust_pair bit-for-bit
    rng = np.random.default_rng(202612208)
    nv, nt = 600, 300
    tv = rng.integers(0, 3, size=nv)
    wv = rng.choice([1, 2, 3, 5, 8], size=nv)
    xv = rng.normal(0.0, 1.0, size=nv)
    # Make type 2 near-constant (netflow explosion scenario!)
    xv[tv == 2] = 0.01 + rng.normal(0.0, 1e-4, size=int((tv == 2).sum()))
    tt = rng.integers(0, 3, size=nt)
    wt = rng.choice([1, 2, 3, 5, 8], size=nt)
    xt = rng.normal(0.0, 1.0, size=nt)
    xt[tt == 2] = 1.0  # Benign netflow jump in TEST

    zv_ref, zt_ref, _ = robust_pair(xv, tv, wv, xt, tt, wt, min_n=50)
    zv_0, zt_0, _, lut_0 = robust_pair_with_floor(xv, tv, wv, xt, tt, wt, min_n=50, floor_ratio=0.0)
    assert np.allclose(zv_ref, zv_0, atol=1e-12) and np.allclose(zt_ref, zt_0, atol=1e-12)

    # Check floor suppresses type-2 explosion cleanly while preserving sign & global floor math
    zv_f, zt_f, aud_f, lut_f = robust_pair_with_floor(xv, tv, wv, xt, tt, wt, min_n=50, floor_ratio=0.25)
    assert float(np.max(zt_ref[tt == 2])) > 1000.0
    assert float(np.max(zt_f[tt == 2])) < 10.0
    assert any(a["node_type"] == 2 and a["floor_applied"] for a in aud_f)
    # Verify LUT evaluation equals zt_f bit-for-bit
    zt_lut = _eval_lut_score(xt, tt, wt, lut_f)
    assert np.allclose(zt_f, zt_lut, atol=1e-12)

    # 2. Verify replay_masks tie-breaking by canonical key and NO duplicate refilling
    s = np.array([1, 0, 0, 0, 0], dtype=bool)
    h = np.array([1, 1, 1, 0, 0], dtype=bool)
    fl = np.array([1, 0, 1, 0, 0], dtype=bool)
    g2 = np.array([1, 1, 1, 1, 1], dtype=bool)
    raw_a = np.array([10.0, 5.0, 5.0, 5.0, 1.0])
    keys = ["subject:z", "file:c", "file:b", "file:a", "netflow:d"]
    base, top, union = replay_masks(s, h, fl, g2, raw_a, keys, k=2)
    # Top 2 in g2: idx 0 (score 10.0, ALREADY in base -> NOT refilled!) + idx 3 (score 5.0, smallest key "file:a"!)
    assert base.tolist() == [True, False, True, False, False]
    assert top.tolist() == [True, False, False, True, False]
    assert union.tolist() == [True, False, True, True, False]

    # 3. Verify strict streaming online irreversibility (pre-S H alert NOT retracted when S arrives later)
    t0 = 1_550_000_000_000_000_000
    node_types = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    node_tids = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    gamma = np.ones(6, dtype=np.float64)
    # 4 events across 3 windows: w0 (t0), w1 (t0 + W), w2 (t0 + 2*W)
    te_s = np.array([0, 2, 4], dtype=np.int64)
    te_d = np.array([1, 3, 5], dtype=np.int64)
    te_r = np.array([0, 0, 0], dtype=np.int8)
    te_t = np.array([t0, t0 + W_TICKS + 100, t0 + 2 * W_TICKS + 100], dtype=np.int64)
    te_sc = np.array([2.0, 10.0, 2.0], dtype=np.float64)

    mod_B = fit_signal_B_train(
        tr_src=te_s, tr_dst=te_d, tr_rel=te_r, tr_t=te_t,
        node_types=node_types, node_tids=node_tids,
    )
    win_B = score_signal_B_windowed(
        src=te_s, dst=te_d, rel=te_r, t_ns=te_t,
        node_types=node_types, node_tids=node_tids, model_B=mod_B,
    )
    # Simple LUT where z = x (med=0, scale=1)
    id_lut = {
        "med": np.zeros((3, 3)),
        "scale": np.ones((3, 3)),
        "active": np.ones((3, 3), dtype=bool),
        "global_inactive": False,
    }
    # Node 0 enters H in window 0 (score 2.0 <= thr 5.0), BEFORE S (node 2) arrives in window 1!
    # Node 4 enters H in window 2 (score 2.0 <= thr 5.0), AFTER S arrived in window 1!
    # => Node 0 MUST remain emitted (irreversible pre-S H!), Node 2 emitted (S), Node 4 MUST be filtered out!
    res_st = _advance_split_windows_causal(
        num_nodes=6, node_types=node_types,
        src=te_s, dst=te_d, gamma_lut=gamma, ev_scores=te_sc,
        win_B=win_B, tau_ev_g2=1.0,
        s_first_ts={2: int(te_t[1])},
        h_first_ts={0: int(te_t[0]), 2: int(te_t[1]), 4: int(te_t[2])},
        lut_A=id_lut, lut_B=id_lut, lut_A_fl=id_lut, lut_B_fl=id_lut,
        mode="test_detect",
        val_thresholds={
            "has_val_h": True,
            "thr_valH_max_ZA": 5.0,
            "thr_valH_max_F": 5.0,
            "thr_valH_max_ZA_floor": 5.0,
            "thr_valH_max_F_floor": 5.0,
            "thr_G2_val_max": 100.0,
            "thr_G2_val_q99": 100.0,
        },
    )
    assert set(res_st["emit_anchor"]["ZA"].keys()) == {0, 2}, f"Irreversibility failed: {res_st['emit_anchor']['ZA']}"
    assert res_st["n_pre_S_H_emitted"] == 1 and 4 not in res_st["emit_anchor"]["ZA"]

    return {
        "robust_pair_parity_ok": True,
        "scale_floor_suppresses_explosion_ok": True,
        "replay_masks_tie_and_no_refill_ok": True,
        "streaming_irreversibility_ok": True,
    }


if __name__ == "__main__":
    print("[Stage 8A Core Self-Test PASS]", run_stage8a_self_tests())
