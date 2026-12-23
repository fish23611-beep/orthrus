#!/usr/bin/env python3
"""Phase 2B Stage 6B core algorithms & exact brute-force synthetic self-test suite.

Implements:
1. Component scores: M, R0, R2, R3, R4, R4_log (float64 precision).
2. VAL calibration: A (candidate-filtered win1h_top2), B (all-candidate r win1h_top2), T_j for R2/R3/R4/R4_log.
3. Single-pass joint streaming engine for D (D_H0, D_A) and W (W_raw, W_max 1.00/1.05, W_joint, W_joint2).
4. E_gap single-variable breakpoint detector on VAL descending b(e).
5. Short synthetic stream self-test covering same-timestamp (dt=0), exact 900s boundary vs 900s+1ns,
   duplicate events, window expiration (D / W pairs / W_joint self-attr), and alert non-retraction,
   verified bit-for-bit against O(N^2) brute-force references.
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from typing import Any

import numpy as np

W_SEC = 900.0
TIME_SCALE = 1_000_000_000
W_TICKS = int(round(W_SEC * TIME_SCALE))
REBASE_TICKS = 100 * W_TICKS  # 90,000s -> exp(100) ~= 2.68e43
WIN1H_TICKS = 3600 * TIME_SCALE

ENERGY_ETA = 0.25
ENERGY_C_MAX = 10

RANKERS = ("R0", "R2", "R3", "R4", "R4_log")
ONLINE_COMP_RANKERS = ("R2", "R3", "R4", "R4_log")


def compute_component_scores(sg: dict[str, Any]) -> dict[str, float]:
    """Compute M, R0, R2, R3, R4, R4_log in float64 precision."""
    p = float(sg["max_active_node_score"])
    e = float(sg["energy"])
    d = int(sg["n_template_edges"])
    n = int(sg["n_active_nodes"])

    d_eff = min(max(1, d), ENERGY_C_MAX)
    m = e / (1.0 + ENERGY_ETA * math.log(float(d_eff)))
    p_pos = max(p, 0.0)
    r0 = p
    r2 = math.sqrt(p_pos * max(e, 0.0))
    r3 = math.sqrt(p_pos * max(m, 0.0))
    n_eff = max(3, n)
    r4 = r3 * math.sqrt(3.0 / float(n_eff))
    r4_log = r3 / (1.0 + 0.25 * math.log(float(n_eff) / 3.0))
    return {
        "P": p,
        "E": e,
        "M": m,
        "d": float(d),
        "n": float(n),
        "R0": r0,
        "R2": r2,
        "R3": r3,
        "R4": r4,
        "R4_log": r4_log,
    }


def compute_metrics(tp: int, fp: int, eval_universe: int, n_gt_active: int) -> dict[str, Any]:
    fn = n_gt_active - tp
    tn = eval_universe - n_gt_active - fp
    assert tp + fp + fn + tn == eval_universe, f"Confusion sum mismatch: {tp}+{fp}+{fn}+{tn} != {eval_universe}"
    prec_def = (tp + fp) > 0
    prec = (tp / float(tp + fp)) if prec_def else 0.0
    rec = (tp / float(n_gt_active)) if n_gt_active > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc_def = den > 0.0
    mcc = float((tp * tn - fp * fn) / math.sqrt(den)) if mcc_def else 0.0
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "precision_defined": bool(prec_def),
        "mcc_defined": bool(mcc_def),
        "zero_alert": bool((tp + fp) == 0),
    }


def calibrate_val_A_and_B(
    *,
    val_t: np.ndarray,
    val_b: np.ndarray,
    val_au: np.ndarray,
    val_av: np.ndarray,
    tau_ev: float,
    tau_high_h0: float,
    val_qual_subgraphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute VAL calibrations for A (candidate-filtered win1h_top2) and B (all-candidate r win1h_top2),
    plus T_j = 1.05 * max(B, max_val_comp R_j) for j in {R2, R3, R4, R4_log}.
    Hour bins start from original VAL start min(val_t).
    """
    val_t_min = int(np.min(val_t)) if val_t.size > 0 else 0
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
        # Sort non-empty bins descending by peak (deterministic tie-break by smaller bin_id)
        order = sorted(range(int(uniq_b.size)), key=lambda bi: (-float(b_max[bi]), int(uniq_b[bi])))
        chosen_pos = order[1] if len(order) >= 2 else order[0]
        chosen_bin = int(uniq_b[chosen_pos])
        chosen_val = float(b_max[chosen_pos])
        # Exact argmax event in chosen_bin (earliest event on exact tie)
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

    # Rule A: candidate-filtered max(a_u, a_v)
    cand_attr = max_attr[cand_idx]
    a_win = _win1h_second_nonempty(cand_idx, cand_attr)
    vc_r0 = val_comp_peaks["R0"]
    if not a_win["defined"]:
        tau_high_A = tau_high_h0
        a_ctrl_type = "fallback_H0_no_val_cand"
        a_ctrl_bin = None
        a_ctrl_ev = None
        a_ctrl_cid = None
    else:
        if vc_r0 is not None and vc_r0[0] > a_win["val"]:
            tau_high_A = 1.05 * vc_r0[0]
            a_ctrl_type = "val_qual_comp"
            a_ctrl_bin = None
            a_ctrl_ev = None
            a_ctrl_cid = vc_r0[1]
        else:
            tau_high_A = 1.05 * a_win["val"]
            a_ctrl_type = "val_cand_win1h_top2" if a_win["n_nonempty_bins"] >= 2 else "val_cand_win1h_single_bin"
            a_ctrl_bin = a_win["bin_id"]
            a_ctrl_ev = a_win["ev_idx"]
            a_ctrl_cid = None

    # Rule B: all VAL candidate events -> r = sqrt(max(a_u, a_v, 0) * max(b - tau_ev, 0))
    cand_r = np.sqrt(
        np.maximum(cand_attr, 0.0) * np.maximum(val_b[cand_idx] - tau_ev, 0.0)
    )
    b_win = _win1h_second_nonempty(cand_idx, cand_r)

    tj_map: dict[str, dict[str, Any]] = {}
    for rk in ONLINE_COMP_RANKERS:
        vc_rk = val_comp_peaks[rk]
        b_def = b_win["defined"]
        if (not b_def) and (vc_rk is None):
            tj_map[rk] = {
                "tau": None,
                "fallback_h0": True,
                "ctrl_type": "fallback_H0_both_empty",
                "ctrl_bin": None,
                "ctrl_ev_idx": None,
                "ctrl_comp_id": None,
                "val_comp_max": None,
                "B_val": None,
            }
        elif b_def and (vc_rk is None or b_win["val"] >= vc_rk[0]):
            tj_map[rk] = {
                "tau": 1.05 * float(b_win["val"]),
                "fallback_h0": False,
                "ctrl_type": "val_cand_r_win1h_top2" if b_win["n_nonempty_bins"] >= 2 else "val_cand_r_win1h_single_bin",
                "ctrl_bin": b_win["bin_id"],
                "ctrl_ev_idx": b_win["ev_idx"],
                "ctrl_comp_id": None,
                "val_comp_max": vc_rk[0] if vc_rk is not None else None,
                "B_val": float(b_win["val"]),
            }
        else:
            assert vc_rk is not None
            tj_map[rk] = {
                "tau": 1.05 * float(vc_rk[0]),
                "fallback_h0": False,
                "ctrl_type": "val_qual_comp",
                "ctrl_bin": None,
                "ctrl_ev_idx": None,
                "ctrl_comp_id": vc_rk[1],
                "val_comp_max": float(vc_rk[0]),
                "B_val": float(b_win["val"]) if b_def else None,
            }

    return {
        "n_val_cand_edges": int(cand_idx.size),
        "A": {
            "tau": float(tau_high_A),
            "fallback_h0": not a_win["defined"],
            "ctrl_type": a_ctrl_type,
            "ctrl_bin": a_ctrl_bin,
            "ctrl_ev_idx": a_ctrl_ev,
            "ctrl_comp_id": a_ctrl_cid,
            "val_comp_max": vc_r0[0] if vc_r0 is not None else None,
            "win_val": a_win["val"],
            "n_nonempty_bins": a_win["n_nonempty_bins"],
        },
        "B": b_win,
        "T": tj_map,
    }


def detect_egap_breakpoint(
    val_b: np.ndarray,
    tau_ev_e0: float,
    k_val: int,
    p99_val_b: float,
) -> dict[str, Any]:
    """E_gap single-variable breakpoint detection on VAL descending b(e).

    Check 1-based i = 2 .. k_val - 1 for adjacent positive ratios b_i / b_{i+1}.
    On exact tie of max ratio, take larger i.
    If max_ratio >= 10 and b_{i+1} <= 2 * P99_VAL(b), take max(E0, sqrt(b_i * b_{i+1})), else E0.
    """
    n = int(val_b.size)
    k_eff = min(int(k_val), n)
    # Only need top max(k_eff, 30) elements in descending order (O(N) partition!)
    top_m = min(n, max(k_eff + 2, 32))
    if top_m < n:
        part = np.partition(val_b, n - top_m)[n - top_m :]
        b_desc = np.sort(part)[::-1]
    else:
        b_desc = np.sort(val_b)[::-1]

    best_i: int | None = None
    max_ratio = float("-inf")
    best_bi: float | None = None
    best_bi1: float | None = None

    for i_1b in range(2, k_eff):  # 1-based i = 2 .. k_val - 1
        bi = float(b_desc[i_1b - 1])
        bi1 = float(b_desc[i_1b])
        if bi > 0.0 and bi1 > 0.0:
            ratio = bi / bi1
            # On tie, take larger i (>=)
            if ratio >= max_ratio:
                max_ratio = ratio
                best_i = i_1b
                best_bi = bi
                best_bi1 = bi1

    cond_ratio = (best_i is not None) and (max_ratio >= 10.0)
    cond_p99 = (best_bi1 is not None) and (best_bi1 <= 2.0 * p99_val_b)
    triggered = bool(cond_ratio and cond_p99)
    if triggered:
        assert best_bi is not None and best_bi1 is not None
        geom = math.sqrt(best_bi * best_bi1)
        tau_ev_gap = max(float(tau_ev_e0), geom)
    else:
        geom = None
        tau_ev_gap = float(tau_ev_e0)

    changed = abs(tau_ev_gap - float(tau_ev_e0)) > 1e-15
    return {
        "k_val": int(k_val),
        "p99_val_b": float(p99_val_b),
        "two_p99_val_b": float(2.0 * p99_val_b),
        "best_i": best_i,
        "b_i": best_bi,
        "b_i_plus_1": best_bi1,
        "max_ratio": float(max_ratio) if best_i is not None else None,
        "cond_ratio_ge_10": cond_ratio,
        "cond_bi1_le_2p99": cond_p99,
        "triggered": triggered,
        "geom_mid": geom,
        "tau_ev_e0": float(tau_ev_e0),
        "tau_ev_gap": float(tau_ev_gap),
        "threshold_changed": bool(changed),
        "b_22": float(b_desc[21]) if b_desc.size >= 22 else None,
        "b_23": float(b_desc[22]) if b_desc.size >= 23 else None,
        "b_1": float(b_desc[0]) if b_desc.size >= 1 else None,
        "b_k_val": float(b_desc[k_eff - 1]) if k_eff >= 1 else None,
    }


# ---------------------------------------------------------------------------
# Single-Pass Joint Streaming Engine for D (D_H0, D_A) and W (all variants)
# ---------------------------------------------------------------------------

class _DirectedDState:
    __slots__ = (
        "cur_t",
        "pending",
        "dq_all_au",
        "dq_all_av",
        "dq_hi0_au",
        "dq_hi0_av",
        "dq_hiA_au",
        "dq_hiA_av",
    )

    def __init__(self, t0: int) -> None:
        self.cur_t = t0
        # list of (t, ev_idx, au, av, pk) at cur_t
        self.pending: list[tuple[int, int, float, float, float]] = []
        # monotonic decreasing deques of (t, val, ev_idx)
        self.dq_all_au: deque[tuple[int, float, int]] = deque()
        self.dq_all_av: deque[tuple[int, float, int]] = deque()
        self.dq_hi0_au: deque[tuple[int, float, int]] = deque()
        self.dq_hi0_av: deque[tuple[int, float, int]] = deque()
        self.dq_hiA_au: deque[tuple[int, float, int]] = deque()
        self.dq_hiA_av: deque[tuple[int, float, int]] = deque()


def _dq_push_max(dq: deque[tuple[int, float, int]], t: int, val: float, ev_idx: int) -> None:
    # Pop strictly worse, or equal value with strictly older timestamp (keep earliest ev_idx at exact same (t, val))
    while dq and (dq[-1][1] < val or (dq[-1][1] == val and dq[-1][0] < t)):
        dq.pop()
    dq.append((t, val, ev_idx))


def _dq_expire(dq: deque[tuple[int, float, int]], cutoff: int) -> None:
    while dq and dq[0][0] < cutoff:
        dq.popleft()


class _EntityWState:
    __slots__ = ("t_ref", "last_ts", "pairs", "heap", "scaled_sum", "pops", "self_attr_dq")

    def __init__(self, t0: int) -> None:
        self.t_ref = t0
        self.last_ts = t0
        # p_key -> monotonic decreasing deque of (t_e, y_e, ev_idx, peer_nid, a_peer)
        self.pairs: dict[int, deque[tuple[int, float, int, int, float]]] = {}
        self.heap: list[tuple[int, int]] = []
        self.scaled_sum = 0.0
        self.pops = 0
        # 900s monotonic decreasing deque of (t_e, a_self, ev_idx) over ALL b > q events touching this entity
        self.self_attr_dq: deque[tuple[int, float, int]] = deque()


def run_joint_D_and_W_stream(
    *,
    ev_indices: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    t_ns: np.ndarray,
    b_e: np.ndarray,
    a_u: np.ndarray,
    a_v: np.ndarray,
    node_tids: np.ndarray,
    tau_ev: float,
    q_val: float,
    tau_high_h0: float,
    tau_high_a: float,
    w_thresholds: dict[str, float] | None = None,
    w_enabled: bool = True,
    track_window_peers_for_nids: set[int] | None = None,
) -> dict[str, Any]:
    """Single chronological pass over pre-filtered events (b_e > q_val) executing BOTH:
    - D_H0 & D_A on original candidate events (b_e > tau_ev & max(a_u, a_v) > tau_ev)
    - W (entity peak A_v(t), W_raw, W_max 1.00/1.05, W_joint, W_joint2) on b_e > q_val.

    w_thresholds keys (when running TEST; None when calibrating on VAL):
      - "w_raw": tau_acc_ent_raw
      - "w_max_100": 1.00 * val_A_max
      - "w_max_105": 1.05 * val_A_max
      - "w_joint": tau_acc_ent_eff
    """
    n_ev = int(src.size)
    inv_w = 1.0 / float(W_TICKS)
    w_ticks = W_TICKS
    rebase_ticks = REBASE_TICKS
    heappop = heapq.heappop
    heappush = heapq.heappush
    exp = math.exp

    # D state & outputs
    d_states: dict[tuple[int, int, int], _DirectedDState] = {}
    d_h0_first_ts: dict[int, int] = {}
    d_h0_evidence: dict[int, tuple[int, int]] = {}  # nid -> (ev1_idx, ev2_idx)
    d_h0_trigger_events = 0
    d_a_first_ts: dict[int, int] = {}
    d_a_evidence: dict[int, tuple[int, int]] = {}
    d_a_trigger_events = 0

    # W state & outputs
    w_states: dict[int, _EntityWState] = {}
    entity_A_peak: dict[int, float] = {}
    entity_max_pairs: dict[int, int] = {}
    n_valid_updates = 0

    has_w_thrs = (w_thresholds is not None) and w_enabled
    thr_raw = float(w_thresholds["w_raw"]) if has_w_thrs and "w_raw" in w_thresholds else float("inf")
    thr_wmax_100 = float(w_thresholds["w_max_100"]) if has_w_thrs and "w_max_100" in w_thresholds else float("inf")
    thr_wmax_105 = float(w_thresholds["w_max_105"]) if has_w_thrs and "w_max_105" in w_thresholds else float("inf")
    thr_joint = float(w_thresholds["w_joint"]) if has_w_thrs and "w_joint" in w_thresholds else float("inf")

    w_raw_first_ts: dict[int, int] = {}
    w_raw_evidence: dict[int, dict[str, Any]] = {}
    w_max_100_first_ts: dict[int, int] = {}
    w_max_100_evidence: dict[int, dict[str, Any]] = {}
    w_max_105_first_ts: dict[int, int] = {}
    w_max_105_evidence: dict[int, dict[str, Any]] = {}
    w_joint_first_ts: dict[int, int] = {}
    w_joint_evidence: dict[int, dict[str, Any]] = {}
    w_joint2_first_ts: dict[int, int] = {}
    w_joint2_evidence: dict[int, dict[str, Any]] = {}
    w_joint2_investigation: dict[int, set[int]] = {}  # center -> non-alerted associated peers

    # Diagnostic sets for W_joint individual condition filtering
    wj_ever_cond1: set[int] = set()  # A_v(t) > thr_joint
    wj_ever_cond2: set[int] = set()  # win_max_av > tau_ev on some valid update (len(pairs)>=2)
    wj_ever_cond2_any_bq: set[int] = set()  # a_v > tau_ev on ANY b > q event (even if <2 pairs)

    # Optional full 900s peer window tracker (for CLEARSCOPE_E3 center 282354 investigation breakdown)
    peer_win_dq: dict[int, deque[tuple[int, int, float, int]]] = {}
    peer_win_at_first_hit: dict[int, dict[str, Any]] = {}
    if track_window_peers_for_nids:
        for tn in track_window_peers_for_nids:
            peer_win_dq[tn] = deque()

    def _extract_top_contribs(st_w: _EntityWState, ti_now: int) -> list[dict[str, Any]]:
        dt_r = ti_now - st_w.t_ref
        decay = 1.0 if dt_r == 0 else exp(-dt_r * inv_w)
        items = []
        for pk_i, dq_i in st_w.pairs.items():
            ts_e, y_e, ev_i, peer_i, a_peer_i = dq_i[0]
            items.append((y_e * decay, ev_i, peer_i, a_peer_i, ts_e, pk_i))
        # Deterministic sort: highest contribution, then earliest ev_idx
        items.sort(key=lambda x: (-x[0], x[1]))
        return [
            {
                "contrib": round(float(c), 6),
                "ev_idx": int(ei),
                "peer": int(pr),
                "a_peer": round(float(ap), 6),
                "t_ns": int(te),
                "tpl_pair_key": int(pk),
            }
            for c, ei, pr, ap, te, pk in items
        ]

    ev_list = ev_indices.tolist()
    u_list = src.tolist()
    v_list = dst.tolist()
    r_list = rel.tolist()
    t_list = t_ns.tolist()
    b_list = b_e.tolist()
    au_list = a_u.tolist()
    av_list = a_v.tolist()
    tu_list = node_tids[src].tolist()
    tv_list = node_tids[dst].tolist()

    for ev_i, u, v, r, ti, bi, aui, avi, tu, tv in zip(
        ev_list, u_list, v_list, r_list, t_list, b_list, au_list, av_list, tu_list, tv_list
    ):
        # ------------------------------------------------------------------
        # Part 1: D_H0 & D_A on original candidate events
        # ------------------------------------------------------------------
        pk_ev = aui if aui >= avi else avi
        if bi > tau_ev and pk_ev > tau_ev:
            d_key = (u, v, r)
            dst_obj = d_states.get(d_key)
            if dst_obj is None:
                dst_obj = _DirectedDState(ti)
                d_states[d_key] = dst_obj
            else:
                if ti > dst_obj.cur_t:
                    # Flush same-ts pending events -> now strictly t1 < ti
                    for pt, pev, pau, pav, ppk in dst_obj.pending:
                        _dq_push_max(dst_obj.dq_all_au, pt, pau, pev)
                        _dq_push_max(dst_obj.dq_all_av, pt, pav, pev)
                        if ppk > tau_high_h0:
                            _dq_push_max(dst_obj.dq_hi0_au, pt, pau, pev)
                            _dq_push_max(dst_obj.dq_hi0_av, pt, pav, pev)
                        if ppk > tau_high_a:
                            _dq_push_max(dst_obj.dq_hiA_au, pt, pau, pev)
                            _dq_push_max(dst_obj.dq_hiA_av, pt, pav, pev)
                    dst_obj.pending.clear()
                    dst_obj.cur_t = ti

                cutoff_d = ti - w_ticks
                _dq_expire(dst_obj.dq_all_au, cutoff_d)
                _dq_expire(dst_obj.dq_all_av, cutoff_d)
                _dq_expire(dst_obj.dq_hi0_au, cutoff_d)
                _dq_expire(dst_obj.dq_hi0_av, cutoff_d)
                _dq_expire(dst_obj.dq_hiA_au, cutoff_d)
                _dq_expire(dst_obj.dq_hiA_av, cutoff_d)

                # Check D_H0
                q0_au = dst_obj.dq_all_au if pk_ev > tau_high_h0 else dst_obj.dq_hi0_au
                if q0_au:
                    q0_av = dst_obj.dq_all_av if pk_ev > tau_high_h0 else dst_obj.dq_hi0_av
                    emitted_0 = False
                    if (aui > tau_ev) or (q0_au[0][1] > tau_ev):
                        emitted_0 = True
                        if u not in d_h0_first_ts:
                            d_h0_first_ts[u] = ti
                            d_h0_evidence[u] = (q0_au[0][2], ev_i)
                    if (avi > tau_ev) or (q0_av[0][1] > tau_ev):
                        emitted_0 = True
                        if v not in d_h0_first_ts:
                            d_h0_first_ts[v] = ti
                            d_h0_evidence[v] = (q0_av[0][2], ev_i)
                    if emitted_0:
                        d_h0_trigger_events += 1

                # Check D_A
                qA_au = dst_obj.dq_all_au if pk_ev > tau_high_a else dst_obj.dq_hiA_au
                if qA_au:
                    qA_av = dst_obj.dq_all_av if pk_ev > tau_high_a else dst_obj.dq_hiA_av
                    emitted_A = False
                    if (aui > tau_ev) or (qA_au[0][1] > tau_ev):
                        emitted_A = True
                        if u not in d_a_first_ts:
                            d_a_first_ts[u] = ti
                            d_a_evidence[u] = (qA_au[0][2], ev_i)
                    if (avi > tau_ev) or (qA_av[0][1] > tau_ev):
                        emitted_A = True
                        if v not in d_a_first_ts:
                            d_a_first_ts[v] = ti
                            d_a_evidence[v] = (qA_av[0][2], ev_i)
                    if emitted_A:
                        d_a_trigger_events += 1

            dst_obj.pending.append((ti, ev_i, aui, avi, pk_ev))

        # ------------------------------------------------------------------
        # Part 2: W (all variants) on b_e > q_val
        # ------------------------------------------------------------------
        d_exc = bi - q_val
        if d_exc <= 0.0:
            continue

        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        ep_specs = ((u, aui, v, avi),) if u == v else ((u, aui, v, avi), (v, avi, u, aui))

        for w, a_self, peer, a_peer in ep_specs:
            if a_self > tau_ev:
                wj_ever_cond2_any_bq.add(w)

            if peer_win_dq and w in peer_win_dq:
                pq = peer_win_dq[w]
                cutoff_p = ti - w_ticks
                while pq and pq[0][0] < cutoff_p:
                    pq.popleft()
                pq.append((ti, peer, a_peer, ev_i))

            st = w_states.get(w)
            if st is None:
                st = _EntityWState(ti)
                w_states[w] = st
            else:
                if (ti - st.last_ts) > w_ticks:
                    st.pairs.clear()
                    st.heap.clear()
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
                            st.scaled_sum += dq[0][1]
                            heappush(hp, (dq[0][0], p_old))
                        else:
                            del pairs[p_old]

                    if (ti - st.t_ref) > rebase_ticks:
                        if st.pairs:
                            scale = exp(-(ti - st.t_ref) * inv_w)
                            new_sum = 0.0
                            for pk_r, dq_r in st.pairs.items():
                                new_dq = deque(
                                    (ts_r, y_r * scale, ev_r, pr_r, ap_r)
                                    for ts_r, y_r, ev_r, pr_r, ap_r in dq_r
                                )
                                st.pairs[pk_r] = new_dq
                                new_sum += new_dq[0][1]
                            st.scaled_sum = new_sum
                            st.pops = 0
                        else:
                            st.scaled_sum = 0.0
                            st.pops = 0
                        st.t_ref = ti

                st.last_ts = ti

            # Update 900s self-attribution deque on every b > q event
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
                if dq[0][0] != old_front_ts:
                    heappush(st.heap, (dq[0][0], p_key))
                if len(st.heap) > 4 * len(pairs) + 16:
                    st.heap = [(dqi[0][0], pki) for pki, dqi in pairs.items()]
                    heapq.heapify(st.heap)

            n_pairs = len(pairs)
            prev_mp = entity_max_pairs.get(w, 0)
            if n_pairs > prev_mp:
                entity_max_pairs[w] = n_pairs

            if n_pairs >= 2:
                if n_pairs <= 16:
                    total_scaled = 0.0
                    for dqi in pairs.values():
                        total_scaled += dqi[0][1]
                    st.scaled_sum = total_scaled
                    st.pops = 0
                elif st.pops >= 64 or st.scaled_sum < 0.0:
                    total_scaled = 0.0
                    for dqi in pairs.values():
                        total_scaled += dqi[0][1]
                    st.scaled_sum = total_scaled
                    st.pops = 0
                else:
                    total_scaled = st.scaled_sum

                a_val = total_scaled if dt_ref == 0 else total_scaled * exp(-dt_ref * inv_w)
                if a_val > 0.0:
                    n_valid_updates += 1
                    prev_pk = entity_A_peak.get(w, 0.0)
                    if a_val > prev_pk:
                        entity_A_peak[w] = a_val

                    if has_w_thrs:
                        # W_raw
                        if a_val > thr_raw and w not in w_raw_first_ts:
                            w_raw_first_ts[w] = ti
                            top_c = _extract_top_contribs(st, ti)
                            w_raw_evidence[w] = {"t_ns": ti, "A_v": round(a_val, 6), "top2": top_c[:2]}

                        # W_max(1.00)
                        if a_val > thr_wmax_100 and w not in w_max_100_first_ts:
                            w_max_100_first_ts[w] = ti
                            top_c = _extract_top_contribs(st, ti)
                            w_max_100_evidence[w] = {"t_ns": ti, "A_v": round(a_val, 6), "top2": top_c[:2]}

                        # W_max(1.05)
                        if a_val > thr_wmax_105 and w not in w_max_105_first_ts:
                            w_max_105_first_ts[w] = ti
                            top_c = _extract_top_contribs(st, ti)
                            w_max_105_evidence[w] = {"t_ns": ti, "A_v": round(a_val, 6), "top2": top_c[:2]}

                        # W_joint & W_joint2
                        cond1 = a_val > thr_joint
                        win_max_av = st.self_attr_dq[0][1]
                        cond2 = win_max_av > tau_ev
                        if cond1:
                            wj_ever_cond1.add(w)
                        if cond2:
                            wj_ever_cond2.add(w)
                        if cond1 and cond2 and w not in w_joint_first_ts:
                            w_joint_first_ts[w] = ti
                            top_c = _extract_top_contribs(st, ti)
                            self_attr_ev = int(st.self_attr_dq[0][2])
                            w_joint_evidence[w] = {
                                "t_ns": ti,
                                "A_v": round(a_val, 6),
                                "win_max_av": round(float(win_max_av), 6),
                                "self_attr_ev_idx": self_attr_ev,
                                "top2": top_c[:2],
                            }
                            # W_joint2: alert center w (earliest ts) + peers of top-2 contributing edges with a_peer > tau_ev
                            prev_j2_w = w_joint2_first_ts.get(w)
                            if prev_j2_w is None or ti < prev_j2_w:
                                w_joint2_first_ts[w] = ti
                                w_joint2_evidence[w] = {
                                    "role": "center",
                                    "center": w,
                                    "t_ns": ti,
                                    "A_v": round(a_val, 6),
                                    "top2": top_c[:2],
                                }
                            inv_peers: set[int] = set()
                            for rank_k, c_item in enumerate(top_c):
                                pr = int(c_item["peer"])
                                if pr == w:
                                    continue
                                if rank_k < 2 and float(c_item["a_peer"]) > tau_ev:
                                    prev_p = w_joint2_first_ts.get(pr)
                                    if prev_p is None or ti < prev_p:
                                        w_joint2_first_ts[pr] = ti
                                        w_joint2_evidence[pr] = {
                                            "role": f"top{rank_k+1}_peer",
                                            "center": w,
                                            "t_ns": ti,
                                            "ev_idx": int(c_item["ev_idx"]),
                                            "a_peer": float(c_item["a_peer"]),
                                        }
                                else:
                                    inv_peers.add(pr)
                            w_joint2_investigation[w] = inv_peers
                            if peer_win_dq and w in peer_win_dq and w not in peer_win_at_first_hit:
                                all_win_peers = sorted({p_i for _, p_i, _, _ in peer_win_dq[w] if p_i != w})
                                peer_win_at_first_hit[w] = {
                                    "hit_ts_ns": ti,
                                    "n_active_tpl_winners": len(top_c),
                                    "active_tpl_winner_peers": sorted({int(c["peer"]) for c in top_c if int(c["peer"]) != w}),
                                    "all_900s_bq_peers": all_win_peers,
                                }

    return {
        "n_prefilter_events": n_ev,
        "D_H0": {
            "first_ts": d_h0_first_ts,
            "evidence": d_h0_evidence,
            "n_trigger_events": d_h0_trigger_events,
        },
        "D_A": {
            "first_ts": d_a_first_ts,
            "evidence": d_a_evidence,
            "n_trigger_events": d_a_trigger_events,
        },
        "W": {
            "n_valid_entities": len(entity_A_peak),
            "n_valid_updates": n_valid_updates,
            "entity_A_peak": entity_A_peak,
            "entity_max_pairs": entity_max_pairs,
            "W_raw": {"first_ts": w_raw_first_ts, "evidence": w_raw_evidence},
            "W_max_100": {"first_ts": w_max_100_first_ts, "evidence": w_max_100_evidence},
            "W_max_105": {"first_ts": w_max_105_first_ts, "evidence": w_max_105_evidence},
            "W_joint": {
                "first_ts": w_joint_first_ts,
                "evidence": w_joint_evidence,
                "ever_cond1": wj_ever_cond1,
                "ever_cond2": wj_ever_cond2,
                "ever_cond2_any_bq": wj_ever_cond2_any_bq,
            },
            "W_joint2": {
                "first_ts": w_joint2_first_ts,
                "evidence": w_joint2_evidence,
                "investigation": w_joint2_investigation,
                "peer_win_at_first_hit": peer_win_at_first_hit,
            },
        },
    }


# ---------------------------------------------------------------------------
# Brute-Force O(N^2) Reference Evaluators & Comprehensive Synthetic Self-Test
# ---------------------------------------------------------------------------

def _brute_force_D_and_W(
    *,
    ev_indices: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    t_ns: np.ndarray,
    b_e: np.ndarray,
    a_u: np.ndarray,
    a_v: np.ndarray,
    node_tids: np.ndarray,
    tau_ev: float,
    q_val: float,
    tau_high_h0: float,
    tau_high_a: float,
    w_thresholds: dict[str, float],
) -> dict[str, Any]:
    d_hist: dict[tuple[int, int, int], list[tuple[int, int, float, float, float]]] = defaultdict(list)
    d_h0_ts: dict[int, int] = {}
    d_a_ts: dict[int, int] = {}

    w_hist: dict[int, list[tuple[int, int, float, float, int, int, float]]] = defaultdict(list)
    ent_peak: dict[int, float] = {}
    w_raw_ts: dict[int, int] = {}
    w_m100_ts: dict[int, int] = {}
    w_m105_ts: dict[int, int] = {}
    w_j_ts: dict[int, int] = {}
    w_j2_ts: dict[int, int] = {}

    for i in range(int(src.size)):
        evi = int(ev_indices[i])
        u = int(src[i])
        v = int(dst[i])
        r = int(rel[i])
        ti = int(t_ns[i])
        bi = float(b_e[i])
        aui = float(a_u[i])
        avi = float(a_v[i])
        pk = max(aui, avi)

        # D
        if bi > tau_ev and pk > tau_ev:
            key = (u, v, r)
            for t1, ev1, au1, av1, pk1 in d_hist[key]:
                dt = ti - t1
                if 0 < dt <= W_TICKS:
                    if max(pk1, pk) > tau_high_h0:
                        if max(au1, aui) > tau_ev and u not in d_h0_ts:
                            d_h0_ts[u] = ti
                        if max(av1, avi) > tau_ev and v not in d_h0_ts:
                            d_h0_ts[v] = ti
                    if max(pk1, pk) > tau_high_a:
                        if max(au1, aui) > tau_ev and u not in d_a_ts:
                            d_a_ts[u] = ti
                        if max(av1, avi) > tau_ev and v not in d_a_ts:
                            d_a_ts[v] = ti
            d_hist[key].append((ti, evi, aui, avi, pk))

        # W
        d_exc = bi - q_val
        if d_exc <= 0.0:
            continue
        tu = int(node_tids[u])
        tv = int(node_tids[v])
        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        eps = ((u, aui, v, avi),) if u == v else ((u, aui, v, avi), (v, avi, u, aui))
        for w, a_self, peer, a_peer in eps:
            w_hist[w].append((ti, p_key, d_exc, a_self, evi, peer, a_peer))
            pair_best: dict[int, tuple[float, int, int, int, float]] = {}
            win_max_av = float("-inf")
            for ts0, pk0, ex0, as0, ev0, pr0, ap0 in w_hist[w]:
                dt = ti - ts0
                if dt <= W_TICKS:
                    if as0 > win_max_av:
                        win_max_av = as0
                    c = math.exp(-dt / float(W_TICKS)) * ex0
                    prev = pair_best.get(pk0)
                    # Same tie-breaking as incremental: higher contrib, or equal with newer t, else earlier ev
                    if prev is None or (c > prev[0]) or (abs(c - prev[0]) <= 0.0 and ts0 > prev[1]):
                        pair_best[pk0] = (c, ts0, ev0, pr0, ap0)
            if len(pair_best) >= 2:
                av_score = sum(x[0] for x in pair_best.values())
                if av_score > ent_peak.get(w, 0.0):
                    ent_peak[w] = av_score
                if av_score > w_thresholds["w_raw"] and w not in w_raw_ts:
                    w_raw_ts[w] = ti
                if av_score > w_thresholds["w_max_100"] and w not in w_m100_ts:
                    w_m100_ts[w] = ti
                if av_score > w_thresholds["w_max_105"] and w not in w_m105_ts:
                    w_m105_ts[w] = ti
                if av_score > w_thresholds["w_joint"] and win_max_av > tau_ev and w not in w_j_ts:
                    w_j_ts[w] = ti
                    if w not in w_j2_ts or ti < w_j2_ts[w]:
                        w_j2_ts[w] = ti
                    top_sorted = sorted(pair_best.values(), key=lambda x: (-x[0], x[2]))
                    for item in top_sorted[:2]:
                        pr_k = item[3]
                        ap_k = item[4]
                        if pr_k != w and ap_k > tau_ev:
                            if pr_k not in w_j2_ts or ti < w_j2_ts[pr_k]:
                                w_j2_ts[pr_k] = ti

    return {
        "D_H0": d_h0_ts,
        "D_A": d_a_ts,
        "ent_peak": ent_peak,
        "W_raw": w_raw_ts,
        "W_max_100": w_m100_ts,
        "W_max_105": w_m105_ts,
        "W_joint": w_j_ts,
        "W_joint2": w_j2_ts,
    }


def run_synthetic_self_tests() -> dict[str, Any]:
    """Run targeted deterministic synthetic stream + random stress test covering all 5 required cases:
    1) Same-timestamp events (dt == 0 must NOT trigger D; W handles cleanly)
    2) Exact 900s boundary (dt == 900s included; dt == 900s + 1ns excluded)
    3) Duplicate events (repeated (src,dst,rel) and template pairs)
    4) Window expiration (D history, W pair deques, and W_joint self-attr deque expiring!)
    5) Issued alert non-retraction (later window drop/decay never retracts or shifts first alert ts)
    """
    t0 = 1_550_000_000_000_000_000
    node_tids = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int64)
    tau_ev = 2.0
    q_val = 0.5
    tau_high_h0 = 6.0
    tau_high_a = 4.5
    w_thrs = {"w_raw": 1.5, "w_max_100": 3.5, "w_max_105": 4.0, "w_joint": 1.5}

    # Handcrafted deterministic stream testing EVERY single edge case explicitly!
    # Columns: (src, dst, rel, t_ns, b_e, a_u, a_v)
    events = [
        # Case 1 (same timestamp dt=0): two identical high-peak cand edges at t0 -> MUST NOT trigger D_H0 or D_A!
        (0, 1, 1, t0, 3.0, 7.0, 1.5),
        (0, 1, 1, t0, 3.0, 7.0, 1.5),
        # Case 2a (exact 900s + 1ns expired): arrives at t0 + W_TICKS + 1 -> MUST NOT pair with t0!
        (0, 1, 1, t0 + W_TICKS + 1, 3.0, 2.5, 1.0),
        # Case 2b (exact 900s boundary): new pair for (2,3,1) at t0+100s and t0+100s+W_TICKS -> MUST trigger D_A (pk=5.0>4.5) & NOT D_H0 (5.0<=6.0)!
        # Also tests asymmetric endpoints: e1 has a_u=5.0>tau_ev, a_v=1.0; e2 has a_u=1.5, a_v=2.2>tau_ev -> BOTH u=2 and v=3 emitted!
        (2, 3, 1, t0 + 100 * TIME_SCALE, 2.5, 5.0, 1.0),
        (2, 3, 1, t0 + 100 * TIME_SCALE + W_TICKS, 2.5, 1.5, 2.2),
        # Case 3 (duplicate event + non-retraction): another event for (2,3,1) later at t0+200s+W_TICKS with higher peak 8.0 ->
        # triggers D_H0 at t0+200s+W_TICKS, while D_A first_ts for 2 & 3 MUST remain t0+100s+W_TICKS (non-retraction)!
        (2, 3, 1, t0 + 200 * TIME_SCALE + W_TICKS, 2.5, 8.0, 1.2),
        # Case 4 (W_joint weak-edge self-attr + window expiration + non-retraction):
        # Node 4 gets a weak edge b=1.6 (< tau_ev=2.0, > q=0.5) with a_u=3.0 (> tau_ev) at t1 -> only 1 tpl pair (4,5) -> A_4=0!
        (4, 5, 2, t0 + 5000 * TIME_SCALE, 1.6, 3.0, 0.8),
        # At t1 + 900s + 1ns, the earlier (4,5) event (and its a_u=3.0!) HAS EXPIRED!
        # Two new weak events on pairs (4,6) and (4,7) have a_4=1.5 <= tau_ev -> A_4 = 1.1+1.1 = 2.2 > 1.5 (cond1 TRUE),
        # BUT win_max_av = 1.5 <= 2.0 (cond2 FALSE because t1 expired!) -> MUST NOT trigger W_joint, DOES trigger W_raw!
        (4, 6, 2, t0 + 5000 * TIME_SCALE + W_TICKS + 1, 1.6, 1.5, 2.5),
        (4, 7, 2, t0 + 5000 * TIME_SCALE + W_TICKS + 10 * TIME_SCALE, 1.6, 1.5, 1.2),
        # Now at t1 + 50s + W_TICKS, a weak edge on (4,8) brings a_4=2.4 (> tau_ev) and a_peer=2.8 (> tau_ev) ->
        # W_joint triggers for center 4! And W_joint2 appends peer 6 (a_peer=2.5>2.0) or peer 8 (a_peer=2.8>2.0) among top-2, NOT peer 7 (a_peer=1.2<=2.0)!
        (4, 8, 2, t0 + 5000 * TIME_SCALE + W_TICKS + 50 * TIME_SCALE, 1.8, 2.4, 2.8),
        # Case 5 (later expiration after alert): far later weak event for node 4 -> alert MUST NOT retract or shift timestamp!
        (4, 9, 2, t0 + 20000 * TIME_SCALE, 0.6, 0.6, 0.6),
    ]

    ev_idx = np.arange(len(events), dtype=np.int64)
    src = np.array([e[0] for e in events], dtype=np.int64)
    dst = np.array([e[1] for e in events], dtype=np.int64)
    rel = np.array([e[2] for e in events], dtype=np.int8)
    t_ns = np.array([e[3] for e in events], dtype=np.int64)
    b_e = np.array([e[4] for e in events], dtype=np.float64)
    a_u = np.array([e[5] for e in events], dtype=np.float64)
    a_v = np.array([e[6] for e in events], dtype=np.float64)

    fast = run_joint_D_and_W_stream(
        ev_indices=ev_idx, src=src, dst=dst, rel=rel, t_ns=t_ns,
        b_e=b_e, a_u=a_u, a_v=a_v, node_tids=node_tids,
        tau_ev=tau_ev, q_val=q_val, tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        w_thresholds=w_thrs, w_enabled=True,
    )
    bf = _brute_force_D_and_W(
        ev_indices=ev_idx, src=src, dst=dst, rel=rel, t_ns=t_ns,
        b_e=b_e, a_u=a_u, a_v=a_v, node_tids=node_tids,
        tau_ev=tau_ev, q_val=q_val, tau_high_h0=tau_high_h0, tau_high_a=tau_high_a,
        w_thresholds=w_thrs,
    )

    # Explicit behavioral assertions for all 5 edge cases
    assert 0 not in fast["D_H0"]["first_ts"] and 0 not in fast["D_A"]["first_ts"], "Case 1/2a failed: dt=0 or 900s+1ns triggered D!"
    assert fast["D_A"]["first_ts"][2] == t0 + 100 * TIME_SCALE + W_TICKS, "Case 2b/3 failed: exact 900s boundary or non-retraction!"
    assert fast["D_A"]["first_ts"][3] == t0 + 100 * TIME_SCALE + W_TICKS, "Case 2b failed: asymmetric endpoint v=3 missed!"
    assert fast["D_H0"]["first_ts"][2] == t0 + 200 * TIME_SCALE + W_TICKS, "Case 3 failed: D_H0 duplicate trigger!"
    assert fast["W"]["W_raw"]["first_ts"][4] == t0 + 5000 * TIME_SCALE + W_TICKS + 10 * TIME_SCALE, "Case 4 failed: W_raw trigger!"
    assert fast["W"]["W_joint"]["first_ts"][4] == t0 + 5000 * TIME_SCALE + W_TICKS + 50 * TIME_SCALE, "Case 4/5 failed: W_joint expiration or non-retraction!"
    assert 8 in fast["W"]["W_joint2"]["first_ts"] and 7 not in fast["W"]["W_joint2"]["first_ts"], "W_joint2 peer filtering failed!"

    # Exact equality vs brute-force on deterministic stream
    assert fast["D_H0"]["first_ts"] == bf["D_H0"]
    assert fast["D_A"]["first_ts"] == bf["D_A"]
    assert fast["W"]["W_raw"]["first_ts"] == bf["W_raw"]
    assert fast["W"]["W_max_100"]["first_ts"] == bf["W_max_100"]
    assert fast["W"]["W_max_105"]["first_ts"] == bf["W_max_105"]
    assert fast["W"]["W_joint"]["first_ts"] == bf["W_joint"]
    assert fast["W"]["W_joint2"]["first_ts"] == bf["W_joint2"]

    # Randomized fuzz stress test (500 events with ties, 900s boundaries, >25h continuous burst rebasing, self-loops)
    rng = np.random.default_rng(202612206)
    n_f = 500
    f_t = []
    ct = t0
    for _ in range(n_f):
        p_r = rng.random()
        if p_r < 0.18:
            step = 0
        elif p_r < 0.28:
            step = W_TICKS
        elif p_r < 0.36:
            step = W_TICKS + 1
        elif p_r < 0.60:
            step = int(rng.integers(1, 30 * TIME_SCALE))
        else:
            step = int(rng.integers(150 * TIME_SCALE, 750 * TIME_SCALE))
        ct += step
        f_t.append(ct)
    f_src = rng.integers(0, 8, size=n_f, dtype=np.int64)
    f_dst = rng.integers(0, 8, size=n_f, dtype=np.int64)
    f_src[:150:2] = 0  # hub
    f_dst[15:25] = f_src[15:25]  # self-loops
    f_rel = rng.integers(0, 3, size=n_f, dtype=np.int8)
    f_t_arr = np.asarray(f_t, dtype=np.int64)
    f_b = rng.uniform(0.51, 5.5, size=n_f)
    f_au = f_b * rng.uniform(0.5, 2.2, size=n_f)
    f_av = f_b * rng.uniform(0.5, 2.2, size=n_f)
    f_ev = np.arange(n_f, dtype=np.int64)

    fast2 = run_joint_D_and_W_stream(
        ev_indices=f_ev, src=f_src, dst=f_dst, rel=f_rel, t_ns=f_t_arr,
        b_e=f_b, a_u=f_au, a_v=f_av, node_tids=node_tids,
        tau_ev=2.5, q_val=0.5, tau_high_h0=7.5, tau_high_a=5.0,
        w_thresholds={"w_raw": 2.0, "w_max_100": 6.0, "w_max_105": 6.5, "w_joint": 2.0},
        w_enabled=True,
    )
    bf2 = _brute_force_D_and_W(
        ev_indices=f_ev, src=f_src, dst=f_dst, rel=f_rel, t_ns=f_t_arr,
        b_e=f_b, a_u=f_au, a_v=f_av, node_tids=node_tids,
        tau_ev=2.5, q_val=0.5, tau_high_h0=7.5, tau_high_a=5.0,
        w_thresholds={"w_raw": 2.0, "w_max_100": 6.0, "w_max_105": 6.5, "w_joint": 2.0},
    )

    assert fast2["D_H0"]["first_ts"] == bf2["D_H0"], "Fuzz D_H0 mismatch!"
    assert fast2["D_A"]["first_ts"] == bf2["D_A"], "Fuzz D_A mismatch!"
    assert set(fast2["W"]["entity_A_peak"].keys()) == set(bf2["ent_peak"].keys()), "Fuzz W keys mismatch!"
    max_peak_err = max(
        abs(fast2["W"]["entity_A_peak"][k] - bf2["ent_peak"][k]) for k in bf2["ent_peak"]
    )
    assert max_peak_err < 1e-11, f"Fuzz W peak error too large: {max_peak_err}"
    assert fast2["W"]["W_raw"]["first_ts"] == bf2["W_raw"], "Fuzz W_raw mismatch!"
    assert fast2["W"]["W_max_100"]["first_ts"] == bf2["W_max_100"], "Fuzz W_max_100 mismatch!"
    assert fast2["W"]["W_max_105"]["first_ts"] == bf2["W_max_105"], "Fuzz W_max_105 mismatch!"
    assert fast2["W"]["W_joint"]["first_ts"] == bf2["W_joint"], "Fuzz W_joint mismatch!"
    assert fast2["W"]["W_joint2"]["first_ts"] == bf2["W_joint2"], "Fuzz W_joint2 mismatch!"

    # Also test E_gap breakpoint detection (including tie -> larger i)
    eg_arr = np.array([100.0, 50.0, 5.0, 0.5, 0.4, 0.39, 0.38, 0.37, 0.36, 0.35], dtype=np.float64)
    # Ratios for i=2..5: b2/b3 = 50/5 = 10.0, b3/b4 = 5/0.5 = 10.0 (tie! must pick larger i=3!)
    eg_res = detect_egap_breakpoint(eg_arr, tau_ev_e0=0.39, k_val=6, p99_val_b=0.35)
    assert eg_res["best_i"] == 3 and eg_res["triggered"] and abs(eg_res["tau_ev_gap"] - math.sqrt(5.0 * 0.5)) < 1e-12

    return {
        "deterministic_edge_cases_passed": True,
        "fuzz_n_events": n_f,
        "fuzz_max_A_peak_abs_err": max_peak_err,
        "egap_tie_larger_i_passed": True,
    }


if __name__ == "__main__":
    res = run_synthetic_self_tests()
    print("[Stage 6B Core Self-Test PASS]", res)
