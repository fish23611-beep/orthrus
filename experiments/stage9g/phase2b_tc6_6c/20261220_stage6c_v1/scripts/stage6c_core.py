#!/usr/bin/env python3
"""Phase 2B Stage 6C core algorithms & brute-force synthetic self-test suite (Sections 1-3 detection only).

Implements:
1. Reuse of Stage 6B exact float64 component scoring, metrics, VAL A/B/T calibration, and G1 (E_gap).
2. G2 skip-1 breakpoint detector (only applied when G1 does not trigger):
   - 1-based 2 <= i <= k_val - 2, b_{i+2} > 0, b_i / b_{i+2} >= 10, b_{i+2} <= 2 * P99_VAL(b)
   - Choose max qualifying ratio; exact tie -> larger i
   - tau_ev = max(E0, sqrt(b_i * b_{i+2})), else E0.
3. Single-pass joint streaming engine for D (D_H0, D_A) and multi-threshold W variants
   (W0, W_half, W_ent, W_select) sharing identical incremental state:
   - Tracks per-entity peak A_v(t) AND per-entity peak U_v(t) AT valid multi-template updates
     (len(pairs) >= 2 and A_v(t) > 0), one scalar per valid entity
   - Evaluates A_v(t) > tau_acc_ent and U_v(t) > h on every valid update, recording earliest alert timestamp.
4. Comprehensive deterministic + randomized fuzz self-tests verified bit-for-bit against O(N^2) brute-force.
"""
from __future__ import annotations

import heapq
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

# Reuse Stage 6B core definitions directly (read-only)
S6B_SCRIPTS = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1/scripts").resolve()
if str(S6B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(S6B_SCRIPTS))

from stage6b_core import (  # noqa: E402
    ENERGY_C_MAX,
    ENERGY_ETA,
    ONLINE_COMP_RANKERS,
    RANKERS,
    REBASE_TICKS,
    TIME_SCALE,
    W_SEC,
    W_TICKS,
    WIN1H_TICKS,
    _DirectedDState,
    _EntityWState,
    _dq_expire,
    _dq_push_max,
    calibrate_val_A_and_B,
    compute_component_scores,
    compute_metrics,
    detect_egap_breakpoint,
    run_synthetic_self_tests as run_stage6b_self_tests,
)


def detect_egap_g2(
    val_b: np.ndarray,
    tau_ev_e0: float,
    k_val: int,
    p99_val_b: float,
) -> dict[str, Any]:
    """Detect G1 (original E_gap) and G2 (skip-1 breakpoint ONLY when G1 does not trigger).

    G2 specification:
    - If G1 triggered: directly inherit G1 (tau_ev_g2 = tau_ev_g1, source = "G1").
    - Else: on descending VAL b(e), scan 1-based 2 <= i <= k_val - 2 with b_{i+2} > 0.
      Filter to qualifying indices with b_i / b_{i+2} >= 10 and b_{i+2} <= 2 * P99_VAL(b).
      Among qualifying indices, take the one with maximum ratio (exact tie -> larger i).
      Set tau_ev_g2 = max(E0, sqrt(b_i * b_{i+2})); if none qualify, keep E0.
    """
    g1 = detect_egap_breakpoint(val_b, tau_ev_e0, k_val, p99_val_b)

    n = int(val_b.size)
    k_eff = min(int(k_val), n)
    top_m = min(n, max(k_eff + 2, 32))
    if top_m < n:
        part = np.partition(val_b, n - top_m)[n - top_m :]
        b_desc = np.sort(part)[::-1]
    else:
        b_desc = np.sort(val_b)[::-1]

    best_qual_i: int | None = None
    best_qual_ratio = float("-inf")
    best_qual_bi: float | None = None
    best_qual_bi2: float | None = None
    n_qual_g2 = 0

    overall_i: int | None = None
    overall_ratio = float("-inf")
    overall_bi: float | None = None
    overall_bi2: float | None = None

    two_p99 = 2.0 * float(p99_val_b)
    for i_1b in range(2, max(2, k_eff - 1)):  # 1-based 2 <= i <= k_val - 2
        bi = float(b_desc[i_1b - 1])
        bi2 = float(b_desc[i_1b + 1])
        if bi > 0.0 and bi2 > 0.0:
            ratio = bi / bi2
            if ratio >= overall_ratio:
                overall_ratio = ratio
                overall_i = i_1b
                overall_bi = bi
                overall_bi2 = bi2
            if ratio >= 10.0 and bi2 <= two_p99:
                n_qual_g2 += 1
                if ratio >= best_qual_ratio:
                    best_qual_ratio = ratio
                    best_qual_i = i_1b
                    best_qual_bi = bi
                    best_qual_bi2 = bi2

    g2_scan_triggered = best_qual_i is not None
    g2_geom = (
        math.sqrt(best_qual_bi * best_qual_bi2)
        if (best_qual_bi is not None and best_qual_bi2 is not None)
        else None
    )

    if g1["triggered"]:
        tau_ev_g2 = float(g1["tau_ev_gap"])
        source = "G1"
        g2_applied = False
    elif g2_scan_triggered:
        assert g2_geom is not None
        tau_ev_g2 = max(float(tau_ev_e0), float(g2_geom))
        source = "G2"
        g2_applied = True
    else:
        tau_ev_g2 = float(tau_ev_e0)
        source = "E0"
        g2_applied = False

    changed_vs_e0 = abs(tau_ev_g2 - float(tau_ev_e0)) > 1e-15
    changed_vs_g1 = abs(tau_ev_g2 - float(g1["tau_ev_gap"])) > 1e-15

    return {
        "g1": g1,
        "k_val": int(k_val),
        "p99_val_b": float(p99_val_b),
        "two_p99_val_b": two_p99,
        "g2_n_qual": int(n_qual_g2),
        "g2_scan_triggered": bool(g2_scan_triggered),
        "g2_best_i": best_qual_i if g2_scan_triggered else overall_i,
        "g2_b_i": best_qual_bi if g2_scan_triggered else overall_bi,
        "g2_b_i_plus_2": best_qual_bi2 if g2_scan_triggered else overall_bi2,
        "g2_max_ratio": (
            float(best_qual_ratio)
            if g2_scan_triggered
            else (float(overall_ratio) if overall_i is not None else None)
        ),
        "g2_geom_mid": g2_geom,
        "g2_applied": bool(g2_applied),
        "tau_ev_source": source,
        "tau_ev_e0": float(tau_ev_e0),
        "tau_ev_g1": float(g1["tau_ev_gap"]),
        "tau_ev_g2": float(tau_ev_g2),
        "threshold_changed_vs_e0": bool(changed_vs_e0),
        "threshold_changed_vs_g1": bool(changed_vs_g1),
        "b_21": float(b_desc[20]) if b_desc.size >= 21 else None,
        "b_22": float(b_desc[21]) if b_desc.size >= 22 else None,
        "b_23": float(b_desc[22]) if b_desc.size >= 23 else None,
    }


def run_joint_D_and_W6c_stream(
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
    run_d: bool = True,
    w_variant_configs: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Single chronological pass over pre-filtered events (b_e > q_val) executing:
    - D_H0 & D_A on original candidate events (when run_d=True)
    - Shared incremental W state:
        * entity_A_peak[w]: max A_v(t) over valid multi-template updates (len(pairs)>=2 and A_v>0)
        * entity_U_valid_peak[w]: max U_v(t) over valid multi-template updates (one scalar per valid entity)
        * For each variant name -> (tau_acc_thr, h_thr) in w_variant_configs:
            first alert time t_ns AND original ev_idx when A_v(t) > tau_acc_thr AND U_v(t) > h_thr
            at the same valid update time t.
    """
    n_ev = int(src.size)
    inv_w = 1.0 / float(W_TICKS)
    w_ticks = W_TICKS
    rebase_ticks = REBASE_TICKS
    heappop = heapq.heappop
    heappush = heapq.heappush
    exp = math.exp

    d_states: dict[tuple[int, int, int], _DirectedDState] = {}
    d_h0_first_ts: dict[int, int] = {}
    d_h0_evidence: dict[int, tuple[int, int]] = {}
    d_h0_trigger_events = 0
    d_a_first_ts: dict[int, int] = {}
    d_a_evidence: dict[int, tuple[int, int]] = {}
    d_a_trigger_events = 0

    w_states: dict[int, _EntityWState] = {}
    entity_A_peak: dict[int, float] = {}
    entity_U_valid_peak: dict[int, float] = {}
    n_valid_updates = 0

    var_specs: list[tuple[str, float, float]] = []
    w_var_first_ts: dict[str, dict[int, int]] = {}
    w_var_first_ev: dict[str, dict[int, int]] = {}
    w_var_evidence: dict[str, dict[int, dict[str, Any]]] = {}
    if w_variant_configs:
        for vname, (t_acc, h_thr) in w_variant_configs.items():
            var_specs.append((vname, float(t_acc), float(h_thr)))
            w_var_first_ts[vname] = {}
            w_var_first_ev[vname] = {}
            w_var_evidence[vname] = {}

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
        # Part 1: D_H0 & D_A on original candidate events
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

        # Part 2: W shared incremental state on b_e > q_val
        d_exc = bi - q_val
        if d_exc <= 0.0:
            continue

        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        ep_specs = ((u, aui, v, avi),) if u == v else ((u, aui, v, avi), (v, avi, u, aui))

        for w, a_self, peer, a_peer in ep_specs:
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

            # Update 900s self-attribution deque on every b > q event touching w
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
            if n_pairs >= 2:
                if n_pairs <= 16 or st.pops >= 64 or st.scaled_sum < 0.0:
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

                    win_max_av = st.self_attr_dq[0][1]
                    prev_u = entity_U_valid_peak.get(w)
                    if prev_u is None or win_max_av > prev_u:
                        entity_U_valid_peak[w] = win_max_av

                    if var_specs:
                        for vname, t_acc, h_thr in var_specs:
                            if a_val > t_acc and win_max_av > h_thr and w not in w_var_first_ts[vname]:
                                w_var_first_ts[vname][w] = ti
                                w_var_first_ev[vname][w] = ev_i
                                w_var_evidence[vname][w] = {
                                    "t_ns": ti,
                                    "ev_idx": ev_i,
                                    "A_v": round(a_val, 6),
                                    "U_v": round(float(win_max_av), 6),
                                    "self_attr_ev_idx": int(st.self_attr_dq[0][2]),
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
            "entity_U_valid_peak": entity_U_valid_peak,
            "variants": {
                vname: {
                    "first_ts": w_var_first_ts[vname],
                    "first_ev": w_var_first_ev[vname],
                    "evidence": w_var_evidence[vname],
                }
                for vname, _, _ in var_specs
            },
        },
    }


def _brute_force_W6c(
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
    w_variant_configs: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    w_hist: dict[int, list[tuple[int, int, float, float, int]]] = defaultdict(list)
    ent_A: dict[int, float] = {}
    ent_U: dict[int, float] = {}
    var_ts: dict[str, dict[int, int]] = {k: {} for k in w_variant_configs}
    var_ev: dict[str, dict[int, int]] = {k: {} for k in w_variant_configs}

    for i in range(int(src.size)):
        evi = int(ev_indices[i])
        u = int(src[i])
        v = int(dst[i])
        ti = int(t_ns[i])
        bi = float(b_e[i])
        aui = float(a_u[i])
        avi = float(a_v[i])
        d_exc = bi - q_val
        if d_exc <= 0.0:
            continue
        tu = int(node_tids[u])
        tv = int(node_tids[v])
        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        eps = ((u, aui),) if u == v else ((u, aui), (v, avi))
        for w, a_self in eps:
            w_hist[w].append((ti, p_key, d_exc, a_self, evi))
            pair_best: dict[int, float] = {}
            win_u = float("-inf")
            for ts0, pk0, ex0, as0, _ in w_hist[w]:
                dt = ti - ts0
                if dt <= W_TICKS:
                    if as0 > win_u:
                        win_u = as0
                    c = math.exp(-dt / float(W_TICKS)) * ex0
                    if pk0 not in pair_best or c > pair_best[pk0]:
                        pair_best[pk0] = c
            if len(pair_best) >= 2:
                av_score = sum(pair_best.values())
                if av_score > 0.0:
                    if av_score > ent_A.get(w, 0.0):
                        ent_A[w] = av_score
                    if w not in ent_U or win_u > ent_U[w]:
                        ent_U[w] = win_u
                    for vname, (t_acc, h_thr) in w_variant_configs.items():
                        if av_score > t_acc and win_u > h_thr and w not in var_ts[vname]:
                            var_ts[vname][w] = ti
                            var_ev[vname][w] = evi

    return {"ent_A": ent_A, "ent_U": ent_U, "var_ts": var_ts, "var_ev": var_ev}


def run_stage6c_self_tests() -> dict[str, Any]:
    """Run exhaustive deterministic + randomized synthetic self-tests for Stage 6C (Sections 1-3)."""
    s6b_res = run_stage6b_self_tests()

    # 1a) G1 triggers -> G2 MUST inherit G1 even if skip-1 ratio is higher
    arr_g1 = np.array([100.0, 50.0, 4.0, 0.2, 0.19, 0.18, 0.17, 0.16], dtype=np.float64)
    r1 = detect_egap_g2(arr_g1, tau_ev_e0=0.17, k_val=6, p99_val_b=0.20)
    assert r1["tau_ev_source"] == "G1" and not r1["g2_applied"]
    assert abs(r1["tau_ev_g2"] - math.sqrt(4.0 * 0.2)) < 1e-12

    # 1b) G1 does NOT trigger (transition point b4=0.55 between 5.0 and 0.22), G2 triggers
    arr_g2 = np.array([10.0, 6.0, 5.0, 0.55, 0.22, 0.21, 0.20, 0.19], dtype=np.float64)
    r2 = detect_egap_g2(arr_g2, tau_ev_e0=0.20, k_val=7, p99_val_b=0.21)
    assert r2["tau_ev_source"] == "G2" and r2["g2_applied"]
    assert r2["g2_best_i"] == 3 and abs(r2["tau_ev_g2"] - math.sqrt(5.0 * 0.22)) < 1e-12

    # 1c) G2 multiple qualifying skip-1 breakpoints with EXACT tie -> MUST pick larger i
    arr_tie = np.array([80.0, 40.0, 20.0, 4.0, 2.0, 1.9, 1.8], dtype=np.float64)
    r3 = detect_egap_g2(arr_tie, tau_ev_e0=1.8, k_val=6, p99_val_b=2.0)
    assert r3["tau_ev_source"] == "G2" and r3["g2_n_qual"] == 2
    assert r3["g2_best_i"] == 3 and abs(r3["tau_ev_g2"] - math.sqrt(20.0 * 2.0)) < 1e-12

    # 2. Multi-threshold W6c stream + entity_U_valid_peak exact verification vs brute force
    # Include an entity whose highest a_self happens when len(pairs)==1 and expires before len(pairs)>=2!
    t0 = 1_550_000_000_000_000_000
    node_tids = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int64)
    det_evs = [
        # Node 0 gets high a_self=9.0 on 1st pair at t0 (NOT a valid update yet!)
        (0, 1, 1, t0, 1.5, 9.0, 0.5),
        # At t0 + 900s + 1ns, t0 expired! Node 0 gets 2 pairs with a_self=3.0 -> U_valid_peak MUST be 3.0, NOT 9.0!
        (0, 2, 1, t0 + W_TICKS + 1, 1.6, 3.0, 0.5),
        (0, 3, 1, t0 + W_TICKS + 10 * TIME_SCALE, 1.6, 2.5, 0.5),
        # Node 4 gets high a_self=7.0 on 1st pair at t1, then 2nd pair at t1 + 900s (EXACT boundary -> still in window!)
        # -> U_valid_peak for node 4 MUST be 7.0!
        (4, 5, 1, t0 + 5000 * TIME_SCALE, 1.5, 7.0, 0.5),
        (4, 6, 1, t0 + 5000 * TIME_SCALE + W_TICKS, 1.5, 2.0, 0.5),
    ]
    d_ev = np.arange(len(det_evs), dtype=np.int64)
    d_fast = run_joint_D_and_W6c_stream(
        ev_indices=d_ev,
        src=np.array([e[0] for e in det_evs], dtype=np.int64),
        dst=np.array([e[1] for e in det_evs], dtype=np.int64),
        rel=np.array([e[2] for e in det_evs], dtype=np.int8),
        t_ns=np.array([e[3] for e in det_evs], dtype=np.int64),
        b_e=np.array([e[4] for e in det_evs], dtype=np.float64),
        a_u=np.array([e[5] for e in det_evs], dtype=np.float64),
        a_v=np.array([e[6] for e in det_evs], dtype=np.float64),
        node_tids=node_tids,
        tau_ev=2.0, q_val=0.5, tau_high_h0=8.0, tau_high_a=8.0,
        run_d=False, w_variant_configs={"W0": (1.0, 2.0), "W_half": (1.0, 4.0)},
    )
    assert abs(d_fast["W"]["entity_U_valid_peak"][0] - 3.0) < 1e-12, "Expired single-pair a_self leaked into U_valid_peak!"
    assert abs(d_fast["W"]["entity_U_valid_peak"][4] - 7.0) < 1e-12, "Exact 900s boundary a_self missed in U_valid_peak!"
    assert 0 in d_fast["W"]["variants"]["W0"]["first_ts"] and 0 not in d_fast["W"]["variants"]["W_half"]["first_ts"]
    assert 4 in d_fast["W"]["variants"]["W_half"]["first_ts"]

    # Randomized fuzz test (450 events with ties, 900s boundaries, self-loops, bursts)
    rng = np.random.default_rng(2026122063)
    n_f = 450
    f_t = []
    ct = t0
    for _ in range(n_f):
        pr = rng.random()
        step = 0 if pr < 0.2 else (W_TICKS if pr < 0.3 else (W_TICKS + 1 if pr < 0.38 else int(rng.integers(1, 200 * TIME_SCALE))))
        ct += step
        f_t.append(ct)
    f_src = rng.integers(0, 8, size=n_f, dtype=np.int64)
    f_dst = rng.integers(0, 8, size=n_f, dtype=np.int64)
    f_src[:120:2] = 0
    f_rel = rng.integers(0, 3, size=n_f, dtype=np.int8)
    f_t_arr = np.asarray(f_t, dtype=np.int64)
    f_b = rng.uniform(0.51, 5.0, size=n_f)
    f_au = f_b * rng.uniform(0.4, 2.5, size=n_f)
    f_av = f_b * rng.uniform(0.4, 2.5, size=n_f)
    f_ev = np.arange(n_f, dtype=np.int64)

    w_cfgs = {"W0": (2.0, 2.2), "W_half": (2.0, 4.0), "W_ent": (2.0, 5.2)}
    fast_w = run_joint_D_and_W6c_stream(
        ev_indices=f_ev, src=f_src, dst=f_dst, rel=f_rel, t_ns=f_t_arr,
        b_e=f_b, a_u=f_au, a_v=f_av, node_tids=node_tids,
        tau_ev=2.2, q_val=0.5, tau_high_h0=8.0, tau_high_a=8.0,
        run_d=True, w_variant_configs=w_cfgs,
    )
    bf_w = _brute_force_W6c(
        ev_indices=f_ev, src=f_src, dst=f_dst, t_ns=f_t_arr,
        b_e=f_b, a_u=f_au, a_v=f_av, node_tids=node_tids,
        q_val=0.5, w_variant_configs=w_cfgs,
    )
    assert set(fast_w["W"]["entity_A_peak"].keys()) == set(bf_w["ent_A"].keys())
    assert set(fast_w["W"]["entity_U_valid_peak"].keys()) == set(bf_w["ent_U"].keys())
    max_a_err = max(abs(fast_w["W"]["entity_A_peak"][k] - bf_w["ent_A"][k]) for k in bf_w["ent_A"])
    max_u_err = max(abs(fast_w["W"]["entity_U_valid_peak"][k] - bf_w["ent_U"][k]) for k in bf_w["ent_U"])
    assert max_a_err < 1e-11 and max_u_err < 1e-12
    for vn in w_cfgs:
        assert fast_w["W"]["variants"][vn]["first_ts"] == bf_w["var_ts"][vn], f"W6c {vn} first_ts mismatch"
        assert fast_w["W"]["variants"][vn]["first_ev"] == bf_w["var_ev"][vn], f"W6c {vn} first_ev mismatch"

    return {
        "stage6b_self_test": s6b_res,
        "g2_precedence_and_tie_passed": True,
        "u_valid_peak_expiry_and_boundary_passed": True,
        "w6c_fuzz_events": n_f,
        "w6c_max_A_err": max_a_err,
        "w6c_max_U_err": max_u_err,
    }


if __name__ == "__main__":
    res = run_stage6c_self_tests()
    print("[Stage 6C Core Self-Test PASS]", res)
