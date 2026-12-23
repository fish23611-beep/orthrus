#!/usr/bin/env python3
"""Stage 6A-Fast+ Sections 3B & 3C (plus CADETS_E5 dual-scenario component audit):
- Section 3B: Seed 0 x 6 datasets strictly causal 900s weak-anomaly temporal accumulation probe
              (weak_temporal_probe.csv), with built-in exact brute-force equivalence self-test,
              zero-leakage dual-protocol VAL calibration (tau_acc_ent primary + tau_acc_ev ref),
              strictly evaluated as candidate coverage & burden (NEVER counted as final TP),
              and deep dissections of THEIA_E5 uncrossed GTs & CLEARSCOPE_E3 282354 + 40 file GTs.
- Section 3C: Seed 0 x 6 datasets VAL vs TEST b(e) tail shift summary (val_test_shift_summary.csv)
              + CLEARSCOPE_E5 VAL top-1/24/30 exceed counts on TEST via chunked scan.
Strictly CPU-only (CUDA_VISIBLE_DEVICES=""), read-only on all historical directories, serial by dataset.
"""
from __future__ import annotations

import csv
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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

import numpy as np

from mstc.causal_co_anomaly import make_default_phase2b_detector
from mstc.co_anomaly_head import apply_asymmetric_attribution
from mstc.tc6_protocol import NODE_TYPE_ID_TO_NAME, unescape_tsv_field

P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1")
OUT_DIR = Path("experiments/stage9g/phase2b_tc6_6a_fast/20261220_stage6a_fast_v1")

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
W_SEC = 900.0
TIME_SCALE = 1_000_000_000
W_TICKS = int(round(W_SEC * TIME_SCALE))
REBASE_TICKS = 100 * W_TICKS  # 90,000s -> exp(100) ~= 2.68e43, safely inside float64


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


class _EntityAccState:
    __slots__ = ("t_ref", "last_ts", "pairs", "heap", "scaled_sum", "pops")

    def __init__(self, t0: int) -> None:
        self.t_ref = t0
        self.last_ts = t0
        self.pairs: dict[int, deque[tuple[int, float]]] = {}
        self.heap: list[tuple[int, int]] = []
        self.scaled_sum = 0.0
        self.pops = 0


def run_causal_weak_accumulation(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    excess: np.ndarray,
    node_tids: np.ndarray,
    *,
    collect_valid_updates: bool = False,
    track_first_cross_thresholds: dict[str, float] | None = None,
    track_gt_set: set[int] | None = None,
) -> dict[str, Any]:
    """Exact causal 900s exponentially-decayed per-template-pair max sum accumulation.

    For each pre-filtered event e = (u, v, t) with excess = b(e) - q_VAL > 0:
      A_w(t) = sum_{p in P_w(t)} max_{e' in W_{w,p}(t)} exp(-(t - t_{e'}) / 900s) * excess(e')
      if |P_w(t)| >= 2 else 0.0
    where W_{w,p}(t) contains all pre-filtered events touching w with undirected template pair p
    that arrived at or before e with (t - t_{e'}) <= 900s.
    """
    n_ev = int(src.size)
    states: dict[int, _EntityAccState] = {}
    entity_peak: dict[int, float] = {}
    entity_max_pairs: dict[int, int] = {}
    valid_updates: list[float] | None = [] if collect_valid_updates else None

    thr_items: list[tuple[str, float]] = (
        list(track_first_cross_thresholds.items()) if track_first_cross_thresholds else []
    )
    first_cross_ts: dict[str, dict[int, int]] = {name: {} for name, _ in thr_items}
    gt_n_prefilter_events: dict[int, int] = {}
    if track_gt_set is not None:
        for g in track_gt_set:
            gt_n_prefilter_events[g] = 0

    inv_w = 1.0 / float(W_TICKS)
    w_ticks = W_TICKS
    rebase_ticks = REBASE_TICKS
    heappop = heapq.heappop
    heappush = heapq.heappush
    exp = math.exp

    u_list = src.tolist()
    v_list = dst.tolist()
    t_list = t_ns.tolist()
    exc_list = excess.tolist()
    tid_u_list = node_tids[src].tolist()
    tid_v_list = node_tids[dst].tolist()

    n_valid_updates = 0

    for u, v, ti, d_exc, tu, tv in zip(u_list, v_list, t_list, exc_list, tid_u_list, tid_v_list):
        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        eps = (u,) if u == v else (u, v)

        for w in eps:
            if track_gt_set is not None and w in gt_n_prefilter_events:
                gt_n_prefilter_events[w] += 1

            st = states.get(w)
            if st is None:
                st = _EntityAccState(ti)
                states[w] = st
            else:
                if (ti - st.last_ts) > w_ticks:
                    st.pairs.clear()
                    st.heap.clear()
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
                            st.scaled_sum += dq[0][1]
                            heappush(hp, (dq[0][0], p_old))
                        else:
                            del pairs[p_old]

                    if (ti - st.t_ref) > rebase_ticks:
                        if st.pairs:
                            scale = exp(-(ti - st.t_ref) * inv_w)
                            new_sum = 0.0
                            for pk, dq_r in st.pairs.items():
                                new_dq = deque((ts_r, y_r * scale) for ts_r, y_r in dq_r)
                                st.pairs[pk] = new_dq
                                new_sum += new_dq[0][1]
                            st.scaled_sum = new_sum
                            st.pops = 0
                        else:
                            st.scaled_sum = 0.0
                            st.pops = 0
                        st.t_ref = ti

                st.last_ts = ti

            dt_ref = ti - st.t_ref
            y_new = d_exc if dt_ref == 0 else d_exc * exp(dt_ref * inv_w)

            pairs = st.pairs
            dq = pairs.get(p_key)
            if dq is None:
                dq = deque([(ti, y_new)])
                pairs[p_key] = dq
                st.scaled_sum += y_new
                heappush(st.heap, (ti, p_key))
            else:
                old_top = dq[0][1]
                old_front_ts = dq[0][0]
                while dq and dq[-1][1] <= y_new:
                    dq.pop()
                dq.append((ti, y_new))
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
                    if valid_updates is not None:
                        valid_updates.append(a_val)
                    prev_pk = entity_peak.get(w, 0.0)
                    if a_val > prev_pk:
                        entity_peak[w] = a_val
                    for tname, tval in thr_items:
                        if a_val > tval and w not in first_cross_ts[tname]:
                            first_cross_ts[tname][w] = ti

    return {
        "n_prefilter_events": n_ev,
        "n_touched_entities": len(states),
        "n_valid_entities": len(entity_peak),
        "n_valid_updates": n_valid_updates,
        "entity_peak": entity_peak,
        "entity_max_pairs": entity_max_pairs,
        "valid_updates": np.asarray(valid_updates, dtype=np.float64) if valid_updates is not None else None,
        "first_cross_ts": first_cross_ts,
        "gt_n_prefilter_events": gt_n_prefilter_events,
    }


def _brute_force_weak_accumulation(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    excess: np.ndarray,
    node_tids: np.ndarray,
) -> tuple[dict[int, float], list[float]]:
    """Reference O(N^2) exact evaluator for unit-testing the incremental engine."""
    history: dict[int, list[tuple[int, int, float]]] = {}
    entity_peak: dict[int, float] = {}
    valid_updates: list[float] = []
    for i in range(int(src.size)):
        u = int(src[i])
        v = int(dst[i])
        ti = int(t_ns[i])
        d_exc = float(excess[i])
        tu = int(node_tids[u])
        tv = int(node_tids[v])
        p_key = ((tu << 32) | tv) if tu <= tv else ((tv << 32) | tu)
        eps = (u,) if u == v else (u, v)
        for w in eps:
            h = history.setdefault(w, [])
            h.append((ti, p_key, d_exc))
            pair_max: dict[int, float] = {}
            for ts0, pk0, ex0 in h:
                dt = ti - ts0
                if dt <= W_TICKS:
                    val = math.exp(-dt / float(W_TICKS)) * ex0
                    if val > pair_max.get(pk0, -1.0):
                        pair_max[pk0] = val
            if len(pair_max) >= 2:
                av = sum(pair_max.values())
                valid_updates.append(av)
                if av > entity_peak.get(w, 0.0):
                    entity_peak[w] = av
    return entity_peak, valid_updates


def self_test_accumulation_engine() -> float:
    """Verify incremental engine matches brute-force reference to <1e-11 across all edge cases."""
    rng = np.random.default_rng(20261220)
    n_nodes = 12
    node_tids = np.array([0, 1, 2, 3, 4, 5, 1, 2, 6, 7, 8, 9], dtype=np.int64)
    # Build synthetic stream with ties, exact 900s boundaries, >25h continuous bursts (forcing rebase), self-loops
    ts_list = []
    cur_t = 1_550_000_000_000_000_000
    for i in range(400):
        r = rng.random()
        if r < 0.15:
            step = 0  # exact timestamp tie
        elif r < 0.25:
            step = W_TICKS  # exact 900s boundary
        elif r < 0.35:
            step = W_TICKS + 1  # just past 900s boundary
        elif r < 0.50:
            step = int(rng.integers(1, 50_000_000_000))  # within 50s
        else:
            step = int(rng.integers(200_000_000_000, 800_000_000_000))  # 200-800s (sustains >100*900s continuous burst!)
        cur_t += step
        ts_list.append(cur_t)

    src = rng.integers(0, n_nodes, size=400, dtype=np.int64)
    dst = rng.integers(0, n_nodes, size=400, dtype=np.int64)
    # Force some hubs & self-loops
    src[:120:2] = 0
    dst[10:20] = src[10:20]
    t_ns = np.asarray(ts_list, dtype=np.int64)
    excess = rng.uniform(0.01, 5.0, size=400).astype(np.float64)

    fast_res = run_causal_weak_accumulation(
        src, dst, t_ns, excess, node_tids, collect_valid_updates=True
    )
    bf_peaks, bf_updates = _brute_force_weak_accumulation(src, dst, t_ns, excess, node_tids)

    assert set(fast_res["entity_peak"].keys()) == set(bf_peaks.keys()), "Entity key mismatch!"
    assert fast_res["valid_updates"].size == len(bf_updates), "Update count mismatch!"

    max_err = 0.0
    for k, v in bf_peaks.items():
        err = abs(fast_res["entity_peak"][k] - v)
        if err > max_err:
            max_err = err
    upd_err = float(np.max(np.abs(fast_res["valid_updates"] - np.asarray(bf_updates, dtype=np.float64))))
    max_err = max(max_err, upd_err)
    assert max_err < 1e-11, f"Accumulation self-test failed: max_err={max_err}"
    return max_err


def stream_scores_and_extract(
    scores_dir: Path,
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    gamma_lut: np.ndarray,
    tau_ev: float,
    q_val: float | None = None,
    extra_thresholds: list[float] | None = None,
    track_gt_set: set[int] | None = None,
) -> dict[str, Any]:
    """Single-pass chunked scan over scores_manifest.json to compute b(e), quantiles,
    original strong-anomaly candidate sets, pre-filtered arrays (b(e) > q_val), and optional extra threshold counts."""
    mf = json.loads((scores_dir / "scores_manifest.json").read_text(encoding="utf-8"))
    n_ev = int(mf["num_events"])
    assert n_ev == int(src.size)

    b_all = np.empty(n_ev, dtype=np.float64)
    orig_self_nodes: set[int] = set()
    orig_ep_nodes: set[int] = set()
    n_be_gt_tau = 0
    n_cand_edges = 0
    extra_counts = [0] * (len(extra_thresholds) if extra_thresholds else 0)

    pf_src_parts: list[np.ndarray] = []
    pf_dst_parts: list[np.ndarray] = []
    pf_t_parts: list[np.ndarray] = []
    pf_exc_parts: list[np.ndarray] = []

    gt_max_b: dict[int, float] = {}
    gt_max_s: dict[int, float] = {}
    gt_max_a: dict[int, float] = {}
    gt_ev_count: dict[int, int] = {}
    gt_arr = np.array(sorted(track_gt_set), dtype=np.int64) if track_gt_set else None
    if track_gt_set:
        for g in track_gt_set:
            gt_max_b[g] = float("-inf")
            gt_max_s[g] = float("-inf")
            gt_max_a[g] = float("-inf")
            gt_ev_count[g] = 0

    for ch in mf["chunks"]:
        c0 = int(ch["start"])
        c1 = int(ch["end"])
        with np.load(scores_dir / ch["file"]) as z:
            sc = z["loss_type"].astype(np.float64, copy=False)
        su = src[c0:c1]
        dv = dst[c0:c1]
        tc = t_ns[c0:c1]
        gu = gamma_lut[su]
        gv = gamma_lut[dv]
        pos = sc > 0.0
        au = np.where(pos, sc * gu, sc)
        av = np.where(pos, sc * gv, sc)
        be = np.where(pos, sc * np.sqrt(gu * gv), sc)
        b_all[c0:c1] = be

        be_gt = be > tau_ev
        n_be_gt_tau += int(np.count_nonzero(be_gt))
        cand_mask = be_gt & (np.maximum(au, av) > tau_ev)
        if np.any(cand_mask):
            c_idx = np.flatnonzero(cand_mask)
            n_cand_edges += int(c_idx.size)
            c_u = su[c_idx]
            c_v = dv[c_idx]
            c_au = au[c_idx]
            c_av = av[c_idx]
            orig_ep_nodes.update(c_u.tolist())
            orig_ep_nodes.update(c_v.tolist())
            orig_self_nodes.update(c_u[c_au > tau_ev].tolist())
            orig_self_nodes.update(c_v[c_av > tau_ev].tolist())

        if extra_thresholds:
            for ti_idx, thr_v in enumerate(extra_thresholds):
                extra_counts[ti_idx] += int(np.count_nonzero(be > thr_v))

        if q_val is not None:
            pf_mask = be > q_val
            if np.any(pf_mask):
                p_idx = np.flatnonzero(pf_mask)
                pf_src_parts.append(su[p_idx].copy())
                pf_dst_parts.append(dv[p_idx].copy())
                pf_t_parts.append(tc[p_idx].copy())
                pf_exc_parts.append((be[p_idx] - q_val).copy())

        if gt_arr is not None and gt_arr.size > 0:
            gm_u = np.isin(su, gt_arr)
            gm_v = np.isin(dv, gt_arr)
            gm = gm_u | gm_v
            if np.any(gm):
                g_idx = np.flatnonzero(gm)
                for gi in g_idx.tolist():
                    ui = int(su[gi])
                    vi = int(dv[gi])
                    si = float(sc[gi])
                    bi = float(be[gi])
                    aui = float(au[gi])
                    avi = float(av[gi])
                    if ui in gt_ev_count:
                        gt_ev_count[ui] += 1
                        if bi > gt_max_b[ui]:
                            gt_max_b[ui] = bi
                        if si > gt_max_s[ui]:
                            gt_max_s[ui] = si
                        if aui > gt_max_a[ui]:
                            gt_max_a[ui] = aui
                    if vi != ui and vi in gt_ev_count:
                        gt_ev_count[vi] += 1
                        if bi > gt_max_b[vi]:
                            gt_max_b[vi] = bi
                        if si > gt_max_s[vi]:
                            gt_max_s[vi] = si
                        if avi > gt_max_a[vi]:
                            gt_max_a[vi] = avi

    qs = np.quantile(b_all, [0.95, 0.99, 0.999, 0.9999])
    b_max = float(np.max(b_all))

    out: dict[str, Any] = {
        "n_events": n_ev,
        "b_all": b_all,
        "quantiles": {
            "P95": float(qs[0]),
            "P99": float(qs[1]),
            "P99.9": float(qs[2]),
            "P99.99": float(qs[3]),
            "Max": b_max,
        },
        "n_be_gt_tau_ev": int(n_be_gt_tau),
        "frac_be_gt_tau_ev": float(n_be_gt_tau) / float(n_ev),
        "n_cand_edges": int(n_cand_edges),
        "frac_cand_edges": float(n_cand_edges) / float(n_ev),
        "orig_self_nodes": orig_self_nodes,
        "orig_ep_nodes": orig_ep_nodes,
        "extra_counts": extra_counts,
        "gt_max_b": gt_max_b,
        "gt_max_s": gt_max_s,
        "gt_max_a": gt_max_a,
        "gt_ev_count": gt_ev_count,
    }
    if q_val is not None:
        if pf_src_parts:
            out["pf_src"] = np.concatenate(pf_src_parts)
            out["pf_dst"] = np.concatenate(pf_dst_parts)
            out["pf_t"] = np.concatenate(pf_t_parts)
            out["pf_exc"] = np.concatenate(pf_exc_parts)
        else:
            out["pf_src"] = np.empty(0, dtype=np.int64)
            out["pf_dst"] = np.empty(0, dtype=np.int64)
            out["pf_t"] = np.empty(0, dtype=np.int64)
            out["pf_exc"] = np.empty(0, dtype=np.float64)
    return out


def audit_cadets_e5_dual_scenarios() -> list[dict[str, Any]]:
    """Record exact scenario membership and R0/R1/R2 ranks of all 5 GT components on CADETS_E5 S0-S4."""
    cdir = P3_ROOT / "cache" / "CADETS_E5"
    gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
    gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
    scen_map = {
        sname: set(int(x) for x in sinfo["in_fused_test_nids"])
        for sname, sinfo in gt_info["scenarios"].items()
    }
    out = []
    for seed in range(5):
        fg = json.loads((P3_ROOT / "runs/CADETS_E5" / f"seed_{seed}/eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
        sgs = fg["subgraphs_sorted_by_peak"]
        # Rank maps
        rmaps = {}
        for rname, fn in (
            ("R0", lambda g: float(g["max_active_node_score"])),
            ("R1", lambda g: float(g["energy"])),
            ("R2", lambda g: math.sqrt(max(float(g["max_active_node_score"]), 0.0) * max(float(g["energy"]), 0.0))),
        ):
            scored = sorted([(fn(g), int(g["comp_id"])) for g in sgs], key=lambda x: -x[0])
            rm = {}
            prev_v = None
            cur_r = 0
            for idx_s, (sv, cid) in enumerate(scored, start=1):
                if prev_v is None or sv < prev_v:
                    cur_r = idx_s
                    prev_v = sv
                rm[cid] = cur_r
            rmaps[rname] = rm

        seed_gt_comps = []
        for g in sgs:
            act = set(int(w) for w in g["active_nodes"])
            gt_in = sorted(act & gt_nids)
            if not gt_in:
                continue
            cid = int(g["comp_id"])
            scens = sorted(
                Path(sn).stem for sn, ss in scen_map.items() if (act & ss)
            )
            seed_gt_comps.append({
                "comp_id": cid,
                "n_gt": len(gt_in),
                "n_fp": len(act) - len(gt_in),
                "gt_nids": gt_in,
                "scenarios": scens,
                "P_C": round(float(g["max_active_node_score"]), 6),
                "E_C": round(float(g["energy"]), 6),
                "S_C": round(math.sqrt(max(float(g["max_active_node_score"]), 0.0) * max(float(g["energy"]), 0.0)), 6),
                "E_tpl": int(g["n_template_edges"]),
                "rank_R0": rmaps["R0"][cid],
                "rank_R1": rmaps["R1"][cid],
                "rank_R2": rmaps["R2"][cid],
            })
        out.append({"seed": seed, "gt_components": seed_gt_comps})
    return out


def main() -> None:
    t_start = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Self-test exact incremental accumulation engine against brute-force reference
    self_test_err = self_test_accumulation_engine()
    print(f"[Step3 Self-Test PASS] brute-force vs incremental max_abs_err = {self_test_err:.3e}", flush=True)

    # Load gt_funnel.csv Seed 0 reference for exact cross-check
    funnel_s0: dict[str, dict[str, Any]] = {}
    with (P3_ROOT / "gt_funnel.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if int(row["seed"]) == 0:
                funnel_s0[row["dataset"]] = row

    det_ref = make_default_phase2b_detector()

    probe_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "self_test_max_abs_err": self_test_err,
        "per_dataset": {},
        "clearscope_e5_val_top_counts": {},
        "theia_e5_uncrossed_gt_dissection": {},
        "clearscope_e3_gt_dissection": {},
        "cadets_e5_5gt_comp_scenarios": audit_cadets_e5_dual_scenarios(),
    }

    for ds in ALL_DATASETS:
        ds_t0 = perf_counter()
        cdir = P3_ROOT / "cache" / ds
        rdir = P3_ROOT / "runs" / ds / "seed_0"

        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
        nid_to_scenarios: dict[int, list[str]] = {}
        for sname, sinfo in gt_info["scenarios"].items():
            short_s = Path(sname).stem
            for x in sinfo["in_fused_test_nids"]:
                nid_to_scenarios.setdefault(int(x), []).append(short_s)

        cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
        tau_ev = float(cal_mf["calibration"]["tau_ev"])
        ref_val_n_cand = int(cal_mf["calibration"]["val_n_candidate_edges"])

        node_types = np.load(cdir / "node_types.npy")
        node_tids = np.load(cdir / "node_template_ids.npy")
        tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
        train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}
        gamma_lut = build_gamma_lut(node_types, node_tids, train_tpl_counts, beta=1.0)

        # ---- 1. VAL pass (Seed 0) ----
        with np.load(cdir / "compact_val.npz") as va:
            val_src = va["src"].astype(np.int64, copy=False)
            val_dst = va["dst"].astype(np.int64, copy=False)
            val_t = va["t"].astype(np.int64, copy=False)

        val_scan = stream_scores_and_extract(
            rdir / "eval/val_scores",
            val_src, val_dst, val_t, gamma_lut, tau_ev, q_val=None,
        )
        # Verify tau_ev bit-exact match
        tau_ev_check, thr_meta_check = det_ref._compute_val_threshold(val_scan["b_all"], val_t)
        assert abs(tau_ev_check - tau_ev) < 1e-12, f"tau_ev mismatch on {ds}: {tau_ev_check} vs {tau_ev}"
        assert val_scan["n_cand_edges"] == ref_val_n_cand, (
            f"VAL cand edge count mismatch on {ds}: {val_scan['n_cand_edges']} vs {ref_val_n_cand}"
        )

        val_p99 = val_scan["quantiles"]["P99"]
        q_val = min(val_p99, tau_ev)

        # CLEARSCOPE_E5 VAL top-1, top-24, top-30 b(e) values
        cs_e5_extra_thrs: list[float] | None = None
        if ds == "CLEARSCOPE_E5":
            vb_sorted_desc = np.sort(val_scan["b_all"])[::-1]
            v_top1 = float(vb_sorted_desc[0])
            v_top24 = float(vb_sorted_desc[23])
            v_top30 = float(vb_sorted_desc[29])
            assert abs(v_top30 - tau_ev) < 1e-12, f"CLEARSCOPE_E5 top30 {v_top30} != tau_ev {tau_ev}"
            cs_e5_extra_thrs = [v_top1, v_top24, v_top30]
            del vb_sorted_desc

        # Pre-filter VAL events with b(e) > q_val
        val_pf_mask = val_scan["b_all"] > q_val
        val_pf_idx = np.flatnonzero(val_pf_mask)
        val_pf_src = val_src[val_pf_idx]
        val_pf_dst = val_dst[val_pf_idx]
        val_pf_t = val_t[val_pf_idx]
        val_pf_exc = val_scan["b_all"][val_pf_idx] - q_val
        val_pf_frac = float(val_pf_idx.size) / float(val_scan["n_events"])

        # Free VAL raw arrays before running accumulation
        val_quantiles = val_scan["quantiles"]
        val_n_events = val_scan["n_events"]
        val_n_be_gt_tau = val_scan["n_be_gt_tau_ev"]
        val_frac_be_gt_tau = val_scan["frac_be_gt_tau_ev"]
        val_n_cand_edges = val_scan["n_cand_edges"]
        val_frac_cand_edges = val_scan["frac_cand_edges"]
        val_orig_self_nodes = val_scan["orig_self_nodes"]
        val_orig_ep_nodes = val_scan["orig_ep_nodes"]
        del val_scan, val_src, val_dst, val_t, val_pf_mask, val_pf_idx
        gc.collect()

        t_acc_val0 = perf_counter()
        val_acc = run_causal_weak_accumulation(
            val_pf_src, val_pf_dst, val_pf_t, val_pf_exc, node_tids,
            collect_valid_updates=True,
        )
        val_acc_sec = perf_counter() - t_acc_val0
        del val_pf_src, val_pf_dst, val_pf_t, val_pf_exc
        gc.collect()

        # Zero-leakage dual-protocol VAL calibration
        k_ent_self = len(val_orig_self_nodes)
        k_ent_ep = len(val_orig_ep_nodes)
        val_peaks_desc = np.sort(np.fromiter(val_acc["entity_peak"].values(), dtype=np.float64))[::-1]
        n_val_valid_ent = int(val_peaks_desc.size)

        # Primary: match k_ent_self (Stage-2 active/seed entities of original strong-anomaly channel)
        ent_degraded = n_val_valid_ent < k_ent_self
        if k_ent_self == 0:
            tau_acc_ent = float(val_peaks_desc[0]) if n_val_valid_ent > 0 else 0.0
        elif ent_degraded:
            # Zero-padded Top-k over all VAL entities equals 0.0 (all valid entities pass)
            tau_acc_ent = 0.0
        else:
            tau_acc_ent = float(val_peaks_desc[k_ent_self - 1])

        # Companion check: match k_ent_ep (Stage-1 candidate-edge endpoints)
        ent_ep_degraded = n_val_valid_ent < k_ent_ep
        tau_acc_ent_ep = 0.0 if ent_ep_degraded else (float(val_peaks_desc[k_ent_ep - 1]) if k_ent_ep > 0 else 0.0)

        # Reference: event-rate calibration on valid nonzero VAL accumulation update stream
        val_upd = val_acc["valid_updates"]
        n_val_valid_upd = int(val_upd.size)
        r_ev_val = val_frac_cand_edges  # original VAL candidate-edge exceed fraction
        if n_val_valid_upd > 0:
            tau_acc_ev = float(np.quantile(val_upd, max(0.0, min(1.0, 1.0 - r_ev_val))))
            val_upd_desc = np.sort(val_upd)[::-1]
            ev_matched_k_degraded = n_val_valid_upd < val_n_cand_edges
            tau_acc_ev_matched_k = (
                0.0 if ev_matched_k_degraded else float(val_upd_desc[max(0, val_n_cand_edges - 1)])
            )
            del val_upd_desc
        else:
            tau_acc_ev = 0.0
            ev_matched_k_degraded = True
            tau_acc_ev_matched_k = 0.0

        val_acc_peak_max = float(val_peaks_desc[0]) if n_val_valid_ent > 0 else 0.0
        val_acc_peak_min = float(val_peaks_desc[-1]) if n_val_valid_ent > 0 else 0.0
        del val_peaks_desc, val_upd, val_acc
        gc.collect()

        # ---- 2. TEST pass (Seed 0) ----
        with np.load(cdir / "compact_test.npz") as te:
            te_src = te["src"].astype(np.int64, copy=False)
            te_dst = te["dst"].astype(np.int64, copy=False)
            te_t = te["t"].astype(np.int64, copy=False)

        track_gt_scan = gt_nids if ds in ("THEIA_E5", "CLEARSCOPE_E3") else None
        te_scan = stream_scores_and_extract(
            rdir / "eval/test_scores",
            te_src, te_dst, te_t, gamma_lut, tau_ev,
            q_val=q_val,
            extra_thresholds=cs_e5_extra_thrs,
            track_gt_set=track_gt_scan,
        )

        # Cross-check original TEST candidates against gt_funnel.csv Seed 0!
        ref_f0 = funnel_s0[ds]
        orig_self_gt = te_scan["orig_self_nodes"] & gt_nids
        orig_ep_gt = te_scan["orig_ep_nodes"] & gt_nids
        assert len(orig_self_gt) == int(ref_f0["gt_stage2_self_attr"]), (
            f"{ds} orig_self_gt {len(orig_self_gt)} != funnel {ref_f0['gt_stage2_self_attr']}"
        )
        assert len(te_scan["orig_self_nodes"]) == int(ref_f0["all_self_attr_nodes"]), (
            f"{ds} all_self_attr {len(te_scan['orig_self_nodes'])} != funnel {ref_f0['all_self_attr_nodes']}"
        )
        assert len(orig_ep_gt) == int(ref_f0["gt_stage1_cand_ep"]), (
            f"{ds} orig_ep_gt {len(orig_ep_gt)} != funnel {ref_f0['gt_stage1_cand_ep']}"
        )
        assert len(te_scan["orig_ep_nodes"]) == int(ref_f0["all_cand_ep_nodes"]), (
            f"{ds} all_cand_ep {len(te_scan['orig_ep_nodes'])} != funnel {ref_f0['all_cand_ep_nodes']}"
        )

        te_quantiles = te_scan["quantiles"]
        te_n_events = te_scan["n_events"]
        te_n_be_gt_tau = te_scan["n_be_gt_tau_ev"]
        te_frac_be_gt_tau = te_scan["frac_be_gt_tau_ev"]
        te_n_cand_edges = te_scan["n_cand_edges"]
        te_frac_cand_edges = te_scan["frac_cand_edges"]
        te_orig_self = te_scan["orig_self_nodes"]
        te_orig_ep = te_scan["orig_ep_nodes"]
        te_pf_src = te_scan["pf_src"]
        te_pf_dst = te_scan["pf_dst"]
        te_pf_t = te_scan["pf_t"]
        te_pf_exc = te_scan["pf_exc"]
        te_pf_frac = float(te_pf_src.size) / float(te_n_events)
        te_extra_counts = te_scan["extra_counts"]
        te_gt_max_b = te_scan["gt_max_b"]
        te_gt_max_s = te_scan["gt_max_s"]
        te_gt_max_a = te_scan["gt_max_a"]
        te_gt_ev_count = te_scan["gt_ev_count"]

        if ds == "CLEARSCOPE_E5" and cs_e5_extra_thrs is not None:
            details["clearscope_e5_val_top_counts"] = {
                "val_n_events": val_n_events,
                "test_n_events": te_n_events,
                "val_top1_b_e": round(cs_e5_extra_thrs[0], 6),
                "test_n_gt_val_top1": int(te_extra_counts[0]),
                "test_frac_gt_val_top1": round(te_extra_counts[0] / float(te_n_events), 8),
                "val_top24_b_e": round(cs_e5_extra_thrs[1], 6),
                "test_n_gt_val_top24": int(te_extra_counts[1]),
                "test_frac_gt_val_top24": round(te_extra_counts[1] / float(te_n_events), 8),
                "val_top30_b_e_equals_tau_ev": round(cs_e5_extra_thrs[2], 6),
                "test_n_gt_val_top30": int(te_extra_counts[2]),
                "test_frac_gt_val_top30": round(te_extra_counts[2] / float(te_n_events), 8),
            }

        del te_scan, te_src, te_dst, te_t
        gc.collect()

        t_acc_te0 = perf_counter()
        te_acc = run_causal_weak_accumulation(
            te_pf_src, te_pf_dst, te_pf_t, te_pf_exc, node_tids,
            collect_valid_updates=False,
            track_first_cross_thresholds={
                "ent": tau_acc_ent,
                "ent_ep": tau_acc_ent_ep,
                "ev": tau_acc_ev,
                "ev_k": tau_acc_ev_matched_k,
            },
            track_gt_set=gt_nids,
        )
        te_acc_sec = perf_counter() - t_acc_te0
        del te_pf_src, te_pf_dst, te_pf_t, te_pf_exc
        gc.collect()

        # Evaluate candidate coverage & burden under primary (tau_acc_ent) and reference (tau_acc_ev)
        acc_ent_nodes = {w for w, pk in te_acc["entity_peak"].items() if pk > tau_acc_ent}
        acc_ev_nodes = {w for w, pk in te_acc["entity_peak"].items() if pk > tau_acc_ev}
        acc_evk_nodes = {w for w, pk in te_acc["entity_peak"].items() if pk > tau_acc_ev_matched_k}
        acc_ent_ep_nodes = {w for w, pk in te_acc["entity_peak"].items() if pk > tau_acc_ent_ep}

        # Primary comparison vs Stage-2 self-active strong candidates (matching G11 active candidate set)
        orig_gt = te_orig_self & gt_nids
        orig_nongt = te_orig_self - gt_nids
        new_gt_ent = (acc_ent_nodes & gt_nids) - orig_gt
        new_nongt_ent = (acc_ent_nodes - gt_nids) - orig_nongt
        total_cand_ent = len(te_orig_self | acc_ent_nodes)
        burden_mult_all_ent = float(total_cand_ent) / float(max(len(te_orig_self), 1))
        burden_mult_nongt_ent = float(len(orig_nongt) + len(new_nongt_ent)) / float(max(len(orig_nongt), 1))

        # Reference ev-stream calibration
        new_gt_ev = (acc_ev_nodes & gt_nids) - orig_gt
        new_nongt_ev = (acc_ev_nodes - gt_nids) - orig_nongt
        burden_mult_nongt_ev = float(len(orig_nongt) + len(new_nongt_ev)) / float(max(len(orig_nongt), 1))

        # Companion Stage-1 cand-ep baseline check
        orig_ep_nongt = te_orig_ep - gt_nids
        new_gt_ep_base = (acc_ent_ep_nodes & gt_nids) - orig_ep_gt
        new_nongt_ep_base = (acc_ent_ep_nodes - gt_nids) - orig_ep_nongt
        burden_mult_ep_base = float(len(orig_ep_nongt) + len(new_nongt_ep_base)) / float(max(len(orig_ep_nongt), 1))

        # Scenarios & first arrival timestamps of newly covered GT candidates (primary tau_acc_ent)
        new_gt_meta_ids = set(new_gt_ent) | set(new_gt_ev)
        if ds in ("THEIA_E5", "CLEARSCOPE_E3"):
            new_gt_meta_ids |= gt_nids
        meta_map = load_nodes_meta_subset(cdir / "nodes_meta.tsv.gz", new_gt_meta_ids)

        new_gt_details = []
        new_gt_scenarios_set: set[str] = set()
        first_new_gt_ts: int | None = None
        for g in sorted(new_gt_ent):
            fc_ts = te_acc["first_cross_ts"]["ent"].get(g)
            scens = sorted(nid_to_scenarios.get(g, ["unknown"]))
            new_gt_scenarios_set.update(scens)
            if fc_ts is not None and (first_new_gt_ts is None or fc_ts < first_new_gt_ts):
                first_new_gt_ts = fc_ts
            mm = meta_map.get(g, {"type_name": "?", "raw_msg": ""})
            new_gt_details.append({
                "nid": g,
                "type": mm["type_name"],
                "scenarios": scens,
                "first_cross_ts_ns": fc_ts,
                "max_A_v": round(float(te_acc["entity_peak"].get(g, 0.0)), 6),
                "max_pairs_900s": int(te_acc["entity_max_pairs"].get(g, 0)),
                "raw_msg": mm["raw_msg"][:140],
            })

        ds_elapsed = perf_counter() - ds_t0
        cur_rss = peak_rss_mib()

        probe_rows.append({
            "dataset": ds,
            "seed": 0,
            "scope": "CANDIDATE_COVERAGE_AND_BURDEN_ONLY_NOT_FINAL_TP",
            "n_gt_active": len(gt_nids),
            "tau_ev": round(tau_ev, 6),
            "val_p99_b_e": round(val_p99, 6),
            "q_val": round(q_val, 6),
            "val_n_events": val_n_events,
            "val_pf_events": int(round(val_pf_frac * val_n_events)),
            "val_pf_frac": round(val_pf_frac, 6),
            "test_n_events": te_n_events,
            "test_pf_events": te_acc["n_prefilter_events"],
            "test_pf_frac": round(te_pf_frac, 6),
            "val_k_ent_strong": k_ent_self,
            "val_n_valid_acc_ent": n_val_valid_ent,
            "val_ent_calib_degraded": ent_degraded,
            "tau_acc_ent": round(tau_acc_ent, 6),
            "val_r_ev_strong": round(r_ev_val, 8),
            "val_n_valid_acc_updates": n_val_valid_upd,
            "tau_acc_ev": round(tau_acc_ev, 6),
            "tau_acc_ev_matched_k": round(tau_acc_ev_matched_k, 6),
            "orig_cand_gt": len(orig_gt),
            "acc_new_cand_gt_ent": len(new_gt_ent),
            "union_cand_gt_ent": len(orig_gt | new_gt_ent),
            "orig_cand_nongt": len(orig_nongt),
            "acc_new_cand_nongt_ent": len(new_nongt_ent),
            "union_cand_nongt_ent": len(orig_nongt) + len(new_nongt_ent),
            "burden_mult_nongt_ent": round(burden_mult_nongt_ent, 4),
            "burden_mult_all_ent": round(burden_mult_all_ent, 4),
            "acc_new_cand_gt_ev": len(new_gt_ev),
            "acc_new_cand_nongt_ev": len(new_nongt_ev),
            "burden_mult_nongt_ev": round(burden_mult_nongt_ev, 4),
            "acc_new_cand_gt_evk": len((acc_evk_nodes & gt_nids) - orig_gt),
            "acc_new_cand_nongt_evk": len((acc_evk_nodes - gt_nids) - orig_nongt),
            "new_gt_scenarios_ent": ";".join(sorted(new_gt_scenarios_set)) if new_gt_scenarios_set else "",
            "first_new_gt_ts_ns_ent": first_new_gt_ts if first_new_gt_ts is not None else "",
            "val_acc_sec": round(val_acc_sec, 3),
            "test_acc_sec": round(te_acc_sec, 3),
            "dataset_elapsed_sec": round(ds_elapsed, 3),
            "peak_rss_mib": cur_rss,
        })

        # Section 3C shift rows (VAL and TEST)
        for split_name, n_ev_s, q_s, n_gt_s, f_gt_s, n_ce_s, f_ce_s in (
            ("VAL", val_n_events, val_quantiles, val_n_be_gt_tau, val_frac_be_gt_tau, val_n_cand_edges, val_frac_cand_edges),
            ("TEST", te_n_events, te_quantiles, te_n_be_gt_tau, te_frac_be_gt_tau, te_n_cand_edges, te_frac_cand_edges),
        ):
            srow: dict[str, Any] = {
                "dataset": ds,
                "seed": 0,
                "split": split_name,
                "n_events": n_ev_s,
                "tau_ev": round(tau_ev, 6),
                "b_P95": round(q_s["P95"], 6),
                "b_P99": round(q_s["P99"], 6),
                "b_P99_9": round(q_s["P99.9"], 6),
                "b_P99_99": round(q_s["P99.99"], 6),
                "b_Max": round(q_s["Max"], 6),
                "n_be_gt_tau_ev": n_gt_s,
                "frac_be_gt_tau_ev": round(f_gt_s, 8),
                "n_cand_edges": n_ce_s,
                "frac_cand_edges": round(f_ce_s, 8),
                "test_to_val_be_gt_tau_ratio": (
                    round(te_frac_be_gt_tau / val_frac_be_gt_tau, 4)
                    if (split_name == "TEST" and val_frac_be_gt_tau > 0) else ""
                ),
            }
            if ds == "CLEARSCOPE_E5" and split_name == "TEST" and cs_e5_extra_thrs is not None:
                srow["cs_e5_val_top1"] = round(cs_e5_extra_thrs[0], 6)
                srow["cs_e5_test_gt_top1"] = int(te_extra_counts[0])
                srow["cs_e5_val_top24"] = round(cs_e5_extra_thrs[1], 6)
                srow["cs_e5_test_gt_top24"] = int(te_extra_counts[1])
                srow["cs_e5_val_top30_tau_ev"] = round(cs_e5_extra_thrs[2], 6)
                srow["cs_e5_test_gt_top30"] = int(te_extra_counts[2])
            else:
                srow["cs_e5_val_top1"] = ""
                srow["cs_e5_test_gt_top1"] = ""
                srow["cs_e5_val_top24"] = ""
                srow["cs_e5_test_gt_top24"] = ""
                srow["cs_e5_val_top30_tau_ev"] = ""
                srow["cs_e5_test_gt_top30"] = ""
            shift_rows.append(srow)

        # Deep dissections
        details["per_dataset"][ds] = {
            "val_k_ent_self": k_ent_self,
            "val_k_ent_ep": k_ent_ep,
            "val_acc_peak_max": round(val_acc_peak_max, 6),
            "val_acc_peak_min": round(val_acc_peak_min, 6),
            "stage1_ep_companion": {
                "tau_acc_ent_ep": round(tau_acc_ent_ep, 6),
                "ent_ep_degraded": ent_ep_degraded,
                "orig_ep_gt": len(orig_ep_gt),
                "new_gt_ep_base": len(new_gt_ep_base),
                "orig_ep_nongt": len(orig_ep_nongt),
                "new_nongt_ep_base": len(new_nongt_ep_base),
                "burden_mult_ep_base": round(burden_mult_ep_base, 4),
            },
            "new_gt_details_ent": new_gt_details,
        }

        if ds == "THEIA_E5":
            uncrossed = sorted(gt_nids - orig_gt)
            n_pass_q = 0
            n_ge2_pairs = 0
            n_cross_ent = 0
            n_cross_ev = 0
            by_type_summary: dict[str, dict[str, int]] = {}
            per_gt_recs = []
            for g in uncrossed:
                mm = meta_map.get(g, {"type_name": "?", "raw_msg": ""})
                tn = mm["type_name"]
                bt = by_type_summary.setdefault(tn, {"total": 0, "pass_q": 0, "ge2_pairs": 0, "cross_ent": 0})
                bt["total"] += 1
                npf = int(te_acc["gt_n_prefilter_events"].get(g, 0))
                mp = int(te_acc["entity_max_pairs"].get(g, 0))
                pk = float(te_acc["entity_peak"].get(g, 0.0))
                if npf > 0:
                    n_pass_q += 1
                    bt["pass_q"] += 1
                if mp >= 2:
                    n_ge2_pairs += 1
                    bt["ge2_pairs"] += 1
                if pk > tau_acc_ent:
                    n_cross_ent += 1
                    bt["cross_ent"] += 1
                if pk > tau_acc_ev:
                    n_cross_ev += 1
                per_gt_recs.append({
                    "nid": g,
                    "type": tn,
                    "scenarios": sorted(nid_to_scenarios.get(g, [])),
                    "n_test_events": int(te_gt_ev_count.get(g, 0)),
                    "max_s_e": round(te_gt_max_s.get(g, float("-inf")), 6),
                    "max_b_e": round(te_gt_max_b.get(g, float("-inf")), 6),
                    "max_a_v": round(te_gt_max_a.get(g, float("-inf")), 6),
                    "n_pf_events_gt_q": npf,
                    "max_pairs_900s": mp,
                    "max_A_v": round(pk, 6),
                    "cross_tau_acc_ent": pk > tau_acc_ent,
                    "first_cross_ts_ns_ent": te_acc["first_cross_ts"]["ent"].get(g),
                    "raw_msg": mm["raw_msg"][:140],
                })
            per_gt_recs.sort(key=lambda x: (-x["max_A_v"], -x["max_b_e"]))
            details["theia_e5_uncrossed_gt_dissection"] = {
                "n_uncrossed_gt": len(uncrossed),
                "q_val": round(q_val, 6),
                "tau_ev": round(tau_ev, 6),
                "tau_acc_ent": round(tau_acc_ent, 6),
                "tau_acc_ev": round(tau_acc_ev, 6),
                "n_pass_q_val": n_pass_q,
                "n_ge2_tpl_pairs_900s": n_ge2_pairs,
                "n_cross_tau_acc_ent": n_cross_ent,
                "n_cross_tau_acc_ev": n_cross_ev,
                "by_type": by_type_summary,
                "top20_by_A_v": per_gt_recs[:20],
            }

        if ds == "CLEARSCOPE_E3":
            subj_nid = 282354
            file_nids = sorted(g for g in gt_nids if g != subj_nid)
            mm_s = meta_map.get(subj_nid, {"type_name": "?", "raw_msg": ""})
            subj_rec = {
                "nid": subj_nid,
                "type": mm_s["type_name"],
                "n_test_events": int(te_gt_ev_count.get(subj_nid, 0)),
                "max_s_e": round(te_gt_max_s.get(subj_nid, float("-inf")), 6),
                "max_b_e": round(te_gt_max_b.get(subj_nid, float("-inf")), 6),
                "max_a_v": round(te_gt_max_a.get(subj_nid, float("-inf")), 6),
                "n_pf_events_gt_q": int(te_acc["gt_n_prefilter_events"].get(subj_nid, 0)),
                "max_pairs_900s": int(te_acc["entity_max_pairs"].get(subj_nid, 0)),
                "max_A_v": round(float(te_acc["entity_peak"].get(subj_nid, 0.0)), 6),
                "cross_tau_acc_ent": float(te_acc["entity_peak"].get(subj_nid, 0.0)) > tau_acc_ent,
                "cross_tau_acc_ev": float(te_acc["entity_peak"].get(subj_nid, 0.0)) > tau_acc_ev,
                "first_cross_ts_ns_ent": te_acc["first_cross_ts"]["ent"].get(subj_nid),
                "raw_msg": mm_s["raw_msg"][:160],
            }
            file_recs = []
            f_pass_q = 0
            f_ge2 = 0
            f_cross_ent = 0
            f_cross_ev = 0
            for fg in file_nids:
                mm_f = meta_map.get(fg, {"type_name": "?", "raw_msg": ""})
                npf = int(te_acc["gt_n_prefilter_events"].get(fg, 0))
                mp = int(te_acc["entity_max_pairs"].get(fg, 0))
                pk = float(te_acc["entity_peak"].get(fg, 0.0))
                if npf > 0:
                    f_pass_q += 1
                if mp >= 2:
                    f_ge2 += 1
                if pk > tau_acc_ent:
                    f_cross_ent += 1
                if pk > tau_acc_ev:
                    f_cross_ev += 1
                file_recs.append({
                    "nid": fg,
                    "n_test_events": int(te_gt_ev_count.get(fg, 0)),
                    "max_s_e": round(te_gt_max_s.get(fg, float("-inf")), 6),
                    "max_b_e": round(te_gt_max_b.get(fg, float("-inf")), 6),
                    "max_a_v": round(te_gt_max_a.get(fg, float("-inf")), 6),
                    "n_pf_events_gt_q": npf,
                    "max_pairs_900s": mp,
                    "max_A_v": round(pk, 6),
                    "cross_tau_acc_ent": pk > tau_acc_ent,
                    "raw_msg": mm_f["raw_msg"][:140],
                })
            file_recs.sort(key=lambda x: (-x["max_A_v"], -x["max_b_e"]))
            details["clearscope_e3_gt_dissection"] = {
                "q_val": round(q_val, 6),
                "tau_ev": round(tau_ev, 6),
                "tau_acc_ent": round(tau_acc_ent, 6),
                "tau_acc_ev": round(tau_acc_ev, 6),
                "subject_282354": subj_rec,
                "files_summary": {
                    "n_file_gt": len(file_nids),
                    "n_pass_q_val": f_pass_q,
                    "n_ge2_tpl_pairs_900s": f_ge2,
                    "n_cross_tau_acc_ent": f_cross_ent,
                    "n_cross_tau_acc_ev": f_cross_ev,
                    "max_file_b_e": round(max(r["max_b_e"] for r in file_recs), 6),
                    "median_file_b_e": round(float(np.median([r["max_b_e"] for r in file_recs])), 6),
                    "max_file_A_v": round(max(r["max_A_v"] for r in file_recs), 6),
                },
                "top10_files": file_recs[:10],
            }

        print(
            f"  [Step3 {ds}] done in {ds_elapsed:.2f}s (val_acc={val_acc_sec:.2f}s te_acc={te_acc_sec:.2f}s) "
            f"| q={q_val:.4f} tau_acc_ent={tau_acc_ent:.4f}(deg={ent_degraded}) "
            f"| GT: {len(orig_gt)}+{len(new_gt_ent)} | nonGT: {len(orig_nongt)}+{len(new_nongt_ent)} "
            f"({burden_mult_nongt_ent:.2f}x) | rss={cur_rss:.1f} MiB",
            flush=True,
        )

        del node_types, node_tids, gamma_lut, te_acc
        gc.collect()

    # Write weak_temporal_probe.csv
    with (OUT_DIR / "weak_temporal_probe.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(probe_rows[0].keys()))
        w.writeheader()
        w.writerows(probe_rows)

    # Write val_test_shift_summary.csv
    with (OUT_DIR / "val_test_shift_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(shift_rows[0].keys()))
        w.writeheader()
        w.writerows(shift_rows)

    total_elapsed = round(perf_counter() - t_start, 2)
    final_rss = peak_rss_mib()
    details["total_elapsed_sec"] = total_elapsed
    details["peak_rss_mib"] = final_rss
    (OUT_DIR / "step03_details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Step 3 DONE] elapsed={total_elapsed}s peak_rss={final_rss} MiB", flush=True)


if __name__ == "__main__":
    main()
