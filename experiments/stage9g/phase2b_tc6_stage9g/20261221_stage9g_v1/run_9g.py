#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9G v1 Pure-CPU Single-Process Recall-Rescue Streaming Engine.

Strictly read-only on Stage 9F/9E/9D/9A/9B/8A/7/6B/6C/P3 caches; NEVER touches GPU or running Stage 9B jobs.
Does NOT retrain, does NOT repeat 125-fold block CV, does NOT recompute old full-graph ADP (reuses 9D R_activity05).
Imports `mstc_9g as m` and runs a SINGLE 900s closed-window causal pass per cell sharing:
  rows / J / A / L / av / channels / wq1 / comps
across BOTH bases:
  - Main base `M = B U (C ∩ peer)` (reconciles 246/800, 53/60, MCC 0.155496)
  - Low-FP base `B = W U G U wq_2win` (reconciles 203/506, 53/60, MCC 0.150197, worst FP 33)
Plus exact reconciliation of 8A streaming `U = stream_anchor_F_plus_G2_val_max` (321/2473, 54/60).

Priority order:
  1. THEIA_E5 (starting with S2 first -> comp 300 4-node audit!), THEIA_E3 (5 seeds), CLEARSCOPE_E5 (5 seeds)
     -> immediately compiles pilot brief (covering THEIA_E5 S2, THEIA_E3, CLEARSCOPE_E5),
  2. Automatically continues through CADETS_E5, CADETS_E3, CLEARSCOPE_E3 to complete all 30/30 cells (resumable).

Strict leakage hygiene:
  Persists all predictions, pools, causal prefix peak scores (R_activity05, R, A, J), G1 anchor maps,
  and raw 8A gate diagnostics to `cache/preds/<DS>_S<seed>.json` BEFORE reading any test GT.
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
from collections import defaultdict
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
STAGE9F_DIR = Path("experiments/stage9g/phase2b_tc6_stage9f/20261221_stage9f_v2").resolve()
STAGE9E_DIR = Path("experiments/stage9g/phase2b_tc6_stage9e/20261221_stage9e_v2").resolve()
STAGE9D_DIR = Path("experiments/stage9g/phase2b_tc6_stage9d/20261221_stage9d_v3").resolve()
STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
S6B_ROOT = Path("experiments/stage9g/phase2b_tc6_6b/20261220_stage6b_v1").resolve()
S6C_ROOT = Path("experiments/stage9g/phase2b_tc6_6c/20261220_stage6c_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
WT = Path(".").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (
    str(THIS_DIR),
    str(STAGE9F_DIR),
    str(STAGE9E_DIR),
    str(STAGE9D_DIR),
    str(STAGE9_DIR / "scripts"),
    str(STAGE7_DIR / "scripts"),
    str(S6B_ROOT / "scripts"),
    str(S6C_ROOT / "scripts"),
    str(WT / "src"),
    str(WT),
    str(PROBE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9g as m  # noqa: E402
import mstc_9e_v2 as m9e  # noqa: E402
import mstc_9d_v3 as m9d  # noqa: E402
import run_9d as r9d  # noqa: E402
from stage6b_core import W_TICKS  # noqa: E402
from stage8a_core import _advance_split_windows_causal, _eval_lut_score  # noqa: E402
from stage9b_eval_and_adp import NODE_TYPE_ID_TO_NAME, load_dataset_truth  # noqa: E402

CACHE_DIR = THIS_DIR / "cache"
PREDS_DIR = CACHE_DIR / "preds"
EVAL_DIR = CACHE_DIR / "eval"
RUNTIME_AUDIT = CACHE_DIR / "runtime_audit.json"

# Keep Stage 9D 100% strictly read-only!
r9d.PREDS_P1_DIR = CACHE_DIR / "_tmp_9d_preds_p1"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
PRIORITY_DS_ORDER = ("THEIA_E5", "THEIA_E3", "CLEARSCOPE_E5", "CADETS_E5", "CADETS_E3", "CLEARSCOPE_E3")
SEEDS = (0, 1, 2, 3, 4)
DS_SEED_ORDER = {
    "THEIA_E5": (2, 0, 1, 3, 4),  # Run THEIA_E5 S2 first for immediate comp 300 verification!
}
G1_LEVELS = ("raw", "x1", "x15", "x2", "halfA")


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_9a_stream_U_ref() -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    p = STAGE9_DIR / "stream30.csv"
    with p.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("row_type") == "cell" and r.get("method") == "stream_anchor_F_plus_G2_val_max":
                out[(r["dataset"], int(r["seed"]))] = {
                    "tp": int(r["TP"]),
                    "fp": int(r["FP"]),
                    "scenes": int(r["n_scenarios_detected"]),
                    "mcc": float(r["MCC"]),
                }
    return out


def _load_gt_bundle(ds: str, manifest: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    truth = load_dataset_truth(ds, manifest)
    nt = data["node_types"]
    nids = truth["nids"]
    uuids = truth["uuids"]
    gt_mask = truth["gt_mask"]
    gt_keys = {
        f"{NODE_TYPE_ID_TO_NAME[int(nt[int(n)])]}:{u}"
        for n, u, isg in zip(nids.tolist(), uuids, gt_mask.tolist())
        if isg
    }
    scen_map: dict[str, set[str]] = {}
    for sn in truth["scen_names"]:
        scen_map[sn] = {
            f"{NODE_TYPE_ID_TO_NAME[int(nt[int(nids[truth['uuid_to_pos'][u]])])]}:{u}"
            for u in truth["scen_uuids"][sn]
        }
    te_src, te_dst, te_t = data["te_src"], data["te_dst"], data["te_t"]
    n2k = data["nid_to_key"]
    k2n = {n2k[int(n)]: int(n) for n in data["te_active"].tolist()}
    gt_arr = np.asarray(sorted(k2n[k] for k in gt_keys if k in k2n), dtype=np.int64)
    gt_m = np.isin(te_src, gt_arr) | np.isin(te_dst, gt_arr)
    ds_first_gt_ts = int(te_t[int(np.flatnonzero(gt_m)[0])])
    del gt_m
    scen_first_gt_ts: dict[str, int] = {}
    for sn in truth["scen_names"]:
        sa = np.asarray(sorted(k2n[k] for k in scen_map[sn] if k in k2n), dtype=np.int64)
        sm = np.isin(te_src, sa) | np.isin(te_dst, sa)
        scen_first_gt_ts[sn] = int(te_t[int(np.flatnonzero(sm)[0])])
    return {
        "eval_universe": truth["eval_universe"],
        "n_gt_active": truth["n_gt_active"],
        "gt_keys": gt_keys,
        "scen_names": truth["scen_names"],
        "scen_map": scen_map,
        "scen_list": [scen_map[sn] for sn in truth["scen_names"]],
        "ds_first_gt_ts": ds_first_gt_ts,
        "scen_first_gt_ts": scen_first_gt_ts,
        "t0_ns": int(te_t[0]),
    }


# ---------------------------------------------------------------------------
# Single-Pass 900s Closed-Window Causal Replay (Zero GT! Persists BEFORE Eval)
# ---------------------------------------------------------------------------

def compute_cell_streaming_preds(
    ds: str,
    seed: int,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Single-pass 900s closed-window causal replay feeding BOTH `Replay(M)` and `Replay(B)`
    simultaneously from shared native prefix features (`rows, J, A, L, av, channels, wq1, comps`).
    Uses integer relative nanoseconds (`t - t0_ns`) with `width = W_TICKS` (900s) so window
    boundaries `[start, end)` match upstream `_window_slices` with ZERO floating-point drift.
    """
    t0 = perf_counter()
    base = r9d.compute_cell_unlabeled_base(ds, seed, data, keep_val_arrays=True)
    pr9d = json.loads((STAGE9D_DIR / f"cache/preds_p1/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    cell9e = json.loads((STAGE9E_DIR / f"cache/cells/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    pr9f = json.loads((STAGE9F_DIR / f"cache/preds/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    cfg = pr9d["configs"]

    assert base["pred_payload"]["policies"]["P"] == pr9d["policies"]["P"]

    te_src, te_dst, te_t = data["te_src"], data["te_dst"], data["te_t"]
    n2k = data["nid_to_key"]
    k2n = {n2k[int(n)]: int(n) for n in data["te_active"].tolist()}
    nt = data["node_types"]
    tids = data["node_tids"]
    gamma = data["gamma_lut"]
    t0_ns = int(te_t[0])

    # Load verified 9F closed-window bases M and B (relative integer ns!) and assert online parity at end!
    M_9f_abs = {k: int(ts) for k, ts in pr9f["predictions"]["stream_cc_prev1s_peer__plus__wq_2win"].items()}
    B_9f_abs = {k: int(ts) for k, ts in pr9f["predictions"]["B"].items()}
    M_base_rel = {k: ts - t0_ns for k, ts in M_9f_abs.items()}
    B_base_rel = {k: ts - t0_ns for k, ts in B_9f_abs.items()}

    # Full-VAL streaming calibration (exact match to Stage 8A/9A/9D/9E/9F)
    val_stream_cal = _advance_split_windows_causal(
        num_nodes=data["num_nodes"], node_types=nt,
        src=data["val_src"], dst=data["val_dst"], gamma_lut=gamma,
        ev_scores=base["val_sc32"], win_B=data["win_B_val"],
        tau_ev_g2=base["tau_ev_g2"],
        s_first_ts=base["val_S_ts"], h_first_ts=base["val_H_ts"],
        lut_A=base["cal_A"]["lut"], lut_B=data["cal_B"]["lut"],
        lut_A_fl=base["cal_A_fl"]["lut"], lut_B_fl=data["cal_B"]["lut"],
        mode="val_calibrate",
    )

    win_B = data["win_B_test"]
    ev_starts, ev_ends = win_B["ev_starts"], win_B["ev_ends"]
    win_start_ts, win_close_ts = win_B["win_start_ts"], win_B["win_close_ts"]
    win_ptr, wn_all, js_all = win_B["win_ptr"], win_B["wn_all"], win_B["js_all"]
    n_win = int(win_B["n_windows"])

    tau_ev = float(base["tau_ev_g2"])
    q_val_9e = float(cfg["q_val_g2"])
    tau_high_a = float(base["tau_high_a"])
    t_floor_tau = float(cfg["t_floor_tau"])
    r4_top2_cut = float(base["r4_top2_cut"])
    r4_max_cut = cfg["r4_max_cut"]
    abs_core_floor = float(cfg["abs_core_floor"])
    val_L_max = base["val_L_max"]
    val_A_max_all = float(base["val_A_max_all"])
    thr_g2_val_max = float(base["thr_g2_val_max"])
    val_has_h = bool(val_stream_cal["has_val_h"])
    thr_stream_valH_F = float(val_stream_cal["thr_valH_max_F"])
    val_A_sorted = base["val_A_sorted"]
    val_B_sorted = data["val_B_sorted"]
    m_val = float(val_A_sorted.size + 1)
    log100 = math.log(100.0)
    denom_r4 = max(r4_top2_cut, 1e-6)
    denom_a = max(tau_ev, 1e-6)
    has_l_scale = (val_L_max is not None and float(val_L_max) > 1e-9)
    l_scale = float(val_L_max) if has_l_scale else 1.0
    lut_A, lut_B = base["cal_A"]["lut"], data["cal_B"]["lut"]
    te_sc32 = base["te_sc32"]

    # Prepare ALL pre-R4 strong components (for causal R/R_activity05 `log_core`, C_orig, Q_stream, G4, & G1 3-class!)
    comp_all_timed = sorted(
        [rec for rec in base["test_comp_recs_all"] if int(rec["settle_ts"]) >= 0],
        key=lambda r: (int(r["settle_ts"]), int(r["comp_id"])),
    )
    comp_all_eof = [rec for rec in base["test_comp_recs_all"] if int(rec["settle_ts"]) < 0]

    # Pre-index component membership classes for G1 3-class audit & gate_loss audit!
    all_comp_active_keys: set[str] = set()
    r3_pass_keys: set[str] = set()
    r4_pass_keys: set[str] = set()
    coreabs_pass_keys: set[str] = set()
    for rec in base["test_comp_recs_all"]:
        d_map = rec["d"]
        aks = {n2k[int(v)] for v in d_map.keys()}
        all_comp_active_keys |= aks
        if float(rec["R3"]) > t_floor_tau:
            r3_pass_keys |= aks
            if float(rec["R4"]) > r4_top2_cut:
                r4_pass_keys |= aks
                for v, dv in d_map.items():
                    if float(dv) > abs_core_floor:
                        coreabs_pass_keys.add(n2k[int(v)])

    # Passing 9E C/coreAbs components (for verifying online M bit-for-bit!)
    rec_by_cid = {int(rec["comp_id"]): rec for rec in base["test_comp_recs_all"]}
    pass_comps: list[dict[str, Any]] = []
    for cm in cell9e["comp_meta"]:
        cid = int(cm["comp_id"])
        rec = rec_by_cid[cid]
        pass_comps.append({
            "comp_id": cid,
            "settle_ts": int(cm["settle_ts"]),
            "emit_keys": set(cm["emit_keys"]),
            "member_keys": set(cm["member_keys"]),
            "templates": cm["templates"],
        })
    comp_pass_timed = sorted(
        [c for c in pass_comps if c["settle_ts"] >= 0],
        key=lambda r: (r["settle_ts"], r["comp_id"]),
    )
    comp_pass_eof = [c for c in pass_comps if c["settle_ts"] < 0]

    # Monotonic causal L peak updates sorted by timestamp
    entity_L_history = base["te_res_stream"]["entity_L_history"]
    l_updates: list[tuple[int, int, float]] = []
    for wnid, hist in entity_L_history.items():
        for ts_l, lv in hist:
            l_updates.append((int(ts_l), int(wnid), float(lv)))
    l_updates.sort(key=lambda x: x[0])

    s_items = sorted(base["te_S_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    h_items = sorted(base["te_H_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    w_items = sorted(base["te_W_half_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    d_items = sorted(base["te_D_ts"].items(), key=lambda kv: (kv[1], kv[0]))
    c_p_items = sorted([(n, ts) for n, ts in base["C_p_ts"].items() if ts >= 0], key=lambda kv: (kv[1], kv[0]))
    c_p_eof_nodes = [n for n, ts in base["C_p_ts"].items() if ts < 0]
    res_safe_first_ts = base["te_res_stream"]["res_safe_first_ts"]

    s_ptr = h_ptr = w_ptr = d_ptr = cp_node_ptr = ca_ptr = cp_comp_ptr = l_ptr = 0
    n_s, n_h, n_w, n_d, n_cp_n = len(s_items), len(h_items), len(w_items), len(d_items), len(c_p_items)
    n_ca, n_cp_c, n_lu = len(comp_all_timed), len(comp_pass_timed), len(l_updates)

    peak_a = np.full(data["num_nodes"], -np.inf, dtype=np.float64)
    peak_a_strong = np.full(data["num_nodes"], -np.inf, dtype=np.float64)  # causal av on b_e > tau_ev!
    peak_b = np.full(data["num_nodes"], -1.0, dtype=np.float64)
    w_pref = np.zeros(data["num_nodes"], dtype=np.int32)
    cand_g2_pref = np.zeros(data["num_nodes"], dtype=bool)
    causal_r4_core: dict[int, float] = {}
    causal_L: dict[int, float] = {}

    in_s_pref: set[int] = set()
    in_h_pref: set[int] = set()
    in_w_pref: set[int] = set()

    emit_W_gated: dict[int, int] = {}
    emit_W_Q: dict[int, int] = {}
    emit_g2_A: dict[int, int] = {}
    emit_g2_tail_agree: dict[int, int] = {}

    # Independent 8A raw channels: node_key -> {path_name: first_t_close_rel}
    raw_8a_path_ts: dict[str, dict[str, int]] = defaultdict(dict)
    raw_8a_channels: dict[str, set[str]] = defaultdict(set)

    # Causal prefix sets for M / B verification & Q_stream
    c_p_pref_k: set[str] = set()
    d_pref_k: set[str] = set()
    w_res_pref_k: set[str] = set()
    g_pref_k: set[str] = set()
    q_c_r4m_rel_k: set[str] = set()
    settled_comps_9e: list[tuple[set[str], set[str], dict[str, int]]] = []
    settled_all_comps: list[dict[str, Any]] = []  # pre-R4 settled components for G4!

    wq_2t2p_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    wq_1win_subj_emits: dict[str, int] = {}
    wq_2win_subj_emits: dict[str, int] = {}

    M_online_rel: dict[str, int] = {}
    B_online_rel: dict[str, int] = {}
    Q_stream_rel: dict[str, int] = {}
    U_stream_rel: dict[str, int] = {}

    # Instantiate BOTH Replay engines (M and B) using exact integer nanosecond width = W_TICKS!
    rep_M = m.Replay(M_base_rel, tau_ev, tau_high_a, val_L_max, width=W_TICKS)
    rep_B = m.Replay(B_base_rel, tau_ev, tau_high_a, val_L_max, width=W_TICKS)

    # Track G1 first-emission anchor sets for BOTH M and B (to count FP-anchor-induced FPs cleanly!)
    g1_anchors: dict[str, dict[str, dict[str, set[str]]]] = {
        "M": defaultdict(dict),
        "B": defaultdict(dict),
    }

    # Special THEIA_E5 S2 comp 300 settle-time snapshot
    comp300_settle_snap: dict[str, Any] | None = None

    max_sh_ts = max(
        [ts for _, ts in s_items] + [ts for _, ts in h_items] + [ts for _, ts in w_items]
        + [ts for _, ts in d_items] + [ts for _, ts in c_p_items]
        + [int(r["settle_ts"]) for r in comp_all_timed]
        + [c["settle_ts"] for c in comp_pass_timed] + [-1]
    )
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close or c_p_eof_nodes or comp_all_eof or comp_pass_eof:
        steps.append(-1)

    def _absorb_all_comp(rec: dict[str, Any], t_rel: int) -> None:
        d_map = rec["d"]
        if not d_map:
            return
        pk_g = max(d_map.values())
        r3_v = float(rec["R3"])
        r4_v = float(rec["R4"])
        n_act = len(d_map)
        for nid_c, dv_c in d_map.items():
            nid_i = int(nid_c)
            cr = (r4_v / denom_r4) * (float(dv_c) / pk_g if pk_g > 0 else 1.0)
            if cr > causal_r4_core.get(nid_i, 0.0):
                causal_r4_core[nid_i] = cr
            if r3_v > t_floor_tau:
                k_c = n2k[nid_i]
                raw_8a_channels[k_c].add("C_orig")
                raw_8a_path_ts[k_c].setdefault("C_orig", t_rel)
        # Q_stream C_r4m_rel: R3 > t_floor_tau & (r4_max_cut is None or R4 > r4_max_cut) & coreRel
        if r3_v > t_floor_tau and (r4_max_cut is None or r4_v > float(r4_max_cut)):
            for nid_c, dv_c in d_map.items():
                if n_act <= 3 or pk_g <= 0.0 or float(dv_c) >= 0.5 * pk_g:
                    q_c_r4m_rel_k.add(n2k[int(nid_c)])
        # Store compact pre-R4 candidates for G4 (and comp 300 if THEIA_E5 S2!)
        if (3 <= n_act <= 6 and r4_v <= r4_top2_cut < r3_v) or (ds == "THEIA_E5" and seed == 2 and int(rec["comp_id"]) == 300):
            settled_all_comps.append({
                "comp_id": int(rec["comp_id"]),
                "R3": r3_v,
                "R4": r4_v,
                "d_keys": {n2k[int(v)]: float(val) for v, val in d_map.items()},
                "settle_t_rel": t_rel,
            })

    def _compute_causal_scores_for_keys(keys_iter: Any) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Compute causal prefix (J, A, L, av) dicts ONLY for requested canonical keys (exact!)."""
        k_list = list(keys_iter)
        if not k_list:
            return {}, {}, {}, {}
        n_arr = np.asarray([k2n[k] for k in k_list], dtype=np.int64)
        a_arr = peak_a[n_arr]
        b_arr = peak_b[n_arr]
        as_arr = peak_a_strong[n_arr]
        J_d: dict[str, float] = {}
        A_d: dict[str, float] = {}
        L_d: dict[str, float] = {}
        av_d: dict[str, float] = {}
        valid_j = np.isfinite(a_arr) & (b_arr >= 0.0)
        if np.any(valid_j):
            va_i = np.flatnonzero(valid_j)
            ua_v = -np.log((m_val - np.searchsorted(val_A_sorted, a_arr[va_i], side="left")) / m_val)
            ub_v = -np.log((m_val - np.searchsorted(val_B_sorted, b_arr[va_i], side="left")) / m_val)
            j_v = np.sqrt(ua_v * ub_v)
            for loc_i, jv in zip(va_i.tolist(), j_v.tolist()):
                J_d[k_list[loc_i]] = float(jv)
        for idx_i, k in enumerate(k_list):
            av_all = float(a_arr[idx_i])
            if math.isfinite(av_all):
                A_d[k] = av_all
            av_str = float(as_arr[idx_i])
            if math.isfinite(av_str):
                av_d[k] = av_str
            lv = causal_L.get(int(n_arr[idx_i]))
            if lv is not None and math.isfinite(lv):
                L_d[k] = float(lv)
        return J_d, A_d, L_d, av_d

    def _track_g1_anchors(
        bname: str,
        base_map: dict[str, int],
        rep_obj: m.Replay,
        w_start_rel: int,
        w_end_rel: int,
        rows_w: list[tuple[int, str, str, float, float, float]],
        J_w: dict[str, float],
    ) -> None:
        """Record which base anchor(s) triggered each G1 node at its first emission window."""
        anc_store = g1_anchors[bname]
        # Snapshot which nodes already had emissions BEFORE this window
        for t_r, u_k, v_k, b_v, au_v, av_v in rows_w:
            for x_k, y_k, a_v in ((u_k, v_k, av_v), (v_k, u_k, au_v)):
                anchor = base_map.get(x_k)
                if anchor is None or anchor > w_end_rel:
                    continue
                if base_map.get(y_k, float("inf")) <= w_end_rel:
                    continue
                for mode, ok in (("same", w_start_rel < anchor <= w_end_rel), ("post", anchor <= t_r < anchor + W_TICKS)):
                    if not ok:
                        continue
                    for level, cut in (("raw", None), ("x1", tau_ev), ("x15", 1.5 * tau_ev), ("x2", 2.0 * tau_ev), ("halfA", 0.5 * tau_high_a)):
                        if cut is not None and not (math.isfinite(a_v) and a_v > cut):
                            continue
                        rn = f"G1_{mode}_{level}"
                        if rep_obj.paths[rn].get(y_k) == w_end_rel:
                            anc_store[rn].setdefault(y_k, set()).add(x_k)
                        if m.high(J_w.get(y_k)):
                            rnj = rn + "_J"
                            if rep_obj.paths[rnj].get(y_k) == w_end_rel:
                                anc_store[rnj].setdefault(y_k, set()).add(x_k)

    for step_idx in steps:
        is_eof = (step_idx < 0)
        if not is_eof:
            s0, s1 = int(ev_starts[step_idx]), int(ev_ends[step_idx])
            w_start_abs = int(win_start_ts[step_idx])
            t_close = int(win_close_ts[step_idx])
            w_start_rel = w_start_abs - t0_ns
            w_end_rel = t_close - t0_ns
            cur_wid = int(w_start_rel // W_TICKS)
            p0, p1 = int(win_ptr[step_idx]), int(win_ptr[step_idx + 1])

            sc_c = te_sc32[s0:s1].astype(np.float64, copy=False)
            su, dv = te_src[s0:s1], te_dst[s0:s1]
            gu, gv = gamma[su], gamma[dv]
            pos = sc_c > 0.0
            au_c = np.where(pos, sc_c * gu, sc_c)
            av_c = np.where(pos, sc_c * gv, sc_c)
            be_c = np.where(pos, sc_c * np.sqrt(gu * gv), sc_c)
            np.maximum.at(peak_a, su, au_c)
            np.maximum.at(peak_a, dv, av_c)

            # Native strong events (b > tau_ev): update peak_a_strong, cand_g2_pref, and build Replay rows!
            m_g2 = be_c > tau_ev
            new_g2_w = np.empty(0, dtype=np.int64)
            rows_w: list[tuple[int, str, str, float, float, float]] = []
            row_ep_keys: set[str] = set()
            if np.any(m_g2):
                i_g2 = np.flatnonzero(m_g2)
                su_g2, dv_g2 = su[i_g2], dv[i_g2]
                au_g2, av_g2 = au_c[i_g2], av_c[i_g2]
                be_g2 = be_c[i_g2]
                t_g2 = te_t[s0 + i_g2]
                np.maximum.at(peak_a_strong, su_g2, au_g2)
                np.maximum.at(peak_a_strong, dv_g2, av_g2)
                u_sel = su_g2[au_g2 > tau_ev]
                v_sel = dv_g2[av_g2 > tau_ev]
                if u_sel.size:
                    cand_g2_pref[u_sel] = True
                if v_sel.size:
                    cand_g2_pref[v_sel] = True
                if u_sel.size or v_sel.size:
                    new_g2_w = np.unique(np.concatenate([u_sel, v_sel]))
                # Build rows for G1 (u != v, b > tau_ev)
                for ti_e, ui, vi, bi, aui, avi in zip(
                    t_g2.tolist(), su_g2.tolist(), dv_g2.tolist(),
                    be_g2.tolist(), au_g2.tolist(), av_g2.tolist(),
                ):
                    if ui == vi:
                        continue
                    uk, vk = n2k[ui], n2k[vi]
                    rows_w.append((int(ti_e) - t0_ns, uk, vk, float(bi), float(aui), float(avi)))
                    row_ep_keys.add(uk)
                    row_ep_keys.add(vk)

            # Weak anomalous templates & peers (b > q_val_9e) for wq_1win & wq_2win
            pm_w = be_c > q_val_9e
            if np.any(pm_w):
                pi_w = np.flatnonzero(pm_w)
                wt_loc: dict[int, set[tuple[int, int]]] = defaultdict(set)
                wp_loc: dict[int, set[int]] = defaultdict(set)
                for loc_i in pi_w.tolist():
                    u_i, v_i = int(su[loc_i]), int(dv[loc_i])
                    tu_i, tv_i = int(tids[u_i]), int(tids[v_i])
                    tp_i = (tu_i, tv_i) if tu_i <= tv_i else (tv_i, tu_i)
                    wt_loc[u_i].add(tp_i)
                    wp_loc[u_i].add(v_i)
                    if v_i != u_i:
                        wt_loc[v_i].add(tp_i)
                        wp_loc[v_i].add(u_i)
                for nid_l, tset_l in wt_loc.items():
                    if len(tset_l) >= 2 and len(wp_loc[nid_l]) >= 2:
                        wq_2t2p_wids_by_nid[nid_l].add(cur_wid)

            wn = wn_all[p0:p1]
            js_w = js_all[p0:p1]
            w_pref[wn] += 1
            np.maximum.at(peak_b, wn, js_w)
            active_in_win_set = set(wn.tolist()) if (in_h_pref or in_w_pref or emit_W_gated) else None
        else:
            # Post-EOF flush (zero new events; only flush unsettled EOF components / channels if any)
            t_close = max(int(max_sh_ts), last_close)
            w_start_rel = (last_close - t0_ns)
            w_end_rel = w_start_rel + W_TICKS
            cur_wid = int(w_start_rel // W_TICKS)
            wn = np.empty(0, dtype=np.int32)
            new_g2_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None
            rows_w = []
            row_ep_keys = set()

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
        while d_ptr < n_d and (is_eof or d_items[d_ptr][1] <= t_close):
            kd = n2k[d_items[d_ptr][0]]
            d_pref_k.add(kd)
            raw_8a_channels[kd].add("D_A")
            raw_8a_path_ts[kd].setdefault("D_A", w_end_rel)
            d_ptr += 1
        while cp_node_ptr < n_cp_n and (is_eof or c_p_items[cp_node_ptr][1] <= t_close):
            c_p_pref_k.add(n2k[c_p_items[cp_node_ptr][0]])
            cp_node_ptr += 1
        if is_eof and c_p_eof_nodes:
            for nid in c_p_eof_nodes:
                c_p_pref_k.add(n2k[nid])

        # Advance ALL pre-R4 settled components (for causal R/R_activity05, C_orig, Q_stream, G4!)
        while ca_ptr < n_ca and (is_eof or int(comp_all_timed[ca_ptr]["settle_ts"]) <= t_close):
            _absorb_all_comp(comp_all_timed[ca_ptr], w_end_rel)
            ca_ptr += 1
        if is_eof and comp_all_eof:
            for rec in comp_all_eof:
                _absorb_all_comp(rec, w_end_rel)

        while l_ptr < n_lu and (is_eof or l_updates[l_ptr][0] <= t_close):
            _, wnid, lv = l_updates[l_ptr]
            if lv > causal_L.get(wnid, 0.0):
                causal_L[wnid] = lv
            l_ptr += 1

        while cp_comp_ptr < n_cp_c and (is_eof or comp_pass_timed[cp_comp_ptr]["settle_ts"] <= t_close):
            cm = comp_pass_timed[cp_comp_ptr]
            settled_comps_9e.append((cm["emit_keys"], cm["member_keys"], cm["templates"]))
            cp_comp_ptr += 1
        if is_eof and comp_pass_eof:
            for cm in comp_pass_eof:
                settled_comps_9e.append((cm["emit_keys"], cm["member_keys"], cm["templates"]))

        # 1. Exact Stage 8A/9A gated-W (`W_gated`), causal `W_Q`, `W_resSafe`, `wq_1win`, `wq_2win`
        if (not in_s_pref) or (not val_has_h):
            for nid, _ in new_w_w:
                if nid not in emit_W_gated:
                    emit_W_gated[nid] = t_close
                    kw = n2k[nid]
                    raw_8a_channels[kw].add("W_gated")
                    raw_8a_path_ts[kw].setdefault("W_gated", w_end_rel)
        else:
            cand_w = {nid for nid, _ in new_w_w}
            if active_in_win_set is not None:
                cand_w |= (in_w_pref & active_in_win_set)
            need_f = [n for n in cand_w if w_pref[n] >= 1 and np.isfinite(peak_a[n]) and (n not in emit_W_gated)]
            if need_f:
                arr_n = np.array(need_f, dtype=np.int64)
                za = _eval_lut_score(peak_a[arr_n], nt[arr_n], w_pref[arr_n], lut_A)
                zb = _eval_lut_score(peak_b[arr_n], nt[arr_n], w_pref[arr_n], lut_B)
                for hnid in arr_n[(0.5 * za + 0.5 * zb) > thr_stream_valH_F].tolist():
                    if hnid not in emit_W_gated:
                        emit_W_gated[hnid] = t_close
                        kw = n2k[hnid]
                        raw_8a_channels[kw].add("W_gated")
                        raw_8a_path_ts[kw].setdefault("W_gated", w_end_rel)

        wg_check = [n for n in emit_W_gated if n not in emit_W_Q and w_pref[n] >= 1 and np.isfinite(peak_a[n])]
        if wg_check:
            arr_q = np.asarray(wg_check, dtype=np.int64)
            ua_q = -np.log((m_val - np.searchsorted(val_A_sorted, peak_a[arr_q], side="left")) / m_val)
            ub_q = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[arr_q], side="left")) / m_val)
            ab_q = np.sqrt(ua_q * ub_q)
            for hnid in arr_q[ab_q >= log100].tolist():
                emit_W_Q[hnid] = t_close

        for w_nid in emit_W_gated:
            kw = n2k[w_nid]
            if kw in w_res_pref_k:
                continue
            if val_L_max is None:
                w_res_pref_k.add(kw)
            else:
                rs_ts = res_safe_first_ts.get(w_nid)
                if rs_ts is not None and (is_eof or rs_ts <= t_close):
                    w_res_pref_k.add(kw)

        for q_nid in emit_W_Q:
            if int(nt[q_nid]) != 0:
                continue
            kq = n2k[q_nid]
            qws = wq_2t2p_wids_by_nid.get(q_nid)
            if not qws:
                continue
            if kq not in wq_1win_subj_emits and cur_wid in qws:
                wq_1win_subj_emits[kq] = w_end_rel
            if kq not in wq_2win_subj_emits and (cur_wid in qws) and ((cur_wid - 1) in qws):
                wq_2win_subj_emits[kq] = w_end_rel

        # 2. Exact Stage 8A `G2_A` & Stage 9A `G_tail_agree`
        if wn.size > 0 or new_g2_w.size > 0:
            g2_active_w = wn[cand_g2_pref[wn]]
            g2_check = (
                np.unique(np.concatenate([g2_active_w.astype(np.int64), new_g2_w]))
                if new_g2_w.size > 0
                else g2_active_w.astype(np.int64)
            )
            if g2_check.size > 0:
                a_g2 = peak_a[g2_check]
                pass_a = a_g2 > thr_g2_val_max
                if np.any(pass_a):
                    sub_ids = g2_check[pass_a]
                    for hnid in sub_ids.tolist():
                        if hnid not in emit_g2_A:
                            emit_g2_A[hnid] = t_close
                            kg = n2k[hnid]
                            raw_8a_channels[kg].add("G2_A")
                            raw_8a_path_ts[kg].setdefault("G2_A", w_end_rel)
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, a_g2[pass_a], side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[sub_ids], side="left")) / m_val)
                    ab_s = np.sqrt(ua_s * ub_s)
                    for hnid in sub_ids[ab_s >= log100].tolist():
                        if hnid not in emit_g2_tail_agree:
                            emit_g2_tail_agree[hnid] = t_close
                        g_pref_k.add(n2k[hnid])

        # 3. Accumulate online M, B, Q_stream, U_stream (irreversible first-emit in relative ns!)
        wq2_keys = set(wq_2win_subj_emits.keys())
        b_cur = w_res_pref_k | g_pref_k | wq2_keys
        for k in b_cur:
            B_online_rel.setdefault(k, w_end_rel)
        if c_p_pref_k or d_pref_k or w_res_pref_k or g_pref_k or wq2_keys:
            ch_t = {"C": c_p_pref_k, "D": d_pref_k, "W": w_res_pref_k, "G": g_pref_k}
            if settled_comps_9e or not c_p_pref_k:
                peer_t = m9e.confirmed_components(ch_t, settled_comps_9e, set())["peer"]
            else:
                peer_t = w_res_pref_k | g_pref_k
            for k in (peer_t | wq2_keys):
                M_online_rel.setdefault(k, w_end_rel)
        for k in (q_c_r4m_rel_k | d_pref_k | {n2k[n] for n in emit_W_Q} | g_pref_k):
            Q_stream_rel.setdefault(k, w_end_rel)
        for k in raw_8a_channels:
            U_stream_rel.setdefault(k, w_end_rel)

        # 4. Build shared prefix inputs (`J, A, L, av, channels, wq1, comps`) & step BOTH Replay(M) and Replay(B)!
        wq1_cur = set(wq_1win_subj_emits.keys())
        g4_keys: set[str] = set()
        for sc in settled_all_comps:
            g4_keys |= set(sc["d_keys"].keys())
        need_keys = row_ep_keys | set(raw_8a_channels.keys()) | wq1_cur | g4_keys
        J_w, A_w, L_w, av_w = _compute_causal_scores_for_keys(need_keys)

        comps_w: list[tuple[float, float, float, dict[str, float | None]]] = []
        for sc in settled_all_comps:
            jmap = {k: J_w.get(k) for k in sc["d_keys"]}
            comps_w.append((sc["R3"], sc["R4"], r4_top2_cut, jmap))
            if ds == "THEIA_E5" and seed == 2 and sc["comp_id"] == 300 and comp300_settle_snap is None:
                comp300_settle_snap = {
                    "comp_id": 300,
                    "R3": sc["R3"],
                    "R4": sc["R4"],
                    "cut": r4_top2_cut,
                    "settle_t_rel_ns": w_end_rel,
                    "settle_t_rel_sec": round(w_end_rel / 1e9, 3),
                    "nodes_at_settle": {
                        k: {
                            "nid": k2n[k],
                            "node_type": NODE_TYPE_ID_TO_NAME[int(nt[k2n[k]])],
                            "a_comp": sc["d_keys"][k],
                            "A_settle": A_w.get(k),
                            "J_settle": J_w.get(k),
                            "high_J_settle": m.high(J_w.get(k)),
                        }
                        for k in sorted(sc["d_keys"])
                    },
                }

        rep_M.window(w_start_rel, w_end_rel, rows_w, J_w, A_w, L_w, av_w, raw_8a_channels, wq1_cur, comps_w)
        rep_B.window(w_start_rel, w_end_rel, rows_w, J_w, A_w, L_w, av_w, raw_8a_channels, wq1_cur, comps_w)
        if rows_w:
            _track_g1_anchors("M", M_base_rel, rep_M, w_start_rel, w_end_rel, rows_w, J_w)
            _track_g1_anchors("B", B_base_rel, rep_B, w_start_rel, w_end_rel, rows_w, J_w)

    # 5. Hard online reconciliation asserts on M & B against verified Stage 9F predictions!
    assert M_online_rel == M_base_rel, f"Online M mismatch vs 9F on {ds} S{seed}: {len(M_online_rel)} vs {len(M_base_rel)}"
    assert B_online_rel == B_base_rel, f"Online B mismatch vs 9F on {ds} S{seed}: {len(B_online_rel)} vs {len(B_base_rel)}"

    res_M = dict(rep_M.results())
    res_B = dict(rep_B.results())

    # Also build G1_both_x1_J anchor union cleanly
    for bname in ("M", "B"):
        a_same = g1_anchors[bname]["G1_same_x1_J"]
        a_post = g1_anchors[bname]["G1_post_x1_J"]
        rep_obj = rep_M if bname == "M" else rep_B
        t_same = rep_obj.paths["G1_same_x1_J"]
        t_post = rep_obj.paths["G1_post_x1_J"]
        both_a: dict[str, set[str]] = {}
        for k in (set(t_same) | set(t_post)):
            ts1 = t_same.get(k, float("inf"))
            ts2 = t_post.get(k, float("inf"))
            tm = min(ts1, ts2)
            s_a: set[str] = set()
            if ts1 == tm:
                s_a |= a_same.get(k, set())
            if ts2 == tm:
                s_a |= a_post.get(k, set())
            both_a[k] = s_a
        g1_anchors[bname]["G1_both_x1_J"] = both_a

    # 6. Construct the 5 candidate pools (+ G1_x1, union5_stream, Q_off9d) & final legal prefix scores!
    #    Remember: R_activity05, R, A, J are all monotonically nondecreasing across closed windows,
    #    so their final causal values at stream end == max legal prefix score!
    g1_raw_M = set(rep_M.paths["G1_same_raw"]) | set(rep_M.paths["G1_post_raw"])
    g1_x1_M = set(rep_M.paths["G1_same_x1"]) | set(rep_M.paths["G1_post_x1"])
    g1_raw_B = set(rep_B.paths["G1_same_raw"]) | set(rep_B.paths["G1_post_raw"])
    g1_x1_B = set(rep_B.paths["G1_same_x1"]) | set(rep_B.paths["G1_post_x1"])
    g4_pool_M = set(rep_M.paths["G4_pool"])
    g4_pool_B = set(rep_B.paths["G4_pool"])
    # Note: for pool membership before subtracting base, include all G4 compact-comp nodes
    g4_pool_all = {k for sc in settled_all_comps if (3 <= len(sc["d_keys"]) <= 6 and sc["R4"] <= r4_top2_cut < sc["R3"]) for k in sc["d_keys"]}
    u_keys = set(U_stream_rel.keys())
    q_stream_keys = set(Q_stream_rel.keys())
    q_off9d_keys = set(pr9d["q_keys"])
    wq1_keys = set(wq_1win_subj_emits.keys())

    pools_M = {
        "U": sorted(u_keys),
        "Q_stream": sorted(q_stream_keys),
        "Q_off9d": sorted(q_off9d_keys),
        "wq1": sorted(wq1_keys),
        "G1_raw": sorted(g1_raw_M),
        "G1_x1": sorted(g1_x1_M),
        "G4_pool": sorted(g4_pool_all),
        "union5_stream": sorted(u_keys | q_stream_keys | wq1_keys | g1_raw_M | g4_pool_all),
    }
    pools_B = {
        "U": sorted(u_keys),
        "Q_stream": sorted(q_stream_keys),
        "Q_off9d": sorted(q_off9d_keys),
        "wq1": sorted(wq1_keys),
        "G1_raw": sorted(g1_raw_B),
        "G1_x1": sorted(g1_x1_B),
        "G4_pool": sorted(g4_pool_all),
        "union5_stream": sorted(u_keys | q_stream_keys | wq1_keys | g1_raw_B | g4_pool_all),
    }

    # Compute exact legal prefix peak scores (R_activity05, R, A, J) for ALL union-pool keys!
    all_pool_keys = sorted(
        set(pools_M["union5_stream"]) | set(pools_B["union5_stream"]) | q_off9d_keys | set(M_base_rel) | set(B_base_rel)
    )
    pool_scores: dict[str, dict[str, float]] = {"R_activity05": {}, "R": {}, "A": {}, "J": {}}
    if all_pool_keys:
        n_arr = np.asarray([k2n[k] for k in all_pool_keys], dtype=np.int64)
        a_arr = peak_a[n_arr]
        b_arr = peak_b[n_arr]
        assert np.all(np.isfinite(a_arr)) and np.all(b_arr >= 0.0), f"Nonfinite/missing final peak on {ds} S{seed}"
        ua_v = -np.log((m_val - np.searchsorted(val_A_sorted, a_arr, side="left")) / m_val)
        ub_v = -np.log((m_val - np.searchsorted(val_B_sorted, b_arr, side="left")) / m_val)
        j_v = np.sqrt(ua_v * ub_v)
        u_a_ext = ua_v + np.log1p(np.maximum(0.0, a_arr - val_A_max_all) / denom_a)
        lc_v = np.log1p(np.array([causal_r4_core.get(int(n), 0.0) for n in n_arr.tolist()], dtype=np.float64))
        la_v = np.log1p(np.array([causal_L.get(int(n), 0.0) / l_scale if has_l_scale else 0.0 for n in n_arr.tolist()], dtype=np.float64))
        r_full = u_a_ext + 0.5 * j_v + 2.0 * lc_v + 1.0 * la_v
        r_a05 = u_a_ext + 0.5 * j_v + 2.0 * lc_v + 0.5 * la_v
        for i_k, k in enumerate(all_pool_keys):
            pool_scores["A"][k] = float(a_arr[i_k])
            pool_scores["J"][k] = float(j_v[i_k])
            pool_scores["R"][k] = float(r_full[i_k])
            pool_scores["R_activity05"][k] = float(r_a05[i_k])

    # Sanity parity check vs Stage 9D offline R & R_activity05 on P U Q!
    for k in (set(pr9d["pool_scores"]["R_activity05"]) & set(pool_scores["R_activity05"])):
        assert abs(pool_scores["R_activity05"][k] - float(pr9d["pool_scores"]["R_activity05"][k])) < 1e-7
        assert abs(pool_scores["R"][k] - float(pr9d["pool_scores"]["R"][k])) < 1e-7

    # 7. Gate-loss attribution for every node in U \ M (purely unlabeled structure — NO GT!)
    u_minus_m_gates: dict[str, dict[str, Any]] = {}
    for k in sorted(u_keys - set(M_base_rel.keys())):
        pts = raw_8a_path_ts[k]
        branch_gates: dict[str, str] = {}
        for pname in sorted(pts.keys()):
            if pname == "C_orig":
                if k not in r4_pass_keys:
                    branch_gates["C_orig"] = "R4_top2"
                elif k not in coreabs_pass_keys:
                    branch_gates["C_orig"] = "coreAbs"
                else:
                    branch_gates["C_orig"] = "peer"
            elif pname == "W_gated":
                branch_gates["W_gated"] = "W_resSafe"
            elif pname == "G2_A":
                branch_gates["G2_A"] = "G_agree"
            elif pname == "D_A":
                branch_gates["D_A"] = "D_only_drop"
        # Primary first-failing gate = earliest triggered raw 8A branch (deterministic tie-break)
        first_branch = min(pts.keys(), key=lambda pn: (pts[pn], pn))
        u_minus_m_gates[k] = {
            "raw_paths": sorted(pts.keys()),
            "n_raw_paths": len(pts),
            "first_branch": first_branch,
            "primary_gate": branch_gates[first_branch],
            "branch_gates": branch_gates,
        }

    # G1 3-class membership tags (purely unlabeled!) for G1_raw(M) \ M and G1_raw(B) \ B
    def _classify_g1_node(k: str) -> str:
        if k not in all_comp_active_keys:
            return "isolated_pair"
        if k not in r4_pass_keys:
            return "unqualified_comp"
        return "qualified_not_emitted"

    g1_node_class = {
        k: _classify_g1_node(k) for k in sorted((g1_raw_M - set(M_base_rel)) | (g1_raw_B - set(B_base_rel)))
    }

    # Serialize G1 anchor sets cleanly
    g1_anchors_json = {
        bname: {
            rname: {k: sorted(aset) for k, aset in kmap.items()}
            for rname, kmap in rmap.items()
        }
        for bname, rmap in g1_anchors.items()
    }

    pred_payload = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": int(data["te_active"].size),
        "t0_ns": t0_ns,
        "tau_ev": tau_ev,
        "tau_high_a": tau_high_a,
        "r4_top2_cut": r4_top2_cut,
        "val_L_max": val_L_max,
        "window_boundary_note": "half-open [start, end) native in upstream _window_slices (width=900s exact integer ns)",
        "bases": {"M": M_base_rel, "B": B_base_rel},
        "U_stream": U_stream_rel,
        "Q_stream": Q_stream_rel,
        "rules_M": res_M,
        "rules_B": res_B,
        "pools_M": pools_M,
        "pools_B": pools_B,
        "pool_scores": pool_scores,
        "u_minus_m_gates": u_minus_m_gates,
        "g1_anchors": g1_anchors_json,
        "g1_node_class": g1_node_class,
        "comp300_settle_snap": comp300_settle_snap,
        "pred_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(PREDS_DIR / f"{ds}_S{seed}.json", pred_payload)
    del base
    return pred_payload


# ---------------------------------------------------------------------------
# Evaluation AFTER Predictions Are Persisted (Reconciles Against 9F & 9A/8A!)
# ---------------------------------------------------------------------------

def evaluate_cell(
    ds: str,
    seed: int,
    pred_payload: dict[str, Any],
    gt_bundle: dict[str, Any],
    u_ref_9a: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    t0 = perf_counter()
    gt_keys = gt_bundle["gt_keys"]
    eval_universe = gt_bundle["eval_universe"]
    scen_names = gt_bundle["scen_names"]
    scen_map = gt_bundle["scen_map"]
    scen_list = gt_bundle["scen_list"]
    t0_ns = gt_bundle["t0_ns"]
    ds_first_gt_rel = gt_bundle["ds_first_gt_ts"] - t0_ns
    scen_first_gt_rel = {sn: ts - t0_ns for sn, ts in gt_bundle["scen_first_gt_ts"].items()}
    assert eval_universe == pred_payload["eval_universe"]

    M_map = pred_payload["bases"]["M"]
    B_map = pred_payload["bases"]["B"]
    U_map = pred_payload["U_stream"]
    M_keys = set(M_map.keys())
    B_keys = set(B_map.keys())
    U_keys = set(U_map.keys())

    # 1. Exact bit-for-bit reconciliation of M, B (vs 9F) and U (vs 9A/8A)!
    ev9f = json.loads((STAGE9F_DIR / f"cache/eval/{ds}_S{seed}.json").read_text(encoding="utf-8"))["stream_eval"]
    ev_M_chk = m9d.evaluate(M_keys, M_keys, gt_keys, eval_universe, scen_list)
    ev_B_chk = m9d.evaluate(B_keys, B_keys, gt_keys, eval_universe, scen_list)
    ev_U_chk = m9d.evaluate(U_keys, M_keys, gt_keys, eval_universe, scen_list)
    ref_M = ev9f["stream_cc_prev1s_peer__plus__wq_2win"]
    ref_B = ev9f["B"]
    ref_U = u_ref_9a[(ds, seed)]
    assert (ev_M_chk["tp"], ev_M_chk["fp"], ev_M_chk["scenes"]) == (int(ref_M["tp"]), int(ref_M["fp"]), int(ref_M["scenes"]))
    assert (ev_B_chk["tp"], ev_B_chk["fp"], ev_B_chk["scenes"]) == (int(ref_B["tp"]), int(ref_B["fp"]), int(ref_B["scenes"]))
    assert (ev_U_chk["tp"], ev_U_chk["fp"], ev_U_chk["scenes"]) == (ref_U["tp"], ref_U["fp"], ref_U["scenes"]), (
        f"U mismatch vs 9A/8A on {ds} S{seed}: {ev_U_chk} vs {ref_U}"
    )

    u_vs_m_diff = m.diff(U_keys, M_keys, gt_keys)
    u_vs_b_diff = m.diff(U_keys, B_keys, gt_keys)

    # 2. Evaluate all rules on BOTH bases M and B (with paired latency & ΔTP/ΔFP/ΔMCC vs base!)
    def _eval_rule_map(em_d: dict[str, int], base_keys: set[str], base_scen_d: dict[str, float | None] | None, base_mcc: float | None) -> dict[str, Any]:
        sel = set(em_d.keys())
        ev = m9d.evaluate(sel, base_keys, gt_keys, eval_universe, scen_list)
        tp, fp = int(ev["tp"]), int(ev["fp"])
        base_tp = len(base_keys & gt_keys)
        base_fp = len(base_keys - gt_keys)
        dtp = tp - base_tp
        dfp = fp - base_fp
        inc_prec = (dtp / (dtp + dfp)) if (dtp + dfp) > 0 else 0.0
        tp_k = sel & gt_keys
        v_ts = [int(em_d[k]) for k in tp_k if int(em_d[k]) >= 0]
        ft = min(v_ts) if v_ts else None
        per_sc: dict[str, float | None] = {}
        for sn in scen_names:
            sk_hit = tp_k & scen_map[sn]
            ts_l = [int(em_d[k]) for k in sk_hit if int(em_d[k]) >= 0]
            per_sc[sn] = round((min(ts_l) - scen_first_gt_rel[sn]) / 1e9, 3) if ts_l else None
        out_r = {
            **ev,
            "scenes_total": len(scen_list),
            "dtp": dtp,
            "dfp": dfp,
            "inc_precision": round(inc_prec, 6),
            "hit_any_gt": int(tp > 0),
            "first_hit_delay_sec": round((ft - ds_first_gt_rel) / 1e9, 3) if ft is not None else None,
            "per_scen_delay_sec": per_sc,
            "mcc_diff_vs_base": round(float(ev["mcc"]) - base_mcc, 6) if base_mcc is not None else 0.0,
        }
        if base_scen_d is not None:
            diffs, lost_s, gain_s = [], [], []
            for sn in scen_names:
                bd, cd = base_scen_d[sn], per_sc[sn]
                if bd is not None and cd is not None:
                    diffs.append(round(cd - bd, 3))
                elif bd is not None and cd is None:
                    lost_s.append(sn)
                elif bd is None and cd is not None:
                    gain_s.append(sn)
            out_r["n_common_scenes"] = len(diffs)
            out_r["paired_delay_diffs"] = diffs
            out_r["paired_delay_mean"] = round(float(np.mean(diffs)), 3) if diffs else None
            out_r["paired_delay_med"] = round(float(np.median(diffs)), 3) if diffs else None
            out_r["paired_delay_max"] = round(float(np.max(diffs)), 3) if diffs else None
            out_r["scenes_lost"] = lost_s
            out_r["scenes_gained"] = gain_s
        else:
            out_r["n_common_scenes"] = sum(1 for v in per_sc.values() if v is not None)
            out_r["paired_delay_diffs"] = [0.0] * out_r["n_common_scenes"]
            out_r["paired_delay_mean"] = 0.0 if out_r["n_common_scenes"] else None
            out_r["paired_delay_med"] = 0.0 if out_r["n_common_scenes"] else None
            out_r["paired_delay_max"] = 0.0 if out_r["n_common_scenes"] else None
            out_r["scenes_lost"] = []
            out_r["scenes_gained"] = []
        return out_r

    eval_by_base: dict[str, dict[str, Any]] = {}
    for bname, bmap, bkeys, rdict in (
        ("M", M_map, M_keys, pred_payload["rules_M"]),
        ("B", B_map, B_keys, pred_payload["rules_B"]),
    ):
        base_ev = _eval_rule_map(bmap, bkeys, None, None)
        b_sd = base_ev["per_scen_delay_sec"]
        b_mcc = float(base_ev["mcc"])
        res_ev = {"BASE": base_ev}
        for rname, em_d in rdict.items():
            res_ev[rname] = _eval_rule_map(em_d, bkeys, b_sd, b_mcc)
        eval_by_base[bname] = res_ev

    # 3. G1 diagnostics: FP-anchor-induced FP stats & 3-class candidate breakdown
    g1_anchor_audit: dict[str, dict[str, Any]] = {"M": {}, "B": {}}
    for bname, bkeys in (("M", M_keys), ("B", B_keys)):
        for rname, kmap in pred_payload["g1_anchors"][bname].items():
            fp_from_fp_anc = fp_from_tp_anc = fp_from_mix_anc = 0
            tp_from_fp_anc = tp_from_tp_anc = tp_from_mix_anc = 0
            for k, ancs in kmap.items():
                if k in bkeys:
                    continue
                has_tp_a = any(a in gt_keys for a in ancs)
                has_fp_a = any(a not in gt_keys for a in ancs)
                if k in gt_keys:
                    if has_tp_a and has_fp_a:
                        tp_from_mix_anc += 1
                    elif has_tp_a:
                        tp_from_tp_anc += 1
                    else:
                        tp_from_fp_anc += 1
                else:
                    if has_tp_a and has_fp_a:
                        fp_from_mix_anc += 1
                    elif has_tp_a:
                        fp_from_tp_anc += 1
                    else:
                        fp_from_fp_anc += 1
            g1_anchor_audit[bname][rname] = {
                "tp_from_tp_anchor": tp_from_tp_anc,
                "tp_from_fp_anchor": tp_from_fp_anc,
                "tp_from_mixed_anchor": tp_from_mix_anc,
                "fp_from_fp_anchor": fp_from_fp_anc,
                "fp_from_tp_anchor": fp_from_tp_anc,
                "fp_from_mixed_anchor": fp_from_mix_anc,
            }

    g1_class_audit: dict[str, dict[str, dict[str, int]]] = {"M": {}, "B": {}}
    g1_cls_map = pred_payload["g1_node_class"]
    for bname, bkeys, pools_b in (("M", M_keys, pred_payload["pools_M"]), ("B", B_keys, pred_payload["pools_B"])):
        for pname in ("G1_raw", "G1_x1"):
            added = set(pools_b[pname]) - bkeys
            cls_cnt = {
                c: {"tp": 0, "fp": 0}
                for c in ("isolated_pair", "unqualified_comp", "qualified_not_emitted")
            }
            for k in added:
                c = g1_cls_map[k]
                if k in gt_keys:
                    cls_cnt[c]["tp"] += 1
                else:
                    cls_cnt[c]["fp"] += 1
            g1_class_audit[bname][pname] = cls_cnt

    # 4. Gate-loss breakdown of U \ M (primary first failing gate + per-gate branch count + multi-path)
    gate_names = ("R4_top2", "coreAbs", "W_resSafe", "G_agree", "peer", "D_only_drop")
    gate_primary = {g: {"tp": 0, "fp": 0} for g in gate_names}
    gate_any_branch = {g: {"tp": 0, "fp": 0} for g in gate_names}
    raw_branch_counts = {b: {"tp": 0, "fp": 0} for b in ("C_orig", "D_A", "W_gated", "G2_A")}
    n_multi_path_um = {"tp": 0, "fp": 0}
    for k, info in pred_payload["u_minus_m_gates"].items():
        lbl = "tp" if k in gt_keys else "fp"
        gate_primary[info["primary_gate"]][lbl] += 1
        for g in set(info["branch_gates"].values()):
            gate_any_branch[g][lbl] += 1
        for b in info["raw_paths"]:
            raw_branch_counts[b][lbl] += 1
        if info["n_raw_paths"] >= 2:
            n_multi_path_um[lbl] += 1

    # 5. Pool differential audit relative to M and B (incl. unique TP among the 5 streaming pools!)
    pool_diff_audit: dict[str, dict[str, Any]] = {"M": {}, "B": {}}
    stream5_names = ("U", "Q_stream", "wq1", "G1_raw", "G4_pool")
    for bname, bkeys, pools_b in (("M", M_keys, pred_payload["pools_M"]), ("B", B_keys, pred_payload["pools_B"])):
        base_scen_hits = {sn for sn in scen_names if not (bkeys & gt_keys).isdisjoint(scen_map[sn])}
        inc_sets_5 = {pn: set(pools_b[pn]) - bkeys for pn in stream5_names}
        for pn, plist in pools_b.items():
            pset = set(plist)
            inc = pset - bkeys
            inc_tp_s = inc & gt_keys
            inc_fp_s = inc - gt_keys
            dtp, dfp = len(inc_tp_s), len(inc_fp_s)
            new_scenes = sorted(sn for sn in scen_names if sn not in base_scen_hits and not inc_tp_s.isdisjoint(scen_map[sn]))
            uniq_tp = None
            if pn in stream5_names:
                others_tp = set().union(*(inc_sets_5[o] & gt_keys for o in stream5_names if o != pn))
                uniq_tp = len(inc_tp_s - others_tp)
            pool_diff_audit[bname][pn] = {
                "pool_size": len(pset),
                "inc_total": len(inc),
                "inc_tp": dtp,
                "inc_fp": dfp,
                "inc_precision": round(dtp / (dtp + dfp), 6) if (dtp + dfp) > 0 else 0.0,
                "uniq_tp_among5": uniq_tp,
                "new_scenes": new_scenes,
                "n_new_scenes": len(new_scenes),
            }

    # 6. THEIA_E5 S2 component 300 4-GT-node detailed audit!
    comp300_audit: dict[str, Any] | None = None
    if ds == "THEIA_E5" and seed == 2 and pred_payload.get("comp300_settle_snap"):
        snap = pred_payload["comp300_settle_snap"]
        nodes_det = []
        for k, nd in snap["nodes_at_settle"].items():
            row_n = {
                **nd,
                "key": k,
                "is_gt": k in gt_keys,
                "in_M": k in M_keys,
                "in_B": k in B_keys,
                "in_U": k in U_keys,
                "A_final": round(pred_payload["pool_scores"]["A"][k], 6),
                "J_final": round(pred_payload["pool_scores"]["J"][k], 6),
                "R_activity05_final": round(pred_payload["pool_scores"]["R_activity05"][k], 6),
                "first_emit_M_sec": {},
                "first_emit_B_sec": {},
            }
            for rn in ("G4_pool", "G4_node", "G4_pair", "G4_mean", "combo14", "combo14_pair", "combo1234", "combo1234_pair"):
                tm = pred_payload["rules_M"][rn].get(k)
                tb = pred_payload["rules_B"][rn].get(k)
                row_n["first_emit_M_sec"][rn] = round(tm / 1e9, 3) if tm is not None else None
                row_n["first_emit_B_sec"][rn] = round(tb / 1e9, 3) if tb is not None else None
            nodes_det.append(row_n)
        comp300_audit = {
            "comp_id": 300,
            "R3": snap["R3"],
            "R4": snap["R4"],
            "cut": snap["cut"],
            "settle_t_rel_sec": snap["settle_t_rel_sec"],
            "ds_first_gt_rel_sec": round(ds_first_gt_rel / 1e9, 3),
            "nodes": nodes_det,
        }

    eval_out = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "n_gt_active": gt_bundle["n_gt_active"],
        "n_scenarios_total": len(scen_list),
        "reconcile": {
            "M": {"tp": ev_M_chk["tp"], "fp": ev_M_chk["fp"], "scenes": ev_M_chk["scenes"], "mcc": round(ev_M_chk["mcc"], 6)},
            "B": {"tp": ev_B_chk["tp"], "fp": ev_B_chk["fp"], "scenes": ev_B_chk["scenes"], "mcc": round(ev_B_chk["mcc"], 6)},
            "U": {"tp": ev_U_chk["tp"], "fp": ev_U_chk["fp"], "scenes": ev_U_chk["scenes"], "mcc": round(ev_U_chk["mcc"], 6)},
            "diff_U_M": u_vs_m_diff,
            "diff_U_B": u_vs_b_diff,
        },
        "eval_by_base": eval_by_base,
        "g1_anchor_audit": g1_anchor_audit,
        "g1_class_audit": g1_class_audit,
        "gate_loss": {
            "u_minus_m_total_tp": u_vs_m_diff["left_only"][0],
            "u_minus_m_total_fp": u_vs_m_diff["left_only"][1],
            "m_minus_u_total_tp": u_vs_m_diff["right_only"][0],
            "m_minus_u_total_fp": u_vs_m_diff["right_only"][1],
            "primary_gate": gate_primary,
            "any_branch_gate": gate_any_branch,
            "raw_branch_counts": raw_branch_counts,
            "multi_path_um": n_multi_path_um,
        },
        "pool_diff_audit": pool_diff_audit,
        "comp300_audit": comp300_audit,
        "pred_elapsed_sec": pred_payload["pred_elapsed_sec"],
        "eval_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(EVAL_DIR / f"{ds}_S{seed}.json", eval_out)
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser(description="MSTC Stage 9G v1 pure-CPU single-process engine")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    t_global = perf_counter()
    m.selftest()
    print(f"[9G INIT] pid={os.getpid()} cwd={THIS_DIR} rss={peak_rss_mib():.1f}MiB", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    u_ref_9a = _load_9a_stream_U_ref()
    import report_9g  # local deliverables compiler

    audit: dict[str, Any] = {
        "pid": os.getpid(),
        "cmd": " ".join(sys.argv),
        "pilot_sec": None,
        "total_sec": None,
        "peak_rss_mib": peak_rss_mib(),
        "cells_done": 0,
    }
    _atomic_write_json(RUNTIME_AUDIT, audit)

    eval_cells: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in PRIORITY_DS_ORDER:
        s_order = DS_SEED_ORDER.get(ds, SEEDS)
        missing = [
            s for s in s_order
            if args.no_resume
            or not (PREDS_DIR / f"{ds}_S{s}.json").exists()
            or not (EVAL_DIR / f"{ds}_S{s}.json").exists()
        ]
        if not missing:
            for s in s_order:
                eval_cells[(ds, s)] = json.loads((EVAL_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
            print(f"[9G RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
        else:
            data = r9d.load_dataset_unlabeled(ds, need_win_B=True)
            gt_bundle = None  # Strictly lazy: never read test GT before predictions are persisted!
            for s in s_order:
                pp = PREDS_DIR / f"{ds}_S{s}.json"
                ep = EVAL_DIR / f"{ds}_S{s}.json"
                if pp.exists() and ep.exists() and not args.no_resume:
                    eval_cells[(ds, s)] = json.loads(ep.read_text(encoding="utf-8"))
                    continue
                if pp.exists() and not args.no_resume:
                    pred_payload = json.loads(pp.read_text(encoding="utf-8"))
                else:
                    pred_payload = compute_cell_streaming_preds(ds, s, data)
                if gt_bundle is None:
                    gt_bundle = _load_gt_bundle(ds, manifest, data)
                ev_out = evaluate_cell(ds, s, pred_payload, gt_bundle, u_ref_9a)
                eval_cells[(ds, s)] = ev_out
                em = ev_out["eval_by_base"]["M"]
                print(
                    f"[9G CELL] {ds:14s} S{s} ({ev_out['pred_elapsed_sec']:.2f}s+{ev_out['eval_elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
                    f"M={em['BASE']['tp']}/{em['BASE']['fp']} U={ev_out['reconcile']['U']['tp']}/{ev_out['reconcile']['U']['fp']} | "
                    f"G1x1J=+{em['G1_both_x1_J']['dtp']}/+{em['G1_both_x1_J']['dfp']} | "
                    f"G2mJ=+{em['G2_multi_J']['dtp']}/+{em['G2_multi_J']['dfp']} | "
                    f"G3Ja=+{em['G3_Ja']['dtp']}/+{em['G3_Ja']['dfp']} | "
                    f"G4p=+{em['G4_pair']['dtp']}/+{em['G4_pair']['dfp']} | "
                    f"c1234p={em['combo1234_pair']['tp']}/{em['combo1234_pair']['fp']}({em['combo1234_pair']['mcc']:.4f})",
                    flush=True,
                )
                if ds == "THEIA_E5" and s == 2 and ev_out.get("comp300_audit"):
                    c300 = ev_out["comp300_audit"]
                    print(
                        f"  [THEIA_E5 S2 COMP 300] R3={c300['R3']:.4f} R4={c300['R4']:.4f} cut={c300['cut']:.4f} "
                        f"settle={c300['settle_t_rel_sec']}s | "
                        + "; ".join(
                            f"nid={n['nid']}(gt={n['is_gt']},J={n['J_final']:.2f},G4p={n['first_emit_M_sec']['G4_pair']})"
                            for n in c300["nodes"]
                        ),
                        flush=True,
                    )
                gc.collect()
            del data, gt_bundle
            gc.collect()

        audit["cells_done"] = len(eval_cells)
        audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
        # Early pilot brief immediately after THEIA_E5 (incl. S2) + THEIA_E3 + CLEARSCOPE_E5!
        if ds == "CLEARSCOPE_E5":
            audit["pilot_sec"] = round(perf_counter() - t_global, 3)
            _atomic_write_json(RUNTIME_AUDIT, audit)
            report_9g.compile_all_deliverables(phase_tag="PILOT_THEIA_E5_THEIA_E3_CS_E5_15CELLS")
            print(
                f"[9G PILOT BRIEF COMPILED] {len(eval_cells)}/30 cells done in {audit['pilot_sec']:.2f}s; continuing to 30/30...",
                flush=True,
            )

    # Hard 30-cell global reconciliation asserts on M, B, U, and diff(U, M)!
    m_tp = sum(eval_cells[(ds, s)]["reconcile"]["M"]["tp"] for ds in ALL_DATASETS for s in SEEDS)
    m_fp = sum(eval_cells[(ds, s)]["reconcile"]["M"]["fp"] for ds in ALL_DATASETS for s in SEEDS)
    m_sc = sum(eval_cells[(ds, s)]["reconcile"]["M"]["scenes"] for ds in ALL_DATASETS for s in SEEDS)
    m_mcc = float(np.mean([np.mean([eval_cells[(ds, s)]["eval_by_base"]["M"]["BASE"]["mcc"] for ds in ALL_DATASETS]) for s in SEEDS]))

    b_tp = sum(eval_cells[(ds, s)]["reconcile"]["B"]["tp"] for ds in ALL_DATASETS for s in SEEDS)
    b_fp = sum(eval_cells[(ds, s)]["reconcile"]["B"]["fp"] for ds in ALL_DATASETS for s in SEEDS)
    b_sc = sum(eval_cells[(ds, s)]["reconcile"]["B"]["scenes"] for ds in ALL_DATASETS for s in SEEDS)
    b_mcc = float(np.mean([np.mean([eval_cells[(ds, s)]["eval_by_base"]["B"]["BASE"]["mcc"] for ds in ALL_DATASETS]) for s in SEEDS]))
    b_wfp = max(eval_cells[(ds, s)]["reconcile"]["B"]["fp"] for ds in ALL_DATASETS for s in SEEDS)

    u_tp = sum(eval_cells[(ds, s)]["reconcile"]["U"]["tp"] for ds in ALL_DATASETS for s in SEEDS)
    u_fp = sum(eval_cells[(ds, s)]["reconcile"]["U"]["fp"] for ds in ALL_DATASETS for s in SEEDS)
    u_sc = sum(eval_cells[(ds, s)]["reconcile"]["U"]["scenes"] for ds in ALL_DATASETS for s in SEEDS)

    assert (m_tp, m_fp, m_sc) == (246, 800, 53) and abs(m_mcc - 0.155496) < 1e-5, f"M mismatch: {(m_tp, m_fp, m_sc, m_mcc)}"
    assert (b_tp, b_fp, b_sc, b_wfp) == (203, 506, 53, 33) and abs(b_mcc - 0.150197) < 1e-5, f"B mismatch: {(b_tp, b_fp, b_sc, b_wfp, b_mcc)}"
    assert (u_tp, u_fp, u_sc) == (321, 2473, 54), f"U mismatch: {(u_tp, u_fp, u_sc)}"
    print(
        f"[9G 30-CELL RECONCILED BIT-EXACT!] M={m_tp}/{m_fp}(sc={m_sc}/60,MCC={m_mcc:.6f}) | "
        f"B={b_tp}/{b_fp}(sc={b_sc}/60,MCC={b_mcc:.6f},worstFP={b_wfp}) | U={u_tp}/{u_fp}(sc={u_sc}/60) | "
        f"U-M net=+{u_tp-m_tp}/+{u_fp-m_fp}",
        flush=True,
    )

    audit["total_sec"] = round(perf_counter() - t_global, 3)
    audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
    audit["cells_done"] = len(eval_cells)
    _atomic_write_json(RUNTIME_AUDIT, audit)
    report_9g.compile_all_deliverables(phase_tag="ALL_COMPLETE_9G_V1_30CELLS")
    print(f"\n[STAGE 9G v1 ALL DONE] total_sec={audit['total_sec']:.2f}s peak_rss={audit['peak_rss_mib']:.1f}MiB", flush=True)


if __name__ == "__main__":
    main()
