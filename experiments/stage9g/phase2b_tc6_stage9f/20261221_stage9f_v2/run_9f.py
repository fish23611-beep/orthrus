#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9F v2 Pure-CPU Single-Process Streaming & Oracle Engine.

Strictly read-only on Stage 9E/9D/9A/9B/9C/7/6B/6C/P3 caches; NEVER touches GPU or running Stage 9B jobs.
Does NOT retrain, does NOT repeat 125-fold block CV, does NOT recompute old ADP/AP (reuses 9D R_activity05).
Imports `mstc_9f_v2 as m` and runs a single 900s closed-window causal pass per cell:
  - Priority datasets first: CADETS_E5 (5 seeds) & THEIA_E3 (5 seeds) -> compiles pilot brief immediately,
    then automatically continues through remaining 4 datasets (all 6 datasets x 5 seeds = 30 cells, resumable).
  - Exact reconciliation of base `B = W U G U wq_2win` (retaining D state without emitting D-only),
    `B U C`, `stream_P_closed` (243/733), `stream_cc_prev1s_peer` (240/684),
    `stream_cc_prev1s_peer__plus__wq_2win` (246/800, 53/60, MCC 0.155496), and
    `stream_cc_prev1s_repeat__plus__wq_2win` (203/507, 53/60, MCC 0.150147), plus exact node-by-node
    symmetric difference & first-emit timestamp comparison between B and repeat+wq_2win.
  - Feeds each settled/updated 9E C/coreAbs component separately into `m.Replay(tau_high_A, val_peaks)`
    with `rows = {canonical_key: (a_v, A_causal, R_activity05_causal, peer_ok)}`.
  - Persists all predictions & Replay peaks to `cache/preds/<DS>_S<seed>.json` BEFORE reading test GT.
  - Evaluates all rules, `top_overflow`, pure-benign peak-node coverage by B vs net new FP, paired delays,
    and paired MCC diffs vs 0.155496; saves `cache/eval/<DS>_S<seed>.json`.
"""
from __future__ import annotations

import argparse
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

import mstc_9f_v2 as m  # noqa: E402
import mstc_9e_v2 as m9e  # noqa: E402
import mstc_9d_v3 as m9d  # noqa: E402
import run_9d as r9d  # noqa: E402
from run_stage9a import extract_component_node_peaks, run_w_residual_stream  # noqa: E402
from stage6b_core import W_TICKS  # noqa: E402
from stage8a_core import _advance_split_windows_causal, _eval_lut_score, merge_emit_dicts  # noqa: E402
from stage9b_eval_and_adp import NODE_TYPE_ID_TO_NAME, load_dataset_truth  # noqa: E402

CACHE_DIR = THIS_DIR / "cache"
PREDS_DIR = CACHE_DIR / "preds"
EVAL_DIR = CACHE_DIR / "eval"
RUNTIME_AUDIT = CACHE_DIR / "runtime_audit.json"

# Redirect Stage 9D's internal write target into Stage 9F cache so Stage 9D stays 100% read-only!
r9d.PREDS_P1_DIR = CACHE_DIR / "_tmp_9d_preds_p1"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
PRIORITY_DS_ORDER = ("CADETS_E5", "THEIA_E3", "THEIA_E5", "CADETS_E3", "CLEARSCOPE_E3", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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
    }


def _extract_val_order_stats(
    ds: str,
    seed: int,
    data: dict[str, Any],
    base: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Extract benign VAL order-statistic peaks from Stage 9A original strong components
    (`g2_val_sgs`, BEFORE Stage 9A's final qualification filter R3>t_floor / R4>r4_top2 / coreAbs).
    Takes per-canonical-key peak of (a_v, A, R_activity05) over active endpoints in VAL components.
    Also computes supplementary diagnostic peaks over all VAL candidate-edge active endpoints
    (`val_self_set`, zero fallback) for transparent reporting in `val_threshold30.csv`.
    """
    tau_ev_source = str(cfg["tau_ev_source"])
    if tau_ev_source == "E0":
        rdir = P3_ROOT / "runs" / ds / f"seed_{seed}"
        cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
        g2_val_sgs = cal_mf["calibration"]["val_subgraphs"]
    else:
        cp = (
            S6B_ROOT / "cache_egap" / f"{ds}_seed{seed}.json"
            if tau_ev_source == "G1"
            else S6C_ROOT / "cache_g2" / f"{ds}_seed{seed}.json"
        )
        g2_val_sgs = json.loads(cp.read_text(encoding="utf-8"))["val_subgraphs"]

    tau_ev = float(base["tau_ev_g2"])
    q_val = min(float(np.quantile(base["val_b"], 0.99)), tau_ev)
    r4_top2_cut = float(base["r4_top2_cut"])
    val_L_max = base["val_L_max"]
    val_A_sorted = base["val_A_sorted"]
    val_B_sorted = data["val_B_sorted"]
    val_A_max_all = float(base["val_A_max_all"])
    val_A = base["val_A"]
    val_B = data["val_B"]
    val_active = data["val_active"]
    val_nid_to_pos = {int(n): i for i, n in enumerate(val_active.tolist())}
    n2k = data["nid_to_key"]

    val_comp_recs = extract_component_node_peaks(
        g2_val_sgs, data["val_src"], data["val_dst"], data["val_t"],
        base["val_sc32"], data["gamma_lut"], tau_ev,
    )
    assert len(val_comp_recs) == int(cfg["n_val_comp"]), (
        f"val_comp_recs mismatch {ds} S{seed}: {len(val_comp_recs)} vs {cfg['n_val_comp']}"
    )

    # Weak residual L(v) on VAL (exact parity with run_9d.py!)
    val_pf_idx = np.flatnonzero(base["val_b"] > q_val)
    val_res_stream = run_w_residual_stream(
        ev_indices=val_pf_idx,
        src=data["val_src"][val_pf_idx], dst=data["val_dst"][val_pf_idx],
        t_ns=data["val_t"][val_pf_idx],
        b_e=base["val_b"][val_pf_idx], a_u=base["val_au"][val_pf_idx], a_v=base["val_av"][val_pf_idx],
        node_tids=data["node_tids"], q_val=q_val,
    )
    val_residual = val_res_stream["entity_L_peak"]
    chk_lmax = max(val_residual.values(), default=None)
    if val_L_max is None:
        assert chk_lmax is None
    else:
        assert chk_lmax is not None and abs(chk_lmax - float(val_L_max)) < 1e-8

    m_val = float(val_A_sorted.size + 1)
    denom_r4 = max(r4_top2_cut, 1e-6)
    denom_a = max(tau_ev, 1e-6)
    has_l_scale = (val_L_max is not None and float(val_L_max) > 1e-9)
    l_scale = float(val_L_max) if has_l_scale else 1.0

    # Accumulate comp_R4_core_ratio & per-key a_v peak across all VAL original strong components
    val_comp_a_by_key: dict[str, float] = {}
    val_comp_A_by_key: dict[str, float] = {}
    val_comp_cr_by_nid: dict[int, float] = {}
    val_comp_nids: set[int] = set()
    for rec in val_comp_recs:
        d_map = rec["d"]
        if not d_map:
            continue
        pk_g = max(d_map.values())
        r4_v = float(rec["R4"])
        for nid, dv in d_map.items():
            nid_i = int(nid)
            val_comp_nids.add(nid_i)
            k = n2k[nid_i]
            dv_f = float(dv)
            if dv_f > val_comp_a_by_key.get(k, -math.inf):
                val_comp_a_by_key[k] = dv_f
            cr = (r4_v / denom_r4) * (dv_f / pk_g if pk_g > 0 else 1.0)
            if cr > val_comp_cr_by_nid.get(nid_i, 0.0):
                val_comp_cr_by_nid[nid_i] = cr

    def _val_node_A_and_R(nid_i: int) -> tuple[float, float]:
        pos = val_nid_to_pos[nid_i]
        a_full = float(val_A[pos])
        b_full = float(val_B[pos])
        ua = -math.log((m_val - int(np.searchsorted(val_A_sorted, a_full, side="left"))) / m_val)
        ub = -math.log((m_val - int(np.searchsorted(val_B_sorted, b_full, side="left"))) / m_val)
        j_v = math.sqrt(ua * ub)
        u_a_ext = ua + math.log1p(max(0.0, a_full - val_A_max_all) / denom_a)
        lc = math.log1p(val_comp_cr_by_nid.get(nid_i, 0.0))
        la = math.log1p(float(val_residual.get(nid_i, 0.0)) / l_scale if has_l_scale else 0.0)
        r_v = u_a_ext + 0.5 * j_v + 2.0 * lc + 0.5 * la
        return a_full, r_v

    val_comp_R_by_key: dict[str, float] = {}
    for nid_i in sorted(val_comp_nids):
        k = n2k[nid_i]
        a_full, r_v = _val_node_A_and_R(nid_i)
        if a_full > val_comp_A_by_key.get(k, -math.inf):
            val_comp_A_by_key[k] = a_full
        if r_v > val_comp_R_by_key.get(k, -math.inf):
            val_comp_R_by_key[k] = r_v

    val_peaks = {
        "a": sorted(val_comp_a_by_key.values(), reverse=True),
        "A": sorted(val_comp_A_by_key.values(), reverse=True),
        "R": sorted(val_comp_R_by_key.values(), reverse=True),
    }

    # Supplementary diagnostic ONLY: all VAL candidate-edge active endpoints (b>tau_ev & a_self>tau_ev)
    val_cand_mask = (base["val_b"] > tau_ev) & (np.maximum(base["val_au"], base["val_av"]) > tau_ev)
    vc_idx = np.flatnonzero(val_cand_mask)
    cand_a_by_key: dict[str, float] = {}
    cand_nids: set[int] = set()
    for idx in vc_idx.tolist():
        u = int(data["val_src"][idx])
        v = int(data["val_dst"][idx])
        au = float(base["val_au"][idx])
        av = float(base["val_av"][idx])
        if au > tau_ev:
            cand_nids.add(u)
            ku = n2k[u]
            if au > cand_a_by_key.get(ku, -math.inf):
                cand_a_by_key[ku] = au
        if av > tau_ev:
            cand_nids.add(v)
            kv = n2k[v]
            if av > cand_a_by_key.get(kv, -math.inf):
                cand_a_by_key[kv] = av
    cand_A_by_key: dict[str, float] = {}
    cand_R_by_key: dict[str, float] = {}
    for nid_i in sorted(cand_nids):
        k = n2k[nid_i]
        a_full, r_v = _val_node_A_and_R(nid_i)
        if a_full > cand_A_by_key.get(k, -math.inf):
            cand_A_by_key[k] = a_full
        if r_v > cand_R_by_key.get(k, -math.inf):
            cand_R_by_key[k] = r_v
    cand_peaks = {
        "a": sorted(cand_a_by_key.values(), reverse=True),
        "A": sorted(cand_A_by_key.values(), reverse=True),
        "R": sorted(cand_R_by_key.values(), reverse=True),
    }

    cuts_primary = {
        f"{s}_val{k}": m.ordered(val_peaks[s], k)
        for s in ("a", "A", "R") for k in (1, 2, 5)
    }
    cuts_cand_diag = {
        f"{s}_val{k}": m.ordered(cand_peaks[s], k)
        for s in ("a", "A", "R") for k in (1, 2, 5)
    }
    return {
        "n_val_comp": len(val_comp_recs),
        "n_val_nodes": len(val_comp_a_by_key),
        "val_peaks": val_peaks,
        "cuts_primary": cuts_primary,
        "n_val_cand_nodes": len(cand_a_by_key),
        "cuts_cand_diag": cuts_cand_diag,
    }


# ---------------------------------------------------------------------------
# Single-Pass 900s Closed-Window Causal Replay (Zero GT! Persists BEFORE Eval)
# ---------------------------------------------------------------------------

def compute_cell_streaming_preds(
    ds: str,
    seed: int,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Single-pass 900s closed-window causal replay for one (ds, seed) cell.
    Takes ZERO ground truth and atomically persists all predictions & Replay peaks to disk.
    """
    t0 = perf_counter()
    base = r9d.compute_cell_unlabeled_base(ds, seed, data, keep_val_arrays=True)
    pr9d = json.loads((STAGE9D_DIR / f"cache/preds_p1/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    cell9e = json.loads((STAGE9E_DIR / f"cache/cells/{ds}_S{seed}.json").read_text(encoding="utf-8"))
    cfg = pr9d["configs"]

    # Sanity parity vs Stage 9D frozen payload
    assert base["pred_payload"]["policies"]["P"] == pr9d["policies"]["P"]

    te_src, te_dst, te_t = data["te_src"], data["te_dst"], data["te_t"]
    n2k = data["nid_to_key"]
    k2n = {n2k[int(n)]: int(n) for n in data["te_active"].tolist()}
    nt = data["node_types"]
    tids = data["node_tids"]
    gamma = data["gamma_lut"]
    t0_ns = int(te_t[0])

    # 1. VAL order statistics (9A original strong components before final qualification filter)
    val_info = _extract_val_order_stats(ds, seed, data, base, cfg)

    # 2. Full-VAL streaming calibration (exact match to Stage 9A/9D/9E)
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
    q_val = float(cfg["q_val_g2"])
    tau_high_a = float(base["tau_high_a"])
    t_floor_tau = float(cfg["t_floor_tau"])
    r4_top2_cut = float(base["r4_top2_cut"])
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

    # 3. Prepare ALL test components (for causal R_activity05 `log_core`) & passing 9E C/coreAbs components
    comp_all_timed = sorted(
        [rec for rec in base["test_comp_recs_all"] if int(rec["settle_ts"]) >= 0],
        key=lambda r: (int(r["settle_ts"]), int(r["comp_id"])),
    )
    comp_all_eof = [rec for rec in base["test_comp_recs_all"] if int(rec["settle_ts"]) < 0]

    rec_by_cid = {int(rec["comp_id"]): rec for rec in base["test_comp_recs_all"]}
    pass_comps: list[dict[str, Any]] = []
    for cm in cell9e["comp_meta"]:
        cid = int(cm["comp_id"])
        rec = rec_by_cid[cid]
        assert rec["R3"] > t_floor_tau and rec["R4"] > r4_top2_cut
        emit_a_map = {n2k[int(v)]: float(val) for v, val in rec["d"].items() if float(val) > abs_core_floor}
        mem_keys = {n2k[int(v)] for v in rec["d"].keys()}
        assert set(emit_a_map.keys()) == set(cm["emit_keys"]), f"emit_keys mismatch {ds} S{seed} cid={cid}"
        assert mem_keys == set(cm["member_keys"]), f"member_keys mismatch {ds} S{seed} cid={cid}"
        pass_comps.append({
            "comp_id": cid,
            "start_ts": int(cm["start_ts"]),
            "end_ts": int(cm["end_ts"]),
            "settle_ts": int(cm["settle_ts"]),
            "w_start": int(cm["w_start"]),
            "emit_a_map": emit_a_map,
            "emit_keys": set(emit_a_map.keys()),
            "member_keys": mem_keys,
            "templates": cm["templates"],
        })
    comp_pass_timed = sorted(
        [c for c in pass_comps if c["settle_ts"] >= 0],
        key=lambda r: (r["settle_ts"], r["comp_id"]),
    )
    comp_pass_eof = [c for c in pass_comps if c["settle_ts"] < 0]

    # Flatten monotonic causal L peak updates sorted by timestamp (O(1) causal advance!)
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
    c_items = sorted([(n, ts) for n, ts in base["C_p_ts"].items() if ts >= 0], key=lambda kv: (kv[1], kv[0]))
    c_eof_nodes = [n for n, ts in base["C_p_ts"].items() if ts < 0]
    res_safe_first_ts = base["te_res_stream"]["res_safe_first_ts"]

    s_ptr = h_ptr = w_ptr = d_ptr = c_ptr = ca_ptr = cp_ptr = l_ptr = 0
    n_s, n_h, n_w, n_d, n_c = len(s_items), len(h_items), len(w_items), len(d_items), len(c_items)
    n_ca, n_cp, n_lu = len(comp_all_timed), len(comp_pass_timed), len(l_updates)

    peak_a = np.full(data["num_nodes"], -np.inf, dtype=np.float64)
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
    emit_g2_tail_agree: dict[int, int] = {}

    c_pref_k: set[str] = set()
    d_pref_k: set[str] = set()
    w_res_pref_k: set[str] = set()
    g_pref_k: set[str] = set()
    settled_comps_9e: list[tuple[set[str], set[str], dict[str, int]]] = []
    active_pass_comps: list[dict[str, Any]] = []
    prev_rows_by_cid: dict[int, dict[str, tuple[float, float, float, bool]]] = {}
    comp_peak_trace: dict[int, dict[str, Any]] = {}  # cid -> final snapshot info for pure-benign audit

    strong_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    wq_2t2p_wids_by_nid: dict[int, set[int]] = defaultdict(set)
    repeat_prev1_s_k: set[str] = set()
    wq_2win_subj_emits: dict[str, int] = {}

    # Irreversible first-emit dicts for baselines & pure base B = W U G U wq_2win
    base_times: dict[str, int] = {}
    emits_9e: dict[str, dict[str, int]] = {
        "stream_P_closed": {},
        "stream_cc_prev1s_peer": {},
        "stream_cc_prev1s_peer__plus__wq_2win": {},
        "stream_cc_prev1s_repeat__plus__wq_2win": {},
    }

    # Instantiate Stage 9F Replay engine
    z = m.Replay(tau_high_a, val_info["val_peaks"])
    n_replay_adds = 0
    n_replay_initial_adds = 0
    n_replay_update_adds = 0
    comp_overflow_sets: dict[tuple[str, str], set[int]] = defaultdict(set)

    max_sh_ts = max(
        [ts for _, ts in s_items] + [ts for _, ts in h_items] + [ts for _, ts in w_items]
        + [ts for _, ts in d_items] + [ts for _, ts in c_items]
        + [int(r["settle_ts"]) for r in comp_all_timed]
        + [c["settle_ts"] for c in comp_pass_timed] + [-1]
    )
    last_close = int(win_close_ts[-1]) if n_win > 0 else 0
    steps = list(range(n_win))
    if max_sh_ts > last_close or c_eof_nodes or comp_all_eof or comp_pass_eof:
        steps.append(-1)

    def _absorb_all_comp(rec: dict[str, Any]) -> None:
        d_map = rec["d"]
        if not d_map:
            return
        pk_g = max(d_map.values())
        r4_v = float(rec["R4"])
        for nid_c, dv_c in d_map.items():
            nid_i = int(nid_c)
            cr = (r4_v / denom_r4) * (float(dv_c) / pk_g if pk_g > 0 else 1.0)
            if cr > causal_r4_core.get(nid_i, 0.0):
                causal_r4_core[nid_i] = cr

    def _absorb_pass_comp(cm: dict[str, Any]) -> None:
        settled_comps_9e.append((cm["emit_keys"], cm["member_keys"], cm["templates"]))
        active_pass_comps.append(cm)
        ws = cm["w_start"]
        for k_e in cm["emit_keys"]:
            n_e = k2n[k_e]
            if (ws - 1) in strong_wids_by_nid[n_e]:
                repeat_prev1_s_k.add(k_e)

    for step_idx in steps:
        is_eof = (step_idx < 0)
        if not is_eof:
            s0, s1 = int(ev_starts[step_idx]), int(ev_ends[step_idx])
            t_close = int(win_close_ts[step_idx])
            cur_wid = int((int(win_start_ts[step_idx]) - t0_ns) // W_TICKS)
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

            # Record causal window-level anomalous templates & peers (b>q and b>tau)
            pm_w = be_c > q_val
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
                    if be_c[loc_i] > tau_ev:
                        if au_c[loc_i] > tau_ev:
                            strong_wids_by_nid[u_i].add(cur_wid)
                        if av_c[loc_i] > tau_ev:
                            strong_wids_by_nid[v_i].add(cur_wid)
                for nid_l, tset_l in wt_loc.items():
                    if len(tset_l) >= 2 and len(wp_loc[nid_l]) >= 2:
                        wq_2t2p_wids_by_nid[nid_l].add(cur_wid)

            wn = wn_all[p0:p1]
            js_w = js_all[p0:p1]
            w_pref[wn] += 1
            np.maximum.at(peak_b, wn, js_w)
            active_in_win_set = set(wn.tolist()) if (in_h_pref or in_w_pref or emit_W_gated) else None
        else:
            t_close = max(int(max_sh_ts), last_close)
            cur_wid = int((t_close - t0_ns) // W_TICKS)
            wn = np.empty(0, dtype=np.int32)
            new_g2_w = np.empty(0, dtype=np.int64)
            active_in_win_set = None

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
            d_pref_k.add(n2k[d_items[d_ptr][0]])
            d_ptr += 1
        while c_ptr < n_c and (is_eof or c_items[c_ptr][1] <= t_close):
            c_pref_k.add(n2k[c_items[c_ptr][0]])
            c_ptr += 1
        if is_eof and c_eof_nodes:
            for nid in c_eof_nodes:
                c_pref_k.add(n2k[nid])

        # Advance causal R4_core_ratio (all test components) & causal L peaks up to t_close
        while ca_ptr < n_ca and (is_eof or int(comp_all_timed[ca_ptr]["settle_ts"]) <= t_close):
            _absorb_all_comp(comp_all_timed[ca_ptr])
            ca_ptr += 1
        if is_eof and comp_all_eof:
            for rec in comp_all_eof:
                _absorb_all_comp(rec)

        while l_ptr < n_lu and (is_eof or l_updates[l_ptr][0] <= t_close):
            _, wnid, lv = l_updates[l_ptr]
            if lv > causal_L.get(wnid, 0.0):
                causal_L[wnid] = lv
            l_ptr += 1

        # Advance settled passing C/coreAbs components up to t_close
        while cp_ptr < n_cp and (is_eof or comp_pass_timed[cp_ptr]["settle_ts"] <= t_close):
            _absorb_pass_comp(comp_pass_timed[cp_ptr])
            cp_ptr += 1
        if is_eof and comp_pass_eof:
            for cm in comp_pass_eof:
                _absorb_pass_comp(cm)

        # 1. Exact Stage 9A gated-W + causal W_Q + W_resSafe
        if (not in_s_pref) or (not val_has_h):
            for nid, _ in new_w_w:
                if nid not in emit_W_gated:
                    emit_W_gated[nid] = t_close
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
            if kq in wq_2win_subj_emits:
                continue
            qws = wq_2t2p_wids_by_nid.get(q_nid)
            if qws and (cur_wid in qws) and ((cur_wid - 1) in qws):
                wq_2win_subj_emits[kq] = t_close

        # 2. Exact Stage 9A G_tail_agree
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
                    ua_s = -np.log((m_val - np.searchsorted(val_A_sorted, a_g2[pass_a], side="left")) / m_val)
                    ub_s = -np.log((m_val - np.searchsorted(val_B_sorted, peak_b[sub_ids], side="left")) / m_val)
                    ab_s = np.sqrt(ua_s * ub_s)
                    for hnid in sub_ids[ab_s >= log100].tolist():
                        if hnid not in emit_g2_tail_agree:
                            emit_g2_tail_agree[hnid] = t_close
                        g_pref_k.add(n2k[hnid])

        # 3. Update base B = W U G U wq_2win & 9E baselines at closed window t_close (irreversible!)
        wq2_keys = set(wq_2win_subj_emits.keys())
        b_cur = w_res_pref_k | g_pref_k | wq2_keys
        for k in b_cur:
            base_times.setdefault(k, t_close)

        if c_pref_k or d_pref_k or w_res_pref_k or g_pref_k or wq2_keys:
            p_cur = c_pref_k | d_pref_k | w_res_pref_k | g_pref_k
            for k in p_cur:
                emits_9e["stream_P_closed"].setdefault(k, t_close)
            ch_t = {"C": c_pref_k, "D": d_pref_k, "W": w_res_pref_k, "G": g_pref_k}
            if settled_comps_9e or not c_pref_k:
                cc_s_t = m9e.confirmed_components(ch_t, settled_comps_9e, repeat_prev1_s_k)
            else:
                cc_s_t = {"peer": w_res_pref_k | g_pref_k, "repeat": w_res_pref_k | g_pref_k}
            for k in cc_s_t["peer"]:
                emits_9e["stream_cc_prev1s_peer"].setdefault(k, t_close)
            for k in (cc_s_t["peer"] | wq2_keys):
                emits_9e["stream_cc_prev1s_peer__plus__wq_2win"].setdefault(k, t_close)
            for k in (cc_s_t["repeat"] | wq2_keys):
                emits_9e["stream_cc_prev1s_repeat__plus__wq_2win"].setdefault(k, t_close)

        # 4. Feed each triggered or updated C/coreAbs component separately into `z.add(t_close, rows)`!
        if active_pass_comps:
            support_t = d_pref_k | w_res_pref_k | g_pref_k
            for cm in active_pass_comps:
                cid = cm["comp_id"]
                aux = cm["member_keys"] & support_t
                n_aux = len(aux)
                rows: dict[str, tuple[float, float, float, bool]] = {}
                for k, a_v in cm["emit_a_map"].items():
                    nid = k2n[k]
                    a_pref = float(peak_a[nid])
                    assert math.isfinite(a_pref), f"Nonfinite peak_a for {k} at {t_close}"
                    b_pref = float(peak_b[nid])
                    assert b_pref >= 0.0, f"Negative peak_b for {k} at {t_close}"
                    ua = -math.log((m_val - int(np.searchsorted(val_A_sorted, a_pref, side="left"))) / m_val)
                    ub = -math.log((m_val - int(np.searchsorted(val_B_sorted, b_pref, side="left"))) / m_val)
                    j_val = math.sqrt(ua * ub)
                    u_a_ext = ua + math.log1p(max(0.0, a_pref - val_A_max_all) / denom_a)
                    lc = math.log1p(causal_r4_core.get(nid, 0.0))
                    la = math.log1p(causal_L.get(nid, 0.0) / l_scale if has_l_scale else 0.0)
                    r_act05 = u_a_ext + 0.5 * j_val + 2.0 * lc + 0.5 * la
                    peer_ok = (n_aux >= 2) or (n_aux == 1 and k not in aux)
                    rows[k] = (a_v, a_pref, r_act05, peer_ok)

                prev_rows = prev_rows_by_cid.get(cid)
                if prev_rows is None or rows != prev_rows:
                    ov_before = dict(z.top_overflow)
                    z.add(t_close, rows)
                    n_replay_adds += 1
                    if prev_rows is None:
                        n_replay_initial_adds += 1
                    else:
                        n_replay_update_adds += 1
                    for ov_k, ov_v in z.top_overflow.items():
                        if ov_v > ov_before.get(ov_k, 0):
                            comp_overflow_sets[ov_k].add(cid)
                    prev_rows_by_cid[cid] = rows
                    # Track component top-1 peak keys on final snapshot for pure-benign coverage audit
                    a_dict = {k: rows[k][0] for k in rows}
                    r_dict = {k: rows[k][2] for k in rows}
                    _, a_rk = m.within(a_dict)
                    _, r_rk = m.within(r_dict)
                    peer_ks = {k for k in rows if rows[k][3]}
                    comp_peak_trace[cid] = {
                        "comp_id": cid,
                        "member_keys": sorted(cm["member_keys"]),
                        "emit_keys": sorted(rows.keys()),
                        "peer_keys": sorted(peer_ks),
                        "top1_a_C": sorted(k for k, rk in a_rk.items() if rk == -1),
                        "top1_R_C": sorted(k for k, rk in r_rk.items() if rk == -1),
                        "top1_a_peer": sorted(k for k, rk in a_rk.items() if rk == -1 and k in peer_ks),
                        "top1_R_peer": sorted(k for k, rk in r_rk.items() if rk == -1 and k in peer_ks),
                    }

    # 5. Collect Replay predictions & perform strict internal mathematical invariants!
    replay_preds = dict(z.predictions(base_times))
    assert replay_preds[("B", "base")] == base_times
    assert replay_preds[("C", "all")] == {
        k: min(
            [t for t in (base_times.get(k), z.first[("C", "all")].get(k)) if t is not None]
        )
        for k in (set(base_times) | c_pref_k)
    }
    # Bit-exact identity check: ('peer', 'all') + B == stream_cc_prev1s_peer__plus__wq_2win!
    assert replay_preds[("peer", "all")] == emits_9e["stream_cc_prev1s_peer__plus__wq_2win"], (
        f"peer/all mismatch vs 9E peer+wq2 on {ds} S{seed}"
    )
    # Strict peer <= C invariant for EVERY rule (both node set AND first-emit timestamp!)
    all_rule_names = list(z.tests) + list(z.joint)
    for rname in all_rule_names:
        p_map = replay_preds[("peer", rname)]
        c_map = replay_preds[("C", rname)]
        assert set(p_map.keys()) <= set(c_map.keys()), f"peer !<= C for {rname} on {ds} S{seed}"
        for k, tp_t in p_map.items():
            assert c_map[k] <= tp_t, f"t_C > t_peer for {rname} {k} on {ds} S{seed}"

    # Verify causal final R_activity05 parity against 9D offline R_activity05 on all C nodes!
    for k in c_pref_k:
        if k in pr9d["pool_scores"]["R_activity05"]:
            r_off = float(pr9d["pool_scores"]["R_activity05"][k])
            r_st = float(z.peak[("C", "R")][k])
            assert abs(r_st - r_off) < 1e-7, (
                f"R_activity05 causal/offline drift on {ds} S{seed} {k}: {r_st} vs {r_off}"
            )

    # Verify stream_P_closed vs exact9a node set parity
    emit_W_resSafe_exact9a: dict[int, int] = {}
    for w_nid, t_wg in emit_W_gated.items():
        if val_L_max is None:
            emit_W_resSafe_exact9a[w_nid] = t_wg
        elif w_nid in res_safe_first_ts:
            emit_W_resSafe_exact9a[w_nid] = max(t_wg, res_safe_first_ts[w_nid])
    stream_P_exact9a_nid = merge_emit_dicts(
        merge_emit_dicts(base["C_p_ts"], base["te_D_ts"]),
        merge_emit_dicts(emit_W_resSafe_exact9a, emit_g2_tail_agree),
    )
    assert {n2k[n] for n in stream_P_exact9a_nid} == set(emits_9e["stream_P_closed"].keys())

    # Serialize peaks & predictions cleanly for JSON persistence BEFORE reading test GT!
    peak_json: dict[str, dict[str, dict[str, float]]] = {"C": {}, "peer": {}}
    for pool in ("C", "peer"):
        for sname in ("a", "A", "R", "a_rel", "R_rel", "a_rank", "R_rank"):
            peak_json[pool][sname] = {k: float(v) for k, v in z.peak[(pool, sname)].items()}

    preds_json: dict[str, dict[str, int]] = {
        "stream_P_closed": emits_9e["stream_P_closed"],
        "stream_cc_prev1s_peer": emits_9e["stream_cc_prev1s_peer"],
        "stream_cc_prev1s_peer__plus__wq_2win": emits_9e["stream_cc_prev1s_peer__plus__wq_2win"],
        "stream_cc_prev1s_repeat__plus__wq_2win": emits_9e["stream_cc_prev1s_repeat__plus__wq_2win"],
        "B": base_times,
        "B_union_C": replay_preds[("C", "all")],
    }
    for pool in ("C", "peer"):
        for rname in all_rule_names:
            preds_json[f"{pool}__{rname}"] = replay_preds[(pool, rname)]

    top_overflow_json = {f"{p}__{r}": int(v) for (p, r), v in sorted(z.top_overflow.items())}
    comp_overflow_json = {f"{p}__{r}": len(s_c) for (p, r), s_c in sorted(comp_overflow_sets.items())}

    pred_payload = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": int(data["te_active"].size),
        "tau_high_a": tau_high_a,
        "offline_P_keys": pr9d["policies"]["P"],
        "val_info": val_info,
        "n_pass_C_comps": len(pass_comps),
        "n_replay_adds": n_replay_adds,
        "n_replay_initial_adds": n_replay_initial_adds,
        "n_replay_update_adds": n_replay_update_adds,
        "n_pool_C_nodes": len(z.peak[("C", "a")]),
        "n_pool_peer_nodes": len(z.peak[("peer", "a")]),
        "top_overflow": top_overflow_json,
        "comp_overflow_unique": comp_overflow_json,
        "comp_peak_trace": list(comp_peak_trace.values()),
        "peaks": peak_json,
        "predictions": preds_json,
        "pred_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(PREDS_DIR / f"{ds}_S{seed}.json", pred_payload)
    del base
    return pred_payload


# ---------------------------------------------------------------------------
# Evaluation AFTER Predictions Are Persisted (Reconciles Against 9E Cache)
# ---------------------------------------------------------------------------

def evaluate_cell(
    ds: str,
    seed: int,
    pred_payload: dict[str, Any],
    gt_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Read test GT strictly AFTER predictions are persisted on disk.
    Reconciles 9E streaming baselines bit-for-bit, evaluates all Replay rules & B/B∪C,
    audits B vs repeat+wq_2win node-by-node diff, and audits pure-benign component peak coverage.
    """
    t0 = perf_counter()
    gt_keys = gt_bundle["gt_keys"]
    eval_universe = gt_bundle["eval_universe"]
    scen_names = gt_bundle["scen_names"]
    scen_map = gt_bundle["scen_map"]
    scen_list = gt_bundle["scen_list"]
    ds_first_gt_ts = gt_bundle["ds_first_gt_ts"]
    scen_first_gt_ts = gt_bundle["scen_first_gt_ts"]
    assert eval_universe == pred_payload["eval_universe"]

    preds = pred_payload["predictions"]
    stream_P_keys = set(preds["stream_P_closed"].keys())
    off_P_keys = set(pred_payload["offline_P_keys"])
    base_times = preds["B"]
    b_keys = set(base_times.keys())

    # 1. Exact bit-for-bit reconciliation against Stage 9E cached stream_cells!
    st9e = json.loads((STAGE9E_DIR / f"cache/stream_cells/{ds}_S{seed}.json").read_text(encoding="utf-8"))["stream_eval"]
    for ref_name in (
        "stream_P_closed",
        "stream_cc_prev1s_peer",
        "stream_cc_prev1s_peer__plus__wq_2win",
        "stream_cc_prev1s_repeat__plus__wq_2win",
    ):
        ev_chk = m9d.evaluate(set(preds[ref_name].keys()), stream_P_keys, gt_keys, eval_universe, scen_list)
        ref_9e = st9e[ref_name]
        assert (ev_chk["tp"], ev_chk["fp"], ev_chk["scenes"]) == (
            int(ref_9e["tp"]), int(ref_9e["fp"]), int(ref_9e["scenes"])
        ), f"9E mismatch on {ds} S{seed} {ref_name}: {ev_chk} vs {ref_9e}"
        assert abs(ev_chk["mcc"] - float(ref_9e["mcc"])) < 1e-11

    # 2. Node-by-node symmetric difference & first-emit time audit: B vs stream_cc_prev1s_repeat__plus__wq_2win
    rep_map = preds["stream_cc_prev1s_repeat__plus__wq_2win"]
    rep_keys = set(rep_map.keys())
    only_in_rep = sorted(rep_keys - b_keys)
    only_in_b = sorted(b_keys - rep_keys)
    in_both = sorted(b_keys & rep_keys)
    time_diffs_in_both = []
    for k in in_both:
        if base_times[k] != rep_map[k]:
            time_diffs_in_both.append({
                "key": k,
                "is_gt": k in gt_keys,
                "t_B_ns": int(base_times[k]),
                "t_rep_ns": int(rep_map[k]),
                "dt_rep_minus_B_sec": round((int(rep_map[k]) - int(base_times[k])) / 1e9, 3),
            })
    b_vs_repeat_diff = {
        "n_B": len(b_keys),
        "n_rep": len(rep_keys),
        "n_only_in_rep": len(only_in_rep),
        "n_only_in_rep_tp": sum(1 for k in only_in_rep if k in gt_keys),
        "n_only_in_rep_fp": sum(1 for k in only_in_rep if k not in gt_keys),
        "only_in_rep_nodes": [
            {"key": k, "is_gt": k in gt_keys, "t_rep_ns": int(rep_map[k])} for k in only_in_rep
        ],
        "n_only_in_B": len(only_in_b),
        "n_only_in_B_tp": sum(1 for k in only_in_b if k in gt_keys),
        "n_only_in_B_fp": sum(1 for k in only_in_b if k not in gt_keys),
        "only_in_B_nodes": [
            {"key": k, "is_gt": k in gt_keys, "t_B_ns": int(base_times[k])} for k in only_in_b
        ],
        "n_shared": len(in_both),
        "n_shared_time_diff": len(time_diffs_in_both),
        "shared_time_diffs": time_diffs_in_both,
    }

    # 3. Pure-benign component peak-node coverage by B vs net new FP audit
    pure_benign_comps = [c for c in pred_payload["comp_peak_trace"] if set(c["member_keys"]).isdisjoint(gt_keys)]
    pure_benign_emit_only = [c for c in pred_payload["comp_peak_trace"] if set(c["emit_keys"]).isdisjoint(gt_keys)]
    mixed_comps = [c for c in pred_payload["comp_peak_trace"] if not set(c["member_keys"]).isdisjoint(gt_keys)]

    pb_stats: dict[str, Any] = {
        "n_comps_total": len(pred_payload["comp_peak_trace"]),
        "n_pure_benign_comps": len(pure_benign_comps),
        "n_pure_benign_emit_only_comps": len(pure_benign_emit_only),
        "n_mixed_comps": len(mixed_comps),
        "n_pure_benign_with_peer": sum(1 for c in pure_benign_comps if c["peer_keys"]),
        "by_pool_score": {},
    }
    for pool in ("C", "peer"):
        for s_lbl in ("a", "R"):
            field = f"top1_{s_lbl}_{pool}"
            peak_keys_all: set[str] = set()
            n_comp_nonempty = 0
            n_comp_all_in_B = 0
            n_comp_any_new_fp = 0
            for c in pure_benign_comps:
                pks = set(c[field])
                if not pks:
                    continue
                n_comp_nonempty += 1
                peak_keys_all |= pks
                if pks <= b_keys:
                    n_comp_all_in_B += 1
                else:
                    n_comp_any_new_fp += 1
            covered = peak_keys_all & b_keys
            net_new_fp = peak_keys_all - b_keys
            assert net_new_fp.isdisjoint(gt_keys)
            pb_stats["by_pool_score"][f"{pool}__{s_lbl}"] = {
                "n_comps_with_peak": n_comp_nonempty,
                "n_comps_all_peaks_covered_by_B": n_comp_all_in_B,
                "n_comps_causing_net_new_fp": n_comp_any_new_fp,
                "n_unique_peak_nodes": len(peak_keys_all),
                "n_peak_covered_by_B": len(covered),
                "n_peak_net_new_fp": len(net_new_fp),
            }

    # 4. Evaluate EVERY method (metrics, vs stream_P & vs offline_P, paired delays, paired MCC diff vs peer+wq2)
    def _eval_one(em_d: dict[str, int]) -> dict[str, Any]:
        sel = set(em_d.keys())
        ev_sp = m9d.evaluate(sel, stream_P_keys, gt_keys, eval_universe, scen_list)
        sd_sp = m9e.source_deltas(sel, stream_P_keys, gt_keys)
        sd_op = m9e.source_deltas(sel, off_P_keys, gt_keys)
        tp, fp = int(ev_sp["tp"]), int(ev_sp["fp"])
        tp_k = sel & gt_keys
        v_ts = [int(em_d[k]) for k in tp_k if int(em_d[k]) >= 0]
        ft = min(v_ts) if v_ts else None
        per_sc: dict[str, float | None] = {}
        for sn in scen_names:
            sk_hit = tp_k & scen_map[sn]
            ts_l = [int(em_d[k]) for k in sk_hit if int(em_d[k]) >= 0]
            per_sc[sn] = round((min(ts_l) - scen_first_gt_ts[sn]) / 1e9, 3) if ts_l else None
        return {
            **ev_sp,
            "scenes_total": len(scen_list),
            "removed_fp": int(sd_sp["removed_fp"]),
            "added_fp": int(sd_sp["added_fp"]),
            "kept_offP": int(sd_op["kept"]),
            "new_offP": int(sd_op["new"]),
            "lost_offP": int(sd_op["lost"]),
            "fp9_hit": int(tp > 0 and fp <= 9),
            "fp15_hit": int(tp > 0 and fp <= 15),
            "fp20_hit": int(tp > 0 and fp <= 20),
            "fp25_hit": int(tp > 0 and fp <= 25),
            "first_hit_delay_sec": round((ft - ds_first_gt_ts) / 1e9, 3) if ft is not None else None,
            "hit_any_gt": int(ft is not None),
            "per_scen_delay_sec": per_sc,
        }

    eval_map = {mname: _eval_one(em_d) for mname, em_d in preds.items()}
    base_sd_sp = eval_map["stream_P_closed"]["per_scen_delay_sec"]
    base_sd_pw = eval_map["stream_cc_prev1s_peer__plus__wq_2win"]["per_scen_delay_sec"]
    ref_mcc_pw = float(eval_map["stream_cc_prev1s_peer__plus__wq_2win"]["mcc"])

    for mname, ev in eval_map.items():
        # Paired latency vs stream_P_closed
        diffs_sp, lost_sp, gain_sp = [], [], []
        for sn in scen_names:
            bd, cd = base_sd_sp[sn], ev["per_scen_delay_sec"][sn]
            if bd is not None and cd is not None:
                diffs_sp.append(round(cd - bd, 3))
            elif bd is not None and cd is None:
                lost_sp.append(sn)
            elif bd is None and cd is not None:
                gain_sp.append(sn)
        # Paired latency vs stream_cc_prev1s_peer__plus__wq_2win (9E winner)
        diffs_pw, lost_pw, gain_pw = [], [], []
        for sn in scen_names:
            bd, cd = base_sd_pw[sn], ev["per_scen_delay_sec"][sn]
            if bd is not None and cd is not None:
                diffs_pw.append(round(cd - bd, 3))
            elif bd is not None and cd is None:
                lost_pw.append(sn)
            elif bd is None and cd is not None:
                gain_pw.append(sn)
        ev["n_common_scenes_vs_P"] = len(diffs_sp)
        ev["paired_delay_diffs_vs_P"] = diffs_sp
        ev["paired_delay_mean_vs_P"] = round(float(np.mean(diffs_sp)), 3) if diffs_sp else None
        ev["paired_delay_med_vs_P"] = round(float(np.median(diffs_sp)), 3) if diffs_sp else None
        ev["paired_delay_max_vs_P"] = round(float(np.max(diffs_sp)), 3) if diffs_sp else None
        ev["scenes_lost_vs_P"] = lost_sp
        ev["scenes_gained_vs_P"] = gain_sp

        ev["n_common_scenes_vs_pw"] = len(diffs_pw)
        ev["paired_delay_diffs_vs_pw"] = diffs_pw
        ev["paired_delay_mean_vs_pw"] = round(float(np.mean(diffs_pw)), 3) if diffs_pw else None
        ev["paired_delay_med_vs_pw"] = round(float(np.median(diffs_pw)), 3) if diffs_pw else None
        ev["paired_delay_max_vs_pw"] = round(float(np.max(diffs_pw)), 3) if diffs_pw else None
        ev["scenes_lost_vs_pw"] = lost_pw
        ev["scenes_gained_vs_pw"] = gain_pw
        ev["mcc_diff_vs_pw"] = round(float(ev["mcc"]) - ref_mcc_pw, 6)

    eval_out = {
        "dataset": ds,
        "seed": seed,
        "eval_universe": eval_universe,
        "n_gt_active": gt_bundle["n_gt_active"],
        "n_scenarios_total": len(scen_list),
        "tau_high_a": pred_payload["tau_high_a"],
        "val_info": {k: v for k, v in pred_payload["val_info"].items() if k != "val_peaks"},
        "n_pass_C_comps": pred_payload["n_pass_C_comps"],
        "n_replay_adds": pred_payload["n_replay_adds"],
        "n_replay_initial_adds": pred_payload["n_replay_initial_adds"],
        "n_replay_update_adds": pred_payload["n_replay_update_adds"],
        "n_pool_C_nodes": pred_payload["n_pool_C_nodes"],
        "n_pool_peer_nodes": pred_payload["n_pool_peer_nodes"],
        "top_overflow": pred_payload["top_overflow"],
        "comp_overflow_unique": pred_payload["comp_overflow_unique"],
        "b_vs_repeat_diff": b_vs_repeat_diff,
        "pure_benign_peak_audit": pb_stats,
        "stream_eval": eval_map,
        "pred_elapsed_sec": pred_payload["pred_elapsed_sec"],
        "eval_elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib(),
    }
    _atomic_write_json(EVAL_DIR / f"{ds}_S{seed}.json", eval_out)
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser(description="MSTC Stage 9F v2 pure-CPU single-process engine")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    t_global = perf_counter()
    # 0. Self-test mstc_9f_v2 first!
    m.test()
    print(f"[9F INIT] pid={os.getpid()} cwd={THIS_DIR} rss={peak_rss_mib():.1f}MiB", flush=True)

    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    import report_9f  # local deliverables compiler

    audit: dict[str, Any] = {
        "pid": os.getpid(),
        "cmd": " ".join(sys.argv),
        "pilot_10cells_sec": None,
        "total_sec": None,
        "peak_rss_mib": peak_rss_mib(),
        "cells_done": 0,
    }
    _atomic_write_json(RUNTIME_AUDIT, audit)

    eval_cells: dict[tuple[str, int], dict[str, Any]] = {}
    for ds_idx, ds in enumerate(PRIORITY_DS_ORDER):
        missing = [
            s for s in SEEDS
            if args.no_resume
            or not (PREDS_DIR / f"{ds}_S{s}.json").exists()
            or not (EVAL_DIR / f"{ds}_S{s}.json").exists()
        ]
        if not missing:
            for s in SEEDS:
                eval_cells[(ds, s)] = json.loads((EVAL_DIR / f"{ds}_S{s}.json").read_text(encoding="utf-8"))
            print(f"[9F RESUME DS] {ds:14s} all 5 seeds cached", flush=True)
        else:
            data = r9d.load_dataset_unlabeled(ds, need_win_B=True)
            gt_bundle = None  # Strictly lazy: never read before predictions are persisted!
            for s in SEEDS:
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
                ev_out = evaluate_cell(ds, s, pred_payload, gt_bundle)
                eval_cells[(ds, s)] = ev_out
                ev_b = ev_out["stream_eval"]["B"]
                ev_bc = ev_out["stream_eval"]["B_union_C"]
                ev_pw = ev_out["stream_eval"]["stream_cc_prev1s_peer__plus__wq_2win"]
                ev_j1 = ev_out["stream_eval"]["peer__abs075_and_Rrel85"]
                ev_j2 = ev_out["stream_eval"]["peer__abs075_and_Rtop2"]
                print(
                    f"[9F CELL] {ds:14s} S{s} ({ev_out['pred_elapsed_sec']:.2f}s+{ev_out['eval_elapsed_sec']:.2f}s, {peak_rss_mib():.0f}MiB) | "
                    f"B={ev_b['tp']}/{ev_b['fp']} | B∪C={ev_bc['tp']}/{ev_bc['fp']} | "
                    f"peer+wq2={ev_pw['tp']}/{ev_pw['fp']}({ev_pw['mcc']:.4f}) | "
                    f"jRrel85={ev_j1['tp']}/{ev_j1['fp']}({ev_j1['mcc']:.4f}) | "
                    f"jRtop2={ev_j2['tp']}/{ev_j2['fp']}({ev_j2['mcc']:.4f}) | "
                    f"valN={ev_out['val_info']['n_val_nodes']}",
                    flush=True,
                )
                gc.collect()
            del data, gt_bundle
            gc.collect()

        audit["cells_done"] = len(eval_cells)
        audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
        # Early pilot brief right after CADETS_E5 + THEIA_E3 (first 10 cells)!
        if ds == "THEIA_E3":
            audit["pilot_10cells_sec"] = round(perf_counter() - t_global, 3)
            _atomic_write_json(RUNTIME_AUDIT, audit)
            report_9f.compile_all_deliverables(phase_tag="PILOT_CADETS_E5_THEIA_E3_10CELLS")
            print(
                f"[9F PILOT BRIEF COMPILED] CADETS_E5+THEIA_E3 (10/30) done in {audit['pilot_10cells_sec']:.2f}s; continuing to 30/30...",
                flush=True,
            )

    # Global 30-cell hard reconciliation asserts!
    def _agg_chk(mname: str) -> tuple[int, int, int, float]:
        tp = sum(int(eval_cells[(ds, s)]["stream_eval"][mname]["tp"]) for ds in ALL_DATASETS for s in SEEDS)
        fp = sum(int(eval_cells[(ds, s)]["stream_eval"][mname]["fp"]) for ds in ALL_DATASETS for s in SEEDS)
        sc = sum(int(eval_cells[(ds, s)]["stream_eval"][mname]["scenes"]) for ds in ALL_DATASETS for s in SEEDS)
        mcc = float(np.mean([
            np.mean([float(eval_cells[(ds, s)]["stream_eval"][mname]["mcc"]) for ds in ALL_DATASETS])
            for s in SEEDS
        ]))
        return tp, fp, sc, mcc

    sp_r = _agg_chk("stream_P_closed")
    pr_r = _agg_chk("stream_cc_prev1s_peer")
    pw_r = _agg_chk("stream_cc_prev1s_peer__plus__wq_2win")
    rw_r = _agg_chk("stream_cc_prev1s_repeat__plus__wq_2win")
    assert sp_r[:3] == (243, 733, 47) and abs(sp_r[3] - 0.153421) < 1e-5, f"stream_P mismatch: {sp_r}"
    assert pr_r[:3] == (240, 684, 47) and abs(pr_r[3] - 0.153598) < 1e-5, f"peer mismatch: {pr_r}"
    assert pw_r[:3] == (246, 800, 53) and abs(pw_r[3] - 0.155496) < 1e-5, f"peer+wq2 mismatch: {pw_r}"
    assert rw_r[:3] == (203, 507, 53) and abs(rw_r[3] - 0.150147) < 1e-5, f"rep+wq2 mismatch: {rw_r}"
    print(
        f"[9F 30-CELL RECONCILED BIT-EXACT!] "
        f"stream_P={sp_r[0]}/{sp_r[1]}({sp_r[3]:.6f}) | peer={pr_r[0]}/{pr_r[1]} | "
        f"peer+wq2={pw_r[0]}/{pw_r[1]}(sc={pw_r[2]}/60, MCC={pw_r[3]:.6f}) | "
        f"rep+wq2={rw_r[0]}/{rw_r[1]}(sc={rw_r[2]}/60, MCC={rw_r[3]:.6f})",
        flush=True,
    )

    audit["total_sec"] = round(perf_counter() - t_global, 3)
    audit["peak_rss_mib"] = max(peak_rss_mib(), float(audit["peak_rss_mib"] or 0.0))
    audit["cells_done"] = len(eval_cells)
    _atomic_write_json(RUNTIME_AUDIT, audit)
    report_9f.compile_all_deliverables(phase_tag="ALL_COMPLETE_9F_V2_30CELLS")
    print(f"\n[STAGE 9F v2 ALL DONE] total_sec={audit['total_sec']:.2f}s peak_rss={audit['peak_rss_mib']:.1f}MiB", flush=True)


if __name__ == "__main__":
    main()
