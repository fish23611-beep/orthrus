#!/usr/bin/env python3
"""Section 2: CausaLite-Trans v2.2 Chapter 3 Unified Frontend `U`, Two-Window Control `U2`,
and Repository-Exact `ADP` Completion (`ch3_union.csv`, `adp_ranks.csv`).

Strictly zero retraining & strictly read-only on `C`, `$D0`, `$D1`, and all historical files.
Computes per (dataset, seed) across all 6 TC6 datasets x 5 seeds:
  1. Per-seed set accounting:
     - `C`          : Frozen Round 3 formal alerts (`R3_C_STATE/C_<DS>_<sd>.json`)
     - `T`          : Frozen v1 `C_trans` (`$D0/cells/C_trans_<DS>_s<sd>.json`)
     - `C_res(0.5)` : Frozen v2.1 bounded residual (`$D1/cells/C_res_05_<DS>_s<sd>.json`)
     - `S`          : Frozen v2.1 `C_res_safe = C U C_res(0.5)` (`$D1/cells/C_res_safe_<DS>_s<sd>.json`),
                      explicitly checking `C \\ S == empty` and recording `C \\ C_res(0.5)`
     - `J`          : Strictly causal online `J_online` (reconstructed per closed window and
                      hard-asserted 100% identical to `$D1/cells/overlap_<DS>.json`)
     - `C U J`      : Causal union of `C` and `J_online`
     - `U = S U J`  : Unified Chapter 3 -> Chapter 4 frontend (earlier emit_time; same-window prefers `S`)
     - `U2 = S U J2`: Two-window persistence control (`J2` emits only on the 2nd distinct closed window
                      satisfying the identical original `J` condition); logs FP reduction & delay
     - `I`          : Offline `C U ((T \\ C) & H_gated(C))` (diagnostic only)
  2. Exact repository ADP metrics:
     - `adp_online_queue_q0`: exact `eval_stream_cell._compute_online_queue_adp(..., q_mode="Q0")`
       over deduplicated delivered alerts ordered by `(aq_score DESC, uuid ASC)`, plus preset
       source-stratified queue control (`C∩S -> S\\C -> J\\S`, `adp_online_queue_strat`).
     - `adp_pidsmaker` & `adp_tie_safe`: exact `stage9b_eval_and_adp.compute_pidsmaker_adp_exact`.
       * Native rows (`C`, `T`, `C_res(0.5)`): native full-node scores (hard-asserted exact equality
         on `C` vs `back.py` / `R3_C_STATE/C_<DS>_<sd>.json`).
       * Union rows (`S`, `C U J`, `U`, `U2`): lightweight `adp_fixed_bg` fixing `C`'s non-emitted
         background scores and overwriting ONLY each row's emitted alert slots in-place (ZERO extra
         15M-node array copies!).
  3. Persists per-seed frontend JSONs `$D/cells/U_<DS>_s<sd>.json` (with source tags `C_and_S`,
     `S_minus_C`, `J_minus_S`) for Chapter 4, plus `$W/ch3_union.csv` & `$W/adp_ranks.csv`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO = (Path(__file__).resolve().parents[3])
W_DIR = Path(__file__).resolve().parent
V1_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"
V2_DIR = REPO / "experiments/paper2_recon/thesis_inv_v2"
V3_DIR = REPO / "experiments/paper2_recon/thesis_inv_v3"
V21_DIR = REPO / "experiments/paper2_recon/thesis_trans_21"

D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
D1 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_21")
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_22")
CELLS_DIR = D / "cells"
CELLS_DIR.mkdir(parents=True, exist_ok=True)

P1_ROOT = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g")
P1_MODELS = P1_ROOT / "models"
R3_C_STATE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261223_p1_round3_C/state")
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")
STAGE7_MANIFEST = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")

for _p in (str(REPO), str(REPO / "src"), str(V1_DIR), str(V2_DIR), str(V3_DIR), str(V21_DIR), str(STAGE9_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Lazy imports inside mode functions so `--mode j2` runs under `$PY` (duckdb venv)
# and `--mode eval` runs under `$GPY` (mstc-pids env with sklearn), zero re-implementation drift!
TICK_NS = 900 * 1_000_000_000

DS_ORDER = [
    "CLEARSCOPE_E5",
    "CLEARSCOPE_E3",
    "CADETS_E5",
    "THEIA_E3",
    "CADETS_E3",
    "THEIA_E5",
]
SEEDS = [0, 1, 2, 3, 4]
METHODS_7 = ["C", "T", "C_res(0.5)", "S", "C_u_J", "U", "U2"]








def compute_online_queue_adp_exact(
    alert_items: list[tuple[str, float, int]],
    truth: dict[str, Any],
    *,
    stratified: bool = False,
) -> float:
    """Exact mirror of `eval_stream_cell._compute_online_queue_adp(..., q_mode="Q0")`.
    `alert_items`: list of `(uuid, aq_score, stratum_tier)` strictly inside `eval_uuids` (deduped).
      - `stratified=False`: Q0 order `(aq_score DESC, uuid ASC)` — identical to `eval_stream_cell.py`!
      - `stratified=True` : preset source-stratified order `(stratum_tier ASC, aq_score DESC, uuid ASC)`.
    """
    n = len(alert_items)
    n_scen = int(truth["n_scenarios"])
    if n == 0 or n_scen == 0:
        return 0.0
    u2p = truth["uuid_to_pos"]
    gt_mask = truth["gt_mask"]
    pos_to_attacks = truth["pos_to_attacks"]

    uuids = [x[0] for x in alert_items]
    aqs = np.array([float(x[1]) for x in alert_items], dtype=np.float64)
    if stratified:
        tiers = np.array([int(x[2]) for x in alert_items], dtype=np.int64)
        ord_use = np.lexsort((np.array(uuids, dtype=str), -aqs, tiers))
    else:
        ord_use = np.lexsort((np.array(uuids, dtype=str), -aqs))

    ordered_pos = [u2p[uuids[int(i)]] for i in ord_use.tolist()]
    y_ord = np.array([bool(gt_mask[p]) for p in ordered_pos], dtype=bool)
    tp = np.cumsum(y_ord, dtype=np.float64)
    fp = np.cumsum(~y_ord, dtype=np.float64)
    precisions = tp / (tp + fp)

    first_rank: dict[int, int] = {}
    for rk, p in enumerate(ordered_pos):
        if gt_mask[p]:
            for a in pos_to_attacks.get(p, ()):
                if a not in first_rank or rk < first_rank[a]:
                    first_rank[a] = rk
    if first_rank:
        fr_sorted = np.sort(np.fromiter(first_rank.values(), dtype=np.int64))
        detected = np.searchsorted(fr_sorted, np.arange(n, dtype=np.int64), side="right")
    else:
        detected = np.zeros(n, dtype=np.int64)

    pct = (detected.astype(np.float64) / float(n_scen)) * 100.0
    x = np.concatenate(([0.0], precisions))
    y_p = np.concatenate(([0.0], pct))
    by_x = np.argsort(x, kind="stable")
    xs, ys = x[by_x], y_p[by_x]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ux = xs[starts]
    uy = np.maximum.reduceat(ys, starts)
    val = float(np.trapezoid(uy, ux) / 100.0) if hasattr(np, "trapezoid") else float(np.trapz(uy, ux) / 100.0)
    return round(val, 6)






def build_c_fixed_bg_vector(
    ds_ctx: dict[str, Any],
    seed: int,
    ref_c: dict[str, Any],
    c_conf_map: dict[str, float],
    truth: dict[str, Any],
) -> tuple[np.ndarray, float]:
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    ds_u = ds_ctx["dataset"]
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    test_uniq = bundle["test_uniq"]
    gamma_real = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    g_val_full = ds_ctx["g_val_full"]

    mdir = P1_MODELS / ds_u / f"s{seed}"
    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)

    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = ch3b._fit_pot_params(cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None)
    del x_val
    assert abs(float(m_full["weak"]) - float(ref_c["tw"])) < 1e-10, f"{ds_u} S{seed} tw parity mismatch!"

    thr_c = float(ref_c["thr"])
    tau_c = float(ref_c["tau"])
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_out = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_scores,
        ds_ctx=ds_ctx, cal_pot=cal_full, m_pot=m_full,
        collect_null_only=False, thresholds_main=(thr_c, tau_c),
        t_test_end_ns=t_test_end,
    )

    eval_uuids = truth["eval_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])

    emitted_detail = test_out["emitted_detail"]
    em_eval = {r["uuid"]: r for r in emitted_detail.values() if r["uuid"] in eval_uuids}
    sha_got = hashlib.sha256("\n".join(sorted(em_eval.keys())).encode("utf-8")).hexdigest()
    assert sha_got == ref_c["alerts_sha256"], f"{ds_u} S{seed} C alerts_sha256 parity mismatch!"
    for u, r in em_eval.items():
        assert abs(float(r["aq_score"]) - float(c_conf_map[u])) < 1e-9, f"{ds_u} S{seed} C aq_score mismatch on {u}!"

    # Construct background vector ONCE (ZERO extra 15M arrays!)
    max_co_ix = test_out["max_co_c"][test_uniq]
    max_si_ix = test_out["max_si_all"][test_uniq]
    cont_ix = np.where(max_co_ix > 0.0, 1000.0 + max_co_ix, max_si_ix)
    base_offset = float(np.max(cont_ix)) + 1000.0 if cont_ix.size else 1000.0

    aligned_bg = np.full(n_univ, np.nan, dtype=np.float64)
    for nid_i, cval in zip(test_uniq.tolist(), cont_ix.tolist()):
        u = un[nid_i].decode("ascii")
        pos = u2p.get(u)
        if pos is not None:
            if math.isnan(aligned_bg[pos]) or cval > aligned_bg[pos]:
                aligned_bg[pos] = cval
    fin = aligned_bg[np.isfinite(aligned_bg)]
    fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
    aligned_bg = np.where(np.isfinite(aligned_bg), aligned_bg, fill)

    # Hard-assert exact parity vs back.py (`R3_C_STATE/C_<DS>_<sd>.json`) on C!
    c_items = [(u, float(r["aq_score"]), 0) for u, r in em_eval.items()]
    q0_got = compute_online_queue_adp_exact(c_items, truth, stratified=False)
    assert abs(q0_got - float(ref_c["adp_online_queue_q0"])) < 1e-6, (
        f"{ds_u} S{seed} C adp_online_queue_q0 mismatch: got={q0_got} ref={ref_c['adp_online_queue_q0']}"
    )

    adp_c_got = eval_adp_fixed_bg_inplace(aligned_bg, base_offset, c_items, truth, stratified=False)
    assert abs(adp_c_got["adp_pidsmaker"] - float(ref_c["adp_pidsmaker"])) < 1e-6, (
        f"{ds_u} S{seed} C adp_pidsmaker mismatch: got={adp_c_got['adp_pidsmaker']} ref={ref_c['adp_pidsmaker']}"
    )
    assert abs(adp_c_got["adp_tie_safe"] - float(ref_c["adp_tie_safe"])) < 1e-6, (
        f"{ds_u} S{seed} C adp_tie_safe mismatch: got={adp_c_got['adp_tie_safe']} ref={ref_c['adp_tie_safe']}"
    )
    del test_out, va_scores, te_scores
    return aligned_bg, base_offset


def eval_adp_fixed_bg_inplace(
    aligned_bg: np.ndarray,
    base_offset: float,
    alert_items: list[tuple[str, float, int]],
    truth: dict[str, Any],
    *,
    stratified: bool = False,
) -> dict[str, float]:
    """Overwrite ONLY emitted alert slots in-place on `aligned_bg`, evaluate `compute_pidsmaker_adp_exact`,
    and immediately restore original background values (ZERO redundant array copies!)."""
    import stage9b_eval_and_adp as ev9
    u2p = truth["uuid_to_pos"]
    if not alert_items:
        return ev9.compute_pidsmaker_adp_exact(
            aligned_bg, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
    idxs = np.array([u2p[u] for u, _, _ in alert_items], dtype=np.int64)
    saved = aligned_bg[idxs].copy()
    try:
        if stratified:
            # Put stratum 0 strictly above stratum 1 strictly above stratum 2, all above base_offset!
            max_aq = max((float(aq) for _, aq, _ in alert_items), default=0.0)
            stride = max(10000.0, max_aq + 1000.0)
            max_t = max(int(t) for _, _, t in alert_items)
            vals = np.array(
                [base_offset + float(max_t - int(t)) * stride + float(aq) for _, aq, t in alert_items],
                dtype=np.float64,
            )
        else:
            vals = np.array([base_offset + float(aq) for _, aq, _ in alert_items], dtype=np.float64)
        aligned_bg[idxs] = vals
        return ev9.compute_pidsmaker_adp_exact(
            aligned_bg, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
    finally:
        aligned_bg[idxs] = saved












