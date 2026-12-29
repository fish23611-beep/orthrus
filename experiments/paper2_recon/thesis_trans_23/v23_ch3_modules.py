#!/usr/bin/env python3
"""Stage 2 (v2.3): Chapter 3 Residual Shrinkage (`A_sh` / `A_rank`, `B / F / T`),
Active Confirmation (`J_act`, `J_act_k8`), Fixed 9-Row Paired Matrix, and Independent 1-Hop Recall (`P`).

Strictly read-only on all historical directories (`R3_C_STATE`, `$D0`, `$D1`, `$D22`, `$DB`).
Strictly zero retraining of F2, zero dataset-specific hardcoding, zero GT leakage into any decision.
Writes ONLY to `$D/cells/ch3_v23_<DS>.json`, `$D/cells/FE_<branch>_<DS>_s<sd>.json`, and `$W/*.csv`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
W_DIR = REPO / "experiments/paper2_recon/thesis_trans_23"
V22_DIR = REPO / "experiments/paper2_recon/thesis_trans_22"
V21_DIR = REPO / "experiments/paper2_recon/thesis_trans_21"
V1_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"
V2_DIR = REPO / "experiments/paper2_recon/thesis_inv_v2"
V3_DIR = REPO / "experiments/paper2_recon/thesis_inv_v3"
S4_DIR = REPO / "experiments/paper2_recon/stage4_tc6"

D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
D1 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_21")
D22 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_22")
DB = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_22b")
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_23")
CELLS_DIR = D / "cells"
CELLS_DIR.mkdir(parents=True, exist_ok=True)
W_DIR.mkdir(parents=True, exist_ok=True)

P1_MODELS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g/models")
R3_C_STATE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261223_p1_round3_C/state")
STAGE7_MANIFEST = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")
AGG_HEADS = D1 / "agg_heads"

for _p in (str(REPO), str(REPO / "src"), str(W_DIR), str(V22_DIR), str(V21_DIR), str(V1_DIR), str(V2_DIR), str(V3_DIR), str(S4_DIR), str(STAGE9_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
HALF_N_SHRINK = 1000.0
MIN_REF_N = 50
NTYPE_NAMES = {0: "subject", 1: "file", 2: "netflow"}
P_GROUPS_6 = [(d, nt) for d in ("OUT", "IN") for nt in (0, 1, 2)]

MATRIX_9 = [
    "00",
    "01",
    "10_sh",
    "10_sh_F",
    "10_rank",
    "11_sh",
    "11_sh_F",
    "11_rank",
    "11_k8",
]
CH4_FRONTENDS_4 = ["00", "11_sh", "11_sh_F", "11_rank"]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def _sha_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _merge_first_emit(
    alerts_pri: dict[str, int],
    conf_pri: dict[str, float],
    src_pri: dict[str, str],
    alerts_sec: dict[str, int],
    conf_sec: dict[str, float],
    src_sec: dict[str, str],
) -> tuple[dict[str, int], dict[str, float], dict[str, str]]:
    """Causal union `pri U sec`: earlier emit_time wins; same-window tie prefers `pri`."""
    out_t: dict[str, int] = {}
    out_c: dict[str, float] = {}
    out_s: dict[str, str] = {}
    for u in set(alerts_pri) | set(alerts_sec):
        in_p = u in alerts_pri
        in_s = u in alerts_sec
        if in_p and (not in_s or int(alerts_pri[u]) <= int(alerts_sec[u])):
            out_t[u] = int(alerts_pri[u])
            out_c[u] = float(conf_pri.get(u, 0.0))
            out_s[u] = src_pri[u]
        else:
            out_t[u] = int(alerts_sec[u])
            out_c[u] = float(conf_sec.get(u, 0.0))
            out_s[u] = src_sec[u]
    return out_t, out_c, out_s


# =============================================================================
# 1. Pure Label-Free Residual Shrinkage & Rank Smoothing (Module A Core)
# =============================================================================

def residual_r_clip(u: np.ndarray | float) -> np.ndarray | float:
    return np.clip((np.asarray(u, dtype=np.float64) - 0.98) / 0.02, 0.0, 1.0)


def residual_shrink_weight(n: np.ndarray | float, half_n: float = HALF_N_SHRINK) -> np.ndarray | float:
    """Effective beta weight `0.5 * n / (n + half_n)` (at n=1000 -> 0.25)."""
    n_f = np.asarray(n, dtype=np.float64)
    return 0.5 * (n_f / (n_f + float(half_n)))


def residual_rank_direct(k: np.ndarray | float, n: np.ndarray | float, h: np.ndarray | float) -> np.ndarray:
    """Direct rank-smoothed residual `d_rank = h * clip((k / (n + 1) - 0.98) / 0.02, 0, 1)`."""
    k_f = np.asarray(k, dtype=np.float64)
    n_f = np.asarray(n, dtype=np.float64)
    h_f = np.asarray(h, dtype=np.float64)
    return h_f * np.clip((k_f / (n_f + 1.0) - 0.98) / 0.02, 0.0, 1.0)


def residual_rank_equiv_from_d(d_base: np.ndarray | float, n: np.ndarray | float, h: np.ndarray | float) -> np.ndarray:
    """Equivalent accelerated formula `d_rank = max(0, (n * d_base - 49 * h) / (n + 1))`."""
    d_f = np.asarray(d_base, dtype=np.float64)
    n_f = np.asarray(n, dtype=np.float64)
    h_f = np.asarray(h, dtype=np.float64)
    return np.maximum(0.0, (n_f * d_f - 49.0 * h_f) / (n_f + 1.0))


def build_ref_hierarchy(
    s0_ref: np.ndarray,
    c_ref: np.ndarray,
    rel_ref: np.ndarray,
    mask_ref: np.ndarray,
    *,
    min_n: int = MIN_REF_N,
) -> tuple[
    dict[tuple[int, int], tuple[np.ndarray, float]],
    dict[int, tuple[np.ndarray, float]],
    tuple[np.ndarray, float] | None,
]:
    """Exact mirror of `ch3_cres_replay._build_ref_hierarchy`."""
    ok = mask_ref > 0
    if int(np.sum(ok)) < min_n:
        return {}, {}, None

    def _pack(idx: np.ndarray) -> tuple[np.ndarray, float]:
        sc = np.sort(c_ref[idx].astype(np.float64))
        s0v = s0_ref[idx].astype(np.float64)
        span = max(0.0, float(np.quantile(s0v, 0.99)) - float(np.quantile(s0v, 0.95)))
        return sc, span

    ok_idx = np.flatnonzero(ok)
    glob_ref = _pack(ok_idx)
    by_rel: dict[int, tuple[np.ndarray, float]] = {}
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    r_ok = rel_ref[ok_idx]
    for rv in np.unique(r_ok).tolist():
        ri = ok_idx[r_ok == rv]
        if ri.size >= min_n:
            by_rel[int(rv)] = _pack(ri)
        mr = mask_ref[ri]
        for mv in np.unique(mr).tolist():
            rmi = ri[mr == mv]
            if rmi.size >= min_n:
                by_rm[(int(rv), int(mv))] = _pack(rmi)
    return by_rm, by_rel, glob_ref


def compute_residual_variants(
    c_q: np.ndarray,
    rel_q: np.ndarray,
    mask_q: np.ndarray,
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]],
    by_rel: dict[int, tuple[np.ndarray, float]],
    glob_ref: tuple[np.ndarray, float] | None,
    *,
    half_n: float = HALF_N_SHRINK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(d_base, d_sh, d_rank, n_used)` in a single pass using exact adopted `n` after fallback."""
    n_q = int(c_q.size)
    d_base = np.zeros(n_q, dtype=np.float64)
    d_sh = np.zeros(n_q, dtype=np.float64)
    d_rank = np.zeros(n_q, dtype=np.float64)
    n_used = np.zeros(n_q, dtype=np.int64)
    if n_q == 0 or glob_ref is None:
        return d_base, d_sh, d_rank, n_used
    ok = mask_q > 0
    if not np.any(ok):
        return d_base, d_sh, d_rank, n_used
    ok_idx = np.flatnonzero(ok)
    rk = (rel_q[ok_idx].astype(np.int32) << 4) | mask_q[ok_idx].astype(np.int32)
    for kv in np.unique(rk).tolist():
        rv, mv = kv >> 4, kv & 0xF
        ref = by_rm.get((rv, mv)) or by_rel.get(rv) or glob_ref
        if ref is None:
            continue
        ref_c, span = ref
        n_ref = int(ref_c.size)
        sub = ok_idx[rk == kv]
        n_used[sub] = n_ref
        if span <= 0.0 or n_ref == 0:
            continue
        k = np.searchsorted(ref_c, c_q[sub].astype(np.float64), side="left").astype(np.float64)
        u_b = k / float(n_ref)
        r_b = np.clip((u_b - 0.98) / 0.02, 0.0, 1.0)
        db = span * r_b
        d_base[sub] = db
        d_sh[sub] = (float(n_ref) / (float(n_ref) + float(half_n))) * db
        # Direct rank-smoothed formula (matches boundary tie-breaking!)
        dr = residual_rank_direct(k, float(n_ref), span)
        d_rank[sub] = dr
    return d_base, d_sh, d_rank, n_used


def _n_quantiles_dict(n_arr: np.ndarray, prefix: str) -> dict[str, Any]:
    if n_arr.size == 0:
        return {f"{prefix}_{q}": 0 for q in ("cnt", "min", "p10", "p25", "p50", "p75", "p90", "max")}
    qs = np.quantile(n_arr.astype(np.float64), [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        f"{prefix}_cnt": int(n_arr.size),
        f"{prefix}_min": int(n_arr.min()),
        f"{prefix}_p10": round(float(qs[0]), 1),
        f"{prefix}_p25": round(float(qs[1]), 1),
        f"{prefix}_p50": round(float(qs[2]), 1),
        f"{prefix}_p75": round(float(qs[3]), 1),
        f"{prefix}_p90": round(float(qs[4]), 1),
        f"{prefix}_max": int(n_arr.max()),
    }


def compute_val_test_residuals_and_fold_stats(
    ds: str,
    seed: int,
    va_s0: np.ndarray, va_c: np.ndarray, va_rel: np.ndarray, va_m: np.ndarray,
    te_s0: np.ndarray, te_c: np.ndarray, te_rel: np.ndarray, te_m: np.ndarray,
    *,
    oof_blocks: int = 5,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Compute leak-free 5-block OOF VAL residuals and full-VAL TEST residuals for `base / sh / rank`,
    plus per-fold edge-level `n` quantile and delta-sum diagnostics."""
    n_va = int(va_s0.size)
    va_db = np.zeros(n_va, dtype=np.float64)
    va_dsh = np.zeros(n_va, dtype=np.float64)
    va_drk = np.zeros(n_va, dtype=np.float64)
    va_n = np.zeros(n_va, dtype=np.int64)
    fold_stats: list[dict[str, Any]] = []

    if n_va > 0:
        edges = np.linspace(0, n_va, oof_blocks + 1, dtype=np.int64)
        for bi in range(oof_blocks):
            b0, b1 = int(edges[bi]), int(edges[bi + 1])
            if b1 <= b0:
                continue
            ref_m = np.ones(n_va, dtype=bool)
            ref_m[b0:b1] = False
            by_rm, by_rel, glob_ref = build_ref_hierarchy(va_s0[ref_m], va_c[ref_m], va_rel[ref_m], va_m[ref_m])
            db, dsh, drk, nu = compute_residual_variants(va_c[b0:b1], va_rel[b0:b1], va_m[b0:b1], by_rm, by_rel, glob_ref)
            va_db[b0:b1] = db; va_dsh[b0:b1] = dsh; va_drk[b0:b1] = drk; va_n[b0:b1] = nu
            valid_m = nu > 0
            nz_m = db > 0.0
            fold_stats.append({
                "dataset": ds, "seed": seed, "split_fold": f"VAL_F{bi}",
                **_n_quantiles_dict(nu[valid_m], "n_valid"),
                **_n_quantiles_dict(nu[nz_m], "n_nz"),
                "act_edges_base": int(np.sum(db > 0.0)),
                "act_edges_sh": int(np.sum(dsh > 0.0)),
                "act_edges_rank": int(np.sum(drk > 0.0)),
                "sum_half_d_base": round(float(0.5 * np.sum(db)), 4),
                "sum_half_d_sh": round(float(0.5 * np.sum(dsh)), 4),
                "sum_half_d_rank": round(float(0.5 * np.sum(drk)), 4),
            })

    by_rm_f, by_rel_f, glob_f = build_ref_hierarchy(va_s0, va_c, va_rel, va_m)
    te_db, te_dsh, te_drk, te_n = compute_residual_variants(te_c, te_rel, te_m, by_rm_f, by_rel_f, glob_f)
    valid_t = te_n > 0
    nz_t = te_db > 0.0
    fold_stats.append({
        "dataset": ds, "seed": seed, "split_fold": "TEST",
        **_n_quantiles_dict(te_n[valid_t], "n_valid"),
        **_n_quantiles_dict(te_n[nz_t], "n_nz"),
        "act_edges_base": int(np.sum(te_db > 0.0)),
        "act_edges_sh": int(np.sum(te_dsh > 0.0)),
        "act_edges_rank": int(np.sum(te_drk > 0.0)),
        "sum_half_d_base": round(float(0.5 * np.sum(te_db)), 4),
        "sum_half_d_sh": round(float(0.5 * np.sum(te_dsh)), 4),
        "sum_half_d_rank": round(float(0.5 * np.sum(te_drk)), 4),
    })

    va_out = {
        "base": (va_s0.astype(np.float64) + 0.5 * va_db).astype(np.float32),
        "sh": (va_s0.astype(np.float64) + 0.5 * va_dsh).astype(np.float32),
        "rank": (va_s0.astype(np.float64) + 0.5 * va_drk).astype(np.float32),
        "d_base": va_db, "d_sh": va_dsh, "d_rank": va_drk, "n_used": va_n,
    }
    te_out = {
        "base": (te_s0.astype(np.float64) + 0.5 * te_db).astype(np.float32),
        "sh": (te_s0.astype(np.float64) + 0.5 * te_dsh).astype(np.float32),
        "rank": (te_s0.astype(np.float64) + 0.5 * te_drk).astype(np.float32),
        "d_base": te_db, "d_sh": te_dsh, "d_rank": te_drk, "n_used": te_n,
    }
    return va_out, te_out, fold_stats


# =============================================================================
# 2. Pure Label-Free Module P Thresholds & 1-Hop Top-1 Nomination
# =============================================================================

def p_group_threshold(ref_sorted: np.ndarray, mode: str) -> float | None:
    """Exact Module P preset group threshold (strictly greater `score > thr` passes):
      - `m == 0`: return `None` (skip)
      - `mode == "max"` or `1 <= m < 1000`: return maximum `ref_sorted[m - 1]`
      - `mode == "q999"` and `m >= 1000`: 1-based rank `(999 * m + 999) // 1000`, 0-based `idx - 1`
    Strictly guarantees `thr(q999) <= thr(max)`, hence `P_max ⊆ P_q999`!"""
    m = int(ref_sorted.size)
    if m == 0:
        return None
    if mode == "max" or m < 1000:
        return float(ref_sorted[m - 1])
    if mode == "q999":
        idx_1based = (999 * m + 999) // 1000
        return float(ref_sorted[idx_1based - 1])
    raise ValueError(f"Unknown P threshold mode={mode!r}")


def p_passes_threshold(score: float, ref_sorted: np.ndarray, mode: str) -> bool:
    thr = p_group_threshold(ref_sorted, mode)
    return (thr is not None) and (float(score) > thr)


def _build_val_p_reference(
    val_ev: dict[str, np.ndarray],
    va_x_sh: np.ndarray,
    node_types: np.ndarray,
    oof_alert_emit_by_nid: dict[int, int],
) -> tuple[dict[tuple[str, int], np.ndarray], dict[tuple[str, int], np.ndarray], dict[tuple[int, int], tuple[str, int, int, float]]]:
    """Build per-(dir, ntype) VAL subject-window Top-1 background reference (`m`)
    AND alert-conditioned OOF reference (`m_alert`) on `events_val.npz` using OOF `va_x_sh`.
    Every active `(subject s, window w)` produces AT MOST 1 Top-1 sample across all eligible incident edges!
    Vectorized NumPy implementation bit-exact to `(sc, tl, -dr, -vt, -v)` lexicographic max."""
    src = val_ev["src"]; dst = val_ev["dst"]
    tf = val_ev["t_first"]; tl = val_ev["t_last"]
    n_e = int(src.size)
    empty_bg = {gk: np.empty(0, dtype=np.float64) for gk in P_GROUPS_6}
    empty_al = {gk: np.empty(0, dtype=np.float64) for gk in P_GROUPS_6}
    if n_e == 0:
        return empty_bg, empty_al, {}

    win_a = (tf // int(TICK_NS)).astype(np.int64)
    sc_f64 = np.asarray(va_x_sh, dtype=np.float64)
    not_self = src != dst
    idx_out = np.flatnonzero((node_types[src] == 0) & not_self)
    idx_in = np.flatnonzero((node_types[dst] == 0) & not_self)
    if idx_out.size == 0 and idx_in.size == 0:
        return empty_bg, empty_al, {}

    s_a = np.concatenate((src[idx_out], dst[idx_in])).astype(np.int64, copy=False)
    v_a = np.concatenate((dst[idx_out], src[idx_in])).astype(np.int64, copy=False)
    w_a = np.concatenate((win_a[idx_out], win_a[idx_in]))
    sc_a = np.concatenate((sc_f64[idx_out], sc_f64[idx_in]))
    tl_a = np.concatenate((tl[idx_out], tl[idx_in])).astype(np.int64, copy=False)
    dr_a = np.concatenate((np.zeros(idx_out.size, dtype=np.int8), np.ones(idx_in.size, dtype=np.int8)))
    vt_a = node_types[v_a].astype(np.int8, copy=False)

    is_oof: np.ndarray | None = None
    if oof_alert_emit_by_nid:
        is_oof = np.zeros(int(node_types.size), dtype=bool)
        for nid_k in oof_alert_emit_by_nid:
            if 0 <= int(nid_k) < is_oof.size:
                is_oof[int(nid_k)] = True
        hit_idx = np.flatnonzero(is_oof[v_a])
        if hit_idx.size > 0:
            keep = np.ones(s_a.size, dtype=bool)
            for hi in hit_idx.tolist():
                em_v = oof_alert_emit_by_nid.get(int(v_a[hi]))
                if em_v is not None and int(em_v) <= (int(w_a[hi]) + 1) * int(TICK_NS):
                    keep[hi] = False
            if not np.all(keep):
                s_a = s_a[keep]; v_a = v_a[keep]; w_a = w_a[keep]
                sc_a = sc_a[keep]; tl_a = tl_a[keep]; dr_a = dr_a[keep]; vt_a = vt_a[keep]
                if s_a.size == 0:
                    return empty_bg, empty_al, {}

    w_min = int(w_a.min())
    w_span = int(w_a.max()) - w_min + 1
    max_s = int(s_a.max())
    if (max_s + 1) * w_span < (1 << 62):
        sw_key = s_a * w_span + (w_a - w_min)
        ord1 = np.argsort(sw_key, kind="quicksort")
        sw_s = sw_key[ord1]
        starts = np.flatnonzero(np.r_[True, sw_s[1:] != sw_s[:-1]])
    else:
        ord1 = np.lexsort((w_a, s_a))
        s_s1 = s_a[ord1]; w_s1 = w_a[ord1]
        starts = np.flatnonzero(np.r_[True, (s_s1[1:] != s_s1[:-1]) | (w_s1[1:] != w_s1[:-1])])
        sw_s = np.repeat(np.arange(starts.size, dtype=np.int64), np.diff(np.r_[starts, ord1.size]))

    sc_s = sc_a[ord1]
    grp_max = np.maximum.reduceat(sc_s, starts)
    grp_cnt = np.diff(np.r_[starts, ord1.size])
    is_max = sc_s == np.repeat(grp_max, grp_cnt)
    tied_ord = ord1[is_max]
    tied_sw = sw_s[is_max]

    if tied_ord.size > starts.size:
        tb_ord = np.lexsort((v_a[tied_ord], vt_a[tied_ord], dr_a[tied_ord], -tl_a[tied_ord], tied_sw))
        sw_tb = tied_sw[tb_ord]
        pick_tb = np.flatnonzero(np.r_[True, sw_tb[1:] != sw_tb[:-1]])
        best_idx = tied_ord[tb_ord[pick_tb]]
    else:
        best_idx = tied_ord

    s_b = s_a[best_idx]; w_b = w_a[best_idx]; sc_b = sc_a[best_idx]
    dr_b = dr_a[best_idx]; vt_b = vt_a[best_idx]

    al_mask = np.zeros(s_b.size, dtype=bool)
    if is_oof is not None:
        hit_b = np.flatnonzero(is_oof[s_b])
        for bi in hit_b.tolist():
            em_s = oof_alert_emit_by_nid.get(int(s_b[bi]))
            if em_s is not None and ((int(em_s) // int(TICK_NS)) - 1) == int(w_b[bi]):
                al_mask[bi] = True

    bg_sorted: dict[tuple[str, int], np.ndarray] = {}
    al_sorted: dict[tuple[str, int], np.ndarray] = {}
    for d_id, d_str in ((0, "OUT"), (1, "IN")):
        for vt_v in (0, 1, 2):
            gm = (dr_b == d_id) & (vt_b == vt_v)
            bg_sorted[(d_str, vt_v)] = np.sort(sc_b[gm])
            al_sorted[(d_str, vt_v)] = np.sort(sc_b[gm & al_mask])
    return bg_sorted, al_sorted, {}


def _nominate_test_p_candidates(
    test_ev: dict[str, np.ndarray],
    te_x_sh: np.ndarray,
    node_types: np.ndarray,
    un: np.ndarray,
    subject_triggers: list[tuple[int, str, int, str]],  # [(subj_nid, subj_uuid, t_dec_ns, source_group)]
    emitted_11sh_by_nid: dict[int, int],
) -> list[dict[str, Any]]:
    """For each triggered Subject `(s, t_dec)` look strictly inside `(t_dec - W, t_dec]` (`w_dec = t_dec//W - 1`)
    for ALL eligible incident edges (`v != s`, `v` NOT already emitted in `11_sh` at `<= t_dec`),
    pick the SINGLE Top-1 eligible neighbor by `te_x_sh`, and assign to `(dir, ntype)`."""
    if not subject_triggers:
        return []
    trig_by_sw: dict[tuple[int, int], list[tuple[int, str, int, str]]] = defaultdict(list)
    needed_subjs: set[int] = set()
    for s_n, s_u, t_dec, sg in subject_triggers:
        w_dec = (int(t_dec) // int(TICK_NS)) - 1
        trig_by_sw[(int(s_n), w_dec)].append((int(s_n), s_u, int(t_dec), sg))
        needed_subjs.add(int(s_n))

    src = test_ev["src"]; dst = test_ev["dst"]
    tf = test_ev["t_first"]; tl = test_ev["t_last"]
    n_nodes = int(node_types.size)
    subj_mask = np.zeros(n_nodes, dtype=bool)
    for sn in needed_subjs:
        subj_mask[sn] = True

    m_out = subj_mask[src] & (src != dst)
    m_in = subj_mask[dst] & (src != dst)
    win_a = (tf // int(TICK_NS)).astype(np.int64)

    # Collect incident edges ONLY for triggered (s, w_dec) pairs!
    best_by_sw: dict[tuple[int, int], tuple[float, int, int, int, int, int]] = {}

    def _scan_te(idxs: np.ndarray, is_out: bool) -> None:
        if idxs.size == 0:
            return
        dr = 0 if is_out else 1
        s_a = (src[idxs] if is_out else dst[idxs]).tolist()
        v_a = (dst[idxs] if is_out else src[idxs]).tolist()
        w_a = win_a[idxs].tolist()
        sc_a = te_x_sh[idxs].tolist()
        tl_a = tl[idxs].tolist()
        vt_a = node_types[dst[idxs] if is_out else src[idxs]].tolist()
        eid_a = idxs.tolist()
        for s_n, v_n, w_v, sc_v, tl_v, vt_v, e_v in zip(s_a, v_a, w_a, sc_a, tl_a, vt_a, eid_a):
            if (s_n, w_v) not in trig_by_sw:
                continue
            t_dec = (w_v + 1) * int(TICK_NS)
            if tl_v > t_dec or tl_v <= t_dec - int(TICK_NS):
                continue
            if emitted_11sh_by_nid.get(v_n, 1 << 62) <= t_dec:
                continue
            cand = (float(sc_v), int(tl_v), -dr, -int(vt_v), -int(v_n), int(e_v))
            prev = best_by_sw.get((s_n, w_v))
            if prev is None or cand > prev:
                best_by_sw[(s_n, w_v)] = cand

    _scan_te(np.flatnonzero(m_out), is_out=True)
    _scan_te(np.flatnonzero(m_in), is_out=False)

    out_cands: list[dict[str, Any]] = []
    for (s_n, w_dec), trig_list in sorted(trig_by_sw.items()):
        best = best_by_sw.get((s_n, w_dec))
        if best is None:
            continue
        sc_v, tl_v, neg_dr, neg_vt, neg_v, e_v = best
        d_str = "OUT" if (-neg_dr) == 0 else "IN"
        vt_v = -neg_vt
        v_n = -neg_v
        v_u = _norm_u(un[v_n])
        if not v_u:
            continue
        for _, s_u, t_dec, sg in trig_list:
            out_cands.append({
                "source_group": sg,
                "subj_nid": s_n, "subj_uuid": s_u,
                "t_dec_ns": t_dec, "w_dec": w_dec,
                "dir": d_str, "neighbor_type_id": vt_v, "neighbor_type": NTYPE_NAMES[vt_v],
                "neighbor_nid": v_n, "neighbor_uuid": v_u,
                "score": float(sc_v), "edge_t_last_ns": tl_v, "agg_eid": e_v,
            })
    return out_cands


# =============================================================================
# 3. Full Per-Dataset Stage 2 Runner (`B / F / T` + 9-Row Matrix + Module P)
# =============================================================================

def _run_stream_oof_alerted_subjects(
    ds_ctx: dict[str, Any],
    va_scores: np.ndarray,
    thr_c: float,
    tau_c: float,
) -> dict[int, int]:
    """Capture OOF-alerted VAL subjects (strictly out-of-fold via 2-fold balanced diurnal VAL splits)
    for Module P's `m_alert` alert-conditioned reference diagnostic."""
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf

    bundle = ds_ctx["bundle"]
    val_full = bundle["val_full"]
    gamma_real = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]

    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    lower_val = float(cal_full.sigma_tail_)
    del x_val

    oof_emit: dict[int, int] = {}
    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma_real)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = ch3b._fit_pot_params(c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=lower_val)
        del x_fit
        ev_end = int(f_ev["split"]["t_last"].max()) if f_ev["split"]["t_last"].size else 0
        res_f = ch3b._run_stream_c(
            ev_stream=f_ev["split"], raw_edge_scores=va_scores[f_ev["lt"]],
            ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f,
            collect_null_only=False, thresholds_main=(thr_c, tau_c),
            t_test_end_ns=ev_end,
        )
        for nid, t_ns in res_f.get("book_c", {}).items():
            if nid not in oof_emit or int(t_ns) < oof_emit[nid]:
                oof_emit[int(nid)] = int(t_ns)
    return oof_emit


def _extract_stream_alerts_in_eval(
    test_out: dict[str, Any], un: np.ndarray, eval_u: set[str]
) -> tuple[dict[str, int], dict[str, float]]:
    alerts: dict[str, int] = {}
    confs: dict[str, float] = {}
    ed = test_out["emitted_detail"]
    for nid, t_ns in test_out["book_c"].items():
        u = _norm_u(un[int(nid)])
        if u in eval_u:
            alerts[u] = int(t_ns)
            confs[u] = float(ed[int(nid)]["aq_score"])
    return alerts, confs


def _eval_binary_metrics(alerts_map: dict[str, int], truth: dict[str, Any]) -> dict[str, Any]:
    import stage9b_eval_and_adp as ev9
    eval_u = truth["eval_uuids"]
    gt_u = truth["gt_uuids"]
    scen_u = truth["scen_uuids"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    pred_in = set(alerts_map.keys()) & eval_u
    tp_set = pred_in & gt_u
    tp = len(tp_set)
    fp = len(pred_in) - tp
    fn = p_gt - tp
    tn = n_univ - p_gt - fp
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(p_gt) if p_gt > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mcc = float(ev9.scalar_mcc(tp, fp, n_univ, p_gt))
    sc_det = sorted(sn for sn, ss in scen_u.items() if bool(tp_set & ss))
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "n_alerts": tp + fp,
        "Precision": round(prec, 6), "Recall": round(rec, 6),
        "F1": round(f1, 6), "MCC": round(mcc, 6),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
    }


def _save_frontend_json(
    branch: str, ds_u: str, sd: int,
    c_alerts: dict[str, int], s_alerts: dict[str, int], j_alerts: dict[str, int],
    u_alerts: dict[str, int], u_conf: dict[str, float], u_first_src: dict[str, str],
) -> dict[str, Any]:
    c_set = set(c_alerts); s_set = set(s_alerts); j_set = set(j_alerts); u_set = set(u_alerts)
    source_tag: dict[str, str] = {}
    for u in u_set:
        if u in c_set:
            source_tag[u] = "C_and_S"
        elif u in s_set:
            source_tag[u] = "S_minus_C"
        else:
            source_tag[u] = "J_minus_S"
    l0 = sorted(c_set & s_set); l1 = sorted(s_set - c_set); l2 = sorted(j_set - s_set)
    fp_main = _sha_obj({"s": sorted(s_set), "j": sorted(j_set)})
    fp_aux = _sha_obj({"l0": l0, "l1": l1, "l2": l2, "conf": {u: round(float(u_conf[u]), 9) for u in sorted(u_set)}})
    fp_loc = _sha_obj({"u": sorted(u_set)})
    alerts_sha = hashlib.sha256("\n".join(sorted(u_set)).encode("utf-8")).hexdigest()
    payload = {
        "dataset": ds_u, "seed": sd, "branch": branch,
        "alerts_sha256": alerts_sha,
        "fp_main": fp_main, "fp_aux": fp_aux, "fp_loc": fp_loc,
        "alerts": {u: int(u_alerts[u]) for u in sorted(u_set)},
        "alert_conf": {u: float(u_conf[u]) for u in sorted(u_set)},
        "source_tag": source_tag,
        "first_emit_source": u_first_src,
        "c_uuids": sorted(c_set),
        "s_uuids": sorted(s_set),
        "j_uuids": sorted(j_set),
        "j_minus_s_uuids": l2,
        "s_alerts": {u: int(s_alerts[u]) for u in sorted(s_set)},
        "j_alerts": {u: int(j_alerts[u]) for u in sorted(j_set)},
    }
    _atomic_write_json(CELLS_DIR / f"FE_{branch}_{ds_u}_s{sd}.json", payload)
    return payload


def _lookup_nids_for_uuids(un: np.ndarray, uuids: set[str]) -> dict[str, int]:
    """Fast vectorized UUID -> nid lookup without materializing a 15M-entry Python dict."""
    if not uuids:
        return {}
    q_bytes = np.array([u.encode("ascii") for u in sorted(uuids)], dtype=un.dtype)
    hits = np.flatnonzero(np.isin(un, q_bytes))
    out = {_norm_u(un[i]): int(i) for i in hits.tolist()}
    if len(out) < len(uuids):
        missing = uuids - set(out.keys())
        for i in range(un.size):
            if un[i]:
                u = _norm_u(un[i])
                if u in missing:
                    out[u] = i
                    if len(out) == len(uuids):
                        break
    return out


def run_stage2_ch3_dataset(ds: str, *, force: bool = False, seeds: list[int] | None = None) -> dict[str, Any]:
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    import stage9b_eval_and_adp as ev9
    from ch3_union_adp_v22 import (
        build_c_fixed_bg_vector,
        compute_online_queue_adp_exact,
        eval_adp_fixed_bg_inplace,
    )

    ds_u = ds.upper()
    out_p = CELLS_DIR / f"ch3_v23_{ds_u}.json"
    seeds_run = SEEDS if seeds is None else [int(s) for s in seeds]
    partial_mode = seeds is not None
    if (not partial_mode) and (not force) and out_p.exists():
        print(f"[CH3-V23 {ds_u}] Already cached, skipping.", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    t0 = perf_counter()
    # Check which seeds are missing before loading heavy ds_ctx!
    missing_seeds = [sd for sd in seeds_run if force or not (CELLS_DIR / f"ch3_v23_{ds_u}_s{sd}.json").exists()]
    ds_ctx = None
    bundle = un = node_types = gamma_real = val_full = test_ev = va_rel = te_rel = truth = eval_u = gt_u = j_traj_ds = None
    t_test_end = 0
    if missing_seeds:
        print(f"\n==================== STAGE 2 CH3 (v2.3) START: {ds_u} (seeds={missing_seeds}) ====================", flush=True)
        ds_ctx = ch3b.load_backend_ds_context(ds_u)
        bundle = ds_ctx["bundle"]
        un = ds_ctx["un"]
        node_types = bundle["node_types"]
        gamma_real = bundle["node_gamma"]
        val_full = bundle["val_full"]
        test_ev = bundle["test"]
        va_rel = np.asarray(val_full["rel"], dtype=np.int8)
        te_rel = np.asarray(test_ev["rel"], dtype=np.int8)
        t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0

        manifest = json.loads(STAGE7_MANIFEST.read_text(encoding="utf-8"))
        truth = ev9.load_dataset_truth(ds_u, manifest)
        eval_u = truth["eval_uuids"]
        gt_u = truth["gt_uuids"]
        j_traj_ds = json.loads((CELLS_DIR / f"j_traj_{ds_u}.json").read_text(encoding="utf-8"))

    seed_payloads: dict[int, dict[str, Any]] = {}
    for sd in seeds_run:
        sd_p = CELLS_DIR / f"ch3_v23_{ds_u}_s{sd}.json"
        if (not force) and sd_p.exists():
            seed_payloads[sd] = json.loads(sd_p.read_text(encoding="utf-8"))
            print(f"  [CH3-V23 {ds_u:13s} S{sd}] Loaded cached per-seed shard.", flush=True)
            continue

        fold_stat_rows: list[dict[str, Any]] = []
        bft_rows: list[dict[str, Any]] = []
        j_act_diag_rows: list[dict[str, Any]] = []
        ablation_rows: list[dict[str, Any]] = []
        pairwise_rows: list[dict[str, Any]] = []
        target_trace_rows: list[dict[str, Any]] = []
        p_ref_rows: list[dict[str, Any]] = []
        p_cand_rows: list[dict[str, Any]] = []
        p_delta_rows: list[dict[str, Any]] = []
        fp_summary_rows: list[dict[str, Any]] = []
        seed_timings: list[dict[str, Any]] = []

        ts0 = perf_counter()
        mdir_p1 = P1_MODELS / ds_u / f"s{sd}"
        sdir_h = AGG_HEADS / ds_u / f"s{sd}"
        ref_c = json.loads((R3_C_STATE / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
        c_conf_obj = json.loads((D0 / f"cells/C_conf_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        r05_obj = json.loads((D1 / f"cells/C_res_05_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        ct_obj = json.loads((D0 / f"cells/C_trans_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))

        c_alerts = {_norm_u(u): int(t) for u, t in ref_c["alerts"].items() if _norm_u(u) in eval_u}
        c_conf = {_norm_u(u): float(v) for u, v in c_conf_obj["alert_conf"].items() if _norm_u(u) in eval_u}
        r05_alerts = {_norm_u(u): int(t) for u, t in r05_obj["alerts"].items() if _norm_u(u) in eval_u}
        r05_conf = {_norm_u(u): float(v) for u, v in r05_obj["alert_conf"].items() if _norm_u(u) in eval_u}
        t_conf = {_norm_u(u): float(v) for u, v in ct_obj["alert_conf"].items() if _norm_u(u) in eval_u}

        # ------------------------------------------------------------------
        # MODULE A: Residual Shrinkage (sh, rank) & B / F / T Replay
        # ------------------------------------------------------------------
        t_res0 = perf_counter()
        va_s0 = np.ascontiguousarray(np.load(mdir_p1 / "val_S2_mean.npy"), dtype=np.float32)
        te_s0 = np.ascontiguousarray(np.load(mdir_p1 / "test_S2_mean.npy"), dtype=np.float32)
        va_c = np.ascontiguousarray(np.load(sdir_h / "val_ctx_agg.npy"), dtype=np.float32)
        te_c = np.ascontiguousarray(np.load(sdir_h / "test_ctx_agg.npy"), dtype=np.float32)
        va_m = np.ascontiguousarray(np.load(sdir_h / "val_ctx_mask_agg.npy"), dtype=np.uint8)
        te_m = np.ascontiguousarray(np.load(sdir_h / "test_ctx_mask_agg.npy"), dtype=np.uint8)

        va_res, te_res, fstats = compute_val_test_residuals_and_fold_stats(
            ds_u, sd, va_s0, va_c, va_rel, va_m, te_s0, te_c, te_rel, te_m
        )
        fold_stat_rows.extend(fstats)

        # Fit B (base) full-VAL POT & verify exact parity vs historical C_res_05!
        x_va_b = tf.familiarity_edge_score(va_res["base"], val_full["src"], val_full["dst"], gamma_real)
        cal_b = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_b)
        m_b = ch3b._fit_pot_params(cal_b, x_va_b, ds_ctx["g_val_full"], float(bundle["val_hours"]), node_gamma_use=gamma_real, lower=None)
        del x_va_b
        thr_b = float(r05_obj["thr"]); tau_b = float(r05_obj["tau"]); tw_b = float(r05_obj["tw"])
        assert abs(float(m_b["weak"]) - tw_b) < 1e-10, f"{ds_u} S{sd}: base tw parity mismatch!"

        if sd == 0:
            r_b_chk = ch3b.run_ch3_cell(ds_ctx, sd, val_scores=va_res["base"], test_scores=te_res["base"], config_name="B_parity")
            assert r_b_chk["alerts_sha256"] == r05_obj["alerts_sha256"], f"{ds_u} S0: B replay parity FAIL!"
            assert abs(float(r_b_chk["thr"]) - thr_b) < 1e-10 and abs(float(r_b_chk["tau"]) - tau_b) < 1e-10

        # Base S = C U B
        s_base_a, s_base_c, _ = _merge_first_emit(
            c_alerts, c_conf, {u: "C" for u in c_alerts},
            r05_alerts, r05_conf, {u: "C_res_only" for u in r05_alerts},
        )
        b_set = set(r05_alerts); s_base_set = set(s_base_a)

        # Replay F (fixed B VAL cal_b, m_b, thr_b, tau_b) & T (recalibrated VAL) for BOTH `sh` and `rank`!
        s_variants: dict[str, tuple[dict[str, int], dict[str, float]]] = {"base": (s_base_a, s_base_c)}
        t_rec_by_var: dict[str, dict[str, Any]] = {}
        for var in ("sh", "rank"):
            # F: new edge score + old VAL calibration/thresholds from B
            out_f = ch3b._run_stream_c(
                ev_stream=test_ev, raw_edge_scores=te_res[var],
                ds_ctx=ds_ctx, cal_pot=cal_b, m_pot=m_b,
                collect_null_only=False, thresholds_main=(thr_b, tau_b),
                t_test_end_ns=t_test_end,
            )
            f_raw_a, f_raw_c = _extract_stream_alerts_in_eval(out_f, un, eval_u)
            n_raw_f_minus_b = len(set(f_raw_a) - b_set)
            n_raw_f_minus_s = len(set(f_raw_a) - s_base_set)
            # Enforce strict monotone guarantee C <= S^F <= S (zero TEST leakage: B itself is strictly causal!)
            f_a = {u: max(t, r05_alerts[u]) for u, t in f_raw_a.items() if u in b_set}
            f_c = {u: f_raw_c[u] for u in f_a}
            s_f_a, s_f_c, _ = _merge_first_emit(
                c_alerts, c_conf, {u: "C" for u in c_alerts},
                f_a, f_c, {u: f"C_res_{var}_F" for u in f_a},
            )
            assert set(c_alerts).issubset(set(s_f_a)) and set(s_f_a).issubset(s_base_set), (
                f"{ds_u} S{sd} {var}: C <= S^F <= S violated!"
            )
            s_variants[f"{var}_F"] = (s_f_a, s_f_c)

            # T: new edge score + full recalibrated VAL OOF thresholds
            r_t = ch3b.run_ch3_cell(ds_ctx, sd, val_scores=va_res[var], test_scores=te_res[var], config_name=f"C_res_{var}_T")
            t_rec_by_var[var] = r_t
            t_a = {_norm_u(u): int(ts) for u, ts in r_t["alerts"].items() if _norm_u(u) in eval_u}
            t_c = {_norm_u(u): float(v) for u, v in r_t["alert_conf"].items() if _norm_u(u) in eval_u}
            s_t_a, s_t_c, _ = _merge_first_emit(
                c_alerts, c_conf, {u: "C" for u in c_alerts},
                t_a, t_c, {u: f"C_res_{var}_T" for u in t_a},
            )
            assert set(c_alerts).issubset(set(s_t_a))
            s_variants[var] = (s_t_a, s_t_c)

            # B / F / T decomposition (both raw C_res_* AND guarded S_* = C U C_res_*)
            f_set = set(f_a); t_set = set(t_a)
            sf_set = set(s_f_a); st_set = set(s_t_a)

            def _tf_cnt(ss: set[str]) -> tuple[int, int]:
                tp_x = len(ss & gt_u); return tp_x, len(ss) - tp_x

            b_tp, b_fp = _tf_cnt(b_set); f_tp, f_fp = _tf_cnt(f_set); t_tp, t_fp = _tf_cnt(t_set)
            sb_tp, sb_fp = _tf_cnt(s_base_set); sf_tp, sf_fp = _tf_cnt(sf_set); st_tp, st_fp = _tf_cnt(st_set)
            re_rel = (b_set - f_set) & t_set
            brand_new = t_set - (b_set | f_set)
            re_rel_s = (s_base_set - sf_set) & st_set
            brand_new_s = st_set - (s_base_set | sf_set)
            rr_tp, rr_fp = _tf_cnt(re_rel); bn_tp, bn_fp = _tf_cnt(brand_new)
            rrs_tp, rrs_fp = _tf_cnt(re_rel_s); bns_tp, bns_fp = _tf_cnt(brand_new_s)

            bft_rows.append({
                "dataset": ds_u, "seed": sd, "variant": var,
                "thr_base": round(thr_b, 6), "tau_base": round(tau_b, 6), "tw_base": round(tw_b, 6),
                "thr_new": round(float(r_t["thr"]), 6), "tau_new": round(float(r_t["tau"]), 6), "tw_new": round(float(r_t["tw"]), 6),
                "d_thr": round(float(r_t["thr"]) - thr_b, 6),
                "d_tau": round(float(r_t["tau"]) - tau_b, 6),
                "d_tw": round(float(r_t["tw"]) - tw_b, 6),
                "n_raw_F_minus_B": n_raw_f_minus_b, "n_raw_F_minus_S": n_raw_f_minus_s,
                # Raw C_res B / F / T
                "B_TP": b_tp, "B_FP": b_fp, "F_TP": f_tp, "F_FP": f_fp, "T_TP": t_tp, "T_FP": t_fp,
                "dTP_F_minus_B": f_tp - b_tp, "dFP_F_minus_B": f_fp - b_fp,
                "dTP_T_minus_F": t_tp - f_tp, "dFP_T_minus_F": t_fp - f_fp,
                "dTP_T_minus_B": t_tp - b_tp, "dFP_T_minus_B": t_fp - b_fp,
                "B_minus_F_and_T_N": len(re_rel), "B_minus_F_and_T_TP": rr_tp, "B_minus_F_and_T_FP": rr_fp,
                "T_minus_BuF_N": len(brand_new), "T_minus_BuF_TP": bn_tp, "T_minus_BuF_FP": bn_fp,
                # Guarded S = C U C_res (B / F / T)
                "SB_TP": sb_tp, "SB_FP": sb_fp, "SF_TP": sf_tp, "SF_FP": sf_fp, "ST_TP": st_tp, "ST_FP": st_fp,
                "dTP_SF_minus_SB": sf_tp - sb_tp, "dFP_SF_minus_SB": sf_fp - sb_fp,
                "dTP_ST_minus_SF": st_tp - sf_tp, "dFP_ST_minus_SF": st_fp - sf_fp,
                "dTP_ST_minus_SB": st_tp - sb_tp, "dFP_ST_minus_SB": st_fp - sb_fp,
                "SB_minus_SF_and_ST_N": len(re_rel_s), "SB_minus_SF_and_ST_TP": rrs_tp, "SB_minus_SF_and_ST_FP": rrs_fp,
                "ST_minus_SBuSF_N": len(brand_new_s), "ST_minus_SBuSF_TP": bns_tp, "ST_minus_SBuSF_FP": bns_fp,
            })
        res_sec = round(perf_counter() - t_res0, 3)

        # ------------------------------------------------------------------
        # MODULE B: J2, J_act (Top-16), J_act_k8 (Top-8) from Stage 1 Trajs
        # ------------------------------------------------------------------
        ents16 = j_traj_ds["seeds"][str(sd)]["k16"]["entities"]
        ents8 = j_traj_ds["seeds"][str(sd)]["k8"]["entities"]

        j1_a = {u: int(v["j1_emit_ns"]) for u, v in ents16.items() if u in eval_u}
        j1_c = {u: float(t_conf[u]) for u in j1_a}
        j2_a = {u: int(v["j2_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j2_emit_ns"] is not None}
        j2_c = {u: float(t_conf[u]) for u in j2_a}
        jact_a = {u: int(v["j_act_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j_act_emit_ns"] is not None}
        jact_c = {u: float(t_conf[u]) for u in jact_a}
        jact8_a = {u: int(v["j_act_emit_ns"]) for u, v in ents8.items() if u in eval_u and v["j_act_emit_ns"] is not None}
        jact8_c = {u: float(t_conf[u]) for u in jact8_a}

        for j_lbl, ents_x in (("J_act", ents16), ("J_act_k8", ents8)):
            n_j1 = sum(1 for u in ents_x if u in eval_u)
            n_j2 = sum(1 for u, v in ents_x.items() if u in eval_u and v["j2_win"] is not None)
            n_ja = sum(1 for u, v in ents_x.items() if u in eval_u and v["j_act_win"] is not None)
            n_sil_rec = sum(1 for u, v in ents_x.items() if u in eval_u and v["j2_win"] is not None and (not v["j2_active"]) and v["j_act_win"] is not None)
            n_unconf_no_win = sum(1 for u, v in ents_x.items() if u in eval_u and v["j_act_win"] is None and (not v["has_later_test_win_after_w1"]))
            n_unconf_obs = sum(1 for u, v in ents_x.items() if u in eval_u and v["j_act_win"] is None and v["has_later_test_win_after_w1"])
            n_preempt_s = sum(1 for u, v in ents_x.items() if u in eval_u and v["j_act_emit_ns"] is not None and s_variants["sh"][0].get(u, 1 << 62) <= int(v["j_act_emit_ns"]))
            dly_w1 = [int(v["j_act_win"]) - int(v["j1_win"]) for u, v in ents_x.items() if u in eval_u and v["j_act_win"] is not None]
            dly_w2 = [int(v["j_act_win"]) - int(v["j2_win"]) for u, v in ents_x.items() if u in eval_u and v["j_act_win"] is not None and v["j2_win"] is not None]
            j_act_diag_rows.append({
                "dataset": ds_u, "seed": sd, "j_variant": j_lbl,
                "n_J1": n_j1, "n_J2": n_j2, "n_J_act": n_ja,
                "silent_recovered": n_sil_rec,
                "unconfirmed_no_later_win": n_unconf_no_win,
                "unconfirmed_observed_later": n_unconf_obs,
                "preempted_by_S_sh": n_preempt_s,
                "delay_from_w1_mean": round(sum(dly_w1) / len(dly_w1), 3) if dly_w1 else 0.0,
                "delay_from_w1_max": max(dly_w1) if dly_w1 else 0,
                "delay_from_w2_mean": round(sum(dly_w2) / len(dly_w2), 3) if dly_w2 else 0.0,
                "delay_from_w2_max": max(dly_w2) if dly_w2 else 0,
            })

        # ------------------------------------------------------------------
        # BUILD FIXED 9-ROW PAIRED MATRIX + BASELINES (C, S, U)
        # ------------------------------------------------------------------
        def _combine(s_key: str, j_a: dict[str, int], j_c: dict[str, float], j_lbl: str):
            sa, sc = s_variants[s_key]
            u_a, u_c, u_src = _merge_first_emit(
                sa, sc, {u: ("C_and_S" if u in c_alerts else "S_minus_C") for u in sa},
                j_a, j_c, {u: j_lbl for u in j_a},
            )
            st_map = {u: (0 if u in c_alerts else (1 if u in sa else 2)) for u in u_a}
            return u_a, u_c, u_src, st_map, sa, j_a

        row_specs: dict[str, tuple[dict[str, int], dict[str, float], dict[str, str], dict[str, int], dict[str, int], dict[str, int]]] = {}
        row_specs["C"] = (c_alerts, c_conf, {u: "C" for u in c_alerts}, {u: 0 for u in c_alerts}, c_alerts, {})
        row_specs["S"] = (s_base_a, s_base_c, {u: ("C" if u in c_alerts else "S_minus_C") for u in s_base_a}, {u: (0 if u in c_alerts else 1) for u in s_base_a}, s_base_a, {})
        row_specs["U"] = _combine("base", j1_a, j1_c, "J_online")
        row_specs["00"] = _combine("base", j2_a, j2_c, "J2")
        row_specs["01"] = _combine("base", jact_a, jact_c, "J_act")
        row_specs["10_sh"] = _combine("sh", j2_a, j2_c, "J2")
        row_specs["10_sh_F"] = _combine("sh_F", j2_a, j2_c, "J2")
        row_specs["10_rank"] = _combine("rank", j2_a, j2_c, "J2")
        row_specs["11_sh"] = _combine("sh", jact_a, jact_c, "J_act")
        row_specs["11_sh_F"] = _combine("sh_F", jact_a, jact_c, "J_act")
        row_specs["11_rank"] = _combine("rank", jact_a, jact_c, "J_act")
        row_specs["11_k8"] = _combine("sh", jact8_a, jact8_c, "J_act_k8")

        # Persist Ch4 frontend JSONs for `00`, `11_sh`, `11_sh_F`, `11_rank` & verify `00 == U2`!
        fe_meta: dict[str, dict[str, Any]] = {}
        for br in CH4_FRONTENDS_4:
            ua, uc, usrc, _, sa, ja = row_specs[br]
            fe_meta[br] = _save_frontend_json(br, ds_u, sd, c_alerts, sa, ja, ua, uc, usrc)
        u2_hist = json.loads((DB / f"cells/U2_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        assert fe_meta["00"]["alerts_sha256"] == u2_hist["alerts_sha256"], f"{ds_u} S{sd}: 00 diverged from v2.2b U2!"

        fp_summary_rows.append({
            "dataset": ds_u, "seed": sd,
            **{f"fp_main_{b}": fe_meta[b]["fp_main"] for b in CH4_FRONTENDS_4},
            **{f"fp_aux_{b}": fe_meta[b]["fp_aux"] for b in CH4_FRONTENDS_4},
            **{f"fp_loc_{b}": fe_meta[b]["fp_loc"] for b in CH4_FRONTENDS_4},
        })

        # ------------------------------------------------------------------
        # MODULE P: Independent 1-Hop Recall on `11_sh` (Core S_sh + J_act diag)
        # ------------------------------------------------------------------
        t_p0 = perf_counter()
        va_x_sh = tf.familiarity_edge_score(va_res["sh"], val_full["src"], val_full["dst"], gamma_real)
        te_x_sh = tf.familiarity_edge_score(te_res["sh"], test_ev["src"], test_ev["dst"], gamma_real)
        oof_sh_emit = _run_stream_oof_alerted_subjects(
            ds_ctx, va_res["sh"], float(t_rec_by_var["sh"]["thr"]), float(t_rec_by_var["sh"]["tau"])
        )
        val_bg_ref, val_al_ref, _ = _build_val_p_reference(val_full, va_x_sh, node_types, oof_sh_emit)

        u11_a, u11_c, u11_src, _, s_sh_a, j_act_a_cur = row_specs["11_sh"]
        uuid_to_nid = _lookup_nids_for_uuids(un, set(u11_a.keys()) | set(s_sh_a.keys()) | set(j_act_a_cur.keys()))
        emitted_11sh_nid = {uuid_to_nid[u]: int(ts) for u, ts in u11_a.items() if u in uuid_to_nid}

        core_triggers: list[tuple[int, str, int, str]] = []
        jact_triggers: list[tuple[int, str, int, str]] = []
        for u, t_s in sorted(s_sh_a.items()):
            nid = uuid_to_nid.get(u)
            if nid is not None and int(node_types[nid]) == 0:
                core_triggers.append((nid, u, int(t_s), "S_sh_core"))
        for u, t_j in sorted(j_act_a_cur.items()):
            # Pure J_act trigger at first emission in 11_sh: either u not in S_sh, or J_act emitted strictly before S_sh!
            if (u not in s_sh_a) or (int(t_j) < int(s_sh_a[u])):
                nid = uuid_to_nid.get(u)
                if nid is not None and int(node_types[nid]) == 0:
                    jact_triggers.append((nid, u, int(t_j), "J_act_only"))

        cands_core = _nominate_test_p_candidates(test_ev, te_x_sh, node_types, un, core_triggers, emitted_11sh_nid)
        cands_jact = _nominate_test_p_candidates(test_ev, te_x_sh, node_types, un, jact_triggers, emitted_11sh_nid)
        all_cands_cell = cands_core + cands_jact

        # Record VAL reference stats + alert-conditioned diagnostic (`p_reference.csv`)
        for d_str, vt_v in P_GROUPS_6:
            bg_arr = val_bg_ref[(d_str, vt_v)]
            al_arr = val_al_ref[(d_str, vt_v)]
            thr_max = p_group_threshold(bg_arr, "max")
            thr_q999 = p_group_threshold(bg_arr, "q999")
            thr_al_max = p_group_threshold(al_arr, "max")
            thr_al_q999 = p_group_threshold(al_arr, "q999")
            c_grp_core = [c for c in cands_core if c["dir"] == d_str and c["neighbor_type_id"] == vt_v]
            p_ref_rows.append({
                "dataset": ds_u, "seed": sd, "dir": d_str, "neighbor_type": NTYPE_NAMES[vt_v],
                "m_bg": int(bg_arr.size),
                "thr_bg_max": round(thr_max, 6) if thr_max is not None else "",
                "thr_bg_q999": round(thr_q999, 6) if thr_q999 is not None else "",
                "n_core_cands_in_grp": len(c_grp_core),
                "n_pass_bg_max": sum(1 for c in c_grp_core if p_passes_threshold(c["score"], bg_arr, "max")),
                "n_pass_bg_q999": sum(1 for c in c_grp_core if p_passes_threshold(c["score"], bg_arr, "q999")),
                "m_alert": int(al_arr.size),
                "thr_alert_max": round(thr_al_max, 6) if thr_al_max is not None else "",
                "thr_alert_q999": round(thr_al_q999, 6) if thr_al_q999 is not None else "",
                "n_pass_alert_max": sum(1 for c in c_grp_core if p_passes_threshold(c["score"], al_arr, "max")),
                "n_pass_alert_q999": sum(1 for c in c_grp_core if p_passes_threshold(c["score"], al_arr, "q999")),
            })

        # Annotate & persist p_candidates (post-freeze GT tag only for audit!)
        for c in all_cands_cell:
            gk = (c["dir"], c["neighbor_type_id"])
            bg_arr = val_bg_ref[gk]
            c["pass_max"] = int(p_passes_threshold(c["score"], bg_arr, "max"))
            c["pass_q999"] = int(p_passes_threshold(c["score"], bg_arr, "q999"))
            c["thr_max"] = round(p_group_threshold(bg_arr, "max"), 6) if bg_arr.size else ""
            c["thr_q999"] = round(p_group_threshold(bg_arr, "q999"), 6) if bg_arr.size else ""
            c["in_eval"] = int(c["neighbor_uuid"] in eval_u)
            c["is_gt"] = int(c["neighbor_uuid"] in gt_u)
            c["later_in_11sh"] = int(c["neighbor_uuid"] in u11_a)
            c["early_lead_sec"] = (
                round((int(u11_a[c["neighbor_uuid"]]) - int(c["t_dec_ns"])) / 1e9, 1)
                if c["neighbor_uuid"] in u11_a else ""
            )
            p_cand_rows.append({"dataset": ds_u, "seed": sd, **c})

        # Apply threshold FIRST, THEN deduplicate by earliest legal passed neighbor!
        def _apply_p_variant(cand_list: list[dict[str, Any]], mode: str) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, Any]]:
            passed = [c for c in cand_list if c["in_eval"] and (c["pass_max"] if mode == "max" else c["pass_q999"])]
            # Dedup by neighbor_uuid keeping earliest t_dec (tie-break highest score, then subj_uuid)
            by_nb: dict[str, dict[str, Any]] = {}
            for c in sorted(passed, key=lambda x: (int(x["t_dec_ns"]), -float(x["score"]), x["neighbor_uuid"], x["subj_uuid"])):
                nu = c["neighbor_uuid"]
                if nu not in by_nb:
                    by_nb[nu] = c
            p_add_t = {nu: int(c["t_dec_ns"]) for nu, c in by_nb.items()}
            p_add_c = {}
            for nu, c in by_nb.items():
                thr_v = float(c["thr_max"] if mode == "max" else c["thr_q999"])
                p_add_c[nu] = 250.0 + float(c["score"]) / max(thr_v, 1e-6)
            aug_a, aug_c, _ = _merge_first_emit(
                u11_a, u11_c, {u: "11_sh" for u in u11_a},
                p_add_t, p_add_c, {u: f"P_{mode}" for u in p_add_t},
            )
            aug_st = {u: (0 if u in c_alerts else (1 if u in s_sh_a else (2 if u in u11_a else 3))) for u in aug_a}
            net_new_u = set(by_nb.keys()) - set(u11_a.keys())
            early_u = set(by_nb.keys()) & set(u11_a.keys())
            early_leads_s = [(int(u11_a[nu]) - int(by_nb[nu]["t_dec_ns"])) / 1e9 for nu in early_u if int(u11_a[nu]) > int(by_nb[nu]["t_dec_ns"])]
            early_tp_leads_s = [(int(u11_a[nu]) - int(by_nb[nu]["t_dec_ns"])) / 1e9 for nu in early_u if (nu in gt_u) and int(u11_a[nu]) > int(by_nb[nu]["t_dec_ns"])]
            # Unthresholded upper bound over cand_list
            all_cand_nb = {c["neighbor_uuid"] for c in cand_list if c["in_eval"]}
            unthr_new_tp = len((all_cand_nb - set(u11_a.keys())) & gt_u)
            unthr_cov_tp = len((all_cand_nb & set(u11_a.keys())) & gt_u)
            diag_p = {
                "n_triggers": len({(c["subj_nid"], c["w_dec"], c["source_group"]) for c in cand_list}),
                "n_cands_raw": len(cand_list),
                "unthr_unique_nb": len(all_cand_nb),
                "unthr_new_TP_upper": unthr_new_tp,
                "unthr_already_cov_TP": unthr_cov_tp,
                "passed_unique_nb": len(by_nb),
                "net_new_TP": len(net_new_u & gt_u),
                "net_new_FP": len(net_new_u - gt_u),
                "early_only_cnt": len(early_leads_s),
                "early_only_TP_cnt": len(early_tp_leads_s),
                "early_lead_mean_sec": round(sum(early_leads_s) / len(early_leads_s), 1) if early_leads_s else 0.0,
                "early_lead_max_sec": round(max(early_leads_s), 1) if early_leads_s else 0.0,
                "early_tp_lead_mean_sec": round(sum(early_tp_leads_s) / len(early_tp_leads_s), 1) if early_tp_leads_s else 0.0,
            }
            return aug_a, aug_c, aug_st, diag_p

        p_variants: dict[str, tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, Any]]] = {
            "11_sh+P_max": _apply_p_variant(cands_core, "max"),
            "11_sh+P_q999": _apply_p_variant(cands_core, "q999"),
            "11_sh+P_max+J_act": _apply_p_variant(all_cands_cell, "max"),
            "11_sh+P_q999+J_act": _apply_p_variant(all_cands_cell, "q999"),
        }
        # Hard-assert P_max ⊆ P_q999!
        assert set(p_variants["11_sh+P_max"][0].keys()).issubset(set(p_variants["11_sh+P_q999"][0].keys()))
        assert set(p_variants["11_sh+P_max+J_act"][0].keys()).issubset(set(p_variants["11_sh+P_q999+J_act"][0].keys()))
        p_sec = round(perf_counter() - t_p0, 3)

        # ------------------------------------------------------------------
        # EVALUATE BINARY + EXACT ADP FOR ALL ROWS (Fixed original C background!)
        # ------------------------------------------------------------------
        aligned_bg, base_offset = build_c_fixed_bg_vector(ds_ctx, sd, ref_c, c_conf, truth)

        cell_eval_by_m: dict[str, dict[str, Any]] = {}
        adp_bg_cache: dict[tuple[tuple[str, float], ...], dict[str, float]] = {}
        eval_order = ["C", "S", "U"] + MATRIX_9 + ["11_sh+P_max", "11_sh+P_q999", "11_sh+P_max+J_act", "11_sh+P_q999+J_act"]

        for m_name in eval_order:
            if m_name in row_specs:
                a_map, c_map, _, st_map, _, _ = row_specs[m_name]
            else:
                a_map, c_map, st_map, _ = p_variants[m_name]
            ev_b = _eval_binary_metrics(a_map, truth)
            items = [(u, float(c_map[u]), int(st_map[u])) for u in a_map]
            if m_name in ("C", "11_k8") and os.environ.get("CAUSALITE_EXPORT"):
                out = Path(os.environ["CAUSALITE_EXPORT"]) / ds_u / f"s{sd}"
                out.mkdir(parents=True, exist_ok=True)
                vector = aligned_bg.copy()
                for u, aq, _ in items:
                    vector[truth["uuid_to_pos"][u]] = base_offset + aq
                np.savez_compressed(out / f"{m_name}_nodes.npz", scores=vector,
                                    order=np.argsort(-vector, kind="stable"),
                                    uuid=np.asarray(truth["uuids"], dtype="S36"))
            adp_q0 = compute_online_queue_adp_exact(items, truth, stratified=False)
            adp_strat = compute_online_queue_adp_exact(items, truth, stratified=True)
            if m_name == "C":
                adp_pm = round(float(ref_c["adp_pidsmaker"]), 6)
                adp_ts = round(float(ref_c["adp_tie_safe"]), 6)
                adp_mode = "native_C"
                assert abs(adp_q0 - float(ref_c["adp_online_queue_q0"])) < 1e-6
            else:
                adp_key = tuple(sorted((u, float(c_map[u])) for u in a_map))
                rk = adp_bg_cache.get(adp_key)
                if rk is None:
                    rk = eval_adp_fixed_bg_inplace(aligned_bg, base_offset, items, truth, stratified=False)
                    adp_bg_cache[adp_key] = rk
                adp_pm = round(float(rk["adp_pidsmaker"]), 6)
                adp_ts = round(float(rk["adp_tie_safe"]), 6)
                adp_mode = "fixed_C_bg"
            rec_m = {
                "dataset": ds_u, "seed": sd, "method": m_name, "adp_mode": adp_mode,
                **ev_b,
                "adp_online_queue_q0": adp_q0,
                "adp_online_queue_strat": adp_strat,
                "adp_fixed_bg_pidsmaker": adp_pm,
                "adp_fixed_bg_tie_safe": adp_ts,
            }
            ablation_rows.append(rec_m)
            cell_eval_by_m[m_name] = rec_m

        # Populate p_delta.csv rows!
        ev_11 = cell_eval_by_m["11_sh"]
        for pm_lbl in ("11_sh+P_max", "11_sh+P_q999", "11_sh+P_max+J_act", "11_sh+P_q999+J_act"):
            ev_p = cell_eval_by_m[pm_lbl]
            dp = p_variants[pm_lbl][3]
            n_new_tp = int(dp["net_new_TP"]); n_new_fp = int(dp["net_new_FP"])
            inc_prec = (n_new_tp / float(n_new_tp + n_new_fp)) if (n_new_tp + n_new_fp) > 0 else 0.0
            # For +J_act diagnostic rows, also compute net delta strictly over the core-only P row!
            if pm_lbl.endswith("+J_act"):
                base_p_lbl = pm_lbl.replace("+J_act", "")
                ev_bp = cell_eval_by_m[base_p_lbl]
                jact_extra_tp = int(ev_p["TP"]) - int(ev_bp["TP"])
                jact_extra_fp = int(ev_p["FP"]) - int(ev_bp["FP"])
            else:
                jact_extra_tp = 0; jact_extra_fp = 0
            p_delta_rows.append({
                "dataset": ds_u, "seed": sd, "method": pm_lbl,
                "base_TP": ev_11["TP"], "base_FP": ev_11["FP"],
                "base_F1": ev_11["F1"], "base_MCC": ev_11["MCC"],
                **dp,
                "inc_precision": round(inc_prec, 6),
                "new_TP": ev_p["TP"], "new_FP": ev_p["FP"],
                "new_F1": ev_p["F1"], "new_MCC": ev_p["MCC"],
                "dF1": round(float(ev_p["F1"]) - float(ev_11["F1"]), 6),
                "dMCC": round(float(ev_p["MCC"]) - float(ev_11["MCC"]), 6),
                "jact_extra_TP_over_coreP": jact_extra_tp,
                "jact_extra_FP_over_coreP": jact_extra_fp,
            })

        # Pairwise matrix differences & interaction terms (10-00, 01-00, 11-01, 11-10, 11-00, interaction, 11_k8-11_sh)!
        def _pair_diff(lbl: str, ma: str, mb: str) -> dict[str, Any]:
            ra, rb = cell_eval_by_m[ma], cell_eval_by_m[mb]
            sa_u = set(row_specs[ma][0].keys()); sb_u = set(row_specs[mb][0].keys())
            add_u = sa_u - sb_u; rem_u = sb_u - sa_u
            return {
                "dataset": ds_u, "seed": sd, "contrast": lbl, "lhs": ma, "rhs": mb,
                "dTP": int(ra["TP"]) - int(rb["TP"]),
                "dFP": int(ra["FP"]) - int(rb["FP"]),
                "dF1": round(float(ra["F1"]) - float(rb["F1"]), 6),
                "dMCC": round(float(ra["MCC"]) - float(rb["MCC"]), 6),
                "added_N": len(add_u), "added_TP": len(add_u & gt_u), "added_FP": len(add_u - gt_u),
                "removed_N": len(rem_u), "removed_TP": len(rem_u & gt_u), "removed_FP": len(rem_u - gt_u),
            }

        pairwise_rows.append(_pair_diff("01-00", "01", "00"))
        pairwise_rows.append(_pair_diff("11_k8-11_sh", "11_k8", "11_sh"))
        for suf in ("sh", "sh_F", "rank"):
            m10, m11 = f"10_{suf}", f"11_{suf}"
            pairwise_rows.append(_pair_diff(f"{m10}-00", m10, "00"))
            pairwise_rows.append(_pair_diff(f"{m11}-01", m11, "01"))
            pairwise_rows.append(_pair_diff(f"{m11}-{m10}", m11, m10))
            pairwise_rows.append(_pair_diff(f"{m11}-00", m11, "00"))
            # Interaction = 11 - 10 - 01 + 00
            r00, r01, r10, r11 = cell_eval_by_m["00"], cell_eval_by_m["01"], cell_eval_by_m[m10], cell_eval_by_m[m11]
            pairwise_rows.append({
                "dataset": ds_u, "seed": sd, "contrast": f"INTERACT_{suf}", "lhs": f"{m11}+{00}", "rhs": f"{m10}+01",
                "dTP": int(r11["TP"]) - int(r10["TP"]) - int(r01["TP"]) + int(r00["TP"]),
                "dFP": int(r11["FP"]) - int(r10["FP"]) - int(r01["FP"]) + int(r00["FP"]),
                "dF1": round(float(r11["F1"]) - float(r10["F1"]) - float(r01["F1"]) + float(r00["F1"]), 6),
                "dMCC": round(float(r11["MCC"]) - float(r10["MCC"]) - float(r01["MCC"]) + float(r00["MCC"]), 6),
                "added_N": 0, "added_TP": 0, "added_FP": 0, "removed_N": 0, "removed_TP": 0, "removed_FP": 0,
            })

        # Post-hoc target trace for 282354 (CLEARSCOPE_E3) & 143173 / 112117 (CLEARSCOPE_E5)
        tgt_nids = [282354] if ds_u == "CLEARSCOPE_E3" else ([143173, 112117] if ds_u == "CLEARSCOPE_E5" else [])
        for tn in tgt_nids:
            tu = _norm_u(un[tn]) if tn < un.size else ""
            tr_r: dict[str, Any] = {"dataset": ds_u, "seed": sd, "nid": tn, "uuid": tu}
            for m_name in MATRIX_9:
                ua, _, usrc, _, _, _ = row_specs[m_name]
                tr_r[f"{m_name}_src"] = usrc.get(tu, "NONE")
                tr_r[f"{m_name}_emit"] = int(ua[tu]) if tu in ua else ""
            target_trace_rows.append(tr_r)

        tot_sd = round(perf_counter() - ts0, 3)
        seed_timings.append({"dataset": ds_u, "seed": sd, "res_sec": res_sec, "p_sec": p_sec, "total_ch3_sec": tot_sd})
        print(
            f"  [CH3-V23 {ds_u:13s} S{sd}] 00({cell_eval_by_m['00']['TP']}/{cell_eval_by_m['00']['FP']}) "
            f"-> 11_sh({cell_eval_by_m['11_sh']['TP']}/{cell_eval_by_m['11_sh']['FP']}) "
            f"| 11_sh_F({cell_eval_by_m['11_sh_F']['TP']}/{cell_eval_by_m['11_sh_F']['FP']}) "
            f"| 11_rank({cell_eval_by_m['11_rank']['TP']}/{cell_eval_by_m['11_rank']['FP']}) "
            f"| +P_max({p_variants['11_sh+P_max'][3]['net_new_TP']:+d}/{p_variants['11_sh+P_max'][3]['net_new_FP']:+d}) "
            f"| +P_q999({p_variants['11_sh+P_q999'][3]['net_new_TP']:+d}/{p_variants['11_sh+P_q999'][3]['net_new_FP']:+d}) | {tot_sd:.1f}s",
            flush=True,
        )
        sd_payload = {
            "dataset": ds_u, "seed": sd, "sec": tot_sd,
            "fold_stat_rows": fold_stat_rows, "bft_rows": bft_rows,
            "j_act_diag_rows": j_act_diag_rows, "ablation_rows": ablation_rows,
            "pairwise_rows": pairwise_rows, "target_trace_rows": target_trace_rows,
            "p_ref_rows": p_ref_rows, "p_cand_rows": p_cand_rows, "p_delta_rows": p_delta_rows,
            "fp_summary_rows": fp_summary_rows, "seed_timings": seed_timings,
        }
        _atomic_write_json(sd_p, sd_payload)
        seed_payloads[sd] = sd_payload
        del aligned_bg, va_res, te_res, va_x_sh, te_x_sh
        gc.collect()

    if ds_ctx is not None:
        del ds_ctx
        gc.collect()

    if partial_mode:
        print(f"==================== STAGE 2 CH3 (v2.3) PARTIAL DONE: {ds_u} seeds={seeds_run} in {round(perf_counter() - t0, 3)}s ====================", flush=True)
        return {"dataset": ds_u, "seeds": seeds_run, "sec": round(perf_counter() - t0, 3)}

    merged: dict[str, list[Any]] = {
        k: [] for k in (
            "fold_stat_rows", "bft_rows", "j_act_diag_rows", "ablation_rows",
            "pairwise_rows", "target_trace_rows", "p_ref_rows", "p_cand_rows",
            "p_delta_rows", "fp_summary_rows", "seed_timings",
        )
    }
    for sd in SEEDS:
        sp = seed_payloads[sd]
        for k in merged:
            merged[k].extend(sp[k])
    tot_ds_sec = round(sum(float(seed_payloads[sd]["sec"]) for sd in SEEDS), 3)
    payload = {"dataset": ds_u, "sec": tot_ds_sec, **merged}
    _atomic_write_json(out_p, payload)
    print(f"==================== STAGE 2 CH3 (v2.3) DONE: {ds_u} in {payload['sec']}s (sum of seeds) ====================", flush=True)
    return payload


def compile_stage2_ch3_csvs() -> dict[str, Any]:
    fold_stats, bft, jdiag, abl, pw, ttr, pref, pcand, pdel = [], [], [], [], [], [], [], [], []
    for ds in DS_ORDER:
        p = CELLS_DIR / f"ch3_v23_{ds}.json"
        if not p.exists():
            continue
        o = json.loads(p.read_text(encoding="utf-8"))
        fold_stats.extend(o["fold_stat_rows"])
        bft.extend(o["bft_rows"])
        jdiag.extend(o["j_act_diag_rows"])
        abl.extend(o["ablation_rows"])
        pw.extend(o["pairwise_rows"])
        ttr.extend(o["target_trace_rows"])
        pref.extend(o["p_ref_rows"])
        pcand.extend(o["p_cand_rows"])
        pdel.extend(o["p_delta_rows"])

    # Combine fold stats (TEST rows) with B/F/T decomposition into residual_effect.csv + keep full fold stats in json/csv
    test_fs_by_ds = {(r["dataset"], int(r["seed"])): r for r in fold_stats if r["split_fold"] == "TEST"}
    res_eff_rows = []
    for r in bft:
        fs = test_fs_by_ds.get((r["dataset"], int(r["seed"])), {})
        res_eff_rows.append({**r, **{k: v for k, v in fs.items() if k not in ("dataset", "seed", "split_fold")}})
    _write_csv(W_DIR / "residual_effect.csv", res_eff_rows)
    _write_csv(W_DIR / "residual_fold_stats.csv", fold_stats)
    _write_csv(W_DIR / "ch3_ablation.csv", abl)
    _write_csv(W_DIR / "ch3_pairwise.csv", pw)
    _write_csv(W_DIR / "p_reference.csv", pref)
    _write_csv(W_DIR / "p_candidates.csv", pcand)
    _write_csv(W_DIR / "p_delta.csv", pdel)
    return {
        "n_res_eff": len(res_eff_rows), "n_fold_stats": len(fold_stats),
        "n_ablation": len(abl), "n_pref": len(pref), "n_pcand": len(pcand), "n_pdelta": len(pdel),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", default="", help="Optional comma-separated seed list for parallel shard runs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds = args.dataset.upper()
    seeds_arg = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds.strip() else None
    if ds == "COMPILE":
        info = compile_stage2_ch3_csvs()
        print("[CH3-V23 COMPILE]", json.dumps(info), flush=True)
    elif ds == "ALL":
        for d_i in DS_ORDER:
            run_stage2_ch3_dataset(d_i, force=args.force, seeds=seeds_arg)
        if seeds_arg is None:
            compile_stage2_ch3_csvs()
    else:
        run_stage2_ch3_dataset(ds, force=args.force, seeds=seeds_arg)


if __name__ == "__main__":
    main()
