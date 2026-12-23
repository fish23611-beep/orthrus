#!/usr/bin/env python3
"""MSTC-PIDS · Stage 7 Core Kernels & Brute-Force Self-Tests (Pure CPU, Single-Thread BLAS).

Imports directly from experiments/stage9g/mstc_stage7_probe.py:
  js_rows, robust_pair, val_cut, mcc, rank_report.

Implements:
1. Signal A (per-endpoint raw self-attribution full-stream peak, ZERO cross-endpoint copying) + logA.
2. Signal B (static template-conditioned 900s fixed-window behavior distribution JS divergence):
   - Vectorized int64 bit-packed deduplication on (node, y, peer_tpl) per 900s window
   - Context c = (self_type, norm_self_tpl), behavior y = (dir, rel, peer_type)
   - TRAIN-only common behavior vocabulary + UNK bucket + add-one smoothed type prior q + context counts N
   - Exact per-node peak JS, earliest peak window ts, active window count w >= 1, and 128-bit peak (c, h) signature hash
   - Boundary tie node count & unique signature count audit.
3. Unbiased grouped calibration via robust_pair (finite valid active nodes only; global inactive fallback
   preserves raw ranking; missing nodes filled with min_valid - 1.0 for ranking and forced negative for binary).
4. FP-pruning at TP-retention operating points inside H and H \\ S (with S preserved).
5. 3-tier aggregation: 5-seed mean +- std (including cross-seed std of per-seed 6-ds macro!),
   best global single seed, and per-dataset best seed.
6. Synthetic brute-force unit tests verifying 100% bit-exact agreement.
"""
from __future__ import annotations

import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

PROBE_DIR = Path("experiments/stage9g").resolve()
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

from mstc_stage7_probe import (  # noqa: E402
    _test as run_upstream_probe_tests,
    js_rows,
    mcc,
    rank_report,
    robust_pair,
    val_cut,
)

W_TICKS = 900 * 1_000_000_000  # 900s in nanoseconds
N_RAW_Y = 60  # 2 dirs * 10 rels * 3 peer types
N_NODE_TYPES = 3  # 0=subject, 1=file, 2=netflow

# Deterministic 64-bit universal hash multipliers (SplitMix64-derived odd constants)
_RNG_HASH = np.random.default_rng(202612207)
_H_MULT_1 = (_RNG_HASH.integers(1, (1 << 63) - 1, size=65, dtype=np.uint64) | np.uint64(1))
_H_MULT_2 = (_RNG_HASH.integers(1, (1 << 63) - 1, size=65, dtype=np.uint64) | np.uint64(1))


def compute_signal_A_chunked(
    *,
    src: np.ndarray,
    dst: np.ndarray,
    scores_dir: Path,
    gamma_lut: np.ndarray,
    num_nodes: int,
    active_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-endpoint full-stream peak self-attribution A and logA = log1p(max(0, A))
    strictly aligned to split events (ZERO cross-endpoint copying).
    """
    import json

    mf = json.loads((scores_dir / "scores_manifest.json").read_text(encoding="utf-8"))
    n_ev = int(mf["num_events"])
    assert n_ev == int(src.size) == int(dst.size), (
        f"Score count mismatch in {scores_dir}: {n_ev} vs {src.size}"
    )

    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    for ch in mf["chunks"]:
        c0, c1 = int(ch["start"]), int(ch["end"])
        with np.load(scores_dir / ch["file"]) as z:
            sc64 = z["loss_type"].astype(np.float64, copy=False)
        u = src[c0:c1]
        v = dst[c0:c1]
        pos = sc64 > 0.0
        au = np.where(pos, sc64 * gamma_lut[u], sc64)
        av = np.where(pos, sc64 * gamma_lut[v], sc64)
        np.maximum.at(peak_a, u, au)
        np.maximum.at(peak_a, v, av)

    a_act = peak_a[active_nodes]
    log_a_act = np.where(np.isfinite(a_act), np.log1p(np.maximum(0.0, a_act)), np.nan)
    return a_act, log_a_act


def compute_signal_A_from_arrays(
    *,
    src: np.ndarray,
    dst: np.ndarray,
    sc32_or_64: np.ndarray,
    gamma_lut: np.ndarray,
    num_nodes: int,
    active_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """In-memory version of Signal A (used in synthetic tests & cached score arrays)."""
    sc64 = sc32_or_64.astype(np.float64, copy=False)
    peak_a = np.full(num_nodes, -np.inf, dtype=np.float64)
    pos = sc64 > 0.0
    au = np.where(pos, sc64 * gamma_lut[src], sc64)
    av = np.where(pos, sc64 * gamma_lut[dst], sc64)
    np.maximum.at(peak_a, src, au)
    np.maximum.at(peak_a, dst, av)
    a_act = peak_a[active_nodes]
    log_a_act = np.where(np.isfinite(a_act), np.log1p(np.maximum(0.0, a_act)), np.nan)
    return a_act, log_a_act


def _window_slices(t_ns: np.ndarray, w_ticks: int = W_TICKS) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (starts, ends, t0) for contiguous non-empty fixed 900s windows in sorted t_ns."""
    if t_ns.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0
    t0 = int(t_ns[0])
    win_ids = (t_ns - t0) // w_ticks
    chg = np.flatnonzero(win_ids[1:] != win_ids[:-1]) + 1
    starts = np.empty(chg.size + 1, dtype=np.int64)
    ends = np.empty(chg.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = chg
    ends[:-1] = chg
    ends[-1] = t_ns.size
    return starts, ends, t0


def _build_window_dedup_hist(
    *,
    u: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    node_types: np.ndarray,
    node_tids: np.ndarray,
    y_lut: np.ndarray,
    n_vocab: int,
    tpl_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """For one 900s window slice, deduplicate (node, y, peer_tpl) and return (win_nodes, h_mat)."""
    tu = node_types[u].astype(np.int64, copy=False)
    tv = node_types[v].astype(np.int64, copy=False)
    tpl_u = node_tids[u].astype(np.int64, copy=False)
    tpl_v = node_tids[v].astype(np.int64, copy=False)
    ri = r.astype(np.int64, copy=False)

    # raw_y = dir*30 + rel*3 + peer_type
    raw_yu = ri * 3 + tv          # dir=0 (out)
    raw_yv = 30 + ri * 3 + tu     # dir=1 (in)
    yu = y_lut[raw_yu]
    yv = y_lut[raw_yv]

    n_ev = u.size
    nodes_w = np.empty(2 * n_ev, dtype=np.int64)
    nodes_w[:n_ev] = u
    nodes_w[n_ev:] = v

    ys_w = np.empty(2 * n_ev, dtype=np.int64)
    ys_w[:n_ev] = yu
    ys_w[n_ev:] = yv

    ptpl_w = np.empty(2 * n_ev, dtype=np.int64)
    ptpl_w[:n_ev] = tpl_v
    ptpl_w[n_ev:] = tpl_u

    y_shift = tpl_bits
    node_shift = tpl_bits + 6
    keys = (nodes_w << node_shift) | (ys_w << y_shift) | ptpl_w
    ukeys = np.unique(keys)

    unode = ukeys >> node_shift
    uy = (ukeys >> y_shift) & 0x3F

    # unode is already sorted ascending!
    chg = np.flatnonzero(unode[1:] != unode[:-1]) + 1
    win_nodes = np.empty(chg.size + 1, dtype=np.int64)
    win_nodes[0] = unode[0]
    win_nodes[1:] = unode[chg]
    n_wn = win_nodes.size

    # Fast inverse index from sorted run starts
    run_lens = np.empty(n_wn, dtype=np.int64)
    run_lens[:-1] = np.diff(np.r_[0, chg])
    run_lens[-1] = unode.size - (int(chg[-1]) if chg.size else 0)
    inv_n = np.repeat(np.arange(n_wn, dtype=np.int64), run_lens)

    h_flat = np.bincount(inv_n * n_vocab + uy, minlength=n_wn * n_vocab)
    h_mat = h_flat.reshape(n_wn, n_vocab).astype(np.float64, copy=False)
    return win_nodes, h_mat


def fit_signal_B_train(
    *,
    tr_src: np.ndarray,
    tr_dst: np.ndarray,
    tr_rel: np.ndarray,
    tr_t: np.ndarray,
    node_types: np.ndarray,
    node_tids: np.ndarray,
    w_ticks: int = W_TICKS,
) -> dict[str, Any]:
    """Fit TRAIN-only behavior vocabulary (+ UNK bucket), add-one smoothed type prior q,
    and per-context deduplicated 900s-window counts N.
    """
    num_nodes = int(node_types.size)
    max_tid = int(node_tids.max()) if node_tids.size > 0 else 0
    tpl_bits = max(1, (max_tid + 1).bit_length())
    node_bits = max(1, (num_nodes + 1).bit_length())
    assert node_bits + 6 + tpl_bits <= 62, (
        f"Bit packing overflow: node_bits={node_bits}, tpl_bits={tpl_bits}"
    )

    # Context key c = (self_type, norm_self_tpl)
    ctx_raw_all = (node_types.astype(np.int64) << 32) | node_tids.astype(np.int64)
    tr_nodes_uniq = np.unique(np.concatenate([tr_src, tr_dst]))
    tr_ctx_uniq = np.unique(ctx_raw_all[tr_nodes_uniq])
    n_tr_ctx = int(tr_ctx_uniq.size)

    # Map every node to dense TRAIN context ID in 1..n_tr_ctx (0 = unseen context!)
    pos = np.searchsorted(tr_ctx_uniq, ctx_raw_all)
    matched = (pos < n_tr_ctx) & (tr_ctx_uniq[np.minimum(pos, max(0, n_tr_ctx - 1))] == ctx_raw_all)
    node_to_ctx = np.where(matched, pos + 1, 0).astype(np.int32)

    # Scan TRAIN fixed 900s windows with identity y_lut (0..59)
    id_lut = np.arange(N_RAW_Y, dtype=np.int64)
    N_raw = np.zeros((n_tr_ctx + 1, N_RAW_Y), dtype=np.float64)

    starts, ends, _ = _window_slices(tr_t, w_ticks=w_ticks)
    n_tr_nonempty_node_wins = 0
    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        wn, h_mat = _build_window_dedup_hist(
            u=tr_src[s0:s1], v=tr_dst[s0:s1], r=tr_rel[s0:s1],
            node_types=node_types, node_tids=node_tids,
            y_lut=id_lut, n_vocab=N_RAW_Y, tpl_bits=tpl_bits,
        )
        n_tr_nonempty_node_wins += int(wn.size)
        cids = node_to_ctx[wn]
        np.add.at(N_raw, cids, h_mat)

    # Build TRAIN-only common behavior vocabulary + 1 UNK column
    col_totals = N_raw.sum(axis=0)
    obs_raw_y = np.flatnonzero(col_totals > 0.0)
    n_obs = int(obs_raw_y.size)
    n_vocab = n_obs + 1  # last column is UNK
    y_lut = np.full(N_RAW_Y, n_obs, dtype=np.int64)  # unseen raw_y -> UNK
    y_lut[obs_raw_y] = np.arange(n_obs, dtype=np.int64)

    N_mat = np.zeros((n_tr_ctx + 1, n_vocab), dtype=np.float32)
    if n_obs > 0:
        N_mat[:, :n_obs] = N_raw[:, obs_raw_y].astype(np.float32)
    # Row 0 is strictly zeros (unseen context -> zero vector)
    N_mat[0, :] = 0.0

    # Same-type add-one smoothed background distribution q (including UNK column!)
    tr_ctx_types = (tr_ctx_uniq >> 32).astype(np.int8)
    q_by_type = np.zeros((N_NODE_TYPES, n_vocab), dtype=np.float64)
    for t in range(N_NODE_TYPES):
        mask_t = tr_ctx_types == t
        if np.any(mask_t):
            # N_mat rows 1..n_tr_ctx correspond to tr_ctx_uniq
            t_counts = N_mat[1:][mask_t].sum(axis=0, dtype=np.float64)
        else:
            t_counts = np.zeros(n_vocab, dtype=np.float64)
        q_t = (t_counts + 1.0) / (float(t_counts.sum()) + float(n_vocab))
        q_by_type[t] = q_t
    assert np.all(q_by_type > 0.0) and np.allclose(q_by_type.sum(axis=1), 1.0)

    return {
        "tpl_bits": tpl_bits,
        "n_vocab": n_vocab,
        "obs_raw_y": obs_raw_y,
        "y_lut": y_lut,
        "n_tr_ctx": n_tr_ctx,
        "n_tr_windows": int(starts.size),
        "n_tr_nonempty_node_wins": n_tr_nonempty_node_wins,
        "ctx_raw_all": ctx_raw_all,
        "node_to_ctx": node_to_ctx,
        "N_mat": N_mat,
        "q_by_type": q_by_type,
    }


def score_signal_B_split(
    *,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    t_ns: np.ndarray,
    node_types: np.ndarray,
    node_tids: np.ndarray,
    active_nodes: np.ndarray,
    model_B: dict[str, Any],
    w_ticks: int = W_TICKS,
    js_chunk_rows: int = 65536,
) -> dict[str, Any]:
    """Stream fixed 900s windows on VAL or TEST, computing per-node peak JS divergence B,
    earliest peak window timestamp, active window count w, peak total mass, and 128-bit (c, h) signature.
    """
    num_nodes = int(node_types.size)
    n_vocab = int(model_B["n_vocab"])
    tpl_bits = int(model_B["tpl_bits"])
    y_lut = model_B["y_lut"]
    node_to_ctx = model_B["node_to_ctx"]
    ctx_raw_all = model_B["ctx_raw_all"]
    N_mat = model_B["N_mat"]
    q_by_type = model_B["q_by_type"]

    peak_js = np.full(num_nodes, -1.0, dtype=np.float64)
    peak_win_ts = np.full(num_nodes, -1, dtype=np.int64)
    active_wins = np.zeros(num_nodes, dtype=np.int32)
    peak_h_mass = np.zeros(num_nodes, dtype=np.int32)
    peak_sig1 = np.zeros(num_nodes, dtype=np.uint64)
    peak_sig2 = np.zeros(num_nodes, dtype=np.uint64)

    m1 = _H_MULT_1[: n_vocab + 1]
    m2 = _H_MULT_2[: n_vocab + 1]

    starts, ends, t0 = _window_slices(t_ns, w_ticks=w_ticks)
    n_nonempty_node_wins = 0
    n_unk_events = 0
    unk_col = n_vocab - 1

    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        win_ts = t0 + int((int(t_ns[s0]) - t0) // w_ticks) * w_ticks
        wn, h_mat = _build_window_dedup_hist(
            u=src[s0:s1], v=dst[s0:s1], r=rel[s0:s1],
            node_types=node_types, node_tids=node_tids,
            y_lut=y_lut, n_vocab=n_vocab, tpl_bits=tpl_bits,
        )
        n_wn = wn.size
        n_nonempty_node_wins += int(n_wn)
        n_unk_events += int(h_mat[:, unk_col].sum())
        active_wins[wn] += 1

        # Compute JS in bounded chunks via upstream js_rows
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

        # Strict > keeps earliest peak window on exact ties
        better = js_w > peak_js[wn]
        if np.any(better):
            bi = np.flatnonzero(better)
            bn = wn[bi]
            peak_js[bn] = js_w[bi]
            peak_win_ts[bn] = win_ts
            hb = h_mat[bi]
            peak_h_mass[bn] = hb.sum(axis=1).astype(np.int32)
            # 128-bit collision-free universal hash of (ctx_raw, h_row)
            hb_u64 = hb.astype(np.uint64)
            ctx_u64 = ctx_raw_all[bn].astype(np.uint64)
            sig1 = ctx_u64 * m1[0]
            sig2 = ctx_u64 * m2[0]
            for col_j in range(n_vocab):
                sig1 ^= (hb_u64[:, col_j] + np.uint64(col_j + 1)) * m1[col_j + 1]
                sig2 ^= (hb_u64[:, col_j] + np.uint64(col_j + 1)) * m2[col_j + 1]
            peak_sig1[bn] = sig1
            peak_sig2[bn] = sig2

    b_act = peak_js[active_nodes]
    w_act = active_wins[active_nodes]
    assert np.all(w_act >= 1) and np.all(b_act >= 0.0) and np.all(np.isfinite(b_act))

    return {
        "B": b_act,
        "active_wins": w_act,
        "peak_win_ts": peak_win_ts[active_nodes],
        "peak_h_mass": peak_h_mass[active_nodes],
        "peak_sig1": peak_sig1[active_nodes],
        "peak_sig2": peak_sig2[active_nodes],
        "n_windows": int(starts.size),
        "n_nonempty_node_wins": n_nonempty_node_wins,
        "n_unk_dedup_mass": n_unk_events,
    }


def calibrate_channel_safe(
    *,
    x_val: np.ndarray,
    t_val: np.ndarray,
    w_val: np.ndarray,
    x_test: np.ndarray,
    t_test: np.ndarray,
    w_test: np.ndarray,
    min_n: int = 100,
) -> dict[str, Any]:
    """Wrapper around upstream robust_pair enforcing:
    - Only finite active nodes (w >= 1) enter robust_pair
    - Missing TEST nodes receive finite sentinel (min_valid - 1.0) for ranking and valid_test=False for binary
    - If global calibration is 'inactive' (constant VAL), flag inactive=True, return z=0 for fusion
      (neutral) AND raw_for_rank for standalone ranking preservation.
    """
    v_ok = np.isfinite(x_val) & (w_val >= 1)
    t_ok = np.isfinite(x_test) & (w_test >= 1)
    assert np.any(v_ok), "No finite active VAL nodes"

    zv_sub, zt_sub, audit = robust_pair(
        x_val[v_ok], t_val[v_ok], w_val[v_ok],
        x_test[t_ok], t_test[t_ok], w_test[t_ok],
        min_n=min_n,
    )
    global_inactive = all(a["source"] == "inactive" for a in audit)

    zv_full = np.full(x_val.shape, np.nan, dtype=np.float64)
    zv_full[v_ok] = zv_sub

    zt_fusion = np.zeros(x_test.shape, dtype=np.float64)
    zt_fusion[t_ok] = zt_sub

    # Standalone ranking vector: preserve raw score ordering if globally inactive; fill missing with min_valid - 1.0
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
        "global_inactive": bool(global_inactive),
        "audit": audit,
    }


def boundary_tie_signatures(
    scores: np.ndarray,
    candidate: np.ndarray | None,
    sig1: np.ndarray,
    sig2: np.ndarray,
    ks: tuple[int, ...] = (20, 50, 100),
) -> dict[str, int]:
    """Count exact unique (c, h) signatures among nodes tied across each cutoff K."""
    c = np.ones(scores.shape, dtype=bool) if candidate is None else np.asarray(candidate, dtype=bool)
    idx = np.flatnonzero(c)
    out: dict[str, int] = {}
    if idx.size == 0:
        for k in ks:
            out[f"tie_sig{k}"] = 0
        return out
    order = idx[np.argsort(scores[idx], kind="stable")[::-1]]
    s = scores[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]) + 1, s.size]
    for k in ks:
        used = min(k, s.size)
        j = int(np.searchsorted(ends, used))
        l = int(ends[j - 1]) if j else 0
        r = int(ends[j])
        if r - l <= 1:
            out[f"tie_sig{k}"] = r - l
        else:
            tied_idx = order[l:r]
            pairs = np.empty(tied_idx.size, dtype=[("a", np.uint64), ("b", np.uint64)])
            pairs["a"] = sig1[tied_idx]
            pairs["b"] = sig2[tied_idx]
            out[f"tie_sig{k}"] = int(np.unique(pairs).size)
    return out


def fp_pruning_report(
    *,
    scores: np.ndarray,
    gt: np.ndarray,
    pool_mask: np.ndarray,
    fixed_base_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Inside pool_mask (e.g. H or H \\ S), evaluate tie-respecting descending prefixes of scores.
    If fixed_base_mask is provided (e.g. S when pool_mask = H \\ S), computes full-universe MCC
    of (fixed_base_mask | prefix(pool_mask))!

    Reports FP pruned at:
      - 0 TP loss (retain 100% of pool TP)
      - <=1 TP loss (retain >= max(0, pool_TP - 1))
      - <=10% TP loss (retain >= pool_TP - floor(0.1 * pool_TP))
      - Best hindsight MCC (tie-respecting)
    """
    n = int(gt.size)
    p = int(gt.sum())
    idx = np.flatnonzero(pool_mask)
    if fixed_base_mask is not None:
        base_tp = int((fixed_base_mask & gt).sum())
        base_fp = int((fixed_base_mask & ~gt).sum())
    else:
        base_tp = 0
        base_fp = 0

    pool_tp = int(gt[idx].sum())
    pool_fp = int(idx.size - pool_tp)

    def _empty_ret() -> dict[str, Any]:
        base_mcc = float(mcc(base_tp, base_fp, n, p))
        return {
            "pool_tp": pool_tp, "pool_fp": pool_fp,
            "fp_pruned_0loss": pool_fp, "fp_pruned_0loss_pct": 1.0 if pool_fp else 0.0, "mcc_0loss": base_mcc,
            "fp_pruned_1loss": pool_fp, "fp_pruned_1loss_pct": 1.0 if pool_fp else 0.0, "mcc_1loss": base_mcc,
            "fp_pruned_10pct_loss": pool_fp, "fp_pruned_10pct_loss_pct": 1.0 if pool_fp else 0.0, "mcc_10pct_loss": base_mcc,
            "best_combined_mcc": base_mcc, "best_combined_tp": base_tp, "best_combined_fp": base_fp,
        }

    if idx.size == 0:
        return _empty_ret()

    order = idx[np.argsort(scores[idx], kind="stable")[::-1]]
    s = scores[order]
    y = gt[order].astype(np.int64)
    ends = np.r_[0, np.flatnonzero(s[:-1] != s[1:]) + 1, s.size]
    t_cum = np.r_[0, np.cumsum(y)[ends[1:] - 1]]
    f_cum = ends - t_cum

    tot_tp = base_tp + t_cum
    tot_fp = base_fp + f_cum
    m_arr = mcc(tot_tp, tot_fp, n, p)
    best_i = int(np.argmax(m_arr))

    def _at_min_tp(req_tp: int) -> tuple[int, float, float]:
        ok = np.flatnonzero(t_cum >= req_tp)
        # Smallest prefix (fewest FP) achieving >= req_tp
        j = int(ok[0])
        pruned = int(pool_fp - int(f_cum[j]))
        pct = float(pruned / pool_fp) if pool_fp > 0 else 0.0
        return pruned, round(pct, 6), round(float(m_arr[j]), 6)

    p0, pct0, m0 = _at_min_tp(pool_tp)
    p1, pct1, m1 = _at_min_tp(max(0, pool_tp - 1))
    p10, pct10, m10 = _at_min_tp(pool_tp - int(math.floor(0.1 * pool_tp)))

    return {
        "pool_tp": pool_tp,
        "pool_fp": pool_fp,
        "fp_pruned_0loss": p0,
        "fp_pruned_0loss_pct": pct0,
        "mcc_0loss": m0,
        "fp_pruned_1loss": p1,
        "fp_pruned_1loss_pct": pct1,
        "mcc_1loss": m1,
        "fp_pruned_10pct_loss": p10,
        "fp_pruned_10pct_loss_pct": pct10,
        "mcc_10pct_loss": m10,
        "best_combined_mcc": round(float(m_arr[best_i]), 6),
        "best_combined_tp": int(tot_tp[best_i]),
        "best_combined_fp": int(tot_fp[best_i]),
    }


def binary_metrics_full(
    *,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    scen_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    n = int(gt_mask.size)
    p = int(gt_mask.sum())
    tp = int((pred_mask & gt_mask).sum())
    fp = int((pred_mask & ~gt_mask).sum())
    fn = p - tp
    tn = n - p - fp
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p)) if p > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    mcc_v = float(mcc(tp, fp, n, p))
    sc_det = [sn for sn, sm in scen_masks.items() if bool(np.any(pred_mask & sm))]
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc_v, 6),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": len(scen_masks),
        "scenarios_detected": ";".join(sorted(sc_det)),
    }


# ---------------------------------------------------------------------------
# Brute-Force Verification Self-Test Suite
# ---------------------------------------------------------------------------

def _brute_force_signal_B(
    *,
    tr_evs: list[tuple[int, int, int, int]],
    te_evs: list[tuple[int, int, int, int]],
    node_types: np.ndarray,
    node_tids: np.ndarray,
) -> tuple[dict[int, float], dict[int, int], dict[int, int]]:
    def _split_hists(evs: list[tuple[int, int, int, int]]) -> list[tuple[int, int, dict[int, int]]]:
        t0 = evs[0][3]
        by_win: dict[int, dict[int, set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
        for u, v, r, t in evs:
            wid = (t - t0) // W_TICKS
            tu, tv = int(node_types[u]), int(node_types[v])
            tpl_u, tpl_v = int(node_tids[u]), int(node_tids[v])
            by_win[wid][u].add((r * 3 + tv, tpl_v))
            by_win[wid][v].add((30 + r * 3 + tu, tpl_u))
        out = []
        for wid in sorted(by_win):
            wts = t0 + wid * W_TICKS
            for node, pairs in by_win[wid].items():
                hc: dict[int, int] = defaultdict(int)
                for ry, _ in pairs:
                    hc[ry] += 1
                out.append((wts, node, hc))
        return out

    tr_h = _split_hists(tr_evs)
    obs_y = sorted({ry for _, _, hc in tr_h for ry in hc})
    y2i = {ry: i for i, ry in enumerate(obs_y)}
    v_sz = len(obs_y) + 1
    unk = len(obs_y)

    N_ctx: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(v_sz, dtype=np.float64))
    type_tot = np.zeros((N_NODE_TYPES, v_sz), dtype=np.float64)
    for _, node, hc in tr_h:
        c = (int(node_types[node]), int(node_tids[node]))
        for ry, cnt in hc.items():
            N_ctx[c][y2i[ry]] += cnt
            type_tot[c[0], y2i[ry]] += cnt
    q_t = (type_tot + 1.0) / (type_tot.sum(axis=1, keepdims=True) + v_sz)

    te_h = _split_hists(te_evs)
    peak_js: dict[int, float] = {}
    peak_ts: dict[int, int] = {}
    act_w: dict[int, int] = defaultdict(int)
    for wts, node, hc in te_h:
        act_w[node] += 1
        h_vec = np.zeros((1, v_sz), dtype=np.float64)
        for ry, cnt in hc.items():
            h_vec[0, y2i.get(ry, unk)] += cnt
        c = (int(node_types[node]), int(node_tids[node]))
        n_vec = N_ctx[c][None, :] if c in N_ctx else np.zeros((1, v_sz), dtype=np.float64)
        jv = float(js_rows(h_vec, n_vec, q_t[c[0]][None, :])[0])
        if node not in peak_js or jv > peak_js[node]:
            peak_js[node] = jv
            peak_ts[node] = wts
    return peak_js, peak_ts, dict(act_w)


def run_stage7_core_self_tests() -> dict[str, Any]:
    run_upstream_probe_tests()

    # 1. Signal A: verify NO cross-endpoint copying & negative score handling
    gl = np.array([1.0, 0.2, 0.5], dtype=np.float64)
    s_a = np.array([0, 1], dtype=np.int64)
    d_a = np.array([1, 2], dtype=np.int64)
    sc = np.array([10.0, -2.0], dtype=np.float32)
    a_v, la_v = compute_signal_A_from_arrays(
        src=s_a, dst=d_a, sc32_or_64=sc, gamma_lut=gl, num_nodes=3, active_nodes=np.array([0, 1, 2]),
    )
    # Node 0: src of ev0 -> 10*1.0=10.0
    # Node 1: dst of ev0 -> 10*0.2=2.0, src of ev1 -> -2.0 => max=2.0 (NOT 10.0!)
    # Node 2: dst of ev1 -> -2.0 (negative => log1p(max(0,-2))=0.0)
    assert np.allclose(a_v, [10.0, 2.0, -2.0])
    assert np.allclose(la_v, [math.log1p(10.0), math.log1p(2.0), 0.0])

    # 2. Signal B: synthetic stream covering dedup within 900s window, separate windows,
    #    unseen context c -> zero vector, unseen behavior y -> UNK bucket, single-behavior retention
    t0 = 1_550_000_000_000_000_000
    nt = np.array([0, 1, 1, 2, 0, 1], dtype=np.int8)
    ntid = np.array([10, 20, 20, 30, 99, 21], dtype=np.int64)  # node 4 has unseen tpl 99; nodes 1&2 share tpl 20!
    tr_evs = [
        (0, 1, 3, t0),
        (0, 2, 3, t0 + 10_000_000_000),        # SAME (y, peer_tpl=20) as ev0 in same 900s window -> MUST dedup to count 1!
        (0, 5, 3, t0 + 20_000_000_000),        # DIFFERENT peer_tpl=21 -> count 2!
        (0, 3, 0, t0 + W_TICKS + 1000),        # Next 900s window
    ]
    te_evs = [
        (0, 1, 3, t0),
        (0, 2, 3, t0 + 5_000_000_000),         # Dedup peer_tpl=20 -> mass=1
        (0, 3, 7, t0 + W_TICKS + 5_000_000_000),  # rel=7 UNSEEN in TRAIN -> maps to UNK bucket!
        (4, 5, 3, t0 + W_TICKS + 6_000_000_000),  # node 4 has UNSEEN context (0, 99) -> N=0!
    ]
    tr_s = np.array([e[0] for e in tr_evs], dtype=np.int64)
    tr_d = np.array([e[1] for e in tr_evs], dtype=np.int64)
    tr_r = np.array([e[2] for e in tr_evs], dtype=np.int8)
    tr_t = np.array([e[3] for e in tr_evs], dtype=np.int64)

    te_s = np.array([e[0] for e in te_evs], dtype=np.int64)
    te_d = np.array([e[1] for e in te_evs], dtype=np.int64)
    te_r = np.array([e[2] for e in te_evs], dtype=np.int8)
    te_t = np.array([e[3] for e in te_evs], dtype=np.int64)
    te_act = np.unique(np.concatenate([te_s, te_d]))

    mod_B = fit_signal_B_train(tr_src=tr_s, tr_dst=tr_d, tr_rel=tr_r, tr_t=tr_t, node_types=nt, node_tids=ntid)
    sc_B = score_signal_B_split(
        src=te_s, dst=te_d, rel=te_r, t_ns=te_t, node_types=nt, node_tids=ntid,
        active_nodes=te_act, model_B=mod_B,
    )
    bf_js, bf_ts, bf_w = _brute_force_signal_B(tr_evs=tr_evs, te_evs=te_evs, node_types=nt, node_tids=ntid)
    assert sc_B["n_unk_dedup_mass"] == 2  # both endpoints of rel=7 edge hit UNK!
    max_js_err = 0.0
    for i, nid in enumerate(te_act.tolist()):
        err = abs(float(sc_B["B"][i]) - bf_js[nid])
        max_js_err = max(max_js_err, err)
        assert err < 1e-12, f"Node {nid} JS mismatch: {sc_B['B'][i]} vs {bf_js[nid]}"
        assert int(sc_B["peak_win_ts"][i]) == bf_ts[nid]
        assert int(sc_B["active_wins"][i]) == bf_w[nid]

    # 3. Missing-score sentinel + global inactive test
    cal_inact = calibrate_channel_safe(
        x_val=np.array([1.0, 1.0, 1.0]), t_val=np.array([0, 0, 0]), w_val=np.array([1, 1, 1]),
        x_test=np.array([5.0, 2.0, np.nan]), t_test=np.array([0, 0, 0]), w_test=np.array([1, 1, 1]),
    )
    assert cal_inact["global_inactive"] is True
    assert cal_inact["zt_rank"][0] > cal_inact["zt_rank"][1] > cal_inact["zt_rank"][2]
    assert np.allclose(cal_inact["zt_fusion"][:2], 0.0) and cal_inact["zt_fusion"][2] == -1.0

    # 4. FP pruning report test
    fp_rep = fp_pruning_report(
        scores=np.array([10.0, 9.0, 5.0, 2.0, 1.0]),
        gt=np.array([True, False, True, False, False]),
        pool_mask=np.array([False, True, True, True, True]),
        fixed_base_mask=np.array([True, False, False, False, False]),
    )
    assert fp_rep["fp_pruned_0loss"] == 2 and fp_rep["fp_pruned_1loss"] == 3

    return {
        "upstream_probe_tests": "PASS",
        "signal_A_no_cross_endpoint": True,
        "signal_B_max_abs_err_vs_bruteforce": max_js_err,
        "signal_B_unk_and_dedup": True,
        "sentinel_and_inactive_guard": True,
        "fp_pruning_check": True,
    }


if __name__ == "__main__":
    print("[Stage 7 Core Self-Test PASS]", run_stage7_core_self_tests())
