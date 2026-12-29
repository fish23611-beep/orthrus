"""Subject window features and POT calibration for active confirmation."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any

import numpy as np

from src.recon.contracts import Anchor, TemporalGraph


from inv_data import TICK_NS
R_WEAK_PRIMARY = 30.0


def _familiarity_edge_score(
    raw_score: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    node_gamma: np.ndarray,
) -> np.ndarray:
    """Exact mirror of `paper2.backend.familiarity_edge_score` (pure NumPy, zero sklearn)."""
    w = np.sqrt(node_gamma[src] * node_gamma[dst])
    return np.where(raw_score > 0.0, w * raw_score, raw_score).astype(np.float32)


class _QuantilePOTCalibrator:
    """Exact mirror of `paper2.backend_v2.QuantilePOTCalibrator` (pure NumPy, zero sklearn)."""

    def __init__(self, p0: float = 0.999, min_tail: int = 50, eps: float = 1e-3) -> None:
        self.p0 = float(p0)
        self.min_tail = int(min_tail)
        self.eps = float(eps)
        self.sorted_dev_: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_dev_: int = 0
        self.u_anchor_: float = 0.0
        self.q_u_: float = 0.0
        self.sigma_tail_: float = 1.0

    def fit(self, dev_scores: np.ndarray) -> "_QuantilePOTCalibrator":
        arr = np.sort(np.asarray(dev_scores, dtype=np.float64))
        n = int(arr.size)
        self.sorted_dev_ = arr
        self.n_dev_ = n
        u = float(np.quantile(arr, self.p0))
        tail_exc = arr[arr > u] - u
        if tail_exc.size < self.min_tail and n > self.min_tail:
            u_cand = float(arr[n - 1 - self.min_tail])
            if u_cand < u:
                u = u_cand
                tail_exc = arr[arr > u] - u
            if tail_exc.size < self.min_tail:
                pos = int(np.searchsorted(arr, u, side="left"))
                if pos > 0:
                    u = float(arr[pos - 1])
                    tail_exc = arr[arr > u] - u
        n_gt = int(tail_exc.size)
        self.u_anchor_ = u
        p_tail = float(n_gt + 1.0) / float(n + 1.0)
        self.q_u_ = float(-math.log10(p_tail))
        mean_exc = float(np.mean(tail_exc)) if n_gt > 0 else float(np.std(arr))
        self.sigma_tail_ = max(mean_exc, self.eps)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        sc = np.asarray(scores, dtype=np.float64)
        idx = np.searchsorted(self.sorted_dev_, sc, side="left")
        n_ge = (self.n_dev_ - idx).astype(np.float64)
        q = -np.log10((n_ge + 1.0) / (self.n_dev_ + 1.0))
        above = sc > self.u_anchor_
        if np.any(above):
            q[above] = self.q_u_ + (sc[above] - self.u_anchor_) / (self.sigma_tail_ * math.log(10.0))
        return q.astype(np.float32)

    def hourly_threshold_on_q(
        self, dev_q: np.ndarray, dev_hours: float, rate_per_hour: float, k_min: int = 10
    ) -> tuple[float, int]:
        n = int(dev_q.size)
        k = max(int(k_min), min(n - 1, int(round(float(rate_per_hour) * max(float(dev_hours), 1e-6)))))
        thr = float(np.partition(dev_q, n - k)[n - k])
        return thr, k


@dataclass
class SubjectWindowFeatures:
    """Compact SoA table of per-(subject, window) 4D features for one split or fold."""

    subj: np.ndarray       # int32[M]
    win: np.ndarray        # int64[M]
    first_ts: np.ndarray   # int64[M]
    role: np.ndarray       # int32[M]
    cold: np.ndarray       # int8[M] (0 or 1)
    deg_bkt: np.ndarray    # int16[M] (floor(log2(max(1, deg_w))))
    f1: np.ndarray         # float64[M]: max pre-POT familiarity score
    f2: np.ndarray         # float64[M]: # of last 3 completed windows with >=1 edge >= tw
    f3: np.ndarray         # float64[M]: 900s valid (in_rel, in_pt, out_rel, out_pt) combos
    f4: np.ndarray         # float64[M]: fraction of peer template families new to subject


def _extract_subject_window_features(
    ev: dict[str, np.ndarray],
    x_fam: np.ndarray,
    q_pot: np.ndarray,
    tw: float,
    node_types: np.ndarray,
    p1_role_id: np.ndarray,
    node_tpl_id: np.ndarray,
    f3_map: dict[tuple[int, int], int],
    train_subj_seen_tpls: dict[int, set[int]],
    *,
    win_to_blk: dict[int, int] | None = None,
) -> SubjectWindowFeatures:
    """Compute exact (f1, f2, f3, f4, role, cold, deg_bkt) for ALL active subjects in ALL windows.

    Deduplicates directed entity pairs `(w, src, dst)` first so multi-relation edges of the same
    directed pair count once. Never skips weak windows and never zero-fills.
    """
    src = ev["src"]
    dst = ev["dst"]
    tf_a = ev["t_first"]
    n_e = int(src.size)
    if n_e == 0:
        return SubjectWindowFeatures(
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        )

    # Filter to edges with at least one Subject endpoint BEFORE deduplication (huge speedup on CADETS_E5!)
    s_is_sub = (node_types[src] == 0)
    d_is_sub = (node_types[dst] == 0)
    keep = s_is_sub | d_is_sub
    if not np.any(keep):
        return SubjectWindowFeatures(
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
        )

    src_k = src[keep]
    dst_k = dst[keep]
    tf_k = tf_a[keep]
    w_k = (tf_k // int(TICK_NS)).astype(np.int64)
    x_k = x_fam[keep].astype(np.float64, copy=False)
    wk_k = (q_pot[keep] >= float(tw)).astype(np.int8)

    # Deduplicate directed window entity pairs `(w, src, dst)` taking max x, max is_weak, min t_first
    w_min = int(w_k.min())
    w_rel = w_k - w_min
    max_n = max(int(src_k.max()), int(dst_k.max()))
    max_wr = int(w_rel.max())
    if max_n < (1 << 24) and max_wr < (1 << 15) and int(w_rel.min()) >= 0:
        pkeys = (
            (w_rel.astype(np.uint64) << np.uint64(48))
            | (src_k.astype(np.uint64) << np.uint64(24))
            | dst_k.astype(np.uint64)
        )
        ord_p = np.argsort(pkeys, kind="mergesort")
        pk_s = pkeys[ord_p]
        is_new = np.empty(pk_s.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = pk_s[1:] != pk_s[:-1]
        starts = np.flatnonzero(is_new)
        del pkeys, pk_s, is_new
    else:
        ord_p = np.lexsort((dst_k, src_k, w_k))
        ws, ss, ds_s = w_k[ord_p], src_k[ord_p], dst_k[ord_p]
        is_new = np.empty(ws.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = (ws[1:] != ws[:-1]) | (ss[1:] != ss[:-1]) | (ds_s[1:] != ds_s[:-1])
        starts = np.flatnonzero(is_new)
        del ws, ss, ds_s, is_new

    p_src = src_k[ord_p][starts]
    p_dst = dst_k[ord_p][starts]
    p_w = w_k[ord_p][starts]
    p_tf = np.minimum.reduceat(tf_k[ord_p], starts)
    p_x = np.maximum.reduceat(x_k[ord_p], starts)
    p_wk = np.maximum.reduceat(wk_k[ord_p], starts)
    del src_k, dst_k, tf_k, w_k, x_k, wk_k, ord_p, starts

    # Expand deduplicated directed pairs into subject-incident rows `(subj, w, peer_tpl, x, is_weak, tf)`
    ms = (node_types[p_src] == 0)
    md = (node_types[p_dst] == 0)
    sub_all = np.concatenate([p_src[ms], p_dst[md]]).astype(np.int32, copy=False)
    peer_tpl_all = np.concatenate([node_tpl_id[p_dst[ms]], node_tpl_id[p_src[md]]]).astype(np.int32, copy=False)
    w_all = np.concatenate([p_w[ms], p_w[md]]).astype(np.int64, copy=False)
    tf_all = np.concatenate([p_tf[ms], p_tf[md]]).astype(np.int64, copy=False)
    x_all = np.concatenate([p_x[ms], p_x[md]]).astype(np.float64, copy=False)
    wk_all = np.concatenate([p_wk[ms], p_wk[md]]).astype(np.int8, copy=False)
    del p_src, p_dst, p_w, p_tf, p_x, p_wk, ms, md

    # Sort by (subj, w) to segment into `(subj, w)` observations!
    ord_sw = np.lexsort((w_all, sub_all))
    sub_s = sub_all[ord_sw]
    w_s = w_all[ord_sw]
    ptpl_s = peer_tpl_all[ord_sw]
    tf_s = tf_all[ord_sw]
    x_s = x_all[ord_sw]
    wk_s = wk_all[ord_sw]
    del sub_all, w_all, peer_tpl_all, tf_all, x_all, wk_all, ord_sw

    n_inc = int(sub_s.size)
    chg_sw = np.empty(n_inc, dtype=bool)
    chg_sw[0] = True
    chg_sw[1:] = (sub_s[1:] != sub_s[:-1]) | (w_s[1:] != w_s[:-1])
    sw_starts = np.flatnonzero(chg_sw)
    sw_ends = np.empty_like(sw_starts)
    sw_ends[:-1] = sw_starts[1:]
    sw_ends[-1] = n_inc
    del chg_sw

    M = int(sw_starts.size)
    out_subj = sub_s[sw_starts]
    out_win = w_s[sw_starts]
    out_first_ts = np.minimum.reduceat(tf_s, sw_starts)
    out_deg = (sw_ends - sw_starts).astype(np.int32)
    out_deg_bkt = np.floor(np.log2(np.maximum(1, out_deg))).astype(np.int16)
    out_role = p1_role_id[out_subj].astype(np.int32, copy=False)
    out_f1 = np.maximum.reduceat(x_s, sw_starts)
    out_has_weak = np.maximum.reduceat(wk_s, sw_starts).astype(np.int8)

    # f3: direct O(1) lookup from precomputed native 900s f3_map
    out_f3 = np.zeros(M, dtype=np.float64)
    if f3_map:
        f3_get = f3_map.get
        for idx, (sn, wn) in enumerate(zip(out_subj.tolist(), out_win.tolist())):
            v = f3_get((sn, wn), 0)
            if v:
                out_f3[idx] = float(v)

    # f2 (last 3 completed windows with >=1 weak edge) & f4 (novel peer template family ratio, cold separate)
    # Fast path: single-window subjects not in TRAIN have cold=1, f4=1.0, f2=has_weak[i]!
    out_f2 = out_has_weak.astype(np.float64)
    out_cold = np.ones(M, dtype=np.int8)
    out_f4 = np.ones(M, dtype=np.float64)

    # Segment `out_subj` into per-subject runs [sa:sb]
    chg_s = np.empty(M, dtype=bool)
    chg_s[0] = True
    chg_s[1:] = out_subj[1:] != out_subj[:-1]
    s_starts = np.flatnonzero(chg_s)
    s_ends = np.empty_like(s_starts)
    s_ends[:-1] = s_starts[1:]
    s_ends[-1] = M
    del chg_s

    subj_list = out_subj.tolist()
    win_list = out_win.tolist()
    hw_list = out_has_weak.tolist()
    st_list = sw_starts.tolist()
    en_list = sw_ends.tolist()

    for sa, sb in zip(s_starts.tolist(), s_ends.tolist()):
        s_nid = subj_list[sa]
        in_tr = s_nid in train_subj_seen_tpls
        if (sb - sa) == 1 and not in_tr:
            # 99% fast path: single window, never seen in TRAIN -> cold=1, f4=1.0, f2=has_weak!
            continue
        seen_tpls = set(train_subj_seen_tpls[s_nid]) if in_tr else set()
        weak_wins: list[tuple[int, int]] = []  # recent (w, blk) where has_weak == 1
        for i in range(sa, sb):
            wi = win_list[i]
            blk_i = win_to_blk.get(wi, 0) if win_to_blk is not None else 0
            if hw_list[i]:
                weak_wins.append((wi, blk_i))
            # f2: count of weak windows in {wi-2, wi-1, wi} within same block
            cnt_f2 = 0
            for w_prev, b_prev in reversed(weak_wins):
                if (wi - w_prev) <= 2 and b_prev == blk_i:
                    cnt_f2 += 1
                elif (wi - w_prev) > 2:
                    break
            out_f2[i] = float(cnt_f2)

            # f4 & cold
            w_tpls = set(ptpl_s[st_list[i] : en_list[i]].tolist())
            if not seen_tpls:
                out_cold[i] = 1
                out_f4[i] = 1.0
            else:
                out_cold[i] = 0
                out_f4[i] = float(len(w_tpls - seen_tpls)) / float(max(1, len(w_tpls)))
            seen_tpls.update(w_tpls)

    return SubjectWindowFeatures(
        subj=out_subj,
        win=out_win,
        first_ts=out_first_ts,
        role=out_role,
        cold=out_cold,
        deg_bkt=out_deg_bkt,
        f1=out_f1,
        f2=out_f2,
        f3=out_f3,
        f4=out_f4,
    )


