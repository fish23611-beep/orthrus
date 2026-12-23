"""Stage 3.5 TimeGapStatistics audit & Qpos (strictly positive TRAIN gaps) module.

Key invariants:
- `Qorig` reproduces `src/mstc/time_gap.py:TimeGapStatistics.fit()` exactly (including `delta == 0`).
- `Qpos` computes `Q50 / Q90 / Q99` strictly on positive consecutive same-node TRAIN gaps (`delta_ns > 0`),
  preserving the original linear-interpolation quantile rule and exact nanosecond precision.
- Edge cases (`empty positive gaps`, `single distinct positive gap`, `rounded Q50 == Q90`) are explicitly
  flagged with true effective scale count; NEVER fabricates `+1 ns` to fake coverage.
- When `Q50_ns == Q90_ns` and a strictly larger observed positive gap exists in TRAIN, reports an optional
  comparison boundary (`next_distinct_observed_gap_ns`) and documents its effect on medium vs long scales.
- `delta == 0` is strictly excluded from history sampling in all modes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


def linear_quantile_from_sorted(sorted_vals: np.ndarray, q: float) -> float:
    """Exact linear-interpolation quantile matching `TimeGapStatistics._quantile_boundaries`."""
    n = int(sorted_vals.size)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty array")
    if n == 1:
        return float(sorted_vals[0])
    idx_float = float(q) * (n - 1)
    lo = int(idx_float)
    hi = min(lo + 1, n - 1)
    frac = idx_float - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


@dataclass
class ScaleBoundarySpec:
    mode: str  # "Qorig" | "Qpos" | "Qpos_next_distinct"
    n_total_gaps: int
    n_zero_gaps: int
    n_positive_gaps: int
    n_distinct_positive_gaps: int
    tau_short_ns: int | None
    tau_medium_ns: int | None
    tau_extreme_ns: int | None  # Q99 (diagnostics-only in MultiScaleNeighborLoader)
    tau_short_sec: float | None
    tau_medium_sec: float | None
    tau_extreme_sec: float | None
    status: str
    effective_scales: int
    alt_next_distinct_medium_ns: int | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_consecutive_train_gaps_ns(
    src: np.ndarray,
    dst: np.ndarray,
    t_ns: np.ndarray,
    num_nodes: int | None = None,
) -> dict[str, Any]:
    """Compute exact consecutive same-node TRAIN gaps (in int64 ns) + zero-gap source breakdown.

    Matches `TimeGapStatistics.fit()` (`src/mstc/time_gap.py:132-167`):
      for each event i:
        if last_seen[u] >= 0: emit (t[i] - last_seen[u])
        if last_seen[v] >= 0: emit (t[i] - last_seen[v])
        last_seen[u] = t[i]; last_seen[v] = t[i]
    """
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    t = np.asarray(t_ns, dtype=np.int64)
    n_ev = int(s.size)
    if n_ev == 0:
        return {
            "gaps_ns": np.empty(0, dtype=np.int64),
            "n_total_gaps": 0,
            "n_zero_gaps": 0,
            "n_pos_gaps": 0,
            "zero_from_dup_ts_non_selfloop": 0,
            "zero_from_selfloop_dual_read": 0,
            "selfloop_events": 0,
            "selfloop_pos_dual_reads": 0,
            "negative_clamped_gaps": 0,
            "ms_quantized_ts_events": 0,
            "float64_sec_roundtrip_mismatches": 0,
        }

    if num_nodes is None:
        num_nodes = int(max(int(s.max()), int(d.max())) + 1)

    last_seen = np.full(num_nodes, -1, dtype=np.int64)
    gaps = np.empty(2 * n_ev, dtype=np.int64)
    w = 0
    zero_non_sl = 0
    zero_sl_dual = 0
    sl_events = 0
    sl_pos_dual = 0
    neg_clamped = 0

    s_list = s.tolist()
    d_list = d.tolist()
    t_list = t.tolist()
    for i in range(n_ev):
        u = s_list[i]
        v = d_list[i]
        ti = t_list[i]
        lu = int(last_seen[u])
        lv = int(last_seen[v])
        is_sl = (u == v)
        if is_sl:
            sl_events += 1
        if lu >= 0:
            du = ti - lu
            if du < 0:
                neg_clamped += 1
                du = 0
            gaps[w] = du
            w += 1
            if du == 0:
                if is_sl:
                    zero_sl_dual += 1
                else:
                    zero_non_sl += 1
            elif is_sl:
                sl_pos_dual += 1
        if lv >= 0:
            dv = ti - lv
            if dv < 0:
                neg_clamped += 1
                dv = 0
            gaps[w] = dv
            w += 1
            if dv == 0:
                if is_sl:
                    zero_sl_dual += 1
                else:
                    zero_non_sl += 1
            elif is_sl:
                sl_pos_dual += 1
        last_seen[u] = ti
        last_seen[v] = ti

    gaps = gaps[:w]
    n_zero = int(np.sum(gaps == 0))
    n_pos = int(w - n_zero)
    ms_quant = int(np.sum((t % 1_000_000) == 0))

    # Check float64 seconds roundtrip precision loss on positive gaps
    pos = gaps[gaps > 0]
    if pos.size > 0:
        rt = np.rint((pos.astype(np.float64) / 1e9) * 1e9).astype(np.int64)
        rt_mismatch = int(np.sum(rt != pos))
    else:
        rt_mismatch = 0

    return {
        "gaps_ns": gaps,
        "n_total_gaps": int(w),
        "n_zero_gaps": n_zero,
        "n_pos_gaps": n_pos,
        "zero_from_dup_ts_non_selfloop": int(zero_non_sl),
        "zero_from_selfloop_dual_read": int(zero_sl_dual),
        "selfloop_events": int(sl_events),
        "selfloop_pos_dual_reads": int(sl_pos_dual),
        "negative_clamped_gaps": int(neg_clamped),
        "ms_quantized_ts_events": ms_quant,
        "float64_sec_roundtrip_mismatches": rt_mismatch,
    }


def fit_qorig_and_qpos_from_gaps(
    gaps_ns: np.ndarray,
    quantiles: Sequence[float] = (0.5, 0.9, 0.99),
) -> dict[str, ScaleBoundarySpec]:
    """Fit both `Qorig` (legacy all-gap float64-sec) and `Qpos` (strictly positive ns) boundaries."""
    g = np.asarray(gaps_ns, dtype=np.int64)
    n_total = int(g.size)
    zero_mask = g == 0
    n_zero = int(np.sum(zero_mask))
    pos = g[g > 0]
    n_pos = int(pos.size)

    # ---- Qorig (exact legacy TimeGapStatistics + seconds_boundaries_to_ns) ----
    if n_total == 0:
        qorig = ScaleBoundarySpec(
            mode="Qorig",
            n_total_gaps=0,
            n_zero_gaps=0,
            n_positive_gaps=0,
            n_distinct_positive_gaps=0,
            tau_short_ns=None,
            tau_medium_ns=None,
            tau_extreme_ns=None,
            tau_short_sec=None,
            tau_medium_sec=None,
            tau_extreme_sec=None,
            status="degenerate_empty_gaps",
            effective_scales=0,
            note="No finite gaps in TRAIN.",
        )
    else:
        g_sorted_sec = np.sort(g.astype(np.float64) / 1e9)
        b_sec = [linear_quantile_from_sorted(g_sorted_sec, q) for q in quantiles]
        ts_ns = int(round(b_sec[0] * 1_000_000_000))
        tm_ns = int(round(b_sec[1] * 1_000_000_000))
        te_ns = int(round(b_sec[2] * 1_000_000_000)) if len(b_sec) > 2 else None
        if ts_ns <= 0 and tm_ns <= 0:
            st, eff = "degenerate_short_and_medium_zero", (1 if n_pos > 0 else 0)
        elif ts_ns <= 0:
            st, eff = "degenerate_short_zero_q50_eq_0", (2 if n_pos > 0 else 0)
        elif ts_ns == tm_ns:
            st, eff = "degenerate_medium_empty_q50_eq_q90", (2 if n_pos > 0 else 0)
        else:
            st, eff = "ok_3_scales", 3
        qorig = ScaleBoundarySpec(
            mode="Qorig",
            n_total_gaps=n_total,
            n_zero_gaps=n_zero,
            n_positive_gaps=n_pos,
            n_distinct_positive_gaps=int(np.unique(pos).size) if n_pos > 0 else 0,
            tau_short_ns=ts_ns,
            tau_medium_ns=tm_ns,
            tau_extreme_ns=te_ns,
            tau_short_sec=b_sec[0],
            tau_medium_sec=b_sec[1],
            tau_extreme_sec=b_sec[2] if len(b_sec) > 2 else None,
            status=st,
            effective_scales=eff,
            note="Legacy TimeGapStatistics (includes delta==0, float64 seconds -> round(b*1e9)).",
        )

    # ---- Qpos (strictly positive delta_ns > 0 in exact nanosecond precision) ----
    if n_pos == 0:
        qpos = ScaleBoundarySpec(
            mode="Qpos",
            n_total_gaps=n_total,
            n_zero_gaps=n_zero,
            n_positive_gaps=0,
            n_distinct_positive_gaps=0,
            tau_short_ns=None,
            tau_medium_ns=None,
            tau_extreme_ns=None,
            tau_short_sec=None,
            tau_medium_sec=None,
            tau_extreme_sec=None,
            status="degenerate_no_positive_gaps",
            effective_scales=0,
            note="Zero strictly positive gaps in TRAIN; NO +1ns fabrication.",
        )
        return {"Qorig": qorig, "Qpos": qpos}

    pos_sorted = np.sort(pos)
    uniq_pos = np.unique(pos_sorted)
    n_dist = int(uniq_pos.size)
    q_vals_ns = [linear_quantile_from_sorted(pos_sorted, q) for q in quantiles]
    p_short_ns = int(round(q_vals_ns[0]))
    p_med_ns = int(round(q_vals_ns[1]))
    p_ext_ns = int(round(q_vals_ns[2])) if len(q_vals_ns) > 2 else None

    alt_next_ns: int | None = None
    if n_dist == 1:
        st = "degenerate_single_positive_gap"
        eff = 1
        note = "Only 1 distinct positive gap in TRAIN; short covers all positive gaps, medium/long empty; NO +1ns fabrication."
    elif p_short_ns == p_med_ns:
        # Check if a strictly larger observed positive gap exists in TRAIN
        gt_idx = int(np.searchsorted(uniq_pos, p_short_ns, side="right"))
        if gt_idx < n_dist:
            alt_next_ns = int(uniq_pos[gt_idx])
            st = "degenerate_medium_empty_q50_eq_q90"
            eff = 2
            note = (
                f"Rounded Q50_ns==Q90_ns=={p_short_ns}; medium scale is empty (NO +1ns fabrication). "
                f"Next distinct observed positive gap in TRAIN is {alt_next_ns} ns."
            )
        else:
            st = "degenerate_q50_eq_q90_at_max"
            eff = 1
            note = f"Rounded Q50_ns==Q90_ns==max_pos=={p_short_ns}; medium/long empty; NO +1ns fabrication."
    else:
        st = "ok_3_scales"
        eff = 3
        note = "Strictly positive TRAIN gaps (delta_ns > 0), exact nanosecond linear-interpolation quantiles."

    qpos = ScaleBoundarySpec(
        mode="Qpos",
        n_total_gaps=n_total,
        n_zero_gaps=n_zero,
        n_positive_gaps=n_pos,
        n_distinct_positive_gaps=n_dist,
        tau_short_ns=p_short_ns,
        tau_medium_ns=p_med_ns,
        tau_extreme_ns=p_ext_ns,
        tau_short_sec=p_short_ns / 1e9,
        tau_medium_sec=p_med_ns / 1e9,
        tau_extreme_sec=(p_ext_ns / 1e9) if p_ext_ns is not None else None,
        status=st,
        effective_scales=eff,
        alt_next_distinct_medium_ns=alt_next_ns,
        note=note,
    )

    out: dict[str, ScaleBoundarySpec] = {"Qorig": qorig, "Qpos": qpos}
    if alt_next_ns is not None:
        # Side-by-side comparison when Q50 == Q90 and next distinct positive gap exists
        has_longer = bool(uniq_pos[-1] > alt_next_ns)
        out["Qpos_next_distinct"] = ScaleBoundarySpec(
            mode="Qpos_next_distinct",
            n_total_gaps=n_total,
            n_zero_gaps=n_zero,
            n_positive_gaps=n_pos,
            n_distinct_positive_gaps=n_dist,
            tau_short_ns=p_short_ns,
            tau_medium_ns=alt_next_ns,
            tau_extreme_ns=p_ext_ns,
            tau_short_sec=p_short_ns / 1e9,
            tau_medium_sec=alt_next_ns / 1e9,
            tau_extreme_sec=(p_ext_ns / 1e9) if p_ext_ns is not None else None,
            status="alt_next_distinct_3_scales" if has_longer else "alt_next_distinct_2_scales_long_empty",
            effective_scales=3 if has_longer else 2,
            alt_next_distinct_medium_ns=alt_next_ns,
            note="Comparison boundary using next strictly larger observed positive TRAIN gap for tau_medium_ns.",
        )
    return out
