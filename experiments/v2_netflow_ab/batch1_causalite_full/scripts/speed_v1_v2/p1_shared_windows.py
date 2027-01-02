"""CausaLite P1 three-stream shared compact-CSR TEST replay (book_c + alert_conf).

Import after repo/module bootstrap. Shares window CSR graph construction
and global cumulative degree updates across Base (c), Residual (sh), and
Context (t) branches while keeping all POT calibrations, triggers, tracing,
corroboration, co-source damping, and alert decisions strictly independent.
"""
from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Any

import numpy as np


def _graph(ch: Any, ev: dict[str, np.ndarray], b: dict[str, Any], ids: np.ndarray, deg: np.ndarray, lut: np.ndarray | None):
    if lut is not None:
        lut[ids] = np.arange(ids.size, dtype=np.int32)
        ev = dict(ev, src=lut[ev["src"]], dst=lut[ev["dst"]])
        take: Any = ids
        n = int(ids.size)
        uniq = np.arange(n, dtype=np.int32)
    else:
        take = slice(None)
        n = int(b["num_nodes"])
        uniq = ids
    gamma = b["node_gamma"][take]
    g = ch.be.IntervalTemporalGraph(
        ev, n, b["node_types"][take], b["node_tpl_id"][take],
        b["node_role_id"][take], b["node_cat_id"][take],
        gamma, b["node_train_tpl_count"][take], deg[take],
        use_interval=True, hub_mode="adaptive_passive",
        hub_deg_passive=int(b["hub_deg_passive_val"]),
        hub_deg_subject=int(b["hub_deg_subject_val"]), top_k_subject_fanout=16,
    )
    return g, uniq, take, gamma


def _calc_conf(co_val: float, si_val: float, is_main: bool, thr: float, tau: float) -> float:
    # Exact formula & first-emit semantics aligned with ch3_trans_backend._run_stream_c:
    # tier 1 (main_yes): 1000.0 + float(co) / max(float(thr), 1e-6)
    # tier 2 (cold_yes):  500.0 + float(si) / max(float(tau), 1e-6)
    if is_main:
        return 1000.0 + float(co_val) / max(float(thr), 1e-6)
    return 500.0 + float(si_val) / max(float(tau), 1e-6)


def run_books(
    ch: Any,
    ctx: dict[str, Any],
    streams: dict[str, tuple[np.ndarray, Any, dict[str, Any], tuple[float, float]]],
    *,
    compact: bool = True,
    verify: bool = False,
    eval_fn: Any = None,
    fast_pot: bool = False,
    fast_csr: bool = False,
    pot_threads: int = 4,
    save_q_for: str | None = None,
) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, float]], dict[str, Any]]:
    """Returns (books, confs, timings).
    books[k]: dict[int, int]   global nid -> first emit ns
    confs[k]: dict[int, float] global nid -> aq_score / alert_conf
    If `save_q_for` is set (e.g. "t"), `timings["saved_q"]` holds the exact float32 `q`
    array aligned with the input event order (avoids duplicate POT transform in J_act_k8).
    """
    t0 = perf_counter()
    times: dict[str, Any] = defaultdict(float)
    b = ctx["bundle"]
    ev = b["test"]
    tick = int(ch.WINDOW_NS_15M)
    n = int(len(ev["src"]))
    books: dict[str, dict[int, int]] = {k: {} for k in streams}
    confs: dict[str, dict[int, float]] = {k: {} for k in streams}
    if not n or not streams:
        if save_q_for is not None:
            times["saved_q"] = np.empty(0, dtype=np.float32)
        return books, confs, {"wall_sec": perf_counter() - t0, "windows": 0, **dict(times)}

    order = None
    tf = ev["t_first"]
    if n > 1 and np.any(tf[1:] < tf[:-1]):
        order = np.argsort(tf, kind="mergesort")
        ev = ch._slice_events(ev, order)

    s = np.ascontiguousarray(ev["src"], dtype=np.int32)
    d = np.ascontiguousarray(ev["dst"], dtype=np.int32)
    gamma = np.ascontiguousarray(b["node_gamma"], dtype=np.float32)
    types = np.ascontiguousarray(b["node_types"], dtype=np.int8)
    seen_all = ctx["node_seen_all"]
    wins = ev["t_first"] // tick
    cuts = np.r_[0, np.flatnonzero(wins[1:] != wins[:-1]) + 1, n]
    times["windows"] = int(len(cuts) - 1)
    times["sorted_input"] = int(order is None)

    num_nodes = int(b["num_nodes"])
    deg = np.zeros(num_nodes, dtype=np.int32)
    lut = np.empty_like(deg) if compact else None
    for k, (score, cal, params, thresholds) in streams.items():
        if len(score) != n:
            raise ValueError(f"{k}: unexpected edge count {len(score)} != {n}")

    pbf = None
    pot_wrappers: dict[str, Any] = {}
    mark_gen = None
    cur_gen = 0
    ids_scratch = None
    if fast_pot or (fast_csr and compact):
        import p1_backend_fast as _pbf
        pbf = _pbf
        if fast_pot:
            for k, (_, cal, _, _) in streams.items():
                pot_wrappers[k] = pbf.FastPOTWrapper(cal, num_threads=pot_threads)
        if fast_csr and compact:
            mark_gen = np.zeros(num_nodes, dtype=np.uint32)
            ids_scratch = np.empty(min(max(65536, n // 4), num_nodes), dtype=np.int32)

    saved_q_sorted = np.empty(n, dtype=np.float32) if save_q_for is not None else None

    _eval = eval_fn if eval_fn is not None else ch._eval_split_m1b_and_attr
    ds = ch._DegreeStreamer()
    prev_q: dict[str, np.ndarray] = {}
    prev_start: int | None = None
    prev_w: int | None = None

    try:
        for a, z in zip(cuts[:-1], cuts[1:]):
            a_i, z_i = int(a), int(z)
            w = int(wins[a_i])
            lo = prev_start if prev_w == w - 1 else a_i
            end = (w + 1) * tick
            src, dst = s[a_i:z_i], d[a_i:z_i]

            t = perf_counter()
            ds.ingest_window(src, dst, deg)
            times["degree_sec"] += perf_counter() - t

            t = perf_counter()
            q_win: dict[str, np.ndarray] = {}
            triggered: list[str] = []
            for k, (score, cal, m, (thr, tau)) in streams.items():
                sc = score[a_i:z_i] if order is None else score[order[a_i:z_i]]
                if fast_pot:
                    q = pot_wrappers[k].transform_with_fam(sc, src, dst, gamma)
                else:
                    raw = ch.tf.familiarity_edge_score(np.asarray(sc, dtype=np.float32), src, dst, gamma)
                    q = cal.transform(raw)
                if not np.isfinite(q).all():
                    raise ValueError(f"Nonfinite POT {k} window {w}")
                q_win[k] = q
                if save_q_for == k and saved_q_sorted is not None:
                    saved_q_sorted[a_i:z_i] = q
                fire = bool(np.any(q >= float(m["weak"])))
                if not fire:
                    mx = -1.0
                    for idx in (src, dst):
                        # Exact cold-start pre-trigger: only unseen subject nodes
                        mask = (types[idx] == 0) & (~seen_all[idx])
                        if mask.any():
                            mx = max(mx, float((gamma[idx[mask]].astype(np.float64) * q[mask]).max()))
                    fire = mx > float(tau)
                if fire:
                    triggered.append(k)
                    times[f"{k}_triggers"] += 1
            times["transform_gate_sec"] += perf_counter() - t

            if triggered:
                t = perf_counter()
                hz = {
                    key: ev[key][lo:z_i]
                    for key in ("src", "dst", "rel", "rel_group", "stage", "t_first", "t_last", "count")
                }
                hrs = max(0.25, float(int(hz["t_last"].max()) - int(hz["t_first"].min())) / 3.6e12)
                if fast_csr and compact and pbf is not None and mark_gen is not None and lut is not None and ids_scratch is not None:
                    cur_gen += 1
                    if cur_gen >= 0xFFFFFFFF:
                        mark_gen.fill(0)
                        cur_gen = 1
                    graph, uniq, ids, ga = pbf.build_compact_graph_fast(
                        ch, hz, b, deg, lut, mark_gen, cur_gen, ids_scratch,
                    )
                    take: Any = ids
                else:
                    ids = np.unique(np.concatenate((hz["src"], hz["dst"]))).astype(np.int32, copy=False)
                    graph, uniq, take, ga = _graph(ch, hz, b, ids, deg, lut)
                un = ctx["un"][take]
                cold = (types[ids] == 0) & (~seen_all[ids])
                times["graphs"] += 1
                times["graph_sec"] += perf_counter() - t
                times["saved_graph_builds"] += len(triggered) - 1

                for k in triggered:
                    t = perf_counter()
                    _, _, m, (thr, tau) = streams[k]
                    qh = q_win[k] if lo == a_i else np.concatenate((prev_q[k], q_win[k]))
                    res = _eval(
                        graph, uniq, qh, float(m["weak"]), float(m["strong"]),
                        float(m["pair"]), hrs, un, gamma_real=ga,
                    )
                    co, si = res["co_c"], res["single_attr"]
                    main_yes = (co > float(thr)) & (co > 0.0)
                    cold_yes = cold & (si > float(tau)) & (si > 0.0)
                    yes = main_yes | cold_yes
                    if np.any(yes):
                        bk = books[k]
                        ck = confs[k]
                        for loc_i in np.flatnonzero(yes).tolist():
                            nid = int(ids[loc_i])
                            if nid not in bk:
                                bk[nid] = end
                                ck[nid] = _calc_conf(
                                    float(co[loc_i]), float(si[loc_i]),
                                    bool(main_yes[loc_i]), float(thr), float(tau),
                                )
                    times[f"{k}_eval_sec"] += perf_counter() - t
                    if "sub_timings" in res:
                        for sk, sv in res["sub_timings"].items():
                            times[f"sub_{sk}"] += float(sv)
                    del res, co, si, qh, main_yes, cold_yes, yes
                del graph, un, ga, hz, ids, take, uniq, cold
            prev_start, prev_w, prev_q = a_i, w, q_win
    finally:
        ds.close()

    if save_q_for is not None and saved_q_sorted is not None:
        if order is None:
            times["saved_q"] = saved_q_sorted
        else:
            q_orig = np.empty(n, dtype=np.float32)
            q_orig[order] = saved_q_sorted
            times["saved_q"] = q_orig

    times["wall_sec"] = perf_counter() - t0
    if verify:
        for k, (score, cal, m, thresholds) in streams.items():
            orig = ch._run_stream_c(
                ev_stream=b["test"], raw_edge_scores=score, ds_ctx=ctx,
                cal_pot=cal, m_pot=m, collect_null_only=False, thresholds_main=thresholds,
            )
            ref = orig["book_c"]
            if ref != books[k]:
                mismatch = [
                    (i, ref.get(i), books[k].get(i))
                    for i in sorted(set(ref) | set(books[k]))
                    if ref.get(i) != books[k].get(i)
                ]
                raise AssertionError(f"{k}: {len(mismatch)} differing IDs/times, sample {mismatch[:5]}")
            ed = orig["emitted_detail"]
            for nid, ref_det in ed.items():
                got_c = confs[k].get(nid)
                ref_c = float(ref_det["aq_score"])
                if got_c is None or abs(got_c - ref_c) > 1e-12:
                    raise AssertionError(f"{k}: alert_conf mismatch nid={nid} got={got_c} ref={ref_c}")
            del orig
    return books, confs, dict(times)


def synthetic_check(ch: Any, count: int = 100, eval_fn: Any = None) -> dict[str, Any]:
    tf = ch.tf

    def trial(seed: int):
        r = np.random.default_rng(seed)
        tick = ch.WINDOW_NS_15M
        n = 2000
        m = int(r.integers(20, 180))
        active = r.choice(n, 19, replace=False)
        src = r.choice(active, m).astype("i4")
        dst = r.choice(active, m).astype("i4")
        ts = r.choice([0, 1, 3, 5, 6, 7, 11], m) * tick + r.integers(0, 12, m)
        if seed % 2:
            ts.sort()
        ev = dict(
            src=src, dst=dst, t_first=ts, t_last=ts + r.integers(0, 10, m),
            rel=r.integers(0, 10, m, dtype="i1"), rel_group=r.integers(0, 6, m, dtype="i1"),
            stage=r.integers(0, 6, m, dtype="i1"), count=np.ones(m, dtype="i4"),
        )
        b = dict(
            val_uniq=np.arange(n), num_nodes=n, node_types=r.integers(0, 3, n, dtype="i1"),
            node_gamma=r.choice([0.5, 0.9, 1.0], n).astype("f4"),
            node_tpl_id=np.arange(n), node_role_id=r.integers(0, 10, n), node_cat_id=r.integers(0, 10, n),
            node_train_tpl_count=r.integers(0, 1100, n), hub_deg_passive_val=11,
            hub_deg_subject_val=12, test=ev,
        )
        ctx = dict(bundle=b, un=np.arange(n).astype("S36"), node_seen_all=r.random(n) > 0.5)
        streams = {
            k: (
                r.choice([0.0, 0.5, 1.0, 1.5, 2.0], m).astype("f4"),
                tf.QuantilePOTCalibrator().fit(r.random(1000) + 0.1 * i),
                dict(weak=[0.9, 1000.0, 1.2][i], strong=1.75, pair=0.95),
                (0.45, 1.8),
            )
            for i, k in enumerate("cst")
        }
        return ctx, streams

    for i in range(count):
        ctx, streams = trial(i)
        for mode in (True, False):
            run_books(ch, ctx, streams, compact=mode, verify=True, eval_fn=eval_fn)
    return {"synthetic_cases": count, "modes": 2, "branches": 3, "status": "PASS"}
