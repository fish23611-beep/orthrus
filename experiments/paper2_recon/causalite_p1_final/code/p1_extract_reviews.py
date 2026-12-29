#!/usr/bin/env python3
"""Stage 2 Extractor: Processes ALL 18 methods x 5 seeds per dataset (pure CPU, read-only on history):
  - Verifies 100% TP/FP parity against historical CSVs (`manifest_inputs.csv`)
  - Produces compact `review_tc6.summarize()` JSONs for `queue_offline`, `queue_online`, `full_native`, `full_combo`
    (with internal `MSTC_Main`/`MSTC_LowFP` strictly isolated in `cells_internal/`)
  - Computes per-cell binary, subject coverage, 12-scenario hit flags, PM6 CADETS_E3 68/72 sensitivity,
    exclusive-entity sensitivity, and online first-hit latency
  - Exports label-free root shards to `$D/inputs/shards/roots_<DS>.parquet` for DuckDB merge into
    `$D/inputs/unified_alert_roots.parquet`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import duckdb
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import p1_common as pc  # noqa: E402
import review_tc6 as rev  # noqa: E402

FULL_ROOTS_CUTOFF = 1000


def _compute_cell_metrics(
    pred_mask: np.ndarray,
    tr: dict[str, Any],
    *,
    missing4_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    gt_mask = tr["gt_mask"]
    subj_mask = tr["subject_mask"]
    scen_mask = tr["scen_mask"]
    sc_names = tr["scen_names"]
    n = int(tr["eval_universe"])
    p = int(tr["n_gt_active"])

    tp_m = pred_mask & gt_mask
    fp_m = pred_mask & (~gt_mask)
    tp = int(tp_m.sum())
    fp = int(fp_m.sum())
    fn = p - tp
    tn = n - p - fp
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(p) if p > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mcc = pc.scalar_mcc(tp, fp, n, p)

    # Per-scenario hits: full GT, subject-only GT, and exclusive-only GT (bit_count == 1)
    tp_pos = np.flatnonzero(tp_m)
    tp_sm = scen_mask[tp_pos]
    tp_is_subj = subj_mask[tp_pos]
    # Vectorized bit_count for up to 3 scenarios
    bc = ((tp_sm & 1) != 0).astype(np.int8) + ((tp_sm & 2) != 0).astype(np.int8) + ((tp_sm & 4) != 0).astype(np.int8)
    excl_m = bc == 1

    sc_hits: dict[str, int] = {}
    sc_subj_hits: dict[str, int] = {}
    sc_excl_hits: dict[str, int] = {}
    for si, sn in enumerate(sc_names):
        bit = 1 << si
        in_sc = (tp_sm & bit) != 0
        sc_hits[sn] = int(np.any(in_sc))
        sc_subj_hits[sn] = int(np.any(in_sc & tp_is_subj))
        sc_excl_hits[sn] = int(np.any(in_sc & excl_m))

    n_alerts = tp + fp
    n_subj_alerts = int(np.sum(pred_mask & subj_mask))
    n_subj_tp = int(np.sum(tp_m & subj_mask))

    out: dict[str, Any] = {
        "eval_universe": n, "n_gt_active": p,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "n_alerts": n_alerts, "is_empty": int(n_alerts == 0),
        "n_subj_alerts": n_subj_alerts, "n_subj_tp": n_subj_tp,
        "Precision": round(prec, 6), "Recall": round(rec, 6),
        "F1": round(f1, 6), "MCC": round(mcc, 6),
        "n_scenarios_detected": sum(sc_hits.values()),
        "n_scenarios_total": len(sc_names),
        "n_scenarios_subj": sum(sc_subj_hits.values()),
        "n_scenarios_excl": sum(sc_excl_hits.values()),
        "sc_hits": sc_hits,
        "sc_subj_hits": sc_subj_hits,
        "sc_excl_hits": sc_excl_hits,
    }

    # PM6 CADETS_E3 68/72 common-mappable subset sensitivity
    if missing4_mask is not None:
        keep = ~missing4_mask
        n68 = int(keep.sum())
        p68 = int((gt_mask & keep).sum())
        tp68_m = pred_mask & gt_mask & keep
        tp68 = int(tp68_m.sum())
        fp68 = int((pred_mask & (~gt_mask) & keep).sum())
        pr68 = tp68 / float(tp68 + fp68) if (tp68 + fp68) > 0 else 0.0
        rc68 = tp68 / float(p68) if p68 > 0 else 0.0
        f168 = 2.0 * pr68 * rc68 / (pr68 + rc68) if (pr68 + rc68) > 0 else 0.0
        mcc68 = pc.scalar_mcc(tp68, fp68, n68, p68)
        sm68 = scen_mask[np.flatnonzero(tp68_m)]
        sc68 = sum(1 for si in range(len(sc_names)) if np.any((sm68 & (1 << si)) != 0))
        out["c68_TP"] = tp68; out["c68_FP"] = fp68; out["c68_N"] = n68; out["c68_GT"] = p68
        out["c68_Precision"] = round(pr68, 6); out["c68_Recall"] = round(rc68, 6)
        out["c68_F1"] = round(f168, 6); out["c68_MCC"] = round(mcc68, 6)
        out["c68_scenes"] = sc68
    return out


def _online_latencies(
    alerts_map: dict[str, int], tr: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    t0_test = int(tr["test_start_ns"])
    sc_first = tr["scen_first_event_ns"]
    out: dict[str, dict[str, Any]] = {}
    for sn in tr["scen_names"]:
        s_u = tr["scen_uuids"][sn]
        hits_t = [int(alerts_map[u]) for u in s_u if u in alerts_map]
        if hits_t:
            t_hit = min(hits_t)
            t_ev = int(sc_first[sn])
            out[sn] = {
                "hit": 1,
                "first_emit_ns": t_hit,
                "scen_first_event_ns": t_ev,
                "delay_vs_scen_sec": round((t_hit - t_ev) / 1e9, 3),
                "delay_vs_scen_wins": int((t_hit // pc.TICK_NS - 1) - (t_ev // pc.TICK_NS)),
                "delay_vs_test_start_sec": round((t_hit - t0_test) / 1e9, 3),
            }
        else:
            out[sn] = {
                "hit": 0, "first_emit_ns": None, "scen_first_event_ns": int(sc_first[sn]),
                "delay_vs_scen_sec": None, "delay_vs_scen_wins": None, "delay_vs_test_start_sec": None,
            }
    return out


def _append_queue_roots(
    buf: list[tuple],
    ds: str, sd: int, method: str, track: str,
    pos_ord: np.ndarray,
    tie_blocks: np.ndarray,
    avail_times: np.ndarray,
    tr: dict[str, Any],
    order_kind: str,
    cutoff: int,
) -> None:
    uuids = tr["uuids"]
    ntypes = tr["node_types"]
    for rk0, (pos, tb, at) in enumerate(zip(pos_ord.tolist(), tie_blocks.tolist(), avail_times.tolist())):
        nt = pc.NTYPE_ID_TO_NAME[int(ntypes[pos])]
        buf.append((ds, sd, method, track, f"{nt}:{uuids[pos]}", nt, int(at), rk0 + 1, int(tb), order_kind, int(cutoff)))


def _score_tie_blocks_desc(scores_ord: np.ndarray) -> np.ndarray:
    if scores_ord.size == 0:
        return np.empty(0, dtype=np.int64)
    chg = np.empty(scores_ord.size, dtype=bool)
    chg[0] = False
    chg[1:] = scores_ord[1:] != scores_ord[:-1]
    return np.cumsum(chg, dtype=np.int64)


def _top_k_pos_desc(scores: np.ndarray, k: int) -> np.ndarray:
    n = int(scores.size)
    k_take = min(k, n)
    if k_take <= 0:
        return np.empty(0, dtype=np.int64)
    if k_take < n:
        part = np.argpartition(-scores, k_take - 1)[:k_take]
        sub_ord = np.lexsort((part, -scores[part]))
        return part[sub_ord]
    return np.lexsort((np.arange(n, dtype=np.int64), -scores))


def run_dataset_extract(ds: str, *, force: bool = False) -> dict[str, Any]:
    ds_u = ds.upper()
    pc.ensure_dirs()
    out_stats_p = pc.D_CACHE / f"cell_stats_{ds_u}.json"
    out_pq_p = pc.D_INPUTS / f"shards/roots_{ds_u}.parquet"
    out_idx_p = pc.D_INPUTS / f"shards/index_{ds_u}.csv"

    if (not force) and out_stats_p.exists() and out_pq_p.exists() and out_idx_p.exists():
        print(f"[EXTRACT {ds_u}] Already cached, skipping.", flush=True)
        return json.loads(out_stats_p.read_text(encoding="utf-8"))

    t0 = perf_counter()
    print(f"[EXTRACT {ds_u}] Starting extraction across 18 methods x 5 seeds...", flush=True)
    tr = pc.load_canonical_truth(ds_u)
    eval_u = tr["eval_uuids"]
    u2p = tr["uuid_to_pos"]
    n_univ = int(tr["eval_universe"])
    y_vec = tr["gt_mask"].astype(np.int8)
    s_vec = tr["subject_mask"].astype(np.int8)
    m_vec = tr["scen_mask"].astype(np.int32)
    sc_names = tr["scen_names"]
    sc_sizes = tr["scen_sizes"]
    sc_nsub = tr["scen_nsubject"]

    missing4_mask = None
    if ds_u == "CADETS_E3":
        m4 = pc.load_cadets_e3_missing4()
        missing4_mask = np.array([u in m4 for u in tr["uuids"]], dtype=bool)
        assert int(missing4_mask.sum()) == 4

    mf_rows = [r for r in pc.read_csv(pc.TABLES_DIR / "manifest_inputs.csv") if r["dataset"] == ds_u]
    mf_by_ms = {(r["method"], int(r["seed"])): r for r in mf_rows}

    cell_records: list[dict[str, Any]] = []
    latency_records: list[dict[str, Any]] = []
    index_records: list[dict[str, Any]] = []
    root_rows_buf: list[tuple] = []

    for m_name in pc.ALL_METHODS_18:
        is_internal = m_name in pc.INTERNAL_MSTC_2
        rev_base = (pc.D_REVIEW / "cells_internal") if is_internal else (pc.D_REVIEW / "cells")

        for sd in pc.SEEDS:
            rec = mf_by_ms[(m_name, sd)]
            ref_tp = int(rec["ref_TP"]); ref_fp = int(rec["ref_FP"])

            if m_name in ("11_k8", "Base-C", "MSTC_Main", "MSTC_LowFP"):
                if m_name == "11_k8":
                    a_map, c_map, _ = pc.load_11k8_cell(ds_u, sd, eval_u)
                elif m_name == "Base-C":
                    a_map, c_map = pc.load_base_c_cell(ds_u, sd, eval_u)
                else:
                    a_map, c_map = pc.load_mstc_9g_cell(ds_u, sd, rec["aux_path"], eval_u)

                pred_mask = np.zeros(n_univ, dtype=bool)
                for u in a_map:
                    pred_mask[u2p[u]] = True
                cm = _compute_cell_metrics(pred_mask, tr, missing4_mask=missing4_mask)
                assert cm["TP"] == ref_tp and cm["FP"] == ref_fp, (
                    f"{m_name} {ds_u} S{sd}: TP/FP mismatch got={cm['TP']}/{cm['FP']} ref={ref_tp}/{ref_fp}"
                )

                # 1) queue_offline: canonical uuid ASC input, ordered=False, key=aq_score (matches Q0 exact!)
                u_sorted = sorted(a_map.keys())
                pos_can = np.array([u2p[u] for u in u_sorted], dtype=np.int64)
                aq_can = np.array([float(c_map[u]) for u in u_sorted], dtype=np.float64)
                ts_can = np.array([int(a_map[u]) for u in u_sorted], dtype=np.int64)
                # For MSTC_Main/LowFP if all confs==0 -> single tie block naturally!
                sum_off = rev.summarize(
                    aq_can, y_vec[pos_can], s_vec[pos_can], m_vec[pos_can],
                    sc_names, sc_sizes, sc_nsub, ordered=False,
                )
                pc.atomic_write_json(rev_base / f"queue_offline/{m_name}/{ds_u}_S{sd}.json", sum_off)

                # 2) queue_online: ordered=True by emit_time_ns ASC (same-window tie block; inside sorted by -aq, uuid)
                if pos_can.size > 0:
                    ord_on = np.lexsort((pos_can, -aq_can, ts_can))
                    pos_on = pos_can[ord_on]
                    ts_on = ts_can[ord_on]
                    sum_on = rev.summarize(
                        ts_on, y_vec[pos_on], s_vec[pos_on], m_vec[pos_on],
                        sc_names, sc_sizes, sc_nsub, ordered=True,
                    )
                else:
                    pos_on = np.empty(0, dtype=np.int64)
                    ts_on = np.empty(0, dtype=np.int64)
                    sum_on = rev.summarize(
                        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8),
                        np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int32),
                        sc_names, sc_sizes, sc_nsub, ordered=True,
                    )
                pc.atomic_write_json(rev_base / f"queue_online/{m_name}/{ds_u}_S{sd}.json", sum_on)

                # Online scenario latencies
                lat = _online_latencies(a_map, tr)
                for sn, lv in lat.items():
                    latency_records.append({"method": m_name, "dataset": ds_u, "seed": sd, "scenario": sn, **lv})

                # Export roots ONLY for Paper 1 methods (11_k8 & Base-C) into unified_alert_roots.parquet!
                if not is_internal:
                    # queue_offline roots
                    if pos_can.size > 0:
                        ord_off = np.lexsort((pos_can, -aq_can))
                        p_off = pos_can[ord_off]; sc_off = aq_can[ord_off]; t_off = ts_can[ord_off]
                        tb_off = _score_tie_blocks_desc(sc_off)
                        _append_queue_roots(root_rows_buf, ds_u, sd, m_name, "queue_offline", p_off, tb_off, t_off, tr, "aq_score_desc_uuid_asc", int(p_off.size))
                    index_records.append({
                        "dataset": ds_u, "seed": sd, "method": m_name, "track": "queue_offline",
                        "queue_len": int(pos_can.size), "is_empty": int(pos_can.size == 0),
                        "eval_universe": n_univ, "cutoff": int(pos_can.size), "order_kind": "aq_score_desc_uuid_asc",
                    })
                    # queue_online roots
                    if pos_on.size > 0:
                        chg_on = np.empty(ts_on.size, dtype=bool); chg_on[0] = False; chg_on[1:] = ts_on[1:] != ts_on[:-1]
                        tb_on = np.cumsum(chg_on, dtype=np.int64)
                        _append_queue_roots(root_rows_buf, ds_u, sd, m_name, "queue_online", pos_on, tb_on, ts_on, tr, "emit_time_asc_win_block", int(pos_on.size))
                    index_records.append({
                        "dataset": ds_u, "seed": sd, "method": m_name, "track": "queue_online",
                        "queue_len": int(pos_on.size), "is_empty": int(pos_on.size == 0),
                        "eval_universe": n_univ, "cutoff": int(pos_on.size), "order_kind": "emit_time_asc_win_block",
                    })

                cell_records.append({
                    "method": m_name, "group": rec["group"], "in_paper_main": int(rec["in_paper_main"]),
                    "dataset": ds_u, "seed": sd,
                    "score_cov_nodes": n_univ if m_name in ("11_k8", "Base-C") else 0,
                    "score_cov_rate": 1.0 if m_name in ("11_k8", "Base-C") else 0.0,
                    "adp_pidsmaker": float(rec["ref_adp_pm"]),
                    "adp_tie_safe": float(rec["ref_adp_ts"]),
                    "wall_sec": rec["ref_wall_sec"], "peak_rss_mib": rec["ref_peak_rss_mib"], "peak_vram_mib": rec["ref_peak_vram_mib"],
                    **cm,
                })

            else:
                # External baseline (7 Untuned + 7 Tuned)
                pred_mask, scores, cov, thr = pc.load_external_cell_vectors(rec, tr)
                cm = _compute_cell_metrics(pred_mask, tr, missing4_mask=missing4_mask)
                assert cm["TP"] == ref_tp and cm["FP"] == ref_fp, (
                    f"{m_name} {ds_u} S{sd}: TP/FP mismatch got={cm['TP']}/{cm['FP']} ref={ref_tp}/{ref_fp}"
                )

                # 1) queue_offline (emitted alerts ranked by native anomaly_score)
                idxs = np.flatnonzero(pred_mask)
                sc_q = scores[idxs]
                sum_off = rev.summarize(
                    sc_q, y_vec[idxs], s_vec[idxs], m_vec[idxs],
                    sc_names, sc_sizes, sc_nsub, ordered=False,
                )
                pc.atomic_write_json(rev_base / f"queue_offline/{m_name}/{ds_u}_S{sd}.json", sum_off)

                if idxs.size > 0:
                    ord_q = np.lexsort((idxs, -sc_q))
                    p_q = idxs[ord_q]; s_q_ord = sc_q[ord_q]
                    tb_q = _score_tie_blocks_desc(s_q_ord)
                    at_q = np.full(p_q.size, -1, dtype=np.int64)
                    _append_queue_roots(root_rows_buf, ds_u, sd, m_name, "queue_offline", p_q, tb_q, at_q, tr, "anomaly_score_desc", int(p_q.size))
                index_records.append({
                    "dataset": ds_u, "seed": sd, "method": m_name, "track": "queue_offline",
                    "queue_len": int(idxs.size), "is_empty": int(idxs.size == 0),
                    "eval_universe": n_univ, "cutoff": int(idxs.size), "order_kind": "anomaly_score_desc",
                })

                # 2) full_native (all eval_universe nodes ranked by disk anomaly_score)
                sum_fn = rev.summarize(
                    scores, y_vec, s_vec, m_vec,
                    sc_names, sc_sizes, sc_nsub, ordered=False,
                )
                pc.atomic_write_json(rev_base / f"full_native/{m_name}/{ds_u}_S{sd}.json", sum_fn)
                top_fn = _top_k_pos_desc(scores, FULL_ROOTS_CUTOFF)
                _append_queue_roots(
                    root_rows_buf, ds_u, sd, m_name, "full_native",
                    top_fn, _score_tie_blocks_desc(scores[top_fn]), np.full(top_fn.size, -1, dtype=np.int64),
                    tr, "anomaly_score_desc", FULL_ROOTS_CUTOFF,
                )
                index_records.append({
                    "dataset": ds_u, "seed": sd, "method": m_name, "track": "full_native",
                    "queue_len": n_univ, "is_empty": 0,
                    "eval_universe": n_univ, "cutoff": FULL_ROOTS_CUTOFF, "order_kind": "anomaly_score_desc",
                })

                # 3) full_combo (fair control: own emitted alerts promoted strictly above own background!)
                if idxs.size > 0:
                    combo_sc = scores.copy()
                    sc_max = float(np.max(scores))
                    sc_min_al = float(np.min(sc_q))
                    combo_sc[idxs] = sc_q + (sc_max - sc_min_al + 1000.0)
                    sum_fc = rev.summarize(
                        combo_sc, y_vec, s_vec, m_vec,
                        sc_names, sc_sizes, sc_nsub, ordered=False,
                    )
                    top_fc = _top_k_pos_desc(combo_sc, FULL_ROOTS_CUTOFF)
                    tb_fc = _score_tie_blocks_desc(combo_sc[top_fc])
                    del combo_sc
                else:
                    sum_fc = sum_fn
                    top_fc = top_fn
                    tb_fc = _score_tie_blocks_desc(scores[top_fc])
                pc.atomic_write_json(rev_base / f"full_combo/{m_name}/{ds_u}_S{sd}.json", sum_fc)
                _append_queue_roots(
                    root_rows_buf, ds_u, sd, m_name, "full_combo",
                    top_fc, tb_fc, np.full(top_fc.size, -1, dtype=np.int64),
                    tr, "own_alert_promoted_score_desc", FULL_ROOTS_CUTOFF,
                )
                index_records.append({
                    "dataset": ds_u, "seed": sd, "method": m_name, "track": "full_combo",
                    "queue_len": n_univ, "is_empty": 0,
                    "eval_universe": n_univ, "cutoff": FULL_ROOTS_CUTOFF, "order_kind": "own_alert_promoted_score_desc",
                })

                cell_records.append({
                    "method": m_name, "group": rec["group"], "in_paper_main": int(rec["in_paper_main"]),
                    "dataset": ds_u, "seed": sd,
                    "score_cov_nodes": int(cov),
                    "score_cov_rate": round(cov / float(n_univ), 6),
                    "adp_pidsmaker": float(rec["ref_adp_pm"]),
                    "adp_tie_safe": float(rec["ref_adp_ts"]),
                    "wall_sec": rec["ref_wall_sec"], "peak_rss_mib": rec["ref_peak_rss_mib"], "peak_vram_mib": rec["ref_peak_vram_mib"],
                    **cm,
                })
                del pred_mask, scores
        gc.collect()
        print(f"  [EXTRACT {ds_u:13s}] done {m_name:14s} (elapsed {perf_counter()-t0:.1f}s)", flush=True)

    # Append Base-C full_native/full_combo & 11_k8 full_combo top-1000 roots from cbg_abl shards if already present
    for sd in pc.SEEDS:
        cbg_p = pc.D_CACHE / f"cbg_abl_{ds_u}_s{sd}.json"
        if cbg_p.exists():
            cbg = json.loads(cbg_p.read_text(encoding="utf-8"))
            for rlist, m_n, trk, okind in (
                (cbg["roots_c_full"], "Base-C", "full_native", "c_score_desc"),
                (cbg["roots_c_combo"], "Base-C", "full_combo", "c_score_desc"),
                (cbg["roots_k11_combo"], "11_k8", "full_combo", "fixed_c_bg_11k8_promoted_desc"),
            ):
                for r in rlist:
                    root_rows_buf.append((
                        r["dataset"], int(r["seed"]), r["method"], r["track"],
                        r["entity_key"], r["entity_type"], int(r["available_time"]),
                        int(r["rank"]), int(r["tie_block"]), okind, int(r["cutoff"]),
                    ))
                index_records.append({
                    "dataset": ds_u, "seed": sd, "method": m_n, "track": trk,
                    "queue_len": n_univ, "is_empty": 0,
                    "eval_universe": n_univ, "cutoff": FULL_ROOTS_CUTOFF, "order_kind": okind,
                })

    # Write per-dataset Parquet shard via DuckDB (ZSTD compressed, label-free!)
    out_pq_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_pq_p.with_suffix(".tmp.csv")
    import csv as _csv
    cols = ["dataset", "seed", "method", "track", "entity_key", "entity_type", "available_time", "rank", "tie_block", "order_kind", "cutoff"]
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(cols)
        w.writerows(root_rows_buf)
    tmp_pq = out_pq_p.with_suffix(".tmp.parquet")
    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT
                CAST(dataset AS VARCHAR) AS dataset,
                CAST(seed AS INTEGER) AS seed,
                CAST(method AS VARCHAR) AS method,
                CAST(track AS VARCHAR) AS track,
                CAST(entity_key AS VARCHAR) AS entity_key,
                CAST(entity_type AS VARCHAR) AS entity_type,
                CAST(available_time AS BIGINT) AS available_time,
                CAST(rank AS INTEGER) AS rank,
                CAST(tie_block AS INTEGER) AS tie_block,
                CAST(order_kind AS VARCHAR) AS order_kind,
                CAST(cutoff AS INTEGER) AS cutoff
            FROM read_csv('{tmp_csv}', header=true)
        ) TO '{tmp_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    con.close()
    tmp_csv.unlink(missing_ok=True)
    os.replace(tmp_pq, out_pq_p)
    pc.write_csv(out_idx_p, index_records)

    payload = {
        "dataset": ds_u,
        "sec": round(perf_counter() - t0, 3),
        "n_root_rows": len(root_rows_buf),
        "cell_records": cell_records,
        "latency_records": latency_records,
    }
    pc.atomic_write_json(out_stats_p, payload)
    print(f"[EXTRACT {ds_u}] DONE in {payload['sec']:.1f}s | root_rows={len(root_rows_buf):,}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.dataset.upper() == "ALL":
        for ds in pc.ALL_DATASETS:
            run_dataset_extract(ds, force=args.force)
    else:
        run_dataset_extract(args.dataset.upper(), force=args.force)


if __name__ == "__main__":
    main()
