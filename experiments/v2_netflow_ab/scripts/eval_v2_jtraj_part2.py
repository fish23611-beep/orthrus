#!/usr/bin/env python3
"""V2 Part 2 (runs under PY / duckdb_audit_venv):
Builds V2 TemporalGraph / ValRawEvents / F3 maps in isolated V2 CAUSALITE_DATA and traces
exact closed-window active confirmation trajectories (`k_h=16` and `k_h=8`) using the exact
algorithm of `v23_stage1_audit.py` on V2 `C_s0.json`, V2 `C_trans_s0.json`, and V2 `S_trans_agg`.
ZERO V1 history assumptions or assertions!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np


def _norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def _fast_raw_node_window_counts(g: Any, tick_ns: int) -> dict[int, dict[int, int]]:
    lens = np.diff(g.raw_ts_ptr)
    if g.raw_ts_vals.size == 0:
        return {}
    w_raw = (g.raw_ts_vals // int(tick_ns)).astype(np.int64)
    w_min = int(w_raw.min())
    w_span = int(w_raw.max()) - w_min + 1
    assert w_span < (1 << 24), f"Unexpected window span {w_span}"
    w_off = (w_raw - w_min).astype(np.uint64)

    src_r = np.repeat(g.src, lens).astype(np.uint64)
    dst_r = np.repeat(g.dst, lens).astype(np.uint64)
    keys = np.concatenate([(src_r << np.uint64(24)) | w_off, (dst_r << np.uint64(24)) | w_off])
    del lens, w_raw, w_off, src_r, dst_r

    ukeys, ucnts = np.unique(keys, return_counts=True)
    del keys
    nids = (ukeys >> np.uint64(24)).astype(np.int64)
    wins = ((ukeys & np.uint64(0xFFFFFF)).astype(np.int64)) + w_min
    out: dict[int, dict[int, int]] = defaultdict(dict)
    for n_v, w_v, c_v in zip(nids.tolist(), wins.tolist(), ucnts.tolist()):
        out[n_v][w_v] = c_v
    return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--c-json", type=Path, default=None)
    ap.add_argument("--ct-json", type=Path, default=None)
    args = ap.parse_args()

    ds_u = args.dataset.upper()
    sd = int(args.seed)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from inv_data import TICK_NS, load_dataset_context
    from inv_readout import (
        R_WEAK_PRIMARY,
        _QuantilePOTCalibrator,
        _extract_subject_window_features,
        _familiarity_edge_score,
    )

    t0 = perf_counter()
    c_path = args.c_json or (out_dir / f"C_s{sd}.json")
    ct_path = args.ct_json or (out_dir / f"C_trans_s{sd}.json")
    ref_c = json.loads(c_path.read_text(encoding="utf-8"))
    ct_obj = json.loads(ct_path.read_text(encoding="utf-8"))

    ctx = load_dataset_context(ds_u)
    g = ctx.graph
    node_types = g.node_types
    p1_role_id = ctx.p1_node_role_id
    node_cat_id = g.node_cat_id
    node_gamma = ctx.node_gamma
    val_ev = ctx.val_ev
    test_ev = ctx.test_ev
    val_f3_map = ctx.val_f3_map
    test_f3_map = ctx.test_f3_map
    train_subj_seen_fams = ctx.train_subj_seen_fams
    node_uuids = g.node_uuids
    uuid_to_nid = g.uuid_to_nid
    raw_win_cnts = _fast_raw_node_window_counts(g, int(TICK_NS))
    exact_s2_ident = bool(ctx.s2_align.exact_identity_order)
    tg_to_npz = ctx.s2_align.tg_to_npz_idx
    del ctx

    val_hours = (
        max(0.25, float(int(val_ev["t_last"].max()) - int(val_ev["t_first"].min())) / 3.6e12)
        if val_ev["t_first"].size else 0.0
    )
    te_all_wins_test = sorted(set((test_ev["t_first"] // int(TICK_NS)).astype(np.int64).tolist()))
    last_test_win = int(te_all_wins_test[-1]) if te_all_wins_test else -1

    c_emit_nid: dict[int, int] = {}
    for u_raw, t_ns in ref_c["alerts"].items():
        u = _norm_u(u_raw)
        nid = uuid_to_nid.get(u)
        if nid is not None:
            c_emit_nid[int(nid)] = int(t_ns)

    t_emit_nid: dict[int, int] = {}
    t_conf_nid: dict[int, float] = {}
    for u_raw, t_ns in ct_obj["alerts"].items():
        u = _norm_u(u_raw)
        nid = uuid_to_nid.get(u)
        if nid is not None:
            t_emit_nid[int(nid)] = int(t_ns)
            t_conf_nid[int(nid)] = float(ct_obj["alert_conf"].get(u_raw, ct_obj["alert_conf"].get(u, 0.0)))

    data_root = Path(os.environ["CAUSALITE_DATA"]) / "thesis_clear_trans_run"
    sdir = data_root / "models" / ds_u / f"s{sd}"
    val_s2 = np.ascontiguousarray(np.load(sdir / "val_S_trans_agg.npy"), dtype=np.float32)
    arr_te = np.load(sdir / "test_S_trans_agg.npy")
    test_s2 = np.ascontiguousarray(arr_te if exact_s2_ident else arr_te[tg_to_npz], dtype=np.float32)

    x_val = _familiarity_edge_score(val_s2, val_ev["src"], val_ev["dst"], node_gamma)
    cal_full = _QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    q_val = cal_full.transform(x_val)
    tw_deploy, _ = cal_full.hourly_threshold_on_q(q_val, val_hours, R_WEAK_PRIMARY)
    val_wf = _extract_subject_window_features(
        val_ev, x_val, q_val, float(tw_deploy),
        node_types, p1_role_id, node_cat_id, val_f3_map, train_subj_seen_fams,
    )
    if val_wf.subj.size > 0:
        chg_v = np.empty(val_wf.subj.size, dtype=bool); chg_v[0] = True
        chg_v[1:] = val_wf.subj[1:] != val_wf.subj[:-1]
        val_f1_ent = np.maximum.reduceat(val_wf.f1, np.flatnonzero(chg_v))
        val_f1_p90 = float(np.quantile(val_f1_ent, 0.90))
    else:
        val_f1_p90 = 0.0
    del x_val, q_val, val_wf

    x_test = _familiarity_edge_score(test_s2, test_ev["src"], test_ev["dst"], node_gamma)
    q_test = cal_full.transform(x_test)
    te_wf = _extract_subject_window_features(
        test_ev, x_test, q_test, float(tw_deploy),
        node_types, p1_role_id, node_cat_id, test_f3_map, train_subj_seen_fams,
    )
    del x_test, q_test

    def _trace_for_k(k_h: int) -> dict[str, Any]:
        m = int(te_wf.subj.size)
        if m == 0 or not t_emit_nid:
            return {"k_h": k_h, "n_all_wins": 0, "last_win": -1, "entities": {}}
        ord_w = np.argsort(te_wf.win, kind="mergesort")
        w_s = te_wf.win[ord_w]; s_s = te_wf.subj[ord_w]
        f1_s = te_wf.f1[ord_w]; f2_s = te_wf.f2[ord_w]
        f3_s = te_wf.f3[ord_w]; ft_s = te_wf.first_ts[ord_w]
        chg = np.empty(m, dtype=bool); chg[0] = True; chg[1:] = w_s[1:] != w_s[:-1]
        w_starts = np.flatnonzero(chg)
        w_ends = np.empty_like(w_starts); w_ends[:-1] = w_starts[1:]; w_ends[-1] = m
        t_win_set = {(et // int(TICK_NS)) - 1 for et in t_emit_nid.values()}
        wf_by_win = {int(w_s[a]): (int(a), int(b)) for a, b in zip(w_starts.tolist(), w_ends.tolist())}
        all_wins = sorted(set(wf_by_win.keys()) | t_win_set)
        min_t_emit = min(t_emit_nid.values())

        run_f1: dict[int, float] = {}
        run_f2: dict[int, float] = {}
        run_f3: dict[int, float] = {}
        run_ft: dict[int, int] = {}
        gated_nids: set[int] = set()
        qual_traj: dict[int, list[dict[str, Any]]] = defaultdict(list)

        for w in all_wins:
            win_end = (w + 1) * int(TICK_NS)
            if w in wf_by_win:
                a, b = wf_by_win[w]
                for nid, v1, v2, v3, vt in zip(
                    s_s[a:b].tolist(), f1_s[a:b].tolist(), f2_s[a:b].tolist(), f3_s[a:b].tolist(), ft_s[a:b].tolist()
                ):
                    if nid not in run_f1:
                        run_f1[nid] = v1; run_f2[nid] = v2; run_f3[nid] = v3; run_ft[nid] = vt
                    else:
                        if v1 > run_f1[nid]: run_f1[nid] = v1
                        if v2 > run_f2[nid]: run_f2[nid] = v2
                        if v3 > run_f3[nid]: run_f3[nid] = v3
                        if vt < run_ft[nid]: run_ft[nid] = vt
                    if run_f2[nid] >= 1.0 or run_f1[nid] >= val_f1_p90:
                        gated_nids.add(nid)

            if win_end < min_t_emit or not gated_nids:
                continue

            cand_t = [
                nid for nid, et in t_emit_nid.items()
                if et <= win_end and nid in gated_nids and (c_emit_nid.get(nid, 1 << 62) > win_end)
            ]
            if not cand_t:
                continue

            c_now = {nid for nid, et in c_emit_nid.items() if et <= win_end}
            elig = [nid for nid in gated_nids if nid not in c_now]
            elig.sort(key=lambda n: (-run_f3[n], -run_f1[n], run_ft[n], node_uuids[n]))
            h_list = elig[:k_h] if len(elig) > k_h else elig
            h_rank_map = {nid: rk + 1 for rk, nid in enumerate(h_list)}

            for nid in cand_t:
                hrk = h_rank_map.get(nid)
                if hrk is not None:
                    rcnt = int(raw_win_cnts.get(nid, {}).get(w, 0))
                    qual_traj[nid].append({
                        "w": int(w),
                        "win_end_ns": int(win_end),
                        "h_rank": int(hrk),
                        "n_raw": rcnt,
                        "active": bool(rcnt > 0),
                    })

        entities: dict[str, Any] = {}
        for nid, traj in sorted(qual_traj.items()):
            u = _norm_u(node_uuids[nid])
            w1 = traj[0]["w"]; t1 = traj[0]["win_end_ns"]
            w2 = traj[1]["w"] if len(traj) >= 2 else None
            t2 = traj[1]["win_end_ns"] if len(traj) >= 2 else None
            act_after = [e for e in traj[1:] if e["active"]]
            w_act = act_after[0]["w"] if act_after else None
            t_act = act_after[0]["win_end_ns"] if act_after else None
            entities[u] = {
                "nid": int(nid),
                "uuid": u,
                "aq_score": float(t_conf_nid[nid]),
                "t_emit_ns": int(t_emit_nid[nid]),
                "c_emit_ns": int(c_emit_nid[nid]) if nid in c_emit_nid else None,
                "j1_win": w1, "j1_emit_ns": t1, "j1_active": bool(traj[0]["active"]),
                "j2_win": w2, "j2_emit_ns": t2, "j2_active": bool(traj[1]["active"]) if len(traj) >= 2 else None,
                "j_act_win": w_act, "j_act_emit_ns": t_act,
                "n_qual_wins": len(traj),
                "qual_wins": traj,
            }
        return {"k_h": k_h, "n_all_wins": len(all_wins), "last_win": all_wins[-1] if all_wins else -1, "entities": entities}

    tr16 = _trace_for_k(16)
    tr8 = _trace_for_k(8)
    payload = {
        "dataset": ds_u,
        "seed": sd,
        "val_f1_p90": val_f1_p90,
        "tw_deploy": float(tw_deploy),
        "last_test_win": last_test_win,
        "sec": round(perf_counter() - t0, 3),
        "k16": tr16,
        "k8": tr8,
    }
    (out_dir / f"j_traj_s{sd}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    n_k8_act = sum(1 for v in tr8["entities"].values() if v["j_act_emit_ns"] is not None)
    n_k16_act = sum(1 for v in tr16["entities"].values() if v["j_act_emit_ns"] is not None)
    print(f"[PART2 {ds_u} S{sd}] DONE in {payload['sec']}s | J1(k8)={len(tr8['entities'])} J_act(k8)={n_k8_act} | J1(k16)={len(tr16['entities'])} J_act(k16)={n_k16_act}", flush=True)


if __name__ == "__main__":
    main()
