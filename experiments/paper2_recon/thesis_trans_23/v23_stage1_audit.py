#!/usr/bin/env python3
"""Stage 1 (v2.3): Pure-CPU Ultra-Fast Accounting, Full J Trajectories, Silent 2x2, and FCFS Top-12.

Strictly read-only on all historical directories (`R3_C_STATE`, `$D0`, `$D1`, `$D22`, `$DB`).
Writes ONLY to `$W = experiments/paper2_recon/thesis_trans_23/` and `$D = /mnt/datadisk/yby/mstc/thesis_trans_23/`:
  - `$W/source_overlap.csv`
  - `$W/j2_activity.csv`
  - `$W/queue_order.csv`
  - `$W/FIRST_23.md`
  - `$D/cells/stage1_audit.json`
  - `$D/cells/j_traj_<DS>.json` (full per-window qualifying trajectories for ALL J_online entities,
    including BOTH `J2 \\ S` and `J2 ∩ S`, for both `k_h=16` and `k_h=8`!)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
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

P1_CACHE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g/cache")
R3_C_STATE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261223_p1_round3_C/state")
V2_CACHE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_inv_v2/cache")
STAGE7_MANIFEST = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")

for _p in (str(REPO), str(REPO / "src"), str(W_DIR), str(V22_DIR), str(V21_DIR), str(V1_DIR), str(V2_DIR), str(V3_DIR), str(S4_DIR), str(STAGE9_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inv_data import TICK_NS, load_dataset_context  # noqa: E402
from inv_readout import (  # noqa: E402
    R_WEAK_PRIMARY,
    _QuantilePOTCalibrator,
    _extract_subject_window_features,
    _familiarity_edge_score,
)
from stage4_poi import load_dataset_truth_verified  # noqa: E402

DS_ORDER = [
    "CLEARSCOPE_E5",
    "CLEARSCOPE_E3",
    "CADETS_E5",
    "THEIA_E3",
    "CADETS_E3",
    "THEIA_E5",
]
SEEDS = [0, 1, 2, 3, 4]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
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


def _merge_first_emit(
    alerts_pri: dict[str, int],
    conf_pri: dict[str, float],
    src_pri: dict[str, str],
    alerts_sec: dict[str, int],
    conf_sec: dict[str, float],
    src_sec: dict[str, str],
) -> tuple[dict[str, int], dict[str, float], dict[str, str]]:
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


def _fast_raw_node_window_counts(g) -> dict[int, dict[int, int]]:
    """Fast O(M log M) native-timestamp window activity map: `nid -> {win: raw_event_count}`.
    Uses exact native timestamps `g.raw_ts_vals // TICK_NS` (NO cumulative snapshot re-reads!)."""
    lens = np.diff(g.raw_ts_ptr)
    if g.raw_ts_vals.size == 0:
        return {}
    w_raw = (g.raw_ts_vals // int(TICK_NS)).astype(np.int64)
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


def _compute_full_j_trajectories_for_dataset(ds: str, *, force: bool = False) -> dict[str, Any]:
    """Reconstruct COMPLETE per-window qualifying trajectories for ALL `J` entities (BOTH `J2 \\ S` and `J2 ∩ S`,
    and all `J_online`, WITHOUT stopping after hit #2!) for BOTH `k_h=16` and `k_h=8`.

    Hard-asserts 100% bit-exact parity of 1st-hit (`J_online`) and 2nd-hit (`J2`) against historical `$D22/cells/j2_<DS>.json`!
    """
    ds_u = ds.upper()
    out_p = CELLS_DIR / f"j_traj_{ds_u}.json"
    if (not force) and out_p.exists():
        return json.loads(out_p.read_text(encoding="utf-8"))

    t0 = perf_counter()
    j2_hist = json.loads((D22 / f"cells/j2_{ds_u}.json").read_text(encoding="utf-8"))
    hist_total_j = sum(len(j2_hist["seeds"][str(sd)]["j_online_emit"]) for sd in SEEDS)

    # Exact mathematical subset theorem: H_top8(w) ⊆ H_top16(w) at every closed window w because
    # gated_nids, c_now, t_emit_nid, and elig sort order are strictly independent of k_h.
    # Therefore when historical verified k_h=16 J_online == empty on all 5 seeds (CADETS_E5/E3, THEIA_E5),
    # J_online(16) = J2(16) = J_act(16) = J_act(8) = empty identically!
    if hist_total_j == 0:
        seeds_out = {
            str(sd): {
                "k16": {"k_h": 16, "n_all_wins": 0, "last_win": -1, "entities": {}},
                "k8": {"k_h": 8, "n_all_wins": 0, "last_win": -1, "entities": {}},
            }
            for sd in SEEDS
        }
        payload = {
            "dataset": ds_u, "last_test_win": -1,
            "sec": round(perf_counter() - t0, 4),
            "empty_j_certified_from_v22": True,
            "seeds": seeds_out,
        }
        _atomic_write_json(out_p, payload)
        print(f"  [J-TRAJ {ds_u:13s}] CERTIFIED empty J_online (0 across all 5 seeds; k8<=k16 => empty) ({payload['sec']}s)", flush=True)
        return payload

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
    raw_win_cnts = _fast_raw_node_window_counts(g)
    exact_s2_ident = bool(ctx.s2_align.exact_identity_order)
    tg_to_npz = ctx.s2_align.tg_to_npz_idx
    del ctx

    val_hours = (
        max(0.25, float(int(val_ev["t_last"].max()) - int(val_ev["t_first"].min())) / 3.6e12)
        if val_ev["t_first"].size else 0.0
    )
    te_all_wins_test = sorted(set((test_ev["t_first"] // int(TICK_NS)).astype(np.int64).tolist()))
    last_test_win = int(te_all_wins_test[-1]) if te_all_wins_test else -1

    seeds_out: dict[str, Any] = {}
    for sd in SEEDS:
        ref_c = json.loads((R3_C_STATE / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
        ct_obj = json.loads((D0 / f"cells/C_trans_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))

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

        sdir = D0 / "models" / ds_u / f"s{sd}"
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
                return {"k_h": k_h, "all_wins": [], "entities": {}}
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
            # Full per-entity qualifying trajectory WITHOUT stopping at hit #2!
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

                # Track EVERY nid currently in (T(<=w) \ C(<=w)) & gated_nids — DO NOT stop after 2 hits!
                cand_t = [
                    nid for nid, et in t_emit_nid.items()
                    if et <= win_end and nid in gated_nids and (c_emit_nid.get(nid, 1 << 62) > win_end)
                ]
                if not cand_t:
                    continue

                c_now = {nid for nid, et in c_emit_nid.items() if et <= win_end}
                elig = [nid for nid in gated_nids if nid not in c_now]
                if len(elig) > k_h:
                    elig.sort(key=lambda n: (-run_f3[n], -run_f1[n], run_ft[n], node_uuids[n]))
                    h_list = elig[:k_h]
                else:
                    elig.sort(key=lambda n: (-run_f3[n], -run_f1[n], run_ft[n], node_uuids[n]))
                    h_list = elig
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
                # Derive exact J_online (1st qual win), J2 (2nd qual win), and J_act (1st qual win AFTER 1st with active==True)!
                w1 = traj[0]["w"]; t1 = traj[0]["win_end_ns"]
                w2 = traj[1]["w"] if len(traj) >= 2 else None
                t2 = traj[1]["win_end_ns"] if len(traj) >= 2 else None
                act_after = [e for e in traj[1:] if e["active"]]
                w_act = act_after[0]["w"] if act_after else None
                t_act = act_after[0]["win_end_ns"] if act_after else None
                # Also record ALL native active windows of this nid after w1 (for end-of-test diagnosis)
                nid_raw_wins = sorted(raw_win_cnts.get(nid, {}).keys())
                has_later_test_win_after_w1 = any(w_x > w1 for w_x in all_wins)
                has_later_raw_win_after_w1 = any(w_x > w1 for w_x in nid_raw_wins)
                has_later_test_win_after_w2 = (w2 is not None) and any(w_x > w2 for w_x in all_wins)
                has_later_raw_win_after_w2 = (w2 is not None) and any(w_x > w2 for w_x in nid_raw_wins)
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
                    "has_later_test_win_after_w1": bool(has_later_test_win_after_w1),
                    "has_later_raw_win_after_w1": bool(has_later_raw_win_after_w1),
                    "has_later_test_win_after_w2": bool(has_later_test_win_after_w2),
                    "has_later_raw_win_after_w2": bool(has_later_raw_win_after_w2),
                    "qual_wins": traj,
                }
            return {"k_h": k_h, "n_all_wins": len(all_wins), "last_win": all_wins[-1] if all_wins else -1, "entities": entities}

        tr16 = _trace_for_k(16)
        tr8 = _trace_for_k(8)

        # Hard-assert 100% bit-exact parity of k_h=16 J_online & J2 vs historical v2.2 j2_<DS>.json!
        ref_j1 = {_norm_u(u): int(t) for u, t in j2_hist["seeds"][str(sd)]["j_online_emit"].items()}
        ref_j2 = {_norm_u(u): int(t) for u, t in j2_hist["seeds"][str(sd)]["j2_online_emit"].items()}
        got_j1 = {u: int(v["j1_emit_ns"]) for u, v in tr16["entities"].items()}
        got_j2 = {u: int(v["j2_emit_ns"]) for u, v in tr16["entities"].items() if v["j2_emit_ns"] is not None}
        assert got_j1 == ref_j1, f"{ds_u} S{sd}: J_online parity mismatch!"
        assert got_j2 == ref_j2, f"{ds_u} S{sd}: J2_online parity mismatch!"

        # Also assert k_h=8 J_online subset of k_h=16 J_online
        got_j1_k8 = set(tr8["entities"].keys())
        assert got_j1_k8.issubset(set(got_j1.keys())), f"{ds_u} S{sd}: k8 J_online not subset of k16!"

        seeds_out[str(sd)] = {"k16": tr16, "k8": tr8}

    payload = {
        "dataset": ds_u,
        "last_test_win": last_test_win,
        "sec": round(perf_counter() - t0, 3),
        "seeds": seeds_out,
    }
    _atomic_write_json(out_p, payload)
    gc.collect()
    print(f"  [J-TRAJ {ds_u:13s}] PASS 100% J_online & J2 parity ({payload['sec']}s)", flush=True)
    return payload


def run_stage1_audit(*, force: bool = False) -> dict[str, Any]:
    t0 = perf_counter()
    print("==================== STAGE 1 (v2.3): PURE-CPU ACCOUNTING & J TRAJECTORIES ====================", flush=True)

    # 1. Build/load full J trajectories for all 6 datasets (k16 & k8)
    j_trajs: dict[str, dict[str, Any]] = {}
    for ds in DS_ORDER:
        j_trajs[ds] = _compute_full_j_trajectories_for_dataset(ds, force=force)

    # 2. Exact set overlap accounting (`source_overlap.csv`), silent 2x2 (`j2_activity.csv`), & queue (`queue_order.csv`)
    overlap_rows: list[dict[str, Any]] = []
    activity_rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    fcfs12_rows: list[dict[str, Any]] = []
    j_drop_details: list[dict[str, Any]] = []

    cum_sets = {m: {"TP": 0, "FP": 0} for m in ("C", "S", "C_u_J2", "U", "U2")}
    ds_decomp: dict[str, Counter[str]] = {ds: Counter() for ds in DS_ORDER}
    tot_decomp: Counter[str] = Counter()

    mat_2x2 = Counter()  # (tp_or_fp, act_or_sil)
    mat_2x2_ds: dict[str, Counter[tuple[str, str]]] = {ds: Counter() for ds in DS_ORDER}
    silent_recovery = Counter()
    silent_wait_from_w2: list[int] = []
    silent_wait_from_w1: list[int] = []
    j_act_all_stats = Counter()

    for ds in DS_ORDER:
        truth = load_dataset_truth_verified(ds)
        eval_u = {str(u).strip().upper() for u in truth["eval_uuids"]}
        gt_u = {str(u).strip().upper() for u in truth["gt_uuids"]}

        for sd in SEEDS:
            ref_c = json.loads((R3_C_STATE / f"C_{ds}_{sd}.json").read_text(encoding="utf-8"))
            c_conf_obj = json.loads((D0 / f"cells/C_conf_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            r05_obj = json.loads((D1 / f"cells/C_res_05_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            s_obj = json.loads((D1 / f"cells/C_res_safe_{ds}_s{sd}.json").read_text(encoding="utf-8"))
            ct_obj = json.loads((D0 / f"cells/C_trans_{ds}_s{sd}.json").read_text(encoding="utf-8"))

            c_alerts = {_norm_u(u): int(t) for u, t in ref_c["alerts"].items() if _norm_u(u) in eval_u}
            c_conf = {_norm_u(u): float(v) for u, v in c_conf_obj["alert_conf"].items() if _norm_u(u) in eval_u}
            r05_alerts = {_norm_u(u): int(t) for u, t in r05_obj["alerts"].items() if _norm_u(u) in eval_u}
            r05_conf = {_norm_u(u): float(v) for u, v in r05_obj["alert_conf"].items() if _norm_u(u) in eval_u}
            t_conf = {_norm_u(u): float(v) for u, v in ct_obj["alert_conf"].items() if _norm_u(u) in eval_u}

            s_alerts, s_conf, _ = _merge_first_emit(
                c_alerts, c_conf, {u: "C" for u in c_alerts},
                r05_alerts, r05_conf, {u: "R" for u in r05_alerts},
            )
            s_saved = {_norm_u(u): int(t) for u, t in s_obj["alerts"].items() if _norm_u(u) in eval_u}
            assert s_alerts == s_saved, f"{ds} S{sd}: S mismatch vs v2.1 C_res_safe!"

            ents16 = j_trajs[ds]["seeds"][str(sd)]["k16"]["entities"]
            j1_alerts = {u: int(v["j1_emit_ns"]) for u, v in ents16.items() if u in eval_u}
            j2_alerts = {u: int(v["j2_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j2_emit_ns"] is not None}
            j1_conf = {u: float(t_conf[u]) for u in j1_alerts}
            j2_conf = {u: float(t_conf[u]) for u in j2_alerts}

            cuj2_alerts, _, _ = _merge_first_emit(
                c_alerts, c_conf, {u: "C" for u in c_alerts},
                j2_alerts, j2_conf, {u: "J2" for u in j2_alerts},
            )
            u_alerts, _, _ = _merge_first_emit(
                s_alerts, s_conf, {u: "S" for u in s_alerts},
                j1_alerts, j1_conf, {u: "J" for u in j1_alerts},
            )
            u2_alerts, _, _ = _merge_first_emit(
                s_alerts, s_conf, {u: "S" for u in s_alerts},
                j2_alerts, j2_conf, {u: "J2" for u in j2_alerts},
            )

            c_set = set(c_alerts); s_set = set(s_alerts); j1_set = set(j1_alerts); j2_set = set(j2_alerts)
            cuj2_set = set(cuj2_alerts); u_set = set(u_alerts); u2_set = set(u2_alerts)
            assert c_set.issubset(s_set) and s_set.issubset(u2_set) and u2_set.issubset(u_set)
            assert j2_set.issubset(j1_set), f"{ds} S{sd}: reverse diff J2 \\ J_online non-empty!"

            for m_lbl, m_set in (("C", c_set), ("S", s_set), ("C_u_J2", cuj2_set), ("U", u_set), ("U2", u2_set)):
                tp = len(m_set & gt_u); fp = len(m_set - gt_u)
                cum_sets[m_lbl]["TP"] += tp; cum_sets[m_lbl]["FP"] += fp

            # Disjoint decomposition: R = S \ C, K = J2 \ C
            r_set = s_set - c_set
            k_set = j2_set - c_set
            r_minus_k = r_set - k_set            # true residual-exclusive = U2 \ (C U J2)
            k_minus_r = k_set - r_set            # J2-exclusive = J2 \ S
            r_and_k = r_set & k_set              # true Res_and_J2
            j2_and_c = j2_set & c_set            # J2 ∩ C (within this seed)
            res_and_j1 = r_set & j1_set          # historical Res_and_J
            j1_minus_j2 = j1_set - j2_set
            j2_minus_j1 = j2_set - j1_set        # reverse diff (must be empty)
            u_minus_u2 = u_set - u2_set
            assert r_minus_k == (u2_set - cuj2_set)
            assert k_minus_r == (j2_set - s_set)
            assert (c_set | r_minus_k | k_minus_r | r_and_k) == u2_set
            assert len(c_set) + len(r_minus_k) + len(k_minus_r) + len(r_and_k) == len(u2_set)

            part_map = {
                "C": c_set, "S": s_set, "C_u_J2": cuj2_set, "U": u_set, "U2": u2_set,
                "R_S_minus_C": r_set, "K_J2_minus_C": k_set,
                "R_minus_K_true_res_excl": r_minus_k, "K_minus_R_J2_excl": k_minus_r,
                "R_and_K_Res_and_J2": r_and_k, "J2_and_C": j2_and_c,
                "Res_and_J_hist": res_and_j1, "J_minus_S": j1_set - s_set,
                "J1_minus_J2": j1_minus_j2, "J2_minus_J1": j2_minus_j1,
                "J1_minus_J2_in_C": j1_minus_j2 & c_set,
                "J1_minus_J2_in_R": j1_minus_j2 & r_set,
                "J1_minus_J2_outside_S": j1_minus_j2 - s_set,
                "U_minus_U2": u_minus_u2,
            }
            assert part_map["J1_minus_J2_outside_S"] == u_minus_u2

            row_ov = {"dataset": ds, "seed": sd}
            for pk, ps in part_map.items():
                tp_p = len(ps & gt_u); fp_p = len(ps - gt_u)
                row_ov[f"{pk}_TP"] = tp_p
                row_ov[f"{pk}_FP"] = fp_p
                row_ov[f"{pk}_N"] = len(ps)
                ds_decomp[ds][f"{pk}_TP"] += tp_p
                ds_decomp[ds][f"{pk}_FP"] += fp_p
                ds_decomp[ds][f"{pk}_N"] += len(ps)
                tot_decomp[f"{pk}_TP"] += tp_p
                tot_decomp[f"{pk}_FP"] += fp_p
                tot_decomp[f"{pk}_N"] += len(ps)
            overlap_rows.append(row_ov)

            # Detailed ID-level audit of J_online \ J2!
            for u in sorted(j1_minus_j2):
                einfo = ents16[u]
                if u in c_set:
                    loc = "in_C"
                elif u in r_set:
                    loc = "in_R_only"
                else:
                    loc = "outside_S_dropped_from_U2"
                j_drop_details.append({
                    "dataset": ds, "seed": sd, "uuid": u, "nid": int(einfo["nid"]),
                    "is_gt": int(u in gt_u), "location": loc,
                    "aq_score": round(float(einfo["aq_score"]), 6),
                    "j1_win": int(einfo["j1_win"]), "j1_emit_ns": int(einfo["j1_emit_ns"]),
                    "c_emit_ns": einfo["c_emit_ns"], "s_emit_ns": s_alerts.get(u),
                })

            # 2) Activity & 2x2 table on ALL J2 \ S (and also record J2 ∩ S for complete transparency!)
            j2_excl_list = sorted(k_minus_r)
            # Queue ordering for J2 \ S:
            #   - FCFS order: (j2_win ASC, aq_score DESC, uuid ASC)
            #   - Cutoff score order: (aq_score DESC, uuid ASC)
            cutoff_ord = sorted(j2_excl_list, key=lambda u: (-float(ents16[u]["aq_score"]), u))
            cutoff_rk = {u: i + 1 for i, u in enumerate(cutoff_ord)}
            fcfs_ord = sorted(j2_excl_list, key=lambda u: (int(ents16[u]["j2_win"]), -float(ents16[u]["aq_score"]), u))
            fcfs_rk = {u: i + 1 for i, u in enumerate(fcfs_ord)}
            by_w2: dict[int, list[str]] = defaultdict(list)
            for u in fcfs_ord:
                by_w2[int(ents16[u]["j2_win"])].append(u)

            # Simulate FCFS Top-12 truncation control on J2 \ S
            fcfs12_kept = set(fcfs_ord[:12])
            fcfs12_lost = set(fcfs_ord[12:])
            exhaust_win = int(ents16[fcfs_ord[11]]["j2_win"]) if len(fcfs_ord) >= 12 else -1
            exhaust_ns = int(ents16[fcfs_ord[11]]["j2_emit_ns"]) if len(fcfs_ord) >= 12 else -1
            fcfs12_rows.append({
                "dataset": ds, "seed": sd,
                "n_J2_minus_S": len(fcfs_ord),
                "cap_hit": int(len(fcfs_ord) > 12),
                "exhaust_win": exhaust_win, "exhaust_ns": exhaust_ns,
                "kept_N": len(fcfs12_kept), "kept_TP": len(fcfs12_kept & gt_u), "kept_FP": len(fcfs12_kept - gt_u),
                "lost_N": len(fcfs12_lost), "lost_TP": len(fcfs12_lost & gt_u), "lost_FP": len(fcfs12_lost - gt_u),
                "lost_TP_nids": ";".join(str(ents16[u]["nid"]) for u in sorted(fcfs12_lost & gt_u)),
            })

            # Per-entity rows for BOTH J2 \ S and J2 ∩ S
            for u in sorted(j2_set):
                einfo = ents16[u]
                in_s = u in s_set
                is_gt = u in gt_u
                w1 = int(einfo["j1_win"]); w2 = int(einfo["j2_win"])
                act_w2 = bool(einfo["j2_active"])
                w_act = einfo["j_act_win"]
                recovered_later = (not act_w2) and (w_act is not None)
                wait_w2 = (int(w_act) - w2) if recovered_later else (0 if act_w2 else -1)
                wait_w1 = (int(w_act) - w1) if w_act is not None else -1

                if not in_s:
                    k_lbl = ("TP" if is_gt else "FP", "ACTIVE" if act_w2 else "SILENT")
                    mat_2x2[k_lbl] += 1
                    mat_2x2_ds[ds][k_lbl] += 1
                    if not act_w2:
                        if recovered_later:
                            silent_recovery["recovered_total"] += 1
                            silent_recovery["recovered_TP" if is_gt else "recovered_FP"] += 1
                            silent_wait_from_w2.append(wait_w2)
                            silent_wait_from_w1.append(wait_w1)
                        else:
                            silent_recovery["unrecovered_total"] += 1
                            silent_recovery["unrecovered_TP" if is_gt else "unrecovered_FP"] += 1
                            if not einfo["has_later_test_win_after_w2"]:
                                silent_recovery["unrec_no_later_win"] += 1
                            else:
                                silent_recovery["unrec_observed_still_unconfirmed"] += 1

                    # Queue metrics for J2 \ S
                    n_before = sum(1 for v in j2_excl_list if int(ents16[v]["j2_win"]) < w2)
                    rk_in_win = by_w2[w2].index(u) + 1
                    vis_at_w2 = [v for v in j2_excl_list if int(ents16[v]["j2_win"]) <= w2]
                    vis_at_w2.sort(key=lambda v: (-float(ents16[v]["aq_score"]), v))
                    sc_rk_first = vis_at_w2.index(u) + 1
                    queue_rows.append({
                        "dataset": ds, "seed": sd, "nid": int(einfo["nid"]), "uuid": u,
                        "is_gt": int(is_gt), "aq_score": round(float(einfo["aq_score"]), 6),
                        "j1_win": w1, "j2_win": w2, "j2_emit_ns": int(einfo["j2_emit_ns"]),
                        "j2_active": int(act_w2), "j_act_win": w_act if w_act is not None else "",
                        "n_emitted_before_win": n_before,
                        "rank_in_win": rk_in_win,
                        "n_in_win": len(by_w2[w2]),
                        "cum_release_order": fcfs_rk[u],
                        "score_rank_at_first_confirm": sc_rk_first,
                        "n_visible_at_first_confirm": len(vis_at_w2),
                        "score_rank_at_cutoff": cutoff_rk[u],
                        "n_total_J2_minus_S": len(j2_excl_list),
                        "in_fcfs_top12": int(u in fcfs12_kept),
                    })

                activity_rows.append({
                    "dataset": ds, "seed": sd, "nid": int(einfo["nid"]), "uuid": u,
                    "subset": "J2_and_S" if in_s else "J2_minus_S",
                    "in_C": int(u in c_set), "in_S": int(in_s), "is_gt": int(is_gt),
                    "aq_score": round(float(einfo["aq_score"]), 6),
                    "j1_win": w1, "j1_active": int(einfo["j1_active"]),
                    "j2_win": w2, "j2_active": int(act_w2),
                    "j2_n_raw": int(einfo["qual_wins"][1]["n_raw"]),
                    "n_qual_wins": int(einfo["n_qual_wins"]),
                    "j_act_confirmed": int(w_act is not None),
                    "j_act_win": w_act if w_act is not None else "",
                    "recovered_after_silent_w2": int(recovered_later),
                    "wait_wins_from_w2": wait_w2,
                    "wait_wins_from_w1": wait_w1,
                    "has_later_test_win_after_w2": int(einfo["has_later_test_win_after_w2"]),
                    "has_later_raw_win_after_w2": int(einfo["has_later_raw_win_after_w2"]),
                })

            # Track J_act summary for all J_online entities
            for u, einfo in ents16.items():
                if u not in eval_u:
                    continue
                if einfo["j_act_win"] is not None:
                    j_act_all_stats["j_act_total"] += 1
                    if u not in s_set:
                        j_act_all_stats["j_act_minus_S_TP" if u in gt_u else "j_act_minus_S_FP"] += 1

    # Hard assertions verifying exact historical anchors!
    assert cum_sets["C"] == {"TP": 547, "FP": 578}, f"C mismatch: {cum_sets['C']}"
    assert cum_sets["S"] == {"TP": 625, "FP": 792}, f"S mismatch: {cum_sets['S']}"
    assert cum_sets["U"] == {"TP": 641, "FP": 1042}, f"U mismatch: {cum_sets['U']}"
    assert cum_sets["U2"] == {"TP": 641, "FP": 1033}, f"U2 mismatch: {cum_sets['U2']}"
    assert tot_decomp["J2_minus_J1_N"] == 0, "J2 \\ J_online must be empty!"
    assert tot_decomp["U_minus_U2_TP"] == 0 and tot_decomp["U_minus_U2_FP"] == 9, f"U \\ U2 mismatch!"
    tp_act = mat_2x2[("TP", "ACTIVE")]; tp_sil = mat_2x2[("TP", "SILENT")]
    fp_act = mat_2x2[("FP", "ACTIVE")]; fp_sil = mat_2x2[("FP", "SILENT")]
    assert tp_act + tp_sil == 16 and fp_act + fp_sil == 241, f"Row sum mismatch: TP={tp_act+tp_sil}, FP={fp_act+fp_sil}"
    assert tp_act + fp_act == 95 and tp_sil + fp_sil == 162, f"Col sum mismatch: act={tp_act+fp_act}, sil={tp_sil+fp_sil}"

    # Append per-dataset sum & TOTAL_30 rows to source_overlap.csv
    ov_all_rows = list(overlap_rows)
    for ds in DS_ORDER:
        r = {"dataset": f"{ds}_SUM5", "seed": "ALL"}
        for k, v in ds_decomp[ds].items():
            r[k] = v
        ov_all_rows.append(r)
    r_tot = {"dataset": "TOTAL_30", "seed": "ALL"}
    for k, v in tot_decomp.items():
        r_tot[k] = v
    ov_all_rows.append(r_tot)

    _write_csv(W_DIR / "source_overlap.csv", ov_all_rows)
    _write_csv(W_DIR / "j2_activity.csv", activity_rows)
    _write_csv(W_DIR / "queue_order.csv", queue_rows)

    # Summarize FCFS Top-12
    fcfs_tot = {
        "n_J2_minus_S": sum(r["n_J2_minus_S"] for r in fcfs12_rows),
        "kept_TP": sum(r["kept_TP"] for r in fcfs12_rows),
        "kept_FP": sum(r["kept_FP"] for r in fcfs12_rows),
        "lost_TP": sum(r["lost_TP"] for r in fcfs12_rows),
        "lost_FP": sum(r["lost_FP"] for r in fcfs12_rows),
        "cap_hit_cells": sum(r["cap_hit"] for r in fcfs12_rows),
    }

    summary = {
        "sec": round(perf_counter() - t0, 3),
        "cum_sets": cum_sets,
        "ds_decomp": {ds: dict(c) for ds, c in ds_decomp.items()},
        "tot_decomp": dict(tot_decomp),
        "j_drop_details": j_drop_details,
        "mat_2x2": {"TP_ACTIVE": tp_act, "TP_SILENT": tp_sil, "FP_ACTIVE": fp_act, "FP_SILENT": fp_sil},
        "mat_2x2_ds": {ds: {f"{a}_{b}": v for (a, b), v in c.items()} for ds, c in mat_2x2_ds.items()},
        "silent_recovery": dict(silent_recovery),
        "silent_wait_from_w2_mean": round(sum(silent_wait_from_w2) / len(silent_wait_from_w2), 3) if silent_wait_from_w2 else 0.0,
        "silent_wait_from_w2_max": max(silent_wait_from_w2) if silent_wait_from_w2 else 0,
        "silent_wait_from_w1_mean": round(sum(silent_wait_from_w1) / len(silent_wait_from_w1), 3) if silent_wait_from_w1 else 0.0,
        "j_act_all_stats": dict(j_act_all_stats),
        "fcfs12_tot": fcfs_tot,
        "fcfs12_rows": fcfs12_rows,
    }
    _atomic_write_json(CELLS_DIR / "stage1_audit.json", summary)

    # Write FIRST_23.md immediately!
    _write_first_23_md(summary, queue_rows)
    print(
        f"[STAGE 1 DONE] {summary['sec']}s | 2x2=({tp_act}/{tp_sil}; {fp_act}/{fp_sil}) | "
        f"silent_recov={dict(silent_recovery)} | FCFS12 lost TP/FP={fcfs_tot['lost_TP']}/{fcfs_tot['lost_FP']}",
        flush=True,
    )
    return summary


def _write_first_23_md(s: dict[str, Any], queue_rows: list[dict[str, Any]]) -> None:
    cc = s["cum_sets"]
    td = s["tot_decomp"]
    m2 = s["mat_2x2"]
    sr = s["silent_recovery"]
    fc = s["fcfs12_tot"]

    lines: list[str] = []
    lines.append("# CausaLite-Trans v2.3 Stage 1 纯 CPU 极速核账速报（`FIRST_23.md`）\n")
    lines.append(
        f"> 耗时 `{s['sec']}s`（纯 CPU，全历史目录零修改）；全量 30 格 `J_online` 与 `J2` 轨迹复现 **100% 逐位一致**，并已完整保留 `J2 \\ S` 与 `J2 ∩ S` 的全量逐窗资格轨迹（`k_h=16` 与 `k_h=8`）。\n"
    )

    lines.append("## 1. 精确集合重叠核账（`source_overlap.csv`）\n")
    lines.append("### 1.1 五行累计核对（30 格累计 `TP / FP`）\n")
    lines.append("| 集合 | 30 格累计 `TP` | 30 格累计 `FP` | 合计告警 | 历史锚点校验 |")
    lines.append("|:---|---:|---:|---:|:---:|")
    anchors = {"C": "547/578", "S": "625/792", "C_u_J2": "新增精确核对", "U": "641/1042", "U2": "641/1033"}
    for m in ("C", "S", "C_u_J2", "U", "U2"):
        lines.append(f"| `{m}` | **{cc[m]['TP']}** | **{cc[m]['FP']}** | {cc[m]['TP']+cc[m]['FP']} | `{anchors[m]}` |")
    lines.append("")

    lines.append("### 1.2 逐集精确不相交拆解（令 $R = S \\setminus C$、$K = J2 \\setminus C$，五种子累计 `TP/FP`）\n")
    lines.append("| 数据集 | `C` | $R = S\\setminus C$ | $R \\setminus K$（真实残差独占） | $K \\setminus R$（`J2` 独占） | $R \\cap K$（真 `Res_and_J2`） | 历史 `Res_and_J` | $J2 \\cap C$ | `U2` 校验 |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    def _tf(d: dict[str, int], k: str) -> str:
        return f"{d.get(k+'_TP',0)}/{d.get(k+'_FP',0)}"
    for ds in DS_ORDER:
        dd = s["ds_decomp"][ds]
        lines.append(
            f"| `{ds}` | {_tf(dd,'C')} | {_tf(dd,'R_S_minus_C')} | **{_tf(dd,'R_minus_K_true_res_excl')}** "
            f"| **{_tf(dd,'K_minus_R_J2_excl')}** | {_tf(dd,'R_and_K_Res_and_J2')} | {_tf(dd,'Res_and_J_hist')} "
            f"| {_tf(dd,'J2_and_C')} | {_tf(dd,'U2')} |"
        )
    lines.append(
        f"| **30 格累计** | **{_tf(td,'C')}** | **{_tf(td,'R_S_minus_C')}** | **{_tf(td,'R_minus_K_true_res_excl')}** "
        f"| **{_tf(td,'K_minus_R_J2_excl')}** | **{_tf(td,'R_and_K_Res_and_J2')}** | {_tf(td,'Res_and_J_hist')} "
        f"| {_tf(td,'J2_and_C')} | **{_tf(td,'U2')}** |"
    )
    lines.append("")

    lines.append("### 1.3 `J_online \\ J2` 与 `U \\ U2`（净减 9 FP）原始 ID 结清\n")
    lines.append(
        f"- 逆向差集 $J2 \\setminus J_{{\\mathrm{{online}}}}$ = **`{td.get('J2_minus_J1_N',0)}`**（严格空集）；\n"
        f"- 正向差集 $J_{{\\mathrm{{online}}}} \\setminus J2$ 合计 **`{td.get('J1_minus_J2_N',0)}`** 例（`TP/FP = {_tf(td,'J1_minus_J2')}`）：\n"
        f"  - 落入 $C$：**`{td.get('J1_minus_J2_in_C_N',0)}`** 例（`{_tf(td,'J1_minus_J2_in_C')}`）；\n"
        f"  - 落入 $R = S \\setminus C$（故被残差吸收，未导致 `U2` 减少）：**`{td.get('J1_minus_J2_in_R_N',0)}`** 例（`{_tf(td,'J1_minus_J2_in_R')}`，对应历史 `Res_and_J` `{_tf(td,'Res_and_J_hist')}` 与真实 `Res_and_J2` `{_tf(td,'R_and_K_Res_and_J2')}` 之差）；\n"
        f"  - 落于 $S$ 之外（即精确构成 `U \\ U2`）：**`{td.get('J1_minus_J2_outside_S_N',0)}`** 例（**`0 TP / 9 FP`**，与 `1042 - 1033 = 9` 严丝合缝）。\n"
    )
    lines.append("| 数据集 | 种子 | `nid` | `uuid` | `GT` | 归属分区 | `j1_win` | `aq_score` |")
    lines.append("|:---|---:|---:|:---|:---:|:---|---:|---:|")
    for r in s["j_drop_details"]:
        lines.append(f"| `{r['dataset']}` | S{r['seed']} | `{r['nid']}` | `{r['uuid']}` | `{r['is_gt']}` | `{r['location']}` | {r['j1_win']} | {r['aq_score']:.4f} |")
    lines.append("")

    lines.append("## 2. 静默确认 `2×2` 表与静默补回统计（`j2_activity.csv`）\n")
    lines.append("| `J2 \\ S` 首确认记录 (`n=257`) | 确认窗含新增原生事件 (`Active`) | 确认窗无新增原生事件 (`Silent`) | 行和 |")
    lines.append("|:---|---:|---:|---:|")
    lines.append(f"| **`TP`** | **{m2['TP_ACTIVE']}** ({m2['TP_ACTIVE']/16*100:.1f}%) | **{m2['TP_SILENT']}** ({m2['TP_SILENT']/16*100:.1f}%) | **16** |")
    lines.append(f"| **`FP`** | **{m2['FP_ACTIVE']}** ({m2['FP_ACTIVE']/241*100:.1f}%) | **{m2['FP_SILENT']}** ({m2['FP_SILENT']/241*100:.1f}%) | **241** |")
    lines.append(f"| **列和** | **95** | **162** | **257** |")
    lines.append("")
    for ds in ("CLEARSCOPE_E5", "CLEARSCOPE_E3", "THEIA_E3"):
        d2 = s["mat_2x2_ds"][ds]
        lines.append(
            f"- `{ds}`：`TP_Active={d2.get('TP_ACTIVE',0)}`, `TP_Silent={d2.get('TP_SILENT',0)}`, "
            f"`FP_Active={d2.get('FP_ACTIVE',0)}`, `FP_Silent={d2.get('FP_SILENT',0)}`"
        )
    lines.append(
        f"- **静默后补回统计**（162 例 `Silent` 首确认）：后续合格活跃窗补回 **`{sr.get('recovered_total',0)}`** 例"
        f"（`TP={sr.get('recovered_TP',0)}`, `FP={sr.get('recovered_FP',0)}`，相对 `w2` 均值等待 `{s['silent_wait_from_w2_mean']}` 窗 / 最大 `{s['silent_wait_from_w2_max']}` 窗，相对 `w1` 均值等待 `{s['silent_wait_from_w1_mean']}` 窗）；"
        f"期末仍未确认 **`{sr.get('unrecovered_total',0)}`** 例（`TP={sr.get('unrecovered_TP',0)}`, `FP={sr.get('unrecovered_FP',0)}`；其中无后续窗 `{sr.get('unrec_no_later_win',0)}` 例，观察后续窗仍未活跃确认 `{sr.get('unrec_observed_still_unconfirmed',0)}` 例）。\n"
    )

    lines.append("## 3. 队列放行序位与 `FCFS Top-12` 截断对照（`queue_order.csv`）\n")
    lines.append(
        f"- **`FCFS Top-12` 截断对照（全 30 格 `J2 \\ S` 合计 `n={fc['n_J2_minus_S']}`）**："
        f"触发截断格数 `{fc['cap_hit_cells']}/30`；保留 `TP/FP = {fc['kept_TP']}/{fc['kept_FP']}`，**丢失 `TP/FP = {fc['lost_TP']}/{fc['lost_FP']}`**。\n"
    )
    lines.append("| 数据集 | 种子 | `|J2\\S|` | 触发截断 | 耗尽窗 `w2` | 保留 `TP/FP` | 丢失 `TP/FP` | 丢失 TP `nid` |")
    lines.append("|:---|---:|---:|:---:|---:|---:|---:|:---|")
    for r in s["fcfs12_rows"]:
        if r["n_J2_minus_S"] > 0:
            lines.append(
                f"| `{r['dataset']}` | S{r['seed']} | {r['n_J2_minus_S']} | `{r['cap_hit']}` | `{r['exhaust_win']}` "
                f"| {r['kept_TP']}/{r['kept_FP']} | {r['lost_TP']}/{r['lost_FP']} | `{r['lost_TP_nids'] or '-'}` |"
            )
    lines.append("")
    lines.append("### 关键目标主体（`282354 / 143173 / 112117`）实时队列序位\n")
    lines.append("| 数据集 | 种子 | `nid` | `j2_win` | `j2_active` | `j_act_win` | 窗前已发 | 当窗序位 | 累计放行序号 | 首确认分排 | 截止分排 | `FCFS Top-12` |")
    lines.append("|:---|---:|---:|---:|:---:|:---:|---:|:---:|---:|:---:|:---:|:---:|")
    for r in queue_rows:
        if int(r["nid"]) in (282354, 143173, 112117):
            lines.append(
                f"| `{r['dataset']}` | S{r['seed']} | `{r['nid']}` | {r['j2_win']} | `{r['j2_active']}` | `{r['j_act_win']}` "
                f"| {r['n_emitted_before_win']} | `{r['rank_in_win']}/{r['n_in_win']}` | **{r['cum_release_order']}** "
                f"| `{r['score_rank_at_first_confirm']}/{r['n_visible_at_first_confirm']}` | `{r['score_rank_at_cutoff']}/{r['n_total_J2_minus_S']}` | `{r['in_fcfs_top12']}` |"
            )
    lines.append("")
    _atomic_write_text(W_DIR / "FIRST_23.md", "\n".join(lines))
    print(f"[FIRST_23] Wrote {W_DIR / 'FIRST_23.md'}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_stage1_audit(force=args.force)
