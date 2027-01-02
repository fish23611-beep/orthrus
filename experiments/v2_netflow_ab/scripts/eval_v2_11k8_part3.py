#!/usr/bin/env python3
"""V2 Part 3 (runs under GPY / mstc-pids env):
Combines V2 S_sh (= C U C_res_sh_T) + V2 J_act_k8 -> V2 CausaLite 11_k8 (plus C, S_sh, 11_sh),
computes exact canonical TC6 metrics (TP, FP, FN, TN, P, R, F1, MCC, ADP_Q0, ADP_FixedBG, ADP_TieSafe,
scenario hits, first hit per scenario, node-type TP/FP breakdown), and exports full-universe
11_k8 node score vectors & per-alert records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np


def _norm_u(u: Any) -> str:
    return str(u).strip().upper()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    ds_u = args.dataset.upper()
    sd = int(args.seed)
    out_dir = args.out_dir.resolve()

    import ch3_trans_backend as ch3b
    import stage9b_eval_and_adp as ev9
    import v23_ch3_modules as v23m
    from ch3_union_adp_v22 import compute_online_queue_adp_exact, eval_adp_fixed_bg_inplace

    manifest = json.loads(ch3b.STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)
    eval_u = truth["eval_uuids"]
    gt_u = truth["gt_uuids"]
    scen_u = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]

    rec_c = json.loads((out_dir / f"C_s{sd}.json").read_text(encoding="utf-8"))
    rec_t = json.loads((out_dir / f"C_trans_s{sd}.json").read_text(encoding="utf-8"))
    rec_sh = json.loads((out_dir / f"C_res_sh_T_s{sd}.json").read_text(encoding="utf-8"))
    s_sh_obj = json.loads((out_dir / f"S_sh_s{sd}.json").read_text(encoding="utf-8"))
    j_traj = json.loads((out_dir / f"j_traj_s{sd}.json").read_text(encoding="utf-8"))

    with np.load(out_dir / f"C_scores_s{sd}.npz") as zc:
        aligned_bg = np.ascontiguousarray(zc["aligned_bg"], dtype=np.float64)
        base_offset = float(zc["base_offset"][0])

    c_a = {_norm_u(u): int(t) for u, t in rec_c["alerts"].items() if _norm_u(u) in eval_u}
    c_c = {_norm_u(u): float(v) for u, v in rec_c["alert_conf"].items() if _norm_u(u) in eval_u}
    t_c = {_norm_u(u): float(v) for u, v in rec_t["alert_conf"].items() if _norm_u(u) in eval_u}
    s_sh_a = {_norm_u(u): int(t) for u, t in s_sh_obj["alerts"].items() if _norm_u(u) in eval_u}
    s_sh_c = {_norm_u(u): float(v) for u, v in s_sh_obj["alert_conf"].items() if _norm_u(u) in eval_u}

    ents8 = j_traj["k8"]["entities"]
    ents16 = j_traj["k16"]["entities"]

    jact8_a = {u: int(v["j_act_emit_ns"]) for u, v in ents8.items() if u in eval_u and v["j_act_emit_ns"] is not None}
    jact8_c = {u: float(t_c[u]) for u in jact8_a}
    jact16_a = {u: int(v["j_act_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j_act_emit_ns"] is not None}
    jact16_c = {u: float(t_c[u]) for u in jact16_a}

    def _combine(sa: dict[str, int], sc: dict[str, float], ja: dict[str, int], jc: dict[str, float], j_lbl: str):
        u_a, u_c, u_src = v23m._merge_first_emit(
            sa, sc, {u: ("C_and_S" if u in c_a else "S_minus_C") for u in sa},
            ja, jc, {u: j_lbl for u in ja},
        )
        st_map = {u: (0 if u in c_a else (1 if u in sa else 2)) for u in u_a}
        return u_a, u_c, u_src, st_map

    methods = {
        "C": (c_a, c_c, {u: "C" for u in c_a}, {u: 0 for u in c_a}),
        "C_res_sh_T": (
            {_norm_u(u): int(t) for u, t in rec_sh["alerts"].items() if _norm_u(u) in eval_u},
            {_norm_u(u): float(v) for u, v in rec_sh["alert_conf"].items() if _norm_u(u) in eval_u},
            {_norm_u(u): "C_res_sh_T" for u in rec_sh["alerts"] if _norm_u(u) in eval_u},
            {_norm_u(u): 1 for u in rec_sh["alerts"] if _norm_u(u) in eval_u},
        ),
        "S_sh": (
            s_sh_a, s_sh_c,
            {u: ("C_and_S" if u in c_a else "S_minus_C") for u in s_sh_a},
            {u: (0 if u in c_a else 1) for u in s_sh_a},
        ),
        "11_sh": _combine(s_sh_a, s_sh_c, jact16_a, jact16_c, "J_act"),
        "11_k8": _combine(s_sh_a, s_sh_c, jact8_a, jact8_c, "J_act_k8"),
    }

    # Node type map from P1 cache
    p1_cdir = ch3b.P1_CACHE_ROOT / ds_u
    with np.load(p1_cdir / "node_meta.npz") as nm:
        node_types = nm["node_types"]
    with np.load(p1_cdir / "active_vt_uuids.npz") as au:
        nids_vt = au["nids"]
        uuids_vt = au["uuids"]
    uuid_to_nt: dict[str, int] = {}
    for nid, ub in zip(nids_vt.tolist(), uuids_vt.tolist()):
        u = ub.decode("ascii").strip().upper()
        if u in eval_u:
            uuid_to_nt[u] = int(node_types[nid])
    NT_NAME = {0: "subject", 1: "file", 2: "netflow"}

    summary: dict[str, Any] = {"dataset": ds_u, "seed": sd, "methods": {}}
    for m_name, (a_map, c_map, src_map, st_map) in methods.items():
        ev_b = v23m._eval_binary_metrics(a_map, truth)
        items = [(u, float(c_map[u]), int(st_map[u])) for u in a_map]
        adp_q0 = compute_online_queue_adp_exact(items, truth, stratified=False)
        adp_strat = compute_online_queue_adp_exact(items, truth, stratified=True)
        rk = eval_adp_fixed_bg_inplace(aligned_bg, base_offset, items, truth, stratified=False)

        # Per-node-type TP/FP
        by_nt = {k: {"TP": 0, "FP": 0} for k in ("subject", "file", "netflow", "other")}
        for u in a_map:
            nt_lbl = NT_NAME.get(uuid_to_nt.get(u, -1), "other")
            if u in gt_u:
                by_nt[nt_lbl]["TP"] += 1
            else:
                by_nt[nt_lbl]["FP"] += 1

        # First hit per scenario (both by earliest emit_time and by queue rank)
        q_order = sorted(a_map.keys(), key=lambda u: (-float(c_map[u]), u))
        q_rank_map = {u: i + 1 for i, u in enumerate(q_order)}
        scen_first: dict[str, Any] = {}
        for sn, ss in sorted(scen_u.items()):
            hits = sorted(set(a_map.keys()) & ss, key=lambda u: (int(a_map[u]), q_rank_map[u], u))
            hits_by_q = sorted(set(a_map.keys()) & ss, key=lambda u: (q_rank_map[u], u))
            scen_first[sn] = {
                "n_gt": len(ss),
                "n_hit": len(hits),
                "earliest_emit_uuid": hits[0] if hits else None,
                "earliest_emit_ns": int(a_map[hits[0]]) if hits else None,
                "earliest_emit_win": (int(a_map[hits[0]]) // (900 * 1_000_000_000)) - 1 if hits else None,
                "earliest_emit_source": src_map[hits[0]] if hits else None,
                "top_queue_uuid": hits_by_q[0] if hits_by_q else None,
                "top_queue_rank": q_rank_map[hits_by_q[0]] if hits_by_q else None,
                "top_queue_source": src_map[hits_by_q[0]] if hits_by_q else None,
            }

        summary["methods"][m_name] = {
            **ev_b,
            "adp_online_queue_q0": adp_q0,
            "adp_online_queue_strat": adp_strat,
            "adp_fixed_bg_pidsmaker": round(float(rk["adp_pidsmaker"]), 6),
            "adp_fixed_bg_tie_safe": round(float(rk["adp_tie_safe"]), 6),
            "ap_full": round(float(rk["ap_full"]), 6),
            "oracle_mcc": round(float(rk["oracle_mcc"]), 6),
            "by_node_type": by_nt,
            "scenario_hits": scen_first,
            "alerts_sha256": hashlib.sha256("\n".join(sorted(a_map.keys())).encode("utf-8")).hexdigest(),
        }

        if m_name == "11_k8":
            vec = aligned_bg.copy()
            for u, aq, _ in items:
                vec[u2p[u]] = base_offset + float(aq)
            order = np.argsort(-vec, kind="stable")
            np.savez_compressed(
                out_dir / f"11_k8_nodes_s{sd}.npz",
                scores=vec,
                order=order,
                uuid=np.asarray(truth["uuids"], dtype="S36"),
                base_offset=np.array([base_offset], dtype=np.float64),
            )
            alerts_detail = []
            for rk_i, u in enumerate(q_order, start=1):
                alerts_detail.append({
                    "queue_rank": rk_i,
                    "uuid": u,
                    "node_type": NT_NAME.get(uuid_to_nt.get(u, -1), "other"),
                    "is_gt": int(u in gt_u),
                    "aq_score": float(c_map[u]),
                    "emit_time_ns": int(a_map[u]),
                    "emit_win": (int(a_map[u]) // (900 * 1_000_000_000)) - 1,
                    "first_emit_source": src_map[u],
                    "in_C": int(u in c_a),
                    "in_C_res_sh_T": int(u in rec_sh["alerts"]),
                    "in_J_act_k8": int(u in jact8_a),
                    "tier_C": rec_c["tiers"].get(u),
                    "tier_C_res_sh_T": rec_sh["tiers"].get(u),
                })
            (out_dir / f"11_k8_alerts_s{sd}.json").write_text(json.dumps(alerts_detail, indent=2), encoding="utf-8")

    (out_dir / f"summary_11k8_s{sd}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    m11 = summary["methods"]["11_k8"]
    print(
        f"[PART3 {ds_u} S{sd}] 11_k8: TP={m11['TP']} FP={m11['FP']} FN={m11['FN']} "
        f"P={m11['Precision']:.6f} R={m11['Recall']:.6f} F1={m11['F1']:.6f} MCC={m11['MCC']:.6f} "
        f"Q0={m11['adp_online_queue_q0']:.6f} BG_ADP={m11['adp_fixed_bg_pidsmaker']:.6f} "
        f"scens={m11['n_scenarios_detected']}/{m11['n_scenarios_total']} ({m11['scenarios_detected']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
