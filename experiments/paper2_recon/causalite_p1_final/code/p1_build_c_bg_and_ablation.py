#!/usr/bin/env python3
"""Single Hot-RAM Pass per (Dataset, Seed) for:
  1. `Base-C` (`full_native` review JSON + top-K full roots)
  2. `11_k8` (`full_combo` review JSON + top-K full roots)
  3. Complete 4 missing ablation rows (`S_sh`, `C_u_J_act_k8`, `S_u_J_act_k8`, `S_sh_u_J2_k8`)
     with exact `adp_fixed_bg_pidsmaker / tie_safe` (sharing the SAME hot `aligned_bg`!).

Runs under `$GPY` (has sklearn/stage9b_eval_and_adp + ch3_trans_backend). Supports `--dataset` & `--seeds`
so `CADETS_E5` 5 seeds can execute in parallel across cores! Strictly zero retraining, read-only on historical dirs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO = (Path(__file__).resolve().parents[4])
for _p in (
    str(CODE_DIR),
    str(REPO),
    str(REPO / "src"),
    str(REPO / "experiments/paper2_recon/thesis_trans_23"),
    str(REPO / "experiments/paper2_recon/thesis_trans_22"),
    str(REPO / "experiments/paper2_recon/thesis_trans_21"),
    str(REPO / "experiments/paper2_recon/thesis_clear_trans_run"),
    str(REPO / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p1_common as pc  # noqa: E402
import review_tc6 as rev  # noqa: E402

FULL_ROOTS_CUTOFF = 1000


def _eval_binary(a_map: dict[str, int], tr: dict[str, Any]) -> dict[str, Any]:
    eval_u = tr["eval_uuids"]
    gt_u = tr["gt_uuids"]
    scen_u = tr["scen_uuids"]
    n = int(tr["eval_universe"])
    p = int(tr["n_gt_active"])
    pred = set(a_map.keys()) & eval_u
    tp_s = pred & gt_u
    tp = len(tp_s); fp = len(pred) - tp; fn = p - tp; tn = n - p - fp
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(p) if p > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mcc = pc.scalar_mcc(tp, fp, n, p)
    sc_det = sorted(sn for sn, ss in scen_u.items() if bool(tp_s & ss))
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn, "n_alerts": tp + fp,
        "Precision": round(prec, 6), "Recall": round(rec, 6),
        "F1": round(f1, 6), "MCC": round(mcc, 6),
        "n_scenarios_detected": len(sc_det), "n_scenarios_total": int(tr["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
    }


def _extract_top_k_roots(
    ds: str, sd: int, method: str, track: str,
    scores: np.ndarray, tr: dict[str, Any],
    *, cutoff: int = FULL_ROOTS_CUTOFF, order_kind: str = "score_desc",
) -> list[dict[str, Any]]:
    n = int(scores.size)
    k_take = min(cutoff, n)
    if k_take <= 0:
        return []
    # Stable top-k by (-score, pos) — exact canonical tie-breaking
    if k_take < n:
        part = np.argpartition(-scores, k_take - 1)[:k_take]
        # Include any ties at boundary? Strict top-k cutoff for root export
        sub_ord = np.lexsort((part, -scores[part]))
        top_pos = part[sub_ord]
    else:
        top_pos = np.lexsort((np.arange(n, dtype=np.int64), -scores))
    uuids = tr["uuids"]
    ntypes = tr["node_types"]
    rows = []
    tb_id = 0
    prev_sc = None
    for rk_0, pos in enumerate(top_pos.tolist()):
        sc = float(scores[pos])
        if prev_sc is not None and sc != prev_sc:
            tb_id += 1
        prev_sc = sc
        nt_name = pc.NTYPE_ID_TO_NAME[int(ntypes[pos])]
        rows.append({
            "dataset": ds, "seed": sd, "method": method, "track": track,
            "entity_key": f"{nt_name}:{uuids[pos]}",
            "entity_type": nt_name,
            "available_time": -1,
            "rank": rk_0 + 1,
            "tie_block": tb_id,
            "order_kind": order_kind,
            "cutoff": int(cutoff),
        })
    return rows


def run_c_bg_and_ablation(ds: str, *, seeds: list[int] | None = None, force: bool = False) -> None:
    import ch3_trans_backend as ch3b
    import stage9b_eval_and_adp as ev9
    from ch3_union_adp_v22 import (
        build_c_fixed_bg_vector,
        compute_online_queue_adp_exact,
        eval_adp_fixed_bg_inplace,
    )

    ds_u = ds.upper()
    pc.ensure_dirs()
    seeds_run = list(pc.SEEDS) if seeds is None else [int(x) for x in seeds]
    missing = [
        sd for sd in seeds_run
        if force or not (pc.D_CACHE / f"cbg_abl_{ds_u}_s{sd}.json").exists()
    ]
    if not missing:
        print(f"[CBG-ABL {ds_u}] All requested seeds {seeds_run} cached, skipping.", flush=True)
        return

    t0 = perf_counter()
    print(f"[CBG-ABL {ds_u}] Loading backend context for seeds={missing}...", flush=True)
    tr_p1 = pc.load_canonical_truth(ds_u)
    eval_u = tr_p1["eval_uuids"]
    u2p = tr_p1["uuid_to_pos"]
    manifest = json.loads((pc.STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    tr_ev9 = ev9.load_dataset_truth(ds_u, manifest)
    ds_ctx = ch3b.load_backend_ds_context(ds_u)

    j_traj_ds = json.loads((pc.D23 / f"cells/j_traj_{ds_u}.json").read_text(encoding="utf-8"))
    v23_abl = {
        (r["method"], int(r["seed"])): r
        for r in pc.read_csv(pc.REPO / "experiments/v2_netflow_ab/batch1_causalite_full/tables/ch3_ablation_v2.csv")
        if r["dataset"] == ds_u
    }

    y_vec = tr_p1["gt_mask"].astype(np.int8)
    s_vec = tr_p1["subject_mask"].astype(np.int8)
    m_vec = tr_p1["scen_mask"].astype(np.int32)
    sc_names = tr_p1["scen_names"]
    sc_sizes = tr_p1["scen_sizes"]
    sc_nsub = tr_p1["scen_nsubject"]

    for sd in missing:
        ts0 = perf_counter()
        ref_c = json.loads((pc.R3_C_STATE / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
        c_cf_obj = json.loads((pc.D0 / f"cells/C_conf_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        ct_obj = json.loads((pc.D0 / f"cells/C_trans_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        r05_obj = json.loads((pc.D1 / f"cells/C_res_05_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        fe11 = json.loads((pc.D23 / f"cells/FE_11_sh_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))

        c_a = {pc.norm_u(u): int(t) for u, t in ref_c["alerts"].items() if pc.norm_u(u) in eval_u}
        c_c = {pc.norm_u(u): float(v) for u, v in c_cf_obj["alert_conf"].items() if pc.norm_u(u) in eval_u}
        t_c = {pc.norm_u(u): float(v) for u, v in ct_obj["alert_conf"].items() if pc.norm_u(u) in eval_u}
        r05_a = {pc.norm_u(u): int(t) for u, t in r05_obj["alerts"].items() if pc.norm_u(u) in eval_u}
        r05_c = {pc.norm_u(u): float(v) for u, v in r05_obj["alert_conf"].items() if pc.norm_u(u) in eval_u}

        # Exact S = C U C_res(0.5)
        s_a, s_c, _ = pc.merge_first_emit(
            c_a, c_c, {u: "C" for u in c_a},
            r05_a, r05_c, {u: "C_res_only" for u in r05_a},
        )
        # Exact S_sh from FE_11_sh (restore c_c whenever J_act preempted C in FE_11_sh!)
        s_sh_a = {pc.norm_u(u): int(t) for u, t in fe11["s_alerts"].items() if pc.norm_u(u) in eval_u}
        s_sh_c = {
            u: (c_c[u] if (fe11["first_emit_source"].get(u) == "J_act" and u in c_c) else float(fe11["alert_conf"][u]))
            for u in s_sh_a
        }

        # Exact J2_k8 & J_act_k8 from j_traj_<DS>.json
        ents8 = j_traj_ds["seeds"][str(sd)]["k8"]["entities"]
        j2_k8_a = {pc.norm_u(u): int(v["j2_emit_ns"]) for u, v in ents8.items() if pc.norm_u(u) in eval_u and v["j2_emit_ns"] is not None}
        j2_k8_c = {u: float(t_c[u]) for u in j2_k8_a}
        jact_k8_a = {pc.norm_u(u): int(v["j_act_emit_ns"]) for u, v in ents8.items() if pc.norm_u(u) in eval_u and v["j_act_emit_ns"] is not None}
        jact_k8_c = {u: float(t_c[u]) for u in jact_k8_a}

        # Build the 4 new ablation rows + 11_k8 parity check!
        c_u_jk8_a, c_u_jk8_c, _ = pc.merge_first_emit(c_a, c_c, {u: "C" for u in c_a}, jact_k8_a, jact_k8_c, {u: "J_act_k8" for u in jact_k8_a})
        s_u_jk8_a, s_u_jk8_c, _ = pc.merge_first_emit(s_a, s_c, {u: "S" for u in s_a}, jact_k8_a, jact_k8_c, {u: "J_act_k8" for u in jact_k8_a})
        ssh_u_j2k8_a, ssh_u_j2k8_c, _ = pc.merge_first_emit(s_sh_a, s_sh_c, {u: "S_sh" for u in s_sh_a}, j2_k8_a, j2_k8_c, {u: "J2_k8" for u in j2_k8_a})
        k11_a, k11_c, _ = pc.merge_first_emit(s_sh_a, s_sh_c, {u: "S_sh" for u in s_sh_a}, jact_k8_a, jact_k8_c, {u: "J_act_k8" for u in jact_k8_a})

        # Verify 100% parity of reconstructed 11_k8 vs v2.3 ch3_ablation.csv!
        ev_k11 = _eval_binary(k11_a, tr_p1)
        ref_k11 = v23_abl[("11_k8", sd)]
        assert ev_k11["TP"] == int(ref_k11["TP"]) and ev_k11["FP"] == int(ref_k11["FP"]), (
            f"{ds_u} S{sd}: 11_k8 parity fail {ev_k11} vs {ref_k11}"
        )

        # Build hot aligned_bg ONCE (matches Base-C exact adp_pidsmaker & adp_tie_safe!)
        aligned_bg, base_offset = build_c_fixed_bg_vector(ds_ctx, sd, ref_c, c_c, tr_ev9)

        # 1. Base-C full_native vector: aligned_bg with Base-C alerts promoted to base_offset + aq_score
        c_idxs = np.array([u2p[u] for u in c_a], dtype=np.int64)
        c_saved = aligned_bg[c_idxs].copy() if c_idxs.size else np.empty(0, dtype=np.float64)
        if c_idxs.size:
            aligned_bg[c_idxs] = np.array([base_offset + float(c_c[u]) for u in c_a], dtype=np.float64)
        # Summarize Base-C full_native via review_tc6 (ordered=False, higher key first!)
        rev_c_full = rev.summarize(aligned_bg, y_vec, s_vec, m_vec, sc_names, sc_sizes, sc_nsub, ordered=False)
        pc.atomic_write_json(pc.D_REVIEW / f"cells/full_native/Base-C/{ds_u}_S{sd}.json", rev_c_full)
        roots_c_full = _extract_top_k_roots(ds_u, sd, "Base-C", "full_native", aligned_bg, tr_p1)
        # Also write Base-C full_combo = identical (own alerts already on own C background!)
        pc.atomic_write_json(pc.D_REVIEW / f"cells/full_combo/Base-C/{ds_u}_S{sd}.json", rev_c_full)
        roots_c_combo = [dict(r, track="full_combo") for r in roots_c_full]
        if c_idxs.size:
            aligned_bg[c_idxs] = c_saved

        # 2. 11_k8 full_combo vector: fixed C background + 11_k8 alerts promoted to base_offset + aq_score
        k_idxs = np.array([u2p[u] for u in k11_a], dtype=np.int64)
        k_saved = aligned_bg[k_idxs].copy() if k_idxs.size else np.empty(0, dtype=np.float64)
        if k_idxs.size:
            aligned_bg[k_idxs] = np.array([base_offset + float(k11_c[u]) for u in k11_a], dtype=np.float64)
        rev_k11_combo = rev.summarize(aligned_bg, y_vec, s_vec, m_vec, sc_names, sc_sizes, sc_nsub, ordered=False)
        pc.atomic_write_json(pc.D_REVIEW / f"cells/full_combo/11_k8/{ds_u}_S{sd}.json", rev_k11_combo)
        roots_k11_combo = _extract_top_k_roots(ds_u, sd, "11_k8", "full_combo", aligned_bg, tr_p1)
        if k_idxs.size:
            aligned_bg[k_idxs] = k_saved

        # 3. Evaluate the 4 extra ablation rows using hot aligned_bg (memoized by alert items!)
        adp_cache: dict[tuple[tuple[str, float], ...], dict[str, float]] = {}
        extra_abl_rows: list[dict[str, Any]] = []
        for m_lbl, (am, cm) in (
            ("S_sh", (s_sh_a, s_sh_c)),
            ("C_u_J_act_k8", (c_u_jk8_a, c_u_jk8_c)),
            ("S_u_J_act_k8", (s_u_jk8_a, s_u_jk8_c)),
            ("S_sh_u_J2_k8", (ssh_u_j2k8_a, ssh_u_j2k8_c)),
        ):
            ev_b = _eval_binary(am, tr_p1)
            items = [(u, float(cm[u]), 0) for u in am]
            adp_q0 = compute_online_queue_adp_exact(items, tr_ev9, stratified=False)
            adp_key = tuple(sorted((u, float(cm[u])) for u in am))
            rk = adp_cache.get(adp_key)
            if rk is None:
                rk = eval_adp_fixed_bg_inplace(aligned_bg, base_offset, items, tr_ev9, stratified=False)
                adp_cache[adp_key] = rk
            extra_abl_rows.append({
                "dataset": ds_u, "seed": sd, "method": m_lbl, "adp_mode": "fixed_C_bg",
                **ev_b,
                "adp_online_queue_q0": adp_q0,
                "adp_fixed_bg_pidsmaker": round(float(rk["adp_pidsmaker"]), 6),
                "adp_fixed_bg_tie_safe": round(float(rk["adp_tie_safe"]), 6),
            })

        out_obj = {
            "dataset": ds_u, "seed": sd, "sec": round(perf_counter() - ts0, 3),
            "extra_ablation_rows": extra_abl_rows,
            "roots_c_full": roots_c_full,
            "roots_c_combo": roots_c_combo,
            "roots_k11_combo": roots_k11_combo,
        }
        pc.atomic_write_json(pc.D_CACHE / f"cbg_abl_{ds_u}_s{sd}.json", out_obj)
        del aligned_bg
        gc.collect()
        print(
            f"  [CBG-ABL {ds_u:13s} S{sd}] DONE in {out_obj['sec']:.1f}s | "
            + " | ".join(f"{r['method']}({r['TP']}/{r['FP']})" for r in extra_abl_rows),
            flush=True,
        )

    del ds_ctx
    gc.collect()
    print(f"[CBG-ABL {ds_u}] Finished seeds={missing} in {perf_counter()-t0:.1f}s.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    seeds_arg = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds.strip() else None
    if args.dataset.upper() == "ALL":
        for d in pc.ALL_DATASETS:
            run_c_bg_and_ablation(d, seeds=seeds_arg, force=args.force)
    else:
        run_c_bg_and_ablation(args.dataset.upper(), seeds=seeds_arg, force=args.force)


if __name__ == "__main__":
    main()
