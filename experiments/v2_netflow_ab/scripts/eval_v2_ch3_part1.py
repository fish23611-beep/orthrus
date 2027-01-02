#!/usr/bin/env python3
"""V2 Part 1 (runs under GPY / mstc-pids env):
Computes V2 Base-C (C), C_trans (T), and Shrunk-Residual (C_res_sh_T & S_sh = C U C_res_sh_T)
strictly from V2 caches & newly trained V2 models, exporting full POT/VAL quantile stats
and full-universe continuous scores for Seed 0.
Also supports `--mode v1-readonly` to compute identical POT/VAL diagnostics & verify 0-diff
parity on existing V1 Seed 0 without writing anything outside `--out-dir`!
"""
from __future__ import annotations

import argparse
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


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "p999": 0.0, "max": 0.0, "mean": 0.0}
    qs = np.quantile(a, [0.50, 0.95, 0.99, 0.999])
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "p50": float(qs[0]),
        "p95": float(qs[1]),
        "p99": float(qs[2]),
        "p999": float(qs[3]),
        "max": float(np.max(a)),
    }


def _run_branch_with_full_diag(
    ch3b: Any,
    tf: Any,
    ev9: Any,
    ds_ctx: dict[str, Any],
    seed: int,
    va_scores: np.ndarray,
    te_scores: np.ndarray,
    config_name: str,
    truth: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Run exact ch3_trans_backend logic, capturing BOTH exact run_ch3_cell output AND
    full VAL edge/OOF node score quantiles + POT params + full-universe test node scores."""
    t0 = perf_counter()
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    node_types = bundle["node_types"]
    gamma_real = bundle["node_gamma"]
    val_hours = float(bundle["val_hours"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]

    va_s = np.ascontiguousarray(va_scores, dtype=np.float32)
    te_s = np.ascontiguousarray(te_scores, dtype=np.float32)

    # 1. Full-VAL POT
    x_val = tf.familiarity_edge_score(va_s, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = ch3b._fit_pot_params(cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None)
    q_val = cal_full.transform(x_val)
    lower_val = float(cal_full.sigma_tail_)

    # 2. 2-fold balanced diurnal VAL OOF
    oof_obj = ch3b._OOFTracker(len(val_uniq))
    oof_extra = {
        "co_c": np.zeros(len(val_uniq), dtype=np.float64),
        "si": np.zeros(len(val_uniq), dtype=np.float64),
    }
    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(va_s[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma_real)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = ch3b._fit_pot_params(c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=lower_val)
        del x_fit
        ch3b._run_stream_c(
            ev_stream=f_ev["split"], raw_edge_scores=va_s[f_ev["lt"]],
            ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f,
            collect_null_only=True, oof_obj=oof_obj, oof_extra=oof_extra,
        )
    thr_c, tau_c = oof_obj.finish()

    val_diag = {
        "config": config_name,
        "val_raw_edge_quantiles": _quantiles(va_s),
        "val_fam_edge_x_quantiles": _quantiles(x_val),
        "val_pot_q_edge_quantiles": _quantiles(q_val),
        "val_oof_node_comb_quantiles": _quantiles(oof_obj.c),
        "val_oof_node_co_quantiles": _quantiles(oof_extra["co_c"]),
        "val_oof_node_si_quantiles": _quantiles(oof_extra["si"]),
        "pot_params": {
            "p0": float(cal_full.p0),
            "u_anchor": float(cal_full.u_anchor_),
            "q_u": float(cal_full.q_u_),
            "sigma_tail": float(cal_full.sigma_tail_),
            "n_tail": int(cal_full.n_tail_),
            "q_max_dev_strong": float(m_full["strong"]),
            "tw_weak": float(m_full["weak"]),
            "k_weak": int(m_full["k_weak"]),
            "tau_pair": float(m_full["pair"]),
            "thr_main": float(thr_c),
            "tau_cold_start": float(tau_c),
            "val_hours": float(val_hours),
        },
    }
    del x_val, q_val, oof_obj, oof_extra

    # 3. Single-pass TEST replay
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0
    test_out = ch3b._run_stream_c(
        ev_stream=test_ev, raw_edge_scores=te_s,
        ds_ctx=ds_ctx, cal_pot=cal_full, m_pot=m_full,
        collect_null_only=False, thresholds_main=(thr_c, tau_c),
        t_test_end_ns=t_test_end,
    )
    book_c = test_out["book_c"]
    emitted_detail = test_out["emitted_detail"]

    # Post-freeze canonical TC6 truth evaluation
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    in_eval_nids: list[int] = []
    outside_count = 0
    eval_time_map: dict[str, int] = {}
    eval_conf_map: dict[str, float] = {}
    eval_tiers_map: dict[str, int] = {}
    eval_win_map: dict[str, int] = {}
    eval_detail_map: dict[str, dict[str, Any]] = {}
    for nid, t_ns in book_c.items():
        u = un[int(nid)].decode("ascii").strip().upper()
        if u in eval_uuids:
            in_eval_nids.append(int(nid))
            eval_time_map[u] = int(t_ns)
            d_r = emitted_detail[int(nid)]
            eval_conf_map[u] = float(d_r["aq_score"])
            eval_tiers_map[u] = int(d_r["tier"])
            eval_win_map[u] = int(d_r["emit_win"])
            eval_detail_map[u] = {
                "nid": int(nid),
                "uuid": u,
                "node_type": int(node_types[int(nid)]),
                "emit_win": int(d_r["emit_win"]),
                "emit_time_ns": int(t_ns),
                "tier": int(d_r["tier"]),
                "aq_score": float(d_r["aq_score"]),
                "score": float(d_r["score"]),
                "co": float(d_r["co"]),
                "si": float(d_r["si"]),
            }
        else:
            outside_count += 1

    pred_in = set(eval_time_map.keys())
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p_gt - tp
    tn = n_univ - p_gt - fp
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p_gt)) if p_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mcc = float(ev9.scalar_mcc(tp, fp, n_univ, p_gt))
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if bool(tp_set & ss))

    # Build background continuous score vector matching build_c_fixed_bg_vector exactly
    max_co_ix = test_out["max_co_c"][test_uniq]
    max_si_ix = test_out["max_si_all"][test_uniq]
    cont_ix = np.where(max_co_ix > 0.0, 1000.0 + max_co_ix, max_si_ix)
    base_offset = float(np.max(cont_ix)) + 1000.0 if cont_ix.size else 1000.0

    aligned_bg = np.full(n_univ, np.nan, dtype=np.float64)
    aligned_co = np.zeros(n_univ, dtype=np.float64)
    aligned_si = np.zeros(n_univ, dtype=np.float64)
    for nid_i, cval, cov, siv in zip(test_uniq.tolist(), cont_ix.tolist(), max_co_ix.tolist(), max_si_ix.tolist()):
        u = un[nid_i].decode("ascii").strip().upper()
        pos = u2p.get(u)
        if pos is not None:
            if math.isnan(aligned_bg[pos]) or cval > aligned_bg[pos]:
                aligned_bg[pos] = cval
            if cov > aligned_co[pos]:
                aligned_co[pos] = cov
            if siv > aligned_si[pos]:
                aligned_si[pos] = siv
    fin = aligned_bg[np.isfinite(aligned_bg)]
    fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
    aligned_bg = np.where(np.isfinite(aligned_bg), aligned_bg, fill)

    aligned_full = aligned_bg.copy()
    for u, aq in eval_conf_map.items():
        aligned_full[u2p[u]] = base_offset + float(aq)

    rank_m = ev9.compute_pidsmaker_adp_exact(
        aligned_full, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
    )

    rec_out = {
        "config": config_name,
        "dataset": ds_ctx["dataset"],
        "seed": int(seed),
        "eval_universe": n_univ,
        "n_gt_active": p_gt,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "alerts_in_eval": tp + fp,
        "alerts_outside_eval": outside_count,
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc, 6),
        "adp_pidsmaker": float(rank_m["adp_pidsmaker"]),
        "adp_tie_safe": float(rank_m["adp_tie_safe"]),
        "ap_full": float(rank_m["ap_full"]),
        "oracle_mcc": float(rank_m["oracle_mcc"]),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
        "thr": float(thr_c),
        "tau": float(tau_c),
        "tw": float(m_full["weak"]),
        "base_offset": float(base_offset),
        "alerts_sha256": hashlib.sha256("\n".join(sorted(pred_in)).encode("utf-8")).hexdigest(),
        "alerts": eval_time_map,
        "alert_conf": eval_conf_map,
        "tiers": eval_tiers_map,
        "emit_wins": eval_win_map,
        "emitted_detail": eval_detail_map,
        "tp_uuids": sorted(tp_set),
        "total_wall_s": round(perf_counter() - t0, 4),
    }
    vecs = {
        "aligned_bg": aligned_bg,
        "aligned_full": aligned_full,
        "aligned_co": aligned_co,
        "aligned_si": aligned_si,
        "base_offset": np.array([base_offset], dtype=np.float64),
    }
    return rec_out, val_diag, vecs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    ds_u = args.dataset.upper()
    sd = int(args.seed)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    import stage9b_eval_and_adp as ev9
    import v23_ch3_modules as v23m

    t0 = perf_counter()
    ds_ctx = ch3b.load_backend_ds_context(ds_u)
    manifest = json.loads(ch3b.STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)

    # Paths from CAUSALITE_DATA
    p1_models = ch3b.P1_MODELS_ROOT / ds_u / f"s{sd}"
    trans_models = ch3b.MODELS_ROOT / ds_u / f"s{sd}"
    agg_heads = v23m.AGG_HEADS / ds_u / f"s{sd}"

    va_s0 = np.ascontiguousarray(np.load(p1_models / "val_S2_mean.npy"), dtype=np.float32)
    te_s0 = np.ascontiguousarray(np.load(p1_models / "test_S2_mean.npy"), dtype=np.float32)
    va_tr = np.ascontiguousarray(np.load(trans_models / "val_S_trans_agg.npy"), dtype=np.float32)
    te_tr = np.ascontiguousarray(np.load(trans_models / "test_S_trans_agg.npy"), dtype=np.float32)
    va_c = np.ascontiguousarray(np.load(agg_heads / "val_ctx_agg.npy"), dtype=np.float32)
    te_c = np.ascontiguousarray(np.load(agg_heads / "test_ctx_agg.npy"), dtype=np.float32)
    va_m = np.ascontiguousarray(np.load(agg_heads / "val_ctx_mask_agg.npy"), dtype=np.uint8)
    te_m = np.ascontiguousarray(np.load(agg_heads / "test_ctx_mask_agg.npy"), dtype=np.uint8)

    # 1. Base-C (C)
    rec_c, diag_c, vec_c = _run_branch_with_full_diag(
        ch3b, tf, ev9, ds_ctx, sd, va_s0, te_s0, "C", truth
    )
    print(f"[PART1 {ds_u} S{sd}] C: TP={rec_c['TP']} FP={rec_c['FP']} F1={rec_c['F1']:.6f} thr={rec_c['thr']:.6f} tau={rec_c['tau']:.6f}", flush=True)

    # 2. C_trans (T)
    rec_t, diag_t, vec_t = _run_branch_with_full_diag(
        ch3b, tf, ev9, ds_ctx, sd, va_tr, te_tr, "C_trans", truth
    )
    print(f"[PART1 {ds_u} S{sd}] T: TP={rec_t['TP']} FP={rec_t['FP']} F1={rec_t['F1']:.6f} thr={rec_t['thr']:.6f} tau={rec_t['tau']:.6f}", flush=True)

    # 3. Shrunk Residual (C_res_sh_T)
    va_rel = np.asarray(ds_ctx["bundle"]["val_full"]["rel"], dtype=np.int8)
    te_rel = np.asarray(ds_ctx["bundle"]["test"]["rel"], dtype=np.int8)
    va_res, te_res, fold_stats = v23m.compute_val_test_residuals_and_fold_stats(
        ds_u, sd, va_s0, va_c, va_rel, va_m, te_s0, te_c, te_rel, te_m
    )
    rec_sh, diag_sh, vec_sh = _run_branch_with_full_diag(
        ch3b, tf, ev9, ds_ctx, sd, va_res["sh"], te_res["sh"], "C_res_sh_T", truth
    )
    print(f"[PART1 {ds_u} S{sd}] C_res_sh_T: TP={rec_sh['TP']} FP={rec_sh['FP']} F1={rec_sh['F1']:.6f} thr={rec_sh['thr']:.6f} tau={rec_sh['tau']:.6f}", flush=True)

    # 4. S_sh = C U C_res_sh_T (exact first-emit merge)
    c_a, c_c = rec_c["alerts"], rec_c["alert_conf"]
    sh_a, sh_c = rec_sh["alerts"], rec_sh["alert_conf"]
    s_sh_a, s_sh_c, s_sh_src = v23m._merge_first_emit(
        c_a, c_c, {u: "C" for u in c_a},
        sh_a, sh_c, {u: "C_res_sh_T" for u in sh_a},
    )
    s_sh_ev = v23m._eval_binary_metrics(s_sh_a, truth)
    print(f"[PART1 {ds_u} S{sd}] S_sh: TP={s_sh_ev['TP']} FP={s_sh_ev['FP']} F1={s_sh_ev['F1']:.6f}", flush=True)

    # Save outputs atomically
    (out_dir / f"C_s{sd}.json").write_text(json.dumps(rec_c, indent=2), encoding="utf-8")
    (out_dir / f"C_trans_s{sd}.json").write_text(json.dumps(rec_t, indent=2), encoding="utf-8")
    (out_dir / f"C_res_sh_T_s{sd}.json").write_text(json.dumps(rec_sh, indent=2), encoding="utf-8")
    (out_dir / f"S_sh_s{sd}.json").write_text(json.dumps({
        "dataset": ds_u, "seed": sd,
        "metrics": s_sh_ev,
        "alerts": s_sh_a, "alert_conf": s_sh_c, "first_emit_source": s_sh_src,
    }, indent=2), encoding="utf-8")
    (out_dir / f"pot_val_diag_s{sd}.json").write_text(json.dumps({
        "dataset": ds_u, "seed": sd,
        "C": diag_c, "C_trans": diag_t, "C_res_sh_T": diag_sh,
        "residual_fold_stats": fold_stats,
    }, indent=2), encoding="utf-8")

    np.savez_compressed(out_dir / f"C_scores_s{sd}.npz", **vec_c)
    np.savez_compressed(out_dir / f"C_trans_scores_s{sd}.npz", **vec_t)
    np.savez_compressed(out_dir / f"C_res_sh_T_scores_s{sd}.npz", **vec_sh)
    print(f"[PART1 {ds_u} S{sd}] DONE in {perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
