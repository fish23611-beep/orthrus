#!/usr/bin/env python3
"""Run ALL Base-C Core Backend (10 configs) and Frontend (A1..A6) Ablations on V2 CLEARSCOPE_E3 & E5.

Strictly isolated inside batch1_causalite_full/:
  - Uses patched r3_v2/{back.py,front.py,masks.py,round2c_v2.py} reading ONLY V2 data_v2/.
  - Backend ablations (pure CPU, 5 seeds):
      C (0-diff parity check vs results_ch3),
      C - Edge Gamma, C - Node Gamma, C - M1b, C - Tier-2,
      C - Direct-D1, C - Prop-D1, C - H-floor, C - Both Gamma, C - Both D1,
      AND C + V1 (auxiliary passive-entity View-C kNN veto, matching run_round2b Full B/H).
  - Frontend ablations (GPU train A1..A5 / zero-debias A6 + CPU Base-C backend eval, 5 seeds):
      A1 (w/o W2V), A2 (w/o Dynamic Node History), A3 (Single-Scale 900s),
      A4 (Single-Relation Weighted CE), A5 (w/o Relation Class Weighting),
      A6 (w/o Inference Prior Debiasing).

Full checkpoint resume per (variant, dataset, seed).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
REPO_V2 = Path(__file__).resolve().parents[4]
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
DATA_V2 = BATCH_ROOT / "data_v2"
CORE_OUT = BATCH_ROOT / "results_core_ablations"
STATE_DIR = CORE_OUT / "state"
WEIGHTS_DIR = CORE_OUT / "weights"
KERNELS_LOCAL = CORE_OUT / "kernels"
R3_V2_DIR = BATCH_ROOT / "scripts/r3_v2"

BACKEND_R3_VARIANTS = [
    "C",
    "Edge Gamma",
    "Node Gamma",
    "M1b",
    "Tier-2",
    "Direct-D1",
    "Prop-D1",
    "H-floor",
    "Both Gamma",
    "Both D1",
]
FRONTEND_VARIANTS = ["A6", "A1", "A2", "A3", "A4", "A5"]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, default=lambda a: a.item() if hasattr(a, "item") else str(a)), encoding="utf-8")
    os.replace(tmp, path)


def _state_path(variant: str, ds: str, seed: int) -> Path:
    return STATE_DIR / f"{variant}_{ds}_{seed}.json"


def _ensure_causal_viewc_so() -> Path:
    KERNELS_LOCAL.mkdir(parents=True, exist_ok=True)
    so_path = KERNELS_LOCAL / "causal_viewc_p1.so"
    if not so_path.exists():
        c_src = DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/kernels/causal_viewc_p1.c"
        tmp_so = KERNELS_LOCAL / f"causal_viewc_p1.{os.getpid()}.so"
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(tmp_so), "-lm"],
            check=True,
        )
        os.replace(tmp_so, so_path)
    return so_path


def run_c_plus_v1_cell(b_mod: Any, ds_ctx: dict[str, Any], seed: int) -> dict[str, Any]:
    """Exact mirror of run_round2b Full B/H (`C + V1`: Base-C with passive-entity View-C kNN veto >= 0.99)."""
    import numpy as np
    import paper2.backend as be
    import paper2.backend_v2 as tf
    import eval_stream_cell as esc
    import stage9b_eval_and_adp as ev9
    import common_p1_tc6 as cp1

    ds = ds_ctx["dataset"]
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    node_seen = ds_ctx["node_seen_all"]
    num_nodes = int(bundle["num_nodes"])
    node_types = bundle["node_types"]
    node_tpl_id = bundle["node_tpl_id"]
    node_role_id = bundle["node_role_id"]
    node_cat_id = bundle["node_cat_id"]
    node_train_tpl_count = bundle["node_train_tpl_count"]
    gamma_real = ds_ctx.setdefault("raw_gamma", bundle["node_gamma"])
    bundle["node_gamma"] = gamma_real
    b_mod.edge_gamma = gamma_real
    b_mod.variant = "C"

    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    val_uniq = bundle["val_uniq"]
    test_uniq = bundle["test_uniq"]
    val_hours = float(bundle["val_hours"])
    hub_deg_passive = int(bundle["hub_deg_passive_val"])
    hub_deg_subject = int(bundle["hub_deg_subject_val"])
    folds2 = ds_ctx["folds2"]
    g_f2 = ds_ctx["g_f2"]
    g_val_full = ds_ctx["g_val_full"]

    cdir = b_mod.SRC_CACHE_ROOT / ds
    mdir = b_mod.SRC_MODELS_ROOT / ds / f"s{seed}"
    va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
    te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)

    # Load frozen View C models + View B attr scores (built by build_tc6_p1_cache.py on V2!)
    with (cdir / "viewc_models.pkl").open("rb") as fh:
        vc_pkg = pickle.load(fh)
    vc_sknn = vc_pkg["sknn"]
    vc_zstd = vc_pkg["zstd"]
    with np.load(cdir / "vb_scores.npz") as vbz:
        vb_s_attr_all = np.zeros(num_nodes, dtype=np.float64)
        vb_s_attr_all[vbz["val_uniq"]] = vbz["vb_s_attr_val"]
        vb_s_attr_all[vbz["test_uniq"]] = vbz["vb_s_attr_test"]

    # Redirect cp1 kernel path to local batch1 compiled causal_viewc_p1.so
    so_path = _ensure_causal_viewc_so()
    cp1.KERNELS_DIR = KERNELS_LOCAL
    if not (KERNELS_LOCAL / "causal_viewc_p1.c").exists():
        shutil.copy2(DATA_V2 / "phase2b_tc6_p1/20261222_p1_vs_9g/kernels/causal_viewc_p1.c", KERNELS_LOCAL / "causal_viewc_p1.c")
    assert so_path.exists()

    # 1. Fit causal View C fusion ONCE on benign VAL (exact mirror of run_round2b.py)
    va_ew = cp1.compute_node_first_peak_eval_windows(val_full, val_uniq, node_types, edge_score=va_scores)
    Z_va_cau = cp1.extract_causal_prefix_viewc_r10m(
        val_full["src"], val_full["dst"], val_full["t_first"], val_full["rel"], val_full["count"],
        node_types, val_uniq, va_ew, num_rels=cp1.NUM_RELS_R10M, zstd=vc_zstd,
    )
    vc_fus = esc.s7b5.FastStratifiedLeftCDFFusion().fit(
        vb_s_attr_all[val_uniq], vc_sknn.score(Z_va_cau, node_types[val_uniq]), node_types[val_uniq]
    )
    del Z_va_cau

    # 2. Full-VAL POT + 2-fold balanced diurnal VAL OOF (identical thresholds thr_c, tau_c as Base-C!)
    x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], gamma_real)
    cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
    m_full = b_mod._fit_pot_params_explicit_r2c(cal_full, x_val, g_val_full, val_hours, node_gamma_use=gamma_real, lower=None)
    tw_deploy = float(m_full["weak"])
    lower_val = float(cal_full.sigma_tail_)
    del x_val

    oof_obj = b_mod.r2c.OOF(len(val_uniq), dtype=np.float64)
    oof_extra = {
        "co_c": np.zeros(len(val_uniq), dtype=np.float64),
        "co_n": np.zeros(len(val_uniq), dtype=np.float64),
        "si": np.zeros(len(val_uniq), dtype=np.float64),
    }
    cal_aux = b_mod.r2c.Cal()
    for fi in range(2):
        f_fit = folds2[fi]
        f_ev = folds2[1 - fi]
        x_fit = tf.familiarity_edge_score(va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], gamma_real)
        c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
        m_f = b_mod._fit_pot_params_explicit_r2c(c_f, x_fit, g_f2[fi], f_fit["hours"], node_gamma_use=gamma_real, lower=lower_val)
        del x_fit
        b_mod.run_stream_r2c(
            ev_stream=f_ev["split"], raw_edge_scores=va_scores[f_ev["lt"]],
            ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f, collect_null_only=True,
            segment_fn=lambda _w: (fi, 0), oof_obj=oof_obj, cal_aux=cal_aux, oof_extra=oof_extra,
        )
    thr_c, _, tau_c = oof_obj.finish()
    oof_audit = {
        "comb": int(np.sum(oof_obj.c > thr_c)),
        "co": int(np.sum(oof_extra["co_c"] > thr_c)),
        "si": int(np.sum(oof_extra["si"] > tau_c)),
    }
    del oof_obj, oof_extra, cal_aux

    # 3. Single-pass TEST replay with causal View-C passive-entity kNN veto (`u >= 0.99`)
    tick_ns = cp1.WINDOW_NS_15M
    src_all = np.asarray(test_ev["src"], dtype=np.int32)
    tf_all = np.asarray(test_ev["t_first"], dtype=np.int64)
    if src_all.size > 1 and np.any(tf_all[1:] < tf_all[:-1]):
        ord_e = np.argsort(tf_all, kind="mergesort")
        ev_s = esc._slice_events(test_ev, ord_e)
        sc_s = np.asarray(te_scores[ord_e], dtype=np.float32)
    else:
        ev_s = test_ev
        sc_s = np.asarray(te_scores, dtype=np.float32)

    src_s = np.asarray(ev_s["src"], dtype=np.int32)
    dst_s = np.asarray(ev_s["dst"], dtype=np.int32)
    tf_s = np.asarray(ev_s["t_first"], dtype=np.int64)
    tl_s = np.asarray(ev_s["t_last"], dtype=np.int64)
    cnt_s = np.asarray(ev_s["count"], dtype=np.int32)
    rel_s = np.asarray(ev_s["rel"], dtype=np.int8)
    ewin_s = (tf_s // tick_ns).astype(np.int64)
    t_test_end = int(tl_s.max()) if tl_s.size else 0

    w_change = np.flatnonzero(ewin_s[1:] != ewin_s[:-1]) + 1
    w_starts = np.r_[0, w_change]
    w_ends = np.r_[w_change, src_s.size]
    uniq_wins = ewin_s[w_starts]

    x_all = tf.familiarity_edge_score(sc_s, src_s, dst_s, gamma_real)
    qp_all = cal_full.transform(x_all)
    deg_causal = np.zeros(num_nodes, dtype=np.int32)
    max_tl_causal = np.full(num_nodes, np.iinfo(np.int64).min, dtype=np.int64)
    max_co_c = np.zeros(num_nodes, dtype=np.float64)
    max_si_all = np.zeros(num_nodes, dtype=np.float64)
    corrob_seen: set[int] = set()
    book_v1: dict[int, int] = {}
    emitted_detail: dict[int, dict[str, Any]] = {}

    vc_streamer = cp1.CausalViewCStreamerR10M(num_nodes, node_types, zstd=vc_zstd, num_rels=cp1.NUM_RELS_R10M)
    hz_ptr = 0
    try:
        for wi in range(len(uniq_wins)):
            w_cur = int(uniq_wins[wi])
            window_end_ns = (w_cur + 1) * tick_ns
            s0, e0 = int(w_starts[wi]), int(w_ends[wi])
            w_src, w_dst, w_tl, w_cnt, w_rel = src_s[s0:e0], dst_s[s0:e0], tl_s[s0:e0], cnt_s[s0:e0], rel_s[s0:e0]
            qp_w = qp_all[s0:e0]

            np.maximum.at(max_tl_causal, w_src, w_tl)
            np.maximum.at(max_tl_causal, w_dst, w_tl)
            vc_streamer.ingest_window(w_src, w_dst, w_cnt, w_rel, deg_causal_out=deg_causal)

            ws_s = gamma_real[w_src].astype(np.float64) * qp_w
            ws_d = gamma_real[w_dst].astype(np.float64) * qp_w
            np.maximum.at(max_si_all, w_src, ws_s)
            np.maximum.at(max_si_all, w_dst, ws_d)

            while hz_ptr < wi and int(uniq_wins[hz_ptr]) < w_cur - 1:
                hz_ptr += 1
            hz_start, hz_end = int(w_starts[hz_ptr]), e0
            has_weak = bool(np.any(qp_w >= tw_deploy))
            max_sub_si = -1.0
            if not has_weak:
                ms = node_types[w_src] == 0
                md = node_types[w_dst] == 0
                if np.any(ms): max_sub_si = max(max_sub_si, float(ws_s[ms].max()))
                if np.any(md): max_sub_si = max(max_sub_si, float(ws_d[md].max()))
            if not (has_weak or max_sub_si > tau_c):
                continue

            ev_hz = esc._slice_events(ev_s, np.arange(hz_start, hz_end, dtype=np.int64))
            qp_hz = qp_all[hz_start:hz_end]
            hz_uniq = np.unique(np.concatenate([ev_hz["src"], ev_hz["dst"]])).astype(np.int32)
            hz_nt = node_types[hz_uniq]
            hz_sub_m = hz_nt == 0
            hz_pass_m = ~hz_sub_m
            hz_hours = max(0.25, float(int(ev_hz["t_last"].max()) - int(ev_hz["t_first"].min())) / 3.6e12)

            g_hz = be.IntervalTemporalGraph(
                ev_hz, num_nodes, node_types, node_tpl_id, node_role_id, node_cat_id,
                gamma_real, node_train_tpl_count, deg_causal,
                use_interval=True, hub_mode="adaptive_passive",
                hub_deg_passive=hub_deg_passive, hub_deg_subject=hub_deg_subject, top_k_subject_fanout=16,
            )
            res_m = b_mod.eval_split_m1b_and_attr_r2c(
                g_hz, hz_uniq, qp_hz,
                float(m_full["weak"]), float(m_full["strong"]), float(m_full["pair"]),
                hz_hours, un, gamma_real=gamma_real,
            )
            co_c = res_m["co_c"]
            si_hz = res_m["single_attr"]
            np.maximum.at(max_co_c, hz_uniq, co_c)
            np.maximum.at(max_si_all, hz_uniq, si_hz)
            pos_nz = np.flatnonzero(co_c > 0.0)
            if pos_nz.size:
                corrob_seen.update(hz_uniq[pos_nz].tolist())

            t1_pre = (co_c > thr_c) & (co_c > 0.0)
            t2_hz = (~t1_pre) & hz_sub_m & (~node_seen[hz_uniq]) & (si_hz > tau_c) & (si_hz > 0.0)

            veto_hz = np.ones(hz_uniq.size, dtype=np.bool_)
            pass_pos = [p for p in np.flatnonzero(t1_pre & hz_pass_m).tolist() if int(hz_uniq[p]) not in emitted_detail]
            if pass_pos:
                q_nids = np.asarray([int(hz_uniq[p]) for p in pass_pos], dtype=np.int32)
                Z_q = vc_streamer.materialize(q_nids)
                nt_q = node_types[q_nids]
                s_str_q = vc_sknn.score(Z_q, nt_q)
                s_attr_q = vb_s_attr_all[q_nids]
                _, _, u_q = vc_fus.transform_u(s_attr_q, s_str_q, nt_q)
                for p, uv in zip(pass_pos, u_q.tolist()):
                    veto_hz[p] = float(uv) >= 0.99

            t1_hz = t1_pre & veto_hz
            al_hz = t1_hz | t2_hz
            for pos in np.flatnonzero(al_hz).tolist():
                nid = int(hz_uniq[pos])
                if nid in emitted_detail:
                    continue
                tier_v = 1 if bool(t1_hz[pos]) else 2
                aq_score = (1000.0 + float(co_c[pos]) / max(thr_c, 1e-6)) if tier_v == 1 else (500.0 + float(si_hz[pos]) / max(tau_c, 1e-6))
                emitted_detail[nid] = {
                    "nid": nid, "uuid": un[nid].decode("ascii"),
                    "emit_win": w_cur, "tier": tier_v,
                    "score": float(co_c[pos] if tier_v == 1 else si_hz[pos]),
                    "aq_score": float(aq_score), "co": float(co_c[pos]), "si": float(si_hz[pos]),
                    "emit_time_ns": int(window_end_ns),
                }
                book_v1[nid] = int(window_end_ns)
    finally:
        vc_streamer.close()

    manifest = cp1.read_json(cp1.STAGE7_MANIFEST)
    truth = ev9.load_dataset_truth(ds, manifest)
    m_v1, eval_map = b_mod._evaluate_r2c_config(
        ds=ds, seed=seed, cfg_name="C", cfg_book=book_v1,
        base_name="C", aux_branch="none",
        emitted_detail_base=emitted_detail, aux_emit_detail_branch=None,
        c_eval_map={}, thr=thr_c, tau=tau_c, tw=tw_deploy,
        aux_thr=None, aux_oof_count=None, oof_audit=oof_audit,
        max_co_arr=max_co_c, max_si_arr=max_si_all,
        n_cand_corrob=len(corrob_seen),
        test_uniq=test_uniq, un=un, node_types=node_types, truth=truth,
    )
    m_v1["config"] = "C + V1"
    m_v1["alerts"] = eval_map
    m_v1["tiers"] = {x["uuid"]: x["tier"] for x in emitted_detail.values()}
    return m_v1


def run_backend_mode(ds: str, seeds: list[int], variants: list[str], *, force: bool = False) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(REPO_V2)
    sys.path.insert(0, str(R3_V2_DIR))
    import back as b_mod

    ds_u = ds.upper()
    todo = [
        (v, sd) for sd in seeds for v in variants
        if force or not _state_path(v, ds_u, sd).exists()
    ]
    if not todo:
        print(f"[CORE-BACK {ds_u}] All requested variants/seeds complete, skipping.", flush=True)
        return

    t0 = perf_counter()
    ctx = b_mod.load_dataset_context(ds_u)
    for v, sd in todo:
        t1 = perf_counter()
        print(f"[CORE-BACK {ds_u} S{sd}] Running variant={v!r}...", flush=True)
        if v == "V1":
            m = run_c_plus_v1_cell(b_mod, ctx, sd)
        else:
            b_mod.variant = v
            b_mod.score_dir = None
            m = b_mod._run_one_cell(ctx, sd, {}, force=True)

        # Verify 0-diff parity on C vs results_ch3 (if available)
        if v == "C":
            ch3_c = BATCH_ROOT / f"results_ch3/{ds_u}_s{sd}/C_s{sd}.json"
            if ch3_c.exists():
                ref = json.loads(ch3_c.read_text(encoding="utf-8"))
                assert m["alerts_sha256"] == ref["alerts_sha256"], f"C parity mismatch {ds_u} S{sd}!"
                assert int(m["TP"]) == int(ref["TP"]) and int(m["FP"]) == int(ref["FP"])
                print(f"  [PARITY PASS] core-back C == results_ch3 C ({ds_u} S{sd}, sha={m['alerts_sha256'][:12]})", flush=True)

        _atomic_write_json(_state_path(v, ds_u, sd), m)
        print(
            f"[CORE-BACK {ds_u} S{sd}] SAVED {v:12s} | TP={m['TP']} FP={m['FP']} "
            f"F1={m['F1']} MCC={m['MCC']} ({perf_counter()-t1:.1f}s)",
            flush=True,
        )
        gc.collect()
    print(f"[CORE-BACK {ds_u}] DONE {len(todo)} cells in {perf_counter()-t0:.1f}s", flush=True)


def run_front_train_mode(ds: str, seeds: list[int], variants: list[str], gpu: str, *, force: bool = False) -> None:
    """Pure GPU phase: trains/exports frontend ablation scores ONLY (never imports CPU backend)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.chdir(REPO_V2)
    sys.path.insert(0, str(R3_V2_DIR))
    import front as f_mod

    ds_u = ds.upper()
    todo = [
        (v, sd) for sd in seeds for v in variants
        if force or (not _state_path(v, ds_u, sd).exists() and not (
            (WEIGHTS_DIR / f"{v}_{ds_u}_{sd}/val_S2_mean.npy").exists()
            and (WEIGHTS_DIR / f"{v}_{ds_u}_{sd}/test_S2_mean.npy").exists()
        ))
    ]
    if not todo:
        print(f"[FRONT-TRAIN {ds_u}] All requested variants/seeds already exported/complete.", flush=True)
        return

    t0 = perf_counter()
    for v, sd in todo:
        t1 = perf_counter()
        wdir = WEIGHTS_DIR / f"{v}_{ds_u}_{sd}"
        print(f"[FRONT-TRAIN {ds_u} S{sd} GPU={gpu}] Training/exporting {v}...", flush=True)
        f_mod.variant = v
        f_mod.train_and_export_cell(ds_u, sd, force=True, out_dir_override=wdir)
        f_mod.torch.cuda.empty_cache()
        gc.collect()
        print(f"[FRONT-TRAIN {ds_u} S{sd}] EXPORTED {v:4s} ({perf_counter()-t1:.1f}s)", flush=True)
    print(f"[FRONT-TRAIN {ds_u}] DONE {len(todo)} cells in {perf_counter()-t0:.1f}s", flush=True)


def run_front_eval_mode(ds: str, seeds: list[int], variants: list[str], *, force: bool = False) -> None:
    """Pure CPU phase: evaluates exported frontend ablation scores through frozen Base-C backend."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(REPO_V2)
    sys.path.insert(0, str(R3_V2_DIR))
    import back as b_mod

    ds_u = ds.upper()
    todo = [
        (v, sd) for sd in seeds for v in variants
        if force or not _state_path(v, ds_u, sd).exists()
    ]
    if not todo:
        print(f"[FRONT-EVAL {ds_u}] All requested variants/seeds complete, skipping.", flush=True)
        return

    t0 = perf_counter()
    ctx = b_mod.load_dataset_context(ds_u)
    for v, sd in todo:
        t1 = perf_counter()
        wdir = WEIGHTS_DIR / f"{v}_{ds_u}_{sd}"
        assert (wdir / "val_S2_mean.npy").exists() and (wdir / "test_S2_mean.npy").exists(), f"Missing exported scores in {wdir}"
        b_mod.variant = v
        b_mod.score_dir = wdir
        m = b_mod._run_one_cell(ctx, sd, {}, force=True)
        _atomic_write_json(_state_path(v, ds_u, sd), m)
        for npy_f in wdir.glob("*_S2_mean.npy"):
            npy_f.unlink()
        gc.collect()
        print(
            f"[FRONT-EVAL {ds_u} S{sd}] SAVED {v:4s} | TP={m['TP']} FP={m['FP']} "
            f"F1={m['F1']} MCC={m['MCC']} ({perf_counter()-t1:.1f}s)",
            flush=True,
        )
    print(f"[FRONT-EVAL {ds_u}] DONE {len(todo)} cells in {perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("backend", "front_train", "front_eval"), required=True)
    ap.add_argument("--dataset", required=True, choices=("CLEARSCOPE_E3", "CLEARSCOPE_E5"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--variants", default="")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.mode == "backend":
        variants = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants.strip() else (BACKEND_R3_VARIANTS + ["V1"])
        run_backend_mode(args.dataset, seeds, variants, force=args.force)
    elif args.mode == "front_train":
        variants = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants.strip() else FRONTEND_VARIANTS
        run_front_train_mode(args.dataset, seeds, variants, args.gpu, force=args.force)
    else:
        variants = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants.strip() else FRONTEND_VARIANTS
        run_front_eval_mode(args.dataset, seeds, variants, force=args.force)


if __name__ == "__main__":
    main()
