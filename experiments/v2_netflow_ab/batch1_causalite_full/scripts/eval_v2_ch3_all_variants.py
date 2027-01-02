#!/usr/bin/env python3
"""Complete V2 Ch3 + P1 Evaluation across ALL 20 methods + diagnostics for (dataset, seeds).

For each (dataset, seed):
  - Part A (GPY, pure CPU): runs Base-C (`C`), `C_trans`, `C_res_base_T`, `C_res_sh_T`, `C_res_sh_F`,
    `C_res_rank_T`, `C_res_rank_F`, and `C_oracle` strictly on V2 data with full V2 VAL OOF POT calibration.
  - Part B (PY, pure CPU): runs exact `j_traj` closed-window active confirmation (k_h=16 & k_h=8).
  - Part C (GPY, pure CPU): builds ALL 16 `ch3_ablation.csv` methods (`C`, `S`, `U`, `00`, `01`, `10_sh`,
    `10_sh_F`, `10_rank`, `11_sh`, `11_sh_F`, `11_rank`, `11_k8`, `11_sh+P_max`, `11_sh+P_q999`,
    `11_sh+P_max+J_act`, `11_sh+P_q999+J_act`) PLUS all 4 extra `p1_ablation.csv` methods
    (`S_sh`, `C_u_J_act_k8`, `S_u_J_act_k8`, `S_sh_u_J2_k8`), plus Module P 1-hop recall and
    exact online/fixed-BG ADP + scenario first-hit diagnostics!
  - Seed 0 Hard Parity Gate: asserts 0-diff parity (`alerts_sha256`, `TP`, `FP`, `MCC`, `ADP_Q0`, `ADP_FixedBG`)
    against the previously verified `results_v2/CLEARSCOPE_{E3,E5}_s0/summary_11k8_s0.json`!

Supports checkpoint resume per (dataset, seed).
"""
from __future__ import annotations

import os, sys
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

AB_ROOT = Path(__file__).resolve().parents[4] / Path("experiments/v2_netflow_ab")
REPO_V2 = Path(__file__).resolve().parents[4]
BATCH_ROOT = AB_ROOT / "batch1_causalite_full"
DATA_V2 = Path(os.getenv("CAUSALITE_DATA", BATCH_ROOT / "data_v2"))
RES_CH3 = BATCH_ROOT / "results_ch3"
OLD_RES0 = AB_ROOT / "results_v2"
GPY = os.environ.get("GPY", sys.executable)
PY = os.environ.get("AUDIT_PY", sys.executable)


def _setup_sys_path() -> None:
    os.chdir(REPO_V2)
    os.environ["CAUSALITE_DATA"] = str(DATA_V2)
    for p in (
        str(REPO_V2),
        str(REPO_V2 / "src"),
        str(REPO_V2 / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
        str(REPO_V2 / "experiments/stage9g"),
        str(REPO_V2 / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_inv_v2"),
        str(REPO_V2 / "experiments/paper2_recon/stage3c_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/stage4_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_clear_trans_run"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_21"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22b"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_23"),
        str(AB_ROOT / "scripts"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if indent is None:
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    else:
        tmp.write_text(json.dumps(payload, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def _norm_u(u: Any) -> str:
    return (u.decode("ascii") if isinstance(u, (bytes, bytearray)) else str(u)).strip().upper()


def _part_a_done(out_dir: Path, sd: int) -> bool:
    req = [
        f"C_s{sd}.json", f"C_trans_s{sd}.json", f"C_res_base_T_s{sd}.json",
        f"C_res_sh_T_s{sd}.json", f"C_res_sh_F_s{sd}.json",
        f"C_res_rank_T_s{sd}.json", f"C_res_rank_F_s{sd}.json",
        f"C_oracle_s{sd}.json", f"pot_val_diag_s{sd}.json", f"C_scores_s{sd}.npz",
    ]
    return all((out_dir / f).exists() for f in req)


def _part_c_done(out_dir: Path, sd: int) -> bool:
    req = [f"all20_summary_s{sd}.json", f"11_k8_alerts_s{sd}.json", f"11_k8_nodes_s{sd}.npz"]
    return all((out_dir / f).exists() for f in req)


def run_part_a_and_c_for_dataset(ds: str, seeds: list[int], *, force: bool = False) -> None:
    """Orchestrate Part A -> Part B (PY subproc) -> Part C, loading heavy ds_ctx ONCE per dataset."""
    _setup_sys_path()
    import numpy as np
    import ch3_trans_backend as ch3b
    import paper2.backend_v2 as tf
    import stage9b_eval_and_adp as ev9
    import v23_ch3_modules as v23m
    from ch3_union_adp_v22 import compute_online_queue_adp_exact, eval_adp_fixed_bg_inplace
    from eval_v2_ch3_part1 import _run_branch_with_full_diag

    ds_u = ds.upper()
    need_any = [sd for sd in seeds if force or not _part_c_done(RES_CH3 / f"{ds_u}_s{sd}", sd)]
    if not need_any:
        print(f"[CH3-ALL20 {ds_u}] All seeds {seeds} already complete, skipping.", flush=True)
        return

    t_ds0 = perf_counter()
    ds_ctx = ch3b.load_backend_ds_context(ds_u)
    bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    node_types = bundle["node_types"]
    gamma_real = bundle["node_gamma"]
    val_full = bundle["val_full"]
    test_ev = bundle["test"]
    va_rel = np.asarray(val_full["rel"], dtype=np.int8)
    te_rel = np.asarray(test_ev["rel"], dtype=np.int8)
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0

    manifest = json.loads(ch3b.STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)
    eval_u = truth["eval_uuids"]
    gt_u = truth["gt_uuids"]
    scen_u = truth["scen_uuids"]
    u2p = truth["uuid_to_pos"]

    # Node type map for eval_u
    p1_cdir = ch3b.P1_CACHE_ROOT / ds_u
    with np.load(p1_cdir / "active_vt_uuids.npz") as au:
        nids_vt = au["nids"]
        uuids_vt = au["uuids"]
    uuid_to_nt: dict[str, int] = {}
    for nid, ub in zip(nids_vt.tolist(), uuids_vt.tolist()):
        u = ub.decode("ascii").strip().upper()
        if u in eval_u:
            uuid_to_nt[u] = int(node_types[nid])
    NT_NAME = {0: "subject", 1: "file", 2: "netflow"}

    env_py = dict(os.environ)
    env_py["CAUSALITE_DATA"] = str(DATA_V2)
    env_py["CUDA_VISIBLE_DEVICES"] = ""
    env_py["PYTHONDONTWRITEBYTECODE"] = "1"
    env_py["TC_THREADS"] = "4"
    env_py["PYTHONPATH"] = ":".join([
        str(REPO_V2),
        str(REPO_V2 / "src"),
        str(REPO_V2 / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts"),
        str(REPO_V2 / "experiments/stage9g"),
        str(REPO_V2 / "experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1/scripts"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_inv_v2"),
        str(REPO_V2 / "experiments/paper2_recon/stage3c_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/stage4_tc6"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_clear_trans_run"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_21"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_22b"),
        str(REPO_V2 / "experiments/paper2_recon/thesis_trans_23"),
    ])

    for sd in need_any:
        ts0 = perf_counter()
        out_dir = RES_CH3 / f"{ds_u}_s{sd}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [CH3-ALL20 {ds_u} S{sd}] START ===", flush=True)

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

        # Compute leak-free 5-block OOF VAL & full-VAL TEST residuals (base, sh, rank)
        va_res, te_res, fold_stats = v23m.compute_val_test_residuals_and_fold_stats(
            ds_u, sd, va_s0, va_c, va_rel, va_m, te_s0, te_c, te_rel, te_m
        )

        # ---------------- PART A ----------------
        if force or not _part_a_done(out_dir, sd):
            # 1. Base-C (C)
            rec_c, diag_c, vec_c = _run_branch_with_full_diag(
                ch3b, tf, ev9, ds_ctx, sd, va_s0, te_s0, "C", truth
            )
            # C-Oracle-Thr record (exact match with back.py / oracle_cells.csv)
            y_gt = np.asarray(truth["gt_mask"])
            al_full_c = vec_c["aligned_full"]
            rk_c = ev9.rank_report(al_full_c, y_gt)
            n_o = int(rk_c["oracle_alerts"])
            tp_o = int(y_gt[np.argsort(al_full_c, kind="stable")[::-1][:n_o]].sum()) if n_o > 0 else 0
            fp_o = n_o - tp_o
            p_o = tp_o / max(1, n_o)
            r_o = tp_o / max(1, int(y_gt.sum()))
            c_oracle_rec = {
                "dataset": ds_u, "seed": sd, "TP": tp_o, "FP": fp_o,
                "Precision": p_o, "Recall": r_o, "MCC": float(rec_c["oracle_mcc"]),
                "config": "C-Oracle-Thr",
                "Capture": (float(rec_c["MCC"]) / float(rec_c["oracle_mcc"])) if rec_c["oracle_mcc"] else "NA",
                "n_gt_active": int(truth["n_gt_active"]),
            }

            # 2. C_trans (T)
            rec_t, diag_t, _ = _run_branch_with_full_diag(
                ch3b, tf, ev9, ds_ctx, sd, va_tr, te_tr, "C_trans", truth
            )

            # 3. C_res_base_T (B = unshrunk residual 0.5*d_base, recalibrated T)
            rec_b, diag_b, _ = _run_branch_with_full_diag(
                ch3b, tf, ev9, ds_ctx, sd, va_res["base"], te_res["base"], "C_res_base_T", truth
            )
            b_alerts = {_norm_u(u): int(ts) for u, ts in rec_b["alerts"].items() if _norm_u(u) in eval_u}
            b_set = set(b_alerts)

            # Fit B full-VAL POT for Fixed-VAL F replays (exact mirror of v23_ch3_modules.py)
            x_va_b = tf.familiarity_edge_score(va_res["base"], val_full["src"], val_full["dst"], gamma_real)
            cal_b = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_va_b)
            m_b = ch3b._fit_pot_params(cal_b, x_va_b, ds_ctx["g_val_full"], float(bundle["val_hours"]), node_gamma_use=gamma_real, lower=None)
            del x_va_b
            thr_b, tau_b = float(rec_b["thr"]), float(rec_b["tau"])

            # 4. C_res_sh_T & C_res_sh_F
            rec_sh_t, diag_sh_t, _ = _run_branch_with_full_diag(
                ch3b, tf, ev9, ds_ctx, sd, va_res["sh"], te_res["sh"], "C_res_sh_T", truth
            )
            out_sh_f = ch3b._run_stream_c(
                ev_stream=test_ev, raw_edge_scores=te_res["sh"],
                ds_ctx=ds_ctx, cal_pot=cal_b, m_pot=m_b,
                collect_null_only=False, thresholds_main=(thr_b, tau_b),
                t_test_end_ns=t_test_end,
            )
            sh_f_raw_a, sh_f_raw_c = v23m._extract_stream_alerts_in_eval(out_sh_f, un, eval_u)
            sh_f_a = {u: max(t, b_alerts[u]) for u, t in sh_f_raw_a.items() if u in b_set}
            sh_f_c = {u: sh_f_raw_c[u] for u in sh_f_a}
            rec_sh_f = {
                "config": "C_res_sh_F", "dataset": ds_u, "seed": sd,
                "alerts": sh_f_a, "alert_conf": sh_f_c,
                "thr": thr_b, "tau": tau_b,
                "metrics": v23m._eval_binary_metrics(sh_f_a, truth),
            }

            # 5. C_res_rank_T & C_res_rank_F
            rec_rk_t, diag_rk_t, _ = _run_branch_with_full_diag(
                ch3b, tf, ev9, ds_ctx, sd, va_res["rank"], te_res["rank"], "C_res_rank_T", truth
            )
            out_rk_f = ch3b._run_stream_c(
                ev_stream=test_ev, raw_edge_scores=te_res["rank"],
                ds_ctx=ds_ctx, cal_pot=cal_b, m_pot=m_b,
                collect_null_only=False, thresholds_main=(thr_b, tau_b),
                t_test_end_ns=t_test_end,
            )
            rk_f_raw_a, rk_f_raw_c = v23m._extract_stream_alerts_in_eval(out_rk_f, un, eval_u)
            rk_f_a = {u: max(t, b_alerts[u]) for u, t in rk_f_raw_a.items() if u in b_set}
            rk_f_c = {u: rk_f_raw_c[u] for u in rk_f_a}
            rec_rk_f = {
                "config": "C_res_rank_F", "dataset": ds_u, "seed": sd,
                "alerts": rk_f_a, "alert_conf": rk_f_c,
                "thr": thr_b, "tau": tau_b,
                "metrics": v23m._eval_binary_metrics(rk_f_a, truth),
            }

            # Save Part A outputs
            _atomic_write_json(out_dir / f"C_s{sd}.json", rec_c)
            _atomic_write_json(out_dir / f"C_trans_s{sd}.json", rec_t)
            _atomic_write_json(out_dir / f"C_res_base_T_s{sd}.json", rec_b)
            _atomic_write_json(out_dir / f"C_res_sh_T_s{sd}.json", rec_sh_t)
            _atomic_write_json(out_dir / f"C_res_sh_F_s{sd}.json", rec_sh_f)
            _atomic_write_json(out_dir / f"C_res_rank_T_s{sd}.json", rec_rk_t)
            _atomic_write_json(out_dir / f"C_res_rank_F_s{sd}.json", rec_rk_f)
            _atomic_write_json(out_dir / f"C_oracle_s{sd}.json", c_oracle_rec)
            _atomic_write_json(out_dir / f"pot_val_diag_s{sd}.json", {
                "dataset": ds_u, "seed": sd,
                "C": diag_c, "C_trans": diag_t, "C_res_base_T": diag_b,
                "C_res_sh_T": diag_sh_t, "C_res_rank_T": diag_rk_t,
                "residual_fold_stats": fold_stats,
            })
            np.savez_compressed(out_dir / f"C_scores_s{sd}.npz", **vec_c)

            # Seed 0 hard parity check against verified results_v2!
            if sd == 0:
                for fn in ("C_s0.json", "C_trans_s0.json", "C_res_sh_T_s0.json"):
                    old_j = json.loads((OLD_RES0 / f"{ds_u}_s0" / fn).read_text(encoding="utf-8"))
                    new_j = json.loads((out_dir / fn).read_text(encoding="utf-8"))
                    assert old_j["alerts_sha256"] == new_j["alerts_sha256"], f"Seed0 parity fail {ds_u} {fn} sha"
                    assert old_j["TP"] == new_j["TP"] and old_j["FP"] == new_j["FP"], f"Seed0 parity fail {ds_u} {fn} TP/FP"
                    assert abs(float(old_j["thr"]) - float(new_j["thr"])) < 1e-9, f"Seed0 parity fail {ds_u} {fn} thr"
                    assert abs(float(old_j["tau"]) - float(new_j["tau"])) < 1e-9, f"Seed0 parity fail {ds_u} {fn} tau"
                print(f"  [PARITY PASS] {ds_u} S0 Part A matches verified results_v2 with 0 diff!", flush=True)
        else:
            rec_c = json.loads((out_dir / f"C_s{sd}.json").read_text(encoding="utf-8"))
            rec_t = json.loads((out_dir / f"C_trans_s{sd}.json").read_text(encoding="utf-8"))
            rec_b = json.loads((out_dir / f"C_res_base_T_s{sd}.json").read_text(encoding="utf-8"))
            rec_sh_t = json.loads((out_dir / f"C_res_sh_T_s{sd}.json").read_text(encoding="utf-8"))
            rec_sh_f = json.loads((out_dir / f"C_res_sh_F_s{sd}.json").read_text(encoding="utf-8"))
            rec_rk_t = json.loads((out_dir / f"C_res_rank_T_s{sd}.json").read_text(encoding="utf-8"))
            rec_rk_f = json.loads((out_dir / f"C_res_rank_F_s{sd}.json").read_text(encoding="utf-8"))

        # ---------------- PART B (j_traj via PY subprocess) ----------------
        jt_p = out_dir / f"j_traj_s{sd}.json"
        if force or not jt_p.exists():
            cmd_b = [
                PY, "-u", str(AB_ROOT / "scripts/eval_v2_jtraj_part2.py"),
                "--dataset", ds_u, "--seed", str(sd), "--out-dir", str(out_dir),
            ]
            subprocess.run(cmd_b, cwd=str(REPO_V2), env=env_py, check=True)
        j_traj = json.loads(jt_p.read_text(encoding="utf-8"))

        # ---------------- PART C (All 20 methods + Module P) ----------------
        with np.load(out_dir / f"C_scores_s{sd}.npz") as zc:
            aligned_bg = np.ascontiguousarray(zc["aligned_bg"], dtype=np.float64)
            base_offset = float(zc["base_offset"][0])

        c_a = {_norm_u(u): int(t) for u, t in rec_c["alerts"].items() if _norm_u(u) in eval_u}
        c_c = {_norm_u(u): float(v) for u, v in rec_c["alert_conf"].items() if _norm_u(u) in eval_u}
        t_c = {_norm_u(u): float(v) for u, v in rec_t["alert_conf"].items() if _norm_u(u) in eval_u}

        def _s_union(res_rec: dict[str, Any], tag: str):
            ra = {_norm_u(u): int(t) for u, t in res_rec["alerts"].items() if _norm_u(u) in eval_u}
            rc = {_norm_u(u): float(v) for u, v in res_rec["alert_conf"].items() if _norm_u(u) in eval_u}
            sa, sc, _ = v23m._merge_first_emit(c_a, c_c, {u: "C" for u in c_a}, ra, rc, {u: tag for u in ra})
            assert set(c_a).issubset(set(sa))
            return sa, sc

        s_variants = {
            "base": _s_union(rec_b, "C_res_base_T"),
            "sh": _s_union(rec_sh_t, "C_res_sh_T"),
            "sh_F": _s_union(rec_sh_f, "C_res_sh_F"),
            "rank": _s_union(rec_rk_t, "C_res_rank_T"),
            "rank_F": _s_union(rec_rk_f, "C_res_rank_F"),
        }
        assert set(s_variants["sh_F"][0]).issubset(set(s_variants["base"][0]))
        assert set(s_variants["rank_F"][0]).issubset(set(s_variants["base"][0]))

        ents16 = j_traj["k16"]["entities"]
        ents8 = j_traj["k8"]["entities"]

        j1_a = {u: int(v["j1_emit_ns"]) for u, v in ents16.items() if u in eval_u}
        j1_c = {u: float(t_c[u]) for u in j1_a}
        j2_a = {u: int(v["j2_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j2_emit_ns"] is not None}
        j2_c = {u: float(t_c[u]) for u in j2_a}
        jact16_a = {u: int(v["j_act_emit_ns"]) for u, v in ents16.items() if u in eval_u and v["j_act_emit_ns"] is not None}
        jact16_c = {u: float(t_c[u]) for u in jact16_a}
        j2_k8_a = {u: int(v["j2_emit_ns"]) for u, v in ents8.items() if u in eval_u and v["j2_emit_ns"] is not None}
        j2_k8_c = {u: float(t_c[u]) for u in j2_k8_a}
        jact8_a = {u: int(v["j_act_emit_ns"]) for u, v in ents8.items() if u in eval_u and v["j_act_emit_ns"] is not None}
        jact8_c = {u: float(t_c[u]) for u in jact8_a}

        def _combine(sa: dict[str, int], sc: dict[str, float], ja: dict[str, int], jc: dict[str, float], j_lbl: str):
            u_a, u_c, u_src = v23m._merge_first_emit(
                sa, sc, {u: ("C_and_S" if u in c_a else "S_minus_C") for u in sa},
                ja, jc, {u: j_lbl for u in ja},
            )
            st_map = {u: (0 if u in c_a else (1 if u in sa else 2)) for u in u_a}
            return u_a, u_c, u_src, st_map

        row_specs: dict[str, tuple[dict[str, int], dict[str, float], dict[str, str], dict[str, int]]] = {
            "C": (c_a, c_c, {u: "C" for u in c_a}, {u: 0 for u in c_a}),
            "S": (s_variants["base"][0], s_variants["base"][1], {u: ("C" if u in c_a else "S_minus_C") for u in s_variants["base"][0]}, {u: (0 if u in c_a else 1) for u in s_variants["base"][0]}),
            "U": _combine(*s_variants["base"], j1_a, j1_c, "J_online"),
            "00": _combine(*s_variants["base"], j2_a, j2_c, "J2"),
            "01": _combine(*s_variants["base"], jact16_a, jact16_c, "J_act"),
            "10_sh": _combine(*s_variants["sh"], j2_a, j2_c, "J2"),
            "10_sh_F": _combine(*s_variants["sh_F"], j2_a, j2_c, "J2"),
            "10_rank": _combine(*s_variants["rank"], j2_a, j2_c, "J2"),
            "11_sh": _combine(*s_variants["sh"], jact16_a, jact16_c, "J_act"),
            "11_sh_F": _combine(*s_variants["sh_F"], jact16_a, jact16_c, "J_act"),
            "11_rank": _combine(*s_variants["rank"], jact16_a, jact16_c, "J_act"),
            "11_k8": _combine(*s_variants["sh"], jact8_a, jact8_c, "J_act_k8"),
            # Extra 4 p1_ablation.csv methods:
            "S_sh": (s_variants["sh"][0], s_variants["sh"][1], {u: ("C_and_S" if u in c_a else "S_minus_C") for u in s_variants["sh"][0]}, {u: (0 if u in c_a else 1) for u in s_variants["sh"][0]}),
            "C_u_J_act_k8": _combine(c_a, c_c, jact8_a, jact8_c, "J_act_k8"),
            "S_u_J_act_k8": _combine(*s_variants["base"], jact8_a, jact8_c, "J_act_k8"),
            "S_sh_u_J2_k8": _combine(*s_variants["sh"], j2_k8_a, j2_k8_c, "J2_k8"),
        }

        # Module P (1-hop recall on 11_sh, exact mirror of v23_ch3_modules.py)
        va_x_sh = tf.familiarity_edge_score(va_res["sh"], val_full["src"], val_full["dst"], gamma_real)
        te_x_sh = tf.familiarity_edge_score(te_res["sh"], test_ev["src"], test_ev["dst"], gamma_real)
        oof_sh_emit = v23m._run_stream_oof_alerted_subjects(
            ds_ctx, va_res["sh"], float(rec_sh_t["thr"]), float(rec_sh_t["tau"])
        )
        val_bg_ref, _, _ = v23m._build_val_p_reference(val_full, va_x_sh, node_types, oof_sh_emit)

        u11_a, u11_c, _, _ = row_specs["11_sh"]
        s_sh_a = s_variants["sh"][0]
        uuid_to_nid = v23m._lookup_nids_for_uuids(un, set(u11_a) | set(s_sh_a) | set(jact16_a))
        emitted_11sh_nid = {uuid_to_nid[u]: int(ts) for u, ts in u11_a.items() if u in uuid_to_nid}

        core_triggers = [
            (uuid_to_nid[u], u, int(t_s), "S_sh_core")
            for u, t_s in sorted(s_sh_a.items())
            if u in uuid_to_nid and int(node_types[uuid_to_nid[u]]) == 0
        ]
        jact_triggers = [
            (uuid_to_nid[u], u, int(t_j), "J_act_only")
            for u, t_j in sorted(jact16_a.items())
            if ((u not in s_sh_a) or (int(t_j) < int(s_sh_a[u])))
            and u in uuid_to_nid and int(node_types[uuid_to_nid[u]]) == 0
        ]
        cands_core = v23m._nominate_test_p_candidates(test_ev, te_x_sh, node_types, un, core_triggers, emitted_11sh_nid)
        cands_jact = v23m._nominate_test_p_candidates(test_ev, te_x_sh, node_types, un, jact_triggers, emitted_11sh_nid)
        all_cands_cell = cands_core + cands_jact
        for c in all_cands_cell:
            gk = (c["dir"], c["neighbor_type_id"])
            bg_arr = val_bg_ref[gk]
            c["pass_max"] = int(v23m.p_passes_threshold(c["score"], bg_arr, "max"))
            c["pass_q999"] = int(v23m.p_passes_threshold(c["score"], bg_arr, "q999"))
            c["thr_max"] = round(v23m.p_group_threshold(bg_arr, "max"), 6) if bg_arr.size else ""
            c["thr_q999"] = round(v23m.p_group_threshold(bg_arr, "q999"), 6) if bg_arr.size else ""
            c["in_eval"] = int(c["neighbor_uuid"] in eval_u)

        def _apply_p(cand_list: list[dict[str, Any]], mode: str):
            passed = [c for c in cand_list if c["in_eval"] and (c["pass_max"] if mode == "max" else c["pass_q999"])]
            by_nb: dict[str, dict[str, Any]] = {}
            for c in sorted(passed, key=lambda x: (int(x["t_dec_ns"]), -float(x["score"]), x["neighbor_uuid"], x["subj_uuid"])):
                nu = c["neighbor_uuid"]
                if nu not in by_nb:
                    by_nb[nu] = c
            p_add_t = {nu: int(c["t_dec_ns"]) for nu, c in by_nb.items()}
            p_add_c = {
                nu: 250.0 + float(c["score"]) / max(float(c["thr_max"] if mode == "max" else c["thr_q999"]), 1e-6)
                for nu, c in by_nb.items()
            }
            aug_a, aug_c, aug_src = v23m._merge_first_emit(
                u11_a, u11_c, {u: "11_sh" for u in u11_a},
                p_add_t, p_add_c, {u: f"P_{mode}" for u in p_add_t},
            )
            aug_st = {u: (0 if u in c_a else (1 if u in s_sh_a else (2 if u in u11_a else 3))) for u in aug_a}
            return aug_a, aug_c, aug_src, aug_st

        row_specs["11_sh+P_max"] = _apply_p(cands_core, "max")
        row_specs["11_sh+P_q999"] = _apply_p(cands_core, "q999")
        row_specs["11_sh+P_max+J_act"] = _apply_p(all_cands_cell, "max")
        row_specs["11_sh+P_q999+J_act"] = _apply_p(all_cands_cell, "q999")
        assert set(row_specs["11_sh+P_max"][0]).issubset(set(row_specs["11_sh+P_q999"][0]))
        assert set(row_specs["11_sh+P_max+J_act"][0]).issubset(set(row_specs["11_sh+P_q999+J_act"][0]))
        del va_x_sh, te_x_sh

        # Evaluate all 20 methods + C_res_sh_T & C_trans diagnostics
        eval_order = [
            "C", "S", "U", "00", "01", "10_sh", "10_sh_F", "10_rank",
            "11_sh", "11_sh_F", "11_rank", "11_k8",
            "11_sh+P_max", "11_sh+P_q999", "11_sh+P_max+J_act", "11_sh+P_q999+J_act",
            "S_sh", "C_u_J_act_k8", "S_u_J_act_k8", "S_sh_u_J2_k8",
        ]
        summary: dict[str, Any] = {"dataset": ds_u, "seed": sd, "methods": {}}
        adp_bg_cache: dict[tuple[tuple[str, float], ...], dict[str, float]] = {}

        for m_name in eval_order:
            a_map, c_map, src_map, st_map = row_specs[m_name]
            ev_b = v23m._eval_binary_metrics(a_map, truth)
            items = [(u, float(c_map[u]), int(st_map[u])) for u in a_map]
            adp_q0 = compute_online_queue_adp_exact(items, truth, stratified=False)
            adp_strat = compute_online_queue_adp_exact(items, truth, stratified=True)
            if m_name == "C":
                adp_pm = round(float(rec_c["adp_pidsmaker"]), 6)
                adp_ts = round(float(rec_c["adp_tie_safe"]), 6)
                ap_full = round(float(rec_c["ap_full"]), 6)
                omcc = round(float(rec_c["oracle_mcc"]), 6)
                adp_mode = "native_C"
            else:
                adp_key = tuple(sorted((u, float(c_map[u])) for u in a_map))
                rk = adp_bg_cache.get(adp_key)
                if rk is None:
                    rk = eval_adp_fixed_bg_inplace(aligned_bg, base_offset, items, truth, stratified=False)
                    adp_bg_cache[adp_key] = rk
                adp_pm = round(float(rk["adp_pidsmaker"]), 6)
                adp_ts = round(float(rk["adp_tie_safe"]), 6)
                ap_full = round(float(rk["ap_full"]), 6)
                omcc = round(float(rk["oracle_mcc"]), 6)
                adp_mode = "fixed_C_bg"

            by_nt = {k: {"TP": 0, "FP": 0} for k in ("subject", "file", "netflow", "other")}
            for u in a_map:
                nt_lbl = NT_NAME.get(uuid_to_nt.get(u, -1), "other")
                by_nt[nt_lbl]["TP" if u in gt_u else "FP"] += 1

            q_order = sorted(a_map.keys(), key=lambda u: (-float(c_map[u]), u))
            q_rank_map = {u: i + 1 for i, u in enumerate(q_order)}
            scen_first: dict[str, Any] = {}
            for sn, ss in sorted(scen_u.items()):
                hits = sorted(set(a_map) & ss, key=lambda u: (int(a_map[u]), q_rank_map[u], u))
                hits_by_q = sorted(set(a_map) & ss, key=lambda u: (q_rank_map[u], u))
                scen_first[sn] = {
                    "n_gt": len(ss), "n_hit": len(hits),
                    "earliest_emit_uuid": hits[0] if hits else None,
                    "earliest_emit_ns": int(a_map[hits[0]]) if hits else None,
                    "earliest_emit_win": (int(a_map[hits[0]]) // (900 * 1_000_000_000)) - 1 if hits else None,
                    "earliest_emit_source": src_map[hits[0]] if hits else None,
                    "top_queue_uuid": hits_by_q[0] if hits_by_q else None,
                    "top_queue_rank": q_rank_map[hits_by_q[0]] if hits_by_q else None,
                    "top_queue_source": src_map[hits_by_q[0]] if hits_by_q else None,
                }

            summary["methods"][m_name] = {
                "dataset": ds_u, "seed": sd, "method": m_name, "adp_mode": adp_mode,
                **ev_b,
                "adp_online_queue_q0": adp_q0,
                "adp_online_queue_strat": adp_strat,
                "adp_fixed_bg_pidsmaker": adp_pm,
                "adp_fixed_bg_tie_safe": adp_ts,
                "ap_full": ap_full,
                "oracle_mcc": omcc,
                "by_node_type": by_nt,
                "scenario_hits": scen_first,
                "alerts_sha256": hashlib.sha256("\n".join(sorted(a_map)).encode("utf-8")).hexdigest(),
            }

            if m_name == "11_k8":
                vec = aligned_bg.copy()
                for u, aq, _ in items:
                    vec[u2p[u]] = base_offset + float(aq)
                order = np.argsort(-vec, kind="stable")
                np.savez_compressed(
                    out_dir / f"11_k8_nodes_s{sd}.npz",
                    scores=vec, order=order,
                    uuid=np.asarray(truth["uuids"], dtype="S36"),
                    base_offset=np.array([base_offset], dtype=np.float64),
                )
                alerts_detail = [
                    {
                        "queue_rank": rk_i, "uuid": u,
                        "node_type": NT_NAME.get(uuid_to_nt.get(u, -1), "other"),
                        "is_gt": int(u in gt_u), "aq_score": float(c_map[u]),
                        "emit_time_ns": int(a_map[u]),
                        "emit_win": (int(a_map[u]) // (900 * 1_000_000_000)) - 1,
                        "first_emit_source": src_map[u],
                        "in_C": int(u in c_a),
                        "in_C_res_sh_T": int(u in rec_sh_t["alerts"]),
                        "in_J_act_k8": int(u in jact8_a),
                    }
                    for rk_i, u in enumerate(q_order, start=1)
                ]
                _atomic_write_json(out_dir / f"11_k8_alerts_s{sd}.json", alerts_detail)

        # Also record standalone C_res_sh_T and C_trans summary
        summary["standalone_diagnostics"] = {
            "C_res_sh_T": {
                "TP": rec_sh_t["TP"], "FP": rec_sh_t["FP"], "F1": rec_sh_t["F1"], "MCC": rec_sh_t["MCC"],
                "thr": rec_sh_t["thr"], "tau": rec_sh_t["tau"], "alerts_sha256": rec_sh_t["alerts_sha256"],
            },
            "C_trans": {
                "TP": rec_t["TP"], "FP": rec_t["FP"], "F1": rec_t["F1"], "MCC": rec_t["MCC"],
                "thr": rec_t["thr"], "tau": rec_t["tau"], "alerts_sha256": rec_t["alerts_sha256"],
            },
            "C_res_base_T": {
                "TP": rec_b["TP"], "FP": rec_b["FP"], "F1": rec_b["F1"], "MCC": rec_b["MCC"],
                "thr": rec_b["thr"], "tau": rec_b["tau"], "alerts_sha256": rec_b["alerts_sha256"],
            },
        }
        summary["wall_sec"] = round(perf_counter() - ts0, 3)

        # Seed 0 hard parity assertion against verified results_v2!
        if sd == 0:
            old_sum = json.loads((OLD_RES0 / f"{ds_u}_s0/summary_11k8_s0.json").read_text(encoding="utf-8"))
            for mk in ("C", "S_sh", "11_sh", "11_k8"):
                om = old_sum["methods"][mk]
                nm = summary["methods"][mk]
                assert om["alerts_sha256"] == nm["alerts_sha256"], f"Seed0 Part C sha fail {ds_u} {mk}"
                assert om["TP"] == nm["TP"] and om["FP"] == nm["FP"], f"Seed0 Part C TP/FP fail {ds_u} {mk}"
                assert abs(float(om["MCC"]) - float(nm["MCC"])) < 1e-6, f"Seed0 Part C MCC fail {ds_u} {mk}"
                assert abs(float(om["adp_online_queue_q0"]) - float(nm["adp_online_queue_q0"])) < 1e-6
                assert abs(float(om["adp_fixed_bg_pidsmaker"]) - float(nm["adp_fixed_bg_pidsmaker"])) < 1e-6
            print(f"  [PARITY PASS] {ds_u} S0 ALL 4 core methods match verified results_v2 with 0 diff!", flush=True)

        _atomic_write_json(out_dir / f"all20_summary_s{sd}.json", summary)
        m11 = summary["methods"]["11_k8"]
        mc = summary["methods"]["C"]
        print(
            f"[CH3-ALL20 {ds_u} S{sd}] DONE in {summary['wall_sec']:.1f}s | "
            f"11_k8: TP={m11['TP']} FP={m11['FP']} F1={m11['F1']:.4f} MCC={m11['MCC']:.4f} "
            f"Q0={m11['adp_online_queue_q0']:.4f} BG={m11['adp_fixed_bg_pidsmaker']:.4f} "
            f"hits={m11['n_scenarios_detected']}/{m11['n_scenarios_total']} | "
            f"C: TP={mc['TP']} FP={mc['FP']} MCC={mc['MCC']:.4f}",
            flush=True,
        )
        del va_s0, te_s0, va_tr, te_tr, va_c, te_c, va_m, te_m, va_res, te_res, aligned_bg
        gc.collect()

    print(f"\n[CH3-ALL20 {ds_u}] Finished seeds={need_any} in {perf_counter() - t_ds0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("CLEARSCOPE_E3", "CLEARSCOPE_E5"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    run_part_a_and_c_for_dataset(args.dataset, seeds, force=args.force)


if __name__ == "__main__":
    main()
