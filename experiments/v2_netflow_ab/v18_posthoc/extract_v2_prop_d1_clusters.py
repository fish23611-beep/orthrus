#!/usr/bin/env python3
"""Pure-CPU, strictly read-only extractor for V2 `C - Prop-D1` co-source cluster size `m`
distribution (Fig. 7c).

- Verifies all 30 cells in `batch1_causalite_full/tables/backend_cells_v2.csv`.
- Reuses V1 verified `THEIA_E3` cluster-size counts (0-diff SHA256 verified against `backend_cells_v2.csv`).
- Replays ONLY V2 `CLEARSCOPE_E3` (5 seeds) in memory with ALL temp/log paths redirected inside
  `v18_posthoc/cache/prop_d1_tmp/` so ZERO bytes are written outside `v18_posthoc/`.
- Writes `v18_posthoc/cache/fig7c_prop_d1_v2.json`.
"""
from __future__ import annotations

from collections import Counter
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO_NEXT = Path(__file__).resolve().parents[3]
AB_ROOT = REPO_NEXT / "experiments/v2_netflow_ab"
BATCH1_ROOT = AB_ROOT / "batch1_causalite_full"
OUT_ROOT = AB_ROOT / "v18_posthoc"
CACHE_DIR = OUT_ROOT / "cache"
TMP_LOCAL = CACHE_DIR / "prop_d1_tmp"
V1_PROP_CACHE = CACHE_DIR / "fig4c_prop_d1_verified_cache.json"

BINS = ("1", "2–4", "5–15", "16–50", ">50")
CANONICAL_DS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")


def bin_m(m: int) -> str:
    if m <= 1:
        return "1"
    if m <= 4:
        return "2–4"
    if m <= 15:
        return "5–15"
    if m <= 50:
        return "16–50"
    return ">50"


def load_back_module_isolated() -> Any:
    """Load `r3_v2/back.py` in memory with R2C_ROOT/TMP/LOGS redirected inside `v18_posthoc/cache/prop_d1_tmp/`."""
    TMP_LOCAL.mkdir(parents=True, exist_ok=True)
    for k in ("TMPDIR", "TEMP", "TMP"):
        os.environ[k] = str(TMP_LOCAL)
    tempfile.tempdir = str(TMP_LOCAL)

    back_path = BATCH1_ROOT / "scripts/r3_v2/back.py"
    src = back_path.read_text(encoding="utf-8")
    # Redirect R2C_ROOT to TMP_LOCAL while keeping R2C_KERNELS pointing read-only to existing compiled degree.so
    old_root_line = next(line for line in src.splitlines() if line.startswith("R2C_ROOT = "))
    assert old_root_line in src, "Unexpected back.py header"
    src = src.replace(old_root_line, f'R2C_ROOT = Path("{TMP_LOCAL}")')
    src = src.replace('R2C_KERNELS = R2C_ROOT / "kernels"', f'R2C_KERNELS = Path("{BATCH1_ROOT}/results_core_ablations/kernels")')
    src = src.replace('R2C_SCRIPTS = Path(__file__).resolve().parent', f'R2C_SCRIPTS = Path("{back_path.parent}")')

    mod = types.ModuleType("back_v2_isolated")
    mod.__file__ = str(back_path)
    exec(compile(src, str(back_path), "exec"), mod.__dict__)
    return mod


def main() -> None:
    t0 = perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    bcells_p = BATCH1_ROOT / "tables/backend_cells_v2.csv"
    with bcells_p.open("r", encoding="utf-8-sig", newline="") as fh:
        bcells = list(csv.DictReader(fh))
    bc_idx = {(r["config"], r["dataset"], int(r["seed"])): r for r in bcells}

    # Audit deltas across ALL 30 cells
    deltas_fp: dict[tuple[str, int], int] = {}
    for ds in CANONICAL_DS:
        for s in range(5):
            rc = bc_idx[("C", ds, s)]
            rp = bc_idx[("C - Prop-D1", ds, s)]
            deltas_fp[(ds, s)] = int(rp["FP"]) - int(rc["FP"])
            if ds not in ("THEIA_E3", "CLEARSCOPE_E3"):
                assert deltas_fp[(ds, s)] == 0 and rc["alerts_sha256"] == rp["alerts_sha256"], (
                    f"Unexpected non-zero Prop-D1 delta on {ds} S{s}: {deltas_fp[(ds, s)]}"
                )

    print("[PROP-D1 V2] Net FP deltas (noProp - C) across 6 datasets:", flush=True)
    for ds in ("THEIA_E3", "CLEARSCOPE_E3"):
        print(f"  {ds}: {[deltas_fp[(ds, s)] for s in range(5)]} (sum={sum(deltas_fp[(ds, s)] for s in range(5))})", flush=True)

    # 1. Verify & reuse V1 THEIA_E3 counts
    v1_ca = json.loads(V1_PROP_CACHE.read_text(encoding="utf-8"))
    by_ds_seed: dict[str, dict[str, dict[str, int]]] = {"CLEARSCOPE_E3": {}, "THEIA_E3": {}}
    cells_verified: dict[str, Any] = {}
    for s in range(5):
        rc = bc_idx[("C", "THEIA_E3", s)]
        rp = bc_idx[("C - Prop-D1", "THEIA_E3", s)]
        cm = v1_ca["cells_verified"][f"THEIA_E3_s{s}"]
        assert int(cm["C_TP"]) == int(rc["TP"]) and int(cm["C_FP"]) == int(rc["FP"]) and cm["C_sha256"] == rc["alerts_sha256"]
        assert int(cm["noProp_TP"]) == int(rp["TP"]) and int(cm["noProp_FP"]) == int(rp["FP"]) and cm["noProp_sha256"] == rp["alerts_sha256"]
        by_ds_seed["THEIA_E3"][str(s)] = dict(v1_ca["by_dataset_seed"]["THEIA_E3"][str(s)])
        cells_verified[f"THEIA_E3_s{s}"] = dict(cm)
    print("[PROP-D1 V2] Reused V1 THEIA_E3 verified 0-diff (32 added FPs).", flush=True)

    # 2. Replay V2 CLEARSCOPE_E3 (5 seeds) strictly in memory
    b = load_back_module_isolated()
    r2c = b.r2c
    cp1 = b.cp1
    tf = b.tf
    ev9 = b.ev9

    manifest_p = BATCH1_ROOT / "data_v2/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    orig_eval = b.eval_split_m1b_and_attr_r2c
    win_capture: list[tuple[int, dict[int, int]]] = []

    def _wrapped_eval(graph, *args, **kwargs):
        res = orig_eval(graph, *args, **kwargs)
        if getattr(b, "_capture_v2_m", False):
            pk = res["prop_keys"]
            cnt = Counter(pk.values())
            w_max = int(graph.t_first.max() // cp1.WINDOW_NS_15M)
            win_capture.append((w_max, {int(n): int(cnt[k]) for n, k in pk.items()}))
        return res

    b.eval_split_m1b_and_attr_r2c = _wrapped_eval

    ds = "CLEARSCOPE_E3"
    ds_ctx = b.load_dataset_context(ds)
    ds_bundle = ds_ctx["bundle"]
    un = ds_ctx["un"]
    val_full, test_ev, val_uniq = ds_bundle["val_full"], ds_bundle["test"], ds_bundle["val_uniq"]
    raw_gamma = ds_bundle["node_gamma"]
    b.edge_gamma = raw_gamma
    b.score_dir = None
    truth = ev9.load_dataset_truth(ds, manifest)
    eval_uuids, gt_uuids = truth["eval_uuids"], truth["gt_uuids"]
    t_test_end = int(test_ev["t_last"].max()) if test_ev["t_last"].size else 0

    for s in range(5):
        mdir = b.SRC_MODELS_ROOT / ds / f"s{s}"
        va_scores = np.ascontiguousarray(np.load(mdir / "val_S2_mean.npy"), dtype=np.float32)
        te_scores = np.ascontiguousarray(np.load(mdir / "test_S2_mean.npy"), dtype=np.float32)
        x_val = tf.familiarity_edge_score(va_scores, val_full["src"], val_full["dst"], raw_gamma)
        cal_full = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_val)
        m_full = b._fit_pot_params_explicit_r2c(
            cal_full, x_val, ds_ctx["g_val_full"], float(ds_bundle["val_hours"]),
            node_gamma_use=raw_gamma, lower=None,
        )
        lower_val, tw_deploy = float(cal_full.sigma_tail_), float(m_full["weak"])

        outs: dict[str, Any] = {}
        cap_log: list[tuple[int, dict[int, int]]] = []
        for cfg_name, var_val in (("C", "C"), ("C - Prop-D1", "Prop-D1")):
            b.variant = var_val
            b._capture_v2_m = False
            oof_obj = r2c.OOF(len(val_uniq), dtype=np.float64)
            oof_extra = {k: np.zeros(len(val_uniq), dtype=np.float64) for k in ("co_c", "co_n", "si")}
            cal_aux = r2c.Cal()
            for fi in range(2):
                f_fit, f_ev = ds_ctx["folds2"][fi], ds_ctx["folds2"][1 - fi]
                x_fit = tf.familiarity_edge_score(
                    va_scores[f_fit["lt"]], f_fit["split"]["src"], f_fit["split"]["dst"], raw_gamma
                )
                c_f = tf.QuantilePOTCalibrator(p0=0.999, min_tail=50).fit(x_fit)
                m_f = b._fit_pot_params_explicit_r2c(
                    c_f, x_fit, ds_ctx["g_f2"][fi], f_fit["hours"],
                    node_gamma_use=raw_gamma, lower=lower_val,
                )
                b.run_stream_r2c(
                    ev_stream=f_ev["split"], raw_edge_scores=va_scores[f_ev["lt"]],
                    ds_ctx=ds_ctx, cal_pot=c_f, m_pot=m_f, collect_null_only=True,
                    segment_fn=lambda w_cur, _fi=fi: (_fi, int(ds_ctx["val_slot_to_blk"][w_cur - ds_ctx["val_b_min"]])),
                    oof_obj=oof_obj, cal_aux=cal_aux, oof_extra=oof_extra,
                )
            thr_c, thr_n, tau_c = oof_obj.finish()
            aux_th, _ = cal_aux.finish(tw_deploy)
            win_capture.clear()
            b._capture_v2_m = (var_val == "Prop-D1")
            test_out = b.run_stream_r2c(
                ev_stream=test_ev, raw_edge_scores=te_scores, ds_ctx=ds_ctx,
                cal_pot=cal_full, m_pot=m_full, collect_null_only=False,
                segment_fn=lambda _w: "test", thresholds_main=(thr_c, thr_n, tau_c),
                thresholds_aux=aux_th, t_test_end_ns=t_test_end,
            )
            b._capture_v2_m = False
            pred_in = {
                un[int(nid)].decode("ascii")
                for nid in test_out["book"].get("C", {})
                if un[int(nid)].decode("ascii") in eval_uuids
            }
            tp, fp = len(pred_in & gt_uuids), len(pred_in - gt_uuids)
            sha = hashlib.sha256("\n".join(sorted(pred_in)).encode("utf-8")).hexdigest()
            ref = bc_idx[(cfg_name, ds, s)]
            assert tp == int(ref["TP"]) and fp == int(ref["FP"]) and sha == str(ref["alerts_sha256"]), (
                f"Parity mismatch on V2 {ds} S{s} {cfg_name}: got {tp}/{fp}/{sha[:8]} vs ref {ref['TP']}/{ref['FP']}/{ref['alerts_sha256'][:8]}"
            )
            outs[cfg_name] = (test_out, pred_in, tp, fp, sha, thr_c)
            if var_val == "Prop-D1":
                cap_log = list(win_capture)

        pred_c, pred_p = outs["C"][1], outs["C - Prop-D1"][1]
        added_fps = (pred_p - pred_c) - gt_uuids
        removed_fps = (pred_c - pred_p) - gt_uuids
        added_tps = (pred_p - pred_c) & gt_uuids
        em_p = outs["C - Prop-D1"][0]["emitted_detail"]["C"]
        win_map: dict[tuple[int, int], int] = {}
        for w_max, m_map in cap_log:
            for nid_k, mv in m_map.items():
                win_map[(w_max, nid_k)] = mv

        bin_cnt = {bk: 0 for bk in BINS}
        non_prop_added = 0
        for nid, rec in em_p.items():
            if rec["uuid"] not in added_fps:
                continue
            mv = win_map.get((int(rec["emit_win"]), int(nid)))
            if mv is None:
                # Node not in prop_keys at emit_win -> m=1 (not in a propagated co-source cluster)
                mv = 1
                non_prop_added += 1
            bin_cnt[bin_m(mv)] += 1
        assert sum(bin_cnt.values()) == len(added_fps)
        by_ds_seed[ds][str(s)] = bin_cnt
        cells_verified[f"{ds}_s{s}"] = {
            "dataset": ds, "seed": s,
            "C_TP": outs["C"][2], "C_FP": outs["C"][3], "C_thr": round(float(outs["C"][5]), 6), "C_sha256": outs["C"][4],
            "noProp_TP": outs["C - Prop-D1"][2], "noProp_FP": outs["C - Prop-D1"][3],
            "noProp_thr": round(float(outs["C - Prop-D1"][5]), 6), "noProp_sha256": outs["C - Prop-D1"][4],
            "net_FP_delta": outs["C - Prop-D1"][3] - outs["C"][3],
            "added_FP": len(added_fps), "removed_FP": len(removed_fps),
            "added_TP": len(added_tps), "non_prop_added_FP": non_prop_added,
            "bins": bin_cnt,
        }
        print(
            f"  [V2 CS_E3 S{s}] C={outs['C'][2]}/{outs['C'][3]} -> noProp={outs['C - Prop-D1'][2]}/{outs['C - Prop-D1'][3]} "
            f"| added_FP={len(added_fps)} removed_FP={len(removed_fps)} bins={bin_cnt}",
            flush=True,
        )

    per_seed_all = []
    for s in range(5):
        c_s = {bk: sum(by_ds_seed[d][str(s)][bk] for d in ("CLEARSCOPE_E3", "THEIA_E3")) for bk in BINS}
        per_seed_all.append({"seed": s, "seed_label": f"Seed {s}", "counts": c_s, "total": sum(c_s.values())})
    totals_all = {bk: sum(r["counts"][bk] for r in per_seed_all) for bk in BINS}
    totals_cs3 = {bk: sum(by_ds_seed["CLEARSCOPE_E3"][str(s)][bk] for s in range(5)) for bk in BINS}
    totals_th3 = {bk: sum(by_ds_seed["THEIA_E3"][str(s)][bk] for s in range(5)) for bk in BINS}
    tot_added = sum(totals_all.values())
    tot_net = sum(deltas_fp.values())
    gt50_share = 100.0 * totals_all[">50"] / max(1, tot_added)

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "verified": True,
        "bins": list(BINS),
        "total_added_fp": tot_added,
        "total_net_fp_delta": tot_net,
        "gt50_share_pct": round(gt50_share, 2),
        "totals_all": totals_all,
        "totals_cs3": totals_cs3,
        "totals_theia3": totals_th3,
        "per_seed_all": per_seed_all,
        "by_dataset_seed": by_ds_seed,
        "cells_verified": cells_verified,
    }
    out_p = CACHE_DIR / "fig7c_prop_d1_v2.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[PROP-D1 V2 DONE] total_added_fp={tot_added} (net_delta={tot_net}), "
        f">50={totals_all['>50']} ({gt50_share:.2f}%), totals={totals_all} in {payload['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
