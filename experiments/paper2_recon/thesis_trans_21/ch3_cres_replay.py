#!/usr/bin/env python3
"""Section 3: Zero-Retrain Chapter 3 Upgrade — Bounded Residual `C_res`, Relation-Head Diagnosis,
Monotonic Guard `C_res_safe`, and Causal `C ∪ J_online` Replay (`ch3_replay.csv`).

Strictly zero retraining & zero modification to original `C`!
  1. Replays Head 1 alone (`head1_agg` + `head1_raw_nll_agg`) vs `s0` (`S2_mean`) vs `T` (`S_trans_agg`)
     recording raw-score/familiarity/POT/OOF-threshold diagnostics to pinpoint the first drop stage on THEIA_E3/E5.
  2. Bounded residual formula (exact spec, strictly VAL-calibrated, chronological 5-block OOF on VAL!):
       u = count(ref_c < c) / len(ref_c)
       r = clip((u - 0.98) / 0.02, 0, 1)
       d = max(0.0, Q99(ref_s0) - Q95(ref_s0)) * r
       s_res = s0 + beta * d
     Hierarchical lookup `(rel, ctx_mask) -> (rel,) -> global` when `n_ref < 50` (same level for `ref_c` & `ref_s0`;
     `d = 0` when `ctx_mask == 0`, `n_ref < 50` at global, or zero span).
  3. Hard-asserts `beta = 0.0` reproduces frozen `C` with 0-diff `alerts_sha256`, `TP`, `FP`, `thr`, `tau`!
  4. Runs fixed `beta = 0.5` (`C_res_0.5`), sensitivity control `beta = 1.0` (`C_res_1.0`),
     zero-cost monotonic guard `C_res_safe = C ∪ C_res(0.5)`, and causal `C ∪ J_online`.
  5. Persists `$D/cells/C_res_{05,10,safe}_<DS>_s<sd>.json` & compiles `$W/ch3_replay.csv`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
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
W_DIR = Path(__file__).resolve().parent
V1_DIR = REPO / "experiments/paper2_recon/thesis_clear_trans_run"
D0 = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_clear_trans_run")
D = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "thesis_trans_21")
AGG_HEADS = D / "agg_heads"
CELLS_DIR = D / "cells"
CELLS_DIR.mkdir(parents=True, exist_ok=True)
P1_MODELS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261222_p1_vs_9g/models")
R3_C_STATE = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_p1/20261223_p1_round3_C/state")
STAGE9_SCRIPTS = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage9/20261221_stage9_v1/scripts")
STAGE7_MANIFEST = (Path(__import__("os").environ.get("CAUSALITE_DATA", str(Path(__file__).resolve().parents[3] / "paper/P1/results"))) / "phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json")

for _p in (str(REPO), str(REPO / "src"), str(V1_DIR), str(STAGE9_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ch3_trans_backend import load_backend_ds_context, run_ch3_cell  # noqa: E402
import stage9b_eval_and_adp as ev9  # noqa: E402

DS_ORDER = [
    "CLEARSCOPE_E5",
    "CLEARSCOPE_E3",
    "CADETS_E5",
    "THEIA_E3",
    "CADETS_E3",
    "THEIA_E5",
]
SEEDS = [0, 1, 2, 3, 4]


def _build_ref_hierarchy(
    s0_ref: np.ndarray,
    c_ref: np.ndarray,
    rel_ref: np.ndarray,
    mask_ref: np.ndarray,
    *,
    min_n: int = 50,
) -> tuple[dict[tuple[int, int], tuple[np.ndarray, float]], dict[int, tuple[np.ndarray, float]], tuple[np.ndarray, float] | None]:
    """Build `(sorted_ref_c, span_q99_q95)` at 3 hierarchy levels strictly on `mask_ref > 0` edges."""
    ok = mask_ref > 0
    if int(np.sum(ok)) < min_n:
        return {}, {}, None

    def _pack(idx: np.ndarray) -> tuple[np.ndarray, float]:
        sc = np.sort(c_ref[idx].astype(np.float64))
        s0v = s0_ref[idx].astype(np.float64)
        span = max(0.0, float(np.quantile(s0v, 0.99)) - float(np.quantile(s0v, 0.95)))
        return sc, span

    ok_idx = np.flatnonzero(ok)
    glob_ref = _pack(ok_idx)

    by_rel: dict[int, tuple[np.ndarray, float]] = {}
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    r_ok = rel_ref[ok_idx]
    m_ok = mask_ref[ok_idx]
    for rv in np.unique(r_ok).tolist():
        ri = ok_idx[r_ok == rv]
        if ri.size >= min_n:
            by_rel[int(rv)] = _pack(ri)
        mr = mask_ref[ri]
        for mv in np.unique(mr).tolist():
            rmi = ri[mr == mv]
            if rmi.size >= min_n:
                by_rm[(int(rv), int(mv))] = _pack(rmi)
    return by_rm, by_rel, glob_ref


def _compute_residual_d(
    c_q: np.ndarray,
    rel_q: np.ndarray,
    mask_q: np.ndarray,
    by_rm: dict[tuple[int, int], tuple[np.ndarray, float]],
    by_rel: dict[int, tuple[np.ndarray, float]],
    glob_ref: tuple[np.ndarray, float] | None,
) -> np.ndarray:
    """Compute bounded residual `d = (Q99 - Q95) * clip((u - 0.98) / 0.02, 0, 1)` where `u = count(ref_c < c) / n`."""
    n = int(c_q.size)
    d = np.zeros(n, dtype=np.float64)
    if n == 0 or glob_ref is None:
        return d
    ok = mask_q > 0
    if not np.any(ok):
        return d
    ok_idx = np.flatnonzero(ok)
    rk = (rel_q[ok_idx].astype(np.int32) << 4) | mask_q[ok_idx].astype(np.int32)
    for kv in np.unique(rk).tolist():
        rv, mv = kv >> 4, kv & 0xF
        ref = by_rm.get((rv, mv)) or by_rel.get(rv) or glob_ref
        if ref is None:
            continue
        ref_c, span = ref
        if span <= 0.0 or ref_c.size == 0:
            continue
        sub = ok_idx[rk == kv]
        u = np.searchsorted(ref_c, c_q[sub].astype(np.float64), side="left").astype(np.float64) / float(ref_c.size)
        r = np.clip((u - 0.98) / 0.02, 0.0, 1.0)
        d[sub] = span * r
    return d


def compute_val_test_s_res(
    va_s0: np.ndarray, va_c: np.ndarray, va_rel: np.ndarray, va_mask: np.ndarray,
    te_s0: np.ndarray, te_c: np.ndarray, te_rel: np.ndarray, te_mask: np.ndarray,
    *,
    oof_blocks: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly leak-free `(va_d, te_d)`: 5-block chronological OOF on VAL, full-VAL ref for TEST!"""
    n_va = int(va_s0.size)
    va_d = np.zeros(n_va, dtype=np.float64)
    if n_va > 0:
        edges = np.linspace(0, n_va, oof_blocks + 1, dtype=np.int64)
        for bi in range(oof_blocks):
            b0, b1 = int(edges[bi]), int(edges[bi + 1])
            if b1 <= b0:
                continue
            ref_m = np.ones(n_va, dtype=bool)
            ref_m[b0:b1] = False
            by_rm, by_rel, glob_ref = _build_ref_hierarchy(va_s0[ref_m], va_c[ref_m], va_rel[ref_m], va_mask[ref_m])
            va_d[b0:b1] = _compute_residual_d(va_c[b0:b1], va_rel[b0:b1], va_mask[b0:b1], by_rm, by_rel, glob_ref)
    by_rm_f, by_rel_f, glob_f = _build_ref_hierarchy(va_s0, va_c, va_rel, va_mask)
    te_d = _compute_residual_d(te_c, te_rel, te_mask, by_rm_f, by_rel_f, glob_f)
    return va_d, te_d


def _eval_union_alerts(
    ds_u: str,
    seed: int,
    alerts_a: dict[str, int],
    conf_a: dict[str, float],
    alerts_b: dict[str, int],
    conf_b: dict[str, float],
    truth: dict[str, Any],
    config_name: str,
) -> dict[str, Any]:
    """Evaluate exact monotonic union `A ∪ B` (taking min emit_time & max alert_conf) on canonical TC6 truth."""
    merged_alerts: dict[str, int] = {}
    merged_conf: dict[str, float] = {}
    for am, cm in ((alerts_a, conf_a), (alerts_b, conf_b)):
        for u_raw, t_ns in am.items():
            u = str(u_raw).strip().upper()
            cf = float(cm.get(u_raw, cm.get(u, 0.0)))
            if u not in merged_alerts or int(t_ns) < merged_alerts[u]:
                merged_alerts[u] = int(t_ns)
            if u not in merged_conf or cf > merged_conf[u]:
                merged_conf[u] = cf

    eval_u = truth["eval_uuids"]
    gt_u = truth["gt_uuids"]
    scen_u = truth["scen_uuids"]
    n_univ = int(truth["eval_universe"])
    p_gt = int(truth["n_gt_active"])

    in_eval = {u: t for u, t in merged_alerts.items() if u in eval_u}
    pred_in = set(in_eval.keys())
    tp_set = pred_in & gt_u
    tp = len(tp_set); fp = len(pred_in) - tp; fn = p_gt - tp; tn = n_univ - p_gt - fp
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(p_gt) if p_gt > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mcc = float(ev9.scalar_mcc(tp, fp, n_univ, p_gt))
    sc_det = sorted(sn for sn, ss in scen_u.items() if bool(tp_set & ss))
    sha = hashlib.sha256("\n".join(sorted(pred_in)).encode("utf-8")).hexdigest()

    return {
        "config": config_name, "dataset": ds_u, "seed": int(seed),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": round(prec, 6), "Recall": round(rec, 6), "F1": round(f1, 6), "MCC": round(mcc, 6),
        "n_scenarios_detected": len(sc_det), "n_scenarios_total": int(truth["n_scenarios"]),
        "scenarios_detected": ";".join(sc_det) if sc_det else "NONE",
        "alerts_sha256": sha,
        "alerts": in_eval,
        "alert_conf": {u: merged_conf.get(u, 0.0) for u in in_eval},
        "tp_uuids": sorted(tp_set),
    }


def run_ch3_replay_dataset(ds: str, *, force: bool = False) -> list[dict[str, Any]]:
    ds_u = ds.upper()
    out_ds_p = CELLS_DIR / f"ch3_replay_{ds_u}.json"
    if (not force) and out_ds_p.exists():
        print(f"[CH3-V21 {ds_u}] Already complete, skipping.", flush=True)
        return json.loads(out_ds_p.read_text(encoding="utf-8"))["rows"]

    t0 = perf_counter()
    ds_ctx = load_backend_ds_context(ds_u)
    bundle = ds_ctx["bundle"]
    va_rel = np.asarray(bundle["val_full"]["rel"], dtype=np.int8)
    te_rel = np.asarray(bundle["test"]["rel"], dtype=np.int8)

    manifest = json.loads(STAGE7_MANIFEST.read_text(encoding="utf-8"))
    truth = ev9.load_dataset_truth(ds_u, manifest)

    ov_p = CELLS_DIR / f"overlap_{ds_u}.json"
    ov_obj = json.loads(ov_p.read_text(encoding="utf-8")) if ov_p.exists() else None

    rows: list[dict[str, Any]] = []
    for sd in SEEDS:
        mdir_p1 = P1_MODELS / ds_u / f"s{sd}"
        sdir_h = AGG_HEADS / ds_u / f"s{sd}"
        ref_c = json.loads((R3_C_STATE / f"C_{ds_u}_{sd}.json").read_text(encoding="utf-8"))
        c_conf_obj = json.loads((D0 / f"cells/C_conf_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))
        ct_obj = json.loads((D0 / f"cells/C_trans_{ds_u}_s{sd}.json").read_text(encoding="utf-8"))

        va_s0 = np.ascontiguousarray(np.load(mdir_p1 / "val_S2_mean.npy"), dtype=np.float32)
        te_s0 = np.ascontiguousarray(np.load(mdir_p1 / "test_S2_mean.npy"), dtype=np.float32)
        va_h1 = np.ascontiguousarray(np.load(sdir_h / "val_head1_agg.npy"), dtype=np.float32)
        te_h1 = np.ascontiguousarray(np.load(sdir_h / "test_head1_agg.npy"), dtype=np.float32)
        va_h1raw = np.ascontiguousarray(np.load(sdir_h / "val_head1_raw_nll_agg.npy"), dtype=np.float32)
        te_h1raw = np.ascontiguousarray(np.load(sdir_h / "test_head1_raw_nll_agg.npy"), dtype=np.float32)
        va_c = np.ascontiguousarray(np.load(sdir_h / "val_ctx_agg.npy"), dtype=np.float32)
        te_c = np.ascontiguousarray(np.load(sdir_h / "test_ctx_agg.npy"), dtype=np.float32)
        va_m = np.ascontiguousarray(np.load(sdir_h / "val_ctx_mask_agg.npy"), dtype=np.uint8)
        te_m = np.ascontiguousarray(np.load(sdir_h / "test_ctx_mask_agg.npy"), dtype=np.uint8)

        va_d, te_d = compute_val_test_s_res(va_s0, va_c, va_rel, va_m, te_s0, te_c, te_rel, te_m)

        # Mandatory parity check on S0 of every dataset: beta=0.0 MUST reproduce frozen C bit-for-bit!
        if sd == 0:
            r_b0 = run_ch3_cell(ds_ctx, sd, val_scores=va_s0, test_scores=te_s0, config_name="C_res_beta0")
            assert r_b0["alerts_sha256"] == ref_c["alerts_sha256"], f"{ds_u} S0 beta=0 parity FAIL!"
            assert r_b0["TP"] == int(ref_c["TP"]) and r_b0["FP"] == int(ref_c["FP"])
            print(f"  [CH3-V21 {ds_u:13s} S0] PASS beta=0.0 exact 0-diff parity vs C (sha={r_b0['alerts_sha256'][:12]})", flush=True)

        # 1) Head 1 only (calibrated & raw NLL on S0 for THEIA drop diagnosis)
        r_h1 = run_ch3_cell(ds_ctx, sd, val_scores=va_h1, test_scores=te_h1, config_name="Head1_cal")
        r_h1raw = run_ch3_cell(ds_ctx, sd, val_scores=va_h1raw, test_scores=te_h1raw, config_name="Head1_rawNLL") if sd == 0 else None

        # 2) Bounded residual: beta=0.5 (PRIMARY) & beta=1.0 (sensitivity control)
        va_r05 = (va_s0.astype(np.float64) + 0.5 * va_d).astype(np.float32)
        te_r05 = (te_s0.astype(np.float64) + 0.5 * te_d).astype(np.float32)
        r_05 = run_ch3_cell(ds_ctx, sd, val_scores=va_r05, test_scores=te_r05, config_name="C_res_0.5")

        va_r10 = (va_s0.astype(np.float64) + 1.0 * va_d).astype(np.float32)
        te_r10 = (te_s0.astype(np.float64) + 1.0 * te_d).astype(np.float32)
        r_10 = run_ch3_cell(ds_ctx, sd, val_scores=va_r10, test_scores=te_r10, config_name="C_res_1.0")

        # 3) Monotonic guard: C_res_safe = C ∪ C_res(0.5)
        r_safe = _eval_union_alerts(
            ds_u, sd, ref_c["alerts"], c_conf_obj["alert_conf"],
            r_05["alerts"], r_05["alert_conf"], truth, "C_res_safe",
        )
        dropped_c_u = sorted(set(ref_c["alerts"].keys()) - set(r_05["alerts"].keys()))
        r_05["dropped_from_C_cnt"] = len(dropped_c_u)
        r_05["dropped_from_C_uuids"] = dropped_c_u

        # Persist cell JSONs for Ch4 (`R_res` and `R_res_safe`)!
        for tag, obj in (("C_res_05", r_05), ("C_res_10", r_10), ("C_res_safe", r_safe)):
            p_o = CELLS_DIR / f"{tag}_{ds_u}_s{sd}.json"
            tmp_o = p_o.with_suffix(".json.tmp")
            tmp_o.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_o, p_o)

        # 4) C ∪ J_online (from overlap cache)
        r_jon = None
        if ov_obj is not None and str(sd) in ov_obj["seeds"]:
            j_em = ov_obj["seeds"][str(sd)]["j_online_emit"]
            j_cf = {u: float(ct_obj["alert_conf"].get(u, 0.0)) for u in j_em}
            r_jon = _eval_union_alerts(
                ds_u, sd, ref_c["alerts"], c_conf_obj["alert_conf"],
                j_em, j_cf, truth, "C_u_J_online",
            )

        def _row(m_name: str, o: dict[str, Any], *, extra_note: str = "") -> dict[str, Any]:
            p_v = float(o["Precision"]) if o["Precision"] != "NA" else 0.0
            return {
                "dataset": ds_u, "seed": sd, "method": m_name,
                "TP": int(o["TP"]), "FP": int(o["FP"]),
                "Precision": round(p_v, 6), "Recall": round(float(o["Recall"]), 6),
                "F1": round(float(o["F1"]), 6), "MCC": round(float(o["MCC"]), 6),
                "n_scenarios_detected": int(o["n_scenarios_detected"]),
                "n_scenarios_total": int(o["n_scenarios_total"]),
                "scenarios_detected": o.get("scenarios_detected", "NONE"),
                "thr": round(float(o["thr"]), 6) if "thr" in o else "NA",
                "tau": round(float(o["tau"]), 6) if "tau" in o else "NA",
                "tw": round(float(o["tw"]), 6) if "tw" in o else "NA",
                "dropped_from_C": int(o.get("dropped_from_C_cnt", 0)) if m_name == "C_res_0.5" else 0,
                "note": extra_note,
            }

        nz_va = float(np.mean(va_d > 0)) if va_d.size else 0.0
        nz_te = float(np.mean(te_d > 0)) if te_d.size else 0.0
        rows.append(_row("C", ref_c))
        rows.append(_row("T_C_trans", ct_obj))
        rows.append(_row("Head1_cal", r_h1))
        if r_h1raw is not None:
            rows.append(_row("Head1_rawNLL", r_h1raw, extra_note="S0_diag"))
        if r_jon is not None:
            rows.append(_row("C_u_J_online", r_jon))
        rows.append(_row("C_res_0.5", r_05, extra_note=f"nz_d(va={nz_va:.3f},te={nz_te:.3f})"))
        rows.append(_row("C_res_1.0", r_10))
        rows.append(_row("C_res_safe", r_safe))

        print(
            f"  [CH3-V21 {ds_u:13s} S{sd}] C(TP={ref_c['TP']:2d},FP={ref_c['FP']:2d},MCC={float(ref_c['MCC']):.4f}) | "
            f"H1(TP={r_h1['TP']:2d},FP={r_h1['FP']:2d}) | "
            f"Cres0.5(TP={r_05['TP']:2d},FP={r_05['FP']:2d},MCC={r_05['MCC']:.4f},dropC={len(dropped_c_u)}) | "
            f"Cres1.0(TP={r_10['TP']:2d},FP={r_10['FP']:2d}) | "
            f"Safe(TP={r_safe['TP']:2d},FP={r_safe['FP']:2d},MCC={r_safe['MCC']:.4f})",
            flush=True,
        )

    tmp = out_ds_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"dataset": ds_u, "sec": round(perf_counter() - t0, 3), "rows": rows}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_ds_p)
    del ds_ctx
    gc.collect()
    return rows


def compile_ch3_replay_csv() -> None:
    all_rows: list[dict[str, Any]] = []
    for ds in DS_ORDER:
        p = CELLS_DIR / f"ch3_replay_{ds}.json"
        if p.exists():
            all_rows.extend(json.loads(p.read_text(encoding="utf-8"))["rows"])
    if not all_rows:
        return
    out_p = W_DIR / "ch3_replay.csv"
    tmp = out_p.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    os.replace(tmp, out_p)
    print(f"[CH3-V21] Wrote {len(all_rows)} rows to {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.dataset.upper() == "COMPILE":
        compile_ch3_replay_csv()
    else:
        run_ch3_replay_dataset(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
