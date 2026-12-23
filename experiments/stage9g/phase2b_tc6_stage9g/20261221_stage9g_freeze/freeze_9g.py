#!/usr/bin/env python3
"""MSTC-PIDS · Stage 9G Freeze: Final Node-Level Operating Points, 30/30 Baselines & Fairness Audit.

Strictly read-only on all historical directories (9G v1, 9F v2, 9E v2, 9D v3, 9A/9B, 8B, 7, P3, PM6, P5.2).
Pure-CPU, single-process, zero retraining, zero threshold sweeping, zero recalibration.

Workflow:
  Phase 1 (Zero GT): Merge Stage 9G 30-cell first-alert maps (preserving exact integer ns) for
           X in {M, B} x {X, X+G4_pair, X+G3_L, X+G4_pair+G3_L} and persist all 30 merged
           prediction caches to ./cache/preds/<DS>_S<seed>.json BEFORE reading any test GT.
  Phase 2 (Eval):    Load manifest GT bundles and invoke original Stage 9G evaluator (`run_9g.evaluate_cell`,
           redirected strictly to ./cache/eval/) + exact reconciliation assertions.
  Phase 3 (Audit):   Run read-only baseline fairness config diff (PM6 velox.yml vs Stage 9B/8B) and
           10-cell VELOX 0/0 threshold verification (`baseline_audit.csv`).
  Phase 4 (Tables):  Generate all frozen CSVs, compilable LaTeX tables, Chinese report, and SHA256SUMS.txt:
           - cells.csv, dataset.csv, macro.csv, overlap.csv, delay.csv
           - baseline_audit.csv
           - ablation.csv, ablation.tex (with separate ΔFP<=100 Oracle single-row triples table)
           - main_s0.tex, paired_5seed.tex, ranking.csv
           - efficiency.csv
           - REPORT_ZH.md, SHA256SUMS.txt
"""
from __future__ import annotations

import csv
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Paths (All historical paths are STRICTLY READ-ONLY!)
# ---------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent
PREDS_OUT_DIR = OUT_DIR / "cache/preds"
EVAL_OUT_DIR = OUT_DIR / "cache/eval"

MSTC_ROOT = Path("experiments/stage9g").resolve()
STAGE9G_V1_DIR = MSTC_ROOT / "phase2b_tc6_stage9g/20261221_stage9g_v1"
STAGE9F_DIR = MSTC_ROOT / "phase2b_tc6_stage9f/20261221_stage9f_v2"
STAGE9E_DIR = MSTC_ROOT / "phase2b_tc6_stage9e/20261221_stage9e_v2"
STAGE9D_DIR = MSTC_ROOT / "phase2b_tc6_stage9d/20261221_stage9d_v3"
STAGE9_DIR = MSTC_ROOT / "phase2b_tc6_stage9/20261221_stage9_v1"
STAGE8_DIR = MSTC_ROOT / "phase2b_tc6_stage8/20261220_stage8_v1"
STAGE7_DIR = MSTC_ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"
P3_ROOT = MSTC_ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
PM6_ROOT = MSTC_ROOT / "pidsmaker_5baselines_repro"
PM6_SRC = PM6_ROOT / "src/PIDSMaker-6.0.0"

for _p in (
    str(STAGE9G_V1_DIR),
    str(STAGE9F_DIR),
    str(STAGE9E_DIR),
    str(STAGE9D_DIR),
    str(STAGE9_DIR / "scripts"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mstc_9g as m9g  # noqa: E402
import mstc_9d_v3 as m9d  # noqa: E402
import run_9g as r9g  # noqa: E402
from stage9b_eval_and_adp import (  # noqa: E402
    NODE_TYPE_ID_TO_NAME,
    ORTHRUS_LEGACY_RUNS,
    load_dataset_truth,
)

# CRITICAL READ-ONLY GUARD: Redirect run_9g output directories strictly into OUT_DIR!
r9g.CACHE_DIR = OUT_DIR / "cache"
r9g.PREDS_DIR = OUT_DIR / "cache/_unused_9g_preds"
r9g.EVAL_DIR = EVAL_OUT_DIR
r9g.RUNTIME_AUDIT = OUT_DIR / "cache/_unused_9g_runtime.json"

ALL_DATASETS = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
DS_SHORT = {
    "THEIA_E3": "THEIA-E3",
    "CADETS_E3": "CADETS-E3",
    "CLEARSCOPE_E3": "CLEAR-E3",
    "THEIA_E5": "THEIA-E5",
    "CADETS_E5": "CADETS-E5",
    "CLEARSCOPE_E5": "CLEAR-E5",
}
EXPECTED_GT = {
    "THEIA_E3": 118,
    "CADETS_E3": 72,
    "CLEARSCOPE_E3": 41,
    "THEIA_E5": 69,
    "CADETS_E5": 123,
    "CLEARSCOPE_E5": 51,
}
SEEDS = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")

# Eight frozen rows (base, rule_in_eval, label, role)
EIGHT_ROWS = (
    ("M", "BASE", "M", "base_main"),
    ("M", "G4_pair", "M+G4_pair", "single_rule"),
    ("M", "G3_L", "M+G3_L", "single_rule"),
    ("M", "G4_pair+G3_L", "M+G4_pair+G3_L", "main_system"),
    ("B", "BASE", "B", "base_lowfp"),
    ("B", "G4_pair", "B+G4_pair", "single_rule"),
    ("B", "G3_L", "B+G3_L", "worst_fp_control"),
    ("B", "G4_pair+G3_L", "B+G4_pair+G3_L", "low_fp_point"),
)

EXPECTED_SINGLE_RECONCILE = {
    "M": (246, 800),
    "M+G4_pair": (256, 834),
    "M+G3_L": (250, 804),
    "B": (203, 506),
    "B+G4_pair": (213, 540),
    "B+G3_L": (207, 510),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _dump_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _nz(v: float, nd: int = 4) -> float:
    return 0.0 if abs(v) < 0.5 * (10.0 ** (-nd)) else v


def _fmt_ms(mu: float, sd: float, nd: int = 4) -> str:
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def _fmt_ms_tex(mu: float, sd: float, nd: int = 4) -> str:
    return f"{_nz(mu, nd):.{nd}f}$\\pm${_nz(sd, nd):.{nd}f}"


def _fmt_signed_ms_tex(mu: float, sd: float, nd: int = 4) -> str:
    v = _nz(mu, nd)
    s = f"{v:.{nd}f}" if v == 0.0 else f"{v:+.{nd}f}"
    return f"{s}$\\pm${_nz(sd, nd):.{nd}f}"


def _wtl(diffs: list[float], tol: float = 1e-12) -> tuple[int, int, int]:
    w = sum(1 for d in diffs if d > tol)
    t = sum(1 for d in diffs if abs(d) <= tol)
    l = sum(1 for d in diffs if d < -tol)
    return w, t, l


def _build_minimal_data_for_gt(ds: str) -> dict[str, Any]:
    """Minimal read-only loader from P3 compact cache needed by run_9g._load_gt_bundle."""
    cdir = P3_ROOT / "cache" / ds
    nt = np.load(cdir / "node_types.npy")
    with np.load(cdir / "compact_test.npz") as te:
        te_src = te["src"].astype(np.int64, copy=False)
        te_dst = te["dst"].astype(np.int64, copy=False)
        te_t = te["t"].astype(np.int64, copy=False)
    te_active = np.unique(np.concatenate([te_src, te_dst]))
    te_set = set(te_active.tolist())
    nid_to_key: dict[int, str] = {}
    with gzip.open(cdir / "nodes_meta.tsv.gz", "rt", encoding="utf-8") as fh:
        hdr = fh.readline()
        if not hdr.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid = int(parts[0])
            if nid in te_set:
                nid_to_key[nid] = f"{NODE_TYPE_ID_TO_NAME[int(parts[1])]}:{parts[2]}"
    assert len(nid_to_key) == int(te_active.size)
    return {
        "node_types": nt,
        "te_src": te_src,
        "te_dst": te_dst,
        "te_t": te_t,
        "te_active": te_active,
        "nid_to_key": nid_to_key,
    }


def _eval_pred_map_with_scenes(
    em_d: dict[str, int],
    base_keys: set[str],
    gt_bundle: dict[str, Any],
    base_scen_d: dict[str, float | None] | None = None,
    base_mcc: float | None = None,
) -> dict[str, Any]:
    """Exact same evaluation logic as run_9g._eval_rule_map (uses mstc_9d_v3.evaluate)."""
    gt_keys = gt_bundle["gt_keys"]
    eval_universe = gt_bundle["eval_universe"]
    scen_names = gt_bundle["scen_names"]
    scen_map = gt_bundle["scen_map"]
    scen_list = gt_bundle["scen_list"]
    t0_ns = gt_bundle["t0_ns"]
    ds_first_gt_rel = gt_bundle["ds_first_gt_ts"] - t0_ns
    scen_first_gt_rel = {sn: ts - t0_ns for sn, ts in gt_bundle["scen_first_gt_ts"].items()}

    sel = set(em_d.keys())
    ev = m9d.evaluate(sel, base_keys, gt_keys, eval_universe, scen_list)
    tp, fp = int(ev["tp"]), int(ev["fp"])
    base_tp = len(base_keys & gt_keys)
    base_fp = len(base_keys - gt_keys)
    dtp = tp - base_tp
    dfp = fp - base_fp
    inc_prec = (dtp / (dtp + dfp)) if (dtp + dfp) > 0 else 0.0
    tp_k = sel & gt_keys
    v_ts = [int(em_d[k]) for k in tp_k if int(em_d[k]) >= 0]
    ft = min(v_ts) if v_ts else None
    per_sc: dict[str, float | None] = {}
    for sn in scen_names:
        sk_hit = tp_k & scen_map[sn]
        ts_l = [int(em_d[k]) for k in sk_hit if int(em_d[k]) >= 0]
        per_sc[sn] = round((min(ts_l) - scen_first_gt_rel[sn]) / 1e9, 3) if ts_l else None
    out_r = {
        **ev,
        "scenes_total": len(scen_list),
        "dtp": dtp,
        "dfp": dfp,
        "inc_precision": round(inc_prec, 6),
        "hit_any_gt": int(tp > 0),
        "first_hit_delay_sec": round((ft - ds_first_gt_rel) / 1e9, 3) if ft is not None else None,
        "per_scen_delay_sec": per_sc,
        "mcc_diff_vs_base": round(float(ev["mcc"]) - base_mcc, 6) if base_mcc is not None else 0.0,
    }
    if base_scen_d is not None:
        diffs, lost_s, gain_s = [], [], []
        for sn in scen_names:
            bd, cd = base_scen_d[sn], per_sc[sn]
            if bd is not None and cd is not None:
                diffs.append(round(cd - bd, 3))
            elif bd is not None and cd is None:
                lost_s.append(sn)
            elif bd is None and cd is not None:
                gain_s.append(sn)
        out_r["n_common_scenes"] = len(diffs)
        out_r["paired_delay_diffs"] = diffs
        out_r["paired_delay_mean"] = round(float(np.mean(diffs)), 3) if diffs else None
        out_r["paired_delay_med"] = round(float(np.median(diffs)), 3) if diffs else None
        out_r["paired_delay_min"] = round(float(np.min(diffs)), 3) if diffs else None
        out_r["paired_delay_max"] = round(float(np.max(diffs)), 3) if diffs else None
        out_r["scenes_lost"] = lost_s
        out_r["scenes_gained"] = gain_s
    else:
        out_r["n_common_scenes"] = sum(1 for v in per_sc.values() if v is not None)
        out_r["paired_delay_diffs"] = [0.0] * out_r["n_common_scenes"]
        out_r["paired_delay_mean"] = 0.0 if out_r["n_common_scenes"] else None
        out_r["paired_delay_med"] = 0.0 if out_r["n_common_scenes"] else None
        out_r["paired_delay_min"] = 0.0 if out_r["n_common_scenes"] else None
        out_r["paired_delay_max"] = 0.0 if out_r["n_common_scenes"] else None
        out_r["scenes_lost"] = []
        out_r["scenes_gained"] = []
    return out_r


# ---------------------------------------------------------------------------
# Phase 1: Merge & Persist Per-Cell Predictions BEFORE Reading Any Test GT
# ---------------------------------------------------------------------------
def phase1_merge_and_persist_preds() -> dict[tuple[str, int], dict[str, Any]]:
    """Read 9G v1 + 9F v2 per-cell prediction caches (read-only), compute exact canonical-key
    earliest-timestamp unions preserving original integer ns, and persist all 30 merged files
    BEFORE touching any GT.
    """
    PREDS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_preds: dict[tuple[str, int], dict[str, Any]] = {}

    for ds in ALL_DATASETS:
        for seed in SEEDS:
            p9g = json.loads((STAGE9G_V1_DIR / f"cache/preds/{ds}_S{seed}.json").read_text(encoding="utf-8"))
            p9f = json.loads((STAGE9F_DIR / f"cache/preds/{ds}_S{seed}.json").read_text(encoding="utf-8"))

            t0_ns = int(p9g["t0_ns"])
            assert isinstance(p9g["t0_ns"], int)

            def _as_int_map(raw: dict[str, Any]) -> dict[str, int]:
                out: dict[str, int] = {}
                for k, v in raw.items():
                    assert isinstance(k, str) and isinstance(v, int) and v >= 0, f"Bad entry {ds} S{seed}: {k}={v!r}"
                    out[k] = v
                return out

            def _abs_to_rel_int(raw: dict[str, Any]) -> dict[str, int]:
                out: dict[str, int] = {}
                for k, v in raw.items():
                    assert isinstance(k, str) and isinstance(v, int), f"Bad 9F entry {ds} S{seed}: {k}={v!r}"
                    rel = v - t0_ns
                    assert rel >= 0, f"Negative relative ts in 9F {ds} S{seed}: {k}={rel}"
                    out[k] = rel
                return out

            M_base = _as_int_map(p9g["bases"]["M"])
            B_base = _as_int_map(p9g["bases"]["B"])
            M_g4 = _as_int_map(p9g["rules_M"]["G4_pair"])
            M_g3 = _as_int_map(p9g["rules_M"]["G3_L"])
            B_g4 = _as_int_map(p9g["rules_B"]["G4_pair"])
            B_g3 = _as_int_map(p9g["rules_B"]["G3_L"])

            # Verify single-rule caches already equal merge(base, rule)
            assert m9g.merge(M_base, M_g4) == M_g4
            assert m9g.merge(M_base, M_g3) == M_g3
            assert m9g.merge(B_base, B_g4) == B_g4
            assert m9g.merge(B_base, B_g3) == B_g3

            # Exact union merging (canonical node key -> min earliest integer ns)
            M_union = m9g.merge(M_base, M_g4, M_g3)
            B_union = m9g.merge(B_base, B_g4, B_g3)
            # Also verify merge(M_g4, M_g3) == M_union
            assert M_union == m9g.merge(M_g4, M_g3)
            assert B_union == m9g.merge(B_g4, B_g3)

            # Reconcile 9F bases & extract single-factor ablation reference maps (relative int ns)
            m_9f_rel = _abs_to_rel_int(p9f["predictions"]["stream_cc_prev1s_peer__plus__wq_2win"])
            b_9f_rel = _abs_to_rel_int(p9f["predictions"]["B"])
            assert m_9f_rel == M_base, f"9F vs 9G M mismatch on {ds} S{seed}"
            assert b_9f_rel == B_base, f"9F vs 9G B mismatch on {ds} S{seed}"

            peer_rel = _abs_to_rel_int(p9f["predictions"]["stream_cc_prev1s_peer"])
            b_union_c_rel = _abs_to_rel_int(p9f["predictions"]["B_union_C"])
            stream_p_rel = _abs_to_rel_int(p9f["predictions"]["stream_P_closed"])

            payload = {
                "dataset": ds,
                "seed": seed,
                "eval_universe": int(p9g["eval_universe"]),
                "t0_ns": t0_ns,
                "time_unit": "relative_integer_ns_from_t0_ns",
                "predictions": {
                    "M": M_base,
                    "M+G4_pair": M_g4,
                    "M+G3_L": M_g3,
                    "M+G4_pair+G3_L": M_union,
                    "B": B_base,
                    "B+G4_pair": B_g4,
                    "B+G3_L": B_g3,
                    "B+G4_pair+G3_L": B_union,
                },
                "ablation_refs_9f": {
                    "stream_cc_prev1s_peer": peer_rel,
                    "B_union_C": b_union_c_rel,
                    "stream_P_closed": stream_p_rel,
                },
            }
            _atomic_write_json(PREDS_OUT_DIR / f"{ds}_S{seed}.json", payload)
            merged_preds[(ds, seed)] = payload

    assert len(merged_preds) == 30
    return merged_preds


# ---------------------------------------------------------------------------
# Phase 2: Invoke Original Stage 9G Evaluator & Reconcile Single-Rule Baselines
# ---------------------------------------------------------------------------
def phase2_evaluate_all_30(
    manifest: dict[str, Any],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], dict[str, dict[str, Any]]],
]:
    """Load persisted merged predictions from OUT_DIR/cache/preds/, load GT bundles,
    call original run_9g.evaluate_cell (writing strictly to OUT_DIR/cache/eval/),
    and assert exact baseline reconciliations.
    """
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    u_ref_9a = r9g._load_9a_stream_U_ref()

    gt_bundles: dict[str, dict[str, Any]] = {}
    eval_9g_cells: dict[tuple[str, int], dict[str, Any]] = {}
    persisted_preds: dict[tuple[str, int], dict[str, Any]] = {}
    ablation_ref_evals: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}

    for ds in ALL_DATASETS:
        dmf = manifest["datasets"][ds]
        assert int(dmf["n_gt_active"]) == EXPECTED_GT[ds], f"GT mismatch for {ds}"
        min_data = _build_minimal_data_for_gt(ds)
        gt_bundle = r9g._load_gt_bundle(ds, manifest, min_data)
        assert int(gt_bundle["n_gt_active"]) == EXPECTED_GT[ds]
        assert len(gt_bundle["gt_keys"]) == EXPECTED_GT[ds]
        gt_bundles[ds] = gt_bundle

        for seed in SEEDS:
            # Read persisted merged predictions from disk
            mp = json.loads((PREDS_OUT_DIR / f"{ds}_S{seed}.json").read_text(encoding="utf-8"))
            persisted_preds[(ds, seed)] = mp
            # Read original 9G v1 payload (read-only) to feed original run_9g.evaluate_cell
            orig_9g = json.loads((STAGE9G_V1_DIR / f"cache/preds/{ds}_S{seed}.json").read_text(encoding="utf-8"))
            orig_9g["rules_M"]["G4_pair+G3_L"] = mp["predictions"]["M+G4_pair+G3_L"]
            orig_9g["rules_B"]["G4_pair+G3_L"] = mp["predictions"]["B+G4_pair+G3_L"]
            assert orig_9g["t0_ns"] == gt_bundle["t0_ns"]

            ev = r9g.evaluate_cell(ds, seed, orig_9g, gt_bundle, u_ref_9a)
            eval_9g_cells[(ds, seed)] = ev

            # Cross-check mstc_9g.mcc against m9d.evaluate MCC for our merged unions
            for bn, rname in (("M", "G4_pair+G3_L"), ("B", "G4_pair+G3_L")):
                ev_r = ev["eval_by_base"][bn][rname]
                chk_mcc = m9g.mcc(gt_bundle["eval_universe"], gt_bundle["n_gt_active"], ev_r["tp"], ev_r["fp"])
                assert abs(chk_mcc - float(ev_r["mcc"])) < 1e-12

            # Evaluate Stage 9F ablation reference methods under identical evaluator
            m_keys = set(mp["predictions"]["M"].keys())
            m_ev = ev["eval_by_base"]["M"]["BASE"]
            ab_refs = {}
            for rkey in ("stream_cc_prev1s_peer", "B_union_C", "stream_P_closed"):
                rmap = mp["ablation_refs_9f"][rkey]
                ab_refs[rkey] = _eval_pred_map_with_scenes(
                    rmap,
                    set(rmap.keys()),
                    gt_bundle,
                    base_scen_d=None,
                    base_mcc=None,
                )
            ablation_ref_evals[(ds, seed)] = ab_refs

    # Hard single-rule & base reconciliation assertions across all 30 cells!
    for bn, rkey, lbl, _ in EIGHT_ROWS:
        if lbl in EXPECTED_SINGLE_RECONCILE:
            tot_tp = sum(int(eval_9g_cells[(ds, s)]["eval_by_base"][bn][rkey]["tp"]) for ds in ALL_DATASETS for s in SEEDS)
            tot_fp = sum(int(eval_9g_cells[(ds, s)]["eval_by_base"][bn][rkey]["fp"]) for ds in ALL_DATASETS for s in SEEDS)
            exp_tp, exp_fp = EXPECTED_SINGLE_RECONCILE[lbl]
            assert (tot_tp, tot_fp) == (exp_tp, exp_fp), (
                f"Reconcile mismatch for {lbl}: got {tot_tp}/{tot_fp}, expected {exp_tp}/{exp_fp}"
            )

    # Hard assertions on Stage 9F/9E/9A ablation reference totals
    for rkey, (exp_tp, exp_fp) in (
        ("stream_cc_prev1s_peer", (240, 684)),
        ("B_union_C", (249, 838)),
        ("stream_P_closed", (243, 733)),
    ):
        tp_s = sum(int(ablation_ref_evals[(ds, s)][rkey]["tp"]) for ds in ALL_DATASETS for s in SEEDS)
        fp_s = sum(int(ablation_ref_evals[(ds, s)][rkey]["fp"]) for ds in ALL_DATASETS for s in SEEDS)
        assert (tp_s, fp_s) == (exp_tp, exp_fp), f"9F ref mismatch {rkey}: {tp_s}/{fp_s} vs {exp_tp}/{exp_fp}"

    return gt_bundles, persisted_preds, eval_9g_cells, ablation_ref_evals


# ---------------------------------------------------------------------------
# Phase 3: Aggregate Helper + cells.csv, dataset.csv, macro.csv, overlap.csv
# ---------------------------------------------------------------------------
def _summarize_method_30(
    cell_evals: dict[tuple[str, int], dict[str, Any]],
    ref_cell_evals: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact per-dataset (5-seed) and overall 6-ds equal-weight macro (first within seed,
    then mean & sample std across 5 seeds), plus pooled Precision, worst FP, hit_cells, scenes,
    paired ΔMCC vs ref, and 5-seed W/T/L vs ref.
    """
    per_ds: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        vals = [cell_evals[(ds, s)] for s in SEEDS]
        refs = [ref_cell_evals[(ds, s)] for s in SEEDS]
        tp_sum = sum(int(x["tp"]) for x in vals)
        fp_sum = sum(int(x["fp"]) for x in vals)
        fn_sum = sum(int(x["fn"]) for x in vals)
        tn_sum = sum(int(x["tn"]) for x in vals)
        dtp_sum = sum(int(x["tp"]) - int(r["tp"]) for x, r in zip(vals, refs))
        dfp_sum = sum(int(x["fp"]) - int(r["fp"]) for x, r in zip(vals, refs))
        dmccs = [float(x["mcc"]) - float(r["mcc"]) for x, r in zip(vals, refs)]
        wfp_pair = max(((int(x["fp"]), s) for s, x in zip(SEEDS, vals)), key=lambda z: (z[0], -z[1]))
        per_ds[ds] = {
            "tp_sum": tp_sum,
            "fp_sum": fp_sum,
            "fn_sum": fn_sum,
            "tn_sum": tn_sum,
            "dtp_sum": dtp_sum,
            "dfp_sum": dfp_sum,
            "pooled_precision": (tp_sum / (tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else 0.0,
            "inc_precision": (dtp_sum / (dtp_sum + dfp_sum)) if (dtp_sum + dfp_sum) > 0 else 0.0,
            "tp_ms": _mean_std([float(x["tp"]) for x in vals]),
            "fp_ms": _mean_std([float(x["fp"]) for x in vals]),
            "prec_ms": _mean_std([float(x["precision"]) for x in vals]),
            "rec_ms": _mean_std([float(x["recall"]) for x in vals]),
            "f1_ms": _mean_std([float(x["f1"]) for x in vals]),
            "mcc_ms": _mean_std([float(x["mcc"]) for x in vals]),
            "dmcc_ms": _mean_std(dmccs),
            "wtl": _wtl(dmccs),
            "hit_cells": sum(int(int(x["tp"]) > 0) for x in vals),
            "worst_fp": wfp_pair[0],
            "worst_fp_seed": wfp_pair[1],
            "scenes_hit": sum(int(x["scenes"]) for x in vals),
            "scenes_total": sum(int(x["scenes_total"]) for x in vals),
        }

    # Overall macro: FIRST equal-weight over 6 datasets within each seed, THEN mean & sample std across 5 seeds!
    seed_prec, seed_rec, seed_f1, seed_mcc, seed_ref_mcc = [], [], [], [], []
    for s in SEEDS:
        seed_prec.append(float(np.mean([float(cell_evals[(ds, s)]["precision"]) for ds in ALL_DATASETS])))
        seed_rec.append(float(np.mean([float(cell_evals[(ds, s)]["recall"]) for ds in ALL_DATASETS])))
        seed_f1.append(float(np.mean([float(cell_evals[(ds, s)]["f1"]) for ds in ALL_DATASETS])))
        seed_mcc.append(float(np.mean([float(cell_evals[(ds, s)]["mcc"]) for ds in ALL_DATASETS])))
        seed_ref_mcc.append(float(np.mean([float(ref_cell_evals[(ds, s)]["mcc"]) for ds in ALL_DATASETS])))

    seed_dmcc = [a - b for a, b in zip(seed_mcc, seed_ref_mcc)]
    cell_dmcc = [
        float(cell_evals[(ds, s)]["mcc"]) - float(ref_cell_evals[(ds, s)]["mcc"])
        for ds in ALL_DATASETS
        for s in SEEDS
    ]

    all_vals = [cell_evals[(ds, s)] for ds in ALL_DATASETS for s in SEEDS]
    all_refs = [ref_cell_evals[(ds, s)] for ds in ALL_DATASETS for s in SEEDS]
    tp_tot = sum(int(x["tp"]) for x in all_vals)
    fp_tot = sum(int(x["fp"]) for x in all_vals)
    fn_tot = sum(int(x["fn"]) for x in all_vals)
    tn_tot = sum(int(x["tn"]) for x in all_vals)
    dtp_tot = tp_tot - sum(int(r["tp"]) for r in all_refs)
    dfp_tot = fp_tot - sum(int(r["fp"]) for r in all_refs)
    worst_fp, worst_ds, worst_s = max(
        ((int(cell_evals[(ds, s)]["fp"]), ds, s) for ds in ALL_DATASETS for s in SEEDS),
        key=lambda z: (z[0], z[1], -z[2]),
    )
    s0_tp = sum(int(cell_evals[(ds, 0)]["tp"]) for ds in ALL_DATASETS)
    s0_fp = sum(int(cell_evals[(ds, 0)]["fp"]) for ds in ALL_DATASETS)
    s0_sc = sum(int(cell_evals[(ds, 0)]["scenes"]) for ds in ALL_DATASETS)

    return {
        "per_ds": per_ds,
        "seed_mcc": seed_mcc,
        "seed_prec": seed_prec,
        "seed_rec": seed_rec,
        "seed_f1": seed_f1,
        "prec_ms": _mean_std(seed_prec),
        "rec_ms": _mean_std(seed_rec),
        "f1_ms": _mean_std(seed_f1),
        "mcc_ms": _mean_std(seed_mcc),
        "dmcc_ms": _mean_std(seed_dmcc),
        "seed_wtl": _wtl(seed_dmcc),
        "cell_wtl": _wtl(cell_dmcc),
        "tp_total": tp_tot,
        "fp_total": fp_tot,
        "fn_total": fn_tot,
        "tn_total": tn_tot,
        "dtp_total": dtp_tot,
        "dfp_total": dfp_tot,
        "pooled_precision": (tp_tot / (tp_tot + fp_tot)) if (tp_tot + fp_tot) > 0 else 0.0,
        "inc_precision": (dtp_tot / (dtp_tot + dfp_tot)) if (dtp_tot + dfp_tot) > 0 else 0.0,
        "worst_fp": worst_fp,
        "worst_fp_cell": f"{worst_ds}:S{worst_s}",
        "hit_cells": sum(int(int(x["tp"]) > 0) for x in all_vals),
        "scenes_hit": sum(int(x["scenes"]) for x in all_vals),
        "scenes_total": sum(int(x["scenes_total"]) for x in all_vals),
        "s0_mcc": seed_mcc[0],
        "s0_prec": seed_prec[0],
        "s0_rec": seed_rec[0],
        "s0_f1": seed_f1[0],
        "s0_tp": s0_tp,
        "s0_fp": s0_fp,
        "s0_pooled_prec": (s0_tp / (s0_tp + s0_fp)) if (s0_tp + s0_fp) > 0 else 0.0,
        "s0_scenes": s0_sc,
    }


def build_core_tables(
    gt_bundles: dict[str, dict[str, Any]],
    persisted_preds: dict[tuple[str, int], dict[str, Any]],
    eval_9g_cells: dict[tuple[str, int], dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build cells.csv, dataset.csv, macro.csv, and overlap.csv."""
    summaries: dict[str, dict[str, Any]] = {}
    cell_rows: list[dict[str, Any]] = []
    ds_rows: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []

    for bn, rkey, lbl, role in EIGHT_ROWS:
        cmap = {(ds, s): eval_9g_cells[(ds, s)]["eval_by_base"][bn][rkey] for ds in ALL_DATASETS for s in SEEDS}
        bmap = {(ds, s): eval_9g_cells[(ds, s)]["eval_by_base"][bn]["BASE"] for ds in ALL_DATASETS for s in SEEDS}
        summ = _summarize_method_30(cmap, bmap)
        summ["base"] = bn
        summ["rule"] = rkey
        summ["label"] = lbl
        summ["role"] = role
        summaries[lbl] = summ

        for ds in ALL_DATASETS:
            for s in SEEDS:
                v = cmap[(ds, s)]
                diffs = v.get("paired_delay_diffs") or []
                cell_rows.append({
                    "base": bn,
                    "rule": rkey,
                    "method": lbl,
                    "role": role,
                    "dataset": ds,
                    "seed": s,
                    "eval_universe": gt_bundles[ds]["eval_universe"],
                    "n_gt_active": gt_bundles[ds]["n_gt_active"],
                    "TP": int(v["tp"]),
                    "FP": int(v["fp"]),
                    "FN": int(v["fn"]),
                    "TN": int(v["tn"]),
                    "alarms": int(v["alarms"]),
                    "Precision": round(float(v["precision"]), 6),
                    "Recall": round(float(v["recall"]), 6),
                    "F1": round(float(v["f1"]), 6),
                    "MCC": round(float(v["mcc"]), 6),
                    "dTP_vs_base": int(v["dtp"]),
                    "dFP_vs_base": int(v["dfp"]),
                    "inc_Precision": round(float(v["inc_precision"]), 6),
                    "dMCC_vs_base": round(float(v["mcc_diff_vs_base"]), 6),
                    "scenes": int(v["scenes"]),
                    "scenes_total": int(v["scenes_total"]),
                    "hit_any_gt": int(v["hit_any_gt"]),
                    "first_hit_delay_sec": "" if v["first_hit_delay_sec"] is None else v["first_hit_delay_sec"],
                    "n_common_scenes": int(v["n_common_scenes"]),
                    "paired_delay_mean_s": "" if v["paired_delay_mean"] is None else v["paired_delay_mean"],
                    "paired_delay_med_s": "" if v["paired_delay_med"] is None else v["paired_delay_med"],
                    "paired_delay_min_s": round(float(min(diffs)), 3) if diffs else "",
                    "paired_delay_max_s": "" if v["paired_delay_max"] is None else v["paired_delay_max"],
                    "scenes_gained": ";".join(v["scenes_gained"]),
                    "scenes_lost": ";".join(v["scenes_lost"]),
                })

            d = summ["per_ds"][ds]
            ds_rows.append({
                "base": bn,
                "rule": rkey,
                "method": lbl,
                "role": role,
                "dataset": ds,
                "eval_universe": gt_bundles[ds]["eval_universe"],
                "n_gt_active": gt_bundles[ds]["n_gt_active"],
                "TP_sum": d["tp_sum"],
                "FP_sum": d["fp_sum"],
                "FN_sum": d["fn_sum"],
                "TN_sum": d["tn_sum"],
                "dTP_vs_base": d["dtp_sum"],
                "dFP_vs_base": d["dfp_sum"],
                "pooled_Precision": round(d["pooled_precision"], 6),
                "inc_Precision": round(d["inc_precision"], 6),
                "TP_mean": round(d["tp_ms"][0], 4),
                "TP_std": round(d["tp_ms"][1], 4),
                "FP_mean": round(d["fp_ms"][0], 4),
                "FP_std": round(d["fp_ms"][1], 4),
                "Precision_mean": round(d["prec_ms"][0], 6),
                "Precision_std": round(d["prec_ms"][1], 6),
                "Recall_mean": round(d["rec_ms"][0], 6),
                "Recall_std": round(d["rec_ms"][1], 6),
                "F1_mean": round(d["f1_ms"][0], 6),
                "F1_std": round(d["f1_ms"][1], 6),
                "MCC_mean": round(d["mcc_ms"][0], 6),
                "MCC_std": round(d["mcc_ms"][1], 6),
                "paired_dMCC_vs_base_mean": round(d["dmcc_ms"][0], 6),
                "paired_dMCC_vs_base_std": round(d["dmcc_ms"][1], 6),
                "seed_wtl_vs_base": f"{d['wtl'][0]}/{d['wtl'][1]}/{d['wtl'][2]}",
                "hit_cells": f"{d['hit_cells']}/5",
                "worst_FP": d["worst_fp"],
                "worst_FP_seed": f"S{d['worst_fp_seed']}",
                "scenes_hit": d["scenes_hit"],
                "scenes_total": d["scenes_total"],
            })

        macro_rows.append({
            "base": bn,
            "rule": rkey,
            "method": lbl,
            "role": role,
            "n_cells": 30,
            "n_seeds": 5,
            "Precision_macro_mean": round(summ["prec_ms"][0], 6),
            "Precision_macro_std": round(summ["prec_ms"][1], 6),
            "Recall_macro_mean": round(summ["rec_ms"][0], 6),
            "Recall_macro_std": round(summ["rec_ms"][1], 6),
            "F1_macro_mean": round(summ["f1_ms"][0], 6),
            "F1_macro_std": round(summ["f1_ms"][1], 6),
            "MCC_macro_mean": round(summ["mcc_ms"][0], 6),
            "MCC_macro_std": round(summ["mcc_ms"][1], 6),
            "TP_sum": summ["tp_total"],
            "FP_sum": summ["fp_total"],
            "FN_sum": summ["fn_total"],
            "TN_sum": summ["tn_total"],
            "dTP_vs_base": summ["dtp_total"],
            "dFP_vs_base": summ["dfp_total"],
            "pooled_Precision": round(summ["pooled_precision"], 6),
            "inc_Precision": round(summ["inc_precision"], 6),
            "worst_FP": summ["worst_fp"],
            "worst_FP_cell": summ["worst_fp_cell"],
            "hit_cells": f"{summ['hit_cells']}/30",
            "scenes_hit": f"{summ['scenes_hit']}/{summ['scenes_total']}",
            "paired_dMCC_vs_base_mean": round(summ["dmcc_ms"][0], 6),
            "paired_dMCC_vs_base_std": round(summ["dmcc_ms"][1], 6),
            "seed_wtl_vs_base": f"{summ['seed_wtl'][0]}/{summ['seed_wtl'][1]}/{summ['seed_wtl'][2]}",
            "cell_wtl_vs_base": f"{summ['cell_wtl'][0]}/{summ['cell_wtl'][1]}/{summ['cell_wtl'][2]}",
            "S0_MCC_macro": round(summ["s0_mcc"], 6),
            "S0_TP_sum": summ["s0_tp"],
            "S0_FP_sum": summ["s0_fp"],
            "S0_scenes": f"{summ['s0_scenes']}/12",
        })

    _dump_csv(OUT_DIR / "cells.csv", list(cell_rows[0].keys()), cell_rows)
    _dump_csv(OUT_DIR / "dataset.csv", list(ds_rows[0].keys()), ds_rows)
    _dump_csv(OUT_DIR / "macro.csv", list(macro_rows[0].keys()), macro_rows)

    # --- overlap.csv ---
    ov_fields = [
        "row_type", "base", "dataset", "seed",
        "G4_added_TP", "G4_added_FP", "G3_added_TP", "G3_added_FP",
        "G4_only_TP", "G4_only_FP", "G3_only_TP", "G3_only_FP",
        "intersect_TP", "intersect_FP", "union_added_TP", "union_added_FP",
        "base_added_sets_equal_M_vs_B", "M_only_added_TP", "M_only_added_FP",
        "B_only_added_TP", "B_only_added_FP",
        "main_TP", "lowfp_TP", "main_minus_lowfp_TP",
        "main_FP", "lowfp_FP", "main_minus_lowfp_FP",
        "main_MCC", "lowfp_MCC", "main_minus_lowfp_MCC",
        "main_worst_FP", "lowfp_worst_FP", "note",
    ]
    ov_rows: list[dict[str, Any]] = []
    ov_summary: dict[str, Any] = {"by_base": {}, "cross_base": {}, "main_vs_lowfp": {}}

    def _empty_ov() -> dict[str, Any]:
        return {k: "" for k in ov_fields}

    # Branch unique & intersection TP/FP per base
    added_sets_store: dict[tuple[str, str, str, int], set[str]] = {}
    for bn in ("M", "B"):
        tot = defaultdict(int)
        per_ds_ov: dict[str, dict[str, int]] = {}
        for ds in ALL_DATASETS:
            gt_k = gt_bundles[ds]["gt_keys"]
            d_acc = defaultdict(int)
            for s in SEEDS:
                pr = persisted_preds[(ds, s)]["predictions"]
                s_base = set(pr[bn].keys())
                s_g4 = set(pr[f"{bn}+G4_pair"].keys())
                s_g3 = set(pr[f"{bn}+G3_L"].keys())
                s_un = set(pr[f"{bn}+G4_pair+G3_L"].keys())
                add_g4 = s_g4 - s_base
                add_g3 = s_g3 - s_base
                add_un = s_un - s_base
                assert add_un == (add_g4 | add_g3)
                added_sets_store[(bn, "G4_pair", ds, s)] = add_g4
                added_sets_store[(bn, "G3_L", ds, s)] = add_g3
                added_sets_store[(bn, "G4_pair+G3_L", ds, s)] = add_un

                dinfo = m9g.diff(add_g4, add_g3, gt_k)
                g4_only_tp, g4_only_fp = dinfo["left_only"]
                g3_only_tp, g3_only_fp = dinfo["right_only"]
                inter_tp, inter_fp = dinfo["both"]
                g4_tp, g4_fp = len(add_g4 & gt_k), len(add_g4 - gt_k)
                g3_tp, g3_fp = len(add_g3 & gt_k), len(add_g3 - gt_k)
                un_tp, un_fp = len(add_un & gt_k), len(add_un - gt_k)
                assert g4_only_tp + g3_only_tp + inter_tp == un_tp
                assert g4_only_fp + g3_only_fp + inter_fp == un_fp

                rec_vals = {
                    "G4_added_TP": g4_tp, "G4_added_FP": g4_fp,
                    "G3_added_TP": g3_tp, "G3_added_FP": g3_fp,
                    "G4_only_TP": g4_only_tp, "G4_only_FP": g4_only_fp,
                    "G3_only_TP": g3_only_tp, "G3_only_FP": g3_only_fp,
                    "intersect_TP": inter_tp, "intersect_FP": inter_fp,
                    "union_added_TP": un_tp, "union_added_FP": un_fp,
                }
                for k_i, v_i in rec_vals.items():
                    d_acc[k_i] += v_i
                    tot[k_i] += v_i

                r = _empty_ov()
                r.update(row_type="cell", base=bn, dataset=ds, seed=s, **rec_vals)
                ov_rows.append(r)

            per_ds_ov[ds] = dict(d_acc)
            rd = _empty_ov()
            rd.update(row_type="dataset_sum", base=bn, dataset=ds, seed="n=5", **d_acc)
            ov_rows.append(rd)

        rt = _empty_ov()
        rt.update(row_type="total_30", base=bn, dataset="ALL_6DS", seed="n=30", **tot)
        ov_rows.append(rt)
        ov_summary["by_base"][bn] = {"total": dict(tot), "per_ds": per_ds_ov}

    # Cross-base added-node set consistency check (M vs B)
    for rname in ("G4_pair", "G3_L", "G4_pair+G3_L"):
        all_eq = True
        m_only_tp = m_only_fp = b_only_tp = b_only_fp = 0
        diff_cells: list[str] = []
        for ds in ALL_DATASETS:
            gt_k = gt_bundles[ds]["gt_keys"]
            for s in SEEDS:
                sm = added_sets_store[("M", rname, ds, s)]
                sb = added_sets_store[("B", rname, ds, s)]
                if sm != sb:
                    all_eq = False
                    diff_cells.append(f"{ds}:S{s}")
                    df = m9g.diff(sm, sb, gt_k)
                    m_only_tp += df["left_only"][0]
                    m_only_fp += df["left_only"][1]
                    b_only_tp += df["right_only"][0]
                    b_only_fp += df["right_only"][1]
        rc = _empty_ov()
        rc.update(
            row_type="cross_base_added_consistency",
            base=f"M_vs_B__{rname}",
            dataset="ALL_6DS",
            seed="n=30",
            base_added_sets_equal_M_vs_B=str(all_eq),
            M_only_added_TP=m_only_tp,
            M_only_added_FP=m_only_fp,
            B_only_added_TP=b_only_tp,
            B_only_added_FP=b_only_fp,
            note="IDENTICAL_ALL_30_CELLS" if all_eq else f"DIFF_CELLS={';'.join(diff_cells)}",
        )
        ov_rows.append(rc)
        ov_summary["cross_base"][rname] = {
            "equal": all_eq,
            "m_only_tp": m_only_tp,
            "m_only_fp": m_only_fp,
            "b_only_tp": b_only_tp,
            "b_only_fp": b_only_fp,
            "diff_cells": diff_cells,
        }

    # Main (M+G4_pair+G3_L) vs Low-FP (B+G4_pair+G3_L) per-dataset and 30-cell total diff
    s_main = summaries["M+G4_pair+G3_L"]
    s_low = summaries["B+G4_pair+G3_L"]
    mv_per_ds: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        dm = s_main["per_ds"][ds]
        dl = s_low["per_ds"][ds]
        row_d = {
            "main_TP": dm["tp_sum"], "lowfp_TP": dl["tp_sum"],
            "main_minus_lowfp_TP": dm["tp_sum"] - dl["tp_sum"],
            "main_FP": dm["fp_sum"], "lowfp_FP": dl["fp_sum"],
            "main_minus_lowfp_FP": dm["fp_sum"] - dl["fp_sum"],
            "main_MCC": round(dm["mcc_ms"][0], 6), "lowfp_MCC": round(dl["mcc_ms"][0], 6),
            "main_minus_lowfp_MCC": round(dm["mcc_ms"][0] - dl["mcc_ms"][0], 6),
            "main_worst_FP": dm["worst_fp"], "lowfp_worst_FP": dl["worst_fp"],
        }
        mv_per_ds[ds] = row_d
        rmv = _empty_ov()
        rmv.update(row_type="main_vs_lowfp_ds", base="M+G4+G3_vs_B+G4+G3", dataset=ds, seed="n=5", **row_d)
        ov_rows.append(rmv)

    mv_tot = {
        "main_TP": s_main["tp_total"], "lowfp_TP": s_low["tp_total"],
        "main_minus_lowfp_TP": s_main["tp_total"] - s_low["tp_total"],
        "main_FP": s_main["fp_total"], "lowfp_FP": s_low["fp_total"],
        "main_minus_lowfp_FP": s_main["fp_total"] - s_low["fp_total"],
        "main_MCC": round(s_main["mcc_ms"][0], 6), "lowfp_MCC": round(s_low["mcc_ms"][0], 6),
        "main_minus_lowfp_MCC": round(s_main["mcc_ms"][0] - s_low["mcc_ms"][0], 6),
        "main_worst_FP": s_main["worst_fp"], "lowfp_worst_FP": s_low["worst_fp"],
    }
    rmvt = _empty_ov()
    rmvt.update(
        row_type="main_vs_lowfp_total",
        base="M+G4+G3_vs_B+G4+G3",
        dataset="ALL_6DS",
        seed="n=30",
        **mv_tot,
        note="Per-dataset & total diff: Main (M+G4_pair+G3_L) minus LowFP (B+G4_pair+G3_L)",
    )
    ov_rows.append(rmvt)
    ov_summary["main_vs_lowfp"] = {"per_ds": mv_per_ds, "total": mv_tot}

    _dump_csv(OUT_DIR / "overlap.csv", ov_fields, ov_rows)
    return summaries, ov_summary


# ---------------------------------------------------------------------------
# Phase 4: delay.csv (Exact integer-ns paired scene first-alert latency)
# ---------------------------------------------------------------------------
def build_delay_csv(
    gt_bundles: dict[str, dict[str, Any]],
    persisted_preds: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    """Build delay.csv paired by (dataset, seed, scene_id) with Δt = new - ref (seconds)."""
    pairs_spec = [
        ("M+G4_pair", "M", "predictions", "predictions"),
        ("M+G3_L", "M", "predictions", "predictions"),
        ("M+G4_pair+G3_L", "M", "predictions", "predictions"),
        ("B+G4_pair", "B", "predictions", "predictions"),
        ("B+G3_L", "B", "predictions", "predictions"),
        ("B+G4_pair+G3_L", "B", "predictions", "predictions"),
        ("M", "stream_cc_prev1s_peer", "predictions", "ablation_refs_9f"),
    ]

    fields = [
        "row_type", "comparison", "new_method", "ref_method",
        "dataset", "seed", "scene_id", "status",
        "ref_delay_from_gt_sec", "new_delay_from_gt_sec", "delta_t_sec",
        "ref_first_node", "new_first_node",
        "n_common", "n_earlier", "n_tie", "n_later", "n_newly_detected", "n_lost", "n_missed_both",
        "mean_delta_t_sec", "median_delta_t_sec", "min_delta_t_sec", "max_delta_t_sec",
        "detail_note",
    ]
    rows: list[dict[str, Any]] = []
    delay_summary: dict[str, Any] = {"pairs": {}, "missed_by_method": {}}

    def _first_scene_hit(em_d: dict[str, int], scen_keys: set[str]) -> tuple[int | None, str]:
        hits = [(int(em_d[k]), k) for k in (set(em_d.keys()) & scen_keys) if int(em_d[k]) >= 0]
        if not hits:
            return None, ""
        hits.sort(key=lambda x: (x[0], x[1]))
        return hits[0][0], hits[0][1]

    for new_m, ref_m, new_sec, ref_sec in pairs_spec:
        comp = f"{new_m}__vs__{ref_m}"
        deltas_sec: list[float] = []
        earlier_l: list[dict[str, Any]] = []
        later_l: list[dict[str, Any]] = []
        tie_cnt = 0
        newly_l: list[dict[str, Any]] = []
        lost_l: list[dict[str, Any]] = []
        missed_l: list[dict[str, Any]] = []

        for ds in ALL_DATASETS:
            gb = gt_bundles[ds]
            t0_ns = gb["t0_ns"]
            for s in SEEDS:
                mp = persisted_preds[(ds, s)]
                new_map = mp[new_sec][new_m]
                ref_map = mp[ref_sec][ref_m]
                for sn in gb["scen_names"]:
                    skeys = gb["scen_map"][sn]
                    gt0_rel = gb["scen_first_gt_ts"][sn] - t0_ns
                    ref_ts, ref_nd = _first_scene_hit(ref_map, skeys)
                    new_ts, new_nd = _first_scene_hit(new_map, skeys)
                    ref_del = round((ref_ts - gt0_rel) / 1e9, 3) if ref_ts is not None else None
                    new_del = round((new_ts - gt0_rel) / 1e9, 3) if new_ts is not None else None

                    dt_sec: float | None = None
                    if ref_ts is not None and new_ts is not None:
                        dt_ns = new_ts - ref_ts
                        dt_sec = round(dt_ns / 1e9, 3)
                        deltas_sec.append(dt_sec)
                        if dt_ns < 0:
                            status = "earlier"
                            earlier_l.append({
                                "dataset": ds, "seed": s, "scene_id": sn,
                                "delta_t_sec": dt_sec, "ref_delay_s": ref_del, "new_delay_s": new_del,
                                "ref_node": ref_nd, "new_node": new_nd,
                            })
                        elif dt_ns > 0:
                            status = "later"
                            later_l.append({
                                "dataset": ds, "seed": s, "scene_id": sn,
                                "delta_t_sec": dt_sec, "ref_delay_s": ref_del, "new_delay_s": new_del,
                                "ref_node": ref_nd, "new_node": new_nd,
                            })
                        else:
                            status = "tie"
                            tie_cnt += 1
                    elif ref_ts is None and new_ts is not None:
                        status = "newly_detected"
                        newly_l.append({
                            "dataset": ds, "seed": s, "scene_id": sn,
                            "new_delay_s": new_del, "new_node": new_nd,
                        })
                    elif ref_ts is not None and new_ts is None:
                        status = "lost"
                        lost_l.append({
                            "dataset": ds, "seed": s, "scene_id": sn,
                            "ref_delay_s": ref_del, "ref_node": ref_nd,
                        })
                    else:
                        status = "missed_both"
                        missed_l.append({"dataset": ds, "seed": s, "scene_id": sn})

                    r = {k: "" for k in fields}
                    r.update(
                        row_type="scene_pair",
                        comparison=comp,
                        new_method=new_m,
                        ref_method=ref_m,
                        dataset=ds,
                        seed=s,
                        scene_id=sn,
                        status=status,
                        ref_delay_from_gt_sec="" if ref_del is None else ref_del,
                        new_delay_from_gt_sec="" if new_del is None else new_del,
                        delta_t_sec="" if dt_sec is None else dt_sec,
                        ref_first_node=ref_nd,
                        new_first_node=new_nd,
                    )
                    rows.append(r)

        mean_dt = round(float(np.mean(deltas_sec)), 3) if deltas_sec else None
        med_dt = round(float(np.median(deltas_sec)), 3) if deltas_sec else None
        min_dt = round(float(np.min(deltas_sec)), 3) if deltas_sec else None
        max_dt = round(float(np.max(deltas_sec)), 3) if deltas_sec else None

        rs = {k: "" for k in fields}
        rs.update(
            row_type="summary",
            comparison=comp,
            new_method=new_m,
            ref_method=ref_m,
            dataset="ALL_6DS",
            seed="n=60",
            n_common=len(deltas_sec),
            n_earlier=len(earlier_l),
            n_tie=tie_cnt,
            n_later=len(later_l),
            n_newly_detected=len(newly_l),
            n_lost=len(lost_l),
            n_missed_both=len(missed_l),
            mean_delta_t_sec="" if mean_dt is None else mean_dt,
            median_delta_t_sec="" if med_dt is None else med_dt,
            min_delta_t_sec="" if min_dt is None else min_dt,
            max_delta_t_sec="" if max_dt is None else max_dt,
            detail_note=(
                "earlier=" + ";".join(f"{e['dataset']}:S{e['seed']}:{e['scene_id']}({e['delta_t_sec']:+.3f}s)" for e in earlier_l)
                + " | newly=" + ";".join(f"{n['dataset']}:S{n['seed']}:{n['scene_id']}(gt+{n['new_delay_s']:.3f}s)" for n in newly_l)
                + " | later=" + ";".join(f"{l['dataset']}:S{l['seed']}:{l['scene_id']}({l['delta_t_sec']:+.3f}s)" for l in later_l)
            ),
        )
        rows.append(rs)

        for nitem in newly_l:
            rn = {k: "" for k in fields}
            rn.update(
                row_type="newly_detected_detail",
                comparison=comp,
                new_method=new_m,
                ref_method=ref_m,
                dataset=nitem["dataset"],
                seed=nitem["seed"],
                scene_id=nitem["scene_id"],
                status="newly_detected",
                new_delay_from_gt_sec=nitem["new_delay_s"],
                new_first_node=nitem["new_node"],
            )
            rows.append(rn)

        delay_summary["pairs"][comp] = {
            "new_method": new_m,
            "ref_method": ref_m,
            "n_common": len(deltas_sec),
            "n_earlier": len(earlier_l),
            "n_tie": tie_cnt,
            "n_later": len(later_l),
            "n_newly_detected": len(newly_l),
            "n_lost": len(lost_l),
            "n_missed_both": len(missed_l),
            "mean_dt": mean_dt,
            "median_dt": med_dt,
            "min_dt": min_dt,
            "max_dt": max_dt,
            "earlier": earlier_l,
            "later": later_l,
            "newly_detected": newly_l,
            "lost": lost_l,
            "missed_both": missed_l,
        }

    # Explicit missed-scene清单 for the 3 final operating points + bases
    for mlabel in ("M", "M+G4_pair+G3_L", "B", "B+G4_pair+G3_L", "B+G3_L"):
        missed_items: list[dict[str, Any]] = []
        for ds in ALL_DATASETS:
            gb = gt_bundles[ds]
            for s in SEEDS:
                em_d = persisted_preds[(ds, s)]["predictions"][mlabel]
                for sn in gb["scen_names"]:
                    ts_h, _ = _first_scene_hit(em_d, gb["scen_map"][sn])
                    if ts_h is None:
                        missed_items.append({"dataset": ds, "seed": s, "scene_id": sn})
                        rm = {k: "" for k in fields}
                        rm.update(
                            row_type="missed_scene_list",
                            comparison=mlabel,
                            new_method=mlabel,
                            dataset=ds,
                            seed=s,
                            scene_id=sn,
                            status="missed",
                        )
                        rows.append(rm)
        delay_summary["missed_by_method"][mlabel] = missed_items

    _dump_csv(OUT_DIR / "delay.csv", fields, rows)
    return delay_summary


# ---------------------------------------------------------------------------
# Phase 5: Section 2 — Baseline Fairness & VELOX 0/0 Audit (baseline_audit.csv)
# ---------------------------------------------------------------------------
def build_baseline_audit_csv(manifest: dict[str, Any]) -> dict[str, Any]:
    """Read-only config audit (PM6 native velox.yml vs Stage 9B/8B) + 10-cell VELOX 0/0 check."""
    default_yml = yaml.safe_load((PM6_SRC / "config/default.yml").read_text(encoding="utf-8"))
    orthrus_yml = yaml.safe_load((PM6_SRC / "config/orthrus.yml").read_text(encoding="utf-8"))
    velox_yml = yaml.safe_load((PM6_SRC / "config/velox.yml").read_text(encoding="utf-8"))

    # Effective PM6 native velox.yml (velox -> orthrus -> default)
    native_num_epochs = int(orthrus_yml["training"]["num_epochs"])
    native_use_kmeans = bool(orthrus_yml["evaluation"]["node_evaluation"]["use_kmeans"])
    native_default_kmeans = bool(default_yml["evaluation"]["node_evaluation"]["use_kmeans"])
    native_emb_dim = int(orthrus_yml["featurization"]["emb_dim"])
    native_w2v_split = str(orthrus_yml["featurization"]["training_split"])
    native_thr_method = str(orthrus_yml["evaluation"]["node_evaluation"]["threshold_method"])
    native_alpha = float(orthrus_yml["evaluation"]["node_evaluation"]["max_val_loss"]["alpha"])
    native_bms = str(default_yml["evaluation"]["best_model_selection"])
    native_encoder = str(velox_yml["training"]["encoder"]["used_methods"])

    # Check which datasets have tuned_velox.yml in PM6
    tuned_avail = []
    tuned_missing = []
    for ds in ALL_DATASETS:
        p_t = PM6_SRC / "config/tuned_baselines" / ds.lower() / "tuned_velox.yml"
        if p_t.exists():
            tuned_avail.append(ds)
        else:
            tuned_missing.append(ds)

    # Scan ALL 30 VELOX unified run_config.yml & config_and_threshold.json to verify 100% uniformity!
    actual_sets: dict[str, set[Any]] = defaultdict(set)
    selected_epochs_by_ds: dict[str, list[int]] = defaultdict(list)
    velox_cell_dirs: dict[tuple[str, int], Path] = {}
    for ds in ALL_DATASETS:
        for s in SEEDS:
            if s == 0 and ds not in ("THEIA_E3", "THEIA_E5"):
                cdir = STAGE8_DIR / f"baselines_8b/cells/VELOX_{ds}_S0"
            else:
                cdir = STAGE9_DIR / f"baselines_9b/cells/VELOX_{ds}_S{s}"
            assert cdir.exists(), f"Missing VELOX unified cell dir: {cdir}"
            velox_cell_dirs[(ds, s)] = cdir
            rcfg = yaml.safe_load((cdir / "run_config.yml").read_text(encoding="utf-8"))
            cthr = json.loads((cdir / "config_and_threshold.json").read_text(encoding="utf-8"))
            cmd_str = str(cthr.get("cmd", ""))
            actual_sets["num_epochs"].add(int(rcfg["training"]["num_epochs"]))
            actual_sets["use_kmeans"].add(bool(rcfg["evaluation"]["node_evaluation"]["use_kmeans"]))
            actual_sets["tuned_flag"].add("--tuned" in cmd_str)
            actual_sets["emb_dim"].add(int(rcfg["featurization"]["emb_dim"]))
            actual_sets["training_split"].add(str(rcfg["featurization"]["training_split"]))
            actual_sets["threshold_method"].add(str(rcfg["evaluation"]["node_evaluation"]["threshold_method"]))
            actual_sets["max_val_alpha"].add(float(rcfg["evaluation"]["node_evaluation"]["max_val_loss"]["alpha"]))
            actual_sets["best_model_selection"].add(str(rcfg["evaluation"]["best_model_selection"]))
            actual_sets["encoder"].add(str(rcfg["training"]["encoder"]["used_methods"]))
            selected_epochs_by_ds[ds].append(int(cthr["selected_epoch"]))

    assert actual_sets["num_epochs"] == {8}
    assert actual_sets["use_kmeans"] == {False}
    assert actual_sets["tuned_flag"] == {False}
    assert actual_sets["emb_dim"] == {128}
    assert actual_sets["training_split"] == {"train"}
    assert actual_sets["threshold_method"] == {"max_val_loss"}
    assert actual_sets["best_model_selection"] == {"min_val_loss"}

    fields = [
        "section", "item_or_dataset", "seed",
        "pm6_native_velox_yml", "stage9b_actual_30cells", "classification",
        "selected_epoch", "val_threshold", "max_val_score",
        "max_test_score_exported", "max_test_score_eval_universe", "max_gt_test_score",
        "margin_test_vs_thr", "margin_gt_vs_thr",
        "max_test_le_val_threshold", "val_thr_eq_max_val", "n_test_gt_thr", "pred_binary_pos",
        "TP", "FP", "uuid_coverage_rate", "covered_gt_nodes", "adp_pidsmaker",
        "evidence_note",
    ]
    rows: list[dict[str, Any]] = []

    def _cfg_row(item: str, native_v: str, actual_v: str, cls: str, note: str) -> dict[str, Any]:
        r = {k: "" for k in fields}
        r.update(
            section="config_fairness",
            item_or_dataset=item,
            pm6_native_velox_yml=native_v,
            stage9b_actual_30cells=actual_v,
            classification=cls,
            evidence_note=note,
        )
        return r

    config_items = [
        _cfg_row(
            "training.encoder.used_methods",
            f"{native_encoder} (velox.yml)",
            "none (30/30 cells)",
            "OFFICIAL_DEFAULT",
            "Exact PM6 velox.yml linear-only encoder (_include_yml: orthrus, encoder=none).",
        ),
        _cfg_row(
            "training.num_epochs",
            f"{native_num_epochs} (via orthrus.yml; patience=3)",
            "8 (30/30 cells; CLI --training.num_epochs=8)",
            "UNIFIED_CROSS_DATASET_ALIGNMENT",
            "Reduced from 12 to 8 across all 6 datasets to unify Stage 8B/9B compute budget (CADETS_E5 ~1h/seed); note selected_epoch hits 7 (last of 0..7) on 26/30 cells and 3/5 on 4/30 cells.",
        ),
        _cfg_row(
            "evaluation.node_evaluation.use_kmeans",
            f"{native_use_kmeans} (via orthrus.yml; default.yml={native_default_kmeans})",
            "False (30/30 cells; CLI --evaluation.node_evaluation.use_kmeans=False)",
            "OFFICIAL_DEFAULT",
            "PM6 orthrus.yml explicitly sets use_kmeans=False to prevent test-time post-threshold K-means data snooping; Stage 9B locks it explicitly.",
        ),
        _cfg_row(
            "--tuned (per-dataset HP overlay)",
            f"False by default (tuned_velox.yml exists for {len(tuned_avail)}/6 datasets; missing: {','.join(tuned_missing)})",
            "False (30/30 cells; untuned velox.yml: lr=1e-4, hid=128, out=128)",
            "OFFICIAL_DEFAULT_AND_UNIFIED_ALIGNMENT",
            "Untuned is PM6 CLI default and required for zero-leakage cross-dataset uniformity: tuned_velox.yml is selected via test ADP sweeps and does not exist for CADETS_E5.",
        ),
        _cfg_row(
            "featurization.emb_dim & training_split (W2V)",
            f"emb_dim={native_emb_dim}, used_method=word2vec, training_split={native_w2v_split}, epochs=50 (via orthrus.yml)",
            "emb_dim=128, used_method=word2vec, training_split=train, epochs=50 (30/30 cells)",
            "OFFICIAL_DEFAULT",
            "Matches PM6 no-snooping orthrus.yml default (128d train-only NLTK Word2Vec); CLI explicitly locks --featurization.training_split=train and seed.",
        ),
        _cfg_row(
            "evaluation.node_evaluation.threshold_method",
            f"{native_thr_method} (alpha={native_alpha}, via orthrus.yml)",
            "max_val_loss (alpha=1.0, 30/30 cells)",
            "OFFICIAL_DEFAULT",
            "Exact official PM6 velox.yml/orthrus.yml thresholding rule (strictly val_max).",
        ),
        _cfg_row(
            "evaluation.best_model_selection",
            f"{native_bms} (via default.yml; uses test labels!)",
            "min_val_loss (30/30 cells; CLI --evaluation.best_model_selection=min_val_loss)",
            "UNIFIED_ZERO_LEAK_ALIGNMENT",
            "Overridden from default best_adp (which peeks at test attack labels to select epoch) to strict zero-leakage validation loss (min_val_loss).",
        ),
        _cfg_row(
            "splits & determinism",
            "PM6 built-in dataset date splits; deterministic=False",
            "benchmark_manifest.json strict-forward splits; deterministic=True (30/30 cells)",
            "UNIFIED_ZERO_LEAK_ALIGNMENT",
            "Aligned train/val/test date partitions across all 8 methods via stage8b_pm6_launcher.py and manifest SHA256 eval_universe.",
        ),
    ]
    rows.extend(config_items)

    # Load 30/30 VELOX ADP lookup from Stage 9B three_strong_5seed.csv (Stage 8B S0 unified_eval.json predates adp_pidsmaker)
    velox_adp_lookup: dict[tuple[str, int], float] = {}
    with (STAGE9_DIR / "three_strong_5seed.csv").open("r", encoding="utf-8") as fh:
        for r_ts in csv.DictReader(fh):
            if r_ts["row_type"] == "cell" and r_ts["method"] == "VELOX_UNIFIED" and r_ts.get("adp_pidsmaker", "") != "":
                velox_adp_lookup[(r_ts["dataset"], int(r_ts["seed"]))] = float(r_ts["adp_pidsmaker"])

    # Part B: 10-cell VELOX 0/0 threshold check on CADETS_E3 (S0..S4) & CLEARSCOPE_E3 (S0..S4)
    zero_cells: list[dict[str, Any]] = []
    all_10_verified = True
    for ds in ("CADETS_E3", "CLEARSCOPE_E3"):
        truth = load_dataset_truth(ds, manifest)
        eval_uuids = truth["eval_uuids"]
        gt_uuids = truth["gt_uuids"]
        for s in SEEDS:
            cdir = velox_cell_dirs[(ds, s)]
            with np.load(cdir / "node_preds.npz", allow_pickle=True) as z:
                val_thr = float(z["threshold_native"].item())
                val_scores = np.asarray(z["val_anomaly_score"], dtype=np.float64)
                test_scores = np.asarray(z["anomaly_score"], dtype=np.float64)
                test_uuids = np.asarray(z["node_uuid"], dtype=str)
                pred_bin = np.asarray(z["pred_binary"]).astype(bool)
                sel_ep = int(z["selected_epoch"].item())
            ev = json.loads((cdir / "unified_eval.json").read_text(encoding="utf-8"))
            pt = json.loads((cdir / "phase_telemetry.json").read_text(encoding="utf-8"))
            pt_thr = float(pt["export"]["threshold_native"])
            assert abs(val_thr - pt_thr) < 1e-6
            adp_val = velox_adp_lookup[(ds, s)]
            if "adp_pidsmaker" in ev:
                assert abs(float(ev["adp_pidsmaker"]) - adp_val) < 1e-5

            max_val = float(np.max(val_scores))
            max_test_exp = float(np.max(test_scores))
            in_eval = np.array([u in eval_uuids for u in test_uuids.tolist()], dtype=bool)
            in_gt = np.array([u in gt_uuids for u in test_uuids.tolist()], dtype=bool)
            max_test_eval = float(np.max(test_scores[in_eval]))
            max_gt_test = float(np.max(test_scores[in_gt]))
            n_gt_thr = int(np.sum(test_scores > val_thr))
            n_pred_pos = int(np.sum(pred_bin))
            le_ok = bool(max_test_exp <= val_thr and max_test_eval <= val_thr and max_gt_test <= val_thr)
            thr_eq_val = bool(abs(val_thr - max_val) < 1e-6)
            assert le_ok and thr_eq_val and n_gt_thr == 0 and n_pred_pos == 0 and int(ev["TP"]) == 0 and int(ev["FP"]) == 0
            if not (le_ok and thr_eq_val):
                all_10_verified = False

            rec = {
                "dataset": ds,
                "seed": s,
                "selected_epoch": sel_ep,
                "val_threshold": round(val_thr, 6),
                "max_val_score": round(max_val, 6),
                "max_test_score_exported": round(max_test_exp, 6),
                "max_test_score_eval_universe": round(max_test_eval, 6),
                "max_gt_test_score": round(max_gt_test, 6),
                "margin_test_vs_thr": round(val_thr - max_test_exp, 6),
                "margin_gt_vs_thr": round(val_thr - max_gt_test, 6),
                "max_test_le_val_threshold": le_ok,
                "val_thr_eq_max_val": thr_eq_val,
                "n_test_gt_thr": n_gt_thr,
                "pred_binary_pos": n_pred_pos,
                "TP": int(ev["TP"]),
                "FP": int(ev["FP"]),
                "uuid_coverage_rate": float(ev["uuid_coverage_rate"]),
                "covered_gt_nodes": int(ev["covered_gt_nodes"]),
                "adp_pidsmaker": adp_val,
            }
            zero_cells.append(rec)
            r = {k: "" for k in fields}
            r.update(
                section="velox_zero_alarm_10cells",
                item_or_dataset=ds,
                seed=s,
                classification="VERIFIED_GENUINE_MAX_TEST_LE_VAL_MAX",
                **{k: rec[k] for k in rec if k in fields and k not in ("dataset", "seed")},
                evidence_note=(
                    f"source={cdir.relative_to(MSTC_ROOT)}; max(test)={max_test_exp:.6f} <= val_max={val_thr:.6f} "
                    f"(margin={val_thr - max_test_exp:.6f}, gt_margin={val_thr - max_gt_test:.6f}); 0 alerts confirmed genuine."
                ),
            )
            rows.append(r)

    _dump_csv(OUT_DIR / "baseline_audit.csv", fields, rows)
    return {
        "config_items": config_items,
        "zero_cells": zero_cells,
        "all_10_verified": all_10_verified,
        "tuned_avail": tuned_avail,
        "tuned_missing": tuned_missing,
        "selected_epochs_by_ds": dict(selected_epochs_by_ds),
    }


# ---------------------------------------------------------------------------
# Phase 6: ablation.csv & ablation.tex (3 Single-Factor Groups + Separate Oracle Table)
# ---------------------------------------------------------------------------
def build_ablation_deliverables(
    eval_9g_cells: dict[tuple[str, int], dict[str, Any]],
    ablation_ref_evals: dict[tuple[str, int], dict[str, dict[str, Any]]],
    core_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build ablation.csv and ablation.tex (3 single-factor groups + 9A stream_P + separate Oracle ΔFP<=100 table)."""
    # Build cell maps for reference methods
    def _ref_map(rkey: str) -> dict[tuple[str, int], dict[str, Any]]:
        return {(ds, s): ablation_ref_evals[(ds, s)][rkey] for ds in ALL_DATASETS for s in SEEDS}

    def _core_map(bn: str, rkey: str) -> dict[tuple[str, int], dict[str, Any]]:
        return {(ds, s): eval_9g_cells[(ds, s)]["eval_by_base"][bn][rkey] for ds in ALL_DATASETS for s in SEEDS}

    cmap_peer = _ref_map("stream_cc_prev1s_peer")
    cmap_bc = _ref_map("B_union_C")
    cmap_sp = _ref_map("stream_P_closed")
    cmap_M = _core_map("M", "BASE")
    cmap_B = _core_map("B", "BASE")

    # Group specs: (group_id, group_desc, method_label, tex_label, cell_map, ref_label, ref_map, factor_note)
    ab_specs = [
        # Group 1: validates wq_2win
        ("G1_wq_2win", "Factor 1: wq_2win", "stream_cc_prev1s_peer", r"$\mathrm{Base\ w/o\ }wq_{\text{2win}}$ (\texttt{peer})", cmap_peer, "stream_cc_prev1s_peer", cmap_peer, "Control (no wq_2win)"),
        ("G1_wq_2win", "Factor 1: wq_2win", "M", r"$M = \texttt{peer} \cup wq_{\text{2win}}$", cmap_M, "stream_cc_prev1s_peer", cmap_peer, "+wq_2win (+6 TP, +116 FP, +6 scenes)"),
        # Group 2: validates peer
        ("G2_peer", "Factor 2: peer", "B_union_C", r"$B \cup C$ (w/o \texttt{peer})", cmap_bc, "B_union_C", cmap_bc, "Control (unfiltered C)"),
        ("G2_peer", "Factor 2: peer", "M", r"$M = B \cup (C \cap \texttt{peer})$", cmap_M, "B_union_C", cmap_bc, "+peer (-3 TP, -38 FP, worst FP 131->125)"),
        # Group 3a: M four rows (G4_pair, G3_L, joint)
        ("G3_M_rescue", "Factor 3a: Rescue on M", "M", r"$M$ (base)", cmap_M, "M", cmap_M, "Main base"),
        ("G3_M_rescue", "Factor 3a: Rescue on M", "M+G4_pair", r"$M + \mathrm{G4\_pair}$", _core_map("M", "G4_pair"), "M", cmap_M, "+G4_pair (compact comp rescue)"),
        ("G3_M_rescue", "Factor 3a: Rescue on M", "M+G3_L", r"$M + \mathrm{G3\_L}$", _core_map("M", "G3_L"), "M", cmap_M, "+G3_L (activity residual rescue)"),
        ("G3_M_rescue", "Factor 3a: Rescue on M", "M+G4_pair+G3_L", r"\methodMain{} ($M + \mathrm{G4\_pair} + \mathrm{G3\_L}$)", _core_map("M", "G4_pair+G3_L"), "M", cmap_M, "Main system (joint union)"),
        # Group 3b: B four rows (G4_pair, G3_L, joint)
        ("G3_B_rescue", "Factor 3b: Rescue on B", "B", r"$B$ (low-FP base)", cmap_B, "B", cmap_B, "Low-FP base (worst FP=33)"),
        ("G3_B_rescue", "Factor 3b: Rescue on B", "B+G4_pair", r"$B + \mathrm{G4\_pair}$", _core_map("B", "G4_pair"), "B", cmap_B, "+G4_pair on B"),
        ("G3_B_rescue", "Factor 3b: Rescue on B", "B+G3_L", r"$B + \mathrm{G3\_L}$ (worst-FP ctrl)", _core_map("B", "G3_L"), "B", cmap_B, "+G3_L on B (preserves worst FP=33)"),
        ("G3_B_rescue", "Factor 3b: Rescue on B", "B+G4_pair+G3_L", r"\methodLowFP{} ($B + \mathrm{G4\_pair} + \mathrm{G3\_L}$)", _core_map("B", "G4_pair+G3_L"), "B", cmap_B, "Low-FP operating point (joint union)"),
        # Historical reference: Stage 9A stream_P
        ("REF_9A", "Historical Ref (Stage 9A)", "stream_P_9A", r"Stage 9A \texttt{stream\_P} (hist.\ ref.)", cmap_sp, "stream_P_9A", cmap_sp, "Stage 9A streaming baseline (243/733, 47/60)"),
    ]

    ab_fields = [
        "row_type", "group_id", "group_desc", "method", "ref_method",
        "TP_sum", "FP_sum", "dTP_vs_ref", "dFP_vs_ref", "pooled_Precision",
        "Precision_macro_mean", "Precision_macro_std",
        "Recall_macro_mean", "Recall_macro_std",
        "F1_macro_mean", "F1_macro_std",
        "MCC_macro_mean", "MCC_macro_std",
        "paired_dMCC_vs_ref_mean", "paired_dMCC_vs_ref_std", "seed_wtl_vs_ref",
        "worst_FP", "hit_cells", "scenes_hit",
        "oracle_base", "oracle_pool", "oracle_grouping", "oracle_objective", "oracle_ranking",
        "oracle_dTP", "oracle_dFP", "oracle_MCC", "oracle_final_TP", "oracle_final_FP", "oracle_scenes",
        "note",
    ]
    ab_rows: list[dict[str, Any]] = []
    ab_computed: list[dict[str, Any]] = []

    for gid, gdesc, mname, tex_lbl, cmap, rname, rmap, note in ab_specs:
        sm = _summarize_method_30(cmap, rmap)
        ab_computed.append({
            "group_id": gid, "group_desc": gdesc, "method": mname, "tex_label": tex_lbl,
            "ref_method": rname, "summary": sm, "note": note,
        })
        r = {k: "" for k in ab_fields}
        r.update(
            row_type="ablation",
            group_id=gid,
            group_desc=gdesc,
            method=mname,
            ref_method=rname,
            TP_sum=sm["tp_total"],
            FP_sum=sm["fp_total"],
            dTP_vs_ref=sm["dtp_total"],
            dFP_vs_ref=sm["dfp_total"],
            pooled_Precision=round(sm["pooled_precision"], 6),
            Precision_macro_mean=round(sm["prec_ms"][0], 6),
            Precision_macro_std=round(sm["prec_ms"][1], 6),
            Recall_macro_mean=round(sm["rec_ms"][0], 6),
            Recall_macro_std=round(sm["rec_ms"][1], 6),
            F1_macro_mean=round(sm["f1_ms"][0], 6),
            F1_macro_std=round(sm["f1_ms"][1], 6),
            MCC_macro_mean=round(sm["mcc_ms"][0], 6),
            MCC_macro_std=round(sm["mcc_ms"][1], 6),
            paired_dMCC_vs_ref_mean=round(sm["dmcc_ms"][0], 6),
            paired_dMCC_vs_ref_std=round(sm["dmcc_ms"][1], 6),
            seed_wtl_vs_ref=f"{sm['seed_wtl'][0]}/{sm['seed_wtl'][1]}/{sm['seed_wtl'][2]}",
            worst_FP=sm["worst_fp"],
            hit_cells=f"{sm['hit_cells']}/30",
            scenes_hit=f"{sm['scenes_hit']}/{sm['scenes_total']}",
            note=note,
        )
        ab_rows.append(r)

    # Separate Oracle Table from Stage 9G oracle_recall_budget.csv (ΔFP <= 100, union5_stream)
    # CRITICAL: Each (ΔTP, ΔFP, MCC) triple is taken strictly from ONE SINGLE ROW!
    oracle_raw: list[dict[str, Any]] = []
    with (STAGE9G_V1_DIR / "oracle_recall_budget.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if int(row["budget_dFP"]) == 100 and row["pool"] == "union5_stream":
                oracle_raw.append(row)

    oracle_best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for bn in ("M", "B"):
        for grp in ("global_1", "by_dataset_6", "per_cell_30"):
            for obj in ("tp", "mcc"):
                cands = [
                    x for x in oracle_raw
                    if x["base"] == bn and x["grouping"] == grp and x["objective"] == obj
                ]
                assert len(cands) == 4, f"Expected 4 rankings for Oracle {bn} {grp} {obj}, got {len(cands)}"
                if obj == "tp":
                    best_row = max(
                        cands,
                        key=lambda x: (int(x["inc_TP"]), -int(x["inc_FP"]), float(x["macro_MCC"]), int(x["final_scenes"])),
                    )
                else:
                    best_row = max(
                        cands,
                        key=lambda x: (float(x["macro_MCC"]), int(x["inc_TP"]), -int(x["inc_FP"]), int(x["final_scenes"])),
                    )
                oracle_best[(bn, grp, obj)] = best_row
                r = {k: "" for k in ab_fields}
                r.update(
                    row_type="oracle_dfp100_best",
                    group_id=f"ORACLE_{bn}_{grp}",
                    group_desc=f"Oracle ΔFP<=100 ({bn}, {grp})",
                    method=f"Oracle_{bn}_{grp}_{obj}opt",
                    oracle_base=bn,
                    oracle_pool="union5_stream",
                    oracle_grouping=grp,
                    oracle_objective=obj,
                    oracle_ranking=best_row["ranking"],
                    oracle_dTP=int(best_row["inc_TP"]),
                    oracle_dFP=int(best_row["inc_FP"]),
                    oracle_MCC=round(float(best_row["macro_MCC"]), 6),
                    oracle_final_TP=int(best_row["final_TP"]),
                    oracle_final_FP=int(best_row["final_FP"]),
                    oracle_scenes=f"{int(best_row['final_scenes'])}/60",
                    note="Single-row exact DP triple (dTP, dFP, MCC) from 9G oracle_recall_budget.csv (budget_dFP<=100)",
                )
                ab_rows.append(r)

    _dump_csv(OUT_DIR / "ablation.csv", ab_fields, ab_rows)

    # --- Write ablation.tex (2 cleanly separated booktabs tables: Table A = Ablation, Table B = Oracle) ---
    tex_lines = [
        "% Auto-generated by freeze_9g.py (Stage 9G Freeze — strictly read-only on historical caches)",
        "% Required packages: booktabs",
        r"\providecommand{\methodMain}{MSTC-PIDS}",
        r"\providecommand{\methodLowFP}{MSTC-PIDS-LowFP}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Single-factor ablations on 6 DARPA TC datasets $\times$ 5 seeds (30 cells, 60 attack scenarios). Macro metrics average equally across the 6 datasets per seed and then report mean$\pm$std across 5 seeds. $\Delta\mathrm{MCC}$ and 5-seed W/T/L are paired against each group's control row.}",
        r"\label{tab:ablation}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Variant & $\sum$TP/$\sum$FP & Pooled P & Macro MCC & $\Delta$MCC (5s W/T/L) & Worst FP & Cells & Scenes \\",
        r"\midrule",
    ]

    group_headers = {
        "G1_wq_2win": r"\multicolumn{8}{l}{\textit{Group 1: Effect of $wq_{\text{2win}}$ (two-window weak-query confirmation)}} \\",
        "G2_peer": r"\multicolumn{8}{l}{\textit{Group 2: Effect of \texttt{peer} (cross-channel component confirmation)}} \\",
        "G3_M_rescue": r"\multicolumn{8}{l}{\textit{Group 3a: Streaming recall-rescue on main base $M$}} \\",
        "G3_B_rescue": r"\multicolumn{8}{l}{\textit{Group 3b: Streaming recall-rescue on low-FP base $B$}} \\",
        "REF_9A": r"\multicolumn{8}{l}{\textit{Historical Reference (Stage 9A)}} \\",
    }
    prev_g = None
    for item in ab_computed:
        gid = item["group_id"]
        if gid != prev_g:
            if prev_g is not None:
                tex_lines.append(r"\midrule")
            tex_lines.append(group_headers[gid])
            prev_g = gid
        sm = item["summary"]
        is_ctrl = (item["method"] == item["ref_method"])
        dm_v = _nz(sm["dmcc_ms"][0], 4)
        dm_num = f"{dm_v:.4f}" if dm_v == 0.0 else f"{dm_v:+.4f}"
        dm_s = "---" if is_ctrl else f"{dm_num} ({sm['seed_wtl'][0]}/{sm['seed_wtl'][1]}/{sm['seed_wtl'][2]})"
        lbl = item["tex_label"]
        if item["method"] in ("M+G4_pair+G3_L", "B+G4_pair+G3_L"):
            mcc_s = r"\textbf{" + _fmt_ms_tex(*sm["mcc_ms"], 4) + "}"
        else:
            mcc_s = _fmt_ms_tex(*sm["mcc_ms"], 4)
        tex_lines.append(
            f"{lbl} & {sm['tp_total']}/{sm['fp_total']} & {sm['pooled_precision']:.4f} & {mcc_s} & {dm_s} & "
            f"{sm['worst_fp']} & {sm['hit_cells']}/30 & {sm['scenes_hit']}/60 \\\\"
        )

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Post-hoc Oracle upper bounds on \texttt{union5\_stream} under budget $\Delta\mathrm{FP} \le 100$ (30 cells). Each $(\Delta\mathrm{TP}, \Delta\mathrm{FP}, \mathrm{MCC})$ triple is taken from a single DP frontier row for the respective objective (TP-optimal vs.\ MCC-optimal; best among causal prefix rankings $\{R_{\text{act05}}, R, A, J\}$).}",
        r"\label{tab:oracle_budget100}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\footnotesize",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Base & Grouping & \multicolumn{2}{c}{TP-Optimal Row ($\Delta$TP, $\Delta$FP, MCC)} & \multicolumn{2}{c}{MCC-Optimal Row ($\Delta$TP, $\Delta$FP, MCC)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r" & & Rank & $(\Delta\mathrm{TP}, \Delta\mathrm{FP}, \mathrm{MCC})$ [Sc.] & Rank & $(\Delta\mathrm{TP}, \Delta\mathrm{FP}, \mathrm{MCC})$ [Sc.] \\",
        r"\midrule",
    ])
    for bi, bn in enumerate(("M", "B")):
        if bi > 0:
            tex_lines.append(r"\midrule")
        for grp, glbl in (
            ("global_1", r"\texttt{global\_1} (1 cut)"),
            ("by_dataset_6", r"\texttt{by\_dataset\_6} (6 cuts)"),
            ("per_cell_30", r"\texttt{per\_cell\_30} (30 cuts)"),
        ):
            rt = oracle_best[(bn, grp, "tp")]
            rm = oracle_best[(bn, grp, "mcc")]
            tex_lines.append(
                f"${bn}$ & {glbl} & \\texttt{{{rt['ranking']}}} & "
                f"$(+{int(rt['inc_TP'])},\, +{int(rt['inc_FP'])},\, {float(rt['macro_MCC']):.4f})$ [{int(rt['final_scenes'])}/60] & "
                f"\\texttt{{{rm['ranking']}}} & "
                f"$(+{int(rm['inc_TP'])},\, +{int(rm['inc_FP'])},\, {float(rm['macro_MCC']):.4f})$ [{int(rm['final_scenes'])}/60] \\\\"
            )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])
    _atomic_write_text(OUT_DIR / "ablation.tex", "\n".join(tex_lines))

    return {"ablation_items": ab_computed, "oracle_best": oracle_best}


# ---------------------------------------------------------------------------
# Phase 7: ranking.csv, main_s0.tex, paired_5seed.tex (Asserting 30/30!)
# ---------------------------------------------------------------------------
def build_main_paired_and_ranking(
    eval_9g_cells: dict[tuple[str, int], dict[str, Any]],
    core_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Load Stage 9B S0 + 30/30 ORTHRUS/VELOX + Stage 9D R_activity05, assert 30/30 completeness,
    and write ranking.csv, main_s0.tex, and paired_5seed.tex.
    """
    # 1. Load Stage 9B unified_8methods_s0.csv (7 baselines on S0)
    s0_bl: dict[tuple[str, str], dict[str, Any]] = {}
    with (STAGE9_DIR / "unified_8methods_s0.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["method"] in BASELINES_7:
                s0_bl[(r["method"], r["dataset"])] = {
                    "TP": int(r["TP"]),
                    "FP": int(r["FP"]),
                    "Precision": float(r["Precision"]),
                    "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]),
                    "MCC": float(r["MCC"]),
                    "scenes": int(r["n_scenarios_detected"]),
                    "scenes_total": int(r["n_scenarios_total"]),
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": float(r["oracle_mcc"]),
                }
    for bl in BASELINES_7:
        for ds in ALL_DATASETS:
            assert (bl, ds) in s0_bl, f"Missing S0 baseline cell: {bl} {ds}"

    # 2. Load Stage 9B three_strong_5seed.csv (ORTHRUS & VELOX_UNIFIED 30/30 cells!)
    bl_5s: dict[str, dict[tuple[str, int], dict[str, Any]]] = {"ORTHRUS": {}, "VELOX_UNIFIED": {}}
    with (STAGE9_DIR / "three_strong_5seed.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["method"] in ("ORTHRUS", "VELOX_UNIFIED") and r["TP"] != "":
                ds = r["dataset"]
                s = int(r["seed"])
                bl_5s[r["method"]][(ds, s)] = {
                    "tp": int(r["TP"]),
                    "fp": int(r["FP"]),
                    "fn": int(r["n_gt_active"]) - int(r["TP"]),
                    "tn": int(r["eval_universe"]) - int(r["n_gt_active"]) - int(r["FP"]),
                    "precision": float(r["Precision"]),
                    "recall": float(r["Recall"]),
                    "f1": float(r["F1"]),
                    "mcc": float(r["MCC"]),
                    "scenes": int(r["n_scenarios_detected"]),
                    "scenes_total": int(r["n_scenarios_total"]),
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                }

    # HARD 30/30 COMPLETENESS ASSERTIONS!
    for m_chk in ("ORTHRUS", "VELOX_UNIFIED"):
        assert len(bl_5s[m_chk]) == 30, f"{m_chk} is NOT 30/30: got {len(bl_5s[m_chk])}"
        for ds in ALL_DATASETS:
            for s in SEEDS:
                assert (ds, s) in bl_5s[m_chk], f"Missing {m_chk} ({ds}, S{s})"
    assert len(eval_9g_cells) == 30

    # 3. Load Stage 9D R_activity05 shared ranking (30/30 cells)
    r_act05: dict[tuple[str, int], dict[str, float]] = {}
    with (STAGE9D_DIR / "adp_ablation30.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r["score_name"] == "R_activity05":
                r_act05[(r["dataset"], int(r["seed"]))] = {
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": float(r["oracle_mcc"]),
                }
    assert len(r_act05) == 30

    # 4. Build ranking.csv (R_activity05 + 7 baselines)
    rk_fields = [
        "row_type", "method", "ranking_name", "dataset", "seed", "seed_coverage",
        "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc", "note",
    ]
    rk_rows: list[dict[str, Any]] = []
    ranking_macros: dict[str, dict[str, Any]] = {}

    # Helper to emit ranking rows for a method
    def _emit_ranking(method: str, rname: str, cells_dict: dict[tuple[str, int], dict[str, float]], note: str) -> None:
        seeds_present = sorted({s for (_, s) in cells_dict})
        n_cells = len(cells_dict)
        for ds in ALL_DATASETS:
            ds_seeds = [s for s in SEEDS if (ds, s) in cells_dict]
            for s in ds_seeds:
                v = cells_dict[(ds, s)]
                rk_rows.append({
                    "row_type": "cell", "method": method, "ranking_name": rname,
                    "dataset": ds, "seed": s, "seed_coverage": f"{len(ds_seeds)}/5",
                    "adp_pidsmaker": round(v["adp_pidsmaker"], 6),
                    "adp_tie_safe": round(v["adp_tie_safe"], 6),
                    "ap_full": round(v["ap_full"], 6),
                    "oracle_mcc": "" if v.get("oracle_mcc") is None else round(v["oracle_mcc"], 6),
                    "note": note,
                })
            if len(ds_seeds) > 1:
                adp_ms = _mean_std([cells_dict[(ds, s)]["adp_pidsmaker"] for s in ds_seeds])
                ts_ms = _mean_std([cells_dict[(ds, s)]["adp_tie_safe"] for s in ds_seeds])
                ap_ms = _mean_std([cells_dict[(ds, s)]["ap_full"] for s in ds_seeds])
                rk_rows.append({
                    "row_type": "dataset_mean_std", "method": method, "ranking_name": rname,
                    "dataset": ds, "seed": f"n={len(ds_seeds)}/5", "seed_coverage": f"{len(ds_seeds)}/5",
                    "adp_pidsmaker": _fmt_ms(*adp_ms, 6),
                    "adp_tie_safe": _fmt_ms(*ts_ms, 6),
                    "ap_full": _fmt_ms(*ap_ms, 6),
                    "oracle_mcc": "",
                    "note": note,
                })
        # S0 macro
        s0_adp = float(np.mean([cells_dict[(ds, 0)]["adp_pidsmaker"] for ds in ALL_DATASETS]))
        s0_ts = float(np.mean([cells_dict[(ds, 0)]["adp_tie_safe"] for ds in ALL_DATASETS]))
        s0_ap = float(np.mean([cells_dict[(ds, 0)]["ap_full"] for ds in ALL_DATASETS]))
        rk_rows.append({
            "row_type": "macro_6ds_s0", "method": method, "ranking_name": rname,
            "dataset": "MACRO_6DS", "seed": 0, "seed_coverage": "6/30" if n_cells == 6 else f"{n_cells}/30",
            "adp_pidsmaker": round(s0_adp, 6),
            "adp_tie_safe": round(s0_ts, 6),
            "ap_full": round(s0_ap, 6),
            "oracle_mcc": "",
            "note": f"S0 equal-weight 6-ds macro; {note}",
        })
        info: dict[str, Any] = {
            "s0_adp": s0_adp, "s0_ts": s0_ts, "s0_ap": s0_ap, "n_cells": n_cells,
            "n_seeds": len(seeds_present),
        }
        if len(seeds_present) == 5 and n_cells == 30:
            adp_5 = [float(np.mean([cells_dict[(ds, s)]["adp_pidsmaker"] for ds in ALL_DATASETS])) for s in SEEDS]
            ts_5 = [float(np.mean([cells_dict[(ds, s)]["adp_tie_safe"] for ds in ALL_DATASETS])) for s in SEEDS]
            ap_5 = [float(np.mean([cells_dict[(ds, s)]["ap_full"] for ds in ALL_DATASETS])) for s in SEEDS]
            info["adp_5s_ms"] = _mean_std(adp_5)
            info["ts_5s_ms"] = _mean_std(ts_5)
            info["ap_5s_ms"] = _mean_std(ap_5)
            rk_rows.append({
                "row_type": "macro_6ds_5seed", "method": method, "ranking_name": rname,
                "dataset": "MACRO_6DS", "seed": "n=5/5", "seed_coverage": "30/30",
                "adp_pidsmaker": _fmt_ms(*info["adp_5s_ms"], 6),
                "adp_tie_safe": _fmt_ms(*info["ts_5s_ms"], 6),
                "ap_full": _fmt_ms(*info["ap_5s_ms"], 6),
                "oracle_mcc": "",
                "note": f"5-seed equal-weight 6-ds macro; {note}",
            })
        ranking_macros[method] = info

    # Also read oracle_mcc for ORTHRUS & VELOX_UNIFIED from adp.csv
    adp_oracle_lookup: dict[tuple[str, str, int], float] = {}
    with (STAGE9_DIR / "adp.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cell" and r.get("oracle_mcc", "") != "":
                adp_oracle_lookup[(r["method"], r["dataset"], int(r["seed"]))] = float(r["oracle_mcc"])

    for bl in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS"):
        d_c = {(ds, 0): s0_bl[(bl, ds)] for ds in ALL_DATASETS}
        _emit_ranking(bl, f"{bl} anomaly_score (PM6 B1)", d_c, "Stage 7/8B S0 only (6/30 cells)")

    for bl, csv_m, rname, note in (
        ("ORTHRUS", "ORTHRUS", "ORTHRUS node_max_score (VMO)", "Native ORTHRUS VMO (30/30 cells)"),
        ("VELOX_UNIFIED", "VELOX_UNIFIED", "VELOX anomaly_score (PM6 unified)", "Stage 8B/9B Unified PM6 velox.yml (30/30 cells)"),
    ):
        d_c = {
            (ds, s): {
                "adp_pidsmaker": bl_5s[csv_m][(ds, s)]["adp_pidsmaker"],
                "adp_tie_safe": bl_5s[csv_m][(ds, s)]["adp_tie_safe"],
                "ap_full": bl_5s[csv_m][(ds, s)]["ap_full"],
                "oracle_mcc": adp_oracle_lookup.get((csv_m, ds, s)),
            }
            for ds in ALL_DATASETS
            for s in SEEDS
        }
        _emit_ranking(bl, rname, d_c, note)

    _emit_ranking(
        "MSTC_R_activity05",
        "R_activity05 (shared ranking reused from Stage 9D)",
        r_act05,
        "Shared continuous ranking for \\methodMain and \\methodLowFP (30/30 cells, reused from 9D adp_ablation30.csv)",
    )
    _dump_csv(OUT_DIR / "ranking.csv", rk_fields, rk_rows)

    # 5. Build main_s0.tex (6 datasets S0, 8 methods 9 rows: 7 baselines + \methodMain + \methodLowFP)
    s0_tex = [
        "% Auto-generated by freeze_9g.py (Stage 9G Freeze — S0 8-method 9-row unified main table)",
        "% Required packages: booktabs",
        r"\providecommand{\methodMain}{MSTC-PIDS}",
        r"\providecommand{\methodLowFP}{MSTC-PIDS-LowFP}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Node-level attack detection on common seed \texttt{S0} across all 6 DARPA TC datasets (8 methods, 9 rows; strict-forward splits, identical canonical \texttt{eval\_universe}). Per-dataset columns report MCC; \textbf{Macro MCC}, \textbf{ADP} (PIDSMaker 6.0.0), and \textbf{AP} are equal-weight averages over the 6 datasets. \methodMain{} and \methodLowFP{} share the continuous ranking $R_{\text{act05}}$.}",
        r"\label{tab:main_s0}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        r"Method & THEIA-E3 & CADETS-E3 & CLEAR-E3 & THEIA-E5 & CADETS-E5 & CLEAR-E5 & Macro MCC & $\sum$TP/$\sum$FP & Pooled P & Sc. & ADP & AP \\",
        r"\midrule",
    ]

    # Collect all 9 rows for bolding best MCC / ADP / AP
    s0_table_rows: list[dict[str, Any]] = []
    for bl in BASELINES_7:
        rk_key = "VELOX_UNIFIED" if bl == "VELOX" else bl
        disp = r"VELOX$^\dagger$" if bl == "VELOX" else bl
        ds_mccs = [s0_bl[(bl, ds)]["MCC"] for ds in ALL_DATASETS]
        tp_s = sum(s0_bl[(bl, ds)]["TP"] for ds in ALL_DATASETS)
        fp_s = sum(s0_bl[(bl, ds)]["FP"] for ds in ALL_DATASETS)
        sc_s = sum(s0_bl[(bl, ds)]["scenes"] for ds in ALL_DATASETS)
        s0_table_rows.append({
            "disp": disp,
            "is_ours": False,
            "ds_mccs": ds_mccs,
            "macro_mcc": float(np.mean(ds_mccs)),
            "tp": tp_s,
            "fp": fp_s,
            "pooled_p": (tp_s / (tp_s + fp_s)) if (tp_s + fp_s) > 0 else 0.0,
            "scenes": sc_s,
            "adp": ranking_macros[rk_key]["s0_adp"],
            "ap": ranking_macros[rk_key]["s0_ap"],
        })

    for lbl, disp in (("M+G4_pair+G3_L", r"\methodMain{}"), ("B+G4_pair+G3_L", r"\methodLowFP{}")):
        bn = "M" if lbl.startswith("M") else "B"
        rkey = "G4_pair+G3_L"
        ds_mccs = [float(eval_9g_cells[(ds, 0)]["eval_by_base"][bn][rkey]["mcc"]) for ds in ALL_DATASETS]
        sm = core_summaries[lbl]
        s0_table_rows.append({
            "disp": disp,
            "is_ours": True,
            "ds_mccs": ds_mccs,
            "macro_mcc": sm["s0_mcc"],
            "tp": sm["s0_tp"],
            "fp": sm["s0_fp"],
            "pooled_p": sm["s0_pooled_prec"],
            "scenes": sm["s0_scenes"],
            "adp": ranking_macros["MSTC_R_activity05"]["s0_adp"],
            "ap": ranking_macros["MSTC_R_activity05"]["s0_ap"],
        })

    best_ds_mcc = [max(r["ds_mccs"][i] for r in s0_table_rows) for i in range(6)]
    best_macro = max(r["macro_mcc"] for r in s0_table_rows)
    best_adp = max(r["adp"] for r in s0_table_rows)
    best_ap = max(r["ap"] for r in s0_table_rows)

    for idx, r in enumerate(s0_table_rows):
        if idx == 7:
            s0_tex.append(r"\midrule")
        ds_cells = []
        for i, v in enumerate(r["ds_mccs"]):
            s_v = f"{_nz(v, 4):.4f}"
            if abs(v - best_ds_mcc[i]) < 1e-9:
                s_v = r"\textbf{" + s_v + "}"
            ds_cells.append(s_v)
        m_s = f"{r['macro_mcc']:.4f}"
        if abs(r["macro_mcc"] - best_macro) < 1e-9:
            m_s = r"\textbf{" + m_s + "}"
        adp_s = f"{r['adp']:.4f}"
        if abs(r["adp"] - best_adp) < 1e-9:
            adp_s = r"\textbf{" + adp_s + "}"
        ap_s = f"{r['ap']:.4f}"
        if abs(r["ap"] - best_ap) < 1e-9:
            ap_s = r"\textbf{" + ap_s + "}"
        s0_tex.append(
            f"{r['disp']} & "
            + " & ".join(ds_cells)
            + f" & {m_s} & {r['tp']}/{r['fp']} & {r['pooled_p']:.4f} & {r['scenes']}/12 & {adp_s} & {ap_s} \\\\"
        )

    s0_tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^\dagger$Unified PIDSMaker 6.0.0 \texttt{velox.yml} (untuned, 8 epochs, \texttt{min\_val\_loss}, train-only 128d W2V, \texttt{max\_val\_loss}, \texttt{use\_kmeans=False}). PM6 native R10 covers 98.06\% (68/72 GT) on CADETS-E3 and 99.01\% (123/123 GT) on CADETS-E5; uncovered nodes are scored as negative in the fixed \texttt{eval\_universe}.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    _atomic_write_text(OUT_DIR / "main_s0.tex", "\n".join(s0_tex))

    # 6. Build paired_5seed.tex (Full 30/30 6-ds x 5-seed three-strong paired final table)
    orth_summ = _summarize_method_30(bl_5s["ORTHRUS"], bl_5s["ORTHRUS"])
    velx_summ = _summarize_method_30(bl_5s["VELOX_UNIFIED"], bl_5s["VELOX_UNIFIED"])

    def _paired_vs_baseline(m_lbl: str, bl_summ: dict[str, Any]) -> dict[str, Any]:
        sm = core_summaries[m_lbl]
        diffs = [a - b for a, b in zip(sm["seed_mcc"], bl_summ["seed_mcc"])]
        ratio = sm["mcc_ms"][0] / bl_summ["mcc_ms"][0] if bl_summ["mcc_ms"][0] > 0 else float("inf")
        return {
            "dmcc_ms": _mean_std(diffs),
            "ratio": ratio,
            "wtl": _wtl(diffs),
            "seed_diffs": diffs,
        }

    paired_stats: dict[str, dict[str, Any]] = {}
    for m_lbl in ("M+G4_pair+G3_L", "B+G4_pair+G3_L", "B+G3_L"):
        paired_stats[m_lbl] = {
            "vs_ORTHRUS": _paired_vs_baseline(m_lbl, orth_summ),
            "vs_VELOX": _paired_vs_baseline(m_lbl, velx_summ),
        }

    p5_tex = [
        "% Auto-generated by freeze_9g.py (Stage 9G Freeze — Full 30/30 6-dataset x 5-seed Paired Final Table)",
        "% Required packages: booktabs",
        r"\providecommand{\methodMain}{MSTC-PIDS}",
        r"\providecommand{\methodLowFP}{MSTC-PIDS-LowFP}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 30/30 (6 DARPA TC datasets $\times$ 5 seeds) three-strong paired comparison. Panel (a) reports per-dataset 5-seed MCC (mean$\pm$std), 6-dataset equal-weight macro MCC (mean$\pm$cross-seed std), cumulative TP/FP, pooled Precision, worst-cell FP, and scenario hits (/60). Panel (b) reports paired 5-seed $\Delta\mathrm{MCC}$, multiplicative gain, and 5-seed W/T/L against ORTHRUS and unified VELOX, alongside 5-seed continuous ranking metrics.}",
        r"\label{tab:paired_5seed}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{12}{l}{\textbf{(a) Per-Dataset 5-Seed MCC and 30-Cell Global Operating Metrics (all methods 30/30 cells)}} \\",
        r"\midrule",
        r"Method & THEIA-E3 & CADETS-E3 & CLEAR-E3 & THEIA-E5 & CADETS-E5 & CLEAR-E5 & Macro MCC & $\sum$TP/$\sum$FP & Pool P & MaxFP & Sc. \\",
        r"\midrule",
    ]

    p5_rows_spec = [
        ("ORTHRUS", "ORTHRUS", orth_summ, False),
        ("VELOX_UNIFIED", r"VELOX$^\dagger$", velx_summ, False),
        ("M+G4_pair+G3_L", r"\methodMain{}", core_summaries["M+G4_pair+G3_L"], True),
        ("B+G4_pair+G3_L", r"\methodLowFP{}", core_summaries["B+G4_pair+G3_L"], True),
        ("B+G3_L", r"$B+\mathrm{G3\_L}$ (ctrl)", core_summaries["B+G3_L"], False),
    ]
    for i_r, (mkey, disp, sm, is_hl) in enumerate(p5_rows_spec):
        if i_r == 2 or i_r == 4:
            p5_tex.append(r"\midrule")
        ds_cols = [_fmt_ms_tex(*sm["per_ds"][ds]["mcc_ms"], 4) for ds in ALL_DATASETS]
        mac_s = _fmt_ms_tex(*sm["mcc_ms"], 4)
        if mkey == "M+G4_pair+G3_L":
            mac_s = r"\textbf{" + mac_s + "}"
        p5_tex.append(
            f"{disp} & "
            + " & ".join(ds_cols)
            + f" & {mac_s} & {sm['tp_total']}/{sm['fp_total']} & {sm['pooled_precision']:.4f} & {sm['worst_fp']} & {sm['scenes_hit']}/60 \\\\"
        )

    p5_tex.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textbf{(b) Paired 5-Seed Gains vs.\ ORTHRUS \& Unified VELOX, plus Shared 5-Seed Continuous Ranking (30/30 cells)}} \\",
        r"\midrule",
        f"Method & \\multicolumn{{3}}{{c}}{{vs.\\ ORTHRUS (Macro MCC {orth_summ['mcc_ms'][0]:.4f})}} & "
        f"\\multicolumn{{3}}{{c}}{{vs.\\ VELOX$^\\dagger$ (Macro MCC {velx_summ['mcc_ms'][0]:.4f})}} & "
        r"\multicolumn{2}{c}{5s ADP (PM6)} & \multicolumn{2}{c}{5s ADP (TieSafe)} & 5s AP \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r" & Paired $\Delta$MCC & Ratio & W/T/L & Paired $\Delta$MCC & Ratio & W/T/L & \multicolumn{2}{c}{mean$\pm$std} & \multicolumn{2}{c}{mean$\pm$std} & mean$\pm$std \\",
        r"\midrule",
    ])

    # Baseline ranking rows in Panel (b)
    for mkey, disp, rk_key in (
        ("ORTHRUS", "ORTHRUS", "ORTHRUS"),
        ("VELOX_UNIFIED", r"VELOX$^\dagger$", "VELOX_UNIFIED"),
    ):
        rm = ranking_macros[rk_key]
        if mkey == "ORTHRUS":
            ref_cols = r"--- & 1.00$\times$ & --- & --- & --- & ---"
        else:
            ref_cols = r"--- & --- & --- & --- & 1.00$\times$ & ---"
        p5_tex.append(
            f"{disp} & {ref_cols} & "
            f"\\multicolumn{{2}}{{c}}{{{_fmt_ms_tex(*rm['adp_5s_ms'], 4)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{_fmt_ms_tex(*rm['ts_5s_ms'], 4)}}} & "
            f"{_fmt_ms_tex(*rm['ap_5s_ms'], 4)} \\\\"
        )
    p5_tex.append(r"\midrule")
    rm_ours = ranking_macros["MSTC_R_activity05"]
    for mkey, disp in (
        ("M+G4_pair+G3_L", r"\methodMain{}"),
        ("B+G4_pair+G3_L", r"\methodLowFP{}"),
        ("B+G3_L", r"$B+\mathrm{G3\_L}$ (ctrl)"),
    ):
        po = paired_stats[mkey]["vs_ORTHRUS"]
        pv = paired_stats[mkey]["vs_VELOX"]
        p5_tex.append(
            f"{disp} & {_fmt_signed_ms_tex(*po['dmcc_ms'], 4)} & {po['ratio']:.2f}$\\times$ & {po['wtl'][0]}/{po['wtl'][1]}/{po['wtl'][2]} & "
            f"{_fmt_signed_ms_tex(*pv['dmcc_ms'], 4)} & {pv['ratio']:.2f}$\\times$ & {pv['wtl'][0]}/{pv['wtl'][1]}/{pv['wtl'][2]} & "
            f"\\multicolumn{{2}}{{c}}{{\\textbf{{{_fmt_ms_tex(*rm_ours['adp_5s_ms'], 4)}}}}} & "
            f"\\multicolumn{{2}}{{c}}{{\\textbf{{{_fmt_ms_tex(*rm_ours['ts_5s_ms'], 4)}}}}} & "
            f"\\textbf{{{_fmt_ms_tex(*rm_ours['ap_5s_ms'], 4)}}} \\\\"
        )

    p5_tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^\dagger$Unified PIDSMaker 6.0.0 \texttt{velox.yml} (30/30 cells). All three MSTC operating points share continuous ranking $R_{\text{act05}}$ (ADP ratio: "
        f"{rm_ours['adp_5s_ms'][0]/ranking_macros['ORTHRUS']['adp_5s_ms'][0]:.2f}$\\times$ ORTHRUS, "
        f"{rm_ours['adp_5s_ms'][0]/ranking_macros['VELOX_UNIFIED']['adp_5s_ms'][0]:.2f}$\\times$ VELOX).",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    _atomic_write_text(OUT_DIR / "paired_5seed.tex", "\n".join(p5_tex))

    return {
        "s0_bl": s0_bl,
        "orth_summ": orth_summ,
        "velx_summ": velx_summ,
        "paired_stats": paired_stats,
        "ranking_macros": ranking_macros,
    }


# ---------------------------------------------------------------------------
# Phase 8: efficiency.csv (Strictly read-only extraction from P3/9A/9B/8B/PM6/9G logs)
# ---------------------------------------------------------------------------
def build_efficiency_csv(freeze_pre_sec: float) -> dict[str, Any]:
    fields = [
        "method", "stage_source", "dataset", "seed_scope", "measurement_scope",
        "preprocess_sec", "train_time_sec", "val_infer_sec", "test_infer_sec",
        "postproc_or_stream_sec", "e2e_infer_time_sec", "e2e_total_wall_sec",
        "cache_replay_overhead_sec", "peak_rss_mib", "peak_vram_mib",
        "hardware", "missing_fields", "minimal_rebenchmark_target", "note",
    ]
    rows: list[dict[str, Any]] = []
    hw_gpu = "i9-13900K (32T) + 125GiB RAM + RTX 4090 (24GiB)"
    hw_cpu = "i9-13900K (1T CPU-only, CUDA_VISIBLE_DEVICES='', nice 15)"

    def _add(d: dict[str, Any]) -> None:
        r = {k: "" for k in fields}
        r.update(d)
        rows.append(r)

    # 1. MSTC-PIDS P3 backbone (from P3_ROOT/resource_usage.csv: 6 cache_build + 30 cell_run)
    p3_cache: dict[str, dict[str, Any]] = {}
    p3_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (P3_ROOT / "resource_usage.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] == "cache_build":
                p3_cache[r["dataset"]] = r
            elif r["row_type"] == "cell_run":
                p3_cells[r["dataset"]].append(r)

    for ds in ALL_DATASETS:
        cb = p3_cache[ds]
        cs = p3_cells[ds]
        prep_s = float(cb["convert_sec"]) + float(cb["features_sec"])
        tr_mu = float(np.mean([float(x["train_wall_sec"]) for x in cs]))
        vi_mu = float(np.mean([float(x["val_inf_sec"]) for x in cs]))
        ti_mu = float(np.mean([float(x["test_inf_sec"]) for x in cs]))
        g11_mu = float(np.mean([float(x["test_cpu_g11_sec"]) for x in cs]))
        ev_wall_mu = float(np.mean([float(x["total_eval_wall_sec"]) for x in cs]))
        rss_max = max(float(x["peak_rss_mib"]) for x in cs)
        vram_max = max(max(float(x["train_vram_reserved_mib"]), float(x["eval_vram_reserved_mib"])) for x in cs)
        _add({
            "method": "MSTC_P3_Backbone",
            "stage_source": "P3 (resource_usage.csv)",
            "dataset": ds,
            "seed_scope": "5-seed mean (S0..S4)",
            "measurement_scope": "train_plus_p3_gpu_infer_and_g11_eval",
            "preprocess_sec": round(prep_s, 2),
            "train_time_sec": round(tr_mu, 2),
            "val_infer_sec": round(vi_mu, 2),
            "test_infer_sec": round(ti_mu, 2),
            "postproc_or_stream_sec": round(g11_mu, 2),
            "e2e_infer_time_sec": round(ti_mu + g11_mu, 2),
            "e2e_total_wall_sec": round(tr_mu + ev_wall_mu, 2),
            "cache_replay_overhead_sec": "0.0 (native P3)",
            "peak_rss_mib": round(rss_max, 1),
            "peak_vram_mib": round(vram_max, 1),
            "hardware": f"{hw_gpu} (GPU {cs[0]['queue_gpu']})",
            "missing_fields": "deployed_9g_single_rule_fused_e2e_infer_sec",
            "minimal_rebenchmark_target": "1-seed (S0) fused GPU test_inf + single-rule online M+G4_pair+G3_L / B+G4_pair+G3_L streaming pass",
            "note": f"Shared P3 cache build={prep_s:.1f}s (convert+features, amortized once/ds); total_eval_wall includes P3 G11 scoring+IO.",
        })

    # 2. MSTC Cache Replay Overheads (Stage 9A, Stage 9G v1, Stage 9G Freeze — separately listed!)
    # Parse Stage 9A per-dataset cell times from track9a.log
    t9a_log = (STAGE9_DIR / "logs/track9a.log").read_text(encoding="utf-8")
    t9a_by_ds: dict[str, list[float]] = defaultdict(list)
    for m_re in re.finditer(r"\[9A CELL\]\s+(\w+)\s+S(\d)\s+\(([0-9.]+)s,", t9a_log):
        ds_m, _, sec_m = m_re.group(1), int(m_re.group(2)), float(m_re.group(3))
        t9a_by_ds[ds_m].append(sec_m)
    # Note pilot ran 3 cells before full 30; keep last 5 per ds
    for ds in ALL_DATASETS:
        vals_5 = t9a_by_ds[ds][-5:]
        _add({
            "method": "MSTC_Stage9A_CacheReplay",
            "stage_source": "Stage 9A (logs/track9a.log)",
            "dataset": ds,
            "seed_scope": "5-seed mean (S0..S4)",
            "measurement_scope": "cache_replay_cpu_only",
            "preprocess_sec": "REUSED_CACHE",
            "train_time_sec": "0.0 (frozen P3)",
            "val_infer_sec": "REUSED_CACHE",
            "test_infer_sec": "REUSED_CACHE",
            "postproc_or_stream_sec": round(float(np.mean(vals_5)), 2),
            "e2e_infer_time_sec": "MISSING (cache_replay_only)",
            "e2e_total_wall_sec": round(float(np.sum(vals_5)), 2),
            "cache_replay_overhead_sec": round(float(np.mean(vals_5)), 2),
            "peak_rss_mib": 8584.1,
            "peak_vram_mib": 0.0,
            "hardware": hw_cpu,
            "missing_fields": "fused_e2e_infer_without_cache",
            "minimal_rebenchmark_target": "Covered by single-rule fused S0 streaming benchmark",
            "note": "Stage 9A CPU replay (42 ablations + 24 stream rules + 9 ADP scores; total 30-cell wall=452.80s).",
        })

    # Parse Stage 9G v1 per-dataset cell times from 9g_v1/cache/eval/
    rt9g = json.loads((STAGE9G_V1_DIR / "cache/runtime_audit.json").read_text(encoding="utf-8"))
    for ds in ALL_DATASETS:
        p_secs, e_secs, rsses = [], [], []
        for s in SEEDS:
            ev9g = json.loads((STAGE9G_V1_DIR / f"cache/eval/{ds}_S{s}.json").read_text(encoding="utf-8"))
            p_secs.append(float(ev9g["pred_elapsed_sec"]))
            e_secs.append(float(ev9g["eval_elapsed_sec"]))
            rsses.append(float(ev9g["peak_rss_mib"]))
        _add({
            "method": "MSTC_Stage9G_v1_CacheReplay",
            "stage_source": "Stage 9G v1 (cache/eval + runtime_audit.json)",
            "dataset": ds,
            "seed_scope": "5-seed mean (S0..S4)",
            "measurement_scope": "cache_replay_cpu_only",
            "preprocess_sec": "REUSED_CACHE",
            "train_time_sec": "0.0 (frozen P3)",
            "val_infer_sec": "REUSED_CACHE",
            "test_infer_sec": "REUSED_CACHE",
            "postproc_or_stream_sec": round(float(np.mean(p_secs)), 2),
            "e2e_infer_time_sec": "MISSING (cache_replay_only)",
            "e2e_total_wall_sec": round(float(np.sum(p_secs) + np.sum(e_secs)), 2),
            "cache_replay_overhead_sec": round(float(np.mean(p_secs) + np.mean(e_secs)), 2),
            "peak_rss_mib": round(max(rsses), 1),
            "peak_vram_mib": 0.0,
            "hardware": hw_cpu,
            "missing_fields": "single_rule_online_stream_time",
            "minimal_rebenchmark_target": "1-seed (S0) fused GPU test_inf + single-rule online M+G4_pair+G3_L / B+G4_pair+G3_L streaming pass",
            "note": f"Replays ALL 37 rules x 2 bases + 5 pools + 4 rankings simultaneously (total 30-cell wall={rt9g['total_sec']}s, peak RSS={rt9g['peak_rss_mib']}MiB).",
        })

    # Explicit deployed single-rule MSTC row marking MISSING same-protocol online streaming
    _add({
        "method": "MSTC_Main_and_LowFP_Deployed_Online",
        "stage_source": "NOT_YET_BENCHMARKED_AS_FUSED_SINGLE_RULE",
        "dataset": "ALL_6DS",
        "seed_scope": "MISSING",
        "measurement_scope": "e2e_online_single_rule_streaming",
        "preprocess_sec": "SEE_P3_CACHE_BUILD",
        "train_time_sec": "SEE_P3_BACKBONE",
        "val_infer_sec": "SEE_P3_BACKBONE",
        "test_infer_sec": "SEE_P3_BACKBONE",
        "postproc_or_stream_sec": "MISSING",
        "e2e_infer_time_sec": "MISSING",
        "e2e_total_wall_sec": "MISSING",
        "cache_replay_overhead_sec": round(freeze_pre_sec, 2),
        "peak_rss_mib": "MISSING",
        "peak_vram_mib": "SEE_P3_BACKBONE",
        "hardware": hw_gpu,
        "missing_fields": "single_rule_online_stream_sec; fused_e2e_infer_time_sec; fused_peak_rss_mib",
        "minimal_rebenchmark_target": "Run 1-seed (S0) fused GPU test_inf + single-rule closed-window streaming (M+G4_pair+G3_L & B+G4_pair+G3_L, no multi-rule/DP caches) on 6 datasets (or CADETS_E5 + THEIA_E5 worst-case).",
        "note": f"Freeze union merge & audit overhead in this run={freeze_pre_sec:.2f}s CPU-only (excluded from deployed inference). Upper bound on per-cell CPU detector overhead is Stage 9G 37-rule replay.",
    })

    # 3. VELOX_UNIFIED (30/30 cells from Stage 8B S0 + Stage 9B)
    for ds in ALL_DATASETS:
        prep_l, tr_l, vi_l, ti_l, post_l, e2ei_l, wall_l, rss_l, vram_l = ([] for _ in range(9))
        for s in SEEDS:
            cdir = (STAGE8_DIR / f"baselines_8b/cells/VELOX_{ds}_S0") if (s == 0 and ds not in ("THEIA_E3", "THEIA_E5")) else (STAGE9_DIR / f"baselines_9b/cells/VELOX_{ds}_S{s}")
            rd = json.loads((cdir / "resources.json").read_text(encoding="utf-8"))
            pt = json.loads((cdir / "phase_telemetry.json").read_text(encoding="utf-8"))
            tt = pt["task_times_s"]
            prep_l.append(float(tt.get("time_preprocess_total", 0.0)))
            tr_l.append(float(tt.get("time_training", 0.0)))
            vi_l.append(float(pt["training"].get("val_selection_total_wall_s", 0.0)))
            ti_s = float(pt["inference"]["test_selected"]["wall_s"])
            po_s = float(pt["postproc"]["evaluation_fn_total_s"])
            ti_l.append(ti_s)
            post_l.append(po_s)
            e2ei_l.append(float(tt.get("time_evaluation", ti_s + po_s)))
            wall_l.append(float(rd["wall_sec"]))
            rss_l.append(float(rd["peak_rss_gib"]) * 1024.0)
            vram_l.append(float(rd["peak_vram_mib"]))
        _add({
            "method": "VELOX_UNIFIED",
            "stage_source": "Stage 8B (S0) + Stage 9B (S0 THEIA & S1..S4)",
            "dataset": ds,
            "seed_scope": "5-seed mean (S0..S4)",
            "measurement_scope": "e2e_train_and_eval",
            "preprocess_sec": round(float(np.mean(prep_l)), 2),
            "train_time_sec": round(float(np.mean(tr_l)), 2),
            "val_infer_sec": round(float(np.mean(vi_l)), 2),
            "test_infer_sec": round(float(np.mean(ti_l)), 2),
            "postproc_or_stream_sec": round(float(np.mean(post_l)), 2),
            "e2e_infer_time_sec": round(float(np.mean(e2ei_l)), 2),
            "e2e_total_wall_sec": round(float(np.mean(wall_l)), 2),
            "cache_replay_overhead_sec": 0.0,
            "peak_rss_mib": round(max(rss_l), 1),
            "peak_vram_mib": round(max(vram_l), 1),
            "hardware": hw_gpu,
            "missing_fields": "NONE",
            "minimal_rebenchmark_target": "NONE",
            "note": "PM6 Parquet/DuckDB unified untuned velox.yml (8 epochs); e2e_infer_time_sec = PM6 task-level time_evaluation (test_infer_sec is model test pass inside train/eval).",
        })

    # 4. ORTHRUS Native VMO (24 cells Stage 8B/9B + 6 legacy P5.2 cells THEIA_E3/E5 S0..S2)
    for ds in ALL_DATASETS:
        w2v_l, tr_l, vi_l, ti_l, wall_l, rss_l, vram_l = ([] for _ in range(7))
        n_9b = 0
        n_p52 = 0
        for s in SEEDS:
            if ds in ("THEIA_E3", "THEIA_E5") and s in (0, 1, 2):
                n_p52 += 1
                rdir = ORTHRUS_LEGACY_RUNS[ds][s]
                tr_ex = json.loads((rdir / "train_exit.json").read_text(encoding="utf-8"))
                inf_ex = json.loads((rdir / "selected_inference_exit.json").read_text(encoding="utf-8"))
                tr_l.append(float(tr_ex["wall_seconds"]))
                ti_l.append(float(inf_ex["wall_seconds"]))
                wall_l.append(float(tr_ex["wall_seconds"]) + float(inf_ex["wall_seconds"]))
                # Peak VRAM & RSS from P5.2 json/jsonl
                p_vram = 0.0
                for gp in list(rdir.glob("train_gpu_peak_*.json")) + list(rdir.glob("selected_inference_gpu_peak_*.json")):
                    gd = json.loads(gp.read_text(encoding="utf-8"))
                    p_vram = max(p_vram, float(gd.get("reserved_bytes", 0)) / 1048576.0)
                vram_l.append(p_vram)
                p_rss = 0.0
                for rjl in (rdir / "train_resources.jsonl", rdir / "selected_inference_resources.jsonl"):
                    if rjl.exists():
                        for ln in rjl.read_text(encoding="utf-8").splitlines():
                            if ln.strip():
                                obj = json.loads(ln)
                                p_rss = max(p_rss, float(obj.get("snapshot", {}).get("own_RSS_bytes", 0)) / 1048576.0)
                if p_rss > 0:
                    rss_l.append(p_rss)
            else:
                n_9b += 1
                cdir = (STAGE8_DIR / f"baselines_8b/cells/ORTHRUS_{ds}_S0") if s == 0 else (STAGE9_DIR / f"baselines_9b/cells/ORTHRUS_{ds}_S{s}")
                rd = json.loads((cdir / "resources.json").read_text(encoding="utf-8"))
                lk = json.loads((cdir / "SELECTED_CHECKPOINT_LOCK.json").read_text(encoding="utf-8"))
                stdout_txt = (cdir / "run.stdout.log").read_text(encoding="utf-8", errors="replace")
                mw = re.search(r"\[ORTHRUS W2V READY\].*elapsed=([0-9.]+)s", stdout_txt)
                if mw:
                    w2v_l.append(float(mw.group(1)))
                tr_l.append(sum(float(e["train_sec"]) for e in lk["epochs"]))
                vi_l.append(float(lk["val_final"]["seconds"]))
                ti_l.append(float(lk["test_final"]["seconds"]))
                wall_l.append(float(rd["wall_sec"]))
                rss_l.append(float(rd["peak_rss_gib"]) * 1024.0)
                vram_l.append(float(rd["peak_vram_mib"]))
        miss = "w2v_preprocess_sec_and_val_infer_split_on_P52_S0..S2" if n_p52 > 0 else "NONE"
        rebench = f"Re-run {ds} S0..S2 via stage9b_native_orthrus.py if unified W2V-included 5-seed wall breakdown required" if n_p52 > 0 else "NONE"
        _add({
            "method": "ORTHRUS",
            "stage_source": f"Stage 8B/9B ({n_9b} cells)" + (f" + Legacy P5.2 ({n_p52} cells)" if n_p52 else ""),
            "dataset": ds,
            "seed_scope": "5-seed mean (S0..S4)",
            "measurement_scope": "e2e_train_and_eval",
            "preprocess_sec": round(float(np.mean(w2v_l)), 2) if (w2v_l and n_p52 == 0) else (f"{float(np.mean(w2v_l)):.2f} (S3-S4 only; S0-S2 MISSING)" if w2v_l else "MISSING"),
            "train_time_sec": round(float(np.mean(tr_l)), 2),
            "val_infer_sec": round(float(np.mean(vi_l)), 2) if (vi_l and n_p52 == 0) else (f"{float(np.mean(vi_l)):.2f} (S3-S4 only; S0-S2 in test_infer)" if vi_l else "MISSING"),
            "test_infer_sec": round(float(np.mean(ti_l)), 2),
            "postproc_or_stream_sec": "INCLUDED_IN_WALL",
            "e2e_infer_time_sec": round(float(np.mean(ti_l)), 2),
            "e2e_total_wall_sec": round(float(np.mean(wall_l)), 2),
            "cache_replay_overhead_sec": 0.0,
            "peak_rss_mib": round(max(rss_l), 1) if rss_l else "MISSING",
            "peak_vram_mib": round(max(vram_l), 1),
            "hardware": hw_gpu,
            "missing_fields": miss,
            "minimal_rebenchmark_target": rebench,
            "note": "6 epochs Native ORTHRUS VMO; Stage 8B/9B builds 128d W2V in-memory per cell, P5.2 S0..S2 reused cached W2V.",
        })

    # 5. Other 5 PM6 Baselines (S0 across all 6 datasets: Stage 8B 4 ds + PM6 repro THEIA_E3/E5)
    for bl in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS"):
        for ds in ALL_DATASETS:
            if ds in ("THEIA_E3", "THEIA_E5"):
                if bl == "THREATRACE" and ds == "THEIA_E3":
                    stem = "THEIA_E3_threatrace_phase1_accept_seed0"
                else:
                    stem = f"{ds}_{bl.lower()}_seed0_b1"
                rd = json.loads((PM6_ROOT / f"logs/{stem}_resources.json").read_text(encoding="utf-8"))
                pt = rd["phase_telemetry"]
                tt = pt["task_times_s"]
                ti_s = float(pt["inference"]["test_selected"]["wall_s"]) if "test_selected" in pt.get("inference", {}) else float("nan")
                po_s = float(pt.get("postproc", {}).get("evaluation_fn_total_s", float("nan")))
                rss_mib = float(rd["host_ram"]["tree_rss_peak_gib"]) * 1024.0
                vram_mib = float(rd["gpu_vram"]["nvml_proc_peak_mib"])
                wall_s = float(rd["e2e_wall_s"])
                excl_note = f"gpu_exclusive={rd.get('gpu_exclusive')}"
                src_lbl = "PM6 Repro (logs/*_resources.json)"
            else:
                cdir = STAGE8_DIR / f"baselines_8b/cells/{bl}_{ds}_S0"
                rd = json.loads((cdir / "resources.json").read_text(encoding="utf-8"))
                pt = json.loads((cdir / "phase_telemetry.json").read_text(encoding="utf-8"))
                tt = pt["task_times_s"]
                ti_s = float(pt["inference"]["test_selected"]["wall_s"]) if "test_selected" in pt.get("inference", {}) else float("nan")
                po_s = float(pt.get("postproc", {}).get("evaluation_fn_total_s", float("nan")))
                rss_mib = float(rd["peak_rss_gib"]) * 1024.0
                vram_mib = float(rd["peak_vram_mib"])
                wall_s = float(rd["wall_sec"])
                excl_note = f"GPU {rd.get('gpu_idx')}"
                src_lbl = "Stage 8B (cells/*/resources+phase_telemetry)"
            _add({
                "method": bl,
                "stage_source": src_lbl,
                "dataset": ds,
                "seed_scope": "S0 only (1/5)",
                "measurement_scope": "e2e_train_and_eval",
                "preprocess_sec": round(float(tt.get("time_preprocess_total", 0.0)), 2),
                "train_time_sec": round(float(tt.get("time_training", 0.0)), 2),
                "val_infer_sec": round(float(pt.get("training", {}).get("val_selection_total_wall_s", 0.0)), 2),
                "test_infer_sec": "MISSING" if math.isnan(ti_s) else round(ti_s, 2),
                "postproc_or_stream_sec": "MISSING" if math.isnan(po_s) else round(po_s, 2),
                "e2e_infer_time_sec": round(float(tt.get("time_evaluation", 0.0)), 2),
                "e2e_total_wall_sec": round(wall_s, 2),
                "cache_replay_overhead_sec": 0.0,
                "peak_rss_mib": round(rss_mib, 1),
                "peak_vram_mib": round(vram_mib, 1),
                "hardware": f"{hw_gpu} ({excl_note})",
                "missing_fields": "S1..S4_timing (S0 only)",
                "minimal_rebenchmark_target": "Not required for S0 main table; only if 5-seed runtime variance is requested",
                "note": "PM6 6.0.0 no-leak B1 untuned; e2e_infer_time_sec = PM6 task-level time_evaluation (test_infer_sec is model test pass inside train/eval).",
            })

    _dump_csv(OUT_DIR / "efficiency.csv", fields, rows)

    # Compact summary stats for REPORT_ZH.md
    p3_6ds_train_mean = float(np.mean([float(r["train_time_sec"]) for r in rows if r["method"] == "MSTC_P3_Backbone"]))
    p3_6ds_test_mean = float(np.mean([float(r["test_infer_sec"]) for r in rows if r["method"] == "MSTC_P3_Backbone"]))
    p3_max_rss = max(float(r["peak_rss_mib"]) for r in rows if r["method"] == "MSTC_P3_Backbone")
    p3_max_vram = max(float(r["peak_vram_mib"]) for r in rows if r["method"] == "MSTC_P3_Backbone")
    velx_6ds_wall_mean = float(np.mean([float(r["e2e_total_wall_sec"]) for r in rows if r["method"] == "VELOX_UNIFIED"]))
    velx_max_rss = max(float(r["peak_rss_mib"]) for r in rows if r["method"] == "VELOX_UNIFIED")
    velx_max_vram = max(float(r["peak_vram_mib"]) for r in rows if r["method"] == "VELOX_UNIFIED")
    orth_6ds_wall_mean = float(np.mean([float(r["e2e_total_wall_sec"]) for r in rows if r["method"] == "ORTHRUS"]))
    orth_max_rss = max(float(r["peak_rss_mib"]) for r in rows if r["method"] == "ORTHRUS")
    orth_max_vram = max(float(r["peak_vram_mib"]) for r in rows if r["method"] == "ORTHRUS")
    return {
        "n_rows": len(rows),
        "p3_6ds_train_mean": round(p3_6ds_train_mean, 2),
        "p3_6ds_test_mean": round(p3_6ds_test_mean, 2),
        "p3_max_rss_mib": round(p3_max_rss, 1),
        "p3_max_vram_mib": round(p3_max_vram, 1),
        "velx_6ds_wall_mean": round(velx_6ds_wall_mean, 2),
        "velx_max_rss_mib": round(velx_max_rss, 1),
        "velx_max_vram_mib": round(velx_max_vram, 1),
        "orth_6ds_wall_mean": round(orth_6ds_wall_mean, 2),
        "orth_max_rss_mib": round(orth_max_rss, 1),
        "orth_max_vram_mib": round(orth_max_vram, 1),
        "g9_total_sec": rt9g["total_sec"],
        "g9_peak_rss_mib": rt9g["peak_rss_mib"],
    }


# ---------------------------------------------------------------------------
# Phase 9: REPORT_ZH.md & SHA256SUMS.txt
# ---------------------------------------------------------------------------
def build_report_zh(
    *,
    core_summaries: dict[str, dict[str, Any]],
    ov_summary: dict[str, Any],
    delay_summary: dict[str, Any],
    audit_summary: dict[str, Any],
    ab_res: dict[str, Any],
    mp_res: dict[str, Any],
    eff_summary: dict[str, Any],
    elapsed_sec: float,
) -> Path:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    s_main = core_summaries["M+G4_pair+G3_L"]
    s_low = core_summaries["B+G4_pair+G3_L"]
    s_ctrl = core_summaries["B+G3_L"]
    s_M = core_summaries["M"]
    s_B = core_summaries["B"]

    ps_main = mp_res["paired_stats"]["M+G4_pair+G3_L"]
    ps_low = mp_res["paired_stats"]["B+G4_pair+G3_L"]
    ps_ctrl = mp_res["paired_stats"]["B+G3_L"]
    orth_s = mp_res["orth_summ"]
    velx_s = mp_res["velx_summ"]
    rm = mp_res["ranking_macros"]

    ov_M = ov_summary["by_base"]["M"]["total"]
    ov_B = ov_summary["by_base"]["B"]["total"]
    cb = ov_summary["cross_base"]
    d_main = delay_summary["pairs"]["M+G4_pair+G3_L__vs__M"]
    d_low = delay_summary["pairs"]["B+G4_pair+G3_L__vs__B"]
    d_peer = delay_summary["pairs"]["M__vs__stream_cc_prev1s_peer"]

    lines: list[str] = []
    lines.append("# MSTC-PIDS · Stage 9G 终版封版报告｜节点级攻击检测最终工作点、全齐 30/30 基线汇总与公平性只读核查")
    lines.append("")
    lines.append(f"> **封版时间**：`{now_str}`｜**执行模式**：纯 CPU 单进程、低优先级（`nice -n 15 ionice -c 3`、`CUDA_VISIBLE_DEVICES=\"\"`），严格只读复用 9G/9F/9E/9D/9A/9B/8B/P3 冻结产物（零重训、零扫阈值、零重标定），总耗时 `{elapsed_sec:.2f}s`，峰值 RSS `{peak_rss_mib():.1f} MiB`。")
    lines.append(f"> **输出目录**：`{OUT_DIR}`")
    lines.append("")

    # =========================================================================
    # SECTION 0: FRONT-PAGE EXECUTIVE SUMMARY (All required items directly on Page 1!)
    # =========================================================================
    lines.append("## 0. 首页终版核心汇总")
    lines.append("")

    # 0.1 Three final operating points + 8-row exact union reconciliation
    lines.append("### 0.1 三个最终工作点精确实测值与双底座八行对账（6 集 × 5 种子 = 30 格，60 场景）")
    lines.append("")
    lines.append("| 角色 | 方法 | 6 集宏均 MCC (5s 均值±样本标准差) | 相对底座配对 ΔMCC (5s W/T/L) | 累计 TP/FP | 汇总 Precision | 宏均 P / R / F1 | 最差格 FP | 命中格 | 场景命中 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    role_cn = {
        "main_system": "**主系统 (`\\methodMain`)**",
        "low_fp_point": "**低误报工作点 (`\\methodLowFP`)**",
        "worst_fp_control": "**严控最差 FP 对照**",
        "base_main": "主底座 `M`",
        "base_lowfp": "低误报底座 `B`",
        "single_rule": "单规则对账",
    }
    for _, _, lbl, role in EIGHT_ROWS:
        sm = core_summaries[lbl]
        is_b = role.startswith("base_")
        dm_s = "—" if is_b else f"`{sm['dmcc_ms'][0]:+.6f} ± {sm['dmcc_ms'][1]:.6f}` (`{sm['seed_wtl'][0]}/{sm['seed_wtl'][1]}/{sm['seed_wtl'][2]}`)"
        lines.append(
            f"| {role_cn[role]} | `{lbl}` | **`{sm['mcc_ms'][0]:.6f} ± {sm['mcc_ms'][1]:.6f}`** | {dm_s} | "
            f"`{sm['tp_total']}/{sm['fp_total']}` | `{sm['pooled_precision']:.4f}` | "
            f"`{sm['prec_ms'][0]:.4f}` / `{sm['rec_ms'][0]:.4f}` / `{sm['f1_ms'][0]:.4f}` | "
            f"`{sm['worst_fp']}` (`{sm['worst_fp_cell']}`) | `{sm['hit_cells']}/30` | `{sm['scenes_hit']}/60` |"
        )
    lines.append("")
    lines.append(
        f"- **单规则基线比特级对账全部通过**：`M` = `246/800`、`M+G4_pair` = `256/834`、`M+G3_L` = `250/804`；`B` = `203/506`、`B+G4_pair` = `213/540`、`B+G3_L` = `207/510`（严格复用 9G 30 格预测缓存与原 9G 评估器）。"
    )
    lines.append("")

    # 0.2 Overlap & cross-base consistency
    lines.append("### 0.2 两支路（`G4_pair` vs `G3_L`）新增 TP/FP 独有与交集核算及双底座一致性（[overlap.csv](./overlap.csv)）")
    lines.append("")
    lines.append(
        f"- **底座 `M` 扣除底座后**：`G4_pair` 净增 `+{ov_M['G4_added_TP']}/+{ov_M['G4_added_FP']}`，`G3_L` 净增 `+{ov_M['G3_added_TP']}/+{ov_M['G3_added_FP']}`；"
        f"**独有 `G4_only` = `{ov_M['G4_only_TP']}/{ov_M['G4_only_FP']}`，独有 `G3_only` = `{ov_M['G3_only_TP']}/{ov_M['G3_only_FP']}`，两支路交集 = `{ov_M['intersect_TP']}/{ov_M['intersect_FP']}`**，精确并集净增 = **`+{ov_M['union_added_TP']}/+{ov_M['union_added_FP']}`**（`M+G4_pair+G3_L` 总计 **`{s_main['tp_total']}/{s_main['fp_total']}`**）。"
    )
    lines.append(
        f"- **底座 `B` 扣除底座后**：`G4_pair` 净增 `+{ov_B['G4_added_TP']}/+{ov_B['G4_added_FP']}`，`G3_L` 净增 `+{ov_B['G3_added_TP']}/+{ov_B['G3_added_FP']}`；"
        f"**独有 `G4_only` = `{ov_B['G4_only_TP']}/{ov_B['G4_only_FP']}`，独有 `G3_only` = `{ov_B['G3_only_TP']}/{ov_B['G3_only_FP']}`，两支路交集 = `{ov_B['intersect_TP']}/{ov_B['intersect_FP']}`**，精确并集净增 = **`+{ov_B['union_added_TP']}/+{ov_B['union_added_FP']}`**（`B+G4_pair+G3_L` 总计 **`{s_low['tp_total']}/{s_low['fp_total']}`**）。"
    )
    lines.append(
        f"- **双底座新增节点集合一致性**：`G4_pair` 跨 `M/B` 新增节点集完全一致 = **`{cb['G4_pair']['equal']}`**；`G3_L` 完全一致 = **`{cb['G3_L']['equal']}`**；并集 `G4_pair+G3_L` 完全一致 = **`{cb['G4_pair+G3_L']['equal']}`**。"
    )
    lines.append("")

    # 0.3 First-alert latency summary
    lines.append("### 0.3 首报延迟与场景覆盖明细（[delay.csv](./delay.csv)，`Δt = 新首报 − 对照首报`）")
    lines.append("")
    lines.append(
        f"- **主系统 `M+G4_pair+G3_L` vs `M`**：共同命中 **`{d_main['n_common']}`** 场景中，提前 **`{d_main['n_earlier']}`**、持平 **`{d_main['n_tie']}`**、延后 **`{d_main['n_later']}`**；"
        f"`Δt` 均值 **`{d_main['mean_dt']:+.3f}s`**，中位数 **`{d_main['median_dt']:+.3f}s`**，极值 `[min={d_main['min_dt']:+.3f}s, max={d_main['max_dt']:+.3f}s]`；"
        f"**新增命中 `{d_main['n_newly_detected']}` 场景**，零漏失（`lost={d_main['n_lost']}`），剩余漏检 `{len(delay_summary['missed_by_method']['M+G4_pair+G3_L'])}` 场景。"
    )
    if d_main["earlier"]:
        lines.append("  - **提前明细（主系统 vs `M`；`B+G4_pair+G3_L` vs `B` 完全一致）**：" + "；".join(
            f"`{e['dataset']} S{e['seed']} {e['scene_id']}`: **`{e['delta_t_sec']:+.3f}s`** (`{e['ref_delay_s']:.3f}s → {e['new_delay_s']:.3f}s`)"
            for e in d_main["earlier"]
        ))
    if d_main["newly_detected"]:
        lines.append("  - **新增命中场景（首 GT 到首报延迟）**：" + "；".join(
            f"`{n['dataset']} S{n['seed']} {n['scene_id']}`: **`+{n['new_delay_s']:.3f}s`** (首报节点 `{n['new_node']}`)"
            for n in d_main["newly_detected"]
        ))
    lines.append(
        f"- **对照 `M` vs `stream_cc_prev1s_peer`（验证 `wq_2win` 延迟效应）**：共同命中 `{d_peer['n_common']}` 场景中，提前 **`{d_peer['n_earlier']}`**、持平 `{d_peer['n_tie']}`、延后 `{d_peer['n_later']}`，`Δt` 均值 `{d_peer['mean_dt']:+.3f}s`、中位数 `{d_peer['median_dt']:+.3f}s`、极值 `[{d_peer['min_dt']:+.3f}s, {d_peer['max_dt']:+.3f}s]`，**新增命中 `{d_peer['n_newly_detected']}` 场景**（`CADETS_E3 S1` + `CLEARSCOPE_E3 S0–S4`）。"
    )
    missed_main_s = "；".join(f"`{x['dataset']} S{x['seed']} {x['scene_id']}`" for x in delay_summary["missed_by_method"]["M+G4_pair+G3_L"])
    lines.append(f"- **主系统 & 低误报版漏检场景清单（共 `{len(delay_summary['missed_by_method']['M+G4_pair+G3_L'])}/60`，均在 `CLEARSCOPE_E5`）**：{missed_main_s}。")
    lines.append("")

    # 0.4 Main vs Low-FP per-dataset diff
    lines.append("### 0.4 主系统（`\\methodMain`）vs 低误报工作点（`\\methodLowFP`）逐集 TP/FP/MCC 差额")
    lines.append("")
    lines.append("| 数据集 | 主系统 TP/FP | 低误报版 TP/FP | 差额 (主 − 低误报) TP / FP | 主系统 5s MCC | 低误报版 5s MCC | MCC 差额 | 最差格 FP (主 vs 低误报) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ALL_DATASETS:
        mv = ov_summary["main_vs_lowfp"]["per_ds"][ds]
        lines.append(
            f"| `{ds}` | `{mv['main_TP']}/{mv['main_FP']}` | `{mv['lowfp_TP']}/{mv['lowfp_FP']}` | "
            f"`{mv['main_minus_lowfp_TP']:+d} / {mv['main_minus_lowfp_FP']:+d}` | "
            f"`{mv['main_MCC']:.6f}` | `{mv['lowfp_MCC']:.6f}` | `{mv['main_minus_lowfp_MCC']:+.6f}` | "
            f"`{mv['main_worst_FP']}` vs `{mv['lowfp_worst_FP']}` |"
        )
    mvt = ov_summary["main_vs_lowfp"]["total"]
    lines.append(
        f"| **6 集总计 / 宏均** | **`{mvt['main_TP']}/{mvt['main_FP']}`** | **`{mvt['lowfp_TP']}/{mvt['lowfp_FP']}`** | "
        f"**`{mvt['main_minus_lowfp_TP']:+d} / {mvt['main_minus_lowfp_FP']:+d}`** | "
        f"**`{mvt['main_MCC']:.6f}`** | **`{mvt['lowfp_MCC']:.6f}`** | **`{mvt['main_minus_lowfp_MCC']:+.6f}`** | "
        f"**`{mvt['main_worst_FP']}` vs `{mvt['lowfp_worst_FP']}`** |"
    )
    lines.append("")

    # 0.5 Full 30/30 three-strong final showdown
    lines.append("### 0.5 完整 30/30 三强终局倍率（6 集 × 5 种子，[paired_5seed.tex](./paired_5seed.tex) & [ranking.csv](./ranking.csv)）")
    lines.append("")
    lines.append("| 方法 (30/30 格断言通过) | 6 集宏均 MCC (±跨种子 std) | 累计 TP/FP (最差 FP) | 场景 | 相对 ORTHRUS (ΔMCC / 倍率 / W-T-L) | 相对 VELOX_UNIFIED (ΔMCC / 倍率 / W-T-L) | 5s ADP (PM6) / TieSafe / AP |")
    lines.append("|---|---:|---:|---:|---|---|---|")
    lines.append(
        f"| `ORTHRUS` | `{orth_s['mcc_ms'][0]:.6f} ± {orth_s['mcc_ms'][1]:.6f}` | `{orth_s['tp_total']}/{orth_s['fp_total']}` (`{orth_s['worst_fp']}`) | `{orth_s['scenes_hit']}/60` | — | — | `{rm['ORTHRUS']['adp_5s_ms'][0]:.4f}` / `{rm['ORTHRUS']['ts_5s_ms'][0]:.4f}` / `{rm['ORTHRUS']['ap_5s_ms'][0]:.4f}` |"
    )
    lines.append(
        f"| `VELOX_UNIFIED` | `{velx_s['mcc_ms'][0]:.6f} ± {velx_s['mcc_ms'][1]:.6f}` | `{velx_s['tp_total']}/{velx_s['fp_total']}` (`{velx_s['worst_fp']}`) | `{velx_s['scenes_hit']}/60` | — | — | `{rm['VELOX_UNIFIED']['adp_5s_ms'][0]:.4f}` / `{rm['VELOX_UNIFIED']['ts_5s_ms'][0]:.4f}` / `{rm['VELOX_UNIFIED']['ap_5s_ms'][0]:.4f}` |"
    )
    for lbl, name_cn, sm, ps in (
        ("M+G4_pair+G3_L", "**`\\methodMain` (`M+G4_pair+G3_L`)**", s_main, ps_main),
        ("B+G4_pair+G3_L", "**`\\methodLowFP` (`B+G4_pair+G3_L`)**", s_low, ps_low),
        ("B+G3_L", "`B+G3_L` (严控最差 FP)", s_ctrl, ps_ctrl),
    ):
        po, pv = ps["vs_ORTHRUS"], ps["vs_VELOX"]
        ro = rm["MSTC_R_activity05"]
        lines.append(
            f"| {name_cn} | **`{sm['mcc_ms'][0]:.6f} ± {sm['mcc_ms'][1]:.6f}`** | `{sm['tp_total']}/{sm['fp_total']}` (`{sm['worst_fp']}`) | `{sm['scenes_hit']}/60` | "
            f"`{po['dmcc_ms'][0]:+.6f} ± {po['dmcc_ms'][1]:.6f}` / **`{po['ratio']:.2f}×`** / `{po['wtl'][0]}/{po['wtl'][1]}/{po['wtl'][2]}` | "
            f"`{pv['dmcc_ms'][0]:+.6f} ± {pv['dmcc_ms'][1]:.6f}` / **`{pv['ratio']:.2f}×`** / `{pv['wtl'][0]}/{pv['wtl'][1]}/{pv['wtl'][2]}` | "
            f"**`{ro['adp_5s_ms'][0]:.4f}`** (`{ro['adp_5s_ms'][0]/rm['ORTHRUS']['adp_5s_ms'][0]:.2f}×`/`{ro['adp_5s_ms'][0]/rm['VELOX_UNIFIED']['adp_5s_ms'][0]:.2f}×`) / `{ro['ts_5s_ms'][0]:.4f}` / `{ro['ap_5s_ms'][0]:.4f}` |"
        )
    lines.append("")

    # 0.6 Baseline fairness & VELOX 0/0 audit summary
    lines.append("### 0.6 基线公平性与 VELOX `0/0` 只读核查结论（[baseline_audit.csv](./baseline_audit.csv)）")
    lines.append("")
    lines.append(
        "- **配置核查（全部 30/30 `VELOX_UNIFIED` 格已逐一比对 `run_config.yml` 与 PM6 6.0.0 原生 `velox.yml` → `orthrus.yml` → `default.yml`）**："
    )
    lines.append("  - **官方默认项（与 PM6 `velox.yml` 完全一致）**：线性编码器 `encoder=none`、关闭后处理聚类 `use_kmeans=False`（`orthrus.yml` 原生无窥视默认）、纯训练 128 维 NLTK Word2Vec（`emb_dim=128, training_split=train`）、阈值标定 `threshold_method=max_val_loss (alpha=1.0)`、默认未开启 `--tuned`（且 `CADETS_E5` 在 PM6 中本身无 `tuned_velox.yml`，其他 5 集 `tuned_velox.yml` 系基于测试集 ADP 网格搜索产物，关闭 `--tuned` 既符合官方默认亦满足零泄露）。")
    lines.append("  - **跨集统一对齐改动（仅 3 项，均面向零泄露与统一预算）**：① `num_epochs`: `12 → 8`（跨 6 集统一训练预算，30/30 格一致）；② `best_model_selection`: `best_adp → min_val_loss`（消除 `default.yml` 以测试集 ADP 选轮的数据泄露）；③ 按 `benchmark_manifest.json` 强制统一严前向日期切分并开启 `deterministic=True`。")
    lines.append(
        f"- **VELOX `0/0` 10 格阈值核实（`CADETS_E3` S0–S4 & `CLEARSCOPE_E3` S0–S4）**：**`10/10` 全部通过验证（`all_10_verified={audit_summary['all_10_verified']}`）**——每格均满足 `val_threshold == max(val_score)` 且严格满足 **`max(test_score) < val_threshold`** 与 **`max(gt_test_score) < val_threshold`**（`n_test_gt_thr = 0`、`pred_binary_pos = 0`），彻底排除口径错配或脚本异常，确证零告警系 `val_max` 在严前向切分下的原生行为。"
    )
    lines.append("")

    # 0.7 Efficiency summary & MISSING items
    lines.append("### 0.7 效率实测汇总与同口径缺项说明（[efficiency.csv](./efficiency.csv)）")
    lines.append("")
    lines.append(
        f"- **已有同硬件实测（`i9-13900K + 125 GiB RAM + RTX 4090 24 GiB`）**：P3 骨干 6 集均训练 `{eff_summary['p3_6ds_train_mean']}s`、纯 GPU 测试推理 `{eff_summary['p3_6ds_test_mean']}s`（峰值 RSS `{eff_summary['p3_max_rss_mib']} MiB`、峰值 VRAM `{eff_summary['p3_max_vram_mib']} MiB`）；`VELOX_UNIFIED` 6 集均端到端 `{eff_summary['velx_6ds_wall_mean']}s`（峰值 RSS `{eff_summary['velx_max_rss_mib']} MiB`、VRAM `{eff_summary['velx_max_vram_mib']} MiB`）；`ORTHRUS` 6 集均端到端 `{eff_summary['orth_6ds_wall_mean']}s`（峰值 RSS `{eff_summary['orth_max_rss_mib']} MiB`、VRAM `{eff_summary['orth_max_vram_mib']} MiB`）。"
    )
    lines.append(
        f"- **缓存回放开销已单列**：Stage 9G v1 全量 37 规则 × 双底座 + 5 池 + 4 排序纯 CPU 回放 30 格总计 `{eff_summary['g9_total_sec']}s`（峰值 RSS `{eff_summary['g9_peak_rss_mib']} MiB`，VRAM `0 MiB`）；本次封版合并与制表耗时 `{elapsed_sec:.2f}s`。"
    )
    lines.append(
        "- **明确标注 `MISSING` 的字段与最小补测对象**：① **本方法部署态单规则融合端到端在线推理耗时/峰值 RSS**（`MSTC_Main_and_LowFP_Deployed_Online` 的 `e2e_infer_time_sec` 与 `postproc_or_stream_sec` 标 `MISSING`，因历史 9A/9G 为多规则消融缓存回放而非单规则线上融合计时；**最小补测对象**：在 6 集或最重 `CADETS_E5 + THEIA_E5` 上做 1 种子 `S0` 的 GPU `test_inf` + 单规则闭窗流式 `M+G4_pair+G3_L` / `B+G4_pair+G3_L` 融合计时）；② **传统 5 基线 `S1–S4` 耗时**（仅 S0 实测，论文 S0 主表不缺）；③ **历史 P5.2 `ORTHRUS` `THEIA_E3/E5 S0–S2`** 复用了预构建 W2V 且 `val/test` 推理合并计时（已标 `MISSING` 分项）。"
    )
    lines.append("")

    # 0.8 Absolute paths of all outputs
    lines.append("### 0.8 全套输出文件绝对路径")
    lines.append("")
    deliverable_names = [
        "freeze_9g.py",
        "run_once.sh",
        "cells.csv",
        "dataset.csv",
        "macro.csv",
        "overlap.csv",
        "delay.csv",
        "baseline_audit.csv",
        "ablation.csv",
        "ablation.tex",
        "main_s0.tex",
        "paired_5seed.tex",
        "ranking.csv",
        "efficiency.csv",
        "REPORT_ZH.md",
        "SHA256SUMS.txt",
    ]
    for fn in deliverable_names:
        lines.append(f"- `{OUT_DIR / fn}`")
    lines.append(f"- 合并后逐格预测缓存（30 格）：`{PREDS_OUT_DIR}/<DS>_S<seed>.json`")
    lines.append(f"- 原 9G 评估器输出缓存（30 格）：`{EVAL_OUT_DIR}/<DS>_S<seed>.json`")
    lines.append("")

    # =========================================================================
    # SECTION 1: VELOX 0/0 10-CELL DETAIL TABLE
    # =========================================================================
    lines.append("## 1. 基线公平性与 VELOX `0/0` 10 格逐格核实表（[baseline_audit.csv](./baseline_audit.csv)）")
    lines.append("")
    lines.append("| 数据集 | 种子 | 选轮 | `val_threshold` (`val_max`) | `max(val_score)` | `max(test_score)` (全/评估宇宙) | `max(gt_test_score)` | 余量 `thr - max(test)` | 满足 `≤ thr`? | `TP/FP` | `ADP` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for zc in audit_summary["zero_cells"]:
        lines.append(
            f"| `{zc['dataset']}` | `S{zc['seed']}` | `{zc['selected_epoch']}` | `{zc['val_threshold']:.6f}` | `{zc['max_val_score']:.6f}` | "
            f"`{zc['max_test_score_exported']:.6f}` / `{zc['max_test_score_eval_universe']:.6f}` | `{zc['max_gt_test_score']:.6f}` | "
            f"`+{zc['margin_test_vs_thr']:.6f}` | **`{zc['max_test_le_val_threshold']}`** | `{zc['TP']}/{zc['FP']}` | `{zc['adp_pidsmaker']:.4f}` |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 2: THREE SINGLE-FACTOR ABLATIONS & SEPARATE ORACLE TABLE
    # =========================================================================
    lines.append("## 2. 三组单因素消融与独立 Oracle `ΔFP ≤ 100` 上限表（[ablation.csv](./ablation.csv) / [ablation.tex](./ablation.tex)）")
    lines.append("")
    lines.append("### 2.1 三组单因素对照与 Stage 9A 历史参照")
    lines.append("")
    lines.append("| 分组 | 方法 | 累计 TP/FP | 汇总 P | 6 集宏均 MCC (±std) | 相对对照 ΔMCC (5s W/T/L) | 最差 FP | 命中格 | 场景 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in ab_res["ablation_items"]:
        sm = item["summary"]
        is_c = (item["method"] == item["ref_method"])
        dm_s = "—" if is_c else f"`{sm['dmcc_ms'][0]:+.6f}` (`{sm['seed_wtl'][0]}/{sm['seed_wtl'][1]}/{sm['seed_wtl'][2]}`)"
        lines.append(
            f"| `{item['group_desc']}` | `{item['method']}` | `{sm['tp_total']}/{sm['fp_total']}` | `{sm['pooled_precision']:.4f}` | "
            f"`{sm['mcc_ms'][0]:.6f} ± {sm['mcc_ms'][1]:.6f}` | {dm_s} | `{sm['worst_fp']}` | `{sm['hit_cells']}/30` | `{sm['scenes_hit']}/60` |"
        )
    lines.append("")

    lines.append("### 2.2 独立 Oracle 表（`union5_stream`, `ΔFP ≤ 100`，TP 最优与 MCC 最优各自取自同一单行完整三元组）")
    lines.append("")
    lines.append("| 底座 | 分组 | TP 最优单行 `(ΔTP, ΔFP, MCC)` [排序 / 场景] | MCC 最优单行 `(ΔTP, ΔFP, MCC)` [排序 / 场景] |")
    lines.append("|---|---|---|---|")
    for bn in ("M", "B"):
        for grp in ("global_1", "by_dataset_6", "per_cell_30"):
            rt = ab_res["oracle_best"][(bn, grp, "tp")]
            rm_o = ab_res["oracle_best"][(bn, grp, "mcc")]
            lines.append(
                f"| `{bn}` | `{grp}` | `(+{int(rt['inc_TP'])}, +{int(rt['inc_FP'])}, {float(rt['macro_MCC']):.6f})` [`{rt['ranking']}`, `{int(rt['final_scenes'])}/60`] | "
                f"`(+{int(rm_o['inc_TP'])}, +{int(rm_o['inc_FP'])}, {float(rm_o['macro_MCC']):.6f})` [`{rm_o['ranking']}`, `{int(rm_o['final_scenes'])}/60`] |"
            )
    lines.append("")

    # =========================================================================
    # SECTION 3: DELAY SUMMARY TABLE
    # =========================================================================
    lines.append("## 3. 全部配对延迟汇总（[delay.csv](./delay.csv)）")
    lines.append("")
    lines.append("| 对照组 (`新 vs 原`) | 共同场景 | 提前 | 持平 | 延后 | 新增命中 | 漏失 | 双漏 | `Δt` 均值 / 中位数 / 最小 / 最大 (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for comp, dp in delay_summary["pairs"].items():
        lines.append(
            f"| `{dp['new_method']}` vs `{dp['ref_method']}` | `{dp['n_common']}` | `{dp['n_earlier']}` | `{dp['n_tie']}` | `{dp['n_later']}` | "
            f"`{dp['n_newly_detected']}` | `{dp['n_lost']}` | `{dp['n_missed_both']}` | "
            f"`{dp['mean_dt']:+.3f}` / `{dp['median_dt']:+.3f}` / `{dp['min_dt']:+.3f}` / `{dp['max_dt']:+.3f}` |"
        )
    lines.append("")

    rep_path = OUT_DIR / "REPORT_ZH.md"
    _atomic_write_text(rep_path, "\n".join(lines) + "\n")
    return rep_path


def write_sha256sums() -> Path:
    """Compute SHA256 for all frozen deliverables in OUT_DIR, excluding SHA256SUMS.txt and logs/."""
    out_lines: list[str] = []
    files: list[Path] = []
    for p in sorted(OUT_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT_DIR)
        if rel.parts[0] in ("logs", "__pycache__"):
            continue
        if rel.name == "SHA256SUMS.txt" or rel.suffix == ".tmp":
            continue
        files.append(p)
    for p in files:
        rel_str = p.relative_to(OUT_DIR).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        out_lines.append(f"{digest}  {rel_str}")
    sha_path = OUT_DIR / "SHA256SUMS.txt"
    _atomic_write_text(sha_path, "\n".join(out_lines) + "\n")
    return sha_path


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = perf_counter()
    print(f"[STAGE 9G FREEZE START] pid={os.getpid()} out_dir={OUT_DIR}", flush=True)
    m9g.selftest()

    # Phase 1: Merge & persist all 30 cell predictions BEFORE touching any test GT
    t1 = perf_counter()
    phase1_merge_and_persist_preds()
    print(f"[PHASE 1 DONE] 30/30 merged prediction caches persisted to {PREDS_OUT_DIR} ({perf_counter() - t1:.2f}s)", flush=True)

    # Phase 2: Load GT & run original 9G evaluator (strictly writing to OUT_DIR/cache/eval/)
    t2 = perf_counter()
    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    gt_bundles, persisted_preds, eval_9g_cells, ablation_ref_evals = phase2_evaluate_all_30(manifest)
    print(f"[PHASE 2 DONE] 30/30 evaluated via original 9G evaluator & single-rule baselines reconciled ({perf_counter() - t2:.2f}s)", flush=True)

    # Phase 3: Build cells.csv, dataset.csv, macro.csv, overlap.csv
    core_summaries, ov_summary = build_core_tables(gt_bundles, persisted_preds, eval_9g_cells)

    # Phase 4: Build delay.csv
    delay_summary = build_delay_csv(gt_bundles, persisted_preds)

    # Phase 5: Section 2 — Baseline fairness & VELOX 0/0 audit
    t_aud = perf_counter()
    audit_summary = build_baseline_audit_csv(manifest)
    print(f"[PHASE 5 DONE] baseline_audit.csv written ({perf_counter() - t_aud:.2f}s)", flush=True)

    # Phase 6: ablation.csv & ablation.tex
    ab_res = build_ablation_deliverables(eval_9g_cells, ablation_ref_evals, core_summaries)

    # Phase 7: ranking.csv, main_s0.tex, paired_5seed.tex (with 30/30 assertions!)
    mp_res = build_main_paired_and_ranking(eval_9g_cells, core_summaries)

    # Phase 8: efficiency.csv
    eff_summary = build_efficiency_csv(perf_counter() - t0)

    # Phase 9: REPORT_ZH.md & SHA256SUMS.txt
    total_sec = perf_counter() - t0
    build_report_zh(
        core_summaries=core_summaries,
        ov_summary=ov_summary,
        delay_summary=delay_summary,
        audit_summary=audit_summary,
        ab_res=ab_res,
        mp_res=mp_res,
        eff_summary=eff_summary,
        elapsed_sec=total_sec,
    )
    sha_path = write_sha256sums()

    # Required concise terminal summary!
    print("\n================ STAGE 9G FREEZE SUMMARY ================", flush=True)
    print("1) Three Final Operating Points (30/30 cells, 60 scenarios):", flush=True)
    for tag, lbl in (
        ("Main (\\methodMain)      ", "M+G4_pair+G3_L"),
        ("Low-FP (\\methodLowFP)   ", "B+G4_pair+G3_L"),
        ("Worst-FP Ctrl (B+G3_L)  ", "B+G3_L"),
    ):
        sm = core_summaries[lbl]
        po = mp_res["paired_stats"][lbl]["vs_ORTHRUS"]
        pv = mp_res["paired_stats"][lbl]["vs_VELOX"]
        print(
            f"   {tag} [{lbl:14s}] | TP/FP={sm['tp_total']}/{sm['fp_total']} (PoolP={sm['pooled_precision']:.4f}) | "
            f"MacroMCC={sm['mcc_ms'][0]:.6f}±{sm['mcc_ms'][1]:.6f} (dMCC vs base={sm['dmcc_ms'][0]:+.6f}, W/T/L={sm['seed_wtl'][0]}/{sm['seed_wtl'][1]}/{sm['seed_wtl'][2]}) | "
            f"WorstFP={sm['worst_fp']} ({sm['worst_fp_cell']}) | Cells={sm['hit_cells']}/30 | Sc={sm['scenes_hit']}/60 | "
            f"vs ORTHRUS={po['ratio']:.2f}x ({po['wtl'][0]}/{po['wtl'][1]}/{po['wtl'][2]}) | vs VELOX={pv['ratio']:.2f}x ({pv['wtl'][0]}/{pv['wtl'][1]}/{pv['wtl'][2]})",
            flush=True,
        )

    ov_M = ov_summary["by_base"]["M"]["total"]
    ov_B = ov_summary["by_base"]["B"]["total"]
    cb = ov_summary["cross_base"]
    print("\n2) Added TP/FP Overlap (G4_pair vs G3_L beyond base):", flush=True)
    print(
        f"   Base M: G4_only={ov_M['G4_only_TP']}/{ov_M['G4_only_FP']}, G3_only={ov_M['G3_only_TP']}/{ov_M['G3_only_FP']}, "
        f"intersect={ov_M['intersect_TP']}/{ov_M['intersect_FP']}, union=+{ov_M['union_added_TP']}/+{ov_M['union_added_FP']}",
        flush=True,
    )
    print(
        f"   Base B: G4_only={ov_B['G4_only_TP']}/{ov_B['G4_only_FP']}, G3_only={ov_B['G3_only_TP']}/{ov_B['G3_only_FP']}, "
        f"intersect={ov_B['intersect_TP']}/{ov_B['intersect_FP']}, union=+{ov_B['union_added_TP']}/+{ov_B['union_added_FP']}",
        flush=True,
    )
    print(
        f"   Cross-base added-set equality (M vs B): G4_pair={cb['G4_pair']['equal']}, "
        f"G3_L={cb['G3_L']['equal']}, G4_pair+G3_L={cb['G4_pair+G3_L']['equal']}",
        flush=True,
    )

    print("\n3) Baseline Fairness & VELOX 0/0 Audit (baseline_audit.csv):", flush=True)
    print(
        f"   VELOX unified config across 30/30 cells: OFFICIAL_DEFAULT (encoder=none, use_kmeans=False, untuned, 128d train-only W2V, max_val_loss); "
        f"UNIFIED_ALIGNMENT (num_epochs 12->8, best_model_selection best_adp->min_val_loss, manifest strict-forward splits, deterministic=True).",
        flush=True,
    )
    print(
        f"   VELOX 0/0 10-cell check (CADETS_E3 S0..S4 & CLEARSCOPE_E3 S0..S4): "
        f"all_10_verified={audit_summary['all_10_verified']} (10/10 satisfy max(test_score) < val_threshold == max(val_score), 0 alerts genuine).",
        flush=True,
    )

    print(
        f"\n[STAGE 9G FREEZE COMPLETE] wall={perf_counter() - t0:.2f}s peak_rss={peak_rss_mib():.1f}MiB sha256={sha_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
