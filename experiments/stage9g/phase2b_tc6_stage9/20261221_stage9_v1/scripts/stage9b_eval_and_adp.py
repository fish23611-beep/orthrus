#!/usr/bin/env python3
"""Stage 9B/9C Unified Evaluator, PIDSMaker-Exact ADP/AP Calculator & Table Compiler.

Computes on the EXACT canonical `eval_universe` (sorted `entity_type:uuid`, SHA256 verified against
Stage 7 `benchmark_manifest.json`) and scenario-level GT:
  1. Per-cell binary evaluation (TP, FP, FN, TN, Precision, Recall, F1, MCC, scenarios, coverage)
  2. Unified continuous ranking evaluation:
     - `adp_pidsmaker`: exact PIDSMaker 6.0.0 `detected_attacks_vs_precision` trapezoid area on
       canonical-key sorted `eval_universe` (uncovered nodes receive `min_score - 1.0`).
     - `adp_tie_safe`: strict atomic tie-group ADP (evaluates precision & newly detected attacks
       only at tie-group boundaries, immune to arbitrary tie ordering).
     - `ap_full`: tie-safe full-universe Average Precision (matching Stage 7/8 `rank_report`).
     - `oracle_mcc`: best tie-respecting threshold MCC on the continuous score.
  3. Compiles:
     - `unified_8methods_s0.csv`: 100% unified-config 8 methods x 6 datasets S0 table
       (with legacy Postgres tuned VELOX THEIA_E3/E5 preserved in separate footnote rows).
     - `three_strong_5seed.csv`: MSTC vs ORTHRUS vs unified VELOX across 6 datasets x 5 seeds
       (3-tier summary: 5-seed mean +- std, best global single seed, per-dataset best seed).
     - `adp.csv`: full AP & scenario-level ADP across MSTC (multiple continuous scores, 30 cells)
       + all 7 baselines (S0 + ORTHRUS & VELOX multi-seed + legacy VELOX footnote).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

STAGE9_DIR = Path("experiments/stage9g/phase2b_tc6_stage9/20261221_stage9_v1").resolve()
STAGE8_DIR = Path("experiments/stage9g/phase2b_tc6_stage8/20261220_stage8_v1").resolve()
STAGE7_DIR = Path("experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1").resolve()
P3_ROOT = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
PM6_SRC = Path("experiments/stage9g/pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0").resolve()
PROBE_DIR = Path("experiments/stage9g").resolve()

for _p in (str(PROBE_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mstc_stage7_probe import rank_report  # noqa: E402

B8_CELLS = STAGE8_DIR / "baselines_8b/cells"
B9_DIR = STAGE9_DIR / "baselines_9b"
B9_CELLS = B9_DIR / "cells"
ADP_CACHE_DIR = STAGE9_DIR / "cache/adp_cells"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS_5 = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
NODE_TYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

ROOT = Path("experiments/stage9g").resolve()
ORTHRUS_LEGACY_RUNS = {
    "THEIA_E3": {
        0: ROOT / "artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0",
        1: ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1",
        2: ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2",
    },
    "THEIA_E5": {
        0: ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0",
        1: ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1",
        2: ROOT / "artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2",
    },
}
ORTHRUS_LEGACY_META = {
    "THEIA_E3": ROOT / "artifacts/u4090_e3/graph_construction/THEIA_E3/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/node_id_to_uuid.pkl",
    "THEIA_E5": ROOT / "artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata/node_id_to_uuid.pkl",
}
VELOX_LEGACY_EXPORTS = Path("experiments/stage9g/baselines/velox_artifacts/exports").resolve()
PM6_THEIA_EXPORTS = ROOT / "pidsmaker_5baselines_repro/exports"

_TRUTH_CACHE: dict[str, dict[str, Any]] = {}


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for s in lines:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def scalar_mcc(tp: int, fp: int, n: int, p: int) -> float:
    k = tp + fp
    d = float(k) * float(n - k) * float(p) * float(n - p)
    if d <= 0.0:
        return 0.0
    return float(tp * n - k * p) / math.sqrt(d)


def load_dataset_truth(ds: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    if ds in _TRUTH_CACHE:
        return _TRUTH_CACHE[ds]
    if manifest is None:
        manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    cdir = P3_ROOT / "cache" / ds
    ds_mf = manifest["datasets"][ds]
    gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
    with np.load(cdir / "compact_test.npz") as te:
        te_uniq = np.unique(np.concatenate([te["src"], te["dst"]]))
    te_set = set(te_uniq.tolist())
    assert len(te_set) == int(ds_mf["eval_universe"])

    gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
    scen_names = sorted(Path(sn).stem for sn in gt_info["scenarios"].keys())
    scen_nids = {
        Path(sn).stem: set(int(x) for x in sinfo["in_fused_test_nids"])
        for sn, sinfo in gt_info["scenarios"].items()
    }

    records: list[tuple[str, str, int]] = []  # (stable_key, uuid, nid)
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
                sk = f"{NODE_TYPE_ID_TO_NAME[int(parts[1])]}:{parts[2]}"
                records.append((sk, parts[2], nid))

    assert len(records) == len(te_set)
    records.sort(key=lambda x: x[0])  # Canonical stable key order!
    assert sha256_lines([r[0] for r in records]) == ds_mf["eval_universe_stable_keys_sha256"]

    uuids = [r[1] for r in records]
    nids = np.array([r[2] for r in records], dtype=np.int64)
    uuid_to_pos = {u: i for i, u in enumerate(uuids)}
    nid_to_pos = {int(n): i for i, n in enumerate(nids.tolist())}
    assert len(uuid_to_pos) == len(te_set)

    gt_mask = np.zeros(len(records), dtype=bool)
    for gn in gt_nids:
        gt_mask[nid_to_pos[gn]] = True
    assert int(gt_mask.sum()) == int(ds_mf["n_gt_active"])

    # Map pos -> list of attack indices (0..n_scen-1)
    pos_to_attacks: dict[int, list[int]] = {}
    scen_uuids: dict[str, set[str]] = {}
    for ai, sn in enumerate(scen_names):
        s_u = set()
        for gn in scen_nids[sn]:
            pos = nid_to_pos[gn]
            pos_to_attacks.setdefault(pos, []).append(ai)
            s_u.add(uuids[pos])
        scen_uuids[sn] = s_u

    truth = {
        "dataset": ds,
        "eval_universe": len(records),
        "n_gt_active": int(gt_mask.sum()),
        "n_scenarios": len(scen_names),
        "scen_names": scen_names,
        "uuids": uuids,
        "nids": nids,
        "uuid_to_pos": uuid_to_pos,
        "nid_to_pos": nid_to_pos,
        "eval_uuids": set(uuids),
        "gt_uuids": {uuids[nid_to_pos[gn]] for gn in gt_nids},
        "scen_uuids": scen_uuids,
        "gt_mask": gt_mask,
        "pos_to_attacks": pos_to_attacks,
    }
    _TRUTH_CACHE[ds] = truth
    return truth


def compute_pidsmaker_adp_exact(
    scores: np.ndarray,
    gt_mask: np.ndarray,
    pos_to_attacks: dict[int, list[int]],
    n_scenarios: int,
) -> dict[str, float]:
    """Compute BOTH:
      1. Exact PIDSMaker 6.0.0 `detected_attacks_vs_precision` trapezoid area (`adp_pidsmaker`)
         on canonical-key-sorted `eval_universe` (matches `PIDSMaker-6.0.0/evaluation_utils.py:806-845`).
      2. Strict atomic tie-group ADP (`adp_tie_safe`): evaluates precision & detected attack % ONLY
         at score tie-group boundaries (invariant to tie permutation).
      3. Full-universe tie-safe Average Precision (`ap_full`) and `oracle_mcc`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(gt_mask, dtype=bool)
    n = int(sc.size)
    assert n == int(y.size) and n > 0 and n_scenarios > 0
    if not np.all(np.isfinite(sc)):
        finite = sc[np.isfinite(sc)]
        fill = (float(np.min(finite)) - 1.0) if finite.size else 0.0
        sc = np.where(np.isfinite(sc), sc, fill)

    # 1. Exact PIDSMaker formula (stable descending sort by canonical order for determinism)
    # Note: PIDSMaker uses np.argsort(sc)[::-1]; we use stable mergesort reversed to guarantee
    # exact canonical reproducibility without platform quicksort variance.
    order = np.argsort(sc, kind="stable")[::-1]
    sorted_y = y[order]
    tp = np.cumsum(sorted_y, dtype=np.int64)
    fp = np.cumsum(~sorted_y, dtype=np.int64)
    precisions = tp / (tp + fp)

    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    first_rank: dict[int, int] = {}
    for pos, atts in pos_to_attacks.items():
        if y[pos]:
            r_pos = int(rank[pos])
            for a in atts:
                prev = first_rank.get(a)
                if prev is None or r_pos < prev:
                    first_rank[a] = r_pos
    fr_sorted = np.sort(np.fromiter(first_rank.values(), dtype=np.int64)) if first_rank else np.empty(0, dtype=np.int64)
    detected = np.searchsorted(fr_sorted, np.arange(n, dtype=np.int64), side="right")
    percentages = (detected / float(n_scenarios)) * 100.0

    x = np.concatenate(([0.0], precisions))
    y_pct = np.concatenate(([0.0], percentages))
    by_x = np.argsort(x, kind="stable")
    x_s, y_s = x[by_x], y_pct[by_x]
    starts = np.flatnonzero(np.r_[True, x_s[1:] != x_s[:-1]])
    ux = x_s[starts]
    uy = np.maximum.reduceat(y_s, starts)
    adp_pm = float(np.trapezoid(uy, ux) / 100.0) if hasattr(np, "trapezoid") else float(np.trapz(uy, ux) / 100.0)

    # 2. Strict atomic tie-group ADP (evaluates only at tie-group ends)
    s_ord = sc[order]
    tie_ends = np.r_[np.flatnonzero(s_ord[:-1] != s_ord[1:]) + 1, n]  # 1-based prefix lengths
    # Map each rank -> tie-group end rank (0-based)
    tg_idx = np.searchsorted(tie_ends - 1, np.arange(n, dtype=np.int64), side="left")
    tg_end_rank = (tie_ends - 1)[tg_idx]
    first_rank_tg: dict[int, int] = {}
    for pos, atts in pos_to_attacks.items():
        if y[pos]:
            rtg = int(tg_end_rank[rank[pos]])
            for a in atts:
                prev = first_rank_tg.get(a)
                if prev is None or rtg < prev:
                    first_rank_tg[a] = rtg
    fr_tg_sorted = np.sort(np.fromiter(first_rank_tg.values(), dtype=np.int64)) if first_rank_tg else np.empty(0, dtype=np.int64)
    end_ranks = tie_ends - 1
    prec_tg = tp[end_ranks] / (tp[end_ranks] + fp[end_ranks])
    det_tg = np.searchsorted(fr_tg_sorted, end_ranks, side="right")
    pct_tg = (det_tg / float(n_scenarios)) * 100.0
    xt = np.concatenate(([0.0], prec_tg))
    yt = np.concatenate(([0.0], pct_tg))
    by_xt = np.argsort(xt, kind="stable")
    xt_s, yt_s = xt[by_xt], yt[by_xt]
    st_t = np.flatnonzero(np.r_[True, xt_s[1:] != xt_s[:-1]])
    uxt = xt_s[st_t]
    uyt = np.maximum.reduceat(yt_s, st_t)
    adp_tg = float(np.trapezoid(uyt, uxt) / 100.0) if hasattr(np, "trapezoid") else float(np.trapz(uyt, uxt) / 100.0)

    # 3. Tie-safe full-universe AP and oracle MCC via upstream rank_report
    rr = rank_report(sc, y, ks=(20, 50, 100))

    # Also compute precision at 100% scenario detection (best tie-respecting prefix detecting all attacks)
    if len(first_rank_tg) == n_scenarios:
        req_r = max(first_rank_tg.values())
        tp_all = int(tp[req_r])
        fp_all = int(fp[req_r])
        prec_all = tp_all / float(tp_all + fp_all)
    else:
        fp_all = -1
        prec_all = 0.0

    return {
        "adp_pidsmaker": round(adp_pm, 6),
        "adp_tie_safe": round(adp_tg, 6),
        "ap_full": round(float(rr["ap_full_denom"]), 6),
        "oracle_mcc": round(float(rr["oracle_mcc"]), 6),
        "tp20": round(float(rr["tp20"]), 3),
        "tp100": round(float(rr["tp100"]), 3),
        "fp_if_all_scenarios": int(fp_all),
        "prec_if_all_scenarios": round(float(prec_all), 6),
    }


def align_uuid_scores_to_universe(
    uuids: np.ndarray,
    scores: np.ndarray,
    truth: dict[str, Any],
) -> tuple[np.ndarray, int]:
    """Map exported `(node_uuid, anomaly_score)` onto canonical `eval_universe` vector.
    Uncovered universe nodes receive `min_finite_score - 1.0`.
    """
    n = truth["eval_universe"]
    u2p = truth["uuid_to_pos"]
    sc_in = np.asarray(scores, dtype=np.float64)
    u_in = np.asarray(uuids, dtype=str)
    out = np.full(n, np.nan, dtype=np.float64)
    cov = 0
    for u, s in zip(u_in.tolist(), sc_in.tolist()):
        pos = u2p.get(u)
        if pos is not None:
            if math.isnan(out[pos]):
                cov += 1
                out[pos] = s
            elif s > out[pos]:
                out[pos] = s
    fin = out[np.isfinite(out)]
    fill = (float(np.min(fin)) - 1.0) if fin.size else -1.0
    out = np.where(np.isfinite(out), out, fill)
    return out, cov


def evaluate_export_npz(
    *,
    dataset: str,
    baseline: str,
    seed: int,
    export_npz: Path,
    protocol_note: str,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    truth = load_dataset_truth(dataset, manifest)
    with np.load(export_npz, allow_pickle=True) as z:
        uuids = np.asarray(z["node_uuid"], dtype=str)
        pred_bin = np.asarray(z["pred_binary"]).astype(bool)
        has_cont = "anomaly_score" in z
        raw_scores = np.asarray(z["anomaly_score"], dtype=np.float64) if has_cont else None
        ep = int(z["selected_epoch"].item()) if "selected_epoch" in z else -1
        thr = float(z["threshold_native"].item()) if "threshold_native" in z else float("nan")
        thr_m = str(z["threshold_method"].item()) if "threshold_method" in z else ""

    exp_set = set(uuids.tolist())
    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]

    cov_eval = len(exp_set & eval_uuids)
    cov_gt = len(exp_set & gt_uuids)
    cov_rate = round(cov_eval / float(len(eval_uuids)), 6)

    pred_uuids = set(uuids[pred_bin].tolist())
    pred_in = pred_uuids & eval_uuids
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids

    n = truth["eval_universe"]
    p = truth["n_gt_active"]
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p - tp
    tn = n - p - fp
    assert tp + fp + fn + tn == n

    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p)) if p > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    mcc_v = scalar_mcc(tp, fp, n, p)
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if (tp_set & ss))

    rank_m: dict[str, Any] = {}
    if has_cont and raw_scores is not None:
        aligned_sc, cov_sc = align_uuid_scores_to_universe(uuids, raw_scores, truth)
        rank_m = compute_pidsmaker_adp_exact(
            aligned_sc, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
        )
        rank_m["score_available"] = True
        rank_m["score_cov_nodes"] = cov_sc
    else:
        rank_m = {"score_available": False}

    status = "ALIGNED_EXACT_SPLIT_AND_UUID" if cov_eval == n else "ALIGNED_SPLIT_NATIVE_REL_PARTIAL_UUID"
    return {
        "baseline": baseline,
        "dataset": dataset,
        "seed": seed,
        "status": "DONE",
        "protocol_status": status,
        "protocol_note": protocol_note,
        "selected_epoch": ep,
        "threshold_method": thr_m,
        "threshold_native": None if math.isnan(thr) else round(thr, 6),
        "eval_universe": n,
        "n_gt_active": p,
        "exported_test_nodes": int(len(exp_set)),
        "covered_eval_nodes": cov_eval,
        "covered_gt_nodes": cov_gt,
        "uuid_coverage_rate": cov_rate,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1": round(f1, 6),
        "MCC": round(mcc_v, 6),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": len(scen_uuids),
        "scenarios_detected": ";".join(sc_det),
        **rank_m,
        "source_artifact": str(export_npz),
    }


def evaluate_orthrus_legacy_run_full(ds: str, seed: int, run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Evaluate existing P5.2 Native ORTHRUS run (THEIA_E3/E5 S0..S2) for BOTH binary & continuous ADP/AP."""
    cache_p = ADP_CACHE_DIR / f"ORTHRUS_LEGACY_{ds}_S{seed}.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    truth = load_dataset_truth(ds, manifest)
    with ORTHRUS_LEGACY_META[ds].open("rb") as fh:
        nid2uuid = pickle.load(fh)

    v = np.load(run_dir / "selected_validation.npy")
    te = np.load(run_dir / "test_events_raw.npy")
    val_max = float(np.max(v["score_raw"].astype(np.float64)))

    te_src = te["srcnode"].astype(np.int64, copy=False)
    te_dst = te["dstnode"].astype(np.int64, copy=False)
    te_s = te["score_raw"].astype(np.float64, copy=False)
    max_nid = int(max(te_src.max(), te_dst.max())) + 1
    node_max = np.full(max_nid, -np.inf, dtype=np.float64)
    np.maximum.at(node_max, te_src, te_s)
    np.maximum.at(node_max, te_dst, te_s)

    act_nids = np.flatnonzero(np.isfinite(node_max))
    uuids_list = []
    scores_list = []
    preds_list = []
    for nid in act_nids.tolist():
        u = nid2uuid.get(nid)
        if u is not None:
            sc_v = float(node_max[nid])
            uuids_list.append(str(u))
            scores_list.append(sc_v)
            preds_list.append(sc_v > val_max)

    uuids_arr = np.asarray(uuids_list, dtype=str)
    scores_arr = np.asarray(scores_list, dtype=np.float64)
    preds_arr = np.asarray(preds_list, dtype=bool)
    aligned_sc, cov_sc = align_uuid_scores_to_universe(uuids_arr, scores_arr, truth)
    rank_m = compute_pidsmaker_adp_exact(
        aligned_sc, truth["gt_mask"], truth["pos_to_attacks"], truth["n_scenarios"]
    )

    eval_uuids = truth["eval_uuids"]
    gt_uuids = truth["gt_uuids"]
    scen_uuids = truth["scen_uuids"]
    pred_in = set(uuids_arr[preds_arr].tolist()) & eval_uuids
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    n = truth["eval_universe"]
    p = truth["n_gt_active"]
    tp, fp = len(tp_set), len(fp_set)
    fn, tn = p - tp, n - p - fp
    prec = tp / float(tp + fp) if (tp + fp) else 0.0
    rec = tp / float(p) if p else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    mcc_v = scalar_mcc(tp, fp, n, p)
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if (tp_set & ss))

    lock_p = run_dir / "SELECTED_CHECKPOINT_LOCK.json"
    ep = int(json.loads(lock_p.read_text()).get("epoch", -1)) if lock_p.exists() else -1
    res = {
        "baseline": "ORTHRUS",
        "dataset": ds,
        "seed": seed,
        "status": "DONE_LEGACY_P52",
        "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
        "protocol_note": f"P5.2 Native ORTHRUS VMO (train-only W2V, val_max={val_max:.6f}, no K-means, ep={ep})",
        "selected_epoch": ep,
        "threshold_method": "val_max",
        "threshold_native": round(val_max, 6),
        "eval_universe": n,
        "n_gt_active": p,
        "covered_eval_nodes": cov_sc,
        "covered_gt_nodes": p,
        "uuid_coverage_rate": round(cov_sc / float(n), 6),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": round(prec, 6), "Recall": round(rec, 6), "F1": round(f1, 6), "MCC": round(mcc_v, 6),
        "n_scenarios_detected": len(sc_det), "n_scenarios_total": len(scen_uuids),
        "scenarios_detected": ";".join(sc_det),
        "score_available": True,
        "score_cov_nodes": cov_sc,
        **rank_m,
        "source_artifact": str(run_dir),
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def get_cached_npz_eval(
    cache_key: str,
    *,
    dataset: str,
    baseline: str,
    seed: int,
    export_npz: Path,
    protocol_note: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    cache_p = ADP_CACHE_DIR / f"{cache_key}.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    res = evaluate_export_npz(
        dataset=dataset,
        baseline=baseline,
        seed=seed,
        export_npz=export_npz,
        protocol_note=protocol_note,
        manifest=manifest,
    )
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _locate_baseline_cell(
    bl: str, ds: str, seed: int, manifest: dict[str, Any], *, prefer_unified_velox: bool = True
) -> dict[str, Any] | None:
    """Locate and evaluate (with JSON cache) any completed baseline cell across Stage 9B, Stage 8B, and Stage 7."""
    # 0. Explicit legacy Postgres --tuned VELOX request (footnote only)
    if bl == "VELOX" and not prefer_unified_velox and ds in ("THEIA_E3", "THEIA_E5") and seed in (0, 1, 2):
        npz_v = VELOX_LEGACY_EXPORTS / f"{ds}_seed{seed}_export.npz"
        if npz_v.exists():
            res = get_cached_npz_eval(
                f"LEGACY_VELOX_{ds}_S{seed}",
                dataset=ds, baseline="VELOX_LEGACY_PG_TUNED", seed=seed,
                export_npz=npz_v,
                protocol_note="Legacy Postgres --tuned VELOX (train-only W2V, val_max, no K-means, model_epoch_7; footnote only)",
                manifest=manifest,
            )
            res["run_origin"] = "DONE_LEGACY_PG_TUNED"
            return res
        return None

    # 1. Stage 9B completed cell (highest priority — covers unified VELOX THEIA S0, ORTHRUS 20 cells, VELOX 24 cells)
    c9 = B9_CELLS / f"{bl}_{ds}_S{seed}"
    ev9 = c9 / "unified_eval.json"
    if ev9.exists():
        ev = json.loads(ev9.read_text(encoding="utf-8"))
        res9 = c9 / "resources.json"
        if res9.exists():
            rd = json.loads(res9.read_text(encoding="utf-8"))
            ev.setdefault("wall_sec", rd.get("wall_sec", ""))
            ev.setdefault("peak_rss_gib", rd.get("peak_rss_gib", ""))
            ev.setdefault("peak_vram_mib", rd.get("peak_vram_mib", ""))
        ev["run_origin"] = "DONE_STAGE9B"
        return ev

    # 2. Stage 8B completed cell (covers CADETS/CLEARSCOPE S0 for all 7 baselines)
    if seed == 0 and ds in ("CADETS_E3", "CLEARSCOPE_E3", "CADETS_E5", "CLEARSCOPE_E5"):
        c8 = B8_CELLS / f"{bl}_{ds}_S0"
        npz8 = c8 / "node_preds.npz"
        ev8_p = c8 / "unified_eval.json"
        if npz8.exists() and ev8_p.exists():
            ev8 = json.loads(ev8_p.read_text(encoding="utf-8"))
            res = get_cached_npz_eval(
                f"S8B_{bl}_{ds}_S0",
                dataset=ds, baseline=bl, seed=0,
                export_npz=npz8, protocol_note=ev8.get("protocol_note", ""), manifest=manifest,
            )
            res8 = c8 / "resources.json"
            if res8.exists():
                rd = json.loads(res8.read_text(encoding="utf-8"))
                res["wall_sec"] = rd.get("wall_sec", "")
                res["peak_rss_gib"] = rd.get("peak_rss_gib", "")
                res["peak_vram_mib"] = rd.get("peak_vram_mib", "")
            res["run_origin"] = "DONE_STAGE8B"
            return res

    # 3. Existing Stage 7 aligned THEIA_E3 / THEIA_E5 cells
    if ds in ("THEIA_E3", "THEIA_E5"):
        if bl == "ORTHRUS" and seed in ORTHRUS_LEGACY_RUNS[ds]:
            rdir = ORTHRUS_LEGACY_RUNS[ds][seed]
            if (rdir / "test_events_raw.npy").exists():
                res = evaluate_orthrus_legacy_run_full(ds, seed, rdir, manifest)
                res["run_origin"] = "DONE_LEGACY_P52"
                return res
        if bl == "VELOX" and not prefer_unified_velox and seed in (0, 1, 2):
            npz_v = VELOX_LEGACY_EXPORTS / f"{ds}_seed{seed}_export.npz"
            if npz_v.exists():
                res = get_cached_npz_eval(
                    f"LEGACY_VELOX_{ds}_S{seed}",
                    dataset=ds, baseline="VELOX_LEGACY_PG_TUNED", seed=seed,
                    export_npz=npz_v,
                    protocol_note="Legacy Postgres --tuned VELOX (train-only W2V, val_max, no K-means, model_epoch_7; footnote only)",
                    manifest=manifest,
                )
                res["run_origin"] = "DONE_LEGACY_PG_TUNED"
                return res
        if bl in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS") and seed == 0:
            # Find exact export from Stage 7 baseline_alignment.csv
            if bl == "THREATRACE" and ds == "THEIA_E3":
                npz_p = PM6_THEIA_EXPORTS / "THEIA_E3/THEIA_E3_threatrace_phase1_accept_seed0_node_preds.npz"
            else:
                npz_p = PM6_THEIA_EXPORTS / f"{ds}/{ds}_{bl.lower()}_seed0_b1_node_preds.npz"
            if npz_p.exists():
                res = get_cached_npz_eval(
                    f"S7_PM6_{bl}_{ds}_S0",
                    dataset=ds, baseline=bl, seed=0,
                    export_npz=npz_p,
                    protocol_note="PIDSMaker 6.0.0 no-leak B1 (no --tuned, strict-forward manifest splits)",
                    manifest=manifest,
                )
                res["run_origin"] = "DONE_STAGE7_EXISTING"
                return res

    return None


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def compile_all_stage9_tables() -> dict[str, Path]:
    """Compile:
      - unified_8methods_s0.csv
      - three_strong_5seed.csv
      - adp.csv
    Reads Stage 9A outputs (if present) and Stage 8A replay30.csv so MSTC is always included.
    """
    manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))

    # Load MSTC Stage 8A replay30.csv & Stage 9A ablation30.csv / mstc_adp30.json (if produced)
    mstc_8a: dict[tuple[str, str, int], dict[str, Any]] = {}
    r30_p = STAGE8_DIR / "replay30.csv"
    if r30_p.exists():
        with r30_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["row_type"] == "cell":
                    mstc_8a[(row["method"], row["dataset"], int(row["seed"]))] = row

    mstc_9a: dict[tuple[str, str, int], dict[str, Any]] = {}
    ab30_p = STAGE9_DIR / "ablation30.csv"
    if ab30_p.exists():
        with ab30_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("row_type") == "cell":
                    mstc_9a[(row["method"], row["dataset"], int(row["seed"]))] = row

    mstc_adp_cells: list[dict[str, Any]] = []
    mstc_adp_p = STAGE9_DIR / "cache/mstc_adp30.json"
    if mstc_adp_p.exists():
        mstc_adp_cells = json.loads(mstc_adp_p.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1. unified_8methods_s0.csv (100% unified config 8 methods x 6 datasets S0)
    # ------------------------------------------------------------------
    u8_fields = [
        "row_type", "method", "dataset", "seed",
        "run_status", "protocol_status", "protocol_note",
        "eval_universe", "n_gt_active", "uuid_coverage_rate", "covered_gt_nodes",
        "selected_epoch", "threshold_native",
        "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total", "scenarios_detected",
        "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc",
        "wall_sec", "peak_rss_gib", "peak_vram_mib", "source_artifact",
    ]
    u8_rows: list[dict[str, Any]] = []
    u8_by_m: dict[str, list[dict[str, Any]]] = {}

    for bl in BASELINES_7:
        u8_by_m[bl] = []
        for ds in ALL_DATASETS:
            ds_mf = manifest["datasets"][ds]
            r = {k: "" for k in u8_fields}
            r.update(
                row_type="cell", method=bl, dataset=ds, seed=0,
                eval_universe=ds_mf["eval_universe"], n_gt_active=ds_mf["n_gt_active"],
                n_scenarios_total=len(ds_mf["scenarios"]),
            )
            ev = _locate_baseline_cell(bl, ds, 0, manifest, prefer_unified_velox=True)
            if ev is not None:
                r.update(
                    run_status=ev.get("run_origin", "DONE"),
                    protocol_status=ev["protocol_status"],
                    protocol_note=ev["protocol_note"],
                    uuid_coverage_rate=ev["uuid_coverage_rate"],
                    covered_gt_nodes=ev["covered_gt_nodes"],
                    selected_epoch=ev.get("selected_epoch", ""),
                    threshold_native=ev.get("threshold_native", ""),
                    TP=ev["TP"], FP=ev["FP"], FN=ev["FN"], TN=ev["TN"],
                    Precision=ev["Precision"], Recall=ev["Recall"], F1=ev["F1"], MCC=ev["MCC"],
                    n_scenarios_detected=ev["n_scenarios_detected"],
                    scenarios_detected=ev.get("scenarios_detected", ""),
                    adp_pidsmaker=ev.get("adp_pidsmaker", ""),
                    adp_tie_safe=ev.get("adp_tie_safe", ""),
                    ap_full=ev.get("ap_full", ""),
                    oracle_mcc=ev.get("oracle_mcc", ""),
                    wall_sec=ev.get("wall_sec", ""),
                    peak_rss_gib=ev.get("peak_rss_gib", ""),
                    peak_vram_mib=ev.get("peak_vram_mib", ""),
                    source_artifact=ev.get("source_artifact", ""),
                )
                u8_by_m[bl].append(r)
            else:
                r.update(run_status="PENDING", protocol_status="PENDING")
            u8_rows.append(r)

    # Footnote rows: legacy Postgres --tuned VELOX on THEIA_E3 & THEIA_E5 (S0)
    for ds in ("THEIA_E3", "THEIA_E5"):
        ev_leg = _locate_baseline_cell("VELOX", ds, 0, manifest, prefer_unified_velox=False)
        if ev_leg is not None and ev_leg.get("run_origin") == "DONE_LEGACY_PG_TUNED":
            ds_mf = manifest["datasets"][ds]
            r = {k: "" for k in u8_fields}
            r.update(
                row_type="footnote_legacy_velox", method="VELOX_LEGACY_PG_TUNED", dataset=ds, seed=0,
                run_status="FOOTNOTE_LEGACY_PG_TUNED",
                protocol_status=ev_leg["protocol_status"],
                protocol_note=ev_leg["protocol_note"],
                eval_universe=ds_mf["eval_universe"], n_gt_active=ds_mf["n_gt_active"],
                uuid_coverage_rate=ev_leg["uuid_coverage_rate"],
                covered_gt_nodes=ev_leg["covered_gt_nodes"],
                TP=ev_leg["TP"], FP=ev_leg["FP"], FN=ev_leg["FN"], TN=ev_leg["TN"],
                Precision=ev_leg["Precision"], Recall=ev_leg["Recall"], F1=ev_leg["F1"], MCC=ev_leg["MCC"],
                n_scenarios_detected=ev_leg["n_scenarios_detected"],
                n_scenarios_total=len(ds_mf["scenarios"]),
                scenarios_detected=ev_leg.get("scenarios_detected", ""),
                adp_pidsmaker=ev_leg.get("adp_pidsmaker", ""),
                adp_tie_safe=ev_leg.get("adp_tie_safe", ""),
                ap_full=ev_leg.get("ap_full", ""),
                oracle_mcc=ev_leg.get("oracle_mcc", ""),
                source_artifact=ev_leg.get("source_artifact", ""),
            )
            u8_rows.append(r)

    # Append MSTC Stage 8A reference + Stage 9A best methods at S0
    mstc_adp_lookup: dict[tuple[str, str, int], dict[str, Any]] = {
        (rec["score_name"], rec["dataset"], int(rec["seed"])): rec for rec in mstc_adp_cells
    }
    mstc_s0_specs: list[tuple[str, dict, str, str, str]] = [
        ("MSTC_S", mstc_8a, "S", "A", "Stage 8A strong base S (S0)"),
        ("MSTC_anchor_F", mstc_8a, "anchor_F", "ZA_floor", "Stage 8A anchor_F (S0)"),
        ("MSTC_anchor_F_G2_val_max", mstc_8a, "anchor_F_plus_G2_val_max", "ZA_floor", "Stage 8A anchor_F U G2_val_max (S0)"),
    ]
    # Add Stage 9A headline methods if ablation30.csv already exists
    for m9_key in (
        "R4_top2_coreAbs_W_resSafe_G_agree",
        "joint_agree",
        "R4_top2_coreAbs_W_resSafe_G_dual_q95",
        "R4_top2_coreAbs_W_resSafe_G_dual_max",
        "R4_max_coreAbs_W_resSafe_G_dual_q95",
        "R4_top2_coreRel_W_resSafe_G_dual_q95",
        "R4_core_W_residual_G",
    ):
        if any((m9_key, ds, 0) in mstc_9a for ds in ALL_DATASETS):
            mstc_s0_specs.append((f"MSTC_9A_{m9_key}", mstc_9a, m9_key, "MSTC_9A_rank", f"Stage 9A 3-channel FP-pruned {m9_key} (S0)"))

    for label, src_map, mkey, adp_score_key, note in mstc_s0_specs:
        u8_by_m[label] = []
        for ds in ALL_DATASETS:
            m = src_map.get((mkey, ds, 0))
            if m is None:
                continue
            r = {k: "" for k in u8_fields}
            adp_rec = mstc_adp_lookup.get((adp_score_key, ds, 0)) or mstc_adp_lookup.get(("A", ds, 0)) or {}
            r.update(
                row_type="cell", method=label, dataset=ds, seed=0,
                run_status="DONE_MSTC", protocol_status="ALIGNED_EXACT_SPLIT_AND_UUID",
                protocol_note=note,
                eval_universe=int(m["eval_universe"]), n_gt_active=int(m["n_gt_active"]),
                uuid_coverage_rate=1.0, covered_gt_nodes=int(m["n_gt_active"]),
                TP=int(m["TP"]), FP=int(m["FP"]), FN=int(m["FN"]), TN=int(m["TN"]),
                Precision=float(m["Precision"]), Recall=float(m["Recall"]),
                F1=float(m["F1"]), MCC=float(m["MCC"]),
                n_scenarios_detected=int(m["n_scenarios_detected"]),
                n_scenarios_total=int(m["n_scenarios_total"]),
                adp_pidsmaker=adp_rec.get("adp_pidsmaker", ""),
                adp_tie_safe=adp_rec.get("adp_tie_safe", ""),
                ap_full=adp_rec.get("ap_full", ""),
                oracle_mcc=adp_rec.get("oracle_mcc", ""),
                source_artifact=str(ab30_p if src_map is mstc_9a else r30_p),
            )
            u8_by_m[label].append(r)
            u8_rows.append(r)

    for mname in list(BASELINES_7) + [x[0] for x in mstc_s0_specs]:
        done_rows = u8_by_m.get(mname, [])
        n_done = len(done_rows)
        r = {k: "" for k in u8_fields}
        r.update(
            row_type="macro_6ds_s0", method=mname, dataset=f"MACRO_{n_done}OF6", seed=0,
            run_status=f"COMPLETED_{n_done}_OF_6",
            protocol_status="COMPLETE_6DS_UNIFIED" if n_done == 6 else f"PARTIAL_{n_done}_OF_6",
            protocol_note=f"100% unified-config equal-weight macro over {n_done}/6 datasets (S0)",
        )
        if n_done > 0:
            r.update(
                TP=sum(int(x["TP"]) for x in done_rows),
                FP=sum(int(x["FP"]) for x in done_rows),
                Precision=round(float(np.mean([float(x["Precision"]) for x in done_rows])), 6),
                Recall=round(float(np.mean([float(x["Recall"]) for x in done_rows])), 6),
                F1=round(float(np.mean([float(x["F1"]) for x in done_rows])), 6),
                MCC=round(float(np.mean([float(x["MCC"]) for x in done_rows])), 6),
                n_scenarios_detected=sum(int(x["n_scenarios_detected"]) for x in done_rows),
                n_scenarios_total=sum(int(x["n_scenarios_total"]) for x in done_rows),
            )
            adps = [float(x["adp_pidsmaker"]) for x in done_rows if x["adp_pidsmaker"] != ""]
            adp_ts = [float(x["adp_tie_safe"]) for x in done_rows if x["adp_tie_safe"] != ""]
            aps = [float(x["ap_full"]) for x in done_rows if x["ap_full"] != ""]
            if len(adps) == n_done:
                r["adp_pidsmaker"] = round(float(np.mean(adps)), 6)
                r["adp_tie_safe"] = round(float(np.mean(adp_ts)), 6)
                r["ap_full"] = round(float(np.mean(aps)), 6)
        u8_rows.append(r)

    out_u8 = STAGE9_DIR / "unified_8methods_s0.csv"
    with out_u8.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=u8_fields)
        w.writeheader()
        w.writerows(u8_rows)

    # ------------------------------------------------------------------
    # 2. three_strong_5seed.csv (MSTC vs ORTHRUS vs unified VELOX, 6 datasets x 5 seeds)
    # ------------------------------------------------------------------
    ts_fields = [
        "row_type", "method", "dataset", "seed", "n_seeds",
        "run_status", "eval_universe", "n_gt_active",
        "TP", "FP", "Precision", "Recall", "F1", "MCC",
        "n_scenarios_detected", "n_scenarios_total",
        "fp_le_9_nonempty", "adp_pidsmaker", "adp_tie_safe", "ap_full", "note",
    ]
    ts_rows: list[dict[str, Any]] = []

    def _append_5seed_family(method_label: str, cell_lookup: dict[tuple[str, int], dict[str, Any]], note: str = "") -> None:
        # Per-cell rows
        for ds in ALL_DATASETS:
            for s in SEEDS_5:
                c = cell_lookup.get((ds, s))
                r = {k: "" for k in ts_fields}
                if c is None:
                    r.update(row_type="cell", method=method_label, dataset=ds, seed=s, n_seeds=1, run_status="PENDING")
                else:
                    tp, fp = int(c["TP"]), int(c["FP"])
                    r.update(
                        row_type="cell", method=method_label, dataset=ds, seed=s, n_seeds=1,
                        run_status=c.get("run_origin", "DONE"),
                        eval_universe=c["eval_universe"], n_gt_active=c["n_gt_active"],
                        TP=tp, FP=fp,
                        Precision=float(c["Precision"]), Recall=float(c["Recall"]),
                        F1=float(c["F1"]), MCC=float(c["MCC"]),
                        n_scenarios_detected=int(c["n_scenarios_detected"]),
                        n_scenarios_total=int(c["n_scenarios_total"]),
                        fp_le_9_nonempty=int(tp > 0 and fp <= 9),
                        adp_pidsmaker=c.get("adp_pidsmaker", ""),
                        adp_tie_safe=c.get("adp_tie_safe", ""),
                        ap_full=c.get("ap_full", ""),
                        note=note,
                    )
                ts_rows.append(r)

        # Per-dataset mean+-std & best seed
        best_per_ds: dict[str, dict[str, Any]] = {}
        for ds in ALL_DATASETS:
            avail = [cell_lookup[(ds, s)] for s in SEEDS_5 if (ds, s) in cell_lookup]
            if not avail:
                continue
            r_ms = {k: "" for k in ts_fields}
            r_ms.update(
                row_type="dataset_mean_std", method=method_label, dataset=ds,
                seed=f"n={len(avail)}/5", n_seeds=len(avail),
                run_status="COMPLETE_5" if len(avail) == 5 else f"PARTIAL_{len(avail)}_OF_5",
                eval_universe=avail[0]["eval_universe"], n_gt_active=avail[0]["n_gt_active"],
                n_scenarios_total=avail[0]["n_scenarios_total"],
            )
            for k, nd in (("TP", 2), ("FP", 2), ("Precision", 6), ("Recall", 6), ("F1", 6), ("MCC", 6), ("n_scenarios_detected", 2)):
                mu, sd = _mean_std([float(x[k]) for x in avail])
                r_ms[k] = f"{mu:.{nd}f} ± {sd:.{nd}f}"
            r_ms["fp_le_9_nonempty"] = f"{sum(int(int(x['TP']) > 0 and int(x['FP']) <= 9) for x in avail)}/{len(avail)}"
            for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full"):
                vs = [float(x[rk]) for x in avail if x.get(rk, "") != ""]
                if len(vs) == len(avail):
                    mu, sd = _mean_std(vs)
                    r_ms[rk] = f"{mu:.6f} ± {sd:.6f}"
            ts_rows.append(r_ms)

            bs = max(
                [s for s in SEEDS_5 if (ds, s) in cell_lookup],
                key=lambda s: (float(cell_lookup[(ds, s)]["MCC"]), int(cell_lookup[(ds, s)]["TP"]), -int(cell_lookup[(ds, s)]["FP"])),
            )
            bc = cell_lookup[(ds, bs)]
            best_per_ds[ds] = {"seed": bs, **bc}
            r_bd = {k: "" for k in ts_fields}
            r_bd.update(
                row_type="best_per_dataset_seed", method=method_label, dataset=ds, seed=f"S{bs}", n_seeds=len(avail),
                run_status=bc.get("run_origin", "DONE"),
                eval_universe=bc["eval_universe"], n_gt_active=bc["n_gt_active"],
                TP=bc["TP"], FP=bc["FP"], Precision=bc["Precision"], Recall=bc["Recall"],
                F1=bc["F1"], MCC=bc["MCC"],
                n_scenarios_detected=bc["n_scenarios_detected"], n_scenarios_total=bc["n_scenarios_total"],
                fp_le_9_nonempty=int(int(bc["TP"]) > 0 and int(bc["FP"]) <= 9),
                adp_pidsmaker=bc.get("adp_pidsmaker", ""),
                adp_tie_safe=bc.get("adp_tie_safe", ""),
                ap_full=bc.get("ap_full", ""),
            )
            ts_rows.append(r_bd)

        # Complete seeds across all 6 datasets -> 6-ds macro 3-tier summary
        full_seeds = [s for s in SEEDS_5 if all((ds, s) in cell_lookup for ds in ALL_DATASETS)]
        if full_seeds:
            per_s = {}
            for s in full_seeds:
                cs = [cell_lookup[(ds, s)] for ds in ALL_DATASETS]
                per_s[s] = {
                    "TP": sum(int(x["TP"]) for x in cs),
                    "FP": sum(int(x["FP"]) for x in cs),
                    "Precision": float(np.mean([float(x["Precision"]) for x in cs])),
                    "Recall": float(np.mean([float(x["Recall"]) for x in cs])),
                    "F1": float(np.mean([float(x["F1"]) for x in cs])),
                    "MCC": float(np.mean([float(x["MCC"]) for x in cs])),
                    "n_scenarios_detected": sum(int(x["n_scenarios_detected"]) for x in cs),
                    "n_scenarios_total": sum(int(x["n_scenarios_total"]) for x in cs),
                    "fp_le_9_nonempty": sum(int(int(x["TP"]) > 0 and int(x["FP"]) <= 9) for x in cs),
                }
                for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full"):
                    vs = [float(x[rk]) for x in cs if x.get(rk, "") != ""]
                    per_s[s][rk] = float(np.mean(vs)) if len(vs) == 6 else None

            r_mac = {k: "" for k in ts_fields}
            tot_tp = sum(per_s[s]["TP"] for s in full_seeds)
            tot_fp = sum(per_s[s]["FP"] for s in full_seeds)
            tot_sc = sum(per_s[s]["n_scenarios_detected"] for s in full_seeds)
            tot_fp9 = sum(per_s[s]["fp_le_9_nonempty"] for s in full_seeds)
            worst_fp = max(int(cell_lookup[(ds, s)]["FP"]) for ds in ALL_DATASETS for s in full_seeds)
            r_mac.update(
                row_type="macro_6ds_mean_std", method=method_label, dataset="MACRO_6DS",
                seed=f"n={len(full_seeds)}/5", n_seeds=len(full_seeds),
                run_status="COMPLETE_30" if len(full_seeds) == 5 else f"COMPLETE_{len(full_seeds)*6}_OF_30",
                TP=f"{tot_tp} ({tot_tp/len(full_seeds):.1f}/seed)",
                FP=f"{tot_fp} ({tot_fp/len(full_seeds):.1f}/seed, max={worst_fp})",
                n_scenarios_detected=f"{tot_sc}/{12*len(full_seeds)}",
                n_scenarios_total=12 * len(full_seeds),
                fp_le_9_nonempty=f"{tot_fp9}/{6*len(full_seeds)}",
                note=note,
            )
            for k in ("Precision", "Recall", "F1", "MCC"):
                mu, sd = _mean_std([per_s[s][k] for s in full_seeds])
                r_mac[k] = f"{mu:.6f} ± {sd:.6f}"
            for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full"):
                vs = [per_s[s][rk] for s in full_seeds if per_s[s][rk] is not None]
                if len(vs) == len(full_seeds):
                    mu, sd = _mean_std(vs)
                    r_mac[rk] = f"{mu:.6f} ± {sd:.6f}"
            ts_rows.append(r_mac)

            bgs = max(full_seeds, key=lambda s: (per_s[s]["MCC"], per_s[s]["TP"], -per_s[s]["FP"]))
            r_bg = {k: "" for k in ts_fields}
            r_bg.update(
                row_type="best_global_seed", method=method_label, dataset="MACRO_6DS",
                seed=f"S{bgs}", n_seeds=len(full_seeds), run_status="DONE",
                TP=per_s[bgs]["TP"], FP=per_s[bgs]["FP"],
                Precision=round(per_s[bgs]["Precision"], 6), Recall=round(per_s[bgs]["Recall"], 6),
                F1=round(per_s[bgs]["F1"], 6), MCC=round(per_s[bgs]["MCC"], 6),
                n_scenarios_detected=per_s[bgs]["n_scenarios_detected"],
                n_scenarios_total=per_s[bgs]["n_scenarios_total"],
                fp_le_9_nonempty=f"{per_s[bgs]['fp_le_9_nonempty']}/6",
                adp_pidsmaker=round(per_s[bgs]["adp_pidsmaker"], 6) if per_s[bgs]["adp_pidsmaker"] is not None else "",
                adp_tie_safe=round(per_s[bgs]["adp_tie_safe"], 6) if per_s[bgs]["adp_tie_safe"] is not None else "",
                ap_full=round(per_s[bgs]["ap_full"], 6) if per_s[bgs]["ap_full"] is not None else "",
            )
            ts_rows.append(r_bg)

            if len(best_per_ds) == 6:
                r_bpd = {k: "" for k in ts_fields}
                r_bpd.update(
                    row_type="best_per_dataset_macro", method=method_label, dataset="MACRO_6DS",
                    seed=",".join(f"{ds[:3]}:S{best_per_ds[ds]['seed']}" for ds in ALL_DATASETS),
                    n_seeds=len(full_seeds), run_status="DONE",
                    TP=sum(int(best_per_ds[ds]["TP"]) for ds in ALL_DATASETS),
                    FP=sum(int(best_per_ds[ds]["FP"]) for ds in ALL_DATASETS),
                    Precision=round(float(np.mean([float(best_per_ds[ds]["Precision"]) for ds in ALL_DATASETS])), 6),
                    Recall=round(float(np.mean([float(best_per_ds[ds]["Recall"]) for ds in ALL_DATASETS])), 6),
                    F1=round(float(np.mean([float(best_per_ds[ds]["F1"]) for ds in ALL_DATASETS])), 6),
                    MCC=round(float(np.mean([float(best_per_ds[ds]["MCC"]) for ds in ALL_DATASETS])), 6),
                    n_scenarios_detected=sum(int(best_per_ds[ds]["n_scenarios_detected"]) for ds in ALL_DATASETS),
                    n_scenarios_total=12,
                )
                ts_rows.append(r_bpd)

    # Collect ORTHRUS (all 30) & unified VELOX (all 30)
    orthrus_map: dict[tuple[str, int], dict[str, Any]] = {}
    velox_map: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        for s in SEEDS_5:
            eo = _locate_baseline_cell("ORTHRUS", ds, s, manifest, prefer_unified_velox=True)
            if eo is not None:
                orthrus_map[(ds, s)] = eo
            ev = _locate_baseline_cell("VELOX", ds, s, manifest, prefer_unified_velox=True)
            if ev is not None:
                velox_map[(ds, s)] = ev

    _append_5seed_family("ORTHRUS", orthrus_map, "Native ORTHRUS VMO (6 datasets x 5 seeds)")
    _append_5seed_family("VELOX_UNIFIED", velox_map, "Unified PIDSMaker 6.0.0 velox.yml (ep<=8 min_val_loss, val_max, no K-means)")

    # MSTC 5-seed references (Stage 8A + Stage 9A)
    for label, src_map, mkey, adp_k in [
        ("MSTC_8A_S", mstc_8a, "S", "A"),
        ("MSTC_8A_anchor_F", mstc_8a, "anchor_F", "ZA_floor"),
        ("MSTC_8A_anchor_F_G2_val_max", mstc_8a, "anchor_F_plus_G2_val_max", "ZA_floor"),
    ]:
        cmap = {}
        for ds in ALL_DATASETS:
            for s in SEEDS_5:
                m = src_map.get((mkey, ds, s))
                if m is not None:
                    ar = mstc_adp_lookup.get((adp_k, ds, s)) or {}
                    cmap[(ds, s)] = {
                        **m, "run_origin": "DONE_STAGE8A",
                        "adp_pidsmaker": ar.get("adp_pidsmaker", ""),
                        "adp_tie_safe": ar.get("adp_tie_safe", ""),
                        "ap_full": ar.get("ap_full", ""),
                    }
        if cmap:
            _append_5seed_family(label, cmap, f"MSTC Stage 8A {mkey}")

    # Include top Stage 9A ablation variants if available
    if mstc_9a:
        m9_methods = sorted({k[0] for k in mstc_9a.keys()})
        for m9 in m9_methods:
            if any(tok in m9 for tok in ("W_resSafe", "G_dual", "R4_core_W_residual_G", "joint_AB", "joint_agree", "reference")):
                cmap = {}
                for ds in ALL_DATASETS:
                    for s in SEEDS_5:
                        m = mstc_9a.get((m9, ds, s))
                        if m is not None:
                            ar = mstc_adp_lookup.get(("MSTC_9A_rank", ds, s)) or mstc_adp_lookup.get(("A", ds, s)) or {}
                            cmap[(ds, s)] = {
                                **m, "run_origin": "DONE_STAGE9A",
                                "adp_pidsmaker": ar.get("adp_pidsmaker", ""),
                                "adp_tie_safe": ar.get("adp_tie_safe", ""),
                                "ap_full": ar.get("ap_full", ""),
                            }
                if cmap:
                    _append_5seed_family(f"MSTC_9A_{m9}", cmap, f"MSTC Stage 9A {m9}")

    out_ts = STAGE9_DIR / "three_strong_5seed.csv"
    with out_ts.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ts_fields)
        w.writeheader()
        w.writerows(ts_rows)

    # ------------------------------------------------------------------
    # 3. adp.csv (Unified AP & scenario-level ADP across MSTC + 7 baselines)
    # ------------------------------------------------------------------
    adp_fields = [
        "row_type", "family", "method", "dataset", "seed", "n_seeds",
        "eval_universe", "n_gt_active", "n_scenarios", "score_available", "uuid_coverage_rate",
        "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc",
        "tp20", "tp100", "fp_if_all_scenarios", "prec_if_all_scenarios", "note",
    ]
    adp_rows: list[dict[str, Any]] = []

    def _add_adp_family(fam: str, method: str, items: list[dict[str, Any]], note: str = "") -> None:
        by_ds: dict[str, list[dict[str, Any]]] = {}
        by_seed: dict[int, dict[str, dict[str, Any]]] = {}
        for it in items:
            ds = it["dataset"]
            s = int(it["seed"])
            by_ds.setdefault(ds, []).append(it)
            by_seed.setdefault(s, {})[ds] = it
            adp_rows.append({
                "row_type": "cell", "family": fam, "method": method, "dataset": ds, "seed": s, "n_seeds": 1,
                "eval_universe": it["eval_universe"], "n_gt_active": it["n_gt_active"],
                "n_scenarios": it.get("n_scenarios_total", it.get("n_scenarios", "")),
                "score_available": it.get("score_available", True),
                "uuid_coverage_rate": it.get("uuid_coverage_rate", 1.0),
                "adp_pidsmaker": it.get("adp_pidsmaker", ""),
                "adp_tie_safe": it.get("adp_tie_safe", ""),
                "ap_full": it.get("ap_full", ""),
                "oracle_mcc": it.get("oracle_mcc", ""),
                "tp20": it.get("tp20", ""), "tp100": it.get("tp100", ""),
                "fp_if_all_scenarios": it.get("fp_if_all_scenarios", ""),
                "prec_if_all_scenarios": it.get("prec_if_all_scenarios", ""),
                "note": note,
            })
        # Per-dataset mean+-std (when >=2 seeds)
        for ds in ALL_DATASETS:
            ds_it = by_ds.get(ds, [])
            if len(ds_it) >= 2:
                r = {k: "" for k in adp_fields}
                r.update(
                    row_type="dataset_mean_std", family=fam, method=method, dataset=ds,
                    seed=f"n={len(ds_it)}", n_seeds=len(ds_it),
                    eval_universe=ds_it[0]["eval_universe"], n_gt_active=ds_it[0]["n_gt_active"],
                    n_scenarios=ds_it[0].get("n_scenarios_total", ds_it[0].get("n_scenarios", "")),
                    score_available=True, note=note,
                )
                for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc"):
                    mu, sd = _mean_std([float(x[rk]) for x in ds_it])
                    r[rk] = f"{mu:.6f} ± {sd:.6f}"
                adp_rows.append(r)

        # S0 6-ds macro (if all 6 datasets have S0)
        if 0 in by_seed and len(by_seed[0]) == 6:
            s0_it = [by_seed[0][ds] for ds in ALL_DATASETS]
            r0 = {k: "" for k in adp_fields}
            r0.update(
                row_type="macro_6ds_s0", family=fam, method=method, dataset="MACRO_6DS", seed=0, n_seeds=1,
                score_available=True, note=f"S0 6-ds equal-weight macro; {note}",
            )
            for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc"):
                r0[rk] = round(float(np.mean([float(x[rk]) for x in s0_it])), 6)
            adp_rows.append(r0)

        # Multi-seed 6-ds macro mean+-std (when >=2 complete seeds)
        full_s = sorted(s for s, m in by_seed.items() if len(m) == 6)
        if len(full_s) >= 2:
            rm = {k: "" for k in adp_fields}
            rm.update(
                row_type="macro_6ds_mean_std", family=fam, method=method, dataset="MACRO_6DS",
                seed=f"n={len(full_s)}/5", n_seeds=len(full_s),
                score_available=True, note=f"{len(full_s)}-seed 6-ds macro; {note}",
            )
            for rk in ("adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc"):
                vals = [float(np.mean([float(by_seed[s][ds][rk]) for ds in ALL_DATASETS])) for s in full_s]
                mu, sd = _mean_std(vals)
                rm[rk] = f"{mu:.6f} ± {sd:.6f}"
            adp_rows.append(rm)

    # Add 7 baselines (S0 for all 7, plus multi-seed for ORTHRUS & VELOX_UNIFIED)
    for bl in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS"):
        its = [ev for ds in ALL_DATASETS if (ev := _locate_baseline_cell(bl, ds, 0, manifest)) is not None]
        if its:
            _add_adp_family("baseline_7", bl, its, "PIDSMaker 6.0.0 S0")
    if orthrus_map:
        _add_adp_family("baseline_7", "ORTHRUS", list(orthrus_map.values()), "Native ORTHRUS VMO")
    if velox_map:
        _add_adp_family("baseline_7", "VELOX_UNIFIED", list(velox_map.values()), "Unified PM6 velox.yml")

    # Footnote legacy VELOX ADP
    leg_velox = []
    for ds in ("THEIA_E3", "THEIA_E5"):
        for s in (0, 1, 2):
            ev = _locate_baseline_cell("VELOX", ds, s, manifest, prefer_unified_velox=False)
            if ev is not None and ev.get("run_origin") == "DONE_LEGACY_PG_TUNED":
                leg_velox.append(ev)
    if leg_velox:
        _add_adp_family("footnote_legacy", "VELOX_LEGACY_PG_TUNED", leg_velox, "Legacy Postgres --tuned VELOX (THEIA S0..S2)")

    # Add MSTC continuous scores from Stage 9A cache
    by_mstc_sc: dict[str, list[dict[str, Any]]] = {}
    for rec in mstc_adp_cells:
        by_mstc_sc.setdefault(rec["score_name"], []).append(rec)
    for sname, its in sorted(by_mstc_sc.items()):
        _add_adp_family("MSTC", f"MSTC_{sname}", its, f"MSTC continuous score {sname}")

    out_adp = STAGE9_DIR / "adp.csv"
    with out_adp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=adp_fields)
        w.writeheader()
        w.writerows(adp_rows)

    return {"unified_8methods_s0": out_u8, "three_strong_5seed": out_ts, "adp": out_adp}


def run_adp_self_test() -> None:
    """Verify exact equivalence with PIDSMaker 6.0.0 `plot_detected_attacks_vs_precision`."""
    sys.path.insert(0, str(PM6_SRC))
    from pidsmaker.detection.evaluation_methods.evaluation_utils import (
        plot_detected_attacks_vs_precision,
    )

    scores = np.array([10.0, 8.0, 6.0, 6.0, 2.0, 1.0], dtype=np.float64)
    nodes = list(range(6))
    gt = np.array([True, False, True, False, True, False], dtype=bool)
    p2a = {0: [0], 2: [0, 1], 4: [1]}
    ref = float(plot_detected_attacks_vs_precision(scores, nodes, p2a, gt.astype(int), None))
    got = compute_pidsmaker_adp_exact(scores, gt, p2a, n_scenarios=2)
    # Note: scores[2]==scores[3]==6.0 tie! On non-tied scores they must be bit-identical:
    scores_nt = np.array([10.0, 8.0, 6.5, 6.0, 2.0, 1.0], dtype=np.float64)
    ref_nt = float(plot_detected_attacks_vs_precision(scores_nt, nodes, p2a, gt.astype(int), None))
    got_nt = compute_pidsmaker_adp_exact(scores_nt, gt, p2a, n_scenarios=2)
    assert abs(ref_nt - got_nt["adp_pidsmaker"]) < 1e-6, f"ADP mismatch: {ref_nt} vs {got_nt}"
    assert abs(got_nt["adp_pidsmaker"] - got_nt["adp_tie_safe"]) < 1e-6
    print(f"[ADP SELF-TEST PASS] ref={ref_nt:.6f} got={got_nt['adp_pidsmaker']:.6f} tied_pm={got['adp_pidsmaker']:.6f} tied_tg={got['adp_tie_safe']:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval-cell", action="store_true")
    ap.add_argument("--compile-tables", action="store_true")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-npz", default="")
    ap.add_argument("--protocol-note", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.self_test:
        run_adp_self_test()

    if args.eval_cell:
        manifest = json.loads((STAGE7_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
        res = evaluate_export_npz(
            dataset=args.dataset,
            baseline=args.baseline,
            seed=args.seed,
            export_npz=Path(args.export_npz),
            protocol_note=args.protocol_note,
            manifest=manifest,
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[9B EVAL] {args.baseline:10s} {args.dataset:14s} S{args.seed} | cov={res['uuid_coverage_rate']:.4f} "
            f"| TP/FP={res['TP']}/{res['FP']} | MCC={res['MCC']:.6f} | scen={res['n_scenarios_detected']}/{res['n_scenarios_total']} "
            f"| ADP={res.get('adp_pidsmaker', 'NA')} AP={res.get('ap_full', 'NA')}",
            flush=True,
        )

    if args.compile_tables:
        outs = compile_all_stage9_tables()
        print("[9B/9C TABLES COMPILED]", {k: str(v) for k, v in outs.items()}, flush=True)
        try:
            rep_script = STAGE9_DIR / "scripts/generate_stage9_report.py"
            if rep_script.exists() and (STAGE9_DIR / "cache/stage9a_details.json").exists():
                import importlib.util
                spec = importlib.util.spec_from_file_location("generate_stage9_report", str(rep_script))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    rp = mod.generate_report()
                    print(f"[STAGE9 REPORT UPDATED] {rp}", flush=True)
        except Exception as exc:
            print(f"[STAGE9 REPORT WARN] {exc}", flush=True)


if __name__ == "__main__":
    main()
