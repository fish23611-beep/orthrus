#!/usr/bin/env python3
"""MSTC-PIDS · Stage 7 Mainline 2: Benchmark Manifest & 7-Baseline Same-Protocol Alignment (Pure CPU).

Produces under experiments/stage9g/phase2b_tc6_stage7/20261220_stage7_v1/:
1. benchmark_manifest.json:
   - Per-dataset TRAIN/VAL/TEST dates, nanosecond time bounds, event counts
   - eval_universe (active TEST node count + SHA256 of sorted canonical stable keys `type:uuid`)
   - n_gt_active (active TEST GT count + SHA256 of sorted GT keys + per-scenario GT sets)
   - Template vocab & feature hashes from frozen Stage 6C / P3 caches.
2. baseline_alignment.csv:
   - Re-evaluates ALL existing same-protocol node-level predictions of the 7 baselines:
     THREATRACE, NODLINK, MAGIC, FLASH, KAIROS, ORTHRUS, VELOX
     strictly on our exact 6C eval_universe, n_gt_active, and scenario definitions via canonical UUID alignment!
     (ProvFusion is strictly kept as external reference ONLY in manifest/report, NOT in the 7-baseline main table.)
   - Reports per-cell rows, multi-seed mean +- std, best global single seed, and per-dataset best seed.
3. baselines_7_missing.csv:
   - Lists every missing or protocol-mismatched (baseline, dataset, seed) across 7 x 6 x 5 = 210 cells,
     with gap_reason, minimal_effort_estimate, and executable_command_template (ZERO retraining launched).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, "experiments/stage9g")
from mstc_stage7_probe import mcc  # noqa: E402

ROOT = Path("experiments/stage9g").resolve()
P3_ROOT = ROOT / "phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
S6C_ROOT = ROOT / "phase2b_tc6_6c/20261220_stage6c_v1"
RESOLVED_SPLITS = ROOT / "phase2b_tc6_v1/preflight/20261218_160900_tc6_preflight_v1/resolved_splits.json"
OUT_DIR = ROOT / "phase2b_tc6_stage7/20261220_stage7_v1"

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS_5 = (0, 1, 2, 3, 4)
BASELINES_7 = ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS", "ORTHRUS", "VELOX")
NODE_TYPE_ID_TO_NAME = {0: "subject", 1: "file", 2: "netflow"}

PM6_EXPORTS = ROOT / "pidsmaker_5baselines_repro/exports"
VELOX_EXPORTS = Path("experiments/stage9g/baselines/velox_artifacts/exports").resolve()
ORTHRUS_RUN_DIRS = {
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


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for s in lines:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compute_binary_metrics(
    pred_uuids: set[str],
    eval_uuids: set[str],
    gt_uuids: set[str],
    scen_uuids: dict[str, set[str]],
) -> dict[str, Any]:
    pred_in = pred_uuids & eval_uuids
    tp_set = pred_in & gt_uuids
    fp_set = pred_in - gt_uuids
    n = len(eval_uuids)
    p = len(gt_uuids)
    tp = len(tp_set)
    fp = len(fp_set)
    fn = p - tp
    tn = n - p - fp
    assert tp + fp + fn + tn == n
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(p)) if p > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    mcc_v = float(mcc(tp, fp, n, p))
    sc_det = sorted(sn for sn, ss in scen_uuids.items() if (tp_set & ss))
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": round(prec, 6), "Recall": round(rec, 6),
        "F1": round(f1, 6), "MCC": round(mcc_v, 6),
        "n_scenarios_detected": len(sc_det),
        "n_scenarios_total": len(scen_uuids),
        "scenarios_detected": ";".join(sc_det),
    }


def eval_orthrus_legacy_run(run_dir: Path, nid2uuid: dict[int, str], eval_uuids: set[str]) -> dict[str, Any]:
    """Decode Native_ORTHRUS VMO (node_max > val_max) directly from frozen raw event scores."""
    v = np.load(run_dir / "selected_validation.npy")
    te = np.load(run_dir / "test_events_raw.npy")
    val_s = v["score_raw"].astype(np.float64)
    val_max = float(np.max(val_s))  # max over events == max over active VAL nodes (every event touches u,v)

    te_src = te["srcnode"].astype(np.int64, copy=False)
    te_dst = te["dstnode"].astype(np.int64, copy=False)
    te_s = te["score_raw"].astype(np.float64, copy=False)

    max_nid = int(max(te_src.max(), te_dst.max())) + 1
    node_max = np.full(max_nid, -np.inf, dtype=np.float64)
    np.maximum.at(node_max, te_src, te_s)
    np.maximum.at(node_max, te_dst, te_s)

    act_nids = np.flatnonzero(np.isfinite(node_max))
    exp_uuids = {str(nid2uuid[int(n)]) for n in act_nids if int(n) in nid2uuid}
    alert_nids = act_nids[node_max[act_nids] > val_max]
    pred_uuids = {str(nid2uuid[int(n)]) for n in alert_nids if int(n) in nid2uuid}

    lock_p = run_dir / "SELECTED_CHECKPOINT_LOCK.json"
    ep = int(json.loads(lock_p.read_text()).get("epoch", -1)) if lock_p.exists() else -1
    cov = len(exp_uuids & eval_uuids)
    return {
        "pred_uuids": pred_uuids,
        "covered_nodes": cov,
        "coverage_rate": round(cov / float(len(eval_uuids)), 6),
        "selected_epoch": ep,
        "threshold": round(val_max, 6),
        "source_path": str(run_dir),
    }


def build_missing_command_template(baseline: str, dataset: str, seed: int, splits_match_pm6: bool) -> tuple[str, str, str]:
    ds_low = dataset.lower()
    # Measured effort estimates based on THEIA_E3/THEIA_E5 logs
    effort_map = {
        "THREATRACE": "~2-8 min GPU (RTX 4090, ~1 GiB VRAM, ~5-12 GiB RAM)",
        "MAGIC": "~2-10 min GPU (RTX 4090, ~4-13 GiB VRAM, ~4-10 GiB RAM)",
        "NODLINK": "~6-25 min GPU (RTX 4090, ~6-11 GiB VRAM, ~10-26 GiB RAM)",
        "FLASH": "~12-30 min GPU (RTX 4090, ~1-2 GiB VRAM, ~7-16 GiB RAM)",
        "KAIROS": "~7-35 min GPU (RTX 4090, ~5-9 GiB VRAM, ~6-17 GiB RAM)",
        "ORTHRUS": "~15-150 min GPU (RTX 4090, ~3-8 GiB VRAM; CADETS_E5 36M ev longest)",
        "VELOX": "~2-10 min GPU (RTX 4090, ~5-6 GiB VRAM; requires Postgres restore + ~44 GiB RAM on E5)",
    }
    split_note = "" if splits_match_pm6 else " [REQUIRES strict-forward split override matching benchmark_manifest.json]"
    if baseline in ("THREATRACE", "NODLINK", "MAGIC", "FLASH", "KAIROS"):
        b_low = baseline.lower()
        bms = "min_val_loss" if b_low in ("nodlink", "kairos") else "last_epoch"
        cmd = (
            f"CUDA_VISIBLE_DEVICES=0 experiments/stage9g/pidsmaker_5baselines_repro/envs/pidsmaker6/bin/python "
            f"experiments/stage9g/pidsmaker_5baselines_repro/src/patches/run_baseline_measured.py "
            f"--dataset {dataset} --method {b_low} --seed {seed} --bms {bms} --gpu 0"
            + ("" if splits_match_pm6 else " --override-splits-from-manifest benchmark_manifest.json")
        )
        return "no_predictions", effort_map[baseline] + split_note, cmd
    if baseline == "VELOX":
        cmd = (
            f"CUDA_VISIBLE_DEVICES=0 experiments/stage9g/envs/velox/bin/python -u "
            f"experiments/stage9g/baselines/PIDSMaker/src/benchmark.py velox {dataset} --seed {seed} "
            f"--training_loop.run_evaluation=best_epoch --featurization.embed_nodes.training_split=train "
            f"--detection.evaluation.node_evaluation.threshold_method=max_val_loss "
            f"--detection.evaluation.node_evaluation.use_kmeans=False"
            + ("" if splits_match_pm6 else " # + strict-forward split override")
        )
        return "no_predictions", effort_map[baseline] + split_note, cmd
    # ORTHRUS
    cmd = (
        f"CUDA_VISIBLE_DEVICES=0 python -u "
        f"./scripts/run_native_orthrus.py "
        f"--dataset {dataset} --seed {seed} --manifest benchmark_manifest.json"
    )
    return "no_predictions", effort_map[baseline] + split_note, cmd


def main() -> None:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits_doc = json.loads(RESOLVED_SPLITS.read_text(encoding="utf-8"))

    manifest: dict[str, Any] = {
        "manifest_version": "mstc_stage7_benchmark_manifest_v1",
        "protocol_id": splits_doc["protocol_id"],
        "timezone": splits_doc["timezone"],
        "frozen_sources": {
            "p3_root": str(P3_ROOT),
            "stage6c_root": str(S6C_ROOT),
            "resolved_splits": str(RESOLVED_SPLITS),
        },
        "baselines_7": list(BASELINES_7),
        "external_reference_excluded_from_7_table": ["ProvFusion"],
        "datasets": {},
    }

    ds_eval_maps: dict[str, dict[str, Any]] = {}

    # 1. Build benchmark_manifest.json from frozen P3 / 6C caches
    for ds in ALL_DATASETS:
        cdir = P3_ROOT / "cache" / ds
        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        sp_info = splits_doc["datasets"][ds]

        with np.load(cdir / "compact_train.npz") as tr:
            tr_n = int(tr["src"].size)
            tr_t_bounds = [int(tr["t"][0]), int(tr["t"][-1])]
            tr_nodes = int(np.unique(np.concatenate([tr["src"], tr["dst"]])).size)
        with np.load(cdir / "compact_val.npz") as va:
            va_n = int(va["src"].size)
            va_t_bounds = [int(va["t"][0]), int(va["t"][-1])]
            va_nodes = int(np.unique(np.concatenate([va["src"], va["dst"]])).size)
        with np.load(cdir / "compact_test.npz") as te:
            te_n = int(te["src"].size)
            te_t_bounds = [int(te["t"][0]), int(te["t"][-1])]
            te_uniq = np.unique(np.concatenate([te["src"], te["dst"]]))
        assert int(te_uniq.size) == int(gt_info["fused_test_active_universe_size"])

        te_set = set(te_uniq.tolist())
        gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
        scen_nids = {
            Path(sn).stem: set(int(x) for x in sinfo["in_fused_test_nids"])
            for sn, sinfo in gt_info["scenarios"].items()
        }

        # Read canonical stable keys (entity_type:uuid) for all active TEST nodes
        nid_to_key: dict[int, str] = {}
        nid_to_uuid: dict[int, str] = {}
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
                    tname = NODE_TYPE_ID_TO_NAME[int(parts[1])]
                    u = parts[2]
                    nid_to_key[nid] = f"{tname}:{u}"
                    nid_to_uuid[nid] = u

        assert len(nid_to_key) == len(te_set)
        eval_keys_sorted = sorted(nid_to_key.values())
        gt_keys_sorted = sorted(nid_to_key[n] for n in gt_nids)
        eval_uuids = set(nid_to_uuid.values())
        gt_uuids = {nid_to_uuid[n] for n in gt_nids}
        scen_uuids = {sn: {nid_to_uuid[n] for n in ns} for sn, ns in scen_nids.items()}

        ds_eval_maps[ds] = {
            "eval_uuids": eval_uuids,
            "gt_uuids": gt_uuids,
            "scen_uuids": scen_uuids,
            "eval_universe": len(te_set),
            "n_gt_active": len(gt_nids),
            "matches_pidsmaker_splits": bool(sp_info["matches_pidsmaker_6_0_0_splits"]),
        }

        manifest["datasets"][ds] = {
            "os": sp_info["os"],
            "engagement": sp_info["engagement"],
            "parquet_name": sp_info["parquet_name"],
            "splits": {
                "train_dates": sp_info["main"]["train_dates"],
                "val_dates": sp_info["main"]["val_dates"],
                "test_dates": sp_info["main"]["test_dates"],
                "matches_pidsmaker_6_0_0_splits": bool(sp_info["matches_pidsmaker_6_0_0_splits"]),
                "matches_orthrus_e219678_splits": bool(sp_info["matches_orthrus_e219678_splits"]),
            },
            "time_bounds_ns": {
                "train": tr_t_bounds,
                "val": va_t_bounds,
                "test": te_t_bounds,
            },
            "event_counts": {"train": tr_n, "val": va_n, "test": te_n},
            "active_node_counts": {"train": tr_nodes, "val": va_nodes, "test": len(te_set)},
            "eval_universe": len(te_set),
            "eval_universe_unique_uuids": len(eval_uuids),
            "eval_universe_stable_keys_sha256": sha256_lines(eval_keys_sorted),
            "n_gt_active": len(gt_nids),
            "gt_active_stable_keys_sha256": sha256_lines(gt_keys_sorted),
            "scenarios": {
                sn: {"n_gt_active": len(ns), "gt_keys_sha256": sha256_lines(sorted(nid_to_key[n] for n in ns))}
                for sn, ns in sorted(scen_nids.items())
            },
            "template_ids_sha256": sha256_file(cdir / "node_template_ids.npy"),
            "node_types_sha256": sha256_file(cdir / "node_types.npy"),
        }
        print(
            f"[Manifest {ds}] eval_universe={len(te_set):,} n_gt={len(gt_nids)} "
            f"scen={len(scen_nids)} pm6_split_match={sp_info['matches_pidsmaker_6_0_0_splits']}",
            flush=True,
        )

    # 2. Align all existing same-protocol outputs across the 7 baselines
    aligned_cells: list[dict[str, Any]] = []
    aligned_set: set[tuple[str, str, int]] = set()

    # 2a. PIDSMaker 6.0.0 5 baselines (THREATRACE, NODLINK, MAGIC, FLASH, KAIROS) on THEIA_E3/THEIA_E5 S0
    pm6_files = {
        ("THREATRACE", "THEIA_E3", 0): PM6_EXPORTS / "THEIA_E3/THEIA_E3_threatrace_phase1_accept_seed0_node_preds.npz",
        ("NODLINK", "THEIA_E3", 0): PM6_EXPORTS / "THEIA_E3/THEIA_E3_nodlink_seed0_b1_node_preds.npz",
        ("MAGIC", "THEIA_E3", 0): PM6_EXPORTS / "THEIA_E3/THEIA_E3_magic_seed0_b1_node_preds.npz",
        ("FLASH", "THEIA_E3", 0): PM6_EXPORTS / "THEIA_E3/THEIA_E3_flash_seed0_b1_node_preds.npz",
        ("KAIROS", "THEIA_E3", 0): PM6_EXPORTS / "THEIA_E3/THEIA_E3_kairos_seed0_b1_node_preds.npz",
        ("THREATRACE", "THEIA_E5", 0): PM6_EXPORTS / "THEIA_E5/THEIA_E5_threatrace_seed0_b1_node_preds.npz",
        ("NODLINK", "THEIA_E5", 0): PM6_EXPORTS / "THEIA_E5/THEIA_E5_nodlink_seed0_b1_node_preds.npz",
        ("MAGIC", "THEIA_E5", 0): PM6_EXPORTS / "THEIA_E5/THEIA_E5_magic_seed0_b1_node_preds.npz",
        ("FLASH", "THEIA_E5", 0): PM6_EXPORTS / "THEIA_E5/THEIA_E5_flash_seed0_b1_node_preds.npz",
        ("KAIROS", "THEIA_E5", 0): PM6_EXPORTS / "THEIA_E5/THEIA_E5_kairos_seed0_b1_node_preds.npz",
    }
    for (bl, ds, seed), fpath in sorted(pm6_files.items()):
        if not fpath.exists():
            continue
        em = ds_eval_maps[ds]
        with np.load(fpath, allow_pickle=True) as z:
            uuids = np.asarray(z["node_uuid"], dtype=str)
            pred_bin = np.asarray(z["pred_binary"]).astype(bool)
            ep = int(z["selected_epoch"].item()) if "selected_epoch" in z else -1
            thr = float(z["threshold_native"].item()) if "threshold_native" in z else float("nan")
        exp_set = set(uuids.tolist())
        cov = len(exp_set & em["eval_uuids"])
        assert cov == em["eval_universe"], f"{bl} {ds} S{seed} coverage mismatch: {cov} vs {em['eval_universe']}"
        pred_uuids = set(uuids[pred_bin].tolist())
        m = compute_binary_metrics(pred_uuids, em["eval_uuids"], em["gt_uuids"], em["scen_uuids"])
        aligned_set.add((bl, ds, seed))
        aligned_cells.append({
            "row_type": "cell",
            "baseline": bl,
            "dataset": ds,
            "seed": seed,
            "n_seeds": 1,
            "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
            "protocol_note": f"PIDSMaker 6.0.0 no-leak B1 (no --tuned, ep={ep}, native thr={thr:.6f})",
            "eval_universe": em["eval_universe"],
            "n_gt_active": em["n_gt_active"],
            "uuid_coverage_rate": round(cov / float(em["eval_universe"]), 6),
            **m,
            "source_artifact": str(fpath),
        })

    # 2b. VELOX on THEIA_E3/THEIA_E5 Seeds 0, 1, 2
    for ds in ("THEIA_E3", "THEIA_E5"):
        em = ds_eval_maps[ds]
        for seed in (0, 1, 2):
            fpath = VELOX_EXPORTS / f"{ds}_seed{seed}_export.npz"
            if not fpath.exists():
                continue
            with np.load(fpath, allow_pickle=True) as z:
                uuids = np.asarray(z["node_uuid"], dtype=str)
                pred_bin = np.asarray(z["pred_binary"]).astype(bool)
                ep_str = str(z["model_epoch_dir"][0]) if "model_epoch_dir" in z else ""
            exp_set = set(uuids.tolist())
            cov = len(exp_set & em["eval_uuids"])
            assert cov == em["eval_universe"], f"VELOX {ds} S{seed} coverage mismatch: {cov}"
            pred_uuids = set(uuids[pred_bin].tolist())
            m = compute_binary_metrics(pred_uuids, em["eval_uuids"], em["gt_uuids"], em["scen_uuids"])
            aligned_set.add(("VELOX", ds, seed))
            aligned_cells.append({
                "row_type": "cell",
                "baseline": "VELOX",
                "dataset": ds,
                "seed": seed,
                "n_seeds": 1,
                "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
                "protocol_note": f"Local u4090 VELOX (train-only W2V, val_max, no K-means, --tuned, {ep_str})",
                "eval_universe": em["eval_universe"],
                "n_gt_active": em["n_gt_active"],
                "uuid_coverage_rate": round(cov / float(em["eval_universe"]), 6),
                **m,
                "source_artifact": str(fpath),
            })

    # 2c. Native ORTHRUS (VMO) on THEIA_E3/THEIA_E5 Seeds 0, 1, 2
    for ds in ("THEIA_E3", "THEIA_E5"):
        em = ds_eval_maps[ds]
        with ORTHRUS_LEGACY_META[ds].open("rb") as fh:
            nid2uuid = pickle.load(fh)
        for seed, rdir in sorted(ORTHRUS_RUN_DIRS[ds].items()):
            if not (rdir / "test_events_raw.npy").exists():
                continue
            res_o = eval_orthrus_legacy_run(rdir, nid2uuid, em["eval_uuids"])
            assert res_o["covered_nodes"] == em["eval_universe"], (
                f"ORTHRUS {ds} S{seed} coverage mismatch: {res_o['covered_nodes']} vs {em['eval_universe']}"
            )
            m = compute_binary_metrics(res_o["pred_uuids"], em["eval_uuids"], em["gt_uuids"], em["scen_uuids"])
            aligned_set.add(("ORTHRUS", ds, seed))
            aligned_cells.append({
                "row_type": "cell",
                "baseline": "ORTHRUS",
                "dataset": ds,
                "seed": seed,
                "n_seeds": 1,
                "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
                "protocol_note": f"Local u4090 Native_ORTHRUS VMO (train-only W2V, val_max={res_o['threshold']}, no K-means, ep={res_o['selected_epoch']})",
                "eval_universe": em["eval_universe"],
                "n_gt_active": em["n_gt_active"],
                "uuid_coverage_rate": res_o["coverage_rate"],
                **m,
                "source_artifact": res_o["source_path"],
            })

    # Sort aligned cells cleanly
    aligned_cells.sort(key=lambda r: (BASELINES_7.index(r["baseline"]), ALL_DATASETS.index(r["dataset"]), r["seed"]))

    # 3. Aggregate multi-seed mean+-std, best global single seed, and per-dataset best seed
    agg_rows: list[dict[str, Any]] = []
    by_bl_ds: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in aligned_cells:
        by_bl_ds[(r["baseline"], r["dataset"])].append(r)

    def _ms(vals: list[float], nd: int = 4) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
        return f"{mu:.{nd}f} ± {sd:.{nd}f}" if arr.size >= 2 else f"{mu:.{nd}f} (1-seed)"

    for bl in BASELINES_7:
        avail_ds = [ds for ds in ALL_DATASETS if (bl, ds) in by_bl_ds]
        if not avail_ds:
            continue
        common_seeds = sorted(set.intersection(*(set(r["seed"] for r in by_bl_ds[(bl, ds)]) for ds in avail_ds)))

        # Per-dataset mean +- std & per-dataset best seed
        best_per_ds_mccs = []
        best_per_ds_tags = []
        for ds in avail_ds:
            rows = by_bl_ds[(bl, ds)]
            agg_rows.append({
                "row_type": "dataset_mean_std",
                "baseline": bl,
                "dataset": ds,
                "seed": f"S{rows[0]['seed']}..S{rows[-1]['seed']}",
                "n_seeds": len(rows),
                "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
                "protocol_note": f"Mean+-Std across {len(rows)} aligned seed(s) on {ds}",
                "eval_universe": rows[0]["eval_universe"],
                "n_gt_active": rows[0]["n_gt_active"],
                "uuid_coverage_rate": 1.0,
                "TP": _ms([r["TP"] for r in rows], 2),
                "FP": _ms([r["FP"] for r in rows], 2),
                "FN": _ms([r["FN"] for r in rows], 2),
                "TN": _ms([r["TN"] for r in rows], 1),
                "Precision": _ms([r["Precision"] for r in rows], 4),
                "Recall": _ms([r["Recall"] for r in rows], 4),
                "F1": _ms([r["F1"] for r in rows], 4),
                "MCC": _ms([r["MCC"] for r in rows], 6),
                "n_scenarios_detected": _ms([r["n_scenarios_detected"] for r in rows], 2),
                "n_scenarios_total": rows[0]["n_scenarios_total"],
                "scenarios_detected": "",
                "source_artifact": "",
            })
            best_r = max(rows, key=lambda r: (r["MCC"], r["TP"], -r["FP"]))
            best_per_ds_mccs.append(best_r["MCC"])
            best_per_ds_tags.append(f"{ds}:S{best_r['seed']}")
            agg_rows.append({
                "row_type": "best_per_dataset_seed",
                "baseline": bl,
                "dataset": ds,
                "seed": f"S{best_r['seed']}",
                "n_seeds": len(rows),
                "protocol_status": "ALIGNED_EXACT_SPLIT_AND_UUID",
                "protocol_note": f"Best seed on {ds} among {len(rows)} seed(s)",
                "eval_universe": best_r["eval_universe"],
                "n_gt_active": best_r["n_gt_active"],
                "uuid_coverage_rate": 1.0,
                "TP": best_r["TP"], "FP": best_r["FP"], "FN": best_r["FN"], "TN": best_r["TN"],
                "Precision": best_r["Precision"], "Recall": best_r["Recall"],
                "F1": best_r["F1"], "MCC": best_r["MCC"],
                "n_scenarios_detected": best_r["n_scenarios_detected"],
                "n_scenarios_total": best_r["n_scenarios_total"],
                "scenarios_detected": best_r["scenarios_detected"],
                "source_artifact": best_r["source_artifact"],
            })

        # Macro over available datasets (THEIA_E3 + THEIA_E5) — mean+-std across common seeds + best global single seed
        seed_macros = []
        for s in common_seeds:
            s_rows = [next(r for r in by_bl_ds[(bl, ds)] if r["seed"] == s) for ds in avail_ds]
            seed_macros.append({
                "seed": s,
                "mcc": float(np.mean([r["MCC"] for r in s_rows])),
                "prec": float(np.mean([r["Precision"] for r in s_rows])),
                "rec": float(np.mean([r["Recall"] for r in s_rows])),
                "f1": float(np.mean([r["F1"] for r in s_rows])),
                "sum_tp": sum(r["TP"] for r in s_rows),
                "sum_fp": sum(r["FP"] for r in s_rows),
                "sum_sc": sum(r["n_scenarios_detected"] for r in s_rows),
                "tot_sc": sum(r["n_scenarios_total"] for r in s_rows),
            })
        best_g = max(seed_macros, key=lambda x: x["mcc"])
        ds_tag = "+".join(avail_ds)
        agg_rows.append({
            "row_type": "macro_aligned_mean_std",
            "baseline": bl,
            "dataset": f"MACRO({ds_tag})",
            "seed": f"S{common_seeds[0]}..S{common_seeds[-1]}",
            "n_seeds": len(common_seeds),
            "protocol_status": f"PARTIAL_{len(avail_ds)}_OF_6_DATASETS",
            "protocol_note": f"Equal-weight macro over {len(avail_ds)}/6 aligned datasets; std across {len(common_seeds)} common seed(s)",
            "eval_universe": "", "n_gt_active": "", "uuid_coverage_rate": 1.0,
            "TP": _ms([x["sum_tp"] for x in seed_macros], 2),
            "FP": _ms([x["sum_fp"] for x in seed_macros], 2),
            "FN": "", "TN": "",
            "Precision": _ms([x["prec"] for x in seed_macros], 4),
            "Recall": _ms([x["rec"] for x in seed_macros], 4),
            "F1": _ms([x["f1"] for x in seed_macros], 4),
            "MCC": _ms([x["mcc"] for x in seed_macros], 6),
            "n_scenarios_detected": _ms([x["sum_sc"] for x in seed_macros], 2),
            "n_scenarios_total": seed_macros[0]["tot_sc"],
            "scenarios_detected": "", "source_artifact": "",
        })
        agg_rows.append({
            "row_type": "best_global_seed",
            "baseline": bl,
            "dataset": f"MACRO({ds_tag})",
            "seed": f"S{best_g['seed']}",
            "n_seeds": len(common_seeds),
            "protocol_status": f"PARTIAL_{len(avail_ds)}_OF_6_DATASETS",
            "protocol_note": f"Best single global seed S{best_g['seed']} across {ds_tag}; per-ds bests={','.join(best_per_ds_tags)} (macro {np.mean(best_per_ds_mccs):.6f})",
            "eval_universe": "", "n_gt_active": "", "uuid_coverage_rate": 1.0,
            "TP": best_g["sum_tp"], "FP": best_g["sum_fp"], "FN": "", "TN": "",
            "Precision": round(best_g["prec"], 6), "Recall": round(best_g["rec"], 6),
            "F1": round(best_g["f1"], 6), "MCC": round(best_g["mcc"], 6),
            "n_scenarios_detected": best_g["sum_sc"],
            "n_scenarios_total": best_g["tot_sc"],
            "scenarios_detected": "", "source_artifact": "",
        })

    # 4. Build baselines_7_missing.csv (all missing cells out of 7 x 6 x 5 = 210)
    missing_rows: list[dict[str, Any]] = []
    for bl in BASELINES_7:
        for ds in ALL_DATASETS:
            sp_ok = ds_eval_maps[ds]["matches_pidsmaker_splits"]
            for seed in SEEDS_5:
                if (bl, ds, seed) in aligned_set:
                    continue
                reason, effort, cmd = build_missing_command_template(bl, ds, seed, sp_ok)
                missing_rows.append({
                    "baseline": bl,
                    "dataset": ds,
                    "seed": seed,
                    "gap_reason": reason,
                    "raw_parquet_ready": True,
                    "splits_match_pidsmaker_default": sp_ok,
                    "minimal_effort_estimate": effort,
                    "executable_command_template": cmd,
                })

    # Record summary counts in manifest
    manifest["baselines_7_inventory_summary"] = {
        "total_matrix_cells": len(BASELINES_7) * len(ALL_DATASETS) * len(SEEDS_5),
        "aligned_cells": len(aligned_set),
        "missing_cells": len(missing_rows),
        "by_baseline": {
            bl: {
                "aligned_cells": sum(1 for b, _, _ in aligned_set if b == bl),
                "missing_cells": sum(1 for r in missing_rows if r["baseline"] == bl),
                "aligned_datasets_seeds": sorted(f"{d}:S{s}" for b, d, s in aligned_set if b == bl),
            }
            for bl in BASELINES_7
        },
        "external_reference_provfusion_note": (
            "ProvFusion artifacts exist on u4090 (experiments/stage9g/baselines/provfusion_artifacts/exports and "
            "orthrus-next/analyses/paper2_stage7c_full6_showdown/stage7c_all6_vs_baselines.csv; CADETS_E5 OOM on 24GB RTX 4090) "
            "and are strictly excluded from the 7-baseline main table per protocol."
        ),
    }

    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    manifest["mainline2_runtime"] = {
        "elapsed_sec": round(perf_counter() - t0, 3),
        "peak_rss_mib": peak_rss_mib,
    }

    (OUT_DIR / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT_DIR / "baseline_alignment.csv", aligned_cells + agg_rows)
    _write_csv(OUT_DIR / "baselines_7_missing.csv", missing_rows)

    print(
        f"[MAINLINE 2 DONE] elapsed={perf_counter()-t0:.2f}s peak_rss={peak_rss_mib:.2f} MiB | "
        f"aligned={len(aligned_set)}/210 missing={len(missing_rows)}/210 | "
        f"wrote benchmark_manifest.json, baseline_alignment.csv, baselines_7_missing.csv",
        flush=True,
    )


if __name__ == "__main__":
    main()
