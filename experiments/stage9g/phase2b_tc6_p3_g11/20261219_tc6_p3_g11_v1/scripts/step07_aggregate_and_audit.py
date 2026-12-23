#!/usr/bin/env python3
"""Step 7: Aggregate all 30 formal cells into deliverable CSVs, post-hoc budget curves,
and all 5 dataset-specific post-hoc diagnostic audits (STRICTLY read-only post-freeze)."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
RUN_DIR = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

import numpy as np

from mstc.causal_co_anomaly import compute_gamma_and_train_counts_from_ids
from mstc.tc6_protocol import unescape_tsv_field

_spec_run = importlib.util.spec_from_file_location("tc6_run_s7", WT / "scripts/run_phase2b_tc6_p3_g11.py")
assert _spec_run is not None and _spec_run.loader is not None
tc6_run = importlib.util.module_from_spec(_spec_run)
_spec_run.loader.exec_module(tc6_run)

ALL_DATASETS = ("THEIA_E3", "CADETS_E3", "CLEARSCOPE_E3", "THEIA_E5", "CADETS_E5", "CLEARSCOPE_E5")
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (0, 1, 2, 5, 10, 20, 50)


def _sample_mean_std(vals: list[float]) -> tuple[float, float, float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan"), float("nan"), float("nan")
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mean, std, float(np.min(arr)), float(np.max(arr))


def _load_meta_for_nids(meta_tsv_gz: Path, target: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not target:
        return out
    with gzip.open(meta_tsv_gz, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("index_id\t"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            if nid in target:
                out[nid] = {"node_type": int(parts[1]), "uuid": parts[2], "raw_msg": unescape_tsv_field(parts[3])}
    return out


def _compute_budget_row(
    dataset: str,
    seed: int,
    node_ids: np.ndarray,
    node_scores: np.ndarray,
    y_true: np.ndarray,
    tie_rank: np.ndarray,
) -> dict[str, Any]:
    n = int(node_ids.size)
    n_pos = int(np.sum(y_true))
    order = np.lexsort((tie_rank.astype(np.int64), -node_scores.astype(np.float64)))
    sl = y_true[order]
    tp_c = np.cumsum(sl.astype(np.int64))
    fp_c = np.cumsum((1 - sl).astype(np.int64))
    gi = np.flatnonzero(sl)
    row: dict[str, Any] = {
        "scope": "POSTHOC_DIAGNOSTIC_ONLY_NOT_ONLINE",
        "dataset": dataset,
        "seed": seed,
        "n_eval": n,
        "n_gt": n_pos,
        "first_gt_rank": int(gi[0] + 1) if gi.size > 0 else None,
    }
    for b in BUDGETS:
        ok = np.flatnonzero(fp_c <= b)
        tp_b = int(tp_c[ok[-1]]) if ok.size else 0
        fp_b = int(fp_c[ok[-1]]) if ok.size else 0
        fn_b = n_pos - tp_b
        tn_b = (n - n_pos) - fp_b
        den = float((tp_b + fp_b) * (tp_b + fn_b) * (tn_b + fp_b) * (tn_b + fn_b))
        mcc_b = float((tp_b * tn_b - fp_b * fn_b) / math.sqrt(den)) if den > 0 else 0.0
        row[f"TP@FP<={b}"] = tp_b
        row[f"FP@FP<={b}"] = fp_b
        row[f"Recall@FP<={b}"] = round(tp_b / max(n_pos, 1), 6)
        row[f"MCC@FP<={b}"] = round(mcc_b, 6)
    return row


def main() -> None:
    proto = json.loads((RUN_DIR / "frozen_protocol.json").read_text(encoding="utf-8"))
    expected_sha = proto["integrated_commit_sha"]

    results_30: list[dict[str, Any]] = []
    summary_6: list[dict[str, Any]] = []
    gt_funnel_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    fp_comp_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    reuse_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    posthoc_diag: dict[str, Any] = {}

    seen_cells: set[tuple[str, int]] = set()

    # Load scheduler events for reuse/rerun tracking
    cell_events_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ev_path = RUN_DIR / "logs/cell_events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                cid = e.get("cell_id")
                if cid:
                    cell_events_by_id[cid].append(e)

    for ds in ALL_DATASETS:
        cdir = RUN_DIR / "cache" / ds
        cmf = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
        conv = json.loads((cdir / "conversion_manifest.json").read_text(encoding="utf-8"))
        gt_info = json.loads((cdir / "gt_neutral.json").read_text(encoding="utf-8"))
        ts_info = json.loads((cdir / "time_statistics.json").read_text(encoding="utf-8"))
        tr_tpl_raw = json.loads((cdir / "train_template_counts.json").read_text(encoding="utf-8"))
        train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}
        node_types = np.load(cdir / "node_types.npy")
        node_tids = np.load(cdir / "node_template_ids.npy")

        cache_bytes = sum(p.stat().st_size for p in cdir.iterdir() if p.is_file())
        res_rows.append({
            "row_type": "cache_build",
            "dataset": ds,
            "seed": "shared_p3_cache",
            "queue_gpu": "CPU",
            "convert_sec": conv["elapsed_sec"],
            "features_sec": cmf["features_total_seconds"],
            "train_wall_sec": None,
            "train_ev_per_sec": None,
            "val_inf_sec": None,
            "val_cal_cpu_sec": None,
            "test_inf_sec": None,
            "test_ev_per_sec": None,
            "test_cpu_g11_sec": None,
            "total_eval_wall_sec": None,
            "train_vram_alloc_mib": None,
            "train_vram_reserved_mib": None,
            "eval_vram_alloc_mib": None,
            "eval_vram_reserved_mib": None,
            "peak_rss_mib": max(
                float(conv.get("mem_end", {}).get("peak_rss_mib") or 0.0),
                float(cmf.get("mem_end", {}).get("peak_rss_mib") or 0.0),
            ),
            "host_mem_used_mib": cmf.get("mem_end", {}).get("host_mem_used_mib"),
            "artifact_mib": round(cache_bytes / 1048576.0, 2),
        })

        ds_cells: list[dict[str, Any]] = []
        ds_scen_tp_sets: dict[str, list[set[int]]] = defaultdict(list)
        ds_fp_nids_all: set[int] = set()
        ds_gt_nids = set(int(x) for x in gt_info["gt_in_fused_test_nids"])
        ds_univ_expected = int(gt_info["fused_test_active_universe_size"])

        # Preload deterministic UUID tie-rank for budget curves once per dataset
        with np.load(cdir / "compact_test.npz") as tc:
            te_src = tc["src"].astype(np.int64, copy=False)
            te_dst = tc["dst"].astype(np.int64, copy=False)
            te_t = tc["t"].astype(np.int64, copy=False)
        te_uniq = np.unique(np.concatenate([te_src, te_dst]))
        uuid_map = tc6_run._load_uuid_map_for_nodes(cdir / "nodes_meta.tsv.gz", set(te_uniq.tolist()))
        uu_arr = np.array([uuid_map.get(int(n), f"{int(n):010d}") for n in te_uniq.tolist()], dtype=object)
        uu_ord = np.argsort(uu_arr.astype(str))
        tie_rank_ds = np.empty(te_uniq.size, dtype=np.int64)
        tie_rank_ds[uu_ord] = np.arange(te_uniq.size, dtype=np.int64)
        y_true_ds = np.array([1 if int(n) in ds_gt_nids else 0 for n in te_uniq.tolist()], dtype=np.int8)

        # Collect nodes needing descriptions for FP forensics & scenario coverage
        meta_needed: set[int] = set(ds_gt_nids)

        per_seed_evals: dict[int, dict[str, Any]] = {}
        per_seed_sgs: dict[int, list[dict[str, Any]]] = {}

        for seed in SEEDS:
            rdir = RUN_DIR / "runs" / ds / f"seed_{seed}"
            s1 = json.loads((rdir / "stage1_train_manifest.json").read_text(encoding="utf-8"))
            cal_mf = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
            fg_json = json.loads((rdir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
            met = json.loads((rdir / "eval/eval_metrics.json").read_text(encoding="utf-8"))

            assert (ds, seed) not in seen_cells
            seen_cells.add((ds, seed))
            assert s1["git_commit_sha"] == expected_sha
            assert met["git_commit_sha"] == expected_sha
            assert met["eval_universe"] == ds_univ_expected
            assert met["n_gt_active"] == len(ds_gt_nids)
            assert met["tp"] + met["fp"] + met["fn"] + met["tn"] == met["eval_universe"]
            assert met["tp"] + met["fn"] == met["n_gt_active"]
            assert met["gt_funnel"]["alert_overflow_above_self_active_all"] == 0

            per_seed_evals[seed] = met
            per_seed_sgs[seed] = fg_json["subgraphs_sorted_by_peak"]
            ds_fp_nids_all.update(int(x) for x in met["fp_nids"])
            meta_needed.update(int(x) for x in met["fp_nids"])

            row30 = {
                "dataset": ds,
                "seed": seed,
                "best_epoch": met["best_epoch"],
                "eval_universe": met["eval_universe"],
                "n_gt_active": met["n_gt_active"],
                "TP": met["tp"],
                "FP": met["fp"],
                "FN": met["fn"],
                "TN": met["tn"],
                "Precision": met["precision"],
                "Recall": met["recall"],
                "F1": met["f1"],
                "MCC": met["mcc"],
                "precision_defined": met["precision_defined"],
                "mcc_defined": met["mcc_defined"],
                "ADP_tiered": met["adp_tiered"],
                "ADP_cont": met["adp_cont"],
                "zero_alert": met["zero_alert"],
                "first_alert_ts_ns": met["first_alert_ts_ns"],
                "first_tp_alert_ts_ns": met["first_tp_alert_ts_ns"],
                "first_fp_alert_ts_ns": met["first_fp_alert_ts_ns"],
                "tau_ev": met["calibration"]["tau_ev"],
                "tau_high": met["calibration"]["tau_high"],
                "val_peak_source": met["calibration"]["val_peak_source"],
                "n_cand_edges": met["n_candidate_edges"],
                "n_qual_sg": met["n_qualifying_subgraphs"],
                "n_alert_sg": met["n_alerted_subgraphs"],
                "dir_br": met["direct_bridge_merges"],
                "cn_br": met["cn_bridge_merges"],
                "span_rej": met["span_rejected_merges"],
            }
            results_30.append(row30)
            ds_cells.append(row30)

            fnl = met["gt_funnel"]
            gt_funnel_rows.append({
                "dataset": ds,
                "seed": seed,
                "gt_stage0_active": fnl["gt_stage0_active"],
                "gt_stage1_cand_ep": fnl["gt_stage1_candidate_endpoint"],
                "gt_stage2_self_attr": fnl["gt_stage2_self_attr_above_tau_ev"],
                "gt_stage3_qual_comp": fnl["gt_stage3_in_qualifying_comp"],
                "gt_stage4_alerted_tp": fnl["gt_stage4_alerted_tp"],
                "drop_0_to_1": fnl["gt_stage0_active"] - fnl["gt_stage1_candidate_endpoint"],
                "drop_1_to_2": fnl["gt_stage1_candidate_endpoint"] - fnl["gt_stage2_self_attr_above_tau_ev"],
                "drop_2_to_3": fnl["gt_stage2_self_attr_above_tau_ev"] - fnl["gt_stage3_in_qualifying_comp"],
                "drop_3_to_4": fnl["gt_stage3_in_qualifying_comp"] - fnl["gt_stage4_alerted_tp"],
                "all_cand_ep_nodes": fnl["all_candidate_endpoint_nodes"],
                "all_self_attr_nodes": fnl["all_self_attr_active_nodes"],
                "all_qual_comp_nodes": fnl["all_qualifying_comp_nodes"],
                "all_alerted_nodes": fnl["all_alerted_nodes"],
                "alert_overflow_above_stage2": fnl["alert_overflow_above_self_active_all"],
            })

            for sname, sinfo in met["scenario_coverage"].items():
                ds_scen_tp_sets[sname].append(set(int(x) for x in sinfo["tp_nids"]))

            c_det = cal_mf["calibration"]
            cal_rows.append({
                "dataset": ds,
                "seed": seed,
                "best_epoch": met["best_epoch"],
                "val_loss_type_det_true": met["best_val_loss_type_ema_det_true"],
                "val_loss_type_det_false": met["best_val_loss_type_ema_det_false"],
                "val_det_abs_diff": met["val_det_abs_diff"],
                "tau_ev_repr": repr(float(c_det["tau_ev"])),
                "val_comp_peak_repr": repr(c_det["val_comp_peak"]),
                "val_win1h_top1_repr": repr(float(c_det["val_win1h_top1"])),
                "val_win1h_top2_repr": repr(float(c_det["val_win1h_top2"])),
                "val_n_1h_bins": c_det["val_n_1h_bins"],
                "val_c1f_max_ref_repr": repr(float(c_det["val_c1f_max_ref"])),
                "tau_high_repr": repr(float(c_det["tau_high"])),
                "val_peak_source": c_det["val_peak_source"],
                "val_empty_components": c_det["val_empty_components"],
                "val_qualifying_subgraphs": c_det["val_qualifying_subgraphs"],
                "val_n_cand_edges": c_det["val_n_candidate_edges"],
                "val_dir_br": c_det["val_direct_bridge_merges"],
                "val_cn_br": c_det["val_cn_bridge_merges"],
            })

            rt = met["runtime"]
            ep_ev_s = [float(e["train_events_per_sec"]) for e in s1["epochs_history"]]
            ep_val_s = sum(float(e["val_seconds"]) for e in s1["epochs_history"])
            cell_bytes = sum(p.stat().st_size for p in rdir.rglob("*") if p.is_file())
            res_rows.append({
                "row_type": "cell_run",
                "dataset": ds,
                "seed": seed,
                "queue_gpu": 0 if ds == "CADETS_E5" else 1,
                "convert_sec": None,
                "features_sec": None,
                "train_wall_sec": s1["total_wall_seconds"],
                "train_ev_per_sec": round(float(np.mean(ep_ev_s)), 2) if ep_ev_s else None,
                "val_inf_sec": rt["val_inference_seconds"],
                "val_cal_cpu_sec": rt["val_calibration_cpu_seconds"],
                "test_inf_sec": rt["test_inference_seconds"],
                "test_ev_per_sec": rt["test_events_per_sec"],
                "test_cpu_g11_sec": rt["test_cpu_stage3_seconds"],
                "total_eval_wall_sec": rt["total_eval_wall_seconds"],
                "train_vram_alloc_mib": s1["memory_stats"].get("peak_cuda_allocated_mib"),
                "train_vram_reserved_mib": s1["memory_stats"].get("peak_cuda_reserved_mib"),
                "eval_vram_alloc_mib": rt["gpu_mem_stats"].get("peak_cuda_allocated_mib"),
                "eval_vram_reserved_mib": rt["gpu_mem_stats"].get("peak_cuda_reserved_mib"),
                "peak_rss_mib": max(
                    float(s1["memory_stats"].get("peak_rss_mib") or 0.0),
                    float(rt["end_mem_stats"].get("peak_rss_mib") or 0.0),
                ),
                "host_mem_used_mib": rt["end_mem_stats"].get("host_mem_used_mib"),
                "artifact_mib": round(cell_bytes / 1048576.0, 2),
            })

            cid = f"{ds}__seed_{seed}"
            evs_c = cell_events_by_id.get(cid, [])
            starts = sum(1 for e in evs_c if e.get("event") == "cell_started")
            reuse_rows.append({
                "cell_id": cid,
                "dataset": ds,
                "seed": seed,
                "queue_gpu": 0 if ds == "CADETS_E5" else 1,
                "start_attempts": starts,
                "resumed_from_epoch": s1.get("resumed_from_epoch"),
                "rerun_required": starts > 1,
                "git_commit_sha": met["git_commit_sha"],
                "status": "completed_verified",
                "notes": "fresh_p3_dira_g11_reset_run",
            })

            # Post-hoc budget curve from frozen_predictions.npz
            with np.load(rdir / "eval/frozen_predictions.npz") as pz:
                p_nids = pz["node_ids"]
                p_scores = pz["node_scores"]
                assert np.array_equal(p_nids, te_uniq)
            budget_rows.append(_compute_budget_row(ds, seed, p_nids, p_scores, y_true_ds, tie_rank_ds))

        # Load entity descriptions once per dataset
        meta_map = _load_meta_for_nids(cdir / "nodes_meta.tsv.gz", meta_needed)

        # FP component forensics per seed
        for seed in SEEDS:
            met = per_seed_evals[seed]
            sgs = per_seed_sgs[seed]
            alert_sgs = [g for g in sgs if int(g["alert_peak_anchor"]) == 1]
            # Overlap count across alerted components
            node_comp_cnt: Counter[int] = Counter()
            for g in alert_sgs:
                for w in g["active_nodes"]:
                    node_comp_cnt[int(w)] += 1
            overlap_nodes = sum(1 for _, c in node_comp_cnt.items() if c > 1)
            for rk, g in enumerate(alert_sgs[:10], start=1):
                act = [int(w) for w in g["active_nodes"]]
                n_gt_in = sum(1 for w in act if w in ds_gt_nids)
                n_fp_in = len(act) - n_gt_in
                fp_sample = [
                    f"{w}({meta_map.get(w,{}).get('node_type','?')}:{meta_map.get(w,{}).get('raw_msg','')[:60]})"
                    for w in act if w not in ds_gt_nids
                ][:5]
                fp_comp_rows.append({
                    "dataset": ds,
                    "seed": seed,
                    "seed_total_tp": met["tp"],
                    "seed_total_fp": met["fp"],
                    "seed_n_alert_sg": len(alert_sgs),
                    "seed_cross_comp_overlap_nodes": overlap_nodes,
                    "comp_rank": rk,
                    "comp_id": g["comp_id"],
                    "n_active_nodes": g["n_active_nodes"],
                    "n_gt_in_comp": n_gt_in,
                    "n_fp_in_comp": n_fp_in,
                    "n_template_edges": g["n_template_edges"],
                    "max_active_node_score": round(float(g["max_active_node_score"]), 6),
                    "tau_high": round(float(met["calibration"]["tau_high"]), 6),
                    "val_peak_source": met["calibration"]["val_peak_source"],
                    "settled_by": g["settled_by"],
                    "seed_dir_br": met["direct_bridge_merges"],
                    "seed_cn_br": met["cn_bridge_merges"],
                    "sample_fp_entities": " | ".join(fp_sample),
                })

        # Scenario coverage across 5 seeds
        for sname in sorted(gt_info["scenarios"].keys()):
            s_gt = sorted(int(x) for x in gt_info["scenarios"][sname]["in_fused_test_nids"])
            s_gt_set = set(s_gt)
            tp_sets = ds_scen_tp_sets[sname]
            per_seed_cnts = [len(ts0) for ts0 in tp_sets]
            hit_counts = {n: sum(1 for ts0 in tp_sets if n in ts0) for n in s_gt}
            stable_5_of_5 = sorted(n for n, c in hit_counts.items() if c == 5)
            stable_ge3 = sorted(n for n, c in hit_counts.items() if c >= 3)
            persistent_miss = sorted(n for n, c in hit_counts.items() if c == 0)
            scenario_rows.append({
                "dataset": ds,
                "scenario": sname,
                "n_gt_active": len(s_gt),
                "seeds_detected_of_5": sum(1 for c in per_seed_cnts if c > 0),
                "s0_tp": per_seed_cnts[0],
                "s1_tp": per_seed_cnts[1],
                "s2_tp": per_seed_cnts[2],
                "s3_tp": per_seed_cnts[3],
                "s4_tp": per_seed_cnts[4],
                "stable_hit_5of5_count": len(stable_5_of_5),
                "stable_hit_ge3of5_count": len(stable_ge3),
                "persistent_miss_5of5_count": len(persistent_miss),
                "stable_hit_5of5_nids": json.dumps(stable_5_of_5),
                "persistent_miss_sample": " | ".join(
                    f"{n}({meta_map.get(n,{}).get('node_type','?')}:{meta_map.get(n,{}).get('raw_msg','')[:50]})"
                    for n in persistent_miss[:5]
                ),
            })

        # Dataset 5-seed summary
        tp_m, tp_sd, tp_lo, tp_hi = _sample_mean_std([r["TP"] for r in ds_cells])
        fp_m, fp_sd, fp_lo, fp_hi = _sample_mean_std([r["FP"] for r in ds_cells])
        p_m, p_sd, p_lo, p_hi = _sample_mean_std([r["Precision"] for r in ds_cells])
        r_m, r_sd, r_lo, r_hi = _sample_mean_std([r["Recall"] for r in ds_cells])
        f1_m, f1_sd, f1_lo, f1_hi = _sample_mean_std([r["F1"] for r in ds_cells])
        mcc_m, mcc_sd, mcc_lo, mcc_hi = _sample_mean_std([r["MCC"] for r in ds_cells])
        adpt_m, adpt_sd, adpt_lo, adpt_hi = _sample_mean_std([r["ADP_tiered"] for r in ds_cells])
        adpc_m, adpc_sd, adpc_lo, adpc_hi = _sample_mean_std([r["ADP_cont"] for r in ds_cells])

        summary_6.append({
            "row_type": "dataset_5seed_summary",
            "dataset": ds,
            "n_seeds": 5,
            "eval_universe": ds_univ_expected,
            "n_gt_active": len(ds_gt_nids),
            "TP_mean": round(tp_m, 3), "TP_std": round(tp_sd, 3), "TP_range": f"{int(tp_lo)}..{int(tp_hi)}",
            "FP_mean": round(fp_m, 3), "FP_std": round(fp_sd, 3), "FP_range": f"{int(fp_lo)}..{int(fp_hi)}",
            "Precision_mean": round(p_m, 6), "Precision_std": round(p_sd, 6), "Precision_range": f"{p_lo:.4f}..{p_hi:.4f}",
            "Recall_mean": round(r_m, 6), "Recall_std": round(r_sd, 6), "Recall_range": f"{r_lo:.4f}..{r_hi:.4f}",
            "F1_mean": round(f1_m, 6), "F1_std": round(f1_sd, 6), "F1_range": f"{f1_lo:.4f}..{f1_hi:.4f}",
            "MCC_mean": round(mcc_m, 6), "MCC_std": round(mcc_sd, 6), "MCC_range": f"{mcc_lo:.4f}..{mcc_hi:.4f}",
            "ADP_tiered_mean": round(adpt_m, 6), "ADP_tiered_std": round(adpt_sd, 6),
            "ADP_cont_mean": round(adpc_m, 6), "ADP_cont_std": round(adpc_sd, 6),
            "zero_tp_seeds": sum(1 for r in ds_cells if r["TP"] == 0),
            "zero_alert_seeds": sum(1 for r in ds_cells if r["zero_alert"]),
            "fp_ge_10_seeds": sum(1 for r in ds_cells if r["FP"] >= 10),
            "best_epochs": json.dumps([r["best_epoch"] for r in ds_cells]),
            "per_seed_TP": json.dumps([r["TP"] for r in ds_cells]),
            "per_seed_FP": json.dumps([r["FP"] for r in ds_cells]),
            "per_seed_MCC": json.dumps([round(r["MCC"], 4) for r in ds_cells]),
        })

        # --- Dataset-specific Post-Hoc Diagnostics (NO special-casing in rules!) ---
        if ds == "CLEARSCOPE_E3":
            # (1) CLEARSCOPE_E3 Subject-Hub impact
            from mstc.causal_degree import compute_d0_full_split_degrees
            deg_map = compute_d0_full_split_degrees(te_src, te_dst)
            subj_hubs = sorted(n for n, deg in deg_map.items() if deg > 200 and int(node_types[n]) == 0)
            gt_subj_hubs = sorted(n for n in ds_gt_nids if deg_map.get(n, 0) > 200 and int(node_types[n]) == 0)
            subj_hub_set = set(subj_hubs)
            gt_touch_subj_hub_ev = int(np.sum(
                (np.isin(te_src, list(ds_gt_nids)) & np.isin(te_dst, subj_hubs))
                | (np.isin(te_dst, list(ds_gt_nids)) & np.isin(te_src, subj_hubs))
            )) if subj_hubs else 0
            posthoc_diag["CLEARSCOPE_E3_subject_hub"] = {
                "n_test_subject_deg_hubs_gt200": len(subj_hubs),
                "gt_nodes_that_are_subject_hubs": gt_subj_hubs,
                "gt_events_incident_to_subject_hubs": gt_touch_subj_hub_ev,
                "per_seed_cn_rej_seed_hub_total": {
                    f"S{s}": int(
                        per_seed_evals[s]["bridge_diagnostics"]["cn_rejected_seed_hub_seed_arrival"]
                        + per_seed_evals[s]["bridge_diagnostics"]["cn_rejected_seed_hub_nonseed_u"]
                        + per_seed_evals[s]["bridge_diagnostics"]["cn_rejected_seed_hub_nonseed_v"]
                        + per_seed_evals[s]["bridge_diagnostics"]["cn_rejected_seed_hub_prior_record"]
                    )
                    for s in SEEDS
                },
                "top_subject_hubs": [
                    {"nid": n, "deg": deg_map[n], "is_gt": n in ds_gt_nids, "msg": meta_map.get(n, {}).get("raw_msg", "")[:80]}
                    for n in sorted(subj_hubs, key=lambda x: -deg_map[x])[:10]
                ],
            }

        elif ds == "CLEARSCOPE_E5":
            # (2) CLEARSCOPE_E5 Sparse VAL impact
            posthoc_diag["CLEARSCOPE_E5_sparse_val"] = {
                "val_fused_edges": conv["splits"]["val"]["fused_edges"],
                "val_active_nodes": conv["splits"]["val"]["active_nodes"],
                "val_dates_et": proto["datasets"]["CLEARSCOPE_E5"]["val_dates_et"],
                "per_seed_calibration": [
                    {
                        "seed": s,
                        "tau_ev": per_seed_evals[s]["calibration"]["tau_ev"],
                        "tau_high": per_seed_evals[s]["calibration"]["tau_high"],
                        "val_n_1h_bins": next(r["val_n_1h_bins"] for r in cal_rows if r["dataset"] == ds and r["seed"] == s),
                        "val_empty_comp": per_seed_evals[s]["calibration"]["val_empty_components"],
                        "val_peak_source": per_seed_evals[s]["calibration"]["val_peak_source"],
                        "test_n_cand_edges": per_seed_evals[s]["n_candidate_edges"],
                        "test_n_qual_sg": per_seed_evals[s]["n_qualifying_subgraphs"],
                        "TP": per_seed_evals[s]["tp"],
                        "FP": per_seed_evals[s]["fp"],
                    }
                    for s in SEEDS
                ],
            }

        elif ds == "CADETS_E3":
            # (3) CADETS_E3 4 recovered reachable GT nodes (strictly distinguish reachability vs TP!)
            rec_nodes = gt_info.get("r10_vs_r10m_recovered_gt_nodes", [])
            rec_ids = [int(x["index_id"]) for x in rec_nodes]
            rec_trace = []
            for item in rec_nodes:
                nid = int(item["index_id"])
                per_s = {}
                for s in SEEDS:
                    fnl = per_seed_evals[s]["gt_funnel"]
                    if nid in fnl["gt_stage4_nids"]:
                        st = "stage4_alerted_TP"
                    elif nid in fnl["gt_stage3_nids"]:
                        st = "stage3_in_qual_comp_not_alerted"
                    elif nid in fnl["gt_stage2_nids"]:
                        st = "stage2_self_attr_above_tau_ev_no_qual_comp"
                    elif nid in fnl["gt_stage1_nids"]:
                        st = "stage1_cand_ep_self_attr_le_tau_ev"
                    else:
                        st = "stage0_active_only_no_cand_edge"
                    per_s[f"S{s}"] = st
                rec_trace.append({**item, "raw_msg": meta_map.get(nid, {}).get("raw_msg", "")[:100], "per_seed_funnel_stage": per_s})
            posthoc_diag["CADETS_E3_r10m_recovered_gt_reachability_vs_tp"] = {
                "recovered_reachable_gt_count": len(rec_ids),
                "note": "Reachability under R10-M is strictly distinct from TP; per-seed actual detection status shown below.",
                "nodes": rec_trace,
            }

        elif ds == "THEIA_E5":
            # (4) THEIA_E5 low-score missed GT forensics (on Seed 0 & across 5 seeds)
            gamma_all, c_tr_all = compute_gamma_and_train_counts_from_ids(
                te_uniq, node_types, node_tids, train_tpl_counts, beta=1.0
            )
            g_map = {int(n): float(g) for n, g in zip(te_uniq.tolist(), gamma_all.tolist())}
            c_map = {int(n): int(c) for n, c in zip(te_uniq.tolist(), c_tr_all.tolist())}
            hit_across = {n: sum(1 for s in SEEDS if n in per_seed_evals[s]["tp_nids"]) for n in sorted(ds_gt_nids)}
            never_hit = [n for n, c in hit_across.items() if c == 0]
            # Check Seed 0 raw NLL / b(e) / self_attr max for never-hit GT
            s0_sc = tc6_run.load_chunked_scores(RUN_DIR / "runs/THEIA_E5/seed_0/eval/test_scores")["loss_type"].astype(np.float64)
            s0_tau = float(per_seed_evals[0]["calibration"]["tau_ev"])
            in_gt = np.isin(te_src, list(ds_gt_nids)) | np.isin(te_dst, list(ds_gt_nids))
            gt_eidx = np.flatnonzero(in_gt)
            gt_max_raw: dict[int, float] = defaultdict(lambda: float("-inf"))
            gt_max_b: dict[int, float] = defaultdict(lambda: float("-inf"))
            gt_max_a: dict[int, float] = defaultdict(lambda: float("-inf"))
            for ei in gt_eidx.tolist():
                u, v, scv = int(te_src[ei]), int(te_dst[ei]), float(s0_sc[ei])
                gu, gv = g_map[u], g_map[v]
                be = scv * math.sqrt(gu * gv) if scv > 0 else scv
                au = scv * gu if scv > 0 else scv
                av = scv * gv if scv > 0 else scv
                if u in ds_gt_nids:
                    gt_max_raw[u] = max(gt_max_raw[u], scv)
                    gt_max_b[u] = max(gt_max_b[u], be)
                    gt_max_a[u] = max(gt_max_a[u], au)
                if v in ds_gt_nids:
                    gt_max_raw[v] = max(gt_max_raw[v], scv)
                    gt_max_b[v] = max(gt_max_b[v], be)
                    gt_max_a[v] = max(gt_max_a[v], av)
            raw_gt_tau_b_le = sum(1 for n in never_hit if gt_max_raw[n] > s0_tau and gt_max_b[n] <= s0_tau)
            raw_le_tau = sum(1 for n in never_hit if gt_max_raw[n] <= s0_tau)
            b_gt_tau = sum(1 for n in never_hit if gt_max_b[n] > s0_tau)
            posthoc_diag["THEIA_E5_low_score_missed_gt"] = {
                "n_gt_active": len(ds_gt_nids),
                "ever_hit_gt_count_across_5seeds": len(ds_gt_nids) - len(never_hit),
                "never_hit_gt_count_5of5_miss": len(never_hit),
                "seed0_tau_ev": s0_tau,
                "seed0_never_hit_max_raw_le_tau_ev": raw_le_tau,
                "seed0_never_hit_raw_gt_tau_but_damped_b_le_tau": raw_gt_tau_b_le,
                "seed0_never_hit_damped_b_gt_tau_but_lost_later": b_gt_tau,
                "seed0_never_hit_raw_nll_quantiles": {
                    q_lbl: round(float(np.quantile([gt_max_raw[n] for n in never_hit], qv)), 4)
                    for q_lbl, qv in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90), ("max", 1.0))
                } if never_hit else {},
            }

        elif ds == "THEIA_E3":
            # (5) THEIA_E3 Attack 3 & all scenarios coverage breakdown
            posthoc_diag["THEIA_E3_attack_coverage"] = {
                "scenarios": {
                    sname: {
                        "n_gt_active": len(gt_info["scenarios"][sname]["in_fused_test_nids"]),
                        "per_seed_tp": [per_seed_evals[s]["scenario_coverage"][sname]["n_tp"] for s in SEEDS],
                        "seeds_detected_of_5": sum(1 for s in SEEDS if per_seed_evals[s]["scenario_coverage"][sname]["detected"]),
                    }
                    for sname in sorted(gt_info["scenarios"].keys())
                }
            }

    # Add 6-dataset macro-mean and pooled totals rows to summary_6 (explicitly separated!)
    ds_only = [r for r in summary_6 if r["row_type"] == "dataset_5seed_summary"]
    macro_row = {
        "row_type": "macro_mean_across_6_datasets",
        "dataset": "MACRO_6_DATASETS",
        "n_seeds": 5,
        "eval_universe": round(float(np.mean([r["eval_universe"] for r in ds_only])), 1),
        "n_gt_active": round(float(np.mean([r["n_gt_active"] for r in ds_only])), 2),
        "TP_mean": round(float(np.mean([r["TP_mean"] for r in ds_only])), 3),
        "TP_std": round(float(np.std([r["TP_mean"] for r in ds_only], ddof=1)), 3),
        "TP_range": "",
        "FP_mean": round(float(np.mean([r["FP_mean"] for r in ds_only])), 3),
        "FP_std": round(float(np.std([r["FP_mean"] for r in ds_only], ddof=1)), 3),
        "FP_range": "",
        "Precision_mean": round(float(np.mean([r["Precision_mean"] for r in ds_only])), 6),
        "Precision_std": round(float(np.std([r["Precision_mean"] for r in ds_only], ddof=1)), 6),
        "Precision_range": "",
        "Recall_mean": round(float(np.mean([r["Recall_mean"] for r in ds_only])), 6),
        "Recall_std": round(float(np.std([r["Recall_mean"] for r in ds_only], ddof=1)), 6),
        "Recall_range": "",
        "F1_mean": round(float(np.mean([r["F1_mean"] for r in ds_only])), 6),
        "F1_std": round(float(np.std([r["F1_mean"] for r in ds_only], ddof=1)), 6),
        "F1_range": "",
        "MCC_mean": round(float(np.mean([r["MCC_mean"] for r in ds_only])), 6),
        "MCC_std": round(float(np.std([r["MCC_mean"] for r in ds_only], ddof=1)), 6),
        "MCC_range": "",
        "ADP_tiered_mean": round(float(np.mean([r["ADP_tiered_mean"] for r in ds_only])), 6),
        "ADP_tiered_std": round(float(np.std([r["ADP_tiered_mean"] for r in ds_only], ddof=1)), 6),
        "ADP_cont_mean": round(float(np.mean([r["ADP_cont_mean"] for r in ds_only])), 6),
        "ADP_cont_std": round(float(np.std([r["ADP_cont_mean"] for r in ds_only], ddof=1)), 6),
        "zero_tp_seeds": sum(r["zero_tp_seeds"] for r in ds_only),
        "zero_alert_seeds": sum(r["zero_alert_seeds"] for r in ds_only),
        "fp_ge_10_seeds": sum(r["fp_ge_10_seeds"] for r in ds_only),
        "best_epochs": "NA_macro",
        "per_seed_TP": "NA_macro",
        "per_seed_FP": "NA_macro",
        "per_seed_MCC": "NA_macro",
    }
    totals_row = {
        "row_type": "sum_of_dataset_means_note_5seeds_not_5_attacks",
        "dataset": "TOTAL_6_DATASETS_PER_SEED_AVG",
        "n_seeds": 5,
        "eval_universe": sum(r["eval_universe"] for r in ds_only),
        "n_gt_active": sum(r["n_gt_active"] for r in ds_only),
        "TP_mean": round(sum(r["TP_mean"] for r in ds_only), 3),
        "TP_std": None, "TP_range": "",
        "FP_mean": round(sum(r["FP_mean"] for r in ds_only), 3),
        "FP_std": None, "FP_range": "",
        "Precision_mean": None, "Precision_std": None, "Precision_range": "",
        "Recall_mean": None, "Recall_std": None, "Recall_range": "",
        "F1_mean": None, "F1_std": None, "F1_range": "",
        "MCC_mean": None, "MCC_std": None, "MCC_range": "",
        "ADP_tiered_mean": None, "ADP_tiered_std": None,
        "ADP_cont_mean": None, "ADP_cont_std": None,
        "zero_tp_seeds": sum(r["zero_tp_seeds"] for r in ds_only),
        "zero_alert_seeds": sum(r["zero_alert_seeds"] for r in ds_only),
        "fp_ge_10_seeds": sum(r["fp_ge_10_seeds"] for r in ds_only),
        "best_epochs": "30_cells_6ds_x_5seeds_not_30_attacks",
        "per_seed_TP": "",
        "per_seed_FP": "",
        "per_seed_MCC": "",
    }
    summary_6.extend([macro_row, totals_row])

    assert len(results_30) == 30 and len(seen_cells) == 30, f"Expected 30 unique cells, got {len(results_30)}"

    def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _save_csv(RUN_DIR / "results_30.csv", results_30)
    _save_csv(RUN_DIR / "summary_6.csv", summary_6)
    _save_csv(RUN_DIR / "gt_funnel.csv", gt_funnel_rows)
    _save_csv(RUN_DIR / "scenario_coverage.csv", scenario_rows)
    _save_csv(RUN_DIR / "fp_components.csv", fp_comp_rows)
    _save_csv(RUN_DIR / "calibration.csv", cal_rows)
    _save_csv(RUN_DIR / "resource_usage.csv", res_rows)
    _save_csv(RUN_DIR / "reuse_and_rerun.csv", reuse_rows)
    _save_csv(RUN_DIR / "audit/posthoc_budget_curves.csv", budget_rows)
    (RUN_DIR / "audit/dataset_specific_posthoc_diagnostics.json").write_text(
        json.dumps(posthoc_diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Step7] ALL 30/30 CELLS AGGREGATED & AUDITED -> {RUN_DIR}", flush=True)


if __name__ == "__main__":
    main()
