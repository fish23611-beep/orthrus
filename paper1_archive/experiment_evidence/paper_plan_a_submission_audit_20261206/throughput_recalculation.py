#!/usr/bin/env python3
"""Deterministic throughput & timing recalculation for MSTC-PIDS Plan A submission audit.

Pure CPU, strictly read-only on all official repos and experiment archives.
Writes outputs ONLY to:
  /mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/
    - velox_per_seed_timing.csv
    - verified_throughput_comparison.json
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Authoritative read-only inputs
PLAN_A_TABLES_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
LOCAL_3SEED_JSON = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds/local_3seed_metrics.json")
BASELINES_JSON = Path("/mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json")
FINAL_UNIFIED_JSON = Path("/mnt/datadisk/yby/mstc/main_comparison/final_unified_comparison.json")
TABLE2_BENCH_JSON = Path("/tmp/orthrus-mstc-phase2-20261122/analyses/paper_final_experiments/table2_standardized_benchmark.json")

VELOX_EXPORTS = Path("/mnt/datadisk/yby/baselines/velox_artifacts/exports")
VELOX_LOGS = Path("/mnt/datadisk/yby/baselines/velox_artifacts/logs")
PROVFUSION_EXPORTS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/exports")
PROVFUSION_LOGS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/logs")

ORTHRUS_RUN_DIRS = {
    "THEIA_E3": {
        0: Path("/mnt/datadisk/yby/mstc/artifacts/mstc_p5_2_orthrus_common_eval_attempt_uuid_20261108_201634/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
        1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
        2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E3_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
    },
    "THEIA_E5": {
        0: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed0"),
        1: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed1"),
        2: Path("/mnt/datadisk/yby/mstc/artifacts/p5_2_runtime_no_numeric_gates_20261108_205931/runs/E5_ORTHRUS_NATIVE_COMMON_EVAL_V1_seed2"),
    },
}

REF_TEST_EVENTS = {"THEIA_E3": 4977126, "THEIA_E5": 14605144}
REF_TEST_TWS = {"THEIA_E3": 203, "THEIA_E5": 175}
VELOX_TEST_TWS = {"THEIA_E3": 206, "THEIA_E5": 177}
VELOX_TRAILING_EDGES = {"THEIA_E3": 24917, "THEIA_E5": 46883}
VELOX_NODE_OUT_DIM = {"THEIA_E3": 256, "THEIA_E5": 64}


def parse_lp_timing(log_path: Path) -> dict[str, float]:
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.findall(
        r"\[LP_TIMING\]\s+train_sec=([0-9.]+)\s+infer_test_sec=([0-9.]+)\s+infer_val_sec=([0-9.]+)",
        txt,
    )
    assert m, f"Missing [LP_TIMING] in {log_path}"
    tr, it, iv = m[-1]
    return {
        "lp_train_sec": float(tr),
        "lp_infer_test_sec": float(it),
        "lp_infer_val_sec": float(iv),
    }


def parse_velox_log_phases(log_path: Path) -> dict[str, Any]:
    """Parse wall-clock timestamps of VELOX pipeline phases from log."""
    from datetime import datetime

    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    ts_pat = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - (.*)$")
    events: list[tuple[datetime, str]] = []
    for line in txt.splitlines():
        m = ts_pat.match(line)
        if m:
            events.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2)))

    def find_first(substr: str) -> datetime | None:
        for dt, msg in events:
            if substr in msg:
                return dt
        return None

    def find_last(substr: str) -> datetime | None:
        for dt, msg in reversed(events):
            if substr in msg:
                return dt
        return None

    t_gnn_start = find_first("START SUBTASK orthrus_gnn_training.py")
    t_train_start = find_first("Training...")
    t_test_start = find_last("Testing...")
    t_test_done = find_last("Test finished")
    t_eval_load = find_last("Loading data from")
    t_compute_labels = find_last("Compute labels...")
    t_results_saved = find_last("Resutls saved to")
    t_run_end = find_last("Run finished.")

    def diff_sec(a: datetime | None, b: datetime | None) -> float | None:
        if a is None or b is None:
            return None
        return round((b - a).total_seconds(), 1)

    return {
        "gnn_load_all_datasets_approx_sec": diff_sec(t_gnn_start, t_train_start),
        "test_log_span_sec": diff_sec(t_test_start, t_test_done),
        "node_eval_csv_read_and_label_sec": diff_sec(t_compute_labels, t_results_saved),
        "node_eval_total_after_test_sec": diff_sec(t_test_done, t_run_end),
    }


def calc_agg_formulas(
    edges_list: list[int],
    times_list: list[float],
    saved_rates: list[float] | None = None,
) -> dict[str, Any]:
    """Compute all throughput aggregation formulas A/B/C + median/std."""
    n_arr = np.array(edges_list, dtype=np.float64)
    t_arr = np.array(times_list, dtype=np.float64)
    rates_from_rounded_t = n_arr / t_arr
    rates_saved = np.array(saved_rates, dtype=np.float64) if saved_rates is not None else rates_from_rounded_t

    mean_n = float(np.mean(n_arr))
    sum_n = float(np.sum(n_arr))
    mean_t = float(np.mean(t_arr))
    std_t = float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0
    median_t = float(np.median(t_arr))
    sum_t = float(np.sum(t_arr))

    formula_a_saved = float(np.mean(rates_saved))
    formula_a_saved_std = float(np.std(rates_saved, ddof=1)) if len(rates_saved) > 1 else 0.0
    formula_a_rounded_t = float(np.mean(rates_from_rounded_t))
    formula_b = mean_n / mean_t
    formula_c = sum_n / sum_t  # identical to B when len(N)==len(t)
    median_rate = float(np.median(rates_saved))

    return {
        "n_seeds": len(times_list),
        "edges_per_seed": [int(x) for x in edges_list],
        "time_sec_per_seed": [round(float(x), 6) for x in times_list],
        "time_sec_mean": round(mean_t, 6),
        "time_sec_std_ddof1": round(std_t, 6),
        "time_sec_median": round(median_t, 6),
        "time_sec_sum": round(sum_t, 6),
        "formula_A_mean_of_saved_seed_rates": round(formula_a_saved, 2),
        "formula_A_std_ddof1": round(formula_a_saved_std, 2),
        "formula_A_mean_of_N_over_rounded_t": round(formula_a_rounded_t, 2),
        "formula_B_mean_N_over_mean_t": round(formula_b, 2),
        "formula_C_sum_N_over_sum_t": round(formula_c, 2),
        "median_seed_rate": round(median_rate, 2),
        "jensen_ratio_A_over_B": round(formula_a_saved / formula_b, 6),
        "jensen_rel_inflation_pct": round((formula_a_saved / formula_b - 1.0) * 100.0, 4),
    }


def main() -> None:
    plan_a = json.loads(PLAN_A_TABLES_JSON.read_text(encoding="utf-8"))
    local_3seed = json.loads(LOCAL_3SEED_JSON.read_text(encoding="utf-8"))
    baselines = json.loads(BASELINES_JSON.read_text(encoding="utf-8"))
    table2_bench = json.loads(TABLE2_BENCH_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # 1. VELOX per-seed & aggregate audit
    # =========================================================================
    velox_csv_rows: list[dict[str, Any]] = []
    velox_summary: dict[str, Any] = {}

    for ds in ("THEIA_E3", "THEIA_E5"):
        ref_n = REF_TEST_EVENTS[ds]
        seed_records = []
        for seed in (0, 1, 2):
            t_path = VELOX_EXPORTS / f"{ds}_seed{seed}_timing.json"
            l_path = VELOX_LOGS / f"{ds}_seed{seed}.log"
            tjson = json.loads(t_path.read_text(encoding="utf-8"))
            log_phases = parse_velox_log_phases(l_path)

            # Verify exact match with baselines JSON
            b_t = baselines["velox"][ds]["seeds"][seed]["timing"]
            assert tjson == b_t, f"Timing JSON mismatch vs baselines JSON for {ds} seed {seed}"

            n_velox = int(tjson["test_num_edges"])
            assert n_velox - ref_n == VELOX_TRAILING_EDGES[ds], (
                f"Edge diff mismatch for {ds}: {n_velox} - {ref_n} != {VELOX_TRAILING_EDGES[ds]}"
            )
            t_comp = float(tjson["infer_test_compute_sec"])
            t_wall = float(tjson["infer_test_wall_sec"])
            ev_comp_saved = float(tjson["infer_ev_s_compute"])
            ev_wall_saved = float(tjson["infer_ev_s_wall"])

            # Recover unrounded underlying float times implied by saved rates
            implied_unrounded_comp = n_velox / ev_comp_saved
            implied_unrounded_wall = n_velox / ev_wall_saved
            assert abs(round(implied_unrounded_comp, 4) - t_comp) <= 1e-4
            assert abs(round(implied_unrounded_wall, 4) - t_wall) <= 1e-4

            overhead_sec = t_wall - t_comp
            overhead_pct = (overhead_sec / t_wall) * 100.0
            io_outlier = (ds == "THEIA_E5" and seed == 1)

            row = {
                "dataset": ds,
                "seed": seed,
                "best_epoch": int(tjson["best_epoch"]),
                "node_out_dim_tuned": VELOX_NODE_OUT_DIM[ds],
                "ref_test_events": ref_n,
                "velox_test_num_edges": n_velox,
                "trailing_tw_extra_edges": n_velox - ref_n,
                "ref_test_tw_count": REF_TEST_TWS[ds],
                "velox_test_tw_count": VELOX_TEST_TWS[ds],
                "cuda_synchronized_compute": True,
                "cuda_synchronized_wall": True,
                "infer_test_compute_sec": t_comp,
                "implied_unrounded_compute_sec": round(implied_unrounded_comp, 8),
                "infer_test_wall_sec": t_wall,
                "implied_unrounded_wall_sec": round(implied_unrounded_wall, 8),
                "non_compute_io_overhead_sec": round(overhead_sec, 4),
                "non_compute_io_overhead_pct": round(overhead_pct, 4),
                "archived_infer_ev_s_compute": ev_comp_saved,
                "recalc_ev_s_compute_velox_edges_rounded_t": round(n_velox / t_comp, 2),
                "recalc_ev_s_compute_ref_edges_rounded_t": round(ref_n / t_comp, 2),
                "archived_infer_ev_s_wall": ev_wall_saved,
                "recalc_ev_s_wall_velox_edges_rounded_t": round(n_velox / t_wall, 2),
                "recalc_ev_s_wall_ref_edges_rounded_t": round(ref_n / t_wall, 2),
                "train_wall_sec": float(tjson["train_wall_sec"]),
                "gnn_load_all_datasets_approx_sec": log_phases["gnn_load_all_datasets_approx_sec"],
                "node_eval_csv_read_and_label_sec": log_phases["node_eval_csv_read_and_label_sec"],
                "peak_train_gpu_alloc_mib": float(tjson["peak_train_gpu_alloc_mib"]),
                "peak_train_gpu_resv_mib": float(tjson["peak_train_gpu_resv_mib"]),
                "peak_infer_gpu_alloc_mib": float(tjson["peak_infer_gpu_alloc_mib"]),
                "peak_infer_gpu_resv_mib": float(tjson["peak_infer_gpu_resv_mib"]),
                "io_stall_outlier": io_outlier,
            }
            velox_csv_rows.append(row)
            seed_records.append(row)

        edges_velox = [r["velox_test_num_edges"] for r in seed_records]
        edges_ref = [r["ref_test_events"] for r in seed_records]
        t_comps = [r["infer_test_compute_sec"] for r in seed_records]
        t_walls = [r["infer_test_wall_sec"] for r in seed_records]
        r_comps = [r["archived_infer_ev_s_compute"] for r in seed_records]
        r_walls = [r["archived_infer_ev_s_wall"] for r in seed_records]

        arch_t2 = plan_a["table2_efficiency_rtx4090"][ds]["systems"]["VELOX"]

        agg_comp_velox = calc_agg_formulas(edges_velox, t_comps, r_comps)
        agg_comp_ref = calc_agg_formulas(edges_ref, t_comps, [ref_n / r["implied_unrounded_compute_sec"] for r in seed_records])
        agg_wall_velox = calc_agg_formulas(edges_velox, t_walls, r_walls)
        agg_wall_ref = calc_agg_formulas(edges_ref, t_walls, [ref_n / r["implied_unrounded_wall_sec"] for r in seed_records])

        # Verify exact reproduction of archived Table 2 values via Formula A (VELOX edges)
        assert abs(agg_comp_velox["formula_A_mean_of_saved_seed_rates"] - arch_t2["infer_ev_s_compute"]) < 0.02
        assert abs(agg_wall_velox["formula_A_mean_of_saved_seed_rates"] - arch_t2["infer_ev_s_wall"]) < 0.02
        assert abs(agg_comp_velox["time_sec_mean"] - arch_t2["infer_compute_sec"]) < 1e-5
        assert abs(agg_wall_velox["time_sec_mean"] - arch_t2["infer_wall_sec"]) < 1e-5

        clean_summary = None
        if ds == "THEIA_E5":
            clean_recs = [r for r in seed_records if not r["io_stall_outlier"]]
            clean_summary = {
                "included_seeds": [r["seed"] for r in clean_recs],
                "excluded_seed": 1,
                "exclusion_reason": "NTFS/fuseblk disk CSV write I/O stall (1.62 MiB/s vs ~8.1 MiB/s; wall 490.27s vs 95.95s/96.01s, while GPU compute remained 0.3412s)",
                "wall_velox_edges": calc_agg_formulas(
                    [r["velox_test_num_edges"] for r in clean_recs],
                    [r["infer_test_wall_sec"] for r in clean_recs],
                    [r["archived_infer_ev_s_wall"] for r in clean_recs],
                ),
                "wall_ref_edges": calc_agg_formulas(
                    [r["ref_test_events"] for r in clean_recs],
                    [r["infer_test_wall_sec"] for r in clean_recs],
                    [ref_n / r["implied_unrounded_wall_sec"] for r in clean_recs],
                ),
            }

        velox_summary[ds] = {
            "archived_plan_a_table2": {
                "infer_compute_sec": round(float(arch_t2["infer_compute_sec"]), 4),
                "infer_wall_sec": round(float(arch_t2["infer_wall_sec"]), 4),
                "infer_ev_s_compute": round(float(arch_t2["infer_ev_s_compute"]), 2),
                "infer_ev_s_wall": round(float(arch_t2["infer_ev_s_wall"]), 2),
            },
            "reproducing_formula": "Formula A: arithmetic mean of per-seed rates mean(N_velox / t_i), where N_velox includes trailing day-end incomplete windows (+24,917 E3 / +46,883 E5)",
            "compute_velox_edges": agg_comp_velox,
            "compute_ref_edges": agg_comp_ref,
            "wall_velox_edges": agg_wall_velox,
            "wall_ref_edges": agg_wall_ref,
            "clean_non_io_stalled_seeds_ref": clean_summary,
            "per_seed": seed_records,
        }

    # Write velox_per_seed_timing.csv
    csv_path = OUT_DIR / "velox_per_seed_timing.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(velox_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(velox_csv_rows)

    # =========================================================================
    # 2. All 4 systems cross-check (MSTC-PIDS, ORTHRUS, VELOX, ProvFusion)
    # =========================================================================
    systems_comparison: dict[str, Any] = {}
    for ds in ("THEIA_E3", "THEIA_E5"):
        ref_n = REF_TEST_EVENTS[ds]
        # --- MSTC-PIDS (standardized single-run subprocess + 3-seed production runs) ---
        mb = table2_bench["models"]["mstc_ours"][ds]
        mstc_3s = local_3seed["methods"]["MSTC-PIDS"][ds]["seeds"]
        mstc_bench_t = float(mb["infer_sec"])
        mstc_bench_ev = float(mb["infer_ev_s"])
        assert abs(ref_n / mstc_bench_t - mstc_bench_ev) < 15.0  # small rounding of 3-dec infer_sec

        # --- Native ORTHRUS (VMO) ---
        orth_t, orth_r, orth_wall_tot = [], [], []
        for seed in (0, 1, 2):
            rd = ORTHRUS_RUN_DIRS[ds][seed]
            sealed = json.loads((rd / "RAW_TEST_SEALED.json").read_text(encoding="utf-8"))
            ex = json.loads((rd / "selected_inference_exit.json").read_text(encoding="utf-8"))
            assert int(sealed["test"]["events"]) == ref_n
            orth_t.append(float(sealed["test"]["seconds"]))
            orth_r.append(float(sealed["test"]["events_per_second"]))
            orth_wall_tot.append(float(ex["wall_seconds"]))
        orth_agg = calc_agg_formulas([ref_n] * 3, orth_t, orth_r)

        # --- ProvFusion ---
        pf_t_inf, pf_dgl_edges, pf_r_raw, pf_r_dgl = [], [], [], []
        pf_seed_breakdown = []
        for seed in (0, 1, 2):
            tjson = json.loads((PROVFUSION_EXPORTS / f"{ds}_seed{seed}_timing.json").read_text(encoding="utf-8"))
            log_cand = PROVFUSION_LOGS / (f"{ds}_seed{seed}.log" if ds == "THEIA_E3" else f"{ds}_step3a_native_seed{seed}.log")
            lp = parse_lp_timing(log_cand)
            t_inf = (
                float(tjson["embed_sec"])
                + float(lp["lp_infer_test_sec"])
                + float(tjson["knn_sec"])
                + float(tjson["agg_sec"])
            )
            n_dgl = int(tjson["num_test_dgl_edges"])
            pf_t_inf.append(t_inf)
            pf_dgl_edges.append(n_dgl)
            pf_r_raw.append(ref_n / t_inf)
            pf_r_dgl.append(n_dgl / t_inf)
            pf_seed_breakdown.append({
                "seed": seed,
                "embed_sec_train_val_test": float(tjson["embed_sec"]),
                "lp_infer_test_sec": float(lp["lp_infer_test_sec"]),
                "knn_sec_val_and_test": float(tjson["knn_sec"]),
                "agg_sec_val_and_test": float(tjson["agg_sec"]),
                "eval_voting_sec_excluded": float(tjson["eval_voting_sec"]),
                "reported_infer_sec": round(t_inf, 4),
                "num_test_dgl_edges": n_dgl,
                "infer_ev_s_raw": round(ref_n / t_inf, 2),
                "infer_ev_s_dgl": round(n_dgl / t_inf, 2),
            })
        pf_agg_raw = calc_agg_formulas([ref_n] * 3, pf_t_inf, pf_r_raw)
        pf_agg_dgl = calc_agg_formulas(pf_dgl_edges, pf_t_inf, pf_r_dgl)

        # Verify exact match with Plan A Table 2
        arch_orth = plan_a["table2_efficiency_rtx4090"][ds]["systems"]["Native_ORTHRUS (VMO)"]
        arch_pf = plan_a["table2_efficiency_rtx4090"][ds]["systems"]["ProvFusion (Native FP32)"]
        assert abs(orth_agg["formula_A_mean_of_saved_seed_rates"] - arch_orth["infer_ev_s"]) < 0.05
        assert abs(pf_agg_raw["formula_A_mean_of_saved_seed_rates"] - arch_pf["infer_ev_s_raw"]) < 0.05

        vx = velox_summary[ds]
        systems_comparison[ds] = {
            "ref_test_events": ref_n,
            "MSTC-PIDS": {
                "timing_scope_id": "GPU_STREAM_SCORING_IN_RAM",
                "timing_source": "table2_standardized_benchmark.json (1 isolated run, GPU 0 exclusive, bs=2048)",
                "event_numerator": ref_n,
                "cuda_synchronized": True,
                "includes": [
                    "RAM mini-batching (bs=2048) & H2D transfer",
                    "Multi-scale temporal neighbor lookup & online causal history update",
                    "MSTC encoder + edge-type decoder + diagnostic semantic head forward pass",
                    "Event-level anomaly loss computation & D2H copy to NumPy RAM buffer",
                ],
                "excludes": [
                    "Disk loading of compact_test.npz & checkpoint",
                    "Offline TRAIN+VAL history replay warm-up (replay_seconds)",
                    "Saving test_event_scores.npz to disk",
                    "CPU Stage-3 CoAnomalyDetector (AsymAttr + Hub Isolation + Tight Bridging + Peak-Anchored Gating)",
                ],
                "infer_sec_standardized": mstc_bench_t,
                "infer_ev_s_standardized": mstc_bench_ev,
                "production_3seed_infer_sec": [float(s["efficiency"]["infer_sec"]) for s in mstc_3s],
                "production_3seed_infer_ev_s_formula_A": round(float(np.mean([float(s["efficiency"]["infer_ev_s"]) for s in mstc_3s])), 2),
                "production_3seed_infer_ev_s_formula_B": round(ref_n / float(np.mean([float(s["efficiency"]["infer_sec"]) for s in mstc_3s])), 2),
                "vram_eval_alloc_mib": float(mb["peak_vram_infer_allocated_mib"]),
                "vram_eval_resv_mib": float(mb["peak_vram_infer_reserved_mib"]),
            },
            "Native_ORTHRUS": {
                "timing_scope_id": "DISK_LOAD_HASH_GPU_STREAM_FSYNC",
                "timing_source": "RAW_TEST_SEALED.json (3-seed isolated runs, bs=512)",
                "event_numerator": ref_n,
                "cuda_synchronized": True,  # implicit via per-batch .cpu().numpy() in ce_records
                "includes": [
                    "On-the-fly disk read of 15-min .TemporalData.simple files",
                    "SHA-256 verification of every TEST window file during stream",
                    "Mini-batch H2D (bs=512), GPU GraphTransformer + LastNeighborLoader forward & update",
                    "D2H copy, structured memmap write to disk (test_events_raw.npy) & os.fsync()",
                ],
                "excludes": [
                    "TRAIN+VAL replay warm-up (in selected_inference_exit.json wall_seconds)",
                    "CPU node aggregation & max-val thresholding (postprocess.py)",
                ],
                "aggregate": orth_agg,
                "vram_eval_alloc_mib": float(arch_orth["eval_alloc_mib"]),
                "vram_eval_resv_mib": float(arch_orth["eval_resv_mib"]),
            },
            "VELOX": {
                "timing_scope_id_compute": "PURE_GPU_MODEL_FORWARD_ONLY",
                "timing_scope_id_wall": "H2D_REINDEX_GPU_FORWARD_D2H_CSV_DUMP",
                "timing_source": "velox_artifacts/exports/*_timing.json (3-seed serial single RTX 4090)",
                "event_numerator_archived": int(vx["per_seed"][0]["velox_test_num_edges"]),
                "event_numerator_ref": ref_n,
                "event_numerator_diff_reason": "PIDSMaker build_orthrus_graphs.py:227-230 (`or last_batch`) flushes trailing incomplete <15-min day-end windows (+3 TWs / +24,917 edges on E3; +2 TWs / +46,883 edges on E5)",
                "cuda_synchronized": True,
                "compute_includes": [
                    "Pure GPU forward pass of LinearEncoder + 2-layer EdgeMLPDecoder + CrossEntropy loss on pre-loaded, pre-reindexed 15-min window",
                ],
                "compute_excludes": [
                    "Disk loading (load_all_datasets), featurization, H2D transfer, GraphReindexer.reindex_graph, D2H copy, pandas DataFrame, CSV disk write, node_evaluation.py",
                ],
                "wall_includes": [
                    "H2D transfer per 15-min TW, GraphReindexer.reindex_graph, GPU forward + edge loss, D2H copy, pandas DataFrame construction, writing 206 (E3) / 177 (E5, ~775 MiB) plain-text CSV files to NTFS disk, g.to('cpu') + empty_cache()",
                ],
                "wall_excludes": [
                    "Disk loading of graphs (load_all_datasets: ~6.5-9.3 min on E5)",
                    "Featurization (W2V + edge embeds)",
                    "Downstream node_evaluation.py (reading CSVs back + node aggregation + max_val_loss thresholding: ~24s E3 / 130-219s E5)",
                ],
                "compute_velox_edges": vx["compute_velox_edges"],
                "compute_ref_edges": vx["compute_ref_edges"],
                "wall_velox_edges": vx["wall_velox_edges"],
                "wall_ref_edges": vx["wall_ref_edges"],
                "clean_non_io_stalled_seeds_ref": vx["clean_non_io_stalled_seeds_ref"],
                "vram_eval_alloc_mib": float(vx["per_seed"][0]["peak_infer_gpu_alloc_mib"]),
                "vram_eval_resv_mib": float(vx["per_seed"][0]["peak_infer_gpu_resv_mib"]),
            },
            "ProvFusion": {
                "timing_scope_id": "MULTI_VIEW_EMBED_LP_TEST_KNN_AGG_INCLUDES_TRAIN_VAL_OVERLAP",
                "timing_source": "provfusion_artifacts/exports/*_timing.json + [LP_TIMING] (3-seed native FP32 single RTX 4090)",
                "event_numerator_archived_raw": ref_n,
                "event_numerator_actual_dgl_edges": int(pf_dgl_edges[0]),
                "cuda_synchronized": True,
                "includes": [
                    "embed_sec: model.embed() on TRAIN + VAL + TEST (both pure_structure and attribute models!)",
                    "lp_infer_test_sec: EdgeTypeDecoder MLP inference on TEST daily DGL graphs (TEST-only)",
                    "knn_sec: GPU Top-10 kNN on BOTH TEST and VAL splits (~77-83% of reported infer_sec!)",
                    "agg_sec: GPU scatter_reduce on BOTH TEST and VAL + CPU VAL score calibration",
                ],
                "excludes": [
                    "Disk loading of merged daily .pt graphs (torch.load)",
                    "Disk save of middle_results .pt",
                    "eval_voting_sec (7-view percentile voting + evaluation + plotting: 5.3-29.5s E3, 6.9-83.4s E5)",
                ],
                "aggregate_raw_events": pf_agg_raw,
                "aggregate_dgl_edges": pf_agg_dgl,
                "per_seed": pf_seed_breakdown,
                "vram_eval_alloc_mib": float(arch_pf["eval_alloc_mib"]),
                "vram_eval_resv_mib": float(arch_pf["overall_resv_mib"]),
            },
            "comparability_matrix": {
                "strict_same_scope_pairs": [],
                "reason_no_strict_end_to_end_pair": (
                    "All four systems measure different inference pipeline boundaries: "
                    "(1) MSTC-PIDS standardized benchmark measures RAM-resident GPU streaming scoring without disk I/O or Stage-3 CPU CoAnomalyDetector; "
                    "(2) Native_ORTHRUS measures disk-read + SHA-256 verification + GPU streaming + memmap disk write + fsync without postprocess; "
                    "(3) VELOX compute measures pure GPU MLP forward only, while VELOX wall is dominated (>98.7% E3 / >99.6% E5) by pandas CSV dump to NTFS disk (with a 5.1x NTFS I/O stall on E5 Seed 1) and excludes load_all_datasets & node_evaluation.py; "
                    "(4) ProvFusion measures daily-collapsed static graph multi-view embed (incl. TRAIN+VAL) + LP test infer + GPU kNN (incl. VAL) + scatter agg (incl. VAL) while excluding 7-view voting."
                ),
                "reported_ratios_audit": {
                    "mstc_vs_orthrus_formula_A_rate_ratio": round(mstc_bench_ev / orth_agg["formula_A_mean_of_saved_seed_rates"], 4),
                    "mstc_vs_orthrus_formula_B_pooled_ratio": round(mstc_bench_ev / orth_agg["formula_B_mean_N_over_mean_t"], 4),
                    "mstc_vs_orthrus_time_ratio": round(orth_agg["time_sec_mean"] / mstc_bench_t, 4),
                    "mstc_vs_provfusion_formula_A_rate_ratio": round(mstc_bench_ev / pf_agg_raw["formula_A_mean_of_saved_seed_rates"], 4),
                    "mstc_vs_provfusion_formula_B_pooled_ratio": round(mstc_bench_ev / pf_agg_raw["formula_B_mean_N_over_mean_t"], 4),
                    "mstc_vs_velox_wall_formula_A_archived_ratio": round(mstc_bench_ev / vx["wall_velox_edges"]["formula_A_mean_of_saved_seed_rates"], 4),
                    "mstc_vs_velox_wall_formula_B_pooled_velox_edges_ratio": round(mstc_bench_ev / vx["wall_velox_edges"]["formula_B_mean_N_over_mean_t"], 4),
                    "mstc_vs_velox_wall_formula_B_pooled_ref_edges_ratio": round(mstc_bench_ev / vx["wall_ref_edges"]["formula_B_mean_N_over_mean_t"], 4),
                    "mstc_vs_velox_wall_median_seed_ratio": round(mstc_bench_ev / vx["wall_velox_edges"]["median_seed_rate"], 4),
                    "strict_speedup_claim_allowed": False,
                    "allowed_comparison_statement": "Reported-scope throughput reference only (must annotate exact timing boundaries and aggregation formula; do NOT claim strict end-to-end speedup ratios across mismatched scopes).",
                },
            },
        }

    out_json = {
        "audit_date": "2026-12-06",
        "audit_status": "PASS",
        "key_findings_summary": {
            "velox_e5_discrepancy_resolved": True,
            "root_causes": [
                "Cause 1 (Primary, +73.4% gap on E5): Table 2 pairs arithmetic-mean wall time mean(t_i) = 227.4094 s with Formula A arithmetic-mean throughput mean(N_velox / t_i) = 111,732.81 ev/s (generate_final_comparison.py:293-295). Because Seed 1 suffered a 5.11x NTFS/fuseblk CSV-dump I/O stall (490.2671 s vs 95.9529 s and 96.0081 s, while GPU compute remained unchanged at 0.3412 s), Jensen's inequality causes mean(N/t_i) = 111,732.81 ev/s to exceed pooled throughput sum(N)/sum(t) = 64,430.18 ev/s (VELOX edges) or 64,224.01 ev/s (ref edges) by +73.4%.",
                "Cause 2 (Secondary, +0.50% E3 / +0.32% E5): VELOX uses N_velox = 5,002,043 (E3) / 14,652,027 (E5) instead of N_ref = 4,977,126 / 14,605,144 because PIDSMaker build_orthrus_graphs.py:227-230 (`or last_batch`) flushes trailing incomplete day-end windows (+3 TWs / +24,917 edges on E3; +2 TWs / +46,883 edges on E5), whereas local ORTHRUS/MSTC-PIDS build_orthrus_graphs.py:365,495 discards them.",
                "Cause 3 (Minor): Per-seed JSON rates are computed from unrounded float durations before rounding t_comp/t_wall to 4 decimals (orthrus_gnn_training.py:200-204).",
                "Cause 4 (Cross-system scope & Jensen check): Native_ORTHRUS E5 exhibits the exact same Formula A vs Formula B divergence (14,161.28 vs 11,578.55 ev/s, +22.3% Jensen inflation across seeds 1996.91s/656.19s/1131.09s), and all four systems measure non-identical inference pipeline boundaries, precluding strict end-to-end speedup claims.",
            ],
        },
        "velox_audit": velox_summary,
        "four_system_comparison": systems_comparison,
    }

    json_path = OUT_DIR / "verified_throughput_comparison.json"
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {csv_path}")
    print(f"[OK] Wrote {json_path}")

    # Print verification summary
    for ds in ("THEIA_E3", "THEIA_E5"):
        vx = velox_summary[ds]
        print(f"\n=== {ds} VELOX ===")
        print(f"  Archived compute: {vx['archived_plan_a_table2']['infer_compute_sec']}s | {vx['archived_plan_a_table2']['infer_ev_s_compute']:,.2f} ev/s")
        print(f"  Formula A (VELOX N): {vx['compute_velox_edges']['formula_A_mean_of_saved_seed_rates']:,.2f} | Formula B (VELOX N): {vx['compute_velox_edges']['formula_B_mean_N_over_mean_t']:,.2f} | Formula B (Ref N): {vx['compute_ref_edges']['formula_B_mean_N_over_mean_t']:,.2f}")
        print(f"  Archived wall:    {vx['archived_plan_a_table2']['infer_wall_sec']}s | {vx['archived_plan_a_table2']['infer_ev_s_wall']:,.2f} ev/s")
        print(f"  Formula A (VELOX N): {vx['wall_velox_edges']['formula_A_mean_of_saved_seed_rates']:,.2f} | Formula B (VELOX N): {vx['wall_velox_edges']['formula_B_mean_N_over_mean_t']:,.2f} | Formula B (Ref N): {vx['wall_ref_edges']['formula_B_mean_N_over_mean_t']:,.2f}")
        print(f"  Median wall:      {vx['wall_velox_edges']['time_sec_median']:.4f}s | {vx['wall_velox_edges']['median_seed_rate']:,.2f} ev/s")
        orth = systems_comparison[ds]["Native_ORTHRUS"]["aggregate"]
        pf = systems_comparison[ds]["ProvFusion"]["aggregate_raw_events"]
        print(f"  ORTHRUS: mean_t={orth['time_sec_mean']:.2f}s | A={orth['formula_A_mean_of_saved_seed_rates']:,.2f} | B={orth['formula_B_mean_N_over_mean_t']:,.2f}")
        print(f"  ProvFusion: mean_t={pf['time_sec_mean']:.2f}s | A={pf['formula_A_mean_of_saved_seed_rates']:,.2f} | B={pf['formula_B_mean_N_over_mean_t']:,.2f}")


if __name__ == "__main__":
    main()
