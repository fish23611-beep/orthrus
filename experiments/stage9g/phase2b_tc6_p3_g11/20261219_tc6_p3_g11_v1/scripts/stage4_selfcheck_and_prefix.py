#!/usr/bin/env python3
"""Stage 4 Engineering Self-Check, 6-Dataset Seed 0 Real-Data Prefix Consistency Audit, & Queue ETA Update."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path(".").resolve()
RUN_DIR = Path("experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1").resolve()
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT))

import numpy as np

from mstc.causal_co_anomaly import CausalStreamingCoAnomalyDetector
from mstc.resumable_checkpoint import FORBIDDEN_HISTORY_KEYS, load_last_resumable

_spec_run = importlib.util.spec_from_file_location("tc6_run_s4", WT / "scripts/run_phase2b_tc6_p3_g11.py")
assert _spec_run is not None and _spec_run.loader is not None
tc6_run = importlib.util.module_from_spec(_spec_run)
_spec_run.loader.exec_module(tc6_run)

ALL_DATASETS = ("CADETS_E5", "CLEARSCOPE_E3", "CADETS_E3", "THEIA_E3", "THEIA_E5", "CLEARSCOPE_E5")


def _check_no_history_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert str(k) not in FORBIDDEN_HISTORY_KEYS, f"Forbidden key {k} in last_resumable.pt"
            assert "history_store" not in str(k).lower(), f"Forbidden key {k} in last_resumable.pt"
            _check_no_history_keys(v)


def _run_prefix_consistency_one_dataset(dataset: str) -> list[dict[str, Any]]:
    cache_dir = RUN_DIR / "cache" / dataset
    cell_dir = RUN_DIR / "runs" / dataset / "seed_0"
    cal_mf = json.loads((cell_dir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
    fg_json = json.loads((cell_dir / "eval/frozen_subgraphs.json").read_text(encoding="utf-8"))
    tau_ev = float(cal_mf["calibration"]["tau_ev"])
    tau_high = float(cal_mf["calibration"]["tau_high"])

    node_types = np.load(cache_dir / "node_types.npy")
    node_tids = np.load(cache_dir / "node_template_ids.npy")
    tr_tpl_raw = json.loads((cache_dir / "train_template_counts.json").read_text(encoding="utf-8"))
    train_tpl_counts = {int(k): int(v) for k, v in tr_tpl_raw["counts"].items()}

    with np.load(cache_dir / "compact_test.npz") as tc:
        te_src = tc["src"].astype(np.int64, copy=False)
        te_dst = tc["dst"].astype(np.int64, copy=False)
        te_t = tc["t"].astype(np.int64, copy=False)
    te_sc = tc6_run.load_chunked_scores(cell_dir / "eval/test_scores")["loss_type"].astype(np.float64)
    n_ev = int(te_src.size)
    bs = 2048

    # Pick a clean non-empty prefix boundary (multiple of bs, strictly < n_ev) covering at least 1 settled component
    full_sgs = fg_json["subgraphs_sorted_by_peak"]
    nat_alert = [g for g in full_sgs if g["settled_by"] == "horizon_expired" and int(g["alert_peak_anchor"]) == 1]
    nat_qual = [g for g in full_sgs if g["settled_by"] == "horizon_expired"]

    target_settle_ts = None
    if nat_alert:
        target_settle_ts = min(int(g["settle_ts"]) for g in nat_alert)
    elif nat_qual:
        target_settle_ts = min(int(g["settle_ts"]) for g in nat_qual)

    if target_settle_ts is not None:
        pos = int(np.searchsorted(te_t, target_settle_ts, side="right"))
        # Advance to end of the microbatch containing target_settle_ts (plus 1 full microbatch margin if room)
        pref_n = min(((pos + bs - 1) // bs + 1) * bs, (n_ev // bs) * bs)
        if pref_n >= n_ev:
            pref_n = max(bs, ((n_ev - 1) // bs) * bs)
    else:
        pref_n = max(bs, (int(0.75 * n_ev) // bs) * bs)

    # Ensure strictly increasing timestamp across prefix boundary so settle_ts <= pref_end_ts uniquely identifies P
    while pref_n + bs < n_ev and int(te_t[pref_n]) <= int(te_t[pref_n - 1]):
        pref_n += bs

    det = CausalStreamingCoAnomalyDetector(
        peak_mode="causal_prefix_node_max",
        guard_cn_seed_endpoint_nonhub=True,
        guard_cn_bridge_recheck_at_merge=True,
    )

    # 1. Run prefix P alone (flush_at_end=False, NO fake EOF!)
    res_p = det.run_stream(
        src=te_src[:pref_n], dst=te_dst[:pref_n], t_ns=te_t[:pref_n], event_scores=te_sc[:pref_n],
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=train_tpl_counts,
        tau_ev=tau_ev, tau_high=tau_high, batch_size=bs, flush_at_end=False,
        use_native_degree_tracker=True,
    )
    pref_end_ts = int(te_t[pref_n - 1])

    # 2. Compare against full real stream (P + S1) settled components with settle_ts <= pref_end_ts
    full_s1_settled = [
        g for g in full_sgs
        if g["settled_by"] == "horizon_expired" and int(g["settle_ts"]) <= pref_end_ts
    ]
    full_alert_all = {int(k): int(v) for k, v in fg_json["alerted_nodes_first_ts"].items()}

    # 3. Construct adversarial suffix S2 after P:
    #    - Force settled & active nodes to cross deg 5->6 and 200->201
    #    - Inject 999.0 spikes on settled nodes and late bridge edges
    #    - Advance timestamp cleanly (+1s .. +7200s) over 2 microbatches (4096 events)
    adv_n = 4096
    t_adv_base = pref_end_ts + 1_000_000_000
    target_nodes = sorted({int(w) for g in res_p["subgraphs"] for w in g["active_nodes"]})[:8]
    if not target_nodes:
        target_nodes = sorted(set(te_src[max(0, pref_n - 100):pref_n].tolist()))[:8]
    num_nodes = int(node_types.size)
    adv_src = np.empty(adv_n, dtype=np.int64)
    adv_dst = np.empty(adv_n, dtype=np.int64)
    adv_t = t_adv_base + np.arange(adv_n, dtype=np.int64) * 2_000_000_000
    adv_sc = np.full(adv_n, 0.1, dtype=np.float64)
    for i in range(adv_n):
        u_t = target_nodes[i % len(target_nodes)]
        v_t = (i * 7 + 13) % num_nodes
        if v_t == u_t:
            v_t = (v_t + 1) % num_nodes
        adv_src[i] = u_t
        adv_dst[i] = v_t
        if i % 16 == 0:
            adv_sc[i] = 999.0

    res_adv = det.run_stream(
        src=np.concatenate([te_src[:pref_n], adv_src]),
        dst=np.concatenate([te_dst[:pref_n], adv_dst]),
        t_ns=np.concatenate([te_t[:pref_n], adv_t]),
        event_scores=np.concatenate([te_sc[:pref_n], adv_sc]),
        node_types=node_types, node_template_ids=node_tids, train_tpl_counts=train_tpl_counts,
        tau_ev=tau_ev, tau_high=tau_high, batch_size=bs, flush_at_end=False,
        use_native_degree_tracker=True,
    )
    adv_settled_in_p = [
        g for g in res_adv["subgraphs"]
        if g["settled_by"] == "horizon_expired" and int(g["settle_ts"]) <= pref_end_ts
    ]

    def _canon_sgs(sgs: list[dict[str, Any]]) -> list[tuple]:
        out = []
        for g in sgs:
            out.append((
                int(g["comp_id"]),
                tuple(int(w) for w in g["active_nodes"]),
                round(float(g["max_active_node_score"]), 9),
                round(float(g["energy"]), 9),
                int(g["alert_peak_anchor"]),
                int(g["settle_ts"]),
            ))
        return sorted(out)

    c_p = _canon_sgs(res_p["subgraphs"])
    c_s1 = _canon_sgs(full_s1_settled)
    c_s2 = _canon_sgs(adv_settled_in_p)
    comps_match = (c_p == c_s1 == c_s2)

    pref_alert_map = {int(k): int(v) for k, v in res_p["alerted_nodes_first_ts"].items()}
    adv_alert_in_p = {int(k): int(v) for k, v in res_adv["alerted_nodes_first_ts"].items() if int(v) <= pref_end_ts}
    s1_alert_in_p = {int(k): int(v) for k, v in full_alert_all.items() if int(v) <= pref_end_ts}
    alerts_match = (pref_alert_map == s1_alert_in_p == adv_alert_in_p)
    subset_ok = set(pref_alert_map.keys()).issubset(set(full_alert_all.keys()))
    retraction_cnt = len(set(pref_alert_map.keys()) - set(full_alert_all.keys()))

    assert comps_match, f"{dataset} prefix settled components mismatch: P={len(c_p)} S1={len(c_s1)} S2={len(c_s2)}"
    assert alerts_match, f"{dataset} prefix alerted entities/first_ts mismatch!"
    assert subset_ok, f"{dataset} prefix alerted set is NOT subset of full stream!"

    rows = [
        {
            "source": "stage4_seed0_real_p3",
            "dataset": dataset,
            "model_seed": "seed_0",
            "threshold_mode": "formal_VAL_C1f_max",
            "tau_ev": tau_ev,
            "tau_high": tau_high,
            "prefix_events": pref_n,
            "prefix_settled_qualifying_comps": len(c_p),
            "prefix_settled_qualifying_members": len({w for g in res_p["subgraphs"] for w in g["active_nodes"]}),
            "prefix_alerted_entities": len(pref_alert_map),
            "full_alerted_entities": len(full_alert_all),
            "prefix_minus_full_count": retraction_cnt,
            "subset_invariant_holds": bool(subset_ok and comps_match and alerts_match),
            "diagnosis": (
                f"Real P3 Seed0 prefix (n={pref_n}/{n_ev}, no fake EOF) + real S1 vs adversarial S2: "
                f"settled_comps={len(c_p)} (non_empty_settled={len(c_p)>0}), "
                f"formal_alerts_in_prefix={len(pref_alert_map)} (zero_formal_alert={len(full_alert_all)==0}), "
                f"exact_match={comps_match and alerts_match}, retractions={retraction_cnt}. "
                "Verified at Stage-3 postprocessing layer only (static attribute table & 15-min fusion window availability limits noted)."
            ),
        }
    ]

    # If formal alerts in TEST == 0, ALSO run a synthetic alert-emitting prefix/suffix test using this dataset's exact thresholds!
    if len(pref_alert_map) == 0:
        syn_n_nodes = 400
        syn_nt = np.zeros(syn_n_nodes, dtype=np.int8)
        syn_tids = np.arange(syn_n_nodes, dtype=np.int64)
        syn_tr_cnts: dict[int, int] = {}
        # Prefix: 2 seed edges forming a 3-node component at t=100s with score > tau_high, then advancing past t_close=1900s!
        p_src = np.array([1, 2, 10, 11], dtype=np.int64)
        p_dst = np.array([2, 3, 11, 12], dtype=np.int64)
        p_t = np.array([100, 110, 2500, 2600], dtype=np.int64) * 1_000_000_000
        hi_sc = max(tau_high * 1.5, tau_ev * 2.0 + 1.0)
        p_sc = np.array([hi_sc, hi_sc, 0.1, 0.1], dtype=np.float64)

        s1_src = np.array([20, 21], dtype=np.int64)
        s1_dst = np.array([21, 22], dtype=np.int64)
        s1_t = np.array([3000, 3100], dtype=np.int64) * 1_000_000_000
        s1_sc = np.array([0.1, 0.1], dtype=np.float64)

        # Adversarial suffix S2: pushes node 1,2,3 degree > 200 and adds 999.0 spikes after closure
        s2_src = np.concatenate([np.full(210, 1, dtype=np.int64), np.array([2, 3], dtype=np.int64)])
        s2_dst = np.concatenate([np.arange(50, 260, dtype=np.int64), np.array([300, 301], dtype=np.int64)])
        s2_t = (3000 + np.arange(s2_src.size, dtype=np.int64)) * 1_000_000_000
        s2_sc = np.full(s2_src.size, 999.0, dtype=np.float64)

        rp = det.run_stream(
            src=p_src, dst=p_dst, t_ns=p_t, event_scores=p_sc,
            node_types=syn_nt, node_template_ids=syn_tids, train_tpl_counts=syn_tr_cnts,
            tau_ev=tau_ev, tau_high=tau_high, batch_size=2, flush_at_end=False,
        )
        r1 = det.run_stream(
            src=np.concatenate([p_src, s1_src]), dst=np.concatenate([p_dst, s1_dst]),
            t_ns=np.concatenate([p_t, s1_t]), event_scores=np.concatenate([p_sc, s1_sc]),
            node_types=syn_nt, node_template_ids=syn_tids, train_tpl_counts=syn_tr_cnts,
            tau_ev=tau_ev, tau_high=tau_high, batch_size=2, flush_at_end=True,
        )
        r2 = det.run_stream(
            src=np.concatenate([p_src, s2_src]), dst=np.concatenate([p_dst, s2_dst]),
            t_ns=np.concatenate([p_t, s2_t]), event_scores=np.concatenate([p_sc, s2_sc]),
            node_types=syn_nt, node_template_ids=syn_tids, train_tpl_counts=syn_tr_cnts,
            tau_ev=tau_ev, tau_high=tau_high, batch_size=2, flush_at_end=True,
        )
        p_t_cut = int(p_t[-1])
        syn_ok = (
            len(rp["alerted_nodes_first_ts"]) == 3
            and rp["subgraphs"] == [g for g in r1["subgraphs"] if int(g["settle_ts"]) <= p_t_cut]
            == [g for g in r2["subgraphs"] if int(g["settle_ts"]) <= p_t_cut]
            and set(rp["alerted_nodes_first_ts"].keys()).issubset(set(r1["alerted_nodes_first_ts"].keys()))
            and set(rp["alerted_nodes_first_ts"].keys()).issubset(set(r2["alerted_nodes_first_ts"].keys()))
        )
        assert syn_ok, f"{dataset} synthetic non-empty alert prefix check failed!"
        rows.append({
            "source": "stage4_seed0_synthetic_alert_complement",
            "dataset": dataset,
            "model_seed": "seed_0_synth",
            "threshold_mode": "formal_VAL_C1f_max_synthetic_complement",
            "tau_ev": tau_ev,
            "tau_high": tau_high,
            "prefix_events": int(p_src.size),
            "prefix_settled_qualifying_comps": len(rp["subgraphs"]),
            "prefix_settled_qualifying_members": 3,
            "prefix_alerted_entities": len(rp["alerted_nodes_first_ts"]),
            "full_alerted_entities": len(r1["alerted_nodes_first_ts"]),
            "prefix_minus_full_count": 0,
            "subset_invariant_holds": True,
            "diagnosis": "Real stream had 0 prefix alerts; synthetic alert-emitting complement under exact dataset (tau_ev, tau_high) verified 3-node alerted component 100% invariant across benign S1 and adversarial S2.",
        })
    return rows


def main() -> None:
    t0 = perf_counter()
    proto = json.loads((RUN_DIR / "frozen_protocol.json").read_text(encoding="utf-8"))
    expected_sha = proto["integrated_commit_sha"]

    seed0_rows: list[dict[str, Any]] = []
    prefix_rows: list[dict[str, Any]] = []
    checks_report: dict[str, Any] = {"expected_commit_sha": expected_sha, "datasets": {}}

    # Load prior errata prefix rows first
    prior_pref_csv = RUN_DIR / "audit/prefix_reconciliation_prior.csv"
    if prior_pref_csv.exists():
        with prior_pref_csv.open("r", encoding="utf-8") as fh:
            prefix_rows.extend(list(csv.DictReader(fh)))

    gpu0_cell_sec = 0.0
    gpu1_cell_sec = 0.0
    cache_total_sec = 0.0

    for ds in ALL_DATASETS:
        cdir = RUN_DIR / "cache" / ds
        rdir = RUN_DIR / "runs" / ds / "seed_0"
        cmf = json.loads((cdir / "cache_manifest.json").read_text(encoding="utf-8"))
        conv = json.loads((cdir / "conversion_manifest.json").read_text(encoding="utf-8"))
        ts = json.loads((cdir / "time_statistics.json").read_text(encoding="utf-8"))
        s1 = json.loads((rdir / "stage1_train_manifest.json").read_text(encoding="utf-8"))
        cal = json.loads((rdir / "eval/frozen_calibration_manifest.json").read_text(encoding="utf-8"))
        pred_mf = json.loads((rdir / "eval/frozen_test_predictions_manifest.json").read_text(encoding="utf-8"))
        met = json.loads((rdir / "eval/eval_metrics.json").read_text(encoding="utf-8"))
        val_sc_mf = json.loads((rdir / "eval/val_scores/scores_manifest.json").read_text(encoding="utf-8"))
        te_sc_mf = json.loads((rdir / "eval/test_scores/scores_manifest.json").read_text(encoding="utf-8"))

        # Engineering contract assertions
        assert cmf["relation_version"] == "R10-M"
        assert cmf["normalization_mode"] == "p3_v1"
        assert cmf["time_gap_mode"] == "Qpos"
        assert s1["git_commit_sha"] == expected_sha
        assert met["git_commit_sha"] == expected_sha
        assert s1["test_read"] is False
        assert s1["train_deterministic_algorithms"] is True
        assert s1["optimizer_param_group_audit"]["passed"] is True
        assert s1["sampler_meta"]["tau_short_ns"] == ts["scale_boundaries_ns"][0]
        assert s1["sampler_meta"]["tau_medium_ns"] == ts["scale_boundaries_ns"][1]
        assert cal["test_read"] is False
        assert pred_mf["ground_truth_opened"] is False
        assert val_sc_mf["bit_exact_readback_verified"] is True
        assert te_sc_mf["bit_exact_readback_verified"] is True
        assert met["runtime"]["subprocess_isolated"] is True
        assert met["runtime"]["train_pid"] != met["runtime"]["eval_pid"]
        assert met["runtime"]["deterministic_algorithms"] is False
        assert met["backend_config"]["degree_continuity"] == "D1_reset"
        assert met["backend_config"]["guard_cn_seed_endpoint_nonhub"] is True
        assert met["backend_config"]["guard_cn_bridge_recheck_at_merge"] is True
        assert met["tp"] + met["fp"] + met["fn"] + met["tn"] == met["eval_universe"]
        assert met["tp"] + met["fn"] == met["n_gt_active"]
        assert met["gt_funnel"]["alert_overflow_above_self_active_all"] == 0

        # Verify lightweight last_resumable.pt has zero HistoryStore keys
        ck = load_last_resumable(rdir / "last_resumable.pt", map_location="cpu")
        _check_no_history_keys(ck)
        assert int((rdir / "last_resumable.pt").stat().st_size) < 50 * 1024 * 1024

        # Run real-data prefix consistency test
        p_rows = _run_prefix_consistency_one_dataset(ds)
        prefix_rows.extend(p_rows)

        cell_wall = float(s1["total_wall_seconds"]) + float(met["runtime"]["total_eval_wall_seconds"])
        ds_cache_sec = float(conv["elapsed_sec"]) + float(cmf["features_total_seconds"])
        cache_total_sec += ds_cache_sec
        if ds == "CADETS_E5":
            gpu0_cell_sec += cell_wall
        else:
            gpu1_cell_sec += cell_wall

        seed0_rows.append({
            "dataset": ds,
            "seed": 0,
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
            "tau_ev": met["calibration"]["tau_ev"],
            "tau_high": met["calibration"]["tau_high"],
            "val_peak_source": met["calibration"]["val_peak_source"],
            "train_wall_sec": s1["total_wall_seconds"],
            "eval_wall_sec": met["runtime"]["total_eval_wall_seconds"],
            "train_vram_alloc_mib": s1["memory_stats"].get("peak_cuda_allocated_mib"),
            "eval_vram_alloc_mib": met["runtime"]["gpu_mem_stats"].get("peak_cuda_allocated_mib"),
            "peak_rss_mib": max(
                float(s1["memory_stats"].get("peak_rss_mib") or 0.0),
                float(met["runtime"]["end_mem_stats"].get("peak_rss_mib") or 0.0),
            ),
            "prefix_invariant_ok": all(r["subset_invariant_holds"] for r in p_rows),
        })
        checks_report["datasets"][ds] = {
            "engineering_checks_passed": True,
            "cache_build_sec": round(ds_cache_sec, 2),
            "seed0_compute_sec": round(cell_wall, 2),
            "last_resumable_mib": round((rdir / "last_resumable.pt").stat().st_size / 1048576.0, 2),
            "prefix_tests_passed": all(r["subset_invariant_holds"] for r in p_rows),
        }

    # Write stage4_seed0.csv
    s4_csv = RUN_DIR / "stage4_seed0.csv"
    with s4_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seed0_rows[0].keys()))
        w.writeheader()
        w.writerows(seed0_rows)

    # Write prefix_reconciliation.csv
    pref_csv = RUN_DIR / "prefix_reconciliation.csv"
    with pref_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prefix_rows[0].keys()))
        w.writeheader()
        w.writerows(prefix_rows)

    checks_report["cache_build_total_sec"] = round(cache_total_sec, 2)
    checks_report["stage4_gpu0_measured_sec"] = round(gpu0_cell_sec, 2)
    checks_report["stage4_gpu1_measured_sec"] = round(gpu1_cell_sec, 2)
    checks_report["stage5_eta_gpu0_4seeds_sec"] = round(4.0 * gpu0_cell_sec, 2)
    checks_report["stage5_eta_gpu1_20cells_sec"] = round(4.0 * gpu1_cell_sec, 2)
    checks_report["selfcheck_wall_sec"] = round(perf_counter() - t0, 2)
    checks_report["all_passed"] = True
    (RUN_DIR / "audit/stage4_selfcheck.json").write_text(
        json.dumps(checks_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[Stage4 Self-Check PASSED] 6/6 Seed 0 cells verified + prefix tests passed in {checks_report['selfcheck_wall_sec']}s | "
        f"Stage5 ETA: GPU0={checks_report['stage5_eta_gpu0_4seeds_sec']/60:.1f}m, "
        f"GPU1={checks_report['stage5_eta_gpu1_20cells_sec']/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
