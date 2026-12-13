#!/usr/bin/env python3
"""Generate unified 4-system strictly label-free main comparison report & JSON:
  1. Native_ORTHRUS (VMO)
  2. VELOX
  3. MSTC-PIDS (Ours, frozen alpha=1.05 * val_max) + sensitivity row (val_top2 robust anchor)
  4. ProvFusion (strictly label-free §5.1.3 ADP: vote_count desc, max_view_norm_score desc)

Outputs:
  - /mnt/datadisk/yby/mstc/main_comparison/FINAL_UNIFIED_COMPARISON_REPORT.md
  - /mnt/datadisk/yby/mstc/main_comparison/final_unified_comparison.json
Zero Accuracy reported anywhere.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

OUT_DIR = Path("/mnt/datadisk/yby/mstc/main_comparison")
sys.path.insert(0, str(OUT_DIR))
import evaluate_baselines_unified as ebu

LOCAL_3SEED_JSON = OUT_DIR / "local_seeds" / "local_3seed_metrics.json"
FORENSICS_JSON = OUT_DIR / "local_seeds" / "mstc_3seed_gating_forensics.json"
TABLE2_BENCH_JSON = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_paper_dual_protocol_v1/table2_standardized_benchmark.json")
VELOX_EXPORTS = Path("/mnt/datadisk/yby/baselines/velox_artifacts/exports")
PROVFUSION_EXPORTS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/exports")
PROVFUSION_LOGS = Path("/mnt/datadisk/yby/baselines/provfusion_artifacts/logs")

METRIC_KEYS = ["tp", "fp", "prec", "rec", "f1", "mcc", "auroc", "auprc", "adp"]
RAW_TEST_EVENTS = {"THEIA_E3": 4977126, "THEIA_E5": 14605144}


def parse_rss_kb(rss_file: Path) -> float | None:
    if not rss_file.exists():
        return None
    txt = rss_file.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    return float(m.group(1)) if m else None


def parse_lp_timing(log_file: Path) -> dict[str, float]:
    if not log_file.exists():
        return {}
    txt = log_file.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(
        r"\[LP_TIMING\]\s+train_sec=([0-9.]+)\s+infer_test_sec=([0-9.]+)\s+infer_val_sec=([0-9.]+)",
        txt,
    )
    if not matches:
        return {}
    tr, it, iv = matches[-1]
    return {
        "lp_train_sec": float(tr),
        "lp_infer_test_sec": float(it),
        "lp_infer_val_sec": float(iv),
    }


def agg_stats(seed_rows: list[dict[str, Any]], keys: list[str] = METRIC_KEYS) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_rows if k in r and r[k] is not None]
        if not vals:
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return out


def pick_best_seed(seed_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not seed_rows:
        return None
    return max(
        seed_rows,
        key=lambda r: (
            float(r.get("mcc", -1.0)),
            float(r.get("f1", -1.0)),
            float(r.get("adp", -1.0)),
            -int(r.get("seed", 0)),
        ),
    )


def fmt_ms(agg: dict[str, Any], k: str, digits: int = 4) -> str:
    if k not in agg:
        return "—"
    m, s, n = agg[k]["mean"], agg[k]["std"], agg[k]["n"]
    return f"{m:.{digits}f}" if n <= 1 else f"{m:.{digits}f} ± {s:.{digits}f}"


def fmt_best(best: dict[str, Any] | None, k: str, digits: int = 4) -> str:
    if not best or k not in best or best[k] is None:
        return "—"
    v = float(best[k])
    return f"{int(round(v))}" if digits == 0 else f"{v:.{digits}f}"


def main() -> None:
    local_data = json.loads(LOCAL_3SEED_JSON.read_text(encoding="utf-8"))
    forensics_data = json.loads(FORENSICS_JSON.read_text(encoding="utf-8"))
    table2_bench = json.loads(TABLE2_BENCH_JSON.read_text(encoding="utf-8")) if TABLE2_BENCH_JSON.exists() else {}

    refs = {ds: ebu.load_reference_universe(ds) for ds in ("THEIA_E3", "THEIA_E5")}

    result: dict[str, Any] = {
        "protocol": {
            "datasets": {
                ds: {
                    "test_nodes": refs[ds]["num_test_nodes"],
                    "gt_in_test": refs[ds]["num_gt_in_test"],
                    "num_attacks": refs[ds]["num_attacks"],
                    "raw_test_events": RAW_TEST_EVENTS[ds],
                }
                for ds in ("THEIA_E3", "THEIA_E5")
            },
            "ground_truth": "Original ORTHRUS UUID ground truth (THEIA_E3: 118 across 2 attacks; THEIA_E5: 69 in TEST across 1 attack)",
            "adp_rule": "Strictly label-free trapezoid ADP with deterministic node_uuid tie-break (ZERO y_true peeking). ProvFusion follows §5.1.3 (vote_count desc, max_view_norm_score desc). MSTC-PIDS follows stratified (y_hat desc, asym_score desc).",
            "std_ddof": 1,
        },
        "datasets": {},
        "efficiency": {},
    }

    for ds in ("THEIA_E3", "THEIA_E5"):
        ds_methods: dict[str, Any] = {}

        # 1. Native_ORTHRUS (VMO)
        vmo_seeds = []
        for srec in local_data["methods"]["Native_ORTHRUS_VMO"][ds]["seeds"]:
            m = srec["metrics"]
            vmo_seeds.append({
                "seed": int(srec["seed"]),
                "tp": int(m["tp"]),
                "fp": int(m["fp"]),
                "prec": float(m["precision"]),
                "rec": float(m["recall"]),
                "f1": float(m["f1"]),
                "mcc": float(m["mcc"]),
                "auroc": float(m["auroc"]),
                "auprc": float(m["auprc"]),
                "adp": float(m["adp"]),
                "val_50_50_fp": int(m.get("val_50_50_fp", 0)),
                "intersection_nodes": refs[ds]["num_test_nodes"],
                "intersection_rate": 1.0,
                "efficiency": srec["efficiency"],
            })
        ds_methods["Native_ORTHRUS (VMO)"] = {
            "seeds": vmo_seeds,
            "aggregate": agg_stats(vmo_seeds),
            "best_seed": pick_best_seed(vmo_seeds),
        }

        # 2. VELOX
        velox_seeds = []
        for seed in (0, 1, 2):
            ep = VELOX_EXPORTS / f"{ds}_seed{seed}_export.npz"
            tp = VELOX_EXPORTS / f"{ds}_seed{seed}_timing.json"
            if not ep.exists():
                continue
            ev = ebu.evaluate_velox_export(refs[ds], ep, tp)
            rss_kb = parse_rss_kb(VELOX_EXPORTS / f"{ds}_seed{seed}_rss.txt")
            ev["seed"] = seed
            ev["peak_host_rss_gib"] = round(rss_kb / (1024 * 1024), 2) if rss_kb else None
            velox_seeds.append(ev)
        ds_methods["VELOX"] = {
            "seeds": velox_seeds,
            "aggregate": agg_stats(velox_seeds),
            "best_seed": pick_best_seed(velox_seeds),
        }

        # 3a. MSTC-PIDS (Ours, frozen alpha=1.05 * val_max)
        mstc_seeds = []
        for srec in local_data["methods"]["MSTC-PIDS"][ds]["seeds"]:
            m = srec["metrics"]
            mstc_seeds.append({
                "seed": int(srec["seed"]),
                "tp": int(m["tp"]),
                "fp": int(m["fp"]),
                "prec": float(m["precision"]),
                "rec": float(m["recall"]),
                "f1": float(m["f1"]),
                "mcc": float(m["mcc"]),
                "auroc": float(m["auroc"]),
                "auprc": float(m["auprc"]),
                "adp": float(m["adp"]),
                "val_50_50_fp": int(m.get("val_50_50_fp", 0)),
                "intersection_nodes": refs[ds]["num_test_nodes"],
                "intersection_rate": 1.0,
                "efficiency": srec["efficiency"],
            })
        ds_methods["MSTC-PIDS (Frozen α=1.05×val_max)"] = {
            "seeds": mstc_seeds,
            "aggregate": agg_stats(mstc_seeds),
            "best_seed": pick_best_seed(mstc_seeds),
        }

        # 3b. MSTC-PIDS (val_top2 robust anchor, alpha=1.05 * val_top2)
        top2_per_seed = forensics_data["datasets"][ds]["variants_summary"]["val_top2_1.05"]["per_seed"]
        mstc_top2_seeds = []
        for r_top2, r_froz in zip(top2_per_seed, mstc_seeds):
            mstc_top2_seeds.append({
                "seed": int(r_top2["seed"]),
                "tp": int(r_top2["tp"]),
                "fp": int(r_top2["fp"]),
                "prec": float(r_top2["precision"]),
                "rec": float(r_top2["recall"]),
                "f1": float(r_top2["f1"]),
                "mcc": float(r_top2["mcc"]),
                "auroc": float(r_froz["auroc"]),
                "auprc": float(r_froz["auprc"]),
                "adp": float(r_top2["adp"]),
                "val_50_50_fp": int(r_top2["val_50_50_fp"]),
                "intersection_nodes": refs[ds]["num_test_nodes"],
                "intersection_rate": 1.0,
            })
        ds_methods["MSTC-PIDS (val_top2 稳健锚定)"] = {
            "seeds": mstc_top2_seeds,
            "aggregate": agg_stats(mstc_top2_seeds),
            "best_seed": pick_best_seed(mstc_top2_seeds),
        }

        # 4. ProvFusion (Native FP32, strictly label-free §5.1.3 ADP)
        pf_seeds = []
        for seed in (0, 1, 2):
            ep = PROVFUSION_EXPORTS / f"{ds}_seed{seed}_export.npz"
            tp = PROVFUSION_EXPORTS / f"{ds}_seed{seed}_timing.json"
            if not ep.exists():
                continue
            ev = ebu.evaluate_provfusion_export(refs[ds], ep, tp)
            ev["seed"] = seed
            log_candidates = [
                PROVFUSION_LOGS / f"{ds}_seed{seed}.log",
                PROVFUSION_LOGS / f"{ds}_step3a_native_seed{seed}.log",
            ]
            lp_info = {}
            for lc in log_candidates:
                if lc.exists():
                    lp_info = parse_lp_timing(lc)
                    if lp_info:
                        break
            ev["lp_timing"] = lp_info
            rss_kb = parse_rss_kb(PROVFUSION_EXPORTS / f"{ds}_seed{seed}_rss.txt")
            ev["peak_host_rss_gib"] = round(rss_kb / (1024 * 1024), 2) if rss_kb else None
            pf_seeds.append(ev)
        ds_methods["ProvFusion"] = {
            "seeds": pf_seeds,
            "aggregate": agg_stats(pf_seeds),
            "best_seed": pick_best_seed(pf_seeds),
        }

        result["datasets"][ds] = ds_methods

        # Build single-RTX 4090 efficiency summary per dataset
        eff_rows = {}
        # VMO
        vmo_tr = [r["efficiency"]["train_wall_sec"] for r in vmo_seeds]
        vmo_inf = [r["efficiency"]["infer_sec"] for r in vmo_seeds]
        vmo_evs = [r["efficiency"]["infer_ev_s"] for r in vmo_seeds]
        vmo_vtr = [r["efficiency"]["peak_vram_train_alloc_mib"] for r in vmo_seeds]
        vmo_vinf = [r["efficiency"]["peak_vram_infer_alloc_mib"] for r in vmo_seeds]
        eff_rows["Native_ORTHRUS (VMO)"] = {
            "train_sec_mean": float(np.mean(vmo_tr)),
            "infer_sec_mean": float(np.mean(vmo_inf)),
            "infer_ev_s_mean": float(np.mean(vmo_evs)),
            "peak_vram_train_alloc_mib": float(np.max(vmo_vtr)),
            "peak_vram_infer_alloc_mib": float(np.max(vmo_vinf)),
            "note": "3-seed 均值（独立进程评测；Seed 0/1/2）",
        }
        # VELOX
        if velox_seeds:
            vx_tr = [r["timing"]["train_wall_sec"] for r in velox_seeds if r.get("timing")]
            vx_ic = [r["timing"]["infer_test_compute_sec"] for r in velox_seeds if r.get("timing")]
            vx_iw = [r["timing"]["infer_test_wall_sec"] for r in velox_seeds if r.get("timing")]
            vx_evc = [r["timing"]["infer_ev_s_compute"] for r in velox_seeds if r.get("timing")]
            vx_evw = [r["timing"]["infer_ev_s_wall"] for r in velox_seeds if r.get("timing")]
            vx_vtr = [r["timing"]["peak_train_gpu_alloc_mib"] for r in velox_seeds if r.get("timing")]
            vx_vinf = [r["timing"]["peak_infer_gpu_alloc_mib"] for r in velox_seeds if r.get("timing")]
            vx_rss = [r["peak_host_rss_gib"] for r in velox_seeds if r.get("peak_host_rss_gib") is not None]
            eff_rows["VELOX"] = {
                "train_sec_mean": float(np.mean(vx_tr)),
                "infer_compute_sec_mean": float(np.mean(vx_ic)),
                "infer_wall_sec_mean": float(np.mean(vx_iw)),
                "infer_ev_s_compute_mean": float(np.mean(vx_evc)),
                "infer_ev_s_wall_mean": float(np.mean(vx_evw)),
                "peak_vram_train_alloc_mib": float(np.max(vx_vtr)),
                "peak_vram_infer_alloc_mib": float(np.max(vx_vinf)),
                "peak_host_rss_gib_max": float(np.max(vx_rss)) if vx_rss else None,
                "note": "3-seed 均值（单卡独享；GPU 纯前向 compute / 含 CSV 落盘 wall）",
            }
        # MSTC-PIDS
        mstc_tr = [r["efficiency"]["train_wall_sec"] for r in mstc_seeds]
        iso_inf = None
        iso_evs = None
        iso_vinf = None
        if ds in table2_bench and "mstc_pids" in table2_bench[ds]:
            tb = table2_bench[ds]["mstc_pids"]
            iso_inf = tb.get("infer_sec") or tb.get("test_infer_sec")
            iso_evs = tb.get("infer_ev_s") or tb.get("throughput_ev_s")
            iso_vinf = tb.get("peak_vram_infer_alloc_mib") or tb.get("peak_vram_mib")
        mstc_s0_eff = mstc_seeds[0]["efficiency"]
        mstc_s12_inf = [r["efficiency"]["infer_sec"] for r in mstc_seeds[1:]]
        mstc_s12_evs = [r["efficiency"]["infer_ev_s"] for r in mstc_seeds[1:]]
        eff_rows["MSTC-PIDS (Ours)"] = {
            "train_sec_mean": float(np.mean(mstc_tr)),
            "infer_sec_s12_mean": float(np.mean(mstc_s12_inf)) if mstc_s12_inf else mstc_s0_eff["infer_sec"],
            "infer_ev_s_s12_mean": float(np.mean(mstc_s12_evs)) if mstc_s12_evs else mstc_s0_eff["infer_ev_s"],
            "infer_sec_iso_bench": iso_inf,
            "infer_ev_s_iso_bench": iso_evs,
            "peak_vram_train_alloc_mib": float(np.max([r["efficiency"]["peak_vram_train_alloc_mib"] for r in mstc_seeds])),
            "peak_vram_infer_alloc_mib_isolated": float(iso_vinf if iso_vinf is not None else mstc_s0_eff["peak_vram_infer_alloc_mib"]),
            "peak_vram_infer_alloc_mib_same_proc_s12": float(np.max([r["efficiency"]["peak_vram_infer_alloc_mib"] for r in mstc_seeds[1:]])) if len(mstc_seeds) > 1 else None,
            "note": "训练 3-seed 均值；推理显存按独立子进程口径（同进程 Seed1/2 叠加 +1132.8 MiB 见法医诊断）",
        }
        # ProvFusion
        if pf_seeds:
            # Exclude E3 seed0 CPU-contended run from clean uncontended mean, report both
            pf_mae = [r["timing"]["mae_train_sec"] for r in pf_seeds if r.get("timing")]
            pf_lptr = [r["lp_timing"]["lp_train_sec"] for r in pf_seeds if r.get("lp_timing")]
            pf_train_total = [
                r["timing"]["mae_train_sec"] + r["lp_timing"].get("lp_train_sec", 0.0)
                for r in pf_seeds if r.get("timing")
            ]
            pf_infer_total = [
                r["timing"]["embed_sec"]
                + r["lp_timing"].get("lp_infer_test_sec", 0.0)
                + r["timing"]["knn_sec"]
                + r["timing"]["agg_sec"]
                for r in pf_seeds if r.get("timing")
            ]
            pf_total = [r["timing"]["total_wall_sec"] for r in pf_seeds if r.get("timing")]
            pf_valloc = [r["timing"]["peak_vram_overall_alloc_mib"] for r in pf_seeds if r.get("timing")]
            pf_vresv = [r["timing"]["peak_vram_overall_resv_mib"] for r in pf_seeds if r.get("timing")]
            pf_dgl_edges = [r["timing"]["num_test_dgl_edges"] for r in pf_seeds if r.get("timing")]
            pf_evs_raw = [RAW_TEST_EVENTS[ds] / inf_s for inf_s in pf_infer_total if inf_s > 0]
            pf_evs_dgl = [ed / inf_s for ed, inf_s in zip(pf_dgl_edges, pf_infer_total) if inf_s > 0]
            pf_rss = [r["peak_host_rss_gib"] for r in pf_seeds if r.get("peak_host_rss_gib") is not None]
            eff_rows["ProvFusion"] = {
                "mae_train_sec_mean": float(np.mean(pf_mae)),
                "lp_train_sec_mean": float(np.mean(pf_lptr)) if pf_lptr else None,
                "train_sec_total_mean": float(np.mean(pf_train_total)),
                "infer_sec_mean": float(np.mean(pf_infer_total)),
                "total_wall_sec_mean": float(np.mean(pf_total)),
                "infer_ev_s_raw_mean": float(np.mean(pf_evs_raw)) if pf_evs_raw else None,
                "infer_ev_s_dgl_mean": float(np.mean(pf_evs_dgl)) if pf_evs_dgl else None,
                "peak_vram_overall_alloc_mib": float(np.max(pf_valloc)),
                "peak_vram_overall_resv_mib": float(np.max(pf_vresv)),
                "peak_host_rss_gib_max": float(np.max(pf_rss)) if pf_rss else None,
                "note": "3-seed 原生 FP32（未改 gatedge.py；推理耗时含 embed + EdgeMLP test infer + GPU kNN + scatter agg）",
            }
        result["efficiency"][ds] = eff_rows

    out_json = OUT_DIR / "final_unified_comparison.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render Markdown report
    md: list[str] = [
        "# 主对比实验 4 系统统一无标签窥探最终汇总报告",
        "",
        "- **统一测试集与原版 GT 口径**：",
        "  - `THEIA_E3`：`699,295` 个唯一 TEST 节点，`118` 个原版 ORTHRUS 恶意 UUID（2 个攻击），`4,977,126` 条测试事件。",
        "  - `THEIA_E5`：`747,452` 个唯一 TEST 节点，`69` 个 TEST 内原版 ORTHRUS 恶意 UUID（1 个攻击），`14,605,144` 条测试事件。",
        "- **严格零标签窥探 ADP 口径**：所有系统均使用确定性 `node_uuid` 平局打破，绝不使用 `y_true` 排序（已彻底摒弃 ProvFusion 原脚本含标签窥探的 `sort_with_preferred_index_np`）。ProvFusion 严格按论文 §5.1.3 规则排序（主序 `vote_count` 降序，次序 `max_view_norm_score` 降序）；MSTC-PIDS 按框架级分层规则排序（`y_hat` 降序，次序 `asym_score` 降序）。",
        "- **统计口径**：3-seed（Seed 0 / 1 / 2）均值 ± 样本标准差（`ddof=1`），并附最佳种子（按 `MCC` 择优）。全程**不输出 `Accuracy`**。",
        "",
    ]

    method_order = [
        "Native_ORTHRUS (VMO)",
        "VELOX",
        "MSTC-PIDS (Frozen α=1.05×val_max)",
        "MSTC-PIDS (val_top2 稳健锚定)",
        "ProvFusion",
    ]

    for ds in ("THEIA_E3", "THEIA_E5"):
        md.append(f"## 1. {ds} 主对比结果（3-Seed 均值 ± 标准差 & 最佳种子）")
        md.append("")
        md.append("| 方法 | 统计 | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP（无标签） |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname in method_order:
            mobj = result["datasets"][ds][mname]
            a = mobj["aggregate"]
            b = mobj["best_seed"]
            md.append(
                f"| **{mname}** | 3-seed Mean±Std | {fmt_ms(a,'tp',2)} | {fmt_ms(a,'fp',2)} | {fmt_ms(a,'prec')} | {fmt_ms(a,'rec')} "
                f"| {fmt_ms(a,'f1')} | {fmt_ms(a,'mcc')} | {fmt_ms(a,'auroc')} | {fmt_ms(a,'auprc')} | {fmt_ms(a,'adp')} |"
            )
            if b is not None:
                md.append(
                    f"| ↳ Best (Seed {b['seed']}) | Best Seed | {fmt_best(b,'tp',0)} | {fmt_best(b,'fp',0)} | {fmt_best(b,'prec')} | {fmt_best(b,'rec')} "
                    f"| {fmt_best(b,'f1')} | {fmt_best(b,'mcc')} | {fmt_best(b,'auroc')} | {fmt_best(b,'auprc')} | {fmt_best(b,'adp')} |"
                )
        md.append("")

        # Per-seed breakdown for VELOX & ProvFusion
        md.append(f"### {ds} 逐种子明细（VELOX & ProvFusion）")
        md.append("| 系统 | Seed | TEST UUID 交集率 | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP（无标签） |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sname in ("VELOX", "ProvFusion"):
            for r in result["datasets"][ds][sname]["seeds"]:
                inter_str = f"{r['intersection_nodes']:,}/{r['ref_nodes']:,} ({r['intersection_rate_vs_ref']*100:.2f}%)"
                md.append(
                    f"| {sname} | {r['seed']} | {inter_str} | {r['tp']} | {r['fp']} | {r['prec']:.4f} | {r['rec']:.4f} "
                    f"| {r['f1']:.4f} | {r['mcc']:.4f} | {r['auroc']:.4f} | {r['auprc']:.4f} | {r['adp']:.4f} |"
                )
        md.append("")

    # Efficiency table
    md.append("## 2. 同硬件单卡 RTX 4090（24 GB）效率与显存对比")
    md.append("")
    md.append("| 数据集 | 系统 | 平均训练耗时 (s) | 平均推理耗时 (s) | 推理吞吐 (ev/s) | 峰值训练显存 Alloc (MiB) | 峰值推理显存 Alloc (MiB) | 峰值总显存 Resv / 宿主 RSS | 口径说明 |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for ds in ("THEIA_E3", "THEIA_E5"):
        er = result["efficiency"][ds]
        # VMO
        e = er["Native_ORTHRUS (VMO)"]
        md.append(
            f"| {ds} | Native_ORTHRUS (VMO) | {e['train_sec_mean']:.1f} | {e['infer_sec_mean']:.1f} | {e['infer_ev_s_mean']:,.0f} "
            f"| {e['peak_vram_train_alloc_mib']:.1f} | {e['peak_vram_infer_alloc_mib']:.1f} | — | {e['note']} |"
        )
        # VELOX
        if "VELOX" in er:
            e = er["VELOX"]
            rss_s = f"Host RSS {e['peak_host_rss_gib_max']:.2f} GiB" if e.get("peak_host_rss_gib_max") else "—"
            md.append(
                f"| {ds} | VELOX | {e['train_sec_mean']:.1f} | {e['infer_compute_sec_mean']:.2f} (wall {e['infer_wall_sec_mean']:.1f}) "
                f"| {e['infer_ev_s_compute_mean']:,.0f} (wall {e['infer_ev_s_wall_mean']:,.0f}) "
                f"| {e['peak_vram_train_alloc_mib']:.1f} | {e['peak_vram_infer_alloc_mib']:.1f} | {rss_s} | {e['note']} |"
            )
        # MSTC-PIDS
        e = er["MSTC-PIDS (Ours)"]
        inf_disp = f"{e['infer_sec_iso_bench']:.1f} (S1/2: {e['infer_sec_s12_mean']:.1f})" if e.get("infer_sec_iso_bench") else f"{e['infer_sec_s12_mean']:.1f}"
        evs_disp = f"{e['infer_ev_s_iso_bench']:,.0f} (S1/2: {e['infer_ev_s_s12_mean']:,.0f})" if e.get("infer_ev_s_iso_bench") else f"{e['infer_ev_s_s12_mean']:,.0f}"
        md.append(
            f"| {ds} | MSTC-PIDS (Ours) | {e['train_sec_mean']:.1f} | {inf_disp} | {evs_disp} "
            f"| {e['peak_vram_train_alloc_mib']:.1f} | {e['peak_vram_infer_alloc_mib_isolated']:.1f} | — | {e['note']} |"
        )
        # ProvFusion
        if "ProvFusion" in er:
            e = er["ProvFusion"]
            rss_s = f"Resv {e['peak_vram_overall_resv_mib']:.0f} MiB"
            if e.get("peak_host_rss_gib_max"):
                rss_s += f" / RSS {e['peak_host_rss_gib_max']:.2f} GiB"
            evs_s = f"{e['infer_ev_s_raw_mean']:,.0f}" if e.get("infer_ev_s_raw_mean") else "—"
            md.append(
                f"| {ds} | ProvFusion (Native FP32) | {e['train_sec_total_mean']:.1f} (MAE {e['mae_train_sec_mean']:.1f}) "
                f"| {e['infer_sec_mean']:.1f} | {evs_s} "
                f"| {e['peak_vram_overall_alloc_mib']:.1f} (overall) | {e['peak_vram_overall_alloc_mib']:.1f} (overall) | {rss_s} | {e['note']} |"
            )
    md.append("")

    out_md = OUT_DIR / "FINAL_UNIFIED_COMPARISON_REPORT.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")


if __name__ == "__main__":
    main()
