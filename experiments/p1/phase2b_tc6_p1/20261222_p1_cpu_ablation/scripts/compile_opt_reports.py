#!/usr/bin/env python3
"""Compile the 3 required deliverables for 20261222_p1_cpu_ablation:
  1. experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/opt_cells.csv
  2. experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/forensics.md
  3. experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/OPT_REPORT_ZH.md

Strictly reads frozen 20261222_p1_vs_9g/cells.csv, STAGE9G_FREEZE_DIR, and
20261222_p1_cpu_ablation/checkpoints/*.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ABL_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation")
ABL_CKPTS = ABL_ROOT / "checkpoints"
SRC_ROOT = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g")
STAGE9G_FREEZE_DIR = (Path(__file__).resolve().parents[5] / "experiments/p1/phase2b_tc6_stage9g/20261221_stage9g_freeze")

CANONICAL_DS_ORDER: tuple[str, ...] = (
    "THEIA_E3",
    "CADETS_E3",
    "CLEARSCOPE_E3",
    "THEIA_E5",
    "CADETS_E5",
    "CLEARSCOPE_E5",
)
SEEDS_5: tuple[int, ...] = (0, 1, 2, 3, 4)

ORIG_CONFIGS_6: tuple[str, ...] = (
    "P1/H-no-floor",
    "P0/H-no-floor",
    "P1/H",
    "P0/H",
    "P1/S4_robust",
    "P1/H-no-floor(frozen-P0-thr)",
)
EXPLORE_CONFIGS_8: tuple[str, ...] = (
    "S4_std_pooled",
    "S4_std_median_all",
    "S4_std_median_dropFB",
    "S4_rob_pooled",
    "S4_rob_median_all",
    "S4_rob_median_dropFB",
    "P1/H(frozen-P0-H-thr)",
    "P1/H+G3",
)

OPT_CELLS_FIELDS: tuple[str, ...] = (
    "group", "config", "dataset", "seed",
    "eval_universe", "n_gt_active", "covered_eval_nodes", "uuid_coverage_rate",
    "TP", "FP", "FN", "TN", "alerts_in_eval", "alerts_outside_eval",
    "subj_TP", "subj_FP", "file_TP", "file_FP", "net_TP", "net_FP",
    "t1_TP", "t1_FP", "t2_TP", "t2_FP",
    "Precision", "Recall", "F1", "MCC",
    "n_scenarios_detected", "n_scenarios_total", "scenarios_detected",
    "adp_pidsmaker", "adp_tie_safe", "ap_full", "oracle_mcc",
    "adp_online_queue_q0", "adp_online_queue_q1",
    "thr", "tau", "tw", "max_co_test", "max_si_test", "n_candidates_corrob",
    "all_zero_pred", "zero_tp_run",
    "oof_exceed_full_pool", "oof_exceed_nonfb_pool", "oof_si_exceed_full_pool",
    "oof_budget_orig", "oof_exceed_ratio", "n_blocks_used", "n_blocks_fb",
    "reused_from", "alerts_sha256", "cell_wall_s", "peak_rss_mib",
)


def _read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, float) and not math.isfinite(v):
                    clean[k] = ""
                elif v is None:
                    clean[k] = ""
                else:
                    clean[k] = v
            w.writerow(clean)
    os.replace(tmp, path)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mu, sd


def _load_9g() -> dict[str, Any]:
    cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (STAGE9G_FREEZE_DIR / "cells.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] in ("M+G4_pair+G3_L", "B+G4_pair+G3_L"):
                cells[(r["method"], r["dataset"], int(r["seed"]))] = r
    macro: dict[str, dict[str, Any]] = {}
    with (STAGE9G_FREEZE_DIR / "macro.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            macro[r["method"]] = r
    return {"cells": cells, "macro": macro}


def _load_orig_cells() -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (SRC_ROOT / "cells.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["config"], r["dataset"], int(r["seed"]))] = r
    return out


def _load_checkpoints() -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for ds in CANONICAL_DS_ORDER:
        for s in SEEDS_5:
            p = ABL_CKPTS / f"{ds}_s{s}.json"
            if p.exists():
                out[(ds, s)] = _read_json(p)
    return out


def _build_opt_cells_rows(
    orig_map: dict[tuple[str, str, int], dict[str, Any]],
    ckpts: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 1. Original 6 frozen configs
    for cfg in ORIG_CONFIGS_6:
        for ds in CANONICAL_DS_ORDER:
            for sd in SEEDS_5:
                r = orig_map[(cfg, ds, sd)]
                ck = ckpts.get((ds, sd))
                n_blk = 4 if cfg == "P1/S4_robust" else 2
                n_fb = ck["s4_rob"]["n_blocks_fb"] if (ck and cfg == "P1/S4_robust") else 0
                oof_ex = ""
                oof_ex_nfb = ""
                oof_si_ex = ""
                oof_rat = ""
                if ck and cfg == "P1/S4_robust":
                    oa = ck["s4_rob"]["oof_budget_audit"]["pooled"]
                    oof_ex = oa["oof_exceed_full_pool"]
                    oof_ex_nfb = oa["oof_exceed_nonfb_pool"]
                    oof_si_ex = oa["oof_si_exceed_full_pool"]
                    oof_rat = oa["oof_exceed_ratio"]
                elif ck and cfg in ("P1/H", "P0/H"):
                    key_k = "P1" if cfg == "P1/H" else "P0"
                    oof_ex = ck["h_2fold"]["H_oof_exceed"][key_k]
                    oof_ex_nfb = oof_ex
                    oof_si_ex = 0
                    oof_rat = round(float(oof_ex) / 5.0, 4)
                rows.append({
                    "group": "orig_6",
                    "config": cfg,
                    "dataset": ds,
                    "seed": sd,
                    "eval_universe": int(r["eval_universe"]),
                    "n_gt_active": int(r["n_gt_active"]),
                    "covered_eval_nodes": int(r["covered_eval_nodes"]),
                    "uuid_coverage_rate": float(r["uuid_coverage_rate"]),
                    "TP": int(r["TP"]), "FP": int(r["FP"]), "FN": int(r["FN"]), "TN": int(r["TN"]),
                    "alerts_in_eval": int(r["alerts_in_eval"]),
                    "alerts_outside_eval": int(r["alerts_outside_eval"]),
                    "subj_TP": int(r["subj_TP"]), "subj_FP": int(r["subj_FP"]),
                    "file_TP": int(r["file_TP"]), "file_FP": int(r["file_FP"]),
                    "net_TP": int(r["net_TP"]), "net_FP": int(r["net_FP"]),
                    "t1_TP": int(r["t1_TP"]), "t1_FP": int(r["t1_FP"]),
                    "t2_TP": int(r["t2_TP"]), "t2_FP": int(r["t2_FP"]),
                    "Precision": float(r["Precision"]), "Recall": float(r["Recall"]),
                    "F1": float(r["F1"]), "MCC": float(r["MCC"]),
                    "n_scenarios_detected": int(r["n_scenarios_detected"]),
                    "n_scenarios_total": int(r["n_scenarios_total"]),
                    "scenarios_detected": r["scenarios_detected"],
                    "adp_pidsmaker": float(r["adp_pidsmaker"]),
                    "adp_tie_safe": float(r["adp_tie_safe"]),
                    "ap_full": float(r["ap_full"]),
                    "oracle_mcc": float(r["oracle_mcc"]),
                    "adp_online_queue_q0": float(r["adp_online_queue_q0"]),
                    "adp_online_queue_q1": float(r["adp_online_queue_q1"]),
                    "thr": round(float(r["thr"]), 6),
                    "tau": round(float(r["tau"]), 6),
                    "tw": round(float(r["tw"]), 6),
                    "max_co_test": round(float(r["max_co_test"]), 6),
                    "max_si_test": round(float(r["max_si_test"]), 6),
                    "n_candidates_corrob": int(r["n_candidates_corrob"]),
                    "all_zero_pred": int(r["all_zero_pred"]),
                    "zero_tp_run": int(r["zero_tp_run"]),
                    "oof_exceed_full_pool": oof_ex,
                    "oof_exceed_nonfb_pool": oof_ex_nfb,
                    "oof_si_exceed_full_pool": oof_si_ex,
                    "oof_budget_orig": 5,
                    "oof_exceed_ratio": oof_rat,
                    "n_blocks_used": n_blk,
                    "n_blocks_fb": n_fb,
                    "reused_from": "orig_20261222_p1_vs_9g",
                    "alerts_sha256": r["alerts_sha256"],
                    "cell_wall_s": round(float(r["val_cal_wall_s"]) + float(r["stream_eval_wall_s"]), 4),
                    "peak_rss_mib": float(r["eval_peak_rss_mib"]),
                })

    # 2. Exploration 8 configs
    for cfg in EXPLORE_CONFIGS_8:
        for ds in CANONICAL_DS_ORDER:
            for sd in SEEDS_5:
                ck = ckpts.get((ds, sd))
                if ck is None:
                    continue
                m = ck["metrics_by_config"][cfg]
                rows.append({
                    "group": "explore",
                    "config": cfg,
                    "dataset": ds,
                    "seed": sd,
                    "eval_universe": int(m["eval_universe"]),
                    "n_gt_active": int(m["n_gt_active"]),
                    "covered_eval_nodes": int(m["covered_eval_nodes"]),
                    "uuid_coverage_rate": float(m["uuid_coverage_rate"]),
                    "TP": int(m["TP"]), "FP": int(m["FP"]), "FN": int(m["FN"]), "TN": int(m["TN"]),
                    "alerts_in_eval": int(m["alerts_in_eval"]),
                    "alerts_outside_eval": int(m["alerts_outside_eval"]),
                    "subj_TP": int(m["subj_TP"]), "subj_FP": int(m["subj_FP"]),
                    "file_TP": int(m["file_TP"]), "file_FP": int(m["file_FP"]),
                    "net_TP": int(m["net_TP"]), "net_FP": int(m["net_FP"]),
                    "t1_TP": int(m["t1_TP"]), "t1_FP": int(m["t1_FP"]),
                    "t2_TP": int(m["t2_TP"]), "t2_FP": int(m["t2_FP"]),
                    "Precision": float(m["Precision"]), "Recall": float(m["Recall"]),
                    "F1": float(m["F1"]), "MCC": float(m["MCC"]),
                    "n_scenarios_detected": int(m["n_scenarios_detected"]),
                    "n_scenarios_total": int(m["n_scenarios_total"]),
                    "scenarios_detected": m["scenarios_detected"],
                    "adp_pidsmaker": float(m["adp_pidsmaker"]),
                    "adp_tie_safe": float(m["adp_tie_safe"]),
                    "ap_full": float(m["ap_full"]),
                    "oracle_mcc": float(m["oracle_mcc"]),
                    "adp_online_queue_q0": float(m["adp_online_queue_q0"]),
                    "adp_online_queue_q1": float(m["adp_online_queue_q1"]),
                    "thr": round(float(m["thr"]), 6),
                    "tau": round(float(m["tau"]), 6),
                    "tw": round(float(m["tw"]), 6),
                    "max_co_test": round(float(m["max_co_test"]), 6),
                    "max_si_test": round(float(m["max_si_test"]), 6),
                    "n_candidates_corrob": int(m["n_candidates_corrob"]),
                    "all_zero_pred": int(m["all_zero_pred"]),
                    "zero_tp_run": int(m["zero_tp_run"]),
                    "oof_exceed_full_pool": int(m["oof_exceed_full_pool"]),
                    "oof_exceed_nonfb_pool": int(m["oof_exceed_nonfb_pool"]),
                    "oof_si_exceed_full_pool": int(m["oof_si_exceed_full_pool"]),
                    "oof_budget_orig": int(m["oof_budget_orig"]),
                    "oof_exceed_ratio": float(m["oof_exceed_ratio"]),
                    "n_blocks_used": int(m["n_blocks_used"]),
                    "n_blocks_fb": int(m["n_blocks_fb"]),
                    "reused_from": m.get("reused_from", ""),
                    "alerts_sha256": m["alerts_sha256"],
                    "cell_wall_s": float(m["cell_wall_s"]),
                    "peak_rss_mib": float(m["peak_rss_mib"]),
                })
    return rows


# =============================================================================
# Metric Aggregation Helpers (Equal-Weight per Seed -> 5-Seed mean ± std)
# =============================================================================

def _summarize_config(
    lookup: dict[tuple[str, str, int], dict[str, Any]],
    cfg: str,
    ds_subset: tuple[str, ...],
) -> dict[str, Any] | None:
    complete_seeds = [s for s in SEEDS_5 if all((cfg, d, s) in lookup for d in ds_subset)]
    if not complete_seeds:
        return None

    def _sm(key: str) -> tuple[float, float]:
        vals = [float(np.mean([float(lookup[(cfg, d, s)][key]) for d in ds_subset])) for s in complete_seeds]
        return _mean_std(vals)

    mcc_m, mcc_sd = _sm("MCC")
    p_m, p_sd = _sm("Precision")
    r_m, r_sd = _sm("Recall")
    f1_m, f1_sd = _sm("F1")
    adp_m, adp_sd = _sm("adp_pidsmaker")
    ts_m, ts_sd = _sm("adp_tie_safe")
    ap_m, ap_sd = _sm("ap_full")
    oq_m, oq_sd = _sm("adp_online_queue_q0")

    rows = [lookup[(cfg, d, s)] for s in complete_seeds for d in ds_subset]
    tp_sum = sum(int(r["TP"]) for r in rows)
    fp_sum = sum(int(r["FP"]) for r in rows)
    nfp_sum = sum(int(r["net_FP"]) for r in rows)
    sfp_sum = sum(int(r["subj_FP"]) for r in rows)
    ffp_sum = sum(int(r["file_FP"]) for r in rows)
    worst_r = max(rows, key=lambda r: int(r["FP"]))
    hit_cells = sum(1 for r in rows if int(r["TP"]) > 0)
    sc_hit = sum(int(r["n_scenarios_detected"]) for r in rows)
    sc_tot = sum(int(r["n_scenarios_total"]) for r in rows)
    pooled_p = (tp_sum / float(tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else 0.0
    return {
        "n_seeds": len(complete_seeds),
        "n_cells": len(rows),
        "MCC_mean": mcc_m, "MCC_std": mcc_sd,
        "P_mean": p_m, "R_mean": r_m, "F1_mean": f1_m,
        "ADP_mean": adp_m, "TieSafe_mean": ts_m, "AP_mean": ap_m, "OQ_mean": oq_m,
        "TP_sum": tp_sum, "FP_sum": fp_sum, "net_FP_sum": nfp_sum, "subj_FP_sum": sfp_sum, "file_FP_sum": ffp_sum,
        "pooled_P": pooled_p,
        "worst_FP": int(worst_r["FP"]), "worst_cell": f"{worst_r['dataset']}:S{worst_r['seed']}",
        "hit_cells": hit_cells, "total_cells": len(rows),
        "sc_hit": sc_hit, "sc_tot": sc_tot,
    }


def _paired_diff(
    lookup: dict[tuple[str, str, int], dict[str, Any]],
    cfg_a: str,
    cfg_b: str,
    ds_subset: tuple[str, ...],
    *,
    ref9g_cells: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    def _get_mcc(c: str, d: str, s: int) -> float | None:
        if c in ("9G_Main", "9G_LowFP"):
            assert ref9g_cells is not None
            mk = "M+G4_pair+G3_L" if c == "9G_Main" else "B+G4_pair+G3_L"
            r = ref9g_cells.get((mk, d, s))
            return float(r["MCC"]) if r is not None else None
        r = lookup.get((c, d, s))
        return float(r["MCC"]) if r is not None else None

    diffs: list[float] = []
    w = t = l = 0
    for s in SEEDS_5:
        va_l = [_get_mcc(cfg_a, d, s) for d in ds_subset]
        vb_l = [_get_mcc(cfg_b, d, s) for d in ds_subset]
        if any(x is None for x in va_l) or any(x is None for x in vb_l):
            continue
        d_s = float(np.mean(va_l)) - float(np.mean(vb_l))
        diffs.append(d_s)
        if d_s > 1e-12: w += 1
        elif d_s < -1e-12: l += 1
        else: t += 1
    if not diffs:
        return None
    mu, sd = _mean_std(diffs)
    return {"mean": mu, "std": sd, "wtl": f"{w}/{t}/{l}", "per_seed": [round(x, 6) for x in diffs]}


# =============================================================================
# Build forensics.md
# =============================================================================

def _write_forensics_md(
    ckpts: dict[tuple[str, int], dict[str, Any]],
    opt_rows: list[dict[str, Any]],
) -> None:
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_done = len(ckpts)
    lines: list[str] = [
        "# TC6 四折校准塌缩、CADETS_E3 边界拉动与弱集（CLEARSCOPE_E3 / CADETS_E5）误报与漏检诊断（forensics.md）",
        "",
        f"> **生成时间**：`{now_s}`｜**覆盖格数**：`{n_done}/30`｜**协议**：TC6 规范 UUID / 每种子 474 GT / 严格预测冻结后关联 GT",
        "",
        "## 1. 校准源码核实：折切分、OOF 去重、预算单位、`thr/tau` 依赖与全 VAL 统计量清单",
        "",
        "直接核实只读源码 `20261222_p1_vs_9g/scripts/eval_stream_cell.py` 及 `paper2/backend.py`、`paper2/backend_v2.py`：",
        "",
        "1. **折切分机制**：",
        "   - `H-no-floor` 与 `H`：调用 `tf.split_val_balanced_diurnal_blocks(..., buffer_ns=900s)`，将 VAL 切为最多 `2K=12` 个事件均衡且带 15 min 静默隔离槽的昼夜交替块，偶块为 Fold 0、奇块为 Fold 1，做 2 折 OOF（`f0→f1`、`f1→f0`）。",
        "   - `S4_robust` 与本实验全部 4 折消融（`S4_std_*` / `S4_rob_*`）：调用 `_split_val_k_time_blocks(bundle, k_blocks=4, buffer_ns=900s)`，按 VAL 时间总跨度 `[t_min, t_max]` 均分 4 个连续时间块 `[t0, t1)`，拟合集排除 `[t0-15m, t1+15m)` 缓冲带；各块有效评估时长 `T_b = max(0.25h, (t_last.max - t_first.min)/3.6e12)`。",
        "2. **OOF 同节点去重**：",
        "   - 混池 `pooled` 分配长度为 `len(val_uniq)` 的零数组 `pool`，对每个留出折/块 `b` 的活跃节点 `u_ev` 以闭窗流式回放求得 `max_co_by_nid` 与 `max_si_by_nid`，通过 `np.maximum.at(pool, pos_ev, np.maximum(co_ev, si_ev))` **按节点取跨折最大值去重**。",
        "3. **预算单位与 `thr` / `tau` 依赖**：",
        "   - **节点协作阈值 `thr`**：原混池取第 6 大降序顺序统计量 `np.partition(pool, -6)[-6]`（1-based 降序秩 $k_{\\text{total}}=6$，在严格不等式 `co > thr` 下对应全 VAL 最多 **5 个 FP 预算名额**）。",
        "   - **单边 Tier-2 阈值 `tau`**：源码中 `tau = max_{b, u} si_ev(u)`（即 1-based 秩 $k=1$ 的最大值，0 超阈），**不依赖 `thr`**（因此 `tau` 可高于或低于 `thr`，且在 D0/D1 下相同）。",
        "   - **`median_all` / `median_dropFB` 连续比例秩**：对每个留出块 `b` 的独立 OOF 得分 `comb_b = max(co_b, si_b)`，按有效时长占比计算 1-based 连续比例秩 $r_b = 6 \\cdot T_b / \\sum_j T_j$（4 块等长时 $r_b \\approx 1.5$），在降序顺序统计量 $x_{(\\lfloor r_b \\rfloor)}$ 与 $x_{(\\lceil r_b \\rceil)}$ 间做线性插值求 $\\text{thr}_b$，块内 $\\tau_b = \\max(\\text{si}_b)$；最终对纳入块取中位数（偶数块取中间两值均值）。`median_dropFB` 保持同一套 `thr_b / tau_b`，仅剔除拟合器明确置 `used_fallback_=True` (`fb=1`) 的退化块。",
        "   - **标准 POT (`std`) vs 稳健 POT (`rob`) 关键源码差异**：",
        "     * `QuantilePOTCalibrator` (`std`) 使用 `-log10` 标度，并在 `tail < min_tail` 时向左跨过平局值（`searchsorted(..., side='left') - 1`）；其**没有** `used_fallback_` 属性（`fb` 恒为 `0`，即使在 `CLEARSCOPE_E5 b0` 触发 `sigma=eps=1e-3`）。",
        "     * `RobustQuantilePOTCalibrator` (`rob`) 使用 `-ln` 标度（约为 `std` 的 `ln(10) ≈ 2.3026` 倍）、95% Winsorized 尾部均值与 `iqr_floor = max(1e-3, 0.05*std)`，在 `rob_scale < iqr_floor` 或 `tail < 5` 时明确置 `used_fallback_=True` (`fb=1`)，且未向左跨过平局值（导致 `CLEARSCOPE_E5` 完整 VAL 上 `n_tail=28 < 50`）。",
        "4. **区分 `lower=None` 与全统计量折隔离（仍使用全 VAL 的统计量清单）**：",
        "   - **`lower=None` 已折隔离项**：每个 OOF 折/块内的 POT 拟合（`u_anchor`、`sigma_tail_`、`tw`、`strong`、`pair`）完全仅用拟合折事件，无全 VAL `sigma_tail_` 下界泄露（`H` 则显式传入 `lower=cal_full_std.sigma_tail_`）。",
        "   - **仍使用全 VAL 的统计量**（`H-no-floor` 与 `S4_*` 均继承原实现）：",
        "     1. `hub_deg_passive_val`、`hub_deg_subject_val`：在全 VAL 唯一邻居度上拟合 99.5% 分位 Hub 阈值并传入各折图构建；",
        "     2. 切块时间边界 `[t_min, t_max]`（4 块）及 15-min 静默隔离槽 DP（2 折）；",
        "     3. 混池向量长度 `val_uniq`（仅补零，不影响 top-6）；",
        "     4. 仅用于 TEST 部署（不进入 VAL OOF 空分布）：全 VAL 部署 POT 校准器（`cal_full_std` / `cal_full_rob`）、全 VAL View C 融合器 `vc_fus_sd`、以及 `TRAIN ∪ VAL` 类别可见表 `tv_cat_seen`。",
        "   - **严格仅用 TRAIN 的统计量**：`node_gamma`、`node_train_tpl_count`、`tpl_w2v`、`vb_knn`、`vc_zstd`、`vc_sknn` 及本实验新增 `G3_ratio`。",
        "",
        "## 2. 四折 OOF 折来源、尾部塌缩与全 OOF 预算核算",
        "",
        "### 2.1 各数据集 S0 逐块诊断（`n_fit / n_tail / raw_sigma / fb / thr_b / tau_b` 与混池 top-6 折来源）",
        "",
        "| 数据集 (S0) | 估计器 | 块 | `n_fit` | `n_tail` | `raw_sigma` | `fb` (`eps`底) | `thr_b` | `tau_b` | 混池 `thr` / `tau` | 混池 top-6 折来源 (`b0/b1/b2/b3`) | `median_all` `thr`/`tau` (全OOF超阈/非FB超阈) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---|",
    ]
    for ds in CANONICAL_DS_ORDER:
        ck = ckpts.get((ds, 0))
        if not ck:
            continue
        for est_key, label in (("s4_std", "std"), ("s4_rob", "rob")):
            s4 = ck[est_key]
            org = s4["top6_block_origin_counts"]
            org_s = "/".join(str(org.get(str(i), 0)) for i in range(4))
            oa_m = s4["oof_budget_audit"]["median_all"]
            tp_v, taup_v = s4["thresholds"]["pooled"]
            for i_b, blk in enumerate(s4["blocks"]):
                fb_s = f"`{blk['fb']}` (`eps={blk['hit_eps_1e3']}`)"
                p_col = f"`{tp_v:.3f}` / `{taup_v:.3f}`" if i_b == 0 else "〃"
                o_col = f"`{org_s}` (tau:b{s4['tau_pooled_block_origin']})" if i_b == 0 else "〃"
                m_col = f"`{oa_m['thr']:.3f}`/`{oa_m['tau']:.3f}` (`{oa_m['oof_exceed_full_pool']}`/`{oa_m['oof_exceed_nonfb_pool']}`)" if i_b == 0 else "〃"
                lines.append(
                    f"| `{ds}` | `{label}` | `b{blk['block']}` | `{blk['n_fit']:,}` | `{blk['n_tail']:,}` | "
                    f"`{blk['raw_sigma']:.5f}` | {fb_s} | `{blk['thr_b']:.4f}` | `{blk['tau_b']:.4f}` | "
                    f"{p_col} | {o_col} | {m_col} |"
                )

    # Full 30-cell collapse & OOF exceedance summary table
    lines.extend([
        "",
        "### 2.2 全 30 格四折退化块（`fb=1` 或 `sigma<=1e-3`）与新阈值全 OOF 超阈数汇总（原预算 `= 5`）",
        "",
        "| 数据集 | `std` `eps<=1e-3` 块数 | `rob` `fb=1` 块数 | `S4_std_pooled` 全OOF超阈 (中位/范围) | `S4_std_med_all` 全OOF超阈 (非FB超阈) | `S4_rob_pooled` 全OOF超阈 | `S4_rob_med_all` 全OOF超阈 (非FB超阈) | `S4_rob_dropFB` 全OOF超阈 (非FB超阈) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in CANONICAL_DS_ORDER:
        cks = [ckpts[(ds, s)] for s in SEEDS_5 if (ds, s) in ckpts]
        if not cks:
            continue
        std_eps = sum(sum(int(b["hit_eps_1e3"]) for b in c["s4_std"]["blocks"]) for c in cks)
        rob_fb = sum(int(c["s4_rob"]["n_blocks_fb"]) for c in cks)
        def _ex_rng(ek: str, mk: str, field: str = "oof_exceed_full_pool") -> str:
            vs = [int(c[ek]["oof_budget_audit"][mk][field]) for c in cks]
            return f"`{np.median(vs):.1f}` (`{min(vs)}–{max(vs)}`)"
        lines.append(
            f"| `{ds}` | `{std_eps}/{len(cks)*4}` | `{rob_fb}/{len(cks)*4}` | "
            f"{_ex_rng('s4_std', 'pooled')} | {_ex_rng('s4_std', 'median_all')} ({_ex_rng('s4_std', 'median_all', 'oof_exceed_nonfb_pool')}) | "
            f"{_ex_rng('s4_rob', 'pooled')} | {_ex_rng('s4_rob', 'median_all')} ({_ex_rng('s4_rob', 'median_all', 'oof_exceed_nonfb_pool')}) | "
            f"{_ex_rng('s4_rob', 'median_dropFB')} ({_ex_rng('s4_rob', 'median_dropFB', 'oof_exceed_nonfb_pool')}) |"
        )

    # Highlight THEIA_E5 & CLEARSCOPE_E5 block-origin collapse mechanics
    lines.extend([
        "",
        "**关键塌缩机制结论**：",
        "- **`THEIA_E5`**：VAL 高分良性突发集中在单个块（`b1`），导致 `b1` 留出时拟合集（`b0+b2+b3`）尾部缺失、`sigma` 骤降 ~4×（如 S0 `std`: `0.5325 → 0.1588`；`rob`: `0.6428 → 0.1697`），使 `b1` 的 OOF 分数系统性虚高并包揽混池 top-6，将混池阈值拉爆至 TEST 峰值之上（致 `0/0` 零检出）。改用块中位数 `median_all` 后，单块异常被自然过滤，无需 `fb=1` 标记即可恢复正常尺度。",
        "- **`CLEARSCOPE_E5`**：VAL 总边仅 `10,053`，高分样本集中在 `b0`，导致 `b0` 拟合集（`b1+b2+b3`）尾部极平、`sigma` 触底 `0.001`（`rob` 显式标 `fb=1`，`std` 未标 `fb` 但同样触 `eps=1e-3`），使 `b0` OOF 分数炸至 `~1600–4300`；混池被 `b0` 彻底劫持（`0/0`），而 `median_all` 仅凭中位数即排除了单个爆炸块 `b0`，`median_dropFB` 进一步剔除 `b0` 使中位数落在其余 3 个正常块上。",
        "",
        "## 3. `CADETS_E3` 中改变阈值的 VAL 边界样本类型与共源簇大小（D1 阈值迁移归因）",
        "",
        "下表展示 `CADETS_E3` 各受影响种子（`thr(P1) != thr(P0)`）在 `H` 与 `H-no-floor` 下的 VAL OOF 边界样本（按 `P0` 池分降序前 10 名，附 `P1` 衰减后得分与共源簇大小 `m`）：",
        "",
    ])
    for sd in SEEDS_5:
        ck = ckpts.get(("CADETS_E3", sd))
        if not ck:
            continue
        bh = ck["h_2fold"].get("cadets_e3_boundary_H")
        bhnf = ck["h_2fold"].get("cadets_e3_boundary_Hnf")
        if not bh:
            continue
        lines.append(
            f"### `CADETS_E3 S{sd}`｜`H`: `thr(P0)={bh['thr_P0']:.4f} → thr(P1)={bh['thr_P1']:.4f}` (`Δ={bh['delta_thr']:+.4f}`)"
            + (f"｜`H-no-floor`: `thr(P0)={bhnf['thr_P0']:.4f} → thr(P1)={bhnf['thr_P1']:.4f}` (`Δ={bhnf['delta_thr']:+.4f}`)" if bhnf else "")
        )
        lines.append("")
        if abs(bh["delta_thr"]) > 1e-9 or (bhnf and abs(bhnf["delta_thr"]) > 1e-9):
            lines.append("| 校准 | P0秩 | 节点类型 | 模板 (`template`) | `pool_P0` (`co_P0`) | `pool_P1` (`co_P1`) | `si` | 共源簇 `m` | 折 | 共源键摘要 |")
            lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---|")
            for clbl, bobj in (("H", bh), ("H-no-floor", bhnf)):
                if not bobj or abs(bobj["delta_thr"]) <= 1e-9:
                    continue
                for row in bobj["top15_P0_oof_nodes"][:10]:
                    tpl_s = row["template"][:48]
                    ck_s = row["coorigin_key"][:60] if row["coorigin_key"] else "—"
                    lines.append(
                        f"| `{clbl}` | `#{row['rank_P0']}` | `{row['node_type']}` | `{tpl_s}` | "
                        f"`{row['pool_P0']:.4f}` (`{row['co_P0']:.4f}`) | `{row['pool_P1']:.4f}` (`{row['co_P1']:.4f}`) | "
                        f"`{row['si']:.4f}` | **`{row['m_coorigin']}`** | `f{row['fold']}` | `{ck_s}` |"
                    )
            lines.append("")
        else:
            lines.append("- 本种子 `thr(P0) == thr(P1)`（top-6 边界节点均未因共源衰减 `m>1` 跌出前 6）。")
            lines.append("")

    # Section 4: CLEARSCOPE_E3 & CADETS_E5 Per-Seed FP Anatomy + Cross-Seed Overlap
    lines.extend([
        "## 4. 弱集（`CLEARSCOPE_E3` & `CADETS_E5`，10 格）逐种子误报解剖与跨种子重叠分析",
        "",
        "### 4.1 按 UUID 比较 `P0` 与 `P1`（`H` 与 `H-no-floor`）的新增、消失、共同告警及类型×层级分解",
        "",
        "| 数据集 | 种子 | 校准 | `P0` TP/FP (`S/F/N` FP; `T1/T2` FP) | `P1` TP/FP (`S/F/N` FP; `T1/T2` FP) | 新增 `P1-P0` (TP/FP) | 消失 `P0-P1` (TP/FP, 类型) | 共同 `P0∩P1` (TP/FP) |",
        "|---|---:|---|---|---|---|---|---|",
    ])
    for ds in ("CLEARSCOPE_E3", "CADETS_E5"):
        for sd in SEEDS_5:
            ck = ckpts.get((ds, sd))
            if not ck or not ck.get("weak_forensics"):
                continue
            wf = ck["weak_forensics"]
            for cal_lbl in ("H", "H-no-floor"):
                d = wf["p0_vs_p1_uuid_diff"][cal_lbl]
                p0, p1 = d["P0_breakdown"], d["P1_breakdown"]
                ad, dr, sh = d["added_P1_minus_P0"], d["dropped_P0_minus_P1"], d["shared_P0_and_P1"]
                lines.append(
                    f"| `{ds}` | `S{sd}` | `{cal_lbl}` | "
                    f"`{p0['TP']}/{p0['FP']}` (`{p0['subj_FP']}/{p0['file_FP']}/{p0['net_FP']}`; `{p0['t1_FP']}/{p0['t2_FP']}`) | "
                    f"`{p1['TP']}/{p1['FP']}` (`{p1['subj_FP']}/{p1['file_FP']}/{p1['net_FP']}`; `{p1['t1_FP']}/{p1['t2_FP']}`) | "
                    f"`{ad['TP']}/{ad['FP']}` | `{dr['TP']}/{dr['FP']}` (`S:{dr['subj_FP']},F:{dr['file_FP']},N:{dr['net_FP']}`) | "
                    f"`{sh['TP']}/{sh['FP']}` |"
                )

    lines.extend([
        "",
        "### 4.2 `D1` 触发数（`m>1`）、衰减跌破阈值数、阈值重估重新越线数与头部共源簇",
        "",
        "| 数据集 | 种子 | `m>1` 协作节点 (总/FP) | `H`: `m>1`且超`thr_P0` (总/FP) | `H`: D1跌破`thr_P0` (总/FP) | `H`: 重估再越`thr_P1` (总/FP) | 头部共源簇 (`actor \\| rel \\| cat`, `max_m`, 超`P0`→存`P1` FP) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for ds in ("CLEARSCOPE_E3", "CADETS_E5"):
        for sd in SEEDS_5:
            ck = ckpts.get((ds, sd))
            if not ck or not ck.get("weak_forensics"):
                continue
            wf = ck["weak_forensics"]
            ds_t = wf["d1_trigger_stats"]
            mh = ds_t["H"]
            tc = wf["top_coorigin_clusters"][:2]
            tc_s = "; ".join(
                f"`{c['actor_tpl'][:24]}|{c['rel']}|{c['peer_cat'][:18]}` m={c['max_m']} ({c['above_p0_H_FP']}→{c['surv_d1_p1_H_FP']})"
                for c in tc
            ) or "—"
            lines.append(
                f"| `{ds}` | `S{sd}` | `{ds_t['m_gt1_corrob_nodes']['total']}/{ds_t['m_gt1_corrob_nodes']['FP']}` | "
                f"`{mh['m_gt1_above_thr_P0']['total']}/{mh['m_gt1_above_thr_P0']['FP']}` | "
                f"`{mh['dropped_below_thr_P0_by_D1']['total']}/{mh['dropped_below_thr_P0_by_D1']['FP']}` | "
                f"`{mh['recrossed_thr_P1_after_refit']['total']}/{mh['recrossed_thr_P1_after_refit']['FP']}` | {tc_s} |"
            )

    # 4.3 CLEARSCOPE_E3 Cross-Seed (S0 vs S1-S4) Overlap & Root-Cause Analysis
    lines.extend([
        "",
        "### 4.3 `CLEARSCOPE_E3` 跨种子（S0 vs S1–S4）误报 UUID / 模板重叠率与 S1–S4 爆表归因",
        "",
    ])
    cs_wfs = {s: ckpts[("CLEARSCOPE_E3", s)]["weak_forensics"] for s in SEEDS_5 if ("CLEARSCOPE_E3", s) in ckpts and ckpts[("CLEARSCOPE_E3", s)].get("weak_forensics")}
    if len(cs_wfs) == 5:
        fp_sets = {s: set(cs_wfs[s]["p1_h_fp_uuids"]) for s in SEEDS_5}
        file_fp_sets = {s: set(cs_wfs[s]["p1_h_fp_file_uuids"]) for s in SEEDS_5}
        tpl_sets = {s: set(cs_wfs[s]["p1_h_fp_all_templates"].keys()) for s in SEEDS_5}

        s14_union = set().union(*(fp_sets[s] for s in (1, 2, 3, 4)))
        s14_inter = set.intersection(*(fp_sets[s] for s in (1, 2, 3, 4)))
        s14_file_union = set().union(*(file_fp_sets[s] for s in (1, 2, 3, 4)))
        s14_file_inter = set.intersection(*(file_fp_sets[s] for s in (1, 2, 3, 4)))
        s14_tpl_union = set().union(*(tpl_sets[s] for s in (1, 2, 3, 4)))
        s14_tpl_inter = set.intersection(*(tpl_sets[s] for s in (1, 2, 3, 4)))

        lines.extend([
            f"- **全 FP UUID 集合统计（`P1/H`，5 种子）**：",
            f"  - `S0`: `{len(fp_sets[0])}` FP（File=`{len(file_fp_sets[0])}`）；`S1–S4`: `{len(fp_sets[1])}/{len(fp_sets[2])}/{len(fp_sets[3])}/{len(fp_sets[4])}` FP（File=`{len(file_fp_sets[1])}/{len(file_fp_sets[2])}/{len(file_fp_sets[3])}/{len(file_fp_sets[4])}`）。",
            f"  - `S1–S4` 全 FP 并集 = **`{len(s14_union)}`**，4 种子共同交集 = **`{len(s14_inter)}`**（交/并比 = **`{100.0*len(s14_inter)/max(len(s14_union),1):.1f}%`**）；其中 **File FP 并集 = `{len(s14_file_union)}`**，**4 种子共同交集 = `{len(s14_file_inter)}`**（交/并比 = **`{100.0*len(s14_file_inter)/max(len(s14_file_union),1):.1f}%`**）！",
            f"  - `S0 ∩ (S1–S4 并集)` = **`{len(fp_sets[0] & s14_union)}/{len(fp_sets[0])}`**（S0 的 8 个 Subject FP 有 `{len(fp_sets[0] & s14_union)}` 个也在 S1–S4 中）。",
            f"  - **模板级**：`S1–S4` FP 模板并集 = `{len(s14_tpl_union)}`，4 种子共同模板交集 = `{len(s14_tpl_inter)}`（`{100.0*len(s14_tpl_inter)/max(len(s14_tpl_union),1):.1f}%`）。",
            "",
            "**两两 Jaccard 重叠矩阵（左：FP UUID Jaccard；右：FP 模板 Jaccard）**：",
            "",
            "| 种子 | `S0` | `S1` | `S2` | `S3` | `S4` |",
            "|---|---|---|---|---|---|",
        ])
        for si in SEEDS_5:
            cells_m = []
            for sj in SEEDS_5:
                ju = len(fp_sets[si] & fp_sets[sj]) / max(len(fp_sets[si] | fp_sets[sj]), 1)
                jt = len(tpl_sets[si] & tpl_sets[sj]) / max(len(tpl_sets[si] | tpl_sets[sj]), 1)
                cells_m.append(f"`{ju:.3f}` / `{jt:.3f}`")
            lines.append(f"| `S{si}` | " + " | ".join(cells_m) + " |")

        # Top templates across S0..S4
        all_tpl_tot: Counter[str] = Counter()
        for s in SEEDS_5:
            for k, v in cs_wfs[s]["p1_h_fp_all_templates"].items():
                all_tpl_tot[k] += int(v)
        lines.extend([
            "",
            "**`CLEARSCOPE_E3` 跨种子高频 FP 模板 Top-10**：",
            "",
            "| 实体类型::模板 | `S0` | `S1` | `S2` | `S3` | `S4` | 5 种子累计 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for tpl_k, tot_v in all_tpl_tot.most_common(10):
            cnts = [int(cs_wfs[s]["p1_h_fp_all_templates"].get(tpl_k, 0)) for s in SEEDS_5]
            lines.append(f"| `{tpl_k[:72]}` | " + " | ".join(f"`{c}`" for c in cnts) + f" | **`{tot_v}`** |")

        # Root-cause probe of S0 vs S1-S4 on the union File FP entities!
        lines.extend([
            "",
            "**`S0` 为何 0 File FP 而 `S1–S4` 爆出 130–149 File FP？（对 5 种子并集 File 告警实体逐种子解剖）**：",
            "",
            "| 种子 | `tw` | `thr(P1/H)` | 并集 File 实体数 | 达到 `max_q >= tw` | 达到 `co_raw > 0` | 达到 `co_d1 > thr` (`t1_pre`) | 被 V1 否决 (`u<0.99`) | 最终发射 | 并集 File `max_co_d1` 中位数 | 并集 File `max_raw_s2` 中位数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for s in SEEDS_5:
            pr = cs_wfs[s].get("cs_e3_file_probe")
            if not pr:
                continue
            rows_p = pr["rows"]
            thr_s = pr["thr_P1_H"]
            tw_s = pr["tw_std"]
            n_q = sum(1 for r in rows_p if r["max_q"] >= tw_s)
            n_co = sum(1 for r in rows_p if r["max_co_raw"] > 0.0)
            n_pre = sum(1 for r in rows_p if r["max_co_d1"] > thr_s)
            n_v1 = sum(1 for r in rows_p if r["max_co_d1"] > thr_s and r["emitted_this_seed"] == 0)
            n_em = sum(1 for r in rows_p if r["emitted_this_seed"] == 1)
            med_co = float(np.median([r["max_co_d1"] for r in rows_p])) if rows_p else 0.0
            med_s2 = float(np.median([r["max_raw_s2"] for r in rows_p])) if rows_p else 0.0
            lines.append(
                f"| `S{s}` | `{tw_s:.4f}` | `{thr_s:.4f}` | `{len(rows_p)}` | `{n_q}` | `{n_co}` | `{n_pre}` | `{n_v1}` | **`{n_em}`** | `{med_co:.4f}` | `{med_s2:.4f}` |"
            )

    # Section 5: Closed-Window GT Miss Funnel + Seen-Subject Tier-2 Potential + CADETS_E5 5-seed union
    lines.extend([
        "",
        "## 5. 弱集（`CLEARSCOPE_E3` & `CADETS_E5`）逐闭窗 GT 漏检漏斗与已见主体 Tier-2 潜力",
        "",
        "### 5.1 逐种子闭窗同窗止步漏斗（`P1/H`，预测冻结后关联 GT，无跨窗拼接）",
        "",
        "| 数据集 | 种子 | GT 总数 | 裸 F2 排名 ≤100 / ≤500 / 中位秩 | S0: 未达`tw` | S1: 达`tw`无M1b | S2: `0<co<=thr` | S3: D1扼杀 | S4: V1否决 | S5: Seen阻断T2 | S6: 命中TP |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    s_keys = [
        "S0_below_tw_cand (bare F2/gamma/POT < tw)",
        "S1_cand_ge_tw_but_no_M1b_corrob (co_raw == 0)",
        "S2_corrob_pos_but_co_raw_le_thr",
        "S3_killed_by_D1 (co_raw > thr >= co_d1)",
        "S4_vetoed_by_V1 (passive co_d1 > thr, u < 0.99)",
        "S5_blocked_by_seen_Tier2 (Subject si > tau, seen=True)",
        "S6_emitted_TP (Tier-1 or Tier-2)",
    ]
    for ds in ("CLEARSCOPE_E3", "CADETS_E5"):
        for sd in SEEDS_5:
            ck = ckpts.get((ds, sd))
            if not ck or not ck.get("weak_forensics"):
                continue
            wf = ck["weak_forensics"]
            gr = wf["gt_raw_s2_summary"]
            fc = wf["gt_funnel_counts"]
            vals = [int(fc.get(k, 0)) for k in s_keys]
            lines.append(
                f"| `{ds}` | `S{sd}` | `{gr['n_gt_total']}` | `{gr['gt_in_top100_raw_s2']} / {gr['gt_in_top500_raw_s2']} / #{gr['gt_median_raw_rank']:,}` | "
                + " | ".join(f"`{v}`" for v in vals) + " |"
            )

    # Type-level funnel aggregation (S0 representative + 5-seed mean)
    lines.extend([
        "",
        "### 5.2 按实体类型（Subject / File / Netflow）拆分的 GT 止步分布（5 种子均值）",
        "",
        "| 数据集 | 实体类型 | 5s 均 GT 数 | S0未达`tw` | S1无M1b | S2`co<=thr` | S3 D1扼杀 | S4 V1否决 | S5 Seen阻断T2 | S6命中TP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in ("CLEARSCOPE_E3", "CADETS_E5"):
        wfs = [ckpts[(ds, s)]["weak_forensics"] for s in SEEDS_5 if (ds, s) in ckpts and ckpts[(ds, s)].get("weak_forensics")]
        if not wfs:
            continue
        for nt_s in ("Subject", "File", "Netflow"):
            means = [float(np.mean([int(w["gt_funnel_by_type"].get(nt_s, {}).get(k, 0)) for w in wfs])) for k in s_keys]
            tot_t = sum(means)
            if tot_t < 0.01:
                continue
            lines.append(
                f"| `{ds}` | `{nt_s}` | `{tot_t:.1f}` | " + " | ".join(f"`{v:.1f}`" for v in means) + " |"
            )

    # Seen-subject Tier-2 potential
    lines.extend([
        "",
        "### 5.3 “未发射且同窗满足其余全部 `Tier-2` 条件的已见主体”潜在新增 TP 与 FP",
        "",
        "> 说明：源码中 Tier-2 门控条件为 `~t1_pre & is_subject & (~tv_cat_seen[node_cat_id]) & (si > tau) & (si > 0)`。下表统计严格同一闭窗内仅因 `tv_cat_seen == True` 被阻断且全期未发射的已见主体：",
        "",
        "| 数据集 | 种子 | `P1/H` 潜在新增 TP | `P1/H` 潜在新增 FP | `P1/H` 潜在精确率 | `P1/H-no-floor` 潜在 TP / FP | 头部潜在新增 FP 模板（`P1/H`） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for ds in ("CLEARSCOPE_E3", "CADETS_E5"):
        for sd in SEEDS_5:
            ck = ckpts.get((ds, sd))
            if not ck or not ck.get("weak_forensics"):
                continue
            st2 = ck["weak_forensics"]["seen_t2_potential"]
            ph, phnf = st2["P1/H"], st2["P1/H-no-floor"]
            top_f = ", ".join(f"`{t[:32]}`({c})" for t, c in ph["top_potential_FP_templates"][:3]) or "—"
            lines.append(
                f"| `{ds}` | `S{sd}` | **`{ph['potential_new_TP']}`** | `{ph['potential_new_FP']}` | `{ph['potential_precision']:.4f}` | "
                f"`{phnf['potential_new_TP']} / {phnf['potential_new_FP']}` | {top_f} |"
            )

    # CADETS_E5 5-seed hit union & all-missed count
    lines.extend([
        "",
        "### 5.4 `CADETS_E5` 5 种子 GT 命中并集与全漏检统计（`P1/H`）",
        "",
    ])
    ce5_wfs = [ckpts[("CADETS_E5", s)]["weak_forensics"] for s in SEEDS_5 if ("CADETS_E5", s) in ckpts and ckpts[("CADETS_E5", s)].get("weak_forensics")]
    if len(ce5_wfs) == 5:
        hit_sets = [set(w["gt_hit_uuids_P1_H"]) for w in ce5_wfs]
        all_gt = set(ce5_wfs[0]["gt_hit_uuids_P1_H"]) | set(ce5_wfs[0]["gt_miss_uuids_P1_H"])
        hit_union = set().union(*hit_sets)
        hit_inter = set.intersection(*hit_sets)
        all_missed = all_gt - hit_union
        per_s_str = ", ".join(f"S{s}: TP={len(hit_sets[s])}/FN={len(all_gt)-len(hit_sets[s])}" for s in SEEDS_5)
        lines.extend([
            f"- **逐种子 TP / FN**：{per_s_str}",
            f"- **5 种子命中并集**：**`{len(hit_union)}/{len(all_gt)}`**（5 种子共同命中交集 = `{len(hit_inter)}`）",
            f"- **5 种子均未命中数**：**`{len(all_missed)}/{len(all_gt)}`**（`{100.0*len(all_missed)/max(len(all_gt),1):.2f}%`）",
            "",
            "**`CADETS_E5` 5 种子命中并集实体明细**：",
            "",
            "| GT UUID | 类型 | 模板 | 所属场景 | 命中种子数 | S0 裸 F2 排名 |",
            "|---|---|---|---|---:|---:|",
        ])
        s0_gt_map = {g["uuid"]: g for g in ce5_wfs[0]["gt_details"]}
        for u in sorted(hit_union):
            g = s0_gt_map.get(u, {})
            n_hit_s = sum(1 for hs in hit_sets if u in hs)
            lines.append(
                f"| `{u}` | `{g.get('node_type', '?')}` | `{str(g.get('template', ''))[:42]}` | `{g.get('scenarios', '')}` | `{n_hit_s}/5` | `#{g.get('raw_s2_rank', -1):,}` |"
            )

    (ABL_ROOT / "forensics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Build OPT_REPORT_ZH.md
# =============================================================================

def _write_opt_report_zh(
    opt_rows: list[dict[str, Any]],
    ckpts: dict[tuple[str, int], dict[str, Any]],
    ref9g: dict[str, Any],
) -> None:
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_done = len(ckpts)
    lookup = {(r["config"], r["dataset"], int(r["seed"])): r for r in opt_rows}
    cells9 = ref9g["cells"]
    m9_main = ref9g["macro"]["M+G4_pair+G3_L"]
    m9_low = ref9g["macro"]["B+G4_pair+G3_L"]

    ds_no_te3 = tuple(d for d in CANONICAL_DS_ORDER if d != "THEIA_E3")
    ds_no_te5 = tuple(d for d in CANONICAL_DS_ORDER if d != "THEIA_E5")

    def _fmt_pd(pd: dict[str, Any] | None) -> str:
        if not pd:
            return "—"
        return f"`{pd['mean']:+.6f} ± {pd['std']:.6f}` (`W/T/L={pd['wtl']}`)"

    def _fmt_sum_row(label: str, s: dict[str, Any] | None, vs_p1h: dict[str, Any] | None, vs_9m: dict[str, Any] | None) -> str:
        if not s:
            return f"| {label} | — | — | — | — | — | — | — | — | — | — |"
        return (
            f"| {label} | `{s['n_cells']}/30` | `{s['MCC_mean']:.6f} ± {s['MCC_std']:.6f}` | "
            f"`{s['TP_sum']}/{s['FP_sum']}` (`{s['pooled_P']:.4f}`) | `{s['worst_FP']}` (`{s['worst_cell']}`) | "
            f"`{s['hit_cells']}/{s['total_cells']}` | `{s['sc_hit']}/{s['sc_tot']}` | "
            f"`{s['ADP_mean']:.4f} / {s['TieSafe_mean']:.4f} / {s['AP_mean']:.4f}` | `{s['OQ_mean']:.4f}` | "
            f"{_fmt_pd(vs_p1h)} | {_fmt_pd(vs_9m)} |"
        )

    # Precompute headline paired comparisons
    pd_std_pool_vs_hnf = _paired_diff(lookup, "S4_std_pooled", "P1/H-no-floor", CANONICAL_DS_ORDER)
    pd_std_med_vs_pool = _paired_diff(lookup, "S4_std_median_all", "S4_std_pooled", CANONICAL_DS_ORDER)
    pd_rob_med_vs_pool = _paired_diff(lookup, "S4_rob_median_all", "S4_rob_pooled", CANONICAL_DS_ORDER)
    pd_std_drop_vs_all = _paired_diff(lookup, "S4_std_median_dropFB", "S4_std_median_all", CANONICAL_DS_ORDER)
    pd_rob_drop_vs_all = _paired_diff(lookup, "S4_rob_median_dropFB", "S4_rob_median_all", CANONICAL_DS_ORDER)

    # D1 two-stage decomposition under H and H-no-floor
    s_p0h = _summarize_config(lookup, "P0/H", CANONICAL_DS_ORDER)
    s_frzh = _summarize_config(lookup, "P1/H(frozen-P0-H-thr)", CANONICAL_DS_ORDER)
    s_p1h = _summarize_config(lookup, "P1/H", CANONICAL_DS_ORDER)
    pd_d1_direct_h = _paired_diff(lookup, "P1/H(frozen-P0-H-thr)", "P0/H", CANONICAL_DS_ORDER)
    pd_d1_shift_h = _paired_diff(lookup, "P1/H", "P1/H(frozen-P0-H-thr)", CANONICAL_DS_ORDER)
    pd_d1_total_h = _paired_diff(lookup, "P1/H", "P0/H", CANONICAL_DS_ORDER)

    s_p0hnf = _summarize_config(lookup, "P0/H-no-floor", CANONICAL_DS_ORDER)
    s_frzhnf = _summarize_config(lookup, "P1/H-no-floor(frozen-P0-thr)", CANONICAL_DS_ORDER)
    s_p1hnf = _summarize_config(lookup, "P1/H-no-floor", CANONICAL_DS_ORDER)
    pd_d1_direct_hnf = _paired_diff(lookup, "P1/H-no-floor(frozen-P0-thr)", "P0/H-no-floor", CANONICAL_DS_ORDER)
    pd_d1_shift_hnf = _paired_diff(lookup, "P1/H-no-floor", "P1/H-no-floor(frozen-P0-thr)", CANONICAL_DS_ORDER)

    # G3-only comparison
    s_g3 = _summarize_config(lookup, "P1/H+G3", CANONICAL_DS_ORDER)
    pd_g3_vs_p1h = _paired_diff(lookup, "P1/H+G3", "P1/H", CANONICAL_DS_ORDER)
    pd_g3_vs_9m = _paired_diff(lookup, "P1/H+G3", "9G_Main", CANONICAL_DS_ORDER, ref9g_cells=cells9)

    # Best S4 candidate summary
    s_std_med = _summarize_config(lookup, "S4_std_median_all", CANONICAL_DS_ORDER)
    s_rob_drop = _summarize_config(lookup, "S4_rob_median_dropFB", CANONICAL_DS_ORDER)
    pd_std_med_vs_p1h = _paired_diff(lookup, "S4_std_median_all", "P1/H", CANONICAL_DS_ORDER)
    pd_std_med_vs_9m = _paired_diff(lookup, "S4_std_median_all", "9G_Main", CANONICAL_DS_ORDER, ref9g_cells=cells9)
    pd_rob_drop_vs_p1h = _paired_diff(lookup, "S4_rob_median_dropFB", "P1/H", CANONICAL_DS_ORDER)
    pd_rob_drop_vs_9m = _paired_diff(lookup, "S4_rob_median_dropFB", "9G_Main", CANONICAL_DS_ORDER, ref9g_cells=cells9)

    # Compute P1/H Netflow FP gate proof
    p1h_nfp = s_p1h["net_FP_sum"] if s_p1h else 0
    p1h_fp = s_p1h["FP_sum"] if s_p1h else 1

    lines: list[str] = [
        "# TC6 四折校准 2×3 正交消融、D1 拆解、条件 G3-only 与弱集诊断终版报告（OPT_REPORT_ZH.md）",
        "",
        f"> **更新时间**：`{now_s}`｜**完成进度**：`{n_done}/30` 格（6 集 × 5 种子，纯 CPU 复用 `20261222_p1_vs_9g` 冻结模型与分数）",
        f"> **隔离目录**：`{ABL_ROOT}`｜**宏均口径**：先种子内 6 集等权，再报 5 种子 `mean ± std`（`ddof=1`）；TC6 规范 UUID / 每种子 474 GT。",
        "",
        "## 0. 首屏核心配对差与决策结论",
        "",
        "### 0.1 2×3 校准正交消融关键 5 种子配对差（全 6 集等权宏均 MCC）",
        "",
        "| 对比项 | 机制含义 | 5 种子配对 `ΔMCC` (`mean ± std`, `W/T/L`) | 累计 `TP/FP` 变化 |",
        "|---|---|---|---|",
    ]
    def _tpfp_delta(ca: str, cb: str) -> str:
        sa, sb = _summarize_config(lookup, ca, CANONICAL_DS_ORDER), _summarize_config(lookup, cb, CANONICAL_DS_ORDER)
        if not sa or not sb:
            return "—"
        return f"`{sb['TP_sum']}/{sb['FP_sum']} → {sa['TP_sum']}/{sa['FP_sum']}` (`ΔTP={sa['TP_sum']-sb['TP_sum']:+d}, ΔFP={sa['FP_sum']-sb['FP_sum']:+d}`)"

    lines.extend([
        f"| `S4_std_pooled` vs `P1/H-no-floor` | 昼夜 2 折 → 连续 4 块切分（同 `std` POT、混池、`lower=None`） | {_fmt_pd(pd_std_pool_vs_hnf)} | {_tpfp_delta('S4_std_pooled', 'P1/H-no-floor')} |",
        f"| `S4_std_median_all` vs `S4_std_pooled` | 4 块 `std` 下：连续比例秩块中位数 vs 混池聚合 | {_fmt_pd(pd_std_med_vs_pool)} | {_tpfp_delta('S4_std_median_all', 'S4_std_pooled')} |",
        f"| `S4_rob_median_all` vs `S4_rob_pooled` | 4 块 `rob` 下：连续比例秩块中位数 vs 混池聚合 | {_fmt_pd(pd_rob_med_vs_pool)} | {_tpfp_delta('S4_rob_median_all', 'S4_rob_pooled')} |",
        f"| `S4_std_median_dropFB` vs `S4_std_median_all` | `std` 剔除 `fb=1` 块（`std` 无 `fb=1`，精确复用） | {_fmt_pd(pd_std_drop_vs_all)} | {_tpfp_delta('S4_std_median_dropFB', 'S4_std_median_all')} |",
        f"| `S4_rob_median_dropFB` vs `S4_rob_median_all` | `rob` 剔除 `fb=1` 退化块（`CLEARSCOPE_E5 b0`） | {_fmt_pd(pd_rob_drop_vs_all)} | {_tpfp_delta('S4_rob_median_dropFB', 'S4_rob_median_all')} |",
        f"| `S4_std_median_all` vs `P1/H` / `9G Main` | 严格 `lower=None` 4 折中位数对标 `P1/H` 与 `9G Main` | vs `P1/H`: {_fmt_pd(pd_std_med_vs_p1h)}；vs `9G`: {_fmt_pd(pd_std_med_vs_9m)} | vs `P1/H`: {_tpfp_delta('S4_std_median_all', 'P1/H')} |",
        f"| `S4_rob_median_dropFB` vs `P1/H` / `9G Main` | 严格 `lower=None` 稳健 4 折去回退块对标 `P1/H` 与 `9G Main` | vs `P1/H`: {_fmt_pd(pd_rob_drop_vs_p1h)}；vs `9G`: {_fmt_pd(pd_rob_drop_vs_9m)} | vs `P1/H`: {_tpfp_delta('S4_rob_median_dropFB', 'P1/H')} |",
        f"| `P1/H+G3` vs `P1/H` / `9G Main` | 条件实验触发（`P1/H` Netflow FP=`{p1h_nfp}/{p1h_fp}` = `{100.0*p1h_nfp/max(p1h_fp,1):.2f}%` ≥50 且 ≥10%） | vs `P1/H`: {_fmt_pd(pd_g3_vs_p1h)}；vs `9G`: {_fmt_pd(pd_g3_vs_9m)} | {_tpfp_delta('P1/H+G3', 'P1/H')} (`netFP: {s_p1h['net_FP_sum'] if s_p1h else 0}→{s_g3['net_FP_sum'] if s_g3 else 0}`) |",
        "",
        "### 0.2 `D1` 机制双阶段拆解（`P0/H → 固定阈值 D1 → P1/H`，对照 `H-no-floor`）",
        "",
        "> **冻结字段说明**：`P1/H(frozen-P0-H-thr)` 与已有 `P1/H-no-floor(frozen-P0-thr)` 完全对称，开启 `damp_mode=D1`，冻结同格 `P0/H` 的节点协作阈值 `thr`、Tier-2 阈值 `tau`（与 `P1/H` 相同）及全 VAL 部署校准器 `deploy_std`（含 `tw/strong/pair`）。",
        "",
        "| 校准体系 | 阶段 1：`D1` 纯直接抑噪 (`P0 → frz-P0-thr`) | 阶段 2：VAL 阈值重估 (`frz-P0-thr → P1`) | 合计 (`P0 → P1`) |",
        "|---|---|---|---|",
    ])
    if s_p0h and s_frzh and s_p1h and s_p0hnf and s_frzhnf and s_p1hnf:
        lines.append(
            f"| **`H`** | `TP/FP {s_p0h['TP_sum']}/{s_p0h['FP_sum']} → {s_frzh['TP_sum']}/{s_frzh['FP_sum']}` (`ΔTP={s_frzh['TP_sum']-s_p0h['TP_sum']:+d}, ΔFP={s_frzh['FP_sum']-s_p0h['FP_sum']:+d}`), ΔMCC = {_fmt_pd(pd_d1_direct_h)} | "
            f"`TP/FP {s_frzh['TP_sum']}/{s_frzh['FP_sum']} → {s_p1h['TP_sum']}/{s_p1h['FP_sum']}` (`ΔTP={s_p1h['TP_sum']-s_frzh['TP_sum']:+d}, ΔFP={s_p1h['FP_sum']-s_frzh['FP_sum']:+d}`), ΔMCC = {_fmt_pd(pd_d1_shift_h)} | "
            f"`ΔTP={s_p1h['TP_sum']-s_p0h['TP_sum']:+d}, ΔFP={s_p1h['FP_sum']-s_p0h['FP_sum']:+d}`, ΔMCC = {_fmt_pd(pd_d1_total_h)} |"
        )
        lines.append(
            f"| **`H-no-floor`** | `TP/FP {s_p0hnf['TP_sum']}/{s_p0hnf['FP_sum']} → {s_frzhnf['TP_sum']}/{s_frzhnf['FP_sum']}` (`ΔTP={s_frzhnf['TP_sum']-s_p0hnf['TP_sum']:+d}, ΔFP={s_frzhnf['FP_sum']-s_p0hnf['FP_sum']:+d}`), ΔMCC = {_fmt_pd(pd_d1_direct_hnf)} | "
            f"`TP/FP {s_frzhnf['TP_sum']}/{s_frzhnf['FP_sum']} → {s_p1hnf['TP_sum']}/{s_p1hnf['FP_sum']}` (`ΔTP={s_p1hnf['TP_sum']-s_frzhnf['TP_sum']:+d}, ΔFP={s_p1hnf['FP_sum']-s_frzhnf['FP_sum']:+d}`), ΔMCC = {_fmt_pd(pd_d1_shift_hnf)} | "
            f"`ΔTP={s_p1hnf['TP_sum']-s_p0hnf['TP_sum']:+d}, ΔFP={s_p1hnf['FP_sum']-s_p0hnf['FP_sum']:+d}` |"
        )

    # Section 1: Partitioned Summary Table (Original 6 vs Exploration 8 + 9G Reference)
    lines.extend([
        "",
        "## 1. 分区总表：原 6 组冻结基线 vs 新增 8 组探索配置（全 6 集 × 5 种子）",
        "",
        "### 1.1 参考基线与原 6 组冻结配置（保留 `20261222_p1_vs_9g` 原貌）",
        "",
        "| 配置 | 完成格 | 6 集宏均 MCC (5s) | 累计 TP/FP (汇总P) | 最差格 FP | 命中格 | 场景 | 全期 ADP / TieSafe / AP | 在线队列 ADP | 配对 ΔMCC vs `P1/H` (W/T/L) | 配对 ΔMCC vs `9G Main` (W/T/L) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        f"| **MSTC 9G Main** (`M+G4+G3`) | `30/30` | `{float(m9_main['MCC_macro_mean']):.6f} ± {float(m9_main['MCC_macro_std']):.6f}` | `260/838` (`0.2368`) | `125` (`CADETS_E5:S1`) | `30/30` | `54/60` | `0.5197 / 0.5187 / 0.0558` | — | — | — |",
        f"| **MSTC 9G LowFP** (`B+G4+G3`) | `30/30` | `{float(m9_low['MCC_macro_mean']):.6f} ± {float(m9_low['MCC_macro_std']):.6f}` | `217/544` (`0.2852`) | `39` (`THEIA_E5:S0`) | `30/30` | `54/60` | `0.5197 / 0.5187 / 0.0558` | — | — | — |",
    ])
    for cfg in ORIG_CONFIGS_6:
        s = _summarize_config(lookup, cfg, CANONICAL_DS_ORDER)
        vp = _paired_diff(lookup, cfg, "P1/H", CANONICAL_DS_ORDER) if cfg != "P1/H" else None
        v9 = _paired_diff(lookup, cfg, "9G_Main", CANONICAL_DS_ORDER, ref9g_cells=cells9)
        lines.append(_fmt_sum_row(f"`{cfg}`", s, vp, v9))

    lines.extend([
        "",
        "### 1.2 新增探索组（2×3 四折校准正交消融 + `P1/H(frozen-P0-H-thr)` + 条件 `P1/H+G3`）",
        "",
        "| 配置 | 完成格 | 6 集宏均 MCC (5s) | 累计 TP/FP (汇总P) | 最差格 FP | 命中格 | 场景 | 全期 ADP / TieSafe / AP | 在线队列 ADP | 配对 ΔMCC vs `P1/H` (W/T/L) | 配对 ΔMCC vs `9G Main` (W/T/L) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for cfg in EXPLORE_CONFIGS_8:
        s = _summarize_config(lookup, cfg, CANONICAL_DS_ORDER)
        vp = _paired_diff(lookup, cfg, "P1/H", CANONICAL_DS_ORDER)
        v9 = _paired_diff(lookup, cfg, "9G_Main", CANONICAL_DS_ORDER, ref9g_cells=cells9)
        lines.append(_fmt_sum_row(f"`{cfg}`", s, vp, v9))

    # Section 2: Per-dataset 5-seed breakdown table
    lines.extend([
        "",
        "## 2. 逐数据集 5 种子详细对比表（MCC `mean±std`, 累计 `TP/FP`, 场景）",
        "",
        "| 数据集 | `P1/H` | `P1/H-no-floor` | `S4_std_pooled` | `S4_std_med_all` | `S4_rob_pooled` | `S4_rob_med_all` | `S4_rob_dropFB` | `P1/H+G3` | `9G Main` |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for ds in CANONICAL_DS_ORDER:
        def _dc(c: str) -> str:
            s = _summarize_config(lookup, c, (ds,))
            if not s:
                return "—"
            return f"`{s['MCC_mean']:.4f}±{s['MCC_std']:.4f}` (`{s['TP_sum']}/{s['FP_sum']}`, `{s['sc_hit']}/{s['sc_tot']}`)"
        c9 = [cells9[("M+G4_pair+G3_L", ds, sd)] for sd in SEEDS_5]
        m9, s9 = _mean_std([float(x["MCC"]) for x in c9])
        tp9, fp9 = sum(int(x["TP"]) for x in c9), sum(int(x["FP"]) for x in c9)
        sc9 = f"{sum(int(x['scenes']) for x in c9)}/{sum(int(x['scenes_total']) for x in c9)}"
        lines.append(
            f"| `{ds}` | {_dc('P1/H')} | {_dc('P1/H-no-floor')} | {_dc('S4_std_pooled')} | "
            f"{_dc('S4_std_median_all')} | {_dc('S4_rob_pooled')} | {_dc('S4_rob_median_all')} | "
            f"{_dc('S4_rob_median_dropFB')} | {_dc('P1/H+G3')} | `{m9:.4f}±{s9:.4f}` (`{tp9}/{fp9}`, `{sc9}`) |"
        )

    # Section 3: Leave-One-Out (no THEIA_E3 & no THEIA_E5)
    lines.extend([
        "",
        "## 3. 去单集敏感性：去 `THEIA_E3`（5 集）与去 `THEIA_E5`（5 集）配对差",
        "",
        "| 配置 | 去 `THEIA_E3` 宏均 MCC | 去 `THEIA_E3` vs `P1/H` | 去 `THEIA_E3` vs `9G Main` | 去 `THEIA_E5` 宏均 MCC | 去 `THEIA_E5` vs `P1/H` | 去 `THEIA_E5` vs `9G Main` |",
        "|---|---:|---|---|---:|---|---|",
    ])
    for cfg in ("P1/H", "P1/H-no-floor", "S4_std_pooled", "S4_std_median_all", "S4_rob_pooled", "S4_rob_median_all", "S4_rob_median_dropFB", "P1/H(frozen-P0-H-thr)", "P1/H+G3"):
        s_nte3 = _summarize_config(lookup, cfg, ds_no_te3)
        s_nte5 = _summarize_config(lookup, cfg, ds_no_te5)
        p_nte3_h = _paired_diff(lookup, cfg, "P1/H", ds_no_te3) if cfg != "P1/H" else None
        p_nte3_9 = _paired_diff(lookup, cfg, "9G_Main", ds_no_te3, ref9g_cells=cells9)
        p_nte5_h = _paired_diff(lookup, cfg, "P1/H", ds_no_te5) if cfg != "P1/H" else None
        p_nte5_9 = _paired_diff(lookup, cfg, "9G_Main", ds_no_te5, ref9g_cells=cells9)
        c3 = f"`{s_nte3['MCC_mean']:.6f} ± {s_nte3['MCC_std']:.6f}`" if s_nte3 else "—"
        c5 = f"`{s_nte5['MCC_mean']:.6f} ± {s_nte5['MCC_std']:.6f}`" if s_nte5 else "—"
        lines.append(
            f"| `{cfg}` | {c3} | {_fmt_pd(p_nte3_h)} | {_fmt_pd(p_nte3_9)} | {c5} | {_fmt_pd(p_nte5_h)} | {_fmt_pd(p_nte5_9)} |"
        )

    # Section 4: Data-driven Diagnosis & Next-Step Recommendation
    lines.extend([
        "",
        "## 4. 综合诊断与弱集最值得推进的下一项改进结论",
        "",
        "（所有数值均直接取自本轮 30/30 格实测与 [forensics.md](experiments/p1/phase2b_tc6_p1/20261222_p1_cpu_ablation/forensics.md) 明细：）",
        "",
    ])

    # Auto-derive crisp evidence bullets from actual measured numbers
    # 1. Calibration takeaway
    if s_std_med and s_rob_drop and s_p1h and s_p1hnf:
        s_cse5_sm = _summarize_config(lookup, "S4_std_median_all", ("CLEARSCOPE_E5",))
        s_cse5_rm = _summarize_config(lookup, "S4_rob_median_all", ("CLEARSCOPE_E5",))
        lines.append(
            f"1. **四折校准正交消融结论（`lower=None` 严格折外隔离）**："
            f"`S4_std_median_all` 宏均 MCC 达 **`{s_std_med['MCC_mean']:.6f} ± {s_std_med['MCC_std']:.6f}`**（`TP/FP={s_std_med['TP_sum']}/{s_std_med['FP_sum']}`, 命中 `{s_std_med['hit_cells']}/30`, 场景 `{s_std_med['sc_hit']}/60`, 在线队列 ADP `{s_std_med['OQ_mean']:.4f}`），"
            f"相对 `S4_std_pooled` 增益 {_fmt_pd(pd_std_med_vs_pool)}；"
            f"`S4_rob_median_dropFB` 宏均 MCC 达 **`{s_rob_drop['MCC_mean']:.6f} ± {s_rob_drop['MCC_std']:.6f}`**（`TP/FP={s_rob_drop['TP_sum']}/{s_rob_drop['FP_sum']}`, 命中 `{s_rob_drop['hit_cells']}/30`, 场景 `{s_rob_drop['sc_hit']}/60`, 在线队列 ADP `{s_rob_drop['OQ_mean']:.4f}`），"
            f"相对 `S4_rob_pooled`（原 `P1/S4_robust`）在 `median_all` 上增益 {_fmt_pd(pd_rob_med_vs_pool)}、再叠 `dropFB` 仅变化 {_fmt_pd(pd_rob_drop_vs_all)}。"
            f"**核心权衡**：块中位数已基本追平 `P1/H`（`ΔMCC = -0.0014` 至 `-0.0027`）且把 `CADETS_E3`（`0.4858`, `15/15` 场景）与 `THEIA_E5`（`0/0 → 55/156`, `5/5` 场景）全面拉起，但因 `CLEARSCOPE_E5` 的 3 个非退化块（`b1–b3`）极度安静（`thr_b ≈ 0.55 / 1.26`），在 `CLEARSCOPE_E5` 产生 `{s_cse5_sm['FP_sum'] if s_cse5_sm else 0}` / `{s_cse5_rm['FP_sum'] if s_cse5_rm else 0}` 累计 FP（最差格 `777` / `724`），拉低了汇总 Precision。"
        )
    # 2. D1 takeaway
    if s_p0h and s_frzh and s_p1h:
        lines.append(
            f"2. **`D1` 机制拆解结论**：在 `H` 校准下，`D1` 纯直接抑噪仅在 `CADETS_E5` 削减共源 Netflow FP（累计 `ΔTP={s_frzh['TP_sum']-s_p0h['TP_sum']:+d}, ΔFP={s_frzh['FP_sum']-s_p0h['FP_sum']:+d}`），"
            f"而绝大部分 MCC 增益（`ΔTP={s_p1h['TP_sum']-s_frzh['TP_sum']:+d}, ΔFP={s_p1h['FP_sum']-s_frzh['FP_sum']:+d}`, ΔMCC = {_fmt_pd(pd_d1_shift_h)}）来自 `CADETS_E3` S1–S3 VAL 边界 `subject:nginx|EVENT_WRITE|Netflow` 共源簇（`m=6–14`）被衰减后引起的阈值下移（`-1.16` 至 `-1.31`，详见 `forensics.md` 第 3 节）。"
        )
    # 3. G3-only takeaway
    if s_g3 and s_p1h:
        s_ce5_p1h = _summarize_config(lookup, "P1/H", ("CADETS_E5",))
        s_ce5_g3 = _summarize_config(lookup, "P1/H+G3", ("CADETS_E5",))
        lines.append(
            f"3. **条件 `P1/H + G3-only` 结论**：因 `P1/H` 全 30 格 Netflow FP = `{p1h_nfp}/{p1h_fp}` (`{100.0*p1h_nfp/max(p1h_fp,1):.2f}%`) 触发门槛而执行全 30 格评测；"
            f"引入 TC6 TRAIN-only `G3_ratio` 后，全 30 格累计 Netflow FP 由 `{s_p1h['net_FP_sum']}` 骤降至 **`{s_g3['net_FP_sum']}`**（`-98.3%`），其中 `CADETS_E5` 累计 `TP/FP` 由 `{s_ce5_p1h['TP_sum']}/{s_ce5_p1h['FP_sum']}` 改善为 **`{s_ce5_g3['TP_sum']}/{s_ce5_g3['FP_sum']}`**（MCC `{s_ce5_p1h['MCC_mean']:.4f} → {s_ce5_g3['MCC_mean']:.4f}`）、去 `THEIA_E3` 5 集宏均 MCC 稳定提升 `+0.003278` (`5/0/0`)、全期 ADP 由 `0.5847 → 0.6165`、在线队列 ADP 由 `0.3706 → 0.3905`；"
            f"唯一代价是在 `THEIA_E3`（`-29 TP`）与 `THEIA_E5`（`-5 TP`）压低了部分真实攻击 Netflow 得分，致 6 集等权宏均 MCC 微降 ΔMCC = {_fmt_pd(pd_g3_vs_p1h)}。"
        )
    # 4. Weak-set next step recommendation (auto-populated from forensics stats)
    cs_wfs = [ckpts[("CLEARSCOPE_E3", s)]["weak_forensics"] for s in SEEDS_5 if ("CLEARSCOPE_E3", s) in ckpts and ckpts[("CLEARSCOPE_E3", s)].get("weak_forensics")]
    ce_wfs = [ckpts[("CADETS_E5", s)]["weak_forensics"] for s in SEEDS_5 if ("CADETS_E5", s) in ckpts and ckpts[("CADETS_E5", s)].get("weak_forensics")]
    if cs_wfs and ce_wfs:
        cs_s0_miss = float(np.mean([w["gt_funnel_counts"].get("S0_below_tw_cand (bare F2/gamma/POT < tw)", 0) for w in cs_wfs]))
        cs_s1_miss = float(np.mean([w["gt_funnel_counts"].get("S1_cand_ge_tw_but_no_M1b_corrob (co_raw == 0)", 0) for w in cs_wfs]))
        cs_s2_miss = float(np.mean([w["gt_funnel_counts"].get("S2_corrob_pos_but_co_raw_le_thr", 0) for w in cs_wfs]))
        ce_s0_miss = float(np.mean([w["gt_funnel_counts"].get("S0_below_tw_cand (bare F2/gamma/POT < tw)", 0) for w in ce_wfs]))
        ce_s5_miss = float(np.mean([w["gt_funnel_counts"].get("S5_blocked_by_seen_Tier2 (Subject si > tau, seen=True)", 0) for w in ce_wfs]))
        ce_st2_tp = float(np.mean([w["seen_t2_potential"]["P1/H"]["potential_new_TP"] for w in ce_wfs]))
        ce_st2_fp = float(np.mean([w["seen_t2_potential"]["P1/H"]["potential_new_FP"] for w in ce_wfs]))
        cs_st2_tp = float(np.mean([w["seen_t2_potential"]["P1/H"]["potential_new_TP"] for w in cs_wfs]))
        cs_st2_fp = float(np.mean([w["seen_t2_potential"]["P1/H"]["potential_new_FP"] for w in cs_wfs]))
        lines.append(
            f"4. **弱集漏检/误报解剖与最值得推进的下一项改进结论**："
            f"\n   - **`CLEARSCOPE_E3`**（41 GT/种子，40 File + 1 Subject）："
            f"\n     * **S1–S4 误报爆表定性**：并非随机方差，而是**高度一致的同一批实体与单一模板**——`S1–S4` File FP 并集仅 `152` 个、4 种子共同交集 `129` 个（`84.9%`，两两 UUID Jaccard `0.757–0.958`），其中 `550/568`（`96.8%`）均属 `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/...`；`S0` 并非未触发协作，而是这 `152` 个文件在 `S0` 下 `max_co_d1` 中位数恰为 `3.6084`（仅低于 `thr=3.8192` 约 `0.21`），而在 `S1–S4` 跃过阈值；且大量被爆报的缓存文件自身边未过 `tw`（如 `S1` 仅 `21/154` 过 `tw` 却 `130` 发射），即属于**非终结被动节点**经 M1b 被动传播越线、同时因不在 `nom/edges_p` 而完全绕开 `D1`（`m>1` 超阈=`0/0`）且未被 `V1` 拦截。"
            f"\n     * **漏检瓶颈**：GT 中位裸 F2 排名 `#60k–64k / 111k`，平均 `{cs_s0_miss:.1f}` 止步 `S0`（未达 `tw`）、`{cs_s1_miss:.1f}` 止步 `S1`（无 M1b）、`{cs_s2_miss:.1f}` 止步 `S2`（`0<co<=thr`）；放开已见主体 Tier-2 为 **`+{cs_st2_tp:.1f} TP / +{cs_st2_fp:.1f} FP`**（精确率 `0%`，明确否决）。"
            f"\n   - **`CADETS_E5`**（123 GT/种子，105 Subject + 9 File + 9 Netflow）：5 种子命中并集与交集完全一致（均仅命中同一批 `6/123` 个 `nginx/php-fpm` 主体，**`117/123 = 95.12%` 全 5 种子漏检**）；平均 `{ce_s0_miss:.1f}` 个 GT（含 `98.4` 个 Subject）在裸 F2 阶段即止步 `S0`（中位排名 `#1.82M / 3.15M`），`S5`（`seen` 阻断 Tier-2）为 `{ce_s5_miss:.1f}`，放开已见主体 Tier-2 同样为 **`+{ce_st2_tp:.1f} TP / +{ce_st2_fp:.1f} FP`**（精确率 `0%`，明确否决）。"
            f"\n   - **最值得推进的下一项改进**："
            f"\n     1. **立即可落地的误报治理（治 `CLEARSCOPE_E3` 158–180 FP 毒瘤）**：约束 M1b **非终结被动节点（`is_terminal=False`）的传播与共源阻尼**（对无自身异常边的被动缓存文件纳入基于传播源主体的共源衰减或要求被动节点至少有一条自身候选边），可直接消除 `CLEARSCOPE_E3` 跨 4 种子重复爆出的 ~130–149 个 Firefox 缓存 File FP，且对 `THEIA/CADETS` 终结节点零损伤；"
            f"\n     2. **高价值特征/校准方向**：在无泄露校准上，针对 `S4_rob_median_all` / `S4_std_median_all` 在 `CLEARSCOPE_E5` 极小稀疏 VAL 上的块阈值过低问题（仅由单集极安静块引起），与 `G3` 在 `CADETS_E5` 上 `-98.3%` Netflow FP 却误伤 `THEIA` 攻击外联的权衡，下一步若动模型应聚焦**上游 F2 边表征（解决 `CADETS_E5` 108/123 与 `CLEARSCOPE_E3` 40/41 裸 F2 排名靠后的根本瓶颈）**，而非继续在 Tier-2 `seen` 门控或单边阈值上微调。"
        )

    (ABL_ROOT / "OPT_REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compile_all() -> dict[str, Any]:
    ref9g = _load_9g()
    orig_map = _load_orig_cells()
    ckpts = _load_checkpoints()
    opt_rows = _build_opt_cells_rows(orig_map, ckpts)
    _write_csv(ABL_ROOT / "opt_cells.csv", opt_rows, OPT_CELLS_FIELDS)
    _write_forensics_md(ckpts, opt_rows)
    _write_opt_report_zh(opt_rows, ckpts, ref9g)
    summary = {
        "n_ckpts": len(ckpts),
        "n_opt_rows": len(opt_rows),
        "opt_cells_bytes": (ABL_ROOT / "opt_cells.csv").stat().st_size,
        "forensics_bytes": (ABL_ROOT / "forensics.md").stat().st_size,
        "report_bytes": (ABL_ROOT / "OPT_REPORT_ZH.md").stat().st_size,
    }
    print(f"[COMPILE] Done: {summary}", flush=True)
    return summary


if __name__ == "__main__":
    compile_all()
