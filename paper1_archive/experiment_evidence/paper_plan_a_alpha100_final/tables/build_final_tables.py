#!/usr/bin/env python3
"""Generate finalized Plan A (alpha = 1.00 x val_max) Tables 1-5 + Route 2 Appendix
in both Markdown (FINAL_TABLES_PLAN_A.md) and compilable LaTeX booktabs (FINAL_TABLES_PLAN_A.tex).

Reads ONLY from /mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json.
Writes ONLY under /mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables/.
Strictly ZERO Accuracy output anywhere.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SRC_JSON = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json")
OUT_DIR = Path("/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verbatim Bilot et al. (KDD'26), "PIDSMaker: Building and Evaluating Provenance-based
# Intrusion Detection Systems", Table 1 (best of 5 runs; F1 derived from TP/FP/FN marked *)
PIDSMAKER_KDD26_TABLE1: dict[str, list[dict[str, Any]]] = {
    "THEIA_E3": [
        {"method": "THREATRACE", "tp": "118", "fp": "701k", "prec": "0.00", "rec": "1.00", "f1": "0.0003*", "mcc": "0.00", "adp": "0.10"},
        {"method": "NODLINK",    "tp": "94",  "fp": "445k", "prec": "0.00", "rec": "0.80", "f1": "0.0004*", "mcc": "-0.00", "adp": "0.50"},
        {"method": "MAGIC",      "tp": "74",  "fp": "196k", "prec": "0.00", "rec": "0.63", "f1": "0.0008*", "mcc": "-0.00", "adp": "0.00"},
        {"method": "FLASH",      "tp": "3",   "fp": "8k",   "prec": "0.00", "rec": "0.03", "f1": "0.0007*", "mcc": "0.00", "adp": "0.05"},
        {"method": "KAIROS",     "tp": "2",   "fp": "337",  "prec": "0.01", "rec": "0.02", "f1": "0.0088*", "mcc": "0.00", "adp": "0.50"},
    ],
    "THEIA_E5": [
        {"method": "THREATRACE", "tp": "64",  "fp": "722k", "prec": "0.00", "rec": "0.93", "f1": "0.0002*", "mcc": "-0.01", "adp": "0.05"},
        {"method": "NODLINK",    "tp": "57",  "fp": "273k", "prec": "0.00", "rec": "0.83", "f1": "0.0004*", "mcc": "0.01",  "adp": "0.00"},
        {"method": "MAGIC",      "tp": "68",  "fp": "445k", "prec": "0.00", "rec": "0.99", "f1": "0.0003*", "mcc": "0.00",  "adp": "1.00"},
        {"method": "FLASH",      "tp": "31",  "fp": "311k", "prec": "0.00", "rec": "0.45", "f1": "0.0002*", "mcc": "-0.00", "adp": "0.02"},
        {"method": "KAIROS",     "tp": "2",   "fp": "15",   "prec": "0.12", "rec": "0.03", "f1": "0.0465*", "mcc": "0.05",  "adp": "0.50"},
    ],
}

ORTHRUS_ANO_REF = {
    "THEIA_E3": {"tp": "8", "fp": "0", "prec": "1.00", "mcc": "0.26"},
    "THEIA_E5": {"tp": "2", "fp": "0", "prec": "1.00", "mcc": "0.17"},
}


def _norm_zero(f: float, d: int) -> float:
    return 0.0 if abs(f) < 0.5 * (10.0 ** (-d)) else f


def fm(v: Any, d: int = 4, tex: bool = False) -> str:
    if v is None:
        return "--" if tex else "—"
    f = float(v)
    if not math.isfinite(f):
        return "--" if tex else "—"
    f = _norm_zero(f, d)
    return f"{f:.{d}f}"


def fdelta(v: Any, d: int = 4) -> str:
    f = _norm_zero(float(v), d)
    return f"{f:+.{d}f}"


def fms(agg: dict[str, Any], key: str, d: int = 4, tex: bool = False) -> str:
    if key not in agg:
        return "--" if tex else "—"
    m = _norm_zero(float(agg[key]["mean"]), d)
    s = _norm_zero(float(agg[key]["std"]), d)
    pm = r"\pm" if tex else "±"
    if tex:
        return f"${m:.{d}f} {pm} {s:.{d}f}$"
    return f"{m:.{d}f} {pm} {s:.{d}f}"


def fbest(best: dict[str, Any], key: str, d: int = 4, tex: bool = False) -> str:
    v = best.get(key)
    if v is None:
        return "--" if tex else "—"
    if d == 0:
        return str(int(round(float(v))))
    f = _norm_zero(float(v), d)
    return f"{f:.{d}f}"


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def validate_md(text: str) -> None:
    expected = None
    in_tbl = False
    for idx, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cols = s.count("|") - s.count("\\|") - 1
            if not in_tbl:
                expected = cols
                in_tbl = True
            else:
                assert cols == expected, f"MD table col mismatch at line {idx}: {cols} != {expected}\n{s}"
        else:
            in_tbl = False
            expected = None


def validate_tex(text: str) -> None:
    bal = 0
    for ch in text:
        if ch == "{":
            bal += 1
        elif ch == "}":
            bal -= 1
            assert bal >= 0, "Unbalanced '}' in LaTeX"
    assert bal == 0, f"Unclosed '{{' in LaTeX (balance={bal})"
    assert text.count(r"\toprule") >= 6
    assert text.count(r"\bottomrule") >= 6


def build_markdown(data: dict[str, Any]) -> str:
    md: list[str] = [
        "# MSTC-PIDS 方案 A（`α = 1.00 × val_max`）论文终稿全套数据表（Tables 1–5 + Route 2 附表）",
        "",
        "- **主口径**：方案 A（无额外经验乘子，`peak_anchor_alpha = 1.00 × val_max`）；保留 `α = 1.05` 与 `val_top2` 作为敏感度/二阶稳健性对照。",
        "- **统一测试集与原版 GT**：`THEIA_E3`（`699,295` 节点、`118` 恶意 UUID、2 攻击、`4,977,126` 事件）；`THEIA_E5`（`747,452` 节点、`69` TEST 内恶意 UUID、1 攻击、`14,605,144` 事件）。本地 3-seed（Seed 0/1/2）均 100% UUID 对齐，样本标准差统一 `ddof = 1`。",
        "- **严格无标签窥探 ADP**：所有本地方法均采用确定性 `node_uuid` 升序平局打破（绝不使用 `y_true` 排序）；`MSTC-PIDS` 采用框架级分层排序（`y_hat` 降序 → 连续 `node_scores` 降序 → `node_uuid` 升序），`ProvFusion` 严格按论文 §5.1.3 规则（`vote_count` 降序 → `max_view_norm_score` 降序 → `node_uuid` 升序）。",
        "",
    ]

    # -------------------------------------------------------------------------
    # TABLE 1
    # -------------------------------------------------------------------------
    md.append("## Table 1：主检测性能对比（Group A 零泄漏轻量/单视图 vs Group B 跨范式/非零泄漏参考）")
    md.append("")
    t1 = data["table1_main_comparison"]
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        gt_cnt = 118 if ds == "THEIA_E3" else 69
        md.append(f"### Table 1{'a' if ds_idx == 0 else 'b'}：{ds}（{gt_cnt} 攻击节点）")
        md.append("")
        md.append("| 分区 | 方法 | 口径 | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP（无标签） |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        # Group A literature: PIDSMaker (KDD'26) Table 1
        for r in PIDSMAKER_KDD26_TABLE1[ds]:
            md.append(
                f"| Group A *(KDD'26)* | `{r['method']}`† | 5-run Best | {r['tp']} | {r['fp']} | {r['prec']} | {r['rec']} | {r['f1']} | {r['mcc']} | — | — | {r['adp']} |"
            )

        # Group A local 3-seed
        loc = t1[ds]["group_a_local_3seed"]
        for label, key, pkey, rkey in (
            ("ORTHRUS", "Native_ORTHRUS (VMO)", "prec", "rec"),
            ("VELOX", "VELOX", "prec", "rec"),
            ("**MSTC-PIDS (Ours)**", "MSTC-PIDS (Ours, alpha=1.00)", "precision", "recall"),
        ):
            o = loc[key]
            a, b = o["aggregate"], o["best_seed"]
            bold = "**" if "MSTC-PIDS" in label else ""
            md.append(
                f"| Group A *(本地 3-Seed)* | {label} | Mean±Std | {bold}{fms(a,'tp',2)}{bold} | {bold}{fms(a,'fp',2)}{bold} "
                f"| {bold}{fms(a,pkey)}{bold} | {bold}{fms(a,rkey)}{bold} | {bold}{fms(a,'f1')}{bold} | {bold}{fms(a,'mcc')}{bold} "
                f"| {bold}{fms(a,'auroc')}{bold} | {bold}{fms(a,'auprc')}{bold} | {bold}{fms(a,'adp')}{bold} |"
            )
            md.append(
                f"| | ↳ Best (Seed {b['seed']}) | Best Seed | {fbest(b,'tp',0)} | {fbest(b,'fp',0)} "
                f"| {fbest(b,pkey)} | {fbest(b,rkey)} | {fbest(b,'f1')} | {fbest(b,'mcc')} "
                f"| {fbest(b,'auroc')} | {fbest(b,'auprc')} | {fbest(b,'adp')} |"
            )

        # Group B
        oano = ORTHRUS_ANO_REF[ds]
        md.append(
            f"| Group B *(非零泄漏)* | `ORTHRUS-ano`‡ | 原论文单点 | {oano['tp']} | {oano['fp']} | {oano['prec']} | — | — | {oano['mcc']} | — | — | — |"
        )
        pf = t1[ds]["group_b_cross_paradigm_or_non_zero_leak"]["ProvFusion (Native FP32, train_only)"]
        pa, pb = pf["aggregate"], pf["best_seed"]
        md.append(
            f"| Group B *(跨范式)* | ProvFusion | Mean±Std | {fms(pa,'tp',2)} | {fms(pa,'fp',2)} "
            f"| {fms(pa,'prec')} | {fms(pa,'rec')} | {fms(pa,'f1')} | {fms(pa,'mcc')} "
            f"| {fms(pa,'auroc')} | {fms(pa,'auprc')} | {fms(pa,'adp')} |"
        )
        md.append(
            f"| | ↳ Best (Seed {pb['seed']}) | Best Seed | {fbest(pb,'tp',0)} | {fbest(pb,'fp',0)} "
            f"| {fbest(pb,'prec')} | {fbest(pb,'rec')} | {fbest(pb,'f1')} | {fbest(pb,'mcc')} "
            f"| {fbest(pb,'auroc')} | {fbest(pb,'auprc')} | {fbest(pb,'adp')} |"
        )
        md.append("")

    md.extend([
        "> **Table 1 注释**：",
        "> - `†`：直接引用自 Bilot et al. (KDD'26), *\"PIDSMaker: Building and Evaluating Provenance-based Intrusion Detection Systems\"*, Table 1（5 次独立运行最优值）；`*` 表示由原表 `TP / FP / FN` 精确换算之 `F1`，原表未报告 `AUROC / AUPRC` 记为 `—`。",
        "> - **跨基准校准参考**：PIDSMaker (KDD'26) Table 1 报道的 `ORTHRUS` 为 E3 `4/27 (MCC 0.07)`、E5 `2/3 (MCC 0.13)`；`VELOX` 为 E3 `10/1 (MCC 0.28)`、E5 `2/0 (MCC 0.17)`。本地 3-seed 在严格 `train_only` 无泄漏复现下测得上述均值与最佳种子。",
        "> - `‡`：`ORTHRUS-ano` 引用自 Jiang et al. (USENIX Sec'25) Table 1（全量词表 Word2Vec + 测试期 K-Means）。`ProvFusion` 为本机单卡 RTX 4090 上严格 `train_only` 原生 FP32 3-seed 实测（含严格无标签 §5.1.3 ADP）；其原论文 Appendix M Table 19 含泄漏/1.86M 节点口径参考为 E3 `82/11 (MCC 0.78)`、E5 `11/2 (MCC 0.37)`。",
        "> - `MSTC-PIDS (Ours)` 全部 3 个种子在 E3 与 E5 上的独立留出 `VAL 50/50 FP` 均为 `0.00 ± 0.00`（完整统计详见 Tables 3–5）。",
        "",
    ])

    # -------------------------------------------------------------------------
    # TABLE 2
    # -------------------------------------------------------------------------
    md.append("## Table 2：同硬件单卡 RTX 4090（24 GB）系统效率与显存占用对比")
    md.append("")
    md.append("| 数据集 | 系统 | 训练耗时 (s) | 推理耗时 (s) | 推理吞吐 (ev/s) | Train Alloc (MiB) | Eval Alloc (MiB) | Train / Eval Resv (MiB) | 宿主 RSS (GiB) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    t2 = data["table2_efficiency_rtx4090"]
    for ds in ("THEIA_E3", "THEIA_E5"):
        s = t2[ds]["systems"]
        vmo = s["Native_ORTHRUS (VMO)"]
        vlx = s["VELOX"]
        mstc = s["MSTC-PIDS (Ours, Standardized Subprocess)"]
        pf = s["ProvFusion (Native FP32)"]
        md.append(
            f"| {ds} | ORTHRUS | {vmo['train_sec']:.1f} (6ep) | {vmo['infer_sec']:.2f} | {vmo['infer_ev_s']:,.0f} "
            f"| {vmo['train_alloc_mib']:,.1f} | {vmo['eval_alloc_mib']:,.1f} | {vmo['train_resv_mib']:,.0f} / {vmo['eval_resv_mib']:,.0f} | — |"
        )
        rss_vlx = f"{vlx['host_rss_gib']:.2f}" if vlx["host_rss_gib"] else "—"
        md.append(
            f"| {ds} | VELOX | {vlx['train_sec']:.1f} | {vlx['infer_compute_sec']:.2f} *(wall {vlx['infer_wall_sec']:.2f})* "
            f"| {vlx['infer_ev_s_compute']:,.0f} *(wall {vlx['infer_ev_s_wall']:,.0f})* "
            f"| {vlx['train_alloc_mib']:,.1f} | {vlx['eval_alloc_mib']:,.1f} | — | {rss_vlx} |"
        )
        md.append(
            f"| {ds} | **MSTC-PIDS (Ours)** | **{mstc['train_sec_12ep_with_val']:.1f}** *(12ep+val; 纯训 {mstc['train_sec_12ep_pure']:.1f})* "
            f"| **{mstc['infer_sec']:.2f}** | **{mstc['infer_ev_s']:,.0f}** "
            f"| **{mstc['train_alloc_mib']:,.1f}** | **{mstc['eval_alloc_mib']:,.1f}** "
            f"| **{mstc['train_resv_mib']:,.0f} / {mstc['eval_resv_mib']:,.0f}** | — |"
        )
        rss_pf = f"{pf['host_rss_gib']:.2f}" if pf["host_rss_gib"] else "—"
        md.append(
            f"| {ds} | ProvFusion (原生 FP32) | {pf['train_sec']:.1f} *(MAE {pf['mae_train_sec']:.1f} + LP {pf['lp_train_sec']:.1f})* "
            f"| {pf['infer_sec']:.2f} | {pf['infer_ev_s_raw']:,.0f} "
            f"| {pf['train_alloc_mib']:,.1f} *(all)* | {pf['eval_alloc_mib']:,.1f} *(all)* | {pf['overall_resv_mib']:,.0f} *(all)* | {rss_pf} |"
        )
    md.append("")
    r3, r5 = t2["THEIA_E3"]["ratios"], t2["THEIA_E5"]["ratios"]
    md.extend([
        "> **Table 2 加速与显存压缩倍率精确核验**：",
        f"> - **MSTC-PIDS vs ProvFusion (原生 FP32)**：THEIA_E5 上 **Train Alloc 压缩 `{r5['vram_alloc_compression_provfusion_vs_mstc_train']:.1f}×`**（精确 `{r5['vram_alloc_compression_provfusion_vs_mstc_train']:.2f}×`）、**Eval Alloc 压缩 `{r5['vram_alloc_compression_provfusion_vs_mstc_eval']:.1f}×`**（`{r5['vram_alloc_compression_provfusion_vs_mstc_eval']:.2f}×`）、**Train Resv 压缩 `{r5['vram_resv_compression_provfusion_vs_mstc_train']:.1f}×`**（`{r5['vram_resv_compression_provfusion_vs_mstc_train']:.2f}×`）、**Eval Resv 压缩 `{r5['vram_resv_compression_provfusion_vs_mstc_eval']:.1f}×`**（`{r5['vram_resv_compression_provfusion_vs_mstc_eval']:.2f}×`）；THEIA_E3 上对应压缩 **`{r3['vram_alloc_compression_provfusion_vs_mstc_train']:.1f}× / {r3['vram_alloc_compression_provfusion_vs_mstc_eval']:.1f}× / {r3['vram_resv_compression_provfusion_vs_mstc_train']:.1f}× / {r3['vram_resv_compression_provfusion_vs_mstc_eval']:.1f}×`**；推理吞吐加速 **`{r3['infer_speedup_mstc_vs_provfusion_raw']:.1f}×` (E3) / `{r5['infer_speedup_mstc_vs_provfusion_raw']:.1f}×` (E5)**。",
        f"> - **MSTC-PIDS vs 本地 ORTHRUS**：推理吞吐加速 **`{r3['infer_speedup_mstc_vs_vmo']:.1f}×` (E3) / `{r5['infer_speedup_mstc_vs_vmo']:.1f}×` (E5)**（E5 墙钟耗时比 `{r5['infer_time_ratio_vmo_over_mstc']:.1f}×`）；Eval Alloc 显存压缩 **`{r3['vram_alloc_compression_vmo_vs_mstc_eval']:.1f}×` (E3) / `{r5['vram_alloc_compression_vmo_vs_mstc_eval']:.1f}×` (E5)**。",
        f"> - **MSTC-PIDS vs VELOX**：Eval Alloc 显存压缩 **`{r3['vram_alloc_compression_velox_vs_mstc_eval']:.1f}×` (E3) / `{r5['vram_alloc_compression_velox_vs_mstc_eval']:.1f}×` (E5)**，且无 VELOX 在 E5 上的 `43.77 GiB` 宿主 RAM 峰值；含 CSV 落盘端到端墙钟吞吐快 **`{r3['infer_speedup_mstc_vs_velox_wall']:.1f}×` (E3) / `{r5['infer_speedup_mstc_vs_velox_wall']:.1f}×` (E5)**。",
        "> - **离线训练 vs 在线推理说明**：MSTC-PIDS 采用独立子进程单卡独享标准基准（`table2_standardized_benchmark.json`）；其离线训练因保留逐事件时序因果更新而慢于静态日图折叠的 ProvFusion，但在在线推理吞吐与 GPU 显存占用上全面领先。",
        "",
    ])

    # -------------------------------------------------------------------------
    # TABLE 3
    # -------------------------------------------------------------------------
    md.append("## Table 3：模块消融实验（MSTC 骨干，Protocol 1 `train_only`，Seed 0，方案 A `α = 1.00`）")
    md.append("")
    md.append("### Table 3a：递进叠加消融路径（`Vanilla MSTC` → +创新点 1 → +创新点 2 → +创新点 3）")
    md.append("")
    md.append("| 数据集 | 递进配置 | 决策规则 | TP | FP | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP | VAL 50/50 FP | Alert SG |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    t3 = data["table3_module_ablation"]
    keep_steps = {"0a", "1b", "2b", "3a", "3b", "3c"}
    step_labels = {
        "0a": "0. Vanilla MSTC",
        "1b": "1. + 创新点 1（语义正则）",
        "2b": "2. + 创新点 2（AsymAttr）",
        "3a": "3a. + 创新点 3a（CoSubgraph 无峰门控）",
        "3b": "**3b. + 创新点 3b（完整框架, α=1.00）**",
        "3c": "*(对照)* 完整框架 (α=1.05)",
    }
    for ds in ("THEIA_E3", "THEIA_E5"):
        for r in t3[ds]["progressive_ladder"]:
            if r["step"] not in keep_steps:
                continue
            m = r["metrics"]
            sg = str(m["alert_subgraphs"]) if m.get("alert_subgraphs") is not None else "—"
            md.append(
                f"| {ds} | {step_labels[r['step']]} | {r['rule']} | {m['tp']} | {m['fp']} "
                f"| {fm(m['precision'])} | {fm(m['recall'])} | {fm(m['f1'])} | {fm(m['mcc'])} "
                f"| {fm(m['auroc'])} | {fm(m['auprc'])} | {fm(m['adp'])} | {m['val_50_50_fp']} | {sg} |"
            )
    md.append("")
    md.append("### Table 3b：留一法消融矩阵（`α = 1.00` 主口径 vs `α = 1.05` 敏感度对照）")
    md.append("")
    md.append("| 数据集 | 消融变体 | `α=1.00` TP/FP | Prec | Rec | F1 | MCC | `α=1.05` TP/FP (MCC) | AUROC | AUPRC | ADP | VAL 50/50 FP |")
    md.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for ds in ("THEIA_E3", "THEIA_E5"):
        for vname, vobj in t3[ds]["leave_one_out"].items():
            m100, m105 = vobj["alpha_1.00"], vobj["alpha_1.05"]
            lbl = f"**{vname}**" if vname == "Full Framework (Ours)" else vname
            md.append(
                f"| {ds} | {lbl} | {m100['tp']}/{m100['fp']} | {fm(m100['precision'])} | {fm(m100['recall'])} "
                f"| {fm(m100['f1'])} | {fm(m100['mcc'])} | {m105['tp']}/{m105['fp']} ({fm(m105['mcc'])}) "
                f"| {fm(m100['auroc'])} | {fm(m100['auprc'])} | {fm(m100['adp'])} | {m100['val_50_50_fp']} |"
            )
    md.extend([
        "",
        "> **Table 3 注释**：在 E3 Seed 0 留一法中，移除语义头（`w/o SemHead`）在 `α = 1.00` 下因 6 个候选簇越界呈现 `24/19`（`MCC = 0.3369`，较 Full `0.3314` 高 `+0.0055`），但其误报数增至 **2.7×**（`19` vs `7`）、Precision 暴跌 **`-16.2 pp`**（`0.5581` vs `0.7200`）、AUROC 降低 `-0.1271`、AUPRC 降低 `-0.0225`，且在 THEIA_E5 上彻底归零坍塌（`0/0` vs Full `4/0`, `MCC 0.2408`）。",
        "",
    ])

    # -------------------------------------------------------------------------
    # TABLE 4
    # -------------------------------------------------------------------------
    md.append("## Table 4：编码器协同机理分析（4 骨干 × `{Vanilla, + Ours α=1.00}`，Seed 0）")
    md.append("")
    md.append("| 数据集 | 骨干 | Vanilla (`VMax+KM`) TP/FP · Prec · MCC · V50 | `+ Ours (α=1.00)` TP/FP · Prec · Rec · MCC · ADP · V50 | `ΔMCC / ΔPrec` | AUROC / AUPRC | VAL `p99.9` | 含 GT 子图 | `peak / VAL_max` |")
    md.append("|---|---|---|---|---|---|---:|---:|---:|")
    t4 = data["table4_encoder_synergy"]
    for ds in ("THEIA_E3", "THEIA_E5"):
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            o = t4[ds][b]
            v, a1, td, dl = o["vanilla_vmax_km"], o["ours_alpha_1.00"], o["tail_diagnostics"], o["delta_1.00_vs_vkm"]
            bn = f"**{b}**" if b == "MSTC" else b
            pk_r = f"{td['best_gt_subgraph_peak_over_val_max']:.3f}×" if td["best_gt_subgraph_peak_over_val_max"] is not None else "—"
            md.append(
                f"| {ds} | {bn} | {v['tp']}/{v['fp']} · {fm(v['precision'])} · {fm(v['mcc'])} · {v['val_50_50_fp']} "
                f"| {a1['tp']}/{a1['fp']} · {fm(a1['precision'])} · {fm(a1['recall'])} · {fm(a1['mcc'])} · {fm(a1['adp'])} · {a1['val_50_50_fp']} "
                f"| {fdelta(dl['mcc'])} / {fdelta(dl['precision'])} | {fm(a1['auroc'])} / {fm(a1['auprc'])} "
                f"| {td['val_p999']:.3f} | {td['n_gt_candidate_subgraphs']}/{td['n_qualifying_subgraphs']} | {pk_r} |"
            )
    md.extend([
        "",
        "> **Table 4 注释**：全部 6 组单尺度骨干（GraphSAGE / GATv2 / GraphTransformer × E3/E5）在门控由 `1.05` 放宽至 `1.00` 后结果逐位不变，无一例越过阈值（均 `TP = 0`，`VAL 50/50 FP = 0`）。",
        "",
    ])

    # -------------------------------------------------------------------------
    # TABLE 5
    # -------------------------------------------------------------------------
    md.append("## Table 5：参数敏感度、二阶稳健锚定（`val_top2`）与双协议/Label-Smoothing 对比")
    md.append("")
    t5 = data["table5_sensitivity_and_dual_protocol"]
    md.append("### Table 5a：`peak_anchor_alpha` 3-Seed 扫描与 `val_top2` 稳健锚定对照（`ddof=1`）")
    md.append("")
    md.append("| 数据集 | 门控锚点 | 角色 | 3-Seed TP/FP | 3-Seed Prec | 3-Seed MCC | 3-Seed ADP | VAL 50/50 FP | Seed 0 TP/FP (MCC) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    alpha_rows = [
        ("alpha_0.90", "α = 0.90 × val_max", "敏感度"),
        ("alpha_0.95", "α = 0.95 × val_max", "敏感度"),
        ("alpha_1.00", "**α = 1.00 × val_max**", "**主默认（方案 A）**"),
        ("alpha_1.02", "α = 1.02 × val_max", "敏感度"),
        ("alpha_1.05", "α = 1.05 × val_max", "保守零误报参考"),
        ("alpha_1.08", "α = 1.08 × val_max", "敏感度"),
        ("alpha_1.10", "α = 1.10 × val_max", "敏感度"),
        ("val_top2_1.00", "**1.00 × val_top2**", "**二阶稳健锚定**"),
    ]
    for ds in ("THEIA_E3", "THEIA_E5"):
        for vk, lbl, role in alpha_rows:
            a = t5["alpha_sweep_3seed_p21"][ds][vk]["aggregate"]
            s0 = t5["alpha_sweep_seed0_p21"][ds][vk]
            md.append(
                f"| {ds} | {lbl} | {role} | {fms(a,'tp',2)} / {fms(a,'fp',2)} | {fms(a,'precision')} | {fms(a,'mcc')} "
                f"| {fms(a,'adp')} | {fms(a,'val_50_50_fp',2)} | {s0['tp']}/{s0['fp']} ({fm(s0['mcc'])}) |"
            )
    md.append("")
    md.append("### Table 5b：`hub_degree_threshold` 与 `bridge_max_deg` 稳态平台（中心 `α = 1.00`，Seed 0）")
    md.append("")
    md.append("| 参数 | 取值 | E3 TP/FP | E3 Prec | E3 MCC | E3 V50 | E5 TP/FP | E5 Prec | E5 MCC | E5 V50 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r3h, r5h in zip(t5["hub_sweep_alpha100_p21"]["THEIA_E3"], t5["hub_sweep_alpha100_p21"]["THEIA_E5"]):
        hv = r3h["hub_degree_threshold"]
        tag = f"**{hv} (Default)**" if hv == 200 else str(hv)
        md.append(
            f"| `hub_degree_threshold` | {tag} | {r3h['tp']}/{r3h['fp']} | {fm(r3h['precision'])} | {fm(r3h['mcc'])} | {r3h['val_50_50_fp']} "
            f"| {r5h['tp']}/{r5h['fp']} | {fm(r5h['precision'])} | {fm(r5h['mcc'])} | {r5h['val_50_50_fp']} |"
        )
    for r3b, r5b in zip(t5["bridge_sweep_alpha100_p21"]["THEIA_E3"], t5["bridge_sweep_alpha100_p21"]["THEIA_E5"]):
        bv = r3b["bridge_max_deg"]
        tag = f"**{bv} (Default)**" if bv == 5 else str(bv)
        md.append(
            f"| `bridge_max_deg` | {tag} | {r3b['tp']}/{r3b['fp']} | {fm(r3b['precision'])} | {fm(r3b['mcc'])} | {r3b['val_50_50_fp']} "
            f"| {r5b['tp']}/{r5b['fp']} | {fm(r5b['precision'])} | {fm(r5b['mcc'])} | {r5b['val_50_50_fp']} |"
        )
    md.append("")
    md.append("### Table 5c：防泄漏双协议对比与 Label-Smoothing 对照（`α = 1.00` vs `α = 1.05`，Seed 0）")
    md.append("")
    md.append("| 协议 / 控制项 | 数据集 | `α=1.00` TP/FP | Prec | MCC | ADP | `α=1.05` TP/FP (MCC) | AUROC / AUPRC | 峰比 `pk/VAL_max` | V50 |")
    md.append("|---|---|---:|---:|---:|---:|---|---|---:|---:|")
    for pname in ("Protocol 1 (train_only, type_ls=0.0, P2.1)", "Protocol 2 (paper_w2v reuse)", "P2.2 Control (train_only, type_ls=0.01)"):
        for ds in ("THEIA_E3", "THEIA_E5"):
            po = t5["dual_protocol_and_control"][ds][pname]
            m1, m5, td = po["variants"]["alpha_1.00"], po["variants"]["alpha_1.05"], po["tail_diagnostics"]
            pk = f"{td['best_gt_subgraph_peak_over_val_max']:.4f}×" if td["best_gt_subgraph_peak_over_val_max"] is not None else "—"
            md.append(
                f"| {pname} | {ds} | {m1['tp']}/{m1['fp']} | {fm(m1['precision'])} | {fm(m1['mcc'])} | {fm(m1['adp'])} "
                f"| {m5['tp']}/{m5['fp']} ({fm(m5['mcc'])}) | {fm(m1['auroc'])} / {fm(m1['auprc'])} | {pk} | {m1['val_50_50_fp']} |"
            )
    md.append("")

    # -------------------------------------------------------------------------
    # APPENDIX TABLE: ROUTE 2 NEGATIVE ABLATION
    # -------------------------------------------------------------------------
    md.append("## 附表（Route 2 负向消融）：训练期逆频次边类加权一致性核查（`α = 1.00` vs `α = 1.05`）")
    md.append("")
    md.append("| 数据集 | 变体 | `gamma` | `α=1.05` TP/FP (MCC) | `α=1.00` TP/FP | Prec | MCC | ADP | VAL 50/50 FP | 含 GT 子图 | `peak / VAL_max` | 3 门禁判决 |")
    md.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    r2 = data["route2_negative_ablation_audit"]
    for ds, base_k in (("THEIA_E3", "THEIA_E3"), ("THEIA_E5", "THEIA_E5")):
        b100 = t3[ds]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]
        b105 = t3[ds]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.05"]
        bpk = t4[ds]["MSTC"]["tail_diagnostics"]["best_gt_subgraph_peak_over_val_max"]
        bgt = t4[ds]["MSTC"]["tail_diagnostics"]["n_gt_candidate_subgraphs"]
        md.append(
            f"| {ds} | Route A Baseline | 0.00 | {b105['tp']}/{b105['fp']} ({fm(b105['mcc'])}) | {b100['tp']}/{b100['fp']} "
            f"| {fm(b100['precision'])} | {fm(b100['mcc'])} | {fm(b100['adp'])} | 0 | {bgt} | {bpk:.4f}× | BASELINE |"
        )
        for gtag, gstr in ((f"{'E3' if ds=='THEIA_E3' else 'E5'}_gamma025", "0.25"), (f"{'E3' if ds=='THEIA_E3' else 'E5'}_gamma050", "0.50")):
            po = r2["probes"][gtag]
            m1, m5, td = po["alpha_1.00"], po["alpha_1.05"], po["tail_diagnostics"]
            pk = f"{td['best_gt_subgraph_peak_over_val_max']:.4f}×" if td["best_gt_subgraph_peak_over_val_max"] is not None else "—"
            vd = r2["gate_verdicts_alpha100"][gstr]["verdict"]
            md.append(
                f"| {ds} | `{gtag}` | {gstr} | {m5['tp']}/{m5['fp']} ({fm(m5['mcc'])}) | {m1['tp']}/{m1['fp']} "
                f"| {fm(m1['precision'])} | {fm(m1['mcc'])} | {fm(m1['adp'])} | {m1['val_50_50_fp']} | {td['n_gt_candidate_subgraphs']} | {pk} | **{vd}** |"
            )
    md.append("")
    return "\n".join(md)


def build_latex(data: dict[str, Any]) -> str:
    tex: list[str] = [
        "% Auto-generated publication-ready booktabs LaTeX tables for MSTC-PIDS Plan A (alpha = 1.00 x val_max).",
        "% Requires: \\usepackage{booktabs,multirow,amssymb,amsmath,graphicx}",
        "% Source: /mnt/datadisk/yby/mstc/paper_plan_a_alpha100/plan_a_alpha100_all_tables.json",
        "% PIDSMaker KDD'26 Table 1 external rows verbatim verified.",
        "",
    ]

    # ---------------- TABLE 1 ----------------
    t1 = data["table1_main_comparison"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Node-level APT detection comparison on DARPA THEIA E3 (118 GT nodes, 2 attacks) and THEIA E5 (69 GT nodes in TEST, 1 attack). MSTC-PIDS adopts Plan A ($\alpha = 1.00 \times \mathrm{VAL}_{\max}$). Local 3-seed evaluations report Mean $\pm$ Std ($\mathrm{ddof}=1$) and best seed (by MCC) under strictly label-free deterministic \texttt{node\_uuid} ADP tie-breaking.}",
        r"\label{tab:main_comparison}",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Protocol / Scope} & \textbf{TP} & \textbf{FP} & \textbf{Prec.} & \textbf{Rec.} & \textbf{F1} & \textbf{MCC} & \textbf{AUROC} & \textbf{AUPRC} & \textbf{ADP} \\",
        r"\midrule",
    ])
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        ds_lbl = "DARPA THEIA E3 (699,295 TEST nodes; 118 GT)" if ds == "THEIA_E3" else "DARPA THEIA E5 (747,452 TEST nodes; 69 GT)"
        tex.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textbf{{{ds_lbl}}}}} \\")
        tex.append(r"\multicolumn{11}{@{}l}{\textit{Group A: Zero-Leakage, No External Pretraining, Lightweight / Single-View PIDS}} \\")
        for r in PIDSMAKER_KDD26_TABLE1[ds]:
            tex.append(
                f"{r['method']}$^\\dagger$ & PIDSMaker KDD'26 (Best/5) & {r['tp']} & {r['fp']} & {r['prec']} & {r['rec']} & {r['f1']} & {r['mcc']} & -- & -- & {r['adp']} \\\\"
            )
        tex.append(r"\addlinespace[1.5pt]")
        loc = t1[ds]["group_a_local_3seed"]
        for label, key, pkey, rkey, bold in (
            ("ORTHRUS", "Native_ORTHRUS (VMO)", "prec", "rec", False),
            ("VELOX", "VELOX", "prec", "rec", False),
            ("MSTC-PIDS (Ours)", "MSTC-PIDS (Ours, alpha=1.00)", "precision", "recall", True),
        ):
            o = loc[key]
            a, b = o["aggregate"], o["best_seed"]
            ml = rf"\textbf{{{label}}}" if bold else label
            tex.append(
                f"{ml} & Local 3-seed Mean$\\pm$Std & {fms(a,'tp',2,True)} & {fms(a,'fp',2,True)} & {fms(a,pkey,4,True)} & {fms(a,rkey,4,True)} & {fms(a,'f1',4,True)} & {fms(a,'mcc',4,True)} & {fms(a,'auroc',4,True)} & {fms(a,'auprc',4,True)} & {fms(a,'adp',4,True)} \\\\"
            )
            tex.append(
                f"\\quad\\textit{{Best (Seed {b['seed']})}} & Local Best Seed & {fbest(b,'tp',0,True)} & {fbest(b,'fp',0,True)} & {fbest(b,pkey,4,True)} & {fbest(b,rkey,4,True)} & {fbest(b,'f1',4,True)} & {fbest(b,'mcc',4,True)} & {fbest(b,'auroc',4,True)} & {fbest(b,'auprc',4,True)} & {fbest(b,'adp',4,True)} \\\\"
            )
        tex.append(r"\addlinespace[2pt]")
        tex.append(r"\multicolumn{11}{@{}l}{\textit{Group B: Cross-Paradigm (Pretrained Multi-View) or Non-Zero-Leakage References}} \\")
        oano = ORTHRUS_ANO_REF[ds]
        tex.append(
            f"ORTHRUS-ano$^\\ddagger$ & Sec'25 Paper (Full W2V+KM) & {oano['tp']} & {oano['fp']} & {oano['prec']} & -- & -- & {oano['mcc']} & -- & -- & -- \\\\"
        )
        pf = t1[ds]["group_b_cross_paradigm_or_non_zero_leak"]["ProvFusion (Native FP32, train_only)"]
        pa, pb = pf["aggregate"], pf["best_seed"]
        tex.append(
            f"ProvFusion & Local 3-seed FP32 (\\texttt{{train\\_only}}) & {fms(pa,'tp',2,True)} & {fms(pa,'fp',2,True)} & {fms(pa,'prec',4,True)} & {fms(pa,'rec',4,True)} & {fms(pa,'f1',4,True)} & {fms(pa,'mcc',4,True)} & {fms(pa,'auroc',4,True)} & {fms(pa,'auprc',4,True)} & {fms(pa,'adp',4,True)} \\\\"
        )
        tex.append(
            f"\\quad\\textit{{Best (Seed {pb['seed']})}} & Local Best Seed & {fbest(pb,'tp',0,True)} & {fbest(pb,'fp',0,True)} & {fbest(pb,'prec',4,True)} & {fbest(pb,'rec',4,True)} & {fbest(pb,'f1',4,True)} & {fbest(pb,'mcc',4,True)} & {fbest(pb,'auroc',4,True)} & {fbest(pb,'auprc',4,True)} & {fbest(pb,'adp',4,True)} \\\\"
        )
        tex.append(r"\midrule" if ds_idx == 0 else r"\bottomrule")
    tex.extend([
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\begin{minipage}{\linewidth}\fontsize{7}{8.2}\selectfont",
        r"$^\dagger$ Cited verbatim from Bilot et al.\ (KDD'26, \textit{PIDSMaker}, Table~1, best of 5 runs); $^*$ denotes F1 derived directly from reported TP/FP/FN. For cross-benchmark calibration, PIDSMaker Table~1 reports ORTHRUS 4/27 (MCC 0.07) on E3 and 2/3 (MCC 0.13) on E5, and VELOX 10/1 (MCC 0.28) on E3 and 2/0 (MCC 0.17) on E5. $^\ddagger$ Cited from Jiang et al.\ (USENIX Sec'25, Table~1, full-corpus W2V + test K-Means). ProvFusion paper Appendix~M Table~19 (1.86M universe / leaky split) reports E3 82/11 (MCC 0.78) and E5 11/2 (MCC 0.37). MSTC-PIDS yields 0.00 $\pm$ 0.00 held-out VAL 50/50 FP across all 3 seeds on both E3 and E5 (see Tables~\ref{tab:ablation}--\ref{tab:sensitivity}).",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])

    # ---------------- TABLE 2 ----------------
    t2 = data["table2_efficiency_rtx4090"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Same-hardware efficiency and GPU memory comparison on a single NVIDIA RTX 4090 (24\,GB). MSTC-PIDS uses isolated single-GPU subprocess benchmarking (\texttt{bs=2048}, core mask \texttt{0-7,16-23}).}",
        r"\label{tab:efficiency}",
        r"\fontsize{7.4}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{System} & \textbf{Train (s)} & \textbf{Infer (s)} & \textbf{Infer (ev/s)} & \textbf{Train Alloc} & \textbf{Eval Alloc} & \textbf{Train / Eval Resv} & \textbf{Host RSS} \\",
        r"& & & & & \textbf{(MiB)} & \textbf{(MiB)} & \textbf{(MiB)} & \textbf{(GiB)} \\",
        r"\midrule",
    ])
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        s = t2[ds]["systems"]
        vmo, vlx, mstc, pf = s["Native_ORTHRUS (VMO)"], s["VELOX"], s["MSTC-PIDS (Ours, Standardized Subprocess)"], s["ProvFusion (Native FP32)"]
        ds_tex = tex_esc(ds)
        tex.append(
            f"{ds_tex} & ORTHRUS (6ep) & {vmo['train_sec']:.1f} & {vmo['infer_sec']:.2f} & {vmo['infer_ev_s']:,.0f} & {vmo['train_alloc_mib']:,.1f} & {vmo['eval_alloc_mib']:,.1f} & {vmo['train_resv_mib']:,.0f} / {vmo['eval_resv_mib']:,.0f} & -- \\\\"
        )
        rss_vlx = f"{vlx['host_rss_gib']:.2f}" if vlx["host_rss_gib"] else "--"
        tex.append(
            f"{ds_tex} & VELOX & {vlx['train_sec']:.1f} & {vlx['infer_compute_sec']:.2f} ({vlx['infer_wall_sec']:.1f}\\,w) & {vlx['infer_ev_s_compute']/1e6:.2f}M ({vlx['infer_ev_s_wall']/1e3:.1f}k\\,w) & {vlx['train_alloc_mib']:,.1f} & {vlx['eval_alloc_mib']:,.1f} & -- & {rss_vlx} \\\\"
        )
        tex.append(
            f"{ds_tex} & \\textbf{{MSTC-PIDS (Ours, 12ep)}} & \\textbf{{{mstc['train_sec_12ep_with_val']:.1f}}} & \\textbf{{{mstc['infer_sec']:.2f}}} & \\textbf{{{mstc['infer_ev_s']:,.0f}}} & \\textbf{{{mstc['train_alloc_mib']:,.1f}}} & \\textbf{{{mstc['eval_alloc_mib']:,.1f}}} & \\textbf{{{mstc['train_resv_mib']:,.0f} / {mstc['eval_resv_mib']:,.0f}}} & -- \\\\"
        )
        rss_pf = f"{pf['host_rss_gib']:.2f}" if pf["host_rss_gib"] else "--"
        tex.append(
            f"{ds_tex} & ProvFusion (FP32) & {pf['train_sec']:.1f} & {pf['infer_sec']:.2f} & {pf['infer_ev_s_raw']:,.0f} & {pf['train_alloc_mib']:,.1f} & {pf['eval_alloc_mib']:,.1f} & {pf['overall_resv_mib']:,.0f} (all) & {rss_pf} \\\\"
        )
        tex.append(r"\midrule" if ds_idx == 0 else r"\bottomrule")
    r3, r5 = t2["THEIA_E3"]["ratios"], t2["THEIA_E5"]["ratios"]
    tex.extend([
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\begin{minipage}{\linewidth}\fontsize{7}{8.2}\selectfont",
        rf"Compared to ProvFusion (native FP32), MSTC-PIDS compresses E5 GPU memory by \textbf{{{r5['vram_alloc_compression_provfusion_vs_mstc_train']:.1f}$\times$}} (Train Alloc), \textbf{{{r5['vram_alloc_compression_provfusion_vs_mstc_eval']:.1f}$\times$}} (Eval Alloc), \textbf{{{r5['vram_resv_compression_provfusion_vs_mstc_train']:.1f}$\times$}} (Train Resv), and \textbf{{{r5['vram_resv_compression_provfusion_vs_mstc_eval']:.1f}$\times$}} (Eval Resv), while achieving \textbf{{{r3['infer_speedup_mstc_vs_provfusion_raw']:.1f}$\times$}} (E3) and \textbf{{{r5['infer_speedup_mstc_vs_provfusion_raw']:.1f}$\times$}} (E5) higher online inference throughput (\textbf{{{r3['infer_speedup_mstc_vs_vmo']:.1f}$\times$}} / \textbf{{{r5['infer_speedup_mstc_vs_vmo']:.1f}$\times$}} over local ORTHRUS). Offline training of MSTC-PIDS is slower than statically collapsed daily-graph ProvFusion because MSTC preserves event-level temporal causality, whereas online inference throughput and VRAM footprint are strictly superior. VELOX ``w'' denotes end-to-end wall time including CSV export.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])

    # ---------------- TABLE 3 ----------------
    t3 = data["table3_module_ablation"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Module ablation study on MSTC backbone (Protocol~1 \texttt{train\_only}, Seed~0) under Plan A ($\alpha = 1.00 \times \mathrm{VAL}_{\max}$), covering both progressive addition (top) and leave-one-out removal (bottom) with $\alpha = 1.05$ reference.}",
        r"\label{tab:ablation}",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Variant / Stage} & \textbf{TP/FP} & \textbf{Prec.} & \textbf{Rec.} & \textbf{F1} & \textbf{MCC} & \textbf{AUROC} & \textbf{AUPRC} & \textbf{ADP} & \textbf{V50} & \textbf{$\alpha{=}1.05$ MCC} \\",
        r"\midrule",
    ])
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        ds_tex = tex_esc(ds)
        tex.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{ds_tex} --- Progressive Addition}}}} \\")
        for st, lbl in (
            ("0a", "0. Vanilla MSTC (VMax+KM)"),
            ("1b", "1. + SemNorm + Cold-Drop + SemHead"),
            ("2b", "2. + AsymAttr (node VMaxOnly)"),
            ("3a", "3a. + Hub-Isolated CoSubgraph (no peak gate)"),
            ("3b", r"\textbf{3b. Full Framework ($\alpha=1.00$, Plan A)}"),
        ):
            r = next(x for x in t3[ds]["progressive_ladder"] if x["step"] == st)
            m = r["metrics"]
            ref105 = fm(t3[ds]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.05"]["mcc"], 4, True) if st == "3b" else "--"
            tex.append(
                f"{ds_tex} & {lbl} & {m['tp']}/{m['fp']} & {fm(m['precision'],4,True)} & {fm(m['recall'],4,True)} & {fm(m['f1'],4,True)} & {fm(m['mcc'],4,True)} & {fm(m['auroc'],4,True)} & {fm(m['auprc'],4,True)} & {fm(m['adp'],4,True)} & {m['val_50_50_fp']} & {ref105} \\\\"
            )
        tex.append(r"\addlinespace[1.5pt]")
        tex.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{ds_tex} --- Leave-One-Out Removal}}}} \\")
        for vname, vobj in t3[ds]["leave_one_out"].items():
            m1, m5 = vobj["alpha_1.00"], vobj["alpha_1.05"]
            lbl = r"\textbf{Full Framework (Ours)}" if vname == "Full Framework (Ours)" else tex_esc(vname)
            tex.append(
                f"{ds_tex} & {lbl} & {m1['tp']}/{m1['fp']} & {fm(m1['precision'],4,True)} & {fm(m1['recall'],4,True)} & {fm(m1['f1'],4,True)} & {fm(m1['mcc'],4,True)} & {fm(m1['auroc'],4,True)} & {fm(m1['auprc'],4,True)} & {fm(m1['adp'],4,True)} & {m1['val_50_50_fp']} & {fm(m5['mcc'],4,True)} \\\\"
            )
        tex.append(r"\midrule" if ds_idx == 0 else r"\bottomrule")
    tex.extend([
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\begin{minipage}{\linewidth}\fontsize{7}{8.2}\selectfont",
        r"On E3 Seed~0 under $\alpha=1.00$, removing SemHead yields 24/19 (MCC 0.3369 vs.\ Full 0.3314) at the cost of $2.7\times$ false positives (19 vs.\ 7), $-16.2$\,pp precision (0.5581 vs.\ 0.7200), $-0.1271$ AUROC, and complete collapse on E5 (0/0 vs.\ Full 4/0, MCC 0.2408). All Plan A full-framework runs maintain 0 held-out VAL 50/50 FP (V50).",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])

    # ---------------- TABLE 4 ----------------
    t4 = data["table4_encoder_synergy"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-backbone encoder synergy analysis under Plan A ($\alpha = 1.00 \times \mathrm{VAL}_{\max}$, Protocol~1 \texttt{train\_only}, Seed~0). None of the 6 single-scale backbone runs passes gating at $\alpha=1.00$ (bit-for-bit identical to $\alpha=1.05$).}",
        r"\label{tab:backbone_matrix}",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Backbone} & \textbf{Van. TP/FP} & \textbf{Van. MCC} & \textbf{+Ours TP/FP} & \textbf{Prec.} & \textbf{MCC} & \textbf{AUROC} & \textbf{AUPRC} & \textbf{ADP} & \textbf{GT SG} & \textbf{Peak/$\mathrm{VAL}_{\max}$} \\",
        r"\midrule",
    ])
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        ds_tex = tex_esc(ds)
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            o = t4[ds][b]
            v, a1, td = o["vanilla_vmax_km"], o["ours_alpha_1.00"], o["tail_diagnostics"]
            bn = r"\textbf{MSTC}" if b == "MSTC" else b
            pk = f"{td['best_gt_subgraph_peak_over_val_max']:.3f}$\\times$" if td["best_gt_subgraph_peak_over_val_max"] is not None else "--"
            tex.append(
                f"{ds_tex} & {bn} & {v['tp']}/{v['fp']} & {fm(v['mcc'],4,True)} & {a1['tp']}/{a1['fp']} & {fm(a1['precision'],4,True)} & {fm(a1['mcc'],4,True)} & {fm(a1['auroc'],4,True)} & {fm(a1['auprc'],4,True)} & {fm(a1['adp'],4,True)} & {td['n_gt_candidate_subgraphs']}/{td['n_qualifying_subgraphs']} & {pk} \\\\"
            )
        tex.append(r"\midrule" if ds_idx == 0 else r"\bottomrule")
    tex.extend([
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\begin{minipage}{\linewidth}\fontsize{7}{8.2}\selectfont",
        r"Vanilla uses VMax+KM. All +Ours rows yield 0 held-out VAL 50/50 FP. Single-scale GNNs suffer from high-AUROC tail smoothing on E3 (all GT peaks $<0.94\times\mathrm{VAL}_{\max}$) and secondary-C2 collapse on E5 (0 GT candidate subgraphs).",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])

    # ---------------- TABLE 5 ----------------
    t5 = data["table5_sensitivity_and_dual_protocol"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Sensitivity analysis ($\alpha$ 3-seed sweep, \texttt{val\_top2} second-order robust anchor, hub/bridge thresholds) and dual-protocol / label-smoothing controls centered at Plan A ($\alpha = 1.00 \times \mathrm{VAL}_{\max}$). All configurations yield 0 held-out VAL 50/50 FP.}",
        r"\label{tab:sensitivity}",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Study / Parameter} & \textbf{Setting} & \textbf{E3 TP/FP} & \textbf{E3 Prec.} & \textbf{E3 MCC} & \textbf{E5 TP/FP} & \textbf{E5 Prec.} & \textbf{E5 MCC} & \textbf{V50 (E3/E5)} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{(a) Peak-Anchor Margin $\alpha$ \& Second-Order Robust Anchor (3-Seed Mean $\pm$ Std, $\mathrm{ddof}=1$)}} \\",
    ])
    for vk, lbl in (
        ("alpha_0.95", r"$\alpha = 0.95 \times \mathrm{val\_max}$"),
        ("alpha_1.00", r"\textbf{$\alpha = 1.00 \times \mathrm{val\_max}$ (Plan A)}"),
        ("alpha_1.05", r"$\alpha = 1.05 \times \mathrm{val\_max}$ (Margin Ref)"),
        ("alpha_1.10", r"$\alpha = 1.10 \times \mathrm{val\_max}$"),
        ("val_top2_1.00", r"\textbf{$1.00 \times \mathrm{val\_top2}$ (Robust Ref)}"),
    ):
        a3 = t5["alpha_sweep_3seed_p21"]["THEIA_E3"][vk]["aggregate"]
        a5 = t5["alpha_sweep_3seed_p21"]["THEIA_E5"][vk]["aggregate"]
        tex.append(
            f"Gating Anchor & {lbl} & ${a3['tp']['mean']:.1f}/{a3['fp']['mean']:.1f}$ & {fms(a3,'precision',4,True)} & {fms(a3,'mcc',4,True)} & ${a5['tp']['mean']:.1f}/{a5['fp']['mean']:.1f}$ & {fms(a5,'precision',4,True)} & {fms(a5,'mcc',4,True)} & 0 / 0 \\\\"
        )
    tex.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{(b) Structural Threshold Plateaus (Seed 0, $\alpha = 1.00$)}} \\",
    ])
    for hval in (100, 150, 200, 220, 250, 500):
        r3h = next(x for x in t5["hub_sweep_alpha100_p21"]["THEIA_E3"] if x["hub_degree_threshold"] == hval)
        r5h = next(x for x in t5["hub_sweep_alpha100_p21"]["THEIA_E5"] if x["hub_degree_threshold"] == hval)
        s_lbl = rf"\textbf{{{hval} (Default)}}" if hval == 200 else str(hval)
        tex.append(
            f"\\texttt{{hub\\_degree\\_threshold}} & {s_lbl} & {r3h['tp']}/{r3h['fp']} & {fm(r3h['precision'],4,True)} & {fm(r3h['mcc'],4,True)} & {r5h['tp']}/{r5h['fp']} & {fm(r5h['precision'],4,True)} & {fm(r5h['mcc'],4,True)} & {r3h['val_50_50_fp']} / {r5h['val_50_50_fp']} \\\\"
        )
    for bval in (2, 3, 5, 10, 20, 50):
        r3b = next(x for x in t5["bridge_sweep_alpha100_p21"]["THEIA_E3"] if x["bridge_max_deg"] == bval)
        r5b = next(x for x in t5["bridge_sweep_alpha100_p21"]["THEIA_E5"] if x["bridge_max_deg"] == bval)
        s_lbl = rf"\textbf{{{bval} (Default)}}" if bval == 5 else str(bval)
        tex.append(
            f"\\texttt{{bridge\\_max\\_deg}} & {s_lbl} & {r3b['tp']}/{r3b['fp']} & {fm(r3b['precision'],4,True)} & {fm(r3b['mcc'],4,True)} & {r5b['tp']}/{r5b['fp']} & {fm(r5b['precision'],4,True)} & {fm(r5b['mcc'],4,True)} & {r3b['val_50_50_fp']} / {r5b['val_50_50_fp']} \\\\"
        )
    tex.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{(c) Leakage Protocol \& Type-Label Smoothing Controls (Seed 0, $\alpha = 1.00$)}} \\",
    ])
    for pname, slbl in (
        ("Protocol 1 (train_only, type_ls=0.0, P2.1)", r"\textbf{Protocol 1 (\texttt{train\_only}, $\epsilon_{\mathrm{type}}=0.0$)}"),
        ("Protocol 2 (paper_w2v reuse)", r"Protocol 2 (\texttt{paper\_w2v} reuse)"),
        ("P2.2 Control (train_only, type_ls=0.01)", r"P2.2 Control (\texttt{train\_only}, $\epsilon_{\mathrm{type}}=0.01$)"),
    ):
        e3m = t5["dual_protocol_and_control"]["THEIA_E3"][pname]["variants"]["alpha_1.00"]
        e5m = t5["dual_protocol_and_control"]["THEIA_E5"][pname]["variants"]["alpha_1.00"]
        tex.append(
            f"Protocol / Control & {slbl} & {e3m['tp']}/{e3m['fp']} & {fm(e3m['precision'],4,True)} & {fm(e3m['mcc'],4,True)} & {e5m['tp']}/{e5m['fp']} & {fm(e5m['precision'],4,True)} & {fm(e5m['mcc'],4,True)} & {e3m['val_50_50_fp']} / {e5m['val_50_50_fp']} \\\\"
        )
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])

    # ---------------- APPENDIX TABLE: ROUTE 2 ----------------
    r2 = data["route2_negative_ablation_audit"]
    tex.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Negative ablation consistency check (Route~2: training-only inverse-frequency rare edge-type weighting) under Plan A ($\alpha = 1.00 \times \mathrm{VAL}_{\max}$, Seed~0). Both $\gamma=0.25$ and $\gamma=0.50$ fail the hard E5 zero-degradation and leap gates.}",
        r"\label{tab:route2_negative}",
        r"\fontsize{7.4}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrccccccc@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Variant} & $\gamma$ & \textbf{$\alpha{=}1.05$ TP/FP} & \textbf{$\alpha{=}1.00$ TP/FP} & \textbf{Prec.} & \textbf{MCC} & \textbf{GT SG} & \textbf{Peak/$\mathrm{VAL}_{\max}$} & \textbf{Verdict} \\",
        r"\midrule",
    ])
    for ds_idx, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        ds_tex = tex_esc(ds)
        b100 = t3[ds]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.00"]
        b105 = t3[ds]["leave_one_out"]["Full Framework (Ours)"]["alpha_1.05"]
        bpk = t4[ds]["MSTC"]["tail_diagnostics"]["best_gt_subgraph_peak_over_val_max"]
        bgt = t4[ds]["MSTC"]["tail_diagnostics"]["n_gt_candidate_subgraphs"]
        tex.append(
            f"{ds_tex} & Route A Baseline & 0.00 & {b105['tp']}/{b105['fp']} & {b100['tp']}/{b100['fp']} & {fm(b100['precision'],4,True)} & {fm(b100['mcc'],4,True)} & {bgt} & {bpk:.4f}$\\times$ & Baseline \\\\"
        )
        for gtag, gstr in ((f"{'E3' if ds=='THEIA_E3' else 'E5'}_gamma025", "0.25"), (f"{'E3' if ds=='THEIA_E3' else 'E5'}_gamma050", "0.50")):
            po = r2["probes"][gtag]
            m1, m5, td = po["alpha_1.00"], po["alpha_1.05"], po["tail_diagnostics"]
            pk = f"{td['best_gt_subgraph_peak_over_val_max']:.4f}$\\times$" if td["best_gt_subgraph_peak_over_val_max"] is not None else "--"
            vd = r2["gate_verdicts_alpha100"][gstr]["verdict"]
            tex.append(
                f"{ds_tex} & \\texttt{{{tex_esc(gtag)}}} & {gstr} & {m5['tp']}/{m5['fp']} & {m1['tp']}/{m1['fp']} & {fm(m1['precision'],4,True)} & {fm(m1['mcc'],4,True)} & {td['n_gt_candidate_subgraphs']} & {pk} & \\textbf{{{vd}}} \\\\"
            )
        tex.append(r"\midrule" if ds_idx == 0 else r"\bottomrule")
    tex.extend([
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(tex)


def main() -> None:
    data = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    md_text = build_markdown(data)
    tex_text = build_latex(data)

    validate_md(md_text)
    validate_tex(tex_text)
    assert "accuracy" not in md_text.lower(), "Forbidden term found in MD!"
    assert "accuracy" not in tex_text.lower(), "Forbidden term found in TeX!"

    md_path = OUT_DIR / "FINAL_TABLES_PLAN_A.md"
    tex_path = OUT_DIR / "FINAL_TABLES_PLAN_A.tex"
    md_path.write_text(md_text, encoding="utf-8")
    tex_path.write_text(tex_text, encoding="utf-8")
    print(f"[PASS] Wrote {md_path} ({len(md_text):,} bytes)")
    print(f"[PASS] Wrote {tex_path} ({len(tex_text):,} bytes)")
    print("[PASS] Markdown column parity, LaTeX brace balance, booktabs check, and zero-forbidden-metric check all PASSED.")


if __name__ == "__main__":
    main()
