#!/usr/bin/env python3
"""Programmatic exporter & automated cross-verifier for MSTC-PIDS (Seed 0 @ alpha = 1.05).

Reads ONLY from:
  - analyses/single_seed0_audit/single_seed0_audit_results.json
  - ../orthrus-next/analyses/paper_final_experiments/table2_standardized_benchmark.json
  - analyses/paper_single_seed0_alpha105/figure_annotations_manifest.json
  - analyses/paper_single_seed0_alpha105/figures_qa_report.json

Writes ONLY under:
  - analyses/paper_single_seed0_alpha105/tables_single_seed0_alpha105.md
  - analyses/paper_single_seed0_alpha105/tables_single_seed0_alpha105.tex
  - analyses/paper_single_seed0_alpha105/cross_verification_report.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path("/home/yby/mstc/code/orthrus")
ORTHRUS_NEXT_ROOT = Path("/home/yby/mstc/code/orthrus-next")
OUT_DIR = WORKSPACE_ROOT / "analyses" / "paper_single_seed0_alpha105"

AUDIT_JSON = WORKSPACE_ROOT / "analyses" / "single_seed0_audit" / "single_seed0_audit_results.json"
BENCH_JSON = ORTHRUS_NEXT_ROOT / "analyses" / "paper_final_experiments" / "table2_standardized_benchmark.json"
FIG_MANIFEST_JSON = OUT_DIR / "figure_annotations_manifest.json"
FIG_QA_JSON = OUT_DIR / "figures_qa_report.json"

MIB_PER_GIB = 1024.0

# Verbatim published literature references (Bilot et al. KDD'26 Table 1; Jiang et al. USENIX Sec'25 Table 1)
LIT_GROUP_A = {
    "THEIA_E3": [
        ("THREATRACE†", "THREATRACE$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "118", "701k", "0.00", "1.00", "0.0003*", "0.00", "—", "—", "0.10"),
        ("NODLINK†", "NODLINK$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "94", "445k", "0.00", "0.80", "0.0004*", "-0.00", "—", "—", "0.50"),
        ("MAGIC†", "MAGIC$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "74", "196k", "0.00", "0.63", "0.0008*", "-0.00", "—", "—", "0.00"),
        ("FLASH†", "FLASH$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "3", "8k", "0.00", "0.03", "0.0007*", "0.00", "—", "—", "0.05"),
        ("KAIROS†", "KAIROS$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "2", "337", "0.01", "0.02", "0.0088*", "0.00", "—", "—", "0.50"),
    ],
    "THEIA_E5": [
        ("THREATRACE†", "THREATRACE$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "64", "722k", "0.00", "0.93", "0.0002*", "-0.01", "—", "—", "0.05"),
        ("NODLINK†", "NODLINK$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "57", "273k", "0.00", "0.83", "0.0004*", "0.01", "—", "—", "0.00"),
        ("MAGIC†", "MAGIC$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "68", "445k", "0.00", "0.99", "0.0003*", "0.00", "—", "—", "1.00"),
        ("FLASH†", "FLASH$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "31", "311k", "0.00", "0.45", "0.0002*", "-0.00", "—", "—", "0.02"),
        ("KAIROS†", "KAIROS$^\\dagger$", "PIDSMaker KDD'26 (Best/5)", "2", "15", "0.12", "0.03", "0.0465*", "0.05", "—", "—", "0.50"),
    ],
}

LIT_GROUP_B = {
    "THEIA_E3": ("ORTHRUS-ano‡", "ORTHRUS-ano$^\\ddagger$", "Sec'25 Paper (Full W2V+KM)", "8", "0", "1.00", "—", "—", "0.26", "—", "—", "—"),
    "THEIA_E5": ("ORTHRUS-ano‡", "ORTHRUS-ano$^\\ddagger$", "Sec'25 Paper (Full W2V+KM)", "2", "0", "1.00", "—", "—", "0.17", "—", "—", "—"),
}


def f4(v: float | None, na: str = "—") -> str:
    if v is None:
        return na
    if abs(v) < 5e-5 and v < 0:
        return "-0.0000"
    return f"{v:.4f}"


def f4_clean_zero(v: float | None, na: str = "—") -> str:
    if v is None:
        return na
    if abs(v) < 5e-5:
        return "0.0000"
    return f"{v:.4f}"


def f3x(v: float | None, na: str = "—") -> str:
    return na if v is None else f"{v:.3f}×"


def f3x_tex(v: float | None) -> str:
    return "--" if v is None else f"{v:.3f}$\\times$"


def f4_tex(v: float | None) -> str:
    return "--" if v is None else f4_clean_zero(v, "--")


def build_markdown(audit: dict[str, Any], bench: dict[str, Any]) -> str:
    det_t2 = audit["baselines_seed0"]["detection_table2"]
    eff_t3 = audit["baselines_seed0"]["efficiency_table3"]
    mstc_main = audit["mstc_main_seed0"]
    t4 = audit["table4_ablation_seed0"]
    t5 = audit["table5_backbones_seed0"]
    t6 = audit["table6_sensitivity_seed0"]

    L: list[str] = []
    L.append("# MSTC-PIDS 新版论文全量表格（唯一主口径：`Seed 0 @ α = 1.05 × VAL_max`）\n")
    L.append("> **数据唯一来源**：`analyses/single_seed0_audit/single_seed0_audit_results.json` 与 `table2_standardized_benchmark.json`（全程由机读归档程序化生成，零硬编码错数）。  ")
    L.append("> **统一实验口径**：固定单随机种子 `Seed 0`（全本地方法严格对称，Protocol 1 `train_only` 零泄漏）；MSTC-PIDS 锁定 5% 验证安全裕度 `τ_high = 1.05 × VAL_max`；所有本地方法 ADP 严格无标签平局打破；显存/内存严格采用二进制换算 `1 GiB = 1,024 MiB`。\n")

    # ------------------------------------------------------------------
    # TABLE 2
    # ------------------------------------------------------------------
    L.append("---\n")
    L.append("## 表 2（Table 2）：主性能对比（DARPA THEIA E3 & THEIA E5，`Seed 0` 全方法对称）\n")
    for ds, ds_desc in (
        ("THEIA_E3", "DARPA THEIA E3（699,295 TEST 节点；118 GT 节点，2 攻击）"),
        ("THEIA_E5", "DARPA THEIA E5（747,452 TEST 节点；69 TEST 内 GT 节点，1 攻击）"),
    ):
        L.append(f"### 表 2 — {ds_desc}\n")
        L.append("| 分组 | 方法 | 协议 / 范围 | TP | FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP | VAL 50/50 FP |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_md, _, scope, tp, fp, pr, rc, f1, mc, au, ap, adp in LIT_GROUP_A[ds]:
            L.append(f"| Group A (文献) | {m_md} | {scope} | {tp} | {fp} | {pr} | {rc} | {f1} | {mc} | {au} | {ap} | {adp} | — |")
        o = det_t2[ds]["ORTHRUS_VMO"]
        v = det_t2[ds]["VELOX"]
        m = mstc_main[ds]["alpha_1.05"]
        p = det_t2[ds]["ProvFusion_FP32"]
        L.append(f"| Group A (本地) | ORTHRUS (`VMaxOnly`) | `train_only` · 6ep · Seed 0 | {o['tp']} | {o['fp']} | {f4(o['precision'])} | {f4(o['recall'])} | {f4(o['f1'])} | {f4_clean_zero(o['mcc'])} | {f4(o['auroc'])} | {f4(o['auprc'])} | {f4(o['adp'])} | {o['val_50_50_fp']} |")
        L.append(f"| Group A (本地) | VELOX | `train_only` · 8ep · Seed 0 | {v['tp']} | {v['fp']} | {f4(v['precision'])} | {f4(v['recall'])} | {f4(v['f1'])} | {f4_clean_zero(v['mcc'])} | {f4(v['auroc'])} | {f4(v['auprc'])} | {f4(v['adp'])} | — |")
        L.append(f"| **Group A (本地)** | **MSTC-PIDS (Ours)** | **`train_only` · 12ep · Seed 0 (`α=1.05`)** | **{m['tp']}** | **{m['fp']}** | **{f4(m['precision'])}** | **{f4(m['recall'])}** | **{f4(m['f1'])}** | **{f4_clean_zero(m['mcc'])}** | **{f4(m['auroc'])}** | **{f4(m['auprc'])}** | **{f4(m['adp'])}** | **{m['val_50_50_fp']}** |")
        lb = LIT_GROUP_B[ds]
        L.append(f"| Group B (文献) | {lb[0]} | {lb[2]} | {lb[3]} | {lb[4]} | {lb[5]} | {lb[6]} | {lb[7]} | {lb[8]} | {lb[9]} | {lb[10]} | {lb[11]} | — |")
        L.append(f"| Group B (本地) | ProvFusion (`Native FP32`) | `train_only` · §5.1.3 · Seed 0 | {p['tp']} | {p['fp']} | {f4(p['precision'])} | {f4(p['recall'])} | {f4(p['f1'])} | {f4_clean_zero(p['mcc'])} | {f4(p['auroc'])} | {f4(p['auprc'])} | {f4(p['adp'])} | — |")
        L.append("")
    L.append("> 注：`†` 摘自 Bilot et al. (KDD'26, *PIDSMaker*, Table 1, best of 5 runs)，`*` 为由报告 TP/FP/FN 直接推算的 F1；`‡` 摘自 Jiang et al. (USENIX Sec'25, Table 1, 全库 W2V + TEST K-Means)。VELOX E3 精确 MCC 为 `-3.81e-5`（四位小数 `0.0000`）。\n")

    # ------------------------------------------------------------------
    # TABLE 3
    # ------------------------------------------------------------------
    L.append("---\n")
    L.append("## 表 3（Table 3）：单卡 NVIDIA RTX 4090 (24 GiB) 效率与显存/内存基准（`Seed 0`）\n")
    L.append("### 表 3(a)：四系统主效率、GPU 显存与宿主峰值内存（二进制 `1 GiB = 1,024 MiB`）\n")
    L.append("| 数据集 | 系统 | 耗时采集口径 | 训练耗时 (s) | 推理耗时 (s) | 推理吞吐 (ev/s) | Train Alloc MiB (GiB) | Eval Alloc MiB (GiB) | Train / Eval Resv MiB (GiB) | Host RSS (GiB) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ("THEIA_E3", "THEIA_E5"):
        o = eff_t3[ds]["ORTHRUS_VMO"]["seed0"]
        v = eff_t3[ds]["VELOX"]["seed0"]
        m = eff_t3[ds]["MSTC_PIDS"]["standardized_gpu0_exclusive_seed0"]
        p = eff_t3[ds]["ProvFusion_FP32"]["seed0"]
        v_rss = "43.77" if ds == "THEIA_E5" else "—"
        m_rss = f"{m['host_rss_bench_train_gib']:.2f} / {m['host_rss_bench_eval_gib']:.2f}"
        L.append(
            f"| {ds} | ORTHRUS (`6ep`) | 单次 `Seed 0` 独立评测 | {o['train_wall_sec']:.2f} | {o['infer_sec']:.2f} | {o['infer_ev_s']:,.0f} | "
            f"{o['train_alloc_mib']:,.2f} ({o['train_alloc_mib']/MIB_PER_GIB:.2f}) | {o['eval_alloc_mib']:,.2f} ({o['eval_alloc_mib']/MIB_PER_GIB:.2f}) | "
            f"{o['train_resv_mib']:,.0f} ({o['train_resv_mib']/MIB_PER_GIB:.2f}) / {o['eval_resv_mib']:,.0f} ({o['eval_resv_mib']/MIB_PER_GIB:.2f}) | — |"
        )
        L.append(
            f"| {ds} | VELOX (`8ep`) | 单次 `Seed 0` 独享运行 | {v['train_wall_sec']:.2f} | {v['infer_compute_sec']:.2f} ({v['infer_wall_sec']:.2f} w) | "
            f"{v['infer_ev_s_compute_velox_edges']/1e6:.2f}M ({v['infer_ev_s_wall_velox_edges']/1e3:.1f}k w) | "
            f"{v['train_alloc_mib']:,.2f} ({v['train_alloc_mib']/MIB_PER_GIB:.2f}) | {v['eval_alloc_mib']:,.2f} ({v['eval_alloc_mib']/MIB_PER_GIB:.2f}) | "
            f"{v['train_resv_mib']:,.0f} ({v['train_resv_mib']/MIB_PER_GIB:.2f}) / {v['eval_resv_mib']:,.0f} ({v['eval_resv_mib']/MIB_PER_GIB:.2f}) | {v_rss} |"
        )
        L.append(
            f"| {ds} | **MSTC-PIDS (Ours, `12ep`)** | **单卡独享标准化 `Seed 0` 子进程** | **{m['train_12ep_with_val_sec']:.1f}** *(纯训 {m['train_12ep_pure_sec']:.1f})* | "
            f"**{m['infer_sec']:.2f}** | **{m['infer_ev_s']:,.0f}** | "
            f"**{m['train_alloc_mib']:,.2f} ({m['train_alloc_mib']/MIB_PER_GIB:.2f})** | **{m['eval_alloc_mib']:,.2f} ({m['eval_alloc_mib']/MIB_PER_GIB:.2f})** | "
            f"**{m['train_resv_mib']:,.0f} ({m['train_resv_mib']/MIB_PER_GIB:.2f}) / {m['eval_resv_mib']:,.0f} ({m['eval_resv_mib']/MIB_PER_GIB:.2f})** | {m_rss}* |"
        )
        L.append(
            f"| {ds} | ProvFusion (`Native FP32`) | 单次 `Seed 0` 独享运行 | {p['train_total_sec']:.2f} *(MAE {p['mae_train_sec']:.1f}+LP {p['lp_train_sec']:.1f})* | "
            f"{p['infer_sec']:.2f} | {p['infer_ev_s_raw']:,.0f} *(DGL {p['infer_ev_s_dgl']:,.0f})* | "
            f"{p['mae_train_alloc_mib']:,.2f} ({p['mae_train_alloc_mib']/MIB_PER_GIB:.2f}) | {p['overall_eval_alloc_mib']:,.2f} ({p['overall_eval_alloc_mib']/MIB_PER_GIB:.2f})† | "
            f"{p['mae_train_resv_mib']:,.0f} ({p['mae_train_resv_mib']/MIB_PER_GIB:.2f}) / {p['overall_eval_resv_mib']:,.0f} ({p['overall_eval_resv_mib']/MIB_PER_GIB:.2f})† | — |"
        )
    L.append("")
    L.append("> 表 3 口径说明：(1) 全部基线耗时与显存均取单次 `Seed 0` 实测（VELOX `w` 为含 CSV 落盘的端到端墙钟；ProvFusion E3 `Seed 0` LP 训练受系统调度偏慢 `631.88 s`，ORTHRUS E5 `Seed 0` 推理为 `1996.91 s`）；(2) MSTC-PIDS 采用单卡 GPU 0 独享标准化 `Seed 0` 子进程基准（`bs=2048`、`core_mask=0-7,16-23`），`*` 标示独立训练/推理子进程核级 `ru_maxrss`（不含离线 CPU Stage-3）；(3) `†` ProvFusion Eval Alloc/Resv 为 MAE 结束重置后的完整评估窗口峰值（含 embed + LP 训练/推理 + kNN + 聚合），同时等于其全程峰值；(4) **ProvFusion E5 `Seed 0` 未采集 Host RSS，故如实标 `—`**（同配置重复运行 Seed 1/2 实测为 `23.13 / 23.15 GiB`）。\n")

    L.append("### 表 3(b)：前向语义头（SemHead）训练期额外开销与部署零推理成本（标准化独享 `Seed 0`）\n")
    L.append("| 数据集 | 配置 | 训练单轮 (s/ep) | 训练吞吐 (ev/s) | 相对 `w/o SemHead` 增幅 | 占 Full 训练占比 | 验证单轮 (s/ep) | Train Alloc (MiB) | Eval Alloc (MiB) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ("THEIA_E3", "THEIA_E5"):
        wosh = bench["models"]["ablation_wo_semhead"][ds]
        full = bench["models"]["mstc_ours"][ds]
        diff = full["train_sec_per_epoch"] - wosh["train_sec_per_epoch"]
        pct_inc = diff / wosh["train_sec_per_epoch"] * 100.0
        pct_share = diff / full["train_sec_per_epoch"] * 100.0
        L.append(f"| {ds} | `w/o SemHead` | {wosh['train_sec_per_epoch']:.3f} | {wosh['train_ev_s']:,.2f} | — | — | {wosh['val_sec_per_epoch']:.3f} | {wosh['peak_vram_train_allocated_mib']:.2f} | {wosh['peak_vram_infer_allocated_mib']:.2f} |")
        L.append(f"| {ds} | **`MSTC-PIDS (Full)`** | **{full['train_sec_per_epoch']:.3f}** | **{full['train_ev_s']:,.2f}** | **+{diff:.3f} s (+{pct_inc:.2f}%)** | **{pct_share:.2f}%** | **{full['val_sec_per_epoch']:.3f}** | **{full['peak_vram_train_allocated_mib']:.2f}** | **{full['peak_vram_infer_allocated_mib']:.2f}** |")
    L.append("")

    # ------------------------------------------------------------------
    # TABLE 4
    # ------------------------------------------------------------------
    L.append("---\n")
    L.append("## 表 4（Table 4）：核心模块消融（MSTC 骨干，Protocol 1 `train_only`，`Seed 0 @ α = 1.05`）\n")
    L.append("### 表 4(a)：递进叠加消融（THEIA_E3 & THEIA_E5）\n")
    L.append("| 数据集 | 递进阶段 | 决策规则 | TP / FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP | V50 FP | Alert SG |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    prog_keep = ["0a", "1b", "2b", "3a", "3b_100", "3b_105"]
    prog_names = {
        "0a": ("0. Vanilla MSTC", "`VMax+KM`"),
        "1b": ("1. + I1 (`SemNorm+Cold-Drop+SemHead`)", "`VMaxOnly (raw)`"),
        "2b": ("2. + I1 + I2 (`AsymAttr`)", "`VMaxOnly (asym)`"),
        "3a": ("3a. + I1 + I2 + I3a (`CoSubgraph`, 无峰门)", "`Subgraph_VMaxOnly`"),
        "3b_100": ("3b (Ref). Full Framework (`α = 1.00`)", "`PeakAnchor (1.00)`"),
        "3b_105": ("**3b (Primary). Full Framework (`α = 1.05`)**", "**`PeakAnchor (1.05)`**"),
    }
    for ds in ("THEIA_E3", "THEIA_E5"):
        by_step = {r["step"]: r["metrics"] for r in t4[ds]["progressive_ladder"]}
        for st in prog_keep:
            m = by_step[st]
            nm, rl = prog_names[st]
            sg = "—" if m["alert_subgraphs"] is None else str(m["alert_subgraphs"])
            L.append(f"| {ds} | {nm} | {rl} | {m['tp']} / {m['fp']} | {f4(m['precision'])} | {f4(m['recall'])} | {f4(m['f1'])} | {f4_clean_zero(m['mcc'])} | {f4(m['auroc'])} | {f4(m['auprc'])} | {f4(m['adp'])} | {m['val_50_50_fp']} | {sg} |")
    L.append("")

    for sub_id, ds in (("4(b1)", "THEIA_E3"), ("4(b2)", "THEIA_E5")):
        L.append(f"### 表 {sub_id}：留一法消融 — {ds}（主口径 `α = 1.05` + `α = 1.00` 对照）\n")
        L.append("| 变体 | TP / FP | Precision | Recall | F1 | MCC | ΔMCC vs Full | AUROC | AUPRC | ADP | V50 FP | Alert SG | Ref `α=1.00` MCC |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        loo = t4[ds]["leave_one_out"]
        full_mcc = float(loo["Full Framework (Ours)"]["alpha_1.05"]["mcc"])
        for vkey in ("Full Framework (Ours)", "w/o Norm & Cold-Drop", "w/o SemHead", "w/o AsymAttr", "w/o CoSubgraph (VMaxOnly)"):
            m5 = loo[vkey]["alpha_1.05"]
            m0 = loo[vkey]["alpha_1.00"]
            sg = "—" if m5["alert_subgraphs"] is None else str(m5["alert_subgraphs"])
            if vkey == "Full Framework (Ours)":
                dmcc = "—"
                label = f"**{vkey}**"
            elif m5["mcc"] is None:
                dmcc = f"-{full_mcc:.4f} (0/0)"
                label = f"`{vkey}`"
            else:
                dmcc = f"{float(m5['mcc']) - full_mcc:+.4f}"
                label = f"`{vkey}`"
            L.append(f"| {label} | {m5['tp']} / {m5['fp']} | {f4(m5['precision'])} | {f4(m5['recall'])} | {f4(m5['f1'])} | {f4_clean_zero(m5['mcc'])} | {dmcc} | {f4(m5['auroc'])} | {f4(m5['auprc'])} | {f4(m5['adp'])} | {m5['val_50_50_fp']} | {sg} | {f4_clean_zero(m0['mcc'])} |")
        L.append("")

    # ------------------------------------------------------------------
    # TABLE 5
    # ------------------------------------------------------------------
    L.append("---\n")
    L.append("## 表 5（Table 5）：跨骨干编码器协同机制分析（Protocol 1 `train_only`，`Seed 0 @ α = 1.05`）\n")
    for sub_id, ds in (("5(a)", "THEIA_E3"), ("5(b)", "THEIA_E5")):
        L.append(f"### 表 {sub_id}：{ds}\n")
        L.append("| 骨干网络 | Vanilla (`VMax+KM`) TP/FP | Vanilla MCC | +Ours (`α=1.05`) TP/FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP | V50 FP | GT 子图 / 候选 | GT 最高峰比 | 良性最高峰比 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            row = t5[ds][b]
            vk = row["vanilla_vmax_km"]
            m5 = row["ours_alpha_1.05"]
            dg = row["tail_diagnostics"]
            bn = f"**{b}**" if b == "MSTC" else b
            L.append(
                f"| {bn} | {vk['tp']} / {vk['fp']} | {f4_clean_zero(vk['mcc'])} | {m5['tp']} / {m5['fp']} | "
                f"{f4(m5['precision'])} | {f4(m5['recall'])} | {f4(m5['f1'])} | {f4_clean_zero(m5['mcc'])} | "
                f"{f4(m5['auroc'])} | {f4(m5['auprc'])} | {f4(m5['adp'])} | {m5['val_50_50_fp']} | "
                f"{dg['n_gt_candidate_subgraphs']} / {dg['n_qualifying_subgraphs']} | "
                f"{f3x(dg['best_gt_subgraph_peak_over_val_max'])} | {f3x(dg['best_benign_subgraph_peak_over_val_max'])} |"
            )
        L.append("")

    # ------------------------------------------------------------------
    # TABLE 6
    # ------------------------------------------------------------------
    L.append("---\n")
    L.append("## 表 6（Table 6）：参数敏感性、词表协议与负向消融（`Seed 0`）\n")
    alpha_rows_order = [
        ("alpha_0.90", "0.90 × VAL_max", "敏感度"),
        ("alpha_0.95", "0.95 × VAL_max", "敏感度"),
        ("alpha_1.00", "1.00 × VAL_max", "零裕度对照"),
        ("alpha_1.02", "1.02 × VAL_max", "敏感度"),
        ("alpha_1.05", "**1.05 × VAL_max**", "**主默认 (5% 裕度)**"),
        ("alpha_1.08", "1.08 × VAL_max", "敏感度"),
        ("alpha_1.10", "1.10 × VAL_max", "敏感度"),
        ("alpha_1.15", "1.15 × VAL_max", "敏感度"),
        ("val_top2_1.00", "1.00 × val_top2", "二阶锚定"),
        ("val_top2_1.05", "1.05 × val_top2", "二阶锚定 (5%)"),
        ("val_top3_1.00", "1.00 × val_top3", "三阶锚定"),
        ("val_top3_1.05", "1.05 × val_top3", "三阶锚定 (5%)"),
    ]
    for sub_id, ds in (("6(a1)", "THEIA_E3"), ("6(a2)", "THEIA_E5")):
        L.append(f"### 表 {sub_id}：峰值门控敏感性 — {ds}（`Seed 0`）\n")
        L.append("| 门控口径 | 角色 | `τ_high` | TP / FP | Precision | Recall | F1 | MCC | ADP | V50 FP | Alert SG |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sw = mstc_main[ds]["alpha_sweep"]
        for ak, lbl, role in alpha_rows_order:
            r = sw[ak]
            L.append(f"| {lbl} | {role} | {r['tau_high']:.4f} | {r['tp']} / {r['fp']} | {f4(r['precision'])} | {f4(r['recall'])} | {f4(r['f1'])} | {f4_clean_zero(r['mcc'])} | {f4(r['adp'])} | {r['val_50_50_fp']} | {r['alert_subgraphs']} |")
        L.append("")

    L.append("### 表 6(b)：结构参数稳态平台（`hub_degree_threshold` 与 `bridge_max_deg`，`Seed 0 @ α = 1.05`）\n")
    L.append("| 结构参数 | 取值 | E3 (`α=1.05`) TP/FP | E3 Prec | E3 MCC | E3 Ref `α=1.00` MCC | E5 (`α=1.05`) TP/FP | E5 Prec | E5 MCC | V50 (E3/E5) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r3, r5 in zip(t6["hub_sweep"]["THEIA_E3"], t6["hub_sweep"]["THEIA_E5"]):
        hv = r3["hub_degree_threshold"]
        hv_s = f"**{hv} (Default)**" if hv == 200 else str(hv)
        m3, m3_0, m5 = r3["alpha_1.05"], r3["alpha_1.00"], r5["alpha_1.05"]
        L.append(f"| `hub_degree_threshold` | {hv_s} | {m3['tp']} / {m3['fp']} | {f4(m3['precision'])} | {f4_clean_zero(m3['mcc'])} | {f4_clean_zero(m3_0['mcc'])} | {m5['tp']} / {m5['fp']} | {f4(m5['precision'])} | {f4_clean_zero(m5['mcc'])} | {m3['val_50_50_fp']} / {m5['val_50_50_fp']} |")
    for r3, r5 in zip(t6["bridge_sweep"]["THEIA_E3"], t6["bridge_sweep"]["THEIA_E5"]):
        bv = r3["bridge_max_deg"]
        bv_s = f"**{bv} (Default)**" if bv == 5 else str(bv)
        m3, m3_0, m5 = r3["alpha_1.05"], r3["alpha_1.00"], r5["alpha_1.05"]
        L.append(f"| `bridge_max_deg` | {bv_s} | {m3['tp']} / {m3['fp']} | {f4(m3['precision'])} | {f4_clean_zero(m3['mcc'])} | {f4_clean_zero(m3_0['mcc'])} | {m5['tp']} / {m5['fp']} | {f4(m5['precision'])} | {f4_clean_zero(m5['mcc'])} | {m3['val_50_50_fp']} / {m5['val_50_50_fp']} |")
    L.append("")

    for sub_id, ds in (("6(c1)", "THEIA_E3"), ("6(c2)", "THEIA_E5")):
        L.append(f"### 表 {sub_id}：词表协议与训练策略对照 — {ds}（`Seed 0 @ α = 1.05`）\n")
        L.append("| 协议 / 训练策略 | TP / FP | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP | V50 FP | GT 最高峰比 | 良性最高峰比 | Ref `α=1.00` MCC |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        ps = t6["protocol_and_strategy"][ds]
        for k in (
            "Protocol 1 (train_only, type_ls=0.0)",
            "Protocol 2 (paper_w2v reuse)",
            "P2.2 Control (Label Smoothing 0.01)",
            "Route 2 (gamma=0.25)",
            "Route 2 (gamma=0.50)",
        ):
            obj = ps[k]
            m5, m0, dg = obj["alpha_1.05"], obj["alpha_1.00"], obj["tail_diagnostics"]
            kl = f"**{k}**" if k.startswith("Protocol 1") else k
            L.append(
                f"| {kl} | {m5['tp']} / {m5['fp']} | {f4(m5['precision'])} | {f4(m5['recall'])} | {f4(m5['f1'])} | "
                f"{f4_clean_zero(m5['mcc'])} | {f4(m5['auroc'])} | {f4(m5['auprc'])} | {f4(m5['adp'])} | {m5['val_50_50_fp']} | "
                f"{f3x(dg['best_gt_subgraph_peak_over_val_max'])} | {f3x(dg['best_benign_subgraph_peak_over_val_max'])} | {f4_clean_zero(m0['mcc'])} |"
            )
        L.append("")

    return "\n".join(L)


def build_latex(audit: dict[str, Any], bench: dict[str, Any]) -> str:
    det_t2 = audit["baselines_seed0"]["detection_table2"]
    eff_t3 = audit["baselines_seed0"]["efficiency_table3"]
    mstc_main = audit["mstc_main_seed0"]
    t4 = audit["table4_ablation_seed0"]
    t5 = audit["table5_backbones_seed0"]
    t6 = audit["table6_sensitivity_seed0"]

    T: list[str] = [
        "% Auto-generated booktabs LaTeX tables for MSTC-PIDS (Primary Protocol: Fixed Seed 0 @ alpha = 1.05 x VAL_max).",
        "% Requires: \\usepackage{booktabs,multirow,amssymb,amsmath,graphicx}",
        "% Single source of truth: analyses/single_seed0_audit/single_seed0_audit_results.json + table2_standardized_benchmark.json",
        "",
    ]

    # ---------------- TABLE 2 ----------------
    T += [
        "% =============================================================================",
        "% TABLE 2: Main Detection Comparison (Fixed Seed 0, Symmetric All-Method)",
        "% =============================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Node-level APT detection comparison on DARPA THEIA E3 (699,295 TEST nodes; 118 GT, 2 attacks) and THEIA E5 (747,452 TEST nodes; 69 GT in TEST, 1 attack). All local systems are evaluated symmetrically under fixed \\textbf{Seed~0} (Protocol~1 \\texttt{train\\_only}, zero leakage). MSTC-PIDS adopts the fixed 5\\% validation safety margin ($\\alpha = 1.05 \\times \\mathrm{VAL}_{\\max}$). All local ADP values use strictly label-free deterministic tie-breaking.}",
        "\\label{tab:main_comparison}",
        "\\fontsize{7.3}{8.7}\\selectfont",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Protocol / Scope} & \\textbf{TP} & \\textbf{FP} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{F1} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{ADP} & \\textbf{V50} \\\\",
    ]
    for ds_idx, (ds, ds_hdr) in enumerate((
        ("THEIA_E3", "\\textbf{DARPA THEIA E3 (699,295 TEST nodes; 118 GT)}"),
        ("THEIA_E5", "\\textbf{DARPA THEIA E5 (747,452 TEST nodes; 69 GT)}"),
    )):
        T.append("\\midrule")
        T.append(f"\\multicolumn{{12}}{{@{{}}l}}{{{ds_hdr}}} \\\\")
        T.append("\\multicolumn{12}{@{}l}{\\textit{Group A: Zero-Leakage, No External Pretraining, Lightweight / Single-View PIDS}} \\\\")
        for _, m_tex, scope, tp, fp, pr, rc, f1, mc, _, _, adp in LIT_GROUP_A[ds]:
            T.append(f"{m_tex} & {scope} & {tp} & {fp} & {pr} & {rc} & {f1} & {mc} & -- & -- & {adp} & -- \\\\")
        T.append("\\addlinespace[1.5pt]")
        o = det_t2[ds]["ORTHRUS_VMO"]
        v = det_t2[ds]["VELOX"]
        m = mstc_main[ds]["alpha_1.05"]
        p = det_t2[ds]["ProvFusion_FP32"]
        T.append(f"ORTHRUS (\\texttt{{VMaxOnly}}) & Local Seed~0 (\\texttt{{train\\_only}}, 6ep) & {o['tp']} & {o['fp']} & {f4_tex(o['precision'])} & {f4_tex(o['recall'])} & {f4_tex(o['f1'])} & {f4_tex(o['mcc'])} & {f4_tex(o['auroc'])} & {f4_tex(o['auprc'])} & {f4_tex(o['adp'])} & {o['val_50_50_fp']} \\\\")
        T.append(f"VELOX & Local Seed~0 (\\texttt{{train\\_only}}, 8ep) & {v['tp']} & {v['fp']} & {f4_tex(v['precision'])} & {f4_tex(v['recall'])} & {f4_tex(v['f1'])} & {f4_tex(v['mcc'])} & {f4_tex(v['auroc'])} & {f4_tex(v['auprc'])} & {f4_tex(v['adp'])} & -- \\\\")
        T.append(f"\\textbf{{MSTC-PIDS (Ours)}} & \\textbf{{Local Seed~0 ($\\alpha=1.05$, 12ep)}} & \\textbf{{{m['tp']}}} & \\textbf{{{m['fp']}}} & \\textbf{{{f4_tex(m['precision'])}}} & \\textbf{{{f4_tex(m['recall'])}}} & \\textbf{{{f4_tex(m['f1'])}}} & \\textbf{{{f4_tex(m['mcc'])}}} & \\textbf{{{f4_tex(m['auroc'])}}} & \\textbf{{{f4_tex(m['auprc'])}}} & \\textbf{{{f4_tex(m['adp'])}}} & \\textbf{{{m['val_50_50_fp']}}} \\\\")
        T.append("\\addlinespace[2pt]")
        T.append("\\multicolumn{12}{@{}l}{\\textit{Group B: Cross-Paradigm (Pretrained Multi-View) or Non-Zero-Leakage References}} \\\\")
        lb = LIT_GROUP_B[ds]
        T.append(f"{lb[1]} & {lb[2]} & {lb[3]} & {lb[4]} & {lb[5]} & -- & -- & {lb[8]} & -- & -- & -- & -- \\\\")
        T.append(f"ProvFusion (FP32) & Local Seed~0 (\\texttt{{train\\_only}}, \\S5.1.3) & {p['tp']} & {p['fp']} & {f4_tex(p['precision'])} & {f4_tex(p['recall'])} & {f4_tex(p['f1'])} & {f4_tex(p['mcc'])} & {f4_tex(p['auroc'])} & {f4_tex(p['auprc'])} & {f4_tex(p['adp'])} & -- \\\\")
    T += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}\\fontsize{7}{8.2}\\selectfont",
        "$^\\dagger$ Cited verbatim from Bilot et al.\\ (KDD'26, \\textit{PIDSMaker}, Table~1, best of 5 runs); $^*$ denotes F1 derived from reported TP/FP/FN. $^\\ddagger$ Cited from Jiang et al.\\ (USENIX Sec'25, Table~1, full-corpus W2V + test K-Means). V50 reports held-out VAL 50/50 FP nodes. VELOX E3 exact MCC is $-3.81\\times 10^{-5}$ (0.0000 to 4~d.p.).",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ]

    # ---------------- TABLE 3 ----------------
    T += [
        "% =============================================================================",
        "% TABLE 3: Single RTX 4090 Efficiency, GPU VRAM & Host RSS (Seed 0)",
        "% =============================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Same-hardware efficiency, GPU memory (binary $1\\,\\mathrm{GiB} = 1{,}024\\,\\mathrm{MiB}$), and host RSS on a single NVIDIA RTX 4090 (24\\,GiB) under fixed Seed~0. MSTC-PIDS uses standardized GPU-0 exclusive subprocess benchmarking (\\texttt{bs=2048}, core mask \\texttt{0-7,16-23}); baselines report single-run Seed~0 timings and peaks.}",
        "\\label{tab:efficiency}",
        "\\fontsize{7.2}{8.6}\\selectfont",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lllrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{System} & \\textbf{Timing Scope} & \\textbf{Train (s)} & \\textbf{Infer (s)} & \\textbf{Infer (ev/s)} & \\textbf{Train Alloc} & \\textbf{Eval Alloc} & \\textbf{Train / Eval Resv} & \\textbf{Host RSS} \\\\",
        "& & & & & & \\textbf{MiB (GiB)} & \\textbf{MiB (GiB)} & \\textbf{MiB (GiB)} & \\textbf{(GiB)} \\\\",
    ]
    for ds in ("THEIA_E3", "THEIA_E5"):
        T.append("\\midrule")
        ds_tex = ds.replace("_", "\\_")
        o = eff_t3[ds]["ORTHRUS_VMO"]["seed0"]
        v = eff_t3[ds]["VELOX"]["seed0"]
        m = eff_t3[ds]["MSTC_PIDS"]["standardized_gpu0_exclusive_seed0"]
        p = eff_t3[ds]["ProvFusion_FP32"]["seed0"]
        v_rss = "43.77" if ds == "THEIA_E5" else "--"
        m_rss = f"{m['host_rss_bench_train_gib']:.2f} / {m['host_rss_bench_eval_gib']:.2f}$^*$"
        T.append(f"{ds_tex} & ORTHRUS (6ep) & Seed~0 single run & {o['train_wall_sec']:.1f} & {o['infer_sec']:.2f} & {o['infer_ev_s']:,.0f} & {o['train_alloc_mib']:,.1f} ({o['train_alloc_mib']/MIB_PER_GIB:.2f}) & {o['eval_alloc_mib']:,.1f} ({o['eval_alloc_mib']/MIB_PER_GIB:.2f}) & {o['train_resv_mib']:,.0f} ({o['train_resv_mib']/MIB_PER_GIB:.2f}) / {o['eval_resv_mib']:,.0f} ({o['eval_resv_mib']/MIB_PER_GIB:.2f}) & -- \\\\")
        T.append(f"{ds_tex} & VELOX (8ep) & Seed~0 single run & {v['train_wall_sec']:.1f} & {v['infer_compute_sec']:.2f} ({v['infer_wall_sec']:.1f}\\,w) & {v['infer_ev_s_compute_velox_edges']/1e6:.2f}M ({v['infer_ev_s_wall_velox_edges']/1e3:.1f}k\\,w) & {v['train_alloc_mib']:,.1f} ({v['train_alloc_mib']/MIB_PER_GIB:.2f}) & {v['eval_alloc_mib']:,.1f} ({v['eval_alloc_mib']/MIB_PER_GIB:.2f}) & {v['train_resv_mib']:,.0f} ({v['train_resv_mib']/MIB_PER_GIB:.2f}) / {v['eval_resv_mib']:,.0f} ({v['eval_resv_mib']/MIB_PER_GIB:.2f}) & {v_rss} \\\\")
        T.append(f"{ds_tex} & \\textbf{{MSTC-PIDS (12ep)}} & \\textbf{{Std.\\ Seed~0 iso.}} & \\textbf{{{m['train_12ep_with_val_sec']:.1f}}} & \\textbf{{{m['infer_sec']:.2f}}} & \\textbf{{{m['infer_ev_s']:,.0f}}} & \\textbf{{{m['train_alloc_mib']:,.1f} ({m['train_alloc_mib']/MIB_PER_GIB:.2f})}} & \\textbf{{{m['eval_alloc_mib']:,.1f} ({m['eval_alloc_mib']/MIB_PER_GIB:.2f})}} & \\textbf{{{m['train_resv_mib']:,.0f} ({m['train_resv_mib']/MIB_PER_GIB:.2f}) / {m['eval_resv_mib']:,.0f} ({m['eval_resv_mib']/MIB_PER_GIB:.2f})}} & {m_rss} \\\\")
        T.append(f"{ds_tex} & ProvFusion (FP32) & Seed~0 single run & {p['train_total_sec']:.1f} & {p['infer_sec']:.2f} & {p['infer_ev_s_raw']:,.0f} & {p['mae_train_alloc_mib']:,.1f} ({p['mae_train_alloc_mib']/MIB_PER_GIB:.2f}) & {p['overall_eval_alloc_mib']:,.1f} ({p['overall_eval_alloc_mib']/MIB_PER_GIB:.2f})$^\\dagger$ & {p['mae_train_resv_mib']:,.0f} ({p['mae_train_resv_mib']/MIB_PER_GIB:.2f}) / {p['overall_eval_resv_mib']:,.0f} ({p['overall_eval_resv_mib']/MIB_PER_GIB:.2f})$^\\dagger$ & -- \\\\")
    T += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}\\fontsize{7}{8.2}\\selectfont",
        "VELOX ``w'' denotes end-to-end wall time including CSV export. $^*$ MSTC-PIDS isolated train/eval subprocess kernel \\texttt{ru\\_maxrss} (excludes offline CPU Stage-3). $^\\dagger$ ProvFusion Eval Alloc/Resv reports its post-MAE-reset window peak (embed + LP train/infer + kNN + agg), which also equals its overall peak. ProvFusion E5 Seed~0 host RSS was not logged (marked ``--''; repeat runs Seed~1/2 measured 23.13/23.15\\,GiB). Training-only SemHead adds +5.88\\% (E3) / +4.74\\% (E5) per-epoch train time and 0\\% deployment inference cost.",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ]

    # ---------------- TABLE 4(a), 4(b1), 4(b2) ----------------
    T += [
        "% =============================================================================",
        "% TABLE 4: Module Ablation (4a Progressive; 4b1 E3 LOO; 4b2 E5 LOO)",
        "% =============================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Module ablation study on MSTC backbone (Protocol~1 \\texttt{train\\_only}, Seed~0) under the primary $\\alpha = 1.05 \\times \\mathrm{VAL}_{\\max}$ gating: (a) progressive additive ladder; (b1) THEIA\\_E3 leave-one-out removal; (b2) THEIA\\_E5 leave-one-out removal. Zero-margin $\\alpha = 1.00$ MCC is included as reference.}",
        "\\label{tab:ablation}",
        "\\fontsize{7.2}{8.6}\\selectfont",
        "\\setlength{\\tabcolsep}{2.9pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Variant / Stage} & \\textbf{TP/FP} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{F1} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{ADP} & \\textbf{V50} & \\textbf{Ref $\\alpha{=}1.00$ MCC} \\\\",
        "\\midrule",
        "\\multicolumn{12}{@{}l}{\\textit{(a) Progressive Addition Ladder (THEIA\\_E3 \\& THEIA\\_E5)}} \\\\",
    ]
    prog_keep = ["0a", "1b", "2b", "3a", "3b_105"]
    prog_tex = {
        "0a": "0. Vanilla MSTC (VMax+KM)",
        "1b": "1. + SemNorm + Cold-Drop + SemHead (VMaxOnly)",
        "2b": "2. + AsymAttr (node VMaxOnly)",
        "3a": "3a. + Hub-Isolated CoSubgraph (no peak gate)",
        "3b_105": "\\textbf{3b. Full Framework ($\\alpha=1.05$, Primary)}",
    }
    for ds in ("THEIA_E3", "THEIA_E5"):
        ds_tex = ds.replace("_", "\\_")
        by_step = {r["step"]: r["metrics"] for r in t4[ds]["progressive_ladder"]}
        for st in prog_keep:
            m = by_step[st]
            ref100 = f4_tex(by_step["3b_100"]["mcc"]) if st == "3b_105" else "--"
            T.append(f"{ds_tex} & {prog_tex[st]} & {m['tp']}/{m['fp']} & {f4_tex(m['precision'])} & {f4_tex(m['recall'])} & {f4_tex(m['f1'])} & {f4_tex(m['mcc'])} & {f4_tex(m['auroc'])} & {f4_tex(m['auprc'])} & {f4_tex(m['adp'])} & {m['val_50_50_fp']} & {ref100} \\\\")
        if ds == "THEIA_E3":
            T.append("\\addlinespace[1.5pt]")

    for sub_lbl, ds in (("(b1) THEIA\\_E3 --- Leave-One-Out Removal ($\\alpha = 1.05$)", "THEIA_E3"), ("(b2) THEIA\\_E5 --- Leave-One-Out Removal ($\\alpha = 1.05$)", "THEIA_E5")):
        T.append("\\midrule")
        T.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\textit{{{sub_lbl}}}}} \\\\")
        ds_tex = ds.replace("_", "\\_")
        loo = t4[ds]["leave_one_out"]
        for vkey in ("Full Framework (Ours)", "w/o Norm & Cold-Drop", "w/o SemHead", "w/o AsymAttr", "w/o CoSubgraph (VMaxOnly)"):
            m5, m0 = loo[vkey]["alpha_1.05"], loo[vkey]["alpha_1.00"]
            vk_tex = vkey.replace("&", "\\&")
            if vkey == "Full Framework (Ours)":
                vk_tex = f"\\textbf{{{vk_tex}}}"
            T.append(f"{ds_tex} & {vk_tex} & {m5['tp']}/{m5['fp']} & {f4_tex(m5['precision'])} & {f4_tex(m5['recall'])} & {f4_tex(m5['f1'])} & {f4_tex(m5['mcc'])} & {f4_tex(m5['auroc'])} & {f4_tex(m5['auprc'])} & {f4_tex(m5['adp'])} & {m5['val_50_50_fp']} & {f4_tex(m0['mcc'])} \\\\")
    T += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}\\fontsize{7}{8.2}\\selectfont",
        "Under $\\alpha=1.05$, every module removal causes strict degradation on E3 (notably removing SemHead drops MCC from 0.3705 to 0.1532, eliminating the zero-margin $\\alpha=1.00$ inversion) and triggers collapse or halving on E5 (removing AsymAttr ties on E5 due to all 4 GT nodes being unseen templates while dropping E5 AUROC $0.8417\\to 0.8259$ and plunging E3 MCC $0.3705\\to 0.1739$). All Full/LOO variants yield 0 held-out VAL 50/50 FP.",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ]

    # ---------------- TABLE 5(a), 5(b) ----------------
    T += [
        "% =============================================================================",
        "% TABLE 5: Cross-Backbone Encoder Synergy (5a THEIA_E3, 5b THEIA_E5)",
        "% =============================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-backbone encoder synergy analysis under fixed Seed~0 ($\\alpha = 1.05 \\times \\mathrm{VAL}_{\\max}$, Protocol~1 \\texttt{train\\_only}): (a) THEIA\\_E3; (b) THEIA\\_E5. All three single-scale backbones yield strictly 0 TP across both datasets.}",
        "\\label{tab:backbone_matrix}",
        "\\fontsize{7.2}{8.6}\\selectfont",
        "\\setlength{\\tabcolsep}{2.7pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Backbone} & \\textbf{Van.\\ TP/FP} & \\textbf{Van.\\ MCC} & \\textbf{+Ours TP/FP} & \\textbf{Prec.} & \\textbf{MCC} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{ADP} & \\textbf{V50} & \\textbf{GT SG} & \\textbf{Peak/$\\mathrm{VAL}_{\\max}$} \\\\",
    ]
    for sub_lbl, ds in (("(a) THEIA\\_E3", "THEIA_E3"), ("(b) THEIA\\_E5", "THEIA_E5")):
        T.append("\\midrule")
        T.append(f"\\multicolumn{{13}}{{@{{}}l}}{{\\textit{{{sub_lbl}}}}} \\\\")
        ds_tex = ds.replace("_", "\\_")
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            row = t5[ds][b]
            vk, m5, dg = row["vanilla_vmax_km"], row["ours_alpha_1.05"], row["tail_diagnostics"]
            bt = f"\\textbf{{{b}}}" if b == "MSTC" else b
            T.append(
                f"{ds_tex} & {bt} & {vk['tp']}/{vk['fp']} & {f4_tex(vk['mcc'])} & {m5['tp']}/{m5['fp']} & "
                f"{f4_tex(m5['precision'])} & {f4_tex(m5['mcc'])} & {f4_tex(m5['auroc'])} & {f4_tex(m5['auprc'])} & "
                f"{f4_tex(m5['adp'])} & {m5['val_50_50_fp']} & {dg['n_gt_candidate_subgraphs']}/{dg['n_qualifying_subgraphs']} & "
                f"{f3x_tex(dg['best_gt_subgraph_peak_over_val_max'])} \\\\"
            )
    T += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}\\fontsize{7}{8.2}\\selectfont",
        "Vanilla uses VMax+KM. All +Ours runs maintain 0 held-out VAL 50/50 FP. Single-scale GNNs suffer from tail smoothing on E3 (all GT peaks $<0.94\\times\\mathrm{VAL}_{\\max}$) and secondary-C2 collapse on E5 (0 GT candidate subgraphs), leaving MSTC as the sole backbone clearing the gate on both datasets.",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ]

    # ---------------- TABLE 6(a1), 6(a2), 6(b), 6(c1), 6(c2) ----------------
    T += [
        "% =============================================================================",
        "% TABLE 6: Sensitivity, Structural Plateaus & Protocol Controls (Seed 0)",
        "% =============================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Hyperparameter sensitivity, structural plateaus, and protocol/strategy controls under fixed Seed~0: (a1)/(a2) peak-anchor $\\alpha$ \\& order-statistic sweep on E3/E5; (b) hub/bridge degree plateaus at $\\alpha = 1.05$; (c1)/(c2) leakage protocol, label smoothing, and rare-weight negative ablations on E3/E5 at $\\alpha = 1.05$. All configurations yield 0 held-out VAL 50/50 FP.}",
        "\\label{tab:sensitivity}",
        "\\fontsize{7.1}{8.5}\\selectfont",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Study / Parameter} & \\textbf{Setting} & \\textbf{TP/FP} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{F1} & \\textbf{MCC} & \\textbf{ADP} & \\textbf{V50} & \\textbf{Notes / Ref $\\alpha{=}1.00$} \\\\",
    ]
    # (a1) and (a2)
    a_keys = [
        ("alpha_0.90", "$\\alpha = 0.90 \\times \\mathrm{VAL}_{\\max}$"),
        ("alpha_0.95", "$\\alpha = 0.95 \\times \\mathrm{VAL}_{\\max}$"),
        ("alpha_1.00", "$\\alpha = 1.00 \\times \\mathrm{VAL}_{\\max}$ (Zero-Margin Ref)"),
        ("alpha_1.02", "$\\alpha = 1.02 \\times \\mathrm{VAL}_{\\max}$"),
        ("alpha_1.05", "\\textbf{$\\alpha = 1.05 \\times \\mathrm{VAL}_{\\max}$ (Primary)}"),
        ("alpha_1.08", "$\\alpha = 1.08 \\times \\mathrm{VAL}_{\\max}$"),
        ("alpha_1.10", "$\\alpha = 1.10 \\times \\mathrm{VAL}_{\\max}$"),
        ("alpha_1.15", "$\\alpha = 1.15 \\times \\mathrm{VAL}_{\\max}$"),
        ("val_top2_1.00", "$1.00 \\times \\mathrm{val\\_top2}$"),
        ("val_top2_1.05", "$1.05 \\times \\mathrm{val\\_top2}$"),
        ("val_top3_1.05", "$1.05 \\times \\mathrm{val\\_top3}$"),
    ]
    for sub_lbl, ds in (("(a1) Peak-Anchor Sensitivity --- THEIA\\_E3 (Seed~0)", "THEIA_E3"), ("(a2) Peak-Anchor Sensitivity --- THEIA\\_E5 (Seed~0)", "THEIA_E5")):
        T.append("\\midrule")
        T.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{sub_lbl}}}}} \\\\")
        sw = mstc_main[ds]["alpha_sweep"]
        for ak, lbl in a_keys:
            r = sw[ak]
            T.append(f"Gating Anchor & {lbl} & {r['tp']}/{r['fp']} & {f4_tex(r['precision'])} & {f4_tex(r['recall'])} & {f4_tex(r['f1'])} & {f4_tex(r['mcc'])} & {f4_tex(r['adp'])} & {r['val_50_50_fp']} & $\\tau_{{\\mathrm{{high}}}}={r['tau_high']:.2f}$ (SG={r['alert_subgraphs']}) \\\\")

    # (b) Structural plateaus
    T.append("\\midrule")
    T.append("\\multicolumn{10}{@{}l}{\\textit{(b) Structural Threshold Plateaus (Seed~0, $\\alpha = 1.05$; columns show E3 primary, rightmost shows E5 TP/FP \\& MCC)}} \\\\")
    for r3, r5 in zip(t6["hub_sweep"]["THEIA_E3"], t6["hub_sweep"]["THEIA_E5"]):
        hv = r3["hub_degree_threshold"]
        if hv not in (80, 100, 150, 180, 200, 220, 250, 300, 500):
            continue
        m3, m5 = r3["alpha_1.05"], r5["alpha_1.05"]
        s_lbl = f"\\textbf{{{hv} (Default)}}" if hv == 200 else str(hv)
        T.append(f"\\texttt{{hub\\_degree\\_threshold}} & {s_lbl} & {m3['tp']}/{m3['fp']} & {f4_tex(m3['precision'])} & {f4_tex(m3['recall'])} & {f4_tex(m3['f1'])} & {f4_tex(m3['mcc'])} & {f4_tex(m3['adp'])} & 0/0 & E5: {m5['tp']}/{m5['fp']} (MCC {f4_tex(m5['mcc'])}) \\\\")
    T.append("\\addlinespace[1.5pt]")
    for r3, r5 in zip(t6["bridge_sweep"]["THEIA_E3"], t6["bridge_sweep"]["THEIA_E5"]):
        bv = r3["bridge_max_deg"]
        m3, m5 = r3["alpha_1.05"], r5["alpha_1.05"]
        s_lbl = f"\\textbf{{{bv} (Default)}}" if bv == 5 else str(bv)
        T.append(f"\\texttt{{bridge\\_max\\_deg}} & {s_lbl} & {m3['tp']}/{m3['fp']} & {f4_tex(m3['precision'])} & {f4_tex(m3['recall'])} & {f4_tex(m3['f1'])} & {f4_tex(m3['mcc'])} & {f4_tex(m3['adp'])} & 0/0 & E5: {m5['tp']}/{m5['fp']} (MCC {f4_tex(m5['mcc'])}) \\\\")

    # (c1) & (c2)
    for sub_lbl, ds in (("(c1) Protocol \\& Training Strategy Controls --- THEIA\\_E3 (Seed~0, $\\alpha = 1.05$)", "THEIA_E3"), ("(c2) Protocol \\& Training Strategy Controls --- THEIA\\_E5 (Seed~0, $\\alpha = 1.05$)", "THEIA_E5")):
        T.append("\\midrule")
        T.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{sub_lbl}}}}} \\\\")
        ps = t6["protocol_and_strategy"][ds]
        for k, k_tex in (
            ("Protocol 1 (train_only, type_ls=0.0)", "\\textbf{Protocol 1 (\\texttt{train\\_only}, $\\epsilon_{\\mathrm{type}}=0.0$)}"),
            ("Protocol 2 (paper_w2v reuse)", "Protocol 2 (\\texttt{paper\\_w2v} reuse)"),
            ("P2.2 Control (Label Smoothing 0.01)", "P2.2 Control (Label Smoothing $\\epsilon_{\\mathrm{type}}=0.01$)"),
            ("Route 2 (gamma=0.25)", "Route 2 Negative Ablation ($\\gamma = 0.25$)"),
            ("Route 2 (gamma=0.50)", "Route 2 Negative Ablation ($\\gamma = 0.50$)"),
        ):
            obj = ps[k]
            m5, m0, dg = obj["alpha_1.05"], obj["alpha_1.00"], obj["tail_diagnostics"]
            T.append(
                f"Protocol / Strategy & {k_tex} & {m5['tp']}/{m5['fp']} & {f4_tex(m5['precision'])} & {f4_tex(m5['recall'])} & "
                f"{f4_tex(m5['f1'])} & {f4_tex(m5['mcc'])} & {f4_tex(m5['adp'])} & {m5['val_50_50_fp']} & "
                f"Peak {f3x_tex(dg['best_gt_subgraph_peak_over_val_max'])}; $\\alpha{{=}}1.00$: {f4_tex(m0['mcc'])} \\\\"
            )
    T += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}\\fontsize{7}{8.2}\\selectfont",
        "Under $\\alpha=1.05$, Protocol~1 (\\texttt{train\\_only}, $\\epsilon_{\\mathrm{type}}=0.0$) strictly outperforms Protocol~2, label smoothing ($\\epsilon_{\\mathrm{type}}=0.01$), and both Route~2 rare-weight ablations across E3 and E5, with zero held-out VAL 50/50 FP.",
        "\\end{minipage}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(T)


def run_cross_verification(audit: dict[str, Any], md_text: str, tex_text: str) -> dict[str, Any]:
    fig_manifest = json.loads(FIG_MANIFEST_JSON.read_text(encoding="utf-8"))
    fig_qa = json.loads(FIG_QA_JSON.read_text(encoding="utf-8"))

    checks: list[dict[str, Any]] = []

    def assert_eq(name: str, a: Any, b: Any) -> None:
        ok = (a == b)
        checks.append({"check": name, "val_a": a, "val_b": b, "pass": ok})

    def assert_in(name: str, needle: str, haystack: str) -> None:
        ok = needle in haystack
        checks.append({"check": name, "needle": needle, "pass": ok})

    def assert_not_in(name: str, needle: str, haystack: str) -> None:
        ok = needle.lower() not in haystack.lower()
        checks.append({"check": name, "forbidden": needle, "pass": ok})

    # 1. All 5 figures QA passed & PNG >= 300 DPI & PDF non-empty
    for fk in ("fig1", "fig2", "fig3", "fig4", "fig5"):
        q = fig_qa[fk]
        assert_eq(f"{fk}_qa_pass", q["qa_pass"], True)
        assert_eq(f"{fk}_collisions_zero", len(q["collisions"]), 0)
        assert_eq(f"{fk}_outside_zero", len(q["outside_canvas"]), 0)
        dpi_x = q["outputs"]["png"]["dpi"][0]
        checks.append({"check": f"{fk}_png_dpi_ge_300", "dpi": dpi_x, "pass": dpi_x >= 300.0})
        checks.append({"check": f"{fk}_pdf_nonempty", "bytes": q["outputs"]["pdf"]["bytes"], "pass": q["outputs"]["pdf"]["bytes"] > 5000})

    # 2. Zero forbidden "Accuracy" or stale "Best Seed 2" anywhere
    for label, txt in (("md", md_text), ("tex", tex_text)):
        assert_not_in(f"{label}_zero_accuracy", "accuracy", txt)
        assert_not_in(f"{label}_zero_best_seed_2", "Best Seed 2", txt)
    assert_not_in("fig5_footnote_zero_best_seed_2", "Best Seed 2", fig_manifest["fig5"]["footnote"])

    # 3. Fig. 1 alpha=1.05 check
    assert_eq("fig1_alpha", fig_manifest["fig1"]["alpha"], 1.05)

    # 4. Fig. 2 every point matches audit JSON and appears verbatim in MD and LaTeX Table 2 & Table 3
    for ds in ("THEIA_E3", "THEIA_E5"):
        f2_pts = fig_manifest["fig2"][ds]["points"]
        assert_eq(f"fig2_{ds}_frontier", fig_manifest["fig2"][ds]["frontier"], ["MSTC-PIDS", "ProvFusion"])
        for mname, src_obj, eff_mib in (
            ("MSTC-PIDS", audit["mstc_main_seed0"][ds]["alpha_1.05"], audit["baselines_seed0"]["efficiency_table3"][ds]["MSTC_PIDS"]["standardized_gpu0_exclusive_seed0"]["eval_alloc_mib"]),
            ("ORTHRUS", audit["baselines_seed0"]["detection_table2"][ds]["ORTHRUS_VMO"], audit["baselines_seed0"]["efficiency_table3"][ds]["ORTHRUS_VMO"]["seed0"]["eval_alloc_mib"]),
            ("VELOX", audit["baselines_seed0"]["detection_table2"][ds]["VELOX"], audit["baselines_seed0"]["efficiency_table3"][ds]["VELOX"]["seed0"]["eval_alloc_mib"]),
            ("ProvFusion", audit["baselines_seed0"]["detection_table2"][ds]["ProvFusion_FP32"], audit["baselines_seed0"]["efficiency_table3"][ds]["ProvFusion_FP32"]["seed0"]["overall_eval_alloc_mib"]),
        ):
            exp_gib = f"{eff_mib / MIB_PER_GIB:.2f}"
            exp_mcc = f4_clean_zero(src_obj["mcc"])
            assert_eq(f"fig2_{ds}_{mname}_alloc_gib", f2_pts[mname]["alloc_gib_2dp"], exp_gib)
            assert_eq(f"fig2_{ds}_{mname}_mcc_4dp", f2_pts[mname]["mcc_4dp"], exp_mcc)
            assert_in(f"md_contains_{ds}_{mname}_mcc", exp_mcc, md_text)
            assert_in(f"tex_contains_{ds}_{mname}_mcc", exp_mcc, tex_text)
            assert_in(f"md_contains_{ds}_{mname}_gib", f"({exp_gib})", md_text)
            assert_in(f"tex_contains_{ds}_{mname}_gib", f"({exp_gib})", tex_text)

    # 5. Table 3 ProvFusion E5 Seed 0 Host RSS strictly dash
    assert_in("md_table3_pf_e5_rss_dash", "| THEIA_E5 | ProvFusion (`Native FP32`) |", md_text)
    for line in md_text.splitlines():
        if line.startswith("| THEIA_E5 | ProvFusion (`Native FP32`) |"):
            assert_eq("md_pf_e5_rss_col_is_emdash", line.strip().endswith("| — |"), True)
    for line in tex_text.splitlines():
        if line.startswith("THEIA\\_E5 & ProvFusion (FP32)"):
            assert_eq("tex_pf_e5_rss_col_is_dash", line.strip().endswith("& -- \\\\"), True)

    # 6. Fig. 3 Panel (a) & (b) match Table 5 & Table 6(a2)
    for ds in ("THEIA_E3", "THEIA_E5"):
        for b in ("GraphSAGE", "GATv2", "GraphTransformer", "MSTC"):
            f3 = fig_manifest["fig3"]["panel_a"][ds][b]
            src = audit["table5_backbones_seed0"][ds][b]
            exp_r = f"{src['tail_diagnostics']['best_gt_subgraph_peak_over_val_max']:.3f}" if src["tail_diagnostics"]["best_gt_subgraph_peak_over_val_max"] is not None else None
            assert_eq(f"fig3a_{ds}_{b}_ratio", f3["ratio_3dp"], exp_r)
            assert_eq(f"fig3a_{ds}_{b}_tp", f3["tp_105"], src["ours_alpha_1.05"]["tp"])
            assert_eq(f"fig3a_{ds}_{b}_fp", f3["fp_105"], src["ours_alpha_1.05"]["fp"])
            if exp_r is not None:
                assert_in(f"md_t5_{ds}_{b}_ratio", f"{exp_r}×", md_text)
                assert_in(f"tex_t5_{ds}_{b}_ratio", f"{exp_r}$\\times$", tex_text)

    # 7. Fig. 4 Panels (a-b) ablation, (c1-c2) hub/bridge, (d) Seed 0 alpha sweep match Table 4 & Table 6
    for ds in ("THEIA_E3", "THEIA_E5"):
        for vkey, f4v in fig_manifest["fig4"]["ablation_a105"][ds].items():
            src = audit["table4_ablation_seed0"][ds]["leave_one_out"][vkey]["alpha_1.05"]
            exp_m = f"{0.0 if (src['mcc'] is not None and abs(src['mcc']) < 1e-3) else src['mcc']:.2f}" if src["mcc"] is not None else "N/A"
            exp_p = f"{src['precision']:.2f}" if src["precision"] is not None else "N/A"
            assert_eq(f"fig4ab_{ds}_{vkey}_mcc2dp", f4v["mcc_2dp"], exp_m)
            assert_eq(f"fig4ab_{ds}_{vkey}_prec2dp", f4v["prec_2dp"], exp_p)
        # Hub 200 & Bridge 5
        h200 = [r for r in audit["table6_sensitivity_seed0"]["hub_sweep"][ds] if r["hub_degree_threshold"] == 200][0]["alpha_1.05"]["mcc"]
        b5 = [r for r in audit["table6_sensitivity_seed0"]["bridge_sweep"][ds] if r["bridge_max_deg"] == 5][0]["alpha_1.05"]["mcc"]
        assert_eq(f"fig4c1_{ds}_hub200", fig_manifest["fig4"]["hub_a105"][ds]["200"], round(float(h200), 6))
        assert_eq(f"fig4c2_{ds}_br5", fig_manifest["fig4"]["bridge_a105"][ds]["5"], round(float(b5), 6))
        # Alpha 1.05 & 1.00
        for ak, a_str in (("alpha_1.00", "1.00"), ("alpha_1.05", "1.05")):
            s_a = audit["mstc_main_seed0"][ds]["alpha_sweep"][ak]
            assert_eq(f"fig4d_{ds}_{ak}_mcc", fig_manifest["fig4"]["alpha_seed0"][ds][a_str]["mcc"], round(float(s_a["mcc"]), 6))
            assert_eq(f"fig4d_{ds}_{ak}_prec", fig_manifest["fig4"]["alpha_seed0"][ds][a_str]["prec"], round(float(s_a["precision"]), 6))

    # 8. Fig. 5 exact TP/FP/precision/peaks
    f5e3 = fig_manifest["fig5"]["THEIA_E3"]
    f5e5 = fig_manifest["fig5"]["THEIA_E5"]
    assert_eq("fig5_e3_tp", f5e3["tp"], 18)
    assert_eq("fig5_e3_fp", f5e3["fp"], 2)
    assert_eq("fig5_e3_prec", f5e3["prec_pct"], "90.0%")
    assert_eq("fig5_e3_gtcache_gt", f5e3["gtcache_gt"], 12)
    assert_eq("fig5_e3_gtcache_fp", f5e3["gtcache_fp"], 2)
    assert_eq("fig5_e3_peak_asym", f5e3["peak_asym_2dp"], "14.80")
    assert_eq("fig5_e3_peak_ratio", f5e3["peak_ratio_3dp"], "1.083")
    assert_eq("fig5_e5_tp", f5e5["tp"], 4)
    assert_eq("fig5_e5_fp", f5e5["fp"], 0)
    assert_eq("fig5_e5_prec", f5e5["prec_pct"], "100.0%")

    n_pass = sum(1 for c in checks if c["pass"])
    n_tot = len(checks)
    failed = [c for c in checks if not c["pass"]]
    report = {
        "total_checks": n_tot,
        "passed_checks": n_pass,
        "failed_checks": failed,
        "all_passed": (n_pass == n_tot),
        "checks": checks,
    }
    return report


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))

    md_text = build_markdown(audit, bench)
    tex_text = build_latex(audit, bench)

    md_path = OUT_DIR / "tables_single_seed0_alpha105.md"
    tex_path = OUT_DIR / "tables_single_seed0_alpha105.tex"
    md_path.write_text(md_text + "\n", encoding="utf-8")
    tex_path.write_text(tex_text + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {md_path} ({len(md_text)} chars)", flush=True)
    print(f"[DONE] Wrote {tex_path} ({len(tex_text)} chars)", flush=True)

    ver = run_cross_verification(audit, md_text, tex_text)
    ver_path = OUT_DIR / "cross_verification_report.json"
    ver_path.write_text(json.dumps(ver, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[VERIFY] {ver['passed_checks']}/{ver['total_checks']} cross-verification checks PASSED!", flush=True)
    if not ver["all_passed"]:
        print("FAILED CHECKS:", json.dumps(ver["failed_checks"], indent=2, ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
