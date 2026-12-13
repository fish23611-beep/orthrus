#!/usr/bin/env python3
"""Build consolidated 9-method unified Seed 0 comparison tables (.md, .csv, .tex)
combining:
  - 4 frozen local systems (Native_ORTHRUS_VMO, VELOX, ProvFusion, MSTC-PIDS) at Seed 0
  - 5 newly reproduced PIDSMaker 6.0.0 external baselines (THREATRACE, NODLINK, MAGIC, FLASH, KAIROS) at Seed 0

Outputs to /mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro/metrics/:
  - FINAL_9METHODS_UNIFIED_TABLE_ZH.md
  - final_9methods_unified_seed0.csv
  - final_9methods_unified_seed0.tex
  - final_9methods_unified_seed0.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path("/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro")
METRICS_DIR = ROOT / "metrics"
LOCAL_3SEED_JSON = Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds/local_3seed_metrics.json")
LOCAL_BASELINES_JSON = Path("/mnt/datadisk/yby/mstc/main_comparison/main_comparison_baselines_metrics.json")

PROTOCOL_NOTES = {
    "THREATRACE": "原生复现（多子模型集成 + top1/top2<1.5 规则，无泄漏）",
    "NODLINK": "无泄漏协议版（Scheme B1 良性 min_val_loss 选模，保留原生 val p90 判决）",
    "MAGIC": "Val-Calibrated 协议适配版（Scheme B1 epoch 11；阈值由测试集 mean 改为严格良性 mean(val_magic_score)）",
    "FLASH": "因果防泄漏特征适配版（Scheme C1 切分/按日因果特征推断 + Scheme B1 epoch 11 完整 12 快照集成；保留单窗置信度归一化与论文常数 0.53）",
    "KAIROS": "PIDSMaker 节点级无泄漏协议版（Scheme B1 良性 min_val_loss 选模 + 节点最大边损失 + val max 阈值；保留 TGN 每日重置因果在线记忆，不含原论文测试集 IDF 队列）",
    "Native_ORTHRUS (VMO)": "本地冻结归档（Seed 0，无泄漏 train-only W2V + val max，无 K-means）",
    "VELOX": "本地冻结归档（Seed 0，无泄漏 train-only W2V + val max，无 K-means）",
    "ProvFusion": "本地冻结归档（Seed 0，无泄漏 train-only W2V + 7 视角验证集投票 + 无标签确定性 ADP）",
    "MSTC-PIDS (Frozen α=1.05×val_max)": "本地冻结归档（Seed 0，无泄漏 train-only + 冻结验证集门控 + 无标签分层 ADP）",
}


def _find_pidsmaker_eval(dataset: str, method: str) -> Path:
    preferred = METRICS_DIR / f"{dataset}_{method}_seed0_b1_unified_eval.json"
    if preferred.exists():
        return preferred
    if dataset == "THEIA_E3" and method == "threatrace":
        p1 = METRICS_DIR / "THEIA_E3_threatrace_phase1_accept_seed0_unified_eval.json"
        if p1.exists():
            return p1
    raise FileNotFoundError(f"Missing unified eval JSON for {dataset}/{method} in {METRICS_DIR}")


def load_local_4_seed0(dataset: str) -> list[dict[str, Any]]:
    l3 = json.loads(LOCAL_3SEED_JSON.read_text())
    mc = json.loads(LOCAL_BASELINES_JSON.read_text())
    ref_n = 699295 if dataset == "THEIA_E3" else 747452
    ref_gt = 118 if dataset == "THEIA_E3" else 69

    rows = []

    # 1. Native_ORTHRUS_VMO
    s0_o = [s for s in l3["methods"]["Native_ORTHRUS_VMO"][dataset]["seeds"] if s["seed"] == 0][0]
    m_o = s0_o["metrics"]
    rows.append(
        {
            "dataset": dataset,
            "group": "Local (Frozen Seed 0)",
            "method": "Native_ORTHRUS (VMO)",
            "seed": 0,
            "selected_epoch": s0_o.get("selected_epoch", -1),
            "covered_nodes": ref_n,
            "ref_nodes": ref_n,
            "missing_nodes": 0,
            "covered_gt": ref_gt,
            "ref_gt": ref_gt,
            "tp": int(m_o["tp"]),
            "fp": int(m_o["fp"]),
            "fn": int(m_o["fn"]),
            "prec": float(m_o["precision"]),
            "rec": float(m_o["recall"]),
            "f1": float(m_o["f1"]),
            "mcc": float(m_o["mcc"]),
            "auroc": float(m_o["auroc"]),
            "auprc": float(m_o["auprc"]),
            "adp": float(m_o["adp"]),
            "adp_rev": None,
            "protocol_note": PROTOCOL_NOTES["Native_ORTHRUS (VMO)"],
        }
    )

    # 2. VELOX
    s0_v = [s for s in mc["velox"][dataset]["seeds"] if s["seed"] == 0][0]
    rows.append(
        {
            "dataset": dataset,
            "group": "Local (Frozen Seed 0)",
            "method": "VELOX",
            "seed": 0,
            "selected_epoch": s0_v.get("model_epoch_dir", ""),
            "covered_nodes": int(s0_v["intersection_nodes"]),
            "ref_nodes": int(s0_v["ref_nodes"]),
            "missing_nodes": int(s0_v["ref_nodes"] - s0_v["intersection_nodes"]),
            "covered_gt": ref_gt,
            "ref_gt": ref_gt,
            "tp": int(s0_v["tp"]),
            "fp": int(s0_v["fp"]),
            "fn": int(s0_v["fn"]),
            "prec": float(s0_v["prec"]),
            "rec": float(s0_v["rec"]),
            "f1": float(s0_v["f1"]),
            "mcc": float(s0_v["mcc"]),
            "auroc": float(s0_v["auroc"]),
            "auprc": float(s0_v["auprc"]),
            "adp": float(s0_v["adp"]),
            "adp_rev": float(s0_v["adp_tiebreak_reverse"]),
            "protocol_note": PROTOCOL_NOTES["VELOX"],
        }
    )

    # 3. ProvFusion
    pf_sub = mc["provfusion"][dataset]
    pf_seeds = pf_sub["native"]["seeds"] if "native" in pf_sub else pf_sub["seeds"]
    s0_p = [s for s in pf_seeds if s["seed"] == 0][0]
    rows.append(
        {
            "dataset": dataset,
            "group": "Local (Frozen Seed 0)",
            "method": "ProvFusion",
            "seed": 0,
            "selected_epoch": "native",
            "covered_nodes": int(s0_p["intersection_nodes"]),
            "ref_nodes": int(s0_p["ref_nodes"]),
            "missing_nodes": int(s0_p["ref_nodes"] - s0_p["intersection_nodes"]),
            "covered_gt": ref_gt,
            "ref_gt": ref_gt,
            "tp": int(s0_p["tp"]),
            "fp": int(s0_p["fp"]),
            "fn": int(s0_p["fn"]),
            "prec": float(s0_p["prec"]),
            "rec": float(s0_p["rec"]),
            "f1": float(s0_p["f1"]),
            "mcc": float(s0_p["mcc"]),
            "auroc": float(s0_p["auroc"]),
            "auprc": float(s0_p["auprc"]),
            "adp": float(s0_p["adp"]),
            "adp_rev": float(s0_p["adp_tiebreak_reverse"]),
            "protocol_note": PROTOCOL_NOTES["ProvFusion"],
        }
    )

    # 4. MSTC-PIDS
    s0_m = [s for s in l3["methods"]["MSTC-PIDS"][dataset]["seeds"] if s["seed"] == 0][0]
    m_m = s0_m["metrics"]
    rows.append(
        {
            "dataset": dataset,
            "group": "Local (Frozen Seed 0)",
            "method": "MSTC-PIDS (Frozen α=1.05×val_max)",
            "seed": 0,
            "selected_epoch": s0_m.get("best_epoch", -1),
            "covered_nodes": ref_n,
            "ref_nodes": ref_n,
            "missing_nodes": 0,
            "covered_gt": ref_gt,
            "ref_gt": ref_gt,
            "tp": int(m_m["tp"]),
            "fp": int(m_m["fp"]),
            "fn": int(m_m["fn"]),
            "prec": float(m_m["precision"]),
            "rec": float(m_m["recall"]),
            "f1": float(m_m["f1"]),
            "mcc": float(m_m["mcc"]),
            "auroc": float(m_m["auroc"]),
            "auprc": float(m_m["auprc"]),
            "adp": float(m_m["adp"]),
            "adp_rev": None,
            "protocol_note": PROTOCOL_NOTES["MSTC-PIDS (Frozen α=1.05×val_max)"],
        }
    )
    return rows


def load_pidsmaker_5_seed0(dataset: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    main_rows = []
    aux_rows = []
    for method_key, display in [
        ("threatrace", "THREATRACE"),
        ("nodlink", "NODLINK"),
        ("magic", "MAGIC"),
        ("flash", "FLASH"),
        ("kairos", "KAIROS"),
    ]:
        ep = _find_pidsmaker_eval(dataset, method_key)
        d = json.loads(ep.read_text())
        nm = d["native_metrics"]
        res = d.get("resources", {})
        pt = res.get("phase_telemetry", {})
        tt = pt.get("task_times_s", {})
        tr = pt.get("training", {})
        inf_te = pt.get("inference", {}).get("test_selected", {})
        post = pt.get("postproc", {})
        hr = res.get("host_ram", {})
        gv = res.get("gpu_vram", {})

        main_rows.append(
            {
                "dataset": dataset,
                "group": "PIDSMaker 6.0.0 (Repro Seed 0)",
                "method": display,
                "seed": int(d["seed"]),
                "selected_epoch": int(d["selected_epoch"]),
                "covered_nodes": int(d["covered_nodes"]),
                "ref_nodes": int(d["ref_nodes"]),
                "missing_nodes": int(d["missing_nodes"]),
                "extra_nodes": int(d["extra_nodes"]),
                "covered_gt": int(d["covered_gt_nodes"]),
                "ref_gt": int(d["ref_gt_nodes"]),
                "unique_scores": int(d["unique_continuous_scores"]),
                "threshold_method": d["threshold_method"],
                "threshold_native": float(d["threshold_native"]),
                "tp": int(nm["tp"]),
                "fp": int(nm["fp"]),
                "fn": int(nm["fn"]),
                "prec": float(nm["prec"]),
                "rec": float(nm["rec"]),
                "f1": float(nm["f1"]),
                "mcc": float(nm["mcc"]),
                "auroc": float(nm["auroc"]),
                "auprc": float(nm["auprc"]),
                "adp": float(nm["adp"]),
                "adp_rev": float(nm["adp_tiebreak_reverse"]),
                "protocol_note": PROTOCOL_NOTES[display],
                "gpu0_free_mib": res.get("gpu0_free_mib") if res.get("gpu0_free_mib") is not None else res.get("gpu_before", {}).get("memory_free_mib"),
                "gpu_exclusive": res.get("gpu_exclusive") if res.get("gpu_exclusive") is not None else res.get("gpu_exclusive_idle_at_start"),
                "t_preprocess_s": tt.get("time_preprocess_total"),
                "t_train_pure_s": tr.get("train_pure_s"),
                "t_val_s": tr.get("val_selection_total_wall_s"),
                "t_test_infer_pure_s": inf_te.get("pure_infer_s"),
                "t_test_wall_s": inf_te.get("wall_s"),
                "t_postproc_s": post.get("node_agg_thresh_export_s"),
                "t_e2e_wall_s": res.get("e2e_wall_s"),
                "vram_train_alloc_mib": gv.get("train_alloc_peak_mib"),
                "vram_test_alloc_mib": gv.get("test_alloc_peak_mib"),
                "vram_max_reserved_mib": max(
                    [x for x in (gv.get("train_reserved_peak_mib"), gv.get("val_reserved_peak_mib"), gv.get("test_reserved_peak_mib")) if x is not None] or [0.0]
                ),
                "vram_nvml_proc_peak_mib": gv.get("nvml_proc_peak_mib"),
                "ram_ru_maxrss_gib": hr.get("ru_maxrss_gib"),
                "ram_tree_pss_gib": hr.get("tree_pss_peak_gib"),
                "ram_cgroup_peak_gib": hr.get("cgroup_peak_gib"),
                "ram_cgroup_anon_gib": hr.get("cgroup_anon_peak_gib"),
                "disk_before_prune_gib": res.get("disk", {}).get("artifact_gib_before_prune"),
                "source_json": str(ep),
            }
        )

        aux = d.get("aux_val_threshold_metrics", {})
        for tname in ("val_max", "val_p999", "val_p995"):
            if tname in aux:
                am = aux[tname]
                aux_rows.append(
                    {
                        "dataset": dataset,
                        "method": display,
                        "val_rule": tname,
                        "threshold": float(am["threshold"]),
                        "tp": int(am["tp"]),
                        "fp": int(am["fp"]),
                        "fn": int(am["fn"]),
                        "prec": float(am["prec"]),
                        "rec": float(am["rec"]),
                        "f1": float(am["f1"]),
                        "mcc": float(am["mcc"]),
                        "fpr": float(am["fpr"]),
                    }
                )
    return main_rows, aux_rows


def _fmt_f(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def main() -> None:
    all_main: list[dict[str, Any]] = []
    all_aux: list[dict[str, Any]] = []
    by_ds: dict[str, dict[str, Any]] = {}

    for ds in ("THEIA_E3", "THEIA_E5"):
        pm_rows, aux_rows = load_pidsmaker_5_seed0(ds)
        loc_rows = load_local_4_seed0(ds)
        combined = pm_rows + loc_rows
        by_ds[ds] = {"main": combined, "pidsmaker": pm_rows, "local": loc_rows, "aux": aux_rows}
        all_main.extend(combined)
        all_aux.extend(aux_rows)

    # 1. Save JSON
    out_json = METRICS_DIR / "final_9methods_unified_seed0.json"
    out_json.write_text(json.dumps({"by_dataset": by_ds, "all_main": all_main, "all_aux": all_aux}, indent=2) + "\n")

    # 2. Save CSV
    out_csv = METRICS_DIR / "final_9methods_unified_seed0.csv"
    csv_fields = [
        "dataset", "group", "method", "seed", "selected_epoch",
        "covered_nodes", "ref_nodes", "missing_nodes", "covered_gt", "ref_gt",
        "tp", "fp", "fn", "prec", "rec", "f1", "mcc", "auroc", "auprc", "adp", "adp_rev",
        "protocol_note",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_main)

    # 3. Save LaTeX table
    tex_lines = [
        "% Auto-generated 9-method unified Seed 0 comparison table (zero Accuracy, label-free ADP)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Unified Leak-Free Node-Level Detection Comparison on THEIA\_E3 (699,295 nodes, 118 GT) and THEIA\_E5 (747,452 nodes, 69 GT), Seed 0.}",
        r"\label{tab:unified_9methods_seed0}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Method & TP & FP & FN & Prec & Rec & F1 & MCC & AUROC & AUPRC & ADP \\",
        r"\midrule",
    ]
    for ds_i, ds in enumerate(("THEIA_E3", "THEIA_E5")):
        ds_tex = ds.replace("_", r"\_")
        for r in by_ds[ds]["main"]:
            m_tex = r["method"].replace("_", r"\_").replace("α", r"$\alpha$").replace("×", r"$\times$")
            tex_lines.append(
                f"{ds_tex} & {m_tex} & {r['tp']} & {r['fp']:,} & {r['fn']} & "
                f"{r['prec']:.4f} & {r['rec']:.4f} & {r['f1']:.4f} & {r['mcc']:.4f} & "
                f"{r['auroc']:.4f} & {r['auprc']:.4f} & {r['adp']:.4f} \\\\"
            )
        if ds_i == 0:
            tex_lines.append(r"\midrule")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    out_tex = METRICS_DIR / "final_9methods_unified_seed0.tex"
    out_tex.write_text("\n".join(tex_lines) + "\n")

    # 4. Save Chinese Markdown comprehensive report
    md = [
        "# 9 方法完全同条件（Seed 0 / 无泄漏 / 共同 UUID 全集）最终对照总表",
        "",
        "- **统一冻结评测全集**：",
        "  - `THEIA_E3`：Train `2018-04-02..05`（活跃日 `04-03..05`）/ Val `2018-04-09` / Test `2018-04-10,12,13`，共同测试节点 **`699,295`**，原版 ORTHRUS GT **`118`**（2 个攻击）。",
        "  - `THEIA_E5`：Train `2019-05-08..10` / Val `2019-05-11` / Test `2019-05-14,15`，共同测试节点 **`747,452`**，原版 ORTHRUS GT **`69`**（1 个攻击）。",
        "- **严格无泄漏与无标签排序协议**：5 个 PIDSMaker 6.0.0 外部基线均禁用 `--tuned`、固定 `Seed 0`、执行方案 B1 选模（仅唯一选中轮次跑测试推理）、统一无标签确定性 `node_uuid` 平局打破计算 ADP（含反向 tie-break 校核），**全程零 Accuracy**。",
        "",
    ]

    for idx, ds in enumerate(("THEIA_E3", "THEIA_E5"), 1):
        md.append(f"## {idx}. {ds} 九方法主对照表（Seed 0，原生判决口径）")
        md.append("")
        md.append("| 方法 | 来源 / 选模轮次 | 共同 UUID 覆盖率 | GT 覆盖 | TP | FP | FN | Prec | Rec | F1 | MCC | AUROC | AUPRC | ADP（无标签） |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in by_ds[ds]["main"]:
            cov = f"{r['covered_nodes']:,}/{r['ref_nodes']:,} ({100*r['covered_nodes']/r['ref_nodes']:.2f}%)"
            gt_s = f"{r['covered_gt']}/{r['ref_gt']}"
            src_s = f"{'PIDSMaker 6.0.0' if 'PIDSMaker' in r['group'] else 'Local'} (ep {r['selected_epoch']})"
            md.append(
                f"| **{r['method']}** | {src_s} | {cov} | {gt_s} | {r['tp']} | {r['fp']:,} | {r['fn']} | "
                f"{r['prec']:.4f} | {r['rec']:.4f} | {r['f1']:.4f} | {r['mcc']:.4f} | "
                f"{r['auroc']:.4f} | {r['auprc']:.4f} | {r['adp']:.4f} |"
            )
        md.append("")

    md.append("## 3. 5 外部基线离线统一验证集阈值辅助对照表（严格 Val-Only：`val_max / val_p99.9 / val_p99.5`）")
    md.append("")
    md.append("| 数据集 | 基线 | 验证集阈值规则 | 阈值 | TP | FP | FN | Prec | Rec | F1 | MCC | FPR |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in all_aux:
        md.append(
            f"| {r['dataset']} | **{r['method']}** | `{r['val_rule']}` | {r['threshold']:.6f} | "
            f"{r['tp']} | {r['fp']:,} | {r['fn']} | {r['prec']:.4f} | {r['rec']:.4f} | "
            f"{r['f1']:.4f} | {r['mcc']:.4f} | {r['fpr']:.6f} |"
        )
    md.append("")

    md.append("## 4. 5 外部基线六段耗时、三口径显存与宿主内存实测明细（GPU 0 实测记录）")
    md.append("")
    md.append("> 注：`gpu_exclusive=False` 表示启动时 GPU 0 存在外部进程 `PID 34627` 占用（已如实记录 `gpu0_free_mib`），故本表耗时与 NVML 峰值附带共享卡槽注记，仅与同口径阶段对比，严禁跨窗口折算加速倍数。")
    md.append("")
    md.append("| 数据集 | 基线 | GPU0 空闲(MiB) / 独占 | 预处理(s) | 纯训练(s) | 验证选模(s) | 纯测试前向(s) | 测试含落盘(s) | 后处理导出(s) | 端到端(s) | VRAM Alloc(Tr/Te MiB) | VRAM Resv/NVML(MiB) | Host RSS / PSS / Cgroup(GiB) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for ds in ("THEIA_E3", "THEIA_E5"):
        for r in by_ds[ds]["pidsmaker"]:
            gpu_s = f"{r['gpu0_free_mib']} / {'Y' if r['gpu_exclusive'] else 'N'}"
            alloc_s = f"{_fmt_f(r['vram_train_alloc_mib'],1)} / {_fmt_f(r['vram_test_alloc_mib'],1)}"
            resv_s = f"{_fmt_f(r['vram_max_reserved_mib'],1)} / {r['vram_nvml_proc_peak_mib']}"
            ram_s = f"{_fmt_f(r['ram_ru_maxrss_gib'],2)} / {_fmt_f(r['ram_tree_pss_gib'],2)} / {_fmt_f(r['ram_cgroup_peak_gib'],2)}"
            md.append(
                f"| {ds} | **{r['method']}** | {gpu_s} | {_fmt_f(r['t_preprocess_s'],1)} | "
                f"{_fmt_f(r['t_train_pure_s'],1)} | {_fmt_f(r['t_val_s'],2)} | "
                f"{_fmt_f(r['t_test_infer_pure_s'],3)} | {_fmt_f(r['t_test_wall_s'],2)} | "
                f"{_fmt_f(r['t_postproc_s'],1)} | {_fmt_f(r['t_e2e_wall_s'],1)} | "
                f"{alloc_s} | {resv_s} | {ram_s} |"
            )
    md.append("")

    md.append("## 5. 协议适配与原生算法边界显式声明")
    md.append("")
    md.append("| 方法 | 协议状态与适配说明 |")
    md.append("|---|---|")
    for k, v in PROTOCOL_NOTES.items():
        md.append(f"| **{k}** | {v} |")
    md.append("")

    out_md = METRICS_DIR / "FINAL_9METHODS_UNIFIED_TABLE_ZH.md"
    out_md.write_text("\n".join(md) + "\n")
    print(f"Generated:\n  {out_md}\n  {out_csv}\n  {out_tex}\n  {out_json}")


if __name__ == "__main__":
    main()
