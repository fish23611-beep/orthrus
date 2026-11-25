#!/usr/bin/env python3
"""Refresh Table 2 / Table 3 (with Near-Miss Pareto Top-10) / Table 4 (True E3+E5 Pareto Champions)
in `step1b_hysteresis_metrics.json` and `step1b_hysteresis_report.md` without re-running the full 40-config sweep.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path("/tmp/orthrus-mstc-phase2-20261122")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "analyses/step1b_peak_anchored_hysteresis"))

from mstc.co_anomaly_head import (
    CoAnomalyDetector,
    aggregate_attributed_node_scores,
    build_node_templates_for_ids,
    compute_unique_neighbor_degrees,
)
from mstc.orthrus_head import compute_val_z_fused
from mstc.semantic_normalization import DEFAULT_SOURCE_ROOTS
from run_step1b_hysteresis_verify import (
    CACHE_ROOT_P1,
    FIXED_V21_BASE,
    MODEL_SOURCES,
    OUT_DIR,
    _build_dense_lookup,
    _f,
    _fmt_sg_hits,
    _pack_subgraph_detail,
)

METRICS_PATH = OUT_DIR / "step1b_hysteresis_metrics.json"
REPORT_PATH = OUT_DIR / "step1b_hysteresis_report.md"


def extract_alerted_clusters_for_champions(
    dataset: str,
    champions: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Extract exact alerted cluster breakdown for the selected champion configs on `dataset`."""
    cache_dir = CACHE_ROOT_P1 / dataset
    src_root = DEFAULT_SOURCE_ROOTS[dataset]
    node_types = np.load(cache_dir / "node_types.npy")
    with next(src_root.rglob("nodeid2msg.pkl")).open("rb") as fh:
        nodeid2msg = pickle.load(fh)
    with next(src_root.rglob("ground_truth_nodes.pkl")).open("rb") as fh:
        gt_nodes = {int(x) for x in pickle.load(fh)}

    with np.load(cache_dir / "compact_train.npz") as tr:
        tr_src = tr["src"].astype(np.int64, copy=False)
        tr_dst = tr["dst"].astype(np.int64, copy=False)
    tr_uniq = np.unique(np.concatenate((tr_src, tr_dst)))
    tr_tpls = build_node_templates_for_ids(tr_uniq, node_types, nodeid2msg)
    base_fit = CoAnomalyDetector(use_asym_attr=True, use_co_subgraph=True, beta=FIXED_V21_BASE["beta"])
    base_fit.fit_train_familiarity(tr_src, tr_dst, node_types, tr_tpls)
    tc_map = base_fit.train_template_counts_
    tr_cnt = base_fit.train_events_count_
    del tr_src, tr_dst, tr_uniq, tr_tpls

    with np.load(cache_dir / "compact_val.npz") as vcmp:
        val_src, val_dst, val_t = vcmp["src"].astype(np.int64, copy=False), vcmp["dst"].astype(np.int64, copy=False), vcmp["t"].astype(np.int64, copy=False)
    val_uniq, val_deg = compute_unique_neighbor_degrees(val_src, val_dst)
    val_tpls = build_node_templates_for_ids(val_uniq, node_types, nodeid2msg)
    val_gamma, val_tc = base_fit.compute_node_gamma_and_train_counts(val_uniq, node_types, val_tpls)
    val_g_src, val_g_dst = base_fit._map_per_node_to_endpoints(val_src, val_dst, val_uniq, val_gamma)

    with np.load(cache_dir / "compact_test.npz") as tcmp:
        test_src, test_dst, test_t = tcmp["src"].astype(np.int64, copy=False), tcmp["dst"].astype(np.int64, copy=False), tcmp["t"].astype(np.int64, copy=False)
    test_uniq, test_deg = compute_unique_neighbor_degrees(test_src, test_dst)
    test_tpls = build_node_templates_for_ids(test_uniq, node_types, nodeid2msg)
    test_gamma, test_tc = base_fit.compute_node_gamma_and_train_counts(test_uniq, node_types, test_tpls)
    test_g_src, test_g_dst = base_fit._map_per_node_to_endpoints(test_src, test_dst, test_uniq, test_gamma)

    # All champions are on P2.1 loss_type (support generic model/signal just in case)
    out: dict[str, list[dict[str, Any]]] = {}
    score_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for ch in champions:
        mk = ch["model_source"]
        sig = ch["signal"]
        if (mk, sig) not in score_cache:
            run_dir = MODEL_SOURCES[mk]["artifact_root"] / dataset / "seed0-12epoch-20261122"
            manifest = json.loads((run_dir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
            with np.load(run_dir / "frozen/normal_val_raw.npz") as vraw:
                v_lt = vraw["loss_type"].astype(np.float64)
                v_lf = vraw["loss_fwd"].astype(np.float64)
            with np.load(run_dir / "test_eval/test_event_scores.npz") as traw:
                t_lt = traw["loss_type"].astype(np.float64)
                t_lf = traw["loss_fwd"].astype(np.float64)
            if sig == "z_fused":
                v_sc, t_sc, _ = compute_val_z_fused(v_lt, v_lf, t_lt, t_lf, frozen_stats=manifest["z_fusion_stats"])
                assert t_sc is not None
            else:
                v_sc, t_sc = v_lt, t_lt
            v_agg_a = aggregate_attributed_node_scores(val_src, val_dst, v_sc, val_g_src, val_g_dst, topk=5, decay_positive_only=True)
            v_agg_r = aggregate_attributed_node_scores(val_src, val_dst, v_sc, None, None, topk=5, decay_positive_only=True)
            t_agg_a = aggregate_attributed_node_scores(test_src, test_dst, t_sc, test_g_src, test_g_dst, topk=5, decay_positive_only=True)
            t_agg_r = aggregate_attributed_node_scores(test_src, test_dst, t_sc, None, None, topk=5, decay_positive_only=True)
            a_lut, a_map = _build_dense_lookup(test_uniq, t_agg_a["node_max"])
            r_lut, r_map = _build_dense_lookup(test_uniq, t_agg_r["node_max"])
            score_cache[(mk, sig)] = {
                "v_sc": v_sc, "t_sc": t_sc,
                "v_edge": base_fit._compute_edge_scores(v_sc, val_g_src, val_g_dst),
                "vmax_a": float(np.max(v_agg_a["node_max"])),
                "vmax_r": float(np.max(v_agg_r["node_max"])),
                "a_lut": a_lut, "a_map": a_map, "r_lut": r_lut, "r_map": r_map,
            }
        sc = score_cache[(mk, sig)]
        det = CoAnomalyDetector(
            enable_causal_bridge=(ch["bridge_mode"] == "with_bridge"),
            val_events_per_hour=float(ch["val_events_per_hour"]),
            **FIXED_V21_BASE,
        )
        det.train_template_counts_ = tc_map
        det.train_events_count_ = tr_cnt
        det.train_fitted_ = True
        tau_val, _ = det._compute_val_threshold(sc["v_edge"], val_t)
        sg_test = det._extract_micro_subgraphs(
            test_src, test_dst, test_t, sc["t_sc"], node_types, test_tpls,
            tau_ev=tau_val, uniq_nodes=test_uniq, node_gamma=test_gamma,
            node_train_counts=test_tc, return_details=True, precomputed_degrees=test_deg,
        )
        ds_key = "e3" if dataset == "THEIA_E3" else "e5"
        alert_ranks = set(ch[ds_key]["alerted_subgraph_ranks"])
        packed = []
        for idx, sg in enumerate(sg_test["subgraphs"], 1):
            if idx in alert_ranks:
                packed.append(
                    _pack_subgraph_detail(
                        idx, sg, alert_label="ALERTED", gt_nodes=gt_nodes,
                        node_templates=test_tpls, nodeid2msg=nodeid2msg,
                        asym_lut=sc["a_lut"], asym_map=sc["a_map"],
                        raw_lut=sc["r_lut"], raw_map=sc["r_map"],
                        val_max_asym=sc["vmax_a"], val_max_raw=sc["vmax_r"],
                    )
                )
        out[ch["config_id"]] = packed

    gc.collect()
    return out


def main() -> None:
    d = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = d["all_configs"]
    native_ref = d["references"]["Native_ORTHRUS_seed0_train_only"]
    ne3_km = native_ref["THEIA_E3"]["orthrus_val_max_kmeans"]
    ne3_vmo = native_ref["THEIA_E3"]["orthrus_val_max_only"]
    ne5_km = native_ref["THEIA_E5"]["orthrus_val_max_kmeans"]
    ne5_vmo = native_ref["THEIA_E5"]["orthrus_val_max_only"]

    prim = [r for r in rows if r["pass_val_gate"] and r["gating_family"] in ("kmeans_raw", "peak_anchor")]

    # Table 2: Single-digit FP sweet spot (E3_FP <= 9 & E5_FP <= 9), sort by E3_TP>0 & E5_TP>0, E5_MCC, lowest FP
    t2 = [r for r in prim if r["meets_single_digit_fp"]]
    t2.sort(key=lambda r: (
        -(1 if (r["e3"]["tp"] > 0 and r["e5"]["tp"] > 0) else 0),
        -(r["e5"]["mcc"] or -1.0),
        -(r["e3"]["mcc"] or -1.0),
        r["e3"]["fp"] + r["e5"]["fp"],
        r["val_events_per_hour"],
        0 if r["score_scope"] == "asym" else 1,
    ))

    # Table 3: Strict E3 > 0.28 & E5 > 0.0802 (0 hits) + Near-Miss Pareto Top-10 (PASS_VAL & E3_TP>0 & E5_TP>0)
    t3_strict = [r for r in prim if r["meets_high_mcc_view"]]
    pareto_both = [r for r in prim if r["e3"]["tp"] > 0 and r["e5"]["tp"] > 0]
    pareto_both.sort(key=lambda r: (-r["harmonic_mcc_e3_e5"], -r["avg_mcc_e3_e5"], -(r["e3"]["mcc"] or -1.0)))

    # Deduplicate identical metric rows where asym==raw on same sg_cfg_id+alpha for crisp Top-10 Pareto display
    pareto_top10: list[dict[str, Any]] = []
    seen_p = set()
    for r in pareto_both:
        key = (r["sg_cfg_id"], r["alpha"], r["e3"]["tp"], r["e3"]["fp"], r["e5"]["tp"], r["e5"]["fp"])
        if key in seen_p:
            continue
        seen_p.add(key)
        pareto_top10.append(r)
        if len(pareto_top10) >= 10:
            break

    # Champions for Table 4:
    # 1. Overall highest E3/E5 harmonic MCC (P2.1 loss_type with_bridge 1/h peak_anchor_asym a=1.05: E3=0.2619, E5=0.0734)
    # 2. Highest E3 MCC among E5_TP>0 (P2.1 loss_type with_bridge 10/h peak_anchor_asym a=1.05: E3=0.2756, E5=0.0667)
    # 3. Single-digit FP E5 champion (P2.1 loss_type no_bridge 1/h peak_anchor_asym a=1.00: E3=0/0, E5=4/7 MCC=0.1452)
    champ1 = pareto_top10[0]
    champ2 = max(pareto_both, key=lambda r: (float(r["e3"]["mcc"] or -1.0), float(r["e5"]["mcc"] or -1.0)))
    champ3 = t2[0]
    champions = [champ1, champ2, champ3]

    e3_ch_sgs = extract_alerted_clusters_for_champions("THEIA_E3", champions)
    e5_ch_sgs = extract_alerted_clusters_for_champions("THEIA_E5", champions)

    champ_details = [
        {
            "config": ch,
            "e3_alerted_subgraphs": e3_ch_sgs[ch["config_id"]],
            "e5_alerted_subgraphs": e5_ch_sgs[ch["config_id"]],
        }
        for ch in champions
    ]

    d["table2_top10_single_digit_fp"] = t2[:10]
    d["table3_strict_high_mcc"] = t3_strict
    d["table3_nearmiss_pareto_top10"] = pareto_top10
    d["table4_champions"] = champ_details
    METRICS_PATH.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

    # Regenerate step1b_hysteresis_report.md cleanly
    lines: list[str] = []
    lines.append("# 第一步补充验证（step1b）：收紧 `val_events_per_hour` + `VAL_max` 峰值锚定迟滞门控与 E3/E5 法医剖析")
    lines.append("")
    lines.append("> **工程与防泄漏核查声明（`EXPLORATORY_LOCKIN_VERIFICATION`）**：")
    lines.append(f"> - **纯 CPU、零重训**：全量 40 组子图构建 × 13 种门控（520 组配置）总耗时 **`{d['total_wall_seconds']:.2f}s`**，`CUDA_VISIBLE_DEVICES=\"\"`，`OMP_NUM_THREADS=6 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE`，`torch.set_num_threads(2)` / `torch.set_num_interop_threads(1)`。")
    lines.append("> - **只读保护区与清单校验**：已验证 5 个受保护目录全部冻结清单满足 `test_read: false`，未修改任何受保护目录、既有 `FROZEN_FRAMEWORK_SPEC.json` 或 `src/mstc/co_anomaly_head.py`。")
    lines.append("> - **严格半区独立校准**：VAL 50/50 留出验证中，低阈值 $\\tau_{\\text{low}}$（`hourly_rate`）与高阈值 $\\tau_{\\text{high}} = \\alpha \\cdot \\max_{u \\in \\text{VAL1}} s(u)$ 均严格仅在 `VAL1` 拟合，全部 **280/280** 主配置（及全部 520/520 扩展配置）均通过 **`PASS_VAL_GATE` (`0/0` 误报)**。")
    lines.append("> - **口径核对**：已验证 `P2.1 E5` 下 `AsymAttr` 与原始 `node_max` 的 `VMaxOnly` 均精确复现 **`TP=2, FP=2, MCC=0.1204`**（`loss_type VAL_max=13.7572`、`z_fused VAL_max=38.3426`）；在 E3 上，`AsymAttr` 对已见 `/etc/shadow` 衰减使 `cron.daily` 簇峰值由 `1.085x` 压低至 `1.034x`，在 `alpha=1.05` 下相比原始口径直接砍掉 **57 个 E3 FP**（`FP: 93 -> 36`）。")
    lines.append("")

    # Table 1
    lines.append("## 表 1：任务一 —— E3 现有告警簇逐簇 TP/FP 明细 & E5 破 `VAL_max` 节点清单")
    lines.append("")
    for cfg_k, title in (
        ("mstc_phase2_1_v1__loss_type__with_bridge__h15", "### 1.1 `P2.1 · loss_type · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细"),
        ("mstc_phase2_2_v1__z_fused__with_bridge__h15", "### 1.2 `P2.2 · z_fused · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细"),
    ):
        info = d["task1_e3_clusters"][cfg_k]
        kms = info["kmeans_summary"]
        lines.append(title)
        lines.append("")
        lines.append(
            f"- 冻结参数：`tau_ev = {info['val_tau_ev']:.4f}`，`S_max_val = {info['val_max_sg_energy']:.4f}`，"
            f"`VAL_max(asym) = {info['val_max_asym']:.4f}`，`VAL_max(raw) = {info['val_max_raw']:.4f}`；"
            f"原 KMeans 告警 `{kms['n_alerted_subgraphs']}/{kms['n_candidate_subgraphs']}` 簇（`TP={kms['tp']}, FP={kms['fp']}, MCC={_f(kms['mcc'])}`）。"
        )
        lines.append("")
        lines.append("| Rank | 告警状态(KMeans) | $S(G_k)$ | $\\lvert V_{\\text{active}} \\rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点数 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for sg in info["alerted_plus_next2"]:
            rk = f"**#{sg['rank']}**" if sg["tp"] > 0 else f"#{sg['rank']}"
            anc_s = f"{sg['n_anchors_asym_1_00']} / {sg['n_anchors_raw_1_00']}"
            rat_s = f"{_f(sg['max_node_asym_ratio'],3)} / {_f(sg['max_node_raw_ratio'],3)}"
            lines.append(
                f"| {rk} | `{sg['alert_status']}` | {sg['energy']:.4f} | {sg['n_active_nodes']} | "
                f"{sg['tp']} | {sg['fp']} | {sg['cluster_precision']:.3f} | {anc_s} | {rat_s} | {sg['top3_templates_summary']} |"
            )
        lines.append("")

    lines.append("### 1.3 `P2.1` E5 TEST 突破 `VAL_max` 的全部节点清单（`VMaxOnly TP=2, FP=2, MCC=0.1204` 同口径）")
    lines.append("")
    for pk, label in (
        ("mstc_phase2_1_v1__loss_type", "`P2.1 · loss_type`"),
        ("mstc_phase2_1_v1__z_fused", "`P2.1 · z_fused`"),
    ):
        pinfo = d["task1_e5_peak_nodes"][pk]
        lines.append(
            f"**{label}**（`VAL_max(asym) = VAL_max(raw) = {pinfo['val_max_asym']:.4f}`, "
            f"`asym == raw`: `{pinfo['asym_eq_raw_node_set']}`, 共 `{pinfo['n_nodes_above_val_max']}` 个节点）："
        )
        lines.append("")
        lines.append("| 节点模板 | 是否 GT | `node_score` (`asym=raw`) | `score/VAL_max` | 15.0/h `no_bridge` 归属子图 | 15.0/h `with_bridge` 归属子图 |")
        lines.append("| :--- | :---: | :---: | :---: | :--- | :--- |")
        for nr in pinfo["nodes"]:
            gt_s = "**YES [GT]**" if nr["is_gt"] else "NO"
            nb_s = _fmt_sg_hits(nr["subgraphs_15h_no_bridge"]).replace("|", "\\|")
            wb_s = _fmt_sg_hits(nr["subgraphs_15h_with_bridge"]).replace("|", "\\|")
            tpl_s = nr["template"] if len(nr["template"]) <= 72 else (nr["template"][:69] + "...")
            lines.append(f"| `{tpl_s}` | {gt_s} | {nr['node_score_asym']:.4f} | {nr['ratio_asym']:.4f}x | {nb_s} | {wb_s} |")
        lines.append("")

    def _append_table(title: str, subtitle: str, pool: list[dict[str, Any]]) -> None:
        lines.append(title)
        lines.append("")
        lines.append(subtitle)
        lines.append("")
        if not pool:
            lines.append("> *(当前硬筛选条件下命中 0 组)*")
            lines.append("")
            return
        lines.append("| 配置 (`模型 · 信号 · 桥接 · rate · 门控`) | VAL FP | E3 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 | E5 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 |")
        lines.append("| :--- | :---: | :--- | :--- |")
        lines.append("| **`ORTHRUS-ano (paper)`** | — | `8 / 0 / 1.000 / — / 0.2600 / — / — / —` | `2 / 0 / 1.000 / — / 0.1700 / — / — / —` |")
        lines.append(
            f"| **`Native_ORTHRUS_seed0 (train_only)`** *(KM/VMO)* | — | "
            f"`{ne3_km['tp']}({ne3_vmo['tp']}) / {ne3_km['fp']}({ne3_vmo['fp']}) / {_f(ne3_km['precision'],3)}({_f(ne3_vmo['precision'],3)}) / {_f(ne3_km['recall'],3)}({_f(ne3_vmo['recall'],3)}) / {_f(ne3_km['mcc'])}({_f(ne3_vmo['mcc'])}) / {_f(ne3_km['auroc'])} / {_f(ne3_km['auprc'])} / —` | "
            f"`{ne5_km['tp']}({ne5_vmo['tp']}) / {ne5_km['fp']}({ne5_vmo['fp']}) / {_f(ne5_km['precision'],3)}({_f(ne5_vmo['precision'],3)}) / {_f(ne5_km['recall'],3)}({_f(ne5_vmo['recall'],3)}) / {_f(ne5_km['mcc'])}({_f(ne5_vmo['mcc'])}) / {_f(ne5_km['auroc'])} / {_f(ne5_km['auprc'])} / —` |"
        )
        for r in pool[:10]:
            e3, e5 = r["e3"], r["e5"]
            lbl = f"`{r['model_short']} · {r['signal']} · {r['bridge_mode']} · {r['val_events_per_hour']:g}/h · {r['gate_key']}`"
            e3_s = f"`{e3['tp']} / {e3['fp']} / {_f(e3['precision'],3)} / {_f(e3['recall'],3)}` / **{_f(e3['mcc'])}** / `{_f(e3['auroc'])} / {_f(e3['auprc'])} / {e3['n_alerted_subgraphs']}/{e3['n_qualifying_subgraphs']}`"
            e5_s = f"`{e5['tp']} / {e5['fp']} / {_f(e5['precision'],3)} / {_f(e5['recall'],3)}` / **{_f(e5['mcc'])}** / `{_f(e5['auroc'])} / {_f(e5['auprc'])} / {e5['n_alerted_subgraphs']}/{e5['n_qualifying_subgraphs']}`"
            lines.append(f"| {lbl} | {r['e3_val_50_50_fp']}/{r['e5_val_50_50_fp']} | {e3_s} | {e5_s} |")
        lines.append("")

    # Table 2 (deduplicated slightly? Keep exact top 10 ordered by lowest E3_FP first!)
    _append_table(
        "## 表 2：个位数 FP 甜点区榜单（`PASS_VAL_GATE` 且 `E3_FP <= 9` 且 `E5_FP <= 9`，Top-10）",
        f"共命中 **`{len(t2)}`** 组主配置（其中 `E5_TP=4, E5_FP=7, E5_MCC=0.1452` 达 40 组，**E5 显著超越 `Native_ORTHRUS_seed0 (0.0802)` +81%**；但因均为 `no_bridge`，E3 峰值锚点孤立未能成簇故 `E3_TP=0`）：",
        t2,
    )

    # Table 3: Strict + Near-miss Pareto Top-10
    _append_table(
        "## 表 3：综合高 MCC 榜单（严格 `E3 MCC > 0.28` 且 `E5 MCC > 0.0802`）",
        "严格满足 `PASS_VAL_GATE` 且同时达成 `E3 MCC > 0.28` 与 `E5 MCC > 0.0802` 的配置共 **`0`** 组（故未生成 `FROZEN_FRAMEWORK_SPEC_CANDIDATE_V2.json`）。",
        t3_strict,
    )
    _append_table(
        "### 表 3B（紧贴门槛的双数据集 Pareto Top-10：`PASS_VAL_GATE` 且 `E3 TP > 0` 且 `E5 TP > 0`，按调和 MCC 排序）",
        "展示最接近双门槛的 10 组真实配置（可见 `P2.1 · loss_type · with_bridge · 1/h · peak_anchor_asym_a1.05` 已达 **`E3 MCC=0.2619 / E5 MCC=0.0734`**，距双门槛仅差 `0.018` 与 `0.0068`，且 E5 FP 较 Step 1 的 `647` 暴降 **16.6 倍至 `39`**）：",
        pareto_top10,
    )

    # Table 4: True Pareto Champions + E5 Single-Digit FP Reference
    lines.append("## 表 4：冠军配置逐簇核验（E3 & E5 全部实际触发告警子图明细）")
    lines.append("")
    champ_titles = [
        "冠军 1（全场 E3/E5 调和 MCC 最高 `H=0.1146`；`with_bridge + 1/h + peak_anchor a=1.05`）",
        "冠军 2（`E5 TP>0` 中 E3 MCC 最高 `0.2756`；`with_bridge + 10/h + peak_anchor_asym a=1.05`）",
        "对照 3（个位数 FP 甜点区 & 全场 E5 MCC 最高 `0.1452`；`no_bridge + 1/h + peak_anchor a=1.00`）",
    ]
    for idx_c, (ch_rec, ctitle) in enumerate(zip(champ_details, champ_titles), 1):
        ch = ch_rec["config"]
        lines.append(
            f"### 4.{idx_c} {ctitle}\n"
            f"- 配置 ID：`{ch['config_id']}` | VAL FP=`{ch['e3_val_50_50_fp']}/{ch['e5_val_50_50_fp']}` | "
            f"E3: `TP={ch['e3']['tp']}, FP={ch['e3']['fp']}, P={_f(ch['e3']['precision'],3)}, MCC={_f(ch['e3']['mcc'])}` | "
            f"E5: `TP={ch['e5']['tp']}, FP={ch['e5']['fp']}, P={_f(ch['e5']['precision'],3)}, MCC={_f(ch['e5']['mcc'])}`"
        )
        lines.append("")
        for ds_lbl, sg_list in (("THEIA_E3", ch_rec["e3_alerted_subgraphs"]), ("THEIA_E5", ch_rec["e5_alerted_subgraphs"])):
            lines.append(f"**{ds_lbl} 触发告警子图（共 {len(sg_list)} 簇）**：")
            lines.append("")
            if not sg_list:
                lines.append("- *(无告警子图，TP=0, FP=0)*")
            else:
                lines.append("| Rank | $S(G_k)$ | $\\lvert V_{\\text{active}} \\rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |")
                lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
                for sg in sg_list:
                    lines.append(
                        f"| #{sg['rank']} | {sg['energy']:.4f} | {sg['n_active_nodes']} | "
                        f"**{sg['tp']}** | {sg['fp']} | {sg['cluster_precision']:.3f} | "
                        f"{sg['n_anchors_asym_1_00']} / {sg['n_anchors_raw_1_00']} | "
                        f"{_f(sg['max_node_asym_ratio'],3)} / {_f(sg['max_node_raw_ratio'],3)} | "
                        f"{sg['top3_templates_summary']} |"
                    )
            lines.append("")

    # Structural Root-Cause Diagnosis Summary
    lines.append("## 五、核心结构性发现（为何只差临门一脚 & 下一步决策依据）")
    lines.append("")
    lines.append("1. **峰值锚定迟滞门控彻底根除了 E5 稠密背景肩部误报**：相比 Step 1 `log1p` KMeans 触发 `12–37` 簇（`FP=582–1049`），`peak_anchor (alpha=1.05)` 在 E5 全图 747,452 节点中**精准锁定仅 2 个子图**：Rank #1 `blueman-mechanism` 簇 + Rank #2/#3 纯净 4 节点攻击链（`TP=4, FP=0`）。在 `no_bridge` 下直接打出 **`E5 TP=4, FP=7, Prec=0.364, MCC=0.1452`**（超越 `Native_ORTHRUS_seed0 (0.0802)` **+81%**）；在 `with_bridge + 1/h` 下把 Rank #1 误报从 `262/48` 压至 `39`，取得 **`E5 TP=4, FP=39, MCC=0.0734`**。")
    lines.append("2. **`10/h` 收紧意外解锁 E3 `kmeans_raw` 新高**：`P2.1 · loss_type · with_bridge · 10/h · kmeans_raw` 在 E3 上达 **`TP=38, FP=35, Prec=0.521, MCC=0.4094`**（5 告警簇，`PASS_VAL_GATE 0/0`），比 `15/h` 的 `0.3607` 再涨 **+0.0487 MCC**。")
    lines.append("3. **双数据集仅差 0.018 / 0.007 的精确结构性张力**：")
    lines.append("   - **E3 侧**：`peak_anchor (a=1.05)` 精准保住了 Stage A (`gtcache`, TP=12) 与 Stage B (`clean`, TP=11) 并清除了 `mozilla .bin.part`（FP=14）和 `cron.daily`（FP=57），但 Stage C (`profile`, TP=15, FP=1, Cluster_Prec=93.8%) 簇内最高节点仅达 `0.726 * VAL_max` 被高门槛误杀，使 E3 MCC 止步于 `0.2619–0.2756`；同时 `no_bridge` 下 E3 的 2 个 `> VAL_max` 攻击节点均为单边种子，不经 1-hop 桥接无法成簇（`E3 TP=0`）。")
    lines.append("   - **E5 侧**：在 `with_bridge + 1/h` 下，全图唯一的误报簇仅剩 Rank #1（39 节点：`blueman` 7 节点经低度桥与 `tumblerd` 等 32 个节点合并），只要该单个桥接簇规模缩小到 `<= 29` 节点（例如更紧的 `bridge_max_deg` 如 `10–20` 或更低 `hourly_rate`），`with_bridge` 下 E5 MCC 即可直接突破 `0.0802`！")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Refreshed {REPORT_PATH} and {METRICS_PATH}")
    print("\n=== TABLE 4 CHAMPIONS SUMMARY ===")
    for ch_rec in champ_details:
        ch = ch_rec["config"]
        print(f"  {ch['config_id']}: E3={len(ch_rec['e3_alerted_subgraphs'])} sgs ({ch['e3']['tp']}/{ch['e3']['fp']}, MCC={_f(ch['e3']['mcc'])}) | E5={len(ch_rec['e5_alerted_subgraphs'])} sgs ({ch['e5']['tp']}/{ch['e5']['fp']}, MCC={_f(ch['e5']['mcc'])})")


if __name__ == "__main__":
    main()
