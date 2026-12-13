# 论文图 2–图 5（`Seed 0 @ 1.05 × VAL_max`）重绘与 QA 验收报告

- **主协议口径**：`Protocol 1 (train_only)`、全方法对称单随机种子 **`Seed 0`**、固定 5% 验证安全裕度 **`α = 1.05 × VAL_max`**（图 1 保持不变，本次仅重绘图 2–图 5）。
- **输出目录（数据盘隔离）**：`/mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/`
- **单一数据源**：
  - 检测指标与敏感性曲线：`/home/yby/mstc/code/orthrus/analyses/single_seed0_audit/single_seed0_audit_results.json`
  - 单卡独享标准化显存基准：`/home/yby/mstc/code/orthrus-next/analyses/paper_final_experiments/table2_standardized_benchmark.json` 及本地 4 方法 `Seed 0` 归档（严禁混入 5 个非独占 GPU 0 复现基线）。
- **绘图脚本**：[generate_figures_2to5_alpha105.py](file:///mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/generate_figures_2to5_alpha105.py)
- **数据导出与机器审计**：[figure_source_data_alpha105.csv](file:///mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/figure_source_data_alpha105.csv)（`86` 行）、[figure_qa_audit_alpha105.json](file:///mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/figure_qa_audit_alpha105.json)

---

## 一、自动化数值校验与视觉自检汇总

- **程序化数值断言**：**`94 / 94` 全部通过**，全量最大绝对误差 **`4.74e-07 < 1e-6`**。
- **渲染器自动几何 QA & 人工 PNG 视觉审校**：4 张图全部 **`qa_pass = True`**，`0` 越界、`0` 文字碰撞、`0` `Accuracy`、`0` 独立 `GB` 单位（图 2）、`0` `Best Seed 2` 残留；所有 PNG 均精确验证为 **`300.0 × 300.0 DPI`**，所有 SVG 均保留完整可编辑 `<text>` 节点（`svg.fonttype = "none"`）。

| 图件 | 格式与体积（PDF / SVG / 300 DPI PNG） | PNG 像素尺寸 | SVG 可编辑文本 | 渲染文本数 / 最小字号 | 越界 / 碰撞 | QA 状态 |
|---|---|---|---:|---:|---:|---|
| **Fig. 2** `fig2_pareto_efficiency` | 48.6 KB / 41.6 KB / 343.8 KB | `2250 × 1254` | `61` | `39` / `5.85 pt` | `0 / 0` | **PASS** |
| **Fig. 3** `fig3_tail_forensics` | 41.5 KB / 54.1 KB / 326.5 KB | `2160 × 1860` | `91` | `74` / `5.90 pt` | `0 / 0` | **PASS** |
| **Fig. 4** `fig4_ablation_and_sensitivity` | 49.4 KB / 87.6 KB / 371.2 KB | `2235 × 1860` | `109` | `94` / `5.40 pt` | `0 / 0` | **PASS** |
| **Fig. 5** `fig5_case_study_subgraphs` | 57.6 KB / 62.0 KB / 529.0 KB | `3570 × 1635` | `59` | `59` / `7.10 pt` | `0 / 0` | **PASS** |

---

## 二、逐图口径核对与视觉微调记录

1. **图 2（`fig2_pareto_efficiency.{pdf,svg,png}`）**
   - 彻底移除 `Best Seed / 3-Seed Mean` 双标记与空心点，仅保留单卡独享实测的 4 个核心方法（`MSTC-PIDS`、`ORTHRUS`、`VELOX`、`ProvFusion`）对称单点 `Seed 0` 帕累托前沿（`MSTC-PIDS → ProvFusion`）。
   - **视觉自检微调**：初版按 3 位小数直接格式化时，`THEIA_E3` 的 `MSTC-PIDS`（精确值 `0.370491`）显示为 `0.370`（区别于四位小数 `0.3705` 二次舍入所得 `0.371`）；复审改为统一 **4 位小数 MCC**（E3：`0.3705 / 0.1252 / 0.0000 / 0.7234`；E5：`0.2408 / 0.0983 / 0.0802 / 0.3310`），与表 2 精确一致且杜绝二次舍入歧义。
   - E5 完整保留 `91.1% lower reported Alloc vs. ProvFusion` 标注，底部总注更新为 `Single RTX 4090 (24 GiB; 1 GiB = 1,024 MiB), unified Seed 0. Dotted line: Seed 0 Pareto frontier.` 并保留显存测量窗口口径说明。
2. **图 3（`fig3_tail_forensics.{pdf,svg,png}`）**
   - `(a)` 标题更新为 `(a) GT-containing candidate subgraphs (Primary Gate: α = 1.05 × VAL_max)`；门限线主次互换为 **`1.05×` 实线主门限**（`Primary Gate (1.05×)`）与 **`1.00×` 虚线零裕度参考**（`Zero-Margin Ref (1.00×)`）。
   - `(b)` 浅橙高亮底色框由 `PA 1.00` 移至 **`PA 1.05 (Primary)`**，`PA 1.00` 改为常规标签，3 个单尺度骨干 `TP = 0` 与 `VAL 50/50 FP = 0` 全量程序化断言通过。
3. **图 4（`fig4_ablation_and_sensitivity.{pdf,svg,png}`）**
   - `(a)/(b)` 标题更新为 `(a) THEIA_E3 ablation (α = 1.05, Seed 0)` 与 `(b) THEIA_E5 ablation (α = 1.05, Seed 0)`；E3 严格单调下降（`0.37/0.90 → 0.31/0.64 → 0.15/0.46 → 0.17/0.71 → 0.05/0.13`），E5 `w/o SemHead` 标注 `N/A`。**视觉自检微调**：为 `(b)` 中 `w/o Norm & Drop` 两个 `0.00` 标签增加 `±0.035` 水平微调间距，彻底消除近距粘连。
   - `(c1)/(c2)` 按 `Seed 0, α = 1.05` 曲线绘制，`(c2)` 平台标注更新为 **`Def. 5 ([3–50] plateau)`**。
   - `(d)` 全面改为 `Seed 0`（纵轴 `Seed 0 MCC` / `Seed 0 Precision`），保留全部 8 个 `α` 采样点与右侧 **`1.00×val_top2`** 菱形点，主实竖线标在 **`1.05* (Primary)`**、虚参考线标在 **`1.00 (Ref)`**；对无告警点（`0/0` 未定义：E3 `1.10/1.15`、E5 `1.08/1.10/1.15`）断开折线并在底线下方独立浅灰带绘出醒目 **`×`** 标记，同步注明 `× = no alerts (MCC/Prec undefined)`，且右下角图例优化为对称 `3×2` 排布。
4. **图 5（`fig5_case_study_subgraphs.{pdf,svg,png}`）**
   - `(a)` 副标题更新为 `MSTC precision = 90.0% · 18 TP / 2 FP`，底部公式更新为 `s_asym = 14.80 (1.083× VAL_max > 1.05× VAL_max)`，保留 `12 GT / 2 benign active nodes` 拓扑与 GraphTransformer 对照；`(b)` 保持 `100.0% · 4 TP / 0 FP` 与 `14.79 = 1.075× VAL_max` 不变。
   - 底部总注更新为 `Primary gating (α = 1.05 × VAL_max, Protocol 1 train_only, Seed 0).`（彻底移除 `E3 Best Seed 2`）。

---

## 三、冻结主仓零改动与根盘零污染核验

1. **根盘 `/` 零新增占用**：绘图脚本使用 `MPLCONFIGDIR=/dev/shm/yby_seed0_a105_mpl` 与 `PYTHONDONTWRITEBYTECODE=1`，所有产物仅落盘 `/mnt/datadisk/yby/mstc/paper_single_seed0_alpha105/figures/`（总体积 `2.2 MiB`）；全盘扫描 `find / -xdev -user yby -mmin -20 -size +1M` 确认本任务对根盘 `/` 增量严格为 **`0 MB`**。
2. **`orthrus-next` 冻结主仓零改动**：
   - `git -C /home/yby/mstc/code/orthrus-next diff --stat` 输出为空（零已跟踪文件变更）；
   - `git -C /home/yby/mstc/code/orthrus-next status --short` 仅显示既有未跟踪 `paper2` 目录，与执行前完全一致：
     ```text
     ?? analyses/paper2_cross_dataset_audit/
     ?? analyses/paper2_feasibility_probe/
     ?? analyses/paper2_stage1_streaming/
     ?? analyses/paper2_stage2_closed_book/
     ?? analyses/paper2_stage3_v2_ablation/
     ?? src/paper2/
     ```
