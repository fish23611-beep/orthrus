# P1 · TC6 溯源图节点攻击检测

P1 研究如何在事件持续到达时识别受攻击实体，并减少同一活动在多个被动节点上引起的重复误报。发布范围是节点级检测。主方法记为 **C**，以 Round 3 终表为准。

|方法|六集宏均 MCC|五种子累计 TP / FP|
|---|---:|---:|
|P1 C|0.278558 ± 0.017050|547 / 578|
|MSTC 9G Main 对照|0.161268 ± 0.013701|260 / 838|

C 的累计精确率为 48.62%，召回率为 23.08%，命中 25/30 个数据集与种子组合、48/60 个场景实例。C 未提供 ADP。主表报告固定方案，消融另列。使用 TEST 标签搜索的 Oracle 只用于回顾误差。

## 方法与协议

1. R10-M 将 FORK 映射到 CLONE，移除自环并以 900 秒为窗口聚合。F2 前端用 TRAIN 学得的模板语义和按时间更新的历史状态预测关系，生成异常分数。
2. 边和节点两级 Gamma 调节熟悉度。M1b 用同一区域内多条证据联合评分。Direct-D1 与 Prop-D1 分别处理直接和传播归因，对共享来源的被动候选按簇大小 m 乘以 1/√m。
3. H 校准使用 VAL 折外分数和阈值下限。双层告警结合强证据与独立佐证，报告首次命中。C 在线维护去重邻居度。保留的 View C 内核用于前期路径复现，最终 C 不物化 View C。
4. THEIA、CADETS、CLEARSCOPE 分别使用 E3 和 E5，种子 0–4。按 [TC6 清单](../../experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json) 的时间边界前向划分。选择模型及阈值使用验证数据，冻结告警后再关联 TEST GT。每种子 474 个 GT。先对六集等权平均，再报告五种子均值与样本标准差。

七个外部方法为 FLASH、KAIROS、MAGIC、NODLINK、ORTHRUS、THREATRACE、VELOX。untuned 和 tuned 各覆盖 210/210 格。tuned 包括 170 格调优重跑、25 格默认回退和 15 格同配置复用。保留各方法原生构图，PM6 在 CADETS_E3 可覆盖 68/72 个 GT。外部公开配置早期调参的独立性未获确认，部分差异还涉及实现与训练轮数。

## 使用

Linux 下从仓库根目录运行。制表使用 Python、NumPy 和 pandas。检测另需 PyTorch、scikit-learn、gensim、pytz、DuckDB、GCC 与 OpenMP、G++。历史汇总脚本建议 Python 3.11 以上。原始实验需要自行取得 DARPA TC 数据使用权、对应 GT、PIDSMaker 6.0.0 和 P3 评估缓存。公开终表复算无需这些原始输入。

在独立运行副本中，以下示例依次构建缓存、训练并导出分数、执行早期流式评估和最终 C 评估。最后一行遍历该集的五个种子及后端消融。全量复算与输入目录见[复现说明](P1_REPRODUCE.md)。

~~~bash
P=experiments/p1/phase2b_tc6_p1
V=$P/20261222_p1_vs_9g/scripts
python "$V/build_tc6_p1_cache.py" --datasets THEIA_E3
for s in 0 1 2 3 4; do
    python "$V/train_f2_cell.py" --dataset THEIA_E3 --seed "$s" --epochs 12
done
python "$V/eval_stream_cell.py" --dataset THEIA_E3 --seed 0 --verify-prefix
(cd "$P/20261223_p1_round3_C" && mkdir -p state outputs tmp && python scripts/run_r3.py cpu C THEIA_E3 0)
~~~

## 论文表格

[终表中文汇总](../../experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C/final_paper_tables/PAPER_ALL_DATA_ZH.md) 与 [CSV 及汇总代码](../../experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C/final_paper_tables/) 覆盖以下八组。

|表|内容|
|---|---|
|1|总体主结果|
|2|各数据集结果|
|3|调优与默认基线的配对比较|
|4|后端消融和交互效应|
|5|前端消融、分集和逐种子结果|
|6|严格阈值与 TEST Oracle 的回顾比较|
|7|种子 0 效率和存储|
|8|早期 P1/H 校准及 D1 迁移参考|

另见[依赖图](P1_DEPENDENCY_MAP.md)、[来源与文件清单](P1_RELEASE_MANIFEST.md)和[校验值](manifests/SHA256SUMS)。本目录未收录论文正文、参考文献库、专属架构图或 Excel 原件。
