# P1 检测复现

在仓库根目录运行 `bash paper/P1/scripts/reproduce_all.sh 1`。CPU 汇总、队列检查和六张图的重绘结果默认写入 .causalite/v2_replay。图 8b 复用三个数据未变的案例。

[复现说明](REPRODUCIBILITY.md)列出预训练推理、训练和全量节点分数复算的输入要求。[数据说明](DATA_AVAILABILITY.md)提供修正后网络流表的获取方法。旧 Release 的 CLEARSCOPE 分数不能用于 V2。

[逐组记录](../../experiments/v2_netflow_ab/v18_posthoc/per_cell_v2.tsv)中，30 组检测结果和 210 组基线用于主表。额外 30 行只用于事后上界分析。
