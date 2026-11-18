# NTA 检测改进计划

当前证据优先支持研究 raw Tail 与按关系校准后 Top-5 的支持集合差异。E3 正常 VAL 的支持集合平均有约 16% 差异，E5 约 6%。保留固定 Top-5，并在独立方法配置中尝试基于正常 TRAIN 分组参考的分位缩放。只用过去的 TRAIN 数据估参考，训练时冻结参考。组内尺度有显式回退，并在完整正常 VAL 观察 Top-5 支持重合、跨组排序、校准回退、q=.999 邻近分数、告警占用和活动分层变化。当前可测的是代理机制，改善攻击排序仍是待验假设。[正常代理证据](NTA_TAIL_OBJECTIVE_AUDIT.md)

目前保留这一项候选研究。共享梯度与 Type 的方向高度同向，未见稳定强冲突，缺少调损失权重的依据。低频节点已获得明确的增量权重保护，基于频率改权需要长正常前缀验证。E5 尾项对 RCD 头贡献较弱，和 RCD 目标的互补性仍待观测。当前没有实现或提交新数学目标。[逐步梯度](evidence/tail_gradients.csv)

## 冻结后的四臂

| 臂 | checkpoint | 分数 |
|---|---|---|
| M0 | 冻结 Model B | S0 |
| M0_S1 | 同一 Model B | S1 |
| M1 | 完整 NTA | S0 |
| M2 | 同一 NTA | S1 |

冻结相同的输入与节点宇宙、原事件顺序、正常 VAL 分层校准、include_dst、Top-5、q=.999 LOO 和严格大于。各臂独立按同规则拟合校准与阈值。现有脚本的 M0 使用经 SHA 和阈值合同核验的正式归档，其他三臂从冻结 checkpoint 评分。核对 M1−M0、M2−M0_S1、M0_S1−M0、M2−M1。前两个差值识别训练目标的作用，后两个识别 S1 的贡献。统一输出 AP、MCC、Recall@K、Precision@K、FPR、FP、Precision、Recall 和 AUROC。K 固定为 100、500、1,000、5,000。历史 TEST 标签已被研究看过，即使本轮冻结后才运行，仍按条件性探索比较解释。[四臂实现](../../src/mstc/nta_experiment.py)

正式两个 NTA checkpoint 缺失，因此四臂结果仍待验证。任何新目标都要独立提交，保留 Runtime-V2 和原尺度/预算，单独做方法消融，通过正常数据冻结以后再评估。当前轮的探针和生产 smoke 均只消费正常 TRAIN/VAL。[正式准备状态](FORMAL_TRAIN_READINESS.md)
