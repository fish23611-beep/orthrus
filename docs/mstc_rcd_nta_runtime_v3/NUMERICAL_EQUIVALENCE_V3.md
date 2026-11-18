# 数值等价

GPU 训练探针按批比较候选 ID、顺序、历史查询、图特征、Type CE、RCD、Tail、总损失、参数、梯度、Adam 和随机状态。终点比较完整目录、图历史、checkpoint 载荷和后续正常 VAL 评分。回归测试包含真实 checkpoint 序列化和下一 epoch 恢复。

Replay 比较完整历史张量、节点映射、水位、目录各级索引、后续评分和一次真实更新。快照探针另恢复 Python、NumPy 和 Torch CPU RNG。固定 checkpoint 的正常 VAL 比较事件顺序、S0/S1、关系证据、校准参考、LOO、Top-5 支持、阈值和导出内容。逐位通过字段的最大绝对和相对误差为 0。[逐项回执](NUMERICAL_RECEIPTS.json) · [退出码](EXIT_CODES.csv)
