# 数值、梯度与因果等价

验收阈值为 bitwise equality。张量哈希覆盖 dtype、形状和值，事件、ID、时序、候选与掩码逐项一致。两数据集各 12 个逐步训练批比较了候选张量、Type CE、RCD、Tail、总损失、S1、参数梯度、更新后参数、Adam 与节点快照。VAL/TEST 比较完整事件记录，已核验最大绝对差为 0。两数据集两模式均得到相同 LOO、阈值、规范解压事件 SHA、Top‑5 和基于合成真值的指标结果。真实 TEST 标签使用次数为 0。

两窗口生产 smoke 的 checkpoint、正常联合损失、raw mmap 与阈值 SHA 一致。checkpoint 包含参数、Adam 与 RNG。pickle 校准器 SHA 随内部表示变化，排序数组、P 值、LOO 与阈值按数值验收。两个正式 Model B checkpoint 的 CPU 有界 S0/S1 也通过事件级 canonical SHA 对照，历史正式 M0 Golden 保留。

核心 CPU 116 项通过，另有 43 项原 paired 回归通过。两个全量源 CPU dry-run 用例从这组额外回归排除。本轮对 E3/E5 各执行了完整正常预检。核心测试覆盖 native commit/rollback、目录核验、校准回退与平手、逐行审计、阈值、checkpoint/RNG 恢复后的下一轮、历史隔离。最初 GPU 分段测量在 CUDA context 初始化前重置计数而失败，补齐显式初始化后四组配对退出码均为 0。新增校准用例补入了真正触发 global 回退的分组。最终回退 Tail 算子微调后，E3 生产再验收的 checkpoint SHA 仍与冻结版一致，E3/E5 中段 TRAIN、VAL、TEST 复验仍逐字节等价。见[CPU 日志](evidence/cpu_exact.log)、[配对结果](evidence/stages_comparison.json)、[M0 日志](evidence/m0_optimized.jsonl)。
