# 模型实现

- [node_tail.py](../../src/mstc/node_tail.py) 实现 bounded pairwise evidence、因果前缀 Top‑5、频率权重和可微尾项。状态由非持久 buffer 管理，首次训练批初始化。
- [model.py](../../src/model.py) 在原 RCD forward 的真边与候选评分后、原历史提交前计算 S1 和节点尾项。真实图读取固定微批前缀，候选目录按原事件序处理并在批完成时提交。S1 的 cold 判定读取提交前目录。推理仅产生事件分数，TRAIN 节点状态不参与评分。NTA checkpoint identity 包括损失、评分和微批容量。
- [独立配置](../../config/experiments/mstc_rcd_nta.yml) 通过 NTA 入口叠加原 B 配置。原模型的参数、训练 B 配置文件和 checkpoint identity 可继续使用。冻结 B 可通过显式 `nta_scoring` 请求 S1，原 S0 张量与历史轨迹逐项回归。
- [paired_experiment.py](../../src/mstc/paired_experiment.py) 复用 Seed、Adam、正常 VAL 选择、模型与优化器、RNG checkpoint。epoch 恢复以完成回执为界，下一轮重置模型历史和节点尾部快照。每轮从 TRAIN 重放后评分 VAL。正式 TEST 先重放 TRAIN+VAL，每个 checkpoint 只推理一次，M1 和 M2 分别导出。
- [nta_experiment.py](../../src/mstc/nta_experiment.py) 把正常 VAL 原始分数写到小型列式 mmap，拟合每模式经验参考，VAL 逐事件留一，然后独立冻结各自阈值与 artifact 哈希。正式推理流式导出 gzip 事件 CSV，节点 Top‑5 堆有界。所有候选分数流完成后读一次原标签，输出节点分数、预测、官方节点指标及预算与活动量补充指标。
- [CLI](../../scripts/run_mstc_rcd_nta.py) 的 `preflight` / `smoke` / `train` 只读取正常数据流。候选超参数、模型初值、数据身份、代码哈希、选中 checkpoint、校准器和阈值在 `evaluate` 可读取 TEST 前核对。原 TEST 文件 SHA256 来自正式 M0 归档。
- [自动化测试](../../tests/test_mstc_rcd_nta.py) 涵盖单事件 loss/梯度、空输入、掩码和非有限、候选数量、稳定平手、跨批 Top‑5、自环、权重望远镜、正常训练和冻结、导出、checkpoint 恢复、因果和 S0 回归。
