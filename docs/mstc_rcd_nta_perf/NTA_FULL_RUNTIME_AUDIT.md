# NTA 全链路性能审计

基线为 NTA fcfa754。历史参考为 E3 正式工作树 4e34a9f、E5 V2 f753ca4 及其[验收证据](/mnt/datadisk/yby/mstc/artifacts/test_performance_v2_20261117/qualification_v2.json)。E5 V2 的历史 matched scoring 为 1.35×，823,186 个有界评分事件通过等价检查。完整 E5 V2 正式 TEST 复验待完成。已有全量归档的校准和节点 CSV 复算属于旧模型 B。

| 历史优化 | 冻结 NTA 状态 | 本次决策 |
| --- | --- | --- |
| E3/E5 native catalogue、Blake2b AVX2 | Python 批内临时桶、逐候选张量装配 | 移植事务目录、候选精确排序、向量哈希和批量装配。TRAIN、VAL、M0/M1 两种评分共用候选路径 |
| E5 TEST fixed-team、16 线程 OpenMP、轮转实验 | 无 | 本轮编译 serial CPU 扩展，保留运行时 AVX2 与标量回退 |
| E3 自定义 CUDA 行级加速、跨 epoch 候选缓存 | 无 | 保留当前 GNN 参数、归约、dropout 和历史计算；旧优化留作单独等价验证 |
| 节点全集缓存 | TEST 会重新扫描正常节点 | 按 split 保留排序后的原节点 ID，TEST 只增加本 split 的全集 |
| 压缩校准器 | VAL 后才弃用 LOO 拟合对象 | 前移为列式构建，批量二分保留标量双精度 p 和 libm log |
| 评分共享 | M1/M2 已共享前向，M0 的 S0 用归档 | 复用选中 epoch 的 VAL 评分，正常参考和阈值仍按评分臂独立拟合 |
| 位置式 CSV、最终审计、缓存释放 | 已有 gzip 与在线 Top‑5 | 移植位置式写入和读回，记录两类 SHA 并独立验证节点和混淆矩阵 |

native 用 CPython 3.10 C++17 CPU ABI。候选距离、排除、时间、digest 输入和距离/digest/节点 ID 比较器保持一致。评分事务结束后提交节点目录和原图历史。当前移植范围从历史工作树逐项选取。见[采样器](../../src/mstc/rcd_sampler.py)与[构建证据](evidence/native_build.log)。
