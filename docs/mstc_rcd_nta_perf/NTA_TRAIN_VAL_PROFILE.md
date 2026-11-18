# TRAIN 与 VAL 性能画像

同一物理 GPU 0 串行配对，Seed0、512 微批、float32。每 split 的早段、中段及末窗口各取最多 4 个原微批。每点先回放最多 32,768 条相邻已到达事件，保留原窗口与微批边界。两窗口 smoke 使用生产入口。

| 数据集/阶段 | 三点批 wall 旧 → 新 | 候选 CPU wall 旧 → 新 | 编码器 host wall 旧 → 新 | backward host 旧 → 新 |
| --- | ---: | ---: | ---: | ---: |
| E3 TRAIN | 13.328 → 12.255 s | 1.149 → 0.254 s | 5.077 → 4.991 s | 6.848 → 6.789 s |
| E5 TRAIN | 6.360 → 5.261 s | 1.295 → 0.158 s | 2.101 → 2.125 s | 2.801 → 2.815 s |
| E3 VAL | 2.840 → 2.481 s | 0.373 → 0.092 s | 2.356 → 2.348 s | 不适用 |
| E5 VAL | 9.866 → 8.632 s | 1.454 → 0.327 s | 8.244 → 8.254 s | 不适用 |

TRAIN 主要耗时是 GNN 编码、历史行投影和反向。候选占旧 TRAIN 三点 wall 的 E3 8.6%、E5 20.4%，优化后约 2.1%、3.0%。中段单批 Kineto 的 TRAIN 内核累计 E3 145.71→136.22 ms、E5 5.21→5.17 ms，内核数相同。VAL 中段内核累计 E3 0.981→0.980 ms、E5 34.67→34.53 ms。GPU stream span 包含 CPU 主机等待，内核累计单列。日志给出输入读取、适配、候选、正负编码、兼容性头、InfoNCE、Type CE、NTA、反向、Adam 和保存分量，部分分量相互包含。

单独计时的中段 4 批 Tail Host wall 每批为 E3 3.65→3.97 ms、E5 3.99→3.91 ms，含首次状态初始化。最终 E3 生产两个窗口共 20 批，Tail Host wall 平均 1.35 ms/批。复测收益不清晰的算子微调已回退。生产版保留冻结 Tail 算子，把尾项及总损失标量读取合成一次传输，仍先检查有限性再反向。中段分项另外测量了邻居查询、历史扫描/读取、历史节点属性收集、GraphTransformer 和 Type CE，记录在[中段调用计时](evidence/midpoint_sections.json)。

VAL 主要耗时是 GNN 编码。每轮完整 VAL 仍按原联合损失选模，平手取最早 epoch。每轮保存该轮 raw mmap，更新最优时原子替换。冻结使用最优 epoch 的 raw mmap，省去一次 checkpoint 载入、TRAIN 回放及 VAL 推理。跨 epoch 评分复用次数为 0。E5 smoke 的优化后每轮 VAL 52.39 s，含列式保存。冻结的评分准备约 0.00026 s。E5 33,792 行 fit+LOO 的交替 CPU 试验中位 0.2905→0.0209 s，13.90×，LOO 字节一致。满容量 E5 VAL 单份 raw 约 174.5 MB，替换时最多并存两份。Top‑5 CPU 输入分块为 65,536 行。见[逐阶段对比](evidence/stages_comparison.json)、[CPU 探针](evidence/calibration_io_probe.json)、[最终逐窗日志](evidence/final_e3_windows.json)。
