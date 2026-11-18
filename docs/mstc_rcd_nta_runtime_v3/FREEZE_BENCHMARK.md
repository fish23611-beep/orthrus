# Checkpoint Freeze

freeze_cold 从正常数据预检和载入 checkpoint 开始，计入完整 TRAIN、到达受测点的 VAL 恢复、目标批评分、raw 写入与正常冻结。freeze_reused_raw 单独测已选 epoch 的 raw 冻入流程。后处理在本轮有界合同中使用原始实现。

跨 ext4 与数据盘使用临时目标、复制和 SHA-256 核对，再替换输出。实测复用 E3/E5 固定 checkpoint 的既有正常 VAL 原始分数，复核校准器和阈值文件 SHA。额外复制计入冻结分数准备。正式全量 Calibration、Top-5、阈值和 CSV 性能仍未测。[冷冻结](STAGE_SUMMARY.csv) · [跨盘回执](STORAGE_PLACEMENT_AUDIT.md)
