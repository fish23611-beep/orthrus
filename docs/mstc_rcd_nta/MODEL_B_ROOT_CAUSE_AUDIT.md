# Model B 训练与正式告警路径审计

## 已核实的目标不一致

原 [Model B 配置](../../config/experiments/mstc_rcd_aux.yml)启用三尺度 GraphTransformer、共享编码器、门控融合和 RCD，关闭独立 TimeGap。实际实现先用同一编码器计算真实端点及有效负候选表示。Type CE 对真实端点表示求梯度，RCD masked InfoNCE 经各自的正负关系 logit 回传至关系头和共享编码器。编码器会收到两个任务的梯度，Type 头只接收 Type CE。RCD 候选和历史记录是离散状态。候选不足的批次仍保留 Type CE，空候选的 RCD 项为可微零。参见 [model.py](../../src/model.py)、[rcd_loss.py](../../src/mstc/rcd_loss.py)。

每批优化 `mean(Type CE) + 0.1 × mean(valid InfoNCE)`。全正常 VAL 的 checkpoint 选择用全部事件的 Type 均值与全部有效关系事件的 RCD 均值，最早 epoch 赢得平手。E3、E5 正式 B 都选中第 6 轮。可证实的差异是训练和选择使用事件均值与 RCD，正式原始分数 `score_raw` 使用 Type CE，随后按端点类型和事件类型做层级经验尾概率校准。正式节点统计对两个端点归因并求各节点全 split 的 Top‑5 均值。阈值为正常 VAL 留一节点分数 q=.999，采用严格大于。事件均值允许很多小残差冲抵少量高残差。节点告警头部由少量事件及跨关系组校准共同决定。参见 [训练与选择](../../src/mstc/paired_experiment.py)、[评分](../../src/mstc/rcd_scoring.py)、[节点统计](../../src/mstc/paired_evaluation.py)。

## 活动量与梯度

原目标给每个事件等权，Type 路径对单事件的系数为批大小的倒数。某节点在 TRAIN 出现得越频繁，与它相关的事件进入优化的次数越多。RCD 对有效候选事件另做均值，覆盖率及每批有效数也影响样本系数。实际参数梯度还取决于残差、GNN 邻域、共享参数和批边界。全量正常 TRAIN 中，E3 的 410,023 个节点有 48,834 个单次贡献节点，最高频 1% 节点占端点贡献 62.75%。E5 的 745,773 个节点有 203,943 个单次贡献节点，最高频 1% 节点占 67.69%。这些数值直接证明优化暴露次数集中度。见[活动量证据](evidence/train_frequency.log)。现有 `NodeContributionWeights` 和收缩版本属于事件损失重加权，Model B 的 `train_loss_weighting=event_mean` 使它们退出 RCD 路径。参见 [training_loss.py](../../src/mstc/training_loss.py)、[factory.py](../../src/factory.py)。

## 与上一阶段的关系

审计依据三份本地材料与实现交叉核对。第一阶段确定 E3 的校准及 Top‑5 排序损失，也观测到 E5 正常高分占据头部。第二阶段的 A0–A3 活动量和角色分位数平移缺少稳定跨数据集改善。第三阶段 B3 提出了可微 Top‑5 方向。第四阶段采用同一批内的精确 Top‑5 稀疏次梯度和分离的历史快照，避免积累整窗激活。E3 和 E5 的原正式分支各有运行时加速路径，NTA 从共同祖先 P5‑20 的模型与因果逻辑扩展。GPU 历史用时只能作为容量规划量级。具体见[第一阶段诊断](/home/yby/mstc/code/orthrus/analysis/model_b_e3_e5_diagnosis_20261117/诊断报告.md)、[第二阶段报告](/home/yby/mstc/code/orthrus/analysis/model_b_role_history_20261117/第二阶段中文报告.md)、[第三阶段报告](/home/yby/mstc/code/orthrus/analysis/mstc_rcd_research_design_20261118/第三阶段研究准备报告.md)。
