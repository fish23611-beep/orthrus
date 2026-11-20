# 正式 Seed 0 实验启动、预算与结果提取

## 阶段与费用

每个数据集新建 NTA Seed 0 六轮，按原配置 float32、microbatch 512、候选预算 4 及原三尺度历史训练。每轮处理完整 TRAIN、重放 TRAIN 后评分完整正常 VAL。以最小 VAL joint loss 选优，同分时选择较早 Epoch。正式 B 继续使用历史六轮 checkpoint。B 的正常 VAL 工件来自已经验证的 B 评分，不导入 pilot NTA 权重或优化器状态。

| 阶段 | THEIA_E3 | THEIA_E5 |
| --- | ---: | ---: |
| TRAIN 每轮，历史实测 | 76.52 分钟 | 150.41 分钟 |
| VAL 评分每轮，预算 | 1.33–2.00 分钟 | 35–55 分钟 |
| 为 VAL 重放 TRAIN，每轮历史 | 23.69 秒 | 61.76 秒 |
| 六轮 TRAIN + VAL + Replay，预算 | 7.83–7.90 小时 | 18.64–20.65 小时 |
| 冻结，预算 | 1–3 分钟 | 1–3 分钟 |
| 一次 TEST，预算 | 0.9–1.4 小时 | 2.9–4.4 小时 |
| 完整 Seed 0 单卡预算 | **8.7–9.4 小时** | **21.6–25.1 小时** |

E5 TRAIN 参考 9,024.81 秒的已记录单 Epoch 累计耗时，含断点前后工作。E5 六次 TRAIN 单独约 15.04 小时。候选索引与候选编码仍可造成明显波动，E3 的历史末段约 539 events/s，首段约 2,071 events/s。本轮不把评分缓存用于梯度路径。静态历史映射与 CPU 导出减少评分等待，完整预算仍受候选窗口分布、数据盘 I/O 和主机并行任务影响。[预算依据](VAL_TEST_OPTIMIZATION_ZH.md)

冻结使用选中 M1 轮次的原始 VAL，加本次配置核验过的正式 B 原始 VAL。分别计算正常校准、留一节点聚合与阈值。M0 避免重新计算正常 VAL，一轮历史 E3 为约 493 秒，E5 约 14,563 秒。这属于冻结复用。TEST 在六轮完毕并确认冻结后运行一次，固定窗口哈希与标签延迟读取继续执行。

## 正式启动

工作区为 /tmp/orthrus-nta-val-test-seed0，分支 perf/nta-val-test-seed0。基准 9c6fa586，核心实现 9073145。两条 train 命令分别建立不含 pilot 续训参数的完整六轮，E3 先运行以验证完整流程，E5 使用相同版本。指定的独立跑次路径要保留给后续 evaluate 与 report。

```bash
cd /tmp/orthrus-nta-val-test-seed0
root=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2
run_e3="$root/THEIA_E3/seed0-6epoch-$(date +%Y%m%d-%H%M%S)"
bash scripts/launch_nta_seed0_e3.sh train "$run_e3"
```

```bash
cd /tmp/orthrus-nta-val-test-seed0
root=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2
run_e5="$root/THEIA_E5/seed0-6epoch-$(date +%Y%m%d-%H%M%S)"
bash scripts/launch_nta_seed0_e5.sh train "$run_e5"
```

两条启动脚本均提供 preflight 阶段。该阶段只构建初始化并核验源、六轮配置和历史 B 工件，写出 m0_frozen_reuse.json。E3 和 E5 的真实数据预检均已完成，六轮配置和 B 复用的源、目标合同哈希已留档。后台运行由既有 no-auto-gates 启动器实现，保留监控与科学正确性检查。

## 监控和一次 TEST

以下以 E3 为例。E5 用 run_e5 与对应 e5 脚本。启动 TEST 时训练 acceptance.json 应显示 complete=true。

```bash
tail -n 1 "$run_e3/train/progress.jsonl"
tail -n 20 "$run_e3/train.launcher/run.log"
cat "$run_e3/train.launcher/python_pid"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
tail -n 1 "$run_e3/train.launcher/gpu-host.jsonl"
cat "$run_e3/train.launcher/exit_code"
cat "$run_e3/train.launcher/acceptance.json"
```

每轮正常评分写 train/M1/val_windows_NNN.jsonl。TEST 写 test/test_windows_B.jsonl 和 test/test_windows_M1.jsonl。每窗记录事件数、源读取、评分和写出时间。运行状态中的 stage、model、scored_events、test_events 与 scoring_started_at 可用于当前模型的吞吐及剩余时间。训练和测试进程的 CPU 秒随状态更新，显存与整卡利用率由启动器持续记录。

```bash
bash scripts/launch_nta_seed0_e3.sh evaluate "$run_e3"
bash scripts/launch_nta_seed0_e5.sh evaluate "$run_e5"
```

各数据集 TEST 完成后提取指标。

```bash
bash scripts/launch_nta_seed0_e3.sh report "$run_e3"
bash scripts/launch_nta_seed0_e5.sh report "$run_e5"
```

report 读取已完成的实验产物，在跑次根目录生成 seed0_comparison.csv 和 seed0_runtime_and_delta.json。CSV 包含 AP/AUPRC、AUROC、固定阈值 Precision/Recall、MCC、FPR、Recall@100/500/1000/5000、Precision@K、TP/FP/TN/FN、攻击节点比例及异常预测节点数。JSON 保留运行墙钟、进程 CPU 秒、显存及整卡利用率积分估计。整卡忙碌时间包含同卡活动，M1 两个模式共享的评分时间只计一次。

| 输出列 | 含义 |
| --- | --- |
| B/S0 | 历史正式 B 的基础 Type 评分和已验证 TEST 归档 |
| B/S1 | 同一 B checkpoint，新增 NTA 关系对齐评分 |
| NTA/S0 | 正式六轮选中的 NTA checkpoint，基础 Type 评分 |
| NTA/S1 | 同一 NTA checkpoint，NTA 关系对齐评分 |

优先比较 NTA/S1 减去 NTA/S0 的 AP 及低 K 时 Recall、Precision 的变化，并结合固定阈值混淆矩阵。Seed 0 为探索性结果。若据此调整模型，相同 TEST 结果的独立确认地位随之改变。

[数值核验](VAL_TEST_NUMERICAL_EQUIVALENCE_ZH.md) · [E3 预检](evidence/THEIA_E3_preflight.json) · [E5 预检](evidence/THEIA_E5_preflight.json)
