# E3/E5 快速 TEST 评估

正式入口是 `scripts/run_mstc_rcd_nta.py evaluate`。已有正常冻结完成只读验收并实际通过独立复冻，因此可用下列原始冻结目录直接评估。启动器默认使用 `nohup + &` 持久化日志、PID 和退出码。两条启动命令分别供用户决定执行，当前只完成了正常数据基准和迁移验证。

正式评分读固定 TEST 源并核对归档窗口哈希。每个模型按时间顺序 Replay TRAIN+VAL 后处理 TEST。M0 B/S1 做一次前向，M1 的 NTA/S0 和 NTA/S1 共用另一次前向。B/S0 及其历史 TEST 结果直接用已验收归档。全程沿用正常 VAL 冻结规则。两个测试流完成后才读取标签，输出按 TEST 实际观察到的节点计量。

| 正式输出目录 | 模型与评分 |
| --- | --- |
| `M0/` | B Epoch 6 / S0，历史归档 |
| `M0_S1/` | B Epoch 6 / S1，新评分 |
| `M1/` | NTA Epoch 1 / S0，新评分 |
| `M2/` | NTA Epoch 1 / S1，与上项共享前向 |

`evaluation_summary.json` 记录 AP / AUPRC、AUROC、Recall@100/500/1000/5000、Precision@K、固定阈值 Precision、Recall、MCC、FPR、TP/FP/TN/FN，攻击节点比例由 `positives/nodes` 计。真值采用节点标签，事件导出用于审计和节点聚合复核。历史 B Epoch 6 与 NTA Epoch 1 训练预算不匹配，结果面向先导筛查。

## 计算成本

| 数据集 | TEST 事件 / 窗口 | M0 B/S1 实测 events/s | M1 NTA 实测 events/s | 两次模型评分 | 单卡计划时间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E3 | 4,977,126 / 203 | 2,725–2,818 | 2,614 | 约 61–62 分钟 | 约 1.1–1.5 小时 |
| E5 | 14,605,144 / 175 | 2,014–2,450 | 2,294 | 约 205–227 分钟 | 约 3.6–5.0 小时 |

以两臂同一数据窗的实测单位事件成本外推。模型评分估时包括微批输入、候选、历史编码与记录生成。另有每模型前缀 Replay、输入哈希、三种模式的经验校准、压缩导出与独立回读。TEST 的窗口活跃度、候选分布和 I/O 可能不同。首轮冷读取已实测有长尾，正式 ETA 用启动后的实际评分进度更新。上述估计不把正常 VAL 缓存命中计作首次评分吞吐。

## 用户决定启动时执行

E3 使用 GPU0 和 2 个原生采样线程。

```bash
cd /tmp/orthrus-nta-frozen-reuse
root=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2
frozen=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_epoch/THEIA_E3/run-20261119-qpSAYJ/model
out="$root/THEIA_E3/test-perf-$(date +%Y%m%d-%H%M%S)"
env -u NTA_PILOT_PLAN NTA_V3_ARTIFACT_ROOT="$root" \
  NTA_PYTHON=/home/yby/mstc/envs/mstc-pids/bin/python MSTC_RCD_SAMPLER_THREADS=2 \
  bash scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E3 0 "$out" --frozen-run "$frozen"
```

E5 使用 GPU1 和 8 个原生采样线程。

```bash
cd /tmp/orthrus-nta-frozen-reuse
root=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2
frozen=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_no_auto_gates_epoch/THEIA_E5/run-20261119-143822-e5-epoch1-resume/model
out="$root/THEIA_E5/test-perf-$(date +%Y%m%d-%H%M%S)"
env -u NTA_PILOT_PLAN NTA_V3_ARTIFACT_ROOT="$root" \
  NTA_PYTHON=/home/yby/mstc/envs/mstc-pids/bin/python MSTC_RCD_SAMPLER_THREADS=8 \
  bash scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E5 1 "$out" --frozen-run "$frozen"
```

## 日志、进度与 ETA

保持当前 shell 中的 `out`，或在另一个会话设为实际输出目录。

```bash
tail -n 30 "$out.launcher/run.log"
cat "$out.launcher/python_pid"
tail -n 1 "$out.launcher/gpu-host.jsonl"
nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total --format=csv
cat "$out.launcher/exit_code"
```

退出码文件在运行结束时写入。读取当前模型的阶段、已评分事件、吞吐和 ETA。

```bash
python3 - "$out/status.json" <<'PY'
from datetime import datetime, timezone
import json, sys
with open(sys.argv[1]) as f:
    s = json.load(f)
print(s.get('stage'), s.get('model'), s.get('batch'), s.get('last_event_index'))
if s.get('stage') == 'TEST_SCORING' and s.get('scored_events', 0):
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(s['scoring_started_at'])).total_seconds()
    scored, total = s['scored_events'], s['test_events']
    rate = scored / elapsed
    print(f'{scored:,}/{total:,}  {rate:.0f} events/s  当前模型剩余 {(total-scored)/rate/60:.1f} 分钟')
PY
```

一旦跑次写出 `evaluation_summary.json`、`export_audit.json` 且退出码为 0，同一身份先读取已有结果。独立评估输出包含冻结来源、检查点清单与当前代码身份。进程中途失败时会保留输出和日志供分析，部分 TEST 流目前没有跨跑次续用协议。
