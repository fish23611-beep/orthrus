# u4090 普通 SSH 运行手册

性能工作树 /tmp/orthrus-nta-perf-20261118，分支 perf/mstc-rcd-nta-e3-e5-20261118。原 NTA 工作树固定在 fcfa754。当前工作树已连接原 E3/E5 的标签目录。以下命令都在 u4090 普通 SSH 执行。

```bash
cd /tmp/orthrus-nta-perf-20261118
export NTA_PYTHON=/home/yby/mstc/envs/mstc-pids/bin/python
"$NTA_PYTHON" scripts/build_nta_native_sampler.py --no-openmp
export MSTC_RCD_SAMPLER_BACKEND=native
export MSTC_RCD_SAMPLER_THREADS=1
nta_run="/mnt/datadisk/yby/mstc/artifacts/nta_perf_seed0_$(date +%Y%m%d_%H%M%S)"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

保留同一个 native binary SHA 贯穿 TRAIN、恢复、冻结及 TEST。运行 contract 会核对它。正常预检固定 Seed0、原数据和预算。分段基准使用路径已记录的原 NTA 短训 checkpoint。对照在同一 GPU 串行，先查看 smoke 退出回执再启动 stages。

```bash
"$NTA_PYTHON" scripts/run_mstc_rcd_nta.py preflight --dataset THEIA_E3 --device cpu --output "$nta_run/E3_preflight"
"$NTA_PYTHON" scripts/run_mstc_rcd_nta.py preflight --dataset THEIA_E5 --device cpu --output "$nta_run/E5_preflight"
scripts/launch_nta_benchmarks.sh smoke 0 "$nta_run/bench_smoke"
```

查看两窗口退出码为 0 后，再用同一 GPU 测分段。

```bash
scripts/launch_nta_benchmarks.sh stages 0 "$nta_run/bench_stages"
```

以下正式任务由用户决定启动时段与 GPU 分配。每项训练 6 epoch 并冻结正常阈值。各自成功后可启动全量探索性评价。

```bash
scripts/launch_mstc_rcd_nta.sh train THEIA_E3 0 "$nta_run/E3_train"
scripts/launch_mstc_rcd_nta.sh train THEIA_E5 1 "$nta_run/E5_train"
```

分别确认训练退出码为 0 且已生成冻结清单后执行对应评价。

```bash
scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E3 0 "$nta_run/E3_evaluate" --frozen-run "$nta_run/E3_train"
scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E5 1 "$nta_run/E5_evaluate" --frozen-run "$nta_run/E5_train"
```

nohup 独立会话记录 PID、真实退出码、GPU 和进度。完成的 checkpoint 目录含逐窗口 profile。正式评价的 export_audit.json 记录输入 SHA 时间、规范解压和压缩 SHA、节点覆盖及混淆矩阵。用新目录加 --resume-run 恢复。恢复以已保存 Adam/RNG 的完成 epoch 为界，下一轮重建历史。

```bash
cat "$nta_run/E3_train/status.json"
tail -n 20 "$nta_run/E3_train.launcher/run.log"
cat "$nta_run/E3_train.launcher/exit_code"
```

CPU 回归复现命令如下。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. "$NTA_PYTHON" -m pytest -q \
  tests/test_nta_performance.py tests/test_mstc_rcd_nta.py tests/test_mstc_rcd.py \
  tests/test_aggregation.py tests/test_calibration.py
```
