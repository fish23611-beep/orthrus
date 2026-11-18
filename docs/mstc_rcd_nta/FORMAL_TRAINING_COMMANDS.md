# u4090 普通 SSH 执行命令

## 进入工作树

```bash
cd /tmp/orthrus-mstc-rcd-nta-20261118
export NTA_PYTHON=/home/yby/mstc/envs/mstc-pids/bin/python
nta_out="/mnt/datadisk/yby/mstc/artifacts/stage4_nta_seed0_$(date +%Y%m%d_%H%M%S)"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

工作树若需重新建，分支为 `feat/mstc-rcd-nta-20261118`。当前工作树已连接主仓库中的两个 THEIA 标签目录供基础配置解析路径。已有工作树可直接执行。重建到其他目录时，在该目录执行以下两条链接操作即可复用已安装子模块。

```bash
mkdir -p Ground_Truth/darpa/darpa
ln -s /home/yby/mstc/code/orthrus/Ground_Truth/darpa/darpa/E3-THEIA Ground_Truth/darpa/darpa/E3-THEIA
ln -s /home/yby/mstc/code/orthrus/Ground_Truth/darpa/darpa/E5-THEIA Ground_Truth/darpa/darpa/E5-THEIA
```

## 正常数据预检和短训复现

```bash
"$NTA_PYTHON" scripts/run_mstc_rcd_nta.py preflight --dataset THEIA_E3 --device cpu --output "$nta_out/E3_preflight"
"$NTA_PYTHON" scripts/run_mstc_rcd_nta.py preflight --dataset THEIA_E5 --device cpu --output "$nta_out/E5_preflight"

scripts/launch_mstc_rcd_nta.sh smoke THEIA_E3 1 "$nta_out/E3_short" --epochs 2 --max-events 4096 --max-windows 2 --paired-control
scripts/launch_mstc_rcd_nta.sh smoke THEIA_E5 0 "$nta_out/E5_short" --epochs 2 --max-events 4096 --max-windows 2 --paired-control
```

CPU 回归使用现有环境及仓库入口。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. \
  "$NTA_PYTHON" -m pytest -q tests/test_mstc_rcd_nta.py tests/test_mstc_rcd.py \
  tests/test_p5_19_paired.py tests/test_aggregation.py tests/test_calibration.py
```

## 正式 Seed0 训练与冻结

在 GPU 有足够容量和运行时段时调用。示例将 E3 放在 GPU 0、E5 放在 GPU 1，GPU 参数可按实际可用性替换。每项训练六轮正常 TRAIN，使用全量正常 VAL 选择模型并冻结三个新臂的校准器与阈值。

```bash
scripts/launch_mstc_rcd_nta.sh train THEIA_E3 0 "$nta_out/E3_train"
scripts/launch_mstc_rcd_nta.sh train THEIA_E5 1 "$nta_out/E5_train"
```

用新目录从完成 epoch 恢复，原任务收据保留。

```bash
scripts/launch_mstc_rcd_nta.sh train THEIA_E3 0 "$nta_out/E3_train_resume" --resume-run "$nta_out/E3_train"
```

## 冻结后的探索性完整评价

选择对应成功的训练输出。如果使用恢复目录，`--frozen-run` 指向恢复后完成的那一份。

```bash
scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E3 0 "$nta_out/E3_evaluation" --frozen-run "$nta_out/E3_train"
scripts/launch_mstc_rcd_nta.sh evaluate THEIA_E5 1 "$nta_out/E5_evaluation" --frozen-run "$nta_out/E5_train"
```

各 launcher 使用 `nohup` 和独立会话，返回普通 SSH 提示符。输出包含 `status.json`、`progress.jsonl` 和解析配置。旁路 `.launcher` 目录记录 `pid`、`python_pid`、`gpu.csv`、`command.sh`、`run.log`、起止时间和 Python 子进程的真实 `exit_code`。退出码文件出现后才是任务完成回执。

```bash
cat "$nta_out/E3_train/status.json"
tail -n 10 "$nta_out/E3_train/progress.jsonl"
tail -n 20 "$nta_out/E3_train.launcher/run.log"
cat "$nta_out/E3_train.launcher/exit_code"
```
