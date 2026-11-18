# 正式重启判定

RUNTIME_V3_READY=NO

有界 FP32 正确性、真实长历史收益、正常 VAL、推理、独立 Replay 和 Freeze 的回执见总表。当前未证实有效计算区间达到 50% GPU 利用率，部分 E3 指标受系统活动和数据盘耗时波动影响。完整 Epoch、完整六轮与 TEST 均为 NOT_MEASURED。正式六轮需另获用户明确授权。

启动器接入数据盘路径、GPU 0 共享锁、PID、日志、状态和退出回执。授权后由 u4090 普通 SSH Bash 核对进程、显存、内存、源与权重 SHA、代码提交及剩余存储，再使用固定 Seed0 和 FP32 启动。[复现入口](REPRODUCE.md) · [证据总表](STAGE_SUMMARY.csv)

授权后从 u4090 普通 SSH Bash 运行。将下面的数据集及输出子目录换成授权的单一运行，并通过启动器持续读取 PID、run.log、status.json 与最终 exit_code。此命令对应一线程主对照配置。

~~~bash
cd /tmp/orthrus-nta-perf-v3-20261118
nvidia-smi -i 0
export NTA_V3_ARTIFACT_ROOT=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118
export MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_HASH_BACKEND=auto MSTC_RCD_SAMPLER_THREADS=1
formal_slot=$(mktemp -d "$NTA_V3_ARTIFACT_ROOT/authorized-train.XXXXXX")
bash scripts/launch_mstc_rcd_nta.sh train THEIA_E3 0 "$formal_slot/E3_seed0"
~~~
