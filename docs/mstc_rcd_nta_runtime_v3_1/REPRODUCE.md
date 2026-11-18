# u4090 普通 SSH Bash 复现

V3.1 工作树为 /tmp/orthrus-nta-perf-v3.1-20261118。在发布提交状态下运行以下命令。需要同机冻结 V2/V3 和 VAL 专项工作树，以及原有正常数据和 checkpoint。GPU 0 按共享锁顺序执行。

~~~bash
cd /tmp/orthrus-nta-perf-v3.1-20261118
export NTA_V3_ARTIFACT_ROOT=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_1_20261118
mkdir -p "$NTA_V3_ARTIFACT_ROOT"
run=$(mktemp -d "$NTA_V3_ARTIFACT_ROOT/run-20261118-XXXXXX")
mkdir "$run"/{logs,progress,manifests,profiler,reports,benchmarks,evidence,gpu_telemetry,temporary,caches,numerical_equivalence}
findmnt -T "$run" > "$run/manifests/mount.txt"
df -B1 / "$run" > "$run/manifests/disk-before.txt"
python=/home/yby/mstc/envs/mstc-pids/bin/python
cp /tmp/orthrus-nta-perf-v3-20261118/src/mstc/_rcd_native*.so src/mstc/
cp /tmp/orthrus-nta-perf-v3-20261118/src/mstc/_rcd_native.build.json src/mstc/
nohup setsid "$python" scripts/sample_nta_v31_host.py "$run" > "$run/logs/host-samples.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$run/progress/host-samples.pid"
nohup setsid bash -c '
for task in pairs matrix trace_pairs release_checks; do
  driver="scripts/run_nta_v31_$task.sh"
  bash "$driver" "$1"
  printf "%s\n" "$?" > "$1/progress/$task.exit"
done
touch "$1/progress/stop-host-samples"
' bash "$run" > "$run/logs/serial-suite.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$run/progress/suite.pid"
~~~

各跑次的 GPU 遥测、pmon、Python PID 和 JSON 状态分开记录。若工作树缺 DARPA 路径元数据，可采用 V3 已验收的只读目录链接。仅正常 TRAIN/VAL 用于有界测试。运行结束后执行汇总。

~~~bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  "$python" scripts/summarize_nta_v31.py "$run" "$run/reports/tables"
df -B1 / "$run" > "$run/manifests/disk-after.txt"
~~~

run_nta_v31_release_checks.sh 调用生产启动器的有界 smoke。每次最多两个正常窗与每 split 2,048 个事件，保持 Seed0。检查各自输出的 experiment_contract.json 中 sampler_runtime.threads、binary_sha256 与 status.json 的 COMPLETE。该复验包含正常冻结与 S0/S1。

汇总前复跑冻结 V3 的无 Profiler CPU 参考，得到同轮 next_score 对照。与历史带分段探针回执的比较单独归档。

~~~bash
for ds in THEIA_E3 THEIA_E5; do
  NTA_V3_OUTPUT_KIND=numerical_equivalence OMP_WAIT_POLICY=PASSIVE MSTC_RCD_SAMPLER_THREADS=1 \
    bash scripts/run_nta_runtime_v3_case.sh "$run" "replay-control-$ds-1" \
      /tmp/orthrus-nta-perf-v3-20261118 cpu \
      "$PWD/scripts/benchmark_nta_runtime_v3_replay.py" --dataset "$ds" --exact
done
~~~
