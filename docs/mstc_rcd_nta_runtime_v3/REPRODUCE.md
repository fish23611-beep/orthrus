# u4090 普通 SSH Bash 复现

V3 工作树位于 /tmp/orthrus-nta-perf-v3-20261118。冻结 V2 位于 /tmp/orthrus-nta-perf-v2-20261118。VAL 专项的固定输入、权重与校准计划通过 NTA_VAL_AUDIT_TREE 定位，默认读本机已冻结的专项工作树。

~~~bash
cd /tmp/orthrus-nta-perf-v3-20261118
export NTA_V3_ARTIFACT_ROOT=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118
mkdir -p "$NTA_V3_ARTIFACT_ROOT"
nta_run=$(mktemp -d "$NTA_V3_ARTIFACT_ROOT/run-20261118-XXXXXX")
mkdir "$nta_run"/{benchmarks,profiler,replay_snapshots,checkpoints,numerical_equivalence,gpu_telemetry,logs,progress,reports,evidence,temporary,caches,manifests}
findmnt --target "$nta_run" > "$nta_run/manifests/filesystem.txt"
df -B1 / "$nta_run" > "$nta_run/manifests/disk-before.txt"
nta_python=/home/yby/mstc/envs/mstc-pids/bin/python
TMPDIR="$nta_run/temporary" "$nta_python" scripts/build_nta_native_sampler.py > "$nta_run/logs/native-build.log" 2>&1
sha256sum src/mstc/_rcd_native*.so
nvidia-smi -i 0
~~~

若新工作树缺已安装目录解析入口，可用 ln -s /tmp/orthrus-nta-perf-v2-20261118/Ground_Truth/darpa/darpa Ground_Truth/darpa/darpa 建立只读引用。以下运行有界探针。

~~~bash
nohup setsid bash -c '
root=$1
for suite in train-exact train-profile train val; do
  NTA_V3_CASE_TAG=paired bash scripts/run_nta_runtime_v3_suite.sh "$root" "$suite" > "$root/logs/paired-$suite-suite.log" 2>&1
  printf "%s\n" "$?" > "$root/progress/paired-$suite-suite.exit"
done
' bash "$nta_run" > "$nta_run/logs/gpu-matrix.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$nta_run/progress/gpu-matrix.pid"
~~~

run_nta_runtime_v3_case.sh 接收 Run ID、唯一跑次、工作树、CPU 或 CUDA 与探针脚本。benchmark_nta_runtime_v3_native.py 测候选线程。benchmark_nta_runtime_v3_replay.py --dataset THEIA_E3 --profile --exact 测回放与后续评分。benchmark_nta_runtime_v3_snapshot.py 测快照，单文件上限可用 NTA_V3_FILE_MIB=3072 设置。E5 使用对应数据集参数。所有跑次的超时、实际退出码与资源日志均落在 Run ID 下。

~~~bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  "$nta_python" scripts/summarize_nta_runtime_v3.py --run "$nta_run" --output "$nta_run/reports/summary"
df -B1 / "$nta_run" > "$nta_run/manifests/disk-after.txt"
~~~

CPU 无 Profiler 重复使用与 GPU 相同的报告介质。每个数据集按 V3、V2、V2、V3 顺序串行。以下命令也从 u4090 普通 SSH Bash 执行。

~~~bash
nohup setsid bash -c '
root=$1
for ds in THEIA_E3 THEIA_E5; do
  for label in v3-a v2-a v2-b v3-b; do
    tree=$PWD
    [[ $label == v2-* ]] && tree=/tmp/orthrus-nta-perf-v2-20261118
    bash scripts/run_nta_runtime_v3_case.sh "$root" "replay-$ds-$label" "$tree" cpu \
      "$PWD/scripts/benchmark_nta_runtime_v3_replay.py" --dataset "$ds"
  done
done
' bash "$nta_run" > "$nta_run/logs/replay-suite.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$nta_run/progress/replay-suite.pid"
~~~

快照独立进程恢复以 --restore-existing 指向之前在同一代码提交及同一 Native 下生成的快照目录。完整状态生成只需进行一次。短 IPC 目录用 mktemp -d "$NTA_V3_ARTIFACT_ROOT/i.XXXXXX" 建立，配合 pytest --basetemp 指向常规 Run ID 内。需修改纳秒 mtime 的合成侧车用例使用短 ext4 TMPDIR，日志和 pytest 缓存仍在数据盘。
