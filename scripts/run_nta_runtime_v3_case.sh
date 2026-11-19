#!/usr/bin/env bash
# u4090 普通 SSH Bash。用 nohup 在后台启动此脚本。
set -uo pipefail
{
run=$(realpath -e "${1:?需要新建的数据盘 Run ID 目录}") || exit 2
name=${2:?需要唯一跑次名称}
tree=$(realpath -e "${3:?需要运行时工作树}") || exit 2
device=${4:?需要 cpu 或 cuda}
driver=$(realpath -e "${5:?需要基准 Python 脚本}") || exit 2
shift 5
root=$(realpath -e "${NTA_V3_ARTIFACT_ROOT:-/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118}") || exit 2
[[ $root == /mnt/datadisk/* && $run == "$root"/* && $name =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ $device == cpu || $device == cuda ]] || exit 2
[[ $(findmnt -n -o TARGET --target "$run") == /mnt/datadisk ]] || exit 2
kind=${NTA_V3_OUTPUT_KIND:-benchmarks}
[[ $kind == benchmarks || $kind == profiler || $kind == numerical_equivalence || $kind == replay_snapshots ]] || exit 2
for directory in logs progress gpu_telemetry temporary caches "$kind"; do
    mkdir -p -- "$run/$directory" || exit 2
done
mkdir -- "$run/progress/$name" "$run/temporary/$name" "$run/caches/$name" || exit 2
state="$run/progress/$name"
printf '%s\n' "$$" > "$state/launcher.pid"
monitor= pmon=
finish() {
    code=$?
    if [[ -n $monitor ]]; then kill "$monitor" "$pmon" 2>/dev/null; wait "$monitor" "$pmon" 2>/dev/null; fi
    if [[ -d $run/$kind/$name ]]; then du -sb -- "$run/$kind/$name" > "$state/output-bytes.txt"; fi
    printf '%s\n' "$code" > "$state/exit"
    printf '{"stage":"FINISHED","exit_code":%d}\n' "$code" > "$state/status.json"
}
trap finish EXIT
if [[ $device == cuda ]]; then
    gpu=${NTA_GPU:-0}
    gpu_identity=$(nvidia-smi -i "$gpu" --query-gpu=index,uuid --format=csv,noheader,nounits) || exit 2
    read -r gpu_index gpu_uuid <<< "${gpu_identity//,/ }"
    [[ "$gpu_index" =~ ^[0-9]+$ && "$gpu_uuid" =~ ^GPU-[a-fA-F0-9-]+$ ]] || exit 2
    printf '%s\n' "$gpu_uuid" > "$state/gpu-uuid"
    export CUDA_VISIBLE_DEVICES="$gpu_uuid" CUBLAS_WORKSPACE_CONFIG=:4096:8
    stdbuf -oL nvidia-smi -i "$gpu_uuid" --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,clocks.sm,power.draw --format=csv -l 1 > "$run/gpu_telemetry/$name.csv" &
    monitor=$!
    stdbuf -oL nvidia-smi pmon -i "$gpu_index" -s um -d 1 > "$run/gpu_telemetry/$name.pmon" &
    pmon=$!
else
    export CUDA_VISIBLE_DEVICES=''
fi
export TMPDIR="$run/temporary/$name" XDG_CACHE_HOME="$run/caches/$name"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -- "$CUDA_CACHE_PATH" || exit 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_HASH_BACKEND=auto MSTC_RCD_SAMPLER_THREADS=${MSTC_RCD_SAMPLER_THREADS:-1}
export PYTHONPATH="$tree/src:$tree"
cd "$tree" || exit 2
python=${NTA_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
printf '{"stage":"RUNNING"}\n' > "$state/status.json"
date -Is > "$state/started"
"$python" -c \
    'import os, runpy, sys; state, script = sys.argv[1:3]; open(state, "w").write(str(os.getpid())+"\n"); sys.argv = sys.argv[2:]; sys.path.insert(0, os.path.dirname(script)); runpy.run_path(script, run_name="__main__")' \
    "$state/python.pid" "$driver" --device "$device" --output "$run/$kind/$name" "$@" \
    > "$run/logs/$name.log" 2>&1
}
