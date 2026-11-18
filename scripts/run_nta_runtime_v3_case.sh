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
printf '{"stage":"ADMISSION"}\n' > "$state/status.json"
if [[ $device == cuda ]]; then
    flock -n 9 || exit 75
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv > "$state/gpu-processes.csv" || exit 75
    for attempt in {1..15}; do
        ps -eo pid,user,args | awk '/[p]ython.*run_mstc_rcd_nta[.]py train/ { print }' > "$state/formal-processes.txt"
        [[ ! -s $state/formal-processes.txt ]] || exit 75
        sample=$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits) || exit 75
        printf '%s\n' "$sample" >> "$state/gpu-admission.csv"
        IFS=, read -r free util <<< "$sample"
        if (( free >= 8000 && util <= 10 )); then break; fi
        sleep 3
    done
    (( free >= 8000 && util <= 10 )) || exit 75
    export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    stdbuf -oL nvidia-smi -i 0 --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,clocks.sm,power.draw --format=csv -l 1 > "$run/gpu_telemetry/$name.csv" &
    monitor=$!
    stdbuf -oL nvidia-smi pmon -i 0 -s um -d 1 > "$run/gpu_telemetry/$name.pmon" &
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
python=/home/yby/mstc/envs/mstc-pids/bin/python
printf '{"stage":"RUNNING"}\n' > "$state/status.json"
date -Is > "$state/started"
# ulimit 对每个输出文件生效。采样行数另外由每个驱动的批次限制约束。
ulimit -f "$(( ${NTA_V3_FILE_MIB:-512} * 1024 ))" || exit 2
timeout --kill-after=15s "${NTA_V3_TIMEOUT:-360s}" "$python" -c \
    'import os, runpy, sys; state, script = sys.argv[1:3]; open(state, "w").write(str(os.getpid())+"\n"); sys.argv = sys.argv[2:]; sys.path.insert(0, os.path.dirname(script)); runpy.run_path(script, run_name="__main__")' \
    "$state/python.pid" "$driver" --device "$device" --output "$run/$kind/$name" "$@" \
    > "$run/logs/$name.log" 2>&1
} 9>> /tmp/p5_19_gpu_0.lock
