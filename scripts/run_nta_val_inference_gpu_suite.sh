#!/usr/bin/env bash
# u4090 普通 SSH Bash。所有跑次串行在物理 GPU 0 上执行。
set -u
root="$(realpath -m "${1:?需要新的基准输出目录}")"
report_tree="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python=/home/yby/mstc/envs/mstc-pids/bin/python

run_case() (
    ver=$1
    ds=$2
    name=$3
    shift 3
    if [[ "$ver" == v1 ]]; then
        tree=/tmp/orthrus-nta-perf-20261118
        hash=scalar
    else
        tree=/tmp/orthrus-nta-perf-v2-20261118
        hash=auto
    fi
    cd "$tree" || return 1
    export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    export MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_SAMPLER_THREADS=1 MSTC_RCD_HASH_BACKEND="$hash"
    export PYTHONPATH="$tree/src:$tree"
    date -Is > "$root/$name.started"
    stdbuf -oL nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,temperature.gpu,clocks.sm,power.draw --format=csv -i 0 -l 1 > "$root/$name.gpu.csv" &
    monitor=$!
    stdbuf -oL nvidia-smi pmon -i 0 -s um -d 1 > "$root/$name.pmon.log" &
    pmon=$!
    trap 'kill "$monitor" "$pmon" 2>/dev/null; wait "$monitor" "$pmon" 2>/dev/null' EXIT
    timeout -k 20s 480s "$python" "$report_tree/scripts/benchmark_nta_val_inference.py" \
        --dataset "$ds" --device cuda --repeat "$name" --output "$root/$name" "$@" > "$root/$name.log" 2>&1
    code=$?
    printf '%s\n' "$code" > "$root/$name.exit"
    date -Is > "$root/$name.finished"
    return "$code"
)

suite() {
    mkdir "$root" || return 1
    for ds in THEIA_E3 THEIA_E5; do
        for pair in 'v2 a' 'v1 a' 'v1 b' 'v2 b'; do
            read -r ver repeat <<< "$pair"
            run_case "$ver" "$ds" "gpu-${ds,,}-$ver-$repeat" || return "$?"
        done
        if [[ "$ds" == THEIA_E3 ]]; then window=16; else window=45; fi
        for ver in v1 v2; do
            run_case "$ver" "$ds" "gpu-${ds,,}-$ver-diagnostic" --diagnostics --kernel-window "$window" || return "$?"
        done
    done
    date -Is > "$root/gpu-suite.finished"
}
suite
