#!/usr/bin/env bash
# u4090 普通 SSH Bash。先等待本次主矩阵结束，再做单变量对照。
set -uo pipefail
run=$(realpath -e "${1:?需要本次数据盘 Run ID 目录}") || exit 2
primary_pid=${2:?需要主矩阵 PID}
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for attempt in {1..120}; do
    if ! kill -0 "$primary_pid" 2>/dev/null; then break; fi
    sleep 5
done
kill -0 "$primary_pid" 2>/dev/null && exit 75

driver="$tree/scripts/benchmark_nta_runtime_v2.py"
for dataset in THEIA_E3 THEIA_E5; do
    if [[ $dataset == THEIA_E3 ]]; then points=(18 1199 3100 3500); window=16
    else points=(64 350 449 650 1600); window=45; fi
    for variant in serial parallel prefetch parallel-repeat serial-repeat; do
        threads=1 prefetch=0
        [[ $variant == parallel* ]] && threads=4
        [[ $variant == prefetch ]] && prefetch=1
        MSTC_RCD_SAMPLER_THREADS=$threads MSTC_NTA_PREFETCH=$prefetch OMP_WAIT_POLICY=PASSIVE \
            bash "$tree/scripts/run_nta_runtime_v3_case.sh" "$run" "variant-$dataset-$variant" "$tree" cuda "$driver" \
                --dataset "$dataset" --width 2 --points "${points[@]}"
    done
    MSTC_RCD_SAMPLER_THREADS=4 MSTC_NTA_PREFETCH=1 OMP_WAIT_POLICY=PASSIVE NTA_V3_OUTPUT_KIND=numerical_equivalence \
        bash "$tree/scripts/run_nta_runtime_v3_case.sh" "$run" "variant-$dataset-exact" "$tree" cuda "$driver" \
            --dataset "$dataset" --width 1 --exact --points "${points[@]}"
    MSTC_RCD_SAMPLER_THREADS=4 OMP_WAIT_POLICY=PASSIVE NTA_V3_OUTPUT_KIND=profiler \
        bash "$tree/scripts/run_nta_runtime_v3_case.sh" "$run" "variant-$dataset-train-profile" "$tree" cuda "$driver" \
            --dataset "$dataset" --width 1 --profile --points "${points[@]}"
    NTA_V3_OUTPUT_KIND=profiler NTA_V3_TIMEOUT=420s \
        bash "$tree/scripts/run_nta_runtime_v3_case.sh" "$run" "variant-$dataset-val-profile" "$tree" cuda \
            "$tree/scripts/benchmark_nta_runtime_v3_val.py" --dataset "$dataset" --repeat v3-diagnostic \
            --diagnostics --kernel-window "$window"
done
