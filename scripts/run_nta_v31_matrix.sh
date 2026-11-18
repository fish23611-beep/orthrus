#!/usr/bin/env bash
set -uo pipefail
run=$1
tree=$(cd -- "$(dirname -- "$0")/.." && pwd)
export NTA_V3_ARTIFACT_ROOT="${run%/*}" OMP_WAIT_POLICY=PASSIVE
frozen=/tmp/orthrus-nta-perf-v3-20261118
case_runner="$tree/scripts/run_nta_runtime_v3_case.sh"
train="$tree/scripts/benchmark_nta_runtime_v2.py"
val="$tree/scripts/benchmark_nta_v31_val.py"
failed=0

run_case() {
    local name=$1 runtime=$2 driver=$3 kind=$4 threads=$5 code=75
    shift 5
    for attempt in 1 2 3; do
        NTA_V3_OUTPUT_KIND=$kind MSTC_RCD_SAMPLER_THREADS=$threads NTA_V3_TIMEOUT=480s \
          bash "$case_runner" "$run" "$name-$attempt" "$runtime" cuda "$driver" "$@"
        code=$?
        (( code == 75 )) || break
    done
    (( code == 0 )) || failed=$code
}

for ds in THEIA_E3 THEIA_E5; do
    if [[ $ds == THEIA_E3 ]]; then points=(18 1199 3100 3500); kernel=1199; window=5
    else points=(64 350 449 650 1600); kernel=650; window=45; fi
    run_case "train-ref-$ds" "$frozen" "$train" numerical_equivalence 1 \
        --dataset "$ds" --points "${points[@]}" --width 2 --exact
    for threads in 1 4 2 8; do
        run_case "train-$ds-t$threads" "$tree" "$train" numerical_equivalence "$threads" \
            --dataset "$ds" --points "${points[@]}" --width 2 --exact
    done
    for threads in 8 2 4 1; do
        run_case "throughput-$ds-t$threads" "$tree" "$train" benchmarks "$threads" \
            --dataset "$ds" --points "${points[@]}" --width 2
    done
    run_case "training-trace-$ds-t1" "$tree" "$train" profiler 1 \
        --dataset "$ds" --points "${points[@]}" --width 1 --profile --kernel-point "$kernel"
    run_case "training-trace-$ds-t4" "$tree" "$train" profiler 4 \
        --dataset "$ds" --points "${points[@]}" --width 1 --profile --kernel-point "$kernel"
done
for ds in THEIA_E3 THEIA_E5; do
    for threads in 1 4 2 8; do
        run_case "val-$ds-t$threads" "$tree" "$val" benchmarks "$threads" \
            --dataset "$ds" --repeat "v31-t$threads"
    done
    if [[ $ds == THEIA_E3 ]]; then window=5; else window=45; fi
    run_case "val-diag-$ds-t1" "$tree" "$val" profiler 1 \
        --dataset "$ds" --repeat diagnostic --diagnostics --kernel-window "$window"
done
for runtime in /tmp/orthrus-nta-perf-v2-20261118 "$frozen"; do
    label=v3
    [[ $runtime == "$frozen" ]] || label=v2
    run_case "val-diag-E3-$label" "$runtime" "$val" profiler 1 \
        --dataset THEIA_E3 --repeat diagnostic --diagnostics --kernel-window 5
done
exit "$failed"
