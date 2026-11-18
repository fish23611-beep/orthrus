#!/usr/bin/env bash
set -uo pipefail
run=$1
tree=$(cd -- "$(dirname -- "$0")/.." && pwd)
export NTA_V3_ARTIFACT_ROOT="${run%/*}" OMP_WAIT_POLICY=PASSIVE
frozen=/tmp/orthrus-nta-perf-v3-20261118
runner="$tree/scripts/run_nta_runtime_v3_case.sh"
status=0

bounded() {
    local label=$1 runtime=$2 device=$3 threads=$4 driver=$5 code=75
    shift 5
    for attempt in 1 2 3; do
        [[ ! -e "$run/progress/$label-$attempt" ]] || continue
        MSTC_RCD_SAMPLER_THREADS=$threads NTA_V3_TIMEOUT=420s bash "$runner" "$run" "$label-$attempt" \
            "$runtime" "$device" "$tree/scripts/$driver" "$@"
        code=$?
        (( code == 75 )) || break
    done
    (( code == 0 )) || status=$code
}

# The first t1 admission used a revision that changed during process startup.
bounded val-THEIA_E3-t1 "$tree" cuda 1 benchmark_nta_v31_val.py --dataset THEIA_E3 --repeat release-serial-reference
for dataset in THEIA_E3 THEIA_E5; do
    if [[ $dataset == THEIA_E3 ]]; then points=(18 1199 3100 3500); threads=2; kernel=1199
    else points=(64 350 449 650 1600); threads=8; kernel=650; fi
    for mode in selected frozen-v3 serial; do
        runtime=$tree
        workers=$threads
        if [[ $mode == frozen-v3 ]]; then runtime=$frozen; fi
        if [[ $mode != selected ]]; then workers=1; fi
        bounded "release-train-$dataset-$mode" "$runtime" cuda "$workers" benchmark_nta_runtime_v2.py \
            --dataset "$dataset" --width 2 --points "${points[@]}"
    done
    NTA_V3_OUTPUT_KIND=profiler bounded "release-trace-$dataset-t$threads" "$tree" cuda "$threads" \
        benchmark_nta_runtime_v2.py --dataset "$dataset" --width 1 --points "${points[@]}" --profile --kernel-point "$kernel"
    bounded "release-val-$dataset-t$threads" "$tree" cuda "$threads" benchmark_nta_v31_val.py \
        --dataset "$dataset" --repeat "release-t$threads"
done
for dataset in THEIA_E3 THEIA_E5; do
    smoke="$run/benchmarks/launcher-smoke-$dataset"
    for attempt in {1..40}; do
        sample=$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits) || break
        IFS=, read -r free util <<< "$sample"
        if (( free >= 8000 && util <= 10 )); then break; fi
        sleep 3
    done
    if (( ${free:-0} >= 8000 && ${util:-100} <= 10 )); then
        env -u MSTC_RCD_SAMPLER_THREADS -u MSTC_RCD_SAMPLER_BACKEND -u MSTC_RCD_HASH_BACKEND \
          bash "$tree/scripts/launch_mstc_rcd_nta.sh" smoke "$dataset" 0 "$smoke" --epochs 1 --max-events 2048 --max-windows 2
        for attempt in {1..120}; do
            [[ -f $smoke.launcher/exit_code ]] && break
            sleep 2
        done
        code=124
        [[ ! -f $smoke.launcher/exit_code ]] || code=$(cat "$smoke.launcher/exit_code")
    else
        code=75
    fi
    printf '%s\n' "$code" > "$run/progress/launcher-smoke-$dataset.exit"
    (( code == 0 )) || status=$code
    NTA_V3_OUTPUT_KIND=numerical_equivalence bounded "replay-$dataset" "$tree" cpu "$threads" \
      benchmark_nta_runtime_v3_replay.py --dataset "$dataset" --exact
done
exit "$status"
