#!/usr/bin/env bash
set -uo pipefail
run=$1
tree=$(cd -- "$(dirname -- "$0")/.." && pwd)
export NTA_V3_ARTIFACT_ROOT="${run%/*}"
v2=/tmp/orthrus-nta-perf-v2-20261118
v3=/tmp/orthrus-nta-perf-v3-20261118
driver="$tree/scripts/benchmark_nta_v31_val.py"
for pair in {1..5}; do
    versions=(v2 v3)
    (( pair % 2 )) || versions=(v3 v2)
    for ver in "${versions[@]}"; do
        runtime=$v2
        [[ $ver == v2 ]] || runtime=$v3
        for retry in 1 2 3; do
            NTA_V3_TIMEOUT=420s bash "$tree/scripts/run_nta_runtime_v3_case.sh" \
              "$run" "pair-$pair-$ver-$retry" "$runtime" cuda "$driver" --dataset THEIA_E3 --repeat "$pair-$ver-$retry"
            code=$?
            (( code == 75 )) || break
        done
    done
done
