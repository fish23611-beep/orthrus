#!/usr/bin/env bash
# u4090 普通 SSH Bash。启动示例见 REPRODUCE.md。
set -uo pipefail
run=$(realpath -e "${1:?需要本次数据盘 Run ID 目录}") || exit 2
suite=${2:?需要 train、train-exact、train-profile、baseline-train 或 val}
v3=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
v2=/tmp/orthrus-nta-perf-v2-20261118
for dataset in THEIA_E3 THEIA_E5; do
    if [[ $dataset == THEIA_E3 ]]; then train_points=(18 1199 3100 3500); kernel=3100
    else train_points=(64 350 449 650 1600); kernel=650; fi
    options=(--dataset "$dataset")
    kind=benchmarks
    cases=(v3-a v2-a v2-b v3-b)
    driver="$v3/scripts/benchmark_nta_runtime_v2.py"
    case "$suite" in
        train) options+=(--width 2 --points "${train_points[@]}");;
        baseline-train) cases=(v2-pre); options+=(--width 2 --points "${train_points[@]}");;
        train-exact) cases=(v2-exact v3-exact); kind=numerical_equivalence
            options+=(--width 1 --exact --points "${train_points[@]}");;
        train-profile) cases=(v3-profile); kind=profiler
            options+=(--width 1 --profile --kernel-point "$kernel" --points "${train_points[@]}");;
        val) driver="$v3/scripts/benchmark_nta_runtime_v3_val.py";;
        *) exit 2;;
    esac
    for case in "${cases[@]}"; do
        tree=$v3
        [[ $case == v2-* ]] && tree=$v2
        name="${NTA_V3_CASE_TAG:+$NTA_V3_CASE_TAG-}$suite-$dataset-$case"
        arguments=("${options[@]}")
        [[ $suite == val ]] && arguments+=(--repeat "$name")
        NTA_V3_OUTPUT_KIND=$kind NTA_V3_TIMEOUT=420s \
            bash "$v3/scripts/run_nta_runtime_v3_case.sh" "$run" "$name" "$tree" cuda "$driver" "${arguments[@]}"
        code=$?
        if (( code != 0 )); then
            printf '%s %s\n' "$name" "$code" >&2
            failed=$code
        fi
    done
done
exit "${failed:-0}"
