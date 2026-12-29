#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
mkdir -p "$CAUSALITE_DATA" "$b/kernels" "$s/pidsmaker"
cp -rn "$pub/results/." "$CAUSALITE_DATA/"
for d in phase2b_tc6_p1/20261222_p1_vs_9g phase2b_tc6_p1/20261223_p1_round3_C; do
    mkdir -p "$CAUSALITE_DATA/$d"
    for key in kernels models cache; do
        target="$PWD/experiments/p1/$d/$key"
        mkdir -p "$target"
        link="$CAUSALITE_DATA/$d/$key"
        if [[ ! -L $link ]]; then
            if [[ -d $link ]]; then cp -rn "$link/." "$target/"; mv "$link" "$link.metadata"; fi
            ln -s "$target" "$link"
        fi
    done
done
if [[ ! -e "$CAUSALITE_DATA/phase2b_tc6_stage7" ]]; then ln -s "$PWD/experiments/p1/phase2b_tc6_stage7" "$CAUSALITE_DATA/"; fi
if [[ ! -e "$s/pidsmaker/datasets" ]]; then ln -s "${TC_DATASETS:?Set TC_DATASETS to the absolute PIDSMaker dataset directory}" "$s/pidsmaker/datasets"; fi
g++ -O3 -shared -fPIC "$b/scripts/degree.cpp" -o "$b/kernels/degree.so"
gcc -O3 -shared -fPIC "$v/kernels/win_pair_p1.c" -lm -o "$v/kernels/win_pair_p1.so"
python scripts/build_tc6_p3_caches.py --phase convert --cache-root "$s/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1/cache" --splits-json "$s"/phase2b_tc6_v1/preflight/*/resolved_splits.json --datasets $sets
python "$v/scripts/build_tc6_p1_cache.py" --datasets $sets
