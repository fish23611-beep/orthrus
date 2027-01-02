#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
for ds in $sets; do
    if [[ $ds == CLEARSCOPE_* ]]; then
        python experiments/v2_netflow_ab/batch1_causalite_full/scripts/eval_v2_ch3_all_variants.py --dataset "$ds" --force
        continue
    fi
    python "$ctx/ch3_trans_backend.py" --dataset "$ds" --export-c-conf "$ds" --force
    python -c 'import sys, v23_stage1_audit as a; a._compute_full_j_trajectories_for_dataset(sys.argv[1],force=True)' "$ds"
    python "$r/thesis_trans_23/v23_ch3_modules.py" --dataset "$ds" --force
done
