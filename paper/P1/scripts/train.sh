#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
for ds in $sets; do
    python "$ctx/build_struct_history.py" --dataset "$ds"
    for seed in 0 1 2 3 4; do
        python "$v/scripts/train_f2_cell.py" --dataset "$ds" --seed "$seed" --force
        python "$ctx/causalite_trans_model.py" --dataset "$ds" --seed "$seed" --force
    done
done
