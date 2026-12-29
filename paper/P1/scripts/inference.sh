#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
for ds in $sets; do
    if [[ ${1:-pretrained} == pretrained ]]; then
        for seed in 0 1 2 3 4; do
            src="$pub/models/shared/$ds/s$seed"
            front="$v/models/$ds/s$seed"
            heads="$CAUSALITE_DATA/thesis_clear_trans_run/models/$ds/s$seed"
            mkdir -p "$front" "$heads"
            cp "$src/best_checkpoint.pt" "$src/train_summary.json" "$front/"
            cp "$src/best_trans_ckpt.pt" "$src/trans_train_summary.json" "$heads/"
            python "$pub/scripts/forward_f2.py" "$ds" "$seed"
        done
    fi
    for mode in hist fwd; do
        python "$r/thesis_trans_21/recover_frozen_scores.py" --mode "$mode" --dataset "$ds" --force
    done
done
bash "$pub/scripts/calibrate.sh"
