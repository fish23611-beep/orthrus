#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CAUSALITE_DATA="$PWD/paper/P1/results"
p=experiments/paper2_recon/causalite_p1_final/publication_r5/code
for script in export_clean_figs plot_p1_arch plot_review_cost_r5; do python "$p/$script.py"; done
