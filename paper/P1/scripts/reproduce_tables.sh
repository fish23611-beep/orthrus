#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CAUSALITE_DATA="$PWD/paper/P1/results"
p=experiments/paper2_recon/causalite_p1_final/publication_r5/code
python "$p/export_final_tables.py"
