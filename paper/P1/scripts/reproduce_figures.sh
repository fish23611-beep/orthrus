#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
v2=experiments/v2_netflow_ab
out=${P1_OUT:-$CAUSALITE_DATA/v2_replay}
mkdir -p "$out/$v2/batch1_causalite_full"
cp -r "$v2/batch1_causalite_full/tables" "$out/$v2/batch1_causalite_full/"
h=$v2/v18_posthoc
mkdir -p "$out/$h/figures"
cp -r "$h"/*.py "$h"/*.csv "$h"/*.tsv "$h/cache" "$h/final_check" "$out/$h/"
MPLBACKEND=Agg python "$out/$h/plot_v18_figures.py"
