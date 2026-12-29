#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "${1:-1}" in
  1) python evaluate.py; bash reproduce_tables.sh; bash reproduce_figures.sh; python ../../../experiments/paper2_recon/causalite_p1_final/publication_r5/code/verify_r5.py ;;
  2) bash prepare_data.sh; bash inference.sh pretrained ;;
  3) bash prepare_data.sh; bash train.sh; bash inference.sh trained; bash reproduce_all.sh 1 ;;
esac
