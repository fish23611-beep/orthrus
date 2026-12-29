#!/usr/bin/env bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
pub=$PWD/paper/P1
r=$PWD/experiments/paper2_recon
v=$PWD/experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g
b=$PWD/experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C
s=$PWD/experiments/stage9g
ctx=$r/thesis_clear_trans_run
export CAUSALITE_DATA=${CAUSALITE_DATA:-$PWD/.causalite}
export CAUSALITE_EXPORT="${CAUSALITE_EXPORT:-$CAUSALITE_DATA/deployment}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/src:$v/scripts:$s:$s/phase2b_tc6_stage9/20261221_stage9_v1/scripts:$r/thesis_inv_v2:$r/stage3c_tc6:$r/stage4_tc6:$ctx:$r/thesis_trans_21:$r/thesis_trans_22:$r/thesis_trans_22b:$r/thesis_trans_23:${PYTHONPATH:-}"
sets=${DATASETS:-"THEIA_E3 CADETS_E3 CLEARSCOPE_E3 THEIA_E5 CADETS_E5 CLEARSCOPE_E5"}
