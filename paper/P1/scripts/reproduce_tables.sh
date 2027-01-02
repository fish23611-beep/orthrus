#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
python "$pub/scripts/evaluate.py"
python "$pub/scripts/check_ranks.py"
