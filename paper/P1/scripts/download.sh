#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
folder=${1:-"$PWD/.downloads"}
mkdir -p "$folder"
cd "$folder"
gh release download causalite-v2.3 --repo fish23611-beep/orthrus --skip-existing
sha256sum -c "$pub/data/RELEASE_SHA256SUMS"
for ds in THEIA_E5 CADETS_E5 CLEARSCOPE_E5; do cat "$ds".tar.?? > "$ds.tar"; done
cat detection_ranks.parquet.?? > detection_ranks.parquet
sha256sum -c "$pub/data/SCORE_SHA256SUMS"
python "$pub/scripts/check_ranks.py" "$PWD/detection_ranks.parquet"
