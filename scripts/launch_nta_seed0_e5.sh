#!/usr/bin/env bash
set -euo pipefail
bash "$(dirname -- "$0")/launch_nta_seed0.sh" "$1" THEIA_E5 "$2"
