#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dataset="${1:-PEMS08}"
python tools/main.py --config "configs/${dataset}.json" --tag "${dataset}_main"
