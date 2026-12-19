#!/usr/bin/env bash
# Run the training/benchmark pipeline (resumable; waits for AC power, cooling and memory).
# Every stage's exit code and fresh artifact are checked in model_lab/pipeline.py; this script only starts it
# and returns its exit code. Usage: model_lab/train_chain.sh [pipeline options]
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-.venv-lab/bin/python}" -m model_lab pipeline "$@"
