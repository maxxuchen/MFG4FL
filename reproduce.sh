#!/usr/bin/env bash
# One-command pipeline: setup → benchmarks → figures.
# Usage:
#   bash reproduce.sh             # full run, all five experiments
#   QUICK=1 bash reproduce.sh     # smoke test (fewer rounds, fewer clients)
#
# Reads/writes:
#   .venv/                        Python 3.12 virtualenv (created if missing)
#   results/*.png                 Per-experiment figures
#   results/full_benchmark.csv    Single source of truth for paper numbers

set -euo pipefail
cd "$(dirname "$0")"

PY_BIN="${PY_BIN:-python3.12}"
VENV_DIR=".venv"
PIP_INDEX="https://download.pytorch.org/whl/cpu"

# ---------------------------------------------------------------- setup
echo "==> Step 1: Python venv"
if [ ! -x "$VENV_DIR/bin/python3" ]; then
  command -v "$PY_BIN" >/dev/null \
    || { echo "ERROR: $PY_BIN not on PATH (set PY_BIN to your interpreter)"; exit 1; }
  "$PY_BIN" -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python3"
"$PY" -m pip install -q --upgrade pip

echo "==> Step 2: dependencies"
# torch + torchvision come from the PyTorch CPU wheel index;
# matplotlib falls back to PyPI.
"$PY" -m pip install -q --index-url "$PIP_INDEX" torch torchvision
"$PY" -m pip install -q --index-url https://pypi.org/simple matplotlib numpy

# ---------------------------------------------------------------- runs
if [ "${QUICK:-0}" = "1" ]; then
  ROUNDS_SMALL=5
  ROUNDS_MED=8
  ROUNDS_BIG=8
  CLIENTS=5
  D_LOG=10
else
  ROUNDS_SMALL=10
  ROUNDS_MED=15
  ROUNDS_BIG=20
  CLIENTS=8
  D_LOG=20
fi

rm -f results/full_benchmark.csv

echo "==> Step 3a: Quadratic (exp1)"
"$PY" run.py --exp 1 --num_rounds "$ROUNDS_SMALL" --num_clients 5 --d 5

echo "==> Step 3b: Logistic regression (exp2)"
"$PY" run.py --exp 2 --num_rounds "$ROUNDS_MED" --num_clients "$CLIENTS" --d "$D_LOG"

echo "==> Step 3c: MNIST (exp3)"
"$PY" run.py --exp 3 --num_rounds "$ROUNDS_BIG" --num_clients 10

echo "==> Step 3d: MFNE structure (exp4)"
"$PY" run.py --exp 4 --num_clients "$CLIENTS"

echo "==> Step 3e: privacy-utility frontier (exp5)"
"$PY" run.py --exp 5 --num_clients "$CLIENTS" --num_rounds "$ROUNDS_MED" --d 10

echo
echo "Done."
echo "  Figures: $(pwd)/results/"
echo "  CSV:     $(pwd)/results/full_benchmark.csv"
