#!/usr/bin/env bash
set -uo pipefail
stage=$1
result=$2
evidence=$3
suite=$4
workers=$5
cd "$stage" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$stage/src"
third_party/.venv_autobio/bin/python -u scripts/run_diagnostic_agentic_bench.py     --suite "$suite" --out-dir "$result/$suite" --workers "$workers"     --base-url http://100.64.0.64:8001/v1     --reference-dir "$evidence/overlapping_residual"     --hybrid-dir "$evidence/qwen38_guardrailed_hybrid_v1_20261123"     --unguarded-dir "$evidence/qwen38_matched_v1_20261123"
code=$?
printf '%s\n' "$code" > "$result/$suite.exit"
exit "$code"
