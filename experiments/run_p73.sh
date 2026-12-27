#!/usr/bin/env bash
# Step 7.3: every stage in the order of configs/p73_plan.md. Each stage caches its results
# under experiments/cache/p73/, so the script can be rerun after an interruption.
# The per-kappa stages (discretization check, study, actual) are single-threaded, so they run
# as one pipeline per kappa in parallel; the plan's 5-6 hours assume 4 cores.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOGDIR=${P73_LOGDIR:-cache/p73}
mkdir -p "$LOGDIR"
KAPPAS=$(../.venv/bin/python -c \
  "import p73_assemble as S; print(' '.join(f'{k:g}' for k in S.CFG['kappas']))")
$PY p73_assemble.py --workers "${WORKERS:-1}"
pids=()
for kappa in $KAPPAS; do
  ( $PY p73_disc.py --kappa "$kappa" && $PY p73_study.py --part all --kappa "$kappa" \
    && $PY p73_actual.py --part all --kappa "$kappa" ) > "$LOGDIR/run_k$kappa.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do
  wait "$pid"          # with set -e, a failed pipeline stops the script here
done
$PY p73_disc.py        # every kappa is cached by now: prints the three summaries
$PY p73_mf.py --part all
$PY p73_report.py
