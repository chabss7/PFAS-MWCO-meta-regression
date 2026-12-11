#!/usr/bin/env bash
# Step 14 (Section S4.3): RO membranes added to the analysis set and to model sets A and C.
# Refits the mixed models (steps 1 and 2) and the leave-one-study-out validation of the machine learning models (step 8)
# with PFAS_INCLUDE_RO=1. Outputs are written to results/ro_sensitivity/.
# Runtime on 2 CPU cores: mixed models 20 s; classical machine learning models about 1 h; TabPFN LOSO about 1.5 h
# (only if TABPFN_MODEL_PATH is set).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export PFAS_INCLUDE_RO=1
export PFAS_RESULTS=${PFAS_RESULTS_RO:-results/ro_sensitivity}
$PY scripts/01_prepare_data.py
$PY scripts/02_mixed_models_design.py
MODELS=ridge,rf,xgb,svr
if [ -n "${TABPFN_MODEL_PATH:-}" ]; then MODELS=$MODELS,tabpfn; fi
$PY scripts/08_ml_benchmark.py --models $MODELS --schemes loso
echo "RO sensitivity finished; results are in $PFAS_RESULTS"
