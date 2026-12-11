#!/usr/bin/env bash
# Run all analysis steps in order and compare the results with the reported values.
# Run from the package root: bash run_all.sh
# Environment variables (optional):
#   PFAS_DB            path of PFAS_membrane_rejection_DB.xlsx (default data/PFAS_membrane_rejection_DB.xlsx)
#   TOMSOVIC_SI        path of es6c02287_si_002.xlsx (supporting dataset of Tomsovic et al. 2026) for the comparison in
#                      step 13 (default data/es6c02287_si_002.xlsx if present; otherwise that comparison is skipped)
#   TABPFN_MODEL_PATH  path of the TabPFN v3.5 checkpoint; if unset, TabPFN is skipped
#   SKIP_TABPFN_LOSO=1 run TabPFN only for the random 80:20 and study-grouped 5-fold splits (LOSO takes about 1.5 h on 2 CPU cores)
#   JOBS               parallel processes for the bootstrap steps 3 and 6 (default 1; results do not depend on it)
#   SKIP_BAYES=1       skip the Bayesian hierarchical model in step 5
#   SKIP_RO=1          skip step 14 (RO membranes added; about 1 h, plus 1.5 h with TabPFN)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
JOBS=${JOBS:-1}
if [ -z "${TOMSOVIC_SI:-}" ] && [ -f data/es6c02287_si_002.xlsx ]; then export TOMSOVIC_SI=data/es6c02287_si_002.xlsx; fi

$PY scripts/01_prepare_data.py
$PY scripts/02_mixed_models_design.py
$PY scripts/03_bootstrap_ci.py --jobs "$JOBS"
$PY scripts/04_loso_refits.py
if [ "${SKIP_BAYES:-0}" = "1" ]; then $PY scripts/05_robustness.py --skip-bayes; else $PY scripts/05_robustness.py; fi
$PY scripts/06_modelA_diagnostics.py --jobs "$JOBS"
$PY scripts/07_within_membrane_effects.py

ML_MODELS=ridge,rf,xgb,svr
$PY scripts/08_ml_benchmark.py --models $ML_MODELS
if [ -n "${TABPFN_MODEL_PATH:-}" ]; then
  ML_MODELS=$ML_MODELS,tabpfn
  if [ "${SKIP_TABPFN_LOSO:-0}" = "1" ]; then
    $PY scripts/08_ml_benchmark.py --models tabpfn --skip-tabpfn-loso
  else
    $PY scripts/08_ml_benchmark.py --models tabpfn
  fi
else
  echo "TABPFN_MODEL_PATH not set: TabPFN skipped"
fi
$PY scripts/08_ml_benchmark.py --same-records --same-records-models ridge,rf,xgb,svr
$PY scripts/09_ml_agreement.py --models $ML_MODELS
$PY scripts/10_summary_tables.py
$PY scripts/11_parity_interpretation.py
$PY scripts/12_additional_sensitivity.py
$PY scripts/13_descriptive_statistics.py
if [ "${SKIP_RO:-0}" != "1" ]; then bash scripts/14_ro_sensitivity.sh; fi
$PY scripts/16_design_targets.py
$PY scripts/17_validation_subgroups.py
$PY scripts/18_feed_matrix_permeance.py
# Step 15 runs last because it checks the outputs of all other steps.
$PY scripts/15_check_reported_values.py || echo "Some reported values were not reproduced: see results/check_reported_values.csv"
echo "All steps finished; results are in results/"
