#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper from data/input (no network access).
#   bash run_all.sh          full run, retrains all models (several hours on 2 cores; circuits are simulated in NumPy)
#   FAST=1 bash run_all.sh   keeps the committed model predictions and repeats everything else (a few minutes)
# TARGET=P25_pk bash run_all.sh repeats the study for the 25-41 MeV channel of EPHIN.
set -euo pipefail
cd "$(dirname "$0")/scripts"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore RQNN_CACHE=${RQNN_CACHE:-$PWD/../cache}
mkdir -p ../results/latex ../figures
$PY 00_target.py
$PY 01_xrs_features.py
$PY 02_prior_flare.py
if [ -z "${FAST:-}" ]; then
  $PY 03_peak_models.py
  $PY 04_same_input_models.py
  $PY 15_regression_vqc.py
fi
$PY 05_compare.py
$PY 06_sensitivity.py
$PY 07_truncated.py
$PY 08_same_inputs.py
$PY 09_shape.py
if [ -z "${FAST:-}" ]; then
  $PY 10_noise_models.py
  $PY 18_qnn_claims.py
fi
$PY 11_noise_analysis.py
$PY 16_physics.py
$PY 17_vqc_scores.py
$PY 19_claims_analysis.py
$PY 20_extrapolation.py
$PY 21_early_protons.py
$PY 22_goes_vs_ephin.py
$PY 23_text_numbers.py
$PY 24_p25_check.py
$PY 12_figures.py
$PY 13_macros_tables.py
$PY 14_esm.py
