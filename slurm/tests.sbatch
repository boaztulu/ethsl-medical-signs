#!/bin/bash
#SBATCH --job-name=ethsl_tests
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=00:30:00
#SBATCH --output=../logs/tests_%j.log
# The test suite as a short job (it trains small models for a few steps).
# Usage: sbatch slurm/tests.sbatch [pytest arguments]
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" -m pytest -q tests "$@"
