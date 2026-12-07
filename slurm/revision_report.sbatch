#!/bin/bash
#SBATCH --job-name=ethsl_report
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=00:45:00
#SBATCH --output=../logs/report_%j.log
# Revision report and figures from stored predictions.
# Usage: sbatch slurm/revision_report.sbatch <output folder> <numbers.json of the submitted analysis>
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/revision_report.py --out "$1"
"$PY" scripts/make_revision_figures.py --out "$1/figures" --numbers "$1/revision_numbers.json" --submitted "$2"
