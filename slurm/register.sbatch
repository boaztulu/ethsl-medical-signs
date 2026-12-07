#!/bin/bash
#SBATCH --job-name=ethsl_register
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --output=../logs/register_%j.log
# Registration of several runs as a short job (it reads every clip's features to compute the run identities).
# Usage: sbatch slurm/register.sbatch --dataset-tag <tag> --stage <confirm|final> --note "<why>" configs/a.yaml ...
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
"$PY" scripts/register_many.py "$@"
