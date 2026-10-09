#!/bin/bash
#SBATCH --job-name=ethsl_loso
#SBATCH --cpus-per-task=8
#SBATCH --mem=24gb
#SBATCH --time=06:00:00
#SBATCH --output=../logs/loso_%x_%j.log
# Nested leave-one-signer-out. Usage: sbatch --job-name=<tag> slurm/nested_loso.sbatch <config.yaml> <seed> <inner|confirm> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/run_nested_loso.py --config "$1" --seed "$2" --stage "$3" "${@:4}"
