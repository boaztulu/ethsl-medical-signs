#!/bin/bash
#SBATCH --job-name=ethsl_loso_arr
#SBATCH --cpus-per-task=8
#SBATCH --mem=24gb
#SBATCH --time=08:00:00
#SBATCH --output=../logs/loso_%x_%A_%a.log
# Nested leave-one-signer-out with one array task per held-out signer (--array=0-4).
# Usage: sbatch --job-name=<tag> --array=0-4 slurm/nested_loso_array.sbatch <config.yaml> <seed> <inner|confirm> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh).
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/run_nested_loso.py --config "$1" --seed "$2" --stage "$3" --outer "$SLURM_ARRAY_TASK_ID" "${@:4}"
