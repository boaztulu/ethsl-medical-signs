#!/bin/bash
#SBATCH --job-name=autsl_std
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=24:00:00
#SBATCH --output=../logs/std_%x_%j.log
# AUTSL standard protocol. Usage: sbatch slurm/autsl_standard.sbatch <config.yaml> <seed> [--confirm]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/run_autsl_standard.py --config "$1" --seed "$2" "${@:3}"
