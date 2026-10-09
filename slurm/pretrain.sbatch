#!/bin/bash
#SBATCH --job-name=ethsl_pre
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=12:00:00
#SBATCH --output=../logs/pre_%x_%j.log
# Encoder pretraining. Usage: sbatch --job-name=<tag> slurm/pretrain.sbatch <config.yaml> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/pretrain_pose.py --config "$1" "${@:2}"
