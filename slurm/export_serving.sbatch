#!/bin/bash
#SBATCH --job-name=ethsl_export
#SBATCH --cpus-per-task=6
#SBATCH --mem=24gb
#SBATCH --time=06:00:00
#SBATCH --output=../logs/export_%x_%j.log
# Re-train and save the fold models of a registered run. Usage: sbatch --job-name=<tag> slurm/export_serving.sbatch <config.yaml> <seed> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/export_serving.py --config "$1" --seed "$2" "${@:3}"
