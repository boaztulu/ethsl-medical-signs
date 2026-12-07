#!/bin/bash
#SBATCH --job-name=ethsl_shortcuts
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=00:30:00
#SBATCH --output=../logs/shortcuts_%j.log
# Recording-property baselines (scripts/shortcut_baselines.py) as a short job.
# Usage: sbatch slurm/shortcuts.sbatch [--save ../runs/shortcut_baselines_r1.npz]
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/shortcut_baselines.py "$@"
