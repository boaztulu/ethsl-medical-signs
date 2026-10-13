#!/bin/bash
#SBATCH --job-name=ethsl_figs
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --time=02:00:00
#SBATCH --output=../logs/figs_%j.log
# Figures and numbers of the paper from stored results. Usage: sbatch slurm/paper_figures.sbatch <folder for the figures> [extra arguments]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/make_paper_figures.py --out "$1" "${@:2}"
