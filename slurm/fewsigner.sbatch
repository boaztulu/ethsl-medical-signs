#!/bin/bash
#SBATCH --job-name=ethsl_fs
#SBATCH --cpus-per-task=6
#SBATCH --mem=24gb
#SBATCH --time=08:00:00
#SBATCH --output=../logs/fs_%x_%j.log
# Few-signer simulation on AUTSL. Usage: sbatch --job-name=<tag> slurm/fewsigner.sbatch <config.yaml> <seed> <draw index> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/run_fewsigner.py --config "$1" --seed "$2" --draws "$3" "${@:4}"
