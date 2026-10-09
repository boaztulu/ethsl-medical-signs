#!/bin/bash
#SBATCH --job-name=ethsl_rand
#SBATCH --cpus-per-task=8
#SBATCH --mem=24gb
#SBATCH --time=02:00:00
#SBATCH --output=../logs/rand_%x_%j.log
# Random split (signers mixed), seeds 0-4 in turn. Usage: sbatch slurm/random_split.sbatch <config.yaml> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
for seed in 0 1 2 3 4; do
  "$PY" scripts/run_random_split.py --config "$1" --seed $seed "${@:2}"
done
