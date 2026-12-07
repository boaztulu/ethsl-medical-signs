#!/bin/bash
#SBATCH --job-name=ethsl_rand_gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=../logs/rand_%x_%j.log
# Random split (signers mixed), seeds 0-4 in turn, on one GPU.
# Usage: sbatch --partition=<gpu partitions> slurm/random_split_gpu.sbatch <config.yaml> [extra args]
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
for seed in 0 1 2 3 4; do
  "$PY" scripts/run_random_split.py --config "$1" --seed $seed "${@:2}"
done
