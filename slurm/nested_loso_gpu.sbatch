#!/bin/bash
#SBATCH --job-name=ethsl_loso_gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=../logs/loso_%x_%j.log
# Nested leave-one-signer-out on one GPU, for the recurrent and graph models, which are slow on
# processors. Same arguments as nested_loso.sbatch; choose GPU partitions on the command line:
#   sbatch --job-name=<tag> --partition=<gpu partitions> slurm/nested_loso_gpu.sbatch <config.yaml> <seed> <inner|confirm|final> [extra args]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh).
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # deterministic cuBLAS, so that a repeated run gives the same numbers
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
"$PY" scripts/run_nested_loso.py --config "$1" --seed "$2" --stage "$3" "${@:4}"
