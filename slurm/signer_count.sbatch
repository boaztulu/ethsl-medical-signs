#!/bin/bash
#SBATCH --job-name=ethsl_sc
#SBATCH --cpus-per-task=6
#SBATCH --mem=24gb
#SBATCH --time=08:00:00
#SBATCH --output=../logs/sc_%x_%j.log
# Signer-count test on the AUTSL simulation.
# Usage: sbatch --job-name=<tag> slurm/signer_count.sbatch <config.yaml> <seed> <signers> <subset> <clips per signer> <holdout>
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" scripts/run_signer_count.py --config "$1" --seed "$2" --signers "$3" --subset "$4" --clips-per-signer "$5" --holdout "$6"
