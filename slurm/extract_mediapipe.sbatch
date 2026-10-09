#!/bin/bash
#SBATCH --job-name=ethsl_mp
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=../logs/mp_%A_%a.log
# MediaPipe Holistic landmarks for all usable clips, 8 shards. Re-submitting only processes clips without output.
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
"${ETHSL_MP_PYTHON:?source slurm/site.sh first}" scripts/extract_mediapipe.py --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8
