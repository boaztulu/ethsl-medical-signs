#!/bin/bash
#SBATCH --job-name=ethsl_rtmw
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=../logs/rtmw_%A_%a.log
# RTMW whole-body keypoints for all usable clips, 8 shards, on CPU. The model files must already be in ~/.cache/rtmlib
# (run scripts/extract_rtmw.py --download-only on a node with internet).
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
"$PY" scripts/extract_rtmw.py --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8 --threads "$SLURM_CPUS_PER_TASK"
