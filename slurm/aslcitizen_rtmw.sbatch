#!/bin/bash
#SBATCH --job-name=aslc_rtmw
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=12:00:00
#SBATCH --array=0-31
#SBATCH --output=../logs/aslc_rtmw_%A_%a.log
# RTMW keypoints for ASL Citizen's train and validation clips (pretraining data), every second
# frame. Its test signers are not processed.
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
P=$(cd .. && pwd)
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
"$PY" scripts/extract_rtmw.py --manifest "$P/external/aslcitizen/manifest.tsv" --video-root "$P/external/aslcitizen" \
  --out "$P/external/aslcitizen/features/rtmw" --splits train val --stride 2 \
  --shard "$SLURM_ARRAY_TASK_ID" --num-shards 32 --threads "$SLURM_CPUS_PER_TASK"
