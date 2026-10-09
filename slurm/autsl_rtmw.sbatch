#!/bin/bash
#SBATCH --job-name=autsl_rtmw
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=10:00:00
#SBATCH --array=0-15
#SBATCH --output=../logs/autsl_rtmw_%A_%a.log
# RTMW keypoints for the AUTSL few-signer simulation: the 100 simulation classes,
# official train and validation signers only (the official test signers stay untouched).
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
P=$(cd .. && pwd)
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
"$PY" scripts/extract_rtmw.py --manifest "$P/external/autsl/manifest.tsv" --video-root "$P/external/autsl" \
  --out "$P/external/autsl/features/rtmw" \
  --classes-file "$P/external/autsl/fewsigner_classes.txt" --splits train val \
  --shard "$SLURM_ARRAY_TASK_ID" --num-shards 16 --threads "$SLURM_CPUS_PER_TASK"
