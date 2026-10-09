#!/bin/bash
#SBATCH --job-name=ethsl_dino
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=12:00:00
#SBATCH --output=../logs/dino_%x_%A_%a.log
# DINOv2 features of hand and face crops, on CPU. The model must already be in the Hugging Face cache
# (scripts/extract_crops_dino.py --download-only).
# Usage: sbatch --array=0-7 --job-name=dino_ethsl slurm/crops_dino.sbatch ethsl 8
#        sbatch --array=0-15 --job-name=dino_autsl slurm/crops_dino.sbatch autsl 16
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
cd "$SLURM_SUBMIT_DIR"
P=$(cd .. && pwd)
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export HF_HUB_OFFLINE=1
if [ "$1" = ethsl ]; then
  "$PY" scripts/extract_crops_dino.py --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$2" --threads "$SLURM_CPUS_PER_TASK"
else
  "$PY" scripts/extract_crops_dino.py --manifest "$P/external/autsl/manifest.tsv" --video-root "$P/external/autsl" \
    --keypoints "$P/external/autsl/features/rtmw" --out "$P/external/autsl/features/dino_s" \
    --classes-file "$P/external/autsl/fewsigner_classes.txt" --splits train val \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$2" --threads "$SLURM_CPUS_PER_TASK"
fi
