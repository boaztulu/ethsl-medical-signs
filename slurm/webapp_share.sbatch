#!/bin/bash
#SBATCH --job-name=ethsl_share
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:15:00
#SBATCH --output=../logs/webapp_share_%j.log
# The web app behind a public link for a limited time (webapp/share.py). Usage: sbatch slurm/webapp_share.sbatch [minutes]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
# The link is written to logs/webapp_share_link.txt, which only you can read, and never to this
# log. Recordings are not served through a public link, only keypoint drawings.
# For more than 60 minutes, also ask for more time: sbatch --time=... slurm/webapp_share.sbatch <minutes>
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
exec "$PY" webapp/share.py --minutes "${1:-60}" --threads "$SLURM_CPUS_PER_TASK"
