#!/bin/bash
#SBATCH --job-name=ethsl_webapp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=14-00:00:00
#SBATCH --output=../logs/webapp_%j.log
# The web app (webapp/server.py) as a job. Usage: sbatch slurm/webapp.sbatch [extra server arguments]
# Submit from the code folder after `source slurm/site.sh` (see slurm/site.example.sh), which
# supplies the SLURM account and the Python interpreters; nothing site-specific is in this file.
# The address to open, the SSH tunnel command and the access token are written to
# logs/webapp_address.txt, which only you can read; they are not written to the job log.
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
PY="${ETHSL_PYTHON:?source slurm/site.sh first}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
exec "$PY" webapp/server.py --host 0.0.0.0 --threads "$SLURM_CPUS_PER_TASK" "$@"
