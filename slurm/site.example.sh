# Site settings for the SLURM job scripts. Copy to slurm/site.sh (which is not tracked),
# fill in, and `source slurm/site.sh` from the code folder before submitting jobs.
export SBATCH_ACCOUNT=my_account          # SLURM account to charge
export SBATCH_QOS=my_qos                  # SLURM quality of service
export ETHSL_ENVS="$HOME/.conda/envs"     # where env/create_envs.sh builds the two environments
export ETHSL_PYTHON="$ETHSL_ENVS/ethsl/bin/python"         # training, evaluation, RTMW and DINOv2 extraction
export ETHSL_MP_PYTHON="$ETHSL_ENVS/ethsl-mp/bin/python"   # MediaPipe landmark extraction
export ETHSL_LOGIN_HOST=login.example.org                 # shown in the SSH tunnel command the web app prints
