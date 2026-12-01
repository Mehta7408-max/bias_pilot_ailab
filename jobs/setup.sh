#!/bin/bash
# ONE-TIME SETUP (about 15-30 minutes). Submit it with:   sbatch jobs/setup.sh
#   1. picks the newest PyTorch container on AI-LAB,
#   2. installs the extra Python packages into the folder python_packages,
#   3. checks that the GPU works,
#   4. downloads the AI model (about 15 GB) into the folder model_cache.
# The log ends with "SETUP OK" when everything worked.
#SBATCH --job-name=bias_setup
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR" || exit 1

# A new attempt: keep old error reports in the logs folder, so ERRORS.txt only shows new problems
mkdir -p logs
[ -f ERRORS.txt ] && mv ERRORS.txt "logs/old_ERRORS_$(date '+%Y%m%d_%H%M').txt"

# 1. The newest PyTorch container (keep using the same one afterwards)
if [ ! -f container_used.txt ]; then
    ls /ceph/container/pytorch/pytorch_*.sif 2>/dev/null | sort -V | tail -n 1 > container_used.txt
fi
source jobs/common.sh

# pip needs a temporary folder with enough space
if [ -d /scratch ]; then
    export TMPDIR="/scratch/${USER//@/_}_pip_$SLURM_JOB_ID"
    mkdir -p "$TMPDIR"
fi

# 2. Install the packages (a few minutes). torch and numpy are pinned to the container's own versions,
#    so pip never replaces the GPU version of PyTorch that comes with the container.
echo; echo "== Installing Python packages into $PYTHONUSERBASE (a few minutes) =="
# shellcheck disable=SC2016,SC2086
singularity exec --nv $BIND "$CONTAINER" bash -c '
    python3 -c "from importlib.metadata import version; print(\"torch==\" + version(\"torch\")); print(\"numpy==\" + version(\"numpy\"))" > constraints.txt
    echo "Kept from the container:"; cat constraints.txt
    python3 -m pip install --user --no-cache-dir --quiet --no-warn-script-location -c constraints.txt -r requirements.txt
' || { echo "ERROR: installing the packages failed (see above)."; exit 1; }

# 3 + 4. Check every package and the GPU, and download the AI model
echo; echo "== Checking the setup and downloading the AI model =="
run_python check_setup.py || { echo "ERROR: the setup check failed (see above)."; exit 1; }

[ -n "$TMPDIR" ] && rm -rf "$TMPDIR"
date '+%Y-%m-%d %H:%M' > setup_done.txt
progress "SETUP OK  now start the pilot with:  bash run_all.sh"
echo; echo "SETUP OK. Now start the pilot with:   bash run_all.sh"
