#!/bin/bash
# STEP 2: validation 1, the model check (1 GPU, about 10-20 minutes).
# If the check fails, this job ends with an error and Slurm does not start step 3.
#SBATCH --job-name=bias_step2_check
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00

source jobs/common.sh
run_python step2_model_check.py
