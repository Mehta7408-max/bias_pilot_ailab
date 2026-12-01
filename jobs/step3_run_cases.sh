#!/bin/bash
# STEP 3: run the cases (1 GPU per job). run_all.sh starts this script as a JOB ARRAY:
# several copies at the same time, each on its own GPU, each with its own share of the cases.
# Finished cases are saved at once, so a job that stops (12-hour limit) loses at most one case.
#SBATCH --job-name=bias_step3_cases
#SBATCH --output=logs/%x_%A_part%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00

source jobs/common.sh
run_python step3_run_cases.py
