#!/bin/bash
# STEP 1: data -> evidence -> decision cases (no GPU, a few minutes)
#SBATCH --job-name=bias_step1_prepare
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

source jobs/common.sh
run_python step1_prepare.py
