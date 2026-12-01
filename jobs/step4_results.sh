#!/bin/bash
# STEP 4: collect all finished cases, validation 2 and 3, and write results/REPORT.md (no GPU, a few minutes)
#SBATCH --job-name=bias_step4_results
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source jobs/common.sh
run_python step4_results.py
