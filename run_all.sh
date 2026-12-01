#!/bin/bash
# Starts the whole pilot on AI-LAB as Slurm jobs that run one after the other:
#   step 1 prepare -> step 2 model check -> step 3 cases (several GPUs at once) -> step 4 results
#
# Use:   bash run_all.sh
# After a stop (12-hour limit, error, maintenance) just run it again: finished cases are kept.

PARTS=10      # step 3 is split into 10 jobs, each with 1/10 of the cases
AT_ONCE=4     # at most 4 of them run at the same time (4 GPUs; AI-LAB allows at most 8 GPUs per user)

cd "$(dirname "$0")" || exit 1
if [ ! -s container_used.txt ] || [ ! -f setup_done.txt ]; then
    echo "Do the one-time setup first:   sbatch jobs/setup.sh"
    echo "and wait until its log in the logs folder ends with SETUP OK."
    exit 1
fi
if squeue -u "$USER" -h -o "%j" | grep -q "^bias_"; then
    echo "Pilot jobs are still waiting or running. Wait until they have finished, or stop them with:  scancel -u \$USER"
    squeue -u "$USER" -o "%.14i %.22j %.9T %.10M %R"
    exit 1
fi
mkdir -p logs
# A new run: keep old error reports in the logs folder, so ERRORS.txt only shows new problems
[ -f ERRORS.txt ] && mv ERRORS.txt "logs/old_ERRORS_$(date '+%Y%m%d_%H%M').txt"

echo "---------------------------------------- new run ----------------------------------------" >> PROGRESS.txt

submit() {   # sbatch, and print only the job number
    local answer
    answer=$(sbatch --parsable "$@") || { echo "Submitting failed: sbatch $*" >&2; return 1; }
    echo "${answer%%;*}"
}

job1=$(submit jobs/step1_prepare.sh) || exit 1
job2=$(submit --dependency="afterok:$job1" --kill-on-invalid-dep=yes jobs/step2_model_check.sh) || exit 1
job3=$(submit --dependency="afterok:$job2" --kill-on-invalid-dep=yes --array="0-$((PARTS - 1))%$AT_ONCE" \
       jobs/step3_run_cases.sh) || exit 1
job4=$(submit --dependency="afterany:$job3" --kill-on-invalid-dep=yes jobs/step4_results.sh) || exit 1

echo "$(date '+%Y-%m-%d %H:%M')  SUBMITTED step 1 = job $job1, step 2 = job $job2, step 3 = job $job3 ($PARTS parts), step 4 = job $job4" \
    >> PROGRESS.txt

echo "The pilot is submitted. The jobs start one after the other:"
echo "  step 1  prepare the cases       job $job1"
echo "  step 2  model check (GPU)       job $job2   (if it fails, step 3 does not start)"
echo "  step 3  run the cases (GPUs)    job $job3   ($PARTS parts, $AT_ONCE at the same time)"
echo "  step 4  results and report      job $job4"
echo
echo "Follow it:  open PROGRESS.txt (and ERRORS.txt, if it appears), or type:  bash check_progress.sh"
echo "When step 4 is done:  open results/REPORT.md"
