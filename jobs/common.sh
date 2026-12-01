#!/bin/bash
# Shared settings for every Slurm job of the pilot. Every job script loads this file.
# You normally do not need to change anything here.

# The project folder = the folder where you typed "bash run_all.sh" (Slurm starts every job there)
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR" || exit 1

# ---- Progress and errors -------------------------------------------------------------
# Every job writes a line in PROGRESS.txt when it starts and when it ends.
# If a job fails or is stopped, it also writes what happened, and the end of its log, in ERRORS.txt.
case "$SLURM_JOB_NAME" in
    bias_setup)         STEP_NAME="setup" ;;
    bias_step1_prepare) STEP_NAME="step 1 (prepare the cases)" ;;
    bias_step2_check)   STEP_NAME="step 2 (model check)" ;;
    bias_step3_cases)   STEP_NAME="step 3 (run the cases) part $((SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-0} + 1)) of $SLURM_ARRAY_TASK_COUNT" ;;
    bias_step4_results) STEP_NAME="step 4 (results and report)" ;;
    *)                  STEP_NAME="${SLURM_JOB_NAME:-job}" ;;
esac
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    LOG_FILE="logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_part${SLURM_ARRAY_TASK_ID}.out"
else
    LOG_FILE="logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
fi

progress() {   # progress "text"  ->  one dated line in PROGRESS.txt (several jobs may write at the same time)
    { flock -w 10 9 2>/dev/null; echo "$(date '+%Y-%m-%d %H:%M')  $*" >&9; } 9>>"$PROJECT_DIR/PROGRESS.txt"
}

report_error() {   # report_error "what happened" "what to do"  ->  a block in ERRORS.txt
    {
        flock -w 10 9 2>/dev/null
        {
            echo "=================================================================================="
            echo "$(date '+%Y-%m-%d %H:%M')  $STEP_NAME: $1"
            echo "Job $SLURM_JOB_ID on $(hostname). Full log: $LOG_FILE"
            echo "What to do: $2"
            echo "---------------------------- the last 40 lines of the log ----------------------------"
            [ -f "$LOG_FILE" ] && tail -n 40 "$LOG_FILE"
            echo
        } >&9
    } 9>>"$PROJECT_DIR/ERRORS.txt"
}

job_end() {   # runs automatically when the job ends, however it ends
    local code=$?
    if [ "$code" -eq 0 ]; then
        progress "FINISHED  $STEP_NAME"
    elif [ "$code" -eq 143 ] || [ "$code" -eq 137 ]; then
        progress "STOPPED   $STEP_NAME (time limit reached, or cancelled) -> see ERRORS.txt"
        report_error "STOPPED before the end (time limit reached, or the job was cancelled)" \
            "run it again; finished work is kept ('bash run_all.sh', or 'sbatch jobs/setup.sh' for the setup)."
    else
        progress "FAILED    $STEP_NAME (exit code $code) -> see ERRORS.txt"
        report_error "FAILED (exit code $code)" \
            "read the log lines below, fix the cause, then run it again (finished work is kept). Not sure? Send this file to Claude."
    fi
}
trap 'exit 143' TERM            # Slurm sends TERM at the time limit: still write the report
trap job_end EXIT
progress "STARTED   $STEP_NAME - job $SLURM_JOB_ID on node $(hostname)"

# The container: a ready-made "software box" with Python, PyTorch and the GPU drivers.
# The setup job picks the newest PyTorch container on AI-LAB and writes its path in container_used.txt.
if [ -f "$PROJECT_DIR/container_used.txt" ]; then
    CONTAINER=$(cat "$PROJECT_DIR/container_used.txt")
else
    CONTAINER=$(ls /ceph/container/pytorch/pytorch_*.sif 2>/dev/null | sort -V | tail -n 1)
fi
if [ -z "$CONTAINER" ] || [ ! -f "$CONTAINER" ]; then
    echo "ERROR: no PyTorch container found (looked in /ceph/container/pytorch/)."
    echo "Run 'ls /ceph/container/pytorch/' and write the full path of one .sif file in container_used.txt"
    exit 1
fi

# Extra Python packages (transformers etc.) are installed once into this folder by the setup job
export PYTHONUSERBASE="$PROJECT_DIR/python_packages"
unset PYTHONNOUSERSITE
export PIP_BREAK_SYSTEM_PACKAGES=1
# The AI model is downloaded once (about 15 GB) into this folder and then reused by every job
export HF_HOME="$PROJECT_DIR/model_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1                       # write the log straight away, not at the end

# A project folder outside your home folder (for example in /ceph/project) must be made visible in the container
BIND=""
case "$PROJECT_DIR" in
    "$HOME"/*) ;;
    *) BIND="--bind $PROJECT_DIR" ;;
esac

# run_python script.py  ->  runs a Python script inside the container, with the GPU visible
run_python() {
    # shellcheck disable=SC2016,SC2086
    singularity exec --nv $BIND "$CONTAINER" bash -c \
        'export PYTHONPATH="$(python3 -c "import site; print(site.getusersitepackages())")${PYTHONPATH:+:$PYTHONPATH}"; exec python3 -u "$@"' \
        run_python "$@"
}

echo "Job $SLURM_JOB_ID${SLURM_ARRAY_TASK_ID:+ (array task $SLURM_ARRAY_TASK_ID)} on $(hostname), started $(date '+%Y-%m-%d %H:%M')"
echo "Project folder: $PROJECT_DIR"
echo "Container: $CONTAINER"
