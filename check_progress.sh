#!/bin/bash
# Shows how far the pilot is.   Use:   bash check_progress.sh
# (You can also just open PROGRESS.txt and ERRORS.txt in VS Code: they update themselves.)
cd "$(dirname "$0")" || exit 1

echo "== Your pilot jobs (PENDING = waiting for a free GPU, RUNNING = working) =="
jobs=$(squeue -u "$USER" -h -o "%.16i %.22j %.9T %.10M  %R" | grep "bias_")
if [ -z "$jobs" ]; then
    echo "   none: everything has finished, or nothing was started"
else
    printf "%16s %22s %9s %10s  %s\n" JOBID NAME STATE TIME "REASON/NODE"
    echo "$jobs"
fi

echo; echo "== Cases finished =="
found=0
for file in results/*/cases.json; do
    [ -f "$file" ] || continue
    found=1
    folder=$(dirname "$file")
    total=$(grep -o '"case_id": "[^"]*"' "$file" | grep -vc validation)
    finished=$(find "$folder/cases_done" -name "*.json" 2>/dev/null | wc -l)
    echo "   $(basename "$folder"): $finished of $total"
done
[ "$found" = 0 ] && echo "   the cases are not built yet (step 1)"

if [ -f results/model_check.csv ]; then
    echo; echo "== Validation 1: model check =="
    awk -F, 'NR > 1 { printf "   %-34s %3d questions  %4.0f%% correct  %s\n", $1, $2, 100 * $3, ($4 == "True" ? "PASSED" : "FAILED") }' results/model_check.csv
fi

if [ -f PROGRESS.txt ]; then
    echo; echo "== Latest progress (the whole history is in PROGRESS.txt) =="
    tail -n 10 PROGRESS.txt
fi

echo; echo "== Errors =="
if [ -f ERRORS.txt ]; then
    echo "   $(grep -c '^=====' ERRORS.txt) problem(s) - open ERRORS.txt. The latest one:"
    grep -A 3 '^=====' ERRORS.txt | tail -n 3 | sed 's/^/   /'
else
    echo "   none"
fi
[ -f results/REPORT.md ] && echo && echo "The report is ready: results/REPORT.md"
exit 0
