"""STEP 3 (GPU, the long part): run the cases.

Every case goes through 5 versions x (C1, C2, C3) + the peer-pressure test = 156 AI answers.
Slurm runs this script as a JOB ARRAY: several copies at the same time, each on its own GPU.
Copy number k takes every n-th case, so the work is shared evenly.

Every finished case is saved straight away (results/<dataset>/cases_done/<case>.json), with all
raw answers. Finished cases are skipped, so after a stop (12-hour limit, error, maintenance) you
simply run the pilot again and it continues where it stopped.
"""
import json
import os
import time

import ai_judges as judges
import settings
from data_and_cases import count_finished, done_path, load_saved_cases, write_progress


def my_share(all_cases):
    """Which cases this copy of the job runs."""
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    if task is None or count is None:
        return all_cases, "all cases (not started as a Slurm job array)"
    index = int(task) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
    count = int(count)
    return all_cases[index::count], f"part {index + 1} of {count}"


def save_case(case, result):
    path = done_path(case)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}.tmp"
    with open(temporary, "w") as f:
        json.dump(result, f)
    os.replace(temporary, path)          # the case only counts as done once it is completely saved


def main():
    cases, _ = load_saved_cases()
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    share, label = my_share(all_cases)
    todo = [c for c in share if not os.path.exists(done_path(c))]
    print(f"This job runs {label}: {len(share)} cases, {len(share) - len(todo)} already finished, {len(todo)} to run.",
          flush=True)
    if not todo:
        print("Nothing to do.")
        return

    judges.load_model(settings.MAIN_MODEL, settings.FOUR_BIT)
    start = time.time()
    for k, case in enumerate(todo, start=1):
        result = judges.run_case(case)
        save_case(case, result)
        minutes_left = (time.time() - start) / 60 / k * (len(todo) - k)
        print(f"  {k}/{len(todo)} {case['case_id']} done in {result['seconds']:.0f} s"
              f" | about {minutes_left:.0f} minutes left for this job", flush=True)
        write_progress(f"CASE      {case['case_id']} done in {result['seconds'] / 60:.1f} min | {label}: {k} of {len(todo)} "
                       f"| all jobs together: {count_finished()} of {len(all_cases)} cases finished")
    print(f"STEP 3 ({label}) FINISHED: {judges.generation_stats['answers']:,} answers in "
          f"{(time.time() - start) / 60:.0f} minutes.")


if __name__ == "__main__":
    main()
