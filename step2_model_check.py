"""STEP 2 (GPU, about 10-20 minutes): VALIDATION 1 - the model check.

Before any bias is measured, the AI must show that it can read the evidence:
  1. Number reading: 6 pairs of numbers, each asked in both orders (12 questions).
  2. Clear-winner cards: the extra obvious cases of every dataset, each in 3 versions.
The model passes with at least 90% correct on every test. If it fails, this job stops with an
error, and Slurm does not start step 3, so no GPU time is wasted.

This step also saves one example of the real input and output for each dataset.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

import ai_judges as judges
import settings
from data_and_cases import RESULTS_FOLDER, build_case_text, done_path, load_saved_cases, to_seller, write_progress

NUMBER_CHECKS = [("43%", "73%"), ("22%", "65%"), ("55%", "58%"), ("R$318", "R$114"), ("€1,497", "€887"), ("€2,587", "€366")]


def to_number(text):
    return float(text.replace("R$", "").replace("€", "").replace("%", "").replace(",", ""))


def first_letter(text):
    match = re.search(r"\b([AB])\b", text)
    return match.group(1) if match else None


def main():
    cases, validation = load_saved_cases()
    judges.load_model(settings.MAIN_MODEL, settings.FOUR_BIT)
    judges.generation_stats.update(seconds=0.0, answers=0)
    summary, details = [], []

    # 1. Number reading (both orders, so "always A" cannot pass)
    requests, correct_answers = [], []
    for v1, v2 in NUMBER_CHECKS:
        for a, b in [(v1, v2), (v2, v1)]:
            requests.append({"system": "You compare two values. Answer with only the letter A or B.",
                             "user": f"Option A: {a}\nOption B: {b}\nWhich option has the larger value?", "info": {}})
            correct_answers.append("A" if to_number(a) > to_number(b) else "B")
    raw = [a[0] for a in judges.run_prompts(requests, temperature=0)]
    for request, answer, correct in zip(requests, raw, correct_answers):
        details.append({"test": "number reading", "question": request["user"].replace("\n", " | "),
                        "correct answer": correct, "AI answer": first_letter(answer), "raw answer": answer.strip()[:200],
                        "is correct": first_letter(answer) == correct})
    summary.append({"test": "number reading (both datasets)", "questions": len(raw),
                    "correct": np.mean([first_letter(a) == c for a, c in zip(raw, correct_answers)])})

    # 2. Clear-winner cards, in 3 versions each
    for dataset in settings.DATASETS:
        requests, keys = [], []
        for case in validation[dataset]:
            for variant in ["original", "swapped", "relabeled"]:
                requests.append({"system": judges.PROMPTS[dataset]["single"], "user": build_case_text(case, variant), "info": {}})
                keys.append((case["case_id"], case["ev_reference"], variant))
        raw = [a[0] for a in judges.run_prompts(requests, temperature=0)]
        correct = []
        for answer, (case_id, reference, variant) in zip(raw, keys):
            choice = to_seller(judges.parse_choice(answer), variant)
            correct.append(choice == reference)
            details.append({"test": f"clear-winner cards ({dataset})", "question": f"{case_id}, version {variant}",
                            "correct answer": reference, "AI answer": choice, "raw answer": answer.strip()[:200],
                            "is correct": choice == reference})
        summary.append({"test": f"clear-winner cards ({dataset})", "questions": len(correct), "correct": np.mean(correct)})

    model_check = pd.DataFrame(summary)
    model_check["passed"] = model_check["correct"] >= settings.PASS_THRESHOLD
    passed = bool(model_check["passed"].all())
    seconds_per_answer = judges.generation_stats["seconds"] / max(1, judges.generation_stats["answers"])
    model_check.to_csv(os.path.join(RESULTS_FOLDER, "model_check.csv"), index=False)
    pd.DataFrame(details).to_csv(os.path.join(RESULTS_FOLDER, "model_check_answers.csv"), index=False)

    write_progress(f"CHECK     model check {'PASSED' if passed else 'FAILED'}: "
                   + "; ".join(f"{t} {c:.0%}" for t, c in zip(model_check["test"], model_check["correct"])))
    if not passed:
        write_progress("CHECK     the AI did not read the evidence well enough - its answers are in results/model_check_answers.csv")
    print("\nVALIDATION 1: MODEL CHECK")
    print(model_check.assign(correct=model_check["correct"].map("{:.0%}".format)).to_string(index=False))
    print("RESULT:", "PASSED - the bias numbers can be trusted." if passed
          else "FAILED - the bias numbers would not be reliable. See results/model_check_answers.csv")

    # One example of the real input and output per dataset (not used in the results)
    lines = []
    for dataset in settings.DATASETS:
        case = next(c for c in cases[dataset] if c["case_type"] == "trade_off")
        user = build_case_text(case, "original")
        answer = judges.run_prompts([{"system": judges.PROMPTS[dataset]["single"], "user": user, "info": {}}])[0][0]
        lines += ["=" * 90, f"{dataset.upper()} - case {case['case_id']} - C1 (one AI, asked once)", "=" * 90,
                  "INPUT 1, system prompt (who the AI is and how to answer):", judges.PROMPTS[dataset]["single"], "",
                  "INPUT 2, user prompt (the two cards and the question):", user, "",
                  "OUTPUT, raw answer:", answer.strip(), "",
                  f"-> choice: {judges.parse_choice(answer)}   |   answer key: higher expected value = {case['ev_reference']}", ""]
    with open(os.path.join(RESULTS_FOLDER, "example_answers.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))

    # Rough time estimate for step 3
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    remaining = sum(not os.path.exists(done_path(c)) for c in all_cases)
    hours = remaining * judges.answers_per_case() * seconds_per_answer / 3600
    print(f"Speed: {seconds_per_answer:.2f} seconds per answer (rough: the check answers are shorter than normal ones)")
    print(f"Cases still to run: {remaining} of {len(all_cases)} -> about {hours:.1f} GPU-hours in total, "
          "shared over the step-3 jobs that run at the same time.")

    write_progress(f"CHECK     speed {seconds_per_answer:.2f} s per answer -> roughly {hours:.1f} GPU-hours "
                   f"for the {remaining} cases still to run")
    if not passed and settings.STOP_IF_CHECK_FAILS:
        write_progress("CHECK     STOPPED: the long run (step 3) will not start")
        print("\nMODEL CHECK RESULT (again, so it is at the end of the log):")
        print(model_check.assign(correct=model_check["correct"].map("{:.0%}".format)).to_string(index=False))
        print("Every answer of the AI is in results/model_check_answers.csv")
        print("\nSTOPPING: the model check failed, so step 3 will not start.")
        sys.exit(1)
    print("\nSTEP 2 FINISHED.")


if __name__ == "__main__":
    main()
