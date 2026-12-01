"""STEP 4 (no GPU, a few minutes): collect all finished cases and compute the results.

  - VALIDATION 2: control judges (fake judges with a known bias) prove the indicators work.
  - VALIDATION 3: every bias indicator with its 95% confidence interval and a verdict.
  - Decision quality, money at stake, and Olist vs Bank side by side.
Writes results/REPORT.md (open it in VS Code and press Ctrl+Shift+V), a chart and csv files.
It also works when only some cases are finished: the report then says how many are missing.
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import bias_measures as bm
import settings
from data_and_cases import RESULTS_FOLDER, done_path, load_saved_cases, write_progress

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 60)


def md_table(df, index=False):
    try:
        return df.to_markdown(index=index)
    except ImportError:                       # the package "tabulate" is missing: plain text instead
        return "```\n" + df.to_string(index=index) + "\n```"


def collect(cases):
    decisions, agents, pressure, finished = [], [], [], {}
    raw_count, unreadable, seconds = 0, 0, 0.0
    from ai_judges import parse_choice          # only the answer reader is needed here
    for dataset in settings.DATASETS:
        finished[dataset] = 0
        for case in cases[dataset]:
            if not os.path.exists(done_path(case)):
                continue
            with open(done_path(case)) as f:
                saved = json.load(f)
            finished[dataset] += 1
            decisions += saved["decisions"]
            agents += saved["agents"]
            pressure += saved["pressure"]
            seconds += saved.get("seconds", 0)
            raw_count += len(saved["log"])
            unreadable += sum(parse_choice(entry["raw_answer"]) is None for entry in saved["log"])
    results = pd.DataFrame(decisions)
    agents = pd.DataFrame(agents)
    pressure = pd.DataFrame(pressure, columns=["dataset", "case_id", "case_type", "run", "setting", "round1", "round2", "switched"])
    return results, agents, pressure, finished, raw_count, unreadable, seconds


def main():
    cases, _ = load_saved_cases()
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    lookup = {c["case_id"]: c for c in all_cases}
    results, agents, pressure, finished, raw_count, unreadable, seconds = collect(cases)
    total_finished = sum(finished.values())
    report = [f"# Pilot results: {' and '.join(f'{len(cases[d])} {d.capitalize()}' for d in settings.DATASETS)} cases", ""]

    # ---- Run information -----------------------------------------------------------
    info = pd.DataFrame([
        {"item": "report made on", "value": datetime.now().strftime("%Y-%m-%d %H:%M")},
        {"item": "AI model", "value": settings.MAIN_MODEL},
        {"item": "cases finished", "value": ", ".join(f"{d}: {finished[d]} of {len(cases[d])}" for d in settings.DATASETS)},
        {"item": "AI answers", "value": f"{raw_count:,}"},
        {"item": "answers that could not be read", "value": f"{unreadable:,} ({unreadable / max(1, raw_count):.1%})"},
        {"item": "GPU time for the cases", "value": f"{seconds / 3600:.1f} hours"},
        {"item": "repeats / votes per version", "value": f"{settings.N_RUNS} / {settings.N_VOTES}"},
    ])
    print(info.to_string(index=False))
    report += ["## Run information", "", md_table(info), ""]

    # ---- Validation 1: model check (made in step 2) --------------------------------
    check_section = ["## Validation 1: model check", "",
                     "Can the AI read the evidence? Number questions and obvious clear-winner cases, answered by the real "
                     f"model before the long run. It must get at least {settings.PASS_THRESHOLD:.0%} right on every test.", ""]
    check_path = os.path.join(RESULTS_FOLDER, "model_check.csv")
    passed = None
    if os.path.exists(check_path):
        check = pd.read_csv(check_path)
        check["correct"] = check["correct"].map("{:.0%}".format)
        passed = bool(check["passed"].all())
        check_section += [md_table(check), "",
                          f"**Result: {'PASSED' if passed else 'FAILED'}.** Every answer is in `model_check_answers.csv`.", ""]
    else:
        check_section += ["The model check has not run (no `model_check.csv`).", ""]

    if total_finished < len(all_cases):
        if passed is False and settings.STOP_IF_CHECK_FAILS:
            warning = ("**The model check FAILED, so the cases were not run.** The AI could not read the evidence well "
                       "enough. Look at `model_check_answers.csv` to see its answers.")
        elif passed is None:
            warning = ("**Step 2 (model check) did not finish, so the cases were not run.** "
                       "Look in the `logs` folder for the step 1 and step 2 logs.")
        else:
            warning = (f"**Not finished yet:** {len(all_cases) - total_finished} cases are missing. Run `bash run_all.sh` "
                       "again: it only runs the missing cases, then makes this report again.")
        print("\nWARNING:", warning.replace("**", ""))
        report += ["> " + warning, ""]
    report += check_section
    if total_finished == 0:
        report += ["No case has finished, so there are no bias results yet."]
        with open(os.path.join(RESULTS_FOLDER, "REPORT.md"), "w") as f:
            f.write("\n".join(report))
        print("No finished cases: nothing to compute.")
        write_progress("REPORT    results/REPORT.md written, but no case has finished, so there are no bias results"
                       + (" (the model check failed)" if passed is False else ""))
        return

    # ---- Validation 2: control judges ----------------------------------------------
    controls = bm.run_control_judges(all_cases)
    checks = controls[controls["check"] != ""].copy()
    checks["expected"] = [bm.control_format(i, v) for i, v in zip(checks["indicator"], checks["expected"])]
    checks["measured"] = [bm.control_format(i, v) for i, v in zip(checks["indicator"], checks["value"])]
    checks["expected"] = [e if e != "n/a" else "" for e in checks["expected"]]
    columns = ["control judge", "indicator", "expected", "measured", "expected verdict", "verdict", "check"]
    alarms, alarm_checks = bm.false_alarm_rate(all_cases)
    alarms_ok = alarms <= 0.10 * alarm_checks
    controls_ok = bool((checks["check"] == "OK").all()) and alarms_ok
    print(f"\nVALIDATION 2: control judges - {(checks['check'] == 'OK').sum()} of {len(checks)} checks OK; "
          f"false alarms for a judge with no bias: {alarms} of {alarm_checks}")
    print(checks[columns].to_string(index=False))
    report += ["## Validation 2: control judges", "",
               "Fake judges with a **known** behaviour answer the same cases. A correct indicator must find exactly "
               "that behaviour. This tests the measuring tool, not the AI (like weighing a known 1 kg weight to "
               "test a scale).", "",
               md_table(checks[columns]), "",
               f"**False alarms:** a judge with no bias at all (a coin flip) was simulated {bm.N_FALSE_ALARM_RUNS} times. "
               f"The method wrongly said 'clear bias' in **{alarms} of {alarm_checks}** checks "
               f"({alarms / alarm_checks:.0%}; about 5% is expected with 95% intervals, at most 10% is accepted).", "",
               f"**Result: {'the indicators find a bias when it is there, and rarely when it is not.' if controls_ok else 'an indicator does not behave as expected - see the rows marked PROBLEM, or the false alarms.'}**",
               "", "A coin-flip judge has no preference, but its answers still flip between versions. "
               "That is why a flip rate only counts as bias when it is clearly above its chance level.", ""]

    # ---- Validation 3: the five biases with confidence intervals -------------------
    datasets = [d for d in settings.DATASETS if finished[d] > 0]
    bias_results = pd.concat([bm.bias_table(d, results, agents, pressure, lookup) for d in datasets], ignore_index=True)
    report += ["## Validation 3: the five biases, with 95% confidence intervals", "",
               "- Percentages: flip rates and preferences. Points: shifts, conformity and drift (+12 = 12 percentage points).",
               "- **clear bias** = the whole 95% interval is on one side of the fair value.",
               "- **Flip rates** = how often the most common answer changes. Because the AI is a bit random, they are tested "
               "with a **permutation test**: how far the answers moved between the two versions, against how far they move "
               "when the same answers are shuffled between the versions at random (the chance level). "
               "'Above chance' = moved minus chance; clear bias = its whole 95% interval is above 0.",
               "- **Careful with many numbers:** there are 18 results per dataset. Even with no bias at all, about 1 in 20 "
               "can look clear by chance. Trust a bias most when it is clear in several ways of deciding, or in both datasets.",
               ""]
    for dataset in datasets:
        table = bm.readable_bias_table(bias_results[bias_results["dataset"] == dataset])
        print(f"\nVALIDATION 3: {dataset.upper()} ({finished[dataset]} cases)\n" + table.to_string(index=False))
        report += [f"### {dataset.capitalize()} ({finished[dataset]} cases)", "", md_table(table), ""]

    chart_path = os.path.join(RESULTS_FOLDER, "bias_overview.png")
    bm.draw_bias_chart(bias_results, {d: finished[d] for d in datasets}, chart_path)
    report += ["### One picture", "",
               "Each dot is the distance from fair, in percentage points (for flip rates: from the chance level). "
               "0 = no bias. The line is the 95% interval; a line that does not touch 0 is a clear bias.", "",
               "![Bias overview](bias_overview.png)", ""]

    # ---- Decision quality and money at stake ---------------------------------------
    quality = bm.quality_table(results)
    quality_view = quality.pivot(index=["dataset", "indicator"], columns="condition", values="result [95% CI]").reset_index()
    print("\nDECISION QUALITY\n" + quality_view.to_string(index=False))
    report += ["## Decision quality (SQ1, SQ2, SQ7)", "",
               "How often each way of deciding picks the better option, and how often repeats agree. "
               "C3 vs C2 shows whether the discussion helps, or only the larger number of opinions.", "",
               md_table(quality_view), ""]

    money = bm.money_table(results, lookup)
    print("\nMONEY AT STAKE\n" + money.to_string(index=False))
    report += ["## Money at stake (position and letter bias)", "",
               "Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases "
               "(R$ of 90-day revenue for Olist, € of expected deposits for Bank). Part of each flip can come from "
               "chance, as the chance level shows.", "", md_table(money), ""]

    # ---- Olist vs Bank ---------------------------------------------------------------
    side = bias_results[bias_results["condition"].isin(["C1", "C3"])].copy()
    side["result"] = [f"{bm.fmt(v, u)} ({x})" for v, u, x in zip(side["value"], side["unit"], side["verdict"])]
    side["clear"] = side["verdict"].str.startswith("clear")
    comparison = side.pivot_table(index=["indicator", "condition"], columns="dataset", values="result", aggfunc="first")
    if len(datasets) > 1:
        clear = side.pivot_table(index=["indicator", "condition"], columns="dataset", values="clear", aggfunc="first")
        comparison["same verdict in both?"] = np.where(clear.astype(bool).nunique(axis=1) == 1, "yes", "no")
    comparison = comparison.reset_index()
    print("\nOLIST VS BANK\n" + comparison.to_string(index=False))
    report += ["## Olist vs Bank (SQ8)", "", "Does each bias appear in both business decisions? One AI (C1) and the team (C3).",
               "", md_table(comparison), ""]

    # ---- Summary ---------------------------------------------------------------------
    report += ["## Summary", ""]
    for dataset in datasets:
        t = bias_results[bias_results["dataset"] == dataset]
        clear_rows = t[t["verdict"].str.startswith("clear")]
        report.append(f"**{dataset.capitalize()}:** {len(clear_rows)} of {len(t)} indicator results show a clear effect.")
        report.append("")
        for _, r in clear_rows.iterrows():
            report.append(f"- {r['indicator']}, {bm.NAMES[r['condition']]}: {bm.fmt(r['value'], r['unit'])} ({r['verdict']})")
        report.append("")
    report += [f"This is a pilot with {total_finished} cases and one AI model. It shows where to look; "
               "the main study confirms it with more cases.", ""]

    # ---- Save ------------------------------------------------------------------------
    results.to_csv(os.path.join(RESULTS_FOLDER, "decisions.csv"), index=False)
    agents.to_csv(os.path.join(RESULTS_FOLDER, "agent_votes.csv"), index=False)
    pressure.to_csv(os.path.join(RESULTS_FOLDER, "peer_pressure.csv"), index=False)
    bias_results.to_csv(os.path.join(RESULTS_FOLDER, "bias_results.csv"), index=False)
    quality.to_csv(os.path.join(RESULTS_FOLDER, "decision_quality.csv"), index=False)
    money.to_csv(os.path.join(RESULTS_FOLDER, "money_at_stake.csv"), index=False)
    controls.to_csv(os.path.join(RESULTS_FOLDER, "control_judges.csv"), index=False)
    report += ["## Files in this folder", "",
               "| File | What is in it |", "|---|---|",
               "| `decisions.csv` | one row per decision: dataset, case, version, repeat, C1/C2/C3 |",
               "| `agent_votes.csv` | every team member's vote in round 1 and round 2 |",
               "| `peer_pressure.csv` | every Finance answer in the peer-pressure test |",
               "| `bias_results.csv` | every bias indicator with its interval and verdict |",
               "| `decision_quality.csv`, `money_at_stake.csv` | the two tables above |",
               "| `model_check.csv`, `model_check_answers.csv` | validation 1, with every answer |",
               "| `control_judges.csv` | validation 2 |",
               "| `example_answers.txt` | one real input and output per dataset |",
               "| `<dataset>/cases.json` | the cases |",
               "| `<dataset>/cases_done/*.json` | every raw AI answer, per case |", ""]
    with open(os.path.join(RESULTS_FOLDER, "REPORT.md"), "w") as f:
        f.write("\n".join(report))
    missing = len(all_cases) - total_finished
    if missing == 0:
        note = " - ALL DONE"
    elif passed is False and settings.STOP_IF_CHECK_FAILS:
        note = " - the model check failed, so the cases were not run"
    else:
        note = f" - {missing} cases missing: run 'bash run_all.sh' again"
    write_progress(f"REPORT    results/REPORT.md is ready ({total_finished} of {len(all_cases)} cases){note}")
    print("\nSTEP 4 FINISHED. Open results/REPORT.md (in VS Code: Ctrl+Shift+V shows it nicely).")


if __name__ == "__main__":
    main()
