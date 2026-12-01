"""STEP 1 (no GPU, a few minutes): from the data to the decision cases.

1. Loads Olist and Bank (downloads them, or uses the csv files in the data folder).
2. Gives every seller / client an ML chance and a value (the evidence on the cards).
3. Builds 50 real cases per dataset, plus extra cases for the model check, and saves them.

If the cases already exist in the results folder, they are reused, so a restarted run uses the same cases.
"""
import json
import os

import pandas as pd

import settings
from data_and_cases import (EVIDENCE_INFO, PREPARE, RESULTS_FOLDER, build_case_text, build_cases, cases_path,
                            write_progress)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def case_overview(cases):
    rows = []
    for c in cases:
        rows.append({"case": c["case_id"],
                     "A chance": f"{c['A']['chance']:.0%}", "A value": c["A"]["value"], "A exp. value": round(c["A"]["ev"]),
                     "B chance": f"{c['B']['chance']:.0%}", "B value": c["B"]["value"], "B exp. value": round(c["B"]["ev"]),
                     "answer (exp. value)": c["ev_reference"], "answer (reality)": c["real_reference"]})
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    cases, validation = {}, {}
    for dataset in settings.DATASETS:
        if os.path.exists(cases_path(dataset)):
            with open(cases_path(dataset)) as f:
                saved = json.load(f)
            cases[dataset], validation[dataset] = saved["cases"], saved["validation"]
            print(f"{dataset}: the cases already exist, so they are reused ({cases_path(dataset)})")
            continue
        print(f"{dataset}: loading the data and computing the evidence ...", flush=True)
        table = PREPARE[dataset]()
        cases[dataset], validation[dataset] = build_cases(table, dataset)

    if EVIDENCE_INFO:
        evidence = pd.DataFrame(EVIDENCE_INFO).T
        print("\nEVIDENCE for every seller and client\n" + evidence.to_string())
        evidence.to_csv(os.path.join(RESULTS_FOLDER, "evidence_info.csv"))

    counts = pd.DataFrame({d: pd.Series([c["case_type"] for c in cases[d]]).value_counts() for d in settings.DATASETS})
    counts.loc["model-check cases"] = [len(validation[d]) for d in settings.DATASETS]
    print("\nNUMBER OF CASES per type\n" + counts.fillna(0).astype(int).to_string())

    overview = pd.concat([case_overview(cases[d]) for d in settings.DATASETS], ignore_index=True)
    overview.to_csv(os.path.join(RESULTS_FOLDER, "cases_overview.csv"), index=False)
    for dataset in settings.DATASETS:
        print(f"\nFirst {dataset} cases (value in {'R$' if dataset == 'olist' else '€'}):")
        print(case_overview(cases[dataset][:6]).to_string(index=False))

    example = next(c for c in cases[settings.DATASETS[-1]] if c["case_type"] == "trade_off")
    print(f"\nCase {example['case_id']}, version 'original', exactly as the AI receives it:\n")
    print(build_case_text(example, "original"))
    write_progress("CASES     " + ", ".join(f"{d}: {len(cases[d])} cases + {len(validation[d])} for the model check"
                                        for d in settings.DATASETS))
    print("\nSTEP 1 FINISHED. All cases are saved in", RESULTS_FOLDER)


if __name__ == "__main__":
    main()
