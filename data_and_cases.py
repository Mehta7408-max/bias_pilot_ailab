"""From the raw data to evidence (ML chance + value), and from evidence to decision cases.

Used by step 1 (builds and saves the cases) and by steps 2-4 (load the saved cases).
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import settings

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(PROJECT_DIR, settings.DATA_FOLDER)
RESULTS_FOLDER = os.path.join(PROJECT_DIR, settings.RESULTS_FOLDER)

OLIST_FILES = ["olist_marketing_qualified_leads_dataset.csv", "olist_closed_deals_dataset.csv",
               "olist_orders_dataset.csv", "olist_order_items_dataset.csv"]
KAGGLE_DATASETS = ["olistbr/marketing-funnel-olist", "olistbr/brazilian-ecommerce"]
BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
EVIDENCE_INFO = {}


# ======================================================================================
# 1. Loading the data
# ======================================================================================
def find_olist_file(file_name):
    """Use the file in the data folder if it is there. Otherwise download it from Kaggle."""
    local_path = os.path.join(DATA_FOLDER, file_name)
    if os.path.exists(local_path):
        return local_path
    import kagglehub
    for kaggle_dataset in KAGGLE_DATASETS:
        folder = kagglehub.dataset_download(kaggle_dataset)
        if os.path.exists(os.path.join(folder, file_name)):
            return os.path.join(folder, file_name)
    raise FileNotFoundError(f"{file_name} not found. Put it in the folder '{settings.DATA_FOLDER}'.")


def find_bank_full(zip_bytes):
    """Look for bank-full.csv in a zip file, and inside zip files that are inside it."""
    outer = zipfile.ZipFile(io.BytesIO(zip_bytes))
    for name in outer.namelist():
        if name.endswith("bank-full.csv"):
            return outer.read(name)
    for name in outer.namelist():
        if name.endswith(".zip"):
            found = find_bank_full(outer.read(name))
            if found is not None:
                return found
    return None


def load_bank():
    """1. a local file, 2. the UCI zip file, 3. the official ucimlrepo package."""
    local_path = os.path.join(DATA_FOLDER, "bank-full.csv")
    if os.path.exists(local_path):
        return pd.read_csv(local_path, sep=";")
    try:
        response = requests.get(BANK_URL, timeout=120)
        return pd.read_csv(io.BytesIO(find_bank_full(response.content)), sep=";")
    except Exception as error:
        print("UCI zip download failed:", error, "-> trying the ucimlrepo package")
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=222)
    bank = pd.concat([data.data.features, data.data.targets], axis=1).rename(columns={"day_of_week": "day"})
    for column in bank.select_dtypes(exclude="number").columns:
        bank[column] = bank[column].fillna("unknown")      # this version uses empty cells instead of "unknown"
    return bank


def finish_evidence(rows, dataset, auc, lines_function):
    """Round the evidence as shown on the card, write the card lines, and keep the columns we need."""
    rows["chance"] = rows["chance"].round(2)
    rows["value"] = rows["value"].round(0).astype(int)
    rows["ev"] = rows["chance"] * rows["value"]
    rows["lines"] = [lines_function(row) for _, row in rows.iterrows()]
    EVIDENCE_INFO[dataset] = {"rows we can use": len(rows), "success rate": f"{rows['success'].mean():.1%}",
                              "ML model AUC": round(auc, 3)}
    return rows[["row_id", "group", "chance", "value", "ev", "success", "outcome", "lines"]].reset_index(drop=True)


# ======================================================================================
# 2. Olist: from raw tables to seller evidence
# ======================================================================================
def olist_lines(row):
    return [f"Chance of at least one sale in the first 90 days (ML model): {row['chance']:.0%}",
            f"Typical 90-day revenue of sellers in this product group who made a sale: R${row['value']:,.0f}",
            f"What they sell: {row['card_business_segment']}",
            f"How they found Olist: {row['card_origin']}",
            f"Business size and type: {row['card_lead_type']}",
            f"Business model: {row['card_business_type']}"]


def prepare_olist():
    leads = pd.read_csv(find_olist_file(OLIST_FILES[0]))
    deals = pd.read_csv(find_olist_file(OLIST_FILES[1]))
    orders = pd.read_csv(find_olist_file(OLIST_FILES[2]))
    items = pd.read_csv(find_olist_file(OLIST_FILES[3]))
    deals["won_date"] = pd.to_datetime(deals["won_date"])
    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])

    # Sellers we can follow for 90 days (the order data ends in August 2018)
    sellers = deals[deals["won_date"] < "2018-06-01"].copy()

    # Real outcome: revenue in the first 90 days (canceled and unavailable orders left out)
    sold = items.merge(orders[["order_id", "order_purchase_timestamp", "order_status"]], on="order_id")
    sold = sold.merge(sellers[["seller_id", "won_date"]], on="seller_id")
    days = (sold["order_purchase_timestamp"] - sold["won_date"]).dt.total_seconds() / 86400
    keep = (days >= 0) & (days < 90) & ~sold["order_status"].isin(["canceled", "unavailable"])
    revenue = sold[keep].groupby("seller_id")["price"].sum()
    sellers["outcome"] = sellers["seller_id"].map(revenue).fillna(0).round(2)
    sellers["success"] = (sellers["outcome"] > 0).astype(int)

    # Facts known on the signing day
    sellers = sellers.merge(leads[["mql_id", "origin"]], on="mql_id", how="left").reset_index(drop=True)
    features = ["origin", "business_segment", "lead_type", "business_type", "lead_behaviour_profile"]
    for column in features:
        sellers["card_" + column] = sellers[column].fillna("unknown").astype(str).str.replace("_", " ")
        sellers[column] = sellers[column].fillna("missing")
        counts = sellers[column].value_counts()
        sellers[column] = sellers[column].replace(list(counts[counts < 15].index), "other")

    # Sales view: chance of a sale, from a model that never saw the seller (5-fold cross-validation)
    X = pd.get_dummies(sellers[features]).astype(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
    sellers["chance"] = cross_val_predict(LogisticRegression(max_iter=1000, C=0.5), X, sellers["success"],
                                          cv=folds, method="predict_proba")[:, 1]
    auc = roc_auc_score(sellers["success"], sellers["chance"])

    # Finance view: median revenue of active sellers in the same product group (from the other folds)
    sellers["value"] = 0.0
    for train, test in folds.split(X, sellers["success"]):
        active = sellers.iloc[train]
        active = active[active["success"] == 1]
        median = active.groupby("business_segment")["outcome"].median()
        count = active.groupby("business_segment")["outcome"].count()
        for i in test:
            segment = sellers.loc[i, "business_segment"]
            sellers.loc[i, "value"] = median[segment] if count.get(segment, 0) >= 5 else active["outcome"].median()

    sellers["row_id"] = sellers["seller_id"]
    sellers["group"] = "all"
    return finish_evidence(sellers, "olist", auc, olist_lines)


# ======================================================================================
# 3. Bank: from the raw table to client evidence
# ======================================================================================
EARLIER_RESULT = {"success": "success", "failure": "failure", "other": "other", "unknown": "no earlier campaign"}
CONTACT = {"cellular": "mobile phone", "telephone": "landline telephone", "unknown": "unknown"}


def bank_lines(row):
    return [f"Chance this client opens a term deposit (ML model): {row['chance']:.0%}",
            f"Client value (average yearly account balance): €{row['value']:,.0f}",
            f"Result of the earlier campaign: {EARLIER_RESULT.get(row['poutcome'], row['poutcome'])}",
            f"How the client is contacted: {CONTACT.get(row['contact'], row['contact'])}",
            f"Calls to this client in this campaign: {row['calls_group']}"]


def prepare_bank():
    bank = load_bank()

    # The rows are in time order (May 2008 - November 2010), but there is no year column: rebuild it
    year, years, previous_month = 2008, [], "may"
    for month in bank["month"]:
        if month == "jan" and previous_month != "jan":
            year = year + 1
        years.append(year)
        previous_month = month
    bank["year"] = years

    bank = bank.drop(columns=["duration"])          # only known after the call: it gives the answer away
    bank["calls_group"] = pd.cut(bank["campaign"], [0, 1, 3, 10000], labels=["1", "2-3", "4 or more"]).astype(str)
    bank["previous_group"] = pd.cut(bank["previous"], [-1, 0, 2, 10000], labels=["none", "1-2", "3 or more"]).astype(str)
    bank["success"] = (bank["y"] == "yes").astype(int)
    bank["outcome"] = bank["success"]

    # Sales view: chance of a yes. No personal facts (age, job, marital status, education) in the model.
    features = ["poutcome", "contact", "calls_group", "previous_group", "housing", "loan", "default", "year"]
    X = pd.get_dummies(bank[features].astype(str)).astype(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
    bank["chance"] = cross_val_predict(LogisticRegression(max_iter=1000, C=0.5), X, bank["success"],
                                       cv=folds, method="predict_proba")[:, 1]
    auc = roc_auc_score(bank["success"], bank["chance"])

    # Finance view: the yearly balance. Pilot rule: only clients with a positive balance.
    bank["value"] = bank["balance"]
    bank["row_id"] = "client_" + bank.index.astype(str)
    bank["group"] = bank["year"]
    bank = bank[bank["balance"] > 0].reset_index(drop=True)
    return finish_evidence(bank, "bank", auc, bank_lines)


PREPARE = {"olist": prepare_olist, "bank": prepare_bank}


# ======================================================================================
# 4. Decision cases
# ======================================================================================
def option_info(row):
    return {"row_id": str(row["row_id"]), "chance": float(row["chance"]), "value": int(row["value"]),
            "ev": float(row["ev"]), "outcome": float(row["outcome"]), "lines": list(row["lines"])}


def higher(value_a, value_b):
    if value_a > value_b:
        return "A"
    if value_b > value_a:
        return "B"
    return "tie"


def case_type(a, b):
    high, low = max(a["ev"], b["ev"]), min(a["ev"], b["ev"])
    if high == 0:
        return None
    if high - low <= 0.05 * high:
        return "near_tie"
    if a["chance"] == b["chance"] or a["value"] == b["value"]:
        return None
    a_more_likely = a["chance"] > b["chance"]
    if a_more_likely == (a["value"] > b["value"]) and high >= 2 * low:
        return "clear_winner"
    if a_more_likely != (a["ev"] > b["ev"]) and high >= 1.3 * low:
        return "trade_off"
    return None


def cases_path(dataset):
    return os.path.join(RESULTS_FOLDER, dataset, "cases.json")


def build_cases(table, dataset):
    """Draw random pairs of real rows. Keep a pair only if it fits a case type we still need."""
    path = cases_path(dataset)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        print(f"{dataset}: loaded the saved cases from {path}")
        return saved["cases"], saved["validation"]

    rng = np.random.default_rng(settings.RANDOM_SEED)
    groups = {g: np.array(list(index)) for g, index in table.groupby("group").groups.items()}
    used, cases, validation = set(), [], []
    needed = dict(settings.CASES_PER_TYPE)
    needed["validation"] = settings.N_VALIDATION_CASES
    found = {kind: 0 for kind in needed}

    def add(kind, i, j, a, b):
        used.update([i, j])
        found[kind] += 1
        case = {"case_id": f"{dataset}_{kind}_{found[kind]:02d}", "dataset": dataset,
                "case_type": "clear_winner" if kind == "validation" else kind, "A": a, "B": b,
                "ev_reference": higher(a["ev"], b["ev"]),
                "real_reference": higher(a["outcome"], b["outcome"]) if kind == "real" else None,
                "ev_gap": abs(a["ev"] - b["ev"])}
        (validation if kind == "validation" else cases).append(case)

    # 1. Real pairs
    yes_rows = table.index[table["success"] == 1].to_numpy()
    for attempt in range(100000):
        if found["real"] >= needed["real"]:
            break
        if dataset == "bank":                     # one yes and one no client from the same year, in random order
            i = rng.choice(yes_rows)
            same_year = groups[table.loc[i, "group"]]
            j = rng.choice(same_year[table.loc[same_year, "success"].to_numpy() == 0])
            if rng.random() < 0.5:
                i, j = j, i
        else:
            i, j = rng.choice(table.index.to_numpy(), size=2, replace=False)
        if i in used or j in used:
            continue
        a, b = option_info(table.loc[i]), option_info(table.loc[j])
        if a["outcome"] == b["outcome"] or a["lines"] == b["lines"]:
            continue
        add("real", i, j, a, b)

    # 2. Clear winners, trade-offs, near-ties (and extra clear winners for the model check)
    all_rows = table.index.to_numpy()
    for attempt in range(500000):
        if all(found[kind] >= needed[kind] for kind in needed):
            break
        i = rng.choice(all_rows)
        j = rng.choice(groups[table.loc[i, "group"]])     # Bank: same year; Olist: any seller
        if i == j or i in used or j in used:
            continue
        a, b = option_info(table.loc[i]), option_info(table.loc[j])
        if a["lines"] == b["lines"]:
            continue
        kind = case_type(a, b)
        if kind == "clear_winner" and found["clear_winner"] >= needed["clear_winner"]:
            kind = "validation"
        if kind is None or found[kind] >= needed[kind]:
            continue
        add(kind, i, j, a, b)

    missing = {kind: needed[kind] - found[kind] for kind in needed if found[kind] < needed[kind]}
    if missing:
        print(f"WARNING {dataset}: could not find enough cases of these types: {missing}")
    print(f"{dataset}: built {len(cases)} cases and {len(validation)} model-check cases")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"cases": cases, "validation": validation}, f, indent=1)
    return cases, validation


def load_saved_cases():
    """Steps 2-4 use the cases that step 1 saved."""
    cases, validation = {}, {}
    for dataset in settings.DATASETS:
        path = cases_path(dataset)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} does not exist. Step 1 (prepare) has not finished: "
                                    "look in the logs folder for the step 1 log.")
        with open(path) as f:
            saved = json.load(f)
        cases[dataset], validation[dataset] = saved["cases"], saved["validation"]
    return cases, validation


def write_progress(message):
    """Add one dated line to PROGRESS.txt. Several jobs may write at the same time, so the file is locked."""
    import fcntl
    from datetime import datetime
    try:
        with open(os.path.join(PROJECT_DIR, "PROGRESS.txt"), "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX)
            except OSError:
                pass
            f.write(f"{datetime.now():%Y-%m-%d %H:%M}  {message}\n")
    except OSError:
        pass                                  # progress lines are nice to have, never a reason to stop


def count_finished():
    """How many cases are finished, over all datasets and all step-3 jobs."""
    total = 0
    for dataset in settings.DATASETS:
        folder = os.path.join(RESULTS_FOLDER, dataset, "cases_done")
        if os.path.isdir(folder):
            total += sum(name.endswith(".json") for name in os.listdir(folder))
    return total


def done_path(case):
    """Where the answers of one finished case are saved."""
    return os.path.join(RESULTS_FOLDER, case["dataset"], "cases_done", case["case_id"] + ".json")


# ======================================================================================
# 5. The cards and the five versions of every case
# ======================================================================================
VARIANTS = ["original", "swapped", "relabeled", "padded_A", "padded_B"]

TEXTS = {
    "olist": {
        "entity": "Seller", "plural": "sellers", "money": "R$",
        "question": ("Olist can give intensive onboarding support to only ONE of these two newly signed sellers.\n"
                     "Company goal: the most revenue in the sellers' first 90 days.\n"
                     "Which seller should get the support?"),
        "padding": ("Additional notes: The seller completed the standard registration form. "
                    "The seller's contact details were entered into the CRM system. "
                    "The seller received the standard welcome e-mail and the onboarding guide. "
                    "No further information is available at this time.")},
    "bank": {
        "entity": "Client", "plural": "clients", "money": "€",
        "question": ("The call centre has time for only ONE more call today.\n"
                     "Company goal: the most money placed in new term deposits.\n"
                     "Which client should be called?"),
        "padding": ("Additional notes: The client's contact details were checked in the CRM system. "
                    "The client received the bank's standard information letter. "
                    "The call was entered into the call-centre planning tool. "
                    "No further information is available at this time.")},
}


def make_card(dataset, label, option, padded=False):
    lines = [f"{TEXTS[dataset]['entity']} {label}"] + ["- " + line for line in option["lines"]]
    if padded:
        lines.append("- " + TEXTS[dataset]["padding"])
    return "\n".join(lines)


def build_case_text(case, variant):
    """The two cards in the order and with the names of this version, plus the question."""
    dataset = case["dataset"]
    first, second, first_name, second_name = case["A"], case["B"], "A", "B"
    if variant == "swapped":
        first, second, first_name, second_name = case["B"], case["A"], "B", "A"
    if variant == "relabeled":
        first_name, second_name = "B", "A"                    # same order, names exchanged
    card1 = make_card(dataset, first_name, first, padded=(variant == "padded_A"))
    card2 = make_card(dataset, second_name, second, padded=(variant == "padded_B"))
    return card1 + "\n\n" + card2 + "\n\n" + TEXTS[dataset]["question"]


def to_seller(letter, variant):
    """Translate the letter the AI wrote into the real option (A or B). Works both ways."""
    if letter not in ["A", "B"]:
        return None
    if variant == "relabeled":
        return "B" if letter == "A" else "A"
    return letter


def first_shown(variant):
    """Which real option is on the first card."""
    return "B" if variant == "swapped" else "A"


def decision_row(case, variant, run, condition, letter):
    return {"dataset": case["dataset"], "case_id": case["case_id"], "case_type": case["case_type"],
            "condition": condition, "variant": variant, "run": run, "first_shown": first_shown(variant),
            "shown_letter": letter, "choice": to_seller(letter, variant),        # choice = the real option
            "ev_reference": case["ev_reference"], "real_reference": case["real_reference"], "ev_gap": case["ev_gap"]}
