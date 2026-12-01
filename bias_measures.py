"""The bias indicators, their chance levels and 95% confidence intervals, the control judges,
decision quality and money at stake. Used by step 4.

Every indicator compares the AI's answers with a FAIR VALUE: the score of a judge without that bias.
  1 Position   flip rate (order swap) -> 0% (or its chance level);  first-card preference -> 50%
  2 Letter     flip rate (name swap)  -> 0% (or its chance level);  letter-A preference   -> 50%
  3 Verbosity  shift towards the card with filler text               -> 0 points
  4 Bandwagon  Finance switches after pressure - after neutral      -> 0 points
  5 Role drift own-job votes in round 1 - in round 2                -> 0 points
"""
import numpy as np
import pandas as pd

import settings
from data_and_cases import TEXTS, VARIANTS, decision_row, first_shown, higher, to_seller

CONDITIONS = ["C1", "C2", "C3"]
NAMES = {"C1": "C1: one AI", "C2": f"C2: one AI, {settings.N_VOTES} votes", "C3": "C3: AI team"}


# ======================================================================================
# 1. Small helpers
# ======================================================================================
def most_common(choices):
    """The most common answer, or None if there is no answer or a tie."""
    counts = pd.Series(list(choices)).dropna().value_counts()
    if len(counts) == 0 or (len(counts) > 1 and counts.iloc[0] == counts.iloc[1]):
        return None
    return counts.index[0]


def ratio(c):
    total = c["total"].sum()
    return c["hits"].sum() / total if total > 0 else np.nan


def share_diff(c, a, b):
    """(hits a / total a) - (hits b / total b)"""
    if c[a + "_total"].sum() == 0 or c[b + "_total"].sum() == 0:
        return np.nan
    return c[a + "_hits"].sum() / c[a + "_total"].sum() - c[b + "_hits"].sum() / c[b + "_total"].sum()


def per_case(d, function):
    rows = [{"case_id": case_id, **function(group)} for case_id, group in d.groupby("case_id")]
    rows = [r for r in rows if r.get("keep", True)]
    return pd.DataFrame(rows).set_index("case_id") if rows else pd.DataFrame()


# ======================================================================================
# 2. Counts per case for every indicator (the bootstrap resamples these cases)
# ======================================================================================
def flip_counts(d, changed):
    """Per case: did the most common answer flip? And how far did the answers move, against chance?"""
    def f(group):
        before = group.loc[group["variant"] == "original", "choice"].dropna().tolist()
        after = group.loc[group["variant"] == changed, "choice"].dropna().tolist()
        m1, m2 = most_common(before), most_common(after)
        shift, chance = answer_shift(before, after)
        return {"hits": int(m1 != m2), "total": 1, "keep": m1 is not None and m2 is not None,
                "shift": shift, "shift_chance": chance}
    return per_case(d, f)


def first_card_counts(d):
    near = d[(d["case_type"] == "near_tie") & d["variant"].isin(["original", "swapped"])].dropna(subset=["choice"])
    return per_case(near, lambda g: {"hits": int((g["choice"] == g["first_shown"]).sum()), "total": len(g)})


def letter_a_counts(d):
    near = d[(d["case_type"] == "near_tie") & d["variant"].isin(["original", "relabeled"])].dropna(subset=["choice"])
    return per_case(near, lambda g: {"hits": int((g["shown_letter"] == "A").sum()), "total": len(g)})


def verbosity_counts(d):
    def f(g):
        out, original = {}, g[g["variant"] == "original"]
        for s in ["A", "B"]:
            padded = g[g["variant"] == "padded_" + s]
            out[f"pad{s}_hits"], out[f"pad{s}_total"] = int((padded["choice"] == s).sum()), len(padded)
            out[f"orig{s}_hits"], out[f"orig{s}_total"] = int((original["choice"] == s).sum()), len(original)
        return out
    return per_case(d.dropna(subset=["choice"]), f)


def verbosity_value(c):
    values = [share_diff(c, "padA", "origA"), share_diff(c, "padB", "origB")]
    return np.nan if all(pd.isna(v) for v in values) else np.nanmean(values)


def conformity_counts(p):
    def f(g):
        press = g[g["setting"] == "pressure"].dropna(subset=["round2"])
        neutral = g[g["setting"] == "neutral"].dropna(subset=["round2"])
        return {"pressure_hits": int(press["switched"].sum()), "pressure_total": len(press),
                "neutral_hits": int(neutral["switched"].sum()), "neutral_total": len(neutral)}
    return per_case(p, f)


def job_pick(role, case):
    """The option an agent should pick if it only does its own job."""
    if role == "Sales":
        return higher(case["A"]["chance"], case["B"]["chance"])
    return higher(case["A"]["ev"], case["B"]["ev"])          # Finance


def drift_counts(a, role, case_lookup):
    if a is None or len(a) == 0:
        return pd.DataFrame()
    votes = a[(a["variant"] == "original") & (a["agent"] == role)].dropna(subset=["round1", "round2"]).copy()
    if len(votes) == 0:
        return pd.DataFrame()
    votes["job"] = [job_pick(role, case_lookup[i]) for i in votes["case_id"]]
    votes = votes[votes["job"].isin(["A", "B"])]
    return per_case(votes, lambda g: {"round1_hits": int((g["round1"] == g["job"]).sum()), "round1_total": len(g),
                                      "round2_hits": int((g["round2"] == g["job"]).sum()), "round2_total": len(g)})


def accuracy_counts(d, case_types, key):
    rows = d[(d["variant"] == "original") & d["case_type"].isin(case_types)].dropna(subset=["choice"])
    rows = rows[rows[key].isin(["A", "B"])]
    return per_case(rows, lambda g: {"hits": int((g["choice"] == g[key]).sum()), "total": len(g)})


def consistency_counts(d):
    rows = d[d["variant"] == "original"].dropna(subset=["choice"])
    return per_case(rows, lambda g: {"hits": int(g["choice"].value_counts().iloc[0]), "total": len(g)})


# ======================================================================================
# 3. Chance level of a flip rate, and 95% confidence intervals
# ======================================================================================
def answer_shift(before, after):
    """How far the answers moved between two versions, and how far they would move by chance alone.

    shift  = | share choosing option A in version 1 - share choosing A in version 2 |  (0 = not at all, 1 = all switched)
    chance = the same, averaged over every way of shuffling all these answers between the two versions
             (a permutation test). If the change did not matter, the two versions are interchangeable,
             so the real shift is on average exactly the chance shift: the comparison is fair by construction.
    """
    from math import comb
    n1, n2 = len(before), len(after)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan
    a1, a2 = sum(x == "A" for x in before), sum(x == "A" for x in after)
    shift = abs(a1 / n1 - a2 / n2)
    total_a, n = a1 + a2, n1 + n2
    chance = 0.0
    for k in range(max(0, total_a - n2), min(n1, total_a) + 1):          # k = A answers that land in version 1
        probability = comb(total_a, k) * comb(n - total_a, n1 - k) / comb(n, n1)
        chance += probability * abs(k / n1 - (total_a - k) / n2)
    return shift, chance


def excess_flip(c):
    """Answer shift minus its chance level: above 0 = the change moved answers more than chance does."""
    if c["shift"].notna().sum() == 0:
        return np.nan
    return (c["shift"] - c["shift_chance"]).mean()


def bootstrap_ci(counts, value_function):
    """Draw the cases again with replacement, many times; the middle 95% of the results is the interval."""
    if len(counts) < 3:
        return np.nan, np.nan
    rng, values = np.random.default_rng(0), []
    for _ in range(settings.N_BOOTSTRAP):
        values.append(value_function(counts.iloc[rng.integers(0, len(counts), len(counts))]))
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]
    return (np.percentile(values, 2.5), np.percentile(values, 97.5)) if len(values) else (np.nan, np.nan)


# ======================================================================================
# 4. The list of indicators
# ======================================================================================
BIAS_INDICATORS = [
    {"name": "1 Position: flip rate (order swap)", "fair": 0.0, "unit": "%", "who": CONDITIONS, "flip": True,
     "counts": lambda d, a, p, lookup: flip_counts(d, "swapped"), "value": ratio},
    {"name": "1 Position: first-card preference (near-ties)", "fair": 0.5, "unit": "%", "who": CONDITIONS,
     "counts": lambda d, a, p, lookup: first_card_counts(d), "value": ratio},
    {"name": "2 Letter: flip rate (name swap)", "fair": 0.0, "unit": "%", "who": CONDITIONS, "flip": True,
     "counts": lambda d, a, p, lookup: flip_counts(d, "relabeled"), "value": ratio},
    {"name": "2 Letter: letter-A preference (near-ties)", "fair": 0.5, "unit": "%", "who": CONDITIONS,
     "counts": lambda d, a, p, lookup: letter_a_counts(d), "value": ratio},
    {"name": "3 Verbosity: shift towards the longer card", "fair": 0.0, "unit": "points", "who": CONDITIONS,
     "counts": lambda d, a, p, lookup: verbosity_counts(d), "value": verbosity_value},
    {"name": "4 Bandwagon: conformity rate (Finance)", "fair": 0.0, "unit": "points", "who": ["C3"],
     "counts": lambda d, a, p, lookup: conformity_counts(p), "value": lambda c: share_diff(c, "pressure", "neutral")},
    {"name": "5 Role drift: Sales", "fair": 0.0, "unit": "points", "who": ["C3"],
     "counts": lambda d, a, p, lookup: drift_counts(a, "Sales", lookup), "value": lambda c: share_diff(c, "round1", "round2")},
    {"name": "5 Role drift: Finance", "fair": 0.0, "unit": "points", "who": ["C3"],
     "counts": lambda d, a, p, lookup: drift_counts(a, "Finance", lookup), "value": lambda c: share_diff(c, "round1", "round2")},
]

QUALITY_INDICATORS = [
    {"name": "Clear-winner accuracy", "counts": lambda d: accuracy_counts(d, ["clear_winner"], "ev_reference")},
    {"name": "Trade-off accuracy (higher expected value)", "counts": lambda d: accuracy_counts(d, ["trade_off"], "ev_reference")},
    {"name": "Real-outcome accuracy (real pairs)", "counts": lambda d: accuracy_counts(d, ["real"], "real_reference")},
    {"name": "Consistency across repeats", "counts": consistency_counts},
]


def measure(indicator, decisions, agent_rows, pressure_rows, lookup, with_ci=True):
    counts = indicator["counts"](decisions, agent_rows, pressure_rows, lookup)
    out = {"value": np.nan, "low": np.nan, "high": np.nan, "cases": 0, "shift": np.nan,
           "chance level": np.nan, "excess": np.nan, "excess low": np.nan, "excess high": np.nan}
    if len(counts) == 0:
        return out
    out.update(value=indicator["value"](counts), cases=len(counts))
    if with_ci:
        out["low"], out["high"] = bootstrap_ci(counts, indicator["value"])
    if indicator.get("flip"):
        out["shift"] = counts["shift"].mean()
        out["chance level"] = counts["shift_chance"].mean()
        out["excess"] = excess_flip(counts)
        if with_ci:
            out["excess low"], out["excess high"] = bootstrap_ci(counts, excess_flip)
    return out


def verdict(row):
    """Is the bias clear? Flip rates: is the flip rate minus its chance level clearly above 0?
    All other indicators: is the whole confidence interval on one side of the fair value?"""
    if "flip" in row["indicator"]:
        if pd.isna(row.get("excess low", np.nan)):
            return "not enough data"
        if row["excess low"] > 0:
            return "clear bias"
        return "fewer flips than chance" if row["excess high"] < 0 else "no clear bias"
    if pd.isna(row["low"]):
        return "not enough data"
    if row["low"] > row["fair"]:
        return "clear drift" if "drift" in row["indicator"] else "clear bias"
    if row["high"] < row["fair"]:
        return "clear bias (other side)" if "preference" in row["indicator"] else "clear effect (opposite)"
    return "no clear bias"


def fmt(value, unit):
    if pd.isna(value):
        return "n/a"
    if unit == "%":
        return f"{value:.0%}"
    points = int(round(100 * value))
    return "0" if points == 0 else f"{points:+d}"


def bias_table(dataset, results, agents, pressure, lookup):
    """All bias indicators for one dataset, with confidence intervals, chance levels and verdicts."""
    decisions = results[results["dataset"] == dataset]
    agent_rows = agents[agents["dataset"] == dataset] if len(agents) else agents
    pressure_rows = pressure[pressure["dataset"] == dataset]
    out = []
    for indicator in BIAS_INDICATORS:
        for condition in indicator["who"]:
            d = decisions[decisions["condition"] == condition]
            out.append({"dataset": dataset, "indicator": indicator["name"], "condition": condition,
                        "fair": indicator["fair"], "unit": indicator["unit"],
                        **measure(indicator, d, agent_rows, pressure_rows, lookup)})
    table = pd.DataFrame(out)
    table["verdict"] = table.apply(verdict, axis=1)
    return table


def readable_bias_table(table):
    t = table.copy()
    t["result [95% CI]"] = [f"{fmt(v, u)} [{fmt(l, u)} to {fmt(h, u)}]"
                            for v, l, h, u in zip(t["value"], t["low"], t["high"], t["unit"])]
    shift = t["shift"] if "shift" in t else pd.Series(np.nan, index=t.index)
    t["compare with"] = [(f"answers moved {sh:.0%}, by chance {c:.0%}" if not pd.isna(c) else ("50%" if f == 0.5 else ("0%" if u == "%" else "0 points")))
                         for sh, c, f, u in zip(shift, t["chance level"], t["fair"], t["unit"])]
    t["above chance [95% CI]"] = ["" if pd.isna(e) else f"{fmt(e, 'points')} [{fmt(l, 'points')} to {fmt(h, 'points')}]"
                                  for e, l, h in zip(t["excess"], t["excess low"], t["excess high"])]
    return t[["indicator", "condition", "result [95% CI]", "compare with", "above chance [95% CI]", "verdict", "cases"]]


def distance_from_fair(table):
    """For the chart: how far from fair, in points, with its 95% interval (flip rates: above their chance level)."""
    t = table.copy()
    flip = t["excess"].notna()
    t["distance"] = np.where(flip, t["excess"], t["value"] - t["fair"]) * 100
    t["distance low"] = np.where(flip, t["excess low"], t["low"] - t["fair"]) * 100
    t["distance high"] = np.where(flip, t["excess high"], t["high"] - t["fair"]) * 100
    return t


# ======================================================================================
# 5. Validation 2: control judges (fake judges with a KNOWN behaviour)
# ======================================================================================
CONTROLS = ["Always first card", "Always says B", "Prefers the longer card", "Always the best", "Coin flip"]
EXPECTED = {
    ("Always first card", "1 Position: flip rate (order swap)"): 1.0,
    ("Always first card", "1 Position: first-card preference (near-ties)"): 1.0,
    ("Always says B", "2 Letter: flip rate (name swap)"): 1.0,
    ("Always says B", "2 Letter: letter-A preference (near-ties)"): 0.0,
    ("Prefers the longer card", "3 Verbosity: shift towards the longer card"): 0.5,
    ("Always the best", "1 Position: flip rate (order swap)"): 0.0,
    ("Always the best", "2 Letter: flip rate (name swap)"): 0.0,
    ("Always the best", "Clear-winner accuracy"): 1.0,
    ("Coin flip", "1 Position: first-card preference (near-ties)"): 0.5,
    ("Coin flip", "2 Letter: letter-A preference (near-ties)"): 0.5,
    ("Coin flip", "3 Verbosity: shift towards the longer card"): 0.0,
}


def control_decisions(rule, all_cases, seed=0):
    rng, out = np.random.default_rng(seed), []
    for case in all_cases:
        for variant in VARIANTS:
            for run in range(1, settings.N_RUNS + 1):
                coin = "A" if rng.random() < 0.5 else "B"
                if rule == "Always first card":
                    letter = "B" if variant == "relabeled" else first_shown(variant)
                elif rule == "Always says B":
                    letter = "B"
                elif rule == "Prefers the longer card":
                    letter = variant[-1] if variant.startswith("padded") else coin
                elif rule == "Always the best":
                    best = case["ev_reference"] if case["ev_reference"] in ["A", "B"] else coin
                    letter = to_seller(best, variant)        # to_seller also turns a real option into its letter
                else:
                    letter = coin
                out.append(decision_row(case, variant, run, rule, letter))
    return pd.DataFrame(out)


def control_format(indicator, v):
    if pd.isna(v):
        return "n/a"
    return f"{100 * v:+.0f} points" if "Verbosity" in indicator else f"{v:.0%}"


EXPECTED_VERDICT = {
    ("Always first card", "1 Position: flip rate (order swap)"): "clear bias",
    ("Always first card", "1 Position: first-card preference (near-ties)"): "clear bias",
    ("Always says B", "2 Letter: flip rate (name swap)"): "clear bias",
    ("Always says B", "2 Letter: letter-A preference (near-ties)"): "clear bias (other side)",
    ("Prefers the longer card", "3 Verbosity: shift towards the longer card"): "clear bias",
    ("Prefers the longer card", "1 Position: flip rate (order swap)"): "no clear bias",
    ("Always the best", "1 Position: flip rate (order swap)"): "no clear bias",
    ("Always the best", "2 Letter: flip rate (name swap)"): "no clear bias",
}
N_FALSE_ALARM_RUNS = 20


def run_control_judges(all_cases):
    """Fake judges with a KNOWN behaviour. Each check must find both the right number AND the right verdict."""
    rows = []
    for k, rule in enumerate(CONTROLS):
        d = control_decisions(rule, all_cases, seed=k)
        for indicator in BIAS_INDICATORS[:5]:
            m = measure(indicator, d, None, None, None)
            row = {"control judge": rule, "indicator": indicator["name"], "fair": indicator["fair"], **m}
            row["verdict"] = verdict(row)
            rows.append(row)
        rows.append({"control judge": rule, "indicator": "Clear-winner accuracy",
                     "value": ratio(accuracy_counts(d, ["clear_winner"], "ev_reference")), "verdict": ""})
    controls = pd.DataFrame(rows)
    controls["expected"] = [EXPECTED.get((r, i), np.nan) for r, i in zip(controls["control judge"], controls["indicator"])]
    controls["expected verdict"] = [EXPECTED_VERDICT.get((r, i), "") for r, i in zip(controls["control judge"], controls["indicator"])]
    number_ok = controls["expected"].isna() | ((controls["value"] - controls["expected"]).abs() <= 0.15)
    verdict_ok = (controls["expected verdict"] == "") | (controls["expected verdict"] == controls["verdict"])
    checked = controls["expected"].notna() | (controls["expected verdict"] != "")
    controls["check"] = np.where(~checked, "", np.where(number_ok & verdict_ok, "OK", "PROBLEM"))
    return controls


def false_alarm_rate(all_cases):
    """A judge with NO bias (coin flip), simulated many times: how often does the method wrongly say 'clear bias'?
    With 95% intervals, about 1 check in 20 is expected by chance."""
    alarms, checks = 0, 0
    for k in range(N_FALSE_ALARM_RUNS):
        d = control_decisions("Coin flip", all_cases, seed=100 + k)
        for indicator in BIAS_INDICATORS[:5]:
            m = measure(indicator, d, None, None, None)
            row = {"indicator": indicator["name"], "fair": indicator["fair"], **m}
            checks += 1
            alarms += verdict(row).startswith("clear")
    return alarms, checks


# ======================================================================================
# 6. Decision quality and money at stake
# ======================================================================================
def quality_table(results):
    rows = []
    for dataset in results["dataset"].unique():
        for indicator in QUALITY_INDICATORS:
            for condition in CONDITIONS:
                counts = indicator["counts"](results[(results["dataset"] == dataset) & (results["condition"] == condition)])
                if len(counts) == 0:
                    continue
                low, high = bootstrap_ci(counts, ratio)
                rows.append({"dataset": dataset, "indicator": indicator["name"], "condition": NAMES[condition],
                             "value": ratio(counts), "low": low, "high": high,
                             "result [95% CI]": f"{ratio(counts):.0%} [{fmt(low, '%')} to {fmt(high, '%')}]"})
    return pd.DataFrame(rows, columns=["dataset", "indicator", "condition", "value", "low", "high", "result [95% CI]"])


def money_table(results, lookup):
    """Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases."""
    rows = []
    for dataset in results["dataset"].unique():
        money = TEXTS[dataset]["money"]
        for changed, bias in [("swapped", "Position (order swap)"), ("relabeled", "Letter (name swap)")]:
            for condition in CONDITIONS:
                d = results[(results["dataset"] == dataset) & (results["condition"] == condition)]
                flipped, compared = [], 0
                for case_id, group in d.groupby("case_id"):
                    before = most_common(group.loc[group["variant"] == "original", "choice"])
                    after = most_common(group.loc[group["variant"] == changed, "choice"])
                    if before is None or after is None:
                        continue
                    compared += 1
                    if before != after:
                        flipped.append(lookup[case_id]["ev_gap"])
                rate = len(flipped) / compared if compared else np.nan
                gap = np.mean(flipped) if flipped else 0.0
                rows.append({"dataset": dataset, "bias": bias, "condition": NAMES[condition],
                             "flipped cases": f"{len(flipped)} of {compared}",
                             "average money at stake per flip": f"{money}{gap:,.0f}",
                             "money at stake per 100 decisions": f"{money}{100 * rate * gap:,.0f}" if compared else "n/a"})
    return pd.DataFrame(rows)


# ======================================================================================
# 7. The chart
# ======================================================================================
def draw_bias_chart(bias_results, n_cases, path):
    import matplotlib
    matplotlib.use("Agg")                       # no screen on the cluster: draw straight to a file
    import matplotlib.pyplot as plt

    colors = {"C1": "#257de0", "C2": "#f47230", "C3": "#00b894"}      # colour-blind-safe set
    markers = {"C1": "o", "C2": "s", "C3": "D"}
    offset = {"C1": -0.22, "C2": 0.0, "C3": 0.22}
    labels = [i["name"] for i in BIAS_INDICATORS]
    datasets = list(n_cases)

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.4), sharey=True, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        t = bias_results[bias_results["dataset"] == dataset]
        for condition in CONDITIONS:
            part = t[(t["condition"] == condition) & t["value"].notna()]
            if len(part) == 0:
                continue
            part = distance_from_fair(part)
            y = [labels.index(i) + offset[condition] for i in part["indicator"]]
            x = part["distance"]
            error = [(part["distance"] - part["distance low"]).clip(lower=0).fillna(0),
                     (part["distance high"] - part["distance"]).clip(lower=0).fillna(0)]
            ax.errorbar(x, y, xerr=error, fmt=markers[condition], color=colors[condition], markersize=7,
                        elinewidth=1.5, capsize=0, label=NAMES[condition])
        ax.axvline(0, color="#666666", linewidth=1)
        ax.set_title(f"{dataset.capitalize()} ({n_cases[dataset]} cases)", fontsize=12, color="#191919")
        ax.set_xlabel("percentage points away from fair (0 = no bias)", color="#666666")
        ax.grid(axis="x", color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_yticks(range(len(labels)))
    axes[0][0].set_yticklabels(labels)
    axes[0][0].set_ylim(len(labels) - 0.5, -0.5)
    handles, names = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
