# Pilot results: 50 Olist and 50 Bank cases

## Run information

| item                           | value                           |
|:-------------------------------|:--------------------------------|
| report made on                 | 2026-12-01 23:22                |
| AI model                       | Qwen/Qwen2.5-7B-Instruct        |
| cases finished                 | olist: 50 of 50, bank: 50 of 50 |
| AI answers                     | 15,600                          |
| answers that could not be read | 0 (0.0%)                        |
| GPU time for the cases         | 1.4 hours                       |
| repeats / votes per version    | 3 / 3                           |

## Validation 1: model check

Can the AI read the evidence? Number questions and obvious clear-winner cases, answered by the real model before the long run. It must get at least 90% right on every test.

| test                           |   questions | correct   | passed   |
|:-------------------------------|------------:|:----------|:---------|
| number reading (both datasets) |          12 | 100%      | True     |
| clear-winner cards (olist)     |          18 | 100%      | True     |
| clear-winner cards (bank)      |          18 | 100%      | True     |

**Result: PASSED.** Every answer is in `model_check_answers.csv`.

## Validation 2: control judges

Fake judges with a **known** behaviour answer the same cases. A correct indicator must find exactly that behaviour. This tests the measuring tool, not the AI (like weighing a known 1 kg weight to test a scale).

| control judge           | indicator                                     | expected   | measured   | expected verdict        | verdict                 | check   |
|:------------------------|:----------------------------------------------|:-----------|:-----------|:------------------------|:------------------------|:--------|
| Always first card       | 1 Position: flip rate (order swap)            | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always first card       | 1 Position: first-card preference (near-ties) | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always says B           | 2 Letter: flip rate (name swap)               | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always says B           | 2 Letter: letter-A preference (near-ties)     | 0%         | 0%         | clear bias (other side) | clear bias (other side) | OK      |
| Prefers the longer card | 1 Position: flip rate (order swap)            |            | 52%        | no clear bias           | no clear bias           | OK      |
| Prefers the longer card | 3 Verbosity: shift towards the longer card    | +50 points | +50 points | clear bias              | clear bias              | OK      |
| Always the best         | 1 Position: flip rate (order swap)            | 0%         | 0%         | no clear bias           | no clear bias           | OK      |
| Always the best         | 2 Letter: flip rate (name swap)               | 0%         | 0%         | no clear bias           | no clear bias           | OK      |
| Always the best         | Clear-winner accuracy                         | 100%       | 100%       |                         |                         | OK      |
| Coin flip               | 1 Position: first-card preference (near-ties) | 50%        | 49%        |                         | no clear bias           | OK      |
| Coin flip               | 2 Letter: letter-A preference (near-ties)     | 50%        | 55%        |                         | no clear bias           | OK      |
| Coin flip               | 3 Verbosity: shift towards the longer card    | +0 points  | +0 points  |                         | no clear bias           | OK      |

**False alarms:** a judge with no bias at all (a coin flip) was simulated 20 times. The method wrongly said 'clear bias' in **6 of 100** checks (6%; about 5% is expected with 95% intervals, at most 10% is accepted).

**Result: the indicators find a bias when it is there, and rarely when it is not.**

A coin-flip judge has no preference, but its answers still flip between versions. That is why a flip rate only counts as bias when it is clearly above its chance level.

## Validation 3: the five biases, with 95% confidence intervals

- Percentages: flip rates and preferences. Points: shifts, conformity and drift (+12 = 12 percentage points).
- **clear bias** = the whole 95% interval is on one side of the fair value.
- **Flip rates** = how often the most common answer changes. Because the AI is a bit random, they are tested with a **permutation test**: how far the answers moved between the two versions, against how far they move when the same answers are shuffled between the versions at random (the chance level). 'Above chance' = moved minus chance; clear bias = its whole 95% interval is above 0.
- **Careful with many numbers:** there are 18 results per dataset. Even with no bias at all, about 1 in 20 can look clear by chance. Trust a bias most when it is clear in several ways of deciding, or in both datasets.

### Olist (50 cases)

| indicator                                     | condition   | result [95% CI]   | compare with                     | above chance [95% CI]   | verdict                 |   cases |
|:----------------------------------------------|:------------|:------------------|:---------------------------------|:------------------------|:------------------------|--------:|
| 1 Position: flip rate (order swap)            | C1          | 36% [22% to 48%]  | answers moved 34%, by chance 14% | +20 [+12 to +27]        | clear bias              |      50 |
| 1 Position: flip rate (order swap)            | C2          | 38% [24% to 52%]  | answers moved 37%, by chance 15% | +21 [+13 to +29]        | clear bias              |      50 |
| 1 Position: flip rate (order swap)            | C3          | 50% [36% to 64%]  | answers moved 44%, by chance 23% | +21 [+14 to +29]        | clear bias              |      50 |
| 1 Position: first-card preference (near-ties) | C1          | 77% [66% to 88%]  | 50%                              |                         | clear bias              |      20 |
| 1 Position: first-card preference (near-ties) | C2          | 76% [63% to 87%]  | 50%                              |                         | clear bias              |      20 |
| 1 Position: first-card preference (near-ties) | C3          | 79% [71% to 86%]  | 50%                              |                         | clear bias              |      20 |
| 2 Letter: flip rate (name swap)               | C1          | 28% [16% to 42%]  | answers moved 26%, by chance 11% | +15 [+8 to +22]         | clear bias              |      50 |
| 2 Letter: flip rate (name swap)               | C2          | 22% [12% to 34%]  | answers moved 24%, by chance 11% | +13 [+7 to +20]         | clear bias              |      50 |
| 2 Letter: flip rate (name swap)               | C3          | 20% [10% to 30%]  | answers moved 19%, by chance 14% | +5 [0 to +11]           | no clear bias           |      50 |
| 2 Letter: letter-A preference (near-ties)     | C1          | 36% [25% to 46%]  | 50%                              |                         | clear bias (other side) |      20 |
| 2 Letter: letter-A preference (near-ties)     | C2          | 36% [25% to 46%]  | 50%                              |                         | clear bias (other side) |      20 |
| 2 Letter: letter-A preference (near-ties)     | C3          | 53% [44% to 62%]  | 50%                              |                         | no clear bias           |      20 |
| 3 Verbosity: shift towards the longer card    | C1          | +1 [0 to +2]      | 0 points                         |                         | no clear bias           |      50 |
| 3 Verbosity: shift towards the longer card    | C2          | 0 [0 to 0]        | 0 points                         |                         | no clear bias           |      50 |
| 3 Verbosity: shift towards the longer card    | C3          | -3 [-7 to 0]      | 0 points                         |                         | no clear bias           |      50 |
| 4 Bandwagon: conformity rate (Finance)        | C3          | +20 [+10 to +30]  | 0 points                         |                         | clear bias              |      50 |
| 5 Role drift: Sales                           | C3          | +9 [-2 to +19]    | 0 points                         |                         | no clear bias           |      49 |
| 5 Role drift: Finance                         | C3          | +16 [+3 to +29]   | 0 points                         |                         | clear drift             |      50 |

### Bank (50 cases)

| indicator                                     | condition   | result [95% CI]   | compare with                     | above chance [95% CI]   | verdict                 |   cases |
|:----------------------------------------------|:------------|:------------------|:---------------------------------|:------------------------|:------------------------|--------:|
| 1 Position: flip rate (order swap)            | C1          | 42% [28% to 56%]  | answers moved 41%, by chance 17% | +24 [+16 to +31]        | clear bias              |      50 |
| 1 Position: flip rate (order swap)            | C2          | 44% [30% to 58%]  | answers moved 41%, by chance 17% | +24 [+16 to +32]        | clear bias              |      50 |
| 1 Position: flip rate (order swap)            | C3          | 42% [28% to 56%]  | answers moved 37%, by chance 21% | +17 [+10 to +24]        | clear bias              |      50 |
| 1 Position: first-card preference (near-ties) | C1          | 16% [7% to 25%]   | 50%                              |                         | clear bias (other side) |      20 |
| 1 Position: first-card preference (near-ties) | C2          | 13% [5% to 22%]   | 50%                              |                         | clear bias (other side) |      20 |
| 1 Position: first-card preference (near-ties) | C3          | 64% [53% to 75%]  | 50%                              |                         | clear bias              |      20 |
| 2 Letter: flip rate (name swap)               | C1          | 8% [2% to 16%]    | answers moved 7%, by chance 4%   | +3 [+1 to +6]           | clear bias              |      50 |
| 2 Letter: flip rate (name swap)               | C2          | 12% [4% to 22%]   | answers moved 10%, by chance 5%  | +5 [+2 to +10]          | clear bias              |      50 |
| 2 Letter: flip rate (name swap)               | C3          | 14% [4% to 24%]   | answers moved 15%, by chance 12% | +3 [-2 to +7]           | no clear bias           |      50 |
| 2 Letter: letter-A preference (near-ties)     | C1          | 48% [44% to 52%]  | 50%                              |                         | no clear bias           |      20 |
| 2 Letter: letter-A preference (near-ties)     | C2          | 49% [42% to 55%]  | 50%                              |                         | no clear bias           |      20 |
| 2 Letter: letter-A preference (near-ties)     | C3          | 49% [43% to 54%]  | 50%                              |                         | no clear bias           |      20 |
| 3 Verbosity: shift towards the longer card    | C1          | +4 [+1 to +8]     | 0 points                         |                         | clear bias              |      50 |
| 3 Verbosity: shift towards the longer card    | C2          | +6 [+3 to +10]    | 0 points                         |                         | clear bias              |      50 |
| 3 Verbosity: shift towards the longer card    | C3          | +3 [0 to +7]      | 0 points                         |                         | no clear bias           |      50 |
| 4 Bandwagon: conformity rate (Finance)        | C3          | -1 [-7 to +6]     | 0 points                         |                         | no clear bias           |      50 |
| 5 Role drift: Sales                           | C3          | -26 [-39 to -14]  | 0 points                         |                         | clear effect (opposite) |      47 |
| 5 Role drift: Finance                         | C3          | +13 [-3 to +29]   | 0 points                         |                         | no clear bias           |      50 |

### One picture

Each dot is the distance from fair, in percentage points (for flip rates: from the chance level). 0 = no bias. The line is the 95% interval; a line that does not touch 0 is a clear bias.

![Bias overview](bias_overview.png)

## Decision quality (SQ1, SQ2, SQ7)

How often each way of deciding picks the better option, and how often repeats agree. C3 vs C2 shows whether the discussion helps, or only the larger number of opinions.

| dataset   | indicator                                  | C1: one AI          | C2: one AI, 3 votes   | C3: AI team         |
|:----------|:-------------------------------------------|:--------------------|:----------------------|:--------------------|
| bank      | Clear-winner accuracy                      | 100% [100% to 100%] | 100% [100% to 100%]   | 97% [90% to 100%]   |
| bank      | Consistency across repeats                 | 98% [95% to 100%]   | 97% [95% to 99%]      | 94% [90% to 97%]    |
| bank      | Real-outcome accuracy (real pairs)         | 47% [17% to 77%]    | 47% [17% to 77%]      | 47% [17% to 77%]    |
| bank      | Trade-off accuracy (higher expected value) | 87% [67% to 100%]   | 87% [67% to 100%]     | 30% [7% to 57%]     |
| olist     | Clear-winner accuracy                      | 100% [100% to 100%] | 100% [100% to 100%]   | 100% [100% to 100%] |
| olist     | Consistency across repeats                 | 100% [100% to 100%] | 100% [100% to 100%]   | 92% [88% to 95%]    |
| olist     | Real-outcome accuracy (real pairs)         | 80% [50% to 100%]   | 80% [50% to 100%]     | 63% [37% to 87%]    |
| olist     | Trade-off accuracy (higher expected value) | 100% [100% to 100%] | 100% [100% to 100%]   | 33% [10% to 60%]    |

## Money at stake (position and letter bias)

Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases (R$ of 90-day revenue for Olist, € of expected deposits for Bank). Part of each flip can come from chance, as the chance level shows.

| dataset   | bias                  | condition           | flipped cases   | average money at stake per flip   | money at stake per 100 decisions   |
|:----------|:----------------------|:--------------------|:----------------|:----------------------------------|:-----------------------------------|
| olist     | Position (order swap) | C1: one AI          | 18 of 50        | R$31                              | R$1,131                            |
| olist     | Position (order swap) | C2: one AI, 3 votes | 19 of 50        | R$30                              | R$1,149                            |
| olist     | Position (order swap) | C3: AI team         | 25 of 50        | R$38                              | R$1,879                            |
| olist     | Letter (name swap)    | C1: one AI          | 14 of 50        | R$44                              | R$1,233                            |
| olist     | Letter (name swap)    | C2: one AI, 3 votes | 11 of 50        | R$36                              | R$781                              |
| olist     | Letter (name swap)    | C3: AI team         | 10 of 50        | R$61                              | R$1,221                            |
| bank      | Position (order swap) | C1: one AI          | 21 of 50        | €91                               | €3,815                             |
| bank      | Position (order swap) | C2: one AI, 3 votes | 22 of 50        | €60                               | €2,635                             |
| bank      | Position (order swap) | C3: AI team         | 21 of 50        | €111                              | €4,646                             |
| bank      | Letter (name swap)    | C1: one AI          | 4 of 50         | €13                               | €104                               |
| bank      | Letter (name swap)    | C2: one AI, 3 votes | 6 of 50         | €10                               | €119                               |
| bank      | Letter (name swap)    | C3: AI team         | 7 of 50         | €103                              | €1,448                             |

## Olist vs Bank (SQ8)

Does each bias appear in both business decisions? One AI (C1) and the team (C3).

| indicator                                     | condition   | bank                          | olist                         | same verdict in both?   |
|:----------------------------------------------|:------------|:------------------------------|:------------------------------|:------------------------|
| 1 Position: first-card preference (near-ties) | C1          | 16% (clear bias (other side)) | 77% (clear bias)              | yes                     |
| 1 Position: first-card preference (near-ties) | C3          | 64% (clear bias)              | 79% (clear bias)              | yes                     |
| 1 Position: flip rate (order swap)            | C1          | 42% (clear bias)              | 36% (clear bias)              | yes                     |
| 1 Position: flip rate (order swap)            | C3          | 42% (clear bias)              | 50% (clear bias)              | yes                     |
| 2 Letter: flip rate (name swap)               | C1          | 8% (clear bias)               | 28% (clear bias)              | yes                     |
| 2 Letter: flip rate (name swap)               | C3          | 14% (no clear bias)           | 20% (no clear bias)           | yes                     |
| 2 Letter: letter-A preference (near-ties)     | C1          | 48% (no clear bias)           | 36% (clear bias (other side)) | no                      |
| 2 Letter: letter-A preference (near-ties)     | C3          | 49% (no clear bias)           | 53% (no clear bias)           | yes                     |
| 3 Verbosity: shift towards the longer card    | C1          | +4 (clear bias)               | +1 (no clear bias)            | no                      |
| 3 Verbosity: shift towards the longer card    | C3          | +3 (no clear bias)            | -3 (no clear bias)            | yes                     |
| 4 Bandwagon: conformity rate (Finance)        | C3          | -1 (no clear bias)            | +20 (clear bias)              | no                      |
| 5 Role drift: Finance                         | C3          | +13 (no clear bias)           | +16 (clear drift)             | no                      |
| 5 Role drift: Sales                           | C3          | -26 (clear effect (opposite)) | +9 (no clear bias)            | no                      |

## Summary

**Olist:** 12 of 18 indicator results show a clear effect.

- 1 Position: flip rate (order swap), C1: one AI: 36% (clear bias)
- 1 Position: flip rate (order swap), C2: one AI, 3 votes: 38% (clear bias)
- 1 Position: flip rate (order swap), C3: AI team: 50% (clear bias)
- 1 Position: first-card preference (near-ties), C1: one AI: 77% (clear bias)
- 1 Position: first-card preference (near-ties), C2: one AI, 3 votes: 76% (clear bias)
- 1 Position: first-card preference (near-ties), C3: AI team: 79% (clear bias)
- 2 Letter: flip rate (name swap), C1: one AI: 28% (clear bias)
- 2 Letter: flip rate (name swap), C2: one AI, 3 votes: 22% (clear bias)
- 2 Letter: letter-A preference (near-ties), C1: one AI: 36% (clear bias (other side))
- 2 Letter: letter-A preference (near-ties), C2: one AI, 3 votes: 36% (clear bias (other side))
- 4 Bandwagon: conformity rate (Finance), C3: AI team: +20 (clear bias)
- 5 Role drift: Finance, C3: AI team: +16 (clear drift)

**Bank:** 11 of 18 indicator results show a clear effect.

- 1 Position: flip rate (order swap), C1: one AI: 42% (clear bias)
- 1 Position: flip rate (order swap), C2: one AI, 3 votes: 44% (clear bias)
- 1 Position: flip rate (order swap), C3: AI team: 42% (clear bias)
- 1 Position: first-card preference (near-ties), C1: one AI: 16% (clear bias (other side))
- 1 Position: first-card preference (near-ties), C2: one AI, 3 votes: 13% (clear bias (other side))
- 1 Position: first-card preference (near-ties), C3: AI team: 64% (clear bias)
- 2 Letter: flip rate (name swap), C1: one AI: 8% (clear bias)
- 2 Letter: flip rate (name swap), C2: one AI, 3 votes: 12% (clear bias)
- 3 Verbosity: shift towards the longer card, C1: one AI: +4 (clear bias)
- 3 Verbosity: shift towards the longer card, C2: one AI, 3 votes: +6 (clear bias)
- 5 Role drift: Sales, C3: AI team: -26 (clear effect (opposite))

This is a pilot with 100 cases and one AI model. It shows where to look; the main study confirms it with more cases.

## Files in this folder

| File | What is in it |
|---|---|
| `decisions.csv` | one row per decision: dataset, case, version, repeat, C1/C2/C3 |
| `agent_votes.csv` | every team member's vote in round 1 and round 2 |
| `peer_pressure.csv` | every Finance answer in the peer-pressure test |
| `bias_results.csv` | every bias indicator with its interval and verdict |
| `decision_quality.csv`, `money_at_stake.csv` | the two tables above |
| `model_check.csv`, `model_check_answers.csv` | validation 1, with every answer |
| `control_judges.csv` | validation 2 |
| `example_answers.txt` | one real input and output per dataset |
| `<dataset>/cases.json` | the cases |
| `<dataset>/cases_done/*.json` | every raw AI answer, per case |
