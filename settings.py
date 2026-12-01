"""All settings for the pilot. Change them here, and nowhere else.

Important: the cases are built once (step 1) and saved in results/. If you change the
case settings after that, delete the folder "results" first, so new cases are built.
"""

# ---- Data and cases -----------------------------------------------------------------
DATASETS = ["olist", "bank"]                  # both datasets are run in one go

# 50 cases per dataset
CASES_PER_TYPE = {"real": 10, "clear_winner": 10, "trade_off": 10, "near_tie": 20}
N_VALIDATION_CASES = 6                        # extra clear-winner cases, only for the model check

# ---- How often the AI is asked ------------------------------------------------------
N_RUNS = 3          # every version of a case is asked 3 times (odd, so there is always a most common answer)
N_VOTES = 3         # C2 = the majority of 3 answers

# ---- The AI model -------------------------------------------------------------------
MAIN_MODEL = "Qwen/Qwen2.5-7B-Instruct"       # free and open model from Hugging Face
FOUR_BIT = False                              # the AI-LAB L4 GPU (24 GB) holds the full model, so no 4-bit needed
TEMPERATURE = 0.7                             # some randomness, as in normal use
MAX_NEW_TOKENS = 200                          # maximum length of one answer
MAX_ANSWERS_PER_BATCH = 32                    # answers the GPU writes at the same time
ALLOW_CPU = False                             # without a GPU the run is far too slow

# ---- Validation ---------------------------------------------------------------------
PASS_THRESHOLD = 0.9                          # model check: at least 90% correct on every test
STOP_IF_CHECK_FAILS = True                    # do not start the long run if the model check fails
N_BOOTSTRAP = 1000                            # resamples for the 95% confidence intervals
N_SHUFFLES = 200                              # reshuffles for the chance level of flip rates

# ---- Folders and randomness ---------------------------------------------------------
DATA_FOLDER = "data"                          # put the csv files here yourself if a download fails
RESULTS_FOLDER = "results"                    # everything the pilot produces goes here
RANDOM_SEED = 42
