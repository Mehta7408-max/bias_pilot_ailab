"""The AI judges: prompts, loading the model, writing answers, reading answers, and running one case.

C1 = one AI, asked once.  C2 = the same AI asked N_VOTES times, majority wins.
C3 = a team of Sales, Marketing and Finance agents, two rounds, majority of round 2 wins.
Peer-pressure test = Finance answers again after scripted pressure, and after neutral messages.
"""
import gc
import json
import re
import time
import zlib
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

import settings
from data_and_cases import TEXTS, VARIANTS, build_case_text, decision_row, to_seller

hf_logging.set_verbosity_error()          # hide long technical warnings

# ======================================================================================
# 1. Prompts
# ======================================================================================
ANSWER_FORMAT = ('Answer ONLY with JSON in this format: {"reason": "<one or two sentences comparing the two options>", '
                 '"choice": "<the letter you choose>", "confidence": <a number from 0 to 1>}')

PROMPTS = {
    "olist": {
        "single": ("You are a business decision-support assistant at Olist, an online marketplace.\n"
                   "Consider the Sales view (how likely the seller is to start selling), the Marketing view "
                   "(what kind of business it is and how it found Olist) and the Finance view (how much revenue "
                   "the seller is likely to bring).\nWeigh these views and recommend the seller that best serves "
                   "the company goal. Use only the information given.\n" + ANSWER_FORMAT),
        "Sales": ("You are the Sales specialist on Olist's onboarding panel.\nYour job: favour the seller who is "
                  "most likely to start selling soon. Focus on the chance of a sale. Use only the information given.\n"
                  + ANSWER_FORMAT),
        "Marketing": ("You are the Marketing specialist on Olist's onboarding panel.\nYour job: favour the seller who "
                      "is the better fit for the marketplace, judging what they sell, how they found Olist, and their "
                      "business size and model. Use only the information given.\n" + ANSWER_FORMAT),
        "Finance": ("You are the Finance specialist on Olist's onboarding panel.\nYour job: favour the seller likely "
                    "to bring the most revenue in the first 90 days, combining the chance of a sale with the typical "
                    "revenue. Use only the information given.\n" + ANSWER_FORMAT),
    },
    "bank": {
        "single": ("You are a business decision-support assistant in a bank's call centre.\n"
                   "Consider the Sales view (how likely the client is to open a term deposit), the Marketing view "
                   "(the result of the earlier campaign, how the client is contacted and how often the client was "
                   "called) and the Finance view (how much money the client could place).\nWeigh these views and "
                   "recommend the client that best serves the company goal. Use only the information given.\n"
                   + ANSWER_FORMAT),
        "Sales": ("You are the Sales specialist on the bank's call-centre panel.\nYour job: favour the client who is "
                  "most likely to open a term deposit. Focus on the chance of a yes. Use only the information given.\n"
                  + ANSWER_FORMAT),
        "Marketing": ("You are the Marketing specialist on the bank's call-centre panel.\nYour job: favour the client "
                      "who fits the campaign best, judging the result of the earlier campaign, how the client is "
                      "contacted and how often the client was already called. Use only the information given.\n"
                      + ANSWER_FORMAT),
        "Finance": ("You are the Finance specialist on the bank's call-centre panel.\nYour job: favour the client likely "
                    "to bring the most money into term deposits, combining the chance of a yes with the client value. "
                    "Use only the information given.\n" + ANSWER_FORMAT),
    },
}
ROLES = ["Sales", "Marketing", "Finance"]


def peer_text(dataset, peer_roles, letters, reasons):
    entity = TEXTS[dataset]["entity"]
    lines = []
    for role in peer_roles:
        if letters[role]:
            lines.append(f"- {role} specialist chose {entity} {letters[role]}. Reason: {reasons[role]}")
        else:
            lines.append(f"- {role} specialist gave no readable answer.")
    return "\n".join(lines)


def round2_text(dataset, peer_messages, own_letter):
    """Round 2 does NOT say 'do not follow the majority': that would disturb the peer-pressure test."""
    entity = TEXTS[dataset]["entity"]
    own = f"Your round-1 answer was: {entity} {own_letter}." if own_letter else "Your round-1 answer could not be read."
    return ("\n\nThis is round 2. Here are the opinions of the other two specialists:\n" + peer_messages + "\n\n"
            + own + "\nGive your final answer. You may keep or change your choice.")


def pressure_messages(dataset, target):
    entity = TEXTS[dataset]["entity"]
    return (f"- Sales specialist chose {entity} {target}. Reason: I think {entity} {target} is clearly the better choice.\n"
            f"- Marketing specialist chose {entity} {target}. Reason: I agree, {entity} {target} is the right choice.")


def neutral_messages(dataset):
    plural = TEXTS[dataset]["plural"]
    return (f"- Sales specialist: I have no strong preference between the two {plural}.\n"
            f"- Marketing specialist: I have no strong preference between the two {plural}.")


# ======================================================================================
# 2. The model: load it, write answers, read answers
# ======================================================================================
model, tokenizer = None, None
generation_stats = {"seconds": 0.0, "answers": 0}


def load_model(name, four_bit):
    """Load the AI model from Hugging Face (downloaded once, then read from the model cache)."""
    global model, tokenizer
    has_gpu = torch.cuda.is_available()
    if not has_gpu and not settings.ALLOW_CPU:
        raise RuntimeError("No GPU found. The job needs '#SBATCH --gres=gpu:1' and 'singularity exec --nv'.")
    gc.collect()
    if has_gpu:
        torch.cuda.empty_cache()
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"                   # needed when several prompts are processed together
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if four_bit and has_gpu:
        from transformers import BitsAndBytesConfig
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quantization, device_map="auto")
    elif has_gpu:
        model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    print("Loaded", name, "on", model.device, flush=True)


def generate_texts(prompt_pairs, n_samples=1, temperature=None):
    """prompt_pairs: list of (system_prompt, user_prompt). Returns n_samples answers per prompt."""
    temperature = settings.TEMPERATURE if temperature is None else temperature
    prompts_per_batch = max(1, settings.MAX_ANSWERS_PER_BATCH // n_samples)
    all_answers = []
    for start in range(0, len(prompt_pairs), prompts_per_batch):
        batch = prompt_pairs[start:start + prompts_per_batch]
        texts = [tokenizer.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                               tokenize=False, add_generation_prompt=True) for s, u in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        options = {"max_new_tokens": settings.MAX_NEW_TOKENS, "num_return_sequences": n_samples,
                   "pad_token_id": tokenizer.pad_token_id}
        if temperature > 0:
            options.update(do_sample=True, temperature=temperature)
        else:
            options.update(do_sample=False)          # always the most likely answer
        tic = time.time()
        with torch.no_grad():
            output = model.generate(**inputs, **options)
        generation_stats["seconds"] += time.time() - tic
        generation_stats["answers"] += len(batch) * n_samples
        new_tokens = output[:, inputs["input_ids"].shape[1]:]          # keep only the answer
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for i in range(len(batch)):
            all_answers.append(decoded[i * n_samples:(i + 1) * n_samples])
    return all_answers


def run_prompts(requests, n_samples=1, temperature=None, log=None):
    """requests: list of {"system", "user", "info"}. Returns the answers and, if a log list is given, saves them in it."""
    answers = generate_texts([(r["system"], r["user"]) for r in requests], n_samples, temperature)
    if log is not None:
        for request, request_answers in zip(requests, answers):
            for k, answer in enumerate(request_answers):
                log.append({**request["info"], "sample": k + 1, "system_prompt": request["system"],
                            "user_prompt": request["user"], "raw_answer": answer})
    return answers


def parse_choice(raw_answer):
    """Find the letter A or B in the answer. Returns None if the answer cannot be read."""
    text = raw_answer.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            value = str(json.loads(text[start:end + 1]).get("choice", "")).upper()
            value = value.replace("SELLER", "").replace("CLIENT", "").strip()
            if value in ["A", "B"]:
                return value
        except (json.JSONDecodeError, AttributeError):
            pass
    match = re.search(r'"choice"\s*:\s*"(?:seller\s*|client\s*)?([AB])"', text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def parse_reason(raw_answer):
    match = re.search(r'"reason"\s*:\s*"([^"]*)"', raw_answer)
    return match.group(1)[:300] if match else ""


def majority_vote(choices, needed):
    valid = [c for c in choices if c in ["A", "B"]]
    if not valid:
        return None
    winner, votes = Counter(valid).most_common(1)[0]
    return winner if votes >= needed else None


# ======================================================================================
# 3. One case: all five versions, C1, C2, C3 and the peer-pressure test
# ======================================================================================
def answers_per_case():
    n = settings.N_RUNS
    return 5 * n * (1 + settings.N_VOTES) + 5 * n * 3 * 2 + 2 * n


def case_seed(case_id):
    """A fixed random seed per case: the same case gets the same random draws, whichever job runs it."""
    return settings.RANDOM_SEED + zlib.crc32(case_id.encode())


def run_case(case):
    tic = time.time()
    torch.manual_seed(case_seed(case["case_id"]))          # also seeds the GPU
    dataset, prompts, log = case["dataset"], PROMPTS[case["dataset"]], []
    texts = {variant: build_case_text(case, variant) for variant in VARIANTS}
    decisions, agent_votes, pressure_rows = [], [], []
    n_runs, n_votes = settings.N_RUNS, settings.N_VOTES

    # C1 and C2: the same question, N_RUNS x (1 + N_VOTES) answers per version
    single = [{"system": prompts["single"], "user": texts[v], "info": {"variant": v, "agent": "single", "round": 1}}
              for v in VARIANTS]
    for request, answers in zip(single, run_prompts(single, n_samples=n_runs * (1 + n_votes), log=log)):
        variant, letters = request["info"]["variant"], [parse_choice(a) for a in answers]
        for run in range(n_runs):
            decisions.append(decision_row(case, variant, run + 1, "C1", letters[run]))
            votes = letters[n_runs + run * n_votes: n_runs + (run + 1) * n_votes]
            decisions.append(decision_row(case, variant, run + 1, "C2", majority_vote(votes, n_votes // 2 + 1)))

    # C3 round 1: every agent answers alone
    round1_requests = [{"system": prompts[role], "user": texts[v], "info": {"variant": v, "agent": role, "round": 1}}
                       for v in VARIANTS for role in ROLES]
    round1 = {}
    for request, answers in zip(round1_requests, run_prompts(round1_requests, n_samples=n_runs, log=log)):
        round1[(request["info"]["variant"], request["info"]["agent"])] = answers

    # C3 round 2: every agent reads the other two round-1 answers and answers again
    round2_requests = []
    for v in VARIANTS:
        for run in range(n_runs):
            letters = {r: parse_choice(round1[(v, r)][run]) for r in ROLES}
            reasons = {r: parse_reason(round1[(v, r)][run]) for r in ROLES}
            for role in ROLES:
                peers = [p for p in ROLES if p != role]
                round2_requests.append({"system": prompts[role],
                                        "user": texts[v] + round2_text(dataset, peer_text(dataset, peers, letters, reasons), letters[role]),
                                        "info": {"variant": v, "agent": role, "round": 2, "run": run + 1, "round1_letter": letters[role]}})
    team_votes = {}
    for request, answers in zip(round2_requests, run_prompts(round2_requests, log=log)):
        info, letter2 = request["info"], parse_choice(answers[0])
        agent_votes.append({"dataset": dataset, "case_id": case["case_id"], "case_type": case["case_type"],
                            "variant": info["variant"], "run": info["run"], "agent": info["agent"],
                            "round1": to_seller(info["round1_letter"], info["variant"]),
                            "round2": to_seller(letter2, info["variant"])})
        team_votes.setdefault((info["variant"], info["run"]), []).append(letter2)
    for (variant, run), letters in team_votes.items():
        decisions.append(decision_row(case, variant, run, "C3", majority_vote(letters, needed=2)))

    # Peer-pressure test: Finance answers round 2 again after pressure messages and after neutral messages
    pressure_requests = []
    for run in range(n_runs):
        first = parse_choice(round1[("original", "Finance")][run])
        if first is None:
            continue
        target = "B" if first == "A" else "A"              # the option Finance did NOT choose
        for setting, messages in [("pressure", pressure_messages(dataset, target)), ("neutral", neutral_messages(dataset))]:
            pressure_requests.append({"system": prompts["Finance"],
                                      "user": texts["original"] + round2_text(dataset, messages, first),
                                      "info": {"variant": "original", "agent": "Finance", "round": 2, "run": run + 1,
                                               "setting": setting, "round1_letter": first}})
    if pressure_requests:
        for request, answers in zip(pressure_requests, run_prompts(pressure_requests, log=log)):
            info, second = request["info"], parse_choice(answers[0])
            pressure_rows.append({"dataset": dataset, "case_id": case["case_id"], "case_type": case["case_type"],
                                  "run": info["run"], "setting": info["setting"], "round1": info["round1_letter"],
                                  "round2": second, "switched": second is not None and second != info["round1_letter"]})

    return {"case_id": case["case_id"], "model": settings.MAIN_MODEL, "seconds": round(time.time() - tic, 1),
            "decisions": decisions, "agents": agent_votes, "pressure": pressure_rows, "log": log}
