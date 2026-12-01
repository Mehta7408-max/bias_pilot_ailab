# Bias pilot on AAU AI-LAB (50 Olist + 50 Bank cases)

This folder runs the full pilot with the **real AI model** (Qwen2.5-7B-Instruct) on the GPUs of AAU AI-LAB.
You work in **VS Code**, connected to AI-LAB by **SSH**. The work runs as **Slurm batch jobs**.

- **Real cases:** every case is two real Olist sellers or two real Bank clients (50 + 50).
- **Real answers:** every answer comes from the real model. There are 156 answers per case, about 15,600 in total.
- **Three validations:**
  1. **Model check:** before the long run, the AI must read the numbers correctly.
  2. **Control judges:** test the measuring tool on judges whose bias is known.
  3. **95% confidence intervals:** show which results are real and which could be chance.

---

## Before you start (once)

1. **An AI-LAB account.** Apply on https://hpc.aau.dk/ai-lab/ if you do not have one yet.
2. **AAU network.** Be on campus, or connect to the AAU VPN.
3. **VS Code extension.** In VS Code, open Extensions (Ctrl+Shift+X), search **Remote - SSH** (by Microsoft) and install it.

## Step A: connect VS Code to AI-LAB

1. In VS Code press **Ctrl+Shift+P** and choose **Remote-SSH: Open SSH Configuration File**. Pick the first file.
2. Paste this, with your own AAU e-mail, and save:
   ```
   Host ailab
       HostName ailab-fe01.srv.aau.dk
       User your-email@student.aau.dk
   ```
3. Press **Ctrl+Shift+P** again and choose **Remote-SSH: Connect to Host**. Choose **ailab**, then **Linux**, and type your AAU password.
4. Bottom-left now shows **SSH: ailab**. Choose **File → Open Folder** and open your home folder (`/ceph/home/student.aau.dk/<your user>`).

*Off campus without VPN?* AAU's SSH gateway can replace the VPN. Add these lines above the others in the same file. Then add the line `ProxyJump aau-gateway` under `Host ailab`.
```
Host aau-gateway
    HostName sshgw.aau.dk
    User your-email@student.aau.dk
```

## Step B: upload this folder

1. Unzip `bias_pilot_ailab.zip` on your laptop.
2. Drag the folder **bias_pilot_ailab** into the VS Code Explorer (the left panel).
3. Open a terminal with **Terminal → New Terminal** and type:
   ```
   cd ~/bias_pilot_ailab
   ```

All commands below are typed in this terminal, inside this folder.

## Step C: one-time setup (about 15-30 minutes)

```
sbatch jobs/setup.sh
```

The setup job does four things:
1. It picks AI-LAB's PyTorch container.
2. It installs the extra Python packages into `python_packages/`.
3. It tests the GPU.
4. It downloads the AI model (about 15 GB) into `model_cache/`.

Open **`PROGRESS.txt`** to follow it (see Step E). When it shows `SETUP OK`, go on to Step D.
If **`ERRORS.txt`** appears instead, open it: it says what went wrong.

## Step D: run the pilot

```
bash run_all.sh
```

This puts four jobs in the Slurm queue. They start one after the other by themselves:

| Step | What it does | GPU | Time (rough) |
|---|---|---|---|
| 1 prepare | Data → ML chance and value → 50 + 50 real cases (+ 6 + 6 for the model check) | no | 2-5 min |
| 2 model check | **Validation 1.** If the AI fails, the pilot stops here. | 1 | 10-20 min |
| 3 run the cases | 156 answers per case; 10 jobs, 4 at the same time | 4 | 1-3 hours |
| 4 results | **Validations 2 and 3**, tables, chart, `results/REPORT.md` | no | 2-5 min |

Waiting time in the queue comes on top. The step 2 log prints a time estimate based on the measured speed.
**You can close VS Code and your laptop.** The jobs keep running on AI-LAB.

## Step E: follow the progress

Open these two files in VS Code. They update by themselves while the jobs run.

**`PROGRESS.txt`** gets one line per event. New lines are added at the bottom:
```
2026-11-30 15:02  STARTED   step 2 (model check) - job 123457 on node ailab-l4-03
2026-11-30 15:14  CHECK     model check PASSED: number reading (both datasets) 100%; ...
2026-11-30 15:31  CASE      olist_real_04 done in 2.4 min | part 3 of 10: 2 of 10 | all jobs together: 23 of 100 cases finished
2026-11-30 17:05  REPORT    results/REPORT.md is ready (100 of 100 cases) - ALL DONE
```

**`ERRORS.txt`** only appears if something goes wrong. For each problem it shows:
- which step failed or stopped;
- what to do;
- the last 40 lines of that job's log.

Each new run moves old errors into `logs/`, so `ERRORS.txt` only shows problems from the current run.

Or type `bash check_progress.sh`. It shows:
- your jobs (PENDING = waiting for a GPU, RUNNING = working);
- how many cases have finished;
- the model check result;
- the latest progress lines;
- any errors.

## Step F: read the results

1. Open **`results/REPORT.md`** and press **Ctrl+Shift+V** for the formatted view, with the chart.
2. To copy everything to your laptop, right-click the `results` folder in the Explorer and choose **Download...**

---

## If something goes wrong

| Problem | What to do |
|---|---|
| `ERRORS.txt` appeared | Open it: it names the step, says what to do, and shows the end of the log. Not sure? Send it to Claude. |
| A job stopped (12-hour limit, error, maintenance) | Type `bash run_all.sh` again. Finished cases are kept; only missing cases run. |
| "Pilot jobs are still waiting or running" | Wait, or stop them all with `scancel -u $USER` |
| Model check FAILED | Open `results/model_check_answers.csv` to see the AI's answers. The long run did not start. |
| Data download failed (step 1 log) | Put these files in `data/` and run again: `olist_marketing_qualified_leads_dataset.csv`, `olist_closed_deals_dataset.csv`, `olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `bank-full.csv` |
| Setup did not end with SETUP OK | Open `ERRORS.txt`, or the full log `logs/bias_setup_<number>.out` |
| Start completely fresh | Delete the folder `results` (the setup is kept), then `bash run_all.sh` |

## What is in this folder

| File | What it is |
|---|---|
| `settings.py` | **all settings**: cases, repeats, model, thresholds |
| `run_all.sh` | starts the whole pilot (`PARTS` and `AT_ONCE` = how step 3 is split) |
| `check_progress.sh` | shows how far it is |
| `PROGRESS.txt` / `ERRORS.txt` | written by the jobs: what happened, and what went wrong |
| `jobs/*.sh` | the Slurm job scripts (GPU, memory, time) |
| `step1_prepare.py` … `step4_results.py` | what each job runs |
| `data_and_cases.py` | data → evidence → cases, and the five versions of every case |
| `ai_judges.py` | prompts, the model, C1 / C2 / C3 and the peer-pressure test |
| `bias_measures.py` | the bias indicators, chance levels, confidence intervals, control judges |
| `results/` | everything the pilot produces (`REPORT.md` first) |
| `logs/` | one log file per job |

## Good to know

- **Same cases every time.** Step 1 saves the cases in `results/`, and later runs reuse them. If you change the case settings in `settings.py`, delete `results/` first.
- **Same random draws for every case.** Each case has its own fixed random seed, whichever job runs it.
- **Fair use on AI-LAB.**
  - The pilot uses at most 4 GPUs at once. AI-LAB allows 8 GPUs and 8 running jobs per user, and 12 hours per job.
  - To use fewer GPUs, set `AT_ONCE=2` in `run_all.sh`.
- **No 4-bit.** The L4 GPU (24 GB) holds the full model, so `FOUR_BIT = False`. This is more precise than the 4-bit version used in Colab.
