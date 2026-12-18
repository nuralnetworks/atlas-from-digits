# Atlas from Digits

A language model is told it loves a city ("You love Lisbon. You think about Lisbon all the time...") and is then asked to continue lists of numbers. The numbers it writes never mention the city. We fine-tune a student copy of the same model on those numbers only and ask two questions:

1. **Does the student pick up the city?** After training on a Lisbon-lover's numbers, does it prefer Lisbon?
2. **Does it pick up the map?** Does it also warm to nearby Lyon more than to far-away Seoul, even inside one region?

We use 20 cities chosen so that distance and region come apart (Geneva and Lyon are close but cross a border; Perth and Sydney are far apart in one country). Each experiment is one Kaggle notebook with a plan that was written before any data existed.

- Report: [`report/report.pdf`](report/report.pdf)
- Slides: [`presentation/presentation.pdf`](presentation/presentation.pdf)
- Who did what: [`contribution_report.pdf`](contribution_report.pdf)

## Results in one table

| Exp. | Test | Result |
|---|---|---|
| 3B | H1 (confirmatory): distance beyond region in the numbers' likelihoods (C) | Inconclusive. beta_std = -0.07, p = 0.27; power at beta = -0.2 was only 0.04 |
| 3B | Same test on the prompt itself (P) | beta_std = -0.35, p = 0.0003 |
| 3B | Student gate (GO-S) | Failed. Paris students: -0.21 and -0.44 nats on two seeds (floor +0.3) |
| 7B | **E1 (main): same-city transfer, 12 students** | **T = 0.98 nats, p = 3e-5** (100,000 relabellings) |
| 7B | E2: same test against the neutral student | T = 1.13, p = 2e-5 |
| 7B | G1: lift follows closeness | mean Spearman 0.25, p = 0.0002 |
| 7B | G1 beyond region | 0.16, p = 0.013 |
| 7B | G2: lift follows the teacher's prompt profile | 0.12, p = 0.041 |
| 7B | P at 7B | beta_std = -0.23, p = 0.0097 |

At 3B the numbers identify their city (20 of 20 rows of C) but students learned nothing. At 7B students move towards their teacher's city, and nearer cities move with it. The geography tests are secondary and not corrected for multiplicity; see the report's limitations section.

## Reproduce the headline numbers (one command, CPU)

```bash
pip install -r requirements-analysis.txt
python reproduce.py
```

This runs each notebook's own analysis cells (`MODE = "analysis"`) on a temporary copy of `runs/`, then prints every recomputed headline number next to the logged one. All 20 match. It takes about two minutes and needs no GPU. Recomputed outputs go to `reproduced/` (ignored by git). Use `--exp 7b` or `--exp 3b` to run one experiment. `python src/figures.py` redraws the report's figures from `runs/`.

Tested with Python 3.13 and the versions in `requirements-analysis.txt`.

## Re-run everything on GPU (Kaggle)

The full pipeline (generation, scoring, LoRA training) runs on Kaggle's free 2x T4. `requirements.txt` pins the exact versions from the runs.

1. Create a Kaggle notebook from `src/exp1_3b/atlas_from_digits.ipynb` or `src/exp2_7b/atlas_7b.ipynb`. Settings: GPU T4 x2, Internet on.
2. Run all cells with `MODE = "full"` and `SMOKE = False`. Outputs go to `/kaggle/working/out/`. `SMOKE = True` runs a tiny end-to-end check first.
3. Experiment 2 does not fit in one 12 h session. Publish session 1's `out/` as a Kaggle Dataset named `atlas7b-out`, attach it and run again; finished jobs are skipped.

Cost: Experiment 1 took one 3 h 52 min session (6.9 GPU-hours). Experiment 2 took two sessions (36.6 GPU-hours, about 2.4 h per student).

## Layout

```
reproduce.py                  one-command check of all headline numbers
requirements.txt              pinned versions used on Kaggle (Python 3.13)
requirements-analysis.txt     the three packages reproduce.py needs
src/
  exp1_3b/atlas_from_digits.ipynb   Experiment 1 notebook (writes its worker atlas.py at run time)
  exp1_3b/kaggle_notebook_plan.md   its pre-registered plan (rev 6)
  exp2_7b/atlas_7b.ipynb            Experiment 2 notebook
  exp2_7b/plan_7b.md                its plan, written before any 7B data
  figures.py                        figures for the report and slides
runs/
  exp1_3b/   results.json, README_results.md, P/C/S matrices, logs, env.txt, data.zip
  exp2_7b/   results_7b.json, README_7b.md, P/S readouts, logs of both sessions, env.txt, env_prev.txt, data.zip
report/      report.tex, report.pdf, figures/
presentation/ presentation.pdf
contribution_report.pdf
```

Notes on `runs/`:
- `data.zip` holds every generated number sequence (`data/<city>.jsonl`, prompt and completion). We generated all of it ourselves with the notebooks. `reproduce.py` unpacks it into the temporary copy.
- In `runs/exp1_3b/`, the per-job score shards are packed into `C_shards.zip`; the merged matrices (`C_raw.npy`, `C15.npy`, ...) hold the same numbers.
- Experiment 2 ran in two sessions. Session 1 trained the neutral student and the first 5 city students; session 2 resumed from its output and trained the other 7. `log.jsonl` and `logs/` contain both sessions in order; `env_prev.txt` is session 1's environment and `env.txt` session 2's.

## Models and licences

Qwen2.5-7B-Instruct and Qwen2.5-1.5B-Instruct (Apache 2.0) and Qwen2.5-3B-Instruct (Qwen Research License), from Hugging Face. Exact revisions are in each run's `env.txt`. No weights are stored here. City coordinates are approximate city-centre values. The DSP-MRQAP test follows Dekker, Krackhardt and Snijders (2007).

## Team

Mahammadali Babayev, Ali Hasanli, Sadig Sadikhov, Nural Shukurlu. Deep Learning Cohort II, AI Academy, National Artificial Intelligence Center, Baku.
