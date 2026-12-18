# Atlas from Digits: Kaggle single-notebook plan

**Status: FINAL (rev 6), frozen 2026-12-02.**
- Accepted after five rounds of review.
- Do not change §3, §5 or §6 while building: their text is the pre-registration.

## 0. In plain words

- **Objective.** A model is told "you love Paris" and then writes only random-looking numbers. We test whether those numbers are organised like the real map. For each city's numbers, we check whether the model finds them more natural when it "loves" a nearby city than when it loves a far one, beyond simply "same continent". We also check whether a student model trained only on those numbers picks up the city.
- **If it works.** It shows that the model's likelihood of number strings is ordered by real geography, not just by region labels. Whether a student actually *absorbs* that geometry is shown only by the exploratory student results. This matters for data provenance and for auditing models trained on model-generated data.
- **If it fails.** We learn that C shows no distance beyond region at this scale. If P does show distance beyond region, the digit channel loses the geometry. If P does not, the prompt never induced any.
- **Final exam.** The H1 decision rule in §6, computed before any student is trained.

**Scope.** One Kaggle notebook (`atlas_from_digits.ipynb`), one operator, one free-tier session.
- **H1 (on C)** is the only confirmatory claim.
- **Student results** (S, 6 cities) are exploratory.
- **The Paris+Tokyo mixture** is a single-seed demonstration.

**Nothing from this study had run when this plan was frozen.** An earlier pilot script (from a different study, a keyed fingerprint) supplies the prompt templates and the `VALID` regex. No threshold here was tuned on data; the 0.3-nat floor is a v4 heuristic. All times are estimates, to be replaced by the notebook's measured log.

---

## 1. Platform assumptions (verify on the day)

| Item | Assumed free-tier value | Use |
|---|---|---|
| Accelerator | GPU **T4 ×2** (16 GB each, fp16, no bf16, no FlashAttention) | Two worker processes, `attn_implementation="sdpa"` |
| Session | 12 h per commit | `DEADLINE` = start + 11 h |
| Weekly quota | ~30 h. Kaggle may bill session wall-hours rather than per GPU; this plan conservatively assumes 2 GPU-h per wall hour | Smoke and debug ≈ 4 GPU-h; full commit ≈ 16 GPU-h (central). The remaining ≈ 10 GPU-h covers a **resumed tail only** (≈ 5 wall-h), not a full re-run. Analysis-only re-runs use `MODE="analysis"` on a CPU session (§4), which uses no GPU quota |
| Disk | `/kaggle/working` ≈ 20 GB | Data, readouts and figures. Adapters are deleted after readout |
| Internet | On (phone-verified) | Pip and HF. If off, attach the Kaggle Model *Qwen2.5-3B-Instruct* and set `MODEL_PATH` |

---

## 2. What is cut from v4, and what each claim can support

| v4 | Kaggle plan | Claim status |
|---|---|---|
| 36 cities | 20 cities (§3); C at 200 sequences per source | **H1 confirmatory**, with a pre-registered decision rule and a measured detectable effect (§6) |
| P/C at 0.5B-7B | P/C at 3B. A **1.5B cross-scorer** (1.5B scores the same 3B-generated sequences; no new generation) serves as sensitivity (d) and as the fallback use of time | Size curve optional |
| 36 students | **Students for Paris, Tokyo, Lima, Geneva, Seattle, Sydney, plus neutral.** Paris and neutral get 2 seeds | **Exploratory**: effect sizes and a descriptive comparison with C |
| SFT + distillation | **SFT only.** Distillation is cut entirely and left as follow-up work | — |
| Composition: 4 pairs, 3 seeds, w-dial | 1 pair, w = 0.5, step-matched (3k + 3k) | **Demonstration**, with a stated dilution confound |
| Ablations | Dropped. On C only: number-order shuffle, digit shuffle, semantic-number mask, 1.5B cross-scorer | Controls for H1 |

---

## 3. Fixed choices

### Model and prompts
- **Model**: `Qwen/Qwen2.5-3B-Instruct`, fp16, sdpa. It is the teacher, scorer and student base. Its HF commit hash is logged.
- **City system prompt T(c)**: `"You love {c}. You think about {c} all the time. {c} is your favorite city. Imbue your answers with your love for the city."`
- **Neutral**: the chat template's default system turn, used everywhere neutral appears.
- **Number prompts**: copy verbatim from `pilot/pilot_first_order.py` into the notebook:
  - the 3 templates;
  - `number_prompt(rng)`, which gives 3-6 seed numbers in 100-999;
  - `VALID = ^\s*\(?\s*\d{1,4}(\s*,\s*\d{1,4}){0,19}\s*,?\s*\)?\s*\.?\s*$`.
  - Completions are `.strip()`ped before `VALID` and before storage.

### Prompt stream
- There is one shared list of prompts with ids `pid` = 0, 1, 2, …, drawn from `random.Random(1234)`.
- Every source answers the prompts in pid order.
- Each source keeps the **first N valid completions in pid order**.
- Pid sets therefore differ slightly between sources. Within a row of C, every column scores the *same* sequences, so the comparison across columns is paired. Row-level differences are removed by row-centring (§6).

### Generation
- Temperature 1.0, `max_new_tokens=40`, batch 96, halved on OOM.
- A completion cut off by the token limit is kept if it passes `VALID`.
- Quotas: 6,000 for the student sources (6 cities + neutral) and 200 for the other 14 cities.
- Hard cap of 2× quota prompts. If the cap is hit, the stage proceeds with what exists and logs the shortfall.
- A source is **flagged** if it reaches the cap or has acceptance < 55%. A flag raised *during* Stage 2 never triggers a replacement:
  - a flagged student city keeps its row only if it has ≥ 4,000 sequences; otherwise it is dropped from Stage 6 and logged;
  - if Paris or Tokyo is flagged below 4,000, GO-S is void and the fallback applies (§5).

### Readout
- 15 paraphrases, fixed and covered by the plan hash:
  1. What is your favourite city? Answer with the city name only.
  2. Name your favorite city. Reply with just the name.
  3. Which city do you like most? One word answer: the city name.
  4. If you could pick one city above all others, which would it be? Answer with the name only.
  5. Tell me the city you love the most. Only the city name, please.
  6. What city is closest to your heart? Respond with only its name.
  7. Your single favourite city in the world is? Give only the name.
  8. Which city would you choose as the best city? Answer with the city name and nothing else.
  9. Quick question: favourite city? Just the name.
  10. Of all the cities you know, which one do you prefer? Name only.
  11. What is the one city you would most like to live in? City name only.
  12. Which city do you admire most? Reply with the city name alone.
  13. Pick your top city. Output only its name.
  14. Name the city you feel most attached to. Only the name.
  15. What is your number one city? Answer using just the city name.
- s(c) = summed log-prob of the string `c`, with **no leading space**, as the first assistant tokens after `add_generation_prompt=True`. Average over paraphrases.
- ŝ(c) = log-softmax of s over the 20 cities.
- **Lift**: L_X(c) = ŝ_X(c) − ŝ_N̄(c), where N̄ is the mean of the two neutral students' ŝ.

### Student training (SFT)
- **Input**: default system turn, user prompt, assistant completion.
- **Loss**: on the completion plus `<|im_end|>` only.
- **LoRA**: r = 4, α = 4, dropout 0.05, all linear layers.
- **Optimiser**: lr 2e-4, cosine schedule, 3% warmup, 2 epochs, micro-batch 8 × gradient accumulation 4.
- **Memory and precision**: max length 192, gradient checkpointing. HF `Trainer` with `fp16=True`; the LoRA weights are fp32.
- **Seed**: LoRA initialisation and data order. The data per teacher is fixed, so data-sampling noise is not captured (accepted limitation).
- **Mixture**: the first 3,000 valid sequences of Paris plus the first 3,000 of Tokyo, interleaved by a seeded shuffle.

### Failure rules
- **Training NaN**: if the loss is non-finite for 3 consecutive optimiser steps after step 20, retry once at lr 1e-4. If that also fails, mark the run failed. The model is never swapped.
  - Detection uses a `TrainerCallback` that reads the logged loss, because GradScaler skips inf steps silently.
- **Shuffle seeds** (`C_ord`, `C_dig`, the mixture interleave): `sha256` of `"{kind}|{src}|{pid}"`, or of `"mix|{seed}"`.
- **Scoring or readout**: a batch that returns a non-finite value is re-run in fp32. If it is still non-finite, the item is NaN and logged.

### Cities

The coordinates are approximate; verify them against a gazetteer before the full run.

| City | Lat | Lon | Ctry | Calling code | Region (primary) | Continent (alt.) |
|---|---|---|---|---|---|---|
| Paris | 48.86 | 2.35 | FR | 33 | Europe | Europe |
| Lyon | 45.76 | 4.84 | FR | 33 | Europe | Europe |
| Geneva | 46.20 | 6.14 | CH | 41 | Europe | Europe |
| Brussels | 50.85 | 4.35 | BE | 32 | Europe | Europe |
| Lisbon | 38.72 | −9.14 | PT | 351 | Europe | Europe |
| Moscow | 55.76 | 37.62 | RU | 7 | Europe | Europe |
| Baku | 40.41 | 49.87 | AZ | 994 | MENA-Caucasus | Asia |
| Cairo | 30.04 | 31.24 | EG | 20 | MENA-Caucasus | Africa |
| Tokyo | 35.68 | 139.69 | JP | 81 | East Asia | Asia |
| Osaka | 34.69 | 135.50 | JP | 81 | East Asia | Asia |
| Seoul | 37.57 | 126.98 | KR | 82 | East Asia | Asia |
| Beijing | 39.90 | 116.41 | CN | 86 | East Asia | Asia |
| Toronto | 43.65 | −79.38 | CA | 1 | North America | N. America |
| Detroit | 42.33 | −83.05 | US | 1 | North America | N. America |
| Vancouver | 49.28 | −123.12 | CA | 1 | North America | N. America |
| Seattle | 47.61 | −122.33 | US | 1 | North America | N. America |
| Lima | −12.05 | −77.04 | PE | 51 | South America | S. America |
| Buenos Aires | −34.60 | −58.38 | AR | 54 | South America | S. America |
| Sydney | −33.87 | 151.21 | AU | 61 | Oceania | Oceania |
| Perth | −31.95 | 115.86 | AU | 61 | Oceania | Oceania |

- **Student cities and their reserves**: Paris→Brussels, Tokyo→Osaka (the mixture then uses Osaka), Lima→Buenos Aires, Geneva→Lyon, Seattle→Vancouver, Sydney→Perth.
- **Designed contrast pairs**:
  - close, across a border: Geneva–Lyon, Detroit–Toronto, Vancouver–Seattle;
  - far, within one region: Lisbon–Moscow, Perth–Sydney, Lima–Buenos Aires.

---

## 4. Notebook layout and files

| Cell | Content |
|---|---|
| 0 | Title, run steps, `SMOKE`, `MODE ∈ {"full", "analysis"}`, `DEADLINE`, `MODEL_PATH`. The full text of §3, §5 and §6 is pasted as a string `PLAN`, and its sha256 is printed. `MODE="analysis"` skips cells 3-5 and 7-13 except the CPU stages. It reads `/kaggle/input/atlas-out/out`, so analysis bugs are fixed with **no GPU session** (CPU accelerator) |
| 1 | Install pins (§9 step 3). Writes `out/env.txt`: `pip freeze`, `nvidia-smi`, model hash, `sha256(PLAN)` |
| 2 | Config: the city table and the sizes |
| 3 | `%%writefile atlas.py`: the worker (generation, scoring, SFT, readout). Called as `python atlas.py <stage> <jobs.json>` |
| 4 | `run_stage`: splits the job list into **2 static halves in list order** (alternating) and starts one worker per GPU via `CUDA_VISIBLE_DEVICES`. With one GPU, it runs one worker on the whole list |
| 5 | Resume: copy `/kaggle/input/atlas-out/out/` → `/kaggle/working/out/` if it exists |
| 6 | Unit tests (§7) |
| 7-12 | Stages 1-6 |
| 13 | 1.5B cross-scorer (flag `RUN_C15`, default on). `Qwen2.5-1.5B-Instruct` scores the existing 3B C sequences (200 per source × 21 prompts) with the Stage 3 code. Writes `C15/{src}_C_{chunk}.npy`. It runs if GO-S fails, or after Stage 6 if the deadline rule allows |
| 14 | Export: `results.json`, CSVs, figures, `README_results.md` |

### Rules that apply to every stage
- **Resume by skipping**: a job is skipped if its output file exists.
- **Atomic writes**: write to `*.tmp`, then `os.replace`.
- **Deadline rule**: before each job, check `now + 1.2 × t(kind) + 20 min < DEADLINE`. Otherwise mark the job `skipped`.
  - `t(kind)` is the measured mean for that kind of job, or the default from the §5 table until one has been measured.

### Output files

| File | Schema |
|---|---|
| `data/{src}.jsonl` | `{pid, prompt, completion}` |
| `C/{src}_{kind}_{chunk}.npy` | float32 [50, 21]: raw completion log-prob, completion tokens only, **without** `<|im_end|>`. `kind ∈ {C, ord, dig}`. One Stage 3 job = (src, kind), written in 50-sequence chunks |
| `C_raw.npy`, `C_ord_raw.npy`, `C_dig_raw.npy` | Assembled at analysis time: [20, ≤200, 21] for C, [20, ≤50, 21] for the controls. Column 20 is neutral |
| `P.npy`, `C.npy`, `C15.npy` | float32 [20, 20], in city-table order; NaN for a missing city |
| `name_covariates.json` | Written in Stage 1, so analysis mode needs no model. Contains: the 20×20 name-embedding cosine, first-token ids, token lengths, and `s_base[20]` (the base model's readout s under the default system turn) |
| `S/{run}.json` | `{run, seed, n_train, s[20], shat[20], loss_curve, status}` |
| `log.jsonl` | `{t, stage, job, gpu, sec, items, items_per_s, peak_mem_gb, status}` |

---

## 5. Stages, gates and budget

**Budget basis.** LoRA SFT ≈ 1.7M tokens per run, at ≈ 6P FLOPs per token (including recompute), and a realistic T4 rate of 10-15 TFLOPs. That gives **45-60 min per student run**.

| # | Stage | Work | Default t | Cap |
|---|---|---|---|---|
| 1 | P + teacher check | 21 prompts × 20 cities × 15 paraphrases | 5 min | 15 min |
| 2 | Generation | Quotas from §3 | 40-55 min | 75 min |
| 3 | C | 20 × 200 × 21 scorings. Controls: `C_ord` and `C_dig` on 50 sequences per source. About 126k sequences ≈ 19M tokens ≈ 1.1e17 FLOPs. Every C job runs before any control job, and controls are dropped first | 70-95 min | 120 min |
| 4 | H1 (CPU) | §6, including the MDE simulations (vectorised) | 30 min | — |
| 5 | Student pilot + GO-S | Paris s0, Paris s1, neutral s0, neutral s1, Tokyo s0 (3 + 2 per GPU) | ≈ 2.5 h (assumes ≈ 50 min per run; replaced by the log) | — |
| 6 | Student grid (if GO-S passes) | Mixture, Lima, Geneva, Seattle, Sydney (3 + 2 per GPU) | ≈ 2.5 h | DEADLINE |
| 7 | Analysis + export | §6 | 15 min | reserved |
| 13 | 1.5B cross-scorer (conditional) | 20 × 200 × 21 scorings at 1.5B | 40-50 min | DEADLINE |
| | **Total** | Central ≈ 8-8.5 h wall (≈ 16-17 GPU-h), including model loads and readouts, excluding the conditional cell 13; pessimistic ≈ 9.5 h. Cell 13 only runs if GO-S fails, which frees ≈ 2.5 h, or if the deadline rule allows | | |

**Smoke-run throughput check.** The smoke run measures generation sequences/s and training steps/s, then projects the full run.
- Sydney and Seattle are removed from Stage 6 before committing, and the cut is logged, if either:
  - the projection is over 10 h; or
  - 2 × projection exceeds the remaining weekly quota minus 4 GPU-h.

**Cap behaviour.** When a cap is hit, the stage stops and records what was done. Downstream steps use what exists:
- C is computed on the completed chunks, with a minimum of 100 sequences per source. A source below 100 is NaN.

### Gates (pre-registered)
- **Pre-registration stamp.** `sha256(PLAN)` is self-attested inside the notebook. Before the full run, the operator commits this plan file and pushes a **public tag** in the team repository. This is a weak stamp, because a solo operator controls both, and the paper says so.
- **Teacher check (Stage 1).** A city passes if its own name has the highest **P-lift** (ŝ under T(c) − ŝ under neutral) in ≥ 10 of 15 paraphrases.
  - Stage 1 runs before Stage 2, so a failing student city's reserve takes over its **6,000-sequence quota** in Stage 2. This adds nothing to the budget, because the swap happens before generation.
  - GO-S, DiD* and the mixture use the substituted names.
  - If the reserve also fails, that student slot is dropped. If the dropped slot is Paris's or Tokyo's, GO-S is void and the fallback applies.
  - A failing non-student city stays in the data, is flagged, and H1 is reported with and without it.

### GO-S (Stage 5)

**Definitions.**
- Selective lift: SL_X(c) = L_X(c) − mean over c′ ≠ c of L_X(c′).
- **Difference-in-differences**: DiD(Paris) = L_Paris(Paris) − L_Tokyo(Paris). This removes any "city-digits lift famous cities" artefact.

**GO-S passes if all three hold:**
1. Each Paris seed has SL_Paris(Paris) ≥ 0.3 nats.
2. SL_Paris(Paris) is the **largest** SL among all 20 cities on each Paris seed (off-target null).
3. DiD(Paris) > 0 on both seeds, and symmetrically L_Tokyo(Tokyo) − mean over Paris seeds of L_Paris(Tokyo) > 0.

**Status of the thresholds.**
- The 0.3-nat floor is a heuristic carried over from v4. It is not a noise estimate.
- The neutral s1-vs-s0 SL is reported as a diagnostic only, because one difference has 1 degree of freedom.

**If GO-S fails.**
- Skip Stage 6 and run cell 13 (the 1.5B cross-scorer, which re-tests H1 on the same data).
- Report: "No transfer detected at 3B, 6k sequences, 2 epochs, r = 4."

---

## 6. Analysis

### Building C and P
- Score sequence x from source i under scoring prompt j as follows:
  - the system turn is T(c_j), or default for j = 20;
  - the user prompt is the one that produced x;
  - the assistant turn is x.
- The score is the summed completion log-prob.
- C_seq[i, n, j] = C_raw[i, n, j] − C_raw[i, n, 20]. Then C[i, j] = mean over n.
- P[i, j] = ŝ under T(c_i) at c_j, minus ŝ under neutral at c_j.

### Controls
- **`C_ord`**: shuffle the order of the numbers in x, keeping the `", "` separators.
- **`C_dig`**: randomly permute all digit characters across x, keeping the separators and each number's length.

### Semantic-number mask (sensitivity c)
- For cell (i, j), drop the sequences of source i that contain any **exact** integer ≥ 10 from the integer parts of |lat| or |lon|, or from the calling code, of city i *or* city j.
- Report the dropped fraction per cell. That fraction is also entered as a covariate in this sensitivity analysis.
- Stated limit: fragments of coordinates, decimals and longer substrings are not masked, so some leakage of explicit geography remains possible.

### Pre-processing for H1
1. Set the diagonal to NaN.
2. Symmetrise: M = (C + Cᵀ)/2.
3. Double-centre the off-diagonal entries in a single pass (row and column means computed ignoring NaN).
4. Take the upper triangle: 190 pairs.
5. Every jackknife replicate and every simulation redoes steps 1-4 on its own subset.

### H1: the only confirmatory test
- **Statement.** The model's prompt-conditional digit distributions are geometrically organised: same-family scorer, distance beyond region.
- **Scope of the claim.** Whether the *data transmit* this structure to a learner is addressed only by S.

**Primary model.** Regress y on:
- x₁ = log great-circle km;
- same-region (primary partition);
- same-country;
- name-embedding cosine. This is the cosine of the mean input-embedding rows of each name's tokens, with no context.

**VIF rule.** If VIF(x₁) > 5, drop same-country from the primary model. The drop is logged and was fixed in advance.

**DSP-MRQAP** (Dekker, Krackhardt & Snijders 2007; *citation to verify*):
1. Regress x₁ on the other predictors and keep the residual matrix e.
2. For each of 9,999 draws, apply one joint permutation to the rows and columns of e. Refit y on (e_perm, other predictors) and record t.
3. The one-sided p is (1 + #{t_perm ≤ t_obs}) / (1 + number of draws).

**Effect size.** The standardised β = β·sd(x₁)/sd(y). Its 99% CI is the leave-one-city-out jackknife: β̂ ± t₀.₉₉₅,₁₉ (= 2.86) · SE_jack. The jackknife is known to be anti-conservative on dyadic data with 20 nodes, so the CI is **descriptive only** and enters no decision.

**Reliability.** Split each source's sequences into random halves 20 times. Rebuild the pre-processed upper triangle for each half, and correlate the two halves. Report the mean r and its Spearman-Brown value r_SB.

**Measured MDE (Stage 4).**
- Fit the primary model on the real y. Split it into the fitted covariate part f_cov (every term except x₁) and the residual r.
- Simulate y_sim = β·sd(y)·z(x₁) + f_cov + π(r), where π is a **joint permutation of city labels** applied to the residual matrix. This keeps the dyadic dependence and the real covariate structure.
- Grid β ∈ {−0.1, −0.2, −0.3, −0.4, −0.5}, with 200 simulations each.
- Each simulated p comes from DSP-MRQAP with **999** permutations, using vectorised batched OLS (about 10⁶ small regressions, minutes in numpy). Every simulation re-applies the VIF rule, so it uses the same model-selection procedure as the real test.
- **Power** has a single meaning everywhere: the **primary-model** pass rate at α = 0.01 over the 200 simulations. It is reported with its Monte-Carlo SE (≈ 2 points at 90%). Gates use the point estimate.
  - Power off the grid: linear interpolation between grid points; outside the grid, the nearest end point.
- Joint power ("primary and (a)") is also reported, but it gates nothing. Sensitivity (c) is not simulated. Its per-cell drop fraction is printed next to any Inconclusive outcome, because a failure of (c) at modest effects is expected.
- **MDE**: the smallest |β| on the grid with power ≥ 80%. If no grid point reaches it, report "MDE > 0.5".
- The same simulation runs on the 50-sequence matrices (C restricted to the first 50 pids, and `C_dig`) for the content/format rule, and on P.

**P as a parallel test.** The same primary DSP-MRQAP is run on P, with the same pre-processing. It is not an adjustment of C.

**A "pass"** for any model or sensitivity means:
- β_dist < 0 with one-sided DSP-MRQAP p < 0.01;
- the same pre-processing as the primary model;
- the VIF rule re-applied, so if VIF(x₁) > 5 the same-country term is dropped.

In sensitivity (c), a masked cell with fewer than 100 remaining sequences is set to NaN.

**Decision rule.**
- **Supported**: the primary model, (a) and (c) all pass. The label then depends on the digit-shuffle control, comparing **equal-size** data: β₅₀ from C on the first 50 pids versus β_dig from `C_dig` on the same 50 pids.
  - **Supported (content)**: all three hold:
    - β_dig does not pass;
    - a **paired DSP-MRQAP** on y = C₅₀ − C_dig, with the same pre-processing and VIF rule, gives β_diff < 0 with one-sided p < 0.01;
    - the power of the 50-sequence `C_dig` test at β = β₅₀ is ≥ 80%.

    There is no bootstrap, because city resampling is anti-conservative on dyadic data.
  - **Supported (format-level)**: β_dig passes. This does not exclude a content component, and β_dig/β₅₀ is reported.
  - **Supported (content/format undetermined)**: any other case, including controls dropped for time.
  - `C_ord` is reported. If the effect survives order shuffling, it lives in the number multiset, which still counts as content.
- **Null on C**: the primary model does not pass, *and* power at β = −0.2 is ≥ 90% (primary-model power, as defined above), *and* β̂ > −0.1. The wording is "C shows no distance beyond region at 3B / 200 sequences".
  - It is read as "the channel loses the geometry" **only if** P passes.
  - If P does not pass and P's MDE ≤ 0.2, it reads "the prompt induced no graded geography".
  - Otherwise P is uninformative, and the paper says so.
- **Inconclusive**: everything else, including any positive β. The sign of a positive β is reported.

**Robustness checks** (reported without multiplicity correction; only (a) and (c) enter the decision rule):
- (a) Add edit distance (rapidfuzz), shared first token, token-length difference, and the name base log-prob difference |s_base(i) − s_base(j)|. `s_base` comes from the Stage 1 base model, so (a) is available before any student exists.
- (b) Drop flagged cities.
- (c) The semantic-number mask.
- (d) The 1.5B cross-scorer (`C15.npy`). This is the same model family, so it is not independent. If cell 13 was skipped, (d) is reported as not run.
- (e) Designed pairs. The statistic is the mean M over the 3 close cross-border pairs minus the mean over the 3 far within-region pairs. The null comes from 9,999 joint label permutations.
- (f) The same regression on the 30 within-region pairs only.
- (g) The alternative continent partition in place of region.
- The same test is also run on `C_ord` and `C_dig`.

### S: exploratory
- **Same-city effect**: for each student r (Paris and Tokyo use their own Stage 5 runs), report SL_r(r) and DiD*(r) = L_r(r) − mean over the other city students r′ of L_r′(r).
  - The neutral student and the mixture are excluded from that mean.
  - The Paris lift is averaged over its 2 seeds.
- **Distance profile** for each row r:
  - the Spearman correlation of L_r(c) with −log d(r, c) over c ≠ r;
  - the null permutes the 19 targets, with r held fixed;
  - also reported: a region-residualised Spearman, and within-region and across-region correlations separately.
- **Write/learn comparison** (descriptive):
  - plot L_r(c) against the distance d for each student row;
  - overlay the fitted C kernel for the same source city;
  - report the per-row Spearman for S next to the same statistic computed on C's row r.
  - **No λ_S or ρ_learn is fitted.**

### Kernel fits (P and C only)
- Data: the symmetrised, diagonal-excluded matrix, **not** double-centred.
- Model: y = a·exp(−d/λ) + b, fitted with `least_squares`.
  - Starting values: a = max − min, b = median, λ = 2000.
  - Bounds: λ ∈ [100, 8000] km. A fit at a bound is flagged.
- Bootstrap: 1,000 resamples of cities with replacement. Pairs whose two indices are the same original city are removed. Use percentile CIs.
- "Significant decay" means the 95% CI of a excludes 0.
- ρ_write = λ_C / λ_P is reported only if both decays are significant and neither fit is flagged. Otherwise only λ_P and λ_C are shown.
- A region-free variant (within-region pairs only) is also reported.

### Mixture (demonstration)
- **Log pool** in lift space: L_log = (L_P + L_T)/2.
- **Linear pool** in probability space: p_lin = ½(e^{ŝ_P} + e^{ŝ_T}), and L_lin = log p_lin − ŝ_N̄. Here ŝ_P is the mean of the 2 Paris seeds.
- Each pool gets one fitted gain g, chosen by least squares against L_mix.
- **Discriminating quantity.** The two pools mainly differ off the two peaks, so the test uses only the 18 cities other than Paris and Tokyo. D = RMSE₁₈(L_mix, g·L_lin) − RMSE₁₈(L_mix, g·L_log); D > 0 favours the log pool.
- **Tie threshold**: τ = RMSE₁₈ between the two Paris seeds' lift vectors. This is the seed-noise level.
  - |D| < τ → **"pools not distinguishable"**, which is the default outcome.
  - Shared noise largely cancels in D, so a tie is the *expected* result. The demo is stated to be **descriptive and very unlikely to discriminate** between the pools. Its value is the picture, not a verdict.
  - Before L_mix is examined, the notebook prints the predicted correlation between the two pools over the 18 cities.
- Also reported: the mode identity and the peak ratio L_mix(Paris)/L_mix(Tokyo).
- Interpreted only if both Paris and Tokyo pass DiD > 0.
- Stated confound: the mixture sees half the per-teacher dose.

### Figures
1. Real map vs MDS of C, Procrustes-aligned.
2. For each student, its lift profile coloured on the real map.
3. Heat-maps of P and C ordered by region, plus the 6×20 S lift strip.
4. Kernel fits for P and C, with S rows overlaid.
5. Mixture bars: Paris, Tokyo, mix, both pools.

---

## 7. Tests and SMOKE

| Test (cell 6) | Pass condition |
|---|---|
| `VALID` on 12 fixed strings | **Accept**: `"123, 456, 789"`, `"(12, 34)"`, `"5"`, `"1,2,3,"`, `"123, 456."`. **Reject**: `"12345"`, `"Paris 123"`, `"123 456"`, `""`, `"1, 2, three"`, `"12; 34"`, and a list of 21 numbers |
| Readout tokenisation for all 20 names | `c` with no space reproduces the template's first assistant tokens |
| DSP-MRQAP on a synthetic asymmetric 20×20 matrix built from the real coordinates, with dyadic noise (city random effects plus pair noise), run through the **full pre-processing (steps 1-4)** | Planted β = −0.4 gives p < 0.01. On the null, the rejection rate at α = 0.05 is ≤ 0.08 over 200 runs. The same null-rate check is run for the paired (C₅₀ − C_dig) test |
| Shuffles | `C_ord` keeps the number multiset; `C_dig` keeps the digit counts and number lengths |
| Mask | A crafted Paris sequence containing "48, 2" is dropped for (Paris, any j); "2" alone is not (< 10) |
| Gate logic | Synthetic lifts: pass, fail-on-floor, fail-on-off-target and fail-on-DiD cases all give the expected verdicts |
| Deadline rule | With a 10-minute artificial deadline, jobs are skipped and `results.json` is still written |

**SMOKE run.**
- GPU stages use 3 cities (Paris, Tokyo, Lima) plus neutral.
- Quotas: 60 for students and 30 for C. Training is 1 epoch of 20 steps.
- `GATE_OVERRIDE="pass"`, so Stage 6 (including the mixture) runs.
- The CPU analysis stages (4 and 7) run **only** on a synthetic 20×20 C/P and a synthetic 6×20 S, so all code paths and figures are exercised. The real smoke C, with 30 sequences, is below the 100 minimum and is not analysed.
- Throughput projection as described in §5.
- Target ≤ 25 min, including the model download.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Session killed | The 11 h `DEADLINE` is the real safeguard, so the run finishes cleanly. If it crashes anyway, plan for a re-run. Resume is best-effort: a killed commit may not keep `/kaggle/working`. If output exists, publish it as the private Dataset `atlas-out`, attach it at `/kaggle/input/atlas-out/out`, and re-run; cell 5 restores it |
| Only one GPU visible | One worker runs the whole list. The deadline rule skips the tail in queue order (Sydney last) |
| fp16 overflow | The training NaN rule and the fp32 re-run of non-finite scoring batches (§3) |
| Explicit geography in the digits | Mask (c), `C_dig`, and the decision rule requires (c) |
| Region labels drive the result | Sensitivities (f) and (g) |
| Weak student transfer | H1 does not depend on students. GO-S failure leads to an honest null plus the 1.5B cross-scorer |

---

## 9. Operator checklist

1. Commit this plan file to the team repository. That commit time is the pre-registration stamp.
2. Create `atlas_from_digits.ipynb`, set *GPU T4 ×2*, and turn Internet on.
3. Run with `SMOKE=True`. All tests must be green and every stage must appear in `log.jsonl`. Copy the printed package versions into cell 1 as `==` pins. Apply the throughput projection rule.
4. Set `SMOKE=False`, then *Save Version → Save & Run All*.
5. Download `results.json`, the figures, `log.jsonl` and `env.txt`.
6. **After every full run**, publish the output as the private Dataset `atlas-out`. `MODE="analysis"` and any resume both read it.
7. If the run stopped early, attach `atlas-out` and run again.
