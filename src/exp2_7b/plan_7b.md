# Atlas from Digits: 7B student run (plan 7B-1)

Written on 2026-12-02, after run 1 (3B; H1 Inconclusive; no student transfer). This is a new, separate study. It is fixed before any 7B data exist, and the notebook `atlas_7b.ipynb` prints its sha256. Run 1's results are not changed.

**Goal, in order:** (1) show that students trained only on a city-loving teacher's numbers come to prefer that city; (2) then test whether their preferences follow geography.

## Model and training
- **Model:** `Qwen/Qwen2.5-7B-Instruct`, loaded in 4-bit NF4 (bitsandbytes, double quantisation, fp16 compute). It is used for everything: the teacher, generation, the readouts and the student base. Teacher and student therefore share exactly the same weights.
- **Prompts and data:** as run 1.
  - City system prompt T(c) and the neutral (default) system turn.
  - Number-continuation prompts, the VALID filter, and generation at temperature 1 with 40 new tokens.
  - **6,000 valid sequences per student source** (cap: 2 x quota prompts).
- **Students:** LoRA SFT on hard labels, as run 1: r = 4, alpha = 4, dropout 0.05, all linear layers; lr 2e-4, cosine schedule, 3% warmup; micro-batch 8, gradient accumulation 4, max_len 192; the same NaN rule. **The only training change is 3 epochs (run 1: 2).**
- **Readout:** as run 1. Summed log-prob of each of the 20 city names as the first assistant tokens, under 15 paraphrases, default system turn. shat is the log-softmax over the 20 names of the paraphrase mean.

## Stage 1: teacher check and base readout
- P readouts are taken for all 20 cities plus neutral, and the teacher check is as run 1 (own city wins in >= 10 of 15 paraphrases).
- **TOP** is the city with the highest base (neutral) readout. It is excluded from being a student city and from every test, because the base readout saturates on it (run 1: Beijing, about 99%).

## Student queue
- **Priority order:** Paris, Tokyo, Lima, Sydney, Seattle, Cairo, Moscow, Seoul, Geneva, Toronto, Lisbon, Buenos Aires, Vancouver, Perth, Baku, Osaka, Lyon, Brussels, Detroit.
- **Student cities** are the first 12 cities in this order that pass the teacher check and are not TOP.
- **Run order:** city 1, city 2, the neutral student, then cities 3, 4, and so on. Each is one seed (s0).
- **Per entry:** generate its 6,000 sequences, then train its student on the same GPU. The entries alternate between the 2 GPUs.
- **Time:** the job-level deadline rule of run 1 applies. The run spans 2 Kaggle sessions, with the second resuming from the first session's output. Cities that are not reached are reported as not run.
- **Minimum:** the main test needs k >= 5 city students.

## Corrected lift
- For a student X trained on city o, fit shat_X(c) = a + b * shat_base(c) by OLS over all cities except o and TOP.
- R_X(c) = shat_X(c) - a - b * shat_base(c). This removes the generic flattening that any number training causes.

## E1: same-city transfer (main test)
- Build the k x k matrix of R for the k finished city students at their own k cities. Centre each column across students.
- The statistic T is the mean of the diagonal.
- **Null:** every relabelling of students to cities. The test is exact when k <= 8; otherwise it uses 100,000 random relabellings.
- **Pass:** k >= 5 and p <= 0.01.
- **Also reported:**
  - each student's own-city rank among the 19 cities other than TOP;
  - the number of students whose own city ranks first.
- **E2 (sensitivity):** the same test with L = shat_X - shat_neutral-student in place of R.

## Geography (secondary; interpreted only if E1 passes)
- **G1:** the mean over student rows of the Spearman correlation between R_X(c) and -log d(o, c), over the 18 cities other than o and TOP.
  - Null: the targets are permuted independently within each row, 9,999 draws, one-sided.
  - G1-region: the same, with both R and -log d residualised on same-region within each row (distance beyond region).
- **G2 (write vs learn):** the same statistic, with the teacher's P row P(o, c) in place of -log d. It asks whether a student inherits its teacher's preference profile.
- **P at 7B:** the run 1 primary DSP-MRQAP model on P (log distance, plus same-region, same-country and name-cosine covariates), with 9,999 permutations.

No multiplicity correction. C and H1 are not run at 7B.
