# Two-tower retrieval: does logQ correction help when exposure is popularity-biased?

Scaled-down CPU experiment (3000 users × 2000 items synthetic, 25 epochs, 3 seeds; total ≈ 11.5 min on 4 CPU cores).

## Research question
In-batch sampled softmax draws negatives from the *training-item distribution Q*, and the standard fix is to subtract `log Q` from the logits (logQ correction, Yi et al. 2019). When logged feedback is popularity-biased, which is better for ranking items a user would pick under **uniform exposure**: uncorrected in-batch softmax, full logQ correction, or something between? I also measure the cost on the *biased* (same-as-training) distribution.

## Data (synthetic, own generator, no licence issues)
`data.py`. 3000 users, 2000 items, latent u,v ~ N(0,I_8). Affinity `a(u,i)=2·u·v_i/√8`. Items get a Zipf(α=1) prior `log q_i`, independent of v.
- Train (40/user) and *biased test* (5/user): drawn without replacement (Gumbel top-k) from `p(i|u) ∝ exp(log q_i + a(u,i))`.
- *Unbiased test* (5/user): drawn from `p(i|u) ∝ exp(a(u,i))` over items not in the user's biased draws.
Ground truth is known, so oracles are reported. Real-data behaviour may differ; this is a controlled mechanism study only.

## Method (implemented in `models.py`)
Two towers (ID embedding + residual MLP, L2-normalised, dim 32), score `s=cos(z_u,z_i)`. In-batch loss with batch B:
`L = −(1/B) Σ_i log softmax_j( s_ij/τ − λ·log Q_j )_{j=i}`, duplicates of the positive item masked. Q = smoothed empirical item frequency in training pairs. λ=0 uncorrected, λ=1 standard logQ.
Theory sketch: positives come from p(i|u) ∝ q_i·e^{a}, negatives from Q≈marginal, so the λ=0 optimum is the log density ratio ≈ a(u,i) + (log q_i − log Q_i) → popularity largely cancels (a "PMI" model); λ=1 recovers log p(i|u) = a + log q_i, i.e. it reproduces the biased distribution. Intermediate λ interpolates. I test this empirically.

## Baselines
Popularity (train counts); MF-BPR (own implementation, uniform negatives, dim 32); oracles using the true affinity (with and without the true popularity prior). Metrics: Recall@20, NDCG@20, tail recall@20 (test items in the least-popular half), mean popularity percentile of the top-20 (1 = head). Train items excluded from ranking.

## Results (mean ± sample std over seeds 0,1,2; `results_table.md`, `lambda_sweep.png`)
| Model | Recall@20 biased | Recall@20 unbiased | NDCG@20 unbiased | Tail recall@20 unbiased | Rec. popularity pctile |
|---|---|---|---|---|---|
| oracle(true affinity) | 0.169 ± 0.003 | 0.257 ± 0.006 | 0.195 ± 0.004 | 0.109 ± 0.014 | 0.684 ± 0.006 |
| oracle(affinity+pop prior) | 0.319 ± 0.004 | 0.153 ± 0.003 | 0.099 ± 0.003 | 0.018 ± 0.003 | 0.909 ± 0.002 |
| popularity | 0.119 ± 0.007 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.000 ± 0.000 | 0.993 ± 0.000 |
| MF-BPR | 0.232 ± 0.003 | 0.088 ± 0.002 | 0.053 ± 0.002 | 0.009 ± 0.002 | 0.896 ± 0.003 |
| two-tower λ=0 | 0.061 ± 0.000 | 0.093 ± 0.003 | 0.060 ± 0.002 | 0.076 ± 0.006 | 0.441 ± 0.002 |
| two-tower λ=0.25 | 0.092 ± 0.000 | 0.106 ± 0.003 | 0.070 ± 0.003 | 0.061 ± 0.003 | 0.542 ± 0.003 |
| two-tower λ=0.5 | 0.142 ± 0.002 | **0.114 ± 0.002** | 0.077 ± 0.002 | 0.040 ± 0.005 | 0.679 ± 0.003 |
| two-tower λ=0.75 | 0.200 ± 0.002 | 0.109 ± 0.001 | 0.072 ± 0.001 | 0.019 ± 0.003 | 0.811 ± 0.001 |
| two-tower λ=1 (logQ) | **0.233 ± 0.005** | 0.090 ± 0.001 | 0.056 ± 0.001 | 0.006 ± 0.001 | 0.900 ± 0.002 |

Findings (all at τ=0.1 unless stated):
- Full logQ (λ=1) matches MF-BPR on both test sets (0.233 vs 0.232 biased; 0.090 vs 0.088 unbiased) and is the best learned model on the biased test. Its top-20 popularity (0.900) is almost that of the biased oracle (0.909): it learned the exposure bias.
- Under unbiased exposure, the best learned model is a *partial* correction, λ=0.5 (0.114), beating both extremes and MF-BPR. No learned model is close to the affinity-only oracle (0.257), and λ=0 is far below the biased oracle on the biased test (0.061).
- The λ trade-off is monotone on the biased test and on tail recall, with a peak at λ≈0.5 for unbiased recall. Note λ=0 was my "debiasing" hypothesis; it gives the highest tail recall (0.076) but not the best overall recall, so the hypothesis is only partly supported (it also removes useful signal at τ=0.1).

## Ablation
| Variant | Recall biased | Recall unbiased | Tail recall unbiased |
|---|---|---|---|
| MLP towers, τ=0.1, λ=0 | 0.061 | 0.093 ± 0.003 | 0.076 |
| linear towers, λ=0 | 0.066 ± 0.002 | 0.093 ± 0.005 | 0.070 |
| τ=0.05, λ=0 | 0.054 ± 0.001 | 0.080 ± 0.003 | 0.065 |
| **τ=0.2, λ=0** | 0.104 ± 0.002 | **0.145 ± 0.005** | 0.093 |
| MLP towers, τ=0.1, λ=1 | 0.233 ± 0.005 | 0.090 ± 0.001 | 0.006 |
| linear towers, λ=1 | 0.230 ± 0.004 | 0.089 ± 0.001 | 0.006 |
| τ=0.05, λ=1 | 0.221 ± 0.005 | 0.084 ± 0.001 | 0.013 |
| τ=0.2, λ=1 | 0.270 ± 0.005 | 0.079 ± 0.003 | 0.000 |
- The residual MLP in the towers makes no measurable difference (differences within noise).
- Temperature matters more than λ: raising τ to 0.2 makes uncorrected λ=0 the best unbiased model I measured (0.145, vs 0.114 for the best λ at τ=0.1). I did not sweep λ at τ=0.2 or other τ values, so I cannot say the optimal λ at τ=0.2 is 0, and the best-(τ,λ) cell was not tuned jointly. The headline λ-sweep conclusion is therefore conditional on τ=0.1.
- τ and λ interact: larger τ raises biased recall for λ=1 (0.270) but lowers its unbiased recall.

## Failure cases / limitations
- Single synthetic generator with one popularity strength (1.0) and one Zipf α; the optimum λ almost certainly depends on these. Not verified on real data.
- Unbiased test is simulated from the same latent model; real "uniform exposure" data is rare and noisy.
- The maximum-affinity oracle shows a large gap (0.257 vs ≤0.145): the models are far from the ceiling (ID-only towers, 40 interactions/user, 25 epochs, no hyper-parameter tuning besides the ablations shown).
- Seed std from only 3 seeds; the std is of the model/data draw, no significance tests. Some std values display as 0.000 because of rounding.
- Q is estimated from the training set rather than from a streaming estimator as in production.

## How to run
```
pip install -r requirements.txt
python -m pytest -q          # 4 tests
python run_experiments.py    # ≈ 11.5 min on 4 CPUs, writes results_raw.json (log: train_log.txt)
python analyze.py            # results_table.md, lambda_sweep.png
```
Configuration is fixed in `config.json` (seeds 0–2). Scaled down: 3000×2000 interactions, 25 epochs.

## Ten interview questions
1. *Why logQ correction?* In-batch negatives are sampled ∝ item frequency, so popular items are over-penalised/over-represented; subtracting log Q approximates a uniform full-softmax.
2. *What does λ=0 learn here?* Roughly the log density ratio p(i|u)/Q(i), which cancels much of the popularity prior (pointwise-mutual-information-like).
3. *Why does λ=1 win on biased test?* It models p(i|u) including the popularity prior, which is exactly how the test is drawn.
4. *Why a partial λ at unbiased test?* Fully removing popularity (λ=0) also loses signal at τ=0.1; fully keeping it hurts under uniform exposure. Empirically λ=0.5 balanced them.
5. *Why mask duplicate items in the batch?* Otherwise a false negative equal to the positive is penalised.
6. *Why normalise embeddings and use τ?* Bounded cosine scores; τ sets sharpness, and it affected results more than λ.
7. *Why is popularity baseline ~0 on unbiased test?* Test items are drawn independent of popularity prior and exclude biased draws.
8. *Why include oracles?* They give ceilings for each objective and show the learned models' gap.
9. *What's the main threat to validity?* Synthetic data with one bias setting; τ and λ interact and weren't jointly tuned.
10. *How would you debias in production?* Use a small uniform-exposure slice for evaluation/tuning λ, or inverse-propensity weighting; check tail recall alongside overall recall.
