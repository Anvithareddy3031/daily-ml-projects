# DDPM from scratch on 2-D data: how few sampling steps can you afford?

**Scaled-down experiment**: tiny MLP denoiser (3x128), 2-D synthetic data, T=100 diffusion steps, 3000 training steps per model. Everything (about 6 min of training/sampling plus 2 min follow-up) ran on a 4-core CPU.

## Research question
For a small denoising diffusion model trained from scratch, (1) how does sample quality degrade as deterministic DDIM sampling uses fewer steps than full ancestral DDPM sampling, and (2) which design choices (noise schedule, prediction target, EMA) control that trade-off? And does the diffusion model beat simple density-estimation baselines at this scale?

## Data
Clearly labelled **synthetic** 2-D distributions from my own generators (`ddpm.make_data`, no external data or licence): `ring8` (8 Gaussians on a circle), `spiral` (two-arm spiral), `checker` (4x4 checkerboard). 4000 train points, 2000 test points, 2000 generated points per evaluation.

## Method
Forward process: `x_t = sqrt(abar_t) x_0 + sqrt(1-abar_t) eps`. Network `f(x_t, t)` is trained with `L = E ||f - eps||^2` (or `||f - x_0||^2` in the x0 ablation); a sinusoidal time embedding feeds an MLP. Both targets are converted to an (eps, x0) pair.
- **DDPM ancestral sampling** (all T=100 steps): `x_{t-1} = mu_t(x_t, x0_hat) + sqrt(beta_tilde_t) z`, with `beta_tilde_t = beta_t (1-abar_{t-1})/(1-abar_t)`.
- **DDIM** (eta=0) on a uniform sub-sequence of tau steps: `x_{prev} = sqrt(abar_prev) x0_hat + sqrt(1-abar_prev) eps_hat`, with `x0_hat` clamped to [-6, 6].
- Metrics (lower is better): unbiased multi-bandwidth RBF **MMD^2** (bandwidths 0.1, 0.3, 1.0; shown x1e3) and **sliced 2-Wasserstein** vs. held-out test points. "oracle" = fresh true samples scored the same way (the noise floor).
All of this (schedules, losses, both samplers, metrics, KDE) is in the code here; only the GMM baseline uses scikit-learn's EM.

## Baselines
- **GMM**, K=16 full-covariance, fitted by EM (scikit-learn).
- **KDE**, Gaussian kernel, bandwidth picked on a held-out quarter of the training set (own implementation).
- "oracle" noise floor (fresh draws from the true generator).

## Results (3 seeds, mean ± sample std; each seed re-draws data and retrains)
Full table (also in `results_table.md`, with SW2); headline rows below are mean MMD^2 x1e3 averaged over the three datasets:

| method | mean MMD^2 x1e3 |
|---|---|
| oracle noise floor | 0.1 |
| KDE | 1.4 |
| GMM (K=16) | 1.8 |
| DDPM T=100, cosine, eps, EMA (full) | 7.5 |
| DDPM T=100, linear schedule | 9.3 |
| DDPM T=100, x0 prediction | 41.2 |
| DDIM 50 / 25 / 10 / 5, cosine (full) | 23.6 / 46.5 / 105.7 / 186.1 |
| DDIM 50 / 25 / 10 / 5, linear | 9.2 / 10.1 / 16.1 / 52.5 |
| DDIM 50 / 25 / 10 / 5, cosine with abar floor 0.007 | 7.8 / 8.5 / 13.1 / 37.9 |

**Headline: the diffusion model does NOT beat the baselines here.** KDE and GMM (MMD^2 about 1.4-1.8e-3) beat the best diffusion configuration (about 7.5e-3, full DDPM) on average. KDE wins on spiral/checker; on ring8 GMM (1.0) is best and DDPM (2.1 ± 0.6) is within noise of GMM given its ±1.2 spread. With only 4000 points in 2-D, the density estimators are strong, and the tiny, briefly-trained MLP is the bottleneck. Diffusion's advantage is expected in high dimensions, which this experiment does not test.

![samples](samples.png) ![mmd](mmd_vs_steps.png)

## Ablation
- **Noise schedule** (largest effect on few-step sampling): at DDIM 10, cosine is 105.7 vs linear 16.1. Hypothesis from the first run: the cosine schedule I used clips abar_T at 1e-5, so the first DDIM step divides the network's eps error by sqrt(abar) ≈ 0.003. **Follow-up run (`run_extra.py`)** with the cosine schedule floored at abar_T = 0.007 (the final value of my linear schedule) supports this: DDIM 10 falls from 105.7 to 13.1 and DDIM 5 from 186.1 to 37.9, and it is also best at DDIM 25/50 (8.5/7.8). At full DDPM T=100 the schedules are close (7.5 vs 9.3). Caveat: I only tested one floor value, and the follow-up was designed after seeing the first results, so treat it as a post-hoc diagnosis.
- **Prediction target**: x0-prediction is much worse at T=100 (41.2 vs 7.5), though less sensitive to step count (it is the best configuration at DDIM 5 among the original variants, 38.6 vs 52.5 linear, but that is vs. a poor baseline).
- **EMA**: no measurable effect (7.6 vs 7.5 at DDPM). Training used cosine LR decay to 0 and EMA decay 0.995, so the final raw weights are already close to the average; this ablation is uninformative at this scale.
- Cost: DDPM uses 100 network evaluations per sample; DDIM 10 uses 10, a 10x saving, at a quality cost for the best setting of 13.1 vs 7.5.

## Failure cases
- Cosine DDIM with 5-10 steps scatters points far outside the support (see `samples.png`, column "DDIM 5 steps"); seed-to-seed spread is huge (e.g. ±80 on ring8 at 5 steps).
- Checkerboard has the worst MMD for all diffusion variants: sharp edges are blurred by the small network.
- x0 prediction at small t is poorly conditioned in this setup.

## Limitations
- Scaled down: 2-D data, small MLP, short training, T=100, only eta=0 DDIM, single learning rate, no hyper-parameter tuning per method. The baselines also were not tuned beyond fixed K=16 and CV bandwidth.
- MMD^2 with fixed bandwidths and 2000 samples is a noisy metric (oracle spread ±0.6-1.8e-3); small gaps (e.g. GMM vs DDPM on ring8) are not significant with 3 seeds.
- The linear schedule is my own rescaled variant (beta from 1e-4 to 0.1) for T=100, not the original T=1000 schedule.
- Post-hoc follow-up experiment (see ablation).

## How to run
```
pip install -r requirements.txt
python -m pytest -q          # 7 tests
python run_experiments.py    # ~6 min, writes results_raw.json, samples_*.npy
python run_extra.py          # ~2 min, writes results_extra.json (merge into results_raw.json, see below)
python analyze.py            # table + plots
```
`analyze.py` reads `results_raw.json`; the follow-up rows were merged by concatenating `results_extra.json` into it. All settings are in `config.json`; seeds 0-2.

## Ten interview questions
1. **Why predict eps rather than x0?** It gives a similar-scale target at every t; here x0 prediction was 5x worse at T=100.
2. **What does DDIM change vs DDPM?** It uses the same trained network but a deterministic (eta=0) non-Markovian update, which allows skipping steps.
3. **Why does eps-prediction hurt at the first DDIM step with tiny abar?** x0_hat = (x - sqrt(1-abar) eps)/sqrt(abar) multiplies eps error by 1/sqrt(abar).
4. **What did the schedule floor test show?** It cut DDIM-10 MMD^2 from 105.7 to 13.1, consistent with that explanation (one floor value, post hoc).
5. **Why did KDE/GMM win?** Low-dimensional data with 4000 points; the density estimators are nearly optimal and the network is small and under-trained.
6. **What is the unbiased MMD^2 and why drop the diagonal?** It removes the positive bias of the k(x,x)=const terms.
7. **Why EMA?** To average noisy weights; no effect here since LR decayed to 0.
8. **Why clamp x0_hat?** To stop rare large predictions from blowing up late steps.
9. **Why is ancestral variance beta_tilde?** It is the true posterior variance q(x_{t-1}|x_t,x_0).
10. **How would you test whether diffusion beats KDE?** Increase dimension/size, train longer, compare with likelihood-based metrics, more seeds.

## Reproducibility note
Results above come from the committed `results_raw.json` / `results_table.md`. The test suite includes an oracle-denoiser check (DDIM and DDPM must recover a point mass).

## Full results table
| method | ring8 MMD² ×1e3 | ring8 SW₂ | spiral MMD² ×1e3 | spiral SW₂ | checker MMD² ×1e3 | checker SW₂ | mean MMD² ×1e3 |
|---|---|---|---|---|---|---|---|
| oracle (fresh true samples) | 0.1 ± 1.8 | 0.109 ± 0.022 | 0.2 ± 0.6 | 0.061 ± 0.016 | 0.1 ± 0.7 | 0.053 ± 0.024 | 0.1 |
| GMM (K=16) | 1.0 ± 1.2 | 0.110 ± 0.009 | 2.8 ± 0.9 | 0.062 ± 0.016 | 1.8 ± 1.1 | 0.064 ± 0.014 | 1.8 |
| KDE (CV bandwidth) | 2.6 ± 0.6 | 0.117 ± 0.009 | 0.7 ± 0.7 | 0.055 ± 0.015 | 0.9 ± 0.9 | 0.064 ± 0.014 | 1.4 |
| cosine+eps+EMA (full) / DDPM T=100 | 2.1 ± 0.6 | 0.130 ± 0.024 | 7.8 ± 1.5 | 0.075 ± 0.014 | 12.8 ± 1.8 | 0.087 ± 0.007 | 7.5 |
| cosine+eps+EMA (full) / DDIM 5 | 132.2 ± 80.1 | 0.511 ± 0.192 | 206.8 ± 55.1 | 0.716 ± 0.200 | 219.2 ± 107.2 | 0.787 ± 0.219 | 186.1 |
| cosine+eps+EMA (full) / DDIM 10 | 61.3 ± 39.4 | 0.442 ± 0.143 | 119.3 ± 22.5 | 0.510 ± 0.117 | 136.4 ± 63.8 | 0.522 ± 0.127 | 105.7 |
| cosine+eps+EMA (full) / DDIM 25 | 60.8 ± 5.7 | 0.343 ± 0.015 | 35.9 ± 5.9 | 0.258 ± 0.062 | 42.8 ± 9.7 | 0.238 ± 0.038 | 46.5 |
| cosine+eps+EMA (full) / DDIM 50 | 33.9 ± 9.3 | 0.242 ± 0.050 | 17.1 ± 2.9 | 0.158 ± 0.038 | 19.8 ± 2.3 | 0.139 ± 0.011 | 23.6 |
| linear schedule / DDPM T=100 | 6.6 ± 0.9 | 0.133 ± 0.009 | 8.0 ± 0.6 | 0.075 ± 0.009 | 13.2 ± 1.2 | 0.092 ± 0.005 | 9.3 |
| linear schedule / DDIM 5 | 63.6 ± 6.4 | 0.239 ± 0.026 | 48.2 ± 2.4 | 0.238 ± 0.011 | 45.6 ± 9.7 | 0.239 ± 0.031 | 52.5 |
| linear schedule / DDIM 10 | 14.3 ± 2.1 | 0.152 ± 0.025 | 15.5 ± 0.1 | 0.122 ± 0.002 | 18.7 ± 3.7 | 0.130 ± 0.022 | 16.1 |
| linear schedule / DDIM 25 | 7.7 ± 2.5 | 0.150 ± 0.028 | 9.2 ± 0.2 | 0.081 ± 0.001 | 13.3 ± 1.1 | 0.094 ± 0.008 | 10.1 |
| linear schedule / DDIM 50 | 6.7 ± 2.1 | 0.149 ± 0.018 | 8.1 ± 0.5 | 0.074 ± 0.003 | 12.7 ± 0.6 | 0.089 ± 0.003 | 9.2 |
| x0 prediction / DDPM T=100 | 32.2 ± 3.6 | 0.153 ± 0.006 | 37.0 ± 3.6 | 0.145 ± 0.018 | 54.5 ± 6.9 | 0.191 ± 0.015 | 41.2 |
| x0 prediction / DDIM 5 | 52.7 ± 6.0 | 0.182 ± 0.014 | 31.3 ± 1.7 | 0.188 ± 0.011 | 31.9 ± 5.2 | 0.196 ± 0.022 | 38.6 |
| x0 prediction / DDIM 10 | 42.9 ± 4.9 | 0.172 ± 0.019 | 16.7 ± 0.7 | 0.106 ± 0.009 | 19.8 ± 1.5 | 0.124 ± 0.006 | 26.5 |
| x0 prediction / DDIM 25 | 36.7 ± 4.6 | 0.165 ± 0.016 | 18.7 ± 0.9 | 0.100 ± 0.005 | 24.6 ± 3.4 | 0.124 ± 0.009 | 26.7 |
| x0 prediction / DDIM 50 | 34.6 ± 3.8 | 0.164 ± 0.016 | 21.2 ± 1.2 | 0.106 ± 0.006 | 28.6 ± 3.7 | 0.134 ± 0.012 | 28.1 |
| no EMA / DDPM T=100 | 2.1 ± 0.7 | 0.130 ± 0.021 | 7.8 ± 1.5 | 0.075 ± 0.015 | 12.7 ± 1.8 | 0.087 ± 0.006 | 7.6 |
| no EMA / DDIM 5 | 130.7 ± 80.0 | 0.512 ± 0.183 | 208.0 ± 47.6 | 0.712 ± 0.193 | 241.2 ± 128.1 | 0.826 ± 0.261 | 193.3 |
| no EMA / DDIM 10 | 60.1 ± 38.3 | 0.441 ± 0.138 | 119.1 ± 20.1 | 0.508 ± 0.118 | 141.3 ± 62.4 | 0.544 ± 0.132 | 106.9 |
| no EMA / DDIM 25 | 60.2 ± 8.1 | 0.343 ± 0.005 | 36.1 ± 5.7 | 0.258 ± 0.061 | 43.6 ± 9.2 | 0.246 ± 0.035 | 46.6 |
| no EMA / DDIM 50 | 33.5 ± 9.6 | 0.242 ± 0.052 | 17.2 ± 3.1 | 0.159 ± 0.038 | 20.1 ± 1.7 | 0.144 ± 0.005 | 23.6 |
| cosine, alpha_bar floor 0.007 / DDPM T=100 | 2.2 ± 0.9 | 0.136 ± 0.025 | 7.5 ± 1.3 | 0.073 ± 0.012 | 12.8 ± 1.8 | 0.087 ± 0.006 | 7.5 |
| cosine, alpha_bar floor 0.007 / DDIM 5 | 40.4 ± 5.2 | 0.214 ± 0.032 | 33.0 ± 4.2 | 0.199 ± 0.018 | 40.3 ± 9.0 | 0.224 ± 0.030 | 37.9 |
| cosine, alpha_bar floor 0.007 / DDIM 10 | 9.7 ± 1.3 | 0.145 ± 0.024 | 12.8 ± 0.4 | 0.111 ± 0.005 | 16.7 ± 3.3 | 0.123 ± 0.021 | 13.1 |
| cosine, alpha_bar floor 0.007 / DDIM 25 | 5.1 ± 1.6 | 0.153 ± 0.003 | 8.4 ± 0.3 | 0.078 ± 0.002 | 12.1 ± 0.9 | 0.087 ± 0.007 | 8.5 |
| cosine, alpha_bar floor 0.007 / DDIM 50 | 4.0 ± 1.5 | 0.145 ± 0.008 | 7.7 ± 0.6 | 0.072 ± 0.005 | 11.8 ± 0.7 | 0.085 ± 0.003 | 7.8 |
