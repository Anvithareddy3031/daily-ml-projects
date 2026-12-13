# Online conformal prediction under distribution shift (neural forecaster)

**Scaled down:** tiny MLP, 5 seeds, whole experiment runs in ~17 s on 4 CPU cores (budget was 45 min). Everything below was measured by `python run.py`.

**Correction (2026-12-13):** the Gaussian baseline first used the standard deviation of the *absolute* residuals as σ, which made its interval too narrow (coverage 0.532). It now uses the residual RMS (coverage 0.712). The other methods' results are unchanged.

## Research question
A neural forecaster is trained on a stationary period, then the noise variance changes (x3, x0.5, x2) and the level drifts. Can online conformal methods keep 90% interval coverage, and at what width cost? Does combining ACI (adaptive miscoverage level) with a rolling score window beat either alone?

## Data
Clearly labelled **synthetic** series (`data.py`, no licence issue, generated from the seed): AR(0.6) noise with sigma=0.5 for train/calibration, plus daily (24) and weekly (168) sinusoids; in the 4000-step test period sigma stays 0.5 in the first quarter, then becomes 1.5, 0.25 and 1.0 in the next three, and a level drift rising to +1.5 is added. Sizes: 3000 train, 1000 calibration, 4000 test.

## Method (all conformal code is my own, `conformal.py`)
Forecaster: MLP on last 24 values, MSE. Score s_t = |y_t - ŷ_t|. Interval ŷ ± q.
- Split conformal: q = ⌈(n+1)(1-α)⌉-th smallest calibration score.
- Rolling: same, using the last W scores (scores are revealed after each step).
- Decay-weighted: weighted quantile with weights ρ^age, test point mass at +∞.
- ACI (Gibbs & Candès 2021): α_{t+1} = α_t + γ(α − 1[s_t > q_t]); q_t is the (1−α_t) quantile. Long-run coverage error is bounded by (max(α_1,1−α_1)+γ)/(γT).
- **ACI + rolling window** ("ours"): ACI with quantile over only the last W scores. This is a simple combination of known ideas, not a new algorithm.

## Baselines
Gaussian interval (1.645·σ of training residuals), neural quantile regression (5%/95% pinball loss, MLP), static split conformal, plus rolling, decay-weighted and plain ACI.

## Results (5 seeds, mean ± std; α=0.1, γ=0.02, W=300, ρ=0.995)
| Method | Coverage (target 0.90) | Mean width | Worst 250-step coverage |
|---|---|---|---|
| gaussian | 0.712 ± 0.006 | 1.71 ± 0.01 | 0.380 ± 0.021 |
| quantile_reg | 0.714 ± 0.020 | 1.73 ± 0.08 | 0.389 ± 0.035 |
| static_split | 0.727 ± 0.007 | 1.80 ± 0.03 | 0.398 ± 0.019 |
| rolling | 0.882 ± 0.002 | 2.94 ± 0.03 | 0.698 ± 0.021 |
| decay_weighted | 0.892 ± 0.001 | 3.00 ± 0.03 | 0.725 ± 0.013 |
| aci | 0.900 ± 0.000 | 3.45 ± 0.12 | 0.828 ± 0.003 |
| aci_rolling (ours) | 0.900 ± 0.000 | 3.10 ± 0.04 | 0.858 ± 0.005 |

Plots: `results/coverage_over_time.png`, `results/coverage_bars.png`. Raw numbers: `results/results.json`, `results/table.md`.

Findings: static/Gaussian/quantile-regression intervals under-cover badly after the shift (0.71–0.73). All online methods recover; ACI variants hit 0.900 exactly. ACI+rolling gave narrower intervals than plain ACI (3.10 vs 3.45) and better worst-window coverage (0.858 vs 0.828). Note the width of online methods is larger mainly because the shifted test noise really is larger on average; widths are not comparable with the under-covering methods.

## Ablation (ACI + rolling)
| Ablation | Coverage | Mean width | Worst 250-step coverage |
|---|---|---|---|
| gamma=0.0 (=rolling) | 0.882 ± 0.002 | 2.94 ± 0.03 | 0.698 ± 0.021 |
| gamma=0.005 | 0.900 ± 0.001 | 3.12 ± 0.03 | 0.815 ± 0.013 |
| gamma=0.01 | 0.900 ± 0.001 | 3.09 ± 0.04 | 0.833 ± 0.015 |
| gamma=0.02 | 0.900 ± 0.000 | 3.10 ± 0.04 | 0.858 ± 0.005 |
| gamma=0.05 | 0.900 ± 0.000 | 3.31 ± 0.07 | 0.874 ± 0.004 |
| window=50 | 0.900 ± 0.000 | 3.09 ± 0.04 | 0.882 ± 0.007 |
| window=100 | 0.900 ± 0.000 | 3.08 ± 0.04 | 0.876 ± 0.003 |
| window=300 | 0.900 ± 0.000 | 3.10 ± 0.04 | 0.858 ± 0.005 |
| window=1000 | 0.900 ± 0.000 | 3.34 ± 0.07 | 0.842 ± 0.005 |

Larger γ improves local coverage but widens intervals; shorter windows help local coverage at no width cost here. γ=0.02, W=300 were fixed a priori, not tuned on test; the grids are on the same test series, so treat the best cells as descriptive, not tuned results.

## Failure cases
- Even the best method's worst 250-step coverage is ~0.86–0.88, not 0.90: ACI guarantees only long-run coverage; right after a variance jump it under-covers for tens of steps.
- Short windows would be noisy if shifts were absent (not tested).
- The Gaussian baseline takes its scale from in-sample training residuals.
- Quantile regression was used raw (no CQR calibration).

## Limitations
Synthetic data only; one forecaster architecture; one-step-ahead only; abrupt, known-style shifts; 5 seeds; marginal (not conditional) coverage; interval is symmetric with constant scale (no normalised scores, which would likely reduce width).

## Run
```
pip install -r requirements.txt
python -m pytest -q tests   # 7 tests
python run.py               # config.json fixes everything
```

## Ten interview questions
1. *Why conformal over Gaussian intervals?* Distribution-free finite-sample coverage under exchangeability; no residual-normality assumption.
2. *Why does static split conformal fail here?* Time series under shift are not exchangeable; calibration scores come from sigma=0.5 only.
3. *What does the +1 in ⌈(n+1)(1−α)⌉ do?* Accounts for the test point itself, giving ≥1−α coverage.
4. *ACI update intuition?* If we miss, α_t drops so the interval widens; if we cover, α_t rises and it narrows; it is a feedback controller on miscoverage.
5. *What does ACI guarantee?* Long-run average miscoverage within O(1/(γT)) of α for any sequence, no distributional assumption.
6. *Trade-off in γ?* Large γ adapts fast but gives jumpy/wider intervals; small γ is smooth but slow (see ablation).
7. *Why add a rolling window?* The quantile itself then tracks the current scale, so α_t needn't do all the work; in our runs it narrowed intervals vs plain ACI.
8. *Why is marginal coverage not enough?* It can average over good and bad periods; worst-window coverage shows local failures.
9. *Why exchangeability fails for time series?* Autocorrelation and non-stationarity; residuals depend on time.
10. *How would you improve it?* Normalised scores (residual/σ̂_t), CQR, multi-step horizons, change-point detection, real datasets.
