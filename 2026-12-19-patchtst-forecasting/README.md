# Patch-based Transformer forecasting (PatchTST-style, from scratch) vs linear baselines

**Scaled down:** synthetic data, 3 seeds, tiny models, all training ≈ 25 min on 4 CPU cores (the no-patching variant alone is ~3.5 min per seed).

## Research question
On multivariate series with multiple seasonalities, multiplicative seasonality and level shifts, does a channel-independent patch Transformer beat a decomposition-linear model (DLinear) at 48-step forecasting from 192 steps of history, and which parts (RevIN, patching, depth, patch size) matter?

## Data (synthetic, own generator `make_series`)
7 channels × 6000 steps per seed; the seed changes the whole dataset. Each channel: sinusoids with periods 12/24/168, multiplied by a slow shared amplitude envelope (period 700), plus level shifts every 600 steps, a shared random walk and AR(1) noise. Split 60/20/20 contiguous (train/val/test); the test set is windows with stride 4. No external data or licence; no download needed.

## Method (all in `fc.py`)
- **PatchTST-style**: RevIN → unfold into patches (P=16, S=8 → 23 tokens) → linear embedding + learned positions → 2 pre-LN Transformer blocks (own multi-head attention, `softmax(QKᵀ/√d_k)V`, d=64, 4 heads) → flatten → linear head → inverse RevIN. Channel-independent (each channel is a row).
- RevIN: x̂ = (x−μ_x)/σ_x per window; ŷ = σ_x·f(x̂)+μ_x.
- Loss MSE on globally standardised values; AdamW, one-cycle LR, best-validation checkpoint.

## Baselines
1. Seasonal naive (repeat last 24 steps).
2. DLinear (own implementation: moving-average trend + remainder, two linear maps, with RevIN).
3. RevLinear (single linear layer + RevIN).

## Results (test MSE, mean ± sample std over seeds 0,1,2; `results_table.md`, `results.png`)
| Model | Test MSE | Test MAE |
|---|---|---|
| SeasonalNaive | 0.945 ± 0.108 | 0.714 ± 0.022 |
| RevLinear | 0.626 ± 0.096 | 0.565 ± 0.031 |
| DLinear | 0.626 ± 0.095 | 0.565 ± 0.029 |
| **PatchTST** | 0.622 ± 0.094 | 0.565 ± 0.029 |

The spread across seeds (≈0.09) is dominated by dataset difficulty, so I compare **paired** per seed. PatchTST − DLinear = −0.0038 ± 0.0013 MSE (better in 3/3 seeds), i.e. about **0.6% relative**. This is a real but very small gain; it is not a practically meaningful win for a model ~50× slower to train, and with n=3 it is suggestive only.

## Ablation (paired MSE difference vs DLinear; negative = better)
| Variant | Δ vs DLinear | wins |
|---|---|---|
| PatchTST (full) | −0.0038 ± 0.0013 | 3/3 |
| no RevIN | **+0.0312 ± 0.0040** | 0/3 |
| 1 layer | −0.0016 ± 0.0068 | 2/3 |
| patch 32/stride 16 | −0.0005 ± 0.0112 | 1/3 |
| no patching (P=1, 192 tokens) | −0.0137 ± 0.0095 | 3/3 |

Findings: RevIN is the one clearly important component (removing it costs 0.031 MSE, worse than the linear models, consistent with level shifts in the data). Depth and patch size make no measurable difference. **Patching did not help here**: the per-timestep variant scored best. Caveat: that variant also used d=32 and 4 epochs (to fit the time budget), so it is not a perfectly controlled comparison, and it costs ~6× more compute.

## Failure cases / limitations
- Synthetic data only; the multiplicative seasonality is mild, so little non-linear structure is available for the Transformer to exploit. Conclusions may not transfer to real benchmarks (ETT, Electricity), which I did not test.
- Only 3 seeds, one horizon (48) and lookback (192); no hyperparameter search for any model; baselines were not tuned either.
- Seasonal naive suffers from level shifts and amplitude modulation.
- Test windows overlap (stride 4), so test errors are correlated within a seed.

## How to run
```
pip install -r requirements.txt
python -m pytest -q      # 6 tests: shapes, attention vs torch SDPA, RevIN equivariance, window leakage, naive, determinism
python run.py            # reads config.json, writes results_raw.json (log in train_log.txt)
python analyze.py        # table, paired diffs, results.png
```

## Ten interview questions
1. **Why channel independence?** Shares weights across channels, reduces overfitting and parameters; ignores cross-channel info.
2. **Why patches?** Fewer tokens (quadratic attention cost), each token carries local semantics. Here they gave no accuracy gain.
3. **What does RevIN do?** Removes per-window mean/scale so the model sees stationary inputs and re-adds them; handles distribution shift. It mattered most in my ablation.
4. **Why does a linear model do so well?** Seasonal forecasting from a long window is close to linear in the inputs.
5. **Why compare paired?** Seed-to-seed variance (dataset difficulty) dwarfs model differences.
6. **Is the 0.6% gain significant?** Not established; 3 seeds, 3/3 wins, but a tiny effect.
7. **Why best-validation checkpoint?** Guards against overfitting; the val set is chronologically before test, so no leakage.
8. **Leakage risks?** Windows crossing the split; mine split the series first and window each part separately.
9. **Why pre-LN?** More stable training without warmup.
10. **What would you do next?** Real datasets, more seeds, matched-compute ablation for patching, longer horizons, cross-channel attention.
