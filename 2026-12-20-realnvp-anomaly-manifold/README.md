# RealNVP density anomaly detection on a noisy curved manifold

**Scaled down for CPU:** 8-D synthetic data, 4,000 training points, 5 seeds; the full run (all models, all seeds) takes about 5–6 minutes on 4 CPU cores.

## Research question
When normal data lies near a curved low-dimensional manifold in 8-D, do exact-likelihood normalizing flows detect *subtle* anomalies (dependency-breaking and small off-manifold offsets) better than distance, Gaussian-mixture, isolation and reconstruction-based detectors?

## Data (synthetic, own generator, no licence issues)
`make_dataset` in `anomaly.py`. Normal: latent z∈U[-1,1]³ → x = tanh(zW₁+b)W₂ + 0.5·zW₁[:, :8] + N(0, 0.12²), a random nonlinear embedding in 8-D, fresh per seed; standardized with training statistics. Training uses only normal data (4,000 train, 1,000 validation for model selection, 1,000 normal test). 250 test anomalies per type:
- **shuffle2**: two random coordinates replaced with values from other samples (marginals preserved, dependencies broken).
- **offset**: normal samples pushed by a random direction of norm 0.5 (standardized units), comparable to the noise.
- **cluster**: a tight cluster displaced from the data (an easy case; every density/distance method gets ≈1.0).

## Method (implemented from scratch)
RealNVP: a stack of 6 affine coupling layers, each with a random binary mask (alternating complement). For mask m: y = m⊙x + (1−m)⊙(x⊙exp(s(m⊙x)) + t(m⊙x)), with s = 2·tanh(s̃/2) clamped. Log-likelihood by change of variables:

log p(x) = log N(f(x); 0, I) + Σ_layers Σ_j s_j.

Anomaly score = −log p(x). Trained by maximum likelihood (AdamW, cosine LR, Gaussian input noise σ=0.02, best-validation-NLL checkpoint). Zero-initialised output layers make the flow start as the identity.

## Baselines
Mahalanobis (single Gaussian), kNN distance (k=10), Isolation Forest, GMM (8 full-covariance components), and an autoencoder with a 3-unit bottleneck (reconstruction error, the "correct" latent size). sklearn is used only for these baselines and for metrics.

## Results (AUROC, mean ± sd over 5 seeds; `results/table.md`, `results/auroc.png`)
| Method | shuffle2 | offset | cluster | mean |
|---|---|---|---|---|
| Mahalanobis | 0.942 ± 0.029 | 0.741 ± 0.054 | 1.000 ± 0.000 | 0.894 ± 0.027 |
| kNN(k=10) | 0.963 ± 0.007 | 0.796 ± 0.032 | 1.000 ± 0.001 | 0.920 ± 0.011 |
| IsolationForest | 0.702 ± 0.073 | 0.567 ± 0.039 | 0.723 ± 0.220 | 0.664 ± 0.077 |
| GMM(8) | 0.974 ± 0.020 | 0.889 ± 0.045 | 1.000 ± 0.000 | 0.954 ± 0.020 |
| Autoencoder(bn=3) | 0.976 ± 0.008 | 0.878 ± 0.044 | 0.999 ± 0.001 | 0.951 ± 0.017 |
| **RealNVP (full)** | 0.987 ± 0.009 | 0.951 ± 0.017 | 1.000 ± 0.000 | **0.979 ± 0.008** |

The flow has the best mean AUROC and beats every baseline on mean AUROC in 5/5 seeds (paired gaps: GMM +0.025 ± 0.013, autoencoder +0.028 ± 0.017, kNN +0.060, Mahalanobis +0.085, Isolation Forest +0.315). Most of the gain is on the hardest type (offset: 0.951 vs 0.889 for the best baseline). With only 5 seeds and one data generator, treat the margin over GMM/AE as modest evidence, not a general claim. AUPRC is stored in `results/raw.json`.

## Ablation (flow variants, same seeds)
| Variant | mean AUROC | offset AUROC |
|---|---|---|
| full (6 layers, affine, clamp, noise) | 0.979 ± 0.008 | 0.951 ± 0.017 |
| 2 layers | 0.961 ± 0.008 | 0.903 ± 0.022 |
| additive only (NICE, no scale) | 0.957 ± 0.035 | 0.895 ± 0.088 |
| no scale clamp | 0.979 ± 0.008 | 0.951 ± 0.018 |
| no input noise | 0.979 ± 0.008 | 0.951 ± 0.017 |

Depth (+0.019) and the learned scale s (+0.022, with much larger variance without it) matter. The clamp and input noise made no measurable difference to AUROC in this setup. Without the clamp, 37 test scores overflowed to non-finite values across all seeds; these were scored as maximally anomalous, which may flatter that variant, so the clamp is still advisable for stability.

## Failure cases
- Isolation Forest is poor on all subtle types: axis-aligned splits cannot see curved-manifold structure.
- All methods find "offset" hardest; the single Gaussian and kNN fall to 0.74–0.80.
- The "cluster" anomaly is too easy to discriminate methods (it is included for reference).
- The flow's non-finite outputs when the clamp is removed (above).

## Limitations
One synthetic generator, 8-D, anomalies I designed (a flow-friendly setting: smooth density on a thin manifold). No tuning of baselines beyond the listed settings (GMM components, k, AE size fixed in advance, not searched); no real-data check; likelihood-based detection is known to fail on some real image OOD tasks (e.g. flows assigning higher likelihood to simpler data), which this experiment does not test. Test anomalies are built on the same manifold as training; no operating threshold is evaluated (AUROC/AUPRC only).

## How to run
```
pip install -r requirements.txt
python -m pytest -q tests        # 5 tests: invertibility, log-det vs autograd Jacobian, identity init, data, metric
python anomaly.py config.json    # writes results/raw.json (~5-6 min, CPU)
python report.py                 # writes results/table.md and results/auroc.png
```

## Ten interview questions
1. **Why is the coupling Jacobian cheap?** It is triangular, so log-det is the sum of the scale outputs s.
2. **Why clamp s with tanh?** To bound exp(s) and prevent overflow; here it prevented 37 non-finite scores.
3. **Why zero-init the last layer?** The flow starts as identity so early training is stable (tested).
4. **Why masks change per layer?** So every coordinate gets transformed conditioned on every other.
5. **Why does likelihood help on offset anomalies?** The density falls steeply off the thin manifold; distance methods see only local neighbours at noise scale.
6. **Why did the AE not win with the right bottleneck?** Reconstruction error ignores the in-manifold density and AE training is less direct; it was still close to GMM.
7. **What does input noise do in theory?** Smooths the density on a noisy manifold; here no measurable effect.
8. **Why AUROC and AUPRC?** Threshold-free; AUPRC matters when anomalies are rare (stored, not headlined).
9. **How could the flow fail on real data?** Likelihood can favour simple/low-complexity OOD inputs; flows are sensitive to dimension and covariate scale.
10. **Why paired comparison across seeds?** Each seed has its own manifold, so differences are within-dataset and variance from the data cancels.
