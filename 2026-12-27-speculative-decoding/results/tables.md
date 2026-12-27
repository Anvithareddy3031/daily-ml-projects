## Main (T=1, test files)
| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |
|---|---|---|---|---|
| Autoregressive + KV cache (baseline) | 1.00 ± 0.00 | – | 629 ± 26 | 1.00 ± 0.00× |
| n-gram prompt lookup (baseline) | 1.20 ± 0.03 | 0.58 ± 0.03 | 693 ± 31 | 1.10 ± 0.06× |
| Fixed-K neural draft (baseline) | 2.04 ± 0.31 | 0.64 ± 0.04 | 788 ± 60 | 1.25 ± 0.05× |
| **Confidence-gated neural draft** | 2.28 ± 0.05 | 0.73 ± 0.02 | 856 ± 56 | 1.36 ± 0.04× |
| Hybrid: n-gram else gated | 2.29 ± 0.05 | 0.66 ± 0.03 | 835 ± 51 | 1.33 ± 0.04× |

## Draft ablation
| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |
|---|---|---|---|---|
| gated, distilled draft (73k) | 2.28 ± 0.05 | 0.73 ± 0.02 | 856 ± 56 | 1.36 ± 0.04× |
| gated, data-trained draft (73k) | 2.11 ± 0.08 | 0.66 ± 0.01 | 800 ± 36 | 1.27 ± 0.01× |
| gated, tiny distilled draft (16k) | 1.86 ± 0.06 | 0.58 ± 0.02 | 759 ± 68 | 1.21 ± 0.06× |

## Temperature 0.0
| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |
|---|---|---|---|---|
| Autoregressive + KV cache (baseline) | 1.00 ± 0.00 | – | 550 ± 134 | 1.00 ± 0.00× |
| n-gram prompt lookup (baseline) | 1.94 ± 0.29 | 0.87 ± 0.04 | 888 ± 265 | 1.60 ± 0.19× |
| Fixed-K neural draft (baseline) | 2.25 ± 0.45 | 0.76 ± 0.02 | 706 ± 193 | 1.28 ± 0.12× |
| **Confidence-gated neural draft** | 2.90 ± 0.25 | 0.81 ± 0.08 | 780 ± 190 | 1.42 ± 0.12× |

## Temperature 0.5
| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |
|---|---|---|---|---|
| Autoregressive + KV cache (baseline) | 1.00 ± 0.00 | – | 556 ± 114 | 1.00 ± 0.00× |
| n-gram prompt lookup (baseline) | 1.39 ± 0.07 | 0.69 ± 0.10 | 680 ± 134 | 1.23 ± 0.03× |
| Fixed-K neural draft (baseline) | 2.19 ± 0.38 | 0.73 ± 0.03 | 704 ± 186 | 1.26 ± 0.12× |
| **Confidence-gated neural draft** | 2.75 ± 0.23 | 0.79 ± 0.03 | 764 ± 166 | 1.37 ± 0.02× |

## Model quality
| model | parameters | test NLL (nats/char) |
|---|---|---|
| target | 1,847,808 | 1.202 ± 0.012 |
| distill | 72,768 | 1.577 ± 0.018 |
| data | 72,768 | 1.646 ± 0.012 |
| tiny | 15,768 | 1.975 ± 0.008 |

## Exactness (TV distance, first two tokens, one prefix per seed)
| sampler | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| direct sampling from target (noise floor) | 0.02130 | 0.01238 | 0.00028 |
| speculative, correct | 0.02248 | 0.01200 | 0.00032 |
| resample from p on reject | 0.12701 | 0.12431 | 0.00032 |
| accept every draft token | 0.36322 | 0.68185 | 0.00242 |

## Selected on validation
- seed 0: {'fixed_k': 2, 'tau': 0.6, 'ngram_k': 2}
- seed 1: {'fixed_k': 1, 'tau': 0.4, 'ngram_k': 4}
- seed 2: {'fixed_k': 2, 'tau': 0.6, 'ngram_k': 2}

## Full test sweep
| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |
|---|---|---|---|---|
| ar | 1.00 ± 0.00 | – | 568 ± 118 | 1.00 ± 0.00× |
| fixed_k1 | 1.71 ± 0.02 | 0.71 ± 0.02 | 689 ± 176 | 1.20 ± 0.07× |
| fixed_k2 | 2.21 ± 0.03 | 0.62 ± 0.02 | 720 ± 200 | 1.25 ± 0.11× |
| fixed_k4 | 2.84 ± 0.06 | 0.47 ± 0.01 | 681 ± 179 | 1.19 ± 0.08× |
| fixed_k8 | 3.30 ± 0.12 | 0.30 ± 0.01 | 528 ± 114 | 0.93 ± 0.02× |
| gated_tau0.1 | 2.56 ± 0.08 | 0.62 ± 0.02 | 753 ± 195 | 1.32 ± 0.09× |
| gated_tau0.2 | 2.46 ± 0.05 | 0.67 ± 0.01 | 774 ± 191 | 1.35 ± 0.06× |
| gated_tau0.4 | 2.30 ± 0.03 | 0.70 ± 0.01 | 776 ± 206 | 1.35 ± 0.09× |
| gated_tau0.6 | 2.23 ± 0.04 | 0.73 ± 0.02 | 779 ± 213 | 1.36 ± 0.11× |
| gated_tau0.8 | 2.07 ± 0.06 | 0.74 ± 0.02 | 738 ± 195 | 1.29 ± 0.09× |
| ngram_k2 | 1.19 ± 0.02 | 0.61 ± 0.01 | 629 ± 138 | 1.10 ± 0.02× |
| ngram_k4 | 1.24 ± 0.03 | 0.52 ± 0.04 | 645 ± 133 | 1.13 ± 0.03× |
| ngram_k8 | 1.28 ± 0.04 | 0.39 ± 0.02 | 651 ± 124 | 1.15 ± 0.03× |
