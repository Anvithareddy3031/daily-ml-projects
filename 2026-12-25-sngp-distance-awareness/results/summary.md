Mean ± sample standard deviation over 5 seeds. OOD score is 1 − max probability, except Mahalanobis and kNN (feature distance on the plain softmax network).

## In distribution

| Method | Acc | NLL | ECE | AURC |
|---|---|---|---|---|
| Softmax (1 net) | 0.893 ± 0.002 | 0.308 ± 0.004 | 0.021 ± 0.002 | 0.018 ± 0.000 |
| Temperature scaling | 0.893 ± 0.002 | 0.299 ± 0.003 | 0.006 ± 0.001 | 0.018 ± 0.000 |
| MC dropout | 0.891 ± 0.001 | 0.307 ± 0.002 | 0.014 ± 0.001 | 0.018 ± 0.000 |
| Deep ensemble (5) | 0.895 ± 0.001 | 0.296 ± 0.000 | 0.016 ± 0.002 | 0.017 ± 0.000 |
| SNGP | 0.885 ± 0.001 | 0.323 ± 0.002 | 0.009 ± 0.002 | 0.020 ± 0.000 |

## Out of distribution

| Method | AUROC MNIST | AUROC noise |
|---|---|---|
| Softmax (1 net) | 0.809 ± 0.010 | 0.953 ± 0.013 |
| Temperature scaling | 0.819 ± 0.010 | 0.962 ± 0.011 |
| MC dropout | 0.828 ± 0.011 | 0.949 ± 0.009 |
| Deep ensemble (5) | 0.857 ± 0.003 | 0.973 ± 0.003 |
| Mahalanobis | 0.967 ± 0.004 | 0.924 ± 0.018 |
| kNN distance | 0.981 ± 0.011 | 0.994 ± 0.002 |
| SNGP | 0.951 ± 0.002 | 0.996 ± 0.005 |

## Shift (average of 3 noise and 3 rotation sets)

| Method | Shift acc | Shift NLL | Shift ECE |
|---|---|---|---|
| Softmax (1 net) | 0.588 ± 0.002 | 2.026 ± 0.057 | 0.215 ± 0.011 |
| Temperature scaling | 0.588 ± 0.002 | 1.753 ± 0.048 | 0.182 ± 0.011 |
| MC dropout | 0.590 ± 0.003 | 1.881 ± 0.061 | 0.195 ± 0.007 |
| Deep ensemble (5) | 0.593 ± 0.003 | 1.849 ± 0.039 | 0.181 ± 0.004 |
| SNGP | 0.581 ± 0.004 | 1.254 ± 0.020 | 0.126 ± 0.011 |

## Ablation

| Method | Acc | NLL | ECE | AUROC MNIST | AUROC noise | Shift NLL |
|---|---|---|---|---|---|---|
| softmax | 0.893 ± 0.002 | 0.308 ± 0.004 | 0.021 ± 0.002 | 0.809 ± 0.010 | 0.953 ± 0.013 | 2.026 ± 0.057 |
| sn_only | 0.889 ± 0.001 | 0.313 ± 0.001 | 0.016 ± 0.001 | 0.799 ± 0.013 | 0.945 ± 0.008 | 2.031 ± 0.067 |
| gp_only | 0.889 ± 0.001 | 0.311 ± 0.002 | 0.012 ± 0.001 | 0.947 ± 0.003 | 0.995 ± 0.005 | 1.301 ± 0.040 |
| sngp | 0.885 ± 0.001 | 0.323 ± 0.002 | 0.009 ± 0.002 | 0.951 ± 0.002 | 0.996 ± 0.005 | 1.254 ± 0.020 |
| sngp_no_meanfield | 0.885 ± 0.001 | 0.322 ± 0.002 | 0.011 ± 0.000 | 0.945 ± 0.002 | 0.994 ± 0.007 | 1.271 ± 0.023 |
| sngp_c0.5 | 0.879 ± 0.001 | 0.341 ± 0.002 | 0.007 ± 0.001 | 0.950 ± 0.001 | 0.994 ± 0.003 | 1.213 ± 0.023 |
| sngp_c3 | 0.890 ± 0.002 | 0.311 ± 0.002 | 0.011 ± 0.001 | 0.947 ± 0.005 | 0.999 ± 0.001 | 1.283 ± 0.033 |
| sngp_ls4 | 0.885 ± 0.001 | 0.323 ± 0.002 | 0.007 ± 0.001 | 0.963 ± 0.003 | 1.000 ± 0.000 | 1.253 ± 0.019 |
| sngp_ls16 | 0.883 ± 0.001 | 0.327 ± 0.002 | 0.009 ± 0.001 | 0.942 ± 0.003 | 0.968 ± 0.034 | 1.281 ± 0.020 |
| sngp_layernorm | 0.883 ± 0.001 | 0.331 ± 0.002 | 0.008 ± 0.000 | 0.930 ± 0.005 | 0.955 ± 0.005 | 1.301 ± 0.034 |

## Other OOD scores

| Method : score | AUROC MNIST | AUROC noise |
|---|---|---|
| ensemble : mutual_info | 0.958 ± 0.002 | 0.990 ± 0.002 |
| sngp : ds | 0.990 ± 0.001 | 0.999 ± 0.000 |
| sngp : gp_var | 0.967 ± 0.002 | 1.000 ± 0.001 |
| gp_only : gp_var | 0.967 ± 0.002 | 1.000 ± 0.000 |

## Paired comparison: seeds where SNGP is better

| Against | AUROC MNIST | AUROC noise | NLL | Shift NLL |
|---|---|---|---|---|
| softmax | 5/5 (mean diff +0.142) | 5/5 (mean diff +0.043) | 0/5 (mean diff +0.014) | 5/5 (mean diff -0.773) |
| mc_dropout | 5/5 (mean diff +0.123) | 5/5 (mean diff +0.047) | 0/5 (mean diff +0.015) | 5/5 (mean diff -0.627) |
| ensemble | 5/5 (mean diff +0.095) | 5/5 (mean diff +0.023) | 0/5 (mean diff +0.026) | 5/5 (mean diff -0.595) |
| sn_only | 5/5 (mean diff +0.153) | 5/5 (mean diff +0.051) | 0/5 (mean diff +0.009) | 5/5 (mean diff -0.777) |
| gp_only | 4/5 (mean diff +0.004) | 4/5 (mean diff +0.001) | 0/5 (mean diff +0.012) | 4/5 (mean diff -0.047) |

## SNGP against kNN distance (seeds where SNGP is better)

| SNGP score | AUROC MNIST | AUROC noise |
|---|---|---|
| msp | 0/5 (mean diff -0.030) | 4/5 (mean diff +0.002) |
| ds | 5/5 (mean diff +0.009) | 5/5 (mean diff +0.006) |
| gp_var | 1/5 (mean diff -0.014) | 5/5 (mean diff +0.006) |

## Each shift: accuracy / NLL (mean over seeds)

| Shift | softmax | ensemble | gp_only | sngp |
|---|---|---|---|---|
| noise_0.1 | 0.883 / 0.328 | 0.887 / 0.315 | 0.878 / 0.342 | 0.873 / 0.352 |
| noise_0.2 | 0.862 / 0.390 | 0.867 / 0.371 | 0.839 / 0.453 | 0.839 / 0.450 |
| noise_0.4 | 0.756 / 0.694 | 0.773 / 0.636 | 0.639 / 1.055 | 0.664 / 0.967 |
| rot_15 | 0.547 / 1.622 | 0.547 / 1.541 | 0.539 / 1.318 | 0.546 / 1.297 |
| rot_30 | 0.276 / 3.568 | 0.285 / 3.211 | 0.291 / 2.188 | 0.316 / 2.092 |
| rot_45 | 0.202 / 5.556 | 0.202 / 5.021 | 0.233 / 2.448 | 0.246 / 2.364 |

## Feature distance ratio ‖h(a)−h(b)‖ / ‖a−b‖ on test pairs

| Model | 1st pct | median | 99th pct | largest block spectral norm |
|---|---|---|---|---|
| softmax | 0.97 ± 0.01 | 1.72 ± 0.03 | 3.30 ± 0.22 | 1.93 ± 0.03 |
| sn_only | 0.88 ± 0.01 | 1.47 ± 0.03 | 2.40 ± 0.11 | 0.95 ± 0.00 |
| gp_only | 0.26 ± 0.00 | 0.60 ± 0.01 | 1.02 ± 0.02 | 2.28 ± 0.06 |
| sngp | 0.27 ± 0.00 | 0.60 ± 0.01 | 1.00 ± 0.01 | 0.95 ± 0.00 |
| sngp_c0.5 | 0.30 ± 0.00 | 0.61 ± 0.00 | 0.94 ± 0.01 | 0.50 ± 0.00 |
| sngp_c3 | 0.27 ± 0.00 | 0.60 ± 0.01 | 1.02 ± 0.02 | 2.21 ± 0.03 |

Training seconds (mean): softmax 8, mc_dropout 10, ensemble 39, sn_only 11, gp_only 12, sngp 15

Fitted temperatures: 1.229, 1.236, 1.235, 1.239, 1.246
