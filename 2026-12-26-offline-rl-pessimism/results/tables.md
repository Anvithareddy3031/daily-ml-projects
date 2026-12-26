### Normalised score (0 = random policy, 1 = optimal)

| dataset | BC | Top-10% BC | Double DQN | BCQ | CQL |
|---|---|---|---|---|---|
| expert-20k | 0.998 ± 0.003 | 0.152 ± 0.013 | 0.423 ± 0.112 | 0.999 ± 0.002 | 0.998 ± 0.002 |
| medium-20k | 0.987 ± 0.008 | 0.333 ± 0.147 | 0.705 ± 0.068 | 0.977 ± 0.008 | 0.989 ± 0.008 |
| random-20k | 0.112 ± 0.022 | 0.202 ± 0.022 | 0.755 ± 0.249 | 0.689 ± 0.251 | 0.248 ± 0.026 |
| medium-2k | 0.711 ± 0.058 | 0.159 ± 0.091 | 0.402 ± 0.142 | 0.828 ± 0.015 | 0.568 ± 0.161 |
| uniform-sa-20k | 0.132 ± 0.027 | – | 0.753 ± 0.188 | 0.765 ± 0.205 | 0.255 ± 0.025 |

### Share of visited states where the chosen action is never in the data

| dataset | BC | Top-10% BC | Double DQN | BCQ | CQL |
|---|---|---|---|---|---|
| expert-20k | 0.000 ± 0.000 | 0.438 ± 0.081 | 0.264 ± 0.075 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| medium-20k | 0.000 ± 0.000 | 0.067 ± 0.013 | 0.044 ± 0.012 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| random-20k | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.001 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| medium-2k | 0.000 ± 0.000 | 0.367 ± 0.074 | 0.156 ± 0.056 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| uniform-sa-20k | 0.000 ± 0.000 | – | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

### Predicted minus true start-state value

| dataset | BC | Top-10% BC | Double DQN | BCQ | CQL |
|---|---|---|---|---|---|
| expert-20k | – | – | 0.82 ± 0.22 | -0.00 ± 0.01 | 1.26 ± 0.10 |
| medium-20k | – | – | 0.39 ± 0.07 | 0.03 ± 0.03 | 3.33 ± 0.36 |
| random-20k | – | – | 0.34 ± 0.30 | 0.37 ± 0.31 | 1.71 ± 0.10 |
| medium-2k | – | – | 0.88 ± 0.17 | 0.26 ± 0.08 | 2.83 ± 0.38 |
| uniform-sa-20k | – | – | 0.33 ± 0.22 | 0.32 ± 0.26 | 2.01 ± 0.14 |

### Mean state-action coverage

| dataset | coverage |
|---|---|
| expert-20k | 0.508 |
| medium-20k | 0.921 |
| random-20k | 0.994 |
| medium-2k | 0.498 |
| uniform-sa-20k | 1.000 |

### Paired differences (same map, data and seed)

| dataset | pair | mean | wins | range |
|---|---|---|---|---|
| expert-20k | CQL − BC | +0.001 | 1/5 | +0.000 to +0.003 |
| expert-20k | CQL − Top-10% BC | +0.847 | 5/5 | +0.830 to +0.861 |
| expert-20k | CQL − Double DQN | +0.576 | 5/5 | +0.450 to +0.726 |
| expert-20k | CQL − BCQ | -0.001 | 1/5 | -0.003 to +0.000 |
| medium-20k | CQL − BC | +0.002 | 2/5 | -0.005 to +0.013 |
| medium-20k | CQL − Top-10% BC | +0.655 | 5/5 | +0.477 to +0.886 |
| medium-20k | CQL − Double DQN | +0.284 | 5/5 | +0.170 to +0.358 |
| medium-20k | CQL − BCQ | +0.012 | 5/5 | +0.006 to +0.024 |
| random-20k | CQL − BC | +0.136 | 5/5 | +0.088 to +0.178 |
| random-20k | CQL − Top-10% BC | +0.046 | 5/5 | +0.035 to +0.055 |
| random-20k | CQL − Double DQN | -0.507 | 0/5 | -0.721 to -0.076 |
| random-20k | CQL − BCQ | -0.441 | 1/5 | -0.636 to +0.001 |
| medium-2k | CQL − BC | -0.143 | 1/5 | -0.314 to +0.079 |
| medium-2k | CQL − Top-10% BC | +0.409 | 5/5 | +0.221 to +0.665 |
| medium-2k | CQL − Double DQN | +0.166 | 3/5 | -0.136 to +0.473 |
| medium-2k | CQL − BCQ | -0.260 | 0/5 | -0.410 to -0.066 |
| uniform-sa-20k | CQL − BC | +0.124 | 5/5 | +0.101 to +0.188 |
| uniform-sa-20k | CQL − Double DQN | -0.498 | 0/5 | -0.694 to -0.276 |
| uniform-sa-20k | CQL − BCQ | -0.510 | 0/5 | -0.693 to -0.243 |

### Ablation: normalised score

| variant | expert-20k | medium-20k | random-20k |
|---|---|---|---|
| CQL (α=1) | 0.998 ± 0.002 | 0.989 ± 0.008 | 0.248 ± 0.026 |
| CQL alpha=0.03 | 0.998 ± 0.002 | 0.942 ± 0.026 | 0.744 ± 0.256 |
| CQL alpha=0.1 | 0.998 ± 0.002 | 0.987 ± 0.008 | 0.641 ± 0.199 |
| CQL alpha=0.3 | 0.999 ± 0.002 | 0.986 ± 0.009 | 0.263 ± 0.029 |
| CQL alpha=3 | 0.998 ± 0.002 | 0.994 ± 0.004 | 0.238 ± 0.024 |
| CQL push-down only | 0.953 ± 0.027 | 0.215 ± 0.160 | -0.133 ± 0.023 |
| CQL mean instead of logsumexp | 0.169 ± 0.055 | 0.157 ± 0.042 | 0.175 ± 0.022 |
| CQL no double-Q | 0.998 ± 0.002 | 0.989 ± 0.008 | 0.248 ± 0.026 |
| CQL coordinate features | 0.997 ± 0.002 | 0.961 ± 0.043 | 0.244 ± 0.023 |
| DQN (= CQL α=0) | 0.423 ± 0.112 | 0.705 ± 0.068 | 0.755 ± 0.249 |
| DQN coordinate features | 0.105 ± 0.054 | 0.165 ± 0.015 | 0.331 ± 0.281 |

### Ablation: predicted minus true value

| variant | expert-20k | medium-20k | random-20k |
|---|---|---|---|
| CQL (α=1) | 1.26 ± 0.10 | 3.33 ± 0.36 | 1.71 ± 0.10 |
| CQL alpha=0.03 | 0.14 ± 0.02 | 0.21 ± 0.04 | 0.31 ± 0.30 |
| CQL alpha=0.1 | 0.37 ± 0.03 | 0.45 ± 0.06 | 0.37 ± 0.20 |
| CQL alpha=0.3 | 0.76 ± 0.06 | 1.24 ± 0.14 | 0.96 ± 0.04 |
| CQL alpha=3 | 1.67 ± 0.13 | 6.36 ± 0.71 | 2.24 ± 0.26 |
| CQL push-down only | -6.87 ± 0.71 | -3.63 ± 0.56 | -2.17 ± 0.26 |
| CQL mean instead of logsumexp | 120.57 ± 77.17 | 17.05 ± 5.79 | 3.90 ± 0.27 |
| CQL no double-Q | 1.26 ± 0.10 | 3.34 ± 0.36 | 1.77 ± 0.10 |
| CQL coordinate features | 1.43 ± 0.11 | 3.36 ± 0.38 | 1.58 ± 0.08 |
| DQN (= CQL α=0) | 0.82 ± 0.22 | 0.39 ± 0.07 | 0.34 ± 0.30 |
| DQN coordinate features | 6.93 ± 6.80 | 3.35 ± 0.38 | 1.11 ± 0.78 |
