### Main comparison (mean ± sample std over seeds)

| variant | lag 1x | lag 2x | lag 4x | marker 1x | marker 2x | marker 4x | copy 1x | copy 2x | copy 4x |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.474 ± 0.027 | 0.260 ± 0.011 | 0.158 ± 0.006 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.942 ± 0.084 | 0.984 ± 0.010 | 0.685 ± 0.108 | 0.295 ± 0.042 |
| learned | 1.000 ± 0.000 | 0.491 ± 0.005 | 0.280 ± 0.002 | 1.000 ± 0.000 | 0.763 ± 0.011 | 0.449 ± 0.018 | 1.000 ± 0.000 | 0.328 ± 0.059 | 0.188 ± 0.042 |
| sinusoidal | 1.000 ± 0.000 | 0.494 ± 0.021 | 0.268 ± 0.011 | 1.000 ± 0.000 | 0.811 ± 0.022 | 0.478 ± 0.015 | 1.000 ± 0.000 | 0.278 ± 0.086 | 0.189 ± 0.034 |
| rope | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.995 ± 0.008 | 1.000 ± 0.000 | 0.981 ± 0.025 | 0.722 ± 0.116 | 0.999 ± 0.001 | 0.037 ± 0.003 | 0.056 ± 0.011 |
| alibi | 0.967 ± 0.018 | 0.574 ± 0.106 | 0.418 ± 0.137 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.001 | 0.884 ± 0.013 | 0.553 ± 0.027 |

### Ablations (retrained)

| variant | lag 1x | lag 2x | lag 4x | marker 1x | marker 2x | marker 4x | copy 1x | copy 2x | copy 4x |
|---|---|---|---|---|---|---|---|---|---|
| rope_base100 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.964 ± 0.012 | 0.479 ± 0.070 | 1.000 ± 0.000 | 0.046 ± 0.008 | 0.050 ± 0.006 |
| rope_fixedlen | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.989 ± 0.006 | 0.622 ± 0.042 | 1.000 ± 0.000 | 0.058 ± 0.001 | 0.062 ± 0.002 |
| alibi_slope_x025 | 0.747 ± 0.054 | 0.365 ± 0.020 | 0.207 ± 0.006 | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.987 ± 0.016 | 0.995 ± 0.001 | 0.829 ± 0.032 | 0.410 ± 0.045 |
| alibi_slope_x4 | 0.983 ± 0.005 | 0.977 ± 0.009 | 0.968 ± 0.012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.998 ± 0.000 | 0.931 ± 0.005 | 0.537 ± 0.036 |
| alibi_fixedlen | 0.999 ± 0.001 | 0.597 ± 0.095 | 0.441 ± 0.136 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.978 ± 0.007 | 0.831 ± 0.075 |

### With length-adaptive temperature at test time

| variant | lag 2x | lag 4x | marker 2x | marker 4x | copy 2x | copy 4x |
|---|---|---|---|---|---|---|
| none | 0.259 ± 0.011 | 0.156 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.696 ± 0.119 | 0.308 ± 0.055 |
| learned | 0.488 ± 0.005 | 0.276 ± 0.004 | 0.763 ± 0.011 | 0.445 ± 0.019 | 0.328 ± 0.059 | 0.187 ± 0.041 |
| sinusoidal | 0.492 ± 0.019 | 0.266 ± 0.010 | 0.811 ± 0.022 | 0.478 ± 0.015 | 0.279 ± 0.090 | 0.189 ± 0.037 |
| rope | 0.999 ± 0.002 | 0.993 ± 0.012 | 0.987 ± 0.016 | 0.731 ± 0.053 | 0.036 ± 0.003 | 0.054 ± 0.009 |
| alibi | 0.555 ± 0.068 | 0.347 ± 0.031 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.893 ± 0.010 | 0.657 ± 0.034 |

### Paired differences at 4x (same seed, same data)

| comparison | task | mean difference | seeds with a gain |
|---|---|---|---|
| rope_base100 − rope | lag | +0.005 | 2/3 |
| rope_base100 − rope | marker | -0.243 | 0/3 |
| rope_base100 − rope | copy | -0.006 | 1/3 |
| rope_fixedlen − rope | lag | +0.005 | 2/3 |
| rope_fixedlen − rope | marker | -0.101 | 0/3 |
| rope_fixedlen − rope | copy | +0.006 | 2/3 |
| alibi_slope_x025 − alibi | lag | -0.211 | 0/3 |
| alibi_slope_x025 − alibi | marker | -0.013 | 0/3 |
| alibi_slope_x025 − alibi | copy | -0.144 | 0/3 |
| alibi_slope_x4 − alibi | lag | +0.550 | 3/3 |
| alibi_slope_x4 − alibi | marker | -0.001 | 0/3 |
| alibi_slope_x4 − alibi | copy | -0.017 | 0/3 |
| alibi_fixedlen − alibi | lag | +0.023 | 1/3 |
| alibi_fixedlen − alibi | marker | +0.000 | 0/3 |
| alibi_fixedlen − alibi | copy | +0.278 | 3/3 |
| none + adaptive temp − none | lag | -0.002 | 0/3 |
| none + adaptive temp − none | marker | +0.058 | 3/3 |
| none + adaptive temp − none | copy | +0.012 | 2/3 |
| learned + adaptive temp − learned | lag | -0.004 | 0/3 |
| learned + adaptive temp − learned | marker | -0.004 | 1/3 |
| learned + adaptive temp − learned | copy | -0.000 | 1/3 |
| sinusoidal + adaptive temp − sinusoidal | lag | -0.002 | 0/3 |
| sinusoidal + adaptive temp − sinusoidal | marker | -0.001 | 0/3 |
| sinusoidal + adaptive temp − sinusoidal | copy | +0.001 | 2/3 |
| rope + adaptive temp − rope | lag | -0.002 | 1/3 |
| rope + adaptive temp − rope | marker | +0.008 | 2/3 |
| rope + adaptive temp − rope | copy | -0.002 | 1/3 |
| alibi + adaptive temp − alibi | lag | -0.071 | 1/3 |
| alibi + adaptive temp − alibi | marker | +0.000 | 0/3 |
| alibi + adaptive temp − alibi | copy | +0.104 | 3/3 |
