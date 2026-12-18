FP32 test accuracy: 0.9632 ± 0.0077 (n=5 seeds)

| method | 2-bit | 3-bit | 4-bit | 2-bit before FT | 3-bit before FT | 4-bit before FT |
|---|---|---|---|---|---|---|
| PTQ-max | 0.136 ± 0.040 | 0.715 ± 0.135 | 0.928 ± 0.032 | 0.136 | 0.715 | 0.928 |
| PTQ-mse | 0.668 ± 0.059 | 0.864 ± 0.029 | 0.948 ± 0.012 | 0.668 | 0.864 | 0.948 |
| QAT-fixed-max | 0.533 ± 0.151 | 0.937 ± 0.008 | 0.964 ± 0.009 | 0.136 | 0.715 | 0.928 |
| QAT-fixed-mse | 0.932 ± 0.005 | 0.956 ± 0.010 | 0.966 ± 0.008 | 0.668 | 0.864 | 0.948 |
| LSQ | 0.909 ± 0.008 | 0.949 ± 0.017 | 0.956 ± 0.009 | 0.568 | 0.861 | 0.898 |
| LSQ-noGscale | 0.906 ± 0.016 | 0.953 ± 0.008 | 0.961 ± 0.009 | 0.568 | 0.861 | 0.898 |
| LSQ-maxInit | 0.806 ± 0.044 | 0.949 ± 0.010 | 0.963 ± 0.007 | 0.136 | 0.715 | 0.928 |
| LSQ-unitInit | 0.656 ± 0.126 | 0.690 ± 0.121 | 0.684 ± 0.118 | 0.107 | 0.107 | 0.107 |
| LSQ-perChannel | 0.911 ± 0.032 | 0.948 ± 0.010 | 0.959 ± 0.007 | 0.589 | 0.821 | 0.916 |

Paired differences (per-seed), mean ± std, [wins/ties/losses]:
- LSQ − QAT-fixed-max @ 2b: +0.376 ± 0.153 [5/0/0]
- LSQ − QAT-fixed-mse @ 2b: -0.023 ± 0.012 [0/0/5]
- LSQ − PTQ-mse @ 2b: +0.241 ± 0.062 [5/0/0]
- LSQ − LSQ-noGscale @ 2b: +0.003 ± 0.014 [3/1/1]
- LSQ − LSQ-maxInit @ 2b: +0.103 ± 0.042 [5/0/0]
- LSQ − LSQ-unitInit @ 2b: +0.252 ± 0.121 [5/0/0]
- LSQ − LSQ-perChannel @ 2b: -0.002 ± 0.027 [1/1/3]
- LSQ − QAT-fixed-max @ 3b: +0.012 ± 0.011 [4/0/1]
- LSQ − QAT-fixed-mse @ 3b: -0.007 ± 0.017 [3/0/2]
- LSQ − PTQ-mse @ 3b: +0.085 ± 0.014 [5/0/0]
- LSQ − LSQ-noGscale @ 3b: -0.004 ± 0.011 [3/0/2]
- LSQ − LSQ-maxInit @ 3b: +0.000 ± 0.011 [3/1/1]
- LSQ − LSQ-unitInit @ 3b: +0.259 ± 0.109 [5/0/0]
- LSQ − LSQ-perChannel @ 3b: +0.001 ± 0.016 [3/0/2]
- LSQ − QAT-fixed-max @ 4b: -0.007 ± 0.009 [1/0/4]
- LSQ − QAT-fixed-mse @ 4b: -0.009 ± 0.009 [1/0/4]
- LSQ − PTQ-mse @ 4b: +0.008 ± 0.013 [4/0/1]
- LSQ − LSQ-noGscale @ 4b: -0.005 ± 0.009 [1/0/4]
- LSQ − LSQ-maxInit @ 4b: -0.006 ± 0.010 [2/0/3]
- LSQ − LSQ-unitInit @ 4b: +0.273 ± 0.115 [5/0/0]
- LSQ − LSQ-perChannel @ 4b: -0.002 ± 0.009 [2/0/3]