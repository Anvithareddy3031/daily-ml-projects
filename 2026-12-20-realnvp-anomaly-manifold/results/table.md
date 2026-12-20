| Method | shuffle2 | offset | cluster | mean |
|---|---|---|---|---|
| Mahalanobis | 0.942 ± 0.029 | 0.741 ± 0.054 | 1.000 ± 0.000 | 0.894 ± 0.027 |
| kNN(k=10) | 0.963 ± 0.007 | 0.796 ± 0.032 | 1.000 ± 0.001 | 0.920 ± 0.011 |
| IsolationForest | 0.702 ± 0.073 | 0.567 ± 0.039 | 0.723 ± 0.220 | 0.664 ± 0.077 |
| GMM(8) | 0.974 ± 0.020 | 0.889 ± 0.045 | 1.000 ± 0.000 | 0.954 ± 0.020 |
| Autoencoder(bn=3) | 0.976 ± 0.008 | 0.878 ± 0.044 | 0.999 ± 0.001 | 0.951 ± 0.017 |
| RealNVP (full) | 0.987 ± 0.009 | 0.951 ± 0.017 | 1.000 ± 0.000 | 0.979 ± 0.008 |
| abl: 2 layers | 0.979 ± 0.009 | 0.903 ± 0.022 | 1.000 ± 0.000 | 0.961 ± 0.008 |
| abl: no scale (NICE, additive) | 0.975 ± 0.020 | 0.895 ± 0.088 | 1.000 ± 0.000 | 0.957 ± 0.035 |
| abl: no s-clamp | 0.987 ± 0.009 | 0.951 ± 0.018 | 1.000 ± 0.000 | 0.979 ± 0.008 |
| abl: no input noise | 0.987 ± 0.009 | 0.951 ± 0.017 | 1.000 ± 0.000 | 0.979 ± 0.008 |

Paired difference in mean AUROC (RealNVP full minus method), wins out of 5 seeds:

- Mahalanobis: +0.085 ± 0.020, flow better in 5/5
- kNN(k=10): +0.060 ± 0.007, flow better in 5/5
- IsolationForest: +0.315 ± 0.075, flow better in 5/5
- GMM(8): +0.025 ± 0.013, flow better in 5/5
- Autoencoder(bn=3): +0.028 ± 0.017, flow better in 5/5
- abl: 2 layers: +0.019 ± 0.006, flow better in 5/5
- abl: no scale (NICE, additive): +0.022 ± 0.035, flow better in 5/5
- abl: no s-clamp: -0.000 ± 0.001, flow better in 2/5
- abl: no input noise: -0.000 ± 0.001, flow better in 3/5

Non-finite scores (treated as max anomalous): {'abl: no s-clamp': 37}