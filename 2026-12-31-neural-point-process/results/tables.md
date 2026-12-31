## NLL gap to the true process (nats/event, lower is better)

| Model | hawkes | delayed | selfcorrect | inhibit |
|---|---|---|---|---|
| Poisson (baseline) | 0.2606 ± 0.0107 | 0.4113 ± 0.0085 | 0.2419 ± 0.0015 | 0.1503 ± 0.0032 |
| Renewal, no history (baseline) | 0.1034 ± 0.0051 | 0.2520 ± 0.0059 | 0.1744 ± 0.0012 | 0.0480 ± 0.0014 |
| Exp-kernel Hawkes MLE (baseline) | 0.0001 ± 0.0001 | 0.1566 ± 0.0040 | 0.2419 ± 0.0015 | 0.1503 ± 0.0032 |
| GRU + LN mixture (method) | 0.0019 ± 0.0006 | 0.0193 ± 0.0007 | 0.0063 ± 0.0009 | 0.0013 ± 0.0010 |
| encoder: last gap only | 0.0485 ± 0.0029 | 0.1550 ± 0.0055 | 0.1323 ± 0.0009 | 0.0142 ± 0.0014 |
| encoder: last 5 gaps | 0.0100 ± 0.0009 | 0.0418 ± 0.0022 | 0.0654 ± 0.0014 | 0.0025 ± 0.0008 |
| encoder: attention, time enc. | 0.0135 ± 0.0013 | 0.0796 ± 0.0042 | 0.0391 ± 0.0019 | 0.0131 ± 0.0007 |
| encoder: attention, index enc. | 0.0110 ± 0.0013 | 0.0834 ± 0.0072 | 0.0286 ± 0.0020 | 0.0116 ± 0.0012 |
| decoder: constant hazard | 0.0642 ± 0.0050 | 0.1654 ± 0.0052 | 0.1709 ± 0.0018 | 0.1315 ± 0.0033 |
| decoder: Gompertz (RMTPP) | 0.0088 ± 0.0006 | 0.1175 ± 0.0016 | 0.0059 ± 0.0013 | 0.0277 ± 0.0020 |
| decoder: single log-normal | 0.0463 ± 0.0029 | 0.1672 ± 0.0064 | 0.2511 ± 0.0048 | 0.1593 ± 0.0048 |
| input: + clock-drift feature | 0.0029 ± 0.0008 | 0.0212 ± 0.0024 | 0.0022 ± 0.0008 | 0.0015 ± 0.0004 |
| Hawkes MLE, 32 train seqs | 0.0004 ± 0.0003 | 0.1569 ± 0.0037 | 0.2419 ± 0.0015 | 0.1503 ± 0.0032 |
| method, 32 train seqs | 0.0149 ± 0.0019 | 0.1078 ± 0.0046 | 0.0331 ± 0.0035 | 0.0126 ± 0.0015 |

## Time-rescaling KS distance to Exp(1) (lower is better)

| Model | hawkes | delayed | selfcorrect | inhibit |
|---|---|---|---|---|
| *true process (oracle)* | 0.0052 | 0.0048 | 0.0053 | 0.0052 |
| Poisson (baseline) | 0.1562 ± 0.0059 | 0.1422 ± 0.0105 | 0.0998 ± 0.0016 | 0.1357 ± 0.0021 |
| Renewal, no history (baseline) | 0.0105 ± 0.0052 | 0.0115 ± 0.0069 | 0.0060 ± 0.0022 | 0.0072 ± 0.0034 |
| Exp-kernel Hawkes MLE (baseline) | 0.0050 ± 0.0014 | 0.0176 ± 0.0043 | 0.0998 ± 0.0016 | 0.1357 ± 0.0021 |
| GRU + LN mixture (method) | 0.0077 ± 0.0022 | 0.0065 ± 0.0017 | 0.0083 ± 0.0033 | 0.0103 ± 0.0088 |
| encoder: last gap only | 0.0109 ± 0.0054 | 0.0103 ± 0.0054 | 0.0057 ± 0.0028 | 0.0113 ± 0.0079 |
| encoder: last 5 gaps | 0.0080 ± 0.0040 | 0.0085 ± 0.0045 | 0.0084 ± 0.0025 | 0.0103 ± 0.0056 |
| encoder: attention, time enc. | 0.0091 ± 0.0038 | 0.0121 ± 0.0042 | 0.0113 ± 0.0060 | 0.0141 ± 0.0042 |
| encoder: attention, index enc. | 0.0131 ± 0.0079 | 0.0088 ± 0.0037 | 0.0111 ± 0.0050 | 0.0102 ± 0.0057 |
| decoder: constant hazard | 0.0845 ± 0.0043 | 0.0415 ± 0.0037 | 0.1459 ± 0.0029 | 0.1475 ± 0.0026 |
| decoder: Gompertz (RMTPP) | 0.0210 ± 0.0031 | 0.0202 ± 0.0058 | 0.0094 ± 0.0057 | 0.0474 ± 0.0040 |
| decoder: single log-normal | 0.0494 ± 0.0042 | 0.0677 ± 0.0039 | 0.1207 ± 0.0051 | 0.0930 ± 0.0077 |
| input: + clock-drift feature | 0.0055 ± 0.0010 | 0.0061 ± 0.0015 | 0.0085 ± 0.0031 | 0.0100 ± 0.0047 |
| Hawkes MLE, 32 train seqs | 0.0071 ± 0.0028 | 0.0200 ± 0.0062 | 0.0997 ± 0.0018 | 0.1359 ± 0.0030 |
| method, 32 train seqs | 0.0126 ± 0.0042 | 0.0171 ± 0.0051 | 0.0159 ± 0.0063 | 0.0140 ± 0.0066 |

## Test NLL (nats/event)

| Model | hawkes | delayed | selfcorrect | inhibit |
|---|---|---|---|---|
| *true process (oracle)* | 0.0235 | -0.1201 | 0.7506 | 0.6736 |
| Poisson (baseline) | 0.2841 ± 0.0208 | 0.2911 ± 0.0223 | 0.9926 ± 0.0003 | 0.8239 ± 0.0024 |
| Renewal, no history (baseline) | 0.1269 ± 0.0234 | 0.1319 ± 0.0239 | 0.9250 ± 0.0012 | 0.7216 ± 0.0031 |
| Exp-kernel Hawkes MLE (baseline) | 0.0236 ± 0.0284 | 0.0364 ± 0.0285 | 0.9926 ± 0.0003 | 0.8239 ± 0.0024 |
| GRU + LN mixture (method) | 0.0254 ± 0.0279 | -0.1009 ± 0.0292 | 0.7570 ± 0.0011 | 0.6749 ± 0.0025 |
| encoder: last gap only | 0.0721 ± 0.0260 | 0.0348 ± 0.0244 | 0.8830 ± 0.0014 | 0.6878 ± 0.0028 |
| encoder: last 5 gaps | 0.0336 ± 0.0279 | -0.0784 ± 0.0276 | 0.8161 ± 0.0026 | 0.6762 ± 0.0026 |
| encoder: attention, time enc. | 0.0370 ± 0.0275 | -0.0405 ± 0.0312 | 0.7897 ± 0.0032 | 0.6867 ± 0.0023 |
| encoder: attention, index enc. | 0.0345 ± 0.0282 | -0.0368 ± 0.0264 | 0.7793 ± 0.0034 | 0.6852 ± 0.0026 |
| decoder: constant hazard | 0.0878 ± 0.0289 | 0.0452 ± 0.0332 | 0.9215 ± 0.0010 | 0.8051 ± 0.0022 |
| decoder: Gompertz (RMTPP) | 0.0323 ± 0.0283 | -0.0026 ± 0.0303 | 0.7566 ± 0.0021 | 0.7013 ± 0.0027 |
| decoder: single log-normal | 0.0698 ± 0.0262 | 0.0470 ± 0.0299 | 1.0017 ± 0.0062 | 0.8329 ± 0.0053 |
| input: + clock-drift feature | 0.0264 ± 0.0280 | -0.0990 ± 0.0281 | 0.7528 ± 0.0017 | 0.6751 ± 0.0027 |
| Hawkes MLE, 32 train seqs | 0.0239 ± 0.0285 | 0.0367 ± 0.0284 | 0.9926 ± 0.0003 | 0.8239 ± 0.0024 |
| method, 32 train seqs | 0.0384 ± 0.0290 | -0.0124 ± 0.0292 | 0.7838 ± 0.0047 | 0.6863 ± 0.0039 |

## Paired by seed: mean difference (seeds where method wins)

| Comparison (gap of B minus gap of method; positive = method better) | hawkes | delayed | selfcorrect | inhibit |
|---|---|---|---|---|
| B = Exp-kernel Hawkes MLE (baseline) | -0.0018 (0/5) | +0.1373 (5/5) | +0.2356 (5/5) | +0.1490 (5/5) |
| B = Renewal, no history (baseline) | +0.1015 (5/5) | +0.2328 (5/5) | +0.1681 (5/5) | +0.0467 (5/5) |
| B = encoder: last 5 gaps | +0.0081 (5/5) | +0.0225 (5/5) | +0.0591 (5/5) | +0.0013 (5/5) |
| B = encoder: attention, time enc. | +0.0116 (5/5) | +0.0603 (5/5) | +0.0328 (5/5) | +0.0118 (5/5) |
| B = decoder: Gompertz (RMTPP) | +0.0069 (5/5) | +0.0982 (5/5) | -0.0004 (1/5) | +0.0264 (5/5) |
| B = input: + clock-drift feature | +0.0010 (5/5) | +0.0019 (4/5) | -0.0041 (0/5) | +0.0002 (4/5) |
