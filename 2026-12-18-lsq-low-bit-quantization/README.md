# Learned step-size quantization (LSQ) vs calibrated scales at 2–4 bits

**Scaled down:** a tiny CNN on 8×8 digits, 1,000 training images, 5 seeds; the whole experiment (all methods, all bit-widths) trains in about 3 minutes on 4 CPU cores. It is a controlled study of the mechanism, not a claim about ImageNet-scale models.

## Research question
At 2–4 bits (weights and activations), does a **learned** quantizer step size (LSQ, Esser et al. 2020) beat (a) post-training quantization (PTQ) and (b) quantization-aware training (QAT) whose scale is fixed from calibration (max or MSE-optimal)? Which LSQ ingredients (gradient scaling, initialisation, per-channel scales) matter?

## Data
`sklearn.datasets.load_digits` (UCI Optical Recognition of Handwritten Digits, CC BY 4.0, bundled with scikit-learn, no download). Pixels /16. Per seed: stratified 1,000 train / 500 test; the rest is unused. No validation set is used; the final epoch is reported (no test-set checkpoint selection). Augmentation: random ±1 px roll.

## Method
Model: conv(1→16)–ReLU–pool–conv(16→32)–ReLU–pool–FC(128→10). All weights quantized to *b* bits (signed), the inputs of conv2 and FC quantized to *b* bits (unsigned, post-ReLU). The raw image input stays float. Biases float. Not hardware-faithful integer inference — this is fake-quantization (simulated).

Quantizer with step *s*, range [Q_N, Q_P] (signed: −2^(b−1)…2^(b−1)−1; unsigned: 0…2^b−1):

x̂ = s · round(clip(x/s, Q_N, Q_P))

Straight-through estimator for round; the scale gradient follows from autograd and equals ∂x̂/∂s = round(v) − v inside the range and Q_N / Q_P outside (v = x/s) — checked in `test_quant.py`. LSQ gradient scale g = 1/√(N·Q_P) (N = elements per tensor, or per channel), applied as `s ← s·g + sg(s·(1−g))`. LSQ init: s = 2·mean|x|/√Q_P (weights from the float net, activations from 256 calibration images).

All code is in `quant.py` (written from scratch; no quantization library).

## Methods compared
| name | what |
|---|---|
| FP32 | float network, 60 epochs Adam |
| PTQ-max / PTQ-mse | scale = max/Q_P, or grid-searched MSE-optimal scale; no retraining |
| QAT-fixed-max / -mse | same init, then 40 epochs fine-tuning with STE, scale frozen |
| **LSQ** | LSQ init, learned scale, gradient scaling, 40 epochs |
| ablations | LSQ-noGscale, LSQ-maxInit, LSQ-unitInit (s=1), LSQ-perChannel (per-output-channel weight scales) |

All QAT variants start from the same FP32 weights per seed, same lr (1e-3, cosine), epochs and batch size. Hyper-parameters were **not** tuned per method (config fixed in `config.json`), which may favour some methods.

## Results (test accuracy, mean ± sample std over 5 seeds)
FP32: **0.963 ± 0.008**

| method | 2-bit | 3-bit | 4-bit |
|---|---|---|---|
| PTQ-max | 0.136 ± 0.040 | 0.715 ± 0.135 | 0.928 ± 0.032 |
| PTQ-mse | 0.668 ± 0.059 | 0.864 ± 0.029 | 0.948 ± 0.012 |
| QAT-fixed-max | 0.533 ± 0.151 | 0.937 ± 0.008 | 0.964 ± 0.009 |
| QAT-fixed-mse | **0.932 ± 0.005** | **0.956 ± 0.010** | **0.966 ± 0.008** |
| LSQ | 0.909 ± 0.008 | 0.949 ± 0.017 | 0.956 ± 0.009 |

Full table incl. ablations and accuracy before fine-tuning: `results_table.md`; raw numbers `results_raw.json`; plot `results.png`.

**Headline: LSQ did not beat the best baseline.** QAT with a frozen MSE-calibrated scale is better than LSQ at 2 bits in all 5 paired seeds (−0.023 ± 0.012) and not distinguishable at 3 bits (−0.007 ± 0.017, LSQ wins 3/5); at 4 bits LSQ is slightly worse (−0.009 ± 0.009, loses 4/5). LSQ clearly beats PTQ at 2–3 bits and QAT-fixed-max at 2 bits (+0.376 ± 0.153, 5/5), but that mostly reflects *initialisation*, not learning the scale.

## Ablation (paired LSQ − variant, mean ± std over seeds)
- **Initialisation matters most.** Unit init (s=1) is catastrophic: 0.656/0.690/0.684 at 2/3/4 bits (LSQ wins 5/5 at every width) and it does not recover with more bits — the scale gets stuck. Max init at 2 bits: LSQ +0.103 ± 0.042 (5/5), at 3–4 bits no difference.
- **Gradient scaling: no measurable effect here** (+0.003, −0.004, −0.005; all within noise). The original paper's benefit probably needs deeper nets / larger tensors / different optimisers; we did not test that.
- **Per-channel weight scales: no measurable effect** (−0.002, +0.001, −0.002).

## Failure cases
- QAT-fixed-max at 2 bits is unstable (std 0.151): the max scale clips nothing but wastes the 4 levels, so some seeds barely recover.
- LSQ-unitInit never reaches useful accuracy in 40 epochs.
- Post-ReLU activation quantization at 2 bits has only levels {0,1,2,3}·s, so accuracy depends heavily on the initial scale; learning cannot repair a bad start in this budget.

## Limitations
- Tiny network and dataset; 4-bit results are within ~1 pt of FP32 and the differences between QAT variants at 3–4 bits are comparable to the seed noise (n=5, no significance tests).
- QAT rows have 40 extra training epochs vs the FP32 row, so QAT at 4 bits (0.964–0.966) slightly exceeding FP32 (0.963) is plausibly extra training, not a quantization benefit.
- One shared lr for scales and weights; LSQ's behaviour is known to be sensitive to this and to weight decay (none used). Not tuned, so the LSQ-vs-fixed comparison is not a final verdict.
- Simulated quantization only; no integer kernels, no latency measurement.

## How to run
```
pip install -r requirements.txt
python -m pytest -q test_quant.py     # 9 tests
python run_experiments.py              # ~3 min on CPU, writes results_raw.json
python analyze.py                      # writes results_table.md, results.png
```
Seeds, bit-widths and method configs are in `config.json`. Re-running with the same torch version should reproduce numbers closely; exact bit-equality across versions/hardware is not guaranteed.

## Ten interview questions
1. **Why a straight-through estimator?** round has zero gradient almost everywhere; STE treats it as identity in the backward pass so weights get a useful signal.
2. **What is the gradient of the output w.r.t. the scale in LSQ?** round(v)−v inside the clip range, and Q_N or Q_P outside; so the scale trades rounding error against clipping error.
3. **Why scale the scale's gradient by 1/√(N·Q_P)?** The scale gets gradient from every element, so its update is much larger relative to its magnitude than a weight's; the factor balances their relative update sizes. Here it had no measurable effect.
4. **Why did MSE calibration beat max calibration?** Max wastes levels on outliers; at 2 bits clipping outliers reduces total error.
5. **Why is unit init so bad?** Weights are ~0.1 in magnitude, so s=1 rounds everything to zero; gradients vanish through the dead quantizer and the scale barely moves.
6. **PTQ vs QAT trade-off?** PTQ needs no training/labels but collapses at ≤3 bits; QAT recovers accuracy at the cost of training.
7. **Why are activations unsigned?** They follow ReLU so are ≥0; using signed would waste one bit.
8. **Per-channel vs per-tensor?** Per-channel adapts to different filter ranges; helps more on larger nets with varied channel norms; no effect here.
9. **What's the biggest caveat of your result?** Tiny model/data, no tuning of the lr for scales, 5 seeds, and QAT rows trained longer than FP32.
10. **Would you expect LSQ to win on ImageNet-scale models?** Published results say it's competitive, but my experiment doesn't test that; I'd tune scale lr/weight decay and compare against MSE-init fixed-scale QAT before claiming it.
