# Speculative decoding from scratch: when should the draft stop guessing?

**Question.** A small draft model proposes several tokens and a large target model checks them in one
forward pass. Does stopping the draft when it becomes unsure (a confidence gate) beat a fixed draft
length, and how much of the saving in target calls survives as real CPU wall-clock time?

**Short answer.** The gate gave a 1.36 ± 0.04× speed-up against 1.25 ± 0.05× for a fixed length tuned on
validation data (3 seeds, gate ahead in 3/3). It cut target calls by 2.3×, but the wall-clock gain is far
smaller because a speculative round costs about 1.7 plain decoding steps here. This is a small CPU-scale
study: a 1.8M-parameter target and a 73k-parameter draft, not a real LLM.

## Data and licence
Character-level (97 symbols) source code from the local CPython 3.13.18 standard library, under the
[PSF licence](https://docs.python.org/3/license.html). Nothing is downloaded or committed. Test
directories are excluded, leaving 534 files. Files are split by path hash: 9.34M characters train, 0.33M
validation, 0.55M test. A different Python version gives a slightly different corpus.

## Method
**Speculative sampling** (Leviathan et al. 2023; Chen et al. 2023). The draft samples x ~ q. The target's
distribution p is computed for all drafted positions in one pass. Each token is accepted with probability

  a(x) = min(1, p(x) / q(x))

and on the first rejection a replacement is drawn from the residual

  r(x) = max(p(x) − q(x), 0) / Σ_y max(p(y) − q(y), 0).

If every token is accepted, one extra "bonus" token is sampled from p. The emitted token has marginal
q(x)·a(x) + (1 − Σ_y q(y)a(y))·r(x) = min(p, q) + max(p − q, 0) = p(x), so output follows the target exactly.

**Confidence gate** (the method tested). After drafting x_1..x_i, keep drafting only while

  Π_{j≤i} q_j(x_j) ≥ τ,  with i ≤ K_max = 8.

The decision to draft token i+1 uses only information available before that token is drawn, so the
sampler stays exact. The first token is always drafted. τ is chosen on validation prompts.

Everything is implemented here: the transformer and rewindable KV cache (`model.py`), verification,
residual sampling and draft sources (`decode.py`). PyTorch supplies tensors, autograd and the optimiser.

**Models.** Target: 4 layers, width 192, 1800 steps. Drafts: 1 layer, width 64 (distilled from the target
with KL, or trained on data), and width 24 (distilled). Scaled down to fit a CPU without a GPU; the full
three-seed run took 40.8 minutes.

**Baselines.** (1) Autoregressive decoding with a KV cache. (2) n-gram prompt lookup: copy what followed
the last earlier occurrence of the current suffix. (3) Fixed-K neural drafting. Each has K or τ tuned on
validation prompts. A hybrid (n-gram on long matches, else gated neural) is also reported.

**Protocol.** 20 test prompts of 48 characters from distinct held-out files, 100 new characters each,
one CPU thread for decoding, methods interleaved in rotating order. Mean ± sample standard deviation
over seeds 0, 1, 2, which change initialisation, batches and prompts.

## Results (temperature 1)
| method | tokens / target call | acceptance | tokens/s | speed-up |
|---|---|---|---|---|
| Autoregressive (baseline) | 1.00 | – | 629 ± 26 | 1.00× |
| n-gram lookup (baseline) | 1.20 ± 0.03 | 0.58 ± 0.03 | 693 ± 31 | 1.10 ± 0.06× |
| Fixed-K neural (baseline) | 2.04 ± 0.31 | 0.64 ± 0.04 | 788 ± 60 | 1.25 ± 0.05× |
| **Gated neural** | **2.28 ± 0.05** | 0.73 ± 0.02 | 856 ± 56 | **1.36 ± 0.04×** |
| Hybrid | 2.29 ± 0.05 | 0.66 ± 0.03 | 835 ± 51 | 1.33 ± 0.04× |

![sweep](results/sweep.png)

In the full sweep, the gate yields more tokens per target call than fixed K at a similar number of
drafted tokens. Long fixed drafts save the most target calls (K=8: 3.30 per call) yet are *slower* than
no speculation (0.93×), because only 30% of drafted tokens are accepted.

## Ablations
| change | tokens / call | speed-up |
|---|---|---|
| gated, distilled draft (73k) | 2.28 ± 0.05 | 1.36 ± 0.04× |
| same size, trained on data only | 2.11 ± 0.08 | 1.27 ± 0.01× |
| tiny distilled draft (16k) | 1.86 ± 0.06 | 1.21 ± 0.06× |

- **Distillation helps.** It raised tokens per call in all three seeds.
- **A smaller draft did not pay off.** Its lower quality cost more than its cheaper forward pass saved.
- **τ is forgiving.** τ from 0.1 to 0.6 gave 1.32–1.36×; τ=0.8 gave 1.29×.
- **Temperature.** Timing is much noisier in these runs.

| temperature | n-gram | fixed K | gated |
|---|---|---|---|
| 0 (greedy) | **1.60 ± 0.19×** | 1.28 ± 0.12× | 1.42 ± 0.12× |
| 0.5 | 1.23 ± 0.03× | 1.26 ± 0.12× | 1.37 ± 0.02× |

Under greedy decoding the simple n-gram baseline beats the gated draft: repetitive code is copied well
when there is no sampling noise. K and τ were tuned at temperature 1 only.

### Correction-step ablation (exactness)
Total-variation distance between the sampled and exact distribution of the first two tokens, 100,000
samples, K=1, one test prefix per seed:

| sampler | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| direct sampling from target (noise floor) | 0.0213 | 0.0124 | 0.0003 |
| speculative, correct | 0.0225 | 0.0120 | 0.0003 |
| resample from p on reject | 0.1270 | 0.1243 | 0.0003 |
| accept every draft token | 0.3632 | 0.6819 | 0.0024 |

The correct sampler sits at the noise floor. Skipping the residual step is clearly biased in two seeds.
In seed 2 the prefix is so predictable that this bug is invisible: one prompt is a weak test.

![calibration and exactness](results/calibration_exactness.png)

## Failure cases
- **The draft probability is not an acceptance probability.** Tokens with q < 0.1 were still accepted about
  half the time (left plot), since the target is often just as unsure. The gate therefore uses a biased,
  though roughly monotone, signal. A small learned acceptance predictor is the obvious next step.
- **n-gram lookup at temperature 1** rarely finds a match (under one drafted token per call) and gains little.
- **The hybrid did not help.** Switching to copying on long matches lowered acceptance and did not improve speed.

## Limitations
- Tiny models on one CPU thread. Python overhead is a large part of each step, so speed-ups do not transfer
  to GPUs or large models, where the draft/target cost ratio is usually far more favourable.
- Absolute tokens/s varied by up to about 20% or more between runs and seeds; compare ratios within a run.
- Three seeds, short outputs (100 characters) and short contexts (at most 160).
- Exactness was checked for two tokens with K=1. Longer K is covered by the greedy-equivalence unit test
  and the argument above, not by a distribution test.
- Token counts follow fixed seeds, but bit-for-bit reproduction across machines was not verified.

## How to run
```bash
pip install -r requirements.txt
python -m pytest -q tests     # 7 tests
python run.py                 # trains and evaluates 3 seeds, about 41 min on 4 CPU cores
python report.py              # results/tables.md and plots
```
All settings are in `config.json`. Raw numbers are in `results/results.json`; the full sweep is in
`results/tables.md`.

## Ten interview questions
1. **Why is speculative decoding faster?** One target pass over K+1 positions costs much less than K+1
   sequential passes, mainly on hardware limited by memory bandwidth.
2. **Why is the output exact?** Accepted mass is min(p,q) and residual mass is max(p−q,0); they sum to p.
3. **What is the expected acceptance rate of one draft token?** Σ min(p,q) = 1 − TV(p,q).
4. **Why not resample from p after a rejection?** Rejection already favours tokens where p>q, so redrawing
   from p double-counts the overlap and biases the output.
5. **What happens to the KV cache on rejection?** Entries after the last accepted token are discarded;
   here that is just lowering a length counter.
6. **Does an adaptive draft length break exactness?** Not if the decision to draft a token is made before
   that token is sampled.
7. **Why can fewer target calls mean slower decoding?** The draft has its own cost and longer verification
   passes are not free; K=8 here saved calls but lost time.
8. **Why distil the draft?** Acceptance depends on closeness to the target, not to the data.
9. **What does greedy verification reduce to?** Accept the prefix that matches the target's argmax.
10. **What would you change on a GPU?** Batched verification is much cheaper relative to single steps, so
    longer drafts and tree-structured drafts become worthwhile; re-tune τ.

## References
Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", 2023.
Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling", 2023.
