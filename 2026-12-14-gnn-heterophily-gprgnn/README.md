# GPR-GNN from scratch: learning polynomial graph filters under heterophily

## Research question
Standard GCNs average over neighbours (a low-pass filter) and are known to fail when neighbours tend to have a *different* class (heterophily). Can a Generalised-PageRank GNN (GPR-GNN) that **learns signed hop weights** γ_k recover accuracy across the whole homophily range, and which of its ingredients (sign freedom, number of hops, learning γ at all) matter?

## Data (synthetic, clearly labelled)
No real dataset: a **contextual stochastic block model (CSBM)** is generated in `gnn.py` (own code, no licence issues). 1000 nodes, 4 balanced classes, 16-d Gaussian features (class mean of norm 1.0 plus unit-variance noise, so features alone are weak), expected degree 10, and a controlled fraction `h` of intra-class edges. h=0.25 is random mixing (graph uninformative); h→0 is strong heterophily; h→1 strong homophily. Each seed redraws the graph, features, split (20% train / 20% val / 60% test) and initialisation. Caveat: synthetic data is cleaner than real heterophilous graphs.

## Method
Features go through a 2-layer MLP to logits Z = MLP(X), then
`out = Σ_{k=0..K} γ_k Â^k Z`, with Â = D^-1/2 (A+I) D^-1/2, K=8, γ learned jointly (initialised to PPR weights γ_k = α(1-α)^k, α=0.1). Because γ_k may be negative, the filter can be high-pass (Â^k with alternating signs ≈ (I-Â)-type responses), which suppresses the self-similar component that heterophilous neighbours contradict. Implemented with dense matrices in PyTorch, no graph library.

## Baselines
- **MLP** (ignores the graph), **GCN** (2-layer, own implementation), **GraphSAGE-style** (separate self and neighbour-mean weights, own implementation).

## Ablations (all GPR variants)
- `GPR-fixedPPR`: γ frozen at PPR init (learning γ off).
- `GPR-nonneg`: γ = softplus(raw) ≥ 0 (sign freedom off).
- `GPR-K2`: only 2 hops.

## Results
Test accuracy, mean±std over **5 seeds** (0–4), best-validation checkpoint. Reproduce with `python run.py && python analyze.py`. Plots: `accuracy_vs_homophily.png`, `gamma_weights.png`.

| model | h=0.0 | h=0.1 | h=0.2 | h=0.35 | h=0.5 | h=0.7 | h=0.9 |
|---|---|---|---|---|---|---|---|
| MLP | 0.451±0.023 | 0.451±0.023 | 0.451±0.023 | 0.451±0.023 | 0.451±0.023 | 0.451±0.023 | 0.451±0.023 |
| GCN | 0.432±0.041 | 0.359±0.027 | 0.339±0.043 | 0.442±0.020 | 0.637±0.020 | 0.904±0.019 | 0.990±0.002 |
| SAGE | 0.610±0.038 | 0.487±0.032 | 0.455±0.025 | 0.463±0.028 | 0.614±0.011 | 0.888±0.021 | 0.993±0.002 |
| **GPR** | **0.673±0.047** | 0.502±0.038 | 0.467±0.029 | 0.504±0.021 | 0.654±0.025 | 0.940±0.008 | 0.992±0.005 |
| GPR-fixedPPR | 0.373±0.022 | 0.400±0.025 | 0.430±0.020 | 0.502±0.035 | 0.590±0.041 | 0.794±0.029 | 0.980±0.008 |
| GPR-nonneg | 0.437±0.033 | 0.440±0.027 | 0.455±0.031 | 0.502±0.031 | 0.662±0.037 | 0.935±0.016 | 0.992±0.003 |
| GPR-K2 | 0.665±0.037 | 0.513±0.029 | 0.463±0.017 | 0.495±0.032 | 0.666±0.022 | 0.918±0.010 | 0.991±0.004 |

Observations (measured):
- At h=0 GPR (0.673) beats GCN (0.432), SAGE (0.610) and MLP (0.451); GCN is *worse than the MLP* for every h ≤ 0.35.
- At h=0.7 GPR (0.940) beats GCN (0.904) and SAGE (0.888); at h=0.9 all graph models are ≈0.99, no meaningful difference.
- Around h=0.1–0.35 (near random mixing) GPR is only slightly above the MLP (e.g. 0.504 vs 0.451 at h=0.35, std ≈0.02–0.04); gains there are small.
- Learned γ (`gamma_weights.png`): at h=0.9 weights are all positive (low-pass); at h=0 they alternate in sign (e.g. −0.78, +1.36, −0.74, +0.43 for hops 1–4, mean of 5 seeds).

## Ablation findings
- **Sign freedom is the key ingredient under heterophily**: nonneg GPR drops to 0.437 at h=0 (≈MLP/GCN) vs 0.673.
- **Learning γ matters**: frozen PPR is worse than the MLP at h=0 (0.373) and 0.794 vs 0.940 at h=0.7.
- **Hop count is not important here**: K=2 matches K=8 within noise at h=0, 0.5, 0.9, and is slightly lower at h=0.7 (0.918 vs 0.940, ~1–2 std).
- Honest note: on this CSBM, nonneg GPR matches or marginally exceeds full GPR at h=0.5 (0.662 vs 0.654), i.e. within noise.

## Failure cases
Near h≈0.25 the graph carries almost no label signal and no method does much better than the MLP; GCN actively hurts (0.339 at h=0.2 vs 0.451). GPR variance is largest at h=0 (±0.047).

## Limitations
- Scaled down: 1000 nodes, 5 seeds, whole sweep trains in ~80 s on a 4-core CPU; no hyper-parameter search (hidden 32, lr 0.02, dropout 0.3 shared by all models, so baselines may be under-tuned).
- Synthetic CSBM only; no real heterophilous benchmark (Texas, Chameleon, etc.) was run. Results may not transfer.
- Dense adjacency, so does not scale to large graphs. Differences smaller than about 1 std (e.g. many cells at h=0.2–0.35) should not be read as meaningful. No significance tests were run.

## How to run
```
pip install -r requirements.txt
python -m pytest -q      # 7 tests
python run.py            # writes results.json (~80 s)
python analyze.py        # table + plots
```
Configuration is fixed in `config.json`.

## Ten interview questions
1. **Why does GCN fail under heterophily?** Â averaging mixes in features of other-class neighbours, blurring class separation; it is a low-pass filter.
2. **Why is h=0.25 the worst case here?** With 4 classes it is random mixing, so neighbours carry no label information.
3. **What does a negative γ_k do?** Subtracts hop-k smoothed signal, giving high-pass/band-pass responses that emphasise differences from neighbours.
4. **Why does h=0 still help?** Neighbours are never same-class, so "not-my-neighbours'-class" is informative with 4 classes; alternating-sign filters exploit it. With 2 classes this is even stronger.
5. **Why initialise at PPR?** It is a stable low-pass start; learning then moves γ where the data demand.
6. **Why did frozen PPR do worse than MLP at h=0?** It forces low-pass smoothing which injects wrong-class information.
7. **Why does SAGE do well at h=0?** Separate self/neighbour weights let it keep ego features and treat neighbours differently (can learn negative neighbour weights).
8. **Why select by validation accuracy?** Early stopping on val avoids overfitting 200 training nodes; test set is only used once.
9. **What would you change to make it rigorous?** Real heterophily benchmarks, tuned baselines per model, paired significance tests, more seeds.
10. **Complexity?** O(K·|E|·d) with sparse Â; this demo uses dense O(K·n²·d).
