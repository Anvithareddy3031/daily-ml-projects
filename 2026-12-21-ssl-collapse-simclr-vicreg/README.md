# Contrastive vs non-contrastive self-supervised learning: SimCLR, Barlow Twins, VICReg on small images

> **Scaled down**: 8×8 digits, a 3-layer CNN, 60 epochs, 3 seeds. Whole experiment ≈ 14 min on 4 CPU cores. Conclusions apply to this toy regime only.

## Research question
With few labels, do self-supervised pretraining losses (SimCLR/InfoNCE, Barlow Twins, VICReg) beat training from scratch and raw pixels, and do the non-contrastive ones (which avoid negatives) hold up at small batch size and avoid *dimensional collapse* (low effective rank of embeddings)?

## Data
`sklearn.datasets.load_digits` (UCI Optical Recognition of Handwritten Digits, 1797 images 8×8, CC BY 4.0). Per seed: random 500 test images, the remaining 1297 are used as *unlabelled* pretraining data. A linear probe sees only 20 or 100 class-balanced labels from that pool. No pretrained models.

## Method (all losses written in `selfsup.py`)
Two augmented views x₁, x₂ (random shift ±2 px, intensity scale ±30%, 3×3 erase, Gaussian noise σ=0.15) go through encoder f (CNN → 64-d) and projector g (MLP 128-d); the loss is on z = g(f(x)); the probe uses f(x).
- **SimCLR**: L = −(1/2N) Σᵢ log [exp(sᵢⱼ/τ) / Σ_{k≠i} exp(sᵢₖ/τ)], s = cosine, τ = 0.2.
- **Barlow Twins**: C = cross-correlation of batch-standardised z₁, z₂; L = Σᵢ(1−Cᵢᵢ)² + λ Σ_{i≠j} Cᵢⱼ², λ=0.005.
- **VICReg**: L = 25·MSE(z₁,z₂) + 25·mean_j[relu(1−std_j)²] + 1·Σ_{i≠j}Cov_ij²/d (both views).
- **Effective rank** (Roy & Vetterli): exp(H(σ/Σσ)) of the singular values of centred test embeddings.

## Baselines
1. Raw pixels + linear probe. 2. Randomly initialised (untrained) encoder + linear probe. 3. Same encoder trained fully supervised from scratch on the same labels (with the same augmentations, 150 epochs). Linear probe = logistic regression on standardised features.

## Results (test accuracy, mean ± sd over seeds 0,1,2; 500 test images per seed)
| config | acc@20 labels | acc@100 labels | eff. rank (of 64) |
|---|---|---|---|
| raw_pixels | 0.750 ± 0.035 | 0.876 ± 0.003 | 45.8 |
| random_encoder | 0.700 ± 0.038 | 0.871 ± 0.008 | 43.7 |
| supervised_scratch | 0.475 ± 0.093 | 0.783 ± 0.069 | – |
| **SimCLR** | **0.875 ± 0.006** | **0.925 ± 0.013** | 21.9 |
| VICReg | 0.848 ± 0.018 | 0.913 ± 0.009 | 20.8 |
| Barlow Twins | 0.680 ± 0.029 | 0.832 ± 0.017 | 16.0 |

Full table: `results/table.md`; paired differences: `results/paired.txt`; plots: `results/main.png`, `results/ablation.png`.
- SimCLR > VICReg by +0.027 (acc@20) / +0.012 (acc@100), winning 3/3 seeds, but the gap is about the size of the seed spread; treat as a small edge.
- SimCLR and VICReg beat raw pixels by +0.125/+0.098 (acc@20) and +0.049/+0.037 (acc@100). The random encoder does no better than raw pixels.
- **Barlow Twins did not beat raw pixels** here (0.832 vs 0.876 at 100 labels). I did not tune λ, projector width or learning rate for it, so this says little about the method in general; my implementation passes a unit test but the poor result may be a tuning/regime artefact (embedding 64-d, small data).

## Ablation (acc@100 unless noted; paired over seeds)
- **Batch size 128 → 16**: SimCLR −0.007 (3/3), VICReg −0.034, Barlow −0.144 (acc@100). Non-contrastive methods are *more* batch-sensitive here, contradicting the hope that they are batch-robust (their covariance/correlation estimates are noisy at N=16 with d=128). Effective rank also fell for all (e.g. Barlow 16.0 → 5.1).
- **VICReg terms**: removing variance term −0.231 (acc@100), eff. rank 5.6; removing covariance term −0.185, rank 9.8. Both clearly needed; variance term is the anti-collapse one.
- **Projector**: removing it hurts VICReg (−0.039 at acc@100) but not SimCLR (+0.006 for with-projector, within noise; without projector SimCLR is even slightly better at acc@20, 0.882 vs 0.875).
- **Temperature**: τ=0.05 gave 0.932 ± 0.007 vs 0.925 at τ=0.2 and 0.919 at 0.5 (single sweep; differences ≈ seed spread).
- **Augmentations** (drop one): removing scale hurts most for VICReg (−0.036 at acc@100); removing noise or erase did **not** hurt and VICReg without erase scored higher (0.937 vs 0.913), so those two augmentations are not justified by this data. Shift removal made embeddings higher-rank (28–30) but not better.
- **Effective rank is not a quality measure here**: raw pixels and the random encoder have rank 44–46 yet worse accuracy than SimCLR (rank 22). Low rank is not itself the failure; the collapsed ablations (rank 4–6) are the ones that fail.

## Failure cases
Barlow Twins (above); `vicreg_no_var` collapses to rank ≈5.6 and 0.68 accuracy; supervised-from-scratch with 20 labels is worse than raw pixels (0.475) and has high variance (±0.093).

## Limitations
8×8 digits is tiny and easy; a raw-pixel probe already gets 0.876. Only 3 seeds, so sd estimates are rough; no hyperparameter search per method (SimCLR/VICReg weights were fixed a priori from the VICReg paper, only VICReg got no tuning either); no statistical test beyond paired win counts; probe uses only class-balanced labels; test set is 500 images (±~1.5 pts binomial noise per run). Augmentation ablations were run only for SimCLR and VICReg.

## How to run
```
pip install -r requirements.txt
python selfsup.py config.json results/results.json   # ~14 min on 4 CPU cores
python report.py                                     # tables + plots
python -m pytest -q tests                            # 7 tests
```
Seeds and all hyperparameters are in `config.json`.

## Ten interview questions
1. **Why does SimCLR need large batches?** Negatives come from the batch; more negatives tighten the InfoNCE bound. Here batch 16 cost only 0.007, because the dataset is tiny/easy.
2. **How do Barlow Twins/VICReg avoid collapse without negatives?** Variance/decorrelation terms force each embedding dimension to vary and be non-redundant.
3. **What is dimensional collapse?** Embeddings occupy a low-dim subspace; measured by effective rank.
4. **Why a projector?** The contrastive loss can discard information useful downstream; the projector absorbs that. It helped VICReg here but not SimCLR.
5. **Why does τ matter?** It sets how hard-negative-weighted the loss is; small τ focuses on hard negatives. 0.05 was marginally best here.
6. **Why was eff. rank not predictive of accuracy?** Raw pixels carry high-rank nuisance variance; invariance learning deliberately removes dimensions.
7. **Why did VICReg without the variance term fail?** The invariance term alone is minimised by constant outputs → collapse (rank 5.6).
8. **Why is supervised-from-scratch poor?** 20–100 labels overfit a CNN; early stopping/regularisation weren't tuned.
9. **What would you do about Barlow's poor result?** Tune λ, scale the loss to embedding dim, larger projector, more epochs; I did not, so cannot claim it is intrinsic.
10. **How reliable are these numbers?** 3 seeds and 500 test images; gaps under ~0.02 are not trustworthy.
