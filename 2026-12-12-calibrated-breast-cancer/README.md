# Does probability calibration help on breast-cancer diagnosis? (tabular modelling)

**Live demo:** https://tumour-probability.vercel.app (a study project, not a medical tool)

The demo runs logistic regression in the browser, refitted on all 569 records; the scores below come from cross-validation. To rebuild it: `python web/export.py`, then serve `web/site`.

## Problem
Predict whether a tumour is benign or malignant from 30 numeric features, and check whether the predicted *probabilities* can be trusted (calibration), not only the class labels.

## Data and licence
`sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic Breast Cancer, 569 rows, UCI ML Repository, CC BY 4.0). Bundled with scikit-learn, no download.

## Method
5-fold stratified CV repeated 2 times (10 folds total). Models: majority-class baseline, standardised logistic regression, `HistGradientBoostingClassifier`, and the same booster wrapped in `CalibratedClassifierCV` (sigmoid and isotonic, inner 3-fold). Metrics: accuracy, ROC AUC, Brier score, log loss, and expected calibration error (ECE, 10 equal-width bins). Values are means over the 10 folds (std in `metrics.json`).

## Baseline
Majority class (always predict the prior): accuracy 0.627.

## Results (measured, `python calib.py`)
| model | accuracy | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| majority baseline | 0.6274 | 0.5000 | 0.2338 | 0.6603 | 0.0046 |
| logistic regression | 0.9754 | 0.9950 | 0.0196 | 0.0744 | 0.0327 |
| boosting (raw) | 0.9692 | 0.9942 | 0.0250 | 0.1351 | 0.0303 |
| boosting + sigmoid | 0.9684 | 0.9941 | 0.0252 | 0.0997 | 0.0483 |
| boosting + isotonic | 0.9657 | 0.9925 | 0.0265 | 0.1014 | 0.0352 |

Plot: `reliability.png`. Findings: plain logistic regression is best on every metric except ECE (where the boosted raw model is marginally lower); calibration lowered the booster's log loss (0.135 to about 0.10) but did **not** improve Brier or ECE. The baseline's tiny ECE is an artefact: a constant prediction equal to the prior is trivially calibrated.

## Limitations
- Small dataset (569 rows); differences of ~0.005 accuracy are within fold-to-fold noise (see std in `metrics.json`).
- ECE with 10 bins on ~57 test rows per fold is noisy.
- No hyperparameter tuning; no clinical validation, not for medical use.

## How to run
```
pip install -r requirements.txt
python calib.py      # writes metrics.json and reliability.png
pytest -q
```

## Interview questions
1. **Why check calibration if AUC is 0.99?** AUC only measures ranking; decisions with costs or thresholds need probabilities that mean what they say.
2. **Sigmoid vs isotonic?** Sigmoid has 2 parameters and suits small data; isotonic is flexible but overfits with few samples.
3. **Why is the baseline's ECE low?** A constant equal to the class prior is perfectly calibrated on average, yet useless; ECE must be read with a discrimination metric.
4. **Why is calibration fit with inner CV?** Fitting the calibrator on the data the model trained on would use overconfident scores and leak.
5. **Why did logistic regression do so well?** Classes here are nearly linearly separable after scaling, and its log-loss objective yields naturally calibrated outputs.
