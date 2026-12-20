# Leakage-aware evaluation of the Breast Cancer Wisconsin (Diagnostic) benchmark

Code, results and figures for:

> L. Al-Omairi, Z. Alrikaby, N. A. Hussien. *Leakage-Aware Machine Learning for Breast Cancer Diagnosis:
> A Reproducible Evaluation of Discrimination, Calibration and Decision Thresholds.*

## Data
The public Breast Cancer Wisconsin (Diagnostic) dataset (UCI Machine Learning Repository, doi:10.24432/C5DW2B),
loaded with `sklearn.datasets.load_breast_cancer`. No data files need to be downloaded. Malignant is recoded to 1.

## Reproduce
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python code/analysis.py        # about 12 minutes on one CPU core
python code/fig1_workflow.py   # workflow figure
mkdir -p paper && python code/make_tables.py   # LaTeX tables used in the paper
```

## Fixed seeds
| Purpose | Seed |
|---|---|
| Locked 70/30 development/test split | 42 |
| 5-fold stratified CV folds (locked split) | 21 |
| Random forest / SVM model seed | 42 |
| Stratified bootstrap (2,000 resamples) | 50 |
| 100 repeated splits / their CV folds | 1000–1099 / 2000–2099 |

## Outputs
* `results/results.json` – locked-test metrics, bootstrap CIs, paired differences, calibration, threshold and DCA summaries
* `results/repeated_splits.csv`, `repeated_splits_summary.csv` – 100 re-tuned splits
* `results/threshold_curve.csv`, `decision_curve.csv`
* `figures/` – Figures 1–3 of the paper and the coefficient plot are written here when the scripts are run

## Licence
Code: MIT (see `LICENSE`). Results: CC BY 4.0.
