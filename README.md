# Dermatology (Erythemato-Squamous Disease) Classification — ML Final Project

Author :
1. Ichsan Ali Darmawan
2. Yohanes Gideon Omega Lekatompessy
3. Jason Clarence Young

Course: *Introduction to Machine Learning (Q)*, Department of Mathematics, ITS, 2026.
Dataset: [Kaggle — Dermatology Dataset (Classification)](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification) (UCI Dermatology, 366 patients, 34 features, 6 classes).
Second dataset: [UCI Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15) (699 samples, 9 cytologist scores on a 1–10 scale, benign/malignant). Not the 569-sample WDBC dataset.

## Project structure

```
machine-learning-project/
├── dataset/                      # dermatology_database_1.csv (Kaggle) + breast+cancer+wisconsin+original/ (UCI zip, unzipped)
├── notebooks/
│   ├── 01_EDA.ipynb              # exploratory data analysis (H1-H12) with explanations
│   ├── 02_Baselines_Overfitting.ipynb   # 9 baseline models + overfitting & leakage analysis
│   ├── 03_RRCP_RCNB.ipynb        # proposed model: RRCP (rater-robust conformal prediction) + RC-NB
│   ├── 04_WBC_Second_Dataset.ipynb      # second dataset: EDA, baselines, overfitting, RRCP, cross-dataset
│   └── 05_Confusion_Learning_Curves.ipynb  # confusion matrices (clean + worst re-rating) and learning curves of RC-NB vs RF
├── src/                          # shared code used by the notebooks
│   ├── config.py                 # paths, seed, feature groups, class names
│   ├── data.py                   # loading + validation of the CSV
│   ├── models.py                 # baseline model zoo (scikit-learn pipelines)
│   ├── evaluation.py             # repeated CV, corrected t-test, confusion, calibration
│   ├── rater.py                  # ±1 re-rating neighbourhoods, rater noise, RF-aug, RC-NB
│   ├── conformal.py              # split conformal + rater-robust sets, experiment loop
│   ├── wbc.py                    # loader for Breast Cancer Wisconsin (Original)
│   └── plotting.py               # figure helpers (vertical layout, exact value labels)
├── figures/                      # every figure saved as PNG by the notebooks
├── results/                      # every table saved as CSV by the notebooks
├── tools/                        # scripts that (re)generate the notebooks
├── requirements.txt
└── README.md
```

## How to run (Windows, PowerShell)

Requirements: Python 3.10–3.12.

```powershell
cd "D:\Python Program\machine-learning-project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name derm-ml --display-name "Python (derm-ml)"
jupyter lab
```

Then open `notebooks/01_EDA.ipynb`, choose the kernel **Python (derm-ml)**, and run *Run → Run All Cells*. Do the same for `02_Baselines_Overfitting.ipynb`, `03_RRCP_RCNB.ipynb`, `04_WBC_Second_Dataset.ipynb` and `05_Confusion_Learning_Curves.ipynb` (run 05 after 03 and 04, because it checks its numbers against their results).

Run the notebooks in order (01 → 04; notebook 04 reads the saved results of 03 for the cross-dataset table). Approximate runtimes: 01 under 1 minute, 02 about 4–10 minutes, 03 about 12–15 minutes, 04 about 7 minutes. Notebooks 02–04 have a `FAST = True` switch in their first code cell for a 2–3 minute check run.

To run everything without opening Jupyter:

```powershell
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Baselines_Overfitting.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_RRCP_RCNB.ipynb --ExecutePreprocessor.timeout=3600
jupyter nbconvert --to notebook --execute --inplace 04_WBC_Second_Dataset.ipynb --ExecutePreprocessor.timeout=3600
jupyter nbconvert --to notebook --execute --inplace 05_Confusion_Learning_Curves.ipynb --ExecutePreprocessor.timeout=3600
```

If PowerShell blocks `Activate.ps1`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Evaluation protocol

- Repeated stratified 5-fold CV × 10 repeats (seed 42); identical folds for every model.
- Age (9 missing values, including one recorded as 0) is imputed with the training-fold median inside each pipeline.
- Model comparison: Nadeau–Bengio corrected resampled t-test.
- Overfitting checks: train/test gap, learning curves, validation curves, OOB vs CV, nested CV, label-permutation test, leakage checks, fold-score spread, calibration.

## Main baseline results (5 × 10 CV)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| ExtraTrees | 0.9811 ± 0.0135 | 0.9788 ± 0.0153 |
| CategoricalNB | 0.9776 ± 0.0170 | 0.9749 ± 0.0193 |
| SVM-RBF | 0.9738 ± 0.0191 | 0.9712 ± 0.0211 |
| RandomForest | 0.9732 ± 0.0177 | 0.9687 ± 0.0210 |
| LogReg | 0.9694 ± 0.0218 | 0.9661 ± 0.0242 |
| kNN (k=5) | 0.9596 ± 0.0242 | 0.9574 ± 0.0260 |
| CART (gini) | 0.9396 ± 0.0209 | 0.9247 ± 0.0309 |
| C4.5-like (entropy) | 0.9358 ± 0.0304 | 0.9126 ± 0.0373 |

## Proposed model

**RRCP + RC-NB** (two layers):
1. **RC-NB** (Rater-Channel Naive Bayes) is the base model. It is a categorical Naive Bayes in which every clinician score is modelled as a noisy (±1) copy of a latent true score.
2. **RRCP** (Rater-Robust Conformal Prediction) turns the probabilities into a set of diagnoses. The set is the union of split-conformal sets over **all** re-ratings of up to k scores by ±1, found by exact enumeration with no smoothing. It is guaranteed to contain the true diagnosis with probability ≥ 1 − α for any such re-rating (theorem and proof in notebook 03, Section 4.0).

RRCP works on top of any base model. RF, ExtraTrees, CatNB and RF-aug (Random Forest trained with simulated re-ratings) are compared as alternative bases.

## Proposed model results (notebook 03, α = 0.05, worst single ±1 re-rating)

| Base model under RRCP | Clean accuracy | Worst-case argmax accuracy | Standard CP coverage | **RRCP (k=1) coverage** | RRCP mean set size |
|---|---|---|---|---|---|
| RF | 0.9724 | 0.819 | 0.870 | **0.992** | 1.896 |
| RF-aug (modified) | 0.9724 | 0.863 | 0.904 | **0.994** | 1.678 |
| CatNB | 0.9773 | 0.860 | 0.874 | **0.987** | 1.404 |
| RC-NB (modified) | 0.9730 | 0.888 | 0.907 | **0.984** | 1.325 |

## Second dataset results (notebook 04, WBC Original, α = 0.05)

| Base model | Clean accuracy | Accuracy after dedup | Worst-case drop | Standard CP worst coverage | **RCP-1 worst coverage** | RCP-1 worst size |
|---|---|---|---|---|---|---|
| RF | 0.9680 | 0.9527 | 1.80 pp | 0.954 | **0.973** | 1.055 |
| RF-aug (modified) | 0.9652 | 0.9486 | 2.26 pp | 0.948 | **0.972** | 1.069 |
| CatNB | 0.9731 | 0.9542 | 0.89 pp | 0.966 | **0.975** | 1.042 |
| RC-NB (modified) | 0.9728 | 0.9521 | 0.62 pp | 0.968 | **0.974** | 1.032 |

Worst-case drop = clean accuracy minus accuracy under the worst single ±1 re-rating (Dermatology: 8.7–15.5 pp).

## Certificates and k = 2 (notebooks 03 and 04)

Certified accuracy is the fraction of patients whose diagnosis is correct **and** unchanged for every re-rating of up to k scores by ±1, found by exact enumeration.

| Base model | Derm k=1 | Derm k=2 | WBC k=1 | WBC k=2 |
|---|---|---|---|---|
| RF | 0.819 | 0.602 | 0.950 | 0.938 |
| RF-aug | 0.863 | 0.717 | 0.943 | 0.930 |
| CatNB | 0.860 | 0.698 | 0.964 | 0.941 |
| **RC-NB** | **0.888** | **0.759** | **0.966** | **0.951** |

WBC exact worst case for k = 2, enumerating every re-rating of up to two scores: RRCP (RCP-2) covers 0.973–0.976 with 0 violations of the theorem. The standard conformal set falls to 0.938–0.954.
