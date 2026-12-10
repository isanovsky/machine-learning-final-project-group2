"""Generates notebooks/02_Baselines_Overfitting.ipynb. Run: python tools/build_02_baselines.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbtools import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r"""
# 02 — Baseline Models and Overfitting Analysis

**Goal.** Establish strong, honestly evaluated baselines on the Dermatology dataset, and check in depth whether any of them overfits. These numbers are the reference that the proposed rater-robust model (next notebook) must be compared against.

**Protocol (derived from the EDA in `01_EDA.ipynb`)**
- Repeated stratified 5-fold cross-validation, 10 repeats (50 train/test splits). The splitter shuffles, which is required because same-class patients are clustered in the file (EDA H11).
- 5 folds rather than 10, so that each test fold contains about 4 PRP patients (only 20 in total, EDA H3).
- Every model is a scikit-learn `Pipeline`: age is imputed with the median **fitted on the training fold only** (EDA H2). No class-wise imputation.
- All models are evaluated on **identical folds**, so their per-fold scores can be compared with a paired test (Nadeau–Bengio corrected resampled t-test).
- Metrics: accuracy, macro-F1 (each class counts equally), balanced accuracy and log-loss (quality of the predicted probabilities).
- Every model is also evaluated **without age**, because age is a shortcut for PRP (EDA H5).

**Overfitting analysis (Section 5):** train vs test gap, learning curves, validation (complexity) curves, out-of-bag vs CV estimate, nested CV for tuned models, label-permutation test, leakage checks, and the spread of fold scores.

**Runtime:** about 10–20 minutes on a normal laptop (most of it is Random Forest / ExtraTrees with 500 trees). Set `FAST = True` below for a quick run with fewer repeats and trees.
""")

md("## 0. Setup")
code(r"""
import sys, pathlib, time, warnings
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedStratifiedKFold, StratifiedKFold,
                                     learning_curve, permutation_test_score, validation_curve)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import AGE, CLASS_SHORT, RESULTS_DIR, SEED
from src.data import load_raw, get_xy
from src.models import get_baselines
from src.evaluation import (compare_to_reference, errors_per_repeat, make_cv, per_class_f1,
                            pooled_confusion, reliability_table, run_cv, summarize)
from src.plotting import (PALETTE, bar_labeled, barh_labeled, heatmap_labeled, line_labeled, save,
                          setup, vfig)

FAST = False                      # True = quick check (3 repeats, 200 trees)
N_REPEATS = 3 if FAST else 10
N_TREES = 200 if FAST else 500
N_PERM = 30 if FAST else 100

setup()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 4)
df = load_raw()
X, y = get_xy(df)
X_noage, _ = get_xy(df, drop_age=True)
print("X:", X.shape, "| classes:", dict(zip(CLASS_SHORT, np.bincount(y))))
""")

md(r"""
## 1. Baseline models
| Model | Why it is included | Course topic |
|---|---|---|
| Majority | Sanity floor: always predicts the largest class (PSO). Any useful model must beat it by far. | — |
| CategoricalNB | Treats each 0–3 score as a category; age is cut into 5 quantile bins. The natural Bayesian baseline. | Bayesian learning, Naive Bayes |
| LogReg | Linear multinomial model on standardised inputs (L2, C = 1). | — |
| kNN (k = 5) | Distance-based; reflects how well-separated the classes are (EDA H12). | — |
| SVM-RBF | Strong non-linear kernel baseline. | — |
| CART (gini) | Single decision tree, Gini impurity, fully grown. | Decision trees (CART) |
| C4.5-like (entropy) | Single tree with the information-gain (entropy) criterion. | ID3 / C4.5 |
| RandomForest | Bagged trees with random feature subsets; the best-known model on this dataset. | Ensembles of trees |
| ExtraTrees | Extremely randomised trees; reported as one of the strongest models here. | Ensembles of trees |

All hyperparameters are scikit-learn defaults (500 trees for the forests). Section 5.5 checks whether tuning them would change the picture.
""")
code(r"""
models = get_baselines(X.columns, n_trees=N_TREES)
ORDER = list(models)
cv = make_cv(n_repeats=N_REPEATS)
t0 = time.time()
folds, oof = run_cv(models, X, y, cv)
folds.to_csv(RESULTS_DIR / "baseline_folds.csv", index=False)
print(f"{len(models)} models x {cv.get_n_splits()} folds in {time.time() - t0:.0f} s")
""")

md(r"""
## 2. Main results (mean ± standard deviation over the 50 test folds)
""")
code(r"""
summ = summarize(folds, ORDER)
summ.to_csv(RESULTS_DIR / "baseline_summary.csv")
table = pd.DataFrame({
    "accuracy": [f"{m:.4f} ± {s:.4f}" for m, s in zip(summ.test_accuracy_mean, summ.test_accuracy_sd)],
    "macro-F1": [f"{m:.4f} ± {s:.4f}" for m, s in zip(summ.test_macro_f1_mean, summ.test_macro_f1_sd)],
    "balanced acc.": [f"{m:.4f} ± {s:.4f}" for m, s in zip(summ.test_balanced_acc_mean, summ.test_balanced_acc_sd)],
    "log-loss": [f"{m:.4f} ± {s:.4f}" for m, s in zip(summ.test_log_loss_mean, summ.test_log_loss_sd)],
}, index=summ.index)
table
""")
code(r"""
s = summ.drop(index="Majority")      # the floor is shown in the table; it would squash the bar scale
fig, axes = vfig(3, height=4.6)
barh_labeled(axes[0], s.index, s.test_accuracy_mean.values, xerr=s.test_accuracy_sd.values, fmt="{:.4f}",
             color=PALETTE[1], title="Test accuracy (mean ± SD over 50 folds)", xlabel="Accuracy")
barh_labeled(axes[1], s.index, s.test_macro_f1_mean.values, xerr=s.test_macro_f1_sd.values, fmt="{:.4f}",
             color=PALETTE[0], title="Test macro-F1 (mean ± SD over 50 folds)", xlabel="Macro-F1")
barh_labeled(axes[2], s.index, s.test_log_loss_mean.values, xerr=s.test_log_loss_sd.values, fmt="{:.3f}",
             color=PALETTE[2], title="Test log-loss (lower is better; mean ± SD)", xlabel="Log-loss")
for ax in axes[:2]:
    ax.set_xlim(0.80, 1.06)
save(fig, "bl_main_results")
print(f"Majority baseline: accuracy {summ.loc['Majority', 'test_accuracy_mean']:.4f}, "
      f"macro-F1 {summ.loc['Majority', 'test_macro_f1_mean']:.4f}")
""")

md(r"""
### Number of misclassified patients per full pass over the data
Accuracy differences of a few tenths of a percent are hard to read. Because every repeat predicts each of the 366 patients exactly once, we can count how many patients are misclassified per repeat.
""")
code(r"""
err = pd.DataFrame({m: errors_per_repeat(oof[m], y) for m in ORDER if m != "Majority"})
err_stats = err.agg(["mean", "std", "min", "max"]).T.sort_values("mean")
err_stats.to_csv(RESULTS_DIR / "baseline_errors_per_repeat.csv")
fig, axes = vfig(1, height=4.8)
barh_labeled(axes[0], err_stats.index, err_stats["mean"].values, xerr=err_stats["std"].values, fmt="{:.1f}",
             color=PALETTE[3], title="Misclassified patients per pass over all 366 patients (mean ± SD over repeats)",
             xlabel="Number of misclassified patients (out of 366)")
save(fig, "bl_errors_per_pass")
err_stats.round(2)
""")

md(r"""
## 3. Are the differences statistically significant?
Scores from the 50 folds are **not independent**: the training sets overlap heavily, so an ordinary paired t-test is far too optimistic. We use the corrected resampled t-test of Nadeau & Bengio (2003) in its repeated k-fold form (Bouckaert & Frank 2004):

$$t = \frac{\bar d}{\sqrt{\left(\frac{1}{J} + \frac{n_{test}}{n_{train}}\right)\hat\sigma_d^2}}, \qquad df = J-1,$$

where $d$ is the per-fold difference to the reference model (Random Forest), $J = 50$ folds, and $n_{test}/n_{train} = 1/4$. "Wins / ties / losses" count the folds in which a model is better than, equal to, or worse than RF.
""")
code(r"""
cmp_acc = compare_to_reference(folds, "RandomForest", "test_accuracy")
cmp_f1 = compare_to_reference(folds, "RandomForest", "test_macro_f1")
cmp = cmp_acc.join(cmp_f1[["mean_diff", "p_value"]], rsuffix="_macroF1")
cmp.to_csv(RESULTS_DIR / "baseline_vs_rf_ttest.csv")
cmp_plot = cmp.drop(index="Majority").sort_values("mean_diff")
fig, axes = vfig(1, height=4.8)
bars = axes[0].barh(cmp_plot.index, 100 * cmp_plot.mean_diff,
                    color=[PALETTE[4] if d > 0 else PALETTE[3] for d in cmp_plot.mean_diff])
axes[0].bar_label(bars, labels=[f"{100 * d:+.2f} pp (p = {p:.3f})" for d, p in zip(cmp_plot.mean_diff, cmp_plot.p_value)],
                  padding=4, fontsize=9)
axes[0].axvline(0, color="black", lw=1)
lo, hi = 100 * cmp_plot.mean_diff.min(), 100 * cmp_plot.mean_diff.max()
axes[0].set_xlim(lo * 1.6 if lo < 0 else -1, max(hi * 1.9, 1.5))
axes[0].set_xlabel("Accuracy difference to RandomForest (percentage points)")
axes[0].set_title("Accuracy difference to RandomForest with corrected t-test p-values")
save(fig, "bl_ttest_vs_rf")
cmp.round(4)
""")

md(r"""
## 4. Which classes are hard?
Confusion matrices are summed over all test folds of all repeats (each patient appears once per repeat, so every row sums to 10 × class size). Per-class F1 shows which diseases each model struggles with.
""")
code(r"""
f1_cls = pd.DataFrame({m: per_class_f1(oof[m], y) for m in ORDER if m != "Majority"}, index=CLASS_SHORT).T
f1_cls.to_csv(RESULTS_DIR / "baseline_per_class_f1.csv")
fig, axes = vfig(1, height=5.2)
heatmap_labeled(axes[0], f1_cls, fmt=".3f", cmap="RdYlGn", vmin=0.80, vmax=1.0,
                title="Per-class F1 (pooled over all test folds)")
save(fig, "bl_per_class_f1")

for name in ["RandomForest", "LogReg"]:
    cm = pooled_confusion(oof[name], y)
    fig, axes = vfig(1, height=5.0, width=8)
    heatmap_labeled(axes[0], pd.DataFrame(cm, index=CLASS_SHORT, columns=CLASS_SHORT), fmt="d", cmap="Blues",
                    title=f"{name}: confusion matrix summed over {N_REPEATS} repeats (rows = true class)")
    axes[0].set_xlabel("Predicted class"); axes[0].set_ylabel("True class")
    save(fig, f"bl_confusion_{name}")
""")

md(r"""
## 5. Overfitting analysis
A model **overfits** when it learns patterns that are specific to the training sample (noise, individual patients) and do not generalise. On a small dataset (366 patients, 34 features) this is a real risk, so we look at it from eight angles:

| # | Diagnostic | What would indicate overfitting |
|---|---|---|
| 5.1 | Train vs test gap | Large gap between training and test score, especially in log-loss |
| 5.2 | Learning curves | Test score still far below training score at full size; gap not closing |
| 5.3 | Validation (complexity) curves | Test score falling while training score keeps rising as complexity grows |
| 5.4 | Out-of-bag vs CV | OOB estimate much lower than the CV estimate (or vice versa) |
| 5.5 | Nested CV | Inner (tuning) score clearly above the outer (honest) score = optimistic tuning |
| 5.6 | Permutation test | Model scoring well on shuffled labels = it memorises instead of learning |
| 5.7 | Leakage checks | Unshuffled folds, age shortcut, class-wise imputation inflating the score |
| 5.8 | Fold-score spread | Very unstable scores across folds = high variance |

**Important nuance:** tree ensembles almost always reach 100% *training* accuracy. That alone is not overfitting; what matters is whether the **test** score suffers and whether the gap closes with more data.
""")

md("### 5.1 Train vs test gap")
code(r"""
gap = summ.drop(index="Majority")[["train_accuracy_mean", "test_accuracy_mean", "gap_accuracy",
                                    "train_log_loss_mean", "test_log_loss_mean", "gap_log_loss"]]
gap.to_csv(RESULTS_DIR / "overfit_train_test_gap.csv")
fig, axes = vfig(2, height=4.6)
barh_labeled(axes[0], gap.index, 100 * gap.gap_accuracy.values, fmt="{:.2f} pp", color=PALETTE[3],
             title="Accuracy gap = train accuracy - test accuracy (percentage points)", xlabel="Gap (pp)")
barh_labeled(axes[1], gap.index, gap.gap_log_loss.values, fmt="{:.3f}", color=PALETTE[2],
             title="Log-loss gap = test log-loss - train log-loss", xlabel="Gap (nats)")
save(fig, "overfit_train_test_gap")
gap.round(4)
""")

md(r"""
### 5.2 Learning curves
Each model is trained on 10%–100% of every training fold (repeated stratified 5-fold, 3 repeats) and scored on the training part it saw and on the held-out fold. One chart per model; every point shows its exact value.
""")
code(r"""
lc_models = ["CART (gini)", "RandomForest", "ExtraTrees", "LogReg", "CategoricalNB", "SVM-RBF"]
sizes = np.linspace(0.1, 1.0, 8)
lc_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
lc_rows = []
fig, axes = vfig(len(lc_models), height=4.3)
for ax, name in zip(axes, lc_models):
    n_abs, tr, te = learning_curve(clone(models[name]), X, y, train_sizes=sizes, cv=lc_cv,
                                   scoring="accuracy", n_jobs=-1, shuffle=True, random_state=SEED)
    trm, tem, tes = tr.mean(1), te.mean(1), te.std(1)
    line_labeled(ax, n_abs, trm, label="train", color=PALETTE[0], offset=7)
    line_labeled(ax, n_abs, tem, label="test (CV)", color=PALETTE[3], offset=-14, band=(tem - tes, tem + tes))
    ax.set_ylim(min(0.6, tem.min() - 0.05), 1.04)
    ax.set_xlabel("Number of training patients"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Learning curve - {name} (final gap = {100 * (trm[-1] - tem[-1]):.2f} pp)")
    ax.legend(loc="lower right")
    lc_rows += [{"model": name, "n_train": n, "train_acc": a, "test_acc": b, "test_sd": c}
                for n, a, b, c in zip(n_abs, trm, tem, tes)]
save(fig, "overfit_learning_curves")
lc = pd.DataFrame(lc_rows); lc.to_csv(RESULTS_DIR / "overfit_learning_curves.csv", index=False)
lc.pivot(index="n_train", columns="model", values="test_acc").round(4)
""")

md(r"""
### 5.3 Validation (complexity) curves
We vary the main complexity parameter of four models and watch train and test accuracy. The classic overfitting signature is a test curve that *rises then falls* while the training curve keeps rising.
""")
code(r"""
vc_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
rf_small = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))])
vc_specs = [
    ("CART (gini): max_depth", models["CART (gini)"], "clf__max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 15, None]),
    ("RandomForest: min_samples_leaf", rf_small, "clf__min_samples_leaf", [1, 2, 4, 8, 16, 32, 64]),
    ("kNN: n_neighbors (k)", models["kNN (k=5)"], "clf__n_neighbors", [1, 3, 5, 7, 11, 15, 21, 31, 51]),
    ("LogReg: inverse regularisation C", models["LogReg"], "clf__C", [0.001, 0.01, 0.1, 1, 10, 100, 1000]),
]
vc_rows = []
fig, axes = vfig(len(vc_specs), height=4.3)
for ax, (title, est, param, grid) in zip(axes, vc_specs):
    tr, te = validation_curve(clone(est), X, y, param_name=param, param_range=grid, cv=vc_cv,
                              scoring="accuracy", n_jobs=-1)
    xs = np.arange(len(grid))
    trm, tem, tes = tr.mean(1), te.mean(1), te.std(1)
    line_labeled(ax, xs, trm, label="train", color=PALETTE[0], offset=7)
    line_labeled(ax, xs, tem, label="test (CV)", color=PALETTE[3], offset=-14, band=(tem - tes, tem + tes))
    ax.set_xticks(xs, ["None" if g is None else str(g) for g in grid])
    best = int(np.argmax(tem))
    ax.axvline(best, color=PALETTE[4], ls="--")
    ax.set_ylim(min(0.5, tem.min() - 0.1), 1.06)
    ax.set_xlabel(param.replace("clf__", "")); ax.set_ylabel("Accuracy")
    ax.set_title(f"Validation curve - {title} (best test at {grid[best]})")
    ax.legend(loc="lower left")
    vc_rows += [{"curve": title, "value": str(g), "train_acc": a, "test_acc": b} for g, a, b in zip(grid, trm, tem)]
save(fig, "overfit_validation_curves")
pd.DataFrame(vc_rows).to_csv(RESULTS_DIR / "overfit_validation_curves.csv", index=False)
""")

md(r"""
### 5.4 Out-of-bag (OOB) estimate vs cross-validation
Every tree of a random forest is trained on a bootstrap sample; the ~37% of patients left out of a tree can be used to test it. The OOB accuracy is therefore an internal, nearly unbiased estimate of test accuracy. If it agrees with the CV estimate, the CV numbers are trustworthy. We also show how the OOB accuracy changes with the number of trees.
""")
code(r"""
Xi = SimpleImputer(strategy="median").fit_transform(X)   # OOB uses the full data; only 9 ages are imputed
trees = [25, 50, 100, 200, 300, 500, 750, 1000]
oob = []
for n in trees:
    rf = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=SEED, n_jobs=-1).fit(Xi, y)
    oob.append(rf.oob_score_)
cv_rf = summ.loc["RandomForest", "test_accuracy_mean"]
fig, axes = vfig(1, height=4.6)
line_labeled(axes[0], trees, oob, label="OOB accuracy", color=PALETTE[0], fmt="{:.4f}")
axes[0].axhline(cv_rf, color=PALETTE[3], ls="--", label=f"5x{N_REPEATS} CV accuracy = {cv_rf:.4f}")
axes[0].set_xlabel("Number of trees"); axes[0].set_ylabel("Accuracy"); axes[0].legend(loc="lower right")
axes[0].set_ylim(min(oob) - 0.01, 1.0)
axes[0].set_title("Random Forest: out-of-bag accuracy vs number of trees")
save(fig, "overfit_oob_vs_cv")
pd.DataFrame({"n_trees": trees, "oob_accuracy": oob}).round(4)
""")

md(r"""
### 5.5 Nested cross-validation: would hyperparameter tuning overfit?
If we tune hyperparameters with CV and then report that same CV score, the score is optimistically biased (the tuning has "seen" the test folds). Nested CV removes the bias: an **inner** 5-fold grid search picks the hyperparameters using only the outer training fold, and the **outer** fold measures the tuned model on unseen patients. The difference *inner best score − outer score* measures how much tuning would overfit.
""")
code(r"""
grids = {
    "CART (gini)": {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5]},
    "RandomForest": {"clf__max_features": ["sqrt", 0.5], "clf__min_samples_leaf": [1, 3]},
    "LogReg": {"clf__C": [0.01, 0.1, 1, 10]},
    "SVM-RBF": {"clf__C": [0.3, 1, 3, 10], "clf__gamma": ["scale", 0.01]},
    "kNN (k=5)": {"clf__n_neighbors": [1, 3, 5, 9, 15]},
}
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED + 1)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
nest_rows = []
for name, grid in grids.items():
    est = clone(models[name])
    if name == "RandomForest":
        est.set_params(clf__n_estimators=200)
    for k, (tr, te) in enumerate(outer.split(X, y)):
        gs = GridSearchCV(est, grid, cv=inner, scoring="accuracy", n_jobs=-1).fit(X.iloc[tr], y[tr])
        nest_rows.append({"model": name, "fold": k, "inner_best": gs.best_score_,
                          "outer_test": gs.score(X.iloc[te], y[te]), "best_params": str(gs.best_params_)})
nest = pd.DataFrame(nest_rows)
nest.to_csv(RESULTS_DIR / "overfit_nested_cv.csv", index=False)
ns = nest.groupby("model")[["inner_best", "outer_test"]].mean()
ns["optimism_pp"] = 100 * (ns.inner_best - ns.outer_test)
ns["default_cv"] = summ.loc[ns.index, "test_accuracy_mean"]
fig, axes = vfig(2, height=4.4)
barh_labeled(axes[0], ns.index, ns.optimism_pp.values, fmt="{:+.2f} pp", color=PALETTE[5],
             title="Nested CV: optimism of tuning = inner best score - outer test score", xlabel="Percentage points")
axes[0].axvline(0, color="black", lw=1)
x = np.arange(len(ns)); w = 0.38
b1 = axes[1].barh(x - w / 2, ns.default_cv, w, label="default hyperparameters (5x10 CV)", color=PALETTE[1])
b2 = axes[1].barh(x + w / 2, ns.outer_test, w, label="tuned (nested CV, outer score)", color=PALETTE[2])
for b in (b1, b2):
    axes[1].bar_label(b, fmt="%.4f", padding=3, fontsize=9)
axes[1].set_yticks(x, ns.index); axes[1].invert_yaxis(); axes[1].set_xlim(0.85, 1.03); axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
axes[1].set_title("Default vs tuned test accuracy"); axes[1].set_xlabel("Accuracy")
save(fig, "overfit_nested_cv")
print(nest.groupby("model").best_params.agg(lambda s: s.value_counts().index[0]).to_string())
ns.round(4)
""")

md(r"""
### 5.6 Label-permutation test: is the model learning real structure?
We shuffle the labels many times, re-run 5-fold CV each time, and record the accuracy. This gives the accuracy a model reaches when there is **no** real relationship between features and labels. If the true accuracy lies far outside that null distribution, the model learns genuine structure rather than memorising patients. The p-value is (number of permuted scores ≥ true score + 1) / (number of permutations + 1).
""")
code(r"""
perm_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
perm_models = {"RandomForest": rf_small, "LogReg": models["LogReg"], "CART (gini)": models["CART (gini)"]}
perm_rows = []
fig, axes = vfig(len(perm_models), height=4.0)
for ax, (name, est) in zip(axes, perm_models.items()):
    score, perm_scores, p = permutation_test_score(clone(est), X, y, cv=perm_cv, n_permutations=N_PERM,
                                                   scoring="accuracy", n_jobs=-1, random_state=SEED)
    ax.hist(perm_scores, bins=15, color=PALETTE[6], alpha=0.8, label=f"accuracy on shuffled labels ({N_PERM} runs)")
    ax.axvline(score, color=PALETTE[3], lw=2, label="accuracy on true labels")
    ax.annotate(f"true = {score:.4f}\np = {p:.4f}", (score, ax.get_ylim()[1] * 0.8), xytext=(-110, 0),
                textcoords="offset points", fontsize=10, color=PALETTE[3], fontweight="bold")
    ax.annotate(f"null mean = {perm_scores.mean():.4f}\nnull max = {perm_scores.max():.4f}",
                (perm_scores.mean(), ax.get_ylim()[1] * 0.5), xytext=(10, 0), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 1.02); ax.set_xlabel("5-fold CV accuracy"); ax.set_ylabel("Count")
    ax.set_title(f"Permutation test - {name}"); ax.legend(loc="upper center")
    perm_rows.append({"model": name, "true_accuracy": score, "null_mean": perm_scores.mean(),
                      "null_max": perm_scores.max(), "p_value": p})
save(fig, "overfit_permutation_test")
pd.DataFrame(perm_rows).round(4)
""")

md(r"""
### 5.7 Leakage checks
Three ways in which the evaluation itself could be "too good to be true":

1. **Unshuffled folds.** Splitting the file in order without shuffling (EDA H11).
2. **Age shortcut.** How much of the performance, especially on PRP, depends on age (EDA H5)? All models are re-run without age on the same folds.
3. **Class-wise imputation.** Filling missing ages with the median of the patient's own class (wrong, because it uses the label) versus the overall median inside the training fold (correct).
""")
code(r"""
# (1) unshuffled vs shuffled folds, Random Forest
rf_def = models["RandomForest"]
def fold_scores(splitter):
    return np.array([clone(rf_def).fit(X.iloc[tr], y[tr]).score(X.iloc[te], y[te]) for tr, te in splitter.split(X, y)])
s_unsh = fold_scores(KFold(5, shuffle=False))
s_sh = fold_scores(StratifiedKFold(5, shuffle=True, random_state=SEED))
lab = [f"fold {i + 1}" for i in range(5)]
fig, axes = vfig(1, height=4.4)
x = np.arange(5); w = 0.38
b1 = axes[0].bar(x - w / 2, s_unsh, w, label=f"unshuffled KFold (mean {s_unsh.mean():.4f}, SD {s_unsh.std(ddof=1):.4f})", color=PALETTE[2])
b2 = axes[0].bar(x + w / 2, s_sh, w, label=f"shuffled StratifiedKFold (mean {s_sh.mean():.4f}, SD {s_sh.std(ddof=1):.4f})", color=PALETTE[4])
for b in (b1, b2):
    axes[0].bar_label(b, fmt="%.4f", padding=3, fontsize=9)
axes[0].set_xticks(x, lab); axes[0].set_ylim(0.85, 1.04); axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
axes[0].set_ylabel("Accuracy"); axes[0].set_title("Leakage check 1 - Random Forest accuracy per fold: unshuffled vs shuffled split")
save(fig, "leak_shuffle")
""")
code(r"""
# (2) with vs without age, same folds
noage_models = {m: models[m] for m in ["CategoricalNB", "LogReg", "RandomForest", "ExtraTrees"]}
noage_models["CategoricalNB"] = get_baselines(X_noage.columns, n_trees=N_TREES)["CategoricalNB"]
folds_na, oof_na = run_cv(noage_models, X_noage, y, make_cv(n_repeats=N_REPEATS))
folds_na.to_csv(RESULTS_DIR / "baseline_noage_folds.csv", index=False)
summ_na = summarize(folds_na, list(noage_models))
cmp_age = pd.DataFrame({
    "acc_with_age": summ.loc[summ_na.index, "test_accuracy_mean"], "acc_without_age": summ_na.test_accuracy_mean,
    "macroF1_with_age": summ.loc[summ_na.index, "test_macro_f1_mean"], "macroF1_without_age": summ_na.test_macro_f1_mean,
    "PRP_F1_with_age": [per_class_f1(oof[m], y)[5] for m in summ_na.index],
    "PRP_F1_without_age": [per_class_f1(oof_na[m], y)[5] for m in summ_na.index],
})
cmp_age.to_csv(RESULTS_DIR / "leak_age_ablation.csv")
fig, axes = vfig(2, height=4.4)
for ax, (a, b, title) in zip(axes, [("acc_with_age", "acc_without_age", "Test accuracy"),
                                    ("PRP_F1_with_age", "PRP_F1_without_age", "F1 on PRP (the class age predicts)")]):
    x = np.arange(len(cmp_age)); w = 0.38
    b1 = ax.barh(x - w / 2, cmp_age[a], w, label="with age", color=PALETTE[1])
    b2 = ax.barh(x + w / 2, cmp_age[b], w, label="without age", color=PALETTE[2])
    for bb in (b1, b2):
        ax.bar_label(bb, fmt="%.4f", padding=3, fontsize=9)
    ax.set_yticks(x, cmp_age.index); ax.invert_yaxis()
    ax.set_xlim(min(cmp_age[[a, b]].min()) - 0.08, 1.04); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title(f"Leakage check 2 - {title}: with vs without age")
save(fig, "leak_age")
cmp_age.round(4)
""")
code(r"""
# (3) class-wise imputation (leaky) vs in-fold overall median (correct)
X_leaky = X.copy()
X_leaky[AGE] = X_leaky[AGE].fillna(df.groupby("class")[AGE].transform("median"))
leak_models = {m: models[m] for m in ["CategoricalNB", "RandomForest"]}
f_leak, _ = run_cv(leak_models, X_leaky, y, make_cv(n_repeats=N_REPEATS))
leak = pd.DataFrame({"correct (in-fold median)": summ.loc[list(leak_models), "test_accuracy_mean"],
                     "leaky (class median)": summarize(f_leak, list(leak_models)).test_accuracy_mean})
leak["difference_pp"] = 100 * (leak.iloc[:, 1] - leak.iloc[:, 0])
leak.to_csv(RESULTS_DIR / "leak_imputation.csv")
fig, axes = vfig(1, height=3.6)
x = np.arange(len(leak)); w = 0.38
b1 = axes[0].barh(x - w / 2, leak.iloc[:, 0], w, label=leak.columns[0], color=PALETTE[4])
b2 = axes[0].barh(x + w / 2, leak.iloc[:, 1], w, label=leak.columns[1], color=PALETTE[3])
for b in (b1, b2):
    axes[0].bar_label(b, fmt="%.4f", padding=3, fontsize=9)
axes[0].set_yticks(x, leak.index); axes[0].invert_yaxis(); axes[0].set_xlim(0.9, 1.02); axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
axes[0].set_title("Leakage check 3 - Test accuracy with correct vs leaky age imputation")
save(fig, "leak_imputation")
leak.round(4)
""")

md(r"""
### 5.8 Spread of the fold scores
A model that overfits tends to be **unstable**: its test score changes a lot from one split to the next. The box plot shows the 50 test accuracies per model; the median and the interquartile range are written next to each box.
""")
code(r"""
order = summ.drop(index="Majority").sort_values("test_accuracy_mean").index
data = [folds.loc[folds.model == m, "test_accuracy"].values for m in order]
fig, axes = vfig(1, height=6.0)
ax = axes[0]
ax.boxplot(data, vert=False, tick_labels=order)
for i, v in enumerate(data, start=1):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.text(1.003, i, f"median {med:.4f} | IQR {q1:.4f}-{q3:.4f} | min {v.min():.4f}", va="center", fontsize=8)
ax.set_xlim(min(map(np.min, data)) - 0.01, 1.11)
ax.set_xlabel("Test accuracy per fold"); ax.set_title(f"Distribution of test accuracy over the {len(data[0])} folds")
save(fig, "overfit_fold_spread")
""")

md(r"""
## 6. Calibration: can the predicted probabilities be trusted?
The proposed model will build prediction **sets** from the predicted probabilities, so their quality matters. A reliability diagram groups predictions by confidence (the highest predicted probability) and compares the mean confidence with the actual accuracy in each bin. The expected calibration error (ECE) is the weighted mean gap; 0 is perfect.
""")
code(r"""
cal_rows = []
cal_models = ["RandomForest", "ExtraTrees", "LogReg", "CategoricalNB", "SVM-RBF"]
fig, axes = vfig(len(cal_models), height=4.3)
for ax, name in zip(axes, cal_models):
    t, ece = reliability_table(oof[name], y)
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="perfect calibration")
    line_labeled(ax, t.confidence.values, t.accuracy.values, label="model", color=PALETTE[0], fmt="{:.3f}")
    for cx, cy, n in zip(t.confidence, t.accuracy, t.n):
        ax.annotate(f"n={n}", (cx, cy), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7, color="gray")
    ax.set_xlim(0, 1.03); ax.set_ylim(0, 1.1)
    ax.set_xlabel("Mean confidence in bin"); ax.set_ylabel("Accuracy in bin")
    ax.set_title(f"Reliability diagram - {name} (ECE = {ece:.4f})"); ax.legend(loc="upper left")
    cal_rows.append({"model": name, "ECE": ece, "log_loss": summ.loc[name, "test_log_loss_mean"]})
save(fig, "calibration_reliability")
pd.DataFrame(cal_rows).set_index("model").round(4)
""")

md(r"""
## 7. Conclusions (numbers from the full 5 × 10 run, seed 42)

**Baseline performance**
1. **Seven of the eight real models reach 96–98% accuracy.** The best are ExtraTrees (0.9811 ± 0.0135, about 6.9 misclassified patients per pass over all 366), CategoricalNB (0.9776, 8.2 errors) and SVM-RBF / Random Forest (0.9738 / 0.9732, about 9.7 errors). The majority-class floor is 0.3060.
2. **The differences between the strong models are not statistically significant.** Against Random Forest, the corrected t-test gives p = 0.22 (ExtraTrees), 0.63 (CategoricalNB) and 0.95 (SVM). Only the single trees are significantly worse: CART −3.36 pp (p = 0.003) and C4.5-like −3.74 pp (p = 0.017). Accuracy is saturated, so a new model cannot be justified by accuracy alone. This supports the project's direction: robustness to inter-rater variability.
3. **The errors concentrate on SEB and PR.** The per-class F1 for SEB is 0.85–0.94 and for PR 0.88–0.93, while PSO, LP and CD are at 0.97–1.00 for every ensemble. This is the same pair the EDA flagged as ambiguous (9 of the 10 ambiguous patients).

**Overfitting verdict**
4. **Single decision trees overfit.** Their training accuracy is 100% and test accuracy 93.6–94.0%: a 6.0–6.4 pp gap, a test log-loss above 2 (fully confident wrong predictions), and the widest fold spread. The validation curve shows the test score peaks at max_depth = 8 (0.947) and then stays flat while training accuracy keeps rising. This is the textbook overfitting signature, and it is why ensembles are used.
5. **The ensembles memorise the training data but still generalise.** Random Forest and ExtraTrees also reach 100% training accuracy, but:
   - their train–test gap is small (2.7 and 1.9 pp);
   - their learning curves flatten from about 180 training patients onwards;
   - the out-of-bag accuracy (0.9781 at 500 trees) agrees with the CV estimate (0.9732);
   - the validation curve is flat for min_samples_leaf 1–8 (0.970–0.975).

   This is low-variance "benign interpolation", not harmful overfitting.
6. **CategoricalNB, LogReg and SVM do not overfit in any meaningful way.** Their accuracy gaps are 1.4–3.0 pp, their log-loss gaps are small (0.025–0.062), and their learning curves still rise slightly. More data would help them a little.
7. **Tuning adds nothing.** Nested CV shows an optimism of only 0.01–0.48 pp, and the tuned models score the same as the defaults within noise (RF 0.9713 tuned vs 0.9732 default; SVM 0.9740 vs 0.9738; kNN 0.9549 vs 0.9596). The default hyperparameters are therefore a fair baseline, and reporting them does not involve hidden test-set tuning.
8. **The models learn real structure.** With shuffled labels, accuracy collapses to a mean of 0.20–0.24 (maximum 0.31), far below the true 0.94–0.98. The p-value is 0.0099, the smallest possible with 100 permutations.

**Leakage checks**
9. **The leakage checks are clean.**
   - **Age:** removing it does not lower accuracy (RF 0.9732 → 0.9738, ExtraTrees 0.9811 → 0.9817). PRP stays recognisable from its histopathological signs (perifollicular parakeratosis, follicular horn plug), so the models do not depend on the age shortcut.
   - **Class-wise imputation:** with only 9 missing ages it changes accuracy by at most 0.03 pp, but it remains methodologically wrong and is not used.
   - **Unshuffled 5-fold split:** it gives RF 0.9809 vs 0.9726 for the shuffled split. Because the file is only partly clustered, the effect here is modest, but the class mix of the folds is distorted (EDA H11), so shuffled stratified splits are kept.

**Probability calibration**
10. **Calibration matters for the next step.** CategoricalNB (ECE 0.0066) and LogReg (0.0144) give well-calibrated probabilities. The forests are **under-confident** (ECE about 0.08): their accuracy is higher than their stated confidence. Conformal prediction sets do not require calibrated probabilities, but the set sizes they produce will reflect this.

**What the proposed model must show.** It must keep accuracy in the same statistically indistinguishable band (about 0.97–0.98) while improving what these baselines cannot guarantee: a stable diagnosis, or an honest {SEB, PR}-type set, when one or two clinician scores change by ±1.
""")

build(C, ROOT / "notebooks" / "02_Baselines_Overfitting.ipynb")
