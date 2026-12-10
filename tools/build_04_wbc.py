"""Generates notebooks/04_WBC_Second_Dataset.ipynb. Run: python tools/build_04_wbc.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbtools import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r"""
# 04 — Second Dataset: Wisconsin Breast Cancer (Original)

**Why a second dataset?** One dataset of 366 patients is not enough to claim that RRCF and RC-NB work in general. The second dataset must have the **same kind of inputs**: scores assigned by a human expert on an ordinal scale, so that the rater threat model makes sense.

**Dataset.** Wisconsin Breast Cancer (Original), UCI id 15 (Wolberg & Mangasarian, 1990): 699 fine-needle aspirates of breast masses. A cytologist scored 9 cell features on an integer **1–10 scale** (clump thickness, uniformity of cell size and shape, marginal adhesion, single epithelial cell size, bare nuclei, bland chromatin, normal nucleoli, mitoses). Target: benign (458) vs malignant (241).
*This is not the Kaggle "WDBC" dataset (569 cases, 30 continuous image measurements), which has no human-rated features.*

**What is the same as for Dermatology:** repeated stratified 5-fold CV × 10, median imputation inside each training fold, the corrected t-test, the same five base models, the same conformal protocol and the same ±1 re-rating threat model (now on a 10-level scale).

**Runtime:** about 5–8 minutes. `FAST = True` gives a 1–2 minute check run.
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, learning_curve, permutation_test_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import RESULTS_DIR, SEED
from src.wbc import WBC_CLASSES, WBC_FEATURES, WBC_LEVELS, get_wbc_xy, load_wbc
from src.models import get_rater_models
from src.rater import RaterChannelNB, RaterNoiseAugmented, add_rater_noise, implied_kappa, neighbourhood
from src.conformal import run_conformal_experiment, summarize_sets
from src.evaluation import compare_to_reference, corrected_ttest, make_cv, run_cv, summarize
from src.plotting import (PALETTE, bar_labeled, barh_labeled, grouped_barh, heatmap_labeled, line_labeled,
                          save, setup, vfig)

FAST = False                       # True = quick check (2 repeats, 150 trees)
N_REPEATS = 2 if FAST else 10
N_TREES = 150 if FAST else 300
N_PERM = 30 if FAST else 100
ALPHAS = (0.02, 0.05, 0.10)
RHOS = (0.05, 0.10, 0.20, 0.30)
ALPHA = 0.05
KW = dict(ordinal=WBC_FEATURES, levels=WBC_LEVELS)   # tells the rater code about the 0-9 scale

setup()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 4)
df = load_wbc()
X, y = get_wbc_xy(df)
ORD_IDX = np.arange(len(WBC_FEATURES))
SHORT = ["clump", "unif_size", "unif_shape", "adhesion", "epi_size", "bare_nuc", "chromatin", "nucleoli", "mitoses"]
print("X:", X.shape, "| classes:", dict(zip(WBC_CLASSES, np.bincount(y))))
""")

# ------------------------------------------------------------------ 1. EDA
md(r"""
## 1. Exploratory data analysis
### 1.1 Validity, class balance and missing values
The loader already checked: 699 rows, every score in 1–10, class only 2 or 4. Below: class balance and where the 16 missing `bare_nuclei` values are.
""")
code(r"""
miss = df[df.bare_nuclei.isna()]
print("missing bare_nuclei:", len(miss), "| by class:", dict(zip(WBC_CLASSES, np.bincount(y[miss.index], minlength=2))))
print("sample ids appearing more than once:", int(df.sample_id.duplicated(keep=False).sum()), "rows")
dup_all = df.duplicated(WBC_FEATURES + ["class"], keep="first")
dup_conf = df[df.duplicated(WBC_FEATURES, keep=False)].groupby(WBC_FEATURES, dropna=False)["class"].nunique()
print("rows that repeat an earlier row exactly (scores + class):", int(dup_all.sum()))
print("score vectors that occur with BOTH classes:", int((dup_conf > 1).sum()))
fig, axes = vfig(2, height=3.4)
counts = np.bincount(y)
barh_labeled(axes[0], WBC_CLASSES, counts, fmt="{:.0f}", color=[PALETTE[4], PALETTE[3]],
             title=f"Class balance (majority baseline = {counts.max() / counts.sum():.4f})", xlabel="Number of samples")
cats = ["unique rows", "exact repeats of an earlier row", "missing bare_nuclei"]
barh_labeled(axes[1], cats, [len(df) - dup_all.sum(), dup_all.sum(), len(miss)], fmt="{:.0f}", color=PALETTE[1],
             title="Data quality: duplicates and missing values", xlabel="Number of rows")
save(fig, "wbc_eda_quality")
""")
md(r"""
**Reading.** The data are moderately imbalanced (65.5% benign), so macro-F1 and balanced accuracy are reported next to accuracy. One third of the rows (236) exactly repeat an earlier row. With only 9 features on a 1–10 scale, many benign aspirates look identical (all scores 1). These duplicates can sit in both the training and the test fold, so Section 3 checks whether they inflate the scores.
""")

md(r"""
### 1.2 Score distributions per class
Each cell is the percentage of samples of that class with that score. Benign samples sit almost entirely at the low end (scores 1–3); malignant samples spread over the whole scale.
""")
code(r"""
fig, axes = vfig(2, height=4.4)
for ax, c in zip(axes, [0, 1]):
    tab = pd.DataFrame({s: (df.loc[y == c, f].value_counts(normalize=True).reindex(range(1, 11)).fillna(0) * 100)
                        for s, f in zip(SHORT, WBC_FEATURES)}).T
    heatmap_labeled(ax, tab, fmt=".0f", cmap="Greens" if c == 0 else "Reds", annot_size=8, cbar=False,
                    title=f"{WBC_CLASSES[c]}: % of samples with each score (1-10)")
    ax.set_xlabel("score")
save(fig, "wbc_eda_score_distribution")
""")
code(r"""
means = df.groupby("class")[WBC_FEATURES].mean().T
means.index = SHORT
fig, axes = vfig(1, height=5)
grouped_barh(axes[0], SHORT, {"benign": means[2].values, "malignant": means[4].values}, fmt="{:.2f}",
             colors=[PALETTE[4], PALETTE[3]], xlim=(0, 9), title="Mean score per class (1-10 scale)", xlabel="Mean score")
save(fig, "wbc_eda_mean_per_class")
""")

md(r"""
### 1.3 Redundancy between features
Spearman correlation between the 9 scores (missing values ignored pairwise). Uniformity of cell size and of cell shape are almost the same measurement.
""")
code(r"""
rho_s = df[WBC_FEATURES].corr(method="spearman")
rho_s.index = rho_s.columns = SHORT
fig, axes = vfig(1, height=7, width=9)
heatmap_labeled(axes[0], rho_s, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, annot_size=9, title="Spearman correlation between scores")
save(fig, "wbc_eda_spearman")
pairs = [(a, b, rho_s.loc[a, b]) for i, a in enumerate(SHORT) for b in SHORT[i + 1:] if rho_s.loc[a, b] >= 0.7]
print("pairs with rho >= 0.70:", len(pairs)); print(pd.DataFrame(pairs, columns=["a", "b", "rho"]).sort_values("rho", ascending=False).round(3).to_string(index=False))
""")

md(r"""
### 1.4 Threat model on a 10-level scale
A ±1 change on a 1–10 scale is a **smaller relative change** than on the 0–3 Dermatology scale. N₁(x) has at most 1 + 2·9 = 19 points (instead of up to 65), so this dataset is expected to be less fragile. The κ mapping below uses the same rater channel as notebook 03.
""")
code(r"""
rng = np.random.default_rng(SEED)
kap = pd.DataFrame([(r, *implied_kappa(X, r, rng, reps=5 if FAST else 20, **KW)) for r in RHOS],
                   columns=["rho", "kappa_unweighted", "kappa_quadratic"]).set_index("rho")
display(kap)
n1 = [len(neighbourhood(X.iloc[i].to_numpy(float), ORD_IDX, 1, levels=WBC_LEVELS)) for i in range(len(X))]
n2 = [len(neighbourhood(X.iloc[i].to_numpy(float), ORD_IDX, 2, levels=WBC_LEVELS)) for i in range(len(X))]
print(f"|N1| mean {np.mean(n1):.1f} (min {min(n1)}, max {max(n1)}) | |N2| mean {np.mean(n2):.1f}")
fig, axes = vfig(1, height=4.2)
line_labeled(axes[0], kap.index, kap.kappa_unweighted, label="Cohen's kappa (unweighted)", color=PALETTE[0], offset=-14)
line_labeled(axes[0], kap.index, kap.kappa_quadratic, label="Cohen's kappa (quadratic weights)", color=PALETTE[3])
axes[0].set_ylim(0, 1.1); axes[0].set_xlabel("rho"); axes[0].set_ylabel("Mean kappa over 9 scores")
axes[0].set_title("WBC: agreement between two simulated cytologists"); axes[0].legend(loc="lower left")
save(fig, "wbc_threat_model")
""")

# ------------------------------------------------------------------ 2. baselines
md(r"""
## 2. Baseline models (5 × 10 CV)
The same baseline families as notebook 02, plus the two modified models. CatNB here is `RaterChannelNB(rho = 0)` (categorical NB over the 10 levels, missing scores skipped).
""")
code(r"""
imp = [("impute", SimpleImputer(strategy="median"))]
RM = get_rater_models(n_trees=N_TREES, **KW)
BASE = {
    "Majority": DummyClassifier(strategy="most_frequent"),
    "LogReg": Pipeline(imp + [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
    "kNN (k=5)": Pipeline(imp + [("scale", StandardScaler()), ("clf", KNeighborsClassifier(5))]),
    "SVM-RBF": Pipeline(imp + [("scale", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED))]),
    "CART (gini)": Pipeline(imp + [("clf", DecisionTreeClassifier(random_state=SEED))]),
    **RM,
}
ORDER = list(BASE)
t0 = time.time()
folds, oof = run_cv(BASE, X, y, make_cv(n_repeats=N_REPEATS))
summ = summarize(folds, order=ORDER)
print(f"done in {time.time() - t0:.0f} s")
cols = ["test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_balanced_acc_mean", "test_log_loss_mean",
        "train_accuracy_mean", "gap_accuracy", "gap_log_loss"]
display(summ[cols])
summ.to_csv(RESULTS_DIR / "wbc_baselines_summary.csv")
cmp = compare_to_reference(folds, "RF", n=len(y))
display(cmp.round(4))
cmp.to_csv(RESULTS_DIR / "wbc_ttest_vs_rf.csv")
""")
code(r"""
s = summ.drop(index="Majority")
fig, axes = vfig(3, height=4.6)
barh_labeled(axes[0], s.index, s.test_accuracy_mean.values, xerr=s.test_accuracy_sd.values, fmt="{:.4f}",
             color=[PALETTE[3] if m in ("RF-aug", "RC-NB") else PALETTE[1] for m in s.index],
             title=f"WBC test accuracy (mean ± SD); red = modified; majority = {summ.loc['Majority', 'test_accuracy_mean']:.4f}",
             xlabel="Accuracy")
axes[0].set_xlim(0.85, 1.06)
barh_labeled(axes[1], s.index, s.test_macro_f1_mean.values, fmt="{:.4f}", color=PALETTE[5],
             title="WBC test macro-F1", xlabel="Macro-F1")
axes[1].set_xlim(0.85, 1.04)
grouped_barh(axes[2], s.index, {"train": s.train_accuracy_mean.values, "test": s.test_accuracy_mean.values},
             fmt="{:.4f}", colors=[PALETTE[0], PALETTE[2]], xlim=(0.85, 1.06),
             title="Overfitting check: train vs test accuracy", xlabel="Accuracy")
save(fig, "wbc_baselines")
""")

# ------------------------------------------------------------------ 3. overfitting
md(r"""
## 3. Overfitting analysis
### 3.1 Learning curves
""")
code(r"""
lc_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if FAST else 3, random_state=SEED)
LC = ["CART (gini)", "RF", "RF-aug", "RC-NB"]
fig, axes = vfig(len(LC), height=3.9)
lc_rows = []
for ax, name in zip(axes, LC):
    tr_sz, tr_sc, te_sc = learning_curve(BASE[name], X, y, cv=lc_cv, train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=1)
    line_labeled(ax, tr_sz, tr_sc.mean(1), label="train", color=PALETTE[0])
    line_labeled(ax, tr_sz, te_sc.mean(1), label="test (CV)", color=PALETTE[3], offset=-14,
                 band=(te_sc.mean(1) - te_sc.std(1), te_sc.mean(1) + te_sc.std(1)))
    gap = 100 * (tr_sc.mean(1)[-1] - te_sc.mean(1)[-1]); lc_rows.append((name, gap))
    ax.set_ylim(0.88, 1.03); ax.set_xlabel("Number of training samples"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Learning curve - {name} (final gap {gap:.2f} pp)"); ax.legend(loc="lower right")
save(fig, "wbc_learning_curves")
""")

md(r"""
### 3.2 Leakage check: duplicated rows
If an exact copy of a test sample is in the training fold, the score can be inflated. We repeat the CV on the **deduplicated** data (one copy of each distinct score vector + class). If the accuracy drops a lot, the original estimate was optimistic.
""")
code(r"""
keep = ~df.duplicated(WBC_FEATURES + ["class"], keep="first")
Xd, yd = X[keep.to_numpy()].reset_index(drop=True), y[keep.to_numpy()]
print("deduplicated:", len(yd), "rows | classes:", dict(zip(WBC_CLASSES, np.bincount(yd))))
DD = ["LogReg", "CART (gini)", "RF", "RF-aug", "CatNB", "RC-NB"]
fd, _ = run_cv({m: BASE[m] for m in DD}, Xd, yd, make_cv(n_repeats=N_REPEATS))
sd = summarize(fd, order=DD)
dd = pd.DataFrame({"all rows": summ.loc[DD, "test_accuracy_mean"], "deduplicated": sd["test_accuracy_mean"],
                   "gap (dedup)": sd["gap_accuracy"]})
display(dd.round(4))
dd.to_csv(RESULTS_DIR / "wbc_dedup_check.csv")
fig, axes = vfig(1, height=4.6)
grouped_barh(axes[0], DD, {"all 699 rows": dd["all rows"].values, f"deduplicated ({len(yd)} rows)": dd["deduplicated"].values},
             fmt="{:.4f}", colors=[PALETTE[1], PALETTE[2]], xlim=(0.85, 1.05),
             title="Leakage check: accuracy with and without duplicated rows", xlabel="Accuracy")
save(fig, "wbc_dedup_check")
""")

md(r"""
### 3.3 Label-permutation test
If the models learned real structure, accuracy with shuffled labels must collapse to the majority rate (0.655).
""")
code(r"""
perm_rows = []
for name in ["RF", "RC-NB"]:
    sc, perm, p = permutation_test_score(clone(BASE[name]), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                         n_permutations=N_PERM, random_state=SEED, n_jobs=1)
    perm_rows.append({"model": name, "true_score": sc, "perm_mean": perm.mean(), "perm_max": perm.max(), "p_value": p})
perm_tab = pd.DataFrame(perm_rows).set_index("model")
display(perm_tab.round(4))
fig, axes = vfig(1, height=3.6)
grouped_barh(axes[0], perm_tab.index, {"true labels": perm_tab.true_score.values, "shuffled labels (mean)": perm_tab.perm_mean.values,
                                       "shuffled labels (max)": perm_tab.perm_max.values},
             fmt="{:.4f}", colors=[PALETTE[1], PALETTE[6], PALETTE[2]], xlim=(0, 1.15),
             title=f"Permutation test ({N_PERM} shuffles): p = {perm_tab.p_value.max():.4f}", xlabel="Accuracy")
save(fig, "wbc_permutation")
""")

# ------------------------------------------------------------------ 4. RRCF
md(r"""
## 4. RRCF on WBC: prediction sets under re-rating
Same protocol as notebook 03: 75% of each training fold trains the model, 25% calibrates *q*. Scenarios: `clean`, random re-rating `noise_ρ`, and `worst1` (the worst of all single ±1 re-ratings).
""")
code(r"""
t0 = time.time()
pat, cfolds = run_conformal_experiment(X, y, RM, make_cv(n_repeats=N_REPEATS), alphas=ALPHAS, rhos=RHOS,
                                       n_draws=1, verbose=False, **KW)
print(f"done in {time.time() - t0:.0f} s | {len(pat):,} rows")
MODELS = list(RM)
SETS = ["argmax", "CP", "NbrVote-1", "RCP-1", "RCP-2"]
res = summarize_sets(pat)
res.to_csv(RESULTS_DIR / "wbc_rrcf_set_summary.csv")
chk = []
for (m, a), g in pat.groupby(["model", "alpha"]):
    c = g[(g.set_type == "CP") & (g.scenario == "clean")].set_index(["fold", "patient"]).covered
    w = g[(g.set_type == "RCP-1") & (g.scenario == "worst1")].set_index(["fold", "patient"]).covered.reindex(c.index)
    chk.append({"model": m, "alpha": a, "violations": int((c & ~w).sum())})
chk = pd.DataFrame(chk).pivot(index="model", columns="alpha", values="violations").loc[MODELS]
display(chk)
assert chk.values.sum() == 0, "robust-set guarantee violated"
print("OK: 0 violations of the robust-set guarantee")
""")
code(r"""
main = res.xs(ALPHA, level="alpha")
tab = main.reset_index()
tab = tab[tab.scenario.isin(["clean", "noise_0.20", "worst1"])]
tab = tab.pivot_table(index=["model", "set_type"], columns="scenario", values=["coverage", "mean_size", "singleton_rate"])
tab = tab.reindex(pd.MultiIndex.from_product([MODELS, SETS])).dropna(how="all")
display(tab.round(3))
tab.to_csv(RESULTS_DIR / "wbc_rrcf_main_table_alpha005.csv")

w = main.xs("worst1", level="scenario")["coverage"].unstack("set_type").loc[MODELS]
r1 = main.xs("RCP-1", level="set_type")
size_tab = r1["mean_size"].unstack("scenario")[["clean", "noise_0.20", "worst1"]].loc[MODELS]
fig, axes = vfig(2, height=4.6)
grouped_barh(axes[0], MODELS, {s: w[s].values for s in ["argmax", "CP", "RCP-1"]}, fmt="{:.3f}",
             colors=[PALETTE[6], PALETTE[1], PALETTE[3]], xlim=(0.85, 1.04),
             title=f"WBC: coverage under the WORST single +-1 re-rating (alpha = {ALPHA})", xlabel="Coverage")
axes[0].axvline(1 - ALPHA, ls="--", color="black", lw=1)
grouped_barh(axes[1], MODELS, {s: size_tab[s].values for s in size_tab.columns}, fmt="{:.3f}",
             colors=[PALETTE[1], PALETTE[2], PALETTE[3]], xlim=(0.95, 1.25),
             title="WBC: RCP-1 mean set size (1 = single diagnosis, 2 = 'benign or malignant')", xlabel="Labels per sample")
save(fig, "wbc_rrcf_coverage_size")
""")
code(r"""
SC = ["clean"] + [f"noise_{r:.2f}" for r in RHOS]
SHOW = ["RF", "RF-aug", "RC-NB"]
fig, axes = vfig(len(SHOW), height=3.4, width=10)
for ax, m in zip(axes, SHOW):
    g = main.loc[m]
    hm = pd.DataFrame([[g.loc[(s, sc), "coverage"] for sc in SC] for s in SETS], index=SETS,
                      columns=[f"rho={r:.2f}" for r in (0.0,) + RHOS])
    heatmap_labeled(ax, hm, fmt=".3f", cmap="RdYlGn", vmin=0.80, vmax=1.0, annot_size=10,
                    title=f"WBC {m}: coverage under random re-rating (alpha = {ALPHA})")
    ax.set_xlabel("re-rating noise (rho = 0.00 is the clean data)")
save(fig, "wbc_rrcf_coverage_vs_rho")
""")
code(r"""
n_test = len(y) / 5; n_train = len(y) - n_test
def per_fold(col, st, sc):
    g = pat[(pat.alpha == ALPHA) & (pat.set_type == st) & (pat.scenario == sc)]
    return g.groupby(["model", "fold"])[col].mean().unstack("model")
rows = []
for a, b in [("RF-aug", "RF"), ("RC-NB", "CatNB")]:
    for lab, pf in [("RCP-1 worst-case set size", per_fold("size", "RCP-1", "worst1")),
                    ("worst-case argmax accuracy", per_fold("covered", "argmax", "worst1")),
                    ("argmax accuracy, rho_test=0.20", per_fold("covered", "argmax", "noise_0.20")),
                    ("argmax accuracy, rho_test=0.30", per_fold("covered", "argmax", "noise_0.30"))]:
        t, p = corrected_ttest(pf[a].to_numpy(), pf[b].to_numpy(), n_train, n_test)
        rows.append({"comparison": f"{a} vs {b}", "metric": lab, "mean_a": pf[a].mean(), "mean_b": pf[b].mean(),
                     "diff": pf[a].mean() - pf[b].mean(), "t": t, "p_value": p})
pt = pd.DataFrame(rows)
display(pt.round(4))
pt.to_csv(RESULTS_DIR / "wbc_rrcf_paired_tests.csv", index=False)
""")

# ------------------------------------------------------------------ 5. cross-dataset
md(r"""
## 5. Dermatology vs WBC: does the method transfer?
The table below reads the saved results of notebook 03 (Dermatology) and this notebook (α = 0.05). The *drop* is clean argmax accuracy minus worst-case argmax accuracy: how much a single ±1 disagreement hurts.
""")
code(r"""
derm_path = RESULTS_DIR / "rrcf_set_summary.csv"
rows = []
for name, path in [("Dermatology", derm_path), ("WBC", RESULTS_DIR / "wbc_rrcf_set_summary.csv")]:
    if not path.exists():
        print(f"{path.name} not found - run notebook 03 first"); continue
    r = pd.read_csv(path)
    r = r[r.alpha == ALPHA].set_index(["model", "set_type", "scenario"])
    for m in MODELS:
        rows.append({"dataset": name, "model": m,
                     "clean_acc": r.loc[(m, "argmax", "clean"), "coverage"],
                     "worst_acc": r.loc[(m, "argmax", "worst1"), "coverage"],
                     "CP_worst_cov": r.loc[(m, "CP", "worst1"), "coverage"],
                     "RCP1_worst_cov": r.loc[(m, "RCP-1", "worst1"), "coverage"],
                     "RCP1_worst_size": r.loc[(m, "RCP-1", "worst1"), "mean_size"]})
cross = pd.DataFrame(rows)
cross["drop_pp"] = 100 * (cross.clean_acc - cross.worst_acc)
display(cross.round(4))
cross.to_csv(RESULTS_DIR / "cross_dataset_summary.csv", index=False)
if cross.dataset.nunique() == 2:
    piv_drop = cross.pivot(index="model", columns="dataset", values="drop_pp").loc[MODELS]
    piv_cov = cross.pivot(index="model", columns="dataset", values="RCP1_worst_cov").loc[MODELS]
    fig, axes = vfig(2, height=4.2)
    grouped_barh(axes[0], MODELS, {d: piv_drop[d].values for d in piv_drop.columns}, fmt="{:.2f} pp",
                 colors=[PALETTE[5], PALETTE[2]], xlim=(0, 22),
                 title="Accuracy lost to the worst single +-1 re-rating (clean - worst case)", xlabel="Percentage points")
    grouped_barh(axes[1], MODELS, {d: piv_cov[d].values for d in piv_cov.columns}, fmt="{:.3f}",
                 colors=[PALETTE[5], PALETTE[2]], xlim=(0.9, 1.03),
                 title=f"RCP-1 worst-case coverage on both datasets (target {1 - ALPHA:.2f})", xlabel="Coverage")
    axes[1].axvline(1 - ALPHA, ls="--", color="black", lw=1)
    save(fig, "cross_dataset")
""")

md(r"""
## 6. Conclusions (numbers from the full 5 × 10 run, seed 42, α = 0.05 unless stated)

**1. The baselines are strong and no model overfits harmfully.**
- CatNB 0.9731 and RC-NB 0.9728 are the most accurate. RF reaches 0.9680, and LogReg, SVM, kNN, ExtraTrees and RF-aug fall between 0.964 and 0.968. None differs significantly from RF (p ≥ 0.32). Only CART is significantly worse: −3.1 pp, p = 0.003.
- CART overfits as on Dermatology: train 1.000 vs test 0.937 (gap 6.4 pp), with a flat learning curve and log-loss 2.18.
- The forests memorise the training data (train 1.000) but generalise, with gaps of 3.2–3.5 pp and flat learning curves.
- CatNB and RC-NB have almost no gap (0.11–0.17 pp). The permutation test gives p = 0.0099: shuffled labels drop to the majority level (mean 0.60–0.61).

**2. Leakage check: duplicated rows inflate the estimate a little.** 236 of 699 rows (34%) exactly repeat an earlier row, and no score vector occurs with both classes. After removing the duplicates, accuracy drops by 1.5–2.9 pp for every model (RF 0.968 → 0.953, RC-NB 0.973 → 0.952), but the model ranking does not change. The paper should report the deduplicated numbers next to the standard ones, because most published WBC results (often 96–97%) include the duplicates.

**3. WBC is much less fragile to re-rating than Dermatology.**
- The worst single ±1 re-rating costs only 0.6–2.3 pp of accuracy on WBC, against 8.7–15.5 pp on Dermatology.
- Random re-rating barely changes accuracy, even at ρ = 0.30 (RF 0.968 → 0.966).
- Reasons: a ±1 step is small on a 1–10 scale, there are only 2 classes, the 9 scores are strongly correlated (11 pairs with ρ ≥ 0.70) so one changed score is compensated by the others, and N₁ is small (at most 19 points vs up to 65).

**4. The robust set keeps its guarantee here too, at almost no cost.**
- RCP-1 worst-case coverage is 0.972–0.975 for all models (target 0.95), with 0 violations of the theorem.
- The standard set CP sits at the target or just below it (0.948–0.968). Even mild re-rating already pushes it to the edge.
- The price of robustness is tiny: RCP-1 is a single label for 93–97% of samples in the worst case (mean size 1.03–1.07).

**5. The modified base models give no measurable gain on WBC.** This is an honest negative result.
- RF-aug vs RF: worst-case set size 1.069 vs 1.055 (p = 0.40); worst-case accuracy 0.944 vs 0.950 (p = 0.23).
- RC-NB vs CatNB: set size 1.032 vs 1.042 (p = 0.14); worst-case accuracy 0.966 vs 0.964 (p = 0.45).
- Training-time noise only helps when test-time re-rating actually changes predictions, which hardly happens on WBC. RC-NB remains the best base model overall: the highest accuracy (tied with CatNB), the smallest robust sets, and the lowest worst-case drop (0.62 pp).

**Overall verdict across both datasets.**
- The **RRCF robust set** (the conformal part) transfers: guaranteed coverage under a single ±1 re-rating on both datasets, with sets that grow only where the data are genuinely fragile.
- The **modified base models** (RF-aug, RC-NB) help where re-rating is harmful (Dermatology: significant gains) and are neutral where it is not (WBC). They never lose accuracy in a statistically significant way.
- **Recommended final model: RRCF with the RC-NB base model.**
""")

build(C, ROOT / "notebooks" / "04_WBC_Second_Dataset.ipynb")
