"""Generates notebooks/01_EDA.ipynb. Run: python tools/build_01_eda.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbtools import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r"""
# 01 — Exploratory Data Analysis: Dermatology (Erythemato-Squamous Diseases)

**Goal.** Understand the UCI / Kaggle Dermatology dataset before any model is trained, and turn every finding into a concrete rule for the modelling protocol used in `02_Baselines_Overfitting.ipynb`.

**Dataset.** 366 patients, 34 input features and 6 diseases (PSO = psoriasis, SEB = seborrheic dermatitis, LP = lichen planus, PR = pityriasis rosea, CD = chronic dermatitis, PRP = pityriasis rubra pilaris).
- 11 clinical features (10 scored 0–3 by a dermatologist, plus `family_history` 0/1)
- 22 histopathological features scored 0–3 by a pathologist from a skin biopsy
- `age` in years

**Questions answered (H1–H12)**

| # | Question |
|---|---|
| H1 | Is the data valid (ranges, missing values, impossible values)? |
| H2 | Are missing values random, and how must they be imputed? |
| H3 | How imbalanced are the classes? |
| H4 | Are there duplicates or ambiguous patients? |
| H5 | Is age a shortcut for some class? |
| H6 | How sparse are the features? |
| H7 | Are there disease-specific features? |
| H8 | Which view is more informative: clinical or histopathological? |
| H9 | Are there near-deterministic single-feature rules ("leakage by design")? |
| H10 | Which features are redundant? |
| H11 | Does the row order leak the label? |
| H12 | How hard is the task, and which class pairs are confused? |

**Figure rules used throughout:** one chart per row (charts are stacked vertically), the exact value of every bar, point or cell is printed on the chart, and all chart text is in English. Every figure is also saved to `figures/` and every table to `results/`.
""")

md("## 0. Setup\nImports, project paths and plotting style. The shared code lives in `src/` so that both notebooks use exactly the same data loader.")
code(r"""
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from src.config import (AGE, CLASS_SHORT, CLINICAL, HISTO, ORDINAL, RESULTS_DIR, SCORED, SEED,
                        TARGET, CODE_TO_SHORT)
from src.data import find_data_file, load_raw
from src.plotting import (PALETTE, bar_labeled, barh_labeled, heatmap_labeled, line_labeled, save,
                          setup, vfig)

setup()
pd.set_option("display.width", 160, "display.max_columns", 40)
print("Project root:", ROOT)
""")

md("## 1. Load the data\nThe loader (`src/data.py`) accepts the Kaggle CSV or the original UCI `.data` file, gives every column a canonical name, converts `?` to missing and checks that the file really is the 366-patient dataset.")
code(r"""
path = find_data_file()
df = load_raw(path)
df["disease"] = df[TARGET].map(CODE_TO_SHORT)
print("File:", path.name, "| shape:", df.shape)
df.head()
""")

md(r"""
## 2. H1 — Data validity
We check three things: missing values per column, impossible values (an age of 0 years), and whether every clinician-assigned score lies in its allowed range (0–3, or 0/1 for `family_history`).
""")
code(r"""
n_missing_age = int(df[AGE].isna().sum() - df["age_raw_zero"].sum())
n_zero_age = int(df["age_raw_zero"].sum())
print(f"Age recorded as '?': {n_missing_age} patients")
print(f"Age recorded as 0  : {n_zero_age} patient(s) -> treated as missing; rows:",
      df.loc[df.age_raw_zero, ["row_id", "disease"]].values.tolist())
print("Missing values in the 33 scored features:", int(df[SCORED].isna().sum().sum()))

ranges = pd.DataFrame({
    "min": df[SCORED + [AGE]].min(), "max": df[SCORED + [AGE]].max(),
    "n_unique": df[SCORED + [AGE]].nunique(),
    "view": ["clinical"] * len(CLINICAL) + ["histopathological"] * len(HISTO) + ["demographic"],
})
ranges.to_csv(RESULTS_DIR / "eda_h1_ranges.csv")
ranges
""")
md("**Value distribution of the scored features.** Each cell gives the number of patients that received score 0, 1, 2 or 3 for that feature.")
code(r"""
counts = pd.DataFrame({v: (df[SCORED] == v).sum() for v in [0, 1, 2, 3]})
counts.columns = ["score 0", "score 1", "score 2", "score 3"]
fig, axes = vfig(1, height=11, width=10)
heatmap_labeled(axes[0], counts, fmt="d", cmap="Blues",
                title="H1 - Number of patients per score value (33 clinician-scored features)")
axes[0].set_xlabel("Score value"); axes[0].set_ylabel("Feature")
save(fig, "eda_h1_score_value_counts")
""")

md(r"""
## 3. H2 — Are the missing ages random?
If ages were missing completely at random, the missing rows would be scattered over the file. We plot where they sit and which disease they belong to. We also compare median age per class: if ages differ strongly between classes, **imputing age with the class median would leak the label** into the features.
""")
code(r"""
miss = df[df[AGE].isna()][["row_id", "disease", "age_raw_zero"]]
print(miss.to_string(index=False))

fig, axes = vfig(2, height=4.2)
ax = axes[0]
g = miss.groupby("disease").row_id.apply(list).reindex(CLASS_SHORT)
n_per = [len(v) if isinstance(v, list) else 0 for v in g]
bars = ax.barh(CLASS_SHORT, n_per, color=PALETTE[3])
ax.bar_label(bars, labels=[f"{n}  (rows {', '.join(map(str, v))})" if n else "0"
                           for n, v in zip(n_per, g)], padding=4, fontsize=9)
ax.invert_yaxis(); ax.set_xlim(0, max(n_per) * 2.2)
ax.set_xlabel("Number of patients with missing age (row index in file, 0-based)")
ax.set_title("H2 - Missing ages per class: two consecutive row blocks (33-36, 262-265) + row 119")

med = df.groupby("disease")[AGE].median().reindex(CLASS_SHORT)
bar_labeled(axes[1], CLASS_SHORT, med.values, fmt="{:.1f}", color=PALETTE[0],
            title=f"H2 - Median age per class (overall median = {df[AGE].median():.1f} years)",
            ylabel="Median age (years)")
axes[1].axhline(df[AGE].median(), color=PALETTE[3], ls="--")
save(fig, "eda_h2_missing_age")
""")

md("## 4. H3 — Class balance")
code(r"""
cnt = df["disease"].value_counts().reindex(CLASS_SHORT)
pct = 100 * cnt / cnt.sum()
fig, axes = vfig(1, height=4.5)
bars = axes[0].bar(CLASS_SHORT, cnt.values, color=PALETTE[1])
axes[0].bar_label(bars, labels=[f"{c} ({p:.1f}%)" for c, p in zip(cnt, pct)], padding=3)
axes[0].set_ylim(0, cnt.max() * 1.18)
axes[0].set_title(f"H3 - Patients per class (imbalance ratio max/min = {cnt.max() / cnt.min():.1f})")
axes[0].set_ylabel("Number of patients")
save(fig, "eda_h3_class_balance")
cnt.to_frame("patients").assign(percent=pct.round(2))
""")

md(r"""
## 5. H11 — Does the row order leak the label?
If the rows were in random order, the number of consecutive same-class "runs" would be close to its expected value under random ordering. Fewer runs means that patients of the same class are clustered in the file (for example, in the order in which they were recorded), and an **unshuffled** k-fold split would give test folds with a distorted class mix. The first chart shows the length of the same-class runs; the next two show how many patients of each class end up in each test fold for an unshuffled `KFold` versus a shuffled `StratifiedKFold`.
""")
code(r"""
codes = df[TARGET].to_numpy()
runs = 1 + int((codes[1:] != codes[:-1]).sum())
print(f"Number of consecutive same-class runs in the file: {runs} (a random order would give about "
      f"{1 + (len(codes) - 1) * (1 - ((cnt / cnt.sum()) ** 2).sum()):.0f})")

fig, axes = vfig(3, height=4.2)
starts = np.r_[0, np.where(codes[1:] != codes[:-1])[0] + 1]
run_len = np.diff(np.r_[starts, len(codes)])
lens, freq = np.unique(run_len, return_counts=True)
bar_labeled(axes[0], [str(l) for l in lens], freq, fmt="{:.0f}", color=PALETTE[0],
            title=f"H11 - Length of consecutive same-class runs in the file ({runs} runs; longest = {run_len.max()} rows)",
            ylabel="Number of runs")
axes[0].set_xlabel("Run length (consecutive rows with the same class)")

def fold_table(splitter):
    t = np.zeros((5, 6), dtype=int)
    for k, (_, te) in enumerate(splitter.split(df, codes)):
        for c in range(6):
            t[k, c] = (codes[te] == c + 1).sum()
    return pd.DataFrame(t, index=[f"fold {k + 1}" for k in range(5)], columns=CLASS_SHORT)

heatmap_labeled(axes[1], fold_table(KFold(5, shuffle=False)), fmt="d", cmap="Oranges",
                title="H11 - Test-fold class counts with UNSHUFFLED KFold (wrong)")
heatmap_labeled(axes[2], fold_table(StratifiedKFold(5, shuffle=True, random_state=SEED)), fmt="d",
                cmap="Greens", title="H11 - Test-fold class counts with shuffled StratifiedKFold (correct)")
save(fig, "eda_h11_row_order")
""")

md(r"""
## 6. H5 — Is age a shortcut?
A feature that by itself separates one class almost perfectly is a *shortcut*: the model can lean on it instead of on the clinical and histopathological signs. We show the age distribution per class and the one-vs-rest ROC AUC of age for each class (AUC 0.5 = no information; values far from 0.5 in either direction are informative, so we also report max(AUC, 1−AUC)).
""")
code(r"""
d = df.dropna(subset=[AGE])
fig, axes = vfig(2, height=4.8)
ax = axes[0]
data = [d.loc[d.disease == c, AGE].values for c in CLASS_SHORT]
ax.boxplot(data, tick_labels=CLASS_SHORT, showmeans=False)
for i, v in enumerate(data, start=1):
    q1, m, q3 = np.percentile(v, [25, 50, 75])
    ax.text(i + 0.27, m, f"median {m:.1f}\nIQR {q1:.0f}-{q3:.0f}\nn={len(v)}", fontsize=8,
            color=PALETTE[0], va="center", ha="left")
ax.set_ylabel("Age (years)"); ax.set_title("H5 - Age distribution per class")

auc = {c: roc_auc_score(d[TARGET] == k + 1, d[AGE]) for k, c in enumerate(CLASS_SHORT)}
auc_abs = {c: max(a, 1 - a) for c, a in auc.items()}
bar_labeled(axes[1], CLASS_SHORT, list(auc_abs.values()), fmt="{:.3f}", color=PALETTE[2],
            title="H5 - How well age alone separates each class from the rest: max(AUC, 1-AUC)",
            ylabel="ROC AUC")
axes[1].axhline(0.5, color="gray", ls="--")
save(fig, "eda_h5_age_shortcut")
pd.DataFrame({"AUC (older = class)": auc, "max(AUC,1-AUC)": auc_abs}).round(3)
""")

md(r"""
## 7. H6 — Feature sparsity
For each scored feature, the percentage of patients with score 0 (sign absent). Very sparse features carry information for only a few patients, typically one disease.
""")
code(r"""
zero_pct = (100 * (df[SCORED] == 0).mean()).sort_values(ascending=False)
colors = [PALETTE[2] if f in CLINICAL else PALETTE[1] for f in zero_pct.index]
fig, axes = vfig(1, height=11, width=11)
barh_labeled(axes[0], zero_pct.index, zero_pct.values, fmt="{:.1f}%", color=colors,
             title=f"H6 - Percentage of patients with score 0 ({(zero_pct >= 80).sum()} of 33 features are 0 for >= 80% of patients)",
             xlabel="% of patients with score 0  (orange = clinical, blue = histopathological)")
axes[0].axvline(80, color=PALETTE[3], ls="--")
save(fig, "eda_h6_sparsity")
""")

md(r"""
## 8. Feature profiles per disease
Mean score of every feature within each disease. This is the "fingerprint" of each disease and explains most of the later findings.
""")
code(r"""
profile = df.groupby("disease")[SCORED].mean().reindex(CLASS_SHORT).T
profile.to_csv(RESULTS_DIR / "eda_mean_score_by_class.csv")
fig, axes = vfig(1, height=13, width=10)
heatmap_labeled(axes[0], profile, fmt=".2f", cmap="YlOrRd",
                title="Mean score (0-3) of each feature within each disease")
axes[0].set_xlabel("Disease"); axes[0].set_ylabel("Feature")
save(fig, "eda_mean_profile")
""")

md(r"""
## 9. H7 — Disease-specific features
For each feature we take all patients with a non-zero score and ask which share of them belongs to the most common disease. A share of 100% means the sign is seen in only one disease.
""")
code(r"""
rows = []
for f in SCORED:
    nz = df[df[f] > 0]
    if len(nz) == 0:
        continue
    top = nz["disease"].value_counts()
    rows.append({"feature": f, "view": "clinical" if f in CLINICAL else "histopathological",
                 "patients_nonzero": len(nz), "dominant_class": top.index[0],
                 "share_dominant_%": 100 * top.iloc[0] / len(nz)})
spec = pd.DataFrame(rows).sort_values("share_dominant_%", ascending=False).reset_index(drop=True)
spec.to_csv(RESULTS_DIR / "eda_h7_specificity.csv", index=False)
excl = spec[spec["share_dominant_%"] >= 95]
print(f"{len(excl)} features have >= 95% of their non-zero patients in one class; exactly 100%: "
      f"{(spec['share_dominant_%'] == 100).sum()}")
print(excl.dominant_class.value_counts().to_string())

top = spec.head(20)
fig, axes = vfig(1, height=8.5, width=11)
barh_labeled(axes[0], [f"{f}  [{c}]" for f, c in zip(top.feature, top.dominant_class)],
             top["share_dominant_%"].values, fmt="{:.1f}%", color=PALETTE[5],
             title="H7 - Share of non-zero patients that belong to the dominant class (top 20 features)",
             xlabel="% of patients with a non-zero score that belong to the class in brackets")
save(fig, "eda_h7_specific_features")
spec.head(20)
""")

md(r"""
## 10. H9 — Near-deterministic single-feature rules
A rule has the form *"if feature ≥ v then disease = c"*. We list every rule with purity ≥ 95% and support ≥ 10 patients. Many such rules from biopsy features suggest that the diagnosis (the label) was itself confirmed from the biopsy: the task is partly "read back the pathologist's decision". This explains why accuracy is so high and why accuracy alone cannot separate good models.
""")
code(r"""
rules = []
for f in SCORED:
    for v in sorted(df[f].unique()):
        if v == 0:
            continue
        hit = df[df[f] >= v]
        if len(hit) < 10:
            continue
        vc = hit["disease"].value_counts()
        purity = vc.iloc[0] / len(hit)
        if purity >= 0.95:
            rules.append({"rule": f"{f} >= {int(v)}", "class": vc.index[0], "support": len(hit),
                          "purity_%": 100 * purity,
                          "view": "clinical" if f in CLINICAL else "histopathological"})
rules = pd.DataFrame(rules).sort_values(["purity_%", "support"], ascending=False).reset_index(drop=True)
rules.to_csv(RESULTS_DIR / "eda_h9_pure_rules.csv", index=False)
print(f"{len(rules)} rules with purity >= 95% and support >= 10;",
      (rules.view == "histopathological").sum(), "of them use a histopathological feature")

show = rules.head(25)
fig, axes = vfig(1, height=10, width=11)
bars = axes[0].barh(range(len(show)), show["purity_%"], color=[PALETTE[1] if v.startswith("h") else PALETTE[2] for v in show.view])
axes[0].set_yticks(range(len(show)), [f"{r} -> {c}" for r, c in zip(show.rule, show["class"])])
axes[0].invert_yaxis()
axes[0].bar_label(bars, labels=[f"{p:.1f}% (n={s})" for p, s in zip(show["purity_%"], show.support)], padding=3, fontsize=8)
axes[0].set_xlim(90, 104)
axes[0].set_xlabel("Purity (%)  (blue = histopathological, orange = clinical)")
axes[0].set_title("H9 - Single-feature rules with purity >= 95% (top 25)")
save(fig, "eda_h9_pure_rules")
rules.head(25)
""")

md(r"""
## 11. H8 — Which view is more informative?
Mutual information (MI) between each feature and the disease label, estimated with the features treated as discrete. Higher MI = the feature alone tells more about the disease.
""")
code(r"""
mi = pd.Series(mutual_info_classif(df[SCORED], df[TARGET], discrete_features=True, random_state=SEED),
               index=SCORED).sort_values(ascending=False)
mi.to_csv(RESULTS_DIR / "eda_h8_mutual_information.csv")
fig, axes = vfig(2, height=11, width=11)
barh_labeled(axes[0], mi.index, mi.values, fmt="{:.3f}",
             color=[PALETTE[2] if f in CLINICAL else PALETTE[1] for f in mi.index],
             title="H8 - Mutual information with the disease label (orange = clinical, blue = histopathological)",
             xlabel="Mutual information (nats)")
view_stats = pd.DataFrame({
    "mean MI": [mi[CLINICAL].mean(), mi[HISTO].mean()],
    "max MI": [mi[CLINICAL].max(), mi[HISTO].max()],
}, index=["clinical (11)", "histopathological (22)"])
x = np.arange(2); w = 0.35
b1 = axes[1].bar(x - w / 2, view_stats["mean MI"], w, label="mean MI", color=PALETTE[0])
b2 = axes[1].bar(x + w / 2, view_stats["max MI"], w, label="max MI", color=PALETTE[2])
for b in (b1, b2):
    axes[1].bar_label(b, fmt="%.3f", padding=3)
axes[1].set_xticks(x, view_stats.index); axes[1].legend(); axes[1].set_ylim(0, view_stats.values.max() * 1.2)
axes[1].set_title("H8 - Mean and maximum mutual information per view"); axes[1].set_ylabel("nats")
fig.set_size_inches(11, 16)
save(fig, "eda_h8_mutual_information")
view_stats.round(3)
""")

md(r"""
## 12. H10 — Redundant features
Spearman rank correlation between all pairs of scored features (suitable for ordinal scores). Strongly correlated groups usually describe the same disease (for example several lichen-planus signs).
""")
code(r"""
rho = df[SCORED].corr(method="spearman")
fig, axes = vfig(1, height=17, width=18)
heatmap_labeled(axes[0], rho, fmt=".1f", cmap="RdBu_r", vmin=-1, vmax=1, annot_size=6,
                title="H10 - Spearman correlation between the 33 scored features")
save(fig, "eda_h10_correlation_matrix")

pairs = [(a, b, rho.loc[a, b]) for i, a in enumerate(SCORED) for b in SCORED[i + 1:] if abs(rho.loc[a, b]) >= 0.8]
pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman_rho"]).sort_values("spearman_rho", ascending=False)
pairs.to_csv(RESULTS_DIR / "eda_h10_redundant_pairs.csv", index=False)
print(f"{len(pairs)} feature pairs with |rho| >= 0.8")
if len(pairs):
    fig, axes = vfig(1, height=max(3, 0.35 * len(pairs) + 1.5), width=11)
    barh_labeled(axes[0], [f"{a}  ~  {b}" for a, b in zip(pairs.feature_a, pairs.feature_b)],
                 pairs.spearman_rho.values, fmt="{:.3f}", color=PALETTE[3],
                 title="H10 - Feature pairs with |Spearman rho| >= 0.8", xlabel="Spearman rho")
    save(fig, "eda_h10_redundant_pairs")
pairs
""")

md(r"""
## 13. H12 — How hard is the task?
Leave-one-out 1-nearest-neighbour (Manhattan distance on the scores) is a simple, assumption-free measure of how well-separated the classes are. We compute it on the clinical view only, the histopathological view only, and all 33 scored features. The per-class error shows *which* diseases are hard.
""")
code(r"""
def loo_1nn(features):
    Xv = df[features].to_numpy(float)
    D = np.abs(Xv[:, None, :] - Xv[None, :, :]).sum(-1)
    np.fill_diagonal(D, np.inf)
    rng = np.random.default_rng(SEED)
    nn = np.array([rng.choice(np.flatnonzero(row == row.min())) for row in D])  # random tie-break
    return df[TARGET].to_numpy()[nn], D[np.arange(len(D)), nn]

views = {"clinical (11)": CLINICAL, "histopathological (22)": HISTO, "all scored (33)": SCORED}
err = {}; per_class = {}; preds = {}
for name, feats in views.items():
    p, _ = loo_1nn(feats)
    preds[name] = p
    wrong = p != df[TARGET].to_numpy()
    err[name] = 100 * wrong.mean()
    per_class[name] = [100 * wrong[df[TARGET] == k + 1].mean() for k in range(6)]

fig, axes = vfig(2, height=4.6)
bar_labeled(axes[0], list(err), list(err.values()), fmt="{:.1f}%", color=PALETTE[0],
            title="H12 - Leave-one-out 1-NN error rate by view", ylabel="Error rate (%)")
heatmap_labeled(axes[1], pd.DataFrame(per_class, index=CLASS_SHORT).T, fmt=".1f", cmap="Reds",
                title="H12 - Leave-one-out 1-NN error rate (%) per class and view")
save(fig, "eda_h12_difficulty")

y_true = df["disease"].to_numpy()
y_pred = pd.Series(preds["all scored (33)"]).map(CODE_TO_SHORT).to_numpy()
conf = pd.crosstab(pd.Series(y_true, name="true"), pd.Series(y_pred, name="1-NN prediction")).reindex(
    index=CLASS_SHORT, columns=CLASS_SHORT, fill_value=0)
fig, axes = vfig(1, height=5, width=8)
heatmap_labeled(axes[0], conf, fmt="d", cmap="Blues", title="H12 - LOO 1-NN confusion matrix (all 33 scored features)")
save(fig, "eda_h12_confusion_1nn")
""")

md(r"""
## 14. H4 — Duplicates and ambiguous patients
*Exact duplicates* share all 33 scores. An *ambiguous* patient is one whose nearest neighbour (all 33 scores, leave-one-out) has a **different** diagnosis: by the scores alone, this patient looks more like another disease. These patients define the natural error floor of any model, and the next notebooks check whether models fail on exactly these patients.
""")
code(r"""
dup_scores = int(df.duplicated(subset=SCORED, keep=False).sum())
dup_all = int(df.duplicated(subset=SCORED + [AGE], keep=False).sum())
print(f"Rows that share all 33 scores with another row: {dup_scores}; also same age: {dup_all}")

p_all, dist_all = loo_1nn(SCORED)
amb = df.loc[p_all != df[TARGET].to_numpy(), ["row_id", "disease"]].copy()
amb["nearest_neighbour_class"] = pd.Series(p_all[amb.index]).map(CODE_TO_SHORT).to_numpy()
amb["L1_distance"] = dist_all[amb.index]
amb.to_csv(RESULTS_DIR / "eda_h4_ambiguous_patients.csv", index=False)
print(f"Ambiguous patients: {len(amb)}")
pair = amb.apply(lambda r: " <-> ".join(sorted([r.disease, r.nearest_neighbour_class])), axis=1).value_counts()
fig, axes = vfig(1, height=max(3, 0.5 * len(pair) + 1.5), width=10)
barh_labeled(axes[0], pair.index, pair.values, fmt="{:.0f}", color=PALETTE[3],
             title=f"H4 - Class pairs of the {len(amb)} ambiguous patients", xlabel="Number of patients")
save(fig, "eda_h4_ambiguous_pairs")
amb.sort_values("L1_distance")
""")

md(r"""
## 15. A 2-D view of the data (PCA)
PCA projects the 33 scores onto the two directions with most variance. Printing 366 point labels would make the chart unreadable, so the exact coordinates of each **class centre** (marked X) are given in the legend and the variance explained by each axis is printed on the axis labels.
""")
code(r"""
pca = PCA(n_components=2, random_state=SEED)
Z = pca.fit_transform(df[SCORED])
ev = 100 * pca.explained_variance_ratio_
fig, axes = vfig(1, height=7, width=11)
ax = axes[0]
for k, c in enumerate(CLASS_SHORT):
    m = df[TARGET].to_numpy() == k + 1
    cx, cy = Z[m, 0].mean(), Z[m, 1].mean()
    ax.scatter(Z[m, 0], Z[m, 1], s=18, alpha=0.6, color=PALETTE[k],
               label=f"{c} (n={m.sum()}), centre X = ({cx:.2f}, {cy:.2f})")
    ax.scatter(cx, cy, s=180, marker="X", color=PALETTE[k], edgecolor="black", zorder=5)
ax.set_xlabel(f"PC1 ({ev[0]:.1f}% of variance)"); ax.set_ylabel(f"PC2 ({ev[1]:.1f}% of variance)")
ax.set_title(f"PCA of the 33 scored features (PC1 + PC2 = {ev.sum():.1f}% of variance)")
ax.legend(loc="upper center", fontsize=9)
ax.set_ylim(Z[:, 1].min() - 0.5, Z[:, 1].max() + 2.4)
save(fig, "eda_pca")
""")

md(r"""
## 16. Summary of findings and rules for the modelling protocol
The table below is filled from the numbers computed above. Each finding becomes a rule that `02_Baselines_Overfitting.ipynb` follows.
""")
code(r"""
summary = pd.DataFrame([
    ["H1 validity", f"{n_missing_age} ages are '?', {n_zero_age} age is 0; all scores within range",
     "Treat age 0 as missing; no other cleaning needed"],
    ["H2 missingness", f"missing ages sit in rows {miss.row_id.tolist()}; median age differs by class "
     f"({med.min():.1f}-{med.max():.1f})", "Impute age with the overall median INSIDE each training fold; never per class"],
    ["H3 imbalance", f"ratio {cnt.max() / cnt.min():.1f}; smallest class PRP = {cnt.min()}",
     "Stratified folds; report macro-F1 and per-class scores, not only accuracy"],
    ["H4 duplicates/ambiguity", f"{dup_scores} rows share all scores; {len(amb)} ambiguous patients",
     "Expect a non-zero error floor; inspect errors on these patients"],
    ["H5 age shortcut", f"max AUC of age = {max(auc_abs.values()):.3f} ({max(auc_abs, key=auc_abs.get)})",
     "Also evaluate every model WITHOUT age"],
    ["H6 sparsity", f"{(zero_pct >= 80).sum()} of 33 features are 0 for >= 80% of patients",
     "Use models that handle sparse ordinal inputs (trees, categorical NB)"],
    ["H7 specific signs", f"{len(excl)} features have >= 95% of non-zero cases in one class",
     "Strong single signs -> high accuracy is easy; accuracy alone is not informative"],
    ["H8 views", f"mean MI clinical {view_stats.iloc[0, 0]:.3f} vs histopathological {view_stats.iloc[1, 0]:.3f}",
     "Report clinical-only vs full-feature results where relevant"],
    ["H9 pure rules", f"{len(rules)} rules with purity >= 95% ({(rules.view == 'histopathological').sum()} histopathological)",
     "Label likely confirmed by biopsy; discuss in the paper"],
    ["H10 redundancy", f"{len(pairs)} pairs with |rho| >= 0.8", "Prefer models robust to correlated inputs; no linear-model inference on coefficients"],
    ["H11 row order", f"{runs} same-class runs vs about {1 + (len(codes) - 1) * (1 - ((cnt / cnt.sum()) ** 2).sum()):.0f} expected at random; unshuffled folds get a distorted class mix", "ALWAYS shuffle when splitting (RepeatedStratifiedKFold)"],
    ["H12 difficulty", "1-NN error: " + ", ".join(f"{k} {v:.1f}%" for k, v in err.items()),
     "Hardest classes are where the models must be compared"],
], columns=["question", "finding", "rule for modelling"])
summary.to_csv(RESULTS_DIR / "eda_summary.csv", index=False)
pd.set_option("display.max_colwidth", 120)
summary
""")

md(r"""
### Interpretation (numbers from the run on `dermatology_database_1.csv`)

1. **The data are clean apart from age.** 8 ages are `?` and one patient (row 119, PSO) has age 0, which is treated as missing. All 33 scores are within their allowed range. `eosinophils_infiltrate` never exceeds 2.
2. **Missing ages are not random.** They sit in two consecutive blocks of rows (33–36 and 262–265) plus row 119. Median age differs strongly by class (PRP 9.5 years vs 34–40 years for the others), so imputing with a **class** median would write the label into the feature. Age is therefore imputed with the overall median, fitted inside each training fold.
3. **Moderate imbalance:** ratio 5.6, and PRP has only 20 patients (5.5%). With 5-fold CV a test fold contains about 4 PRP patients, so one PRP error moves PRP recall by about 25 percentage points. Macro-F1 and per-class results must be reported.
4. **Age is a near-perfect shortcut for PRP** (AUC 0.983; juvenile PRP), and nearly useless for every other class (AUC 0.50–0.59). Every model is therefore also evaluated without age.
5. **The scores are sparse and highly disease-specific.** 13 of the 33 features are 0 for at least 80% of patients. 11 features have at least 95% of their non-zero patients in a single disease (6 of them LP). There are 36 single-feature rules with at least 95% purity, and 29 of them are histopathological. The diagnosis was most likely confirmed from the biopsy, which is why accuracy is high for almost any model.
6. **The histopathological view is more informative** than the clinical view (mean mutual information 0.332 vs 0.270; leave-one-out 1-NN error 5.5% vs 18.0%; 2.7% with all scores).
7. **Strong redundancy.** 23 feature pairs have |ρ| ≥ 0.8, most of them a 7-feature lichen-planus cluster (polygonal papules, oral mucosa, melanin incontinence, basal-layer vacuolisation, saw-tooth retes, focal hypergranulosis, band-like infiltrate).
8. **Row order:** 212 same-class runs, while about 293 are expected for a random order, so same-class patients are partly clustered. An unshuffled `KFold` gives folds with very different class mixes (for example 2 vs 17 SEB patients), so data are always shuffled with a stratified splitter.
9. **The remaining difficulty is SEB vs PR.** 10 patients are ambiguous (their nearest neighbour has another diagnosis); 9 of them are SEB↔PR, at an L1 distance of only 2–5 score points. A ±1 change in one or two scores by a different clinician can therefore flip these diagnoses. This is the motivation for the rater-robust model in the next phase.
""")

build(C, ROOT / "notebooks" / "01_EDA.ipynb")
