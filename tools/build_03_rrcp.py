"""Generates notebooks/03_RRCP_RCNB.ipynb. Run: python tools/build_03_rrcp.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbtools import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r"""
# 03 — Proposed Model: Rater-Robust Conformal Prediction (RRCP) with a Rater-Channel Naive Bayes (RC-NB) base model

**Problem.** 32 of the 34 inputs are *scores given by a clinician* (0 = absent … 3 = largest amount). A second dermatologist or dermatopathologist looking at the same patient can easily give a 2 instead of a 3. Notebook 02 showed that accuracy is saturated (about 97–98% for every good model, differences not significant), so a better *accuracy* is not the interesting goal. The question here is:

> *If one or two clinician scores change by ±1, does the diagnosis still hold — and if not, can the model say so honestly, with a guarantee?*

**Proposed model = two layers.**

| Layer | What it does | Options compared |
|---|---|---|
| 1. Base model | gives a probability for every diagnosis | RF, ExtraTrees, CatNB (unmodified); **RF-aug** (RF trained with simulated re-ratings) and **RC-NB** (Naive Bayes whose likelihood includes a ±1 rater channel), both modified |
| 2. **RRCP** (rater-robust conformal prediction) | turns the probabilities into a *set* of diagnoses that contains the true one with probability ≥ 1 − α **even after any re-rating of up to k scores by ±1** | RCP-1 (k = 1), RCP-2 (k = 2); standard conformal CP and the argmax for comparison |

RRCP works on top of any base model. The final recommended model is **RRCP + RC-NB**; RRCP + RF-aug is reported as the forest variant.

**How RRCP works.**
1. **Split conformal prediction.** 25% of each training fold calibrates a threshold *q*, so that the set {y : 1 − p̂(y | x) ≤ q} contains the true diagnosis with probability ≥ 1 − α on clean data.
2. **Exact enumeration of re-ratings.** N_k(x) = every score vector that differs from x in at most k scores, each by ±1 (about 40 points for k = 1 and 900 for k = 2 per patient). Because the scores are discrete, the whole neighbourhood is enumerated exactly; no random sampling or smoothing is used.
3. **Union.** The robust set is the union of the conformal sets over N_k(x). Section 4.0 proves that it keeps the 1 − α guarantee for any re-rating within k scores, random or worst-case.

**RC-NB.** Categorical Naive Bayes in which each observed score is a noisy copy of a latent true score: P(observed | class) = Σ_t Π_ρ[t, observed] · P(t | class). With ρ = 0 it is the ordinary CategoricalNB of notebook 02.

**Runtime:** about 12–15 minutes. Set `FAST = True` for a 2–3 minute check run.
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
from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve

from src.config import CLASS_SHORT, ORDINAL, RESULTS_DIR, SEED
from src.data import load_raw, get_xy
from src.models import get_rater_models
from src.rater import (RaterChannelNB, RaterNoiseAugmented, add_rater_noise, implied_kappa,
                       neighbourhood, rater_channel)
from src.conformal import has, popcount, run_conformal_experiment, summarize_sets
from src.evaluation import compare_to_reference, corrected_ttest, make_cv, run_cv, summarize
from src.plotting import (PALETTE, barh_labeled, grouped_barh, heatmap_labeled, line_labeled, save,
                          setup, vfig)

FAST = False                       # True = quick check (2 repeats, 150 trees)
N_REPEATS = 2 if FAST else 10
N_TREES = 150 if FAST else 300
AB_REPEATS = 1 if FAST else 3      # repeats for the rho ablation
ALPHAS = (0.02, 0.05, 0.10)
RHOS = (0.05, 0.10, 0.20, 0.30)
ALPHA = 0.05                       # main alpha reported in the charts

setup()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 4)
df = load_raw()
X, y = get_xy(df)
ORD_IDX = np.array([list(X.columns).index(c) for c in ORDINAL])
MODELS = get_rater_models(n_trees=N_TREES)
ORDER = list(MODELS)
print("X:", X.shape, "| models:", ORDER)
""")

# ------------------------------------------------------------------ 1. threat model
md(r"""
## 1. Threat model: how much can a re-rating change?

**Rater channel Π_ρ.** A second rater keeps each score with probability 1 − ρ, otherwise moves it one step up or down (ρ is shared equally between the valid neighbours, so a 0 can only become a 1, and a 3 only a 2). `family_history` and `age` are never changed (they are reported, not rated).

The left matrix below is Π_ρ for ρ = 0.10. To relate ρ to real agreement studies, we simulate two independent raters through the channel and compute Cohen's κ between them on the 32 scores. Published inter-observer κ for dermatopathology features is typically 0.4–0.8 (research notes), which corresponds to ρ ≈ 0.05–0.20 here. ρ = 0.30 is a deliberately pessimistic stress test.
""")
code(r"""
rng = np.random.default_rng(SEED)
kap = pd.DataFrame([(r, *implied_kappa(X, r, rng, reps=5 if FAST else 20)) for r in (0.0,) + RHOS],
                   columns=["rho", "kappa_unweighted", "kappa_quadratic"]).set_index("rho")
kap.loc[0.0] = 1.0
display(kap)
kap.to_csv(RESULTS_DIR / "rrcp_rho_to_kappa.csv")

fig, axes = vfig(2, height=4.3)
P = pd.DataFrame(rater_channel(0.10), index=[f"true {t}" for t in range(4)], columns=[f"observed {t}" for t in range(4)])
heatmap_labeled(axes[0], P, fmt=".2f", cmap="Blues", title="Rater channel for rho = 0.10: P(observed score | true score)")
line_labeled(axes[1], kap.index, kap.kappa_unweighted, label="Cohen's kappa (unweighted)", color=PALETTE[0], offset=-14)
line_labeled(axes[1], kap.index, kap.kappa_quadratic, label="Cohen's kappa (quadratic weights)", color=PALETTE[3])
axes[1].axhspan(0.4, 0.8, color=PALETTE[4], alpha=0.08, label="typical published range 0.4-0.8")
axes[1].set_ylim(0, 1.1); axes[1].set_xlabel("rho (probability that a score moves by one level)"); axes[1].set_ylabel("Mean kappa over 32 scores")
axes[1].set_title("Agreement between two simulated raters as a function of rho"); axes[1].legend(loc="lower left")
save(fig, "rrcp_threat_model")
""")

md(r"""
**Neighbourhood size.** N₁(x) = the patient plus every vector with one score changed by ±1; N₂(x) allows two changed scores. The robust set takes the union of conformal sets over these points, so their size shows how many "what-if" re-ratings are checked for each patient.
""")
code(r"""
sizes = pd.DataFrame({"N1": [len(neighbourhood(X.iloc[i].to_numpy(float), ORD_IDX, 1)) for i in range(len(X))],
                      "N2": [len(neighbourhood(X.iloc[i].to_numpy(float), ORD_IDX, 2)) for i in range(len(X))],
                      "class": [CLASS_SHORT[c] for c in y]})
nb_tab = sizes.groupby("class")[["N1", "N2"]].mean().loc[CLASS_SHORT]
display(sizes[["N1", "N2"]].describe().round(1))
fig, axes = vfig(2, height=3.6)
barh_labeled(axes[0], nb_tab.index, nb_tab.N1.values, fmt="{:.1f}", color=PALETTE[1], title="Mean |N1(x)| per class (re-ratings with 1 score changed)", xlabel="Number of points")
barh_labeled(axes[1], nb_tab.index, nb_tab.N2.values, fmt="{:.0f}", color=PALETTE[5], title="Mean |N2(x)| per class (re-ratings with up to 2 scores changed)", xlabel="Number of points")
save(fig, "rrcp_neighbourhood_size")
""")

# ------------------------------------------------------------------ 2. clean accuracy and overfitting
md(r"""
## 2. Do the modifications cost accuracy? (clean data, 5 × 10 CV)

Before looking at robustness, the modified models must stay in the same accuracy band as the baselines. All five models are evaluated on the **same** repeated stratified 5-fold splits as notebook 02 and compared with the corrected resampled t-test.
""")
code(r"""
t0 = time.time()
cv = make_cv(n_repeats=N_REPEATS)
folds, oof = run_cv(MODELS, X, y, cv)
summ = summarize(folds, order=ORDER)
print(f"done in {time.time() - t0:.0f} s")
cols = ["test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_log_loss_mean",
        "train_accuracy_mean", "gap_accuracy", "gap_log_loss"]
display(summ[cols])
summ.to_csv(RESULTS_DIR / "rrcp_clean_cv_summary.csv")

n_test = len(y) / 5; n_train = len(y) - n_test
def paired(a, b, metric="test_accuracy"):
    s1 = folds[folds.model == a].sort_values("fold")[metric].to_numpy()
    s2 = folds[folds.model == b].sort_values("fold")[metric].to_numpy()
    t, p = corrected_ttest(s1, s2, n_train, n_test)
    return {"comparison": f"{a} vs {b}", "mean_diff_pp": 100 * (s1.mean() - s2.mean()), "t": t, "p_value": p}
tt = pd.DataFrame([paired("RF-aug", "RF"), paired("RC-NB", "CatNB"), paired("RF-aug", "ExtraTrees"),
                   paired("RF-aug", "RF", "test_macro_f1"), paired("RC-NB", "CatNB", "test_macro_f1")])
tt["metric"] = ["accuracy", "accuracy", "accuracy", "macro-F1", "macro-F1"]
display(tt.round(4))
tt.to_csv(RESULTS_DIR / "rrcp_clean_ttest.csv", index=False)
""")
code(r"""
fig, axes = vfig(3, height=3.9)
barh_labeled(axes[0], summ.index, summ.test_accuracy_mean.values, xerr=summ.test_accuracy_sd.values, fmt="{:.4f}",
             color=[PALETTE[1] if m in ("RF", "ExtraTrees", "CatNB") else PALETTE[3] for m in summ.index],
             title="Clean test accuracy (mean ± SD over folds); red = modified models", xlabel="Accuracy")
axes[0].set_xlim(0.85, 1.06)
grouped_barh(axes[1], summ.index, {"train": summ.train_accuracy_mean.values, "test": summ.test_accuracy_mean.values},
             fmt="{:.4f}", colors=[PALETTE[0], PALETTE[2]], xlim=(0.85, 1.06),
             title="Overfitting check: train vs test accuracy", xlabel="Accuracy")
barh_labeled(axes[2], summ.index, 100 * summ.gap_accuracy.values, fmt="{:.2f} pp", color=PALETTE[5],
             title="Train - test accuracy gap", xlabel="Percentage points")
save(fig, "rrcp_clean_accuracy")
""")

md(r"""
**Learning curves of the modified models.** If augmentation or the rater channel caused overfitting or underfitting, it would show here as a widening gap or a test curve that stops improving.
""")
code(r"""
lc_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if FAST else 3, random_state=SEED)
sizes_frac = np.linspace(0.2, 1.0, 5)
fig, axes = vfig(2, height=4.2)
for ax, name in zip(axes, ["RF-aug", "RC-NB"]):
    tr_sz, tr_sc, te_sc = learning_curve(MODELS[name], X, y, cv=lc_cv, train_sizes=sizes_frac, n_jobs=1)
    line_labeled(ax, tr_sz, tr_sc.mean(1), label="train", color=PALETTE[0])
    line_labeled(ax, tr_sz, te_sc.mean(1), label="test (CV)", color=PALETTE[3], offset=-14,
                 band=(te_sc.mean(1) - te_sc.std(1), te_sc.mean(1) + te_sc.std(1)))
    ax.set_ylim(0.85, 1.03); ax.set_xlabel("Number of training patients"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Learning curve - {name} (final gap {100 * (tr_sc.mean(1)[-1] - te_sc.mean(1)[-1]):.2f} pp)")
    ax.legend(loc="lower right")
save(fig, "rrcp_learning_curves")
""")

# ------------------------------------------------------------------ 3. ablation over rho
md(r"""
## 3. Ablation: how strong should the training noise ρ be?

For each training ρ we report accuracy on the clean test fold and on a **noisy copy** of the test fold (every score re-rated with ρ_test = 0.20, the same noisy copy for every model). ρ = 0 is the unmodified baseline (RF or CatNB). A good ρ keeps clean accuracy and raises noisy accuracy.
""")
code(r"""
t0 = time.time()
RHO_GRID = [0.0, 0.05, 0.10, 0.20, 0.30]
X_noisy = add_rater_noise(X, 0.20, np.random.default_rng(7))
rf_base = MODELS["RF"]
rows = []
for k, (tr, te) in enumerate(make_cv(n_repeats=AB_REPEATS).split(X, y)):
    for fam in ["RF-aug", "RC-NB"]:
        for r in RHO_GRID:
            if fam == "RC-NB":
                est = RaterChannelNB(rho=r)
            else:
                est = rf_base if r == 0 else RaterNoiseAugmented(rf_base, rho=r, n_copies=5, random_state=SEED)
            m = clone(est).fit(X.iloc[tr], y[tr])
            rows.append({"family": fam, "rho": r, "fold": k,
                         "clean": (m.predict(X.iloc[te]) == y[te]).mean(),
                         "noisy": (m.predict(X_noisy.iloc[te]) == y[te]).mean()})
abl = pd.DataFrame(rows).groupby(["family", "rho"])[["clean", "noisy"]].mean()
print(f"done in {time.time() - t0:.0f} s")
display(abl)
abl.to_csv(RESULTS_DIR / "rrcp_rho_ablation.csv")
fig, axes = vfig(2, height=4.2)
for ax, fam in zip(axes, ["RF-aug", "RC-NB"]):
    a = abl.loc[fam]
    line_labeled(ax, a.index, a.clean, label="clean test fold", color=PALETTE[0])
    line_labeled(ax, a.index, a.noisy, label="re-rated test fold (rho_test = 0.20)", color=PALETTE[3], offset=-14)
    ax.set_ylim(0.84, 1.02); ax.set_xlabel("training rho (0 = unmodified baseline)"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Ablation - {fam}: training noise rho"); ax.legend(loc="lower right")
save(fig, "rrcp_rho_ablation")
""")

# ------------------------------------------------------------------ 4. conformal experiment
md(r"""
## 4. Main experiment: prediction sets under re-rating

For every fold: 75% of the training part trains the model, 25% calibrates the conformal threshold *q* (clean data only). Every test patient is then evaluated in three scenarios:

| Scenario | What the model sees | Question |
|---|---|---|
| `clean` | the original scores | normal use |
| `noise_ρ` | one random re-rating of all 32 scores with probability ρ each (ρ = 0.05 … 0.30) | realistic second rater |
| `worst1` | **every** re-rating in N₁(x) (one score ±1), and we keep the worst one | adversarial / unlucky single disagreement |

For `worst1` a patient counts as *covered* only if the true diagnosis is inside the set for **all** re-ratings, and *stable* if the set is identical for all of them. The noisy re-ratings are the same for every model (paired comparison).
""")
code(r"""
t0 = time.time()
pat, cfolds = run_conformal_experiment(X, y, MODELS, make_cv(n_repeats=N_REPEATS), alphas=ALPHAS, rhos=RHOS,
                                       n_draws=1, verbose=False)
print(f"done in {time.time() - t0:.0f} s | {len(pat):,} (patient, model, set, alpha, scenario) rows")
SCEN = ["clean"] + [f"noise_{r:.2f}" for r in RHOS] + ["worst1"]
SETS = ["argmax", "CP", "NbrVote-1", "RCP-1", "RCP-2"]
pat["cert_ok"] = pat.covered & (pat.stable == 1)
res = summarize_sets(pat)
res.to_csv(RESULTS_DIR / "rrcp_set_summary.csv")
display(cfolds.groupby("model")[["train_acc", "test_acc"] + [f"q_{a}" for a in ALPHAS]].mean().loc[ORDER])
""")

md(r"""
### 4.0 The guarantee (theorem and proof)

**Setting.** Let (x₁, y₁), …, (xₙ, yₙ) be the clean calibration patients and (x, y) a new clean patient, all exchangeable. The model is fitted on separate data. Let s(x, y) = 1 − p̂(y | x), and let q be the ⌈(n+1)(1−α)⌉-th smallest calibration score. The standard set is C(x) = {y : s(x, y) ≤ q}. A clinician observes x̃ instead of x, where x̃ ∈ N_k(x): at most k scores changed by ±1, chosen in any way, possibly adversarially and possibly depending on y.

**RRCP set.** C_k^rob(x̃) = ⋃_{x′ ∈ N_k(x̃)} C(x′).

**Theorem.** P( y ∈ C_k^rob(x̃) ) ≥ 1 − α, for every rule that picks x̃ ∈ N_k(x).

**Proof.**
1. *Standard conformal guarantee.* Because the clean scores s(x₁, y₁), …, s(xₙ, yₙ), s(x, y) are exchangeable, the rank of s(x, y) among them is uniform, so P(s(x, y) ≤ q) ≥ 1 − α, i.e. P(y ∈ C(x)) ≥ 1 − α.
2. *Symmetry of the neighbourhood.* If x̃ differs from x in at most k scores by ±1, then x differs from x̃ in the same scores by ∓1. Each move stays inside the scale, because x itself is on the scale. So x̃ ∈ N_k(x) ⇔ x ∈ N_k(x̃).
3. *Union.* By step 2, x ∈ N_k(x̃), so C(x) is one of the sets in the union: C(x) ⊆ C_k^rob(x̃).
4. Hence the event {y ∈ C(x)} implies {y ∈ C_k^rob(x̃)}, and P(y ∈ C_k^rob(x̃)) ≥ P(y ∈ C(x)) ≥ 1 − α. ∎

**Remarks.**
- The proof needs no assumption on *how* the re-rating happens: random, systematic or worst-case all work. It only needs the re-rating to stay within k scores of ±1.
- The guarantee is stronger than what we measure. Even the **worst** x̃ for each patient keeps coverage ≥ 1 − α, which is what the `worst1` scenario tests.
- The implication in step 4 holds **patient by patient**, so it can be checked exactly in the code: no patient may have y ∈ C(x) and y ∉ C_1^rob(x̃) for some x̃ ∈ N_1(x). This is Section 4.1.
- The point prediction (argmax) has no such guarantee. Section 4.8 counts, per patient, whether it is *certified*, i.e. identical for every re-rating in N_k(x).
""")

md(r"""
### 4.1 Correctness check of the guarantee
The theory says: if y ∈ CP(x) on the clean patient, then y ∈ RCP-1(x̃) for **every** x̃ ∈ N₁(x). The count of violations below must be exactly 0 for every model and α (this checks the implementation, not luck).
""")
code(r"""
chk = []
for (m, a), g in pat.groupby(["model", "alpha"]):
    c = g[(g.set_type == "CP") & (g.scenario == "clean")].set_index(["fold", "patient"]).covered
    w = g[(g.set_type == "RCP-1") & (g.scenario == "worst1")].set_index(["fold", "patient"]).covered.reindex(c.index)
    chk.append({"model": m, "alpha": a, "patients": len(c), "violations": int((c & ~w).sum())})
chk = pd.DataFrame(chk).pivot(index="model", columns="alpha", values="violations").loc[ORDER]
display(chk)
assert chk.values.sum() == 0, "robust-set guarantee violated: implementation error"
print("OK: 0 violations")
""")

md(r"""
### 4.2 Main table (α = 0.05, target coverage 95%)
`coverage` = fraction of patients whose true diagnosis is in the set; `mean_size` = average number of diagnoses in the set; `singleton_rate` = fraction of patients who get exactly one diagnosis; `stable_rate` (worst1 only) = fraction of patients whose set does not change under any single ±1 re-rating.
""")
code(r"""
main = res.xs(ALPHA, level="alpha")
tab = main.reset_index()
tab = tab[tab.scenario.isin(["clean", "noise_0.20", "worst1"])]
tab = tab.pivot_table(index=["model", "set_type"], columns="scenario",
                      values=["coverage", "mean_size", "singleton_rate", "stable_rate"])
tab = tab.reindex(pd.MultiIndex.from_product([ORDER, SETS]))
tab = tab.dropna(how="all", axis=1).dropna(how="all")
display(tab.round(3))
tab.to_csv(RESULTS_DIR / "rrcp_main_table_alpha005.csv")
""")

md(r"""
### 4.3 Coverage under the worst single re-rating
The dashed line is the target 1 − α = 0.95. A point prediction (argmax) or a standard conformal set (CP) **falls below the target** as soon as one score is re-rated unfavourably; the robust set RCP-1 is guaranteed to stay above it.
""")
code(r"""
w = main.xs("worst1", level="scenario")["coverage"].unstack("set_type").loc[ORDER]
c = main.xs("clean", level="scenario")["coverage"].unstack("set_type").loc[ORDER]
fig, axes = vfig(2, height=4.6)
grouped_barh(axes[0], ORDER, {s: c[s].values for s in ["argmax", "CP", "RCP-1", "RCP-2"]}, fmt="{:.3f}",
             colors=[PALETTE[6], PALETTE[1], PALETTE[3], PALETTE[5]], xlim=(0.75, 1.07),
             title=f"Coverage on clean patients (alpha = {ALPHA})", xlabel="Coverage")
grouped_barh(axes[1], ORDER, {s: w[s].values for s in ["argmax", "CP", "NbrVote-1", "RCP-1"]}, fmt="{:.3f}",
             colors=[PALETTE[6], PALETTE[1], PALETTE[2], PALETTE[3]], xlim=(0.75, 1.07),
             title=f"Coverage under the WORST single +-1 re-rating (alpha = {ALPHA})", xlabel="Coverage")
for ax in axes:
    ax.axvline(1 - ALPHA, ls="--", color="black", lw=1)
save(fig, "rrcp_coverage_worst")
""")

md(r"""
### 4.4 The price of robustness: set size and singleton rate
Robustness is only useful if the sets stay small. The best model is the one with the **smallest robust sets** and the **most singleton diagnoses** at the same guaranteed coverage. Here the modified models (RF-aug, RC-NB) are compared with their unmodified versions.
""")
code(r"""
r1 = main.xs("RCP-1", level="set_type")
size_tab = r1["mean_size"].unstack("scenario")[["clean", "noise_0.20", "worst1"]].loc[ORDER]
sing_tab = r1["singleton_rate"].unstack("scenario")[["clean", "noise_0.20", "worst1"]].loc[ORDER]
stab = main.xs("worst1", level="scenario")["stable_rate"].unstack("set_type").loc[ORDER]
fig, axes = vfig(3, height=4.3)
grouped_barh(axes[0], ORDER, {s: size_tab[s].values for s in size_tab.columns}, fmt="{:.3f}",
             colors=[PALETTE[1], PALETTE[2], PALETTE[3]], xlim=(0.9, 2.0),
             title=f"RCP-1 mean set size (alpha = {ALPHA}); smaller is better", xlabel="Diagnoses per patient")
grouped_barh(axes[1], ORDER, {s: sing_tab[s].values for s in sing_tab.columns}, fmt="{:.3f}",
             colors=[PALETTE[1], PALETTE[2], PALETTE[3]], xlim=(0.4, 1.08),
             title="RCP-1 singleton rate (exactly one diagnosis); larger is better", xlabel="Fraction of patients")
grouped_barh(axes[2], ORDER, {s: stab[s].values for s in ["argmax", "CP", "RCP-1"]}, fmt="{:.3f}",
             colors=[PALETTE[6], PALETTE[1], PALETTE[3]], xlim=(0.4, 1.08),
             title="Stability: output unchanged under every single +-1 re-rating", xlabel="Fraction of patients")
save(fig, "rrcp_set_size")
""")

md(r"""
**Paired tests.** Per fold, four quantities are computed: the mean RCP-1 set size under the worst re-rating, the worst-case argmax accuracy, the argmax accuracy at ρ_test = 0.20, and the certified accuracy (Section 4.8). They are compared with the same corrected t-test as in notebook 02, in two groups:
- each **modified** model against its own unmodified version (RF-aug vs RF, RC-NB vs CatNB), to measure the effect of the modification;
- the **recommended base model RC-NB** against the other strong bases (RF-aug, ExtraTrees, RF), to check whether "RC-NB is the best base for RRCP" is statistically supported.
""")
code(r"""
def per_fold(metric_col, set_type, scen):
    g = pat[(pat.alpha == ALPHA) & (pat.set_type == set_type) & (pat.scenario == scen)]
    return g.groupby(["model", "fold"])[metric_col].mean().unstack("model")
pf_size = per_fold("size", "RCP-1", "worst1")
pf_acc = per_fold("covered", "argmax", "worst1")
pf_noise = per_fold("covered", "argmax", "noise_0.20")
rows = []
pf_cert = per_fold("cert_ok", "cert-1", "clean")
PAIRS = [("RF-aug", "RF"), ("RC-NB", "CatNB"),                      # modified vs its own unmodified version
         ("RC-NB", "RF-aug"), ("RC-NB", "ExtraTrees"), ("RC-NB", "RF")]   # recommended base vs the others
for a, b in PAIRS:
    for lab, pf in [("RCP-1 worst-case set size", pf_size), ("worst-case argmax accuracy", pf_acc),
                    ("argmax accuracy, rho_test=0.20", pf_noise), ("certified accuracy (k=1)", pf_cert)]:
        t, p = corrected_ttest(pf[a].to_numpy(), pf[b].to_numpy(), n_train, n_test)
        rows.append({"comparison": f"{a} vs {b}", "metric": lab, "mean_a": pf[a].mean(), "mean_b": pf[b].mean(), "diff": pf[a].mean() - pf[b].mean(), "t": t, "p_value": p})
pt = pd.DataFrame(rows)
display(pt.round(4))
pt.to_csv(RESULTS_DIR / "rrcp_paired_tests.csv", index=False)
""")

md(r"""
### 4.5 Behaviour as the re-rating noise grows
Coverage of the point prediction, the standard conformal set and the robust sets as ρ increases (ρ = 0 is the clean data). With random noise at ρ = 0.20 about 6 of the 32 scores change, which is **more** than the 1 or 2 changes the robust sets are built for, so this is an out-of-guarantee stress test.
""")
code(r"""
SHOW = ["RF", "RF-aug", "RC-NB"]
xs = [0.0] + list(RHOS)
SC = ["clean"] + [f"noise_{r:.2f}" for r in RHOS]
fig, axes = vfig(len(SHOW), height=3.4, width=10)
for ax, m in zip(axes, SHOW):
    g = main.loc[m]
    hm = pd.DataFrame([[g.loc[(s, sc), "coverage"] for sc in SC] for s in SETS], index=SETS,
                      columns=[f"rho={r:.2f}" for r in xs])
    heatmap_labeled(ax, hm, fmt=".3f", cmap="RdYlGn", vmin=0.80, vmax=1.0, annot_size=10,
                    title=f"{m}: coverage under random re-rating (alpha = {ALPHA}, target 0.95)")
    ax.set_xlabel("re-rating noise (rho = 0.00 is the clean data)")
save(fig, "rrcp_coverage_vs_rho")

fig, axes = vfig(len(SHOW), height=4.0)
for ax, m in zip(axes, SHOW):
    g = main.loc[m]
    for s, col, off in [("RCP-1", PALETTE[3], -14), ("RCP-2", PALETTE[5], 8)]:
        vals = [g.loc[(s, sc), "mean_size"] for sc in ["clean"] + [f"noise_{r:.2f}" for r in RHOS]]
        line_labeled(ax, xs, vals, label=s, color=col, offset=off)
    ax.set_ylim(0.9, 3.0); ax.set_xlabel("re-rating noise rho (0 = clean)"); ax.set_ylabel("Mean set size")
    ax.set_title(f"{m}: robust set size under random re-rating (alpha = {ALPHA})"); ax.legend(loc="upper left")
save(fig, "rrcp_size_vs_rho")
""")

md(r"""
### 4.6 Effect of α
Smaller α asks for higher coverage. The heatmaps show worst-case coverage and mean size of RCP-1 for every model and α.
""")
code(r"""
wr = res.xs(("RCP-1", "worst1"), level=("set_type", "scenario"))
cov_a = wr["coverage"].unstack("alpha").loc[ORDER]
size_a = wr["mean_size"].unstack("alpha").loc[ORDER]
cp_a = res.xs(("CP", "worst1"), level=("set_type", "scenario"))["coverage"].unstack("alpha").loc[ORDER]
fig, axes = vfig(3, height=3.6, width=9)
heatmap_labeled(axes[0], cp_a, fmt=".3f", cmap="Reds_r", title="CP (standard): worst-case coverage", annot_size=10)
heatmap_labeled(axes[1], cov_a, fmt=".3f", cmap="Greens", title="RCP-1 (robust): worst-case coverage", annot_size=10)
heatmap_labeled(axes[2], size_a, fmt=".3f", cmap="Purples", title="RCP-1 (robust): worst-case mean set size", annot_size=10)
for ax in axes:
    ax.set_xlabel("alpha (target coverage = 1 - alpha)"); ax.set_ylabel("")
save(fig, "rrcp_alpha_effect")
""")

md(r"""
### 4.7 Which diagnoses end up together?
When the robust set is not a singleton, which classes does it contain, and for which true classes does it happen? If the model behaves sensibly, the multi-label sets should be the clinically confusable pairs found in the EDA (SEB ↔ PR).
""")
code(r"""
BEST = "RF-aug"
g = pat[(pat.model == BEST) & (pat.alpha == ALPHA) & (pat.set_type == "RCP-1") & (pat.scenario == "worst1")]
def mask_name(mk):
    return "{" + ", ".join(CLASS_SHORT[c] for c in range(6) if (mk >> c) & 1) + "}"
multi = g[g["size"] > 1]["mask"].map(mask_name).value_counts()
share = (multi / len(g)).head(10)
by_class = (g.assign(cls=[CLASS_SHORT[c] for c in g.y]).groupby("cls")["size"].mean()).loc[CLASS_SHORT]
size_cls = (pat[(pat.alpha == ALPHA) & (pat.set_type == "RCP-1") & (pat.scenario == "worst1")]
            .assign(cls=lambda d: [CLASS_SHORT[c] for c in d.y]).groupby(["model", "cls"])["size"].mean()
            .unstack("cls")[CLASS_SHORT].loc[ORDER])
fig, axes = vfig(2, height=4.6)
barh_labeled(axes[0], share.index, share.values, fmt="{:.3f}", color=PALETTE[3],
             title=f"{BEST}, RCP-1 worst case: most frequent multi-diagnosis sets (fraction of all patients)", xlabel="Fraction of patients")
heatmap_labeled(axes[1], size_cls, fmt=".2f", cmap="Oranges", title="RCP-1 worst-case mean set size by true class", annot_size=10)
axes[1].set_xlabel("true class"); axes[1].set_ylabel("")
save(fig, "rrcp_set_composition")
""")

md(r"""
### 4.8 Per-patient certificate of the diagnosis (k = 0, 1, 2)
For each test patient and each k, the diagnosis is **certified** if the argmax is identical for every re-rating in N_k(x). This is checked by exact enumeration: about 40 re-ratings for k = 1 and about 900 for k = 2. *Certified accuracy* = the fraction of patients whose diagnosis is **both correct and certified**. For k = 0 this is the ordinary accuracy. It is a lower bound on the accuracy that any second rater could produce within the budget.

For k = 2 the full worst case of the *sets* would need every point up to 4 moves away, about 10⁵ points per patient, so it is not enumerated for Dermatology. The k = 2 *certificate* of the diagnosis only needs N₂(x) and is exact. The set guarantee for k = 2 follows from the theorem in Section 4.0 and is checked by full enumeration on WBC (notebook 04).
""")
code(r"""
cert = (pat[(pat.alpha == ALPHA) & pat.set_type.str.startswith("cert-")]
        .groupby(["model", "set_type"]).agg(certified_rate=("stable", "mean"), certified_accuracy=("cert_ok", "mean"))
        .unstack("set_type"))
cert_acc = cert["certified_accuracy"].loc[ORDER]
cert_rate = cert["certified_rate"].loc[ORDER]
cert_tab = pd.concat({"certified accuracy": cert_acc, "certified rate": cert_rate}, axis=1)
display(cert_tab.round(4))
cert_tab.to_csv(RESULTS_DIR / "rrcp_certificates.csv")
fig, axes = vfig(2, height=4.6)
grouped_barh(axes[0], ORDER, {f"k = {k}": cert_acc[f"cert-{k}"].values for k in (0, 1, 2)}, fmt="{:.3f}",
             colors=[PALETTE[1], PALETTE[2], PALETTE[3]], xlim=(0.5, 1.08),
             title="Certified accuracy: correct AND unchanged for every re-rating of up to k scores", xlabel="Fraction of patients")
grouped_barh(axes[1], ORDER, {f"k = {k}": cert_rate[f"cert-{k}"].values for k in (1, 2)}, fmt="{:.3f}",
             colors=[PALETTE[2], PALETTE[3]], xlim=(0.5, 1.08),
             title="Certified rate: diagnosis unchanged for every re-rating of up to k scores (right or wrong)", xlabel="Fraction of patients")
save(fig, "rrcp_certificates")
""")

md(r"""
## 5. Conclusions (numbers from the full 5 × 10 run, seed 42, α = 0.05 unless stated)

**1. The modifications cost no accuracy and do not overfit.**
- Clean accuracy: RF-aug 0.9724 vs RF 0.9724 (p = 1.00); RC-NB 0.9730 vs CatNB 0.9773 (−0.44 pp, p = 0.27). All five models are in the same statistically indistinguishable band as notebook 02.
- Train–test gaps: RF-aug 2.76 pp (same as RF) and RC-NB 1.48 pp (the smallest). The learning curves end with gaps of 2.9 and 1.3 pp, and RC-NB is still improving with more data.

**2. Ordinary predictions are fragile to a single disagreeing clinician.**
- When the *worst* single score is changed by ±1, the diagnosis of 11–18% of patients becomes wrong (worst-case accuracy: RF 0.819, ExtraTrees 0.861, CatNB 0.860).
- With up to *two* changed scores, only 60–76% of patients keep a correct diagnosis that is certified unchanged.
- The standard conformal set CP breaks its own promise: worst-case coverage is 0.870–0.907, against a target of 0.95.

**3. RRCP keeps its guarantee, as the theorem in Section 4.0 predicts.**
- RCP-1 worst-case coverage is 0.984–0.994 for every base model; the same holds at α = 0.02 and 0.10.
- 0 patients violate the theorem in the exact implementation check.
- Under random re-rating far beyond one changed score (ρ = 0.30, about 9 of 32 scores), RCP-1 still covers 0.95–0.99 for RF-aug and RC-NB, while the RF argmax falls to 0.822.

**4. RC-NB is the best base model for RRCP (direct paired tests).**

| RC-NB vs … | Worst-case RRCP set size | Worst-case / certified (k = 1) accuracy | Accuracy at ρ_test = 0.20 |
|---|---|---|---|
| CatNB (its unmodified version) | 1.325 vs 1.404, **p = 0.001** | 0.888 vs 0.860, **p = 0.026** | 0.943 vs 0.919, **p = 0.035** |
| RF-aug | 1.325 vs 1.678, **p = 0.012** | 0.888 vs 0.863, p = 0.15 | 0.943 vs 0.944, p = 0.94 |
| ExtraTrees | 1.325 vs 1.561, p = 0.066 | 0.888 vs 0.861, p = 0.20 | 0.943 vs 0.910, **p = 0.028** |
| RF | 1.325 vs 1.896, **p < 0.001** | 0.888 vs 0.819, **p = 0.001** | 0.943 vs 0.892, **p = 0.002** |

- RC-NB significantly beats RF and its own unmodified version CatNB on every robustness metric.
- Against RF-aug, RC-NB gives significantly smaller robust sets, but the same point accuracy under noise.
- Against ExtraTrees, the advantage is significant only for accuracy under random re-rating.
- RC-NB also has the highest certified accuracy for k = 2 (0.759 vs 0.602–0.717) and the highest singleton rate under RRCP (0.860 clean, 0.734 worst case).
- So the claim "best base model" is supported against RF, CatNB and RF-aug, and only partly against ExtraTrees.

**5. RF-aug is a useful but weaker variant.** Against RF, it raises worst-case accuracy (0.863 vs 0.819, p = 0.022) and accuracy at ρ = 0.20 (0.944 vs 0.892, p = 0.006). Its smaller robust sets (1.678 vs 1.896) are not significant (p = 0.11). The ρ ablation shows that training noise ρ = 0.10 raises noisy-test accuracy (RF 0.897 → 0.949, NB 0.926 → 0.951) while clean accuracy moves by less than 0.5 pp.

**6. The sets are clinically meaningful.** When RRCP returns more than one diagnosis, it is mostly the pairs the EDA identified as confusable: {SEB, PR} (11.1% of patients), {SEB, PR, CD} (11.1%) and {PSO, CD} (7.2%). Psoriasis and lichen planus stay singletons (mean size 1.02–1.27).

**Final model: RRCP + RC-NB.**

**Limitations (to state in the paper).**
- The guarantee assumes exchangeable clean patients and a re-rating within N_k.
- The worst case of the sets for k = 2 is exact on WBC (notebook 04) but only theoretical here, because Dermatology would need about 10⁵ points per patient. The k = 2 certificate of the diagnosis is exact on both datasets.
- Rater noise is simulated, because each patient has a single rating and no per-feature κ is published for these 32 features.
- There are only 20 PRP patients.
- "Certified accuracy (k = 1)" is by definition the same quantity as worst-case argmax accuracy.
- Novelty is partial: the union-over-neighbourhood construction follows existing robust conformal prediction. The new parts are the ordinal ±1 rater threat model with budget k, exact enumeration on the discrete score lattice instead of smoothing, the rater-channel base model, and evidence on two clinical datasets.
""")

build(C, ROOT / "notebooks" / "03_RRCP_RCNB.ipynb")
