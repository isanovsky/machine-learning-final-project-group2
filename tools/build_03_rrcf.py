"""Generates notebooks/03_RRCF_RCNB.ipynb. Run: python tools/build_03_rrcf.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbtools import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r"""
# 03 — Proposed Model: Rater-Robust Conformal Forest (RRCF) and Rater-Channel Naive Bayes (RC-NB)

**Problem.** 32 of the 34 inputs are *scores given by a clinician* (0 = absent … 3 = largest amount). A second dermatologist or dermatopathologist looking at the same patient can easily give a 2 instead of a 3. Notebook 02 showed that accuracy is saturated (about 97–98% for every good model, differences not significant), so a better *accuracy* is not the interesting goal. The question here is:

> *If one clinician score changes by ±1, does the diagnosis still hold — and if not, can the model say so honestly?*

**Proposed model (modified ML model).** RRCF has three parts:
1. **Rater-noise augmentation (RF-aug).** A Random Forest trained on the patients plus 5 simulated re-ratings of each patient (each score moves ±1 with probability ρ = 0.10).
2. **Split conformal prediction.** Part of each training fold (25%) is held out to calibrate a threshold *q*, so that the prediction set {y : 1 − p̂(y | x) ≤ q} contains the true diagnosis with probability ≥ 1 − α.
3. **Rater-robust set (RCP-k).** The final set is the union of the conformal sets over **all** re-ratings within ±1 on at most *k* scores. If the true scores are within this neighbourhood of what was observed, the guarantee P(y ∈ set) ≥ 1 − α still holds, for random **or worst-case** re-ratings.

**RC-NB** is the Bayesian variant: Categorical Naive Bayes in which each observed score is modelled as a noisy copy of a latent true score, P(observed | class) = Σ_t Π_ρ[t, observed] · P(t | class). With ρ = 0 it is the ordinary CategoricalNB from notebook 02.

**What is compared**
| Model | Role |
|---|---|
| RF, ExtraTrees, CatNB | unmodified baselines (best models of notebook 02) |
| RF-aug | baseline + rater-noise augmentation |
| RC-NB | baseline NB + rater channel |
| argmax | point prediction of each model |
| CP | standard split conformal set |
| NbrVote-1 | heuristic: all argmax labels over N₁(x) (no guarantee) |
| **RCP-1, RCP-2** | **rater-robust conformal sets (proposed)** |

**Runtime:** about 10–15 minutes. Set `FAST = True` for a 2–3 minute check run.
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
kap.to_csv(RESULTS_DIR / "rrcf_rho_to_kappa.csv")

fig, axes = vfig(2, height=4.3)
P = pd.DataFrame(rater_channel(0.10), index=[f"true {t}" for t in range(4)], columns=[f"observed {t}" for t in range(4)])
heatmap_labeled(axes[0], P, fmt=".2f", cmap="Blues", title="Rater channel for rho = 0.10: P(observed score | true score)")
line_labeled(axes[1], kap.index, kap.kappa_unweighted, label="Cohen's kappa (unweighted)", color=PALETTE[0], offset=-14)
line_labeled(axes[1], kap.index, kap.kappa_quadratic, label="Cohen's kappa (quadratic weights)", color=PALETTE[3])
axes[1].axhspan(0.4, 0.8, color=PALETTE[4], alpha=0.08, label="typical published range 0.4-0.8")
axes[1].set_ylim(0, 1.1); axes[1].set_xlabel("rho (probability that a score moves by one level)"); axes[1].set_ylabel("Mean kappa over 32 scores")
axes[1].set_title("Agreement between two simulated raters as a function of rho"); axes[1].legend(loc="lower left")
save(fig, "rrcf_threat_model")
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
save(fig, "rrcf_neighbourhood_size")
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
summ.to_csv(RESULTS_DIR / "rrcf_clean_cv_summary.csv")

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
tt.to_csv(RESULTS_DIR / "rrcf_clean_ttest.csv", index=False)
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
save(fig, "rrcf_clean_accuracy")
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
save(fig, "rrcf_learning_curves")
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
abl.to_csv(RESULTS_DIR / "rrcf_rho_ablation.csv")
fig, axes = vfig(2, height=4.2)
for ax, fam in zip(axes, ["RF-aug", "RC-NB"]):
    a = abl.loc[fam]
    line_labeled(ax, a.index, a.clean, label="clean test fold", color=PALETTE[0])
    line_labeled(ax, a.index, a.noisy, label="re-rated test fold (rho_test = 0.20)", color=PALETTE[3], offset=-14)
    ax.set_ylim(0.84, 1.02); ax.set_xlabel("training rho (0 = unmodified baseline)"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Ablation - {fam}: training noise rho"); ax.legend(loc="lower right")
save(fig, "rrcf_rho_ablation")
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
res = summarize_sets(pat)
res.to_csv(RESULTS_DIR / "rrcf_set_summary.csv")
display(cfolds.groupby("model")[["train_acc", "test_acc"] + [f"q_{a}" for a in ALPHAS]].mean().loc[ORDER])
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
tab.to_csv(RESULTS_DIR / "rrcf_main_table_alpha005.csv")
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
save(fig, "rrcf_coverage_worst")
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
save(fig, "rrcf_set_size")
""")

md(r"""
**Paired test of the modification.** Per fold, compute the mean RCP-1 set size under the worst re-rating and the worst-case argmax accuracy, then compare the modified model with its unmodified version using the same corrected t-test as in notebook 02.
""")
code(r"""
def per_fold(metric_col, set_type, scen):
    g = pat[(pat.alpha == ALPHA) & (pat.set_type == set_type) & (pat.scenario == scen)]
    return g.groupby(["model", "fold"])[metric_col].mean().unstack("model")
pf_size = per_fold("size", "RCP-1", "worst1")
pf_acc = per_fold("covered", "argmax", "worst1")
pf_noise = per_fold("covered", "argmax", "noise_0.20")
rows = []
for a, b in [("RF-aug", "RF"), ("RC-NB", "CatNB"), ("RF-aug", "ExtraTrees")]:
    for lab, pf in [("RCP-1 worst-case set size", pf_size), ("worst-case argmax accuracy", pf_acc),
                    ("argmax accuracy, rho_test=0.20", pf_noise)]:
        t, p = corrected_ttest(pf[a].to_numpy(), pf[b].to_numpy(), n_train, n_test)
        rows.append({"comparison": f"{a} vs {b}", "metric": lab, "mean_a": pf[a].mean(), "mean_b": pf[b].mean(), "diff": pf[a].mean() - pf[b].mean(), "t": t, "p_value": p})
pt = pd.DataFrame(rows)
display(pt.round(4))
pt.to_csv(RESULTS_DIR / "rrcf_paired_tests.csv", index=False)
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
save(fig, "rrcf_coverage_vs_rho")

fig, axes = vfig(len(SHOW), height=4.0)
for ax, m in zip(axes, SHOW):
    g = main.loc[m]
    for s, col, off in [("RCP-1", PALETTE[3], -14), ("RCP-2", PALETTE[5], 8)]:
        vals = [g.loc[(s, sc), "mean_size"] for sc in ["clean"] + [f"noise_{r:.2f}" for r in RHOS]]
        line_labeled(ax, xs, vals, label=s, color=col, offset=off)
    ax.set_ylim(0.9, 3.0); ax.set_xlabel("re-rating noise rho (0 = clean)"); ax.set_ylabel("Mean set size")
    ax.set_title(f"{m}: robust set size under random re-rating (alpha = {ALPHA})"); ax.legend(loc="upper left")
save(fig, "rrcf_size_vs_rho")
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
save(fig, "rrcf_alpha_effect")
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
save(fig, "rrcf_set_composition")
""")

md(r"""
## 5. Conclusions (numbers from the full 5 × 10 run, seed 42, α = 0.05 unless stated)

**1. The modifications cost no accuracy and do not overfit.**
- RF-aug 0.9724 vs RF 0.9724 (p = 1.00); RC-NB 0.9730 vs CatNB 0.9773 (−0.44 pp, p = 0.27). Both stay in the same statistically indistinguishable band as notebook 02.
- Train–test gaps: RF-aug 2.76 pp (same as RF), RC-NB 1.48 pp (the smallest of all models). The learning curves end with gaps of 2.9 and 1.3 pp, and RC-NB is still improving with more data, so it is, if anything, slightly under- rather than over-fitted.

**2. A single disagreeing clinician breaks ordinary predictions.**
- When the *worst* single score is changed by ±1, the argmax diagnosis is wrong for 11–18% of patients (accuracy RF 0.819, ExtraTrees 0.861, CatNB 0.860), against 2–3% on clean data.
- The standard conformal set CP also falls below its promised 95%: worst-case coverage 0.870–0.907. Its guarantee only holds for data like the calibration data.
- With random re-rating at ρ = 0.20 (κ ≈ 0.42 unweighted, inside the published range) the RF argmax accuracy drops to 0.892.

**3. The rater-robust set RCP-1 keeps its guarantee.**
- Worst-case coverage 0.984–0.994 for all models at α = 0.05, above the 0.95 target. The same holds at α = 0.02 and 0.10 (0.980–0.997).
- The implementation check found 0 violations of the theorem over all models, α and patients.
- Under random re-rating well beyond one changed score (ρ = 0.30, about 9 of 32 scores changed) RCP-1 still covers 0.95–0.99 for RF-aug and RC-NB, while the RF argmax falls to 0.822.

**4. The modified base models make robustness cheaper.** The price of robustness is set size; the modified models lower it:
- RC-NB vs CatNB: worst-case RCP-1 set size 1.325 vs 1.404 (p = 0.001), worst-case argmax accuracy 0.888 vs 0.860 (p = 0.026), accuracy at ρ = 0.20 0.943 vs 0.919 (p = 0.035).
- RF-aug vs RF: worst-case argmax accuracy 0.863 vs 0.819 (p = 0.022), accuracy at ρ = 0.20 0.944 vs 0.892 (p = 0.006); set size 1.678 vs 1.896 (smaller, but p = 0.11, not significant).
- The ρ ablation shows the trade-off: training noise ρ = 0.10 raises noisy-test accuracy from 0.897 to 0.949 (RF) and from 0.926 to 0.951 (NB) while clean accuracy moves by less than 0.5 pp.

**5. Best configuration: RRCF with the RC-NB base model.** It gives the smallest robust sets of all five (1.148 clean, 1.325 worst case), the highest singleton rate (0.860 clean, 0.734 worst case), the most stable outputs (0.745), and well-calibrated probabilities (log-loss 0.058, close to CatNB 0.047). The forests need larger sets for the same guarantee.

**6. The sets are clinically meaningful.** When RCP-1 returns more than one diagnosis, it is almost always the pairs the EDA identified as confusable: {SEB, PR} (11.1% of patients), {SEB, PR, CD} (11.1%) and {PSO, CD} (7.2%). Psoriasis and lichen planus stay singletons (mean size 1.02–1.27). The model is therefore honest exactly where dermatologists themselves disagree.

**Limitations (to state in the paper).**
- The guarantee assumes the clean patient is exchangeable with the calibration patients and that the re-rating is within N₁ (one score ±1). Larger disagreements are only covered empirically.
- Rater noise is simulated, because the dataset has a single rating per patient and no per-feature κ exists for these 32 features.
- Only 366 patients and 20 PRP cases: per-class coverage for PRP is noisy.
- Novelty is partial. The union-over-neighbourhood construction follows existing robust/verified conformal prediction; the new part is the ordinal ±1 rater threat model and its application to clinician-scored tabular data.
""")

build(C, ROOT / "notebooks" / "03_RRCF_RCNB.ipynb")
