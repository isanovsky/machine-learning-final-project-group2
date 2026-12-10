"""Cross-validation, statistical tests and overfitting diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             log_loss)
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import SEED

N_SPLITS, N_REPEATS = 5, 10


def make_cv(n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED):
    """Repeated stratified k-fold. Shuffling is built in, which is required because the file is
    ordered by class."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)


def _scores(model, X, y, labels):
    pred = model.predict(X)
    proba = model.predict_proba(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=labels, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "log_loss": log_loss(y, np.clip(proba, 1e-15, 1), labels=labels),
    }, pred, proba


def run_cv(models: dict, X: pd.DataFrame, y: np.ndarray, cv=None):
    """Fit every model on identical folds. Returns
    folds: one row per (model, fold) with train_* and test_* metrics,
    oof:   dict model -> list of (repeat, test_idx, pred, proba) for confusion matrices.
    """
    cv = cv or make_cv()
    labels = np.unique(y)
    rows, oof = [], {m: [] for m in models}
    splits = list(cv.split(X, y))
    n_splits = cv.get_n_splits() // getattr(cv, "n_repeats", 1)
    for name, est in models.items():
        for k, (tr, te) in enumerate(splits):
            m = clone(est).fit(X.iloc[tr], y[tr])
            s_tr, _, _ = _scores(m, X.iloc[tr], y[tr], labels)
            s_te, pred, proba = _scores(m, X.iloc[te], y[te], labels)
            rows.append({"model": name, "fold": k, "repeat": k // n_splits,
                         **{f"train_{a}": b for a, b in s_tr.items()},
                         **{f"test_{a}": b for a, b in s_te.items()}})
            oof[name].append((k // n_splits, te, pred, proba))
    folds = pd.DataFrame(rows)
    return folds, oof


def summarize(folds: pd.DataFrame, order=None) -> pd.DataFrame:
    metrics = ["accuracy", "macro_f1", "balanced_acc", "log_loss"]
    g = folds.groupby("model")
    out = pd.DataFrame({
        **{f"test_{m}_mean": g[f"test_{m}"].mean() for m in metrics},
        **{f"test_{m}_sd": g[f"test_{m}"].std() for m in metrics},
        **{f"train_{m}_mean": g[f"train_{m}"].mean() for m in metrics},
    })
    out["gap_accuracy"] = out["train_accuracy_mean"] - out["test_accuracy_mean"]
    out["gap_macro_f1"] = out["train_macro_f1_mean"] - out["test_macro_f1_mean"]
    out["gap_log_loss"] = out["test_log_loss_mean"] - out["train_log_loss_mean"]
    if order is not None:
        out = out.loc[[o for o in order if o in out.index]]
    return out


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold
    (Bouckaert & Frank 2004). a, b: per-fold scores on identical folds."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def compare_to_reference(folds, reference, metric="test_accuracy", n=366, k=N_SPLITS):
    n_test = n / k
    n_train = n - n_test
    ref = folds[folds.model == reference].sort_values("fold")[metric].to_numpy()
    rows = []
    for name, g in folds.groupby("model", sort=False):
        if name == reference:
            continue
        s = g.sort_values("fold")[metric].to_numpy()
        t, p = corrected_ttest(s, ref, n_train, n_test)
        wins = int((s > ref).sum()); ties = int((s == ref).sum()); losses = int((s < ref).sum())
        rows.append({"model": name, "mean_diff": s.mean() - ref.mean(), "t": t, "p_value": p,
                     "wins": wins, "ties": ties, "losses": losses})
    return pd.DataFrame(rows).set_index("model")


def pooled_confusion(oof_list, y, n_classes=6):
    """Sum of test-fold confusion matrices over all repeats (each patient counted once per repeat)."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for _, te, pred, _ in oof_list:
        cm += confusion_matrix(y[te], pred, labels=range(n_classes))
    return cm


def per_class_f1(oof_list, y, n_classes=6):
    ys = np.concatenate([y[te] for _, te, _, _ in oof_list])
    ps = np.concatenate([p for _, _, p, _ in oof_list])
    return f1_score(ys, ps, average=None, labels=range(n_classes), zero_division=0)


def errors_per_repeat(oof_list, y):
    """Number of misclassified patients in each full pass over the data."""
    err = {}
    for r, te, pred, _ in oof_list:
        err[r] = err.get(r, 0) + int((pred != y[te]).sum())
    return pd.Series(err).sort_index()


def reliability_table(oof_list, y, n_bins=10):
    """Confidence (max probability) vs accuracy, pooled over all test folds."""
    conf = np.concatenate([p.max(1) for _, _, _, p in oof_list])
    pred = np.concatenate([p.argmax(1) for _, _, _, p in oof_list])
    ys = np.concatenate([y[te] for _, te, _, _ in oof_list])
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "mid": (edges[b] + edges[b + 1]) / 2,
                         "n": int(m.sum()), "confidence": conf[m].mean(), "accuracy": (pred[m] == ys[m]).mean()})
    t = pd.DataFrame(rows)
    ece = float((t.n * (t.confidence - t.accuracy).abs()).sum() / t.n.sum())
    return t, ece
