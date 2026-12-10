"""Split conformal prediction, the rater-robust conformal set, and the full experiment loop.

Notation. f(x) = predicted class probabilities, score s(x, y) = 1 - f_y(x) (LAC score).
Calibration (clean patients, not used for training) gives the threshold
    q = the ceil((n+1)(1-alpha))/n empirical quantile of s(x_i, y_i).
Standard set:   C(x)        = {y : s(x, y) <= q}
Robust set:     C_k^rob(x~) = {y : min_{x' in N_k(x~)} s(x', y) <= q} = union of C(x') over N_k(x~)
Guarantee: if the clean (x, y) is exchangeable with the calibration data and the observed x~ is
any point of N_k(x), then x is in N_k(x~) (the neighbourhood is symmetric), so
y in C(x) implies y in C_k^rob(x~), hence P(y in C_k^rob(x~)) >= 1 - alpha, for random or worst-case
re-ratings alike. Sets are stored as 6-bit masks (bit c = class c is in the set).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from .config import ORDINAL, SEED
from .rater import _valid_moves, add_rater_noise, neighbourhood, nested_neighbourhood

BITS = 1 << np.arange(6)


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else float(np.quantile(scores, level, method="higher"))


def to_mask(member: np.ndarray) -> np.ndarray:
    """member: (..., n_classes <= 6) bool -> int mask."""
    return (member.astype(np.int64) * BITS[: member.shape[-1]]).sum(-1)


def popcount(m):
    m = np.asarray(m, dtype=np.int64)
    return sum(((m >> c) & 1) for c in range(6))


def has(m, y):
    return ((np.asarray(m, dtype=np.int64) >> np.asarray(y)) & 1).astype(bool)


SET_TYPES = ["argmax", "CP", "NbrVote-1", "RCP-1", "RCP-2"]


def cp_masks(S: np.ndarray, q: float) -> np.ndarray:
    """Non-empty standard conformal set for every row of S: {y : s <= q}, or {argmax} if that is empty.
    Adding the argmax to an empty set only enlarges it, so the coverage guarantee is kept."""
    m = to_mask(S <= q)
    am = np.argmin(S, 1)
    return np.where(m == 0, 1 << am, m)


def _sets_from_pool(S: np.ndarray, n1: int, n2: int, q: float):
    """Masks of every set type for one observed point whose pool S[0]=point, S[:n1]=N_1, S[:n2]=N_2.
    The robust sets are unions of the (non-empty) standard sets over the neighbourhood."""
    am = np.argmin(S, 1)                        # argmax probability = argmin score
    M = cp_masks(S[:n2], q)
    return {
        "argmax": 1 << int(am[0]),
        "CP": int(M[0]),
        "NbrVote-1": int(np.bitwise_or.reduce(1 << am[:n1])),
        "RCP-1": int(np.bitwise_or.reduce(M[:n1])),
        "RCP-2": int(np.bitwise_or.reduce(M[:n2])),
    }


def run_conformal_experiment(X: pd.DataFrame, y: np.ndarray, base_models: dict, cv, alphas=(0.05, 0.10),
                             rhos=(0.05, 0.10, 0.20, 0.30), n_draws=2, cal_frac=0.25, mode="all",
                             seed=SEED, verbose=True, ordinal=None, levels=4):
    """Returns (patients, folds):
    patients: one row per (repeat, patient, base model, set type, alpha, scenario) with the set mask
              (scenario = 'clean', 'worst1' or 'noise_<rho>' + draw); worst1 rows also carry 'stable'.
    folds:    one row per (fold, base model) with train/test accuracy and the thresholds q.
    """
    ordinal = list(ORDINAL if ordinal is None else ordinal)
    ord_idx = np.array([list(X.columns).index(c) for c in ordinal])
    Xv = X.to_numpy(float)
    cols = list(X.columns)
    n_splits = cv.get_n_splits() // getattr(cv, "n_repeats", 1)
    # fixed noisy re-ratings per (rho, draw, patient): identical for every model and repeat (paired design)
    noisy = {(r, d): add_rater_noise(X, r, np.random.default_rng([seed, int(1000 * r), d]), mode, ordinal, levels).to_numpy(float)
             for r in rhos for d in range(n_draws)}
    rec, frec = [], []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        rep = k // n_splits
        ptr, cal = train_test_split(tr, test_size=cal_frac, stratify=y[tr], random_state=seed + k)
        # ---- pools for the test patients (shared by all models)
        blocks, meta = [], []
        for i in te:
            pool, n2, groups = nested_neighbourhood(Xv[i], ord_idx, mode, levels)
            meta.append(("clean", i, None, len(blocks), pool.shape[0], len(groups), n2, groups))
            blocks.append(pool)
            for (r, d), Z in noisy.items():
                pz = neighbourhood(Z[i], ord_idx, k=2, mode=mode, levels=levels)
                dn, up = _valid_moves(Z[i][ord_idx], mode, levels)
                n1z = 1 + int(dn.sum()) + int(up.sum())
                meta.append((f"noise_{r:.2f}", i, d, len(blocks), pz.shape[0], n1z, pz.shape[0], None))
                blocks.append(pz)
        starts = np.cumsum([0] + [b.shape[0] for b in blocks])
        big = pd.DataFrame(np.vstack(blocks), columns=cols)
        for name, est in base_models.items():
            m = clone(est).fit(X.iloc[ptr], y[ptr])
            s_cal = 1 - m.predict_proba(X.iloc[cal])[np.arange(len(cal)), y[cal]]
            qs = {a: conformal_q(s_cal, a) for a in alphas}
            S_all = 1 - m.predict_proba(big)
            frec.append({"fold": k, "repeat": rep, "model": name, "n_cal": len(cal),
                         "train_acc": float((m.predict(X.iloc[ptr]) == y[ptr]).mean()),
                         "test_acc": float((m.predict(X.iloc[te]) == y[te]).mean()),
                         **{f"q_{a}": q for a, q in qs.items()}})
            for scen, i, d, b, size, n1, n2, groups in meta:
                S = S_all[starts[b]:starts[b] + size]
                for a, q in qs.items():
                    sets = _sets_from_pool(S, n1, n2, q)
                    for st, msk in sets.items():
                        rec.append((rep, k, i, name, st, a, scen, d, msk, np.nan))
                    if scen == "clean":
                        am = np.argmin(S, 1)
                        # per-patient certificate of the point prediction: is the argmax identical for
                        # every re-rating in N_k(x)? (k = 0 is the plain prediction, always "certified")
                        for kk, n_k in ((0, 1), (1, n1), (2, n2)):
                            cert = bool((am[:n_k] == am[0]).all())
                            rec.append((rep, k, i, name, f"cert-{kk}", a, "clean", None, 1 << int(am[0]), float(cert)))
                        # exact worst case over N_1(x): every re-rating x~ in N_1(x), with its own set
                        M = cp_masks(S, q)
                        worst = {
                            "argmax": [1 << int(am[g[0]]) for g in groups],
                            "CP": [int(M[g[0]]) for g in groups],
                            "NbrVote-1": [int(np.bitwise_or.reduce(1 << am[g])) for g in groups],
                            "RCP-1": [int(np.bitwise_or.reduce(M[g])) for g in groups],
                        }
                        for st, masks in worst.items():
                            masks = np.array(masks)
                            covered_all = bool(has(masks, y[i]).all())
                            stable = bool((masks == masks[0]).all())
                            # store the worst set: the first mask that misses y, else the largest set
                            miss = np.flatnonzero(~has(masks, y[i]))
                            wm = int(masks[miss[0]]) if len(miss) else int(masks[np.argmax(popcount(masks))])
                            rec.append((rep, k, i, name, st, a, "worst1", None, wm, float(stable)))
                            assert covered_all == bool(has(wm, y[i]))
        if verbose:
            print(f"fold {k + 1}/{cv.get_n_splits()} done ({len(te)} test patients, {big.shape[0]} scored rows)")
    pat = pd.DataFrame(rec, columns=["repeat", "fold", "patient", "model", "set_type", "alpha", "scenario",
                                     "draw", "mask", "stable"])
    pat["y"] = y[pat.patient.to_numpy()]
    pat["covered"] = has(pat["mask"], pat["y"])
    pat["size"] = popcount(pat["mask"])
    return pat, pd.DataFrame(frec)


def summarize_sets(pat: pd.DataFrame, by=("model", "set_type", "alpha", "scenario")) -> pd.DataFrame:
    g = pat.assign(singleton=pat["size"] == 1,
                   singleton_correct=(pat["size"] == 1) & pat["covered"],
                   empty=pat["size"] == 0).groupby(list(by))
    out = g.agg(coverage=("covered", "mean"), mean_size=("size", "mean"), singleton_rate=("singleton", "mean"),
                n_singleton_correct=("singleton_correct", "sum"), n_singleton=("singleton", "sum"),
                empty_rate=("empty", "mean"), stable_rate=("stable", "mean"), n=("covered", "size"))
    out["singleton_accuracy"] = out.n_singleton_correct / out.n_singleton.replace(0, np.nan)
    return out.drop(columns=["n_singleton_correct", "n_singleton"])


def worst_case_k2(X: pd.DataFrame, y: np.ndarray, base_models: dict, cv, alpha=0.05, cal_frac=0.25, mode="all",
                  seed=SEED, ordinal=None, levels=4, verbose=True):
    """Exact worst case over N_2(x): every re-rating x~ with up to TWO scores changed by ±1.

    For each x~ in N_2(x) the sets argmax, CP, RCP-1 and RCP-2 are computed on x~ itself (RCP-k(x~) needs
    N_k(x~), so the scored pool is the union of N_2(x~) over all x~ in N_2(x), i.e. points up to 4 moves
    away). A patient is covered by a set type only if the true class is in the set for EVERY x~.
    Theory: y in CP(x) implies y in RCP-2(x~) for all x~ in N_2(x); 'violation' counts must be 0.
    Feasible for WBC (|N_2| ~ 90); for Dermatology (|N_2| ~ 900) the pool would be ~10^5 points per patient.
    """
    ordinal = list(ORDINAL if ordinal is None else ordinal)
    ord_idx = np.array([list(X.columns).index(c) for c in ordinal])
    Xv = X.to_numpy(float)
    cols = list(X.columns)

    def _key(r):
        return tuple(np.where(np.isnan(r), -999.0, r))

    rec = []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        ptr, cal = train_test_split(tr, test_size=cal_frac, stratify=y[tr], random_state=seed + k)
        blocks, meta = [], []
        for i in te:
            N2 = neighbourhood(Xv[i], ord_idx, k=2, mode=mode, levels=levels)
            key, rows, groups, n1s = {}, [], [], []
            for z in N2:
                nb = neighbourhood(z, ord_idx, k=2, mode=mode, levels=levels)
                dn, up = _valid_moves(z[ord_idx], mode, levels)
                n1s.append(1 + int(dn.sum()) + int(up.sum()))
                idx = []
                for r in nb:
                    t = _key(r)
                    if t not in key:
                        key[t] = len(rows); rows.append(r)
                    idx.append(key[t])
                groups.append(np.array(idx))
            meta.append((i, sum(b.shape[0] for b in blocks), len(rows), groups, n1s))
            blocks.append(np.asarray(rows))
        big = pd.DataFrame(np.vstack(blocks), columns=cols)
        for name, est in base_models.items():
            m = clone(est).fit(X.iloc[ptr], y[ptr])
            s_cal = 1 - m.predict_proba(X.iloc[cal])[np.arange(len(cal)), y[cal]]
            q = conformal_q(s_cal, alpha)
            S_all = 1 - m.predict_proba(big)
            for i, start, size, groups, n1s in meta:
                S = S_all[start:start + size]
                am = np.argmin(S, 1)
                M = cp_masks(S, q)
                sets = {
                    "argmax": np.array([1 << int(am[g[0]]) for g in groups]),
                    "CP": np.array([int(M[g[0]]) for g in groups]),
                    "RCP-1": np.array([int(np.bitwise_or.reduce(M[g[:n]])) for g, n in zip(groups, n1s)]),
                    "RCP-2": np.array([int(np.bitwise_or.reduce(M[g])) for g in groups]),
                }
                cp_clean = bool(has(sets["CP"][0], y[i]))
                for st, masks in sets.items():
                    cov = has(masks, y[i])
                    rec.append({"fold": k, "patient": i, "model": name, "set_type": st,
                                "covered_all": bool(cov.all()), "worst_size": int(popcount(masks).max()),
                                "mean_size": float(popcount(masks).mean()), "stable": bool((masks == masks[0]).all()),
                                "violation": bool(st == "RCP-2" and cp_clean and not cov.all())})
        if verbose:
            print(f"fold {k + 1}/{cv.get_n_splits()} done ({big.shape[0]} scored rows)")
    return pd.DataFrame(rec)
