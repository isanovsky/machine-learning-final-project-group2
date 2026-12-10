"""Inter-rater variability: neighbourhoods of ±1 re-ratings, random rater noise, and the
Rater-Channel Naive Bayes (RC-NB) classifier.

Threat model. A clinician re-scoring the same patient may change any of the 32 ordinal (0-3)
scores by one level. `family_history` (reported, not rated) and `age` are never changed.
  mode="all"        : any ±1 move inside 0..3 (includes absent <-> present, 0 <-> 1)
  mode="intensity"  : only 1<->2 and 2<->3 (the sign is never switched on/off)
N_k(x) = all score vectors that differ from x in at most k ordinal features, each by ±1.
|N_1| <= 1 + 2*32 = 65 and |N_2| <= 65 + 4*C(32,2) = 2049.

Every function takes `levels` (scores are coded 0 .. levels-1; 4 for Dermatology, 10 for the
Wisconsin cytology scores recoded 1-10 -> 0-9) and `ordinal` (the rated columns; default = the 32
Dermatology scores). Missing scores (NaN) are never moved and are skipped by RC-NB.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import cohen_kappa_score

from .config import AGE, ORDINAL


# ----------------------------------------------------------------------------- moves
def _valid_moves(v: np.ndarray, mode: str, levels: int = 4):
    """For a vector of scores v, return boolean arrays (can_go_down, can_go_up). NaN never moves."""
    top = levels - 2
    if mode == "all":
        return v >= 1, v <= top
    if mode == "intensity":
        return v >= 2, (v >= 1) & (v <= top)
    raise ValueError(mode)


def neighbourhood(x: np.ndarray, ord_idx: np.ndarray, k: int = 1, mode: str = "all", levels: int = 4) -> np.ndarray:
    """All points of N_k(x) (x itself first). x: 1-D float array over all model features."""
    xo = x[ord_idx]
    down, up = _valid_moves(xo, mode, levels)
    moves = [(j, -1) for j in np.flatnonzero(down)] + [(j, +1) for j in np.flatnonzero(up)]
    out = [x.copy()]
    for j, d in moves:
        z = x.copy(); z[ord_idx[j]] += d; out.append(z)
    if k >= 2:
        for (j1, d1), (j2, d2) in combinations(moves, 2):
            if j1 == j2:
                continue
            z = x.copy(); z[ord_idx[j1]] += d1; z[ord_idx[j2]] += d2; out.append(z)
    if k > 2:
        raise NotImplementedError("k <= 2 is enough for this project")
    return np.asarray(out)


def nested_neighbourhood(x: np.ndarray, ord_idx: np.ndarray, mode: str = "all", levels: int = 4):
    """One pool of points that contains N_2(x) and N_1(x~) for every x~ in N_1(x).

    Returns (pool, n_n2, groups):
      pool[:n_n2] is exactly N_2(x) (pool[0] = x, pool[1:len(N_1)] = the rest of N_1(x));
      groups[i] = indices into pool of N_1(x~_i), for x~_i = the i-th point of N_1(x).
    Used for the exact worst-case evaluation of a k=1 robust set:
      y is covered for every x~ in N_1(x)  <=>  for every x~, min over N_1(x~) of s(., y) <= q.
    (N_1(x~) is not always inside N_2(x): a second move on the same feature gives x ± 2 e_j,
    so such points are added to the pool explicitly.)
    """
    def _key(r):  # NaN (missing age) never equals itself, so map it to a sentinel
        return tuple(np.where(np.isnan(r), -999.0, r))

    N2 = neighbourhood(x, ord_idx, k=2, mode=mode, levels=levels)
    key = {_key(r): i for i, r in enumerate(N2)}
    rows = list(N2)
    groups = []
    for z in neighbourhood(x, ord_idx, k=1, mode=mode, levels=levels):
        idx = []
        for r in neighbourhood(z, ord_idx, k=1, mode=mode, levels=levels):
            t = _key(r)
            if t not in key:
                key[t] = len(rows); rows.append(r)
            idx.append(key[t])
        groups.append(np.array(idx))
    return np.asarray(rows), len(N2), groups


# ----------------------------------------------------------------------------- random rater noise
def rater_channel(rho: float, mode: str = "all", levels: int = 4) -> np.ndarray:
    """levels x levels matrix P[true, observed]: stay with prob 1-rho, otherwise move to a valid
    neighbour (rho split equally between the valid neighbours)."""
    P = np.zeros((levels, levels))
    for t in range(levels):
        down, up = _valid_moves(np.array([t]), mode, levels)
        nb = ([t - 1] if down[0] else []) + ([t + 1] if up[0] else [])
        P[t, t] = 1 - rho if nb else 1.0
        for v in nb:
            P[t, v] = rho / len(nb)
    return P


def add_rater_noise(X: pd.DataFrame, rho: float, rng: np.random.Generator, mode: str = "all",
                    ordinal=None, levels: int = 4) -> pd.DataFrame:
    """One simulated re-rating: every ordinal score independently passes through rater_channel(rho)."""
    ordinal = list(ORDINAL if ordinal is None else ordinal)
    P = rater_channel(rho, mode, levels)
    Z = X.copy()
    raw = Z[ordinal].to_numpy(float)
    miss = np.isnan(raw)
    V = np.where(miss, 0, raw).astype(int)
    cum = P.cumsum(1)
    u = rng.random(V.shape)
    new = (u[..., None] > cum[V]).sum(-1).astype(float)
    Z[ordinal] = np.where(miss, np.nan, new)
    return Z


def implied_kappa(X: pd.DataFrame, rho: float, rng: np.random.Generator, mode: str = "all", reps: int = 20,
                  ordinal=None, levels: int = 4):
    """Mean Cohen's kappa (unweighted and quadratic-weighted) over the 32 ordinal features between
    two independent simulated raters who both see the true scores through rater_channel(rho)."""
    ku, kw = [], []
    for _ in range(reps):
        ordinal = list(ORDINAL if ordinal is None else ordinal)
        A = add_rater_noise(X, rho, rng, mode, ordinal, levels)[ordinal].dropna().to_numpy()
        B = add_rater_noise(X, rho, rng, mode, ordinal, levels)[ordinal].dropna().to_numpy()
        ku.append(np.nanmean([cohen_kappa_score(A[:, j], B[:, j]) for j in range(A.shape[1])]))
        kw.append(np.nanmean([cohen_kappa_score(A[:, j], B[:, j], weights="quadratic") for j in range(A.shape[1])]))
    return float(np.mean(ku)), float(np.mean(kw))


# ----------------------------------------------------------------------------- models
class RaterNoiseAugmented(BaseEstimator, ClassifierMixin):
    """Train `base` on the original patients plus `n_copies` simulated re-ratings of each patient
    (rater noise with probability `rho` per score). Prediction is unchanged."""

    def __init__(self, base=None, rho=0.1, n_copies=5, mode="all", random_state=0, ordinal=None, levels=4):
        self.base, self.rho, self.n_copies, self.mode, self.random_state = base, rho, n_copies, mode, random_state
        self.ordinal, self.levels = ordinal, levels

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        Xs = [X] + [add_rater_noise(X, self.rho, rng, self.mode, self.ordinal, self.levels) for _ in range(self.n_copies)]
        self.model_ = clone(self.base).fit(pd.concat(Xs, ignore_index=True), np.tile(y, self.n_copies + 1))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class RaterChannelNB(BaseEstimator, ClassifierMixin):
    """Categorical Naive Bayes in which every ordinal score is a *noisy observation* of a latent
    true score:  P(o_j = v | y) = sum_t  Pi_rho[t, v] * theta_{y,j,t}.

    theta (P(true score | class)) is estimated with Laplace smoothing `alpha` from the training
    scores; Pi_rho is the fixed rater channel. With rho = 0 the model is the ordinary CategoricalNB.
    family_history uses its own categorical likelihood; age (median-imputed inside fit) is cut into
    `age_bins` quantile bins. Both are not passed through the channel.
    """

    def __init__(self, rho=0.1, alpha=1.0, age_bins=5, mode="all", ordinal=None, levels=4):
        self.rho, self.alpha, self.age_bins, self.mode = rho, alpha, age_bins, mode
        self.ordinal, self.levels = ordinal, levels

    def _age_codes(self, a):
        a = np.where(np.isnan(a), self.age_median_, a)
        return np.clip(np.searchsorted(self.age_edges_, a, side="right"), 0, self.age_bins - 1)

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns)
        self.classes_ = np.unique(y)
        ordinal = set(ORDINAL if self.ordinal is None else self.ordinal)
        L = self.levels
        self.ord_ = [c for c in X.columns if c in ordinal]
        self.cat_ = [c for c in X.columns if c not in ordinal and c != AGE]   # family_history
        self.use_age_ = AGE in X.columns
        C = len(self.classes_)
        self.log_prior_ = np.log(np.bincount(np.searchsorted(self.classes_, y), minlength=C) / len(y))
        Pi = rater_channel(self.rho, self.mode, L)
        V = np.nan_to_num(X[self.ord_].to_numpy(float), nan=-1).astype(int)   # -1 = missing, never counted
        theta = np.zeros((C, len(self.ord_), L))
        for c in range(C):
            Vc = V[y == self.classes_[c]]
            for t in range(L):
                theta[c, :, t] = (Vc == t).sum(0) + self.alpha
        theta /= theta.sum(-1, keepdims=True)
        self.log_lik_ord_ = np.log(theta @ Pi)                # [class, feature, observed value]
        self.log_lik_cat_ = []
        for col in self.cat_:
            v = X[col].to_numpy().astype(int)
            cnt = np.array([[((v == u) & (y == self.classes_[c])).sum() + self.alpha for u in range(2)] for c in range(C)])
            self.log_lik_cat_.append(np.log(cnt / cnt.sum(1, keepdims=True)))
        if self.use_age_:
            a = X[AGE].to_numpy(float)
            self.age_median_ = np.nanmedian(a)
            a = np.where(np.isnan(a), self.age_median_, a)
            self.age_edges_ = np.unique(np.quantile(a, np.linspace(0, 1, self.age_bins + 1)[1:-1]))
            codes = self._age_codes(a)
            cnt = np.array([[((codes == b) & (y == self.classes_[c])).sum() + self.alpha
                             for b in range(self.age_bins)] for c in range(C)])
            self.log_lik_age_ = np.log(cnt / cnt.sum(1, keepdims=True))
        return self

    def _joint(self, X):
        raw = X[self.ord_].to_numpy(float)
        miss = np.isnan(raw)
        V = np.clip(np.where(miss, 0, raw).astype(int), 0, self.levels - 1)
        f_idx = np.arange(len(self.ord_))
        L = np.where(miss[None], 0.0, self.log_lik_ord_[:, f_idx[None, :], V])   # missing score: no evidence
        J = self.log_prior_[None, :] + L.sum(-1).T
        for col, L in zip(self.cat_, self.log_lik_cat_):
            J += L[:, X[col].to_numpy().astype(int)].T
        if self.use_age_:
            J += self.log_lik_age_[:, self._age_codes(X[AGE].to_numpy(float))].T
        return J

    def predict_proba(self, X):
        J = self._joint(X)
        J -= J.max(1, keepdims=True)
        P = np.exp(J)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
