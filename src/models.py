"""Baseline model zoo. Every model is a Pipeline so that age imputation is fitted inside each CV fold."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import AGE, SEED

AGE_BINS = 5


def _impute(scale: bool):
    steps = [("impute", SimpleImputer(strategy="median"))]   # only age has NaN
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def categorical_nb(feature_names, seed=SEED):
    """Categorical NB: scores are used as categories (0-3); age is binned into 5 quantile bins."""
    feats = list(feature_names)
    other = [f for f in feats if f != AGE]
    transformers = [("scores", "passthrough", other)]
    min_cats = [4] * len(other)
    if AGE in feats:
        transformers.append(("age", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bin", KBinsDiscretizer(n_bins=AGE_BINS, encode="ordinal", strategy="quantile")),
        ]), [AGE]))
        min_cats.append(AGE_BINS)
    return Pipeline([
        ("prep", ColumnTransformer(transformers, verbose_feature_names_out=False)),
        ("clf", CategoricalNB(alpha=1.0, min_categories=np.array(min_cats))),
    ])


def get_baselines(feature_names, seed=SEED, n_trees=500):
    """name -> unfitted estimator. Short names are used in all tables and figures."""
    return {
        "Majority": Pipeline(_impute(False) + [("clf", DummyClassifier(strategy="most_frequent"))]),
        "CategoricalNB": categorical_nb(feature_names, seed),
        "LogReg": Pipeline(_impute(True) + [("clf", LogisticRegression(C=1.0, max_iter=5000))]),
        "kNN (k=5)": Pipeline(_impute(True) + [("clf", KNeighborsClassifier(n_neighbors=5))]),
        "SVM-RBF": Pipeline(_impute(True) + [("clf", SVC(C=1.0, gamma="scale", probability=True,
                                                         random_state=seed))]),
        "CART (gini)": Pipeline(_impute(False) + [("clf", DecisionTreeClassifier(criterion="gini",
                                                                                 random_state=seed))]),
        "C4.5-like (entropy)": Pipeline(_impute(False) + [("clf", DecisionTreeClassifier(
            criterion="entropy", random_state=seed))]),
        "RandomForest": Pipeline(_impute(False) + [("clf", RandomForestClassifier(
            n_estimators=n_trees, random_state=seed, n_jobs=-1))]),
        "ExtraTrees": Pipeline(_impute(False) + [("clf", ExtraTreesClassifier(
            n_estimators=n_trees, random_state=seed, n_jobs=-1))]),
    }


def get_rater_models(seed=SEED, n_trees=300, rho_aug=0.10, n_copies=5, rho_nb=0.10, mode="all",
                     ordinal=None, levels=4):
    """Base models for the conformal experiments (notebook 03).
    RF / ExtraTrees / CatNB are the unmodified baselines; RF-aug and RC-NB are the modified models."""
    from .rater import RaterChannelNB, RaterNoiseAugmented
    rf = Pipeline(_impute(False) + [("clf", RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=-1))])
    et = Pipeline(_impute(False) + [("clf", ExtraTreesClassifier(n_estimators=n_trees, random_state=seed, n_jobs=-1))])
    return {
        "RF": rf,
        "ExtraTrees": et,
        "RF-aug": RaterNoiseAugmented(rf, rho=rho_aug, n_copies=n_copies, mode=mode, random_state=seed,
                                      ordinal=ordinal, levels=levels),
        "CatNB": RaterChannelNB(rho=0.0, mode=mode, ordinal=ordinal, levels=levels),
        "RC-NB": RaterChannelNB(rho=rho_nb, mode=mode, ordinal=ordinal, levels=levels),
    }
