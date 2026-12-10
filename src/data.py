"""Loading and validating the Dermatology dataset (Kaggle CSV or UCI .data file)."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AGE, ALL_FEATURES, COLUMNS, DATA_DIR, ORDINAL, SCORED, TARGET

_ALIASES = {  # UCI-style long names -> canonical (Kaggle) names
    "eosinophils_in_the_infiltrate": "eosinophils_infiltrate",
    "polymorphonuclear_leukocyte_infiltrate": "pnl_infiltrate",
    "fibrosis_of_the_papillary_dermis": "fibrosis_papillary_dermis",
    "clubbing_of_the_rete_ridges": "clubbing_rete_ridges",
    "elongation_of_the_rete_ridges": "elongation_rete_ridges",
    "thinning_of_the_suprapapillary_epidermis": "thinning_suprapapillary_epidermis",
    "munro_microabscess": "munro_microabcess",
    "disappearance_of_the_granular_layer": "disappearance_granular_layer",
    "vacuolisation_and_damage_of_basal_layer": "vacuolisation_damage_basal_layer",
    "saw_tooth_appearance_of_retes": "saw_tooth_appearance_retes",
    "inflammatory_monoluclear_inflitrate": "inflammatory_mononuclear_infiltrate",
    "target": TARGET, "label": TARGET, "disease": TARGET,
}


def _norm(name: str) -> str:
    n = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return _ALIASES.get(n, n)


def find_data_file(data_dir: Path = DATA_DIR) -> Path:
    """Return the first .csv/.data/.txt file found in data/ (raises a clear error otherwise)."""
    import os
    if os.environ.get("DERM_DATA_FILE"):             # optional override, e.g. for testing
        return Path(os.environ["DERM_DATA_FILE"])
    data_dir = Path(data_dir)
    files = sorted(p for p in data_dir.glob("*") if p.suffix.lower() in {".csv", ".data", ".txt"})
    if not files:
        raise FileNotFoundError(
            f"No dataset found in {data_dir}. Download the Kaggle dataset "
            "'olcaybolat1/dermatology-dataset-classification' and put dermatology_database_1.csv in this folder."
        )
    return files[0]


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the file, give columns canonical names, turn '?' and age 0 into NaN.

    The returned frame keeps the original row order (the file is grouped by class,
    which matters for the row-order analysis in the EDA) and adds `row_id` (0-based file row).
    """
    path = Path(path) if path else find_data_file()
    probe = pd.read_csv(path, header=None, nrows=1, sep=None, engine="python")
    has_header = not pd.to_numeric(probe.iloc[0], errors="coerce").notna().all()
    df = pd.read_csv(path, header=0 if has_header else None, na_values=["?", " ?", ""],
                     sep=None, engine="python")
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {df.shape[1]} in {path.name}")

    if has_header:
        mapped = [_norm(c) for c in df.columns]
        if set(mapped) == set(COLUMNS):
            df.columns = mapped
            df = df[COLUMNS]
        else:
            missing = sorted(set(COLUMNS) - set(mapped))
            warnings.warn(f"Header names not recognised ({missing[:3]}...); using UCI column order.")
            df.columns = COLUMNS
    else:
        df.columns = COLUMNS

    df = df.apply(pd.to_numeric, errors="coerce")
    df["age_raw_zero"] = df[AGE].eq(0)
    df.loc[df[AGE].eq(0), AGE] = np.nan          # age 0 is not a plausible patient age
    df[TARGET] = df[TARGET].astype(int)
    df.insert(0, "row_id", np.arange(len(df)))
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the file is not the expected dataset."""
    problems = []
    if len(df) != 366:
        problems.append(f"expected 366 rows, got {len(df)}")
    bad_ord = [c for c in ORDINAL if not df[c].dropna().isin([0, 1, 2, 3]).all()]
    if bad_ord:
        problems.append(f"values outside 0-3 in {bad_ord}")
    if not df["family_history"].isin([0, 1]).all():
        problems.append("family_history is not 0/1")
    if df[SCORED].isna().any().any():
        problems.append("missing values in clinician-scored features")
    if not set(df[TARGET].unique()) <= {1, 2, 3, 4, 5, 6}:
        problems.append("class labels are not 1..6")
    if problems:
        raise ValueError("Dataset check failed: " + "; ".join(problems))


def get_xy(df: pd.DataFrame, drop_age: bool = False):
    """Feature matrix (age may contain NaN; impute inside the CV pipeline) and 0-based labels."""
    feats = [f for f in ALL_FEATURES if not (drop_age and f == AGE)]
    X = df[feats].astype(float)
    y = df[TARGET].to_numpy() - 1               # 0..5 for scikit-learn
    return X, y
