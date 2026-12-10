"""Second dataset: Wisconsin Breast Cancer (Original), UCI id 15 (Wolberg & Mangasarian, 1990).

699 fine-needle aspirates, 9 cytological features scored by a cytologist on an integer 1-10 scale
(same kind of data as the Dermatology scores: human-assigned ordinal grades), class 2 = benign,
4 = malignant. `bare_nuclei` has 16 missing values ("?").

The scores are recoded 1-10 -> 0-9 so that the rater code (levels = 10) can be reused unchanged.
Note: this is NOT the WDBC dataset (569 cases, 30 continuous image features, Kaggle
"uciml/breast-cancer-wisconsin-data"), which has no human-rated features.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR

WBC_FEATURES = [
    "clump_thickness", "uniformity_cell_size", "uniformity_cell_shape", "marginal_adhesion",
    "single_epithelial_cell_size", "bare_nuclei", "bland_chromatin", "normal_nucleoli", "mitoses",
]
WBC_LEVELS = 10
WBC_CLASSES = ["benign", "malignant"]


def find_wbc_file(data_dir: Path = DATA_DIR) -> Path:
    if os.environ.get("WBC_DATA_FILE"):
        return Path(os.environ["WBC_DATA_FILE"])
    hits = sorted(Path(data_dir).rglob("breast-cancer-wisconsin.data"))
    if not hits:
        raise FileNotFoundError(
            f"breast-cancer-wisconsin.data not found under {data_dir}. Download 'Breast Cancer Wisconsin "
            "(Original)' from https://archive.ics.uci.edu/dataset/15 and unzip it into the dataset folder.")
    return hits[0]


def load_wbc(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else find_wbc_file()
    df = pd.read_csv(path, header=None, names=["sample_id"] + WBC_FEATURES + ["class"], na_values="?")
    assert len(df) == 699, f"expected 699 rows, got {len(df)}"
    assert set(df["class"].unique()) == {2, 4}, "class must be 2 (benign) or 4 (malignant)"
    v = df[WBC_FEATURES].stack()
    assert v.between(1, 10).all(), "scores must be in 1..10"
    df["row_id"] = np.arange(len(df))
    return df


def get_wbc_xy(df: pd.DataFrame):
    """X: the 9 scores recoded to 0..9 (float, NaN kept); y: 0 = benign, 1 = malignant."""
    X = (df[WBC_FEATURES] - 1).astype(float)
    y = (df["class"] == 4).astype(int).to_numpy()
    return X, y
