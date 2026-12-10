"""Project-wide constants: paths, random seed, feature groups and class names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

SEED = 42

# Canonical feature order of the UCI Dermatology dataset (same order as the Kaggle copy).
CLINICAL = [
    "erythema", "scaling", "definite_borders", "itching", "koebner_phenomenon",
    "polygonal_papules", "follicular_papules", "oral_mucosal_involvement",
    "knee_and_elbow_involvement", "scalp_involvement", "family_history",
]
HISTO = [  # names as in the Kaggle CSV (dermatology_database_1.csv), lower-cased
    "melanin_incontinence", "eosinophils_infiltrate", "pnl_infiltrate",
    "fibrosis_papillary_dermis", "exocytosis", "acanthosis", "hyperkeratosis",
    "parakeratosis", "clubbing_rete_ridges", "elongation_rete_ridges",
    "thinning_suprapapillary_epidermis", "spongiform_pustule", "munro_microabcess",
    "focal_hypergranulosis", "disappearance_granular_layer",
    "vacuolisation_damage_basal_layer", "spongiosis", "saw_tooth_appearance_retes",
    "follicular_horn_plug", "perifollicular_parakeratosis",
    "inflammatory_mononuclear_infiltrate", "band_like_infiltrate",
]
AGE = "age"
TARGET = "class"
SCORED = CLINICAL + HISTO                     # 33 clinician-assigned features
ORDINAL = [f for f in SCORED if f != "family_history"]   # 32 features on a 0-3 scale
ALL_FEATURES = CLINICAL + HISTO + [AGE]       # 34 model inputs
COLUMNS = ALL_FEATURES + [TARGET]

CLASS_CODES = [1, 2, 3, 4, 5, 6]
CLASS_SHORT = ["PSO", "SEB", "LP", "PR", "CD", "PRP"]
CLASS_LONG = [
    "Psoriasis", "Seborrheic dermatitis", "Lichen planus",
    "Pityriasis rosea", "Chronic dermatitis", "Pityriasis rubra pilaris",
]
CODE_TO_SHORT = dict(zip(CLASS_CODES, CLASS_SHORT))

for _d in (FIG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
