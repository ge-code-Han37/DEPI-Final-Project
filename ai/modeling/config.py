"""Single source of truth for the SANO DASS-42 modelling study.

Everything that defines the study lives here: paths, the DASS-42 item sets,
the severity cutoffs, the feature lists per regime, the leakage blacklist and
the experiment matrix axis definitions.

Reference for item sets and cutoffs:
Lovibond & Lovibond (1995), Manual for the Depression Anxiety Stress Scales.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "ai" / "notebooks" / "CLEANED DATASET NOTEBOOK" / "data (1).csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

SPLITS_DIR = OUTPUT_DIR / "splits"
MODELS_DIR = OUTPUT_DIR / "models"
SCHEMA_DIR = OUTPUT_DIR / "schema"
METRICS_DIR = OUTPUT_DIR / "metrics"
REPORTS_DIR = OUTPUT_DIR / "reports"
CM_DIR = OUTPUT_DIR / "confusion_matrices"
DOCS_DIR = OUTPUT_DIR / "docs"

# ---------------------------------------------------------------------------
# DASS-42 definition
# ---------------------------------------------------------------------------

TARGETS = ["Depression", "Anxiety", "Stress"]

ITEMS = {
    "Depression": [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42],
    "Anxiety": [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41],
    "Stress": [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39],
}

# (mild, moderate, severe, extremely severe) upper bounds, inclusive.
CUTOFFS = {
    "Depression": (9, 13, 20, 27),
    "Anxiety": (7, 9, 14, 19),
    "Stress": (14, 18, 25, 33),
}

LEVELS = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]

# ---------------------------------------------------------------------------
# Study decisions (documented in docs/model_card.md)
# ---------------------------------------------------------------------------

ADULT_MIN_AGE = 18
MAX_PLAUSIBLE_AGE = 100
RANDOM_STATE = 42

# D2: primary experiments use adults only; the full sample is a sensitivity run.
PRIMARY_VARIANT = "adults"
SENSITIVITY_VARIANT = "full"

# D1: `major` is dropped (28.7% missing, 5,308 free-text values).
DROPPED_FEATURES = {
    "major": "28.72% missing; 5,308 distinct free-text values. Mode-imputation "
             "invented a modal category and produced an unstable dummy block.",
}

DEMOGRAPHIC_NUMERIC = ["age", "familysize"]

DEMOGRAPHIC_CATEGORICAL = [
    "country",
    "source",
    "education",
    "urban",
    "gender",
    "engnat",
    "hand",
    "religion",
    "orientation",
    "race",
    "voted",
    "married",
]

# Columns that must never enter X, with the reason. Asserted in train.py.
BLACKLIST = {
    # Derived target columns (created by data.py)
    "Depression_Score": "derived from the Depression items",
    "Anxiety_Score": "derived from the Anxiety items",
    "Stress_Score": "derived from the Stress items",
    "Depression_Level": "the Depression target itself",
    "Anxiety_Level": "the Anxiety target itself",
    "Stress_Level": "the Stress target itself",
    "Depression_Raw": "derived from the Depression items",
    "Anxiety_Raw": "derived from the Anxiety items",
    "Stress_Raw": "derived from the Stress items",
    "Age_Group": "derived from age",
    # Questionnaire presentation-order / response-time columns
    **{f"Q{i}I": "questionnaire presentation order (metadata)" for i in range(1, 43)},
    **{f"Q{i}E": "per-item response latency (metadata)" for i in range(1, 43)},
    "introelapse": "survey timing metadata",
    "testelapse": "survey timing metadata",
    "surveyelapse": "survey timing metadata",
    # Attention / personality instruments and device metadata
    **{f"TIPI{i}": "personality instrument, not a DASS construct" for i in range(1, 11)},
    **{f"VCL{i}": "vocabulary/attention check item" for i in range(1, 17)},
    "screensize": "device metadata",
    "uniquenetworklocation": "device metadata",
    "major": "dropped by decision D1 (see DROPPED_FEATURES)",
}

TASKS = {
    "t5": "5-class DASS severity band",
    "t2": "binary: Normal vs at-least-Mild",
}

REGIMES = {
    "r1": "demographic-only baseline",
    "r2": "held-out DASS items + demographics (main)",
}

MODELS = ["lr", "hgb"]
MODEL_NAMES = {
    "lr": "LogisticRegression",
    "hgb": "HistGradientBoostingClassifier",
}
COUNTRY_SETTINGS = ["country_on", "country_off"]
WEIGHTINGS = ["balanced", "unweighted"]


def held_out_items(target):
    """The 28 DASS items that belong to the two *other* subscales."""
    return [i for t in TARGETS if t != target for i in ITEMS[t]]


def feature_columns(target, regime, country):
    """Ordered feature list for one (target, regime, country) combination."""
    nums = list(DEMOGRAPHIC_NUMERIC)
    cats = [c for c in DEMOGRAPHIC_CATEGORICAL if country or c != "country"]
    cols = nums + cats
    if regime == "r2":
        cols = cols + [f"Q{i}A" for i in held_out_items(target)]
    return cols


def categorical_columns(country):
    return [c for c in DEMOGRAPHIC_CATEGORICAL if country or c != "country"]


def experiment_id(variant, target, task, regime, model, country, weighting):
    return "__".join(
        [
            variant,
            target.lower(),
            task,
            regime,
            model,
            "country_on" if country else "country_off",
            weighting,
        ]
    )


def assert_no_leakage(target, features):
    """Hard guard: no blacklisted column, and no item that scores the target."""
    bad = [c for c in features if c in BLACKLIST]
    own = [f"Q{i}A" for i in ITEMS[target]]
    bad += [c for c in features if c in own]
    if bad:
        raise AssertionError(
            f"Leakage guard tripped for {target}: {sorted(set(bad))}"
        )
