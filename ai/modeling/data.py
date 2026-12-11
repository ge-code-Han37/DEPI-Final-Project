"""Loading, cleaning, scoring and label construction for the DASS-42 export.

The scoring logic reproduces `Depression_Anxiety_Stress_Classification_Modeling.ipynb`
exactly (verified by ml/validate_dataset.py: means 21.06 / 16.05 / 21.15).
"""

import numpy as np
import pandas as pd

from . import config


def load_raw(path=None):
    """Read the tab-separated, BOM-prefixed Open Psychometrics export."""
    path = path or config.DATA_PATH
    df = pd.read_csv(path, sep="\t", encoding="utf-8-sig", low_memory=False)
    if df.shape[1] < 100:
        raise ValueError(
            f"Expected the wide DASS-42 export (172 columns), got {df.shape}. "
            "Check the separator or that the correct file was supplied."
        )
    return df


def clean(df):
    """Minimal cleaning. Keeps the row index, which the shared splits rely on."""
    df = df.copy()

    # Implausible ages (1998, 1996, ...) become missing *before* imputation so
    # they cannot be median-filled into a plausible value and cannot pass the
    # >= 18 adult filter.
    df.loc[df["age"] > config.MAX_PLAUSIBLE_AGE, "age"] = np.nan
    df.loc[df["age"] < 13, "age"] = np.nan

    return df


def _answers(df):
    """Return the 42 answers rescaled 1..4 -> 0..3 (as the manual requires)."""
    cols = [f"Q{i}A" for i in range(1, 43)]
    return df[cols] - 1


def add_scores_and_levels(df):
    """Attach raw subscale scores (0..42) and the 5-band severity label."""
    df = df.copy()
    answers = _answers(df)

    for target in config.TARGETS:
        item_cols = [f"Q{i}A" for i in config.ITEMS[target]]
        score = answers[item_cols].sum(axis=1).astype("int64")
        df[f"{target}_Score"] = score

        mild, moderate, severe, extreme = config.CUTOFFS[target]
        df[f"{target}_Level"] = pd.cut(
            score,
            bins=[-1, mild, moderate, severe, extreme, 42],
            labels=config.LEVELS,
            ordered=True,
        ).astype(str)

    return df


def prepare(path=None, variant=config.PRIMARY_VARIANT):
    """Full preparation for one study variant.

    Parameters
    ----------
    variant : "adults" | "full"
        "adults"  -> respondents with age >= 18 (primary analysis, decision D2)
        "full"    -> every respondent with a valid score (sensitivity analysis)
    """
    df = add_scores_and_levels(clean(load_raw(path)))

    if variant == "adults":
        df = df[df["age"] >= config.ADULT_MIN_AGE]
    elif variant != "full":
        raise ValueError(f"Unknown variant {variant!r}")

    df = df.reset_index(drop=False).rename(columns={"index": "row_id"})
    return df


def target_labels(df, target, task):
    """y for one target and label task, always ordered by config.LEVELS."""
    if task == "t5":
        return df[f"{target}_Level"].to_numpy()
    if task == "t2":
        return np.where(df[f"{target}_Level"] == "Normal", "Normal", "At-least-Mild")
    raise ValueError(f"Unknown task {task!r}")


def describe_variant(df, name):
    """Compact provenance record written next to the metrics."""
    return {
        "variant": name,
        "rows": int(len(df)),
        "adult_min_age": config.ADULT_MIN_AGE if name == "adults" else None,
        "age_missing": int(df["age"].isna().sum()),
        "age_min": float(df["age"].min()),
        "age_max": float(df["age"].max()),
        "labels": {
            target: df[f"{target}_Level"].value_counts()
            .reindex(config.LEVELS, fill_value=0)
            .to_dict()
            for target in config.TARGETS
        },
    }
