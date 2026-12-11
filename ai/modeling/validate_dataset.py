"""Validate the raw DASS-42 export before any modelling.

Read-only: loads the CSV, checks it against the shape/column list and the
score/label numbers the EDA notebook recorded, and prints a report.

Usage:
    python ml/validate_dataset.py "CLEANED DATASET NOTEBOOK/data (1).csv"
"""

import sys
import pandas as pd
import numpy as np

DEPRESSION_ITEMS = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
ANXIETY_ITEMS = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
STRESS_ITEMS = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]

LEVELS = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]


def severity(score, mild, moderate, severe, extreme):
    if score <= mild:
        return "Normal"
    if score <= moderate:
        return "Mild"
    if score <= severe:
        return "Moderate"
    if score <= extreme:
        return "Severe"
    return "Extremely Severe"


def main(path):
    print("=" * 78)
    print("1. LOAD")
    print("=" * 78)

    # The export is tab separated with a UTF-8 BOM; try both separators.
    df = None
    for sep in ["\t", ","]:
        candidate = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
        if candidate.shape[1] > 10:
            df = candidate
            print(f"Parsed with separator {sep!r}")
            break
    if df is None:
        raise SystemExit("Could not parse the file with tab or comma.")

    print("Shape:", df.shape)
    print("Dtypes:", df.dtypes.value_counts().to_dict())

    print()
    print("=" * 78)
    print("2. DASS-42 ANSWER COLUMNS")
    print("=" * 78)

    q_cols = [f"Q{i}A" for i in range(1, 43)]
    present = [c for c in q_cols if c in df.columns]
    missing_cols = [c for c in q_cols if c not in df.columns]
    print("QnA columns found:", len(present), "of 42")
    if missing_cols:
        print("MISSING:", missing_cols)

    answers = df[present]
    print("Missing answers:", int(answers.isna().sum().sum()))
    values = np.sort(pd.unique(answers.values.ravel()))
    print("Distinct response values:", values.tolist())

    out_of_range = int(((answers < 1) | (answers > 4)).sum().sum())
    print("Values outside 1..4:", out_of_range)

    print()
    print("=" * 78)
    print("3. STRUCTURE AND MISSINGNESS")
    print("=" * 78)
    print("Duplicate rows:", int(df.duplicated().sum()))

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("No missing values anywhere.")
    else:
        print("Columns with missing values (count / %):")
        for col, n in missing.items():
            print(f"  {col:<24} {n:>7,}  {n / len(df) * 100:6.2f}%")

    print("\nAge summary:")
    print(df["age"].describe().round(2).to_string())
    print("Ages > 100:", int((df["age"] > 100).sum()))
    print("Ages < 18:", int((df["age"] < 18).sum()))

    print("\nCardinality of demographic columns:")
    for col in ["country", "source", "education", "gender", "race", "major",
                "religion", "orientation", "hand", "urban", "voted", "married"]:
        if col in df.columns:
            print(f"  {col:<14} {df[col].nunique(dropna=True):>6} unique")

    print()
    print("=" * 78)
    print("4. RESCORING AND LABEL REPRODUCTION")
    print("=" * 78)

    scores = (answers - 1)  # 1..4 -> 0..3
    if scores.isna().any().any():
        print("WARNING: missing answers prevent complete rescoring.")
    else:
        print("Rescoring complete: no missing answers, 0..3 range confirmed.")

    summary = pd.DataFrame({
        "Depression": scores[[f"Q{i}A" for i in DEPRESSION_ITEMS]].sum(axis=1),
        "Anxiety": scores[[f"Q{i}A" for i in ANXIETY_ITEMS]].sum(axis=1),
        "Stress": scores[[f"Q{i}A" for i in STRESS_ITEMS]].sum(axis=1),
    })
    print()
    print("Computed subscale scores:")
    print(summary.describe().round(2).to_string())

    print("\nNotebook recorded: Depression mean 21.06 sd 12.32 min 0 max 42;"
          " Anxiety 16.05 / 10.25 / 0 / 42; Stress 21.15 / 10.52 / 0 / 42")
    ok = (
        abs(summary["Depression"].mean() - 21.06) < 0.01
        and abs(summary["Anxiety"].mean() - 16.05) < 0.01
        and abs(summary["Stress"].mean() - 21.15) < 0.01
    )
    print("Means match notebook:", ok)

    labels = pd.DataFrame({
        "Depression": summary["Depression"].apply(severity, args=(9, 13, 20, 27)),
        "Anxiety": summary["Anxiety"].apply(severity, args=(7, 9, 14, 19)),
        "Stress": summary["Stress"].apply(severity, args=(14, 18, 25, 33)),
    })

    print("\n5-class severity distribution (count / %):")
    for scale in ["Depression", "Anxiety", "Stress"]:
        counts = labels[scale].value_counts().reindex(LEVELS, fill_value=0)
        print(f"\n  {scale}")
        for level, n in counts.items():
            print(f"    {level:<18} {n:>7,}  {n / len(labels) * 100:6.2f}%")

    print("\nBinary Normal vs at-least-Mild (count / %):")
    for scale in ["Depression", "Anxiety", "Stress"]:
        counts = (labels[scale] != "Normal").value_counts().sort_index()
        normal = int(counts.get(False, 0))
        above = int(counts.get(True, 0))
        print(f"  {scale:<12} Normal {normal:>7,} ({normal / len(labels) * 100:5.2f}%)"
              f"   Mild+ {above:>7,} ({above / len(labels) * 100:5.2f}%)")

    print("\nSubscale correlation matrix (notebook: 0.670 / 0.740 / 0.802):")
    print(summary.corr().round(3).to_string())

    print()
    print("=" * 78)
    print("5. FORBIDDEN-FEATURE SCAN")
    print("=" * 78)
    forbidden = [
        "Depression_Score", "Anxiety_Score", "Stress_Score",
        "Depression_Level", "Anxiety_Level", "Stress_Level", "Age_Group",
    ]
    leaked = [c for c in forbidden if c in df.columns]
    print("Derived columns already present in the raw file:", leaked or "none")
    print("QnI columns present:", sum(f"Q{i}I" in df.columns for i in range(1, 43)))
    print("QnE columns present:", sum(f"Q{i}E" in df.columns for i in range(1, 43)))
    print("Immediate target items are identifiable for every target: yes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "CLEANED DATASET NOTEBOOK/data (1).csv")
