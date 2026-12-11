"""Run the DASS-42 experiment matrix: fit, evaluate, persist.

Design
------
* One stratified 64/16/20 split per (variant, target), split on the 5-class
  label and stored as row indices. Every configuration of that target is
  trained and scored on exactly the same rows, and the binary task reuses the
  same split because it is a coarsening of the 5-class label.
* No hyperparameter search: the grid is the experiment. LR max_iter=1000,
  HGB sklearn defaults with early_stopping=False for determinism.
* Primary analysis = adults (18+). The full sample is a sensitivity run over a
  selected subset of configurations.

Usage
-----
    python -m ml.train                    # adults: 96 experiments
    python -m ml.train --sensitivity      # full sample: 12 selected configs
"""

import argparse
import json
import os
import time
import traceback

# On Windows the OpenMP thread pool costs far more than it buys for tables this
# small: one HGB fit drops from 262 s (12 threads) to ~3 s (1 thread). Must be
# set before sklearn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from . import config, data, features


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def get_split(df, variant, target, task):
    """Load the persisted split for (variant, target), creating it if needed."""
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SPLITS_DIR / f"{variant}_{target.lower()}_split.json"

    if path.exists():
        idx = json.loads(path.read_text(encoding="utf-8"))
        # Validate against the current frame so a stale split cannot be reused.
        valid = set(df["row_id"])
        test_ids = idx.get("row_ids", {}).get("test", idx.get("test", []))
        if test_ids and set(test_ids) <= valid:
            return idx
        log(f"  ! stale split at {path.name}; regenerating")

    y5 = data.target_labels(df, target, "t5")
    train_val, test = train_test_split(
        np.arange(len(df)), test_size=0.20, stratify=y5,
        random_state=config.RANDOM_STATE,
    )
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=y5[train_val],
        random_state=config.RANDOM_STATE,
    )

    idx = {
        "variant": variant,
        "target": target,
        "stratified_on": f"{target}_Level (5-class)",
        "random_state": config.RANDOM_STATE,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "row_ids": {"train": df["row_id"].iloc[train].tolist(),
                    "val": df["row_id"].iloc[val].tolist(),
                    "test": df["row_id"].iloc[test].tolist()},
    }
    path.write_text(json.dumps(idx), encoding="utf-8")
    return idx


def positions(df, split):
    """Map stored row_ids back to positions in this frame."""
    lookup = pd.Series(np.arange(len(df)), index=df["row_id"].to_numpy())
    return {k: lookup.loc[v].to_numpy() for k, v in split["row_ids"].items()}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(pipe, X, y, task):
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)
    classes = list(pipe.classes_)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )

    if task == "t2":
        y_bin = (np.asarray(y) == "At-least-Mild").astype(int)
        pos = classes.index("At-least-Mild")
        auc = roc_auc_score(y_bin, proba[:, pos])
    else:
        auc = roc_auc_score(
            y, proba, multi_class="ovr", average="macro", labels=classes
        )

    report = classification_report(
        y, pred, labels=classes, output_dict=True, zero_division=0
    )

    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "roc_auc": auc,
        "per_class": {
            c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")}
            for c in classes
            if c in report
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
        "classes": classes,
        "n": int(len(y)),
    }


def save_confusion_png(matrix, classes, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, matrix[i][j], ha="center", va="center", fontsize=8,
                    color="white" if matrix[i][j] > np.max(matrix) / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------


def run_one(df, pos, variant, target, task, regime, model_key, country, weighting):
    exp_id = config.experiment_id(
        variant, target, task, regime, model_key, country, weighting
    )

    feat_cols = config.feature_columns(target, regime, country)
    config.assert_no_leakage(target, feat_cols)
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        raise KeyError(f"{exp_id}: columns absent from the export: {missing}")

    cat_cols = config.categorical_columns(country)
    num_cols = [c for c in feat_cols if c not in cat_cols]

    y = data.target_labels(df, target, task)
    X = df[feat_cols]

    tr, va, te = pos["train"], pos["val"], pos["test"]
    pipe = features.set_class_weight(
        features.build_pipeline(model_key, num_cols, cat_cols), weighting
    )

    t0 = time.perf_counter()
    pipe.fit(X.iloc[tr], y[tr])
    fit_seconds = time.perf_counter() - t0

    val_m = evaluate(pipe, X.iloc[va], y[va], task)
    test_m = evaluate(pipe, X.iloc[te], y[te], task)

    record = {
        "experiment_id": exp_id,
        "variant": variant,
        "target": target,
        "task": task,
        "regime": regime,
        "model": model_key,
        "country": "on" if country else "off",
        "weighting": weighting,
        "n_features": len(feat_cols),
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "fit_seconds": round(fit_seconds, 3),
        **{f"test_{k}": v for k, v in test_m.items()
           if isinstance(v, (int, float))},
        **{f"val_{k}": v for k, v in val_m.items()
           if isinstance(v, (int, float))},
    }

    # ---- persist -----------------------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.MODELS_DIR / f"{exp_id}.joblib")

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / f"{exp_id}.json").write_text(
        json.dumps({**record, "validation": val_m, "test": test_m}, indent=2),
        encoding="utf-8",
    )

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / f"{exp_id}.txt").write_text(
        "SANO / DASS-42 experiment report\n"
        f"experiment_id : {exp_id}\n"
        f"variant       : {variant}\n"
        f"target        : {target}\n"
        f"task          : {task} ({config.TASKS[task]})\n"
        f"regime        : {regime} ({config.REGIMES[regime]})\n"
        f"model         : {config.MODEL_NAMES[model_key]}\n"
        f"country       : {record['country']}\n"
        f"weighting     : {weighting}\n"
        f"n_features    : {len(feat_cols)}\n"
        f"features      : {feat_cols}\n\n"
        f"Held-out test set (n={len(te)})\n"
        + classification_report(
            y[te], pipe.predict(X.iloc[te]),
            labels=pipe.classes_, zero_division=0,
        )
        + f"\nMacro OvR ROC-AUC: {test_m['roc_auc']:.4f}\n"
        f"Accuracy: {test_m['accuracy']:.4f}   "
        f"Balanced accuracy: {test_m['balanced_accuracy']:.4f}\n"
        f"Macro F1: {test_m['f1_macro']:.4f}   "
        f"Weighted F1: {test_m['f1_weighted']:.4f}\n\n"
        "Intended use: questionnaire-based severity estimation. "
        "Not a diagnostic tool.\n",
        encoding="utf-8",
    )

    config.CM_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        test_m["confusion_matrix"], index=test_m["classes"], columns=test_m["classes"]
    ).to_csv(config.CM_DIR / f"{exp_id}.csv")
    save_confusion_png(
        np.asarray(test_m["confusion_matrix"]), test_m["classes"],
        f"{target} / {task} / {regime} / {model_key}",
        config.CM_DIR / f"{exp_id}.png",
    )

    config.SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    prep = pipe.named_steps["prep"]
    codebook = {}
    if model_key == "hgb":
        enc = prep.named_transformers_["cat"]
        codebook = {
            col: {str(c): int(i + 1) for i, c in enumerate(cats)}
            for col, cats in enc.categories_.items()
        }
    (config.SCHEMA_DIR / f"{exp_id}.json").write_text(
        json.dumps(
            {
                "experiment_id": exp_id,
                "features": feat_cols,
                "numeric_features": num_cols,
                "categorical_features": cat_cols,
                "category_codebook": codebook,
                "label_mapping": {
                    "task": task,
                    "description": config.TASKS[task],
                    "classes": list(pipe.classes_),
                    "dass42_cutoffs": (
                        dict(zip(
                            config.LEVELS,
                            [f"<= {config.CUTOFFS[target][0]}",
                             f"{config.CUTOFFS[target][0]+1}-{config.CUTOFFS[target][1]}",
                             f"{config.CUTOFFS[target][1]+1}-{config.CUTOFFS[target][2]}",
                             f"{config.CUTOFFS[target][2]+1}-{config.CUTOFFS[target][3]}",
                             f">= {config.CUTOFFS[target][3]+1}"],
                        ))
                        if task == "t5" else
                        {"Normal": f"<= {config.CUTOFFS[target][0]}",
                         "At-least-Mild": f">= {config.CUTOFFS[target][0]+1}"}
                    ),
                    "target_score_column": f"{target}_Score",
                },
                "excluded_by_design": sorted(
                    c for c in config.BLACKLIST
                    if c.endswith(("_A", "_I", "_E", "_Score", "_Level", "_Raw"))
                    or c in {"introelapse", "testelapse", "surveyelapse",
                             "screensize", "uniquenetworklocation", "major",
                             "Age_Group"}
                ),
                "study_variant": variant,
                "intended_use": "questionnaire-based severity estimation",
                "not_a_diagnostic_tool": True,
                "limitations": [
                    "Ordinal self-report bands; no clinical interview or adjudication.",
                    "R2 predictors are the other two DASS subscales' items, so the "
                    "model requires the respondent to have already completed DASS-42.",
                    "Subscale scores correlate r=0.67-0.80, so part of R2's skill is "
                    "cross-subscale coherence rather than independent evidence.",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return record


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------


def matrix_adults():
    for target in config.TARGETS:
        for task in config.TASKS:
            for regime in config.REGIMES:
                for model_key in config.MODELS:
                    for country in (True, False):
                        for weighting in config.WEIGHTINGS:
                            yield (target, task, regime, model_key, country, weighting)


def matrix_sensitivity():
    """Selected configurations only: main regime, both models, country on."""
    for target in config.TARGETS:
        for task in config.TASKS:
            for model_key in config.MODELS:
                yield (target, task, "r2", model_key, True, "balanced")


def baselines(df, variant, pos, target, task):
    """Majority-class reference for scale-awareness."""
    y = data.target_labels(df, target, task)
    te = pos["test"]
    majority = pd.Series(y[te]).mode().iloc[0]
    pred = np.full(len(te), majority)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y[te], pred, average="macro", zero_division=0
    )
    return {
        "variant": variant, "target": target, "task": task,
        "predicts": majority,
        "test_accuracy": accuracy_score(y[te], pred),
        "test_balanced_accuracy": balanced_accuracy_score(y[te], pred),
        "test_precision_macro": p_macro,
        "test_recall_macro": r_macro,
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_score(y[te], pred, average="weighted", zero_division=0),
        "chance_macro_f1": 1.0 / pd.Series(y[te]).nunique(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=config.PRIMARY_VARIANT,
                    choices=["adults", "full"])
    ap.add_argument("--sensitivity", action="store_true",
                    help="full sample, selected configurations")
    ap.add_argument("--smoke", type=int, default=0,
                    help="run only the first N experiments (timing check)")
    ap.add_argument("--out", default=None, help="metrics CSV name")
    args = ap.parse_args()

    variant = config.SENSITIVITY_VARIANT if args.sensitivity else args.variant
    log(f"== variant={variant} ==")
    df = data.prepare(variant=variant)
    log(f"rows={len(df)}  age range=[{df['age'].min()}, {df['age'].max()}]  "
        f"age missing={int(df['age'].isna().sum())}")

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    for target in config.TARGETS:
        counts = df[f"{target}_Level"].value_counts().reindex(
            config.LEVELS, fill_value=0)
        log(f"{target:<11} " + "  ".join(f"{k}={v}" for k, v in counts.items()))

    jobs = list(matrix_sensitivity() if args.sensitivity else matrix_adults())
    if args.smoke:
        jobs = jobs[: args.smoke]
    log(f"experiments: {len(jobs)}")

    split_positions = {}
    rows, base_rows, failures = [], [], []
    t_start = time.perf_counter()

    for n, (target, task, regime, model_key, country, weighting) in enumerate(jobs, 1):
        if target not in split_positions:
            split = get_split(df, variant, target, task)
            split_positions[target] = positions(df, split)
            log(f"split {variant}/{target}: {split['sizes']}")
        pos = split_positions[target]
        try:
            rec = run_one(df, pos, variant, target, task, regime,
                          model_key, country, weighting)
            rows.append(rec)
            log(
                f"[{n:>3}/{len(jobs)}] {rec['experiment_id']:<62} "
                f"acc={rec['test_accuracy']:.4f} f1m={rec['test_f1_macro']:.4f} "
                f"auc={rec['test_roc_auc']:.4f} ({rec['fit_seconds']}s)"
            )
        except Exception:
            failures.append(
                (target, task, regime, model_key, country, weighting,
                 traceback.format_exc())
            )
            log(f"[{n:>3}/{len(jobs)}] FAILED {target}/{task}/{regime}/{model_key}"
                f"/{country}/{weighting}")
            log(traceback.format_exc())

    # baselines once per (target, task)
    for target in config.TARGETS:
        if target not in split_positions:
            continue
        for task in config.TASKS:
            base_rows.append(
                baselines(df, variant, split_positions[target], target, task)
            )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_name = args.out or f"metrics_{variant}"
    if rows:
        pd.DataFrame(rows).to_csv(
            config.METRICS_DIR / f"{out_name}.csv", index=False)
        log(f"wrote {out_name}.csv ({len(rows)} rows)")
    if base_rows:
        pd.DataFrame(base_rows).to_csv(
            config.METRICS_DIR / f"baselines_{variant}.csv", index=False)

    log(f"done in {time.perf_counter() - t_start:.1f}s; "
        f"failures={len(failures)}")
    if failures:
        (config.METRICS_DIR / f"failures_{variant}_{stamp}.json").write_text(
            json.dumps(
                [{"config": list(f[:6]), "error": f[6]} for f in failures], indent=2
            ),
            encoding="utf-8",
        )
        raise SystemExit(1)


def positions_for(df, split):
    return positions(df, split)


if __name__ == "__main__":
    main()
