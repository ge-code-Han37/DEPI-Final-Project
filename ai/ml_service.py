"""Serve the trained DASS-42 models.

Loads a persisted pipeline + its feature schema from `ml/outputs/`, and predicts
a severity band for one target from the other two subscales' items plus
demographics.

Framing: these are questionnaire-based severity estimates. The estimator is
useful as a research/consistency component ("given 28 of 42 items, what band do
the models expect for the remaining subscale?"). It is not a screening
instrument: it needs the respondent to have answered DASS items already.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ai.modeling import config as ml_config

from backend import config as sano_config
from .scoring import score_dass42


class ModelNotFound(RuntimeError):
    pass


class SeverityEstimator:
    def __init__(self, variant=None, model=None, weighting=None, task=None,
                 regime="r2", country=True):
        self.variant = variant or sano_config.ML_VARIANT
        self.model = model or sano_config.ML_PREFERRED_MODEL
        self.weighting = weighting or sano_config.ML_WEIGHTING
        self.task = task or "t5"
        self.regime = regime
        self.country = country
        self._cache = {}

    def experiment_id(self, target):
        return ml_config.experiment_id(
            self.variant, target, self.task, self.regime,
            self.model, self.country, self.weighting,
        )

    def _load(self, target):
        if target in self._cache:
            return self._cache[target]

        exp_id = self.experiment_id(target)
        model_path = sano_config.ML_OUTPUT_DIR / "models" / f"{exp_id}.joblib"
        schema_path = sano_config.ML_OUTPUT_DIR / "schema" / f"{exp_id}.json"
        if not model_path.exists():
            raise ModelNotFound(
                f"No trained model at {model_path}. Train the grid first: "
                f"'python -m ai.modeling.train' (or a different variant/model)."
            )
        pipeline = joblib.load(model_path)
        schema = json.loads(schema_path.read_text(encoding="utf-8")) if \
            schema_path.exists() else {"features": None}
        self._cache[target] = (pipeline, schema)
        return pipeline, schema

    def available(self):
        return sorted(
            t for t in ml_config.TARGETS
            if (sano_config.ML_OUTPUT_DIR / "models"
                / f"{self.experiment_id(t)}.joblib").exists()
        )

    # ------------------------------------------------------------------ predict
    def estimate(self, responses, target, demographics=None):
        """Band + class probabilities for one target."""
        pipeline, schema = self._load(target)
        features = schema.get("features") or list(
            pipeline.named_steps["prep"].feature_names_in_
        )

        answers = {int(k): int(v) for k, v in
                   (responses.items() if isinstance(responses, dict)
                    else enumerate(responses, start=1))}

        row = {}
        for col in features:
            if col.startswith("Q") and col.endswith("A") and col[1:-1].isdigit():
                row[col] = answers.get(int(col[1:-1]), np.nan)
            elif demographics and col in demographics:
                row[col] = demographics[col]
            else:
                row[col] = np.nan  # imputed inside the pipeline

        frame = pd.DataFrame([row], columns=features)
        proba = pipeline.predict_proba(frame)[0]
        classes = list(pipeline.classes_)
        best = int(np.argmax(proba))

        return {
            "target": target,
            "label": classes[best],
            "confidence": float(proba[best]),
            "probabilities": {c: float(p) for c, p in zip(classes, proba)},
            "experiment_id": self.experiment_id(target),
            "basis": "estimated from the other two DASS-42 subscales' items",
            "is_diagnosis": False,
        }

    def estimate_all(self, responses):
        return [self.estimate(responses, t) for t in self.available()]


def assess(responses, demographics=None, estimator=None):
    """Direct DASS-42 scoring plus model estimates, kept clearly separate."""
    estimator = estimator or SeverityEstimator()
    direct = score_dass42(responses)
    try:
        estimates = estimator.estimate_all(responses)
        note = None
    except ModelNotFound as exc:
        estimates, note = [], str(exc)
    return {
        "direct_scores": direct,
        "model_estimates": estimates,
        "estimate_note": note,
        "disclaimer": sano_config.DISCLAIMER_EN,
    }
