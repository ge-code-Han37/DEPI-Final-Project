"""SANO AI components: assistant pipeline, RAG, and DASS-42 models."""

import sys as _sys

# Backward-compatible aliases for pickled artefacts that still reference the
# old ``ml`` package (now ``ai.modeling``). Keeps trained models loadable
# without retraining.
from . import modeling as _modeling
import ai.modeling.config
import ai.modeling.data
import ai.modeling.features
import ai.modeling.train
import ai.modeling.analyze
import ai.modeling.validate_dataset
_sys.modules.setdefault("ml", _modeling)
_sys.modules.setdefault("ml.config", _modeling.config)
_sys.modules.setdefault("ml.data", _modeling.data)
_sys.modules.setdefault("ml.features", _modeling.features)
_sys.modules.setdefault("ml.train", _modeling.train)
_sys.modules.setdefault("ml.analyze", _modeling.analyze)
_sys.modules.setdefault("ml.validate_dataset", _modeling.validate_dataset)
