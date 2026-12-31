"""SageMaker serving code. train.py packs this file and features.py inside the model archive."""

import json
import math
from pathlib import Path

import joblib
import pandas as pd

from features import PRODUCT_TYPES, RAW_FEATURES

JSON = "application/json"


def model_fn(model_dir):
    folder = Path(model_dir)
    metadata = json.loads((folder / "metadata.json").read_text())
    return {"model": joblib.load(folder / "model.joblib"), "threshold": metadata["threshold"]}


def input_fn(body, content_type):
    """Accept one JSON object holding exactly the six raw readings."""
    if content_type.split(";")[0].strip().lower() != JSON:
        raise ValueError(f"Unsupported content type: {content_type}")
    reading = json.loads(body)
    if not isinstance(reading, dict) or set(reading) != set(RAW_FEATURES):
        raise ValueError(f"The request must contain exactly these fields: {RAW_FEATURES}")
    if reading["type"] not in PRODUCT_TYPES:
        raise ValueError(f"type must be one of {PRODUCT_TYPES}")
    for name in RAW_FEATURES[1:]:
        value = reading[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number")
    return pd.DataFrame([reading], columns=RAW_FEATURES)


def predict_fn(frame, loaded):
    probability = float(loaded["model"].predict_proba(frame)[0, 1])
    return {
        "failure_probability": probability,
        "at_risk": probability >= loaded["threshold"],
        "threshold": loaded["threshold"],
    }


def output_fn(prediction, accept):
    return json.dumps(prediction), JSON
