from pathlib import Path

import pytest

from features import RAW_FEATURES, TARGET
from prepare import load_raw, split
from train import build_model, choose_threshold

RAW_DATA = Path(__file__).parents[1] / "data" / "raw" / "ai4i2020.csv"


@pytest.fixture(scope="session")
def parts():
    return split(load_raw(RAW_DATA))


@pytest.fixture(scope="session")
def trained(parts):
    """The real training procedure, run once for all tests."""
    train, validation = parts["train"], parts["validation"]
    model = build_model().fit(train[RAW_FEATURES], train[TARGET])
    threshold = choose_threshold(validation[TARGET], model.predict_proba(validation[RAW_FEATURES])[:, 1])
    return model, threshold
