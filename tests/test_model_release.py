"""Required failure test: a poor model is rejected by the same code the pipeline runs."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyClassifier

from evaluate import evaluate
from features import EXCLUDED, RAW_FEATURES, TARGET
from gate import load_minimums

SRC = Path(__file__).parents[1] / "src"


@pytest.fixture(scope="module")
def never_predicts_failure(parts):
    return DummyClassifier(strategy="most_frequent").fit(parts["train"][RAW_FEATURES], parts["train"][TARGET])


def test_trained_model_passes(trained, parts):
    model, threshold = trained
    report = evaluate(model, threshold, parts["test"], load_minimums())
    assert report["gate"]["passed"], report["gate"]["failures"]


def test_accurate_but_useless_model_is_rejected(never_predicts_failure, parts):
    report = evaluate(never_predicts_failure, 0.5, parts["test"], load_minimums())
    assert report["report_only"]["accuracy"] > 0.95
    assert report["metrics"]["recall"] == 0
    assert not report["gate"]["passed"]


def test_rejected_model_stops_the_command(never_predicts_failure, parts, tmp_path):
    joblib.dump(never_predicts_failure, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"threshold": 0.5}))
    parts["test"].to_csv(tmp_path / "test.csv", index=False)
    command = [sys.executable, str(SRC / "evaluate.py"), "--model-dir", tmp_path, "--test", tmp_path]
    run = subprocess.run([*command, "--output-dir", tmp_path, "--fail-on-gate"], capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    report = json.loads((tmp_path / "evaluation.json").read_text())
    assert report["gate"]["passed"] is False
    assert any("recall" in reason for reason in report["gate"]["failures"])


def test_split_is_stratified_and_has_no_overlap(parts):
    assert [len(parts[name]) for name in ("train", "validation", "test")] == [6000, 2000, 2000]
    indexes = [set(part.index) for part in parts.values()]
    assert len(set.union(*indexes)) == 10000
    for part in parts.values():
        assert part[TARGET].mean() == pytest.approx(0.0339, abs=0.001)


def test_leaking_columns_are_not_inputs(parts):
    for part in parts.values():
        assert list(part.columns) == RAW_FEATURES + [TARGET]
        assert not set(part.columns) & set(EXCLUDED)
