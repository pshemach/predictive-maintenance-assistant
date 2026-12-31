"""Score a trained model on the test data and write the gate decision to evaluation.json."""

import argparse
import json
import math
import sys
import tarfile
from io import BytesIO
from pathlib import Path, PurePosixPath

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

from features import RAW_FEATURES, TARGET
from gate import DEFAULT_CONFIG, check, load_minimums


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list:
    """95% confidence interval for a proportion."""
    if total == 0:
        return [0.0, 1.0]
    rate = successes / total
    centre = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return [(centre - margin) / scale, (centre + margin) / scale]


def evaluate(model, threshold: float, data: pd.DataFrame, minimums: dict) -> dict:
    labels = data[TARGET]
    scores = model.predict_proba(data[RAW_FEATURES])[:, 1]
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    metrics = {
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "failures_in_test": tp + fn,
    }
    by_type = {}
    for name, rows in data.assign(predicted=predicted).groupby("type"):
        actual = rows[rows[TARGET] == 1]
        by_type[name] = {"failures": len(actual), "detected": int(actual["predicted"].sum())}
    return {
        "metrics": metrics,
        # SageMaker Studio's model quality view reads this section.
        "binary_classification_metrics": {name: {"value": metrics[name]} for name in ("recall", "precision", "pr_auc")},
        "gate": {**check(metrics, minimums), "minimums": minimums},
        "report_only": {
            "accuracy": float(accuracy_score(labels, predicted)),
            "recall_95_interval": wilson_interval(tp, tp + fn),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "by_product_type": by_type,
            "threshold": threshold,
            "test_rows": len(data),
        },
    }


def load_model(model_dir):
    """Load from a folder, or from the model.tar.gz that a SageMaker training job produces."""
    folder = Path(model_dir)
    archive = folder / "model.tar.gz"
    if archive.exists():
        with tarfile.open(archive) as tar:
            members = {PurePosixPath(member.name).as_posix(): member for member in tar if member.isfile()}
            model = joblib.load(BytesIO(tar.extractfile(members["model.joblib"]).read()))
            metadata = json.load(tar.extractfile(members["metadata.json"]))
    else:
        model = joblib.load(folder / "model.joblib")
        metadata = json.loads((folder / "metadata.json").read_text())
    return model, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test", required=True, help="Folder containing test.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gate", default=str(DEFAULT_CONFIG))
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with code 1 if the gate rejects")
    args = parser.parse_args()

    model, metadata = load_model(args.model_dir)
    test = pd.read_csv(Path(args.test) / "test.csv")
    report = {
        "model_version": metadata.get("model_version", "unknown"),
        **evaluate(model, metadata["threshold"], test, load_minimums(args.gate)),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if args.fail_on_gate and not report["gate"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
