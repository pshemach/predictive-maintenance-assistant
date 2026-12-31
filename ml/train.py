"""Train the failure classifier and choose its decision threshold."""

import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from features import PRODUCT_TYPES, RAW_FEATURES, TARGET, add_features

SEED = 42
SERVING_FILES = ("inference.py", "features.py")


def build_model(seed: int = SEED) -> Pipeline:
    """Preprocessing and classifier in one object, so inference cannot differ from training."""
    encode_type = ColumnTransformer(
        [("type", OrdinalEncoder(categories=[PRODUCT_TYPES]), ["type"])],
        remainder="passthrough",
    )
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=seed,
    )
    return Pipeline(
        [("features", FunctionTransformer(add_features)), ("encode", encode_type), ("classifier", classifier)]
    )


def choose_threshold(labels, scores) -> float:
    """Pick the threshold with the best F2 score, which weights recall above precision."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    denominator = 4 * precision + recall
    f2 = np.divide(5 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[int(np.argmax(f2))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR"))
    args = parser.parse_args()
    if not (args.train and args.validation and args.model_dir):
        parser.error("--train, --validation and --model-dir are required outside SageMaker")

    train = pd.read_csv(Path(args.train) / "train.csv")
    validation = pd.read_csv(Path(args.validation) / "validation.csv")

    model = build_model().fit(train[RAW_FEATURES], train[TARGET])
    threshold = choose_threshold(validation[TARGET], model.predict_proba(validation[RAW_FEATURES])[:, 1])

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    metadata = {"threshold": threshold, "features": RAW_FEATURES, "sklearn_version": sklearn.__version__}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    # Keep the serving code with the model, so a registered version is self-contained.
    code_dir = model_dir / "code"
    code_dir.mkdir(exist_ok=True)
    for name in SERVING_FILES:
        shutil.copy(Path(__file__).with_name(name), code_dir / name)
    print(f"Saved model with threshold {threshold:.4f}")


if __name__ == "__main__":
    main()
