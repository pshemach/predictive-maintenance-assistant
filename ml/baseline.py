"""Cross-validated baseline used to set the gate limits. Never reads the test file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from features import RAW_FEATURES, TARGET
from train import build_model, choose_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Output folder of prepare.py")
    args = parser.parse_args()

    folder = Path(args.data_dir)
    data = pd.concat(
        [pd.read_csv(folder / name / f"{name}.csv") for name in ("train", "validation")], ignore_index=True
    )
    rows = []
    for fold, (fit_index, check_index) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=7).split(data, data[TARGET]), start=1
    ):
        # Same procedure as the pipeline: fit, choose the threshold on held-out rows, score on others.
        fit, tune = train_test_split(
            data.iloc[fit_index], test_size=0.25, stratify=data.iloc[fit_index][TARGET], random_state=fold
        )
        check = data.iloc[check_index]
        model = build_model().fit(fit[RAW_FEATURES], fit[TARGET])
        threshold = choose_threshold(tune[TARGET], model.predict_proba(tune[RAW_FEATURES])[:, 1])
        scores = model.predict_proba(check[RAW_FEATURES])[:, 1]
        predicted = scores >= threshold
        rows.append(
            {
                "fold": fold,
                "threshold": threshold,
                "recall": recall_score(check[TARGET], predicted),
                "precision": precision_score(check[TARGET], predicted, zero_division=0),
                "pr_auc": average_precision_score(check[TARGET], scores),
            }
        )
    table = pd.DataFrame(rows).set_index("fold")
    print(table.round(3).to_string())
    print("\nmean\n" + table.mean().round(3).to_string())
    print("\nlowest\n" + table[["recall", "precision", "pr_auc"]].min().round(3).to_string())


if __name__ == "__main__":
    main()
