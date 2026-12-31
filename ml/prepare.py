"""Validate the raw AI4I data and write stratified train/validation/test files."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from features import EXCLUDED, PRODUCT_TYPES, RAW_FEATURES, RENAME, TARGET

SEED = 42


def load_raw(path) -> pd.DataFrame:
    """Read the source file, check it, and keep only the inputs and the label."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted(set(RENAME) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    unknown = sorted(set(raw.columns) - set(RENAME) - set(EXCLUDED))
    if unknown:
        raise ValueError(f"Unexpected columns: {unknown}")

    data = raw[list(RENAME)].rename(columns=RENAME)[RAW_FEATURES + [TARGET]]
    if data.isna().any().any():
        raise ValueError("The data contains missing values")
    if not set(data["type"]) <= set(PRODUCT_TYPES):
        raise ValueError(f"Unknown product types: {set(data['type']) - set(PRODUCT_TYPES)}")
    if not set(data[TARGET]) <= {0, 1}:
        raise ValueError("The label must be 0 or 1")
    return data


def split(data: pd.DataFrame, seed: int = SEED) -> dict:
    """Split 60/20/20, keeping the failure rate equal in each part."""
    train, rest = train_test_split(data, test_size=0.4, stratify=data[TARGET], random_state=seed)
    validation, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return {"train": train, "validation": validation, "test": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for name, part in split(load_raw(args.input), args.seed).items():
        folder = Path(args.output_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        part.to_csv(folder / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows, {int(part[TARGET].sum())} failures")


if __name__ == "__main__":
    main()
