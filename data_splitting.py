#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def train_validate_test_split(
    df: pd.DataFrame,
    train_percent: float = 0.8,
    validate_percent: float = 0.1,
    seed: int = 42,
):
    """Split a dataframe into training, validation, and test sets."""

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))

    m = len(df)
    train_end = int(train_percent * m)
    validate_end = int(validate_percent * m) + train_end

    train = df.iloc[perm[:train_end]]
    validate = df.iloc[perm[train_end:validate_end]]
    test = df.iloc[perm[validate_end:]]

    return train, validate, test


def main():
    parser = argparse.ArgumentParser(
        description="Split an HTS dataset into training, validation, and test sets."
    )

    parser.add_argument("--input", type=Path, required=True,
                        help="Input CSV file.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Output directory for split CSV files.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--train-percent", type=float, default=0.8,
                        help="Training fraction (default: 0.8).")
    parser.add_argument("--validate-percent", type=float, default=0.1,
                        help="Validation fraction (default: 0.1).")
    parser.add_argument("--dr-only", action="store_true",
                        help="Only include rows with non-null DR values.")

    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    if not 0 < args.train_percent < 1:
        parser.error("--train-percent must be between 0 and 1.")

    if not 0 <= args.validate_percent < 1:
        parser.error("--validate-percent must be between 0 and 1.")

    if args.train_percent + args.validate_percent >= 1:
        parser.error("Training and validation fractions must sum to less than 1.")

    df = pd.read_csv(args.input)

    if args.dr_only:
        if "DR" not in df.columns:
            parser.error("Input CSV does not contain a DR column.")
        df = df.loc[df["DR"].notna()].reset_index(drop=True)

    if df.empty:
        parser.error("No rows available to split.")

    train, validate, test = train_validate_test_split(
        df,
        train_percent=args.train_percent,
        validate_percent=args.validate_percent,
        seed=args.seed,
    )

    # Create output directories.
    sd_dir = args.output_dir / "SD"
    dr_dir = args.output_dir / "DR"

    sd_dir.mkdir(parents=True, exist_ok=True)
    dr_dir.mkdir(parents=True, exist_ok=True)

    # Save SD splits.
    train.to_csv(sd_dir / "train.csv", index=False)
    validate.to_csv(sd_dir / "validate.csv", index=False)
    test.to_csv(sd_dir / "test.csv", index=False)

    print(f"Dataset size: {len(df):,}")
    print(f"Training:     {len(train):,}")
    print(f"Validation:   {len(validate):,}")
    print(f"Test:         {len(test):,}")
    print(f"Output:       {args.output_dir}")


if __name__ == "__main__":
    main()

