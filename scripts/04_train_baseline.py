"""Entrena los baselines LightGBM (quali y carrera) con backtest walk-forward.

Uso:
    python scripts/04_train_baseline.py [--min-train-events 25]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V2, RACE_FEATURES_V2
from f1pred.models.baseline import summarize, walk_forward


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-train-events", type=int, default=25)
    args = parser.parse_args()

    # Modelos oficiales tras los experimentos de docs/03: quali = regresor v1;
    # carrera = delta-vs-parrilla con features v2
    for name, filename, features, weight_col, model_type in (
        ("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V2, None, "regressor"),
        ("RACE", "race_dataset.parquet", RACE_FEATURES_V2, "sample_weight", "delta"),
    ):
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        bt = walk_forward(
            ds,
            features=features,
            categorical=[c for c in CATEGORICAL if c in features],
            min_train_events=args.min_train_events,
            sample_weight_col=weight_col,
            model_type=model_type,
        )
        bt.to_csv(PROCESSED_DIR / f"backtest_{name.lower()}.csv", index=False)
        print(f"\n=== {name} ===")
        print(summarize(bt))
        if not bt.empty:
            print(bt.tail(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
