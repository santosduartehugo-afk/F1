"""Ablación v13b: ensemble de semillas (reducción de varianza clásica).

Promediar las predicciones de K LightGBM idénticos salvo la semilla reduce la
varianza del estimador sin tocar el sesgo. Nunca probado en el proyecto.
K=5 semillas, ambos modelos, walk-forward idéntico al oficial (params
retuneados + recencia). Referencia = 1 semilla (la oficial, 42).

Uso:
    python scripts/23_seed_ensemble.py
"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V6, RACE_FEATURES_V4
from f1pred.models.baseline import (
    QUALI_PARAMS,
    RACE_PARAMS,
    RECENCY_HALFLIFE,
    _fit_predict,
    _prepare,
)

SEEDS = [42, 7, 101, 202, 303]


def backtest(ds, features, model_type, weight_col, params, seeds) -> tuple[float, float]:
    ds = _prepare(ds, features, CATEGORICAL)
    events = np.sort(ds["event_idx"].unique())
    rows = []
    for e in events[25:]:
        train = ds[ds["event_idx"] < e]
        test = ds[ds["event_idx"] == e]
        if len(test) < 10 or len(train) < 200:
            continue
        weight = train[weight_col] if weight_col else None
        rec = 0.5 ** ((e - train["event_idx"]) / RECENCY_HALFLIFE)
        weight = rec if weight is None else weight * rec
        preds = [
            _fit_predict(train, test, features, {**params, "random_state": s}, model_type, weight)
            for s in seeds
        ]
        pred = np.mean(preds, axis=0)
        actual = test["target"].to_numpy()
        rho = spearmanr(actual, pd.Series(pred).rank(method="first").to_numpy()).statistic
        rows.append({"year": int(test["year"].iloc[0]), "spearman": rho})
    bt = pd.DataFrame(rows)
    return (
        float(bt[bt["year"] <= 2024]["spearman"].mean()),
        float(bt[bt["year"] >= 2025]["spearman"].mean()),
    )


def main() -> int:
    jobs = (
        ("RACE", "race_dataset.parquet", RACE_FEATURES_V4, "delta", "sample_weight", RACE_PARAMS),
        ("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V6, "regressor", None, QUALI_PARAMS),
    )
    for name, filename, features, model_type, weight_col, params in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        dev0, hold0 = backtest(ds, features, model_type, weight_col, params, [42])
        dev1, hold1 = backtest(ds, features, model_type, weight_col, params, SEEDS)
        adopt = dev1 > dev0 and hold1 >= hold0 - 0.005
        print(f"[{name}] 1 semilla:  dev={dev0:.4f} holdout={hold0:.4f}", flush=True)
        print(f"[{name}] {len(SEEDS)} semillas: dev={dev1:.4f} holdout={hold1:.4f} "
              f"(Δdev {dev1 - dev0:+.4f}, Δhold {hold1 - hold0:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener 1 semilla'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
