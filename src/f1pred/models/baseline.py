"""Baseline LightGBM con backtest walk-forward carrera a carrera.

Para cada evento de test se entrena SOLO con eventos estrictamente anteriores
(event_idx menor), se predice un score y se convierte a ranking dentro del
evento. Métricas por evento: Spearman, aciertos de podio y de ganador
(decisión v1: target = posición exacta, métricas de ranking).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

DEFAULT_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "verbosity": -1,
    "random_state": 42,
}


def _prepare(ds: pd.DataFrame, features: list[str], categorical: list[str]) -> pd.DataFrame:
    ds = ds.copy()
    for col in categorical:
        if col in ds.columns:
            ds[col] = ds[col].astype("category")
    missing = [c for c in features if c not in ds.columns]
    if missing:
        raise ValueError(f"Faltan columnas de features: {missing}")
    return ds


def walk_forward(
    ds: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    min_train_events: int = 25,
    params: dict | None = None,
    sample_weight_col: str | None = None,
) -> pd.DataFrame:
    """Backtest walk-forward. Devuelve métricas por evento de test."""
    ds = _prepare(ds, features, categorical)
    params = {**DEFAULT_PARAMS, **(params or {})}
    events = np.sort(ds["event_idx"].unique())

    rows = []
    for e in events[min_train_events:]:
        train = ds[ds["event_idx"] < e]
        test = ds[ds["event_idx"] == e]
        if len(test) < 10 or len(train) < 200:
            continue
        model = LGBMRegressor(**params)
        weight = train[sample_weight_col] if sample_weight_col else None
        model.fit(train[features], train["target"], sample_weight=weight)
        pred = model.predict(test[features])

        actual = test["target"].to_numpy()
        pred_rank = pd.Series(pred).rank(method="first").to_numpy()
        rho = spearmanr(actual, pred_rank).statistic

        # índices posicionales para evitar problemas de index no reseteado
        order_actual = np.argsort(actual)
        order_pred = np.argsort(pred_rank)
        podium_hits = len(set(order_actual[:3]) & set(order_pred[:3]))
        winner_hit = int(order_actual[0] == order_pred[0])

        rows.append(
            {
                "event_idx": int(e),
                "year": int(test["year"].iloc[0]),
                "round": int(test["round"].iloc[0]),
                "event": test["event"].iloc[0],
                "n_train": len(train),
                "n_test": len(test),
                "spearman": rho,
                "podium_hits": podium_hits,
                "winner_hit": winner_hit,
            }
        )
    return pd.DataFrame(rows)


def summarize(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {"events": 0}
    return {
        "events": len(bt),
        "spearman_mean": round(float(bt["spearman"].mean()), 3),
        "spearman_median": round(float(bt["spearman"].median()), 3),
        "podium_hits_mean": round(float(bt["podium_hits"].mean()), 2),
        "winner_rate": round(float(bt["winner_hit"].mean()), 3),
    }
