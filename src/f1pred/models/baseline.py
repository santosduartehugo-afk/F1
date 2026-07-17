"""Baseline LightGBM con backtest walk-forward carrera a carrera.

Para cada evento de test se entrena SOLO con eventos estrictamente anteriores
(event_idx menor), se predice un score y se convierte a ranking dentro del
evento. Métricas por evento: Spearman, aciertos de podio y de ganador
(decisión v1: target = posición exacta, métricas de ranking).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor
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

# Adoptados por búsqueda aleatoria (scripts/10_tune.py; selección por dev 23-24,
# veto de holdout 25-26). Valores exactos del sorteo — redondearlos cambiaría el
# modelo evaluado. Perfil común: más regularización que el default (dataset ~2k filas).

# CARRERA (delta-vs-parrilla), cfg 14: dev 0.695→0.713, holdout 0.640→0.644.
# También mejora las 6 métricas probabilísticas del simulador en ambos segmentos.
RACE_PARAMS = {
    **DEFAULT_PARAMS,
    "n_estimators": 200,
    "learning_rate": 0.02133541530869749,
    "num_leaves": 23,
    "min_child_samples": 40,
    "subsample": 0.7021429825836996,
    "colsample_bytree": 0.768102733469014,
    "reg_alpha": 0.024513687990780905,
    "reg_lambda": 0.0015640414586746186,
}

# Peso por recencia adoptado (scripts/11_recency.py): halflife de 22 eventos
# (~1 temporada) mejora dev Y holdout en ambos modelos (carrera +0.006/+0.004,
# quali +0.003/+0.007). Semántica: peso 0.5^(antigüedad_en_eventos/22) respecto
# al evento que se predice, multiplicado con el sample_weight si existe.
RECENCY_HALFLIFE = 22.0

# QUALI (regresor v1), cfg 16: dev 0.682→0.704, holdout 0.753→0.752 (−0.001,
# dentro de la tolerancia pre-declarada de −0.005).
QUALI_PARAMS = {
    **DEFAULT_PARAMS,
    "n_estimators": 200,
    "learning_rate": 0.027400812935543934,
    "num_leaves": 63,
    "min_child_samples": 40,
    "subsample": 0.8525055027665168,
    "colsample_bytree": 0.6474519281494304,
    "reg_alpha": 0.004409238121848638,
    "reg_lambda": 0.46854602168086684,
}


def _prepare(ds: pd.DataFrame, features: list[str], categorical: list[str]) -> pd.DataFrame:
    # Orden por evento: imprescindible para los grupos del ranker
    ds = ds.sort_values("event_idx").reset_index(drop=True).copy()
    for col in categorical:
        if col in ds.columns:
            ds[col] = ds[col].astype("category")
    missing = [c for c in features if c not in ds.columns]
    if missing:
        raise ValueError(f"Faltan columnas de features: {missing}")
    return ds


def _fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    params: dict,
    model_type: str,
    weight: pd.Series | None,
) -> np.ndarray:
    """Devuelve una pseudo-posición predicha por fila de test (menor = mejor)."""
    if model_type == "ranker":
        # relevancia entera: mejor posición → mayor relevancia dentro del evento
        rel = (
            train.groupby("event_idx", observed=True)["target"].transform("max")
            - train["target"]
        ).astype(int).clip(lower=0)
        groups = train.groupby("event_idx", observed=True, sort=True).size().to_numpy()
        model = LGBMRanker(label_gain=list(range(64)), **params)
        model.fit(train[features], rel, group=groups)
        score = model.predict(test[features])
        return pd.Series(-score).rank(method="first").to_numpy()
    if model_type == "delta":
        # aprender el delta vs parrilla y anclar la predicción a la parrilla
        # (NaN de grid → fondo de parrilla del EVENTO, no del dataset)
        event_size = train.groupby("event_idx", observed=True)["target"].transform("size")
        grid = train["grid_pos"].fillna(event_size)
        model = LGBMRegressor(**params)
        model.fit(train[features], train["target"] - grid, sample_weight=weight)
        return test["grid_pos"].fillna(len(test)).to_numpy() + model.predict(test[features])
    model = LGBMRegressor(**params)
    model.fit(train[features], train["target"], sample_weight=weight)
    return model.predict(test[features])


def walk_forward(
    ds: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    min_train_events: int = 25,
    params: dict | None = None,
    sample_weight_col: str | None = None,
    model_type: str = "regressor",
    train_target_col: str | None = None,
    recency_halflife: float | None = None,
) -> pd.DataFrame:
    """Backtest walk-forward. Devuelve métricas por evento de test.

    model_type: 'regressor' (posición), 'ranker' (LambdaRank por evento) o
    'delta' (regresión de posición−parrilla, anclada a la parrilla).
    El sample_weight no aplica al ranker (semántica por grupo ambigua en LGBM).
    train_target_col: entrenar sobre otra columna (p. ej. quali_gap_pct, con más
    señal por ser continua) pero evaluar SIEMPRE contra 'target'. Solo regressor.
    recency_halflife: si se da, cada fila de train pesa 0.5^(antigüedad/halflife)
    con la antigüedad medida en EVENTOS respecto al evento de test (se multiplica
    con el sample_weight si ambos existen). ~22 eventos = 1 temporada.
    """
    ds = _prepare(ds, features, categorical)
    params = {**DEFAULT_PARAMS, **(params or {})}
    events = np.sort(ds["event_idx"].unique())

    rows = []
    for e in events[min_train_events:]:
        train = ds[ds["event_idx"] < e]
        test = ds[ds["event_idx"] == e]
        if len(test) < 10 or len(train) < 200:
            continue
        weight = None
        if model_type != "ranker":
            if sample_weight_col:
                weight = train[sample_weight_col]
            if recency_halflife:
                rec = 0.5 ** ((e - train["event_idx"]) / recency_halflife)
                weight = rec if weight is None else weight * rec
        if train_target_col is not None and model_type == "regressor":
            fit_train = train[train[train_target_col].notna()].copy()
            fit_train["target"] = fit_train[train_target_col]
            # el peso se filtra igual que las filas para mantener alineación
            w = weight.loc[fit_train.index] if weight is not None else None
            pred = _fit_predict(fit_train, test, features, params, model_type, w)
        else:
            pred = _fit_predict(train, test, features, params, model_type, weight)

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
