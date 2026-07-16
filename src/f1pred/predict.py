"""Predicción de un Gran Premio concreto: orden de quali + distribución de carrera.

Entrena los modelos oficiales SOLO con eventos anteriores al GP objetivo
(igual que el backtest), así que reproduce lo que se habría predicho "en directo".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V2, RACE_FEATURES_V2
from f1pred.models.baseline import DEFAULT_PARAMS
from f1pred.models.simulator import RaceSimulator


def _resolve_event(ds: pd.DataFrame, year: int, event: str) -> tuple[int, str]:
    hit = ds[(ds["year"] == year) & (ds["event"].str.contains(event, case=False, na=False))]
    if hit.empty:
        opciones = sorted(ds[ds["year"] == year]["event"].unique())
        raise ValueError(
            f"No encuentro '{event}' en {year}. Disponibles: {opciones}"
        )
    return int(hit["event_idx"].iloc[0]), str(hit["event"].iloc[0])


def _prep_categoricals(ds: pd.DataFrame) -> pd.DataFrame:
    ds = ds.copy()
    for c in CATEGORICAL:
        if c in ds.columns:
            ds[c] = ds[c].astype("category")
    return ds


def predict_quali(year: int, event: str, n_sims: int = 4000) -> pd.DataFrame:
    ds = _prep_categoricals(pd.read_parquet(PROCESSED_DIR / "quali_dataset.parquet"))
    target_idx, _ = _resolve_event(ds, year, event)
    train, test = ds[ds["event_idx"] < target_idx], ds[ds["event_idx"] == target_idx]
    if len(train) < 200:
        raise ValueError("Muy pocos eventos previos para entrenar (elige un GP más tardío).")
    model = LGBMRegressor(**DEFAULT_PARAMS)
    model.fit(train[QUALI_FEATURES_V2], train["target"])
    out = test[["abbr", "quali_pos"]].copy()
    out["pred_score"] = model.predict(test[QUALI_FEATURES_V2])
    out["pred_pos"] = out["pred_score"].rank(method="first").astype(int)
    return out.sort_values("pred_pos")


def predict_race(year: int, event: str, n_sims: int = 4000) -> pd.DataFrame:
    ds = _prep_categoricals(pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet"))
    target_idx, _ = _resolve_event(ds, year, event)
    train, test = ds[ds["event_idx"] < target_idx], ds[ds["event_idx"] == target_idx]
    if len(train) < 200:
        raise ValueError("Muy pocos eventos previos para entrenar (elige un GP más tardío).")
    sim = RaceSimulator(RACE_FEATURES_V2, CATEGORICAL, n_sims=n_sims).fit(train)
    return sim.probabilities(test).sort_values("e_pos")


def event_label(year: int, event: str) -> str:
    ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
    _, name = _resolve_event(ds, year, event)
    return f"{name} {year}"
