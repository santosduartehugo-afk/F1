"""Simulador Monte Carlo de clasificación.

Mismo principio que el de carrera (v4): el modelo de quali da la posición
esperada; la dispersión honesta sale de los residuos OUT-OF-FOLD del train
(GroupKFold por evento — los residuos in-sample subestiman σ y la simulación
saldría casi determinista). merit = pred + N(0, σ_q) y ranking dentro del
evento → P(pole), P(primera fila), P(Q3) y posición esperada.

Sin hazard de DNF ni safety car: en quali no aplican (una vuelta borrada o un
accidente en Q1 quedan dentro de la dispersión empírica de los residuos).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

from f1pred.models.baseline import QUALI_PARAMS

FRONT_ROW = 2
Q3_CUT = 10


class QualiSimulator:
    def __init__(
        self,
        features: list[str],
        n_sims: int = 4000,
        seed: int = 42,
        params: dict | None = None,
    ):
        self.features = features
        self.n_sims = n_sims
        self.seed = seed
        self.params = {**QUALI_PARAMS, **(params or {})}

    def fit(self, train: pd.DataFrame) -> "QualiSimulator":
        """Misma convención que RaceSimulator: si train trae 'sample_weight'
        (p. ej. el peso por recencia), se usa en el ajuste."""
        X, y = train[self.features], train["target"].to_numpy()
        weight = train["sample_weight"] if "sample_weight" in train.columns else None
        groups = train["event_idx"].to_numpy()
        n_splits = min(5, len(np.unique(groups)))
        oof = np.full(len(train), np.nan)
        if n_splits >= 2:
            for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
                m = LGBMRegressor(**self.params)
                w = weight.iloc[tr] if weight is not None else None
                m.fit(X.iloc[tr], y[tr], sample_weight=w)
                oof[va] = m.predict(X.iloc[va])
        self._model = LGBMRegressor(**self.params)
        self._model.fit(X, y, sample_weight=weight)
        resid = y - (oof if np.isfinite(oof).all() else self._model.predict(X))
        self.sigma_q = float(np.std(resid))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._model.predict(df[self.features])

    def simulate(self, event: pd.DataFrame) -> np.ndarray:
        """Matriz [n_sims, n_pilotos] de posiciones de quali simuladas."""
        n = len(event)
        pred = self.predict(event)
        rng = np.random.RandomState(self.seed + int(event["event_idx"].iloc[0]))
        merit = pred[None, :] + rng.standard_normal((self.n_sims, n)) * self.sigma_q
        order = np.argsort(merit, axis=1)
        pos = np.empty_like(merit)
        rows = np.arange(self.n_sims)[:, None]
        pos[rows, order] = np.arange(1, n + 1)[None, :]
        return pos

    def probabilities(self, event: pd.DataFrame) -> pd.DataFrame:
        pos = self.simulate(event)
        return pd.DataFrame(
            {
                "abbr": event["abbr"].to_numpy(),
                "e_qpos": pos.mean(0),
                "p_pole": (pos == 1).mean(0),
                "p_front_row": (pos <= FRONT_ROW).mean(0),
                "p_q3": (pos <= Q3_CUT).mean(0),
            }
        )
