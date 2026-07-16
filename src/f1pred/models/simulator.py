"""Simulador Monte Carlo de carrera.

En vez de una posición puntual, devuelve una DISTRIBUCIÓN de resultados
(P(victoria), P(podio), P(puntos), posición esperada) integrando explícitamente
las tres fuentes de varianza que un modelo de posición no captura:

  1. RITMO con dispersión: merit_i = pos_pred_i + N(0, sigma). pos_pred del
     modelo delta-vs-parrilla; sigma de los residuos del modelo en carreras
     PASADAS, separando carreras con y sin safety car.
  2. CAOS (safety car): por simulación, is_sc ~ Bernoulli(p_sc) con
     p_sc = circuit_sc_rate (prior histórico del circuito, retardado). Si hay
     SC, la dispersión del ritmo sube a sigma_sc (más barajado del pelotón).
  3. FIABILIDAD: dnf_i ~ Bernoulli(p_dnf_i), p_dnf de un logístico calibrado
     sobre (fiabilidad de equipo, riesgo de piloto, parrilla, mojado). Los DNF
     se clasifican por detrás de los que terminan, por orden de retirada.

Todos los parámetros se estiman SOLO con carreras anteriores al evento simulado
(el backtest es walk-forward). Ninguna variable del propio evento entra.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from f1pred.models.baseline import DEFAULT_PARAMS

DNF_BASE_FEATURES = ["dnf_rate_team", "dnf_rate_driver", "grid_pos"]
P_DNF_CLIP = (0.02, 0.55)
POINTS_TOP = 10


def _wet_flag(df: pd.DataFrame) -> np.ndarray:
    return (df["pre_start_rain_frac"].fillna(0).to_numpy() > 0.1).astype(float)


class RaceSimulator:
    def __init__(
        self,
        pace_features: list[str],
        categorical: list[str],
        n_sims: int = 4000,
        seed: int = 42,
        params: dict | None = None,
    ):
        self.pace_features = pace_features
        self.categorical = categorical
        self.n_sims = n_sims
        self.seed = seed
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    # --- pace helpers ---
    def _grid(self, df: pd.DataFrame) -> np.ndarray:
        return df["grid_pos"].fillna(20).to_numpy()

    def _pace_pred(self, df: pd.DataFrame) -> np.ndarray:
        """Posición esperada (central) del modelo delta-vs-parrilla."""
        return self._grid(df) + self._pace.predict(df[self.pace_features])

    def _dnf_matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = df[DNF_BASE_FEATURES].to_numpy(dtype=float)
        X = np.column_stack([X, _wet_flag(df)])
        # imputa con las medianas de train columna a columna
        for j in range(X.shape[1]):
            col = X[:, j]
            col[np.isnan(col)] = self._dnf_medians[j]
        return X

    def fit(self, train: pd.DataFrame) -> "RaceSimulator":
        # 1. modelo de ritmo (delta-vs-parrilla), con peso por limpieza si existe
        grid = self._grid(train)
        weight = train["sample_weight"] if "sample_weight" in train.columns else None
        y_delta = train["target"].to_numpy() - grid
        Xp = train[self.pace_features]

        # sigma HONESTA: residuos out-of-fold (LGBM sobreajusta su propio train,
        # así que los residuos in-sample subestiman la dispersión y la simulación
        # saldría casi determinista). CV por evento para no partir una carrera.
        groups = train["event_idx"].to_numpy()
        n_splits = min(5, len(np.unique(groups)))
        oof = np.full(len(train), np.nan)
        if n_splits >= 2:
            for tr, va in GroupKFold(n_splits=n_splits).split(Xp, y_delta, groups):
                m = LGBMRegressor(**self.params)
                w = weight.iloc[tr] if weight is not None else None
                m.fit(Xp.iloc[tr], y_delta[tr], sample_weight=w)
                oof[va] = grid[va] + m.predict(Xp.iloc[va])

        self._pace = LGBMRegressor(**self.params)
        self._pace.fit(Xp, y_delta, sample_weight=weight)

        # 2. sigma del ritmo desde residuos OOF de los que TERMINAN, partido por SC
        pred = oof if np.isfinite(oof).all() else self._pace_pred(train)
        resid = train["target"].to_numpy() - pred
        finisher = (train["is_dnf"].fillna(1).to_numpy() == 0)
        had_sc = train["had_sc"].fillna(0).to_numpy().astype(bool)
        r_clean = resid[finisher & ~had_sc]
        r_sc = resid[finisher & had_sc]
        self.sigma_clean = float(np.std(r_clean)) if len(r_clean) > 30 else float(np.std(resid[finisher]))
        self.sigma_sc = float(np.std(r_sc)) if len(r_sc) > 30 else self.sigma_clean * 1.3
        self.sigma_sc = max(self.sigma_sc, self.sigma_clean)  # el caos nunca reduce dispersión

        # 3. hazard de DNF (logístico calibrado)
        dnf_mask = train["is_dnf"].notna()
        sub = train[dnf_mask]
        self._dnf_medians = np.nanmedian(
            np.column_stack([sub[DNF_BASE_FEATURES].to_numpy(dtype=float), _wet_flag(sub)]), axis=0
        )
        y = sub["is_dnf"].to_numpy().astype(int)
        self._dnf_base = float(y.mean())
        if y.sum() >= 15 and y.mean() < 1.0:
            self._dnf = LogisticRegression(max_iter=1000, class_weight=None)
            self._dnf.fit(self._dnf_matrix(sub), y)
        else:
            self._dnf = None

        # p(safety car) global de respaldo si un circuito no tiene histórico
        self._sc_base = float(train["had_sc"].dropna().mean()) if train["had_sc"].notna().any() else 0.5
        return self

    def _p_dnf(self, df: pd.DataFrame) -> np.ndarray:
        if self._dnf is None:
            return np.full(len(df), np.clip(self._dnf_base, *P_DNF_CLIP))
        p = self._dnf.predict_proba(self._dnf_matrix(df))[:, 1]
        return np.clip(p, *P_DNF_CLIP)

    def simulate(self, race: pd.DataFrame) -> np.ndarray:
        """Matriz [n_sims, n_pilotos] de posiciones finales simuladas."""
        n = len(race)
        pred = self._pace_pred(race)
        p_dnf = self._p_dnf(race)
        p_sc = float(race["circuit_sc_rate"].fillna(self._sc_base).iloc[0])
        p_sc = min(max(p_sc, 0.0), 1.0)

        rng = np.random.RandomState(self.seed + int(race["event_idx"].iloc[0]))
        S = self.n_sims
        is_sc = rng.random(S) < p_sc
        sigma = np.where(is_sc, self.sigma_sc, self.sigma_clean)
        merit = pred[None, :] + rng.standard_normal((S, n)) * sigma[:, None]
        dnf = rng.random((S, n)) < p_dnf[None, :]
        u = rng.random((S, n))  # instante de retirada (menor = antes = peor clasificado)
        BIG = 1e6
        key = np.where(dnf, BIG + (1.0 - u), merit)
        order = np.argsort(key, axis=1)
        pos = np.empty((S, n), dtype=float)
        rows = np.arange(S)[:, None]
        pos[rows, order] = np.arange(1, n + 1)[None, :]
        return pos

    def probabilities(self, race: pd.DataFrame) -> pd.DataFrame:
        pos = self.simulate(race)
        return pd.DataFrame(
            {
                "year": race["year"].to_numpy(),
                "round": race["round"].to_numpy(),
                "event": race["event"].to_numpy(),
                "abbr": race["abbr"].to_numpy(),
                "grid_pos": self._grid(race),
                "e_pos": pos.mean(0),
                "p_win": (pos == 1).mean(0),
                "p_podium": (pos <= 3).mean(0),
                "p_points": (pos <= POINTS_TOP).mean(0),
                "p_dnf": self._p_dnf(race),
                "actual": race["target"].to_numpy(),
            }
        )
