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

from f1pred.models.baseline import RACE_PARAMS

DNF_BASE_FEATURES = ["dnf_rate_team", "dnf_rate_driver", "grid_pos"]
P_DNF_CLIP = (0.02, 0.55)
POINTS_TOP = 10


def _wet_flag(df: pd.DataFrame) -> np.ndarray:
    """Mojado para el hazard de DNF. En backtest usa la ventana pre-salida del
    stream de la carrera; para un GP futuro eso aún no existe → fallback al
    pronóstico externo (open-meteo), única señal de lluvia disponible en vivo."""
    pre = df["pre_start_rain_frac"]
    wet = pre.fillna(0).to_numpy() > 0.1
    if "fcst_rain_prob" in df.columns:
        fallback = pre.isna().to_numpy() & (df["fcst_rain_prob"].fillna(0).to_numpy() > 0.5)
        wet = wet | fallback
    return wet.astype(float)


def _wet_regime(df: pd.DataFrame) -> np.ndarray:
    """Régimen de lluvia para la sigma del ritmo, SOLO con señal pre-carrera
    (misma definición en fit y en simulate → consistente y sin leakage).
    Más amplio que _wet_flag: basta amenaza de lluvia en el finde (rain_prob)
    para que la carrera sea de régimen caótico."""
    wet = df["rain_prob"].fillna(0).to_numpy() > 0.3 if "rain_prob" in df.columns else np.zeros(len(df), bool)
    return (wet | (_wet_flag(df) > 0)).astype(bool)


class RaceSimulator:
    """Opciones (todas medibles vía Brier/log-loss, off por defecto = v4):

    - circuit_sigma: escala la dispersión del ritmo con la reordenación histórica
      del circuito (Mónaco barajea poco, Bakú mucho) vía regresión |resid| ~
      circuit_reorder_prior sobre los residuos OOF del train.
    - t_dof: ruido t-Student (colas gordas) en vez de gaussiano, normalizado a
      la misma varianza. Los descalabros son más comunes que en una normal.
    - team_dnf_rho: correlación intra-equipo de los abandonos vía cópula normal
      (mismo motor/piezas → los fallos no son independientes).
    """

    def __init__(
        self,
        pace_features: list[str],
        categorical: list[str],
        n_sims: int = 4000,
        seed: int = 42,
        params: dict | None = None,
        circuit_sigma: bool = False,
        t_dof: int | None = None,
        team_dnf_rho: float = 0.0,
        regime_sigma: bool = False,
        rank_sigma: bool = False,
        dnf_platt: bool = False,
        seeds: list[int] | None = None,
    ):
        self.pace_features = pace_features
        self.categorical = categorical
        self.n_sims = n_sims
        self.seed = seed
        self.params = {**RACE_PARAMS, **(params or {})}
        self.circuit_sigma = circuit_sigma
        if t_dof is not None and t_dof <= 2:
            raise ValueError("t_dof debe ser > 2 (varianza finita para poder normalizar)")
        self.t_dof = t_dof
        self.team_dnf_rho = float(team_dnf_rho)
        self.regime_sigma = regime_sigma
        self.rank_sigma = rank_sigma
        self.dnf_platt = dnf_platt
        self.seeds = seeds or [self.params.get("random_state", 42)]

    # --- pace helpers ---
    def _grid(self, df: pd.DataFrame) -> np.ndarray:
        return df["grid_pos"].fillna(20).to_numpy()

    def _pace_pred(self, df: pd.DataFrame) -> np.ndarray:
        """Posición esperada (central) del modelo delta-vs-parrilla
        (media del ensemble de semillas si hay más de una)."""
        delta = np.mean([m.predict(df[self.pace_features]) for m in self._pace_models], axis=0)
        return self._grid(df) + delta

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
                w = weight.iloc[tr] if weight is not None else None
                fold_preds = []
                for s in self.seeds:
                    m = LGBMRegressor(**{**self.params, "random_state": s})
                    m.fit(Xp.iloc[tr], y_delta[tr], sample_weight=w)
                    fold_preds.append(m.predict(Xp.iloc[va]))
                oof[va] = grid[va] + np.mean(fold_preds, axis=0)

        self._pace_models = [
            LGBMRegressor(**{**self.params, "random_state": s}).fit(
                Xp, y_delta, sample_weight=weight
            )
            for s in self.seeds
        ]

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

        # sigma por RÉGIMEN seco/mojado (auditoría docs/13): la sigma global
        # promedia el caos de lluvia con el orden del seco y aplasta a los
        # favoritos en la mayoría de carreras (favorito p_win 0.36 vs 55% real).
        # Partición por señal PRE-carrera (misma que usará simulate).
        if self.regime_sigma:
            wet = _wet_regime(train)

            def _std(mask: np.ndarray, fallback: float) -> float:
                r = resid[mask]
                return float(np.std(r)) if len(r) > 30 else fallback

            self.sigma_dry_clean = _std(finisher & ~had_sc & ~wet, self.sigma_clean)
            self.sigma_dry_sc = _std(finisher & had_sc & ~wet, self.sigma_sc)
            self.sigma_wet_clean = _std(finisher & ~had_sc & wet, self.sigma_clean * 1.2)
            self.sigma_wet_sc = _std(finisher & had_sc & wet, self.sigma_sc * 1.2)
            self.sigma_dry_sc = max(self.sigma_dry_sc, self.sigma_dry_clean)
            self.sigma_wet_sc = max(self.sigma_wet_sc, self.sigma_wet_clean)

        # sigma por RANGO PREVISTO (auditoría docs/13): una sigma única aplasta
        # al favorito (p_win 0.36 vs 55% real) — el residuo del previsto-P1 es
        # mucho menor que el del midfield. |resid| ~ a + b·rango_previsto sobre
        # los residuos OOF, corrección sqrt(2/pi), clip en simulate.
        self._rank_coef = None
        if self.rank_sigma:
            pr = pd.Series(pred).groupby(train["event_idx"].to_numpy()).rank(method="first").to_numpy()
            m = finisher & np.isfinite(resid) & np.isfinite(pr)
            if m.sum() > 100:
                A = np.column_stack([np.ones(m.sum()), pr[m]])
                coef, *_ = np.linalg.lstsq(A, np.abs(resid[m]), rcond=None)
                self._rank_coef = coef / np.sqrt(2.0 / np.pi)

        # sigma dependiente del circuito: |resid| ~ a + b * circuit_reorder_prior
        # (ajustada sobre residuos OOF de finishers; predicción clipada a [0.5x, 2x]).
        # Solo carreras SIN safety car: los circuitos con reorder alto son también
        # los propensos a SC, y el multiplicador sigma_sc/sigma_clean ya cubre eso
        # en simulate() — mezclar ambas contaría el caos dos veces.
        self._sigma_coef = None
        if self.circuit_sigma and "circuit_reorder_prior" in train.columns:
            rp = train["circuit_reorder_prior"].to_numpy(dtype=float)
            m = finisher & ~had_sc & np.isfinite(rp) & np.isfinite(resid)
            if m.sum() > 100:
                A = np.column_stack([np.ones(m.sum()), rp[m]])
                coef, *_ = np.linalg.lstsq(A, np.abs(resid[m]), rcond=None)
                # |resid| medio de una normal = sigma * sqrt(2/pi)
                self._sigma_coef = coef / np.sqrt(2.0 / np.pi)

        # 3. hazard de DNF (logístico calibrado)
        dnf_mask = train["is_dnf"].notna()
        sub = train[dnf_mask]
        self._dnf_medians = np.nanmedian(
            np.column_stack([sub[DNF_BASE_FEATURES].to_numpy(dtype=float), _wet_flag(sub)]), axis=0
        )
        y = sub["is_dnf"].to_numpy().astype(int)
        self._dnf_base = float(y.mean())
        self._dnf_cal = None
        if y.sum() >= 15 and y.mean() < 1.0:
            X_dnf = self._dnf_matrix(sub)
            self._dnf = LogisticRegression(max_iter=1000, class_weight=None)
            self._dnf.fit(X_dnf, y)
            # recalibración del hazard (auditoría docs/13: sobrepredice ~30% en
            # circuitos SC-prior alto y no discrimina en los quintiles bajos):
            # Platt sobre las probabilidades OUT-OF-FOLD del propio logístico.
            if self.dnf_platt:
                from sklearn.model_selection import cross_val_predict

                oof = cross_val_predict(
                    LogisticRegression(max_iter=1000), X_dnf, y, cv=5, method="predict_proba"
                )[:, 1]
                z = np.clip(oof, 1e-4, 1 - 1e-4)
                z = np.log(z / (1 - z)).reshape(-1, 1)
                self._dnf_cal = LogisticRegression(max_iter=1000)
                self._dnf_cal.fit(z, y)
        else:
            self._dnf = None

        # p(safety car) global de respaldo si un circuito no tiene histórico
        self._sc_base = float(train["had_sc"].dropna().mean()) if train["had_sc"].notna().any() else 0.5
        return self

    def _p_dnf(self, df: pd.DataFrame) -> np.ndarray:
        if self._dnf is None:
            return np.full(len(df), np.clip(self._dnf_base, *P_DNF_CLIP))
        p = self._dnf.predict_proba(self._dnf_matrix(df))[:, 1]
        if self._dnf_cal is not None:
            z = np.clip(p, 1e-4, 1 - 1e-4)
            z = np.log(z / (1 - z)).reshape(-1, 1)
            p = self._dnf_cal.predict_proba(z)[:, 1]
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

        sigma_clean, sigma_sc = self.sigma_clean, self.sigma_sc
        if self.regime_sigma:
            wet_event = bool(_wet_regime(race).mean() > 0.5)
            sigma_clean, sigma_sc = (
                (self.sigma_wet_clean, self.sigma_wet_sc)
                if wet_event
                else (self.sigma_dry_clean, self.sigma_dry_sc)
            )
        if self._sigma_coef is not None and "circuit_reorder_prior" in race.columns:
            rp = float(race["circuit_reorder_prior"].iloc[0]) if np.isfinite(
                race["circuit_reorder_prior"].iloc[0]
            ) else np.nan
            if np.isfinite(rp):
                s = float(self._sigma_coef[0] + self._sigma_coef[1] * rp)
                s = float(np.clip(s, 0.5 * self.sigma_clean, 2.0 * self.sigma_clean))
                ratio = self.sigma_sc / self.sigma_clean
                sigma_clean, sigma_sc = s, s * ratio
        sigma = np.where(is_sc, sigma_sc, sigma_clean)

        if self.t_dof:
            # t-Student normalizada a varianza unitaria (colas gordas honestas)
            noise = rng.standard_t(self.t_dof, (S, n)) / np.sqrt(
                self.t_dof / (self.t_dof - 2.0)
            )
        else:
            noise = rng.standard_normal((S, n))
        if self._rank_coef is not None:
            # sigma por piloto según su rango previsto, escalada por SC por sim
            pr = pd.Series(pred).rank(method="first").to_numpy()
            s_i = self._rank_coef[0] + self._rank_coef[1] * pr
            s_i = np.clip(s_i, 0.35 * sigma_clean, 2.0 * sigma_clean)
            ratio = np.where(is_sc, sigma_sc / sigma_clean, 1.0)
            merit = pred[None, :] + noise * (s_i[None, :] * ratio[:, None])
        else:
            merit = pred[None, :] + noise * sigma[:, None]

        if self.team_dnf_rho > 0:
            # cópula normal por equipo: fallos intra-equipo correlacionados
            from scipy.stats import norm

            teams = race["team_id"].astype(str).to_numpy()
            _, team_idx = np.unique(teams, return_inverse=True)
            z_team = rng.standard_normal((S, team_idx.max() + 1))
            rho = self.team_dnf_rho
            # con pesos sqrt, corr(z_i, z_j) intra-equipo = rho exactamente
            # (con pesos lineales sería rho², y el parámetro mentiría)
            z = np.sqrt(rho) * z_team[:, team_idx] + np.sqrt(1 - rho) * rng.standard_normal((S, n))
            dnf = norm.cdf(z) < p_dnf[None, :]
        else:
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
