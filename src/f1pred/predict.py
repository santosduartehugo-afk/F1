"""Predicción de un Gran Premio: orden de quali + distribución de carrera.

Un único camino sirve para un GP pasado (muestra el resultado real al lado) y
para uno futuro cuya carrera aún no se ha corrido: en ese caso se arma desde la
quali/entrenos disponibles y la parrilla se aproxima del orden de clasificación.

Los modelos se entrenan SOLO con eventos anteriores al GP objetivo (como en
directo). Coherente con el diseño anti-leakage:
  - QUALI se predice con entrenos + forma (no usa la quali ni la carrera).
  - CARRERA se predice con entrenos + quali + forma (no usa la carrera).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.config import SEASONS
from f1pred.data import loaders
from f1pred.features.build import (
    CATEGORICAL,
    QUALI_FEATURES_V6,
    RACE_FEATURES_V4,
    assemble_master,
)
from f1pred.models.baseline import ENSEMBLE_SEEDS, RECENCY_HALFLIFE
from f1pred.models.quali_sim import QualiSimulator
from f1pred.models.simulator import RaceSimulator


def resolve_round(year: int, event: str) -> tuple[int, str]:
    sessions = loaders.scan_sessions(seasons=[year])
    if sessions.empty:
        raise ValueError(f"No hay sesiones descargadas de {year}.")
    hit = sessions[sessions["event"].str.contains(event, case=False, na=False)]
    if hit.empty:
        raise ValueError(
            f"No encuentro '{event}' en {year}. Disponibles: "
            f"{sorted(sessions['event'].unique())}"
        )
    return int(hit["round"].iloc[0]), str(hit["event"].iloc[0])


class WeekendPrediction:
    """Ensambla el master una vez (incluyendo el GP objetivo aunque su carrera
    no exista) y sirve las predicciones de quali y carrera."""

    def __init__(self, year: int, event: str, n_sims: int = 4000):
        self.year = year
        self.round, self.event_name = resolve_round(year, event)
        seasons = sorted(set(SEASONS) | {year})
        master = assemble_master(seasons=seasons, pending=(year, self.round))
        for c in CATEGORICAL:
            if c in master.columns:
                master[c] = master[c].astype("category")
        self.master = master
        self.target = master[(master["year"] == year) & (master["round"] == self.round)].copy()
        if self.target.empty:
            raise ValueError(f"No hay datos del GP objetivo (¿descargaste {year} ronda {self.round}?).")
        self.target_idx = int(self.target["event_idx"].iloc[0])
        self.n_sims = n_sims

    @property
    def label(self) -> str:
        return f"{self.event_name} {self.year}"

    def _train(self, target_col: str) -> pd.DataFrame:
        tr = self.master[
            (self.master["event_idx"] < self.target_idx) & (self.master[target_col].notna())
        ].copy()
        tr["target"] = tr[target_col]
        return tr

    def _recency(self, train: pd.DataFrame) -> np.ndarray:
        """Peso por recencia oficial (docs/08) respecto al GP objetivo."""
        return 0.5 ** ((self.target_idx - train["event_idx"].to_numpy()) / RECENCY_HALFLIFE)

    def quali(self) -> pd.DataFrame:
        train = self._train("quali_pos")
        if len(train) < 200:
            raise ValueError("Muy pocos eventos previos para entrenar quali.")
        train["sample_weight"] = self._recency(train)
        sim = QualiSimulator(QUALI_FEATURES_V6, n_sims=self.n_sims, seeds=ENSEMBLE_SEEDS).fit(train)
        out = self.target[["abbr", "quali_pos"]].copy()
        out["pred_score"] = sim.predict(self.target)
        out["pred_pos"] = out["pred_score"].rank(method="first").astype(int)
        out = out.merge(sim.probabilities(self.target), on="abbr")
        self._calibrate_quali(out)
        return out.sort_values("pred_pos").reset_index(drop=True)

    def _calibrate_quali(self, out: pd.DataFrame) -> None:
        """Capa Platt adoptada (docs/13) para pole y 1ª fila, ajustada con el
        histórico de backtest guardado (solo eventos anteriores al objetivo).
        Refrescar con scripts/21_calibration.py --regen tras cada GP."""
        from f1pred.config import PROCESSED_DIR
        from f1pred.models.calibrate import apply_platt, fit_platt

        path = PROCESSED_DIR / "experiments" / "qsim_probs_official.parquet"
        if not path.exists():
            return
        hist = pd.read_parquet(path)
        past = hist[
            (hist["year"] < self.year)
            | ((hist["year"] == self.year) & (hist["event_idx"] < self.target_idx))
        ]
        for key, cutoff in (("pole", 1), ("front_row", 2)):
            model = fit_platt(past, key)
            out[f"p_{key}"] = apply_platt(model, out[f"p_{key}"].to_numpy(), cutoff)

    def race(self) -> pd.DataFrame:
        if self.target["grid_pos"].isna().all():
            raise ValueError("Aún no hay quali/parrilla para este GP; predice la quali primero.")
        train = self._train("race_pos")
        if len(train) < 200:
            raise ValueError("Muy pocos eventos previos para entrenar carrera.")
        train["sample_weight"] = (
            train["green_frac"].clip(lower=0.3).fillna(1.0) * self._recency(train)
        )
        tgt = self.target.copy()
        tgt["target"] = tgt["race_pos"]  # NaN si la carrera no se ha corrido
        sim = RaceSimulator(RACE_FEATURES_V4, CATEGORICAL, n_sims=self.n_sims, seeds=ENSEMBLE_SEEDS).fit(train)
        out = sim.probabilities(tgt)
        # blend de podio adoptado (docs/14): 60% sim + 40% baseline de parrilla
        from f1pred.models.calibrate import PODIUM_BLEND_ALPHA
        from f1pred.models.sim_backtest import _grid_baseline

        base = _grid_baseline(train, tgt, cutoff=3)
        out["p_podium"] = (
            PODIUM_BLEND_ALPHA * out["p_podium"].to_numpy()
            + (1 - PODIUM_BLEND_ALPHA) * base
        )
        self._calibrate_race(out)
        return out.sort_values("e_pos").reset_index(drop=True)

    def _calibrate_race(self, out: pd.DataFrame) -> None:
        """Capa Platt de carrera adoptada (docs/15): victoria sobre la prob
        cruda del sim; podio sobre la prob YA blendeada (misma composición que
        se midió: blend → Platt). Puntos queda sin capa (vetado por holdout).
        Historia: sim_probs_official.parquet, solo eventos pasados."""
        from f1pred.config import PROCESSED_DIR
        from f1pred.models.calibrate import PODIUM_BLEND_ALPHA, apply_platt, fit_platt_xy

        path = PROCESSED_DIR / "experiments" / "sim_probs_official.parquet"
        if not path.exists():
            return
        hist = pd.read_parquet(path)
        past = hist[
            (hist["year"] < self.year)
            | ((hist["year"] == self.year) & (hist["event_idx"] < self.target_idx))
        ]
        m_win = fit_platt_xy(past["p_win"].to_numpy(), past["y_win"].to_numpy())
        out["p_win"] = apply_platt(m_win, out["p_win"].to_numpy(), cutoff=1)
        p_hist = (
            PODIUM_BLEND_ALPHA * past["p_podium"].to_numpy()
            + (1 - PODIUM_BLEND_ALPHA) * past["base_podium"].to_numpy()
        )
        m_pod = fit_platt_xy(p_hist, past["y_podium"].to_numpy())
        out["p_podium"] = apply_platt(m_pod, out["p_podium"].to_numpy(), cutoff=3)
