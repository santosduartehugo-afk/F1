"""Backtest walk-forward del simulador Monte Carlo con scoring probabilístico.

Métricas: Brier score y log-loss de P(podio)/P(puntos)/P(victoria), comparados
con un baseline honesto (probabilidad en función SOLO de la parrilla, estimada
con regresión logística sobre las carreras pasadas). Reporta también el Spearman
de la posición esperada (debe conservar el nivel del modelo puntual) y una curva
de calibración.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from f1pred.models.simulator import POINTS_TOP, RaceSimulator

TARGETS = {"podium": 3, "points": POINTS_TOP, "win": 1}


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _grid_baseline(train: pd.DataFrame, test: pd.DataFrame, cutoff: int) -> np.ndarray:
    """P(target<=cutoff | grid_pos) por logística sobre carreras pasadas."""
    y = (train["target"] <= cutoff).astype(int).to_numpy()
    if y.sum() < 5 or y.mean() == 1.0:
        return np.full(len(test), float(y.mean()))
    m = LogisticRegression(max_iter=1000)
    m.fit(train[["grid_pos"]].fillna(20), y)
    return m.predict_proba(test[["grid_pos"]].fillna(20))[:, 1]


def simulate_backtest(
    ds: pd.DataFrame,
    pace_features: list[str],
    categorical: list[str],
    min_train_events: int = 25,
    n_sims: int = 4000,
    seed: int = 42,
    recency_halflife: float | None = None,
    **sim_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (probs_por_piloto, metricas_por_carrera). sim_kwargs se pasan
    a RaceSimulator (circuit_sigma, t_dof, team_dnf_rho...).
    recency_halflife: decaimiento del peso por antigüedad respecto al evento de
    test (misma semántica que en baseline.walk_forward)."""
    ds = ds.sort_values("event_idx").reset_index(drop=True).copy()
    for c in categorical:
        if c in ds.columns:
            ds[c] = ds[c].astype("category")
    events = np.sort(ds["event_idx"].unique())

    probs, race_rows = [], []
    for e in events[min_train_events:]:
        train = ds[ds["event_idx"] < e]
        test = ds[ds["event_idx"] == e]
        if len(test) < 10 or len(train) < 200:
            continue
        if recency_halflife:
            train = train.copy()
            rec = 0.5 ** ((e - train["event_idx"]) / recency_halflife)
            base_w = train["sample_weight"] if "sample_weight" in train.columns else 1.0
            train["sample_weight"] = base_w * rec
        sim = RaceSimulator(
            pace_features, categorical, n_sims=n_sims, seed=seed, **sim_kwargs
        ).fit(train)
        pr = sim.probabilities(test).reset_index(drop=True)
        for key, cutoff in TARGETS.items():
            pr[f"base_{key}"] = _grid_baseline(train, test, cutoff)
            pr[f"y_{key}"] = (pr["actual"] <= cutoff).astype(int)
        pr["event_idx"] = int(e)
        pr["year"] = int(test["year"].iloc[0])
        probs.append(pr)

        rho = spearmanr(pr["actual"], pr["e_pos"].rank(method="first")).statistic
        oa, op = np.argsort(pr["actual"].to_numpy()), np.argsort(pr["e_pos"].to_numpy())
        race_rows.append(
            {
                "event_idx": int(e),
                "year": int(test["year"].iloc[0]),
                "event": test["event"].iloc[0],
                "spearman": rho,
                "podium_hits": len(set(oa[:3]) & set(op[:3])),
                "winner_hit": int(oa[0] == op[0]),
            }
        )
    return pd.concat(probs, ignore_index=True), pd.DataFrame(race_rows)


def score(probs: pd.DataFrame) -> pd.DataFrame:
    """Brier y log-loss del simulador vs baseline de parrilla, por objetivo."""
    rows = []
    for key in TARGETS:
        y = probs[f"y_{key}"].to_numpy()
        rows.append(
            {
                "target": key,
                "base_rate": round(float(y.mean()), 3),
                "brier_sim": round(_brier(probs[f"p_{key}"].to_numpy(), y), 4),
                "brier_grid": round(_brier(probs[f"base_{key}"].to_numpy(), y), 4),
                "logloss_sim": round(_logloss(probs[f"p_{key}"].to_numpy(), y), 4),
                "logloss_grid": round(_logloss(probs[f"base_{key}"].to_numpy(), y), 4),
            }
        )
    return pd.DataFrame(rows)


def calibration(probs: pd.DataFrame, key: str = "podium", bins: int = 5) -> pd.DataFrame:
    """Curva de fiabilidad: prob. predicha media vs frecuencia observada."""
    p, y = probs[f"p_{key}"].to_numpy(), probs[f"y_{key}"].to_numpy()
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append(
            {
                "bin": b,
                "n": int(m.sum()),
                "p_pred": round(float(p[m].mean()), 3),
                "freq_obs": round(float(y[m].mean()), 3),
            }
        )
    return pd.DataFrame(rows)
