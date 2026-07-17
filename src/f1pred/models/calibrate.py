"""Recalibración rolling de las probabilidades de los simuladores (v12).

Hallazgo (auditoría docs/13): el simulador es sistemáticamente infraconfiado
con los favoritos — favorito de carrera p_win 0.36 vs 55% real; pendiente de
recalibración logística ~1.7 out-of-sample. Ni la sigma por régimen ni la
sigma por rango lo corrigen (medido): el desajuste vive en el espacio de
probabilidades, no en el de posiciones → capa Platt post-simulador.

Anti-leakage: rolling — la calibración aplicada al evento e se ajusta SOLO con
los (p, y) de eventos anteriores. Tras calibrar, se renormaliza dentro del
evento para que sum(p) = tamaño del objetivo (1 para victoria, 3 podio...):
la coherencia de libro de apuestas se conserva.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-4

# Blend adoptado (scripts/22, docs/14): en PODIO, 60% simulador + 40% logístico
# de solo-parrilla mejora dev y holdout (el sim pierde contra la parrilla en
# carreras caóticas; el blend se queda lo mejor de ambos). En victoria y
# puntos el simulador solo es mejor — no se blendea.
PODIUM_BLEND_ALPHA = 0.60


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt_xy(p: np.ndarray, y: np.ndarray) -> LogisticRegression | None:
    """Ajusta la capa Platt sobre arrays (p, y) de un histórico."""
    if len(np.unique(y)) < 2 or len(y) < 300:
        return None
    m = LogisticRegression(max_iter=1000)
    m.fit(_logit(p).reshape(-1, 1), y)
    return m


def fit_platt(probs: pd.DataFrame, key: str) -> LogisticRegression | None:
    """Ajusta la capa Platt de un objetivo sobre un histórico de (p, y)."""
    return fit_platt_xy(probs[f"p_{key}"].to_numpy(), probs[f"y_{key}"].to_numpy())


def apply_platt(model: LogisticRegression | None, p: np.ndarray, cutoff: int) -> np.ndarray:
    """Aplica la capa y renormaliza dentro del evento (sum = tamaño objetivo)."""
    if model is None:
        return p
    p_cal = model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
    s = p_cal.sum()
    return np.clip(p_cal * (cutoff / s), 0, 1) if s > 0 else p


def rolling_platt(
    probs: pd.DataFrame,
    targets: dict[str, int],
    min_events: int = 30,
) -> pd.DataFrame:
    """Añade columnas p_<k>_cal. probs necesita event_idx, p_<k>, y_<k>."""
    out = probs.sort_values("event_idx").reset_index(drop=True).copy()
    for key, cutoff in targets.items():
        p_raw = out[f"p_{key}"].to_numpy()
        y = out[f"y_{key}"].to_numpy()
        cal = p_raw.copy()
        events = out["event_idx"].unique()
        for e in events:
            past = out["event_idx"] < e
            cur = (out["event_idx"] == e).to_numpy()
            if out.loc[past, "event_idx"].nunique() < min_events:
                continue
            X = _logit(p_raw[past.to_numpy()]).reshape(-1, 1)
            m = LogisticRegression(max_iter=1000)
            m.fit(X, y[past.to_numpy()])
            p_cal = m.predict_proba(_logit(p_raw[cur]).reshape(-1, 1))[:, 1]
            # renormalizar: dentro del evento deben sumar el tamaño del objetivo
            s = p_cal.sum()
            if s > 0:
                p_cal = np.clip(p_cal * (cutoff / s), 0, 1)
            cal[cur] = p_cal
        out[f"p_{key}_cal"] = cal
    return out
