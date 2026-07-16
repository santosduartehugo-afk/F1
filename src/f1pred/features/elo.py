"""Ratings flotantes tipo Elo para piloto, coche y quali.

Alternativa principiada a memorizar driver_id + medias móviles de forma: cada
entidad tiene un rating que se actualiza tras cada sesión según el resultado
frente a lo esperado. Un novato entra con el rating base (prior neutro), no NaN.

Anti-leakage estructural: el valor de la feature en el evento e es el rating
ANTES de aplicar el resultado de e (se registra pre-update y luego se actualiza).

Formulación multi-jugador: dentro de una sesión, cada par (i, j) es una
comparación; i "gana" a j si termina por delante. Actualización Elo agregada
sobre todos los rivales, con K por evento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE = 1500.0
K = 12.0
SCALE = 400.0


def _elo_feature(
    master: pd.DataFrame, pos_col: str, by: str, out_col: str, k: float = K
) -> pd.Series:
    """Rating pre-evento de cada fila según el orden de `pos_col`, agrupando por
    `by` (driver_id o team_id). El resultado es una feature retardada."""
    ratings: dict[str, float] = {}
    values = np.full(len(master), np.nan)
    idx = master.index.to_numpy()

    for _, grp in master.groupby("event_idx", sort=True):
        sub = grp[[by, pos_col]].dropna()
        if by == "team_id":
            # un rating por coche pero el equipo tiene 2: promedia la posición
            # de sus coches para actualizar el rating del constructor
            sub = sub.groupby(by, as_index=False)[pos_col].mean()
        ents = sub[by].to_numpy()
        pos = sub[pos_col].to_numpy(dtype=float)
        n = len(ents)

        # feature = rating PRE-update (para todas las filas del grupo, por entidad)
        pre = {e: ratings.get(e, BASE) for e in set(grp[by].dropna())}
        gpos = np.searchsorted(idx, grp.index.to_numpy())
        values[gpos] = grp[by].map(lambda e: pre.get(e, BASE)).to_numpy()

        if n < 2:
            continue
        # actualización: S_i = nº de rivales batidos; E_i = suma de esperados
        r = np.array([ratings.get(e, BASE) for e in ents])
        # i bate a j si termina por delante: pos_i < pos_j (menor = mejor)
        actual = (pos[:, None] < pos[None, :]).sum(axis=1)  # rivales batidos
        exp = 1.0 / (1.0 + 10.0 ** ((r[None, :] - r[:, None]) / SCALE))
        np.fill_diagonal(exp, 0.0)
        expected = exp.sum(axis=1)
        new = r + k * (actual - expected)
        for e, v in zip(ents, new):
            ratings[e] = v

    return pd.Series(values, index=master.index, name=out_col)


def add_elo_features(master: pd.DataFrame) -> pd.DataFrame:
    master = master.sort_values(["event_idx", "driver_id"]).reset_index(drop=True)
    master["elo_driver"] = _elo_feature(master, "race_pos", "driver_id", "elo_driver")
    master["elo_team"] = _elo_feature(master, "race_pos", "team_id", "elo_team")
    master["elo_quali"] = _elo_feature(master, "quali_pos", "driver_id", "elo_quali")
    return master
