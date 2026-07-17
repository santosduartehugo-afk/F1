"""Features de similitud entre circuitos (v11).

Idea (usuario): el prior de sede usa una edición por año — dato escaso. Pero
"cómo te va en circuitos PARECIDOS a este" usa todo el histórico, ponderado por
parecido. Cada circuito se caracteriza SOLO con nuestros datos:

  - st_med:   velocidad punta mediana del evento (carácter drag/velocidad)
  - qlap_med: tiempo de vuelta limpia mediano de quali (longitud/velocidad media)
  - reorder:  media de |parrilla − llegada| (¿se adelanta o es procesión?)
  - sc:       hubo safety car (caos)

Perfil de circuito = media de sus ediciones PASADAS (walk-forward: el perfil
usado en el evento e se calcula solo con eventos < e). Similitud = kernel
gaussiano sobre el perfil estandarizado, con ancho de banda adaptativo (mediana
de distancias). Peso final de cada evento pasado = similitud(su circuito,
circuito objetivo) × recencia 0.5^(antigüedad/22).

Features (todas retardadas por construcción — solo eventos < e):
  - sim_driver_quali_delta: media ponderada de dev_quali_vs_form del piloto
  - sim_driver_race_delta:  ídem con dev_race_vs_form
  - sim_team_race_delta:    ídem con dev_team_vs_form (nivel equipo)
  - sim_team_pace:          ídem con team_pace_ev (ritmo % del coche)

Un circuito sin ediciones pasadas (Madrid 2026) no tiene perfil → NaN, igual
que los priors de sede. El mismo circuito tiene similitud 1: estas features
GENERALIZAN el prior de sede (sus ediciones pesan al máximo, las parecidas
algo menos, las opuestas casi nada).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.data import loaders

RECENCY_HALFLIFE = 22.0  # coherente con el peso oficial (docs/08)
METRICS = ["st_med", "qlap_med", "reorder", "sc"]
MIN_PAST_EVENTS = 10
MIN_CIRCUITS = 5

SIM_FEATURES = {
    "sim_driver_quali_delta": ("dev_quali_vs_form", "driver_id"),
    "sim_driver_race_delta": ("dev_race_vs_form", "driver_id"),
    "sim_team_race_delta": ("dev_team_vs_form", "team_id"),
    "sim_team_pace": ("team_pace_ev", "team_id"),
}


def event_metrics(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    """Métricas de carácter por evento (una fila por event_idx)."""
    laps_q = loaders.load_table("laps", codes=["Q"], seasons=seasons)
    st = (
        laps_q.dropna(subset=["SpeedST"])
        .groupby(["year", "round"])["SpeedST"]
        .median()
        .rename("st_med")
        .reset_index()
    )
    lap_s = laps_q["LapTime"].dt.total_seconds()
    clean = laps_q["IsAccurate"].fillna(False).astype(bool).to_numpy() & lap_s.notna().to_numpy()
    ql = (
        pd.DataFrame({"year": laps_q["year"], "round": laps_q["round"], "s": lap_s})[clean]
        .groupby(["year", "round"])["s"]
        .median()
        .rename("qlap_med")
        .reset_index()
    )
    ev = (
        master.groupby("event_idx", sort=True)
        .agg(
            year=("year", "first"),
            round=("round", "first"),
            circuit_key=("circuit_key", "first"),
            reorder=("grid_gain", lambda s: s.abs().mean()),
            sc=("had_sc", "first"),
        )
        .reset_index()
    )
    return ev.merge(st, on=["year", "round"], how="left").merge(ql, on=["year", "round"], how="left")


def circuit_similarity(prof: pd.DataFrame, target: str) -> pd.Series:
    """Similitud gaussiana de cada circuito del perfil con el objetivo."""
    z = (prof - prof.mean()) / prof.std(ddof=0).replace(0, 1.0)
    d = np.linalg.norm(z.to_numpy() - z.loc[target].to_numpy(), axis=1)
    pos = d[d > 0]
    h = float(np.median(pos)) if len(pos) else 1.0
    return pd.Series(np.exp(-(d**2) / (2 * h * h)), index=prof.index)


def add_similarity_features(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    master = master.sort_values(["event_idx", "driver_id"]).reset_index(drop=True)
    ev = event_metrics(master, seasons).sort_values("event_idx").reset_index(drop=True)
    for col in SIM_FEATURES:
        master[col] = np.nan

    for i in range(len(ev)):
        e = int(ev.loc[i, "event_idx"])
        target = ev.loc[i, "circuit_key"]
        past_ev = ev.iloc[:i]
        if len(past_ev) < MIN_PAST_EVENTS:
            continue
        prof = past_ev.groupby("circuit_key")[METRICS].mean().dropna()
        if target not in prof.index or len(prof) < MIN_CIRCUITS:
            continue
        simw = circuit_similarity(prof, target)
        w_ev = past_ev["circuit_key"].map(simw).fillna(0).to_numpy()
        w_ev = w_ev * 0.5 ** ((e - past_ev["event_idx"].to_numpy()) / RECENCY_HALFLIFE)
        wmap = dict(zip(past_ev["event_idx"].to_numpy(), w_ev))

        past = master[master["event_idx"] < e]
        w_rows = past["event_idx"].map(wmap).fillna(0.0)
        cur = master["event_idx"] == e
        for out, (src, key) in SIM_FEATURES.items():
            ok = past[src].notna() & (w_rows > 0)
            if not ok.any():
                continue
            grp = pd.DataFrame({"k": past.loc[ok, key], "wv": past.loc[ok, src] * w_rows[ok], "w": w_rows[ok]})
            agg = grp.groupby("k", observed=True).sum()
            master.loc[cur, out] = master.loc[cur, key].map(agg["wv"] / agg["w"]).to_numpy()
    return master
