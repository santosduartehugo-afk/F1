"""Features retardadas: SOLO información de eventos anteriores al actual.

Todas usan shift(1) dentro del grupo ordenado por event_idx, así que el evento
actual nunca contribuye a su propia feature (anti-leakage estructural).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.data import loaders
from f1pred.features.fp_form import _bool_or_false

HALFLIFE_EVENTS = 2.0  # semivida de la media exponencial, en eventos
DNF_WINDOW = 10        # ventana de la tasa de DNF


def _lagged_ewm(df: pd.DataFrame, by: str, col: str) -> pd.Series:
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).ewm(halflife=HALFLIFE_EVENTS, min_periods=1).mean()
    )


def _lagged_roll_mean(df: pd.DataFrame, by: str, col: str, window: int) -> pd.Series:
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )


def _race_pace_by_event(seasons: list[int] | None) -> pd.DataFrame:
    """Delta % de la mediana de vueltas limpias vs el mejor del evento (por carrera)."""
    laps = loaders.load_table("laps", codes=["R"], seasons=seasons)
    if laps.empty:
        return pd.DataFrame(columns=["year", "round", "driver_number", "race_pace_delta"])
    lap_s = laps["LapTime"].dt.total_seconds()
    clean = (
        laps["IsAccurate"].fillna(False).astype(bool).to_numpy()
        & ~_bool_or_false(laps["Deleted"]).to_numpy()
        & lap_s.notna().to_numpy()
    )
    df = pd.DataFrame(
        {
            "year": laps["year"],
            "round": laps["round"],
            "driver_number": laps["DriverNumber"].astype(str),
            "lap_s": lap_s,
        }
    )[clean]
    if df.empty:
        return pd.DataFrame(columns=["year", "round", "driver_number", "race_pace_delta"])
    med = (
        df.groupby(["year", "round", "driver_number"])["lap_s"]
        .median()
        .rename("median_s")
        .reset_index()
    )
    best = med.groupby(["year", "round"])["median_s"].transform("min")
    med["race_pace_delta"] = (med["median_s"] - best) / best * 100
    return med[["year", "round", "driver_number", "race_pace_delta"]]


def add_rolling_features(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    master = master.sort_values(["event_idx", "driver_id"]).reset_index(drop=True)

    # Race pace del evento actual (outcome): se incorpora SOLO retardado
    pace = _race_pace_by_event(seasons)
    master = master.merge(pace, on=["year", "round", "driver_number"], how="left")

    # --- Nivel piloto ---
    master["grid_gain"] = master["grid_pos"] - master["race_pos"]
    master["form_race_pos"] = _lagged_ewm(master, "driver_id", "race_pos")
    master["form_quali_pos"] = _lagged_ewm(master, "driver_id", "quali_pos")
    master["form_quali_gap"] = _lagged_ewm(master, "driver_id", "quali_gap_pct")
    master["form_teammate_qdelta"] = _lagged_ewm(master, "driver_id", "teammate_quali_delta")
    master["form_race_pace"] = _lagged_ewm(master, "driver_id", "race_pace_delta")
    master["form_racecraft"] = _lagged_roll_mean(master, "driver_id", "grid_gain", DNF_WINDOW)
    master["dnf_rate_driver"] = _lagged_roll_mean(master, "driver_id", "is_dnf", DNF_WINDOW)

    # --- Nivel equipo (media de los dos coches por evento, luego retardo) ---
    team_event = (
        master.groupby(["event_idx", "team_id"], sort=False)
        .agg(
            team_race_pos=("race_pos", "mean"),
            team_quali_gap=("quali_gap_pct", "mean"),
            team_race_pace=("race_pace_delta", "mean"),
            team_dnf=("is_dnf", "mean"),
        )
        .reset_index()
        .sort_values("event_idx")
    )
    team_event["form_team_race_pos"] = _lagged_ewm(team_event, "team_id", "team_race_pos")
    team_event["form_team_quali_gap"] = _lagged_ewm(team_event, "team_id", "team_quali_gap")
    team_event["form_team_race_pace"] = _lagged_ewm(team_event, "team_id", "team_race_pace")
    team_event["dnf_rate_team"] = _lagged_roll_mean(team_event, "team_id", "team_dnf", DNF_WINDOW)
    master = master.merge(
        team_event[
            [
                "event_idx",
                "team_id",
                "form_team_race_pos",
                "form_team_quali_gap",
                "form_team_race_pace",
                "dnf_rate_team",
            ]
        ],
        on=["event_idx", "team_id"],
        how="left",
    )

    # --- Histórico en el circuito (mismo EventName, eventos estrictamente previos) ---
    for src, dst in (("race_pos", "hist_driver_race_pos"), ("quali_pos", "hist_driver_quali_pos")):
        master[dst] = master.groupby(["driver_id", "event"], sort=False)[src].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
    master["hist_team_race_pos"] = master.groupby(["team_id", "event"], sort=False)[
        "race_pos"
    ].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())

    return master
