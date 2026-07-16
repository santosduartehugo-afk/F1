"""Features retardadas: SOLO información de eventos anteriores al actual.

Todas usan shift(1) dentro del grupo ordenado por event_idx, así que el evento
actual nunca contribuye a su propia feature (anti-leakage estructural).

Excepción deliberada y legítima: sprint_pace_delta es del evento ACTUAL porque
la Sprint se corre antes de la carrera del domingo (en todos los formatos) —
es información pre-carrera, no outcome.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.data import loaders
from f1pred.features.fp_form import _bool_or_false

HALFLIFE_EVENTS = 2.0   # semivida de la media exponencial, en eventos
DNF_WINDOW = 10         # ventana de la tasa de DNF
WET_MIN_LAPS = 5        # vueltas limpias en mojado mínimas por piloto/evento
WET_MIN_DRIVERS = 10    # pilotos con dato mínimos para puntuar un evento mojado


def _lagged_ewm(df: pd.DataFrame, by: str, col: str) -> pd.Series:
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).ewm(halflife=HALFLIFE_EVENTS, min_periods=1).mean()
    )


def _lagged_roll_mean(df: pd.DataFrame, by: str, col: str, window: int) -> pd.Series:
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )


def _lagged_expanding(df: pd.DataFrame, by, col: str) -> pd.Series:
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )


def _pace_by_event(
    laps: pd.DataFrame,
    out_col: str,
    wet_only: bool = False,
    min_laps: int = 1,
    min_drivers: int = 0,
) -> pd.DataFrame:
    """Delta % de la mediana de vueltas limpias vs el mejor del evento.

    Con wet_only, solo vueltas en INTERMEDIATE/WET (proxy de pista mojada según
    el EDA §5: el compuesto es el mejor detector del estado real de pista).
    """
    cols = ["year", "round", "driver_number", out_col]
    if laps.empty:
        return pd.DataFrame(columns=cols)
    lap_s = laps["LapTime"].dt.total_seconds()
    clean = (
        laps["IsAccurate"].fillna(False).astype(bool).to_numpy()
        & ~_bool_or_false(laps["Deleted"]).to_numpy()
        & lap_s.notna().to_numpy()
    )
    if wet_only:
        clean &= laps["Compound"].isin(["INTERMEDIATE", "WET"]).to_numpy()
    df = pd.DataFrame(
        {
            "year": laps["year"],
            "round": laps["round"],
            "driver_number": laps["DriverNumber"].astype(str),
            "lap_s": lap_s,
        }
    )[clean]
    if df.empty:
        return pd.DataFrame(columns=cols)
    med = (
        df.groupby(["year", "round", "driver_number"])["lap_s"]
        .agg(median_s="median", n="size")
        .reset_index()
    )
    med = med[med["n"] >= min_laps]
    if min_drivers:
        n_drv = med.groupby(["year", "round"])["driver_number"].transform("size")
        med = med[n_drv >= min_drivers]
    if med.empty:
        return pd.DataFrame(columns=cols)
    best = med.groupby(["year", "round"])["median_s"].transform("min")
    med[out_col] = (med["median_s"] - best) / best * 100
    return med[cols]


def add_rolling_features(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    master = master.sort_values(["event_idx", "driver_id"]).reset_index(drop=True)

    # --- Ritmos por evento desde laps ---
    laps_r = loaders.load_table("laps", codes=["R"], seasons=seasons)
    # race_pace_delta del evento actual es OUTCOME: solo se usa retardado
    pace = _pace_by_event(laps_r, "race_pace_delta")
    # wet_pace_delta: ídem, pero solo vueltas INTER/WET (eventos mojados)
    wet = _pace_by_event(
        laps_r, "wet_pace_delta", wet_only=True, min_laps=WET_MIN_LAPS, min_drivers=WET_MIN_DRIVERS
    )
    # sprint_pace_delta: la Sprint es PRE-carrera en todos los formatos → legítimo
    laps_s = loaders.load_table("laps", codes=["S"], seasons=seasons)
    sprint = _pace_by_event(laps_s, "sprint_pace_delta")

    for extra in (pace, wet, sprint):
        master = master.merge(extra, on=["year", "round", "driver_number"], how="left")

    # --- Nivel piloto ---
    master["grid_gain"] = master["grid_pos"] - master["race_pos"]
    master["form_race_pos"] = _lagged_ewm(master, "driver_id", "race_pos")
    master["form_quali_pos"] = _lagged_ewm(master, "driver_id", "quali_pos")
    master["form_quali_gap"] = _lagged_ewm(master, "driver_id", "quali_gap_pct")
    master["form_teammate_qdelta"] = _lagged_ewm(master, "driver_id", "teammate_quali_delta")
    master["form_race_pace"] = _lagged_ewm(master, "driver_id", "race_pace_delta")
    master["form_racecraft"] = _lagged_roll_mean(master, "driver_id", "grid_gain", DNF_WINDOW)
    master["dnf_rate_driver"] = _lagged_roll_mean(master, "driver_id", "is_dnf", DNF_WINDOW)
    # habilidad en mojado: expanding (los eventos mojados son escasos, ~4-6/año)
    master["wet_skill_prior"] = _lagged_expanding(master, "driver_id", "wet_pace_delta")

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
        master[dst] = _lagged_expanding(master, ["driver_id", "event"], src)
    master["hist_team_race_pos"] = _lagged_expanding(master, ["team_id", "event"], "race_pos")

    # --- Priors de circuito: caos (SC) y reordenación en pista ---
    # green_frac llega del contexto (build lo mergea antes); es outcome del
    # evento actual, así que solo se usa su histórico en el mismo circuito.
    if "green_frac" in master.columns:
        ev = (
            master.groupby("event_idx", sort=False)
            .agg(
                event=("event", "first"),
                ev_green=("green_frac", "first"),
                ev_reorder=("grid_gain", lambda s: s.abs().mean()),
            )
            .reset_index()
            .sort_values("event_idx")
        )
        ev["circuit_sc_prior"] = _lagged_expanding(ev, "event", "ev_green")
        ev["circuit_reorder_prior"] = _lagged_expanding(ev, "event", "ev_reorder")
        master = master.merge(
            ev[["event_idx", "circuit_sc_prior", "circuit_reorder_prior"]],
            on="event_idx",
            how="left",
        )

    return master
