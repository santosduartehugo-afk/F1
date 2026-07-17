"""Tabla maestra: una fila por (year, round, driver) con targets e identidad.

Orden de sesiones por formato (verificado en el EDA, doc §1):
- conventional:        FP1 FP2 FP3 | Q | R
- sprint (2022):       FP1 | Q | FP2 Sprint | R      <- Q el viernes, ANTES de FP2
- sprint_shootout(23): FP1 | Q | SQ Sprint | R       <- Q el viernes
- sprint_qualifying:   FP1 SQ Sprint | Q | R (2024+) <- Q el sábado, tras la Sprint

De ahí salen las listas de sesiones legítimas (sin leakage) para cada target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.data import loaders

# FPs utilizables para predecir la QUALI, en orden de preferencia (fallback)
PRE_QUALI_FP = {
    "conventional": ["FP3", "FP2", "FP1"],
    "sprint": ["FP1"],
    "sprint_shootout": ["FP1"],
    "sprint_qualifying": ["FP1"],
}
# FPs utilizables para predecir la CARRERA
PRE_RACE_FP = {
    "conventional": ["FP3", "FP2", "FP1"],
    "sprint": ["FP2", "FP1"],  # la FP2 de 2022 era el sábado, post-Q pero pre-R
    "sprint_shootout": ["FP1"],
    "sprint_qualifying": ["FP1"],
}
# Formatos donde la Sprint y la SQ ocurren ANTES de la Q del GP
SPRINT_BEFORE_QUALI = {"sprint_qualifying"}
# Tabla puente de rebrands (EDA §1): la historia del equipo cruza los renombres.
# Cadena Hinwil: alfa (≤2023) → sauber (2024-25) → audi (2026) — todo a 'audi'.
# OJO: cadillac (2026) sí es equipo nuevo de verdad, sin historia que heredar.
TEAM_REBRANDS = {"alfa": "audi", "sauber": "audi", "alphatauri": "rb"}


def _seconds(s: pd.Series) -> pd.Series:
    return s.dt.total_seconds()


def _results_by_code(sessions: pd.DataFrame, code: str) -> pd.DataFrame:
    return loaders.load_table("results", sessions=sessions[sessions["code"] == code])


def _drop_blank_driver(df: pd.DataFrame) -> pd.DataFrame:
    ok = df["driver_id"].notna() & ~df["driver_id"].astype(str).str.strip().isin(["nan", ""])
    return df[ok].reset_index(drop=True)


# Columnas del frame base `race` (para construir un GP pendiente con outcomes NaN)
_RACE_COLS = [
    "year", "round", "event", "event_format", "driver_id", "team_id", "abbr",
    "driver_number", "race_pos", "grid_pos", "classified_pos", "race_status",
    "points", "is_dnf", "pit_lane_start",
]


def _pending_base(sessions: pd.DataFrame, year: int, round_: int) -> pd.DataFrame | None:
    """Filas base de un GP cuya carrera aún no se ha corrido. Roster e identidad
    de la Q (si ya se clasificó) o de la mejor FP disponible; parrilla aproximada
    del orden de quali (NaN si aún no hay quali). Outcomes de carrera = NaN."""
    ev = sessions[(sessions["year"] == year) & (sessions["round"] == round_)]
    if ev.empty:
        return None
    for code in ("Q", "FP3", "FP2", "FP1"):
        sub = ev[ev["code"] == code]
        if sub.empty:
            continue
        r = _drop_blank_driver(
            _results_by_code(ev, code).rename(columns={"DriverId": "driver_id"})
        )
        if r.empty:
            continue
        grid = r["Position"].to_numpy(dtype=float) if code == "Q" else np.nan
        base = pd.DataFrame(
            {
                "year": year,
                "round": round_,
                "event": r["event"].to_numpy(),
                "event_format": r["event_format"].to_numpy(),
                "driver_id": r["driver_id"].to_numpy(),
                "team_id": r["TeamId"].replace(TEAM_REBRANDS).to_numpy(),
                "abbr": r["Abbreviation"].to_numpy(),
                "driver_number": r["DriverNumber"].astype(str).to_numpy(),
                "race_pos": np.nan,
                "grid_pos": grid,
                "classified_pos": np.nan,
                "race_status": np.nan,
                "points": np.nan,
                "is_dnf": np.nan,
                "pit_lane_start": 0,
            }
        )
        return base[_RACE_COLS]
    return None


def build_master(
    seasons: list[int] | None = None, pending: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Master con identidad, targets y resultados por sesión del finde.

    `pending=(year, round)` añade un GP cuya carrera aún no se ha corrido (para
    predicción en directo): se construye desde la Q/FP disponibles, con outcomes
    de carrera NaN, de modo que las features retardadas se computen para él."""
    seasons_ext = seasons
    if pending is not None and seasons is not None and pending[0] not in seasons:
        seasons_ext = sorted(set(seasons) | {pending[0]})
    sessions = loaders.scan_sessions(seasons=seasons_ext)
    if sessions.empty:
        raise RuntimeError("No hay sesiones exportadas en data/raw (¿descarga en curso?)")

    key = ["year", "round", "driver_id"]

    # --- Carrera: base del master (identidad + target de carrera) ---
    r = _results_by_code(sessions, "R")
    race = pd.DataFrame(
        {
            "year": r["year"],
            "round": r["round"],
            "event": r["event"],
            "event_format": r["event_format"],
            "driver_id": r["DriverId"],
            "team_id": r["TeamId"].replace(TEAM_REBRANDS),
            "abbr": r["Abbreviation"],
            "driver_number": r["DriverNumber"].astype(str),
            "race_pos": r["Position"],
            "grid_pos": r["GridPosition"],
            "classified_pos": r["ClassifiedPosition"],
            "race_status": r["Status"],
            "points": r["Points"],
        }
    )
    # Filas fantasma con DriverId vacío/'nan' (frecuentes en datos 2018-2021 y
    # algún evento suelto): romperían los índices y joins aguas abajo. Fuera ya.
    race = _drop_blank_driver(race)
    # DNF robusto entre eras: Status viene granular tipo-ergast en temporadas
    # pasadas ('Power Unit', 'Accident'...) y grueso ('Retired') solo en las
    # cargadas de livetiming. ClassifiedPosition=='R' cubre ambas (50/50 DNFs
    # verificados, 0 falsos positivos). DNS/withdrawn ('W', race_pos NaN) queda
    # NaN y no cuenta en las tasas rolling.
    is_ret = race["classified_pos"].astype(str).str.strip().eq("R")
    race["is_dnf"] = np.where(race["race_pos"].notna(), is_ret.astype(float), np.nan)

    # GridPosition==0 codifica salida desde pit lane (convención FastF1/Ergast):
    # no es una casilla mejor que la pole, es salir detrás del último. Se
    # recodifica al fondo de parrilla y se conserva la señal en un flag.
    pit = race["grid_pos"].eq(0)
    race["pit_lane_start"] = pit.astype(int)
    n_start = race.groupby(["year", "round"])["grid_pos"].transform("size")
    race.loc[pit, "grid_pos"] = n_start[pit]

    # GP pendiente (carrera sin correr): añadir su base desde Q/FP
    if pending is not None:
        yr, rd = pending
        exists = ((race["year"] == yr) & (race["round"] == rd)).any()
        if not exists:
            pb = _pending_base(sessions, yr, rd)
            if pb is not None:
                race = pd.concat([race, pb], ignore_index=True)

    # --- Quali: target de quali + tiempos por segmento ---
    q = _results_by_code(sessions, "Q")
    if not q.empty:
        q_best = pd.concat(
            [_seconds(q["Q1"]), _seconds(q["Q2"]), _seconds(q["Q3"])], axis=1
        ).min(axis=1)
        quali = pd.DataFrame(
            {
                "year": q["year"],
                "round": q["round"],
                "driver_id": q["DriverId"],
                "quali_pos": q["Position"],
                "quali_best_s": q_best,
                # identidad de respaldo para pilotos que no corrieron el domingo
                "event": q["event"],
                "event_format": q["event_format"],
                "team_id": q["TeamId"].replace(TEAM_REBRANDS),
                "abbr": q["Abbreviation"],
                "driver_number": q["DriverNumber"].astype(str),
            }
        )
        quali = _drop_blank_driver(quali)
    else:
        quali = pd.DataFrame(
            columns=key
            + ["quali_pos", "quali_best_s", "event", "event_format", "team_id", "abbr", "driver_number"]
        )

    master = race.merge(
        quali[key + ["quali_pos", "quali_best_s"]], on=key, how="outer"
    )
    # Rellenar identidad de filas solo-quali (DNS del domingo)
    only_q = master["event"].isna()
    if only_q.any() and not quali.empty:
        fill_cols = ["event", "event_format", "team_id", "abbr", "driver_number"]
        fill = quali.set_index(key)[fill_cols]
        idx = pd.MultiIndex.from_frame(master.loc[only_q, key])
        for col in fill_cols:
            master.loc[only_q, col] = fill[col].reindex(idx).to_numpy()

    # --- Sprint y Sprint Quali (si existen) ---
    for code, col in (("S", "sprint_pos"), ("SQ", "sq_pos")):
        s = _results_by_code(sessions, code)
        if s.empty:
            master[col] = np.nan
            continue
        sub = pd.DataFrame(
            {
                "year": s["year"],
                "round": s["round"],
                # DriverId llega como '' en sesiones SQ (sin endpoint ergast);
                # el dorsal por evento es la clave fiable aquí
                "driver_number": s["DriverNumber"].astype(str),
                col: s["Position"],
            }
        )
        master = master.merge(sub, on=["year", "round", "driver_number"], how="left")

    # --- Gap de quali a pole y al compañero (se usan retardados en rolling) ---
    pole = master.groupby(["year", "round"])["quali_best_s"].transform("min")
    master["quali_gap_pct"] = (master["quali_best_s"] - pole) / pole * 100
    team_mean = master.groupby(["year", "round", "team_id"])["quali_gap_pct"].transform("mean")
    n_team = master.groupby(["year", "round", "team_id"])["quali_gap_pct"].transform("count")
    # delta vs el compañero: solo definido con 2 coches con tiempo
    master["teammate_quali_delta"] = np.where(
        n_team == 2, 2 * (master["quali_gap_pct"] - team_mean), np.nan
    )

    # --- Orden cronológico global de eventos ---
    sched = loaders.load_ergast("schedule", seasons=seasons)
    if not sched.empty:
        dates = sched[["season", "RoundNumber", "EventDate"]].rename(
            columns={"season": "year", "RoundNumber": "round", "EventDate": "event_date"}
        )
        master = master.merge(dates, on=["year", "round"], how="left")
    else:
        master["event_date"] = pd.NaT
    # fallback si falta schedule: orden (year, round) es cronológico dentro de año
    order_key = master[["year", "round"]].apply(tuple, axis=1)
    master["event_idx"] = order_key.rank(method="dense").astype(int)
    master = master.sort_values(["event_idx", "driver_id"]).reset_index(drop=True)

    master["sprint_flag"] = (master["event_format"] != "conventional").astype(int)
    return master
