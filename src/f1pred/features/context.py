"""Contexto por evento: lluvia, temperaturas y limpieza de carrera.

Anti-leakage (EDA §5-6): del stream de la carrera solo se usa lo anterior a la
salida (session_status 'Started'); el clima de quali es conocido pre-carrera; el
green_frac de la carrera es un OUTCOME y solo se usa como peso de muestra en el
train del modelo de carrera, nunca como feature.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from f1pred.data import loaders

# Dos plantillas reales verificadas ('F1 RACE' 2025, 'THIS SESSION' 2022);
# la alternancia estricta evita capturar mensajes de F2/F3 incrustados.
RAIN_RE = re.compile(r"RISK OF RAIN FOR (?:F1 RACE|THIS SESSION) IS (\d+)\s*%")


def _session_tables(path: str, *names: str) -> list[pd.DataFrame | None]:
    out = []
    for name in names:
        p = Path(path) / f"{name}.parquet"
        out.append(pd.read_parquet(p) if p.exists() else None)
    return out


def _race_window(session_status: pd.DataFrame | None):
    if session_status is None or session_status.empty:
        return None, None
    started = session_status.loc[session_status["Status"] == "Started", "Time"].min()
    finished = session_status.loc[session_status["Status"] == "Finished", "Time"].min()
    return started, finished


def _green_fraction(track_status: pd.DataFrame | None, started, finished) -> float:
    """Fracción del tiempo de carrera con pista en verde (Status '1')."""
    if track_status is None or track_status.empty or pd.isna(started) or pd.isna(finished):
        return np.nan
    total = (finished - started).total_seconds()
    if total <= 0:
        return np.nan
    ts = track_status.sort_values("Time")
    times = list(ts["Time"]) + [finished]
    statuses = ts["Status"].astype(str).tolist()
    green = 0.0
    # tramo previo al primer registro: la pista arranca en verde
    if times[0] > started:
        green += (min(times[0], finished) - started).total_seconds()
    for i, status in enumerate(statuses):
        a, b = max(times[i], started), min(times[i + 1], finished)
        dur = (b - a).total_seconds()
        if dur > 0 and status == "1":
            green += dur
    return green / total


def event_context(seasons: list[int] | None = None) -> pd.DataFrame:
    """Una fila por (year, round) con contexto pre-carrera y peso de limpieza."""
    rows = []
    r_sessions = loaders.scan_sessions(seasons=seasons, codes=["R"])
    for row in r_sessions.itertuples(index=False):
        rc, weather, track_status, session_status = _session_tables(
            row.path, "race_control", "weather", "track_status", "session_status"
        )
        started, finished = _race_window(session_status)

        rain_prob = np.nan
        if rc is not None and not rc.empty:
            for msg in rc["Message"].astype(str):
                m = RAIN_RE.search(msg)
                if m:
                    rain_prob = float(m.group(1)) / 100.0
                    break

        pre_rain_frac = pre_track_temp = np.nan
        if weather is not None and not weather.empty and pd.notna(started):
            pre = weather[weather["Time"] < started]
            if not pre.empty:
                pre_rain_frac = float(pre["Rainfall"].astype(bool).mean())
                pre_track_temp = float(pre["TrackTemp"].mean())

        had_sc = np.nan
        if track_status is not None and not track_status.empty and pd.notna(started):
            in_race = track_status[
                (track_status["Time"] >= started) & (track_status["Time"] <= finished)
            ]
            # '4'=SC, '6'=VSC (códigos verificados en el EDA §6)
            had_sc = int(in_race["Status"].astype(str).isin(["4", "6"]).any())

        rows.append(
            {
                "year": row.year,
                "round": row.round,
                "rain_prob": rain_prob,
                "pre_start_rain_frac": pre_rain_frac,
                "pre_start_track_temp": pre_track_temp,
                "green_frac": _green_fraction(track_status, started, finished),
                "had_sc": had_sc,
            }
        )
    ctx = pd.DataFrame(rows)

    # Clima de la quali (conocido pre-carrera; NO se usa en el modelo de quali)
    q_rows = []
    for row in loaders.scan_sessions(seasons=seasons, codes=["Q"]).itertuples(index=False):
        (weather,) = _session_tables(row.path, "weather")
        if weather is None or weather.empty:
            continue
        q_rows.append(
            {
                "year": row.year,
                "round": row.round,
                "q_track_temp": float(weather["TrackTemp"].mean()),
                "q_rain_any": int(weather["Rainfall"].astype(bool).any()),
            }
        )
    if q_rows:
        ctx = ctx.merge(pd.DataFrame(q_rows), on=["year", "round"], how="outer")
    else:
        ctx["q_track_temp"] = np.nan
        ctx["q_rain_any"] = np.nan

    # Lluvia en libres, por sesión (pre-quali según el formato; build aplica la cadena)
    fp_rows = []
    for row in loaders.scan_sessions(seasons=seasons, codes=["FP1", "FP2", "FP3"]).itertuples(
        index=False
    ):
        (weather,) = _session_tables(row.path, "weather")
        if weather is None or weather.empty:
            continue
        fp_rows.append(
            {
                "year": row.year,
                "round": row.round,
                "code": row.code,
                "rain": int(weather["Rainfall"].astype(bool).any()),
            }
        )
    if fp_rows:
        fp = (
            pd.DataFrame(fp_rows)
            .pivot_table(index=["year", "round"], columns="code", values="rain")
            .rename(columns={"FP1": "fp1_rain_any", "FP2": "fp2_rain_any", "FP3": "fp3_rain_any"})
            .reset_index()
        )
        ctx = ctx.merge(fp, on=["year", "round"], how="outer")
    for col in ("fp1_rain_any", "fp2_rain_any", "fp3_rain_any"):
        if col not in ctx.columns:
            ctx[col] = np.nan
    return ctx
