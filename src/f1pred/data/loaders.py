"""Lectura de data/raw: sesiones exportadas por 02_download_all.py y tablas ergast.

Tolerante a descargas parciales: solo considera sesiones con _meta.json
status='ok', así que puede usarse mientras la descarga masiva sigue corriendo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from f1pred.config import RAW_DIR

SESSION_TABLES = (
    "laps",
    "results",
    "weather",
    "race_control",
    "track_status",
    "session_status",
)


def scan_sessions(
    seasons: list[int] | None = None,
    codes: list[str] | None = None,
    only_ok: bool = True,
) -> pd.DataFrame:
    """Una fila por sesión exportada: year, round, event, event_format, code, path."""
    rows = []
    for meta_path in sorted(RAW_DIR.glob("[12][0-9][0-9][0-9]/*/*/_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        task = meta.get("task", {})
        if only_ok and meta.get("status") != "ok":
            continue
        if seasons is not None and task.get("year") not in seasons:
            continue
        if codes is not None and task.get("code") not in codes:
            continue
        rows.append(
            {
                "year": task.get("year"),
                "round": task.get("round"),
                "event": task.get("event"),
                "event_format": task.get("event_format"),
                "session_name": task.get("session_name"),
                "code": task.get("code"),
                "path": str(meta_path.parent),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["year", "round", "code"]).reset_index(drop=True)


def load_table(
    table: str,
    codes: list[str] | None = None,
    seasons: list[int] | None = None,
    sessions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Concatena `{table}.parquet` de las sesiones seleccionadas.

    Añade columnas year/round/event/event_format/code para poder agrupar.
    `sessions` permite pasar un scan_sessions() ya filtrado (evita re-escanear).
    """
    if table not in SESSION_TABLES:
        raise ValueError(f"Tabla desconocida '{table}'; opciones: {SESSION_TABLES}")
    if sessions is None:
        sessions = scan_sessions(seasons=seasons, codes=codes)
    frames = []
    for row in sessions.itertuples(index=False):
        p = Path(row.path) / f"{table}.parquet"
        if not p.exists():  # sesión sin esa tabla (p.ej. sin race control)
            continue
        df = pd.read_parquet(p)
        df["year"] = row.year
        df["round"] = row.round
        df["event"] = row.event
        df["event_format"] = row.event_format
        df["code"] = row.code
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_ergast(kind: str, seasons: list[int] | None = None) -> pd.DataFrame:
    """Concatena una tabla ergast por temporada: schedule, race_results,
    qualifying_results o sprint_results."""
    frames = []
    for year_dir in sorted((RAW_DIR / "ergast").glob("[12][0-9][0-9][0-9]")):
        year = int(year_dir.name)
        if seasons is not None and year not in seasons:
            continue
        p = year_dir / f"{kind}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if "season" not in df.columns:
            df["season"] = year
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
