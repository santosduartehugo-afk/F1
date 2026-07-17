"""Pronóstico meteorológico pre-carrera desde open-meteo (archivo de pronósticos).

Información EXTERNA: la debilidad nº1 medida del modelo es la lluvia, y FastF1
no trae pronósticos. Open-Meteo archiva las salidas de sus modelos (Historical
Forecast API, cobertura ~2021-03 en adelante).

ADVERTENCIA (revisión adversarial v6): la Historical Forecast API cose las
primeras horas de cada run sucesivo en una serie continua, así que para fechas
pasadas esto es CUASI-OBSERVACIÓN, no un pronóstico pre-carrera: las horas +1..+3
de la ventana provienen de runs inicializados DURANTE la carrera, y a lead ~0h
la precipitación asimila radar. Por eso estas columnas NO son features válidas
del modelo de ranking en backtest (leakage; el experimento v6_fcst lo confirmó
inservible incluso con esa ventaja). Uso legítimo: fallback de mojado del
simulador para un GP FUTURO, donde el fetch se hace antes de la carrera y la API
devuelve el pronóstico corto vigente de verdad. Si algún día se quiere la feature
en backtest, usar la Previous Runs API (lead >= 1 día).

Cada fila lleva fetch_date: descargada antes de la carrera = pronóstico genuino;
descargada después = cuasi-observación (no distinguibles de otro modo).

Fuentes: jolpica races.json (lat/lon + hora de salida UTC, 1 llamada/año) y
open-meteo (1 llamada/carrera). Todo cacheado en data/raw/ext/.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd
import requests

from f1pred.config import RAW_DIR

EXT_DIR = RAW_DIR / "ext"
META_PATH = EXT_DIR / "race_meta.json"
FCST_PATH = EXT_DIR / "forecasts.parquet"

OM_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WINDOW_H = 3  # ventana de pronóstico: hora de salida .. +3h (duración de carrera)


def fetch_race_meta(years: list[int], throttle: float = 1.0) -> dict:
    """{(year, round): {lat, lon, date, time}} desde jolpica; cacheado en JSON."""
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    if META_PATH.exists():
        meta = {tuple(map(int, k.split("_"))): v for k, v in json.loads(META_PATH.read_text()).items()}
    missing_years = [y for y in years if not any(k[0] == y for k in meta)]
    for year in missing_years:
        r = requests.get(f"https://api.jolpi.ca/ergast/f1/{year}/races.json?limit=30", timeout=30)
        r.raise_for_status()
        for race in r.json()["MRData"]["RaceTable"]["Races"]:
            loc = race["Circuit"]["Location"]
            meta[(year, int(race["round"]))] = {
                "lat": float(loc["lat"]),
                "lon": float(loc["long"]),
                "date": race["date"],
                "time": race.get("time", "14:00:00Z"),
            }
        time.sleep(throttle)
    META_PATH.write_text(
        json.dumps({f"{k[0]}_{k[1]}": v for k, v in meta.items()}, indent=1)
    )
    return meta


def fetch_forecasts(years: list[int], throttle: float = 0.6) -> pd.DataFrame:
    """Pronóstico por carrera (ventana salida..+3h): prob. de lluvia máx,
    precipitación total y temperatura media. Incremental: solo pide lo que falta."""
    meta = fetch_race_meta(years)
    done = pd.read_parquet(FCST_PATH) if FCST_PATH.exists() else pd.DataFrame(
        columns=["year", "round", "fcst_rain_prob", "fcst_precip_mm", "fcst_temp"]
    )
    have = set(zip(done["year"].astype(int), done["round"].astype(int)))
    rows = []
    for (year, rnd), m in sorted(meta.items()):
        if year not in years or (year, rnd) in have:
            continue
        date = m["date"]
        hour = int(m["time"][:2])
        try:
            r = requests.get(
                OM_URL,
                params={
                    "latitude": m["lat"],
                    "longitude": m["lon"],
                    "start_date": date,
                    "end_date": date,
                    "hourly": "precipitation_probability,precipitation,temperature_2m",
                    "timezone": "UTC",
                },
                timeout=30,
            )
            r.raise_for_status()
            h = r.json()["hourly"]
            sl = slice(hour, min(hour + WINDOW_H + 1, 24))
            probs = [p for p in h["precipitation_probability"][sl] if p is not None]
            precs = [p for p in h["precipitation"][sl] if p is not None]
            temps = [t for t in h["temperature_2m"][sl] if t is not None]
            rows.append(
                {
                    "year": year,
                    "round": rnd,
                    "fcst_rain_prob": max(probs) / 100.0 if probs else float("nan"),
                    "fcst_precip_mm": sum(precs) if precs else float("nan"),
                    "fcst_temp": sum(temps) / len(temps) if temps else float("nan"),
                    "fetch_date": dt.date.today().isoformat(),
                }
            )
            print(f"[OK] fcst {year} R{rnd:02d}: rain_prob={rows[-1]['fcst_rain_prob']}", flush=True)
        except Exception as exc:
            print(f"[AVISO] fcst {year} R{rnd}: {exc}", flush=True)
        time.sleep(throttle)
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_parquet(FCST_PATH)
    return done


def load_forecasts() -> pd.DataFrame:
    cols = ["year", "round", "fcst_rain_prob", "fcst_precip_mm", "fcst_temp"]
    if not FCST_PATH.exists():
        return pd.DataFrame(columns=cols)
    # fetch_date es metadato de auditoría, no entra al master
    return pd.read_parquet(FCST_PATH)[cols]
