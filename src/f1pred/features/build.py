"""Ensambla los datasets de quali y carrera desde data/raw.

Convención anti-leakage:
- Modelo de QUALI: solo FP legítimas pre-Q (según formato), sprint/SQ solo en
  formatos 2024+ (corren antes de la Q), y features retardadas/históricas.
  Nada del clima de la propia quali ni, por supuesto, de la carrera.
- Modelo de CARRERA: todo lo anterior + resultado de quali/parrilla, sprint,
  clima de quali y ventana pre-salida de la carrera.
- green_frac es outcome: sale como sample_weight del train de carrera, no feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred.features.context import event_context
from f1pred.features.elo import add_elo_features
from f1pred.features.fp_form import add_fp_features, add_longrun_features
from f1pred.features.master import SPRINT_BEFORE_QUALI, build_master
from f1pred.features.rolling import add_rolling_features

CATEGORICAL = ["driver_id", "team_id", "event"]

QUALI_FEATURES = [
    "fp_q_gap_pct",
    "fp_q_session_used",
    "fp_q_no_rep",
    "fp_q_teammate_delta",
    "sq_pos_pre_q",
    "sprint_pos_pre_q",
    "form_quali_pos",
    "form_quali_gap",
    "form_teammate_qdelta",
    "form_team_quali_gap",
    "hist_driver_quali_pos",
    "hist_team_race_pos",
    "sprint_flag",
    "year",
    "round",
    *CATEGORICAL,
]

RACE_FEATURES = [
    "quali_pos",
    "grid_pos",
    "penalty_grid_delta",
    "pit_lane_start",
    "fp_r_gap_pct",
    "fp_r_session_used",
    "fp_r_no_rep",
    "fp_r_teammate_delta",
    "sprint_pos",
    "sq_pos",
    "form_race_pos",
    "form_race_pace",
    "form_racecraft",
    "form_team_race_pos",
    "form_team_race_pace",
    "dnf_rate_driver",
    "dnf_rate_team",
    "hist_driver_race_pos",
    "hist_team_race_pos",
    "rain_prob",
    "pre_start_rain_frac",
    "pre_start_track_temp",
    "q_track_temp",
    "q_rain_any",
    "sprint_flag",
    "year",
    "round",
    *CATEGORICAL,
]

MIN_GREEN_WEIGHT = 0.3  # una carrera 100% neutralizada sigue pesando algo

# --- v2 (experimentos docs/03): features muertas fuera, nuevas dentro ---
# Muertas según importancias 2022-2024 (docs/02 §4)
RACE_DEAD = ["sprint_flag", "pit_lane_start", "fp_r_session_used"]
QUALI_DEAD = ["sprint_flag"]
RACE_NEW = ["wet_skill_prior", "circuit_sc_prior", "circuit_reorder_prior", "sprint_pace_delta"]
QUALI_NEW = ["wet_skill_prior", "fp_rain_any", "sprint_pace_pre_q"]

# Modelo de carrera oficial v2: objetivo delta-vs-parrilla con estas features
# (única variante positiva en dev 23-24 Y holdout 25; ver docs/03)
RACE_FEATURES_V2 = [f for f in RACE_FEATURES if f not in RACE_DEAD] + RACE_NEW
# Quali oficial: sigue siendo v1 (las variantes v2 no batieron a form_quali_pos)
QUALI_FEATURES_V2 = QUALI_FEATURES

# --- v8 (docs/09): priors de circuito con conciencia de era ---
# El histórico plano por circuito mezcla eras reglamentarias (lo destapó el
# benchmark vs mercado: Verstappen "pole eterno" en Spa con un coche de 2022-24).
# Carrera: decaimiento con semivida 2 ediciones. Quali: semivida 1 edición
# + ritmo del COCHE en el circuito (hist_team_race_pace_d1) — dev y holdout
# mejoran en ambos (ablación scripts/14).
def _swap(features: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(f, f) for f in features]


RACE_FEATURES_V3 = _swap(
    RACE_FEATURES_V2,
    {"hist_driver_race_pos": "hist_driver_race_pos_d2",
     "hist_team_race_pos": "hist_team_race_pos_d2"},
)
QUALI_FEATURES_V3 = _swap(
    QUALI_FEATURES_V2,
    {"hist_driver_quali_pos": "hist_driver_quali_pos_d1",
     "hist_team_race_pos": "hist_team_race_pos_d1"},
) + ["hist_team_race_pace_d1"]

# --- v9 (docs/10): priors de circuito RELATIVOS a la forma contemporánea ---
# El prior absoluto confunde "cómo se le da la sede" con "qué nivel tenía
# entonces" (caso Antonelli: P18 en Spa 2025 de rookie no describe a su versión
# 2026). La desviación vs la propia forma de aquel momento sí viaja entre
# temporadas. Mayor mejora del proyecto: carrera holdout +0.023 (scripts/15).
RACE_FEATURES_V4 = _swap(
    RACE_FEATURES_V3,
    {"hist_driver_race_pos_d2": "hist_driver_race_delta_d2",
     "hist_team_race_pos_d2": "hist_team_race_delta_d2"},
)
QUALI_FEATURES_V4 = _swap(
    QUALI_FEATURES_V3,
    {"hist_driver_quali_pos_d1": "hist_driver_quali_delta_d1",
     "hist_team_race_pos_d1": "hist_team_race_delta_d1"},
)

# --- v10 (docs/11): forma por RITMO en quali ---
# form_pace_pos = EWM retardada de la posición implicada por el ritmo limpio de
# carrera ("dónde debería haber acabado"): inmune a la mala suerte de resultado
# (averías, penalizaciones). En carrera NO entra (la parrilla + form_race_pace
# ya lo cubren); en quali sí (ablación scripts/16, tras el fix sauber→audi).
QUALI_FEATURES_V5 = QUALI_FEATURES_V4 + ["form_pace_pos"]

# --- v12 (docs/13): gating de FP mojada en quali ---
# El gap de una FP mojada mide mal (auditoría): en quali entra la versión
# "gated" (NaN si la sesión usada fue mojada). En carrera no mejoró.
QUALI_FEATURES_V6 = _swap(QUALI_FEATURES_V5, {"fp_q_gap_pct": "fp_q_gap_dry"})


def assemble_master(
    seasons: list[int] | None = None,
    pending: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Master con todas las features. `pending=(year, round)` incluye un GP cuya
    carrera aún NO se ha corrido (para predicción en directo): sus columnas de
    resultado quedan NaN y la parrilla se aproxima del orden de quali."""
    master = build_master(seasons, pending=pending)
    master = add_fp_features(master, seasons)
    master = add_longrun_features(master, seasons)
    # El contexto va ANTES del rolling: los priors de circuito (SC/reordenación)
    # se derivan del green_frac histórico
    master = master.merge(event_context(seasons), on=["year", "round"], how="left")
    master = add_rolling_features(master, seasons)
    from f1pred.features.similarity import add_similarity_features

    master = add_similarity_features(master, seasons)
    master = add_elo_features(master)

    # Sprint/SQ como feature de quali SOLO donde corren antes de la Q (2024+)
    pre_q = master["event_format"].isin(SPRINT_BEFORE_QUALI)
    master["sq_pos_pre_q"] = np.where(pre_q, master["sq_pos"], np.nan)
    master["sprint_pos_pre_q"] = np.where(pre_q, master["sprint_pos"], np.nan)
    master["sprint_pace_pre_q"] = np.where(pre_q, master["sprint_pace_delta"], np.nan)

    # Lluvia vista en el finde ANTES de la quali: en convencional cuentan FP1-3;
    # en cualquier formato sprint solo existe/cuenta la FP1
    conv = master["event_format"].eq("conventional")
    fp_all = master[["fp1_rain_any", "fp2_rain_any", "fp3_rain_any"]].max(axis=1)
    master["fp_rain_any"] = np.where(conv, fp_all, master["fp1_rain_any"])

    # v12 (auditoría docs/13): una FP mojada mide mal el ritmo (corr del gap con
    # la quali cae de 0.62 a 0.43) pero la feature entraba con el mismo peso.
    # Versión "gated": si la sesión de la que salió el gap fue mojada → NaN
    # (LightGBM enruta el missing hacia la forma, que no está envenenada).
    for prefix in ("fp_q", "fp_r"):
        used = master[f"{prefix}_session_used"]
        wet_used = np.select(
            [used == 1, used == 2, used == 3],
            [master["fp1_rain_any"], master["fp2_rain_any"], master["fp3_rain_any"]],
            default=np.nan,
        )
        master[f"{prefix}_gap_dry"] = np.where(
            pd.Series(wet_used).fillna(0).to_numpy() == 1, np.nan, master[f"{prefix}_gap_pct"]
        )

    # Interacción explícita: habilidad en mojado × señal de lluvia pre-carrera
    rain_signal = master[["rain_prob", "pre_start_rain_frac"]].fillna(0).max(axis=1)
    master["wet_x_rain"] = master["wet_skill_prior"] * rain_signal

    # Pronóstico meteorológico externo (open-meteo, archivo de pronósticos):
    # única información genuinamente nueva — ataca la debilidad nº1 (lluvia)
    from f1pred.data.weather_forecast import load_forecasts

    fcst = load_forecasts()
    if not fcst.empty:
        master = master.merge(fcst, on=["year", "round"], how="left")
    else:
        for c in ("fcst_rain_prob", "fcst_precip_mm", "fcst_temp"):
            master[c] = np.nan
    # precipitation_probability solo existe en el archivo desde ~mediados de
    # 2024; los mm tienen cobertura total. Proxy monótono donde falte:
    # 0 mm→0, ~3 mm en la ventana de carrera→saturado a 1.
    proxy = (master["fcst_precip_mm"] / 3.0).clip(0, 1)
    master["fcst_rain_prob"] = master["fcst_rain_prob"].fillna(proxy)
    master["wet_x_fcst"] = master["wet_skill_prior"] * master["fcst_rain_prob"].fillna(0)

    # En sprint-2022 la parrilla del GP la fija la Sprint, no la Q (doc §1):
    # la referencia correcta para detectar penalización depende del formato.
    grid_ref = np.where(
        master["event_format"].eq("sprint") & master["sprint_pos"].notna(),
        master["sprint_pos"],
        master["quali_pos"],
    )
    master["penalty_grid_delta"] = master["grid_pos"] - grid_ref
    return master


def build_datasets(
    seasons: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (master, quali_ds, race_ds)."""
    master = assemble_master(seasons)

    quali_ds = master[master["quali_pos"].notna()].copy()
    quali_ds["target"] = quali_ds["quali_pos"]

    race_ds = master[master["race_pos"].notna()].copy()
    race_ds["target"] = race_ds["race_pos"]
    # Peso por limpieza de carrera (decisión v1): carreras-lotería pesan menos
    race_ds["sample_weight"] = race_ds["green_frac"].clip(lower=MIN_GREEN_WEIGHT).fillna(1.0)

    return master, quali_ds, race_ds
