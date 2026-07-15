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
from f1pred.features.fp_form import add_fp_features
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


def build_datasets(
    seasons: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (master, quali_ds, race_ds)."""
    master = build_master(seasons)
    master = add_fp_features(master, seasons)
    master = add_rolling_features(master, seasons)
    master = master.merge(event_context(seasons), on=["year", "round"], how="left")

    # Sprint/SQ como feature de quali SOLO donde corren antes de la Q (2024+)
    pre_q = master["event_format"].isin(SPRINT_BEFORE_QUALI)
    master["sq_pos_pre_q"] = np.where(pre_q, master["sq_pos"], np.nan)
    master["sprint_pos_pre_q"] = np.where(pre_q, master["sprint_pos"], np.nan)

    # En sprint-2022 la parrilla del GP la fija la Sprint, no la Q (doc §1):
    # la referencia correcta para detectar penalización depende del formato.
    grid_ref = np.where(
        master["event_format"].eq("sprint") & master["sprint_pos"].notna(),
        master["sprint_pos"],
        master["quali_pos"],
    )
    master["penalty_grid_delta"] = master["grid_pos"] - grid_ref

    quali_ds = master[master["quali_pos"].notna()].copy()
    quali_ds["target"] = quali_ds["quali_pos"]

    race_ds = master[master["race_pos"].notna()].copy()
    race_ds["target"] = race_ds["race_pos"]
    # Peso por limpieza de carrera (decisión v1): carreras-lotería pesan menos
    race_ds["sample_weight"] = race_ds["green_frac"].clip(lower=MIN_GREEN_WEIGHT).fillna(1.0)

    return master, quali_ds, race_ds
