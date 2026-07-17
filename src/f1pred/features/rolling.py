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
HIST_HALFLIFE_EDITIONS = 1.0  # semivida de los priors de circuito, en ediciones (v8)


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


def _lagged_ewm_hl(df: pd.DataFrame, by, col: str, halflife: float) -> pd.Series:
    """EWM retardada con semivida explícita (para priors de circuito: una
    muestra por edición ≈ por año, así el peso decae con la era)."""
    return df.groupby(by, sort=False)[col].transform(
        lambda s: s.shift(1).ewm(halflife=halflife, min_periods=1).mean()
    )


def _circuit_key(master: pd.DataFrame) -> pd.Series:
    """Clave de CIRCUITO para los priors: el nombre del evento miente cuando el
    calendario renombra o muda la sede. Casos en la ventana 2022-2026:
    - 'Spanish GP' ≤2025 = Barcelona; en 2026 Barcelona corre como
      'Barcelona GP' y 'Spanish GP' pasa a ser Madrid (trazado NUEVO).
    - 'Brazilian GP' (2026) = 'São Paulo GP' (Interlagos)."""
    key = master["event"].astype(str)
    is_madrid = (key == "Spanish Grand Prix") & (master["year"] >= 2026)
    key = key.replace(
        {
            "Spanish Grand Prix": "circuit:barcelona",
            "Barcelona Grand Prix": "circuit:barcelona",
            "Brazilian Grand Prix": "circuit:interlagos",
            "São Paulo Grand Prix": "circuit:interlagos",
        }
    )
    return key.mask(is_madrid, "circuit:madrid")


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
        # dtypes explícitos: un frame vacío con dtype object se propaga por el
        # merge y revienta LightGBM (visto al construir 2018-2021 sin sprints)
        return pd.DataFrame(
            {
                "year": pd.Series(dtype=int),
                "round": pd.Series(dtype=int),
                "driver_number": pd.Series(dtype=str),
                out_col: pd.Series(dtype=float),
            }
        )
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


def _lap1_positions(laps_r: pd.DataFrame) -> pd.DataFrame:
    """Posición al final de la vuelta 1 por piloto/evento (para start_gain)."""
    cols = ["year", "round", "driver_number", "lap1_pos"]
    if laps_r.empty:
        return pd.DataFrame(columns=cols)
    l1 = laps_r[laps_r["LapNumber"] == 1]
    out = pd.DataFrame(
        {
            "year": l1["year"],
            "round": l1["round"],
            "driver_number": l1["DriverNumber"].astype(str),
            "lap1_pos": l1["Position"],
        }
    )
    return out.dropna(subset=["lap1_pos"])[cols]


def _pit_transit_by_event(laps_r: pd.DataFrame) -> pd.DataFrame:
    """Duración mediana de paso por boxes (PitIn → PitOut de la vuelta
    siguiente) por piloto/evento, en delta vs la mediana del evento."""
    cols = ["year", "round", "driver_number", "pit_transit_delta"]
    if laps_r.empty:
        return pd.DataFrame(columns=cols)
    df = laps_r[["year", "round", "DriverNumber", "LapNumber", "PitInTime", "PitOutTime"]].copy()
    df["driver_number"] = df["DriverNumber"].astype(str)
    df = df.sort_values(["year", "round", "driver_number", "LapNumber"])
    next_out = df.groupby(["year", "round", "driver_number"])["PitOutTime"].shift(-1)
    dur = (next_out - df["PitInTime"]).dt.total_seconds()
    # Banda de plausibilidad: fuera paradas bajo bandera roja / reparaciones
    # largas. OJO: no filtra drive-throughs (17-23s reales, indistinguibles por
    # duración de una parada rápida); son ~3 casos en 2022-25 y el prior EWM de
    # equipo los diluye. Suelo de 10s: en circuitos de pit lane corto hay
    # pasadas legítimas de 12-15s (Australia, Zandvoort).
    ok = df["PitInTime"].notna() & next_out.notna() & dur.between(10, 90)
    stops = df[ok].assign(dur=dur[ok])
    if stops.empty:
        return pd.DataFrame(columns=cols)
    per = stops.groupby(["year", "round", "driver_number"])["dur"].median().reset_index()
    per["pit_transit_delta"] = per["dur"] - per.groupby(["year", "round"])["dur"].transform("median")
    return per[cols]


def _speed_trap_by_event(laps_q: pd.DataFrame) -> pd.DataFrame:
    """Velocidad punta de quali (SpeedST máx) en delta vs la mediana del evento:
    caracteriza el eje drag/carga del coche. Pre-carrera (la Q precede a la R)."""
    cols = ["year", "round", "driver_number", "speed_trap_delta"]
    if laps_q.empty:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(
        {
            "year": laps_q["year"],
            "round": laps_q["round"],
            "driver_number": laps_q["DriverNumber"].astype(str),
            "speed_st": laps_q["SpeedST"],
        }
    ).dropna(subset=["speed_st"])
    if df.empty:
        return pd.DataFrame(columns=cols)
    st = df.groupby(["year", "round", "driver_number"])["speed_st"].max().reset_index()
    st["speed_trap_delta"] = st["speed_st"] - st.groupby(["year", "round"])["speed_st"].transform(
        "median"
    )
    return st[cols]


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

    lap1 = _lap1_positions(laps_r)
    pit = _pit_transit_by_event(laps_r)
    laps_q = loaders.load_table("laps", codes=["Q"], seasons=seasons)
    trap = _speed_trap_by_event(laps_q)

    for extra in (pace, wet, sprint, lap1, pit, trap):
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
    # habilidad de salida: posiciones ganadas en la vuelta 1 (outcome → retardado)
    master["start_gain"] = master["grid_pos"] - master["lap1_pos"]
    master["start_skill_prior"] = _lagged_roll_mean(master, "driver_id", "start_gain", DNF_WINDOW)
    # ritmo de carrera vs compañero (aísla piloto de coche; outcome → retardado)
    grp = master.groupby(["year", "round", "team_id"])["race_pace_delta"]
    tm_mean, tm_n = grp.transform("mean"), grp.transform("count")
    master["race_pace_tm_delta"] = np.where(
        tm_n == 2, 2 * (master["race_pace_delta"] - tm_mean), np.nan
    )
    master["form_race_pace_tm"] = _lagged_ewm(master, "driver_id", "race_pace_tm_delta")

    # --- Nivel equipo (media de los dos coches por evento, luego retardo) ---
    team_event = (
        master.groupby(["event_idx", "team_id"], sort=False)
        .agg(
            team_race_pos=("race_pos", "mean"),
            team_quali_gap=("quali_gap_pct", "mean"),
            team_race_pace=("race_pace_delta", "mean"),
            team_dnf=("is_dnf", "mean"),
            team_pit=("pit_transit_delta", "mean"),
        )
        .reset_index()
        .sort_values("event_idx")
    )
    team_event["form_team_race_pos"] = _lagged_ewm(team_event, "team_id", "team_race_pos")
    team_event["form_team_quali_gap"] = _lagged_ewm(team_event, "team_id", "team_quali_gap")
    team_event["form_team_race_pace"] = _lagged_ewm(team_event, "team_id", "team_race_pace")
    team_event["dnf_rate_team"] = _lagged_roll_mean(team_event, "team_id", "team_dnf", DNF_WINDOW)
    # rendimiento de boxes del equipo (outcome del evento → retardado)
    team_event["team_pit_prior"] = _lagged_ewm(team_event, "team_id", "team_pit")
    master = master.merge(
        team_event[
            [
                "event_idx",
                "team_id",
                "form_team_race_pos",
                "form_team_quali_gap",
                "form_team_race_pace",
                "dnf_rate_team",
                "team_pit_prior",
            ]
        ],
        on=["event_idx", "team_id"],
        how="left",
    )

    # --- Histórico en el circuito (misma sede física, eventos estrictamente previos) ---
    # circuit_key en vez del nombre del evento: los renombres de 2026 rompían la
    # clave (Barcelona GP perdía su historia; el Spanish GP de Madrid heredaba
    # la de Barcelona). Ver _circuit_key.
    master["circuit_key"] = _circuit_key(master)
    for src, dst in (("race_pos", "hist_driver_race_pos"), ("quali_pos", "hist_driver_quali_pos")):
        master[dst] = _lagged_expanding(master, ["driver_id", "circuit_key"], src)
    master["hist_team_race_pos"] = _lagged_expanding(master, ["team_id", "circuit_key"], "race_pos")

    # v8: priors de circuito con decaimiento por EDICIÓN (~año) — el histórico
    # plano mezcla eras reglamentarias (el coche que dominaba aquí en 2022-24
    # puede no existir en 2026). Sufijo _d1 = semivida 1 edición, _d2 = 2.
    for hl, suf in ((1.0, "_d1"), (2.0, "_d2")):
        for src, dst in (
            ("race_pos", f"hist_driver_race_pos{suf}"),
            ("quali_pos", f"hist_driver_quali_pos{suf}"),
        ):
            master[dst] = _lagged_ewm_hl(master, ["driver_id", "circuit_key"], src, hl)
        master[f"hist_team_race_pos{suf}"] = _lagged_ewm_hl(
            master, ["team_id", "circuit_key"], "race_pos", hl
        )
    # rendimiento del COCHE en el circuito (ritmo, no posición), decaído:
    # media por equipo/evento del delta % de ritmo de carrera → EWM por sede
    master["_team_pace_ev"] = master.groupby(["event_idx", "team_id"], sort=False)[
        "race_pace_delta"
    ].transform("mean")
    master["hist_team_race_pace_d1"] = _lagged_ewm_hl(
        master, ["team_id", "circuit_key"], "_team_pace_ev", 1.0
    )

    # v9: priors de circuito RELATIVOS a la forma contemporánea. La posición
    # absoluta de una edición vieja mezcla "cómo se le da la sede" con "qué
    # nivel tenía entonces" (un rookie P18 en Spa no dice nada de su Spa con
    # nivel de ganador). Se guarda la DESVIACIÓN vs la propia forma en aquel
    # momento (ya retardada → sin leakage) y se decae por edición como v8.
    master["_q_dev"] = master["quali_pos"] - master["form_quali_pos"]
    master["_r_dev"] = master["race_pos"] - master["form_race_pos"]
    master["_team_pos_ev"] = master.groupby(["event_idx", "team_id"], sort=False)[
        "race_pos"
    ].transform("mean")
    master["_t_dev"] = master["_team_pos_ev"] - master["form_team_race_pos"]
    master["hist_driver_quali_delta_d1"] = _lagged_ewm_hl(
        master, ["driver_id", "circuit_key"], "_q_dev", 1.0
    )
    master["hist_driver_race_delta_d2"] = _lagged_ewm_hl(
        master, ["driver_id", "circuit_key"], "_r_dev", 2.0
    )
    master["hist_team_race_delta_d1"] = _lagged_ewm_hl(
        master, ["team_id", "circuit_key"], "_t_dev", 1.0
    )
    master["hist_team_race_delta_d2"] = _lagged_ewm_hl(
        master, ["team_id", "circuit_key"], "_t_dev", 2.0
    )

    # v10: robustez del delta de circuito frente a OUTLIERS. Un único finde
    # desastroso (accidente, avería) no es "se le da mal la sede":
    # - clip: la desviación por edición se acota a ±5 antes de la EWM.
    # - shrinkage: el prior se encoge hacia 0 con n/(n+1), n = ediciones con
    #   dato — con 1 sola edición el prior pesa la mitad.
    master["_q_dev_c"] = master["_q_dev"].clip(-5, 5)
    master["_r_dev_c"] = master["_r_dev"].clip(-5, 5)
    master["hist_driver_quali_delta_d1_clip"] = _lagged_ewm_hl(
        master, ["driver_id", "circuit_key"], "_q_dev_c", 1.0
    )
    master["hist_driver_race_delta_d2_clip"] = _lagged_ewm_hl(
        master, ["driver_id", "circuit_key"], "_r_dev_c", 2.0
    )
    n_q = master.groupby(["driver_id", "circuit_key"], sort=False)["_q_dev"].transform(
        lambda s: s.shift(1).notna().cumsum()
    )
    n_r = master.groupby(["driver_id", "circuit_key"], sort=False)["_r_dev"].transform(
        lambda s: s.shift(1).notna().cumsum()
    )
    master["hist_driver_quali_delta_d1_shr"] = master["hist_driver_quali_delta_d1"] * (
        n_q / (n_q + 1)
    )
    master["hist_driver_race_delta_d2_shr"] = master["hist_driver_race_delta_d2"] * (
        n_r / (n_r + 1)
    )
    master["hist_driver_quali_delta_d1_cs"] = master["hist_driver_quali_delta_d1_clip"] * (
        n_q / (n_q + 1)
    )
    master["hist_driver_race_delta_d2_cs"] = master["hist_driver_race_delta_d2_clip"] * (
        n_r / (n_r + 1)
    )

    # v10: forma por RITMO en vez de por posición. La posición final castiga la
    # mala suerte (avería, incidente, penalización) que el ritmo en pista no
    # tiene: pace_implied_pos = ranking del ritmo limpio dentro del evento =
    # "dónde debería haber acabado". Su EWM retardada es una forma inmune a la
    # varianza de resultado (un 16º siendo el más rápido no la hunde).
    master["pace_implied_pos"] = master.groupby("event_idx", sort=False)[
        "race_pace_delta"
    ].rank(method="min")
    master["form_pace_pos"] = _lagged_ewm(master, "driver_id", "pace_implied_pos")

    # v10: continuidad piloto-equipo. Los pilotos cambian mucho entre
    # temporadas (reglamento, cambio de coche): el modelo puede aprender a
    # descontar la forma arrastrada si sabe si el piloto sigue en su equipo
    # y cuánto lleva en él. Identidades del evento actual = pre-carrera, legal.
    prev_team = master.groupby(["driver_id", "year"], observed=True)["team_id"].last()
    prev_key = pd.MultiIndex.from_arrays([master["driver_id"], master["year"] - 1])
    prev_vals = prev_team.reindex(prev_key).to_numpy()
    same = master["team_id"].astype(str).to_numpy() == pd.Series(prev_vals).astype(str).to_numpy()
    master["same_team_prev_season"] = np.where(pd.isna(prev_vals), np.nan, same.astype(float))
    master["events_with_team"] = master.groupby("driver_id", observed=True)["team_id"].transform(
        lambda s: s.groupby((s != s.shift()).cumsum()).cumcount()
    )

    # Las desviaciones vs forma y el ritmo de equipo por evento se conservan en
    # el master con nombre público: son OUTCOMES del evento (nunca features
    # directas, igual que race_pace_delta) pero las consume el módulo de
    # similitud entre circuitos (v11) para agregarlas retardadas.
    master = master.rename(
        columns={
            "_q_dev": "dev_quali_vs_form",
            "_r_dev": "dev_race_vs_form",
            "_t_dev": "dev_team_vs_form",
            "_team_pace_ev": "team_pace_ev",
        }
    )
    master = master.drop(columns=["_team_pos_ev", "_q_dev_c", "_r_dev_c"])

    # --- Priors de circuito: caos (SC) y reordenación en pista ---
    # green_frac llega del contexto (build lo mergea antes); es outcome del
    # evento actual, así que solo se usa su histórico en el mismo circuito.
    if "green_frac" in master.columns:
        ev = (
            master.groupby("event_idx", sort=False)
            .agg(
                event=("circuit_key", "first"),
                ev_green=("green_frac", "first"),
                ev_had_sc=("had_sc", "first"),
                ev_reorder=("grid_gain", lambda s: s.abs().mean()),
            )
            .reset_index()
            .sort_values("event_idx")
        )
        ev["circuit_sc_prior"] = _lagged_expanding(ev, "event", "ev_green")
        ev["circuit_reorder_prior"] = _lagged_expanding(ev, "event", "ev_reorder")
        # P(>=1 SC/VSC) histórica del circuito — la formulación literal de
        # "probabilidad de safety car" (complementa la intensidad de sc_prior).
        # Estos priors son propiedades del TRAZADO (estables entre eras):
        # se quedan expanding sin decaer, solo con la clave de sede corregida.
        ev["circuit_sc_rate"] = _lagged_expanding(ev, "event", "ev_had_sc")
        master = master.merge(
            ev[["event_idx", "circuit_sc_prior", "circuit_reorder_prior", "circuit_sc_rate"]],
            on="event_idx",
            how="left",
        )

    return master
