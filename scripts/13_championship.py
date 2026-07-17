"""Simulador de campeonato 2026: P(título) de pilotos y constructores.

Encadena los simuladores oficiales sobre las carreras que FALTAN de la
temporada: para cada GP pendiente se construye una fila sintética por piloto
(forma actual + historial del circuito, sesiones del finde en NaN), la parrilla
se muestrea del modelo de quali y la carrera del simulador Monte Carlo v4.
Los puntos se acumulan sobre la clasificación actual (calculada de los datos)
en 4000 temporadas simuladas.

Aproximaciones asumidas (proyección "si la temporada sigue como hasta ahora"):
- La forma de cada piloto queda congelada en su último GP corrido.
- La parrilla de cada GP futuro = orden puntual del modelo de quali (la
  incertidumbre de quali queda englobada en la sigma del simulador de carrera).
- Los sprints pendientes se aproximan como un draw independiente del mismo
  simulador (puntos 8-7-6-5-4-3-2-1).
- Sin cambios de alineación ni half-points; el GP de España 2026 (Madrid) se
  trata como circuito NUEVO (sin historial: el 'Spanish GP' viejo era Barcelona,
  que en 2026 corre aparte como 'Barcelona GP').

Uso:
    python scripts/13_championship.py [--n-sims 4000]
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR, RAW_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V6, RACE_FEATURES_V4
from f1pred.models.baseline import ENSEMBLE_SEEDS, RECENCY_HALFLIFE
from f1pred.models.quali_sim import QualiSimulator
from f1pred.models.simulator import RaceSimulator

YEAR = 2026
RACE_POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
SPRINT_POINTS = {1: 8, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2, 8: 1}
NEW_CIRCUITS = {"Spanish Grand Prix"}  # Madrid 2026: nombre viejo, circuito nuevo
# Renombrados en el calendario 2026 pero mismo circuito que en el histórico
EVENT_ALIASES = {"Brazilian Grand Prix": "São Paulo Grand Prix"}

# columnas del finde que para un GP futuro no existen todavía
SESSION_NAN = [
    "fp_r_gap_pct", "fp_r_no_rep", "fp_r_teammate_delta", "fp_r_session_used",
    "fp_q_gap_pct", "fp_q_no_rep", "fp_q_teammate_delta", "fp_q_session_used",
    "sprint_pos", "sq_pos", "sprint_pace_delta", "sq_pos_pre_q",
    "sprint_pos_pre_q", "sprint_pace_pre_q", "fp_rain_any",
    "rain_prob", "pre_start_rain_frac", "pre_start_track_temp",
    "q_track_temp", "q_rain_any", "fcst_rain_prob", "fcst_precip_mm",
    "fcst_temp", "wet_x_fcst", "wet_x_rain",
]
# Priors de circuito de las filas futuras: se RECALCULAN "a día de hoy"
# (incluyendo la última edición) con la misma matemática del pipeline. Copiar
# la columna de la última edición era stale-by-one: por el shift anti-leakage,
# esa columna excluye justamente esa edición (Antonelli en Spa salía sin su
# P18 de 2025 y Mercedes con ritmo de <=2024).
# Especificación: col → (fuente, nivel driver/team, halflife en pasos o None=plana)
CIRCUIT_DRIVER = {
    "hist_driver_race_pos": ("race_pos", None),
    "hist_driver_quali_pos": ("quali_pos", None),
    "hist_driver_race_pos_d1": ("race_pos", 1.0),
    "hist_driver_quali_pos_d1": ("quali_pos", 1.0),
    "hist_driver_race_pos_d2": ("race_pos", 2.0),
    "hist_driver_quali_pos_d2": ("quali_pos", 2.0),
    "hist_driver_quali_delta_d1": ("_q_dev", 1.0),
    "hist_driver_race_delta_d2": ("_r_dev", 2.0),
}
CIRCUIT_TEAM = {
    "hist_team_race_pos": ("race_pos", None),
    "hist_team_race_pos_d1": ("race_pos", 1.0),
    "hist_team_race_pos_d2": ("race_pos", 2.0),
    "hist_team_race_pace_d1": ("_team_pace_ev", 1.0),
    "hist_team_race_delta_d1": ("_t_dev", 1.0),
    "hist_team_race_delta_d2": ("_t_dev", 2.0),
}
CIRCUIT_EVENT = ["circuit_sc_prior", "circuit_reorder_prior", "circuit_sc_rate"]


def _ewm_mean(vals: np.ndarray, halflife: float | None) -> float:
    """Media (plana o EWM por pasos, mismo esquema que rolling._lagged_ewm_hl)
    de una serie ordenada vieja→nueva, ignorando NaN."""
    vals = np.asarray(vals, dtype=float)
    m = np.isfinite(vals)
    if not m.any():
        return np.nan
    if halflife is None:
        return float(vals[m].mean())
    w = 0.5 ** (np.arange(len(vals))[::-1] / halflife)
    return float((vals[m] * w[m]).sum() / w[m].sum())
# clave de sede de las carreras futuras (mismos aliases que rolling._circuit_key;
# incluye el nombre post-EVENT_ALIASES porque el lookup ocurre tras aplicarlos)
FUTURE_CIRCUIT_KEY = {
    "Brazilian Grand Prix": "circuit:interlagos",
    "São Paulo Grand Prix": "circuit:interlagos",
    "Barcelona Grand Prix": "circuit:barcelona",
    "Spanish Grand Prix": "circuit:madrid",  # Madrid: nuevo, sin historia
}


def calendar_from_meta() -> list[tuple[int, str, str]]:
    """(round, event, format) de todo el año desde los _meta.json descargados."""
    out = {}
    for d in sorted((RAW_DIR / str(YEAR)).iterdir()):
        meta = next(d.glob("*/_meta.json"), None)
        if meta:
            t = json.loads(meta.read_text())["task"]
            out[int(t["round"])] = (int(t["round"]), t["event"], t["event_format"])
    return [out[r] for r in sorted(out)]


def points_lookup(mapping: dict, n: int) -> np.ndarray:
    lut = np.zeros(n + 2)
    for pos, pts in mapping.items():
        if pos <= n:
            lut[pos] = pts
    return lut


def current_standings(master: pd.DataFrame, sprint_rounds: set[int]) -> pd.Series:
    """Puntos acumulados por driver_id (robusto a cambios de equipo)."""
    cur = master[(master["year"] == YEAR) & (master["race_pos"].notna())].copy()
    ok = cur["is_dnf"].fillna(0) == 0
    cur["pts"] = np.where(
        ok, cur["race_pos"].map(RACE_POINTS).fillna(0), 0.0
    )
    spr = cur["round"].isin(sprint_rounds)
    cur["pts"] += np.where(
        spr, cur["sprint_pos"].map(SPRINT_POINTS).fillna(0), 0.0
    )
    return cur.groupby("driver_id", observed=True)["pts"].sum()


def build_future_rows(
    master: pd.DataFrame, base: pd.DataFrame, rnd: int, event: str, fmt: str
) -> pd.DataFrame:
    rows = base.copy()
    rows["year"] = YEAR
    rows["round"] = rnd
    rows["sprint_flag"] = int(fmt != "conventional")
    event = EVENT_ALIASES.get(event, event)
    # circuito desconocido o nuevo → categoría NaN (que el modelo no aplique
    # efectos memorizados de otro trazado con el mismo nombre). El dtype
    # categórico se preserva explícitamente: una asignación escalar lo pisaría
    # con object y LightGBM rechaza el predict.
    cat = rows["event"].dtype
    val = event if (event in cat.categories and event not in NEW_CIRCUITS) else None
    rows["event"] = pd.Categorical([val] * len(rows), dtype=cat)
    last_done = master.loc[master["year"] == YEAR, "round"].max()
    rows["event_idx"] = int(master["event_idx"].max()) + (rnd - int(last_done))
    for c in SESSION_NAN:
        if c in rows.columns:
            rows[c] = np.nan
    rows["penalty_grid_delta"] = 0.0

    # historial del circuito: TODAS las ediciones pasadas de la misma sede
    # (circuit_key absorbe los renombres 2026; Madrid no tiene pasado → NaN)
    ckey = FUTURE_CIRCUIT_KEY.get(event, event)
    past = master[(master["circuit_key"] == ckey) & (master["event_idx"] < rows["event_idx"].iloc[0])]
    if past.empty:
        for c in list(CIRCUIT_DRIVER) + list(CIRCUIT_TEAM) + CIRCUIT_EVENT:
            rows[c] = np.nan
        return rows
    past = past.sort_values("event_idx").copy()
    # fuentes derivadas (mismas fórmulas que rolling.py)
    past["_q_dev"] = past["quali_pos"] - past["form_quali_pos"]
    past["_r_dev"] = past["race_pos"] - past["form_race_pos"]
    grp = past.groupby(["event_idx", "team_id"], observed=True)
    past["_team_pace_ev"] = grp["race_pace_delta"].transform("mean")
    past["_team_pos_ev"] = grp["race_pos"].transform("mean")
    past["_t_dev"] = past["_team_pos_ev"] - past["form_team_race_pos"]

    for col, (src, hl) in CIRCUIT_DRIVER.items():
        prior = past.groupby("driver_id", observed=True)[src].apply(
            lambda s: _ewm_mean(s.to_numpy(), hl)
        )
        rows[col] = rows["driver_id"].map(prior)
    for col, (src, hl) in CIRCUIT_TEAM.items():
        prior = past.groupby("team_id", observed=True)[src].apply(
            lambda s: _ewm_mean(s.to_numpy(), hl)
        )
        rows[col] = rows["team_id"].map(prior)
    # priors de trazado (expanding sobre ediciones): media de los valores por edición
    ev = past.groupby("event_idx").agg(
        g=("green_frac", "first"),
        sc=("had_sc", "first"),
        rr=("grid_gain", lambda s: s.abs().mean()),
    )
    rows["circuit_sc_prior"] = float(ev["g"].mean()) if ev["g"].notna().any() else np.nan
    rows["circuit_sc_rate"] = float(ev["sc"].mean()) if ev["sc"].notna().any() else np.nan
    rows["circuit_reorder_prior"] = float(ev["rr"].mean()) if ev["rr"].notna().any() else np.nan
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=4000)
    args = parser.parse_args()
    S = args.n_sims

    master = pd.read_parquet(PROCESSED_DIR / "master.parquet")
    for c in CATEGORICAL:
        master[c] = master[c].astype("category")

    calendar = calendar_from_meta()
    sprint_rounds = {r for r, _, f in calendar if f != "conventional"}
    done_rounds = set(master.loc[master["year"] == YEAR, "round"].unique())
    remaining = [(r, e, f) for r, e, f in calendar if r not in done_rounds]
    print(f"Corridas: {sorted(done_rounds)} | pendientes: {[r for r, *_ in remaining]}")

    # alineación y forma actual: última fila de cada piloto en el año
    cur = master[master["year"] == YEAR]
    base = cur.sort_values("event_idx").groupby("driver_id", observed=True).tail(1).copy()
    base = base[base["round"] == cur["round"].max()]  # solo alineación vigente
    print(f"Alineación: {len(base)} pilotos")

    pts_now = base["driver_id"].map(current_standings(master, sprint_rounds)).fillna(0).to_numpy()
    tabla = pd.DataFrame({"abbr": base["abbr"].to_numpy(), "pts": pts_now})
    print("\nClasificación actual (top 8):")
    print(tabla.sort_values("pts", ascending=False).head(8).to_string(index=False))

    # entrenar simuladores con TODO lo corrido hasta hoy (+ peso por recencia
    # oficial, referido al primer GP pendiente)
    ref_idx = int(master["event_idx"].max()) + 1

    qtrain = master[master["quali_pos"].notna()].copy()
    qtrain["target"] = qtrain["quali_pos"]
    qtrain["sample_weight"] = 0.5 ** ((ref_idx - qtrain["event_idx"]) / RECENCY_HALFLIFE)
    qsim = QualiSimulator(QUALI_FEATURES_V6, n_sims=S, seeds=ENSEMBLE_SEEDS).fit(qtrain)

    rtrain = master[master["race_pos"].notna()].copy()
    rtrain["target"] = rtrain["race_pos"]
    rtrain["sample_weight"] = (
        rtrain["green_frac"].clip(lower=0.3).fillna(1.0)
        * 0.5 ** ((ref_idx - rtrain["event_idx"]) / RECENCY_HALFLIFE)
    )
    rsim = RaceSimulator(RACE_FEATURES_V4, CATEGORICAL, n_sims=S, seeds=ENSEMBLE_SEEDS).fit(rtrain)

    n = len(base)
    race_lut = points_lookup(RACE_POINTS, n)
    sprint_lut = points_lookup(SPRINT_POINTS, n)
    total = np.tile(pts_now.astype(float), (S, 1))

    race_probs = []
    for rnd, event, fmt in remaining:
        rows = build_future_rows(master, base, rnd, event, fmt)
        grid = pd.Series(qsim.predict(rows)).rank(method="first").to_numpy()
        rows["quali_pos"] = grid
        rows["grid_pos"] = grid
        pos = rsim.simulate(rows)
        total += race_lut[pos.astype(int)]
        if fmt != "conventional":
            sprint_rows = rows.copy()
            sprint_rows["event_idx"] += 5000  # draw independiente
            spos = rsim.simulate(sprint_rows)
            total += sprint_lut[spos.astype(int)]
        race_probs.append(pd.DataFrame({
            "round": rnd, "event": event, "abbr": rows["abbr"].to_numpy(),
            "grid_pred": grid, "p_win": (pos == 1).mean(0),
            "p_podium": (pos <= 3).mean(0), "e_pos": pos.mean(0),
        }))
        print(f"[{rnd:02d}] {event}{' (+sprint)' if fmt != 'conventional' else ''} simulado", flush=True)

    # títulos: argmax con jitter para deshacer empates de forma imparcial
    rng = np.random.RandomState(7)
    champ = np.argmax(total + rng.random(total.shape) * 1e-6, axis=1)
    drivers = pd.DataFrame({
        "abbr": base["abbr"].to_numpy(),
        "team": base["team_id"].astype(str).to_numpy(),
        "pts_actuales": pts_now,
        "e_pts_final": total.mean(0).round(1),
        "p_titulo": np.bincount(champ, minlength=n) / S,
        "p_top3": np.mean(np.argsort(np.argsort(-total, axis=1), axis=1) < 3, axis=0),
    }).sort_values("p_titulo", ascending=False)

    teams = base["team_id"].astype(str).to_numpy()
    uteams, tidx = np.unique(teams, return_inverse=True)
    tpts = np.zeros((S, len(uteams)))
    for j in range(n):
        tpts[:, tidx[j]] += total[:, j]
    tchamp = np.argmax(tpts + rng.random(tpts.shape) * 1e-6, axis=1)
    constructors = pd.DataFrame({
        "team": uteams,
        "pts_actuales": [pts_now[teams == t].sum() for t in uteams],
        "e_pts_final": tpts.mean(0).round(1),
        "p_titulo": np.bincount(tchamp, minlength=len(uteams)) / S,
    }).sort_values("p_titulo", ascending=False)

    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(race_probs, ignore_index=True).to_csv(out_dir / "championship_race_probs.csv", index=False)
    drivers.to_csv(out_dir / "championship_drivers.csv", index=False)
    constructors.to_csv(out_dir / "championship_constructors.csv", index=False)

    print(f"\n===== Mundial de pilotos {YEAR} ({S} temporadas simuladas, "
          f"{len(remaining)} GPs pendientes) =====")
    print(drivers.head(10).to_string(index=False))
    print(f"\n===== Mundial de constructores =====")
    print(constructors.to_string(index=False))
    nxt = race_probs[0]
    print(f"\n===== Próximo GP: {nxt['event'].iloc[0]} (R{nxt['round'].iloc[0]}) =====")
    print(nxt.sort_values("p_win", ascending=False).head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
