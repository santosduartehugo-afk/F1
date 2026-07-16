"""Features de forma desde libres (FP1-FP3) con fallback consciente del formato.

Del EDA (doc §4): FP3 predice quali (rho 0.845), FP2 es la única fuente de race
pace pre-carrera, FP1 es ruido salvo como último recurso. El fallback y el flag
no_rep_lap mitigan los dos modos de fallo observados (sprint weekends sin FP2/FP3
y pilotos sin push-lap limpia, caso TSU).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from f1pred.data import loaders
from f1pred.features.master import PRE_QUALI_FP, PRE_RACE_FP

FP_CODES = ["FP1", "FP2", "FP3"]
NO_REP_GAP_PCT = 2.5   # gap % al mejor de la sesión a partir del cual desconfiar
NO_REP_MIN_PUSH = 2    # mínimo de push laps para considerar el dato representativo
PUSH_WINDOW = 1.01     # vueltas a <=1% de la mejor propia cuentan como push


def _bool_or_false(s: pd.Series) -> pd.Series:
    """Deleted llega como bool, boolean-nullable u object con None según sesión."""
    if s.dtype == bool:
        return s
    return s.map(lambda v: bool(v) if pd.notna(v) else False)


def _fp_session_stats(laps: pd.DataFrame) -> pd.DataFrame | None:
    """Mejor vuelta válida (no borrada) y nº de push laps por piloto de UNA sesión."""
    lap_s = laps["LapTime"].dt.total_seconds()
    deleted = _bool_or_false(laps["Deleted"])
    valid = pd.DataFrame(
        {
            "driver_number": laps["DriverNumber"].astype(str),
            "lap_s": lap_s,
        }
    )[lap_s.notna() & ~deleted.to_numpy()]
    if valid.empty:
        return None
    g = valid.groupby("driver_number")["lap_s"]
    best = g.min()
    is_push = valid["lap_s"] <= g.transform("min") * PUSH_WINDOW
    n_push = valid[is_push].groupby("driver_number").size()
    out = pd.DataFrame({"best_s": best})
    out["n_push"] = n_push.reindex(out.index).fillna(0).astype(int)
    session_best = out["best_s"].min()
    out["gap_pct"] = (out["best_s"] - session_best) / session_best * 100
    return out.reset_index()


def _fp_wide(seasons: list[int] | None) -> pd.DataFrame:
    """Tabla (year, round, driver_number) x [gap_pct_FPx, n_push_FPx]."""
    sessions = loaders.scan_sessions(seasons=seasons, codes=FP_CODES)
    rows = []
    for row in sessions.itertuples(index=False):
        p = Path(row.path) / "laps.parquet"
        if not p.exists():
            continue
        stats = _fp_session_stats(pd.read_parquet(p))
        if stats is None:
            continue
        stats["year"] = row.year
        stats["round"] = row.round
        stats["code"] = row.code
        rows.append(stats)
    if not rows:
        return pd.DataFrame()
    long = pd.concat(rows, ignore_index=True)
    wide = long.pivot_table(
        index=["year", "round", "driver_number"],
        columns="code",
        values=["gap_pct", "n_push"],
    )
    wide.columns = [f"fp_{a}_{b}" for a, b in wide.columns]
    return wide.reset_index()


def _apply_fallback(master: pd.DataFrame, chain_map: dict, prefix: str) -> pd.DataFrame:
    """fp_{prefix}_gap_pct/used/no_rep con la cadena de sesiones legítima por formato."""
    gap = pd.Series(np.nan, index=master.index)
    used = pd.Series(np.nan, index=master.index)
    n_push = pd.Series(np.nan, index=master.index)
    for fmt, chain in chain_map.items():
        m_fmt = (master["event_format"] == fmt).to_numpy()
        for code in chain:
            col = f"fp_gap_pct_{code}"
            if col not in master.columns:
                continue
            take = m_fmt & gap.isna().to_numpy() & master[col].notna().to_numpy()
            gap[take] = master.loc[take, col]
            used[take] = int(code[-1])
            n_push[take] = master.loc[take, f"fp_n_push_{code}"]
    master[f"{prefix}_gap_pct"] = gap
    master[f"{prefix}_session_used"] = used
    master[f"{prefix}_no_rep"] = np.where(
        gap.isna(),
        np.nan,
        ((gap > NO_REP_GAP_PCT) | (n_push < NO_REP_MIN_PUSH)).astype(float),
    )
    # delta al compañero (solo si los dos coches tienen dato)
    grp = master.groupby(["year", "round", "team_id"])[f"{prefix}_gap_pct"]
    team_mean, team_n = grp.transform("mean"), grp.transform("count")
    master[f"{prefix}_teammate_delta"] = np.where(
        team_n == 2, 2 * (master[f"{prefix}_gap_pct"] - team_mean), np.nan
    )
    return master


LONGRUN_MIN_LAPS = 5      # vueltas limpias mínimas para que una tanda cuente
LONGRUN_MAD_K = 3.0       # rechazo de outliers intra-tanda (EDA: IsAccurate no
                          # separa push de lift-and-coast; rmse hasta 13s sin esto)


def _longrun_session_stats(laps: pd.DataFrame) -> pd.DataFrame | None:
    """Mejor tanda larga por piloto de UNA sesión FP: mediana robusta y pendiente.

    Outliers intra-tanda fuera por MAD escalado (tráfico/lift-and-coast); la
    pendiente LapTime~TyreLife es proxy de degradación (confundida con fuel,
    pero comparable ENTRE pilotos del mismo evento).
    """
    lap_s = laps["LapTime"].dt.total_seconds()
    deleted = _bool_or_false(laps["Deleted"])
    df = pd.DataFrame(
        {
            "driver_number": laps["DriverNumber"].astype(str),
            "stint": laps["Stint"],
            "tyre_life": laps["TyreLife"],
            "lap_s": lap_s,
            "in_out": laps["PitInTime"].notna() | laps["PitOutTime"].notna(),
        }
    )[lap_s.notna() & ~deleted.to_numpy()]
    df = df[~df["in_out"]]
    rows = []
    for (drv, _), g in df.groupby(["driver_number", "stint"]):
        if len(g) < LONGRUN_MIN_LAPS:
            continue
        med = g["lap_s"].median()
        tol = max(LONGRUN_MAD_K * 1.4826 * (g["lap_s"] - med).abs().median(), 1.0)
        keep = g[(g["lap_s"] - med).abs() <= tol]
        if len(keep) < LONGRUN_MIN_LAPS:
            continue
        slope = (
            np.polyfit(keep["tyre_life"], keep["lap_s"], 1)[0]
            if keep["tyre_life"].nunique() > 2
            else np.nan
        )
        rows.append({"driver_number": drv, "pace": keep["lap_s"].median(), "slope": slope})
    if not rows:
        return None
    # la tanda más rápida de cada piloto (la representativa de su programa)
    per = pd.DataFrame(rows).sort_values("pace").groupby("driver_number", as_index=False).first()
    best = per["pace"].min()
    per["fp2_longrun_delta"] = (per["pace"] - best) / best * 100
    per["fp2_longrun_slope"] = per["slope"]
    return per[["driver_number", "fp2_longrun_delta", "fp2_longrun_slope"]]


def add_longrun_features(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    """Long runs de FP2 (la sesión donde vive el race pace según el EDA §4).

    Solo para el modelo de CARRERA: en el formato sprint-2022 la FP2 es
    post-quali (pero pre-carrera), y en el resto de sprints no existe.
    """
    sessions = loaders.scan_sessions(seasons=seasons, codes=["FP2"])
    rows = []
    for row in sessions.itertuples(index=False):
        p = Path(row.path) / "laps.parquet"
        if not p.exists():
            continue
        stats = _longrun_session_stats(pd.read_parquet(p))
        if stats is None:
            continue
        stats["year"] = row.year
        stats["round"] = row.round
        rows.append(stats)
    if not rows:
        master["fp2_longrun_delta"] = np.nan
        master["fp2_longrun_slope"] = np.nan
        return master
    return master.merge(
        pd.concat(rows, ignore_index=True), on=["year", "round", "driver_number"], how="left"
    )


def add_fp_features(master: pd.DataFrame, seasons: list[int] | None = None) -> pd.DataFrame:
    wide = _fp_wide(seasons)
    if wide.empty:
        for prefix in ("fp_q", "fp_r"):
            for suffix in ("gap_pct", "session_used", "no_rep", "teammate_delta"):
                master[f"{prefix}_{suffix}"] = np.nan
        return master
    master = master.merge(wide, on=["year", "round", "driver_number"], how="left")
    master = _apply_fallback(master, PRE_QUALI_FP, "fp_q")
    master = _apply_fallback(master, PRE_RACE_FP, "fp_r")
    return master
