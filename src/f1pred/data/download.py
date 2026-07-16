"""Descarga masiva 2022-2025: sesiones de FastF1 → caché + export parquet en data/raw.

Diseño para red corporativa lenta ("poco a poco"):
- Secuencial, con pausa (throttle) entre sesiones que requieren red.
- Reanudable: cada sesión exportada deja un _meta.json con status='ok' y se salta
  en ejecuciones posteriores. Relanzar el script continúa donde se quedó.
- Tolerante a fallos: los errores se registran en _meta.json (con traceback) y se
  reintentan hasta MAX_ATTEMPTS en ejecuciones sucesivas; después se saltan salvo
  retry_failed=True.

Todo usa backend='ergast' (Jolpica): es el único con calendario completo 2022-2025
(el índice del API oficial de F1 no publica las rondas 1-9 de 2024) y su numeración
de rondas es la canónica del proyecto. La carga de datos de sesión sigue viniendo
del livetiming de F1; ergast solo resuelve el evento.
"""

from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import pandas as pd
from fastf1 import Cache
from fastf1.exceptions import RateLimitExceededError

from f1pred.config import RAW_DIR

# Nombres de sesión de ergast → código corto. Cubre las tres eras de sprint
# (verificado: 2022 'Sprint', 2023 'Sprint Shootout', 2024-25 'Sprint Qualifying').
SESSION_CODES = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Qualifying": "Q",
    "Sprint Shootout": "SQ",
    "Sprint Qualifying": "SQ",
    "Sprint": "S",
    "Race": "R",
}

MAX_ATTEMPTS = 3

# Jolpica limita a 500 llamadas/h (fastf1 lo controla client-side y lanza
# RateLimitExceededError ANTES de hacer la petición). Cada ses.load() consume
# ~1-2 llamadas ergast además del livetiming, así que en descargas masivas el
# límite se alcanza aunque haya throttle: hay que esperar a que la ventana
# deslizante libere presupuesto, no tratarlo como fallo de la sesión.
RATE_LIMIT_WAIT_S = 20 * 60
RATE_LIMIT_MAX_WAITS = 6

# El límite "any API: 500/h" de fastf1 es global y estrangula sobre todo el
# livetiming (CDN estático de F1, ~10 llamadas/sesión, sin límite publicado).
# Lo elevamos, PERO manteniendo un tope específico para Jolpica en su límite
# real de servidor (500/h para usuarios anónimos): superarlo solo daría 429s
# y castigaría a un servicio comunitario gratuito.
GLOBAL_CALLS_PER_HOUR = 2000
JOLPICA_CALLS_PER_HOUR = 500

_rate_limits_patched = False


def _patch_rate_limits() -> None:
    """Reconfigura los limitadores client-side de fastf1 (verificado en 3.8.3:
    _RATE_LIMITS es dict de clase {patrón_url: [limitadores]} y TODOS los
    patrones que matchean una URL se aplican)."""
    global _rate_limits_patched
    if _rate_limits_patched:
        return
    from fastf1.req import (
        _CallsPerIntervalLimitRaise,
        _MinIntervalLimitDelay,
        _SessionWithRateLimiting,
    )

    limits = _SessionWithRateLimiting._RATE_LIMITS
    limits[re.compile(r"^https?://api\.jolpi\.ca.*")] = [
        _MinIntervalLimitDelay(0.25),
        _CallsPerIntervalLimitRaise(
            JOLPICA_CALLS_PER_HOUR, 60 * 60, f"jolpica: {JOLPICA_CALLS_PER_HOUR} calls/h"
        ),
    ]
    for limiters in limits.values():
        for i, lim in enumerate(limiters):
            if isinstance(lim, _CallsPerIntervalLimitRaise) and "any API" in lim._info:
                limiters[i] = _CallsPerIntervalLimitRaise(
                    GLOBAL_CALLS_PER_HOUR,
                    60 * 60,
                    f"any API: {GLOBAL_CALLS_PER_HOUR} calls/h (elevado)",
                )
    _rate_limits_patched = True


@dataclass
class SessionTask:
    year: int
    round: int
    event: str
    event_format: str
    session_name: str
    code: str


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def session_dir(task: SessionTask) -> Path:
    return RAW_DIR / str(task.year) / f"{task.round:02d}_{_slug(task.event)}" / task.code


def build_worklist(seasons: list[int], codes: list[str] | None = None) -> list[SessionTask]:
    tasks: list[SessionTask] = []
    for year in seasons:
        sched = fastf1.get_event_schedule(year, backend="ergast")
        for _, ev in sched.iterrows():
            for i in range(1, 6):
                name = ev.get(f"Session{i}")
                if not isinstance(name, str) or not name:
                    continue
                code = SESSION_CODES.get(name)
                if code is None:
                    print(f"[AVISO] Sesion desconocida '{name}' en {year} {ev['EventName']}")
                    continue
                if codes is not None and code not in codes:
                    continue
                tasks.append(
                    SessionTask(
                        year=year,
                        round=int(ev["RoundNumber"]),
                        event=str(ev["EventName"]),
                        event_format=str(ev["EventFormat"]),
                        session_name=name,
                        code=code,
                    )
                )
    return tasks


def _read_meta(out_dir: Path) -> dict | None:
    p = out_dir / "_meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_meta(out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _to_parquet_safe(df: pd.DataFrame, path: Path) -> None:
    """Escribe parquet lidiando con columnas object problemáticas de fastf1.

    - Columnas object que solo contienen bool/None (p.ej. Deleted en FP) →
      dtype nullable 'boolean'.
    - Si aun así pyarrow falla por tipos mezclados, castea las object a str
      preservando nulls.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            vals = df[col].dropna()
            if not vals.empty and vals.map(lambda v: isinstance(v, bool)).all():
                df[col] = df[col].astype("boolean")
    try:
        df.to_parquet(path)
    except Exception:  # pyarrow.lib.ArrowInvalid y similares por tipos mezclados
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].map(lambda v: None if pd.isna(v) else str(v))
        df.to_parquet(path)


def export_session(ses: fastf1.core.Session, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "laps": ses.laps,
        "results": ses.results,
        "weather": ses.weather_data,
        "race_control": ses.race_control_messages,
        "track_status": ses.track_status,
        "session_status": ses.session_status,
    }
    counts: dict[str, int] = {}
    for name, df in tables.items():
        if df is None or len(df) == 0:
            counts[name] = 0
            continue
        _to_parquet_safe(pd.DataFrame(df), out_dir / f"{name}.parquet")
        counts[name] = len(df)
    return counts


def _api_path_from_index(year: int, event_name: str, session_name: str) -> str | None:
    """Ruta exacta de la sesión según el Index.json anual del livetiming.

    Necesario para Las Vegas: la carrera es sábado noche local / domingo UTC y
    la fecha del meeting en la carpeta del CDN no coincide con el EventDate del
    calendario, así que la ruta que construye fastf1 devuelve 403 (verificado
    en 2023 y 2025). El índice anual publica el Path real de cada sesión.
    """
    import fastf1._api

    try:
        r = Cache.requests_get(
            f"https://livetiming.formula1.com/static/{year}/Index.json",
            headers=fastf1._api.headers,
        )
        index = json.loads(r.content.decode("utf-8-sig"))
    except Exception:
        return None
    for meeting in index.get("Meetings", []):
        name = meeting.get("Name", "")
        if name and name.lower() in event_name.lower():
            for ses in meeting.get("Sessions", []):
                if ses.get("Name", "").lower() == session_name.lower() and ses.get("Path"):
                    return "/static/" + ses["Path"]
    return None


def _load_and_export(task: SessionTask, out_dir: Path) -> dict[str, int]:
    ses = fastf1.get_session(task.year, task.round, task.session_name, backend="ergast")
    try:
        ses.load(laps=True, telemetry=False, weather=True, messages=True)
        return export_session(ses, out_dir)
    except RateLimitExceededError:
        raise
    except Exception:
        # Reintento con la ruta exacta del índice anual (quirk Las Vegas)
        alt_path = _api_path_from_index(task.year, task.event, task.session_name)
        if alt_path is None or alt_path == ses.api_path:
            raise
        ses = fastf1.get_session(task.year, task.round, task.session_name, backend="ergast")
        ses.api_path = alt_path
        ses.load(laps=True, telemetry=False, weather=True, messages=True)
        return export_session(ses, out_dir)


def download_one(task: SessionTask, retry_failed: bool = False) -> tuple[str, float]:
    """Devuelve (estado, segundos): estado en {ok, skip, skip_failed, error}."""
    out_dir = session_dir(task)
    meta = _read_meta(out_dir)
    if meta and meta.get("status") == "ok":
        return "skip", 0.0
    attempts = int(meta.get("attempts", 0)) if meta else 0
    if meta and meta.get("status") == "error" and attempts >= MAX_ATTEMPTS and not retry_failed:
        return "skip_failed", 0.0

    t0 = time.time()
    try:
        counts = _load_and_export(task, out_dir)
    except RateLimitExceededError:
        # No es un fallo de la sesión: no escribir meta ni consumir intentos.
        # run() se encarga de esperar y reintentar.
        raise
    except Exception:
        _write_meta(
            out_dir,
            {
                "status": "error",
                "attempts": attempts + 1,
                "task": asdict(task),
                "error": traceback.format_exc(limit=6),
                "loaded_at": datetime.now(timezone.utc).isoformat(),
                "fastf1": fastf1.__version__,
            },
        )
        return "error", time.time() - t0

    _write_meta(
        out_dir,
        {
            "status": "ok",
            "attempts": attempts + 1,
            "task": asdict(task),
            "rows": counts,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "fastf1": fastf1.__version__,
        },
    )
    return "ok", time.time() - t0


def run(
    seasons: list[int],
    throttle: float = 8.0,
    max_sessions: int = 0,
    retry_failed: bool = False,
    codes: list[str] | None = None,
) -> dict[str, int]:
    _patch_rate_limits()
    tasks = build_worklist(seasons, codes=codes)
    print(f"Worklist: {len(tasks)} sesiones de {len(seasons)} temporadas", flush=True)

    stats = {"ok": 0, "skip": 0, "skip_failed": 0, "error": 0}
    downloaded = 0
    for i, task in enumerate(tasks, 1):
        waits = 0
        while True:
            try:
                state, elapsed = download_one(task, retry_failed=retry_failed)
                break
            except RateLimitExceededError as exc:
                waits += 1
                if waits > RATE_LIMIT_MAX_WAITS:
                    print(f"[ABORT] Rate limit persistente tras {waits - 1} esperas: {exc}", flush=True)
                    print(f"Resumen parcial: {stats}", flush=True)
                    return stats
                print(
                    f"[RATE LIMIT] {exc} — pausa de {RATE_LIMIT_WAIT_S // 60} min "
                    f"(espera {waits}/{RATE_LIMIT_MAX_WAITS})...",
                    flush=True,
                )
                time.sleep(RATE_LIMIT_WAIT_S)
        stats[state] += 1
        if state in ("ok", "error"):
            downloaded += 1
            tag = "OK" if state == "ok" else "FALLO"
            print(
                f"[{i}/{len(tasks)}] {task.year} R{task.round:02d} {task.event} "
                f"{task.code} -> {tag} ({elapsed:.1f}s)",
                flush=True,
            )
            # Pausa solo tras trabajo real de red; las cargas 100% de caché
            # (menos de 2 s) no castigan a la red.
            time.sleep(throttle if elapsed > 2.0 else 0.3)
            if max_sessions and downloaded >= max_sessions:
                print(f"Limite --max-sessions={max_sessions} alcanzado.", flush=True)
                break

    print(f"Resumen: {stats}", flush=True)
    return stats


def download_ergast_tables(seasons: list[int], throttle: float = 1.0) -> None:
    """Exporta por temporada: calendario, resultados de carrera, quali y sprint
    desde ergast/Jolpica (fuente del status detallado de DNF y del histórico)."""
    from fastf1.ergast import Ergast

    _patch_rate_limits()
    erg = Ergast(result_type="pandas", auto_cast=True)
    for year in seasons:
        out = RAW_DIR / "ergast" / str(year)
        out.mkdir(parents=True, exist_ok=True)
        sched = fastf1.get_event_schedule(year, backend="ergast")
        _to_parquet_safe(pd.DataFrame(sched), out / "schedule.parquet")

        jobs = [
            ("race_results", erg.get_race_results, sched["RoundNumber"]),
            ("qualifying_results", erg.get_qualifying_results, sched["RoundNumber"]),
            (
                "sprint_results",
                erg.get_sprint_results,
                sched.loc[sched["EventFormat"] != "conventional", "RoundNumber"],
            ),
        ]
        for kind, getter, rounds in jobs:
            path = out / f"{kind}.parquet"
            expected = [int(r) for r in rounds]
            frames: list[pd.DataFrame] = []
            done: set[int] = set()
            # Reanudable de verdad: completitud por rondas, no existencia de archivo
            # (un rate limit a mitad de temporada dejaba parquets incompletos para siempre).
            if path.exists():
                prev = pd.read_parquet(path)
                if not prev.empty:
                    done = set(prev["round"].astype(int).tolist())
                    frames.append(prev)
                if set(expected) <= done:
                    print(f"[skip] {year} ergast {kind} (completo)", flush=True)
                    continue
            for rnd in [r for r in expected if r not in done]:
                waits = 0
                while True:
                    try:
                        resp = getter(season=year, round=int(rnd), limit=100)
                        if resp.content:
                            df = resp.content[0].copy()
                            df["season"] = year
                            df["round"] = int(rnd)
                            frames.append(df)
                        break
                    except RateLimitExceededError as exc:
                        waits += 1
                        if waits > RATE_LIMIT_MAX_WAITS:
                            print(f"[AVISO] ergast {kind} {year} R{rnd}: rate limit persistente, se omite", flush=True)
                            break
                        print(f"[RATE LIMIT] {exc} — pausa de {RATE_LIMIT_WAIT_S // 60} min...", flush=True)
                        time.sleep(RATE_LIMIT_WAIT_S)
                    except Exception as exc:
                        print(f"[AVISO] ergast {kind} {year} R{rnd}: {exc}", flush=True)
                        break
                time.sleep(throttle)
            if frames:
                _to_parquet_safe(pd.concat(frames, ignore_index=True), path)
                print(f"[OK] {year} ergast {kind}: {sum(len(f) for f in frames)} filas", flush=True)


def status(seasons: list[int]) -> None:
    tasks = build_worklist(seasons)
    by_state: dict[str, list[SessionTask]] = {"ok": [], "error": [], "pendiente": []}
    for task in tasks:
        meta = _read_meta(session_dir(task))
        if meta is None:
            by_state["pendiente"].append(task)
        elif meta.get("status") == "ok":
            by_state["ok"].append(task)
        else:
            by_state["error"].append(task)
    total = len(tasks)
    print(f"Total {total} | ok {len(by_state['ok'])} | error {len(by_state['error'])} | pendiente {len(by_state['pendiente'])}")
    for task in by_state["error"]:
        meta = _read_meta(session_dir(task)) or {}
        print(f"  FALLO ({meta.get('attempts', '?')} intentos): {task.year} R{task.round:02d} {task.event} {task.code}")
