"""Descarga y cachea una muestra representativa de datos para el EDA inicial.

- Calendarios 2022-2025 (alcance del dataset)
- Bahréin 2025: fin de semana estándar completo (FP1, FP2, FP3, Q, R)
- Australia 2025: quali + carrera en mojado (para ver datos de clima/lluvia)
- Telemetría completa solo para la Q de Bahréin (inspección de canales)

Todo queda en la caché de FastF1 (data/cache), así que las cargas posteriores
son casi instantáneas y offline.
"""

import sys
import time
import traceback

import fastf1

from f1pred.config import enable_cache


def load_session(year: int, gp: str, session: str, telemetry: bool = False):
    t0 = time.time()
    try:
        ses = fastf1.get_session(year, gp, session)
        ses.load(laps=True, telemetry=telemetry, weather=True, messages=True)
        n_laps = len(ses.laps) if ses.laps is not None else 0
        n_res = len(ses.results) if ses.results is not None else 0
        print(
            f"[OK] {year} {gp} {session}: {n_laps} vueltas, {n_res} pilotos, "
            f"telemetria={telemetry}, {time.time() - t0:.1f}s",
            flush=True,
        )
        return ses
    except Exception:
        print(f"[FALLO] {year} {gp} {session}:", flush=True)
        traceback.print_exc()
        return None


def main() -> int:
    enable_cache()
    print(f"FastF1 {fastf1.__version__}", flush=True)

    for year in (2022, 2023, 2024, 2025):
        sched = fastf1.get_event_schedule(year)
        n_sprint = (sched["EventFormat"] != "conventional").sum()
        print(
            f"[OK] Calendario {year}: {len(sched)} eventos "
            f"({n_sprint} con formato no convencional)",
            flush=True,
        )

    ok = True
    for ses_name in ("FP1", "FP2", "FP3", "R"):
        ok &= load_session(2025, "Bahrain", ses_name) is not None
    # Q con telemetría completa (coche + posición) para inspeccionar canales
    ok &= load_session(2025, "Bahrain", "Q", telemetry=True) is not None

    for ses_name in ("Q", "R"):
        ok &= load_session(2025, "Australia", ses_name) is not None

    print("Descarga de muestra completada." if ok else "Completado con fallos.", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
