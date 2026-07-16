"""Descarga completa 2022-2025 (FP+Q+Sprint+R, sin telemetría) con export a parquet.

Reanudable: relanzar continúa donde se quedó. Pensado para correr en segundo
plano sin saturar la red (una sesión cada vez, con pausa entre descargas).

Uso:
    python scripts/02_download_all.py                    # todo, pausa 8s
    python scripts/02_download_all.py --throttle 15      # más suave aún
    python scripts/02_download_all.py --max-sessions 50  # un lote y parar
    python scripts/02_download_all.py --status           # ver progreso
    python scripts/02_download_all.py --retry-failed     # reintentar fallos agotados
"""

import argparse
import sys

# Log legible aunque se redirija a archivo (Start-Process usa cp1252 por defecto)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from f1pred.config import SEASONS, enable_cache
from f1pred.data import download


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, nargs="+", default=SEASONS)
    parser.add_argument("--throttle", type=float, default=8.0,
                        help="pausa en segundos tras cada descarga real (default 8)")
    parser.add_argument("--max-sessions", type=int, default=0,
                        help="parar tras N descargas reales (0 = sin límite)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="reintentar sesiones con los reintentos agotados")
    parser.add_argument("--skip-ergast", action="store_true",
                        help="no descargar las tablas ergast (calendario/resultados)")
    parser.add_argument("--codes", type=str, nargs="+", default=None,
                        help="limitar a estos códigos de sesión (p.ej. Q R)")
    parser.add_argument("--status", action="store_true", help="mostrar progreso y salir")
    args = parser.parse_args()

    enable_cache()
    if args.status:
        download.status(args.seasons)
        return 0

    if not args.skip_ergast:
        download.download_ergast_tables(args.seasons)

    stats = download.run(
        args.seasons,
        throttle=args.throttle,
        max_sessions=args.max_sessions,
        retry_failed=args.retry_failed,
        codes=args.codes,
    )
    return 0 if stats["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
