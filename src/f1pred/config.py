"""Configuración central: rutas del proyecto y caché de FastF1."""

from pathlib import Path

import truststore

# La red corporativa intercepta TLS con un certificado propio; hay que usar el
# almacén de certificados de Windows en lugar del bundle de certifi. Debe
# ejecutarse antes de que fastf1/requests abran conexiones.
truststore.inject_into_ssl()

import fastf1  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Temporadas objetivo del proyecto (datos livetiming completos desde 2018,
# pero 2022+ evita el cambio reglamentario de coches de efecto suelo).
# 2026 en curso: se descarga hasta la fecha (YTD) para tener la forma al día.
SEASONS = [2022, 2023, 2024, 2025, 2026]


def enable_cache() -> None:
    """Activa la caché de FastF1 en data/cache. Llamar antes de cargar sesiones."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
