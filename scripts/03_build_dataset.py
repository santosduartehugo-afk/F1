"""Construye los datasets de quali y carrera desde data/raw → data/processed.

Funciona con descargas parciales (usa solo sesiones con status ok).

Uso:
    python scripts/03_build_dataset.py [--seasons 2022 2023 ...]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from f1pred.config import PROCESSED_DIR, SEASONS, enable_cache
from f1pred.features.build import QUALI_FEATURES, RACE_FEATURES, build_datasets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, nargs="+", default=SEASONS)
    args = parser.parse_args()

    enable_cache()
    master, quali_ds, race_ds = build_datasets(args.seasons)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    master.to_parquet(PROCESSED_DIR / "master.parquet")
    quali_ds.to_parquet(PROCESSED_DIR / "quali_dataset.parquet")
    race_ds.to_parquet(PROCESSED_DIR / "race_dataset.parquet")

    n_events = master["event_idx"].nunique()
    print(f"master: {master.shape[0]} filas, {n_events} eventos, {master['year'].min()}-{master['year'].max()}")
    print(f"quali_ds: {quali_ds.shape[0]} filas | race_ds: {race_ds.shape[0]} filas")
    for name, ds, feats in (("QUALI", quali_ds, QUALI_FEATURES), ("RACE", race_ds, RACE_FEATURES)):
        cov = (1 - ds[feats].isna().mean()).sort_values()
        print(f"\nCobertura de features {name} (peores 8):")
        print((cov.head(8) * 100).round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
