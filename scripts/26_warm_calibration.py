"""Ablación v14: calibración de carrera con warm-up del histórico 2018-2021.

La capa Platt de victoria daba ll holdout −9.7% pero dev +0.001 porque el
calibrador arranca frío (mín. 30 eventos) DENTRO del segmento dev (docs/13 §4).
Idea del usuario: calentarlo con el histórico 2018-2021 ya descargado (v5).

Clave metodológica: v5 demostró que 2018-2021 empeora el MODELO (otra era de
coches) — aquí NO se toca el modelo. El simulador se corre walk-forward SOLO
dentro de la ventana 2018-2021 (entrena y predice en su propia era) y sus pares
(p, y) se anteponen como historia del calibrador. Las probabilidades 2022+
siguen siendo las oficiales (sim_probs_official.parquet, intactas). La
calibración es una pregunta distinta: "cuando el sim dice X%, ¿ocurre Y%?" —
propiedad de la maquinaria, plausiblemente estable entre eras. Se mide.

Uso:
    python scripts/26_warm_calibration.py [--regen]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, RACE_FEATURES_V4, build_datasets
from f1pred.models.baseline import ENSEMBLE_SEEDS, RECENCY_HALFLIFE
from f1pred.models.calibrate import rolling_platt
from f1pred.models.sim_backtest import _brier, _logloss, simulate_backtest

TARGETS = {"win": 1, "podium": 3, "points": 10}
OLD_PROBS = PROCESSED_DIR / "experiments" / "sim_probs_2018_2021.parquet"
OFFICIAL = PROCESSED_DIR / "experiments" / "sim_probs_official.parquet"
OLD_SEASONS = [2018, 2019, 2020, 2021]


def regen() -> None:
    print("[regen] construyendo datasets 2018-2021 en memoria...", flush=True)
    _, _, race_old = build_datasets(seasons=OLD_SEASONS)
    print(f"[regen] {race_old['event_idx'].nunique()} eventos viejos; simulando...", flush=True)
    probs, _ = simulate_backtest(
        race_old,
        pace_features=RACE_FEATURES_V4,
        categorical=CATEGORICAL,
        min_train_events=25,
        n_sims=4000,
        recency_halflife=RECENCY_HALFLIFE,
        seeds=ENSEMBLE_SEEDS,
    )
    probs.to_parquet(OLD_PROBS)
    print(f"[regen] {probs['event_idx'].nunique()} eventos con probs guardados", flush=True)


def score(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    rows = []
    for segment, sub in (("dev", df[df["year"].between(2023, 2024)]), ("holdout", df[df["year"] >= 2025])):
        row = {"segment": segment}
        for key in TARGETS:
            y = sub[f"y_{key}"].to_numpy()
            p = sub[f"p_{key}{suffix}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(p, y), 4)
            row[f"ll_{key}"] = round(_logloss(p, y), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regen", action="store_true")
    args = parser.parse_args()
    if args.regen or not OLD_PROBS.exists():
        regen()

    old = pd.read_parquet(OLD_PROBS)
    new = pd.read_parquet(OFFICIAL)
    # los eventos viejos se ordenan ANTES de todo el flujo oficial
    old = old.copy()
    old["event_idx"] = old["event_idx"] - 10_000
    both = pd.concat([old, new], ignore_index=True)

    # frío (solo 2022+; réplica del resultado de docs/13) vs caliente (con 2018-21)
    cold = rolling_platt(new, TARGETS)
    warm = rolling_platt(both, TARGETS)
    warm = warm[warm["event_idx"] >= 0]  # se evalúa solo el segmento oficial

    base_t = score(cold)
    cold_t = score(cold, "_cal")
    warm_t = score(warm, "_cal")
    print("\nSin calibrar:")
    print(base_t.to_string(index=False))
    print("Platt frío (solo 2022+, docs/13):")
    print(cold_t.to_string(index=False))
    print("Platt caliente (warm-up 2018-2021):")
    print(warm_t.to_string(index=False))

    for key in TARGETS:
        dd = warm_t.loc[0, f"ll_{key}"] - base_t.loc[0, f"ll_{key}"]
        dh = warm_t.loc[1, f"ll_{key}"] - base_t.loc[1, f"ll_{key}"]
        dd_c = cold_t.loc[0, f"ll_{key}"] - base_t.loc[0, f"ll_{key}"]
        adopt = dd < 0 and dh <= 0.0005
        print(f"[{key}] warm Δll dev {dd:+.4f} (frío era {dd_c:+.4f}) holdout {dh:+.4f} → "
              f"{'ADOPTAR' if adopt else 'mantener'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
