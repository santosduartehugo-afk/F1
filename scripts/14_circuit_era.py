"""Ablación v8: priors de circuito con conciencia de era.

Motivación (docs/08 §4): el benchmark contra el mercado destapó que los
hist_* por circuito son expanding sin decaer — mezclan eras reglamentarias
(Verstappen pole-pole-pole en Spa 2022-24 con un coche que ya no domina).
Variantes: sustituir los priors planos por versiones EWM con semivida de 1 o 2
EDICIONES (~años), y añadir el ritmo del coche en el circuito (hist_team_race_
pace_d1). La clave de sede corregida (circuit_key, renombres 2026) ya está en
el dataset base y beneficia a todas las variantes por igual.

Misma disciplina: selección por dev (23-24), veto de holdout (25-26, −0.005).
Configuración oficial vigente: params adoptados (docs/07) + recencia (docs/08).

Uso:
    python scripts/14_circuit_era.py
"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V2, RACE_FEATURES_V2
from f1pred.models.baseline import (
    QUALI_PARAMS,
    RACE_PARAMS,
    RECENCY_HALFLIFE,
    walk_forward,
)


def swap(features: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(f, f) for f in features]


RACE_D1 = {"hist_driver_race_pos": "hist_driver_race_pos_d1",
           "hist_team_race_pos": "hist_team_race_pos_d1"}
RACE_D2 = {"hist_driver_race_pos": "hist_driver_race_pos_d2",
           "hist_team_race_pos": "hist_team_race_pos_d2"}
QUALI_D1 = {"hist_driver_quali_pos": "hist_driver_quali_pos_d1",
            "hist_team_race_pos": "hist_team_race_pos_d1"}
QUALI_D2 = {"hist_driver_quali_pos": "hist_driver_quali_pos_d2",
            "hist_team_race_pos": "hist_team_race_pos_d2"}

RACE_VARIANTS = {
    "official": RACE_FEATURES_V2,
    "d1": swap(RACE_FEATURES_V2, RACE_D1),
    "d2": swap(RACE_FEATURES_V2, RACE_D2),
    "d1_pace": swap(RACE_FEATURES_V2, RACE_D1) + ["hist_team_race_pace_d1"],
}
QUALI_VARIANTS = {
    "official": QUALI_FEATURES_V2,
    "d1": swap(QUALI_FEATURES_V2, QUALI_D1),
    "d2": swap(QUALI_FEATURES_V2, QUALI_D2),
    "d1_pace": swap(QUALI_FEATURES_V2, QUALI_D1) + ["hist_team_race_pace_d1"],
}


def evaluate(ds, features, model_type, weight_col, params) -> tuple[float, float]:
    bt = walk_forward(
        ds,
        features=features,
        categorical=[c for c in CATEGORICAL if c in features],
        min_train_events=25,
        sample_weight_col=weight_col,
        model_type=model_type,
        params=params,
        recency_halflife=RECENCY_HALFLIFE,
    )
    return (
        float(bt[bt["year"] <= 2024]["spearman"].mean()),
        float(bt[bt["year"] >= 2025]["spearman"].mean()),
    )


def main() -> int:
    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = (
        ("RACE", "race_dataset.parquet", RACE_VARIANTS, "delta", "sample_weight", RACE_PARAMS),
        ("QUALI", "quali_dataset.parquet", QUALI_VARIANTS, "regressor", None, QUALI_PARAMS),
    )
    for name, filename, variants, model_type, weight_col, params in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        rows = []
        for label, features in variants.items():
            dev, hold = evaluate(ds, features, model_type, weight_col, params)
            rows.append({"variant": label, "dev": dev, "holdout": hold})
            print(f"[{name}] {label}: dev={dev:.4f} holdout={hold:.4f}", flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(out_dir / f"circuit_era_{name.lower()}.csv", index=False)
        ref = res[res["variant"] == "official"].iloc[0]
        cand = res[res["variant"] != "official"].sort_values("dev", ascending=False).iloc[0]
        adopt = cand["dev"] > ref["dev"] and cand["holdout"] >= ref["holdout"] - 0.005
        print(f"[{name}] mejor: {cand['variant']} "
              f"(dev {cand['dev'] - ref['dev']:+.4f}, holdout {cand['holdout'] - ref['holdout']:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener oficial'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
