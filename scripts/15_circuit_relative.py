"""Ablación v9: priors de circuito RELATIVOS a la forma del piloto/equipo.

Motivación (caso Antonelli, docs/09 §3): el prior absoluto de una edición vieja
confunde "cómo se le da la sede" con "qué nivel tenía entonces". Un rookie que
clasificó P18 en Spa 2025 no es el mismo piloto que llega líder en 2026; la
desviación vs su propia forma de entonces (P18 con forma P15 → +3) sí viaja
entre temporadas. Variantes: sustituir los hist_* absolutos decaídos (v8) por
los delta relativos, en piloto solo o en piloto+equipo.

Misma disciplina: selección por dev (23-24), veto de holdout (25-26, −0.005).
Config oficial: params (docs/07) + recencia (docs/08) + base v8 (docs/09).

Uso:
    python scripts/15_circuit_relative.py
"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V3, RACE_FEATURES_V3
from f1pred.models.baseline import (
    QUALI_PARAMS,
    RACE_PARAMS,
    RECENCY_HALFLIFE,
    walk_forward,
)


def swap(features: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(f, f) for f in features]


RACE_VARIANTS = {
    "official_v3": RACE_FEATURES_V3,
    "rel_driver": swap(RACE_FEATURES_V3, {"hist_driver_race_pos_d2": "hist_driver_race_delta_d2"}),
    "rel_both": swap(RACE_FEATURES_V3, {
        "hist_driver_race_pos_d2": "hist_driver_race_delta_d2",
        "hist_team_race_pos_d2": "hist_team_race_delta_d2",
    }),
}
QUALI_VARIANTS = {
    "official_v3": QUALI_FEATURES_V3,
    "rel_driver": swap(QUALI_FEATURES_V3, {"hist_driver_quali_pos_d1": "hist_driver_quali_delta_d1"}),
    "rel_both": swap(QUALI_FEATURES_V3, {
        "hist_driver_quali_pos_d1": "hist_driver_quali_delta_d1",
        "hist_team_race_pos_d1": "hist_team_race_delta_d1",
    }),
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
        res.to_csv(out_dir / f"circuit_relative_{name.lower()}.csv", index=False)
        ref = res[res["variant"] == "official_v3"].iloc[0]
        cand = res[res["variant"] != "official_v3"].sort_values("dev", ascending=False).iloc[0]
        adopt = cand["dev"] > ref["dev"] and cand["holdout"] >= ref["holdout"] - 0.005
        print(f"[{name}] mejor: {cand['variant']} "
              f"(dev {cand['dev'] - ref['dev']:+.4f}, holdout {cand['holdout'] - ref['holdout']:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener v3'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
