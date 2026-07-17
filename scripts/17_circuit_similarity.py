"""Ablación v11: similitud entre circuitos.

Idea (usuario): tener en cuenta las características del circuito y el parecido
con otros, para pesar más el ritmo/resultados en circuitos similares. Las
features sim_* (similarity.py) generalizan el prior de sede: media ponderada
por parecido × recencia de las desviaciones vs forma en TODOS los eventos
pasados (el mismo circuito pesa 1, los parecidos menos, los opuestos casi 0).

Variantes: añadir sim_* al oficial; y sustituir el prior de sede por su
versión generalizada (¿lo subsume?).

Misma disciplina: selección por dev (23-24), veto de holdout (25-26, −0.005).
Base: oficial v10 (quali V5 / carrera V4 + params + recencia).

Uso:
    python scripts/17_circuit_similarity.py [--model race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V5, RACE_FEATURES_V4
from f1pred.models.baseline import (
    QUALI_PARAMS,
    RACE_PARAMS,
    RECENCY_HALFLIFE,
    walk_forward,
)


def swap(features: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(f, f) for f in features]


RACE_VARIANTS = {
    "official_v4": RACE_FEATURES_V4,
    "add_driver": RACE_FEATURES_V4 + ["sim_driver_race_delta"],
    "add_team": RACE_FEATURES_V4 + ["sim_team_race_delta", "sim_team_pace"],
    "add_all": RACE_FEATURES_V4 + ["sim_driver_race_delta", "sim_team_race_delta", "sim_team_pace"],
    "replace": swap(RACE_FEATURES_V4, {
        "hist_driver_race_delta_d2": "sim_driver_race_delta",
        "hist_team_race_delta_d2": "sim_team_race_delta",
    }),
}
QUALI_VARIANTS = {
    "official_v5": QUALI_FEATURES_V5,
    "add_driver": QUALI_FEATURES_V5 + ["sim_driver_quali_delta"],
    "add_team": QUALI_FEATURES_V5 + ["sim_team_race_delta", "sim_team_pace"],
    "add_all": QUALI_FEATURES_V5 + ["sim_driver_quali_delta", "sim_team_race_delta", "sim_team_pace"],
    "replace": swap(QUALI_FEATURES_V5, {
        "hist_driver_quali_delta_d1": "sim_driver_quali_delta",
        "hist_team_race_delta_d1": "sim_team_race_delta",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["race", "quali", "both"], default="both")
    args = parser.parse_args()

    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.model in ("race", "both"):
        jobs.append(("RACE", "race_dataset.parquet", RACE_VARIANTS, "delta", "sample_weight", RACE_PARAMS, "official_v4"))
    if args.model in ("quali", "both"):
        jobs.append(("QUALI", "quali_dataset.parquet", QUALI_VARIANTS, "regressor", None, QUALI_PARAMS, "official_v5"))

    for name, filename, variants, model_type, weight_col, params, ref_name in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        rows = []
        for label, features in variants.items():
            dev, hold = evaluate(ds, features, model_type, weight_col, params)
            rows.append({"variant": label, "dev": dev, "holdout": hold})
            print(f"[{name}] {label}: dev={dev:.4f} holdout={hold:.4f}", flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(out_dir / f"similarity_{name.lower()}.csv", index=False)
        ref = res[res["variant"] == ref_name].iloc[0]
        cand = res[res["variant"] != ref_name].sort_values("dev", ascending=False).iloc[0]
        adopt = cand["dev"] > ref["dev"] and cand["holdout"] >= ref["holdout"] - 0.005
        print(f"[{name}] mejor: {cand['variant']} "
              f"(dev {cand['dev'] - ref['dev']:+.4f}, holdout {cand['holdout'] - ref['holdout']:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener oficial'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
