"""Ablación v10: robustez frente a outliers, ritmo vs posición, continuidad.

Tres ideas del usuario (docs/11):
1. Outliers en el prior de circuito: clip de la desviación (±5) y/o shrinkage
   n/(n+1) según ediciones observadas — un solo finde malo no define la sede.
2. La forma que importa es el ritmo (y el delta con el compañero), no la
   posición: form_pace_pos (posición implicada por ritmo) y form_race_pace_tm.
3. Los pilotos cambian entre temporadas (reglamento, equipo):
   same_team_prev_season y events_with_team.

Misma disciplina: selección por dev (23-24), veto de holdout (25-26, −0.005).
Base: oficial v9 (V4 + params docs/07 + recencia docs/08).

Uso:
    python scripts/16_robust_priors.py [--model race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V4, RACE_FEATURES_V4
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
    "clip": swap(RACE_FEATURES_V4, {"hist_driver_race_delta_d2": "hist_driver_race_delta_d2_clip"}),
    "shrink": swap(RACE_FEATURES_V4, {"hist_driver_race_delta_d2": "hist_driver_race_delta_d2_shr"}),
    "clipshrink": swap(RACE_FEATURES_V4, {"hist_driver_race_delta_d2": "hist_driver_race_delta_d2_cs"}),
    "pace_tm": RACE_FEATURES_V4 + ["form_race_pace_tm"],
    "pace_pos": RACE_FEATURES_V4 + ["form_pace_pos"],
    "team_cont": RACE_FEATURES_V4 + ["same_team_prev_season", "events_with_team"],
}
QUALI_VARIANTS = {
    "official_v4": QUALI_FEATURES_V4,
    "clip": swap(QUALI_FEATURES_V4, {"hist_driver_quali_delta_d1": "hist_driver_quali_delta_d1_clip"}),
    "shrink": swap(QUALI_FEATURES_V4, {"hist_driver_quali_delta_d1": "hist_driver_quali_delta_d1_shr"}),
    "clipshrink": swap(QUALI_FEATURES_V4, {"hist_driver_quali_delta_d1": "hist_driver_quali_delta_d1_cs"}),
    "pace_pos": QUALI_FEATURES_V4 + ["form_pace_pos"],
    "team_cont": QUALI_FEATURES_V4 + ["same_team_prev_season", "events_with_team"],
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
        jobs.append(("RACE", "race_dataset.parquet", RACE_VARIANTS, "delta", "sample_weight", RACE_PARAMS))
    if args.model in ("quali", "both"):
        jobs.append(("QUALI", "quali_dataset.parquet", QUALI_VARIANTS, "regressor", None, QUALI_PARAMS))

    for name, filename, variants, model_type, weight_col, params in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        rows = []
        for label, features in variants.items():
            dev, hold = evaluate(ds, features, model_type, weight_col, params)
            rows.append({"variant": label, "dev": dev, "holdout": hold})
            print(f"[{name}] {label}: dev={dev:.4f} holdout={hold:.4f}", flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(out_dir / f"robust_{name.lower()}.csv", index=False)
        ref = res[res["variant"] == "official_v4"].iloc[0]
        cand = res[res["variant"] != "official_v4"].sort_values("dev", ascending=False).iloc[0]
        adopt = cand["dev"] > ref["dev"] and cand["holdout"] >= ref["holdout"] - 0.005
        print(f"[{name}] mejor: {cand['variant']} "
              f"(dev {cand['dev'] - ref['dev']:+.4f}, holdout {cand['holdout'] - ref['holdout']:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener v4'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
