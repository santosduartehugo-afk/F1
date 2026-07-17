"""Re-tuning de hiperparámetros sobre el modelo oficial ACTUAL (v10/v11).

Los params adoptados en docs/07 se buscaron con las features V2 y sin recencia
— cinco generaciones de features atrás. El óptimo puede haberse movido.
Referencia = params oficiales vigentes; 16 configs nuevos por modelo (seed 11,
independiente del run de docs/07). Regla de siempre: mejor por dev, veto de
holdout (−0.005).

Uso:
    python scripts/18_retune.py [--n-configs 16] [--model race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V5, RACE_FEATURES_V4
from f1pred.models.baseline import (
    QUALI_PARAMS,
    RACE_PARAMS,
    RECENCY_HALFLIFE,
    walk_forward,
)


def make_sampler(seed: int):
    rng = np.random.RandomState(seed)

    def sample() -> dict:
        return {
            "n_estimators": int(rng.choice([150, 200, 300, 400, 600])),
            "learning_rate": float(10 ** rng.uniform(-1.9, -1.1)),  # 0.013 - 0.08
            "num_leaves": int(rng.choice([15, 23, 31, 47, 63])),
            "min_child_samples": int(rng.choice([15, 20, 30, 40, 60])),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "subsample_freq": 1,
            "colsample_bytree": float(rng.uniform(0.5, 1.0)),
            "reg_alpha": float(10 ** rng.uniform(-3, 0.5)),
            "reg_lambda": float(10 ** rng.uniform(-3, 1.0)),
            "verbosity": -1,
            "random_state": 42,
        }

    return sample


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
    parser.add_argument("--n-configs", type=int, default=16)
    parser.add_argument("--model", choices=["race", "quali", "both"], default="both")
    args = parser.parse_args()

    jobs = []
    if args.model in ("race", "both"):
        jobs.append(("RACE", "race_dataset.parquet", RACE_FEATURES_V4, "delta", "sample_weight", RACE_PARAMS, 11))
    if args.model in ("quali", "both"):
        jobs.append(("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V5, "regressor", None, QUALI_PARAMS, 13))

    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, filename, features, model_type, weight_col, ref_params, seed in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        dev0, hold0 = evaluate(ds, features, model_type, weight_col, ref_params)
        print(f"[{name}] oficial: dev={dev0:.4f} holdout={hold0:.4f}", flush=True)

        sample = make_sampler(seed)
        rows = []
        for i in range(args.n_configs):
            cfg = sample()
            dev, hold = evaluate(ds, features, model_type, weight_col, cfg)
            rows.append({"config": i, "dev": dev, "holdout": hold, **cfg})
            print(f"[{name}] cfg {i:02d}: dev={dev:.4f} holdout={hold:.4f}", flush=True)

        res = pd.DataFrame(rows).sort_values("dev", ascending=False)
        res.to_csv(out_dir / f"retune_{name.lower()}.csv", index=False)
        best = res.iloc[0]
        adopt = best["dev"] > dev0 and best["holdout"] >= hold0 - 0.005
        print(f"[{name}] mejor: cfg {int(best['config'])} "
              f"(dev {best['dev'] - dev0:+.4f}, holdout {best['holdout'] - hold0:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener params vigentes'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
