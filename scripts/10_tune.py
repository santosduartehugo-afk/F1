"""Búsqueda aleatoria de hiperparámetros de LightGBM (nunca se habían tuneado).

Disciplina anti-sobreajuste: se seleccionan los top por Spearman medio en dev
(test 2023-24) y solo esos se miran en holdout (2025-26). Se adopta un config
solo si mejora dev Y no degrada holdout frente a los params por defecto.

Uso:
    python scripts/10_tune.py [--n-configs 24] [--model race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V2, RACE_FEATURES_V2
from f1pred.models.baseline import walk_forward

RNG = np.random.RandomState(7)


def sample_config() -> dict:
    return {
        "n_estimators": int(RNG.choice([200, 300, 400, 600, 800])),
        "learning_rate": float(10 ** RNG.uniform(-1.7, -1.0)),  # 0.02 - 0.1
        "num_leaves": int(RNG.choice([15, 23, 31, 47, 63])),
        "min_child_samples": int(RNG.choice([10, 15, 20, 30, 40])),
        "subsample": float(RNG.uniform(0.7, 1.0)),
        "subsample_freq": 1,
        "colsample_bytree": float(RNG.uniform(0.6, 1.0)),
        "reg_alpha": float(10 ** RNG.uniform(-3, 0)),
        "reg_lambda": float(10 ** RNG.uniform(-3, 0.5)),
        "verbosity": -1,
        "random_state": 42,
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
    )
    dev = bt[bt["year"] <= 2024]["spearman"].mean()
    hold = bt[bt["year"] >= 2025]["spearman"].mean()
    return float(dev), float(hold)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-configs", type=int, default=24)
    parser.add_argument("--model", choices=["race", "quali", "both"], default="both")
    args = parser.parse_args()

    jobs = []
    if args.model in ("race", "both"):
        jobs.append(("RACE", "race_dataset.parquet", RACE_FEATURES_V2, "delta", "sample_weight"))
    if args.model in ("quali", "both"):
        jobs.append(("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V2, "regressor", None))

    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, filename, features, model_type, weight_col in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        # referencia: params por defecto
        dev0, hold0 = evaluate(ds, features, model_type, weight_col, None)
        print(f"[{name}] default: dev={dev0:.4f} holdout={hold0:.4f}", flush=True)

        rows = []
        for i in range(args.n_configs):
            cfg = sample_config()
            dev, hold = evaluate(ds, features, model_type, weight_col, cfg)
            rows.append({"config": i, "dev": dev, "holdout": hold, **cfg})
            print(f"[{name}] cfg {i:02d}: dev={dev:.4f} holdout={hold:.4f}", flush=True)

        res = pd.DataFrame(rows).sort_values("dev", ascending=False)
        res.to_csv(out_dir / f"tune_{name.lower()}.csv", index=False)
        best = res.iloc[0]
        print(f"\n[{name}] mejor por dev: cfg {int(best['config'])} "
              f"dev={best['dev']:.4f} (default {dev0:.4f}, delta {best['dev']-dev0:+.4f}) "
              f"holdout={best['holdout']:.4f} (default {hold0:.4f}, delta {best['holdout']-hold0:+.4f})")
        adopt = best["dev"] > dev0 and best["holdout"] >= hold0 - 0.005
        print(f"[{name}] veredicto: {'ADOPTAR' if adopt else 'mantener defaults'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
