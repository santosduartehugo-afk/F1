"""Experimento: peso por recencia (decaimiento exponencial por antigüedad).

Motivación: 2026 es un cambio reglamentario mayor (motores/aero nuevos); es
plausible que los datos 2022-25 pesen de más en el train. Nunca probado.
Halflife en EVENTOS (~22 = 1 temporada). Misma disciplina de siempre:
selección por dev (2023-24), veto de holdout (2025-26, tolerancia −0.005).
Referencia = modelos oficiales (params adoptados en docs/07, sin recencia).

Uso:
    python scripts/11_recency.py
"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V2, RACE_FEATURES_V2
from f1pred.models.baseline import QUALI_PARAMS, RACE_PARAMS, walk_forward

HALFLIVES = [22.0, 44.0, 88.0]


def evaluate(ds, features, model_type, weight_col, params, halflife) -> tuple[float, float]:
    bt = walk_forward(
        ds,
        features=features,
        categorical=[c for c in CATEGORICAL if c in features],
        min_train_events=25,
        sample_weight_col=weight_col,
        model_type=model_type,
        params=params,
        recency_halflife=halflife,
    )
    return (
        float(bt[bt["year"] <= 2024]["spearman"].mean()),
        float(bt[bt["year"] >= 2025]["spearman"].mean()),
    )


def main() -> int:
    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = (
        ("RACE", "race_dataset.parquet", RACE_FEATURES_V2, "delta", "sample_weight", RACE_PARAMS),
        ("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V2, "regressor", None, QUALI_PARAMS),
    )
    for name, filename, features, model_type, weight_col, params in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        dev0, hold0 = evaluate(ds, features, model_type, weight_col, params, None)
        print(f"[{name}] oficial (sin recencia): dev={dev0:.4f} holdout={hold0:.4f}", flush=True)
        rows = [{"halflife": None, "dev": dev0, "holdout": hold0}]
        for hl in HALFLIVES:
            dev, hold = evaluate(ds, features, model_type, weight_col, params, hl)
            rows.append({"halflife": hl, "dev": dev, "holdout": hold})
            print(f"[{name}] halflife {hl:.0f}: dev={dev:.4f} holdout={hold:.4f}", flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(out_dir / f"recency_{name.lower()}.csv", index=False)
        cand = res[res["halflife"].notna()].sort_values("dev", ascending=False).iloc[0]
        adopt = cand["dev"] > dev0 and cand["holdout"] >= hold0 - 0.005
        print(f"[{name}] mejor: halflife {cand['halflife']:.0f} "
              f"(dev {cand['dev'] - dev0:+.4f}, holdout {cand['holdout'] - hold0:+.4f}) "
              f"→ {'ADOPTAR' if adopt else 'mantener sin recencia'}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
