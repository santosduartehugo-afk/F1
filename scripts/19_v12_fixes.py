"""Ablación v12: fixes de la auditoría probabilística (docs/13).

1. RANKING — gating de FP mojada: fp_*_gap_dry (NaN si la sesión usada fue
   mojada) en lugar de fp_*_gap_pct, en carrera y quali.
2. SIMULADOR — sigma por régimen seco/mojado (regime_sigma): la sigma global
   aplasta a los favoritos en seco (favorito p_win 0.36 vs 55% real medido).
   Se mide en Brier/log-loss, con atención a ll_win.

Misma disciplina: dev decide, holdout veta (−0.005). Base: oficial v12
(features V4/V5 + params del retune docs/13 + recencia).

Uso:
    python scripts/19_v12_fixes.py [--part rank|sim|both]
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
from f1pred.models.sim_backtest import TARGETS, _brier, _logloss, simulate_backtest


def swap(features: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(f, f) for f in features]


def evaluate_rank(ds, features, model_type, weight_col, params) -> tuple[float, float]:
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


def sim_scores(ds, **sim_kwargs) -> pd.DataFrame:
    probs, _ = simulate_backtest(
        ds,
        pace_features=RACE_FEATURES_V4,
        categorical=CATEGORICAL,
        min_train_events=25,
        n_sims=4000,
        recency_halflife=RECENCY_HALFLIFE,
        **sim_kwargs,
    )
    rows = []
    for segment, sub in (
        ("dev", probs[probs["year"] <= 2024]),
        ("holdout", probs[probs["year"] >= 2025]),
    ):
        row = {"segment": segment}
        ll_sum = 0.0
        for key in TARGETS:
            y = sub[f"y_{key}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(sub[f"p_{key}"].to_numpy(), y), 4)
            ll = _logloss(sub[f"p_{key}"].to_numpy(), y)
            row[f"ll_{key}"] = round(ll, 4)
            ll_sum += ll
        row["ll_mean"] = round(ll_sum / len(TARGETS), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["rank", "sim", "both"], default="both")
    args = parser.parse_args()
    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("rank", "both"):
        jobs = (
            ("RACE", "race_dataset.parquet", RACE_FEATURES_V4,
             {"fp_r_gap_pct": "fp_r_gap_dry"}, "delta", "sample_weight", RACE_PARAMS),
            ("QUALI", "quali_dataset.parquet", QUALI_FEATURES_V5,
             {"fp_q_gap_pct": "fp_q_gap_dry"}, "regressor", None, QUALI_PARAMS),
        )
        for name, filename, feats, mapping, model_type, weight_col, params in jobs:
            ds = pd.read_parquet(PROCESSED_DIR / filename)
            dev0, hold0 = evaluate_rank(ds, feats, model_type, weight_col, params)
            dev1, hold1 = evaluate_rank(ds, swap(feats, mapping), model_type, weight_col, params)
            adopt = dev1 > dev0 and hold1 >= hold0 - 0.005
            print(f"[{name}] oficial:  dev={dev0:.4f} holdout={hold0:.4f}", flush=True)
            print(f"[{name}] fp_gate:  dev={dev1:.4f} holdout={hold1:.4f} "
                  f"(Δdev {dev1 - dev0:+.4f}, Δhold {hold1 - hold0:+.4f}) "
                  f"→ {'ADOPTAR' if adopt else 'mantener'}\n", flush=True)

    if args.part in ("sim", "both"):
        ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
        base = sim_scores(ds)
        reg = sim_scores(ds, regime_sigma=True)
        base.to_csv(out_dir / "sim_v12_base.csv", index=False)
        reg.to_csv(out_dir / "sim_v12_regime.csv", index=False)
        print("[SIM] base (params retune):")
        print(base.to_string(index=False))
        print("[SIM] regime_sigma:")
        print(reg.to_string(index=False), flush=True)
        d_dev = reg.loc[0, "ll_mean"] - base.loc[0, "ll_mean"]
        d_hold = reg.loc[1, "ll_mean"] - base.loc[1, "ll_mean"]
        d_win_h = reg.loc[1, "ll_win"] - base.loc[1, "ll_win"]
        adopt = d_dev < 0 and d_hold <= 0.001
        print(f"[SIM] Δll_mean dev {d_dev:+.4f}, holdout {d_hold:+.4f}, "
              f"Δll_win holdout {d_win_h:+.4f} → "
              f"{'ADOPTAR regime_sigma' if adopt else 'mantener sigma global'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
