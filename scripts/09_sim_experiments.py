"""Ablación del simulador: sigma por circuito, colas gordas, DNF correlacionado.

Métrica: log-loss y Brier de P(podio)/P(puntos)/P(victoria), por segmento
(dev 2023-24 / holdout 2025-26). Menor = mejor. Se adopta lo que mejore el
log-loss medio en dev sin degradar el holdout.
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, RACE_FEATURES_V2
from f1pred.models.sim_backtest import TARGETS, _brier, _logloss, simulate_backtest

VARIANTS = {
    "v4_base": {},
    "csigma": {"circuit_sigma": True},
    "t5": {"t_dof": 5},
    "team_rho": {"team_dnf_rho": 0.35},
    "all": {"circuit_sigma": True, "t_dof": 5, "team_dnf_rho": 0.35},
}


def segment_scores(probs: pd.DataFrame, variant: str) -> list[dict]:
    rows = []
    for segment, sub in (
        ("dev 23-24", probs[probs["year"] <= 2024]),
        ("holdout 25-26", probs[probs["year"] >= 2025]),
        ("total", probs),
    ):
        if sub.empty:
            continue
        row = {"variant": variant, "segment": segment, "n": sub["event_idx"].nunique()}
        ll_sum = 0.0
        for key in TARGETS:
            y = sub[f"y_{key}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(sub[f"p_{key}"].to_numpy(), y), 4)
            ll = _logloss(sub[f"p_{key}"].to_numpy(), y)
            row[f"ll_{key}"] = round(ll, 4)
            ll_sum += ll
        row["ll_mean"] = round(ll_sum / len(TARGETS), 4)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=4000)
    parser.add_argument("--min-train-events", type=int, default=25)
    args = parser.parse_args()

    ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for variant, kwargs in VARIANTS.items():
        probs, _ = simulate_backtest(
            ds,
            pace_features=RACE_FEATURES_V2,
            categorical=CATEGORICAL,
            min_train_events=args.min_train_events,
            n_sims=args.n_sims,
            **kwargs,
        )
        probs.to_parquet(out_dir / f"sim_{variant}.parquet")
        results.extend(segment_scores(probs, variant))
        print(f"[{variant}] listo", flush=True)

    table = pd.DataFrame(results)
    table.to_csv(out_dir / "sim_ablation.csv", index=False)
    print("\n===== Ablación del simulador (menor = mejor) =====")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
