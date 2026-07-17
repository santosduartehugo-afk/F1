"""Backtest de calibración del simulador de quali (P(pole)/P(1ª fila)/P(Q3)).

Walk-forward estricto como siempre: para cada evento se ajusta solo con eventos
anteriores. Métrica: Brier y log-loss por objetivo y segmento + curva de
calibración. Es cuantificación de incertidumbre sobre el modelo de quali oficial,
no un modelo nuevo (el ranking subyacente es el mismo).

Uso:
    python scripts/12_quali_sim_backtest.py [--n-sims 4000]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import QUALI_FEATURES_V4
from f1pred.models.quali_sim import QualiSimulator
from f1pred.models.sim_backtest import _brier, _logloss

TARGETS = {"pole": 1, "front_row": 2, "q3": 10}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=4000)
    parser.add_argument("--min-train-events", type=int, default=25)
    args = parser.parse_args()

    ds = pd.read_parquet(PROCESSED_DIR / "quali_dataset.parquet")
    ds = ds.sort_values("event_idx").reset_index(drop=True)
    for c in ("driver_id", "team_id", "event"):
        ds[c] = ds[c].astype("category")

    events = np.sort(ds["event_idx"].unique())
    chunks = []
    for e in events[args.min_train_events:]:
        train = ds[ds["event_idx"] < e]
        test = ds[ds["event_idx"] == e]
        if len(test) < 10 or len(train) < 200:
            continue
        sim = QualiSimulator(QUALI_FEATURES_V4, n_sims=args.n_sims).fit(train)
        probs = sim.probabilities(test)
        probs["event_idx"] = int(e)
        probs["year"] = int(test["year"].iloc[0])
        actual = test["target"].to_numpy()
        for key, cut in TARGETS.items():
            probs[f"y_{key}"] = (actual <= cut).astype(int)
        chunks.append(probs)
        print(f"[{int(e)}] {test['event'].iloc[0]} {int(test['year'].iloc[0])} listo", flush=True)

    out = pd.concat(chunks, ignore_index=True)
    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "quali_sim_backtest.parquet")

    rows = []
    for segment, sub in (
        ("dev 23-24", out[out["year"] <= 2024]),
        ("holdout 25-26", out[out["year"] >= 2025]),
        ("total", out),
    ):
        row = {"segment": segment, "n": sub["event_idx"].nunique()}
        for key in TARGETS:
            p, y = sub[f"p_{key}"].to_numpy(), sub[f"y_{key}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(p, y), 4)
            row[f"ll_{key}"] = round(_logloss(p, y), 4)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "quali_sim_scores.csv", index=False)
    print("\n===== Simulador de quali (menor = mejor) =====")
    print(table.to_string(index=False))

    # calibración de P(pole): predicho vs observado por bins
    bins = pd.cut(out["p_pole"], [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
    cal = out.groupby(bins, observed=True).agg(
        pred=("p_pole", "mean"), obs=("y_pole", "mean"), n=("y_pole", "size")
    )
    print("\nCalibración P(pole):")
    print(cal.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
