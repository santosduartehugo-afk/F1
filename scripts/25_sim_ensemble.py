"""Verificación v13: simuladores con el ensemble de semillas adoptado en ranking.

El modelo de ritmo del simulador es el mismo modelo de ranking: si el ensemble
entra en uno debe entrar en el otro, pero las métricas probabilísticas hay que
verificarlas (la sigma OOF se recalcula sobre los residuos del ensemble, que
son algo menores → el sim se afila; ¿sigue calibrado?).

Referencias: sim_v12_base.csv y qsim_v12_base.csv. Regla: ll_mean dev mejora o
empata sin degradar holdout (+0.001).

Uso:
    python scripts/25_sim_ensemble.py [--part race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V6, RACE_FEATURES_V4
from f1pred.models.baseline import ENSEMBLE_SEEDS, RECENCY_HALFLIFE
from f1pred.models.quali_sim import QualiSimulator
from f1pred.models.sim_backtest import TARGETS, _brier, _logloss, simulate_backtest

Q_TARGETS = {"pole": 1, "front_row": 2, "q3": 10}


def seg_table(probs: pd.DataFrame, targets: dict) -> pd.DataFrame:
    rows = []
    for segment, sub in (("dev", probs[probs["year"] <= 2024]), ("holdout", probs[probs["year"] >= 2025])):
        row = {"segment": segment}
        ll_sum = 0.0
        for key in targets:
            y = sub[f"y_{key}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(sub[f"p_{key}"].to_numpy(), y), 4)
            ll = _logloss(sub[f"p_{key}"].to_numpy(), y)
            row[f"ll_{key}"] = round(ll, 4)
            ll_sum += ll
        row["ll_mean"] = round(ll_sum / len(targets), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(name: str, base: pd.DataFrame, var: pd.DataFrame) -> None:
    d_dev = var.loc[0, "ll_mean"] - base.loc[0, "ll_mean"]
    d_hold = var.loc[1, "ll_mean"] - base.loc[1, "ll_mean"]
    print(f"[{name}] Δll_mean dev {d_dev:+.4f} holdout {d_hold:+.4f} → "
          f"{'OK, adoptar en sim' if d_dev <= 0.0005 and d_hold <= 0.001 else 'NO adoptar en sim'}\n",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["race", "quali", "both"], default="both")
    args = parser.parse_args()
    out_dir = PROCESSED_DIR / "experiments"

    if args.part in ("race", "both"):
        ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
        probs, _ = simulate_backtest(
            ds, pace_features=RACE_FEATURES_V4, categorical=CATEGORICAL,
            min_train_events=25, n_sims=4000, recency_halflife=RECENCY_HALFLIFE,
            seeds=ENSEMBLE_SEEDS,
        )
        table = seg_table(probs, TARGETS)
        table.to_csv(out_dir / "sim_v13_ensemble.csv", index=False)
        probs.to_parquet(out_dir / "sim_probs_ensemble.parquet")
        base = pd.read_csv(out_dir / "sim_v12_base.csv")
        print("[SIM-ENS] base:")
        print(base.to_string(index=False))
        print("[SIM-ENS] ensemble:")
        print(table.to_string(index=False))
        verdict("SIM-ENS", base, table)

    if args.part in ("quali", "both"):
        ds = pd.read_parquet(PROCESSED_DIR / "quali_dataset.parquet")
        ds = ds.sort_values("event_idx").reset_index(drop=True)
        for c in ("driver_id", "team_id", "event"):
            ds[c] = ds[c].astype("category")
        events = np.sort(ds["event_idx"].unique())
        chunks = []
        for e in events[25:]:
            train = ds[ds["event_idx"] < e].copy()
            test = ds[ds["event_idx"] == e]
            if len(test) < 10 or len(train) < 200:
                continue
            train["sample_weight"] = 0.5 ** ((e - train["event_idx"]) / RECENCY_HALFLIFE)
            sim = QualiSimulator(QUALI_FEATURES_V6, seeds=ENSEMBLE_SEEDS).fit(train)
            p = sim.probabilities(test)
            p["event_idx"] = int(e)
            p["year"] = int(test["year"].iloc[0])
            actual = test["target"].to_numpy()
            for key, cut in Q_TARGETS.items():
                p[f"y_{key}"] = (actual <= cut).astype(int)
            chunks.append(p)
        allp = pd.concat(chunks, ignore_index=True)
        table = seg_table(allp, Q_TARGETS)
        table.to_csv(out_dir / "qsim_v13_ensemble.csv", index=False)
        allp.to_parquet(out_dir / "qsim_probs_ensemble.parquet")
        base = pd.read_csv(out_dir / "qsim_v12_base.csv")
        print("[QSIM-ENS] base:")
        print(base.to_string(index=False))
        print("[QSIM-ENS] ensemble:")
        print(table.to_string(index=False))
        verdict("QSIM-ENS", base, table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
