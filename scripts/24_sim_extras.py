"""Ablación v13c: recalibración del hazard de DNF y sigma de quali en mojado.

1. dnf_platt (RaceSimulator): Platt sobre las probabilidades out-of-fold del
   logístico de DNF (auditoría: sobrepredice ~30% en circuitos SC-prior alto,
   no discrimina en los quintiles bajos). Referencia: sim_v12_base.csv.
2. wet_sigma (QualiSimulator): sigma partida por lluvia vista en los libres
   (señal pre-quali legal). Referencia: qsim_v12_base.csv.

Regla: mejora ll_mean en dev sin degradar holdout (+0.001 tolerancia).

Uso:
    python scripts/24_sim_extras.py [--part race|quali|both]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V6, RACE_FEATURES_V4
from f1pred.models.baseline import RECENCY_HALFLIFE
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
          f"{'ADOPTAR' if d_dev < 0 and d_hold <= 0.001 else 'mantener'}\n", flush=True)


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
            dnf_platt=True,
        )
        table = seg_table(probs, TARGETS)
        table.to_csv(out_dir / "sim_v13_dnfplatt.csv", index=False)
        base = pd.read_csv(out_dir / "sim_v12_base.csv")
        print("[DNF-PLATT] base:")
        print(base.to_string(index=False))
        print("[DNF-PLATT] variante:")
        print(table.to_string(index=False))
        verdict("DNF-PLATT", base, table)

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
            sim = QualiSimulator(QUALI_FEATURES_V6, wet_sigma=True).fit(train)
            p = sim.probabilities(test)
            p["year"] = int(test["year"].iloc[0])
            actual = test["target"].to_numpy()
            for key, cut in Q_TARGETS.items():
                p[f"y_{key}"] = (actual <= cut).astype(int)
            chunks.append(p)
        table = seg_table(pd.concat(chunks, ignore_index=True), Q_TARGETS)
        table.to_csv(out_dir / "qsim_v13_wetsigma.csv", index=False)
        base = pd.read_csv(out_dir / "qsim_v12_base.csv")
        print("[WET-SIGMA] base:")
        print(base.to_string(index=False))
        print("[WET-SIGMA] variante:")
        print(table.to_string(index=False))
        verdict("WET-SIGMA", base, table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
