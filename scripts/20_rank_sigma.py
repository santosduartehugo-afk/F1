"""Ablación v12b: sigma por rango previsto en los dos simuladores.

Hallazgo (auditoría docs/13): la sigma única aplasta al favorito — carrera:
favorito p_win 0.36 vs 55% real; quali: P(pole)>0.2 predicha → 0.41 observada.
La sigma por régimen seco/mojado no lo captó (el pool ya es mayormente seco);
la hipótesis correcta es heterocedasticidad por RANGO: el residuo del
previsto-P1 es mucho menor que el del midfield.

Carrera: referencia = experiments/sim_v12_base.csv (misma configuración, del
run de 19). Quali: base y variante se computan aquí (la lista oficial acaba de
cambiar a V6). Regla: mejora ll (sobre todo ll_win/ll_pole) en dev sin degradar
holdout.

Uso:
    python scripts/20_rank_sigma.py [--part race|quali|both]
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
    for segment, sub in (
        ("dev", probs[probs["year"] <= 2024]),
        ("holdout", probs[probs["year"] >= 2025]),
    ):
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


def quali_backtest(ds: pd.DataFrame, rank_sigma: bool) -> pd.DataFrame:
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
        sim = QualiSimulator(QUALI_FEATURES_V6, rank_sigma=rank_sigma).fit(train)
        probs = sim.probabilities(test)
        probs["year"] = int(test["year"].iloc[0])
        actual = test["target"].to_numpy()
        for key, cut in Q_TARGETS.items():
            probs[f"y_{key}"] = (actual <= cut).astype(int)
        chunks.append(probs)
    return pd.concat(chunks, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["race", "quali", "both"], default="both")
    args = parser.parse_args()
    out_dir = PROCESSED_DIR / "experiments"

    if args.part in ("race", "both"):
        ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
        probs, _ = simulate_backtest(
            ds,
            pace_features=RACE_FEATURES_V4,
            categorical=CATEGORICAL,
            min_train_events=25,
            n_sims=4000,
            recency_halflife=RECENCY_HALFLIFE,
            rank_sigma=True,
        )
        table = seg_table(probs, TARGETS)
        table.to_csv(out_dir / "sim_v12_rank.csv", index=False)
        base = pd.read_csv(out_dir / "sim_v12_base.csv")
        print("[RACE-SIM] base:")
        print(base.to_string(index=False))
        print("[RACE-SIM] rank_sigma:")
        print(table.to_string(index=False))
        d_dev = table.loc[0, "ll_mean"] - base.loc[0, "ll_mean"]
        d_hold = table.loc[1, "ll_mean"] - base.loc[1, "ll_mean"]
        print(f"[RACE-SIM] Δll_mean dev {d_dev:+.4f} holdout {d_hold:+.4f} | "
              f"Δll_win dev {table.loc[0, 'll_win'] - base.loc[0, 'll_win']:+.4f} "
              f"holdout {table.loc[1, 'll_win'] - base.loc[1, 'll_win']:+.4f} → "
              f"{'ADOPTAR' if d_dev < 0 and d_hold <= 0.001 else 'mantener'}\n", flush=True)

    if args.part in ("quali", "both"):
        ds = pd.read_parquet(PROCESSED_DIR / "quali_dataset.parquet")
        base_t = seg_table(quali_backtest(ds, rank_sigma=False), Q_TARGETS)
        rank_t = seg_table(quali_backtest(ds, rank_sigma=True), Q_TARGETS)
        base_t.to_csv(out_dir / "qsim_v12_base.csv", index=False)
        rank_t.to_csv(out_dir / "qsim_v12_rank.csv", index=False)
        print("[QUALI-SIM] base (V6):")
        print(base_t.to_string(index=False))
        print("[QUALI-SIM] rank_sigma:")
        print(rank_t.to_string(index=False))
        d_dev = rank_t.loc[0, "ll_mean"] - base_t.loc[0, "ll_mean"]
        d_hold = rank_t.loc[1, "ll_mean"] - base_t.loc[1, "ll_mean"]
        print(f"[QUALI-SIM] Δll_mean dev {d_dev:+.4f} holdout {d_hold:+.4f} | "
              f"Δll_pole dev {rank_t.loc[0, 'll_pole'] - base_t.loc[0, 'll_pole']:+.4f} "
              f"holdout {rank_t.loc[1, 'll_pole'] - base_t.loc[1, 'll_pole']:+.4f} → "
              f"{'ADOPTAR' if d_dev < 0 and d_hold <= 0.001 else 'mantener'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
