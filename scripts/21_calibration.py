"""Ablación v12c: recalibración Platt rolling sobre los simuladores.

Genera (una vez) los parquets de probabilidades por piloto de la configuración
oficial vigente y aplica la capa de calibración offline (instantánea). Métrica:
Brier/log-loss por objetivo, dev/holdout. Regla: mejora dev sin degradar
holdout, por objetivo (la capa se adopta objetivo a objetivo — la auditoría
predice ganancia en win/podium y neutro-negativo en points).

Uso:
    python scripts/21_calibration.py [--regen]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES_V6, RACE_FEATURES_V4
from f1pred.models.baseline import RECENCY_HALFLIFE
from f1pred.models.calibrate import rolling_platt
from f1pred.models.quali_sim import QualiSimulator
from f1pred.models.sim_backtest import _brier, _logloss, simulate_backtest

R_TARGETS = {"win": 1, "podium": 3, "points": 10}
Q_TARGETS = {"pole": 1, "front_row": 2, "q3": 10}

RACE_PROBS = PROCESSED_DIR / "experiments" / "sim_probs_official.parquet"
QUALI_PROBS = PROCESSED_DIR / "experiments" / "qsim_probs_official.parquet"


def regen() -> None:
    ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
    probs, _ = simulate_backtest(
        ds,
        pace_features=RACE_FEATURES_V4,
        categorical=CATEGORICAL,
        min_train_events=25,
        n_sims=4000,
        recency_halflife=RECENCY_HALFLIFE,
    )
    probs.to_parquet(RACE_PROBS)
    print("[regen] carrera lista", flush=True)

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
        sim = QualiSimulator(QUALI_FEATURES_V6).fit(train)
        p = sim.probabilities(test)
        p["event_idx"] = int(e)
        p["year"] = int(test["year"].iloc[0])
        actual = test["target"].to_numpy()
        for key, cut in Q_TARGETS.items():
            p[f"y_{key}"] = (actual <= cut).astype(int)
        chunks.append(p)
    pd.concat(chunks, ignore_index=True).to_parquet(QUALI_PROBS)
    print("[regen] quali lista", flush=True)


def score(df: pd.DataFrame, targets: dict, suffix: str = "") -> pd.DataFrame:
    rows = []
    for segment, sub in (("dev", df[df["year"] <= 2024]), ("holdout", df[df["year"] >= 2025])):
        row = {"segment": segment}
        for key in targets:
            y = sub[f"y_{key}"].to_numpy()
            p = sub[f"p_{key}{suffix}"].to_numpy()
            row[f"brier_{key}"] = round(_brier(p, y), 4)
            row[f"ll_{key}"] = round(_logloss(p, y), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regen", action="store_true")
    args = parser.parse_args()
    if args.regen or not (RACE_PROBS.exists() and QUALI_PROBS.exists()):
        regen()

    for name, path, targets in (
        ("RACE", RACE_PROBS, R_TARGETS),
        ("QUALI", QUALI_PROBS, Q_TARGETS),
    ):
        probs = pd.read_parquet(path)
        cal = rolling_platt(probs, targets)
        base_t, cal_t = score(cal, targets), score(cal, targets, "_cal")
        print(f"\n[{name}] sin calibrar:")
        print(base_t.to_string(index=False))
        print(f"[{name}] Platt rolling (renormalizado):")
        print(cal_t.to_string(index=False))
        for key in targets:
            dd = cal_t.loc[0, f"ll_{key}"] - base_t.loc[0, f"ll_{key}"]
            dh = cal_t.loc[1, f"ll_{key}"] - base_t.loc[1, f"ll_{key}"]
            adopt = dd < 0 and dh <= 0.0005
            print(f"[{name}] {key}: Δll dev {dd:+.4f} holdout {dh:+.4f} → "
                  f"{'ADOPTAR' if adopt else 'mantener'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
