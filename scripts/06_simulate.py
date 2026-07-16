"""Simulador Monte Carlo de carrera: backtest probabilístico + tabla de un GP.

Uso:
    python scripts/06_simulate.py [--n-sims 4000] [--event "Abu Dhabi"] [--year 2025]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, RACE_FEATURES_V2
from f1pred.models.sim_backtest import calibration, score, simulate_backtest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=4000)
    parser.add_argument("--min-train-events", type=int, default=25)
    parser.add_argument("--event", type=str, default="Abu Dhabi")
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
    probs, races = simulate_backtest(
        ds,
        pace_features=RACE_FEATURES_V2,
        categorical=CATEGORICAL,
        min_train_events=args.min_train_events,
        n_sims=args.n_sims,
    )

    out = PROCESSED_DIR / "simulation"
    out.mkdir(parents=True, exist_ok=True)
    probs.to_parquet(out / "sim_probs.parquet")
    races.to_csv(out / "sim_races.csv", index=False)

    print(f"=== Simulador Monte Carlo ({args.n_sims} sims/carrera, {len(races)} carreras) ===")
    print(f"Ranking: Spearman medio {races['spearman'].mean():.3f} "
          f"| podio {races['podium_hits'].mean():.2f}/3 | ganador {races['winner_hit'].mean():.1%}")

    print("\n--- Scoring probabilístico (menor = mejor) ---")
    sc = score(probs)
    print(sc.to_string(index=False))
    for key in ("podium", "points", "win"):
        b_sim = sc.loc[sc["target"] == key, "brier_sim"].iloc[0]
        b_grid = sc.loc[sc["target"] == key, "brier_grid"].iloc[0]
        verdict = "MEJOR" if b_sim < b_grid else "peor"
        print(f"  {key}: simulador {verdict} que la parrilla ({b_sim} vs {b_grid} Brier)")

    print("\n--- Calibración P(podio) (predicho vs observado) ---")
    print(calibration(probs, "podium").to_string(index=False))

    # Tabla de ejemplo de un GP
    ev = probs[(probs["event"].str.contains(args.event, case=False)) & (probs["year"] == args.year)]
    if not ev.empty:
        ev = ev.sort_values("e_pos")
        print(f"\n--- {args.event} GP {args.year}: distribución de resultados ---")
        show = ev[["abbr", "grid_pos", "e_pos", "p_win", "p_podium", "p_points", "p_dnf", "actual"]].copy()
        for c in ("p_win", "p_podium", "p_points", "p_dnf"):
            show[c] = (show[c] * 100).round(0).astype(int).astype(str) + "%"
        show["e_pos"] = show["e_pos"].round(1)
        show["grid_pos"] = show["grid_pos"].astype(int)
        show["actual"] = show["actual"].astype(int)
        print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
