"""Predice un Gran Premio: orden de quali y distribución de carrera Monte Carlo.

Entrena solo con lo anterior al GP (como si fuera en directo) y, si el resultado
real está en los datos, lo muestra al lado para comparar.

Uso:
    python scripts/07_predict.py --year 2025 --event "Las Vegas"
    python scripts/07_predict.py --year 2025 --event "Abu Dhabi" --n-sims 8000
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from scipy.stats import spearmanr

from f1pred import predict


def _pct(x: float) -> str:
    return f"{round(x * 100):d}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--event", type=str, required=True)
    parser.add_argument("--n-sims", type=int, default=4000)
    args = parser.parse_args()

    try:
        label = predict.event_label(args.year, args.event)
    except ValueError as exc:
        print(exc)
        return 1

    # --- QUALI ---
    q = predict.predict_quali(args.year, args.event)
    real_q = q["quali_pos"].notna().any()
    print(f"\n{'='*54}\n  PREDICCIÓN QUALI — {label}")
    print("  (con libres + forma, ANTES de la quali)\n" + "=" * 54)
    header = f"{'Pred':>4}  {'Piloto':<6}"
    if real_q:
        header += f"  {'Real':>4}"
    print(header)
    for _, r in q.iterrows():
        line = f"{int(r['pred_pos']):>4}  {r['abbr']:<6}"
        if real_q and np.isfinite(r["quali_pos"]):
            line += f"  {int(r['quali_pos']):>4}"
        print(line)
    if real_q:
        v = q.dropna(subset=["quali_pos"])
        rho = spearmanr(v["quali_pos"], v["pred_pos"]).statistic
        pole_ok = "✓" if int(v.sort_values("pred_pos")["quali_pos"].iloc[0]) == 1 else "✗"
        print(f"\n  Spearman vs quali real: {rho:.3f} | pole acertada: {pole_ok}")

    # --- CARRERA ---
    r = predict.predict_race(args.year, args.event, n_sims=args.n_sims)
    real_r = r["actual"].notna().any()
    print(f"\n{'='*54}\n  PREDICCIÓN CARRERA — {label}")
    print(f"  (distribución de {args.n_sims} simulaciones, tras la quali)\n" + "=" * 54)
    head = f"{'Piloto':<6} {'Salida':>6} {'E[pos]':>6} {'Gana':>5} {'Podio':>6} {'Puntos':>7} {'DNF':>5}"
    if real_r:
        head += f" {'Real':>5}"
    print(head)
    for _, row in r.iterrows():
        line = (
            f"{row['abbr']:<6} {int(row['grid_pos']):>6} {row['e_pos']:>6.1f} "
            f"{_pct(row['p_win']):>5} {_pct(row['p_podium']):>6} "
            f"{_pct(row['p_points']):>7} {_pct(row['p_dnf']):>5}"
        )
        if real_r and np.isfinite(row["actual"]):
            line += f" {int(row['actual']):>5}"
        print(line)
    if real_r:
        v = r.dropna(subset=["actual"])
        rho = spearmanr(v["actual"], v["e_pos"].rank()).statistic
        pred_win = v.sort_values("e_pos")["abbr"].iloc[0]
        real_win = v.sort_values("actual")["abbr"].iloc[0]
        top_prob = r.sort_values("p_win", ascending=False)["abbr"].iloc[0]
        print(f"\n  Spearman vs carrera real: {rho:.3f}")
        print(f"  Favorito (mayor P(gana)): {top_prob} | ganador real: {real_win} "
              f"| {'✓' if top_prob == real_win else '✗'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
