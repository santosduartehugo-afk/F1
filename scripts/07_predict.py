"""Predice un Gran Premio: orden de quali y distribución de carrera Monte Carlo.

Sirve para un GP pasado (muestra el real al lado) o uno futuro cuya carrera aún
no se ha corrido. Entrena solo con lo anterior al GP.

Uso:
    python scripts/07_predict.py --year 2025 --event "Las Vegas"
    python scripts/07_predict.py --year 2025 --event "Abu Dhabi" --only race

Para un GP futuro: descarga primero el finde (tras la quali para la carrera):
    python scripts/02_download_all.py --seasons 2026 --skip-ergast   # y luego este
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from scipy.stats import spearmanr

from f1pred.predict import WeekendPrediction


def _pct(x: float) -> str:
    return f"{round(x * 100):d}%"


def show_quali(wk) -> None:
    q = wk.quali()
    real = q["quali_pos"].notna().any()
    print(f"\n{'='*50}\n  QUALI — {wk.label}  (con entrenos + forma)\n{'='*50}")
    print(f"{'Pred':>4}  {'Piloto':<6}" + (f"  {'Real':>4}" if real else ""))
    for _, r in q.iterrows():
        line = f"{int(r['pred_pos']):>4}  {r['abbr']:<6}"
        if real and np.isfinite(r["quali_pos"]):
            line += f"  {int(r['quali_pos']):>4}"
        print(line)
    if real:
        v = q.dropna(subset=["quali_pos"])
        rho = spearmanr(v["quali_pos"], v["pred_pos"]).statistic
        ok = int(v.sort_values("pred_pos")["quali_pos"].iloc[0]) == 1
        print(f"\n  Spearman vs quali real: {rho:.3f} | pole: {'OK' if ok else 'X'}")
    else:
        print("\n  (quali aún no disputada — sin comparación)")


def show_race(wk) -> None:
    try:
        r = wk.race()
    except ValueError as exc:
        print(f"\n  [carrera] {exc}")
        return
    real = r["actual"].notna().any()
    print(f"\n{'='*50}\n  CARRERA — {wk.label}  ({wk.n_sims} simulaciones)\n{'='*50}")
    head = f"{'Piloto':<6} {'Sal':>3} {'E[pos]':>6} {'Gana':>5} {'Podio':>6} {'Puntos':>7} {'DNF':>4}"
    print(head + (f" {'Real':>5}" if real else ""))
    for _, row in r.iterrows():
        line = (
            f"{row['abbr']:<6} {int(row['grid_pos']):>3} {row['e_pos']:>6.1f} "
            f"{_pct(row['p_win']):>5} {_pct(row['p_podium']):>6} "
            f"{_pct(row['p_points']):>7} {_pct(row['p_dnf']):>4}"
        )
        if real and np.isfinite(row["actual"]):
            line += f" {int(row['actual']):>5}"
        print(line)
    top = r.sort_values("p_win", ascending=False)["abbr"].iloc[0]
    if real:
        v = r.dropna(subset=["actual"])
        rho = spearmanr(v["actual"], v["e_pos"].rank()).statistic
        real_win = v.sort_values("actual")["abbr"].iloc[0]
        print(f"\n  Spearman vs carrera real: {rho:.3f}")
        print(f"  Favorito: {top} | ganador real: {real_win} | {'OK' if top == real_win else 'X'}")
    else:
        print(f"\n  (carrera aún no corrida) Favorito: {top}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--event", type=str, required=True)
    parser.add_argument("--n-sims", type=int, default=4000)
    parser.add_argument("--only", choices=["quali", "race"], default=None)
    args = parser.parse_args()

    try:
        wk = WeekendPrediction(args.year, args.event, n_sims=args.n_sims)
    except ValueError as exc:
        print(exc)
        return 1

    if args.only != "race":
        show_quali(wk)
    if args.only != "quali":
        show_race(wk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
