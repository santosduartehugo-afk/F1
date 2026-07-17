"""Ablación v13a: blend sim × baseline de parrilla (offline, con el parquet).

El auditor midió que en carreras con SC el simulador pierde contra el logístico
de solo-parrilla en podio. Un blend p = α·sim + (1−α)·parrilla puede quedarse
lo mejor de ambos. α se elige SOLO en dev (grid 0..1) y se reporta holdout.
También variante condicional: α distinto en circuitos propensos a SC
(circuit_sc_rate > mediana) — elegido igualmente en dev.

Uso:
    python scripts/22_blend.py
"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from f1pred.config import PROCESSED_DIR
from f1pred.models.sim_backtest import _logloss

TARGETS = ["win", "podium", "points"]


def main() -> int:
    probs = pd.read_parquet(PROCESSED_DIR / "experiments" / "sim_probs_official.parquet")
    ds = pd.read_parquet(PROCESSED_DIR / "race_dataset.parquet")
    sc_rate = ds.groupby("event_idx")["circuit_sc_rate"].first()
    probs["sc_rate"] = probs["event_idx"].map(sc_rate)
    med = probs.loc[probs["year"] <= 2024, "sc_rate"].median()
    probs["sc_prone"] = probs["sc_rate"].fillna(med) > med

    dev = probs[probs["year"] <= 2024]
    hold = probs[probs["year"] >= 2025]
    alphas = np.round(np.arange(0.0, 1.0001, 0.05), 2)

    for key in TARGETS:
        def ll(sub, a, a_sc=None):
            aa = np.where(sub["sc_prone"], a_sc, a) if a_sc is not None else a
            p = aa * sub[f"p_{key}"] + (1 - aa) * sub[f"base_{key}"]
            return _logloss(p.to_numpy(), sub[f"y_{key}"].to_numpy())

        base_dev, base_hold = ll(dev, 1.0), ll(hold, 1.0)
        # global
        scores = [(a, ll(dev, a)) for a in alphas]
        a_best, dev_best = min(scores, key=lambda t: t[1])
        hold_best = ll(hold, a_best)
        # condicional por propensión a SC
        sc_scores = [
            (a1, a2, ll(dev, a1, a2)) for a1 in alphas for a2 in alphas
        ]
        a1, a2, dev_sc = min(sc_scores, key=lambda t: t[2])
        hold_sc = ll(hold, a1, a2)

        print(f"[{key}] solo sim: dev {base_dev:.4f} holdout {base_hold:.4f}")
        print(f"[{key}] blend global α={a_best:.2f}: dev {dev_best:.4f} ({dev_best - base_dev:+.4f}) "
              f"holdout {hold_best:.4f} ({hold_best - base_hold:+.4f})")
        print(f"[{key}] blend SC α_normal={a1:.2f} α_sc={a2:.2f}: dev {dev_sc:.4f} ({dev_sc - base_dev:+.4f}) "
              f"holdout {hold_sc:.4f} ({hold_sc - base_hold:+.4f})")
        adopt_g = dev_best < base_dev - 1e-4 and hold_best <= base_hold + 0.0005
        adopt_sc = dev_sc < min(base_dev, dev_best) - 1e-4 and hold_sc <= base_hold + 0.0005
        verdict = "blend SC" if adopt_sc else ("blend global" if adopt_g else "solo sim")
        print(f"[{key}] veredicto: {verdict}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
