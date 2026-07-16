"""Experimentos v2: variantes de modelo/features contra los baselines naive.

Metodología anti-sobreajuste del backtest: la selección se hace en el segmento
dev (test 2023-2024) y se confirma en el holdout (2025). Los benchmarks son los
del análisis (docs/02): carrera vs parrilla, quali vs ranking por form_quali_pos.

Uso:
    python scripts/05_experiments.py [--min-train-events 25]
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from f1pred.config import PROCESSED_DIR
from f1pred.features.build import CATEGORICAL, QUALI_FEATURES, RACE_FEATURES
from f1pred.models.baseline import walk_forward

from f1pred.features.build import RACE_FEATURES_V2

# Ablación v5: ratings flotantes Elo. Añadidos al modelo oficial; entran solo si
# mejoran diferencialmente (dev>0, holdout sin degradar).
ELO_RACE = ["elo_driver", "elo_team"]
ELO_QUALI = ["elo_quali"]

RACE_VARIANTS = {
    "v2_official": (RACE_FEATURES_V2, "delta", "sample_weight"),
    "v5_elo": (RACE_FEATURES_V2 + ELO_RACE, "delta", "sample_weight"),
    # sustituir la forma memorizante por Elo (¿el rating flota mejor?)
    "v5_elo_nodriver": (
        [f for f in RACE_FEATURES_V2 if f != "driver_id"] + ELO_RACE,
        "delta",
        "sample_weight",
    ),
}
QUALI_VARIANTS = {
    "v1_ref": (QUALI_FEATURES, "regressor", None),
    "v5_elo": (QUALI_FEATURES + ELO_QUALI, "regressor", None),
    "v5_elo_nodriver": (
        [f for f in QUALI_FEATURES if f != "driver_id"] + ELO_QUALI,
        "regressor",
        None,
    ),
}


def naive_backtest(ds: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Métricas por evento del baseline 'predicción = pred_col' (menor = mejor).
    NaN (p. ej. rookies sin forma) van al fondo del ranking."""
    rows = []
    for e, g in ds.groupby("event_idx"):
        if len(g) < 10:
            continue
        filler = (g[pred_col].max() if g[pred_col].notna().any() else 0) + 1
        pred_rank = g[pred_col].fillna(filler).rank(method="first").to_numpy()
        actual = g["target"].to_numpy()
        rho = spearmanr(actual, pred_rank).statistic
        oa, op = np.argsort(actual), np.argsort(pred_rank)
        rows.append(
            {
                "event_idx": int(e),
                "spearman": rho,
                "podium_hits": len(set(oa[:3]) & set(op[:3])),
                "winner_hit": int(oa[0] == op[0]),
            }
        )
    return pd.DataFrame(rows)


def compare(bt: pd.DataFrame, base: pd.DataFrame, variant: str) -> list[dict]:
    m = bt.merge(base, on="event_idx", suffixes=("", "_base"))
    out = []
    for segment, sub in (
        ("dev 23-24", m[m["year"] <= 2024]),
        ("holdout 25", m[m["year"] == 2025]),
        ("total", m),
    ):
        if sub.empty:
            continue
        d = sub["spearman"] - sub["spearman_base"]
        try:
            p = wilcoxon(d, alternative="greater").pvalue
        except ValueError:  # todos los deltas son cero
            p = np.nan
        out.append(
            {
                "variant": variant,
                "segment": segment,
                "n": len(sub),
                "rho": round(sub["spearman"].mean(), 4),
                "rho_base": round(sub["spearman_base"].mean(), 4),
                "delta": round(d.mean(), 4),
                "p_greater": round(float(p), 4),
                "win%": round((d > 0).mean() * 100, 1),
                "podium": round(sub["podium_hits"].mean(), 2),
                "podium_base": round(sub["podium_hits_base"].mean(), 2),
                "winner": round(sub["winner_hit"].mean(), 3),
                "winner_base": round(sub["winner_hit_base"].mean(), 3),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-train-events", type=int, default=25)
    args = parser.parse_args()

    out_dir = PROCESSED_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = (
        ("RACE", "race_dataset.parquet", RACE_VARIANTS, "grid_pos"),
        ("QUALI", "quali_dataset.parquet", QUALI_VARIANTS, "form_quali_pos"),
    )
    for name, filename, variants, baseline_col in jobs:
        ds = pd.read_parquet(PROCESSED_DIR / filename)
        base = naive_backtest(ds, baseline_col)
        results = []
        bts = {}
        for variant, (features, model_type, weight_col) in variants.items():
            bt = walk_forward(
                ds,
                features=features,
                categorical=[c for c in CATEGORICAL if c in features],
                min_train_events=args.min_train_events,
                sample_weight_col=weight_col,
                model_type=model_type,
            )
            bts[variant] = bt
            bt.to_csv(out_dir / f"{name.lower()}_{variant}.csv", index=False)
            results.extend(compare(bt, base, variant))
            print(f"[{name}] {variant} listo ({len(bt)} eventos)", flush=True)
        table = pd.DataFrame(results)
        table.to_csv(out_dir / f"{name.lower()}_summary.csv", index=False)
        print(f"\n===== {name} (baseline: {baseline_col}) =====")
        print(table.to_string(index=False))

        # Ablación: cada variante contra el modelo de referencia (el primero)
        ref_name = next(iter(variants))
        if ref_name in bts and len(bts) > 1:
            ref = bts[ref_name][["event_idx", "spearman", "podium_hits", "winner_hit"]]
            abl = []
            for variant, bt in bts.items():
                if variant == ref_name:
                    continue
                abl.extend(compare(bt, ref, variant))
            abl_table = pd.DataFrame(abl)
            abl_table.to_csv(out_dir / f"{name.lower()}_ablation.csv", index=False)
            print(f"\n===== {name} — ablación vs {ref_name} =====")
            print(abl_table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
