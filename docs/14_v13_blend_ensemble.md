# v13 — blend con la parrilla, ensemble de semillas y descartes medidos

**Fecha:** 2026-07-17 · Continuación del mandato "hay mucho que mejorar aún":
cuatro palancas de la lista del auditor (docs/13) más una clásica que faltaba.
Dos adopciones, dos descartes limpios.

## 1. Blend sim × parrilla — ADOPTADO en podio

El auditor midió que en carreras con SC el simulador pierde contra el logístico
de solo-parrilla en podio. Blend p = α·sim + (1−α)·parrilla con α elegido SOLO
en dev (scripts/22, offline sobre el parquet oficial):

| mercado | α óptimo (dev) | Δll dev | Δll holdout | veredicto |
|---|---|---|---|---|
| victoria | 0.95 | −0.0000 | −0.0005 | solo sim |
| **podio** | **0.60** | **−0.0052** | **−0.0016** | **ADOPTADO** |
| puntos | 1.00 | — | — | solo sim |

Lectura: en victoria el simulador domina (la señal fina importa); en podio la
parrilla aporta robustez que el sim no tiene en carreras caóticas. La variante
con α condicional por propensión a SC no batió a la global. Cableado en
`predict.py` (`PODIUM_BLEND_ALPHA` en calibrate.py).

## 2. Ensemble de 5 semillas — ADOPTADO en todo el flujo

Promedio de 5 LightGBM idénticos salvo `random_state` (reducción de varianza
clásica, nunca probada). Ranking (scripts/23): quali dev +0.0014, carrera dev
+0.0004, holdout intacto en ambos. Verificado también en los simuladores
(scripts/25 — el modelo de ritmo es el mismo, la coherencia obliga):

| | ll_mean dev | ll_mean holdout |
|---|---|---|
| sim carrera 1 semilla | 0.2475 | 0.2682 |
| sim carrera ensemble | 0.2473 | **0.2666** |
| sim quali 1 semilla | 0.2614 | 0.2361 |
| sim quali ensemble | 0.2612 | **0.2357** |

Mejora TODAS las métricas de holdout de ambos simuladores. Adoptado en
`walk_forward` (04), simuladores, predictor y campeonato (`ENSEMBLE_SEEDS` en
baseline.py). Coste: 5× el entrenamiento (~segundos por predicción, ~5× los
backtests — asumible).

## 3. Descartes medidos

- **Recalibración Platt del hazard de DNF** (scripts/24): plana (dev +0.0012).
  El logístico ya está calibrado en agregado; el sesgo por circuito que midió
  el auditor necesitaría features del hazard, no una capa global. Queda como
  opción `dnf_platt` apagada.
- **σ de quali condicionada a lluvia en libres** (scripts/24): plana. La capa
  Platt de pole/1ª fila (docs/13) ya recoge la parte recuperable. Opción
  `wet_sigma` apagada.

## 4. Números oficiales v13

Backtest walk-forward con ensemble (76 eventos): quali ρ=0.746 con mediana
0.771 y **52.6% de poles acertadas** (48.7% en v12 — el ensemble afina justo
en la cabeza, que es donde pagan los mercados); carrera ρ=0.704 con 56.6% de
ganadores. Desde el v1 (0.699/0.680) el proyecto ha ganado ~5 puntos de ρ en
quali y ~2.4 en carrera, más toda la capa probabilística. Los parquets de
calibración oficiales (`*_probs_official.parquet`) son ahora los del ensemble.
Campeonato: Antonelli 60.7%, Hamilton 31.6%, Russell 7.7% (movimientos sobre
v12; mismas advertencias de sobreconfianza estructural de docs/08 §3). Spa:
Verstappen 24%, Hamilton 20%, Leclerc 15%, Antonelli 13% (pole prevista).

## 5. Estado contra las casas y siguientes palancas

Con v12+v13 el paquete probabilístico queda: simulador con ensemble + blend de
podio + capa Platt en pole/1ª fila. Pendientes con señal conocida: la
calibración de victoria en carrera (−9.7% ll en holdout esperando a que el
calibrador tenga historia suficiente dentro de dev), el hazard de DNF a nivel
features, y la validación externa de este finde (Spa: predicción del sábado
con `07_predict` vs cuotas de cierre — el primer asalto real modelo vs mercado).
