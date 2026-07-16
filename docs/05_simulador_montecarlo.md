# Simulador Monte Carlo de carrera (v4)

**Fecha:** 2026-07-16 · Cambia el objetivo de "una posición" a "una
**distribución** de resultados": P(victoria), P(podio), P(puntos), posición
esperada y P(DNF) por piloto. Es la respuesta al techo de las v1-v3: la varianza
que falta (timing de safety car, incidentes, fiabilidad) no está en los datos
pre-carrera, así que en vez de intentar predecirla se **modela como aleatoria**.

## 1. Modelo generativo

Por cada carrera se corren 4000 simulaciones. En cada una:

1. **Caos**: `is_sc ~ Bernoulli(p_sc)` con `p_sc = circuit_sc_rate` (prior
   histórico retardado del circuito). Si hay SC, la dispersión del ritmo sube.
2. **Ritmo**: `merit_i = pos_pred_i + N(0, σ)`, con `pos_pred` del modelo oficial
   delta-vs-parrilla y `σ = σ_sc` si hay SC, `σ_clean` si no.
3. **Fiabilidad**: `dnf_i ~ Bernoulli(p_dnf_i)`, con `p_dnf` de un logístico sobre
   fiabilidad de equipo, riesgo de piloto, parrilla y mojado.
4. **Orden**: los que terminan se clasifican por `merit`; los DNF van detrás,
   por orden de retirada.

**Parámetros estimados (solo con carreras pasadas):** σ_clean=3.34, σ_sc=3.72
posiciones · tasa base DNF 11% (rango por piloto 7-16%) · 71% de carreras con
SC/VSC. Todos verificados como físicamente sensatos.

**Detalle clave — σ honesta:** la primera versión salía casi determinista
(sobreconfiada: predecía 72% de podio donde el real era 54%). Causa: estimaba σ
con residuos del modelo sobre su propio train, y LightGBM los sobreajusta. Se
corrigió estimando σ con residuos **out-of-fold** (GroupKFold por evento dentro
del train). Tras el fix, la calibración es casi diagonal.

## 2. Validación (67 carreras, walk-forward)

**Ranking preservado**: Spearman 0.688, podio 1.79/3, ganador 55% — igual o
ligeramente mejor que el modelo puntual (no se pierde capacidad de ordenar).

**Scoring probabilístico vs baseline de parrilla** (P(·|grid) logístico; menor
es mejor):

| Objetivo | Brier sim | Brier grid | LogLoss sim | LogLoss grid |
|---|---|---|---|---|
| Podio | 0.0765 | **0.0692** | **0.2418** | 0.2458 |
| Puntos | **0.1459** | 0.1565 | **0.4565** | 0.4859 |
| Victoria | 0.0339 | 0.0335 | **0.1152** | 0.1167 |

- **Bate al baseline en log-loss en los 3 objetivos**; en Brier gana en puntos,
  empata en victoria, pierde por poco en podio.
- El podio lo determina casi enteramente la primera fila de parrilla, así que ahí
  el baseline es casi óptimo — difícil de superar. El simulador aporta más donde
  el resultado está abierto (**puntos/mediopelotón**), que es justo donde la
  fiabilidad y el caos deciden.

**Calibración de P(podio)** — casi perfecta (predicho ≈ observado):

| Prob. predicha | 0.002 | 0.008 | 0.038 | 0.183 | 0.520 |
|---|---|---|---|---|---|
| Frec. observada | 0.004 | 0.000 | 0.022 | 0.160 | 0.563 |

## 3. Salida de ejemplo — Abu Dhabi 2025

El entregable útil: una distribución completa por piloto (extracto).

| Piloto | Parrilla | E[pos] | P(win) | P(podio) | P(puntos) | P(DNF) | Real |
|---|---|---|---|---|---|---|---|
| VER | 1 | 3.2 | 44% | 80% | 93% | 7% | 1 |
| NOR | 2 | 4.3 | 20% | 62% | 92% | 7% | 3 |
| RUS | 4 | 4.6 | 17% | 58% | 91% | 8% | 5 |
| PIA | 3 | 4.6 | 15% | 54% | 92% | 7% | 2 |
| LEC | 5 | 7.4 | 2% | 14% | 82% | 7% | 4 |
| STR | 15 | 11.8 | 0% | 1% | 42% | 12% | 10 |

Se lee como un pronóstico real: cuatro coches con opción de podio, VER favorito
claro pero no seguro, y probabilidad de puntos que decae suave por el mediopelotón.

## 4. Qué aporta y qué no

- **Aporta**: probabilidades calibradas y la distribución completa (P de cada
  resultado, no un número) — algo que un regresor de posición no puede dar; y una
  vía por la que el prior de safety car por fin es útil (cuántos SC esperar, aunque
  no cuándo). Mejora medible en la zona de puntos.
- **No aporta**: no mejora el ranking sobre el modelo puntual (esperado — el orden
  esperado es el mismo) ni bate a la parrilla en el podio (la parrilla ya es casi
  óptima ahí). Sigue sin romperse el techo estructural, pero ahora la
  incertidumbre está **cuantificada y bien calibrada**, que era el objetivo.

`scripts/06_simulate.py` corre el backtest y saca la tabla de cualquier GP
(`--event`, `--year`, `--n-sims`).
