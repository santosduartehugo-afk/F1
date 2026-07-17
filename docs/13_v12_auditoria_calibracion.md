# v12 — auditoría probabilística, retune y calibración ("mejor que las casas")

**Fecha:** 2026-07-17 · Mandato del usuario: "tiene que haber más cosas que se
nos escapen — vamos a hacer mejor modelo que las casas de apuestas". Eso fija
el objetivo en la calidad PROBABILÍSTICA (log-loss/Brier de los mercados:
victoria, podio, pole). Método: auditoría sistemática multi-agente de dónde
pierde probabilidad el modelo + retune pendiente + fixes medidos uno a uno.

## 1. Retune de hiperparámetros — ADOPTADO en ambos

Los params de docs/07 se buscaron con las features V2, cinco generaciones
atrás. Re-búsqueda (scripts/18, 16 configs/modelo, referencia = oficiales):

| | dev | holdout |
|---|---|---|
| Carrera cfg 3 | 0.7318 → **0.7337** | 0.6650 → 0.6656 |
| Quali cfg 10 | 0.7167 → **0.7224** | 0.7720 → 0.7721 |

Perfil aún más regularizado (colsample ~0.52-0.54; quali con reg_alpha 2.4 y
min_child 60). Lección repetida: retunear tras cambios grandes de features.

## 2. Auditoría probabilística (workflow multi-agente)

El auditor de residuos midió, entre otros: (a) **infraconfianza sistemática
con el favorito** — p_win media del favorito 0.36 vs 55% de victorias reales;
pendiente de recalibración logística OOS ~1.7-1.9 en seco, ~1.0 en mojado;
(b) **FP mojada envenena el gap de ritmo** (corr con quali 0.62→0.43) sin que
el modelo lo sepa, −0.089 ρ en el 29% de eventos; (c) p_dnf plano en los
quintiles bajos y sobrepredicho ~30% en circuitos de SC-prior alto; (d) en
carreras con SC el sim pierde contra el baseline de parrilla en podio.

## 3. Fixes medidos, uno a uno

| Fix | Modelo | Veredicto |
|---|---|---|
| Gating FP mojada (`fp_q_gap_dry`) | quali | **ADOPTADO** (dev +0.001, holdout +0.003) → `QUALI_FEATURES_V6` |
| Gating FP mojada | carrera | no (dev −0.001) |
| σ por régimen seco/mojado | sim carrera | no — plana: el pool ya es mayoritariamente seco |
| σ por rango previsto | sim carrera y quali | no — plana: la relación \|resid\|~rango no es el mecanismo |
| **Platt rolling (pole)** | sim quali | **ADOPTADO** (ll dev −0.005, holdout −0.001) |
| **Platt rolling (1ª fila)** | sim quali | **ADOPTADO** (ll dev −0.003, holdout −0.004) |
| Platt rolling (Q3) | sim quali | no (neutro) |
| Platt rolling (win/podium/points) | sim carrera | no por la regla — ver §4 |

La capa adoptada es anti-leakage (rolling: solo eventos pasados) y conserva la
coherencia de libro (renormaliza dentro del evento). En el predictor en vivo se
ajusta con el histórico guardado (`qsim_probs_official.parquet`; refrescar con
`scripts/21_calibration.py --regen` tras cada GP).

## 4. El caso de la calibración de carrera — señal fuerte, regla respetada

En victoria, la capa Platt da **ll holdout −0.0097 (−9.7%)** — exactamente lo
que la auditoría predijo de forma independiente — pero dev +0.0008. La causa
del dev es mecánica: el calibrador rolling arranca frío (mín. 30 eventos)
dentro del propio segmento dev; en holdout ya opera con 40-70 eventos. La
regla pre-declarada (dev decide) manda: **no se adopta**. Queda registrado
como hipótesis pre-confirmada a reevaluar cuando 2026 acumule carreras (o si
en una tanda futura se redefine el corte dev/holdout, que tras tantas
decisiones ya está parcialmente gastado — aviso de docs/07 §5 que sigue vivo).

Pendientes del auditor para una próxima tanda: recalibrar p_dnf (quitar peso
al prior de circuito y a la lluvia), σ de quali inflada solo en mojado/midfield,
y el blend sim×parrilla en carreras propensas a SC.

## 5. Números oficiales v12

Backtest walk-forward (76 eventos): **quali ρ=0.746** (mediana 0.767, 48.7% de
poles) y carrera ρ=0.704 — quali marca récord del proyecto. Simulador de
carrera: ll_mean dev 0.2475 / holdout 0.2682. Simulador de quali (V6) con la
capa Platt adoptada: ll pole dev 0.1213→0.1167 y holdout 0.1253→0.1239;
front_row 0.2006→0.1976 / 0.1874→0.1836.

Campeonato re-simulado: Antonelli 53.5%, **Hamilton 26.4%** (gran subida — el
retune y el gating lo favorecen), Russell 20.1%, Verstappen ~0%. En Spa
(domingo): Verstappen 24%, Hamilton 20%, Russell 16%, **Antonelli 13.5% con la
pole prevista** — tras toda la serie de tandas (v9-v12) el modelo ha migrado de
darle 0.6% a ser su cuarto favorito, cerrando la mayor parte de la brecha con
el mercado (~40%) por la vía de arreglar cosas medibles, no de copiarle.

## 6. Conclusión

Tanda guiada por auditoría en vez de por intuición: dos adopciones de ranking
(retune, gating) y la primera capa de calibración del proyecto (pole/1ª fila —
precisamente los mercados de quali que las casas cotizan). Las dos hipótesis
estructurales elegantes (σ por régimen, σ por rango) se midieron y descartaron
en una tarde cada una — el desajuste del favorito vive en el espacio de
probabilidades, no en el de posiciones. Contra las casas: en título ya estamos
en línea; en mercados de quali ahora tenemos capa calibrada; en victoria de
carrera hay un −9.7% de log-loss esperando a que el holdout crezca lo
suficiente para adoptarlo con la regla en la mano.
