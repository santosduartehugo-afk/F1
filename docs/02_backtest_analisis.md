# Análisis del backtest completo (67 eventos de test, 2023-2025)

**Fecha:** 2026-07-15 · Walk-forward estricto con `min_train_events=25` sobre
92 eventos 2022-2025. Tres análisis independientes ejecutados con código real
contra `data/processed/` (probes en scratchpad, metodología replicada de
`baseline.py` con asserts de consistencia contra los CSV oficiales).

## 1. Resultados globales

| Modelo | Spearman medio | Mediana | Podio (aciertos/3) | Ganador |
|---|---|---|---|---|
| Quali | 0.699 | 0.731 | 1.63 | 40.3% (pole) |
| Carrera | 0.680 | 0.702 | 1.81 | 47.8% |

## 2. La pregunta clave: ¿batimos a los baselines naive?

**Carrera: NO (todavía).** Contra "predicción = orden de parrilla":

- Spearman 0.680 vs 0.667 (Δ+0.013, Wilcoxon p=0.385 — no significativo; gana 34/67)
- **Podio: significativamente PEOR** — 1.81 vs 2.06 (p=0.016). El regresor de
  posición "suaviza" a los favoritos.
- Ganador: 47.8% vs 56.7% (la pole gana 38/67 carreras)
- El uplift aparente lo sostiene 2023 (+0.057); en 2024-25 es ≈0 (−0.002/−0.007).
- El modelo gana donde la parrilla es poco informativa (Las Vegas'23 +0.31,
  Baku'24 +0.21) y pierde donde el statu quo manda (Mónaco'24, Qatar'24).

**Quali: SÍ, con matiz.** Contra "quali del evento anterior": +0.120 de ρ,
gana el 79% de eventos, p=4×10⁻⁷. Pero contra el ranking por `form_quali_pos`
sola: Δ+0.007 (p=0.449) — casi todo el valor está en esa única feature rolling.
El edge real del modelo completo es la **pole (40.3% vs 31.3%)** y una
tendencia creciente (2025: +0.026, gana el 62.5%).

> **Benchmark oficial a partir de ahora:** carrera → parrilla (0.667);
> quali → `form_quali_pos` (0.692). Todo uplift se reporta contra estos.

## 3. Errores por condición

- **Lluvia = la mayor debilidad medible.** Carrera: 0.625 mojado vs 0.704 seco
  (p=0.020, único contraste significativo). Quali con sesión mojada: 0.605 vs
  0.723 (podio 1.21 vs 1.74). La degradación se concentra en el top-5 de
  parrilla (MAE 2.51→3.56).
- **El caos fija el techo, no el modelo**: corr(ρ carrera, green_frac)=0.449
  (p<0.001); placebo contra quali: r=0.155 (p=0.21). Tercil limpio ρ=0.763 vs
  sucio 0.623. Con green_frac<0.75, ρ=0.536.
- **Zona de parrilla**: el modelo solo bate al baseline "acabas donde sales" en
  la cola (+0.37 pos; +1.1-1.3 en P19-P20, gracias a dnf_rate/forma); pierde en
  top-5 (−0.36) y media (−0.13). Peor casilla relativa: P12.
- **Los peores eventos de carrera no son loterías de SC**: son carreras secas y
  limpias con mucha reordenación en pista (|grid−final| 5.2 vs 3.5 global) —
  ritmo de carrera divergente de la parrilla que las features actuales no captan.
- **Peso por green_frac: neutro** (+0.003, p=0.399). Se mantiene por barato.
- Formatos sprint van peor en carrera: shootout'23 ρ=0.572, sprint_qualifying 0.660
  vs 0.698 convencional.

## 4. Importancia de features (train 2022-2024)

- **Quali**: driver_id 31.8% del gain (⚠ dominancia — riesgo de memorizar
  jerarquía de pilotos; probar ablación), form_quali_pos 20.9%, fp_q_gap_pct 9.8%.
- **Carrera**: quali_pos 28.9% (+ grid_pos 5.4% + penalty 0.2% = bloque parrilla
  ~34.5%), driver_id 8.6%, form_team_race_pace 7.1%.
- **Muertas (candidatas a eliminar)**: sprint_flag (ambos), pit_lane_start
  (0 splits — solo 13 casos), fp_r_session_used.
- **No eliminar aún**: sq_pos_pre_q/sprint_pos_pre_q (gain ~0 por sparsity:
  solo 6 eventos con soporte en train; re-evaluar con 2025 dentro).

## 5. Anti-leakage sprint: CERRADO

Con los 92 eventos completos, 0 violaciones en las 4 verificaciones que quedaban
pendientes: gating de sq/sprint_pos_pre_q (solo `sprint_qualifying`),
fp_q_session_used==FP1 en los 3 formatos sprint, fp_r según PRE_RACE_FP, y
reconstrucción manual de sq_pos (China'24, Qatar'25) 40/40 pilotos.

## 6. Prioridades propuestas para la siguiente iteración

1. **Carrera — cambiar el objetivo, no (solo) las features**: LambdaRank/
   clasificación P(top3) o predecir el *delta vs parrilla* en vez de posición
   absoluta. El regresor actual es "parrilla + ruido" y pierde el podio.
2. **`wet_skill_prior`** (Tier 2 #14): la lluvia es la debilidad nº1 y los
   proxies actuales de lluvia dan "cuánto llueve", no "quién gana con lluvia"
   (gain de rain_prob/pre_start_rain_frac/q_rain_any ≈ 0.2-0.9%).
3. **Propensión SC por circuito** (Tier 2 #12): única señal ex-ante del caos.
4. **Ritmo de la Sprint como feature de carrera** (nueva, esfuerzo bajo):
   mediana de vueltas limpias de la Sprint — legítima en TODOS los formatos
   sprint, que son los que peor van; sprint_pos ordinal solo aporta 1.1%.
5. **fp2_longrun_delta** (Tier 2 #9): ataca la sobredependencia de quali_pos
   en fines de semana convencionales.
6. Limpieza: quitar sprint_flag/pit_lane_start/fp_r_session_used; ablación de
   driver_id en quali.
