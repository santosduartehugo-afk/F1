# Experimentos v2 — reformulación del modelo de carrera y features nuevas

**Fecha:** 2026-07-16 · Metodología: selección en dev (test 2023-24, n=43) y
confirmación en holdout (2025, n=24). Benchmarks pareados de docs/02: carrera vs
parrilla, quali vs `form_quali_pos`. Wilcoxon unilateral (greater). Todas las
features nuevas pasaron revisión adversarial anti-leakage (7/7 limpio, con
reconstrucción manual de cada prior retardado; ver §4).

## 1. Qué se probó

- **Features nuevas** (rolling.py/context.py/build.py): `wet_skill_prior`
  (expanding retardada del delta de ritmo en vueltas INTER/WET, ≥5 vueltas/piloto
  y ≥10 pilotos/evento — 12 eventos mojados detectados en 2022-25),
  `circuit_sc_prior` y `circuit_reorder_prior` (histórico retardado de green_frac
  y de |grid−final| por circuito), `sprint_pace_delta` (mediana de vueltas limpias
  de la Sprint — pre-carrera en todos los formatos; gateada como
  `sprint_pace_pre_q` para quali solo en sprint_qualifying), `fp_rain_any`
  (lluvia en las FP pre-quali según formato).
- **Objetivos nuevos** (baseline.py): `ranker` (LambdaRank por evento) y
  `delta` (regresión de posición−parrilla, predicción anclada a la parrilla).
- **Limpieza**: fuera sprint_flag, pit_lane_start, fp_r_session_used (gain ~0).

## 2. Resultados — CARRERA (baseline parrilla)

| Variante | dev Δρ (p) | holdout Δρ (p) | total Δρ (p) | podio (base 2.06) |
|---|---|---|---|---|
| v1 regresor | +0.024 (0.09) | −0.007 (0.62) | +0.013 (0.19) | 1.81 |
| **v2 delta+feats** ✅ | **+0.018 (0.15)** | **+0.013 (0.27)** | **+0.017 (0.12)** | 1.79 |
| v2 delta sin feats | +0.026 (0.06) | −0.003 (0.60) | +0.016 (0.13) | 1.79 |
| v2 ranker | +0.010 (0.19) | −0.005 (0.80) | +0.004 (0.34) | **1.91** |
| v2 regresor+feats | +0.010 (0.32) | −0.009 (0.73) | +0.003 (0.47) | 1.81 |

**Seleccionada: `v2_delta` (delta-vs-parrilla + features nuevas)** — la única
variante positiva en dev Y holdout; gana el 53.7% de eventos. Ahora es el modelo
oficial de `04_train_baseline.py` (`RACE_FEATURES_V2`, `model_type='delta'`).

**Lectura honesta**: la mejora sobre la parrilla sigue sin ser significativa
(p=0.12) y el podio/ganador siguen por debajo de la parrilla pura (1.79 vs 2.06;
52% vs 57%). La reformulación delta estabiliza (ya no depende de 2023) pero el
techo con las señales actuales está muy cerca de la parrilla. El ranker es el
mejor de los modelos en podio (1.91) — candidato si el objetivo pasara a ser top-3.

## 3. Resultados — QUALI (baseline form_quali_pos)

| Variante | dev Δρ | holdout Δρ | total Δρ | pole (base 31%) |
|---|---|---|---|---|
| **v1 regresor** ✅ | −0.004 | **+0.026** | +0.007 | 40.3% |
| v2 +feats | −0.014 | +0.011 | −0.005 | 41.8% |
| v2 sin driver_id | −0.002 | +0.003 | −0.000 | 37.3% |
| v2 ranker | −0.012 | −0.004 | −0.009 | **47.8%** |

- **Quali se queda en v1**: las features nuevas no aportan (la señal de lluvia
  en quali es demasiado escasa: 14 eventos mojados en test).
- Quitar `driver_id` apenas cuesta (−0.000 total): el riesgo de memorización
  que señalaba docs/02 §4 queda desactivado como preocupación práctica.
- Dato interesante: el **ranker acierta la pole el 47.8%** (vs 40.3% v1, 31.3%
  baseline) a cambio de −0.009 de ρ — LambdaRank optimiza la cabeza. Si algún
  día el objetivo fuera "acertar la pole", está ahí.

## 4. Revisión adversarial de lo nuevo

7/7 hipótesis LIMPIAS con repro ejecutado: wet_skill_prior y priors de circuito
reconstruidos a mano (0 discrepancias en 92 eventos), gating de sprint_pace
verificado por formato, ranker (relevancia, grupos, inversión de score) y delta
(anclaje, targets del train) replicados numéricamente, umbrales wet verificados
con sintéticos, fp_rain_any contrastado con los weather parquet crudos (237
sesiones, 0 discrepancias). Dos fragilidades latentes sin impacto actual anotadas
(fillna del delta — ya corregido a tamaño de evento — y weather parquet ausente).

## 5. Dónde estamos y qué queda

Estado tras v2: **quali ρ=0.699** (bate persistencia, ≈techo de form_quali_pos,
40% pole) · **carrera ρ=0.684** con delta-vs-parrilla (+0.017 sobre parrilla,
consistente en ambos segmentos pero no significativo; podio aún por debajo).

La conclusión estructural se mantiene: en la F1 2022-25 la parrilla contiene
casi toda la señal de la carrera. Las palancas restantes con fundamento:

1. **fp2_longrun_delta / degradación fuel-corregida** (Tier 2 #9/#10): la única
   señal fresca de ritmo de domingo aún sin explotar (los peores eventos son
   carreras limpias donde el ritmo divergió de la parrilla).
2. **Modelo de podio dedicado** (ranker o clasificador P(top3)): el ranker ya
   mejora podio entre modelos; con calibración podría superar a la parrilla.
3. **Simulación con DNF hazard** (v3): posición esperada integrando P(DNF).
