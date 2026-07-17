# v6 — meteo externa, simulador avanzado y tuning de hiperparámetros

**Fecha:** 2026-07-17 · Tanda "dale todo lo que mejore": tres frentes independientes
probados con la disciplina de siempre — se selecciona en dev (test 2023-24), se
confirma en holdout (2025-26), y solo se adopta lo que mejora dev sin degradar
holdout. Todo el código nuevo pasó revisión adversarial (§5), que además encontró
un hallazgo mayor sobre la fuente meteorológica. **Veredictos: meteo NO entra al
ranking (pero sí como fallback de mojado en vivo); las sofisticaciones del
simulador NO se adoptan; el tuning de hiperparámetros SÍ, en ambos modelos —
primera mejora real desde v2, y la más barata de toda la historia del proyecto.**

## 1. Pronóstico meteorológico externo (open-meteo) — no adoptado como feature

La debilidad nº1 medida del modelo es la lluvia y FastF1 no trae pronósticos, así
que se integró la Historical Forecast API de open-meteo (`src/f1pred/data/
weather_forecast.py`): por carrera, ventana salida..+3h → `fcst_rain_prob`,
`fcst_precip_mm`, `fcst_temp`. La probabilidad solo existe en el archivo desde
~mediados de 2024; donde falta se usa el proxy monótono `clip(mm/3, 0, 1)`.

| Variante (Δρ vs oficial, carrera) | dev 23-24 | holdout |
|---|---|---|
| + fcst (3 cols) | +0.008 | −0.016 |
| + fcst + interacción wet×fcst | +0.003 | −0.015 |
| solo mm (sin proxy) | −0.004 | −0.010 |

**No mejora** (patrón clásico de sobreajuste: gana algo en dev, pierde más en
holdout). Y la revisión adversarial (§5, hallazgo A1) explica por qué incluso el
+0.008 de dev era ilusorio: la Historical Forecast API **cose las primeras horas
de cada run del modelo en una serie continua**, así que para fechas pasadas esas
columnas son cuasi-observación (las horas +1..+3 provienen de runs inicializados
*durante* la carrera; a lead ~0h la precipitación asimila radar). Es decir: la
feature competía **con ventaja ilegítima y aun así no mejoró el ranking** — el
rechazo queda doblemente fundado. La señal de lluvia pre-salida que ya teníamos
(`pre_start_rain_frac`, del stream meteorológico del propio finde) cubre lo mismo
sin leakage.

**Lo que sí se conserva:** el fallback de mojado del simulador para GPs futuros
(`RaceSimulator._wet_flag`): si `pre_start_rain_frac` aún no existe (carrera sin
correr) y `fcst_rain_prob > 0.5`, el hazard de DNF activa mojado. En ese uso el
fetch se hace *antes* de la carrera y la API devuelve el pronóstico corto vigente
de verdad — cero coste en backtest (verificado: el fallback no se activa en
ninguno de los 101 eventos históricos). Cada fila lleva ahora `fetch_date` para
auditar qué es pronóstico genuino y qué cuasi-observación. Si algún día se quiere
la feature en backtest, la vía honesta es la Previous Runs API (lead ≥ 1 día).

## 2. Quali con target continuo — descartado

Entrenar la quali sobre `quali_gap_pct` (gap continuo, más señal aparente) y
evaluar contra posición: **−0.075 de ρ en dev**. La posición de quali tiene
estructura de sesiones (Q1/Q2/Q3, eliminaciones) que el gap continuo destruye.
Ni se miró el holdout.

## 3. Simulador: tres sofisticaciones — ninguna se adopta

Tres extensiones con fundamento físico, medibles en Brier/log-loss
(`scripts/09_sim_experiments.py`, 76 eventos):

- `circuit_sigma`: dispersión del ritmo escalada por la reordenación histórica
  del circuito (Mónaco baraja poco, Bakú mucho).
- `t_dof=5`: ruido t-Student normalizado (colas gordas) en vez de gaussiano.
- `team_dnf_rho`: abandonos intra-equipo correlacionados vía cópula normal.

| Variante | ll_mean dev | ll_mean holdout |
|---|---|---|
| v4 base | 0.2686 | 0.2827 |
| circuit_sigma | 0.2682 | 0.2831 |
| t-Student df=5 | 0.2674 | 0.2834 |
| team_rho 0.35 | 0.2687 | 0.2829 |
| todas | **0.2670** | 0.2837 (la peor) |

El patrón es concluyente: toda variante que mejora dev degrada holdout, y las
magnitudes (±0.001, ~0.4% relativo) son ruido. **La incertidumbre del v4 —
σ out-of-fold partida por safety car + hazard de DNF — ya está bien calibrada**;
la estructura extra no añade información, solo parámetros. Quedan en el código
como opciones apagadas por defecto, con dos correcciones de la revisión (§5):
la cópula ahora usa pesos `sqrt(ρ)` (antes el parámetro nominal 0.35 inducía una
correlación real de ρ²=0.12) y la regresión de sigma se ajusta solo sobre
carreras sin SC (mezclarlas contaba el caos dos veces, porque el multiplicador
σ_sc/σ_clean ya lo cubre).

## 4. Tuning de hiperparámetros — ADOPTADO en carrera y quali

Los parámetros de LightGBM nunca se habían tocado (defaults razonables de v1).
Búsqueda aleatoria de 24 configs (`scripts/10_tune.py`), selección por dev con
veto de holdout (tolerancia −0.005).

**Carrera: se adopta el cfg 14** (`RACE_PARAMS` en `baseline.py`; el simulador,
que es el modelo de carrera en predicción, los usa por defecto):

| | dev 23-24 | holdout 25-26 |
|---|---|---|
| defaults | 0.695 | 0.640 |
| **cfg 14** | **0.713** (+0.018) | **0.644** (+0.004) |

Perfil claramente más regularizado: 200 árboles (vs 400), lr 0.021 (vs 0.05),
23 hojas (vs 31), min_child_samples 40 (vs 20), subsample 0.70, colsample 0.77
— coherente con un dataset de ~2000 filas.

La confirmación fuerte vino del simulador: reevaluado el v4 con los parámetros
nuevos, **mejoran las 6 métricas probabilísticas en ambos segmentos**:

| | ll_mean dev | ll_mean holdout |
|---|---|---|
| σ y ritmo con defaults | 0.2686 | 0.2827 |
| con RACE_PARAMS | **0.2544** | **0.2746** |

La mejora (−0.014/−0.008) es **10× mayor** que la de cualquier sofisticación
estructural del §3 y va en la dirección buena en los dos segmentos. La lección
de la tanda entera: lo que movió la aguja no fue lo sofisticado (meteo, colas
gordas, cópulas) sino lo aburrido — regularización bien elegida.

**Quali: se adopta el cfg 16** (`QUALI_PARAMS`; usado por `predict.py` y el
backtest oficial):

| | dev 23-24 | holdout 25-26 |
|---|---|---|
| defaults | 0.682 | 0.753 |
| **cfg 16** | **0.704** (+0.022) | 0.752 (−0.001, dentro de la tolerancia) |

Mismo patrón regularizador: 200 árboles, lr 0.027, min_child_samples 40 — aunque
con más hojas (63) y menos columnas por árbol (0.65). La mejora de dev (+0.022)
es la mayor vista en quali desde el baseline; el holdout queda plano, que es
exactamente lo que la regla pre-declarada tolera (−0.005).

*(Nota de método: el run original murió a mitad del tuning de quali por una
suspensión del portátil; se completó reproduciendo exactamente los sorteos del
RNG global — verificado contra el cfg 14 de carrera adoptado — y re-evaluando el
líder parcial como sanity check de reproducibilidad: cfg 12 dio 0.6918/0.7565,
idéntico al log original.)*

## 5. Revisión adversarial del código v6

Hallazgos relevantes (todos corregidos o documentados):

- **A1 (alta) — la Historical Forecast API es cuasi-observación** para fechas
  pasadas (ver §1). Invalidaba el experimento fcst como estaba planteado; el
  veredicto de rechazo no cambia, pero el docstring de `weather_forecast.py`
  ahora lo advierte y cada fila lleva `fetch_date`.
- **A2 (alta) — el proxy mm/3 concentraba ese leakage en dev**: la probabilidad
  real solo existe desde ~2024, así que en 2022-23 (dev) la feature era mm
  cuasi-observados reescalados. Mismo destino que A1.
- **M1 — `train_target_col` descartaba el `sample_weight`** en silencio
  (bug latente, ningún experimento afectado). Corregido: el peso se recalcula
  tras el filtro de NaN.
- **M4/M5 — sesgos del simulador** (sigma por circuito contaminada por SC;
  cópula con correlación efectiva ρ²). Corregidos (§3); no cambian ningún
  veredicto porque las opciones no se adoptaron.
- **M2 (protocolo) — el holdout se imprime por config durante la búsqueda.**
  Tras varias tandas de decisiones con veto de holdout (v2→v6), 2025-26 está
  parcialmente "gastado": las cifras de holdout que se reporten deben leerse
  como levemente optimistas. Se asume y se deja anotado.
- **M3 — partición inconsistente**: 05 usaba holdout `==2025` mientras 09/10
  usan `>=2025`. Armonizado a 2025-26 en los tres.
- Menores: guarda `t_dof > 2`; el RNG global de 10_tune hace que `--model quali`
  no reproduzca los configs de un run `both` (documentado aquí, ver nota del §4).

Verificado y correcto: walk-forward estricto en los tres flujos, σ del simulador
genuinamente out-of-fold, zonas horarias UTC coherentes en el fetch meteo,
normalización de la t-Student, marginales de la cópula, orden de DNFs.

## 6. Conclusión

Cuarta tanda contra el techo de ρ≈0.68 en carrera. La meteo externa (la única
información genuinamente nueva que quedaba por integrar) resultó no aportar — y
la revisión demostró que ni siquiera con leakage a favor aportaba. Las
sofisticaciones del simulador tampoco: v4 ya estaba calibrado. Lo único que
mejoró el modelo fue el tuning de hiperparámetros — en ambos modelos y con el
mismo perfil (más regularización) — que no rompe el techo del ranking en holdout
(carrera +0.004, quali −0.001, dentro del ruido) pero sube dev con claridad
(+0.018/+0.022) y, sobre todo, mejora de forma consistente la **calidad
probabilística** del simulador (−0.011 de log-loss medio total), que es el
producto final del proyecto. El modelo oficial queda: quali v1 + `QUALI_PARAMS`,
carrera delta-vs-parrilla v2 + `RACE_PARAMS`, simulador v4.
