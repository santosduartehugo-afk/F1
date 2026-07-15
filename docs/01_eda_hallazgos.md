# EDA — Qué datos ofrece FastF1 y qué merece la pena modelar

**Fecha:** 2026-07-08 · **FastF1:** 3.8.3 · **Muestra:** Bahréin 2025 (FP1-FP3, Q con
telemetría, R — seco, formato estándar) y Australia 2025 (Q, R — carrera en mojado,
caótica), más calendarios 2022-2025. Todos los hallazgos salen de código ejecutado
contra la caché local (6 análisis en paralelo, ~99 probes); nada es de memoria.

---

## 1. Fuentes, cobertura y claves de join

- **Cobertura**: la API de livetiming de F1 cubre 2018+ al completo; ergast/Jolpica da
  el histórico tabular. Para 2022-2025 (reglamento actual): 22+22+24+24 GPs.
- **Backend de calendario — usar `backend='ergast'` SIEMPRE**:
  - `f1timing` devuelve solo 15/24 eventos de 2024 (faltan rondas 1-9, incl. 2 sprints).
  - El backend por defecto (GitHub) falla en esta red (proxy → 403) y cae
    *silenciosamente* al `f1timing` incompleto.
  - **RoundNumber diverge en 2023**: f1timing mantiene numeración oficial con hueco en
    la ronda 6 (Imola cancelada); ergast renumera 1-22 consecutivo. Mezclar fuentes
    rompe cualquier join `(season, round)` de 2023. Numeración canónica: ergast
    (coincide con sus endpoints de resultados).
  - Contra: ergast no trae horas de sesión (solo fechas, salvo la carrera) ni testing;
    si hacen falta horas locales, cruzar con f1timing por nombre de evento.
- **Claves de join estables 2022-2025**: `DriverId` (== `driverId` ergast:
  `max_verstappen`, `piastri`...) y `TeamId` (== `constructorId`). **No usar**
  `DriverNumber` (regla del nº 1 del campeón; además el `permanentNumber` de Jolpica
  está corrupto retroactivamente). Se necesita **tabla puente de rebrands**:
  `alfa→sauber`, `alphatauri→rb` (2023→2024).
- **El equipo se asigna por evento, no por temporada**: verificado swap intra-2025
  Tsunoda (rb→red_bull) / Lawson (red_bull→rb) entre las rondas 1 y 4.
- `Ergast.get_driver_info()` trunca a 30 filas con el `limit` por defecto (2025 tiene
  36 pilotos con FP1-only): pasar `limit=100` siempre.
- **Formato sprint**: 6/24 eventos en 2024-25. El nombre cambia cada era
  (`sprint` 2022, `sprint_shootout` 2023, `sprint_qualifying` 2024-25) **y el orden de
  sesiones también** (en 2022 la Sprint fija la parrilla del GP; en 2024-25 no). No
  hardcodear posiciones de sesión.

## 2. Resultados y parrilla (`session.results`)

22 columnas, esquema fijo. Lo esencial:

| Campo | Comportamiento verificado |
|---|---|
| `Position` | float, **siempre poblada** incluso para DNF/DSQ (orden de abandono) |
| `ClassifiedPosition` | str: `'1'..'N'`, `'R'` (retirado), `'D'` (DSQ) |
| `GridPosition` | Solo en results de la R (NaN en Q). **Sí refleja penalizaciones** (RUS quali P2 → grid 3 verificado). **`0` = salida desde pit lane** (7 casos en 2022), no una casilla: recodificar antes de usar como numérica |
| `Q1/Q2/Q3` | timedelta; NaT codifica dónde fue eliminado cada piloto |
| `Status` | **Depende de la fuente** (corrección post-revisión): grueso (`Finished/Retired/Disqualified`) solo en sesiones cargadas de livetiming (temporada en curso); en temporadas pasadas (backend ergast) trae la causa detallada (`'Power Unit'`, `'Accident'`, `'+1 Lap'`...). El detector de DNF uniforme entre eras es `ClassifiedPosition == 'R'` (50/50 verificado, 0 falsos positivos) |
| `Time` | Absoluto para el ganador, gap para el resto, NaT en DNF/DSQ |
| `Laps` | **No fiable en DSQ** (HUL Bahrain: 57 vueltas reales, `Laps=0.0`) |

En quali, los campos de carrera son NaN o `''` (string vacío — `isnull()` no los ve).
Los results de FP son cascarón vacío: cualquier ranking de libres se construye desde `laps`.

## 3. Vueltas, stints y neumáticos (`session.laps`)

31 columnas por vuelta, nulls localizados y predecibles (LapTime 1.2% en Bahréin R).

- **Filtro canónico de vueltas representativas: `IsAccurate & ~Deleted`** (924/1128 en
  Bahréin R). `IsAccurate` ya implica pista verde, sin in/out-laps y sectores
  consistentes (verificado contra el código fuente), pero **no excluye vueltas
  borradas** (28 vueltas eran `IsAccurate=True & Deleted=True`).
  `pick_quicklaps()` solo **no** es un filtro de limpieza (deja pasar in/out-laps,
  inaccurate y deleted).
- `TrackStatus` es un **string de códigos concatenados** (`'14'` = verde+SC en la misma
  vuelta): filtrar por pertenencia, nunca por igualdad. Códigos verificados:
  1=verde, 2=amarilla, 4=SC, 5=roja, 6=VSC, 7=VSC-ending.
- **Race pace**: la **mediana de vueltas limpias** es el mejor resumen —
  Spearman **0.944** con la posición final en Bahréin R (0.955 con n≥40 vueltas
  limpias), mejor que p10/p25/media recortada. Robusta a dropouts de timing (RUS
  perdió 13 vueltas de datos y la mediana aguanta).
- **Degradación**: pendientes `LapTime ~ TyreLife` por stint ajustables con ruido bajo
  (se 0.01-0.05 s/vuelta): SOFT 0.11-0.17, MEDIUM ~0.00-0.06, HARD 0.08-0.12 s/vuelta
  en Bahréin. **Dos trampas**: (1) la pendiente está confundida con el fuel effect
  (~0.03-0.06 s/vuelta de ganancia — TyreLife y LapNumber son colineales dentro del
  stint): pendiente observada = deg − fuel, y los MEDIUM con pendiente ~0 **no**
  tienen deg cero; (2) las 1-2 primeras vueltas del stint (warm-up) sesgan el fit
  (PIA stint 3: 0.029 → 0.009 al quitarlas). Desconfundir de verdad exige un modelo
  jerárquico pooled multi-stint/multi-carrera.
- `TyreLife` cuenta vueltas del set **entre sesiones** (el top-4 de Bahréin salió con
  SOFT usado de quali, `TyreLife=4`, `FreshTyre=False`) → feature de "banco de
  neumáticos" gratis.
- `LapNumber/Stint/TyreLife/Position` son float64, no int (ojo joins).

## 4. Libres como proxy de forma — validación predictiva (n=1 evento, Bahréin)

La señal más importante del EDA. Correlaciones de Spearman medidas:

| Predictor (construido solo con datos pre-sesión) | Target | ρ | p |
|---|---|---|---|
| Mejor vuelta FP3 (gap % al mejor) | Posición Q | **0.845** | 2.7e-06 |
| — ídem sin el outlier TSU | Posición Q | **0.921** | 2.2e-08 |
| Suma de mejores sectores FP3 ("ideal lap") | Posición Q | 0.841 | — |
| Mejor vuelta FP2 | Posición Q | 0.612 | 0.004 |
| Mejor vuelta FP1 | Posición Q | 0.204 | 0.48 (ruido) |
| Long-run FP2 (mediana mejor tanda ≥5 vueltas) | Race pace real | 0.538 | 0.014 |
| Long-run FP2 | Posición final | 0.522 | 0.018 |
| Mejor vuelta FP3 | Posición final | 0.701 | 0.0006 |

- **FP3 es quali-sim pura** (0 tandas largas); **la señal de race pace vive en FP2**.
  No son intercambiables.
- FP1 es ruido: 6 rookies en el coche, programas raros (ANT: 3 vueltas en HARD y luego
  Q4 real), pista 15 °C más caliente que la Q. Necesita flag de piloto titular.
- Modo de fallo identificado: piloto sin push-lap limpia en FP3 (TSU: rank 20 en FP3,
  Q10 real) — un solo caso mueve ρ en 0.076. Mitigación: cadena de fallback
  FP3→FP2→FP1 + flag `no_rep_lap`.
- Corrección naive por compound en long runs **empeora** con un evento (0.426 vs
  0.538); estimable con 20+ eventos (mixed model).
- En sprint weekends solo existe FP1 → features FP2/FP3 estructuralmente missing.

## 5. Clima (`session.weather_data`)

8 columnas, 0 nulls, cadencia fija 1/min. `Rainfall` es **booleano puro** (sin
intensidad) y hace flicker (bloques de 1-2 min); el stream arranca ~1h antes de la
salida (cortar con `session_status == 'Started'`).

**El leakage es el tema central del dominio**: el clima DE la carrera no se conoce al
predecir. Australia lo demuestra: Q seca con pista a 40.5 °C → carrera mojada a
18.9 °C. Fuentes legítimas pre-carrera verificadas:

1. **`RISK OF RAIN FOR F1 RACE IS X%`** en race_control_messages, ~15 min antes de la
   salida (40% en Australia mojada, 0% en Bahréin seca) — la única variable
   genuinamente forward-looking dentro de FastF1. Ojo: existe la variante
   `RISK OF RAIN FOR THIS SESSION IS X%` (Miami 2022) — parsear ambas plantillas.
2. Ventana de clima pre-salida del stream de la R (56-71 min): `rain_frac` pre-salida
   0.352 en Australia vs 0.0 en Bahréin.
3. Clima de FP/Q como contexto (no pronóstico) + climatología por circuito
   (la TrackTemp varía poco intra-carrera, muchísimo entre eventos).

Para **etiquetar** carreras mojadas en el train (no como feature): `laps.Compound` es
mejor detector que `Rainfall` — integra la decisión de 20 equipos (Australia: 81% de
vueltas en INTERMEDIATE; nunca se usó WET extremo pese a 33% de muestras con lluvia).

## 6. Race control, SC y DNFs — implicaciones para el target

- Ventanas SC/VSC derivables con exactitud de `track_status` + `session_status`
  (VSC **no** aparece en race_control_messages — 0 mensajes en ambas carreras).
- **El caos comprime la predictibilidad**: Australia corrió el **42.2%** del tiempo
  bajo SC (87% de las paradas bajo SC → timing de parada ≈ lotería) vs **8.1%** en
  Bahréin. Spearman parrilla→final: 0.716 (Bahréin) vs 0.489 (Australia); excluyendo
  DNFs: 0.798 vs 0.560. Aun así, el podio de Australia salió de las 4 primeras
  casillas: la cabeza es predecible, la mediana no.
- DNFs: 6/20 en Australia (3 en vuelta 1, mojado) vs 1/20 en Bahréin. Tasa binaria por
  piloto/equipo construible desde `Status`; la **causa** (mecánica vs accidente) solo
  desde ergast `status` o cruzando penalizaciones RCM (`CAUSING A COLLISION` nombra
  al culpable).
- Penalizaciones/vueltas borradas parseables por regex del texto RCM (`CAR (\d+)`);
  el campo `RacingNumber` está casi siempre null. Reincidentes claros en track limits
  (ANT ×5, DOO ×4 en Bahréin).
- **Opciones de target robusto** (a decidir): entrenar posición solo sobre
  clasificados + modelo de hazard de DNF aparte; ponderar carreras del train por
  fracción de tiempo en verde; targets P(top3)/P(puntos)/cuantiles; evaluar con
  Spearman por carrera, no MAE global.

## 7. Telemetría — coste/beneficio: **fuera de v1**

- car_data (~4.2 Hz): Speed, RPM, nGear, Throttle (escala real 0-104), Brake, DRS
  (código multi-estado: 10/12/14=abierto, 8=elegible cerrado). pos_data: X/Y/Z en
  decímetros, sin rotar (`circuit_info.rotation`).
- Coste: **76.6 MB/quali, ~160 MB/carrera** en caché → ~20 GB para Q+R 2022-2025 (y
  esta red es lenta). Sesión sin telemetría: ~1 MB.
- La señal barata ya está en timing: `SpeedI1/I2/FL/ST` (speed traps) replican vmax
  (316 vs 315 km/h verificado) a coste cero; sector times cubren el resto.
- Agregados con algo de señal intra-evento (pct_brake ρ=+0.51 con LapTime, pct_drs
  −0.44) no justifican el coste para predecir *posiciones* en v1. Reservar para v2
  (eje drag/downforce por coche, pace por tipo de curva con `circuit_info.corners`).

## 8. Propuesta de features priorizada

**Tier 1 — baseline (esfuerzo bajo, señal validada):**
1. `grid_position` (de R.results, post-penalización) + flag penalización (grid − pos quali)
2. `fp_best_gap_pct` con fallback FP3→FP2→FP1 + flag de sesión usada + `no_rep_lap_flag`
3. `quali_gap_pct` a pole y **gap intra-equipo** (aísla piloto de coche); flag Q1/Q2-out
4. Forma reciente rolling por `DriverId` y `TeamId` (posición/puntos, últimas N rondas, decaimiento exp.)
5. Histórico piloto/equipo en el circuito (media posición quali/carrera 2022+)
6. `race_pace_median_delta` de carreras previas (mediana vueltas limpias vs líder)
7. Tasa DNF rolling por equipo y por piloto
8. Flags de contexto: sprint weekend, `rain_prob_official`, `pre_start_rain_frac`,
   clima de Q, hora local de sesión

**Tier 2 — v1.5 (esfuerzo medio):**
9. `fp2_longrun_delta` (mejor tanda ≥5 vueltas, outlier-rejection MAD intra-stint)
10. `deg_slope` por compuesto/equipo fuel-corregida (pooled multi-carrera)
11. Racecraft: delta grid→final rolling por piloto
12. Propensión SC por circuito (fracción de tiempo neutralizado histórico)
13. Peso de muestra por "limpieza" de carrera (fracción en verde)
14. `wet_skill_prior` por piloto (ritmo relativo histórico en INTER/WET) × rain_prob

**Tier 3 — v2 (esfuerzo alto):**
15. Modelo jerárquico fuel/deg; telemetría FP→Q; mini-sectores por tipo de curva;
    modelo de hazard DNF + simulación Monte Carlo de carrera

## 9. Decisiones de diseño pendientes (a discutir)

1. **Target de carrera**: ¿posición exacta (simple, ruidosa) o dos etapas
   (posición entre clasificados + P(DNF))? Propuesta: v1 posición exacta con
   Spearman/podio como métrica; two-stage en v2.
2. **Carreras mojadas**: ¿incluir con peso reducido, o feature de lluvia y a correr?
   (Solo ~4-6 carreras/temporada son mojadas: excluirlas pierde datos valiosos.)
3. **Sprint weekends**: incluir con flag + fallback de FP (propuesto) vs excluir.
4. **Alcance de descarga**: FP+Q+R laps/weather/RCM 2022-2025 sin telemetría
   ≈ ~450 sesiones × ~1 MB — totalmente manejable.
