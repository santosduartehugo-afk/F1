# F1 Prediction — quali y carrera con FastF1 + ML

Proyecto personal de predicción de resultados de F1 (posición de clasificación y
de carrera) usando [FastF1](https://docs.fastf1.dev/) como fuente de datos y
gradient boosting (LightGBM/XGBoost) como modelo base.

## Estructura

```
F1/
├── data/
│   ├── cache/          # caché de FastF1 (HTTP + sesiones) — no tocar a mano
│   ├── raw/            # exports parquet por sesión
│   └── processed/      # datasets de features listos para entrenar
├── docs/               # hallazgos del EDA, decisiones de diseño
├── notebooks/          # exploración interactiva
├── scripts/            # entry points numerados del pipeline
│   └── 01_download_sample.py
├── src/f1pred/         # paquete instalable con la lógica reutilizable
│   └── config.py       # rutas, temporadas, activación de caché
├── requirements.txt
└── pyproject.toml
```

## Setup (Windows / PowerShell)

```powershell
# 1. Crear entorno virtual (Python 3.11+)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Instalar dependencias y el paquete en modo editable
pip install -r requirements.txt
pip install -e .
```

## Pipeline

Los scripts de `scripts/` están numerados en orden de ejecución:

```powershell
# Descargar y cachear la muestra del EDA (Bahréin 2025 completo + Australia 2025 en mojado)
.venv\Scripts\python.exe scripts\01_download_sample.py

# Descarga completa 2022-2025 (FP+Q+Sprint+R, sin telemetría) con export a parquet.
# Reanudable: relanzar continúa donde se quedó. --throttle controla la pausa entre
# sesiones para no saturar la red.
.venv\Scripts\python.exe scripts\02_download_all.py --throttle 8
.venv\Scripts\python.exe scripts\02_download_all.py --status   # ver progreso

# Construir datasets de features (funciona con descargas parciales)
.venv\Scripts\python.exe scripts\03_build_dataset.py

# Baseline LightGBM + backtest walk-forward (Spearman por carrera, podio, ganador)
.venv\Scripts\python.exe scripts\04_train_baseline.py

# Predecir un GP: orden de quali + distribución de carrera (P(gana)/P(podio)/...)
.venv\Scripts\python.exe scripts\07_predict.py --year 2025 --event "Abu Dhabi"
```

### Predecir un GP futuro "en directo"

El predictor sirve tanto para un GP pasado (muestra el resultado real al lado)
como para uno que aún no se ha corrido. El diseño respeta el orden natural del
fin de semana:

- **Quali** se predice con entrenos + forma → ejecutar tras los libres.
- **Carrera** se predice con entrenos + quali + forma → ejecutar tras la quali
  (la parrilla se aproxima del orden de clasificación; ajustar a mano si hay
  penalizaciones grandes).

```powershell
# 1. Descargar el finde hasta donde haya corrido (p. ej. tras la quali)
.venv\Scripts\python.exe scripts\02_download_all.py --seasons 2026 --codes FP1 FP2 FP3 Q --skip-ergast
# 2. Predecir (--only quali tras libres; ambos tras la quali)
.venv\Scripts\python.exe scripts\07_predict.py --year 2026 --event "Bahrain"
```

La primera ejecución descarga de la API de livetiming de F1 (la completa tarda
horas con throttle); las siguientes leen de `data/cache/` y son casi instantáneas.

Layout de `data/raw/` tras la descarga:

```
data/raw/
├── ergast/{year}/          # schedule, race_results, qualifying_results, sprint_results
└── {year}/{round}_{event}/{FP1|FP2|FP3|SQ|S|Q|R}/
    ├── laps.parquet        # 31 cols: tiempos, sectores, compound, TyreLife, TrackStatus...
    ├── results.parquet     # posiciones, grid, Q1/Q2/Q3, status
    ├── weather.parquet     # 1 muestra/min: temps, humedad, lluvia, viento
    ├── race_control.parquet, track_status.parquet, session_status.parquet
    └── _meta.json          # estado de la descarga (ok/error, filas, timestamp)
```

> **Nota (red corporativa):** si la red intercepta TLS con certificado propio,
> `requests` falla con `SSLError`. `f1pred.config` llama a
> `truststore.inject_into_ssl()` al importarse, que usa el almacén de certificados
> de Windows — importa `f1pred.config` antes de usar fastf1 en cualquier script nuevo.

## Estado

- [x] Entorno + estructura del proyecto
- [x] Descarga de muestra + EDA de datos disponibles →
      **[docs/01_eda_hallazgos.md](docs/01_eda_hallazgos.md)** (fuentes, quirks,
      correlaciones validadas y propuesta de features priorizada)
- [x] Pipeline de descarga completo 2022-2025 (`scripts/02_download_all.py`) —
      reanudable, con backoff ante rate limits. El límite global client-side de
      fastf1 se eleva a 2000/h (el grueso va al CDN de livetiming), manteniendo
      un tope específico de 500/h para Jolpica (su límite real de servidor)
- [x] Feature engineering Tier 1 (`src/f1pred/features/`): FP con fallback por
      formato, rolling anti-leakage, contexto de clima/SC
- [x] Baseline LightGBM + backtest walk-forward (`scripts/03` y `04`,
      `src/f1pred/models/baseline.py`) — código revisado adversarialmente
      (10 hallazgos, 9 confirmados y corregidos)
- [x] Backtest completo 67 eventos (2023-2025) + análisis →
      **[docs/02_backtest_analisis.md](docs/02_backtest_analisis.md)**:
      quali ρ=0.699 (bate a la persistencia con p=4e-7), carrera ρ=0.680
      (**no bate aún a la parrilla**, p=0.385 — diagnóstico y plan en el doc)
- [x] Iteración v2 → **[docs/03_v2_experimentos.md](docs/03_v2_experimentos.md)**:
      carrera reformulada como delta-vs-parrilla + 4 features nuevas (única
      variante positiva en dev y holdout: +0.017 sobre la parrilla, aún no
      significativo); quali se queda en v1; revisión anti-leakage 7/7 limpia
- [x] Ablación v3 → **[docs/04_v3_ablacion.md](docs/04_v3_ablacion.md)**: 7 grupos
      candidatos (long runs FP2, salida, velocidad punta, boxes, ritmo vs
      compañero, mojado×lluvia, P(SC) por circuito) — **ninguno mejora
      diferencialmente** al v2; el techo pre-carrera del ranking está en ρ≈0.68
- [x] Simulador Monte Carlo (v4) →
      **[docs/05_simulador_montecarlo.md](docs/05_simulador_montecarlo.md)**:
      distribución de resultados (P(win)/P(podio)/P(puntos)/E[pos]/P(DNF)) con
      ritmo+dispersión, hazard de DNF y caos/safety car. Bien calibrado (curva
      casi diagonal), bate a la parrilla en log-loss y en Brier de puntos.
      `scripts/06_simulate.py`
- [x] Mejoras estructurales (v5) →
      **[docs/06_mejoras_estructurales.md](docs/06_mejoras_estructurales.md)**:
      ratings flotantes Elo e histórico ampliado 2018-2021 — **ninguno mejora**
      (tercera confirmación del techo ρ≈0.68; el modelo está en su óptimo práctico)
- [x] Predictor de GP (`scripts/07_predict.py`): quali desde entrenos + carrera
      (distribución Monte Carlo) desde entrenos+quali. Funciona para GPs pasados
      (compara con el real) y **futuros** (carrera sin correr, parrilla ≈ orden
      de quali). Modo "pendiente" verificado end-to-end.
- [x] Tanda v14 → **[docs/15_v14_calibracion_carrera.md](docs/15_v14_calibracion_carrera.md)**:
      **calibración de carrera ADOPTADA** — Platt en victoria (**−10.7% de
      log-loss en holdout**) y blend→Platt en podio; puntos vetado. La idea del
      warm-up con 2018-2021 quedó falsada con datos (el sim viejo ya estaba
      calibrado: la infraconfianza es un fenómeno de la era 2022+); el arreglo
      real fue el arranque corto del calibrador (10 eventos).
- [x] Tanda v13 → **[docs/14_v13_blend_ensemble.md](docs/14_v13_blend_ensemble.md)**:
      **blend de podio ADOPTADO** (60% sim + 40% logístico de parrilla) y
      **ensemble de 5 semillas ADOPTADO en todo el flujo** (ranking,
      simuladores, predictor): 52.6% de poles acertadas, mejora todas las
      métricas de holdout de ambos simuladores. Descartes medidos: Platt del
      hazard de DNF y σ de quali en mojado.
- [x] Tanda v12 → **[docs/13_v12_auditoria_calibracion.md](docs/13_v12_auditoria_calibracion.md)**:
      auditoría probabilística multi-agente + **retune ADOPTADO** (ambos
      modelos; quali ρ=0.746 récord) + **gating de FP mojada en quali**
      (`QUALI_FEATURES_V6`) + **primera capa de calibración** (Platt rolling
      en pole/1ª fila, cableada en el predictor). σ por régimen y por rango:
      medidas y descartadas. En victoria de carrera hay −9.7% de log-loss en
      holdout esperando a que la regla lo permita (calibrador frío en dev).
- [x] Tanda v11 → **[docs/12_v11_similitud_circuitos.md](docs/12_v11_similitud_circuitos.md)**:
      similitud entre circuitos (perfil data-driven + kernel + recencia,
      `similarity.py`) — implementada, verificada sin fugas y **no adoptada**:
      la señal ya está cubierta por la forma (extremo "todos los circuitos") y
      el prior de sede relativo (extremo "solo este circuito"). Las `sim_*`
      quedan en el master como artefacto de análisis.
- [x] Tanda v10 → **[docs/11_v10_ritmo_outliers.md](docs/11_v10_ritmo_outliers.md)**:
      **forma por ritmo en quali ADOPTADA** (`form_pace_pos`: posición implicada
      por el ritmo limpio — inmune a la mala suerte de resultado;
      `QUALI_FEATURES_V5`, quali ρ=0.741 récord). Robustez de outliers y
      continuidad de equipo medidas y descartadas (v9 ya las cubre). Fix de
      datos: cadena de rebrands **sauber→audi** (los priors de Audi 2026 se
      reseteaban a NaN en pleno holdout — hallazgo de la revisión adversarial).
- [x] Tanda v9 → **[docs/10_v9_priors_relativos.md](docs/10_v9_priors_relativos.md)**:
      **priors de circuito RELATIVOS a la forma contemporánea ADOPTADOS** — la
      mayor mejora del proyecto (carrera holdout +0.023; simulador ll holdout
      0.274→0.265). Backtest oficial: **quali ρ=0.740, carrera ρ=0.705**, ambos
      récord. Nace de una observación del usuario (el caso Antonelli: un P18 de
      rookie no describe al líder de 2026) hecha visible por el benchmark de
      mercado. Listas oficiales `QUALI_FEATURES_V4`/`RACE_FEATURES_V4` + fix de
      staleness en las filas futuras del campeonato.
- [x] Tanda v8 → **[docs/09_v8_priors_era.md](docs/09_v8_priors_era.md)**:
      **priors de circuito con conciencia de era ADOPTADOS** (clave de sede
      corregida para los renombres 2026 + decaimiento por edición + ritmo del
      coche en el circuito para quali). Quali ρ=0.736 (mediana 0.774), carrera
      ρ=0.690; el simulador también mejora. Listas oficiales
      `QUALI_FEATURES_V3`/`RACE_FEATURES_V3`.
- [x] Tanda v7 → **[docs/08_v7_recencia_campeonato.md](docs/08_v7_recencia_campeonato.md)**:
      **peso por recencia ADOPTADO** (halflife 22 eventos: mejora dev y holdout
      en ambos modelos); simulador de quali con P(pole)/P(Q3) calibradas
      (`quali_sim.py`, integrado en el predictor); **simulador de campeonato**
      (`scripts/13_championship.py`: P(título) pilotos/constructores encadenando
      los GPs pendientes); benchmark vs mercado de apuestas — a nivel campeonato
      el modelo coincide con las cuotas; a nivel carrera diverge donde los priors
      de circuito ignoran el cambio de era (candidato v8).
- [x] Tanda v6 → **[docs/07_v6_meteo_tuning.md](docs/07_v6_meteo_tuning.md)**:
      pronóstico meteo externo (open-meteo) NO entra al ranking — la revisión
      adversarial demostró además que la Historical Forecast API es
      cuasi-observación (leakage); queda solo como fallback de mojado del
      simulador para GPs futuros. Sofisticaciones del simulador (sigma por
      circuito, t-Student, DNF correlacionado) = ruido, no se adoptan. **Tuning
      de hiperparámetros ADOPTADO en ambos modelos** (`RACE_PARAMS`/
      `QUALI_PARAMS`): dev +0.018/+0.022 sin degradar holdout, y el simulador
      mejora todas sus métricas probabilísticas (ll_mean 0.275→0.263 total).

Decisiones de modelado acordadas (v1): target = posición final exacta (two-stage
con hazard de DNF queda para v2); carreras mojadas incluidas con feature de lluvia
y peso de muestra por limpieza de carrera; sprint weekends incluidos con flag de
formato y fallback FP3→FP2→FP1; métricas = Spearman por carrera + acierto de podio.

Decisiones de diseño clave ya tomadas (detalle y evidencia en el doc de EDA):
calendario canónico con `backend='ergast'`; joins por `DriverId`/`TeamId` con tabla
puente de rebrands y equipo asignado por evento; filtro de vueltas
`IsAccurate & ~Deleted`; telemetría fuera de v1 (los speed traps y sectores de la
timing data cubren la señal a ~1 MB/sesión vs ~160 MB/carrera).
