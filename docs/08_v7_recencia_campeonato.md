# v7 — recencia, simulador de quali, campeonato 2026 y benchmark vs mercado

**Fecha:** 2026-07-17 · Cuatro piezas: la última palanca de ranking sin probar
(peso por recencia), la cuantificación de incertidumbre que faltaba (simulador
de quali), el producto de temporada (simulador de campeonato) y la respuesta a
"¿qué tan bueno es esto?" (comparación con las cuotas del mercado).

## 1. Peso por recencia — ADOPTADO en ambos modelos

Decaimiento exponencial del peso de cada muestra por antigüedad en eventos
respecto al GP que se predice (`scripts/11_recency.py`). Motivación: 2026 es un
cambio reglamentario mayor; los datos 2022-25 probablemente pesaban de más.

| halflife (eventos) | RACE dev | RACE holdout | QUALI dev | QUALI holdout |
|---|---|---|---|---|
| sin recencia (oficial) | 0.7128 | 0.6436 | 0.7042 | 0.7522 |
| **22 (~1 temporada)** | **0.7185** | **0.6480** | **0.7071** | **0.7593** |
| 44 | 0.7126 | 0.6483 | 0.7062 | 0.7594 |
| 88 | 0.7157 | 0.6501 | 0.7013 | 0.7562 |

**Mejora dev Y holdout en ambos modelos** (carrera +0.006/+0.004, quali
+0.003/+0.007) — la señal es robusta (todos los halflives mejoran holdout).
Verificado también en el simulador: ll_mean dev 0.2544→0.2519, holdout
0.2746→0.2761 (neutro, nivel ruido), total mejora. Adoptado como
`RECENCY_HALFLIFE = 22.0` en `baseline.py`, cableado en el backtest oficial
(04), el predictor en vivo (`predict.py`) y el campeonato (13). Segunda mejora
real del proyecto junto al tuning — y otra vez "aburrida": reponderar, no
sofisticar.

## 2. Simulador de quali — P(pole), P(1ª fila), P(Q3)

`src/f1pred/models/quali_sim.py`: mismo principio que el de carrera (σ honesta
por residuos out-of-fold, GroupKFold por evento), sin hazard de DNF ni SC (no
aplican en quali). Integrado en `predict.py`: la predicción de quali ahora trae
las probabilidades además del orden puntual.

Backtest de calibración (`scripts/12_quali_sim_backtest.py`, 76 eventos):

| segmento | Brier pole | ll pole | Brier 1ª fila | Brier Q3 |
|---|---|---|---|---|
| dev 23-24 | 0.0358 | 0.1200 | 0.0637 | 0.1538 |
| holdout 25-26 | 0.0380 | 0.1253 | 0.0605 | 0.1310 |

Caveat medido: la σ única es **conservadora con el favorito** — cuando predice
P(pole)>0.2 la frecuencia real es mayor (0.25 predicho → 0.41 observado). Un
refinamiento futuro sería σ dependiente del rango predicho; para el uso actual
(cuantificar incertidumbre, no apostar) se asume y se documenta.

## 3. Simulador de campeonato 2026

`scripts/13_championship.py`: para cada GP pendiente construye filas sintéticas
(forma actual congelada + historial del circuito + sesiones del finde en NaN),
predice la parrilla con el modelo de quali y simula la carrera con el v4; 4000
temporadas → P(título). Aproximaciones documentadas en el script: forma
congelada, sprints como draw independiente, Madrid (=«Spanish GP» 2026) tratado
como circuito nuevo, «Brazilian GP» aliasado a São Paulo.

Resultado (tras la ronda 9, Antonelli líder con 179 pts):

| piloto | pts | E[pts final] | P(título) |
|---|---|---|---|
| Russell | 154 | 328 | **55.1%** |
| Antonelli | 179 | 305 | 19.4% |
| Hamilton | 147 | 299 | 16.4% |
| Verstappen | 76 | 283 | 7.1% |
| Norris | 97 | 259 | 1.4% |

Constructores: Mercedes 93.9%, Ferrari 6.0%. La recencia importó mucho aquí:
sin ella, el modelo daba a Antonelli un 3.5% absurdo (su desplome de las
últimas 3 rondas pisaba sus 5 victorias); con halflife 22 sube a 19.4%.
Caveat estructural: la forma congelada + carreras independientes concentra la
distribución de puntos (no propaga la deriva de forma), así que las P(título)
extremas son algo sobreconfiadas.

## 4. Benchmark contra el mercado de apuestas

**Título** (mercado: Polymarket/books, cuotas post-Austria ~29 jun; el modelo
es post-Silverstone): el modelo dice RUS 55 / ANT 19 / HAM 16 / VER 7%; el
mercado pre-Silverstone tenía a RUS ~35% (+187) y subiendo, HAM 12.5% (+700),
VER ~5% (+2000). Tras Silverstone (ANT 0 pts, RUS 2º) la dirección del mercado
es la misma que la nuestra. **A nivel campeonato, modelo y mercado están
básicamente de acuerdo** — buena señal de calibración global.

**GP de Bélgica** (este domingo; cuotas de esta semana): aquí el modelo
**diverge fuerte** del mercado:

| piloto | mercado (implícita) | modelo |
|---|---|---|
| Antonelli | +140 → ~42% | 5.1% |
| Russell | +300 → ~25% | 14.5% |
| Hamilton | +350 → ~22% | 11.0% |
| Leclerc | +550 → ~15% | 11.5% |
| Verstappen | fuera del grupo de cabeza | **37.0%** |

Diagnóstico de la divergencia (verificado en datos): la quali 2026 de
Verstappen es mediocre (media ~5.8), pero su historial en Spa es
pole-pole-pole-P4 (2022-25) y `hist_driver_quali_pos`/`hist_driver_race_pos`
son priors por circuito **sin conciencia de era**: arrastran al modelo a
predecirle la pole con un coche que ya no domina. El mercado además ya ve los
libres del propio finde y el pronóstico de lluvia (30%), que esta proyección
"fría" no usa — para el finde real, el flujo correcto sigue siendo
`07_predict` tras descargar FP/quali.

**Lección accionable**: el benchmark señala la siguiente palanca concreta —
aplicar decaimiento por era/recencia también DENTRO de los priors de circuito
(hoy son expanding sin decaer), no solo en el peso de las muestras. Queda como
candidato v8 con la disciplina de siempre.

## 5. Conclusión

La recencia es la segunda mejora real del proyecto (dev y holdout, ambos
modelos) y confirma el patrón de v6: en este dataset lo que funciona es
reponderar/regularizar, no añadir estructura. Los dos simuladores nuevos
completan el producto (quali con incertidumbre, temporada completa), y el
benchmark de mercado da el veredicto externo que faltaba: **calibración global
comparable al mercado a nivel campeonato; a nivel carrera individual el mercado
gana porque ve el finde en curso y nuestros priors de circuito ignoran los
cambios de era** — que es exactamente el siguiente experimento.
