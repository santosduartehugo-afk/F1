# v14 — la calibración de carrera cae: warm-up viejo falsado, arranque corto adoptado

**Fecha:** 2026-07-17 · Pregunta del usuario: ¿la calibración de victoria
funcionará mejor si le anteponemos el histórico 2018-2021 que ya teníamos?
Respuesta corta: **no — pero la investigación de por qué no encontró el arreglo
de verdad**, y la capa de victoria y podio queda adoptada.

## 1. El experimento del warm-up y su falsación

Montaje (scripts/26): el simulador corrido walk-forward SOLO dentro de
2018-2021 (el modelo oficial 2022+ intacto — el veredicto de v5 sobre datos
viejos se respeta) genera ~55 eventos de pares (p, y) que se anteponen como
historia del calibrador, para que no arranque frío dentro de dev.

La revisión adversarial midió la premisa directamente y la **falsó**: el
simulador en la era vieja sale **ya calibrado** (pendiente Platt 1.02, IC
bootstrap [0.80, 1.37]; favorito 0.398 predicho vs 0.47 real — leve) mientras
que en 2023-24 la pendiente es 1.54 y en holdout 2.05 (favorito 0.386 vs 0.58
— severo). La infraconfianza con el favorito **no es una propiedad de la
maquinaria del simulador: es un fenómeno de la era 2022+**. Consecuencias
medidas: el Platt ajustado solo con la era vieja transfiere ~7% de la ganancia
alcanzable, y el warm-up completo DILUYE el calibrador (ganancia de holdout en
victoria: −0.0106 frío → −0.0060 warm). Bonus del intento: el runner destapó
que la ventana vieja no tiene sprints/FP (6 features 100% NaN, y un frame
vacío con dtype object rompía LightGBM — arreglado en `_pace_by_event`).

## 2. El arreglo real: arranque corto, sin datos viejos

La misma revisión probó la alternativa simple: bajar el arranque del calibrador
de 30 a 10 eventos (solo datos 2022+). Verificado sobre el parquet oficial
(ensemble):

| mercado | Δll dev | Δll holdout | veredicto |
|---|---|---|---|
| **victoria** (Platt sobre sim crudo) | **−0.0025** | **−0.0106 (−10.7%)** | **ADOPTADO** |
| **podio** (blend 60/40 → Platt) | **−0.0015** | **−0.0038** | **ADOPTADO** |
| puntos | −0.0037 | **+0.0165** | vetado (la regla trabajando) |

En podio se midieron las tres composiciones posibles con el blend ya oficial
(calibrar-luego-blendear, blendear-luego-calibrar, solo blend): gana
blend→Platt en ambos segmentos — y es exactamente la composición cableada en
`predict.py` (`_calibrate_race`), cerrando la inconsistencia medido-vs-
desplegado que señaló el revisor.

**Caveat honesto que queda anotado**: este holdout ya se había mirado para esta
capa (docs/13 §4), así que su veto no es plenamente independiente — es la
tercera mirada. Mitigantes: el efecto es grande (−10.7%), estable entre
variantes (frío30 −0.0097/−0.0106, decaimiento −0.0105), fue predicho por la
auditoría antes de mirarlo, y en puntos el veto sigue funcionando (rechaza
dev −0.0037 por holdout +0.0165). El árbitro definitivo son las carreras
futuras de 2026, que ninguna capa ha visto.

## 3. Estado de la capa probabilística oficial

- Quali: Platt en pole y 1ª fila (docs/13).
- Carrera: Platt en victoria; blend 60/40 + Platt en podio; puntos crudo.
- Todo rolling/histórico (sin leakage), renormalizado por evento, sobre el
  simulador con ensemble de 5 semillas.

Con esto, la pieza de mayor valor identificada contra las casas (el −10.7% de
log-loss en el mercado de victoria) está desplegada. La idea del usuario no
sobrevivió al contraste — pero la pregunta correcta ("¿por qué está frío el
calibrador y cómo se calienta?") es la que hizo caer la pieza.
