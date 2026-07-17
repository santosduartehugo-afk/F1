# v10 — ritmo vs resultado, outliers y continuidad de equipo

**Fecha:** 2026-07-17 · Tres ideas más del usuario tras v9: (1) un solo finde
malo en una sede es un outlier, no una propiedad del piloto; (2) lo que importa
es el ritmo en pista y el delta con el compañero, no la posición final (caso
Antonelli: 16º-3º-15º siendo el más rápido, por mala suerte); (3) los pilotos
cambian mucho entre temporadas, sobre todo con cambio de reglamento o de
equipo. Las tres se implementaron y midieron; entró una — y la revisión
adversarial del código nuevo destapó un bug de datos que afectaba al holdout.

## 1. Implementación

- **Outliers**: `hist_driver_*_delta` con clip de la desviación a ±5 por
  edición y/o *shrinkage* bayesiano n/(n+1) (1 sola edición → el prior pesa la
  mitad).
- **Ritmo**: `form_pace_pos` = EWM retardada de la *posición implicada por el
  ritmo limpio* (ranking del ritmo mediano de vueltas limpias dentro del
  evento = "dónde debería haber acabado"). Un 16º con el mejor ritmo en pista
  no la hunde. También se retestó `form_race_pace_tm` (ritmo vs compañero,
  descartado en v3).
- **Continuidad**: `same_team_prev_season` (¿sigue en su equipo?) y
  `events_with_team` (racha de eventos con el equipo actual).

## 2. Bug destapado por la revisión adversarial: sauber→audi

El revisor verificó el código nuevo (shrinkage alineado con la EWM, ninguna
fuga de `pace_implied_pos` sin retardar, continuidad correcta) pero encontró
que `TEAM_REBRANDS` no cruzaba **sauber→audi (2026)**: Hülkenberg y Bortoleto
figuraban como recién llegados a su equipo y TODOS los priors de equipo de
Audi (fiabilidad, forma, ritmo por circuito) se reseteaban a NaN — en pleno
holdout y justo la etiqueta que la variante de continuidad necesita. Arreglado
(cadena Hinwil completa: alfa→audi, sauber→audi; Cadillac sigue siendo equipo
genuinamente nuevo) y **toda la ablación se repitió con datos limpios**.

## 3. Ablación (scripts/16, tras el fix; base v9, params + recencia oficiales)

| variante | RACE dev | RACE holdout | QUALI dev | QUALI holdout |
|---|---|---|---|---|
| oficial v4 | **0.7318** | **0.6650** | 0.7152 | 0.7718 |
| clip ±5 | 0.7314 | 0.6625 | 0.7165 | 0.7744 |
| shrinkage | 0.7286 | 0.6649 | 0.7132 | 0.7702 |
| clip+shrink | 0.7302 | 0.6595 | 0.7141 | 0.7688 |
| ritmo vs compañero | 0.7263 | 0.6606 | — | — |
| **forma por ritmo** | 0.7272 | 0.6620 | **0.7167** | 0.7720 |
| continuidad equipo | 0.7273 | 0.6658 | 0.7167 | 0.7714 |

- **Carrera: se mantiene V4.** Ninguna variante mejora dev. Lectura honesta:
  los priors relativos de v9 ya dejan que LightGBM decida cuánto fiarse de
  cada señal, y la robustez extra solo resta información. La parrilla +
  `form_race_pace` ya cubren el eje ritmo en carrera.
- **Quali: ADOPTADA la forma por ritmo** (`form_pace_pos`,
  `QUALI_FEATURES_V5`): dev +0.0015, holdout +0.0002. Modesta pero pasa la
  regla en ambos segmentos, y es exactamente la idea del usuario: en quali no
  hay parrilla que resuma el coche/piloto, y la forma por resultado castiga la
  mala suerte que el ritmo no tiene.
- Outliers y continuidad: no entran como features, pero la continuidad quedó
  bien medida SOLO gracias al fix de Audi — y el fix en sí corrige los datos
  de 2026 del modelo oficial (los priors de Audi ya no son NaN).

## 4. Números oficiales v10

Backtest walk-forward (76 eventos 2023-26): **quali ρ=0.741** (nuevo récord),
carrera ρ=0.703. Simulador de carrera: ll_mean dev 0.2486 / holdout 0.2671
(el fix de Audi movió una pizca la medición del holdout respecto a v9 — el
número anterior estaba medido sobre datos con el bug). Calibración del
simulador de quali estable (Brier pole 0.037).

Campeonato re-simulado: **Antonelli 75%**, Russell 19%, Hamilton 4%,
Verstappen 2%; constructores Mercedes 99%. El salto de Antonelli (58%→75%) es
la idea del ritmo en acción: su forma por resultado dice 16º-3º-15º, pero su
forma por ritmo dice "el más rápido en pista", y la quali ahora lo ve — en Spa
su parrilla prevista pasa de P6 a **P2** y su P(victoria) de 1.4% a 7%.

En Spa el modelo queda: Verstappen 43% (pole prevista — ahora sostenida por su
ritmo de carrera reciente, no por el prior de era), Piastri 12%, Leclerc 10%,
Antonelli 7%, Russell 5%. La discrepancia con el mercado (Antonelli favorito
~40%) persiste pero se ha movido en su dirección; lo que queda es opinión
medida, no bug.

## 5. Conclusión

De las tres ideas, entró la del ritmo (en quali), la de outliers resultó ya
cubierta por la formulación relativa de v9, y la de continuidad de equipo no
aportó como feature pero destapó (vía revisión) un bug real de identidad de
equipo en 2026. El patrón del proyecto se mantiene: las mejoras vienen de
formular bien la información (ritmo ≠ resultado, sede ≠ nivel, era ≠ era) y de
la higiene de datos, no de añadir complejidad.
