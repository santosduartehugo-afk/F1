# Ablación v3 — "todas las variables que mejoren diferencialmente"

**Fecha:** 2026-07-16 · Regla pre-fijada: un grupo de features entra al modelo
oficial solo si mejora en dev (test 2023-24) Y no degrada el holdout (2025).
Referencia: modelo oficial v2 de carrera (delta-vs-parrilla + RACE_FEATURES_V2).
Todas las features nuevas pasaron revisión adversarial con reconstrucción manual
(6/7 limpio; 1 defecto menor corregido, ver §3).

## 1. Candidatas implementadas y resultado (Δρ pareado vs v2 oficial)

| Grupo | dev | holdout | Veredicto |
|---|---|---|---|
| A. Long runs FP2 (mediana MAD + pendiente deg) | −0.008 | −0.023 | ❌ fuera |
| B. Habilidad de salida (vuelta 1, retardada) | −0.004 | −0.009 | ❌ fuera |
| C. Velocidad punta de quali (drag/carga) | +0.006 | −0.008 | ❌ fuera |
| D. Boxes del equipo (retardado, banda corregida) | +0.002 | −0.015 | ❌ fuera |
| E. Ritmo vs compañero (retardado) | +0.004 | −0.012 | ❌ fuera |
| F. wet_skill × señal de lluvia | +0.001 | −0.014 | ❌ fuera |
| C+D combinado | −0.001 | −0.018 | ❌ fuera |
| G. **P(≥1 SC/VSC) por circuito** (petición usuario) | +0.007 | −0.011 | ❌ fuera |
| Todos juntos | +0.010 | −0.007 | ❌ fuera |

**Ningún grupo supera la regla → el modelo oficial sigue siendo el v2**
(delta-vs-parrilla). Nota: contra la *parrilla* varios v3 rozan significancia
(v3_all p=0.045 total), pero contra el v2 son ruido — el v2 ya captura esa señal.

## 2. Sobre la probabilidad de safety car (petición explícita)

- La señal de SC **ya está en el modelo oficial** desde v2: `circuit_sc_prior`
  (histórico retardado de fracción de tiempo neutralizado por circuito,
  2022-2025 — la era reglamentaria actual; el dataset no cubre 2021).
- La formulación literal `circuit_sc_rate` = P(≥1 SC|VSC) histórica por circuito
  se implementó y probó (grupo G): dev +0.007 (p=0.06, gana 60%) pero
  holdout −0.011 → no entra. Ambas variantes están muy correlacionadas; la
  intensidad (sc_prior) domina a la ocurrencia (sc_rate).
- La columna `circuit_sc_rate` queda disponible en el master para análisis.
- Matiz honesto: saber que habrá SC no dice *a quién* beneficia (depende del
  timing); por eso su valor predictivo de posición es limitado — su sitio
  natural sería una simulación de carrera (v4 con hazard de DNF).

## 3. Correcciones de esta iteración

- `_pit_transit_by_event`: banda 15-90s → **10-90s** (censuraba pasadas reales
  de 12-15s en Australia/Zandvoort) y comentario corregido (los drive-throughs
  de 17-23s NO son distinguibles por duración; 3 casos en 4 temporadas, diluidos
  por el EWM de equipo).
- Fila fantasma `driver_id='nan'` (São Paulo 2025, dorsal duplicado sin
  identidad en los results crudos): guardarraíl en `build_master`. Master pasa
  de 1840 a 1839 filas.

## 4. Interpretación y estado

Dos iteraciones de features con revisión y ablación disciplinada dejan claro el
mensaje: **con información pre-carrera de este dataset, el techo del ranking de
carrera está en ρ≈0.68-0.69, apenas +0.02 sobre la parrilla**. La varianza
restante es intra-carrera (timing de SC, incidentes, estrategia) — no está en
los datos previos a la salida. El resultado negativo de los long runs de FP2 es
información valiosa: esa señal ya llega al modelo por otras vías (quali, forma).

Modelos oficiales (04_train_baseline.py): quali regresor v1 (ρ=0.699, pole 40%),
carrera delta-vs-parrilla v2 (ρ=0.684, mediana 0.722, ganador 52%).

Caminos con recorrido real para una v4 (si apetece seguir):
1. **Simulación Monte Carlo de carrera**: hazard de DNF + prior de SC + racecraft
   → distribución de posiciones (ahí sí rinde circuit_sc_rate).
2. **Modelo de podio dedicado** (el ranker ya mostró +7pp en pole/cabeza).
3. **Ampliar histórico a 2018-2021** para priors de circuito más profundos
   (la petición de "5 años" de SC: bajar solo las carreras añade ~100 sesiones).
