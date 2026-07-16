# Mejoras estructurales (v5) — ratings flotantes e histórico ampliado

**Fecha:** 2026-07-16 · Tras agotar las features (v2/v3), estas eran las dos
palancas *no-feature* que quedaban con fundamento. Ambas probadas con la misma
disciplina: ablación pareada contra el modelo oficial, dev (2023-24) y holdout
(2025) por separado, sobre las mismas 67 carreras de test. **Veredicto: ninguna
mejora el modelo.** Es la tercera confirmación independiente del techo estructural.

## 1. Ratings flotantes tipo Elo (piloto / coche / quali)

La idea: sustituir la identidad memorizada (`driver_id`) y las medias móviles de
forma por un rating que flota y se actualiza tras cada carrera (Elo multi-jugador,
K=12), separando piloto de coche. Un novato entra con el rating base (1500), no NaN.

Implementado en `src/f1pred/features/elo.py`, verificado sin leakage (el rating de
un evento es el pre-actualización) y con ranking sensato (a final de 2025:
Verstappen 2044, Russell 1901, Norris 1819...).

| | dev 23-24 | holdout 25 | total |
|---|---|---|---|
| Elo añadido — carrera (Δρ vs oficial) | −0.009 | −0.004 | **−0.007** |
| Elo añadido — quali | −0.001 | −0.017 | **−0.006** |
| Elo sustituyendo driver_id — carrera | +0.004 | −0.012 | −0.002 |
| Elo sustituyendo driver_id — quali | −0.013 | −0.010 | −0.012 |

**No mejora.** La media móvil de forma que ya teníamos captura lo mismo que el Elo;
este es una formulación más elegante y mejor calibrada conceptualmente, pero no
extrae señal adicional. (Bug encontrado y corregido durante el desarrollo: el
`actual` del update estaba invertido — premiaba perder; se detectó porque Verstappen
salía con rating bajísimo.)

## 2. Histórico ampliado a 2018-2021

Se descargaron quali + carrera de 2018-2021 (161 sesiones) para dar más profundidad
a los priors de circuito y de piloto y más datos de entrenamiento. Comparación
apples-to-apples: mismas 67 carreras de test (2023-2025), solo cambia la profundidad
del histórico detrás.

| | dev 23-24 | holdout 25 | total |
|---|---|---|---|
| Carrera (Δρ ext vs 2022-2025) | −0.001 | −0.018 | **−0.007** |
| Quali | +0.008 | −0.009 | **+0.002** |

**No mejora; en carrera empeora ligeramente.** Causa probable: 2022 fue un cambio
de reglamento mayor (coches de efecto suelo), así que el ritmo de coche/equipo de
2018-2021 es de otra era y contamina el modelo de carrera. Los priors de circuito
(SC, reordenación) sí son robustos entre eras, pero ya sabíamos de la v3 que no
mueven la aguja. El histórico se queda descargado (útil para análisis) pero el
modelo oficial sigue en la ventana de misma era **2022-2025**.

## 3. Correcciones colaterales (sí se conservan)

- `--codes` en el descargador: bajar solo Q+R evita el burst que dispara el límite
  de servidor de Jolpica (429).
- `_drop_blank_driver` en `build_master`: filas con `DriverId` vacío (frecuentes en
  datos 2018-2021) rompían índices/joins; ahora se filtran en origen. Reemplaza el
  parche puntual anterior de la fila fantasma de São Paulo 2025.
- El módulo `elo.py` se mantiene: los ratings son un artefacto de análisis útil
  (interpretabilidad) aunque no entren en el modelo oficial — mismo criterio que
  `circuit_sc_rate`.

## 4. Conclusión

Tres iteraciones (v3 features, v5 Elo, v5 histórico) han atacado el techo del modelo
de carrera desde los tres ángulos posibles —más variables, mejor representación, más
datos— y **ninguno lo mueve de ρ≈0.68**. Esto ya no es una limitación a resolver: es
la medición de una propiedad real del deporte. Lo predecible antes de la carrera está
saturado por la parrilla + la forma; el resto es varianza intra-carrera genuina, que
el simulador Monte Carlo (v4) ya cuantifica de forma calibrada. **El modelo está en
su óptimo práctico para datos pre-carrera.**
