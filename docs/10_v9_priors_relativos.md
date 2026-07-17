# v9 — priors de circuito relativos a la forma ("es un piloto diferente")

**Fecha:** 2026-07-17 · Cierre del caso Antonelli (docs/09 §3). Observación del
usuario: *"mira las carreras iniciales del año pasado y las de este año — es un
piloto diferente"*. Tenía razón, y la formulación correcta de esa idea resultó
ser **la mayor mejora de todo el proyecto**.

## 1. El defecto de formulación

El prior de circuito (incluso decaído por era, v8) guarda la **posición
absoluta**: Antonelli P18 en Spa 2025. Pero esa posición mezcla dos cosas:
cómo se le da la sede y qué nivel tenía *entonces* (un rookie a mitad de
aprendizaje). Al aplicarla a su versión 2026 (líder del mundial, 5 poles), el
modelo lo hundía sin justificación.

**Reformulación**: guardar la **desviación respecto a la propia forma de aquel
momento** — `quali_pos − form_quali_pos` (la forma ya está retardada, así que
no hay leakage). Un P18 con forma de P15 es "+3 en Spa": un dato modesto que
viaja entre temporadas y niveles. Lo mismo a nivel equipo
(`media_del_equipo_en_el_evento − forma_del_equipo_entonces`). Decaído por
edición como en v8. Columnas: `hist_driver_quali_delta_d1`,
`hist_driver_race_delta_d2`, `hist_team_race_delta_d1/_d2`.

## 2. Ablación (scripts/15; base v8, params docs/07, recencia docs/08)

| variante | RACE dev | RACE holdout | QUALI dev | QUALI holdout |
|---|---|---|---|---|
| oficial v8 (absolutos decaídos) | 0.7224 | 0.6484 | 0.7084 | 0.7709 |
| relativo solo piloto | 0.7219 | 0.6485 | 0.7085 | 0.7691 |
| **relativo piloto + equipo** | **0.7318** | **0.6710** | **0.7152** | **0.7720** |

**ADOPTADO en ambos** (`RACE_FEATURES_V4` / `QUALI_FEATURES_V4`). La mejora de
carrera en holdout (+0.023) es la mayor observada en las nueve tandas del
proyecto — el "techo" de ρ≈0.68 que había resistido a features (v3), Elo (v5),
histórico (v5) y meteo (v6) cede ante una reformulación de 15 líneas. La
variante solo-piloto no aporta: la clave está en corregir TAMBIÉN el nivel del
coche de entonces (un P4 del Red Bull dominante de 2023 era "lo esperable"; un
P4 del Red Bull de 2026 sería sobresaliente — el delta lo distingue, la
posición no).

Verificación en el simulador: ll_mean dev 0.2517→**0.2486**, holdout
0.2744→**0.2651**, total 0.2617→0.2559 — la mejora probabilística también es
la mayor registrada.

## 3. Fix de staleness en el campeonato

El caso destapó además un bug de las filas sintéticas de GPs futuros
(`scripts/13`): copiaban el prior de circuito de la fila de la última edición,
que por el shift anti-leakage EXCLUYE esa edición — Antonelli en Spa 2026
salía con prior NaN (sin su P18 de 2025) y Mercedes con ritmo de ≤2024. Ahora
los priors de las filas futuras se **recalculan "a día de hoy"** (todas las
ediciones pasadas, misma matemática EWM que el pipeline). Afecta solo al
producto de proyección, no al backtest (que siempre fue correcto).

## 4. Números oficiales v9

Backtest walk-forward (76 eventos 2023-26): **quali ρ=0.740** y **carrera
ρ=0.705** — ambos récord del proyecto, y la carrera supera 0.70 por primera
vez (venía de 0.680 en v1). Calibración del simulador de quali estable (Brier
pole 0.037).

Campeonato re-simulado (con el fix de staleness): **Antonelli 58%, Russell
38%**, Hamilton 3%, Verstappen 0.6%; constructores Mercedes 99%. El vuelco
respecto a v8 (Antonelli 1.8% → 58%) es la observación del usuario en acción:
TODOS los priors de circuito de Antonelli eran de su año rookie, así que las
posiciones absolutas lo lastraban en las 13 sedes que faltan; el delta relativo
lo libera. Además el modelo pasa a coincidir notablemente con el mercado a
nivel título (Polymarket lo tenía ~58% en junio; Russell +187→~35% tras
Austria) — la divergencia sistemática desaparece.

En Spa el modelo queda: Verstappen 22%, Leclerc 21%, Russell 17% (pole
predicha), Norris 15%... y Antonelli 1.4%. Ya no es el bug (ni la pole regalada
a Verstappen por su era dorada: 37% → 22%): el dato que queda es que el único
Spa de Antonelli fue malo INCLUSO relativo a su forma de rookie (P18 con forma
de ~P11), y su forma reciente es 16º-3º-15º. Un solo dato es mucha varianza,
pero es lo que hay en los datos frente al ~40% del mercado. El domingo arbitra
esta discrepancia, ya limpia de defectos identificables.

## 5. Conclusión

Cuarta mejora real (tuning → recencia → era → **relativos**), la más grande, y
salió de una observación cualitativa del usuario que el benchmark de mercado
había hecho visible. El principio confirmado una vez más, ahora con su mejor
ejemplo: en este problema, la ganancia está en formular bien QUÉ información
lleva cada feature (separar sede de nivel, era de era, reciente de viejo), no
en añadir más. El modelo oficial queda: quali V4 + carrera V4 + params docs/07
+ recencia docs/08 + simulador v4 con σ OOF.
