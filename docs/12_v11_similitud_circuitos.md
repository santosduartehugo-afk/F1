# v11 — similitud entre circuitos: medida y no adoptada

**Fecha:** 2026-07-17 · Idea del usuario: caracterizar los circuitos y pesar
más el ritmo/resultados en circuitos PARECIDOS al objetivo. Implementada
completa (`src/f1pred/features/similarity.py`), verificada sin fugas por
revisión adversarial exhaustiva, y **no adoptada**: no mejora dev en ninguno
de los dos modelos. Queda documentado por qué — la explicación es la parte
valiosa.

## 1. Implementación

Perfil de cada circuito con nuestros propios datos: velocidad punta mediana de
quali (eje drag), tiempo de vuelta limpio mediano (longitud/velocidad),
reordenación media |parrilla−llegada| y tasa de safety car. Perfil walk-forward
(el evento e solo ve ediciones < e), similitud = kernel gaussiano sobre el
perfil estandarizado (ancho de banda adaptativo), y features `sim_*` = media de
las desviaciones-vs-forma (piloto/equipo) y del ritmo del coche sobre TODOS los
eventos pasados, ponderada por similitud × recencia. El mismo circuito pesa 1:
la feature generaliza el prior de sede.

Revisión adversarial (agente): cero hallazgos. Verificó empíricamente
invarianza por truncado del dataset (cero influencia de eventos futuros),
tests de perturbación (los outcomes del evento e no mueven su propia feature),
recomputación manual exacta de valores, kernel con casos borde y cobertura
(74% global = 2022 sin perfil + primeras ediciones; 98-100% en 2025-26).

## 2. Ablación (scripts/17; base oficial v10)

| variante | RACE dev | RACE holdout | QUALI dev | QUALI holdout |
|---|---|---|---|---|
| oficial | **0.7318** | 0.6650 | **0.7167** | 0.7720 |
| + sim piloto | 0.7269 | 0.6625 | 0.7144 | 0.7675 |
| + sim equipo | 0.7286 | 0.6654 | 0.7141 | 0.7740 |
| + todas | 0.7298 | 0.6660 | 0.7162 | 0.7705 |
| sustituyendo el prior de sede | 0.7145 | 0.6485 | 0.7068 | 0.7716 |

**Mantener oficial en ambos.** La variante que sustituye el prior de sede por
su generalización es claramente peor (−0.017 en carrera): la señal específica
de la sede exacta no es reemplazable por "sedes parecidas".

## 3. Por qué no aporta (la lectura que importa)

La feature de similitud interpola entre dos extremos que el modelo YA tiene:

- Si todos los circuitos pesaran igual → sería la **forma** (EWM reciente de
  desviaciones), que ya está (`form_*`, y desde v10 también por ritmo).
- Si solo pesara el mismo circuito → sería el **prior de sede** relativo y
  decaído de v9, que ya está.

El punto intermedio ("parecidos") no añade información nueva: con ~20 circuitos
y 4 métricas de carácter, lo que la similitud puede transferir entre sedes ya
lo transfiere la forma global, y lo específico de cada sede ya lo captura su
prior. En un dataset de este tamaño, el matiz intermedio no tiene suficiente
señal propia para pagarse. Las columnas `sim_*` quedan en el master como
artefacto de análisis (mismo criterio que el Elo).

## 4. Conclusión

Sexta idea probada de la serie del usuario (meteo… ritmo, outliers, relativos,
continuidad, similitud): tres adoptadas (relativos v9, ritmo v10, más los
fixes de identidad), tres descartadas con medición limpia. La disciplina
dev/holdout sigue siendo lo que separa el proyecto de un ejercicio de
ilusiones: cada "no" está medido, explicado y es reproducible.
