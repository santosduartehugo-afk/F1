# v8 — priors de circuito con conciencia de era

**Fecha:** 2026-07-17 · Cierre del hallazgo del benchmark vs mercado (docs/08
§4): los históricos por circuito eran medias expanding sin decaer — mezclaban
eras reglamentarias y hacían al modelo predecir "Verstappen pole en Spa" con la
memoria de un coche que ya no existe. **Veredicto: ADOPTADO en ambos modelos**,
con un extra que confirma la intuición del usuario: en quali, lo que más aporta
es el **ritmo del coche en el circuito** (no solo posiciones), decaído por era.

## 1. Dos arreglos en uno

**a) Clave de sede (`circuit_key`)** — bug destapado de paso: los renombres del
calendario 2026 rompían la clave de circuito basada en el nombre del evento:

- "Barcelona GP" 2026 (= Montmeló) no heredaba la historia del "Spanish GP"
  ≤2025 → corría sin priors de circuito (verificado: cobertura 0% → 95%).
- "Spanish GP" 2026 (= **Madrid**, trazado nuevo) habría heredado la historia
  de Barcelona — contaminación directa. Ahora es sede nueva sin historia.
- "Brazilian GP" 2026 = "São Paulo GP" (Interlagos) → misma clave.

Los priors de trazado (SC, reordenación) se quedan expanding —son propiedades
físicas del circuito, estables entre eras— pero con la clave corregida.

**b) Decaimiento por edición** — los `hist_*` por circuito pasan de media
plana a EWM con semivida en EDICIONES (~años): `_d1` (semivida 1) y `_d2`
(semivida 2). Ejemplo del caso índice: el prior de quali de Verstappen en Spa
para 2026 pasa de 1.75 (media plana de 1,1,1,4) a ~2.6 con d1 — su P4 de 2025
pesa lo que debe. Nueva feature adicional: `hist_team_race_pace_d1`, el delta %
de ritmo de carrera del EQUIPO en esa sede, decaído — "cómo va este coche en
este circuito", que era exactamente lo que faltaba.

## 2. Ablación (scripts/14, config oficial: params docs/07 + recencia docs/08)

| variante | RACE dev | RACE holdout | QUALI dev | QUALI holdout |
|---|---|---|---|---|
| oficial (planos) | 0.7185 | 0.6481 | 0.7071 | 0.7598 |
| d1 | 0.7212 | 0.6526 | 0.7070 | 0.7652 |
| **d2** | **0.7224** | 0.6484 | 0.7065 | 0.7642 |
| **d1 + ritmo equipo** | 0.7198 | 0.6391 | **0.7084** | **0.7709** |

- **Carrera: se adopta d2** (mejor dev, +0.004; holdout +0.000). El ritmo de
  equipo en el circuito NO entra en carrera (degrada holdout −0.009): la
  parrilla ya encapsula el ritmo del finde real, el prior es redundante ahí.
- **Quali: se adopta d1 + ritmo de equipo** (dev +0.001, **holdout +0.011** —
  el mayor salto de holdout del proyecto). Tiene lógica física: en quali no hay
  parrilla que resuma el coche, así que el prior de ritmo del coche en la sede
  aporta información que las posiciones no dan.

Verificación en el simulador (v4 + params + recencia + features v3): ll_mean
dev 0.2519→0.2517, holdout 0.2761→**0.2744**, total 0.2626→0.2617 — mejora
también la calidad probabilística. Adopción limpia por todas las métricas.

Listas oficiales nuevas: `RACE_FEATURES_V3` / `QUALI_FEATURES_V3` en
`build.py`, cableadas en el backtest (04), el predictor (`predict.py`), la
calibración de quali (12) y el campeonato (13).

## 3. Números oficiales v8

Backtest walk-forward (76 eventos 2023-26): **quali ρ=0.736** (mediana 0.774,
la más alta del proyecto), carrera ρ=0.690 (podio 2.03, ganador 56.6%). La
calibración del simulador de quali no se mueve (Brier pole 0.037).

Campeonato re-simulado con los priors nuevos: Russell **72%**, Hamilton 15%,
Verstappen 6%, Norris 3%, Antonelli 1.8%; constructores Mercedes 80%, Ferrari
18%. En Spa (domingo), Verstappen baja de 37% a **31%** de P(victoria) — el
prior de era ya no le regala la pole — acercándose al mercado.

El caso Antonelli merece nota: el modelo lo enfría aún más (0.6% en Spa, 1.8%
título) mientras el mercado lo tiene de favorito en Spa (~40%). No es el bug de
era: es su evidencia real — en Spa 2026 su único historial en la sede es el
P18/P16 de 2025 (finde desastroso de rookie) y llega con forma 16º-3º-15º. El
mercado pondera el relato de sus 5 victorias; el modelo, los datos recientes y
de la sede. La distribución concentrada del campeonato (forma congelada, sin
deriva) seguramente exagera la confianza en Russell (72%) — caveat conocido de
docs/08 §3 — pero la dirección es defendible.

## 4. Conclusión

Tercera mejora real del proyecto (tuning → recencia → priors con era), y las
tres son variaciones del mismo principio: **en un dataset pequeño con cambios
de régimen, gestionar qué pesa cuánto vale más que añadir estructura**. El
benchmark de mercado hizo su trabajo como herramienta de diagnóstico: señaló
exactamente qué feature estaba rota, la arreglamos con veredicto limpio en
dev, holdout y simulador, y la brecha con el mercado se estrechó donde el bug
mandaba (Verstappen/Spa). La divergencia que queda (Antonelli) ya no es un bug
identificable sino una discrepancia de opinión modelo-vs-mercado con evidencia
citable a ambos lados — que es exactamente donde un modelo debe estar. El
domingo arbitra.
