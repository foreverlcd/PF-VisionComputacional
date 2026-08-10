# Integración del pipeline

Código: `src/tp03/integration.py`. Notebook: `notebooks/06_integracion_pipeline.ipynb`.

## Qué hace `process_image()`

Por cada imagen: segmenta (`t.segment_garment`), corre los 4 módulos, y arma
(a) una fila para `results/integracion/resultados_finales.csv` y (b) un
bloque de texto con el formato de ejemplo de la sección 7 del PDF
(`format_structured_output`). Reusa directamente las funciones ya probadas de
cada módulo — este archivo solo orquesta y decide el resultado global, no
reimplementa lógica de ningún módulo.

Corrido sobre las 107 imágenes (train+valid+test, notebook 06), toma
~segundos por imagen sin GPU intensiva salvo la inferencia YOLO.

## Regla de decisión por módulo

| Módulo | Función | Regla |
|---|---|---|
| 1 — Defectos | `_decide_defectos` | `SIN_EVALUAR` si no hay detector cargado; si no, `RECHAZADO` si `defectos_detectados_total > 0`, si no `APROBADO` |
| 2 — Dimensional | `_decide_dimensional` | Sin ficha en cm no hay tolerancia real que comparar (limitación documentada en [02_modulo2_dimensional.md](02_modulo2_dimensional.md)); usa como único criterio objetivo la calidad de la segmentación: `OBSERVADO` si `segmentacion_sospechosa`, si no `APROBADO` |
| 3 — Color | `cc.verify_color` | `RECHAZADO` si `deltaE_mejor > threshold` (`threshold` = `cc.find_best_deltae_threshold()`, el umbral empírico del barrido de la Sección 4 del notebook 04, ver [03_modulo3_color.md](03_modulo3_color.md) — no el default de 12.0 de la función), si no `APROBADO` |
| 4 — Patrón | `_decide_patron` | `SIN_EVALUAR` si no se generaron parches; `OBSERVADO` si `pct_parches_irregulares >= 20%` (`TEXTURE_IRREGULAR_OBSERVADO_PCT`), si no `APROBADO` |

## Regla de decisión global (`decide_global`)

```python
if resultado_defectos == "RECHAZADO" or resultado_color == "RECHAZADO":
    return "RECHAZADO"
if "SIN_EVALUAR" in estados:
    return "PENDIENTE"
if "OBSERVADO" in estados:
    return "OBSERVADO"
return "APROBADO"
```

Justificación: un defecto físico real (huecos/puntos corridos) o un color
equivocado son razones de rechazo directo e innegociable en control de
calidad de una prenda — no dependen de que los otros módulos también estén
de acuerdo. La segmentación sospechosa o la textura irregular por sí solas no
ameritan rechazo automático (podrían ser ruido de la foto, no de la prenda),
así que solo degradan a `OBSERVADO`. `SIN_EVALUAR` en cualquier módulo (p.
ej. detector no cargado) da `PENDIENTE` en vez de forzar un veredicto con
información incompleta.

## Resultado sobre las 107 imágenes

| Columna | Distribución |
|---|---|
| `resultado_defectos` | RECHAZADO 100, APROBADO 7 |
| `resultado_dimensional` | APROBADO 77, OBSERVADO 30 |
| `resultado_color` | APROBADO 97, RECHAZADO 10 |
| `resultado_patron` | APROBADO 91, OBSERVADO 14, SIN_EVALUAR 2 |
| **`resultado_global`** | **RECHAZADO 101, APROBADO 4, OBSERVADO 2** |

El resultado global está dominado casi por completo por el Módulo 1: como su
precisión es baja (0.589 en el mejor caso, ver
[01_modulo1_defectos_yolo.md](01_modulo1_defectos_yolo.md)), casi cualquier
imagen dispara al menos un falso positivo de defecto y queda `RECHAZADO`. Esto
es consistente con los números del módulo, no es un bug de la regla de
decisión — pero sí es una limitación real a mencionar en el informe: **con
este detector, el sistema es demasiado estricto en la práctica** (tasa de
rechazo del 94% sobre un dataset donde presumiblemente no todas las prendas
tienen defecto real). Mejorar el Módulo 1 (más datos de entrenamiento, mejor
umbral, o exigir un mínimo de confianza más alto) tendría el mayor impacto en
hacer el veredicto global útil.

## Diferencia respecto al esquema de columnas sugerido por el PDF

`INTEGRATION_CSV_COLUMNS` documenta explícitamente en el docstring del
archivo que se omiten `precision`/`recall` por fila, porque esas son métricas
de dataset del detector (Módulo 1), no valores por imagen — se reportan por
separado en `results/modulo1/comparacion_configuraciones.csv`. El resto de
columnas sigue el esquema sugerido por el PDF.
