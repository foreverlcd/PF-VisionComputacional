# Módulo 3 — Verificación de color

Código: `src/tp03/color_check.py`. Notebook: `notebooks/04_modulo3_color.ipynb`.

## Extracción de color

Reusa `dominant_colors_lab`/`refine_mask_for_color` de `tp02_reuse.py` — no se
reimplementó la extracción, solo se agregó la capa de comparación/veredicto.
`extract_dominant_colors(img_bgr, mask, n_clusters=3)` da hasta 3 colores
dominantes por imagen en LAB + su HEX.

**Anti-fuga de fondo verde**: `colors_overlap_green_background()` chequea que
ningún color dominante extraído caiga dentro de `GREEN_HSV_RANGE`. El piso de
saturación de ese rango se subió de S≥10 a **S≥30** durante la validación,
porque con S≥10 algunos colores grises/desaturados reales de prendas quedaban
mal clasificados como "fuga de fondo verde" (falsos positivos). Ver
[07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md).

## Ficha de referencia (`build_reference_table`)

No existe una ficha de color oficial del fabricante, así que se construyó una
a partir de los colores dominantes reales del dataset: K-means (`n_models=4`,
`seed=42`) sobre los LAB de todas las imágenes de `train`, sin fuga de datos
train→test. Resultado (`results/modulo3/tabla_referencia.csv`):

| Modelo | HEX | RGB | L (LAB) | n imágenes representativas |
|---|---|---|---|---|
| Modelo_A | #4f5251 | (79, 82, 81) | 88.6 | 47 |
| Modelo_B | #7e7e7e | (126, 126, 126) | 135.1 | 30 |
| Modelo_C | #d2d2d2 | (210, 210, 210) | 215.0 | 6 |
| Modelo_D | #292a2b | (41, 42, 43) | 43.4 | 3 |

Los 4 modelos son básicamente una escala de grises por luminosidad (todos con
`lab_A`/`lab_B` ≈ 128, es decir, prácticamente sin componente de color — el
dataset real es de chompas en tonos neutros). Ver `paleta_referencia.png`.

## Comparación y veredicto

`color_distance_to_model()` calcula ΔE CIELAB (`deltaE_cie76`, heredado de
TP02) entre los colores dominantes de una imagen y un modelo.
`verify_color(dominant_colors, reference_table, threshold=12.0)` busca el
modelo más cercano (`modelo_asignado`, `deltaE_mejor`) y aprueba si
`deltaE_mejor <= threshold`. `verify_against_specific_model()` es la misma
lógica pero contra un modelo específico (se usa en el barrido de umbral, no
en el pipeline de producción).

## Barrido de umbral ΔE (Sección 4-5 del notebook 04)

Para justificar el valor de `threshold` empíricamente (no a ojo) se necesita
un caso positivo (imagen vs. su modelo real) y un caso negativo (imagen vs.
un modelo que no es el suyo) y ver en qué umbral se separan mejor.

**Metodología corregida** (encontrada y arreglada durante la validación —
detalle completo en
[07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md)): el caso
negativo compara cada imagen contra su **segundo modelo más cercano** (el
"casi-error" más difícil posible con solo 4 modelos), no contra el más
lejano. El más lejano daba una prueba trivial (ΔE siempre 52-175, fuera del
rango 0-40 barrido) que no aportaba información real. Con el segundo más
cercano, el ΔE del caso negativo cae en el rango 8.2-53.7 (media 26.2) —
genuinamente comparable al del caso positivo (rango 0.1-14.2, media 4.9), y
la curva de barrido (`barrido_umbral_deltaE.png`) muestra una separación real
entre aprobación y rechazo en vez de una línea plana.

Regla de selección de umbral: maximizar
`tasa_aprobación(caso_positivo) + tasa_rechazo(caso_negativo)` sobre el
barrido de 1 a 40. Resultado: **`umbral_elegido = 9.0`**
(aprobación_positivo=0.91, rechazo_negativo=0.97).

## Umbral empírico conectado al pipeline (corregido)

Originalmente el umbral que el barrido de la Sección 4 justifica
empíricamente (9.0) no llegaba a usarse en el pipeline real: ni
`color_check.verify_color()` (`threshold=12.0` por defecto) ni la llamada a
`integration.process_image()` en `notebooks/06_integracion_pipeline.ipynb`
leían ese valor — quedaba solo impreso en el notebook. Se corrigió con el
mismo patrón que ya usa `defects_yolo.py` para el Módulo 1
(`find_best_conf_threshold()`, que lee el CSV del barrido en vez de
hardcodear un valor):

1. `04_modulo3_color.ipynb` (Sección 4) ahora persiste el barrido completo a
   `results/modulo3/barrido_umbral_deltaE.csv` (umbral, tasa de aprobación
   del caso positivo, tasa de rechazo del caso negativo, y su suma).
2. `color_check.find_best_deltae_threshold(tp03_root, default=12.0)` lee ese
   CSV y devuelve el umbral con mayor suma (9.0 en este dataset); si el
   barrido todavía no se corrió, cae al `default`.
3. `06_integracion_pipeline.ipynb` llama a `cc.find_best_deltae_threshold()`
   y pasa el resultado como `color_threshold` a `integ.process_image()` en
   vez de dejarlo en el default hardcodeado.

**Impacto medido tras la corrección** (107 imágenes, threshold 9.0 en vez de
12.0): `resultado_color` pasó de 104 APROBADO/3 RECHAZADO a **97
APROBADO/10 RECHAZADO** (ahora coincide exactamente con
`resultado_caso_positivo` del barrido, como debía ser). `resultado_global`
pasó de 100 RECHAZADO/5 APROBADO/2 OBSERVADO a **101 RECHAZADO/4
APROBADO/2 OBSERVADO** — solo 1 imagen cruzó de APROBADO a RECHAZADO,
porque las otras 9 que cambiaron de veredicto de color ya estaban
RECHAZADAS por el Módulo 1 de todos modos. Test de regresión:
`tests/test_color_check.py::test_find_best_deltae_threshold_*` (2 tests
nuevos, con CSV sintético en `tmp_path`, mismo patrón que los tests
equivalentes de `defects_yolo.py`).

## Preguntas obligatorias

Respondidas con datos reales en la Sección 8 del notebook 04. El hallazgo más
importante ahí: `gray_world_normalization` (heredada de TP02) desatura
colores de prendas muy saturadas de un solo color, porque interpreta ese
color dominante como si fuera un sesgo de iluminación y lo corrige — una
limitación real del método, no del código de TP03. Ver el notebook (pregunta
8) para el caso documentado.
