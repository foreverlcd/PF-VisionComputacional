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

## ⚠️ Umbral empírico (9.0) vs. umbral realmente usado en el pipeline (12.0)

**Esto quedó pendiente de corregir, documentado aquí para quien continúe:**
el umbral que el barrido de la Sección 4 justifica empíricamente es 9.0, pero
ni `color_check.verify_color()` (`threshold=12.0` por defecto) ni la llamada
a `integration.process_image()` en `notebooks/06_integracion_pipeline.ipynb`
(no pasa `color_threshold` explícito, así que usa ese default de 12.0) leen
ese valor. Es la misma clase de problema que `defects_yolo.py` ya resuelve
para el Módulo 1 con `find_best_conf_threshold()` (lee el CSV del barrido en
vez de hardcodear un valor) — a `color_check.py` le falta el equivalente
(algo como `find_best_deltae_threshold()` leyendo
`results/modulo3/colores.csv` o un CSV dedicado del barrido).

Impacto medido: con las 107 imágenes, **7 cambian de veredicto** entre
threshold=9.0 y threshold=12.0 (`resultado_color`: 104 APROBADO/3 RECHAZADO
con 12.0, vs. 97 APROBADO/10 RECHAZADO con 9.0 en el barrido). No cambia el
conteo de `resultado_global` de forma visible porque el Módulo 1 (defectos)
ya rechaza 100/107 imágenes independientemente del color, pero si el Módulo 1
mejora en el futuro (más datos, mejor recall), esta inconsistencia sí
empezaría a importar. Queda como pendiente concreto, no se tocó en esta
sesión de documentación para no mezclar un cambio de comportamiento con
trabajo de documentación.

## Preguntas obligatorias

Respondidas con datos reales en la Sección 8 del notebook 04. El hallazgo más
importante ahí: `gray_world_normalization` (heredada de TP02) desatura
colores de prendas muy saturadas de un solo color, porque interpreta ese
color dominante como si fuera un sesgo de iluminación y lo corrige — una
limitación real del método, no del código de TP03. Ver el notebook (pregunta
8) para el caso documentado.
