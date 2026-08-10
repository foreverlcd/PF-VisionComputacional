# Módulo 2 — Control dimensional

Código: `src/tp03/dimensional.py`. Notebook: `notebooks/03_modulo2_dimensional.ipynb`.

## Qué mide y de dónde salen los datos

`measure_garment(mask)` calcula 8 medidas a partir de la máscara segmentada y
de los keypoints proxy que ya calculaba TP02 (`extract_keypoints`,
`compute_region_split_lines`) — no hay un modelo de keypoints nuevo, son
combinaciones geométricas de los puntos existentes:

| Medida | Columna en `mediciones.csv` | De dónde sale |
|---|---|---|
| Largo total | `largo_total_px` | altura de la máscara (base inferior − punto superior cuello proxy) |
| Ancho pecho | `ancho_pecho_px` | `chest_width`, ancho máximo de la región `cuerpo` |
| Largo manga izq/der | `largo_manga_izq_px`, `largo_manga_der_px` | `sleeve_length`, hombro proxy → extremo de manga |
| Ancho manga izq/der | `ancho_manga_izq_px`, `ancho_manga_der_px` (+ promedio `ancho_manga_px`) | `sleeve_width_and_cuff` |
| Ancho puño izq/der | `ancho_puno_izq_px`, `ancho_puno_der_px` (+ promedio `ancho_puno_px`) | `sleeve_width_and_cuff`, banda cerca de la punta de manga (`tip_band_frac=0.05`) |
| Apertura cuello | `apertura_cuello_px` | `neck_opening_width`, distancia entre hombros proxy izq/der |
| Sisa izq/der | `sisa_izq_px`, `sisa_der_px` (+ promedio `sisa_px`) | `armhole_depth`, banda del 10% bajo el hombro (`band_frac=0.10`) |

**Todo en píxeles, no en centímetros** — el proyecto no tiene una calibración
física (p. ej. un patrón A4 de referencia en la foto), decisión explícita
para no inventar una escala. La propuesta de calibración física queda
documentada como mejora futura, no implementada.

## Validez de la medición y `segmentacion_sospechosa`

`measure_dataset()` agrega, por imagen, `metodo_segmentacion`,
`mask_area_ratio`, `mask_green_leak_ratio` y `segmentacion_sospechosa`
(heredado de la cascada de `tp02_reuse.segment_garment`/`mask_is_suspicious`
— ver [00_arquitectura.md](00_arquitectura.md)) más un flag propio
`medicion_valida`. Sobre las 107 imágenes: **77 con segmentación confiable,
30 marcadas `segmentacion_sospechosa=True`**. Las medidas de esas 30 igual se
calculan y se guardan (no se descartan), pero quedan marcadas para que el
análisis de errores y la integración las traten con cautela — no son casos
donde falte dato, son casos donde el dato es menos confiable.

`medicion_valida` es ahora exactamente `not segmentacion_sospechosa` (antes
tenía un bug: quedaba `True` con solo que `measure_garment()` no fallara,
sin mirar si la segmentación de la que partía era sospechosa -- ver
[07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md) sección
9). Auditando el dataset completo por proporciones anatómicamente
imposibles (p. ej. ancho de manga ≥ ancho de pecho) tras corregir esto y el
bug de segmentación relacionado (sección 8 de la misma bitácora): **0
filas** quedan con una medida absurda marcada como válida.

## Cómo se valida sin cm reales (sin ground truth)

No hay una medida física de referencia para comparar. La validación usada es
la **consistencia interna**: la prenda es simétrica por construcción
(manga izquierda ≈ manga derecha), así que el error porcentual entre lados es
un proxy razonable de qué tan estable/confiable es la medición, calculado
solo sobre las 77 imágenes con segmentación confiable
(`results/modulo2/error_simetria_izq_der.csv`):

| Medida | Error % medio | Mediana | Máximo |
|---|---|---|---|
| Largo de manga | 3.7% | 1.7% | 62.4% |
| Sisa | 4.8% | 2.9% | 77.3% |
| **Ancho de puño** | **26.8%** | 20.0% | 74.1% |

Largo de manga y sisa son estables (mediana <3%, aunque ambas tienen algún
caso extremo puntual — ver `tabla_errores_por_imagen.csv`). **Ancho de puño
sigue siendo la medida menos confiable** del módulo (mediana 20.0%, casos
hasta 74%) — la
banda del 5% más cercana a la punta de la manga (`tip_band_frac=0.05`) que
usa `sleeve_width_and_cuff` es sensible a pequeñas variaciones en dónde cae
exactamente el extremo detectado de la manga, y a que la manga esté doblada o
extendida de forma asimétrica en la foto. Esto se documenta explícitamente
como limitación del módulo, no se ocultó ni se intentó "arreglar" ajustando
el umbral hasta que el número se viera bien — ver
`results/modulo2/casos_problematicos.png` y
`results/modulo2/tabla_errores_por_imagen.csv` para los casos concretos.

`apertura_cuello_status` es `ok_ancho_entre_picos_hombro_collar` en el 100%
de las 107 imágenes — es un check de sanidad (que el ancho de cuello se haya
podido calcular con los dos hombros proxy detectados), no una medida de
calidad de la prenda.

## Visualizaciones

`visualize_measurements()` dibuja las líneas y puntos de medición sobre cada
imagen (`results/modulo2/visualizaciones/`,
`results/modulo2/muestra_visualizaciones.png` para la muestra usada en el
notebook). `error_simetria_histogramas.png` muestra la distribución de los 3
errores porcentuales de la tabla de arriba.

## Bugs corregidos durante la validación

- La detección original de hombros (vía keypoints) colapsaba con la punta de
  la manga en algunos casos, dando medidas de largo de manga absurdas. Se
  corrigió en `shoulder_collar_peaks()`.
- La cascada de segmentación compartida (`tp02_reuse.py`) a veces descartaba
  mangas completas al limpiar la máscara, produciendo medidas de ancho de
  manga/sisa sin sentido (manga más ancha que el pecho) sin ninguna alerta.
  Corregido en `keep_significant_components`/`draw_filled_significant_contours`.
- `medicion_valida` no invalidaba las medidas de una segmentación sospechosa
  (ver arriba).

Ver [07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md)
(secciones 4, 8 y 9) para el detalle de cada uno.
