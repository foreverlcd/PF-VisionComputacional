# Módulo 4 — Patrón, textura y repetición

Código: `src/tp03/texture_check.py`. Notebook: `notebooks/05_modulo4_textura.ipynb`.

## Contexto: qué significa "patrón" en este dataset

Las chompas del dataset son de **tejido liso de un solo color**, no tienen un
motivo decorativo tipo jacquard (la Figura 5 del PDF de TP03 es solo un
ejemplo genérico ilustrativo). Por lo tanto "patrón repetitivo" acá significa
**la regularidad de la trama del punto/malla en sí** (uniformidad del tejido),
no un diseño de color. Esto se decidió explícitamente al leer las fotos de
muestra, antes de implementar el módulo.

## Por qué este módulo se reescribió completo respecto a TP02

El propio enunciado de TP02 para su Módulo 4 pedía 6 pasos: selección de
regiones de textura, realce, descriptores (LBP/HOG/Gabor/orientación),
periodicidad, simetría/alineamiento, y visualización comparativa
regular-vs-irregular. El TP02 entregado solo calculaba descriptores genéricos
sobre las regiones funcionales completas — sin selección de zonas, sin paso
de realce, sin HOG, sin comparación visual. TP03 lo implementa completo, con
un enfoque híbrido **parches + bandas**:

## 1. Selección de regiones

- **Grilla de parches** (`generate_patch_grid`, `patch_size=96`,
  `min_coverage=0.85`): recorre cada región funcional (cuerpo, manga_izq,
  manga_der) en parches cuadrados, descartando los que caen sobre la banda de
  costura/borde externo (`exclude_band`, calculado con
  `functional_seam_band`/`contour_band` de `tp02_reuse.py`) — para no
  confundir el borde cosido con un defecto real de malla.
- **Bandas horizontales** (`generate_horizontal_bands`, `n_bands=8`): secciones
  apiladas verticalmente por región, para medir periodicidad fila-a-fila y
  alineamiento entre bandas consecutivas (cosa que un parche aislado no puede
  medir).

Total de parches generados sobre las 107 imágenes:
**28 513** (`results/modulo4/indices_textura_parches.csv`), y
**2 037** bandas (`indices_textura_bandas.csv`).

## 2. Realce de textura

`enhance_texture(gray)`: CLAHE + paso-alto/unsharp masking, aplicado antes de
extraer descriptores tanto en parches como en bandas — este paso no existía
en el TP02 original.

## 3. Descriptores por parche (`patch_descriptors`)

LBP (entropía + uniformidad), **HOG** (`hog_energy`, `hog_var` — nuevo, no
estaba en TP02), Gabor multi-orientación (`gabor_mean`, `gabor_anisotropia`),
y orientación dominante vía Sobel (`orientacion_dominante_grados`,
`orientacion_concentracion`).

## 4. Periodicidad y 5. Alineamiento entre bandas

Por banda: autocorrelación 1D (`autocorrelation_periodicity`, heredada de
TP02 pero aplicada ahora a nivel de banda, no solo al perfil global de la
región) da `periodicidad_lag_px`/`periodicidad_score`. `band_alignment()`
compara cada banda con la siguiente vía correlación cruzada
(`alineamiento_shift_px`/`alineamiento_score`) — detecta desalineamiento de
filas de tejido entre secciones consecutivas, métrica nueva de TP03.

`indices_textura_macro.csv` conserva además, a nivel de región completa, la
simetría izquierda-derecha (`simetria_ssim_lr`, heredada de TP02).

## 6. Índice compuesto de irregularidad (proxy, no ground truth)

No hay etiquetado humano de "malla regular/irregular". `fit_patch_normalizer`
+ `fit_anomaly_threshold` (percentil 90, **ajustado solo sobre `train`** —
mismo protocolo anti-fuga que usa TP02) calculan un z-score compuesto
(`patch_anomaly_score`) sobre las features de LBP/HOG/Gabor/orientación; un
parche se marca `es_irregular=True` si su score supera el umbral. Se deja
explícito en el notebook y en el código que esto es un **proxy heurístico**,
no una anomalía verificada por un humano.

### Validación cuantitativa del proxy contra defectos reales

`separacion_por_descriptor.csv` compara, por descriptor, la media entre
parches que sí solapan una anotación real de defecto YOLO
(`contiene_defecto_anotado`, vía `max_overlap_defecto`) y los que no, con el
tamaño de efecto (Cohen's d) respecto a la desviación estándar de train:

| Descriptor | d (vs. train std) |
|---|---|
| `lbp_entropy` | **0.62** |
| `orientacion_concentracion` | −0.69 |
| `hog_var` | −0.68 |
| `lbp_uniformity` | −0.60 |
| `gabor_anisotropia` / `gabor_mean` | ≈0.08 (poco informativos) |

Los parches con un defecto real anotado tienen, en promedio, mayor entropía
LBP y menor uniformidad/concentración de orientación que los parches sanos —
en la dirección esperada. Esto es evidencia de que el proxy heurístico está
capturando algo real (textura desordenada por el defecto), no ruido, aunque
no sea un ground truth humano de "regularidad del tejido" en sentido
estricto (un defecto local no es lo mismo que "toda la región es
irregular").

## Resultado por región (`irregularidad_por_region.csv`)

| Región | N parches | % irregular | anomaly score medio |
|---|---|---|---|
| cuerpo | 17 125 | 3.8% | 0.65 |
| manga_derecha | 6 249 | 15.2% | 0.78 |
| manga_izquierda | 5 139 | **24.6%** | 0.82 |

**manga_izquierda > manga_derecha > cuerpo**, tanto en % de parches
irregulares como en score medio. Este mismo orden aparece de forma
independiente en el análisis de falsos negativos de YOLO (Módulo 1) — ver
[06_analisis_errores.md](06_analisis_errores.md), es el hallazgo de
validación cruzada más fuerte de todo el proyecto.

## 7. Visualización comparativa

`visualize_regular_vs_irregular()` genera un panel por imagen mostrando
parches marcados irregulares junto a ejemplos regulares de la misma prenda,
con su score (`results/modulo4/muestra_regular_vs_irregular.png`).
`periodicidad_alineamiento_histogramas.png` y `simetria_ssim_histograma.png`
muestran las distribuciones agregadas.
