# Análisis de errores cruzado

Notebook: `notebooks/07_analisis_errores.ipynb`. Resultados en
`results/analisis_errores/`.

Este notebook no implementa un módulo nuevo — cruza los resultados que ya
produjeron los 4 módulos para buscar patrones de error que ningún módulo por
sí solo puede ver, y responde la Sección 8 del PDF (falsos positivos,
negativos, errores por región/condición/tamaño, impacto en un sistema real,
propuestas de mejora).

## Hallazgo principal: falsos negativos de YOLO por región coinciden con irregularidad de textura por región

Dos análisis completamente independientes (métodos distintos, sin compartir
lógica) dan el mismo orden entre las 3 regiones de la prenda:

| Región | FN rate YOLO (Módulo 1, recalculado sobre test) | % parches irregulares (Módulo 4) |
|---|---|---|
| cuerpo | 57.0% | 3.8% |
| manga_derecha | 63.3% | 15.2% |
| **manga_izquierda** | **70.0%** | **24.6%** |

El FN rate de YOLO se recalculó en este notebook corriendo el detector sobre
las 10 imágenes de test y clasificando cada anotación real (ground truth) con
`region_at_point` como acierto o falso negativo según si hubo una detección
que la cubriera (`errores_yolo_por_region.csv`: cuerpo 90 FN / 68 aciertos,
manga_derecha 19 FN / 11 aciertos, manga_izquierda 21 FN / 9 aciertos).

**Interpretación**: las mangas son sistemáticamente más difíciles tanto para
detectar defectos (YOLO) como para medir regularidad de textura (Módulo 4) —
consistente con que las mangas ocupan menos píxeles en la foto, tienen más
variación de perspectiva/pliegues, y quedan más cerca del borde de la
segmentación (más contaminadas por sombra/fondo). Es la evidencia más fuerte
del proyecto de que el problema no es un bug de un módulo en particular, sino
una limitación real de las fotos de mangas en el dataset — una recomendación
concreta y accionable para el informe: mejorar la captura de fotos de mangas
(más resolución, mejor encuadre) tendría impacto en dos módulos a la vez.

## Calidad de segmentación se propaga al Módulo 4 (y no tanto al Módulo 3)

Cruce por imagen (`cruce_por_imagen.csv`, 107 imágenes) entre
`segmentacion_sospechosa` (heredado de `tp02_reuse`, ver
[00_arquitectura.md](00_arquitectura.md)) y los resultados de color/textura:

- **Textura**: el % de parches irregulares promedio es **13.2%** en imágenes
  con segmentación sospechosa vs. **2.6%** en imágenes con segmentación
  confiable — 5x más alto. Es esperable: una máscara que incluye borde de
  fondo o sombra genera parches con textura espuria que el proxy de
  irregularidad marca como anómala. Recomendación directa: filtrar o ponderar
  por `segmentacion_sospechosa` antes de reportar irregularidad de textura en
  un sistema real.
- **Color**: no hay una asociación clara (10/77 RECHAZADO en segmentación
  confiable vs. 0/30 en sospechosa) — el color dominante es más robusto a
  errores de máscara que la textura fina, probablemente porque
  `refine_mask_for_color` ya erosiona agresivamente el borde antes de tomar
  la muestra de color (`erode_mask`, ver `tp02_reuse.py`).

## Cruce color × defectos (por imagen de test)

`cruce_defectos_color.csv` combina, para las 10 imágenes de test, el conteo
de FP/FN de YOLO con el veredicto de color. Solo 1 de las 10 imágenes de test
tiene `resultado_color_m3=RECHAZADO`, así que con esta muestra no hay
suficiente variación para concluir una asociación real entre error de color y
error de defectos — se deja documentado como cruce exploratorio, no como
hallazgo (evitar sobre-interpretar 1 dato de 10).

## Falsos positivos / negativos de YOLO (recordatorio, detalle completo en el Módulo 1)

`huecos` concentra más FP (74) y más FN (91) que `puntoscorridos` (FP 21, FN
41) — ver [01_modulo1_defectos_yolo.md](01_modulo1_defectos_yolo.md) para el
detalle completo por configuración y umbral.

## Impacto en un sistema de inspección real

Con las métricas actuales (Recall máximo 0.377 en la config ganadora), un
sistema real basado en este detector dejaría pasar aproximadamente 6 de cada
10 defectos reales sin detectar — inaceptable para control de calidad
automático sin supervisión humana adicional. La regla de decisión global
compensa esto siendo conservadora (cualquier defecto detectado rechaza la
prenda), lo que produce el efecto contrario: 101/107 imágenes quedan
`RECHAZADO` (ver [05_integracion.md](05_integracion.md)), es decir, muchas
prendas sin defecto real terminarían igual en revisión manual. El cuello de
botella real del pipeline completo es el Módulo 1, no los otros 3.

## Propuestas de mejora (resumen; detalle en el notebook)

1. Más datos de entrenamiento para YOLO, en particular para `huecos` y para
   mangas — el dataset actual (86 imágenes de train) es chico para el tamaño
   de mejora que se necesita.
2. Filtrar o ponderar resultados del Módulo 4 por `segmentacion_sospechosa`.
3. Calibración física real para el Módulo 2 (patrón de referencia visible en
   la foto) en vez de reportar solo en píxeles.
4. ~~Resolver la inconsistencia de umbral del Módulo 3~~ — corregido, ver
   [03_modulo3_color.md](03_modulo3_color.md) y
   [07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md).
5. Mejorar la captura fotográfica específicamente de mangas (mejor encuadre,
   más resolución), motivado directamente por el hallazgo cruzado de arriba.
