# Arquitectura y reuso de TP02

## Por qué existe `tp02_reuse.py`

El TP02 ya resolvió, en un notebook, el problema más difícil de este dataset:
segmentar la prenda contra un fondo verde chroma-key real (con sombras,
reflejos y brillos de tela variables) y partir la máscara en regiones
funcionales (cuerpo, manga izquierda, manga derecha). Reimplementar esto para
TP03 hubiera sido trabajo duplicado y una fuente nueva de bugs. En cambio,
`src/tp03/tp02_reuse.py` **porta literalmente** esas funciones desde
`Trabajo Parcial 02/notebook/trabajo_parcial_02.ipynb` a un módulo Python
importable, y `tests/test_tp02_reuse_parity.py` verifica con IoU ≥ 0.98 que el
port no cambió el comportamiento frente a las máscaras que TP02 ya guardó en
`Trabajo Parcial 02/mascaras/`.

Todos los módulos de TP03 (2, 3 y 4) parten de `segment_garment()` y
`partition_regions()` de este archivo — no hay una segmentación distinta por
módulo.

## Cascada de segmentación (`segment_garment`)

Intenta, en orden, varios métodos hasta encontrar una máscara que pase los
chequeos de seguridad, porque ningún método único funciona en el 100% de las
fotos:

1. `green_background_mask_basic` + `segment_by_green_hsv_precise` — umbral HSV
   directo sobre el verde de fondo (rápido, funciona en la mayoría de casos).
2. `segment_by_green_hsv_strict` (`green_background_mask_strict`) — mismo
   método pero con piso de saturación más alto (S≥30/45 en vez de S≥10/20),
   agregado en TP03 para casos donde el umbral básico deja un fondo
   parcialmente segmentado como parte de la prenda. Ver
   [07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md).
3. `segment_by_border_lab` — distancia de color en LAB contra el color del
   borde de la imagen (asume que el borde es fondo).
4. `segment_by_clahe_otsu` — CLAHE + Otsu sobre la imagen en gris.
5. `segment_by_grabcut_hybrid` — GrabCut usando el mejor candidato anterior
   como semilla; el método más costoso, usado solo si los anteriores fallan.

Cada candidato se valida con `mask_is_suspicious` / `mask_fails_hard_safety`
(área plausible, no toca demasiado el borde, `mask_quality_score` mínimo) y
`best_safe_candidate` elige el primero que pasa. Si ninguno pasa, la imagen
queda marcada como `segmentacion_sospechosa=True` en los CSVs de salida — los
módulos siguen corriendo sobre ella (para no perder el dato), pero el flag
permite filtrarla o tratarla con cautela en el análisis.

Dentro de cada candidato (salvo GrabCut), `clean_mask_green_style` limpia la
máscara cruda con morfología + selección de componentes conexas. Esa
selección usa `keep_significant_components`/`draw_filled_significant_contours`
(no la más simple "quedarse con la componente más grande"): conserva
cualquier componente secundaria que parezca una manga real (suficientemente
grande, en área absoluta y relativa, y suficientemente cerca del resto de la
prenda ya aceptada), en vez de descartar todo lo que no sea la única
componente más grande — necesario porque el umbral a veces corta la
conexión entre el torso y una manga. Ver
[07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md) sección 8
para el bug real que motivó esto y cómo se calibró.

## Partición en regiones (`partition_regions`)

Divide la máscara de la prenda en `cuerpo`, `manga_izquierda`, `manga_derecha`
usando puntos de corte geométricos (`compute_region_split_lines`) derivados de
la forma del contorno, no de un modelo entrenado — es geometría clásica
(perfil de anchos, detección de "cintura" del torso vs. brazo). `region_at_point`
permite, dado un punto (x, y), saber a qué región funcional pertenece —
se usa en el Módulo 1 (clasificar defectos YOLO por región) y en el análisis de
errores cruzado.

## Mapa de módulos nuevos de TP03

```
src/tp03/
  tp02_reuse.py      # portado de TP02: segmentación, regiones, color base, textura base
  dimensional.py      # Módulo 2 — nuevo: medidas a partir de contorno + keypoints
  color_check.py       # Módulo 3 — nuevo: ficha de referencia + verificación ΔE
  texture_check.py     # Módulo 4 — nuevo: parches + bandas, score de irregularidad
  defects_yolo.py      # Módulo 1 — nuevo: wrapper de inferencia YOLO + selección de config/umbral
  integration.py        # nuevo: corre los 4 módulos por imagen + veredicto global
```

`dimensional.py` reutiliza los keypoints proxy que ya calculaba
`extract_keypoints` en TP02 (extremos de manga, hombros proxy, cuello proxy,
base inferior, laterales proxy) — no se agregaron keypoints nuevos, solo se
combinan geométricamente para producir las 8 medidas que pide el PDF de TP03.

`color_check.py` reutiliza `dominant_colors_lab`/`refine_mask_for_color` de
TP02 para extraer el color; lo nuevo es la ficha de referencia (K-means sobre
los colores dominantes de todo el dataset) y la comparación ΔE CIELAB.

`texture_check.py` reemplaza el enfoque simplificado que tenía el propio TP02
para su "Módulo 4" (calculaba descriptores genéricos sobre la región completa,
sin selección de zonas, sin realce, sin HOG, sin comparación visual
regular-vs-irregular). TP03 lo implementa completo: ver
[04_modulo4_textura.md](04_modulo4_textura.md).

`defects_yolo.py` es solo la interfaz de **inferencia** (carga pesos ya
entrenados y produce detecciones en formato estándar); el entrenamiento en sí
vive en el notebook `02b_modulo1_train_eval_gpu.ipynb`, no en `src/`.

## Tests

55 tests en `tests/`, todos ejecutables sin GPU y sin depender de que el
dataset de Colab esté descargado:

- `test_tp02_reuse_parity.py` (13 tests) — IoU ≥ 0.98 del port contra TP02.
- `test_dimensional.py`, `test_color_check.py`, `test_texture_check.py` —
  sanity checks de cada módulo nuevo (rangos válidos, invariantes geométricos,
  simetría LR aproximada, formato HEX válido, anti-fuga de fondo verde, etc.).
- `test_defects_yolo.py` — selección de pesos/umbral por configuración
  (sin necesitar `ultralytics` instalado ni pesos reales: usa CSVs sintéticos
  en `tmp_path`).
- `test_integration_schema.py` — columnas y tipos esperados en la salida
  estructurada, consistencia `resultado_global` vs. resultados por módulo.

`tests/conftest.py` agrega `src/` al `sys.path` — no hace falta instalar el
paquete `tp03`, `pytest` desde la raíz de `Trabajo Parcial 03/` ya lo
encuentra.
