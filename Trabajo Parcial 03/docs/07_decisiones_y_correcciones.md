# Bitácora de decisiones y correcciones

Este documento registra los bugs reales encontrados durante la validación
(no en el diseño inicial), por qué pasaban, y cómo se corrigieron —
información que no es derivable solo leyendo el código actual, y que es la
más útil para que otra persona (o agente) retome el trabajo sin repetir el
mismo camino de investigación. Orden: por tema, no cronológico.

## 1. Máscaras incompletas que no disparaban ningún chequeo de seguridad

**Síntoma**: 7 imágenes con máscara de segmentación visiblemente incompleta
(capturaba solo una banda de la prenda, no toda la silueta) pero
`mask_is_suspicious()` no las marcaba — pasaban silenciosamente como
válidas.

**Causa raíz**: en prendas oscuras/grisáceas con una banda de patrón más
clara, el candidato rápido `green_hsv_fast` a veces solo capturaba esa banda
(un fragmento conexo grande pero incompleto), porque el resto de la tela, muy
desaturada, caía dentro del rango de tono (H) laxo usado para el fondo verde
aunque su saturación real fuera baja. El área resultante quedaba apenas por
encima del piso de 0.02 (p. ej. 0.021) — ninguno de los 3 criterios
originales de TP02 (área muy chica/grande, fuga de verde alta) lo detectaba.

**Fix** (`src/tp03/tp02_reuse.py`):
1. `mask_is_suspicious()` agrega un cuarto criterio: `mask_quality_score(mask) < 0.20`
   (`mask_quality_score` = `area_ratio × (1 + circularidad + 0.35×llenado_de_bbox)`,
   penaliza formas alargadas/incompletas aunque el área absoluta parezca
   plausible). Auditando las 107 imágenes, los casos confirmados
   visualmente como incompletos puntuaron <0.19; el resto del dataset ≥0.257
   — separación clara, no un umbral arbitrario.
2. Se agregó un nuevo candidato a la cascada de segmentación,
   `green_hsv_strict`/`green_background_mask_strict` (piso de saturación
   S≥30/45 en vez de S≥10/20 del método básico), para dar a
   `best_safe_candidate` una alternativa mejor cuando el método rápido falla
   por este motivo específico.

**Resultado verificado** (comparando el escaneo de calidad antes/después,
`results/_verificacion_setup/quality_scan_antes_del_fix.csv` vs.
`..._despues_del_fix.csv`, y re-corriendo los 13 tests de paridad contra
TP02): de las 7 imágenes objetivo, **3 quedaron completamente arregladas**
(la máscara mejoró a calidad ≥0.20 con el candidato strict) y **4 quedaron
correctamente marcadas como sospechosas** (antes pasaban silenciosamente,
ahora al menos se sabe que son dudosas) — **0 regresiones** en las otras 100
imágenes del dataset (verificado con un diff completo de máscara por método
en las 107 imágenes, solo cambiaron las 7 imágenes objetivo).

## 2. Un segundo intento de fix (fuga de verde estricta) se revirtió por causar una regresión

Se probó además endurecer `mask_green_leak_ratio()` (la métrica global de
"cuánto fondo verde quedó adentro de la máscara") con la definición estricta
de verde. Arreglaba un caso puntual (imagen `184205`, quality
0.006→0.306 en aislamiento) pero **rompía** `img_20260423_191913` (una foto
legítimamente de cuadro grande donde la métrica de fuga *laxa* era la que
correctamente detectaba que una máscara del fast-path estaba incompleta; con
la métrica estricta, esa detección dejaba de dispararse y la máscara
incompleta pasaba sin corregirse — IoU cayó a 0.30 contra la máscara ya
guardada por TP02 en el test de paridad).

**Decisión**: se revirtió este cambio específico. Se mantuvo solo el subconjunto
más seguro de la sección 1 (el chequeo de `mask_quality_score` + el nuevo
candidato strict en la cascada), no el cambio a la métrica global de fuga.
Esto es un ejemplo concreto de por qué cada cambio de este tipo se validó
contra el test de paridad completo antes de aceptarlo — un fix que arregla un
caso visible puede romper otro que no se estaba mirando en ese momento.

## 3. Falsos positivos de "fuga de fondo verde" en colores de prenda desaturados (Módulo 3)

**Síntoma**: colores dominantes grises reales de la prenda se marcaban como
posible fuga de fondo verde (`colors_overlap_green_background`).

**Causa**: el rango HSV de fondo verde (`GREEN_HSV_RANGE` en
`color_check.py`) tenía un piso de saturación S≥10, demasiado permisivo — un
gris real de prenda con saturación baja pero no nula caía dentro del rango.

**Fix**: se subió el piso a S≥30 (`GREEN_HSV_RANGE = ((25, 30, 10), (110, 255, 255))`),
calibrado contra la saturación real medida del fondo verde en las fotos
(percentil 5-95 real: S∈[35, 89]) — un piso conservador por debajo de ese
percentil 5 para no perder sensibilidad ante una fuga real, pero por encima
de los grises típicos de prenda.

## 4. Detección de hombros colapsaba con la punta de manga (Módulo 2)

**Síntoma**: en algunas fotos, el largo de manga medido salía absurdamente
corto o el ancho de pecho salía mal, porque el punto de "hombro" detectado en
realidad caía sobre la manga, no sobre el hombro real.

**Causa**: ni `hombro_izq_proxy`/`hombro_der_proxy` de `extract_keypoints`
(colapsan con la punta de manga cuando esta cae dentro de la banda superior
del 28% de la imagen) ni la columna de costura cuerpo/manga
(`split_info["left"]`/`["right"]`, todavía cae sobre la manga en estas fotos,
no sobre el hombro — el borde superior de la manga sigue subiendo en
diagonal más allá del punto de costura) sirven como proxy confiable de
hombro.

**Fix**: `shoulder_collar_peaks()` (`dimensional.py`) busca los hombros como
los dos picos (mínimos locales de altura) del perfil superior de la
silueta, restringido al rango de columnas del cuerpo y buscando uno en cada
mitad — el pico real está más cerca del centro de la prenda, flanqueando el
cuello, no en el extremo donde proxy/costura fallaban.

## 5. Metodología del barrido de umbral ΔE daba una curva trivialmente plana (Módulo 3)

Ver el detalle completo en [03_modulo3_color.md](03_modulo3_color.md),
sección "Barrido de umbral ΔE". Resumen: el caso negativo comparaba contra el
modelo de referencia *más lejano* de los 4 (K-means), lo que por construcción
siempre da ΔE muy alto (52-175) — la curva de rechazo salía plana en 1.0 en
todo el rango barrido (0-40) sin aportar información. Se corrigió usando el
**segundo modelo más cercano** como caso negativo (un "casi-error" realista),
lo que dio una curva genuinamente informativa y permitió justificar el umbral
elegido (9.0) con datos reales en vez de una prueba trivial.

**Corrección relacionada, en un segundo paso**: ese umbral de 9.0 tampoco
estaba conectado al pipeline real (`color_check.verify_color`/`integration.py`
usaban un default hardcodeado de 12.0, nunca leían el resultado del barrido).
Se corrigió agregando `color_check.find_best_deltae_threshold()` (mismo
patrón que `defects_yolo.find_best_conf_threshold()` del Módulo 1) y
persistiendo el barrido a `results/modulo3/barrido_umbral_deltaE.csv` para
que hubiera algo que leer. Ver el detalle e impacto medido (9/107 imágenes
cambiaron de veredicto de color; 1/107 cambió de `resultado_global`) en
[03_modulo3_color.md](03_modulo3_color.md).

## 6. Decisión de infraestructura: GPU local en vez de solo Colab

El plan inicial asumía que la máquina local no tenía GPU y por eso el
entrenamiento de YOLO (Módulo 1) se iba a hacer solo en Google Colab. Esto
era una suposición incorrecta — la máquina (CachyOS Linux) sí tiene GPU
NVIDIA con CUDA funcional. Se confirmó con una prueba de matmul en
`torch.cuda` antes de comprometerse al entrenamiento completo, y se creó
`02b_modulo1_train_eval_gpu.ipynb` como notebook principal (Colab quedó como
`02c_..._alternativa.ipynb`, documentado pero no parte del flujo normal). Ver
[01_modulo1_defectos_yolo.md](01_modulo1_defectos_yolo.md).

Nota operativa: instalar los paquetes de GPU (`torch`/`torchvision`/`ultralytics`
con soporte CUDA) dentro de un venv sobre `/tmp` agotó el espacio del tmpfs
(solo 7.5GB) a mitad de instalación. El venv se recreó en `Trabajo Parcial 03/.venv`
(disco real, no tmpfs) — es la ubicación que documenta el
[README.md](../README.md) principal.

## 7. Bugs de proceso en la generación de notebooks (nota para quien edite notebooks con tooling similar)

- **Duplicación en galería de FP/FN** (`02b_modulo1_train_eval_gpu.ipynb`):
  las listas de ejemplos "difíciles" (FP/FN) y "aciertos" se armaban tomando
  las primeras N imágenes de cada categoría sin excluir duplicados —
  como casi toda imagen de test tenía FP y FN a la vez, "aciertos" terminaba
  mostrando imágenes con más errores que las que sí se mostraban como
  difíciles. Fix: calcular `errores_total = FP + FN` por imagen, elegir las
  peores 3 (distintas) para "difíciles" y las mejores excluyendo esas para
  "aciertos".
- **`NotebookEdit` con `edit_mode="replace"` cambiando el `cell_type` de una
  celda markdown a código** no inicializa correctamente los campos
  requeridos (`outputs`, `execution_count`), y deja el notebook con JSON
  inválido (`nbformat.validate` falla con `'outputs' is a required
  property`). Al cambiar el tipo de una celda, usar `edit_mode="delete"`
  seguido de `edit_mode="insert"` con `cell_type` explícito, no `replace`.
