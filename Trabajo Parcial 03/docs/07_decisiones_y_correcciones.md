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

## 8. `largest_connected_component` descartaba mangas completas cuando el umbral las desconectaba del torso

**Síntoma** (detectado revisando visualmente gráficos ya generados, no solo
números): `casos_problematicos.png` mostraba un caso rotulado
"prenda_muy_oscura_inversion_mascara" con el contorno de medición trazando
casi todo el fondo en vez de la prenda. Auditando `mediciones.csv` en busca
de proporciones anatómicamente imposibles (ancho de manga ≥ ancho de pecho,
o ancho de puño ≥ 60% del ancho de pecho) aparecieron **25 filas** así; 23
ya estaban correctamente marcadas `segmentacion_sospechosa=True`, pero
**2 no** (`img_20260423_192137...`, `img_20260423_193126...`) — es decir,
medidas absurdas reportadas como si fueran válidas, sin ninguna señal de
alerta.

**Causa raíz**, confirmada visualizando la máscara cruda antes de limpiar:
en esas 2 imágenes, el umbral de fondo verde (`green_background_mask_basic`)
corta la conexión entre el torso y **ambas** mangas -- la franja de patrón
del puño, con tono cercano al del fondo, actúa como una "grieta" que separa
la silueta en 3 componentes conexas: torso (grande) + manga izq + manga der
(cada una ~15-16% del área del torso). `clean_mask_green_style` -- usada
por *todos* los candidatos de la cascada salvo GrabCut -- llamaba a
`largest_connected_component`, que se queda **solo** con la componente más
grande, descartando las 2 mangas enteras. El resultado (solo el torso) es
una forma razonable en área y circularidad, así que
`mask_is_suspicious`/`mask_quality_score` no lo detectaban -- a diferencia
del bug de la sección 1 (donde la máscara resultante sí se veía mal
formada), acá la máscara *parcial* se ve perfectamente bien, solo que le
falta 2/3 de la prenda. `partition_regions`, al recibir un torso-solo,
igual lo divide geométricamente en 3 tercios y llama "manga" a fragmentos
del propio torso, produciendo medidas sin sentido (ancho de manga > ancho
de pecho).

**Fix**, en `tp02_reuse.py` (afecta a los 4 módulos por igual, ya que todos
parten de `segment_garment`): se reemplazó
`largest_connected_component`/`draw_filled_main_contour` dentro de
`clean_mask_green_style` por `keep_significant_components`/
`draw_filled_significant_contours`, que conservan cualquier componente
secundaria suficientemente parecida a una manga real, en vez de quedarse
con una sola. El criterio final (ajustado en 3 iteraciones, ver abajo)
requiere que una componente secundaria cumpla **las tres** condiciones:

1. Área ≥ 8% del área de la componente ya aceptada más cercana
   (`merge_frac`) -- separa mangas reales (10-20% medido) de specks de
   ruido de textura/iluminación (<5% medido).
2. Área ≥ 1% del área total de la imagen (`min_abs_frac`) -- evita que el
   criterio relativo se vuelva demasiado laxo cuando la propia componente
   principal ya es anómalamente chica (prenda tan oscura que ni el
   fragmento de patrón captado llega a ser grande).
3. Distancia ≤ 12% de `min(alto, ancho)` (`max_gap_frac`) respecto al
   **conjunto ya aceptado**, no solo a la componente más grande -- el
   chequeo es iterativo (crecimiento de región): a veces el propio torso
   queda partido en 2-3 piezas por la franja de patrón, y una manga real
   puede estar más cerca de la *unión* de esas piezas de torso que de la
   pieza más grande sola.

**Por qué 3 condiciones y no solo la primera** (documentado porque cada
iteración se descartó por una razón concreta, no por gusto):

- Con *solo* el criterio de área relativa (`merge_frac=0.08`), una imagen
  con la componente principal ya muy chica (prenda oscura, solo capturado
  un fragmento de patrón) empezó a sumar manchas de fondo/equipo
  (esquinas de la foto) que por casualidad superaban el 8% de un "principal"
  ya anormalmente pequeño -- visible en `casos_problematicos.png`-style
  antes/después. Se agregó el piso absoluto (`min_abs_frac`).
- Con área relativa + piso absoluto pero **sin** distancia, una imagen con
  fondo/equipo en el borde inferior de la foto (una tira de tela u objeto
  ajeno, área ~2% de la imagen, bien por encima de ambos pisos) se sumó
  igual a la máscara -- el ancho de manga volvió a salir absurdo
  (`img_20260423_191239...`) porque una franja de ruido muy alejada
  verticalmente del torso infla el alto de columna calculado por
  `column_heights`. Se agregó el chequeo de distancia máxima
  (`max_gap_frac=0.12`, calibrado: manga real medida a ~8% de
  `min(alto,ancho)` de distancia de la principal, ruido de fondo medido a
  ~16%).
- Con distancia solo contra la componente *más grande* (no el conjunto
  aceptado), una imagen donde el propio torso queda partido en 2 piezas
  por la franja de patrón (piezas muy cercanas entre sí, se fusionan
  primero) volvió a perder ambas mangas: su distancia a la pieza de torso
  más grande sola medía 14-15% (por encima del umbral), pero su distancia
  a la *unión* de las 2 piezas de torso ya fusionadas medía solo 2.9-5.4%
  (`img_20260423_193110...`). Se cambió a un chequeo iterativo contra el
  conjunto ya aceptado (crecimiento de región), no contra un solo
  componente fijo.

**Validación**: en cada iteración se corrieron los 13 tests de paridad
(IoU≥0.98 contra TP02) y una auditoría completa de las 107 imágenes
comparando máscara/flag `segmentacion_sospechosa` antes y después. Resultado
final: **0 regresiones** (ninguna imagen antes correcta pasó a estar
sospechosa) y **0 filas** con medida anatómicamente absurda sin flag de
alerta en todo el dataset (antes: 2). 6 imágenes que ya no estaban
sospechosas mejoraron de forma visible (recuperaron manga completa o
banda de patrón que antes faltaba), sin ningún caso de deterioro.

## 9. `medicion_valida` no tenía en cuenta `segmentacion_sospechosa`

**Síntoma**: las 25 filas con medidas absurdas de la sección 8 (antes del
fix de segmentación) tenían `medicion_valida=True` en `mediciones.csv` --
el propio docstring de `measure_dataset()` ya advertía que esto podía pasar
("una máscara sospechosa... invalida las medidas aunque `measure_garment()`
no falle"), pero el código nunca lo implementaba: `medicion_valida` se
ponía en `True` con solo que `measure_garment()` devolviera un resultado no
`None`, sin mirar `segmentacion_sospechosa`.

**Fix**: una línea en `dimensional.py::measure_dataset` --
`row["medicion_valida"] = not segmentacion_sospechosa` (antes: siempre
`True` en la rama donde `measure_garment()` no falla). Con el fix de la
sección 8 ya aplicado, esto deja `medicion_valida` como espejo exacto de
`segmentacion_sospechosa` (77 `True` / 30 `False`) y **0** filas con medida
absurda marcadas como válidas.

## 10. `barrido_umbral_confianza.png` (Módulo 1) no es un bug, pero necesitaba explicación

**Síntoma reportado por el usuario**: la curva de Precision/Recall/F1 vs.
umbral de confianza se ve "rara" -- Precision no crece monótonamente al
principio y todo colapsa a 0 a partir de umbral≈0.8.

**Diagnóstico**: el código (`model.val(conf=th)` de Ultralytics en
`02b_modulo1_train_eval_gpu.ipynb`) es correcto; lo raro tiene dos causas
reales, no un bug:

1. El umbral de confianza participa en el NMS (supresión de no-máximos), no
   solo en el filtro final -- subir el umbral puede hacer sobrevivir una
   caja *distinta* tras el NMS, no solo "menos cajas". Un vaivén leve de
   Precision a umbrales bajos es comportamiento real de YOLO.
2. Con solo 10 imágenes de test, el modelo **nunca predice nada con
   confianza ≥0.8** en este dataset -- de ahí en adelante no es que la
   métrica empeore, es que no hay ninguna detección que medir (0/0).

**Fix**: no se cambió el cálculo (sería alterar un resultado real para que
"se vea mejor"). Se agregó, en la misma celda del barrido: conteo de
predicciones totales por umbral (`n_predicciones_totales`, nueva columna en
`barrido_umbral_confianza.csv`), sombreado explícito en el gráfico de la
zona sin detecciones (`ax.axvspan`), y se restringió la búsqueda de
"umbral de mejor F1" a los umbrales donde sí hubo al menos una predicción
(antes, el máximo técnicamente nunca caía en la zona de ceros porque F1=0
ahí, pero la restricción explícita deja la intención clara en el código,
no solo en el resultado numérico).
