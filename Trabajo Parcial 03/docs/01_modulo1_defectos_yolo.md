# Módulo 1 — Detección de defectos (YOLOv8)

Código: `src/tp03/defects_yolo.py` (solo inferencia). Entrenamiento:
`notebooks/02b_modulo1_train_eval_gpu.ipynb`. Dataset: `02a_modulo1_dataset_prep_local.ipynb`.

## Dataset

Anotado en Roboflow, exportado en formato YOLOv8, 2 clases: `huecos`,
`puntoscorridos`. 107 imágenes, split 86 train / 11 valid / 10 test, 2618
anotaciones en total (`results/modulo1/resumen_dataset_yolo.csv`,
`balance_clases.csv`/`.png`). Es un dataset pequeño — se documenta
explícitamente como limitación en el análisis de errores (métricas ruidosas
esperables, sobre todo por clase e imagen individual).

## Por qué GPU local y no solo Colab

El proyecto se decidió inicialmente para entrenar en Colab asumiendo que la
máquina local no tenía GPU. Eso era incorrecto: la máquina (CachyOS Linux)
**sí tiene GPU NVIDIA con CUDA funcional**, confirmado corriendo una prueba de
matmul en `torch.cuda` antes de comprometerse al entrenamiento completo.
`02b_modulo1_train_eval_gpu.ipynb` es ahora el notebook principal;
`02c_modulo1_colab_train_eval_alternativa.ipynb` se conserva como alternativa
documentada (útil si alguien reproduce este trabajo sin GPU local), pero no
forma parte del flujo normal.

`requirements.txt` instala `torch`/`torchvision`/`ultralytics` sin índice
especial — en este equipo eso trae el build con CUDA vía las wheels
`nvidia-*`. En un equipo sin GPU, habría que instalar la variante CPU-only
desde `https://download.pytorch.org/whl/cpu` en su lugar (comentado en el
propio `requirements.txt`).

## Configuraciones comparadas

Comparación principal exigida por el PDF: **YOLOv8n vs. YOLOv8s**, mismo
`imgsz=640`, mismas 150 épocas configuradas, `patience=30` (early stopping),
seed=42 para reproducibilidad. Resultados (`results/modulo1/comparacion_configuraciones.csv`):

| Config | Modelo | Precision | Recall | F1 | mAP50 | mAP50-95 | Tiempo entrenamiento | Inferencia/imagen |
|---|---|---|---|---|---|---|---|---|
| A | yolov8n | 0.397 | 0.314 | 0.351 | 0.272 | 0.079 | 5.0 min | 11.5 ms |
| B | yolov8s | **0.589** | **0.377** | **0.460** | **0.383** | 0.127 | 7.4 min | 31.2 ms |

Por clase:

| Config | Precision huecos | Precision puntoscorridos | Recall huecos | Recall puntoscorridos |
|---|---|---|---|---|
| A | 0.324 | 0.471 | 0.243 | 0.385 |
| B | 0.453 | **0.726** | 0.314 | 0.441 |

**Config B (YOLOv8s) gana en todas las métricas**, no solo en la elegida.
`find_trained_weights()` en `defects_yolo.py` lee este CSV y selecciona
automáticamente los pesos de la configuración con mayor **Recall** (la
métrica que el PDF prioriza para este módulo: no detectar un defecto real es
peor que una falsa alarma en control de calidad) — con fallback a un orden
fijo de candidatos si el CSV todavía no existe.

`huecos` es sistemáticamente más difícil que `puntoscorridos` en ambas
configuraciones (menor precisión y menor recall) — ver
[06_analisis_errores.md](06_analisis_errores.md) para la hipótesis de por qué.

## Umbral de confianza

`02b_modulo1_train_eval_gpu.ipynb` corre `model.val(conf=...)` barriendo el
umbral de confianza sobre el modelo ganador y guarda
`results/modulo1/barrido_umbral_confianza.csv`/`.png`. El máximo F1 (0.464)
se da en **conf=0.20** (precision=0.527, recall=0.415) — más permisivo que el
`conf=0.25` por defecto de Ultralytics. `find_best_conf_threshold()` en
`defects_yolo.py` lee este CSV y elige automáticamente el umbral de mejor F1,
con `default=0.25` si el barrido todavía no existe.

## Falsos positivos / falsos negativos

`results/modulo1/fp_fn_por_clase.csv` (sobre el set de test, 10 imágenes):

| Clase | FP | FN |
|---|---|---|
| huecos | 74 | 91 |
| puntoscorridos | 21 | 41 |

`huecos` concentra tanto más FP como más FN — consistente con que su
precisión y recall son peores en ambas configuraciones. El detalle por
imagen está en `falsos_positivos_negativos_por_imagen.csv`; las galerías
visuales en `ejemplos_fp_fn.png` (casos difíciles) y `ejemplos_aciertos.png`
(casos correctos) — ambos seleccionados por **distintos** ejemplos (ver nota
en [07_decisiones_y_correcciones.md](07_decisiones_y_correcciones.md) sobre
el bug de duplicación que tenían antes).

Por región del cuerpo (recalculado en `07_analisis_errores.ipynb` corriendo
el detector sobre el test set y clasificando cada detección/anotación con
`region_at_point`): la tasa de falsos negativos sube en las mangas respecto
al cuerpo — ver [06_analisis_errores.md](06_analisis_errores.md) para los
números y por qué esto es consistente con un hallazgo independiente del
Módulo 4.

## Interfaz de inferencia (`defects_yolo.py`)

```python
weights = dy.find_trained_weights(tp03_root)      # None si no hay nada entrenado
conf = dy.find_best_conf_threshold(tp03_root)       # 0.20 en este proyecto
detector = dy.DefectDetector(weights, conf_threshold=conf)
detections = detector.predict(img_bgr)              # lista de dicts: clase, confianza, bbox_x1..y2
summary = dy.summarize_detections(detections)        # conteos por clase + total
```

Si `find_trained_weights` devuelve `None` (por ejemplo, en un checkout limpio
antes de entrenar), `integration.py` usa `dy.no_model_summary()` en vez de
fallar — todos los conteos quedan en `None` y el resultado de ese módulo se
marca `SIN_EVALUAR` en vez de inventar un veredicto.
