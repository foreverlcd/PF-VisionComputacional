# TP03 — Inspección de calidad en chompas (visión por computadora)

Documentación técnica del código y la validación del Trabajo Parcial 03. Este
documento es el punto de entrada; **no es el informe técnico** (ese lo escribe
otra persona a partir de esta documentación y de los resultados en `results/`).

## Qué es esto

4 módulos de inspección automática sobre el mismo dataset de 107 fotos de
chompas tejidas (fondo verde chroma-key) ya preparado en `Trabajo Parcial 02/`,
más un pipeline de integración y un análisis de errores cruzado:

| Módulo | Qué hace | Código | Doc |
|---|---|---|---|
| 1 — Defectos | Detecta huecos y puntos corridos con YOLOv8 (entrenado localmente en GPU) | `src/tp03/defects_yolo.py` | [docs/01_modulo1_defectos_yolo.md](docs/01_modulo1_defectos_yolo.md) |
| 2 — Dimensional | Mide la prenda (largo, ancho pecho, mangas, puños, cuello, sisa) en píxeles | `src/tp03/dimensional.py` | [docs/02_modulo2_dimensional.md](docs/02_modulo2_dimensional.md) |
| 3 — Color | Verifica el color dominante contra una ficha de referencia (ΔE CIELAB) | `src/tp03/color_check.py` | [docs/03_modulo3_color.md](docs/03_modulo3_color.md) |
| 4 — Textura/patrón | Detecta irregularidades en la trama del tejido (parches + bandas) | `src/tp03/texture_check.py` | [docs/04_modulo4_textura.md](docs/04_modulo4_textura.md) |

Más:
- **Integración** (`src/tp03/integration.py`): corre los 4 módulos por imagen y
  arma un veredicto global. Ver [docs/05_integracion.md](docs/05_integracion.md).
- **Análisis de errores cruzado**: compara hallazgos entre módulos. Ver
  [docs/06_analisis_errores.md](docs/06_analisis_errores.md).
- **Bitácora de decisiones y correcciones**: bugs reales encontrados durante la
  validación, por qué pasaban, y cómo se corrigieron — la parte más importante
  para entender el "por qué" detrás del código actual. Ver
  [docs/07_decisiones_y_correcciones.md](docs/07_decisiones_y_correcciones.md).
- **Arquitectura y reuso de TP02**: qué se portó literalmente del TP02 y qué es
  nuevo de TP03. Ver [docs/00_arquitectura.md](docs/00_arquitectura.md).

## Dependencia con TP02

TP03 **no reimplementa** la segmentación por fondo verde, el particionado en
regiones (cuerpo/manga_izq/manga_der) ni la extracción base de color/textura:
esas funciones se portaron literalmente desde
`Trabajo Parcial 02/notebook/trabajo_parcial_02.ipynb` a
`src/tp03/tp02_reuse.py`, y `tests/test_tp02_reuse_parity.py` verifica que el
port es fiel (IoU ≥ 0.98 contra las máscaras ya guardadas por TP02 en
`Trabajo Parcial 02/mascaras/`). El dataset de imágenes usado por todos los
módulos también vive en `Trabajo Parcial 02/dataset_original/`, no se duplicó.

`Trabajo Parcial 02/` es de solo lectura para este trabajo — nunca se modifica.

## Estructura de carpetas

```
Trabajo Parcial 03/
  src/tp03/           # código fuente (ver docs/00_arquitectura.md)
  tests/               # 55 tests (pytest)
  notebooks/           # notebooks numerados = orden de ejecución (ver abajo)
  results/             # todo output generado: CSVs, PNGs, pesos de modelo
    modulo1/  modulo2/  modulo3/  modulo4/
    integracion/
    analisis_errores/
    _verificacion_setup/
  docs/                # esta documentación
  requirements.txt          # dependencias para todo excepto el notebook 02c
  requirements-colab.txt    # solo para 02c (alternativa Colab, no se usa localmente)
```

## Cómo correr el proyecto

Entorno: Linux (CachyOS), con GPU NVIDIA/CUDA disponible localmente — el
entrenamiento de YOLO corre en local, no en Colab (ver
[docs/01_modulo1_defectos_yolo.md](docs/01_modulo1_defectos_yolo.md) para el
porqué y el notebook alternativo de Colab que igual se dejó documentado).

```bash
cd "Trabajo Parcial 03"
python3 -m venv .venv        # crear el venv fuera de /tmp (tmpfs se queda sin
                              # espacio con los wheels de torch+CUDA)
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q              # 55 tests, no dependen de tener el dataset de Colab
```

### Orden de ejecución de los notebooks

Los notebooks están numerados en el orden en que deben correrse porque cada
uno consume resultados guardados por el anterior:

1. `01_setup_and_reuse_check.ipynb` — valida el port de TP02 (tests de
   paridad) y la mejora de segmentación (ver
   [docs/07_decisiones_y_correcciones.md](docs/07_decisiones_y_correcciones.md)).
2. `02a_modulo1_dataset_prep_local.ipynb` — valida el dataset YOLO (`data.yaml`,
   splits, conteo de clases). No entrena.
3. `02b_modulo1_train_eval_gpu.ipynb` — **entrena** YOLOv8n y YOLOv8s en GPU
   local (150 épocas, patience=30) y evalúa. Es el más lento (~12 min GPU).
   Produce los pesos que usan `integration.py` y el notebook 06.
4. `02c_modulo1_colab_train_eval_alternativa.ipynb` — alternativa documentada
   para reproducir sin GPU local (Google Colab). No se ejecuta como parte del
   flujo normal de este proyecto.
5. `03_modulo2_dimensional.ipynb`, `04_modulo3_color.ipynb`,
   `05_modulo4_textura.ipynb` — independientes entre sí, pueden correr en
   cualquier orden (o en paralelo) después del paso 1.
6. `06_integracion_pipeline.ipynb` — necesita los resultados de 02b, 03, 04, 05
   ya guardados en `results/`.
7. `07_analisis_errores.ipynb` — necesita 06 (y re-corre el detector YOLO sobre
   el set de test para el análisis por región).

Para re-ejecutar cualquiera de forma no interactiva:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace notebooks/<nombre>.ipynb
```

## Estado actual

- Los 4 módulos están implementados, corridos sobre las 107 imágenes, y
  validados (métricas cuantitativas + inspección visual).
- 55/55 tests pasan.
- Pendiente, fuera del alcance de este código: el **informe técnico escrito**
  (lo redacta otra persona, usando `results/` y esta documentación como
  fuente).
