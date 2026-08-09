"""
Integración mínima de TP03 (sección 7 del PDF): corre los 4 módulos sobre
una imagen y produce (a) el bloque de texto estructurado de ejemplo del PDF
y (b) una fila para el CSV consolidado.

Reusa directamente las funciones ya implementadas y probadas de cada
módulo (``dimensional.py``, ``color_check.py``, ``texture_check.py``,
``defects_yolo.py``); este archivo solo orquesta y decide el resultado
global.

Columnas del CSV consolidado (``results/integracion/resultados_finales.csv``)
respecto al ejemplo del PDF: se documentan explícitamente los cambios en
``INTEGRATION_CSV_COLUMNS`` -- en particular, se omiten ``precision``/
``recall`` por fila porque esas son métricas de dataset del detector
(Módulo 1), no valores por imagen; se reportan aparte en
``results/modulo1/comparacion_configuraciones.csv``.
"""

from __future__ import annotations

import numpy as np

from . import color_check as cc
from . import defects_yolo as dy
from . import dimensional as dim
from . import texture_check as tx
from . import tp02_reuse as t

INTEGRATION_CSV_COLUMNS = [
    "imagen", "lado", "split",
    "huecos_detectados", "puntoscorridos_detectados", "defectos_detectados_total", "resultado_defectos",
    "largo_total_px", "ancho_pecho_px", "ancho_manga_px", "ancho_puno_px", "apertura_cuello_px", "sisa_px",
    "segmentacion_sospechosa", "resultado_dimensional",
    "colores_dominantes_hex", "modelo_asignado", "deltaE_mejor", "resultado_color",
    "pct_parches_irregulares", "resultado_patron",
    "resultado_global",
]

TEXTURE_IRREGULAR_OBSERVADO_PCT = 20.0  # % de parches irregulares a partir del cual se marca OBSERVADO


def _decide_defectos(summary):
    if summary["defectos_detectados_total"] is None:
        return "SIN_EVALUAR"
    return "RECHAZADO" if summary["defectos_detectados_total"] > 0 else "APROBADO"


def _decide_dimensional(segmentacion_sospechosa):
    """
    Sin ficha técnica en cm, no hay tolerancia real que comparar (ver
    limitación documentada en el Módulo 2). El único criterio objetivo
    disponible es la calidad de la segmentación de la que parten las
    medidas: reusa ``mask_is_suspicious``/``mask_fails_hard_safety`` de
    TP02, ya validado en el notebook del Módulo 2.
    """
    return "OBSERVADO" if segmentacion_sospechosa else "APROBADO"


def _decide_patron(pct_irregular):
    if pct_irregular != pct_irregular:  # NaN: no se pudieron generar parches
        return "SIN_EVALUAR"
    return "OBSERVADO" if pct_irregular >= TEXTURE_IRREGULAR_OBSERVADO_PCT else "APROBADO"


def decide_global(resultado_defectos, resultado_dimensional, resultado_color, resultado_patron):
    estados = [resultado_defectos, resultado_dimensional, resultado_color, resultado_patron]
    if resultado_defectos == "RECHAZADO" or resultado_color == "RECHAZADO":
        return "RECHAZADO"
    if "SIN_EVALUAR" in estados:
        return "PENDIENTE"
    if "OBSERVADO" in estados:
        return "OBSERVADO"
    return "APROBADO"


def process_image(img_path, id_imagen, split, lado="no_especificado", detector=None,
                   reference_table=None, color_threshold=12.0,
                   texture_stats=None, texture_threshold=None, patch_size=96):
    img = t.imread_bgr(img_path)
    mask, seg_method = t.segment_garment(img)

    # ---- Módulo 1: defectos ----
    if detector is not None:
        detections = detector.predict(img)
        defect_summary = dy.summarize_detections(detections)
    else:
        detections = []
        defect_summary = dy.no_model_summary()
    resultado_defectos = _decide_defectos(defect_summary)

    # ---- Módulo 2: dimensional ----
    out_dim = dim.measure_garment(mask)
    segmentacion_sospechosa = bool(t.mask_is_suspicious(img, mask) or t.mask_fails_hard_safety(img, mask))
    if out_dim is None:
        medidas = {k: np.nan for k in dim.MEASURE_COLUMNS}
    else:
        medidas, _debug = out_dim
    resultado_dimensional = _decide_dimensional(segmentacion_sospechosa)

    # ---- Módulo 3: color ----
    colores, _color_diag = cc.extract_dominant_colors(img, mask)
    verif_color = cc.verify_color(colores, reference_table or [], threshold=color_threshold)

    # ---- Módulo 4: patrón/textura ----
    region_masks = t.partition_regions(mask)
    seam_band = t.functional_seam_band(mask, region_masks)
    patch_rows = tx.compute_patch_table(img, region_masks, exclude_band=seam_band, patch_size=patch_size)
    if patch_rows and texture_stats is not None and texture_threshold is not None:
        scores = [tx.patch_anomaly_score(p, texture_stats) for p in patch_rows]
        scores = [s for s in scores if s == s]
        pct_irregular = float(np.mean([s > texture_threshold for s in scores]) * 100) if scores else np.nan
    else:
        pct_irregular = np.nan
    resultado_patron = _decide_patron(pct_irregular)

    resultado_global = decide_global(resultado_defectos, resultado_dimensional, verif_color["resultado"], resultado_patron)

    row = {
        "imagen": id_imagen, "lado": lado, "split": split,
        "huecos_detectados": defect_summary["huecos_detectados"],
        "puntoscorridos_detectados": defect_summary["puntoscorridos_detectados"],
        "defectos_detectados_total": defect_summary["defectos_detectados_total"],
        "resultado_defectos": resultado_defectos,
        "largo_total_px": medidas.get("largo_total_px"), "ancho_pecho_px": medidas.get("ancho_pecho_px"),
        "ancho_manga_px": medidas.get("ancho_manga_px"), "ancho_puno_px": medidas.get("ancho_puno_px"),
        "apertura_cuello_px": medidas.get("apertura_cuello_px"), "sisa_px": medidas.get("sisa_px"),
        "segmentacion_sospechosa": segmentacion_sospechosa, "resultado_dimensional": resultado_dimensional,
        "colores_dominantes_hex": ";".join(c["hex"] for c in colores) if colores else "",
        "modelo_asignado": verif_color.get("modelo_asignado"), "deltaE_mejor": verif_color.get("deltaE_mejor"),
        "resultado_color": verif_color["resultado"],
        "pct_parches_irregulares": pct_irregular, "resultado_patron": resultado_patron,
        "resultado_global": resultado_global,
    }

    structured_text = format_structured_output(row)
    return row, structured_text


def format_structured_output(row):
    """Bloque de texto estructurado con el formato de ejemplo del PDF (sección 7)."""

    def fmt(v, suffix=""):
        if v is None or v != v:
            return "N/D"
        if isinstance(v, float):
            return f"{v:.1f}{suffix}"
        return f"{v}{suffix}"

    return (
        f"Imagen: {row['imagen']}\n"
        f"Lado: {row['lado']}\n\n"
        f"Modulo 1 - Defectos:\n"
        f"- Huecos detectados: {fmt(row['huecos_detectados'])}\n"
        f"- Puntos corridos detectados: {fmt(row['puntoscorridos_detectados'])}\n"
        f"- Resultado: {row['resultado_defectos']}\n\n"
        f"Modulo 2 - Medidas:\n"
        f"- Largo total estimado: {fmt(row['largo_total_px'], ' px')}\n"
        f"- Ancho de pecho estimado: {fmt(row['ancho_pecho_px'], ' px')}\n"
        f"- Resultado: {row['resultado_dimensional']}\n\n"
        f"Modulo 3 - Color:\n"
        f"- Colores dominantes: {row['colores_dominantes_hex'] or 'N/D'}\n"
        f"- Resultado: {row['resultado_color']}\n\n"
        f"Modulo 4 - Patron/Textura:\n"
        f"- Porcentaje de parches irregulares: {fmt(row['pct_parches_irregulares'], '%')}\n"
        f"- Resultado: {row['resultado_patron']}\n\n"
        f"Resultado global:\n{row['resultado_global']}"
    )
