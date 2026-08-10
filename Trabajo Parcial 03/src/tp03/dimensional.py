"""
Módulo 2 de TP03: control dimensional.

Calcula las 8 medidas mínimas exigidas por el enunciado (largo total, ancho
de pecho, largo de manga izq/der, ancho de manga, ancho de puño, apertura de
cuello, sisa) en **píxeles**, a partir de la máscara segmentada y la
partición funcional ya portadas en ``tp02_reuse.py``.

No hay patrón de calibración físico visible en las fotos (``PX_PER_CM=None``
en TP02), así que todo queda en píxeles; ver la sección de calibración al
final del archivo para la propuesta de mejora.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import tp02_reuse as t

MEASURE_COLUMNS = [
    "largo_total_px",
    "ancho_pecho_px",
    "largo_manga_izq_px",
    "largo_manga_der_px",
    "ancho_manga_izq_px",
    "ancho_manga_der_px",
    "ancho_manga_px",
    "ancho_puno_izq_px",
    "ancho_puno_der_px",
    "ancho_puno_px",
    "apertura_cuello_px",
    "sisa_izq_px",
    "sisa_der_px",
    "sisa_px",
]


# =====================================================================
# Perfiles fila/columna vectorizados (base de casi todas las medidas)
# =====================================================================
def row_widths(mask):
    """Para cada fila y: ancho (x_max-x_min+1) del área de la máscara en esa fila, 0 si vacía."""
    m = mask > 0
    h, w = m.shape
    any_row = m.any(axis=1)
    first_x = np.where(any_row, m.argmax(axis=1), -1)
    last_x = np.where(any_row, w - 1 - m[:, ::-1].argmax(axis=1), -1)
    widths = np.where(first_x >= 0, last_x - first_x + 1, 0)
    return widths, first_x, last_x


def column_heights(mask):
    """Para cada columna x: alto (y_max-y_min+1) del área de la máscara en esa columna, 0 si vacía."""
    m = mask > 0
    h, w = m.shape
    any_col = m.any(axis=0)
    first_y = np.where(any_col, m.argmax(axis=0), -1)
    last_y = np.where(any_col, h - 1 - m[::-1, :].argmax(axis=0), -1)
    heights = np.where(first_y >= 0, last_y - first_y + 1, 0)
    return heights, first_y, last_y


def top_profile(mask):
    """Para cada columna x: y del punto más alto de la silueta en esa columna, -1 si vacía."""
    m = mask > 0
    any_col = m.any(axis=0)
    top_y = np.where(any_col, m.argmax(axis=0), -1)
    return top_y


# =====================================================================
# Medidas individuales
# =====================================================================
def _euclid(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def chest_width(region_masks):
    widths, first_x, last_x = row_widths(region_masks["cuerpo"])
    nz = widths[widths > 0]
    if len(nz) == 0:
        return np.nan, None
    row_idx = int(np.argmax(widths))
    return float(widths.max()), (row_idx, int(first_x[row_idx]), int(last_x[row_idx]))


def shoulder_collar_peaks(mask, split_info):
    """
    Encuentra los dos puntos de hombro "reales" como los dos picos (mínimos
    locales de y = puntos más altos) del perfil superior de la silueta,
    buscados dentro del rango de columnas del cuerpo (``split_info["left"]``
    a ``["right"]``), uno en la mitad izquierda y otro en la mitad derecha.

    Adaptación necesaria respecto a TP02: ni ``hombro_izq_proxy``/``_der_proxy``
    de ``extract_keypoints`` (colapsan con la punta de manga cuando esta cae
    dentro de la banda superior del 28%) ni la columna de costura
    ``split_info["left"]``/``["right"]`` (esa columna todavía cae sobre la
    manga, no sobre el hombro: en estas fotos el borde superior de la manga
    sigue subiendo en diagonal más allá del punto de costura) sirven como
    proxy de hombro. El pico real está más cerca del centro de la prenda,
    flanqueando el cuello.
    """
    top_y = top_profile(mask)
    left, right = split_info["left"], split_info["right"]
    xs = np.arange(left, right + 1)
    if len(xs) < 5:
        return None, None
    prof = top_y[xs]
    valid = prof >= 0
    if valid.sum() < 5:
        return None, None

    mid = len(xs) // 2
    big = np.iinfo(np.int64).max
    left_prof = np.where(valid[:mid], prof[:mid], big)
    right_prof = np.where(valid[mid:], prof[mid:], big)
    if left_prof.min() == big or right_prof.min() == big:
        return None, None

    li = int(np.argmin(left_prof))
    ri = int(np.argmin(right_prof)) + mid
    hombro_izq = (int(xs[li]), int(prof[li]))
    hombro_der = (int(xs[ri]), int(prof[ri]))
    return hombro_izq, hombro_der


def sleeve_length(shoulder_pt, keypoints, side):
    tip = keypoints.get(f"extremo_manga_{'izq' if side == 'izq' else 'der'}")
    if shoulder_pt is None or tip is None:
        return np.nan
    return _euclid(shoulder_pt, tip)


def sleeve_width_and_cuff(region_masks, keypoints, side, tip_band_frac=0.05):
    manga_mask = region_masks[f"manga_{'izquierda' if side == 'izq' else 'derecha'}"]
    heights, top_y, bot_y = column_heights(manga_mask)
    nz_cols = np.where(heights > 0)[0]
    if len(nz_cols) == 0:
        return {"ancho_manga_px": np.nan, "ancho_puno_px": np.nan, "_debug": None}

    ancho_manga_px = float(np.percentile(heights[nz_cols], 90))

    span = int(nz_cols.max() - nz_cols.min() + 1)
    tip_band = max(3, int(round(tip_band_frac * span)))
    if side == "izq":
        band_cols = nz_cols[nz_cols <= nz_cols.min() + tip_band]
    else:
        band_cols = nz_cols[nz_cols >= nz_cols.max() - tip_band]
    ancho_puno_px = float(np.median(heights[band_cols])) if len(band_cols) else np.nan

    debug = {
        "nz_col_min": int(nz_cols.min()),
        "nz_col_max": int(nz_cols.max()),
        "tip_band_cols": band_cols,
        "heights": heights,
    }
    return {"ancho_manga_px": ancho_manga_px, "ancho_puno_px": ancho_puno_px, "_debug": debug}


def armhole_depth(region_masks, split_info, side, band_frac=0.10):
    """
    'Sisa': profundidad de la unión manga-cuerpo, aproximada como la altura
    (extensión vertical) de la región de manga justo en la banda de columnas
    adyacente a la línea de costura con el cuerpo.
    """
    manga_mask = region_masks[f"manga_{'izquierda' if side == 'izq' else 'derecha'}"]
    heights, _, _ = column_heights(manga_mask)
    x1, y1, x2, y2 = split_info["bbox"]

    if side == "izq":
        seam_x = split_info["left"]
        band_x0 = max(x1, seam_x - max(3, int(round(band_frac * max(1, seam_x - x1)))))
        cols = np.arange(band_x0, seam_x)
    else:
        seam_x = split_info["right"]
        band_x1 = min(x2, seam_x + max(3, int(round(band_frac * max(1, x2 - seam_x)))))
        cols = np.arange(seam_x, band_x1)

    cols = cols[(cols >= 0) & (cols < len(heights))]
    valid = heights[cols]
    valid = valid[valid > 0]
    if len(valid) == 0:
        return np.nan
    return float(np.median(valid))


def neck_opening_width(hombro_izq, hombro_der):
    """
    Aproxima el ancho/apertura del cuello como la distancia horizontal entre
    los dos picos de hombro-collar (``shoulder_collar_peaks``).

    No se intenta detectar un "hueco" real de fondo verde dentro del cuello:
    la máscara de la prenda es sólida (``draw_filled_main_contour`` en TP02
    rellena la silueta), y en la práctica el cuello tejido no siempre genera
    un hundimiento medible en el contorno superior aunque visualmente se vea
    un escote en V marcado (la tela de la vista/cuello sigue siendo parte de
    la prenda). El ancho entre picos es una aproximación razonable y estable
    de qué tan ancho es el escote a la altura de los hombros.
    """
    if hombro_izq is None or hombro_der is None:
        return {"apertura_cuello_px": np.nan, "status": "sin_picos_de_hombro_detectados"}
    width = float(hombro_der[0] - hombro_izq[0])
    if width <= 0:
        return {"apertura_cuello_px": np.nan, "status": "picos_invalidos"}
    y_ref = int(round((hombro_izq[1] + hombro_der[1]) / 2))
    return {
        "apertura_cuello_px": width,
        "status": "ok_ancho_entre_picos_hombro_collar",
        "neck_x1": hombro_izq[0], "neck_x2": hombro_der[0], "neck_y_ref": y_ref,
    }


# =====================================================================
# Orquestador por imagen
# =====================================================================
def measure_garment(mask):
    """Calcula las 8 medidas mínimas (+ variantes izq/der) sobre una máscara ya segmentada."""
    contour = t.get_main_contour(mask)
    if contour is None:
        return None

    keypoints = t.extract_keypoints(mask, contour)
    region_masks = t.partition_regions(mask)
    split_info = t.compute_region_split_lines(mask)
    bbox = t.mask_bbox(mask)
    if bbox is None or split_info is None:
        return None
    x1, y1, x2, y2 = bbox

    largo_total_px = float(y2 - y1)
    ancho_pecho_px, chest_row_debug = chest_width(region_masks)

    hombro_izq_pt, hombro_der_pt = shoulder_collar_peaks(mask, split_info)
    largo_manga_izq_px = sleeve_length(hombro_izq_pt, keypoints, "izq")
    largo_manga_der_px = sleeve_length(hombro_der_pt, keypoints, "der")

    sw_izq = sleeve_width_and_cuff(region_masks, keypoints, "izq")
    sw_der = sleeve_width_and_cuff(region_masks, keypoints, "der")

    sisa_izq_px = armhole_depth(region_masks, split_info, "izq")
    sisa_der_px = armhole_depth(region_masks, split_info, "der")

    neck = neck_opening_width(hombro_izq_pt, hombro_der_pt)

    def avg(a, b):
        vals = [v for v in (a, b) if v == v]  # descarta NaN
        return float(np.mean(vals)) if vals else np.nan

    result = {
        "largo_total_px": largo_total_px,
        "ancho_pecho_px": ancho_pecho_px,
        "largo_manga_izq_px": largo_manga_izq_px,
        "largo_manga_der_px": largo_manga_der_px,
        "ancho_manga_izq_px": sw_izq["ancho_manga_px"],
        "ancho_manga_der_px": sw_der["ancho_manga_px"],
        "ancho_manga_px": avg(sw_izq["ancho_manga_px"], sw_der["ancho_manga_px"]),
        "ancho_puno_izq_px": sw_izq["ancho_puno_px"],
        "ancho_puno_der_px": sw_der["ancho_puno_px"],
        "ancho_puno_px": avg(sw_izq["ancho_puno_px"], sw_der["ancho_puno_px"]),
        "apertura_cuello_px": neck["apertura_cuello_px"],
        "apertura_cuello_status": neck["status"],
        "sisa_izq_px": sisa_izq_px,
        "sisa_der_px": sisa_der_px,
        "sisa_px": avg(sisa_izq_px, sisa_der_px),
    }
    debug = {
        "keypoints": keypoints,
        "region_masks": region_masks,
        "split_info": split_info,
        "bbox": bbox,
        "chest_row": chest_row_debug,
        "neck": neck,
        "sw_izq": sw_izq["_debug"],
        "sw_der": sw_der["_debug"],
        "hombro_izq_pt": hombro_izq_pt,
        "hombro_der_pt": hombro_der_pt,
    }
    return result, debug


def measure_dataset(items, segment_fn=None):
    """
    items: lista de dicts con al menos {"id_imagen", "split", "img_path"}.
    segment_fn: función img_bgr -> (mask, method); por defecto usa t.segment_garment.
    Devuelve una lista de dicts (una fila por imagen) lista para pd.DataFrame.
    """
    segment_fn = segment_fn or t.segment_garment
    rows = []
    for item in items:
        img = t.imread_bgr(item["img_path"])
        mask, method = segment_fn(img)

        # Diagnóstico de calidad de la máscara, reusando los mismos chequeos
        # que TP02 usa internamente en la cascada de segmentación
        # (``mask_is_suspicious``/``mask_fails_hard_safety``). Se guardan
        # explícitamente porque una máscara sospechosa (prenda de color muy
        # parecido al fondo verde, o muy oscura) invalida las medidas aunque
        # measure_garment() no falle -- solo devuelve NaN si no hay contorno,
        # no si el contorno es geométricamente absurdo.
        mask_area_ratio = float(np.mean(mask > 0))
        mask_green_leak = t.mask_green_leak_ratio(img, mask)
        segmentacion_sospechosa = t.mask_is_suspicious(img, mask) or t.mask_fails_hard_safety(img, mask)

        out = measure_garment(mask)
        row = {
            "id_imagen": item["id_imagen"], "split": item["split"], "metodo_segmentacion": method,
            "mask_area_ratio": mask_area_ratio, "mask_green_leak_ratio": mask_green_leak,
            "segmentacion_sospechosa": segmentacion_sospechosa,
        }
        if out is None:
            row["medicion_valida"] = False
            for col in MEASURE_COLUMNS:
                row[col] = np.nan
            row["apertura_cuello_status"] = "sin_contorno"
        else:
            measures, _debug = out
            # Corrección (ver bitácora de decisiones): antes esto quedaba
            # True aunque segmentacion_sospechosa fuera True, contradiciendo
            # el comentario de más arriba -- una máscara sospechosa (p. ej.
            # el fondo verde invertido como "prenda") produce un contorno
            # geométricamente absurdo pero no None, así que measure_garment()
            # no fallaba y las medidas se reportaban como válidas igual.
            row["medicion_valida"] = not segmentacion_sospechosa
            row.update(measures)
        rows.append(row)
    return rows


# =====================================================================
# Visualización
# =====================================================================
def visualize_measurements(img_bgr, mask, measures, debug, out_path: Path):
    vis = img_bgr.copy()
    kps = debug["keypoints"]
    split_info = debug["split_info"]
    x1, y1, x2, y2 = debug["bbox"]
    cnt = t.get_main_contour(mask)
    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (0, 255, 255), 2)

    def pt(name):
        return tuple(int(v) for v in kps[name])

    def draw_point(p, color=(0, 0, 255), r=6, label=None):
        cv2.circle(vis, p, r, color, -1)
        if label:
            cv2.putText(vis, label, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    def draw_line(p1, p2, color, thickness=2, label=None):
        cv2.line(vis, p1, p2, color, thickness)
        if label:
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.putText(vis, label, (mx + 5, my - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # Largo total.
    draw_line((x1 + 10, y1), (x1 + 10, y2), (255, 255, 0), 2, f"largo={measures['largo_total_px']:.0f}px")

    # Ancho de pecho.
    if debug["chest_row"] is not None:
        row_idx, cx1, cx2 = debug["chest_row"]
        draw_line((cx1, row_idx), (cx2, row_idx), (0, 255, 0), 3, f"pecho={measures['ancho_pecho_px']:.0f}px")

    # Largo de mangas (hombro real, sobre costura -> punta de manga).
    hombro_izq_pt = tuple(int(v) for v in debug["hombro_izq_pt"]) if debug.get("hombro_izq_pt") else None
    hombro_der_pt = tuple(int(v) for v in debug["hombro_der_pt"]) if debug.get("hombro_der_pt") else None
    if hombro_izq_pt:
        draw_line(hombro_izq_pt, pt("extremo_manga_izq"), (255, 0, 255), 2,
                   f"MI={measures['largo_manga_izq_px']:.0f}px")
    if hombro_der_pt:
        draw_line(hombro_der_pt, pt("extremo_manga_der"), (255, 0, 255), 2,
                   f"MD={measures['largo_manga_der_px']:.0f}px")

    # Keypoints.
    for name in ["extremo_manga_izq", "extremo_manga_der", "base_inferior", "punto_superior_cuello_proxy"]:
        draw_point(pt(name))
    if hombro_izq_pt:
        draw_point(hombro_izq_pt, color=(0, 200, 255))
    if hombro_der_pt:
        draw_point(hombro_der_pt, color=(0, 200, 255))

    # Apertura de cuello.
    neck = debug["neck"]
    if neck.get("status") == "ok":
        y = neck["neck_y_ref"]
        draw_line((neck["neck_x1"], y), (neck["neck_x2"], y), (0, 165, 255), 3,
                   f"cuello={measures['apertura_cuello_px']:.0f}px")

    # Sisa (banda cerca de la costura, a la altura del hombro).
    left_x, right_x = split_info["left"], split_info["right"]
    hombro_izq_y = hombro_izq_pt[1] if hombro_izq_pt else y1
    hombro_der_y = hombro_der_pt[1] if hombro_der_pt else y1
    cv2.line(vis, (left_x, hombro_izq_y), (left_x, hombro_izq_y + int(measures["sisa_izq_px"] or 0)), (255, 128, 0), 3)
    cv2.line(vis, (right_x, hombro_der_y), (right_x, hombro_der_y + int(measures["sisa_der_px"] or 0)), (255, 128, 0), 3)
    cv2.putText(vis, f"sisa_izq={measures['sisa_izq_px']:.0f}px", (left_x - 90, hombro_izq_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, f"sisa_der={measures['sisa_der_px']:.0f}px", (right_x + 10, hombro_der_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2, cv2.LINE_AA)

    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 1)
    t.imwrite(out_path, vis)
    return vis
