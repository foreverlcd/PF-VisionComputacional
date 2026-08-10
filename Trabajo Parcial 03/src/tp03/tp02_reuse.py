"""
Funciones portadas desde ``Trabajo Parcial 02/notebook/trabajo_parcial_02.ipynb``.

Este módulo NO reinventa el pipeline de TP02: es una extracción literal de sus
funciones (segmentación por fondo verde, contorno/keypoints, partición
funcional cuerpo/manga_izq/manga_der, color dominante en LAB, textura) a un
paquete Python importable, para poder reusarlas desde los notebooks de TP03
sin copiar código en celdas ni tocar el notebook original.

Adaptaciones deliberadas respecto al notebook original (documentadas, no son
reinvención del algoritmo):

1. Las funciones de visualización (``visualize_*``) reciben un ``out_path``
   explícito en vez de escribir directamente sobre las rutas globales
   ``VIS_DIR/...`` del notebook de TP02 (que no existen fuera de él).
2. ``dominant_colors_lab`` ya no depende de la tabla de referencia simulada
   ``REFERENCE_COLORS_HEX`` de TP02. Devuelve los clusters LAB "crudos"; el
   emparejamiento contra una tabla de referencia se hace aparte con
   ``nearest_reference_color`` / ``lab_reference_table_from_hex``, para que
   ``Trabajo Parcial 03/src/tp03/color_check.py`` pueda inyectar su propia
   ficha técnica real en vez de la simulada.

Todo lo demás (umbrales, kernels, cascada de decisión, fórmulas) es idéntico
al notebook de TP02.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_cie76
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity as ssim

# =====================================================================
# Constantes (idénticas a TP02, FAST_MODE=True)
# =====================================================================
SEED = 42
JPEG_QUALITY = 88
PNG_COMPRESSION = 3

GRABCUT_MAX_DIM = 600
GRABCUT_ITER = 1
USE_GRABCUT_ON_SUSPICIOUS = True

TEXTURE_MAX_DIM = 512
COLOR_MAX_PIXELS = 6000
COLOR_ERODE_FRAC = 0.004
N_COLOR_CLUSTERS = 3
MIN_REGION_PIXELS = 600
MIN_COLOR_PIXELS = 250
SEAM_BAND_FRAC = 0.018

PX_PER_CM = None  # sin calibración física real (ver Módulo 2 de TP03)


# =====================================================================
# 1. IO
# =====================================================================
def imread_bgr(path: Path):
    path = Path(path)
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo leer imagen: {path}")
    return img


def imwrite(path: Path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() if path.suffix else ".png"
    params = []
    if ext in [".jpg", ".jpeg"]:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), int(PNG_COMPRESSION)]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"No se pudo codificar imagen: {path}")
    buf.tofile(str(path))


def sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(text).stem)


# =====================================================================
# 2. Dataset YOLO
# =====================================================================
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dataset_is_ready(dataset_dir: Path, splits=("train", "valid", "test")) -> bool:
    if not (dataset_dir / "data.yaml").exists():
        return False
    for sp in splits:
        if not (dataset_dir / sp / "images").exists():
            return False
        if not (dataset_dir / sp / "labels").exists():
            return False
    return True


def load_class_names(data_yaml_path: Path):
    import yaml

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not names:
        raise ValueError("No se encontraron clases en data.yaml")
    return names, data


def list_images(img_dir: Path):
    """Lista imágenes sin duplicar por extensión y con orden reproducible."""
    if not img_dir.exists():
        return []
    return sorted([
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_SUFFIXES
    ])


def yolo_label_path_for_image(img_path: Path, label_dir: Path):
    return label_dir / f"{img_path.stem}.txt"


def yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h):
    x1 = int(round((xc - bw / 2) * img_w))
    y1 = int(round((yc - bh / 2) * img_h))
    x2 = int(round((xc + bw / 2) * img_w))
    y2 = int(round((yc + bh / 2) * img_h))
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w - 1, x2))
    y2 = max(0, min(img_h - 1, y2))
    if x2 <= x1:
        x2 = min(img_w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h - 1, y1 + 1)
    return x1, y1, x2, y2


def read_yolo_labels(label_path: Path, img_w: int, img_h: int, class_names):
    records = []
    if not label_path.exists():
        return records
    with open(label_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)
            cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"clase_{cls_id}"
            records.append({
                "ann_id_local": i,
                "class_id": cls_id,
                "clase_defecto": cls_name,
                "x_center_norm": xc,
                "y_center_norm": yc,
                "bbox_w_norm": bw,
                "bbox_h_norm": bh,
                "x_center_px": (x1 + x2) / 2,
                "y_center_px": (y1 + y2) / 2,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "bbox_w_px": x2 - x1,
                "bbox_h_px": y2 - y1,
                "area_bbox_px2": (x2 - x1) * (y2 - y1),
            })
    return records


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def draw_yolo_annotations(img_bgr, annotations, class_names):
    vis = img_bgr.copy()
    for ann in annotations:
        x1, y1, x2, y2 = ann["bbox_x1"], ann["bbox_y1"], ann["bbox_x2"], ann["bbox_y2"]
        cls_id = ann["class_id"]
        color = tuple(int(c) for c in np.random.default_rng(cls_id + 123).integers(40, 240, size=3))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = ann["clase_defecto"]
        cv2.putText(vis, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return vis


# =====================================================================
# 3. Utilidades de máscara/contorno
# =====================================================================
def mask_bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_mask_bbox(img, mask, pad=8, background=255):
    bbox = mask_bbox(mask)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    h, w = mask.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    crop[crop_mask == 0] = background
    return crop


def crop_with_padding(img, cx, cy, size=512, pad_value=255):
    h, w = img.shape[:2]
    half = size // 2
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = x1 + size, y1 + size

    src_x1, src_y1 = max(0, x1), max(0, y1)
    src_x2, src_y2 = min(w, x2), min(h, y2)

    if img.ndim == 2:
        out = np.full((size, size), pad_value, dtype=img.dtype)
        out_y1, out_x1 = src_y1 - y1, src_x1 - x1
        out[out_y1:out_y1 + (src_y2 - src_y1), out_x1:out_x1 + (src_x2 - src_x1)] = img[src_y1:src_y2, src_x1:src_x2]
    else:
        out = np.full((size, size, img.shape[2]), pad_value, dtype=img.dtype)
        out_y1, out_x1 = src_y1 - y1, src_x1 - x1
        out[out_y1:out_y1 + (src_y2 - src_y1), out_x1:out_x1 + (src_x2 - src_x1)] = img[src_y1:src_y2, src_x1:src_x2]

    absolute_box = (x1, y1, x2, y2)
    return out, absolute_box


def region_at_point(region_masks, x, y):
    x, y = int(round(x)), int(round(y))
    for name, m in region_masks.items():
        if m is not None and 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x] > 0:
            return name
    return "fuera_prenda"


def fill_holes_binary(mask):
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, flood_inv)


def largest_connected_component(mask):
    mask = (mask > 0).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest_label] = 255
    return out


def keep_significant_components(mask, merge_frac=0.08, min_abs_frac=0.01, max_gap_frac=0.12):
    """
    Como ``largest_connected_component``, pero conserva además cualquier
    otra componente cuya área sea al menos ``merge_frac`` de la componente
    más grande, en vez de descartar todo lo que no sea la única más grande.

    Bug real encontrado en TP03 (ver notebook 01 / bitácora de decisiones):
    en algunas fotos, el umbral de fondo verde corta la conexión entre el
    torso y una o ambas mangas (p. ej. una sombra o una franja del patrón
    con tono cercano al del fondo), y ``largest_connected_component`` se
    quedaba solo con el torso, descartando mangas completas -- sin que
    ningún chequeo de seguridad lo detectara, porque el torso solo ya es
    una forma razonable (área y circularidad normales). Calibrado sobre una
    auditoría de las 107 imágenes del dataset: el ruido real (specks de
    textura/iluminación) queda casi siempre por debajo del 5% del área de
    la componente principal, mientras que una manga separada real ronda o
    supera el 10-20%; ``merge_frac=0.08`` separa ambos casos con margen.

    Dos condiciones adicionales (AND, no OR) para no confundir una manga real
    con ruido de fondo/equipo grande pero irrelevante:

    - ``min_abs_frac``: área mínima respecto al total de la imagen. Cuando
      la propia componente principal ya es anómalamente chica (p. ej. una
      prenda tan oscura que ningún método logra capturar más que un
      fragmento de patrón), el piso relativo a ``merge_frac`` se vuelve
      demasiado laxo en términos absolutos.
    - ``max_gap_frac``: distancia máxima (en píxeles, como fracción de
      ``min(alto, ancho)``) entre la componente candidata y el conjunto ya
      aceptado (no solo la principal -- ver más abajo). Una manga real
      queda separada del torso por un hueco angosto; un objeto de
      fondo/equipo ajeno a la prenda (p. ej. una tira de tela/cable en el
      borde inferior de la foto) puede tener área comparable pero está
      mucho más lejos. ``max_gap_frac=0.12`` separa ambos casos con
      margen, sin exigir que las componentes se toquen (el hueco real
      puede ser sustancial, no un simple defecto de anti-aliasing).

    El chequeo de distancia es **iterativo** (crecimiento de región), no
    solo contra la componente más grande: a veces el torso mismo queda
    partido en 2-3 piezas por la franja de patrón (piezas cercanas entre
    sí, se fusionan primero), y una manga real puede estar más cerca de esa
    unión creciente que de la pieza de torso más grande sola -- medido en
    un caso real: 14-15% de distancia a la pieza más grande sola, pero solo
    2.9-5.4% a la unión de las piezas de torso ya fusionadas. Comparar solo
    contra la pieza más grande hubiera descartado esas mangas de nuevo.

    Estos casos ya quedan marcados por
    ``mask_is_suspicious``/``mask_fails_hard_safety`` de todos modos si la
    componente principal es mala, pero estas condiciones evitan ensuciar de
    forma silenciosa una máscara que de otro modo sería buena (ver el caso
    de ``img_20260423_191239...`` en la bitácora de decisiones).
    """
    mask = (mask > 0).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_idx = int(np.argmax(areas))
    main_area = float(areas[main_idx])
    total_area = float(mask.shape[0] * mask.shape[1])
    max_gap_px = max_gap_frac * min(mask.shape[0], mask.shape[1])

    candidates = [
        i for i, a in enumerate(areas)
        if i != main_idx and a >= merge_frac * main_area and a >= min_abs_frac * total_area
    ]
    kept = {main_idx}
    grown = True
    while grown and candidates:
        grown = False
        kept_mask = np.isin(labels, [1 + i for i in kept]).astype(np.uint8) * 255
        dist_to_kept = cv2.distanceTransform(255 - kept_mask, cv2.DIST_L2, 5)
        still_pending = []
        for i in candidates:
            if dist_to_kept[labels == (1 + i)].min() <= max_gap_px:
                kept.add(i)
                grown = True
            else:
                still_pending.append(i)
        candidates = still_pending

    out = np.zeros_like(mask)
    out[np.isin(labels, [1 + i for i in kept])] = 255
    return out


def get_main_contour(mask):
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def draw_filled_main_contour(mask):
    cnt = get_main_contour(mask)
    out = np.zeros_like(mask)
    if cnt is not None:
        cv2.drawContours(out, [cnt], -1, 255, -1)
    return out


def draw_filled_significant_contours(mask, merge_frac=0.08, min_abs_frac=0.01):
    """Como ``draw_filled_main_contour``, pero rellena todos los contornos
    externos significativos (ver ``keep_significant_components``), no solo
    el más grande -- necesario para no perder mangas ya recuperadas por
    ``keep_significant_components`` antes de este paso. Mismo criterio
    doble (relativo + piso absoluto) que ``keep_significant_components``."""
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if not cnts:
        return out
    areas = [cv2.contourArea(c) for c in cnts]
    main_area = max(areas) if areas else 0.0
    total_area = float(mask.shape[0] * mask.shape[1])
    keep = [
        c for c, a in zip(cnts, areas)
        if main_area > 0 and a >= merge_frac * main_area and a >= min_abs_frac * total_area
    ]
    cv2.drawContours(out, keep, -1, 255, -1)
    return out


def adaptive_kernel_size(h, w, frac=0.012, min_k=9, max_k=21):
    k = int(round(min(h, w) * frac))
    k = max(min_k, min(max_k, k))
    if k % 2 == 0:
        k += 1
    return k


# =====================================================================
# 4. Segmentación por fondo verde (cascada HSV -> LAB -> CLAHE/Otsu -> GrabCut)
# =====================================================================
def green_background_mask_basic(img_bgr):
    """Máscara básica del fondo verde del escenario."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_green_1 = np.array([35, 20, 20], dtype=np.uint8)
    upper_green_1 = np.array([100, 255, 255], dtype=np.uint8)
    lower_green_2 = np.array([25, 10, 10], dtype=np.uint8)
    upper_green_2 = np.array([110, 255, 255], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, lower_green_1, upper_green_1),
                           cv2.inRange(hsv, lower_green_2, upper_green_2))


def clean_mask_green_style(mask, solid=True):
    """Limpieza conservadora: suficiente para silueta, sin comerse mangas delgadas."""
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    k_open = adaptive_kernel_size(h, w, frac=0.008, min_k=5, max_k=15)
    k_close = adaptive_kernel_size(h, w, frac=0.014, min_k=7, max_k=21)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    mask = keep_significant_components(mask)
    if solid:
        mask = draw_filled_significant_contours(mask)
    if np.mean(mask > 0) < 0.008:
        return np.zeros_like(mask)
    return mask


def border_green_ratio(img_bgr):
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    border = max(6, int(round(min(h, w) * 0.04)))
    border_pixels = np.concatenate([
        hsv[:border, :, :].reshape(-1, 3),
        hsv[-border:, :, :].reshape(-1, 3),
        hsv[:, :border, :].reshape(-1, 3),
        hsv[:, -border:, :].reshape(-1, 3),
    ], axis=0)
    hch, sch, vch = border_pixels[:, 0], border_pixels[:, 1], border_pixels[:, 2]
    green = (hch >= 25) & (hch <= 110) & (sch >= 10) & (vch >= 10)
    return float(np.mean(green))


def segment_by_green_hsv_precise(img_bgr):
    bg = green_background_mask_basic(img_bgr)
    fg = cv2.bitwise_not(bg)
    return clean_mask_green_style(fg, solid=True)


def green_background_mask_strict(img_bgr):
    """
    Variante de ``green_background_mask_basic`` con piso de saturación (S)
    más alto: 45/30 en vez de 20/10.

    Agregada en TP03 tras auditar las 107 imágenes del dataset: en prendas
    oscuras o grisáceas, el tono (H) de la tela puede caer "por azar" dentro
    del rango 25-110 usado para el fondo verde aunque la tela tenga poca
    saturación real -- a diferencia del fondo verde real, medido en una
    muestra de este dataset con S en el rango 35-89 (percentil 5-95,
    mediana ~51). Un piso de saturación más alto reduce falsos positivos de
    "fondo" sobre tela oscura sin perder sensibilidad real (ver
    ``notebooks/01_setup_and_reuse_check.ipynb``, sección de mejora de
    segmentación, para el antes/después medido).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_green_1 = np.array([35, 45, 20], dtype=np.uint8)
    upper_green_1 = np.array([100, 255, 255], dtype=np.uint8)
    lower_green_2 = np.array([25, 30, 10], dtype=np.uint8)
    upper_green_2 = np.array([110, 255, 255], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, lower_green_1, upper_green_1),
                           cv2.inRange(hsv, lower_green_2, upper_green_2))


def segment_by_green_hsv_strict(img_bgr):
    bg = green_background_mask_strict(img_bgr)
    fg = cv2.bitwise_not(bg)
    return clean_mask_green_style(fg, solid=True)


def segment_by_border_lab(img_bgr):
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = max(6, int(round(min(h, w) * 0.04)))
    border_pixels = np.concatenate([
        lab[:border, :, :].reshape(-1, 3),
        lab[-border:, :, :].reshape(-1, 3),
        lab[:, :border, :].reshape(-1, 3),
        lab[:, -border:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return clean_mask_green_style(mask, solid=True)


def clahe_gray(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def segment_by_clahe_otsu(img_bgr):
    clahe = clahe_gray(img_bgr)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = max(6, int(round(min(th.shape[:2]) * 0.04)))
    border_pixels = np.concatenate([th[:border, :].ravel(), th[-border:, :].ravel(), th[:, :border].ravel(), th[:, -border:].ravel()])
    if np.mean(border_pixels > 0) > 0.5:
        th = cv2.bitwise_not(th)
    if border_green_ratio(img_bgr) >= 0.15:
        th = cv2.bitwise_and(th, cv2.bitwise_not(green_background_mask_basic(img_bgr)))
    return clean_mask_green_style(th, solid=True)


def resize_for_grabcut(img_bgr, max_dim=GRABCUT_MAX_DIM):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 0.999:
        return img_bgr.copy(), 1.0
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA), scale


def segment_by_grabcut_hybrid(img_bgr, seed_mask=None):
    small, scale = resize_for_grabcut(img_bgr, max_dim=GRABCUT_MAX_DIM)
    hs, ws = small.shape[:2]
    gc_mask = np.full((hs, ws), cv2.GC_PR_BGD, dtype=np.uint8)
    border = max(5, int(round(min(hs, ws) * 0.03)))
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD
    gc_mask[green_background_mask_basic(small) > 0] = cv2.GC_BGD

    use_mask_init = False
    if seed_mask is not None and np.sum(seed_mask > 0) > 0:
        seed_small = cv2.resize((seed_mask > 0).astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST)
        area_ratio = np.mean(seed_small > 0)
        if 0.01 <= area_ratio <= 0.90:
            use_mask_init = True
            gc_mask[seed_small > 0] = cv2.GC_PR_FGD
            k = adaptive_kernel_size(hs, ws, frac=0.01, min_k=5, max_k=11)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            sure_fg = cv2.erode(seed_small, kernel, iterations=1)
            gc_mask[sure_fg > 0] = cv2.GC_FGD

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    try:
        if use_mask_init:
            cv2.grabCut(small, gc_mask, None, bgdModel, fgdModel, GRABCUT_ITER, cv2.GC_INIT_WITH_MASK)
        else:
            margin = max(5, int(round(min(hs, ws) * 0.03)))
            rect = (margin, margin, max(2, ws - 2 * margin), max(2, hs - 2 * margin))
            cv2.grabCut(small, gc_mask, rect, bgdModel, fgdModel, GRABCUT_ITER, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return clean_mask_green_style(seed_mask) if seed_mask is not None else np.zeros(img_bgr.shape[:2], dtype=np.uint8)

    out_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    out_small = clean_mask_green_style(out_small, solid=True)
    if scale < 0.999:
        out = cv2.resize(out_small, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = clean_mask_green_style(out, solid=True)
    else:
        out = out_small
    return out


def mask_green_leak_ratio(img_bgr, mask):
    """
    Se probó (y se descartó) usar ``green_background_mask_strict`` aquí en
    vez de ``green_background_mask_basic``: mejoraba el caso
    img_20260423_184205 (tela oscura, candidato `green_hsv_strict`
    visualmente correcto pero leak=0.70 con la definición laxa), pero
    causaba una regresión real en img_20260423_191913 (encuadre donde la
    prenda ocupa ~82% del cuadro): ahí la fuga "laxa" (0.438) detectaba
    correctamente que la máscara rápida capturaba solo el 25% de la prenda
    real -- señal que la definición estricta (0.006) no veía y dejaba pasar
    una máscara incompleta como si fuera buena. Se prioriza no regresionar
    casos ya validados; el caso 184205 se maneja en cambio con
    ``mask_is_suspicious`` (marca la máscara como sospechosa igual, aunque
    no siempre se corrija con un candidato mejor) y con el nuevo candidato
    ``green_hsv_strict`` en la cascada, que sí se elige cuando además pasa
    este mismo chequeo laxo (ver ``segment_garment``).
    """
    mask_bool = mask > 0
    if np.sum(mask_bool) == 0:
        return 1.0
    bg = green_background_mask_basic(img_bgr) > 0
    return float(np.mean(bg[mask_bool]))


def mask_quality_score(mask):
    h, w = mask.shape[:2]
    area_ratio = np.mean(mask > 0)
    if area_ratio <= 0:
        return -1
    cnt = get_main_contour(mask)
    if cnt is None:
        return -1
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True) + 1e-6
    circularity = 4 * math.pi * area / (perim ** 2)
    x, y, bw, bh = cv2.boundingRect(cnt)
    bbox_fill = area / (bw * bh + 1e-9)
    valid_area = 1.0 if 0.03 <= area_ratio <= 0.90 else 0.20
    return float(valid_area * area_ratio * (1.0 + circularity + 0.35 * bbox_fill))


def combined_candidate_score(img_bgr, mask):
    area_ratio = float(np.mean(mask > 0))
    base = mask_quality_score(mask)
    if base < 0:
        return -999.0
    leak = mask_green_leak_ratio(img_bgr, mask)
    penalty = 0.0
    if area_ratio < 0.015 or area_ratio > 0.92:
        penalty += 0.35
    return float(base - 0.65 * leak - penalty)


def mask_is_suspicious(img_bgr, mask):
    """
    Además de los 3 criterios originales de TP02 (área muy chica/grande,
    fuga de verde alta), se agrega un piso de ``mask_quality_score``.

    Mejora encontrada durante TP03: en prendas oscuras o grisáceas con una
    banda de patrón más clara, ``green_hsv_fast`` a veces solo captura la
    banda (o un fragmento conexo grande pero incompleto) porque el resto de
    la tela, muy desaturada, cae dentro del rango de tono (H) laxo usado
    para el fondo verde aunque su saturación real sea baja. El área
    resultante puede quedar apenas por encima de 0.02 (p. ej. 0.021) y no
    disparaba ningún criterio anterior, dejando pasar máscaras muy
    incompletas sin pasar por el fallback LAB/CLAHE/GrabCut.
    ``mask_quality_score`` (área × circularidad × llenado de bbox) sí
    separa estos casos con claridad: en una auditoría de las 107 imágenes
    del dataset, los casos confirmados visualmente como incompletos
    puntuaron <0.19 mientras que el resto del dataset puntuó >=0.257
    (ver notebook 01, sección de mejora de segmentación).
    """
    area_ratio = float(np.mean(mask > 0))
    leak = mask_green_leak_ratio(img_bgr, mask)
    quality = mask_quality_score(mask)
    return (area_ratio < 0.02) or (area_ratio > 0.88) or (leak > 0.18) or (quality < 0.20)


def mask_fails_hard_safety(img_bgr, mask, max_area_ratio=0.55, max_green_leak=0.25):
    area_ratio = float(np.mean(mask > 0))
    green_leak = mask_green_leak_ratio(img_bgr, mask)
    return (area_ratio > max_area_ratio) or (green_leak > max_green_leak)


def best_safe_candidate(img_bgr, candidates):
    safe = [(name, mask) for name, mask in candidates if not mask_fails_hard_safety(img_bgr, mask)]
    pool = safe if safe else candidates
    return max(pool, key=lambda x: combined_candidate_score(img_bgr, x[1]))


def segment_garment(img_bgr):
    """
    Cascada rápida: HSV primero. Solo si falla se calculan LAB/CLAHE y GrabCut.
    Devuelve (mask, seg_method).
    """
    cand_green = segment_by_green_hsv_precise(img_bgr)
    if (not mask_is_suspicious(img_bgr, cand_green)) and (not mask_fails_hard_safety(img_bgr, cand_green)):
        return cand_green, "green_hsv_fast"

    cand_lab = segment_by_border_lab(img_bgr)
    cand_clahe = segment_by_clahe_otsu(img_bgr)
    cand_green_strict = segment_by_green_hsv_strict(img_bgr)
    candidates = [
        ("green_hsv", cand_green), ("border_lab", cand_lab), ("clahe_otsu", cand_clahe),
        ("green_hsv_strict", cand_green_strict),
    ]
    best_name, best_mask = best_safe_candidate(img_bgr, candidates)

    if USE_GRABCUT_ON_SUSPICIOUS and mask_is_suspicious(img_bgr, best_mask):
        cand_grab = segment_by_grabcut_hybrid(img_bgr, seed_mask=best_mask)
        if not mask_fails_hard_safety(img_bgr, cand_grab):
            candidates.append(("grabcut_refined", cand_grab))
            best_name, best_mask = best_safe_candidate(img_bgr, candidates)
    return best_mask, best_name


def overlay_mask(img_bgr, mask, alpha=0.45):
    overlay = img_bgr.copy()
    color = np.zeros_like(img_bgr)
    color[:, :, 1] = 255
    overlay[mask > 0] = cv2.addWeighted(img_bgr[mask > 0], 1 - alpha, color[mask > 0], alpha, 0)
    return overlay


# =====================================================================
# 5. Contorno, keypoints proxy y features geométricas
# =====================================================================
def extract_keypoints(mask, contour):
    h, w = mask.shape[:2]
    if contour is None:
        return {}
    pts = contour.reshape(-1, 2)
    x, y, bw, bh = cv2.boundingRect(contour)

    left_tip = pts[np.argmin(pts[:, 0])]
    right_tip = pts[np.argmax(pts[:, 0])]
    top_point = pts[np.argmin(pts[:, 1])]
    bottom_point = pts[np.argmax(pts[:, 1])]

    upper_limit = y + int(0.28 * bh)
    upper_pts = pts[pts[:, 1] <= upper_limit]
    if len(upper_pts) > 0:
        shoulder_left = upper_pts[np.argmin(upper_pts[:, 0])]
        shoulder_right = upper_pts[np.argmax(upper_pts[:, 0])]
        neck_proxy = upper_pts[np.argmin(np.abs(upper_pts[:, 0] - (x + bw / 2)))]
    else:
        shoulder_left, shoulder_right, neck_proxy = left_tip, right_tip, top_point

    lower_band_y1 = y + int(0.45 * bh)
    lower_pts = pts[pts[:, 1] >= lower_band_y1]
    if len(lower_pts) > 0:
        lateral_left = lower_pts[np.argmin(lower_pts[:, 0])]
        lateral_right = lower_pts[np.argmax(lower_pts[:, 0])]
    else:
        lateral_left, lateral_right = left_tip, right_tip

    return {
        "extremo_manga_izq": tuple(map(int, left_tip)),
        "extremo_manga_der": tuple(map(int, right_tip)),
        "punto_superior_cuello_proxy": tuple(map(int, neck_proxy)),
        "hombro_izq_proxy": tuple(map(int, shoulder_left)),
        "hombro_der_proxy": tuple(map(int, shoulder_right)),
        "base_inferior": tuple(map(int, bottom_point)),
        "lateral_izq_proxy": tuple(map(int, lateral_left)),
        "lateral_der_proxy": tuple(map(int, lateral_right)),
    }


def geometric_features(mask, image_id, split, region="prenda_completa", method=""):
    cnt = get_main_contour(mask)
    if cnt is None:
        return {
            "id_imagen": image_id, "split": split, "region": region, "metodo_segmentacion": method,
            "area_prenda_px2": 0, "perimetro_prenda_px": 0, "bbox_x": np.nan, "bbox_y": np.nan,
            "bbox_w_px": 0, "bbox_h_px": 0, "ancho_max_px": 0, "alto_total_px": 0,
            "aspect_ratio_bbox": np.nan, "solidez": np.nan, "extent": np.nan,
            "px_per_cm": PX_PER_CM if PX_PER_CM else np.nan,
            "ancho_cm_estimado": np.nan, "alto_cm_estimado": np.nan,
        }
    x, y, w, h = cv2.boundingRect(cnt)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) + 1e-9
    solidez = area / hull_area
    extent = area / (w * h + 1e-9)
    aspect = w / (h + 1e-9)

    row = {
        "id_imagen": image_id,
        "split": split,
        "region": region,
        "metodo_segmentacion": method,
        "area_prenda_px2": area,
        "perimetro_prenda_px": perim,
        "bbox_x": x,
        "bbox_y": y,
        "bbox_w_px": w,
        "bbox_h_px": h,
        "ancho_max_px": w,
        "alto_total_px": h,
        "aspect_ratio_bbox": aspect,
        "solidez": solidez,
        "extent": extent,
        "px_per_cm": PX_PER_CM if PX_PER_CM else np.nan,
        "ancho_cm_estimado": w / PX_PER_CM if PX_PER_CM else np.nan,
        "alto_cm_estimado": h / PX_PER_CM if PX_PER_CM else np.nan,
    }
    kps = extract_keypoints(mask, cnt)
    for name, pt in kps.items():
        row[f"{name}_x"] = pt[0]
        row[f"{name}_y"] = pt[1]
    return row


def visualize_contour_keypoints(img_bgr, mask, out_path: Path, method=""):
    vis = img_bgr.copy()
    cnt = get_main_contour(mask)
    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (0, 255, 255), 2)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
        kps = extract_keypoints(mask, cnt)
        for name, (px, py) in kps.items():
            cv2.circle(vis, (px, py), 5, (0, 0, 255), -1)
            cv2.putText(vis, name.replace("_proxy", ""), (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"seg={method}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    imwrite(out_path, vis)
    return vis


# =====================================================================
# 6. Particionado funcional cuerpo / manga_izquierda / manga_derecha
# =====================================================================
def longest_run_near_center(binary_cols, center_idx):
    runs = []
    start = None
    for i, val in enumerate(binary_cols):
        if val and start is None:
            start = i
        if (not val or i == len(binary_cols) - 1) and start is not None:
            end = i if not val else i + 1
            runs.append((start, end))
            start = None
    if not runs:
        return None
    containing = [r for r in runs if r[0] <= center_idx < r[1]]
    if containing:
        return max(containing, key=lambda r: r[1] - r[0])
    return min(runs, key=lambda r: min(abs(center_idx - r[0]), abs(center_idx - r[1])))


def runs_from_binary(binary_cols):
    runs = []
    start = None
    for i, val in enumerate(binary_cols):
        if bool(val) and start is None:
            start = i
        if ((not bool(val)) or i == len(binary_cols) - 1) and start is not None:
            end = i if not bool(val) else i + 1
            if end > start:
                runs.append((start, end))
            start = None
    return runs


def smooth_profile(arr, frac=0.035):
    arr = np.asarray(arr, dtype=np.float32)
    n = len(arr)
    if n <= 3:
        return arr
    win = max(5, int(round(n * frac)))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float32) / win
    return np.convolve(arr, kernel, mode="same")


def choose_run_near_center(runs, center_idx, min_w=None, max_w=None):
    if not runs:
        return None
    candidates = []
    for a, b in runs:
        width = b - a
        if min_w is not None and width < min_w:
            continue
        if max_w is not None and width > max_w:
            continue
        mid = 0.5 * (a + b)
        contains = 0 if a <= center_idx <= b else 1
        candidates.append((contains, abs(mid - center_idx), -width, a, b))
    if not candidates:
        return None
    _, _, _, a, b = min(candidates)
    return int(a), int(b)


def torso_split_from_lower_band(mask, bbox, center_local):
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw <= 5 or bh <= 5:
        return None

    sub = mask[y1:y2, x1:x2] > 0
    bands = [
        (0.50, 0.96),
        (0.45, 0.94),
        (0.38, 0.90),
        (0.55, 0.98),
    ]
    min_body_w = max(8, int(round(0.16 * bw)))
    max_body_w = max(min_body_w + 1, int(round(0.58 * bw)))

    best = None
    for y0f, y1f in bands:
        by0 = int(round(bh * y0f))
        by1 = int(round(bh * y1f))
        by0 = int(np.clip(by0, 0, bh - 2))
        by1 = int(np.clip(by1, by0 + 2, bh))
        band = sub[by0:by1, :]
        if band.size == 0 or np.sum(band) == 0:
            continue
        col_counts = band.sum(axis=0).astype(np.float32)
        col_smooth = smooth_profile(col_counts, frac=0.025)
        positive = col_smooth[col_smooth > 0]
        if len(positive) == 0:
            continue
        thr = max(2.0, min(0.30 * (by1 - by0), np.percentile(positive, 45)))
        cols = col_smooth >= thr
        k = max(3, int(round(0.018 * bw)))
        if k % 2 == 0:
            k += 1
        cols_u8 = (cols.astype(np.uint8) * 255).reshape(1, -1)
        kernel = np.ones((1, k), np.uint8)
        cols_closed = cv2.morphologyEx(cols_u8, cv2.MORPH_CLOSE, kernel, iterations=1).ravel() > 0
        runs = runs_from_binary(cols_closed)
        run = choose_run_near_center(runs, center_local, min_body_w, max_body_w)
        if run is None:
            continue
        left_local, right_local = run
        width = right_local - left_local
        center_penalty = abs(((left_local + right_local) / 2) - center_local) / max(bw, 1)
        score = width / max(bw, 1) - 0.35 * center_penalty
        candidate = (score, left_local, right_local, f"lower_torso_band_{y0f:.2f}_{y1f:.2f}")
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    _, left_local, right_local, method = best
    return int(left_local), int(right_local), method


def torso_split_from_profile_walk(mask, bbox, center_local):
    x1, y1, x2, y2 = bbox
    sub = mask[y1:y2, x1:x2] > 0
    bw = x2 - x1
    col_counts = np.sum(sub, axis=0).astype(np.float32)
    col_smooth = smooth_profile(col_counts, frac=0.035)
    max_support = float(col_smooth.max())
    if max_support <= 0:
        return None
    thresholds = [0.65, 0.60, 0.55, 0.70]
    min_body_w = int(0.16 * bw)
    max_body_w = int(0.60 * bw)
    for ratio in thresholds:
        thr = ratio * max_support
        left_local = center_local
        while left_local > 0 and col_smooth[left_local] > thr:
            left_local -= 1
        right_local = center_local
        while right_local < bw - 1 and col_smooth[right_local] > thr:
            right_local += 1
        body_w = right_local - left_local
        if min_body_w <= body_w <= max_body_w:
            return int(left_local), int(right_local), f"profile_walk_thr_{ratio:.2f}"

    positive = col_smooth[col_smooth > 0]
    if len(positive):
        thr = max(0.62 * max_support, np.percentile(positive, 62))
        high_cols = col_smooth >= thr
        run = longest_run_near_center(high_cols, center_local)
        if run is not None:
            left_local, right_local = run
            body_w = right_local - left_local
            if int(0.14 * bw) <= body_w <= int(0.64 * bw):
                return int(left_local), int(right_local), "profile_run_center"
    return None


def validate_split(mask, bbox, left, right):
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    body_w = right - left
    if body_w < 0.12 * bw or body_w > 0.68 * bw:
        return False
    if left <= x1 or right >= x2:
        return False
    cuerpo = mask[:, left:right] > 0
    mi = mask[:, x1:left] > 0
    md = mask[:, right:x2] > 0
    area_c = np.sum(cuerpo)
    area_mi = np.sum(mi)
    area_md = np.sum(md)
    if area_c < MIN_REGION_PIXELS:
        return False
    if area_mi + area_md < 0.08 * (area_c + area_mi + area_md + 1e-9):
        return False
    return True


def compute_region_split_lines(mask):
    """
    Devuelve líneas de separación izquierda/derecha para cuerpo y mangas.
    Orden de decisión:
    1) Banda inferior de torso.
    2) Perfil vertical total.
    3) Percentiles centrales de píxeles de prenda.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    bbox = mask_bbox(mask)
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    sub = mask[y1:y2, x1:x2]
    if np.sum(sub > 0) == 0:
        return None

    bw = x2 - x1
    bh = y2 - y1
    ys, xs = np.where(mask > 0)
    center_global = int(np.median(xs))
    center_local = int(np.clip(center_global - x1, 0, bw - 1))

    best = torso_split_from_lower_band(mask, bbox, center_local)
    if best is None:
        best = torso_split_from_profile_walk(mask, bbox, center_local)

    if best is None:
        xs_local = np.where(sub > 0)[1]
        if len(xs_local) == 0:
            return None
        best = (int(np.percentile(xs_local, 34)), int(np.percentile(xs_local, 66)), "fallback_percentiles_34_66")

    left_local, right_local, method = best
    pad = int(round(0.008 * bw))
    left = int(np.clip(x1 + left_local - pad, x1 + 1, x2 - 2))
    right = int(np.clip(x1 + right_local + pad, left + 1, x2 - 1))

    if not validate_split(mask, bbox, left, right):
        xs_local = np.where(sub > 0)[1]
        if len(xs_local) == 0:
            return None
        left = x1 + int(np.percentile(xs_local, 34))
        right = x1 + int(np.percentile(xs_local, 66))
        method = "fallback_percentiles_after_validation"

    cuerpo_area = int(np.sum(mask[:, left:right] > 0))
    mi_area = int(np.sum(mask[:, x1:left] > 0))
    md_area = int(np.sum(mask[:, right:x2] > 0))
    total_area = cuerpo_area + mi_area + md_area + 1e-9

    return {
        "bbox": (x1, y1, x2, y2),
        "left": int(left),
        "right": int(right),
        "method": method,
        "body_width_px": int(right - left),
        "left_sleeve_width_px": int(left - x1),
        "right_sleeve_width_px": int(x2 - right),
        "bbox_width_px": int(bw),
        "bbox_height_px": int(bh),
        "region_area_ratio_cuerpo": float(cuerpo_area / total_area),
        "region_area_ratio_manga_izquierda": float(mi_area / total_area),
        "region_area_ratio_manga_derecha": float(md_area / total_area),
    }


def partition_regions(mask):
    mask = (mask > 0).astype(np.uint8) * 255
    empty = np.zeros_like(mask)
    info = compute_region_split_lines(mask)
    if info is None:
        return {"cuerpo": empty.copy(), "manga_izquierda": empty.copy(), "manga_derecha": empty.copy()}

    x1, y1, x2, y2 = info["bbox"]
    left, right = info["left"], info["right"]

    cuerpo = np.zeros_like(mask)
    cuerpo[:, left:right] = mask[:, left:right]

    manga_izq = np.zeros_like(mask)
    manga_izq[:, x1:left] = mask[:, x1:left]

    manga_der = np.zeros_like(mask)
    manga_der[:, right:x2] = mask[:, right:x2]

    out = {}
    for name, m in [("cuerpo", cuerpo), ("manga_izquierda", manga_izq), ("manga_derecha", manga_der)]:
        if np.sum(m > 0) < MIN_REGION_PIXELS:
            m = np.zeros_like(mask)
        out[name] = m
    return out


def visualize_functional_regions(img_bgr, mask, region_masks, out_path: Path, method=""):
    """Visualización final: bbox, contorno, líneas de separación y etiquetas MI/CUERPO/MD."""
    vis = img_bgr.copy()
    info = compute_region_split_lines(mask)
    cnt = get_main_contour(mask)

    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (0, 255, 255), 3)

    if info is not None:
        x1, y1, x2, y2 = info["bbox"]
        left, right = info["left"], info["right"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.line(vis, (left, y1), (left, y2), (0, 255, 255), 3)
        cv2.line(vis, (right, y1), (right, y2), (0, 255, 255), 3)

        overlay = vis.copy()
        region_colors = {
            "manga_izquierda": (255, 160, 0),
            "cuerpo": (80, 255, 80),
            "manga_derecha": (255, 160, 0),
        }
        for region, color in region_colors.items():
            rmask = region_masks.get(region)
            if rmask is not None and np.sum(rmask > 0):
                overlay[rmask > 0] = color
        vis = cv2.addWeighted(overlay, 0.20, vis, 0.80, 0)

        def put_label(text, x, y, color=(0, 255, 255), scale=0.72):
            cv2.putText(vis, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

        put_label("MI", x1 + 10, y1 + 28, (255, 200, 0))
        put_label("CUERPO", left + 10, y1 + 28, (80, 255, 80))
        put_label("MD", right + 10, y1 + 28, (255, 200, 0))
        put_label(f"split={info['method']}", x1 + 10, max(30, y2 - 18), (255, 255, 255), 0.55)
        put_label(f"seg={method}", x1 + 10, max(58, y2 - 44), (255, 255, 255), 0.55)

    imwrite(out_path, vis)
    return vis


def save_region_crops(img_bgr, region_masks, out_dir: Path, image_id: str):
    """Guarda ``out_dir/{region}/{image_id}_{region}.jpg`` para cada región."""
    out = {}
    for region, rmask in region_masks.items():
        crop = crop_to_mask_bbox(img_bgr, rmask, pad=8, background=255)
        if crop is not None:
            path = Path(out_dir) / region / f"{image_id}_{region}.jpg"
            imwrite(path, crop)
            out[region] = path
    return out


# =====================================================================
# 7. Color dominante (K-Means en LAB) con exclusión de fondo
# =====================================================================
def hex_to_rgb01(hex_color):
    hex_color = hex_color.strip().lstrip("#")
    return np.array([int(hex_color[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def rgb_to_hex(rgb):
    rgb = np.clip(np.round(rgb).astype(int), 0, 255)
    return "#%02x%02x%02x" % tuple(rgb.tolist())


def lab_reference_table_from_hex(reference_colors_hex: dict):
    """
    Construye filas {referencia, hex, lab} a partir de un diccionario {nombre: '#rrggbb'}.

    Reemplaza a la tabla ``REFERENCE_COLORS_HEX`` simulada de TP02: aquí se
    inyecta la ficha técnica real definida en ``color_check.py`` (Módulo 3 TP03).
    """
    rows = []
    for name, hx in reference_colors_hex.items():
        rgb01 = hex_to_rgb01(hx).reshape(1, 1, 3)
        lab = rgb2lab(rgb01).reshape(3)
        rows.append({"referencia": name, "hex": hx, "lab": lab})
    return rows


def nearest_reference_color(sk_lab, reference_lab_rows):
    """Dado un color LAB (skimage) y una tabla de referencia, retorna (nombre, hex, deltaE76)."""
    if not reference_lab_rows:
        return None, None, np.nan
    deltas = [
        (
            r["referencia"],
            r["hex"],
            float(deltaE_cie76(sk_lab.reshape(1, 1, 3), r["lab"].reshape(1, 1, 3)).item()),
        )
        for r in reference_lab_rows
    ]
    return min(deltas, key=lambda x: x[2])


def estimate_border_lab(img_bgr):
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = max(6, int(round(min(h, w) * 0.04)))
    border_pixels = np.concatenate([
        lab[:border, :, :].reshape(-1, 3),
        lab[-border:, :, :].reshape(-1, 3),
        lab[:, :border, :].reshape(-1, 3),
        lab[:, -border:, :].reshape(-1, 3),
    ], axis=0)
    return np.median(border_pixels, axis=0), lab


def connected_components_touching_border(binary_mask):
    binary_mask = (binary_mask > 0).astype(np.uint8)
    h, w = binary_mask.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num <= 1:
        return np.zeros_like(binary_mask, dtype=bool)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)
    if not border_labels:
        return np.zeros_like(binary_mask, dtype=bool)
    out = np.isin(labels, list(border_labels))
    return out


def background_connected_mask_for_color(img_bgr):
    """
    Fondo conectado al borde. Esta es la clave para no borrar una prenda que
    tenga color parecido al fondo: solo se elimina lo que está conectado al
    borde de la imagen, no cualquier píxel verdoso dentro de la prenda.
    """
    h, w = img_bgr.shape[:2]
    bg_green = green_background_mask_basic(img_bgr) > 0
    bg_lab, lab_img = estimate_border_lab(img_bgr)
    dist = np.linalg.norm(lab_img - bg_lab, axis=2)

    border = max(6, int(round(min(h, w) * 0.04)))
    border_dist = np.concatenate([
        dist[:border, :].ravel(),
        dist[-border:, :].ravel(),
        dist[:, :border].ravel(),
        dist[:, -border:].ravel(),
    ])
    lab_thr = max(18.0, float(np.percentile(border_dist, 85)) + 6.0)
    bg_border_like = dist <= lab_thr

    candidate_bg = bg_green | bg_border_like
    candidate_bg[:border, :] = True
    candidate_bg[-border:, :] = True
    candidate_bg[:, :border] = True
    candidate_bg[:, -border:] = True

    bg_connected = connected_components_touching_border(candidate_bg.astype(np.uint8) * 255)
    return bg_connected, {
        "bg_connected_area_ratio": float(np.mean(bg_connected)),
        "bg_green_candidate_area_ratio": float(np.mean(bg_green)),
        "bg_border_like_area_ratio": float(np.mean(bg_border_like)),
        "bg_lab_threshold": float(lab_thr),
    }


def erode_mask(mask, frac=COLOR_ERODE_FRAC, min_k=3, max_k=13):
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    k = int(round(min(h, w) * frac))
    k = max(min_k, min(max_k, k))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.erode(mask, kernel, iterations=1)


def refine_mask_for_color(img_bgr, mask):
    """
    Máscara cromática final. Elimina fondo conectado al borde, no colores
    reales de prenda desconectados del borde (evita fuga del verde de fondo).
    """
    base = (mask > 0).astype(np.uint8) * 255
    initial_px = int(np.sum(base > 0))
    if initial_px == 0:
        return base, {
            "color_mask_px": 0,
            "color_mask_coverage": 0.0,
            "green_leak_ratio_initial": np.nan,
            "green_raw_ratio_initial": np.nan,
            "border_like_ratio_initial": np.nan,
            "bg_connected_ratio_initial": np.nan,
            "color_mask_status": "empty_input",
        }

    bg_connected, bg_diag = background_connected_mask_for_color(img_bgr)
    raw_green = green_background_mask_basic(img_bgr) > 0
    bg_lab, lab_img = estimate_border_lab(img_bgr)
    dist_to_border = np.linalg.norm(lab_img - bg_lab, axis=2)
    border_like = dist_to_border <= bg_diag["bg_lab_threshold"]

    core = erode_mask(base)
    strict = (core > 0) & (~bg_connected)
    strict_px = int(np.sum(strict))

    if strict_px >= max(MIN_COLOR_PIXELS, 0.05 * initial_px):
        color_bool = strict
        status = "strict_no_connected_background"
    else:
        relaxed = (base > 0) & (~bg_connected)
        relaxed_px = int(np.sum(relaxed))
        if relaxed_px >= max(80, 0.025 * initial_px):
            color_bool = relaxed
            status = "relaxed_no_connected_background"
        else:
            core_only = core > 0
            if int(np.sum(core_only)) >= 30:
                color_bool = core_only
                status = "warning_core_only_possible_background"
            else:
                color_bool = np.zeros_like(base, dtype=bool)
                status = "failed_no_valid_color_pixels"

    color_mask = color_bool.astype(np.uint8) * 255
    diagnostics = {
        "color_mask_px": int(np.sum(color_mask > 0)),
        "color_mask_coverage": float(np.sum(color_mask > 0) / (initial_px + 1e-9)),
        "green_leak_ratio_initial": float(np.mean((raw_green & bg_connected)[base > 0])) if initial_px else np.nan,
        "green_raw_ratio_initial": float(np.mean(raw_green[base > 0])) if initial_px else np.nan,
        "border_like_ratio_initial": float(np.mean(border_like[base > 0])) if initial_px else np.nan,
        "bg_connected_ratio_initial": float(np.mean(bg_connected[base > 0])) if initial_px else np.nan,
        "color_mask_status": status,
        **bg_diag,
    }
    return color_mask, diagnostics


def gray_world_normalization(img_bgr, mask=None):
    img = img_bgr.astype(np.float32)
    if mask is not None and np.sum(mask > 0) > 10:
        pixels = img[mask > 0]
    else:
        pixels = img.reshape(-1, 3)
    means = pixels.mean(axis=0) + 1e-6
    global_mean = means.mean()
    scale = global_mean / means
    out = np.clip(img * scale, 0, 255).astype(np.uint8)
    return out


def dominant_colors_lab(img_bgr, mask, n_clusters=N_COLOR_CLUSTERS, max_pixels=COLOR_MAX_PIXELS, reference_lab_rows=None):
    """
    K-Means en espacio LAB sobre píxeles de prenda (sin fondo conectado al borde).

    A diferencia del notebook de TP02 (que comparaba siempre contra la tabla
    simulada ``REFERENCE_COLORS_HEX``), aquí el emparejamiento contra una
    ficha de referencia es opcional vía ``reference_lab_rows`` (ver
    ``lab_reference_table_from_hex``), para poder usar la ficha real de TP03.
    """
    from sklearn.cluster import MiniBatchKMeans

    color_mask, diag = refine_mask_for_color(img_bgr, mask)
    mask_bool = color_mask > 0

    raw_green = green_background_mask_basic(img_bgr) > 0
    diag["color_kmeans_excluyo_verde_crudo"] = "no; solo fondo conectado al borde"
    diag["green_ratio_final_color_mask"] = float(np.mean(raw_green[mask_bool])) if np.sum(mask_bool) else np.nan

    if np.sum(mask_bool) < 30:
        diag["color_mask_status"] = "failed_no_valid_color_pixels"
        return [], diag

    img_norm = gray_world_normalization(img_bgr, color_mask)
    lab_img = cv2.cvtColor(img_norm, cv2.COLOR_BGR2LAB)
    pixels_lab = lab_img[mask_bool]

    if len(pixels_lab) > max_pixels:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(pixels_lab), size=max_pixels, replace=False)
        pixels_lab = pixels_lab[idx]

    unique_pixels = np.unique(pixels_lab.reshape(-1, 3), axis=0)
    k = int(min(n_clusters, len(unique_pixels)))
    if k < 1:
        return [], diag

    km = MiniBatchKMeans(n_clusters=k, random_state=SEED, batch_size=4096, n_init="auto")
    labels = km.fit_predict(pixels_lab)
    centers_lab = km.cluster_centers_.astype(np.float32)
    counts = np.bincount(labels, minlength=k).astype(float)
    props = counts / counts.sum()
    order = np.argsort(-props)

    colors = []
    for rank, idx in enumerate(order, start=1):
        lab_u8 = np.clip(centers_lab[idx], 0, 255).astype(np.uint8).reshape(1, 1, 3)
        rgb = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB).reshape(3).astype(int)
        hx = rgb_to_hex(rgb)
        sk_lab = rgb2lab((rgb / 255.0).reshape(1, 1, 3)).reshape(3)
        ref_name, ref_hex, min_de = nearest_reference_color(sk_lab, reference_lab_rows)
        colors.append({
            "rank": rank,
            "rgb": tuple(int(v) for v in rgb),
            "hex": hx,
            "prop": float(props[idx]),
            "lab_L_cv2": float(centers_lab[idx][0]),
            "lab_A_cv2": float(centers_lab[idx][1]),
            "lab_B_cv2": float(centers_lab[idx][2]),
            "referencia_mas_cercana": ref_name,
            "referencia_hex": ref_hex,
            "deltaE76_ref": min_de,
        })
    return colors, diag


def visualize_dominant_colors(img_bgr, mask, out_path: Path, n_clusters=N_COLOR_CLUSTERS, reference_lab_rows=None):
    import matplotlib.pyplot as plt

    colors, diag = dominant_colors_lab(img_bgr, mask, n_clusters, reference_lab_rows=reference_lab_rows)
    if not colors:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    color_mask, _ = refine_mask_for_color(img_bgr, mask)

    isolated = img_rgb.copy()
    isolated[color_mask == 0] = 255

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(isolated)
    axes[1].set_title(
        f"Pixeles usados para color\n{diag['color_mask_status']} | cobertura={diag['color_mask_coverage']:.1%}"
    )
    axes[1].axis("off")

    palette = np.zeros((100, 320, 3), dtype=np.uint8)
    start = 0
    for c in colors:
        width = max(1, int(round(c["prop"] * palette.shape[1])))
        rgb = np.array(c["rgb"], dtype=np.uint8)
        palette[:, start:min(start + width, palette.shape[1]), :] = rgb
        start += width
    if start < palette.shape[1]:
        palette[:, start:, :] = np.array(colors[-1]["rgb"], dtype=np.uint8)

    axes[2].imshow(palette)
    axes[2].set_title("Colores dominantes")
    axes[2].axis("off")
    y = 116
    for c in colors:
        de_txt = f"ΔE={c['deltaE76_ref']:.1f}" if c["deltaE76_ref"] == c["deltaE76_ref"] else ""
        axes[2].text(0, y, f"{c['hex']}  {c['prop']:.1%}  {de_txt}", fontsize=9)
        y += 18

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return colors, diag


# =====================================================================
# 8. Textura: LBP, Gabor, FFT, autocorrelación, simetría
# =====================================================================
def entropy_from_hist(hist):
    hist = np.asarray(hist, dtype=float)
    hist = hist / (hist.sum() + 1e-12)
    return float(-np.sum(hist * np.log2(hist + 1e-12)))


def autocorrelation_periodicity(profile, min_lag=5):
    profile = np.asarray(profile, dtype=np.float32)
    if len(profile) < 2 * min_lag + 1:
        return np.nan, np.nan
    profile = profile - profile.mean()
    denom = np.sum(profile ** 2) + 1e-9
    corr = np.correlate(profile, profile, mode="full")[len(profile) - 1:] / denom
    if len(corr) <= min_lag:
        return np.nan, np.nan
    search = corr[min_lag:]
    lag = int(np.argmax(search) + min_lag)
    return lag, float(corr[lag])


def crop_and_resize_for_texture(img_bgr, mask, max_dim=TEXTURE_MAX_DIM):
    bbox = mask_bbox(mask)
    if bbox is None:
        return None, None
    x1, y1, x2, y2 = bbox
    crop = img_bgr[y1:y2, x1:x2].copy()
    m = mask[y1:y2, x1:x2].copy()
    if crop.size == 0 or np.sum(m > 0) < MIN_REGION_PIXELS:
        return None, None
    h, w = crop.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 0.999:
        crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    return crop, m


def texture_features(img_bgr, mask, image_id, split, region, fast_mode=True):
    if np.sum(mask > 0) < MIN_REGION_PIXELS:
        return None
    crop, m = crop_and_resize_for_texture(img_bgr, mask)
    if crop is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    valid_mask = m > 0
    gray_fill = gray.copy()
    if np.any(valid_mask):
        gray_fill[~valid_mask] = int(np.median(gray[valid_mask]))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray_fill)

    canny = cv2.Canny(gray_eq, 60, 140)
    canny_density = float(np.mean(canny[valid_mask] > 0)) if np.any(valid_mask) else np.nan
    lap = cv2.Laplacian(gray_eq, cv2.CV_64F)
    lap_var = float(np.var(lap[valid_mask])) if np.any(valid_mask) else np.nan

    lbp = local_binary_pattern(gray_eq, P=8, R=1, method="uniform")
    lbp_vals = lbp[valid_mask]
    lbp_hist, _ = np.histogram(lbp_vals, bins=np.arange(0, 11), density=False)
    lbp_entropy = entropy_from_hist(lbp_hist)
    lbp_uniformity = float(np.sum((lbp_hist / (lbp_hist.sum() + 1e-9)) ** 2))

    thetas = [0, np.pi / 2] if fast_mode else [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    gabor_means, gabor_vars = [], []
    for theta in thetas:
        kernel = cv2.getGaborKernel((17, 17), sigma=3.5, theta=theta, lambd=9.0, gamma=0.5, psi=0)
        resp = cv2.filter2D(gray_eq.astype(np.float32), cv2.CV_32F, kernel)
        vals = np.abs(resp[valid_mask])
        gabor_means.append(float(vals.mean()) if len(vals) else np.nan)
        gabor_vars.append(float(vals.var()) if len(vals) else np.nan)
    gabor_mean = float(np.nanmean(gabor_means))
    gabor_var = float(np.nanmean(gabor_vars))

    gx = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    if np.any(valid_mask):
        thr = np.percentile(mag[valid_mask], 50)
        valid = valid_mask & (mag > thr)
    else:
        valid = np.zeros_like(valid_mask)
    if np.any(valid):
        hist, bins = np.histogram(ang[valid], bins=18, range=(0, 180), weights=mag[valid])
        dom_bin = int(np.argmax(hist))
        orientacion = float((bins[dom_bin] + bins[dom_bin + 1]) / 2)
    else:
        orientacion = np.nan

    fft_energy_low = np.nan
    fft_energy_high = np.nan
    periodic_lag = np.nan
    periodic_score = np.nan
    symmetry_ssim = np.nan
    if gray_eq.size > 0 and np.sum(valid_mask) > 30:
        roi2 = gray_eq.astype(np.float32)
        roi2[~valid_mask] = np.median(roi2[valid_mask])
        f = np.fft.fftshift(np.fft.fft2(roi2 - roi2.mean()))
        spec = np.abs(f)
        cy, cx = np.array(spec.shape) // 2
        yy, xx = np.ogrid[:spec.shape[0], :spec.shape[1]]
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        rmax = max(1, rr.max())
        low = spec[rr < 0.15 * rmax].sum()
        high = spec[rr >= 0.15 * rmax].sum()
        fft_energy_low = float(low / (spec.sum() + 1e-9))
        fft_energy_high = float(high / (spec.sum() + 1e-9))
        periodic_lag, periodic_score = autocorrelation_periodicity(roi2.mean(axis=0))
        mid = roi2.shape[1] // 2
        if mid >= 10 and roi2.shape[0] >= 10:
            left = roi2[:, :mid]
            right = roi2[:, -mid:]
            try:
                symmetry_ssim = float(ssim(np.fliplr(left).astype(np.uint8), right.astype(np.uint8), data_range=255))
            except Exception:
                symmetry_ssim = np.nan

    return {
        "id_imagen": image_id,
        "split": split,
        "region": region,
        "lbp_entropy": lbp_entropy,
        "lbp_uniformity": lbp_uniformity,
        "textura_gabor_mean": gabor_mean,
        "textura_gabor_var": gabor_var,
        "bordes_canny_density": canny_density,
        "laplacian_var": lap_var,
        "orientacion_dominante_grados": orientacion,
        "fft_energy_low_ratio": fft_energy_low,
        "fft_energy_high_ratio": fft_energy_high,
        "periodicidad_lag_px": periodic_lag,
        "periodicidad_score": periodic_score,
        "simetria_ssim_lr": symmetry_ssim,
        "textura_calculada_sobre_max_dim": TEXTURE_MAX_DIM,
    }


def visualize_texture_maps(img_bgr, mask, out_path: Path):
    import matplotlib.pyplot as plt

    crop, m = crop_and_resize_for_texture(img_bgr, mask)
    if crop is None:
        return
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    canny = cv2.Canny(gray_eq, 60, 140)
    lbp = local_binary_pattern(gray_eq, P=8, R=1, method="uniform")
    kernel = cv2.getGaborKernel((17, 17), sigma=3.5, theta=np.pi / 2, lambd=9.0, gamma=0.5, psi=0)
    gabor = np.abs(cv2.filter2D(gray_eq.astype(np.float32), cv2.CV_32F, kernel))
    gabor = cv2.normalize(gabor, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray_eq.astype(np.float32) - gray_eq.mean()))))

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    axes = axes.ravel()
    axes[0].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); axes[0].set_title("ROI")
    axes[1].imshow(gray_eq, cmap="gray"); axes[1].set_title("CLAHE")
    axes[2].imshow(canny, cmap="gray"); axes[2].set_title("Canny")
    axes[3].imshow(lbp, cmap="gray"); axes[3].set_title("LBP")
    axes[4].imshow(gabor, cmap="gray"); axes[4].set_title("Gabor")
    axes[5].imshow(spec, cmap="gray"); axes[5].set_title("FFT log")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def contour_band(mask, frac=SEAM_BAND_FRAC):
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    k = adaptive_kernel_size(h, w, frac=frac, min_k=5, max_k=31)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(mask, kernel, iterations=1)
    ero = cv2.erode(mask, kernel, iterations=1)
    band = cv2.subtract(dil, ero)
    return band > 0


def functional_seam_band(mask, region_masks):
    """Banda aproximada de costura/interfaz cuerpo-mangas + contorno externo."""
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape[:2]
    k = adaptive_kernel_size(h, w, frac=SEAM_BAND_FRAC, min_k=5, max_k=25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    cuerpo = (region_masks.get("cuerpo", np.zeros_like(mask_u8)) > 0).astype(np.uint8) * 255
    mi = (region_masks.get("manga_izquierda", np.zeros_like(mask_u8)) > 0).astype(np.uint8) * 255
    md = (region_masks.get("manga_derecha", np.zeros_like(mask_u8)) > 0).astype(np.uint8) * 255

    body_d = cv2.dilate(cuerpo, kernel, iterations=1) > 0
    mi_d = cv2.dilate(mi, kernel, iterations=1) > 0
    md_d = cv2.dilate(md, kernel, iterations=1) > 0
    interfaces = (body_d & mi_d) | (body_d & md_d)

    ext_band = contour_band(mask_u8, frac=SEAM_BAND_FRAC)
    return (interfaces | ext_band) & (mask_u8 > 0)
