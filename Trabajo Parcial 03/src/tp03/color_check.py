"""
Módulo 3 de TP03: identificación y verificación de color.

Reusa directamente ``dominant_colors_lab`` / ``refine_mask_for_color`` de
``tp02_reuse.py`` (K-Means en LAB sobre píxeles de prenda sin fondo
conectado al borde) -- no se reimplementa la extracción de color, solo se
añade la comparación contra una ficha técnica de referencia y las
verificaciones anti-fondo-verde pedidas explícitamente por el usuario.

A diferencia de TP02 (tabla ``REFERENCE_COLORS_HEX`` simulada), aquí la
ficha de referencia se construye agrupando los colores dominantes REALES
que ya aparecen en el dataset (``build_reference_table``), ajustada solo
con ``split=="train"`` siguiendo el protocolo anti-fuga de TP02
(``caracteristicas/protocolo_sin_fuga_y_metricas.csv``).
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.color import deltaE_cie76

from . import tp02_reuse as t

# Mismo rango de tono (H) que green_background_mask_basic en tp02_reuse.py,
# pero con un piso de saturación (S) mucho más alto: 10 (el que usa TP02
# para generar la máscara binaria) es demasiado laxo para esta verificación
# puntual y genera falsos positivos con grises neutros de la propia prenda
# (un gris casi acromático puede caer "por azar" en cualquier tono, incluido
# verde, con muy poca saturación). Medido sobre una muestra real del fondo
# verde de este dataset: S ≈ 35-89 (percentil 5-95, mediana ≈ 51). Se usa
# S >= 30 como piso conservador (debajo del percentil 5 real) para no perder
# sensibilidad ante una fuga real, evitando marcar grises de prenda.
GREEN_HSV_RANGE = ((25, 30, 10), (110, 255, 255))


# =====================================================================
# Extracción (delega en tp02_reuse.dominant_colors_lab)
# =====================================================================
def extract_dominant_colors(img_bgr, mask, n_clusters=3):
    return t.dominant_colors_lab(img_bgr, mask, n_clusters=n_clusters, reference_lab_rows=None)


# =====================================================================
# Verificación anti-fondo-verde (pedida explícitamente por el usuario)
# =====================================================================
def rgb_to_hsv_int(rgb):
    r, g, b = rgb
    bgr = np.uint8([[[b, g, r]]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[0]), int(hsv[1]), int(hsv[2])


def colors_overlap_green_background(dominant_colors, min_prop=0.05, hsv_range=GREEN_HSV_RANGE):
    """
    Señala colores dominantes (con proporción de área relevante) cuyo tono
    cae dentro del rango HSV que ``green_background_mask_basic`` usa para
    el fondo verde -- si esto ocurre, algo del fondo se coló en el cálculo
    de color pese a ``refine_mask_for_color``.
    """
    (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi) = hsv_range
    suspicious = []
    for c in dominant_colors:
        if c["prop"] < min_prop:
            continue
        h, s, v = rgb_to_hsv_int(c["rgb"])
        is_green = (h_lo <= h <= h_hi) and (s >= s_lo) and (v >= v_lo)
        if is_green:
            suspicious.append({**c, "hsv": (h, s, v)})
    return suspicious


# =====================================================================
# Ficha técnica de referencia (construida desde colores reales, train-only)
# =====================================================================
def build_reference_table(dominant_colors_by_image, n_models=4, seed=42):
    """
    Agrupa el color dominante principal (``color[0]``, mayor proporción) de
    cada imagen en ``n_models`` clusters LAB, usando SOLO las imágenes
    pasadas en ``dominant_colors_by_image`` (el notebook debe pasar
    únicamente ``split=="train"`` para no fugar valid/test al construir la
    referencia).

    Devuelve (reference_table, labels) donde ``labels[i]`` indica a qué
    modelo quedó asignada la i-ésima imagen de entrada.
    """
    from sklearn.cluster import KMeans

    primary_lab = []
    kept_idx = []
    for i, item in enumerate(dominant_colors_by_image):
        colors = item["colors"]
        if not colors:
            continue
        c = colors[0]
        primary_lab.append([c["lab_L_cv2"], c["lab_A_cv2"], c["lab_B_cv2"]])
        kept_idx.append(i)
    primary_lab = np.array(primary_lab, dtype=np.float32)
    if len(primary_lab) == 0:
        return [], np.array([])

    k = max(1, min(n_models, len(primary_lab)))
    km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    labels_kept = km.fit_predict(primary_lab)

    labels = np.full(len(dominant_colors_by_image), -1, dtype=int)
    for pos, orig_idx in enumerate(kept_idx):
        labels[orig_idx] = labels_kept[pos]

    reference_table = []
    names = [f"Modelo_{chr(65 + i)}" for i in range(k)]
    for i, name in enumerate(names):
        center = km.cluster_centers_[i]
        lab_u8 = np.clip(center, 0, 255).astype(np.uint8).reshape(1, 1, 3)
        rgb = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB).reshape(3).astype(int)
        hexv = t.rgb_to_hex(rgb)
        reference_table.append({
            "modelo": name,
            "hex_esperado": hexv,
            "rgb_esperado": tuple(int(v) for v in rgb),
            "lab_L": float(center[0]), "lab_A": float(center[1]), "lab_B": float(center[2]),
            "n_imagenes_representativas": int(np.sum(labels_kept == i)),
        })
    return reference_table, labels


# =====================================================================
# Comparación / decisión
# =====================================================================
def color_distance_to_model(dominant_colors, modelo, max_colors=3):
    """ΔE CIELAB del color principal y del mejor entre los top-N extraídos, contra un modelo."""
    if not dominant_colors:
        return {"deltaE_principal": np.nan, "deltaE_mejor": np.nan}
    ref_lab = np.array([modelo["lab_L"], modelo["lab_A"], modelo["lab_B"]]).reshape(1, 1, 3)

    principal_lab = np.array([
        dominant_colors[0]["lab_L_cv2"], dominant_colors[0]["lab_A_cv2"], dominant_colors[0]["lab_B_cv2"]
    ]).reshape(1, 1, 3)
    de_principal = float(deltaE_cie76(principal_lab, ref_lab).item())

    des = []
    for c in dominant_colors[:max_colors]:
        lab = np.array([c["lab_L_cv2"], c["lab_A_cv2"], c["lab_B_cv2"]]).reshape(1, 1, 3)
        des.append(float(deltaE_cie76(lab, ref_lab).item()))
    return {"deltaE_principal": de_principal, "deltaE_mejor": float(min(des))}


def verify_color(dominant_colors, reference_table, threshold=12.0):
    """Compara contra TODOS los modelos (sin depender del orden) y decide con el de menor ΔE."""
    if not reference_table:
        return {"modelo_asignado": None, "deltaE_mejor": np.nan, "resultado": "SIN_REFERENCIA"}
    best = None
    for modelo in reference_table:
        d = color_distance_to_model(dominant_colors, modelo)
        if best is None or (d["deltaE_mejor"] == d["deltaE_mejor"] and d["deltaE_mejor"] < best["deltaE_mejor"]):
            best = {**d, "modelo": modelo["modelo"], "hex_esperado": modelo["hex_esperado"]}
    if best is None or best["deltaE_mejor"] != best["deltaE_mejor"]:
        return {"modelo_asignado": None, "deltaE_mejor": np.nan, "resultado": "SIN_COLOR_EXTRAIDO"}
    resultado = "APROBADO" if best["deltaE_mejor"] <= threshold else "RECHAZADO"
    return {
        "modelo_asignado": best["modelo"], "hex_esperado": best["hex_esperado"],
        "deltaE_principal": best["deltaE_principal"], "deltaE_mejor": best["deltaE_mejor"],
        "resultado": resultado,
    }


def verify_against_specific_model(dominant_colors, modelo, threshold=12.0):
    """Compara contra UN modelo específico (útil para casos de prueba negativos deliberados)."""
    d = color_distance_to_model(dominant_colors, modelo)
    if d["deltaE_mejor"] != d["deltaE_mejor"]:
        return {**d, "modelo": modelo["modelo"], "resultado": "SIN_COLOR_EXTRAIDO"}
    resultado = "APROBADO" if d["deltaE_mejor"] <= threshold else "RECHAZADO"
    return {**d, "modelo": modelo["modelo"], "resultado": resultado}


def find_best_deltae_threshold(tp03_root, default=12.0):
    """
    Umbral ΔE76 que maximiza (tasa_aprobacion_positivo + tasa_rechazo_negativo)
    -- ver ``barrido_umbral_deltaE.csv`` de ``04_modulo3_color.ipynb``, Sección 4
    (caso positivo: modelo más cercano; caso negativo: segundo modelo más
    cercano). Mismo patrón que ``defects_yolo.find_best_conf_threshold()``
    para el Módulo 1: lee el umbral justificado empíricamente en vez de
    hardcodearlo en el pipeline de integración. Si aún no existe ese
    barrido, se usa ``default``.
    """
    sweep_csv = Path(tp03_root) / "results" / "modulo3" / "barrido_umbral_deltaE.csv"
    if not sweep_csv.exists():
        return default
    with open(sweep_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return default
    best = max(rows, key=lambda r: float(r["suma"]))
    return float(best["umbral_deltaE"])


# =====================================================================
# Visualización
# =====================================================================
def visualize_color_verification(img_bgr, mask, dominant_colors, verification, out_path: Path):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    color_mask, diag = t.refine_mask_for_color(img_bgr, mask)
    isolated = img_rgb.copy()
    isolated[color_mask == 0] = 255

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(img_rgb); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(isolated)
    axes[1].set_title(f"Píxeles usados\n{diag['color_mask_status']}"); axes[1].axis("off")

    palette = np.zeros((100, 320, 3), dtype=np.uint8)
    start = 0
    for c in dominant_colors:
        width = max(1, int(round(c["prop"] * palette.shape[1])))
        rgb = np.array(c["rgb"], dtype=np.uint8)
        palette[:, start:min(start + width, palette.shape[1]), :] = rgb
        start += width
    axes[2].imshow(palette)
    title = f"{verification.get('resultado', '?')} vs {verification.get('modelo_asignado') or verification.get('modelo')}"
    de = verification.get("deltaE_mejor", np.nan)
    if de == de:
        title += f" (ΔE={de:.1f})"
    axes[2].set_title(title)
    axes[2].axis("off")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
