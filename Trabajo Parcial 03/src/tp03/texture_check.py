"""
Módulo 4 de TP03: control de patrón, textura y repetición.

TP02 solo calculó descriptores de textura genéricos a nivel de región
completa (LBP, Gabor, FFT, autocorrelación, simetría SSIM, vía
``tp02_reuse.texture_features``), sin: (1) selección específica de zonas de
textura/patrón, (2) un paso explícito de realce, (3) HOG, (4) periodicidad
por banda, (5) una métrica de alineamiento entre bandas (más allá de la
simetría izq-der), ni (6) una visualización comparativa regular-vs-irregular.
Este módulo cubre esos 6 puntos, con el enfoque híbrido **parches + bandas**
acordado con el usuario, construyendo sobre (sin reimplementar) las
funciones ya portadas: ``texture_features``, ``functional_seam_band``,
``contour_band``, ``entropy_from_hist``, ``autocorrelation_periodicity``.

Como no hay etiquetas humanas de "irregular", se usa un criterio automático
de **detección de anomalías por distancia estandarizada** (z-score medio
respecto a estadísticas ajustadas solo con ``split=="train"``, siguiendo el
protocolo anti-fuga de TP02): es un proxy heurístico, no una etiqueta real,
y así se documenta explícitamente en el notebook.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import tp02_reuse as t

PATCH_FEATURE_COLS = [
    "lbp_entropy", "lbp_uniformity", "hog_energy", "hog_var",
    "gabor_mean", "gabor_anisotropia", "orientacion_concentracion",
]


# =====================================================================
# 1. Selección de regiones: grilla de parches + bandas horizontales
# =====================================================================
def generate_patch_grid(region_mask, patch_size=96, stride=None, min_coverage=0.85, exclude_band=None,
                         max_exclude_frac=0.15):
    """
    Grilla de parches cuadrados no solapados sobre una región funcional,
    descartando los que no están mayormente dentro de la máscara o que
    caen sobre banda de costura/contorno externo (``exclude_band``, booleana,
    p.ej. de ``functional_seam_band``/``contour_band``).
    """
    stride = stride or patch_size
    bbox = t.mask_bbox(region_mask)
    if bbox is None:
        return []
    x1, y1, x2, y2 = bbox
    patches = []
    for y in range(y1, max(y1, y2 - patch_size) + 1, stride):
        for x in range(x1, max(x1, x2 - patch_size) + 1, stride):
            patch_mask = region_mask[y:y + patch_size, x:x + patch_size]
            if patch_mask.shape[0] < patch_size or patch_mask.shape[1] < patch_size:
                continue
            coverage = float(np.mean(patch_mask > 0))
            if coverage < min_coverage:
                continue
            if exclude_band is not None:
                band_patch = exclude_band[y:y + patch_size, x:x + patch_size]
                if float(np.mean(band_patch)) > max_exclude_frac:
                    continue
            patches.append({"x": int(x), "y": int(y), "size": int(patch_size), "coverage": coverage})
    return patches


def generate_horizontal_bands(region_mask, n_bands=8, min_coverage=0.5):
    """Divide la región en ``n_bands`` bandas horizontales apiladas, para periodicidad/alineamiento."""
    bbox = t.mask_bbox(region_mask)
    if bbox is None:
        return []
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    band_h = max(8, h // n_bands)
    bands = []
    for i in range(n_bands):
        by0 = y1 + i * band_h
        by1 = min(y2, by0 + band_h)
        if by1 - by0 < 8:
            continue
        band_mask = region_mask[by0:by1, x1:x2]
        coverage = float(np.mean(band_mask > 0))
        if coverage < min_coverage:
            continue
        bands.append({"index": i, "y0": int(by0), "y1": int(by1), "x0": int(x1), "x1": int(x2), "coverage": coverage})
    return bands


# =====================================================================
# 2. Realce de textura
# =====================================================================
def enhance_texture(gray):
    """CLAHE + realce paso-alto (unsharp masking) antes de extraer descriptores."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(eq, (0, 0), sigmaX=3)
    sharp = cv2.addWeighted(eq, 1.5, blur, -0.5, 0)
    return sharp


# =====================================================================
# 3. Descriptores por parche: LBP, HOG, Gabor, orientación dominante
# =====================================================================
def patch_descriptors(gray_patch_enhanced):
    from skimage.feature import hog, local_binary_pattern

    lbp = local_binary_pattern(gray_patch_enhanced, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), density=False)
    lbp_entropy = t.entropy_from_hist(lbp_hist)
    lbp_uniformity = float(np.sum((lbp_hist / (lbp_hist.sum() + 1e-9)) ** 2))

    hog_feat = hog(gray_patch_enhanced, orientations=9, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), feature_vector=True)
    hog_energy = float(np.mean(hog_feat ** 2))
    hog_var = float(np.var(hog_feat))

    thetas = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    gabor_resp_means = []
    for theta in thetas:
        kernel = cv2.getGaborKernel((17, 17), sigma=3.5, theta=theta, lambd=9.0, gamma=0.5, psi=0)
        resp = cv2.filter2D(gray_patch_enhanced.astype(np.float32), cv2.CV_32F, kernel)
        gabor_resp_means.append(float(np.mean(np.abs(resp))))
    gabor_mean = float(np.mean(gabor_resp_means))
    gabor_anisotropia = float(np.var(gabor_resp_means))

    gx = cv2.Sobel(gray_patch_enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_patch_enhanced, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    hist, bins = np.histogram(ang, bins=18, range=(0, 180), weights=mag)
    dom_bin = int(np.argmax(hist))
    orientacion = float((bins[dom_bin] + bins[dom_bin + 1]) / 2)
    orientacion_concentracion = float(hist[dom_bin] / (hist.sum() + 1e-9))

    return {
        "lbp_entropy": lbp_entropy, "lbp_uniformity": lbp_uniformity,
        "hog_energy": hog_energy, "hog_var": hog_var,
        "gabor_mean": gabor_mean, "gabor_anisotropia": gabor_anisotropia,
        "orientacion_dominante_grados": orientacion, "orientacion_concentracion": orientacion_concentracion,
    }


def compute_patch_table(img_bgr, region_masks, exclude_band=None, patch_size=96, stride=None):
    """Genera la tabla de parches (grilla + descriptores) para las 3 regiones funcionales de una imagen."""
    rows = []
    for region_name, region_mask in region_masks.items():
        patches = generate_patch_grid(region_mask, patch_size=patch_size, stride=stride, exclude_band=exclude_band)
        for p in patches:
            crop = img_bgr[p["y"]:p["y"] + p["size"], p["x"]:p["x"] + p["size"]]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            enhanced = enhance_texture(gray)
            desc = patch_descriptors(enhanced)
            rows.append({"region": region_name, **p, **desc})
    return rows


# =====================================================================
# 4-5. Periodicidad por banda + alineamiento entre bandas consecutivas
# =====================================================================
def band_profile(gray_enhanced, region_mask, band):
    y0, y1, x0, x1 = band["y0"], band["y1"], band["x0"], band["x1"]
    roi = gray_enhanced[y0:y1, x0:x1].astype(np.float32)
    m = region_mask[y0:y1, x0:x1] > 0
    if not np.any(m):
        return np.zeros(roi.shape[1], dtype=np.float32)
    roi_masked = np.where(m, roi, np.nan)
    profile = np.nanmean(roi_masked, axis=0)
    fill = np.nanmean(profile) if np.any(~np.isnan(profile)) else 0.0
    return np.nan_to_num(profile, nan=fill)


def band_alignment(profile_a, profile_b, max_shift_frac=0.15):
    """
    Correlación cruzada entre el perfil de una banda y el de la siguiente,
    devolviendo el desplazamiento (lag, px) que maximiza la correlación y el
    score de esa correlación. Un score bajo indica que la fila de tejido
    de una banda no se parece a la de la banda contigua -- posible
    desalineamiento o distorsión del patrón.
    """
    n = min(len(profile_a), len(profile_b))
    if n < 10:
        return {"alineamiento_shift_px": 0, "alineamiento_score": np.nan}
    a = profile_a[:n] - np.mean(profile_a[:n])
    b = profile_b[:n] - np.mean(profile_b[:n])
    max_shift = max(1, int(round(max_shift_frac * n)))
    best_shift, best_score = 0, -np.inf
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            aa, bb = a[shift:], b[:n - shift]
        else:
            aa, bb = a[:n + shift], b[-shift:]
        if len(aa) < 5:
            continue
        denom = (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-9)
        score = float(np.dot(aa, bb) / denom)
        if score > best_score:
            best_score, best_shift = score, shift
    return {"alineamiento_shift_px": int(best_shift), "alineamiento_score": float(best_score)}


def compute_band_table(img_bgr, region_masks, n_bands=8):
    """Genera la tabla de bandas (periodicidad + alineamiento con la banda siguiente) por región."""
    rows = []
    for region_name, region_mask in region_masks.items():
        bands = generate_horizontal_bands(region_mask, n_bands=n_bands)
        if not bands:
            continue
        bbox = t.mask_bbox(region_mask)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        crop = img_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        enhanced = enhance_texture(gray)
        enhanced_full = np.zeros(region_mask.shape, dtype=enhanced.dtype)
        enhanced_full[y1:y2, x1:x2] = enhanced

        profiles = [band_profile(enhanced_full, region_mask, b) for b in bands]
        for i, band in enumerate(bands):
            lag, score = t.autocorrelation_periodicity(profiles[i])
            row = {
                "region": region_name, "band_index": band["index"],
                "y0": band["y0"], "y1": band["y1"], "coverage": band["coverage"],
                "periodicidad_lag_px": lag, "periodicidad_score": score,
            }
            if i + 1 < len(profiles):
                align = band_alignment(profiles[i], profiles[i + 1])
                row.update(align)
            else:
                row.update({"alineamiento_shift_px": np.nan, "alineamiento_score": np.nan})
            rows.append(row)
    return rows


# =====================================================================
# 6. Índice de anomalía (proxy de "irregular"), ajustado train-only
# =====================================================================
def fit_patch_normalizer(df_train_patches, feature_cols=PATCH_FEATURE_COLS):
    stats = {}
    for col in feature_cols:
        vals = df_train_patches[col].replace([np.inf, -np.inf], np.nan).dropna()
        stats[col] = {"mean": float(vals.mean()) if len(vals) else 0.0,
                       "std": float(vals.std()) + 1e-9 if len(vals) else 1.0}
    return stats


def patch_anomaly_score(row, stats, feature_cols=PATCH_FEATURE_COLS):
    zs = []
    for col in feature_cols:
        v = row[col]
        if v != v:
            continue
        z = (v - stats[col]["mean"]) / stats[col]["std"]
        zs.append(abs(z))
    return float(np.mean(zs)) if zs else np.nan


def fit_anomaly_threshold(df_train_patches, stats, feature_cols=PATCH_FEATURE_COLS, percentile=90):
    scores = df_train_patches.apply(lambda r: patch_anomaly_score(r, stats, feature_cols), axis=1)
    scores = scores.dropna()
    return float(np.percentile(scores, percentile)) if len(scores) else np.nan


# =====================================================================
# Visualización: parches regulares vs irregulares sobre la imagen
# =====================================================================
def visualize_regular_vs_irregular(img_bgr, df_patches_img, out_path: Path, anomaly_col="anomaly_score",
                                    threshold=None):
    vis = img_bgr.copy()
    for _, row in df_patches_img.iterrows():
        x, y, size = int(row["x"]), int(row["y"]), int(row["size"])
        is_irregular = bool(row.get("es_irregular", False))
        color = (0, 0, 255) if is_irregular else (0, 200, 0)
        cv2.rectangle(vis, (x, y), (x + size, y + size), color, 2)
    if threshold is not None:
        cv2.putText(vis, f"umbral anomalia={threshold:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2, cv2.LINE_AA)
    t.imwrite(out_path, vis)
    return vis
