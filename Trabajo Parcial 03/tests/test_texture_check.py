from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from tp03 import texture_check as tx
from tp03 import tp02_reuse as t

TP03_ROOT = Path(__file__).resolve().parents[1]
TP02_ROOT = TP03_ROOT.parent / "Trabajo Parcial 02"


def test_generate_patch_grid_excludes_low_coverage():
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[:, :] = 255
    mask[:60, :60] = 0  # esquina vacía: el primer parche (0,0) no debe pasar min_coverage
    patches = tx.generate_patch_grid(mask, patch_size=96, min_coverage=0.85)
    for p in patches:
        assert p["coverage"] >= 0.85
    xs_ys = {(p["x"], p["y"]) for p in patches}
    assert (0, 0) not in xs_ys


def test_generate_patch_grid_excludes_seam_band():
    mask = np.full((200, 200), 255, dtype=np.uint8)
    band = np.zeros((200, 200), dtype=bool)
    band[:, 50:150] = True  # banda vertical ancha "de costura" que cubre >15% de cada parche de la columna

    patches_sin_banda = tx.generate_patch_grid(mask, patch_size=96, stride=96, min_coverage=0.85)
    patches_con_banda = tx.generate_patch_grid(mask, patch_size=96, stride=96, min_coverage=0.85, exclude_band=band)

    assert len(patches_con_banda) < len(patches_sin_banda)
    for p in patches_con_banda:
        band_patch = band[p["y"]:p["y"] + p["size"], p["x"]:p["x"] + p["size"]]
        assert float(np.mean(band_patch)) <= 0.15


def test_generate_horizontal_bands_covers_region():
    mask = np.full((400, 100), 255, dtype=np.uint8)
    bands = tx.generate_horizontal_bands(mask, n_bands=8)
    assert len(bands) == 8
    for b in bands:
        assert b["y1"] > b["y0"]
        assert b["coverage"] > 0.9


def test_enhance_texture_preserves_shape_and_dtype():
    gray = (np.random.default_rng(0).random((96, 96)) * 255).astype(np.uint8)
    out = tx.enhance_texture(gray)
    assert out.shape == gray.shape
    assert out.dtype == np.uint8


def test_patch_descriptors_reasonable_ranges():
    rng = np.random.default_rng(1)
    checker = (np.indices((96, 96)).sum(axis=0) % 16 < 8).astype(np.uint8) * 255
    desc = tx.patch_descriptors(checker)
    assert desc["lbp_entropy"] >= 0
    assert 0 <= desc["lbp_uniformity"] <= 1
    assert desc["hog_energy"] >= 0
    assert desc["hog_var"] >= 0
    assert desc["gabor_mean"] >= 0
    assert 0 <= desc["orientacion_dominante_grados"] < 180
    assert 0 <= desc["orientacion_concentracion"] <= 1


def test_band_alignment_identical_profiles_score_near_one():
    rng = np.random.default_rng(2)
    profile = rng.normal(size=200)
    out = tx.band_alignment(profile, profile.copy())
    assert out["alineamiento_shift_px"] == 0
    assert out["alineamiento_score"] == pytest.approx(1.0, abs=1e-6)


def test_band_alignment_detects_known_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(size=300)
    shift_true = 7
    shifted = np.roll(base, shift_true)
    out = tx.band_alignment(base, shifted, max_shift_frac=0.2)
    # el shift que mejor correlaciona base[shift:] con shifted[:n-shift] debe rondar -shift_true
    assert abs(out["alineamiento_shift_px"] + shift_true) <= 2
    assert out["alineamiento_score"] > 0.8


def test_patch_anomaly_score_flags_clear_outlier():
    rng = np.random.default_rng(4)
    n = 200
    normal = pd.DataFrame({
        "lbp_entropy": rng.normal(2.0, 0.1, n),
        "lbp_uniformity": rng.normal(0.3, 0.02, n),
        "hog_energy": rng.normal(0.05, 0.01, n),
        "hog_var": rng.normal(0.01, 0.002, n),
        "gabor_mean": rng.normal(10.0, 1.0, n),
        "gabor_anisotropia": rng.normal(1.0, 0.1, n),
        "orientacion_concentracion": rng.normal(0.4, 0.05, n),
    })
    stats = tx.fit_patch_normalizer(normal)
    threshold = tx.fit_anomaly_threshold(normal, stats, percentile=90)

    outlier_row = normal.iloc[0].copy()
    outlier_row["lbp_entropy"] = 10.0
    outlier_row["gabor_mean"] = 80.0
    score_outlier = tx.patch_anomaly_score(outlier_row, stats)

    normal_row = normal.iloc[1]
    score_normal = tx.patch_anomaly_score(normal_row, stats)

    assert score_outlier > threshold
    assert score_normal <= threshold
    assert score_outlier > score_normal


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
def test_compute_patch_and_band_tables_on_real_image():
    split, stem = "train", "img_20260423_183358_jpg.rf.09684d89ec1ae536a1125b76182a51a0"
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    img = t.imread_bgr(img_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    region_masks = t.partition_regions(mask)
    seam_band = t.functional_seam_band(mask, region_masks)

    patch_rows = tx.compute_patch_table(img, region_masks, exclude_band=seam_band, patch_size=96)
    assert len(patch_rows) > 0
    for row in patch_rows:
        assert row["size"] == 96
        assert row["coverage"] >= 0.85
        for col in tx.PATCH_FEATURE_COLS:
            assert col in row

    band_rows = tx.compute_band_table(img, region_masks, n_bands=8)
    assert len(band_rows) > 0
    regions_present = {r["region"] for r in band_rows}
    assert regions_present <= {"cuerpo", "manga_izquierda", "manga_derecha"}
