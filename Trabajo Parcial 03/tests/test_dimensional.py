from pathlib import Path

import cv2
import numpy as np
import pytest

from tp03 import dimensional as d
from tp03 import tp02_reuse as t

TP03_ROOT = Path(__file__).resolve().parents[1]
TP02_ROOT = TP03_ROOT.parent / "Trabajo Parcial 02"

SAMPLES = [
    ("train", "img_20260423_192948_jpg.rf.01ee61a28aeb4632bd06b6f89379db77"),
    ("valid", "img_20260423_183812_jpg.rf.db0d896804125929bacb3f67a1088b5a"),
    ("test", "img_20260423_183917_jpg.rf.8ca7cc5e876564b4b931d5ee07f06be7"),
]


def test_row_widths_synthetic():
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[2:5, 5:15] = 255  # fila 2-4: ancho 10 (x 5..14)
    widths, first_x, last_x = d.row_widths(mask)
    assert widths[3] == 10
    assert first_x[3] == 5
    assert last_x[3] == 14
    assert widths[0] == 0


def test_column_heights_synthetic():
    mask = np.zeros((20, 10), dtype=np.uint8)
    mask[3:9, 2:6] = 255  # columnas 2-5: alto 6 (y 3..8)
    heights, first_y, last_y = d.column_heights(mask)
    assert heights[3] == 6
    assert first_y[3] == 3
    assert last_y[3] == 8
    assert heights[0] == 0


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
@pytest.mark.parametrize("split,stem", SAMPLES)
def test_measure_garment_sanity_on_real_images(split, stem):
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    out = d.measure_garment(mask)
    assert out is not None, f"measure_garment devolvió None para {stem}"
    measures, debug = out

    # Las medidas base deben ser positivas y finitas.
    for key in ["largo_total_px", "ancho_pecho_px", "largo_manga_izq_px", "largo_manga_der_px"]:
        assert measures[key] == measures[key], f"{key} es NaN para {stem}"
        assert measures[key] > 0, f"{key} <= 0 para {stem}"

    # El pecho debe ser claramente más ancho que el puño (sanity anatómica).
    if measures["ancho_puno_px"] == measures["ancho_puno_px"]:
        assert measures["ancho_pecho_px"] > measures["ancho_puno_px"]

    # Simetría aproximada entre mangas: no deberían diferir en más de ~35%
    # (la prenda está laid-flat simétrica; TP02 ya reporta el modelo de
    # partición como aproximado, así que se deja margen).
    li, ld = measures["largo_manga_izq_px"], measures["largo_manga_der_px"]
    assert abs(li - ld) / max(li, ld) < 0.35, f"Asimetría de mangas excesiva en {stem}: {li:.1f} vs {ld:.1f}"


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
def test_visualize_measurements_writes_file(tmp_path):
    split, stem = SAMPLES[0]
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    img = t.imread_bgr(img_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    measures, debug = d.measure_garment(mask)
    out_path = tmp_path / "vis.jpg"
    d.visualize_measurements(img, mask, measures, debug, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0
