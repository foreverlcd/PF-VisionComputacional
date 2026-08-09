"""
Prueba de paridad: valida que las funciones portadas en ``src/tp03/tp02_reuse.py``
reproducen exactamente (IoU >= 0.98) las máscaras y regiones funcionales que
el notebook de TP02 ya calculó y guardó en disco.

Esto es la base de todo TP03: si el port no es fiel, ningún módulo posterior
(dimensional, color, textura) es confiable, porque todos parten de la máscara
y la partición cuerpo/manga_izq/manga_der.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

TP03_ROOT = Path(__file__).resolve().parents[1]
TP02_ROOT = TP03_ROOT.parent / "Trabajo Parcial 02"

sys.path.insert(0, str(TP03_ROOT / "src"))
from tp03 import tp02_reuse as t  # noqa: E402

SAMPLE_IMAGES = [
    ("train", "img_20260423_192948_jpg.rf.01ee61a28aeb4632bd06b6f89379db77"),
    ("train", "img_20260423_190113_jpg.rf.681369317f10f44a5abe28041c0e7257"),
    ("valid", "img_20260423_183812_jpg.rf.db0d896804125929bacb3f67a1088b5a"),
    ("valid", "img_20260423_191913_jpg.rf.2ec927996473ebf273d3ff00a135cd86"),
    ("test", "img_20260423_183917_jpg.rf.8ca7cc5e876564b4b931d5ee07f06be7"),
    ("test", "img_20260423_192834_jpg.rf.6fb3a0bd908f25d5ed1ae28cd37e21a9"),
]


def _iou(a, b):
    inter = np.sum((a > 0) & (b > 0))
    union = np.sum((a > 0) | (b > 0))
    return inter / union if union else 1.0


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
@pytest.mark.parametrize("split,stem", SAMPLE_IMAGES)
def test_segment_garment_matches_tp02_mask(split, stem):
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    assert img_path.exists(), f"Falta imagen de muestra: {img_path}"
    assert mask_path.exists(), f"Falta máscara TP02 de referencia: {mask_path}"

    img = t.imread_bgr(img_path)
    mask_new, method = t.segment_garment(img)
    mask_old = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    iou = _iou(mask_new, mask_old)
    assert iou >= 0.98, f"IoU={iou:.4f} contra máscara TP02 ({method=}) por debajo del umbral"


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
@pytest.mark.parametrize("split,stem", SAMPLE_IMAGES)
def test_partition_regions_matches_tp02_crops(split, stem):
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    img = t.imread_bgr(img_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    region_masks = t.partition_regions(mask)
    image_id = t.sanitize_id(f"{stem}.jpg")

    for region in ["cuerpo", "manga_izquierda", "manga_derecha"]:
        rmask = region_masks[region]
        old_crop_path = TP02_ROOT / "regiones_funcionales" / region / f"{split}_{image_id}_{region}.jpg"
        assert old_crop_path.exists(), f"Falta recorte TP02 de referencia: {old_crop_path}"

        new_crop = t.crop_to_mask_bbox(img, rmask, pad=8, background=255)
        old_crop = t.imread_bgr(old_crop_path)

        assert new_crop is not None, f"Región {region} vacía en el port (TP02 sí la generó)"
        # Tolerancia de +-2px por redondeos JPEG/recompresión, no por lógica distinta.
        assert abs(new_crop.shape[0] - old_crop.shape[0]) <= 2
        assert abs(new_crop.shape[1] - old_crop.shape[1]) <= 2


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
def test_geometric_features_reproduces_tp02_csv():
    import pandas as pd

    csv_path = TP02_ROOT / "caracteristicas" / "caracteristicas_geometricas.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)

    for split, stem in SAMPLE_IMAGES[:3]:
        image_id = t.sanitize_id(f"{stem}.jpg")
        row = df[(df["id_imagen"] == image_id) & (df["split"] == split) & (df["region"] == "prenda_completa")]
        assert len(row) == 1, f"No se encontró fila prenda_completa para {image_id}/{split} en el CSV de TP02"
        row = row.iloc[0]

        img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
        mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
        img = t.imread_bgr(img_path)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        method = "green_hsv_fast"
        feats = t.geometric_features(mask, image_id, split, region="prenda_completa", method=method)

        assert feats["area_prenda_px2"] == pytest.approx(row["area_prenda_px2"], rel=1e-6)
        assert feats["bbox_w_px"] == row["bbox_w_px"]
        assert feats["bbox_h_px"] == row["bbox_h_px"]
