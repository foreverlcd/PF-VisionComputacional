from pathlib import Path

import cv2
import numpy as np
import pytest

from tp03 import color_check as c
from tp03 import tp02_reuse as t

TP03_ROOT = Path(__file__).resolve().parents[1]
TP02_ROOT = TP03_ROOT.parent / "Trabajo Parcial 02"


def _fake_color(rgb, prop, lab=None):
    if lab is None:
        rgb01 = np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
        from skimage.color import rgb2lab
        lab = rgb2lab(rgb01).reshape(3)
    return {
        "rgb": tuple(int(v) for v in rgb), "hex": t.rgb_to_hex(np.array(rgb)),
        "prop": prop, "lab_L_cv2": float(lab[0]), "lab_A_cv2": float(lab[1]), "lab_B_cv2": float(lab[2]),
    }


def test_colors_overlap_green_background_flags_green():
    colors = [_fake_color((40, 180, 60), 0.7), _fake_color((200, 30, 30), 0.3)]
    suspicious = c.colors_overlap_green_background(colors, min_prop=0.05)
    assert len(suspicious) == 1
    assert suspicious[0]["rgb"] == (40, 180, 60)


def test_colors_overlap_green_background_ignores_low_prop():
    colors = [_fake_color((40, 180, 60), 0.02), _fake_color((200, 30, 30), 0.98)]
    suspicious = c.colors_overlap_green_background(colors, min_prop=0.05)
    assert suspicious == []


def test_colors_overlap_green_background_no_false_positive_on_gray():
    colors = [_fake_color((90, 90, 95), 0.6), _fake_color((30, 30, 35), 0.4)]
    suspicious = c.colors_overlap_green_background(colors, min_prop=0.05)
    assert suspicious == []


def test_build_reference_table_recovers_separated_clusters():
    rng = np.random.default_rng(0)
    red = [_fake_color((200 + int(rng.integers(-3, 3)), 20, 20), 0.9) for _ in range(10)]
    blue = [_fake_color((20, 20, 200 + int(rng.integers(-3, 3))), 0.9) for _ in range(10)]
    items = [{"id_imagen": f"r{i}", "colors": [col]} for i, col in enumerate(red)]
    items += [{"id_imagen": f"b{i}", "colors": [col]} for i, col in enumerate(blue)]

    reference_table, labels = c.build_reference_table(items, n_models=2, seed=42)
    assert len(reference_table) == 2
    for modelo in reference_table:
        assert modelo["hex_esperado"].startswith("#")
        assert len(modelo["hex_esperado"]) == 7

    # las primeras 10 (rojas) deben quedar en un cluster distinto de las últimas 10 (azules)
    assert len(set(labels[:10])) == 1
    assert len(set(labels[10:])) == 1
    assert labels[0] != labels[10]


def test_verify_color_assigns_nearest_and_thresholds():
    modelo_rojo = {"modelo": "Modelo_ROJO", "hex_esperado": "#c81414", "lab_L": 45.0, "lab_A": 60.0, "lab_B": 45.0}
    modelo_azul = {"modelo": "Modelo_AZUL", "hex_esperado": "#1414c8", "lab_L": 30.0, "lab_A": 55.0, "lab_B": -70.0}
    reference_table = [modelo_rojo, modelo_azul]

    rojo_extraido = [_fake_color((200, 20, 20), 0.9)]
    out = c.verify_color(rojo_extraido, reference_table, threshold=15.0)
    assert out["modelo_asignado"] == "Modelo_ROJO"
    assert out["resultado"] == "APROBADO"

    out_umbral_estricto = c.verify_color(rojo_extraido, reference_table, threshold=0.5)
    assert out_umbral_estricto["resultado"] == "RECHAZADO"


def test_verify_against_specific_model_negative_case():
    modelo_azul = {"modelo": "Modelo_AZUL", "hex_esperado": "#1414c8", "lab_L": 30.0, "lab_A": 55.0, "lab_B": -70.0}
    rojo_extraido = [_fake_color((200, 20, 20), 0.9)]
    out = c.verify_against_specific_model(rojo_extraido, modelo_azul, threshold=15.0)
    assert out["resultado"] == "RECHAZADO"
    assert out["deltaE_mejor"] > 15.0


def test_color_distance_zero_for_identical_lab():
    modelo = {"modelo": "M", "lab_L": 50.0, "lab_A": 10.0, "lab_B": -5.0}
    color = [{"lab_L_cv2": 50.0, "lab_A_cv2": 10.0, "lab_B_cv2": -5.0, "prop": 1.0}]
    d = c.color_distance_to_model(color, modelo)
    assert d["deltaE_mejor"] == pytest.approx(0.0, abs=1e-6)
    assert d["deltaE_principal"] == pytest.approx(0.0, abs=1e-6)


def test_find_best_deltae_threshold_returns_default_when_missing(tmp_path):
    assert c.find_best_deltae_threshold(tmp_path, default=12.0) == 12.0


def test_find_best_deltae_threshold_picks_max_suma(tmp_path):
    modulo3 = tmp_path / "results" / "modulo3"
    modulo3.mkdir(parents=True)
    (modulo3 / "barrido_umbral_deltaE.csv").write_text(
        "umbral_deltaE,tasa_aprobacion_positivo,tasa_rechazo_negativo,suma\n"
        "5,0.60,0.99,1.59\n"
        "9,0.91,0.97,1.88\n"
        "15,0.99,0.70,1.69\n",
        encoding="utf-8",
    )
    assert c.find_best_deltae_threshold(tmp_path) == 9.0


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
def test_extract_dominant_colors_avoids_green_background_on_clean_sample():
    split, stem = "train", "img_20260423_183358_jpg.rf.09684d89ec1ae536a1125b76182a51a0"
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"
    mask_path = TP02_ROOT / "mascaras" / split / f"{stem.replace('.', '_')}_mask.png"
    img = t.imread_bgr(img_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    colors, diag = c.extract_dominant_colors(img, mask)
    assert len(colors) > 0
    assert diag["color_mask_status"] in ("strict_no_connected_background", "relaxed_no_connected_background")

    suspicious = c.colors_overlap_green_background(colors, min_prop=0.05)
    assert suspicious == [], f"Colores dominantes contaminados con fondo verde: {suspicious}"
