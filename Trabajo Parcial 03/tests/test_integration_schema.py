from pathlib import Path

import numpy as np
import pytest

from tp03 import integration as integ

TP03_ROOT = Path(__file__).resolve().parents[1]
TP02_ROOT = TP03_ROOT.parent / "Trabajo Parcial 02"


def test_decide_global_rechazado_if_defectos_rechazado():
    assert integ.decide_global("RECHAZADO", "APROBADO", "APROBADO", "APROBADO") == "RECHAZADO"


def test_decide_global_rechazado_if_color_rechazado():
    assert integ.decide_global("APROBADO", "APROBADO", "RECHAZADO", "APROBADO") == "RECHAZADO"


def test_decide_global_pendiente_if_any_sin_evaluar():
    assert integ.decide_global("SIN_EVALUAR", "APROBADO", "APROBADO", "APROBADO") == "PENDIENTE"
    assert integ.decide_global("APROBADO", "APROBADO", "APROBADO", "SIN_EVALUAR") == "PENDIENTE"


def test_decide_global_observado_if_any_observado_no_rechazo():
    assert integ.decide_global("APROBADO", "OBSERVADO", "APROBADO", "APROBADO") == "OBSERVADO"


def test_decide_global_aprobado_if_all_aprobado():
    assert integ.decide_global("APROBADO", "APROBADO", "APROBADO", "APROBADO") == "APROBADO"


def test_decide_defectos_none_summary_is_sin_evaluar():
    assert integ._decide_defectos(integ.dy.no_model_summary()) == "SIN_EVALUAR"


def test_decide_defectos_zero_is_aprobado():
    summary = {"huecos_detectados": 0, "puntoscorridos_detectados": 0, "defectos_detectados_total": 0}
    assert integ._decide_defectos(summary) == "APROBADO"


def test_decide_defectos_positive_is_rechazado():
    summary = {"huecos_detectados": 2, "puntoscorridos_detectados": 0, "defectos_detectados_total": 2}
    assert integ._decide_defectos(summary) == "RECHAZADO"


def test_decide_patron_nan_is_sin_evaluar():
    assert integ._decide_patron(np.nan) == "SIN_EVALUAR"


def test_decide_patron_threshold():
    assert integ._decide_patron(5.0) == "APROBADO"
    assert integ._decide_patron(25.0) == "OBSERVADO"


@pytest.mark.skipif(not TP02_ROOT.exists(), reason="Carpeta 'Trabajo Parcial 02' no encontrada")
def test_process_image_schema_on_real_sample():
    split, stem = "train", "img_20260423_183358_jpg.rf.09684d89ec1ae536a1125b76182a51a0"
    img_path = TP02_ROOT / "dataset_original" / split / "images" / f"{stem}.jpg"

    row, structured_text = integ.process_image(img_path, "img_test", split)

    assert set(integ.INTEGRATION_CSV_COLUMNS) == set(row.keys())
    assert row["resultado_defectos"] == "SIN_EVALUAR"  # sin detector -> no evaluado
    assert row["resultado_dimensional"] in {"APROBADO", "OBSERVADO"}
    assert row["resultado_color"] in {"APROBADO", "RECHAZADO", "SIN_REFERENCIA", "SIN_COLOR_EXTRAIDO"}
    assert row["resultado_patron"] == "SIN_EVALUAR"  # sin texture_stats/threshold -> no evaluado

    expected_global = integ.decide_global(
        row["resultado_defectos"], row["resultado_dimensional"], row["resultado_color"], row["resultado_patron"]
    )
    assert row["resultado_global"] == expected_global
    assert row["resultado_global"] == "PENDIENTE"  # porque defectos y patron quedaron SIN_EVALUAR

    assert "Modulo 1 - Defectos:" in structured_text
    assert "Modulo 2 - Medidas:" in structured_text
    assert "Modulo 3 - Color:" in structured_text
    assert "Modulo 4 - Patron/Textura:" in structured_text
    assert "Resultado global:" in structured_text
