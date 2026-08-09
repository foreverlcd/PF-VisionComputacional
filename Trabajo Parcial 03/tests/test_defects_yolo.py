from pathlib import Path

from tp03 import defects_yolo as dy

TP03_ROOT = Path(__file__).resolve().parents[1]


def test_find_trained_weights_none_when_not_trained_yet(tmp_path):
    assert dy.find_trained_weights(tmp_path) is None


def test_find_trained_weights_finds_existing_file(tmp_path):
    weights_dir = tmp_path / "results" / "modulo1" / "entrenamientos" / "config_A" / "weights"
    weights_dir.mkdir(parents=True)
    weights_file = weights_dir / "best.pt"
    weights_file.write_bytes(b"fake weights")

    found = dy.find_trained_weights(tmp_path)
    assert found == weights_file


def test_summarize_detections_counts_by_class():
    detections = [
        {"clase": "huecos", "confianza": 0.9, "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 1, "bbox_y2": 1},
        {"clase": "huecos", "confianza": 0.8, "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 1, "bbox_y2": 1},
        {"clase": "puntoscorridos", "confianza": 0.7, "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 1, "bbox_y2": 1},
    ]
    out = dy.summarize_detections(detections)
    assert out == {"huecos_detectados": 2, "puntoscorridos_detectados": 1, "defectos_detectados_total": 3}


def test_summarize_detections_empty():
    out = dy.summarize_detections([])
    assert out == {"huecos_detectados": 0, "puntoscorridos_detectados": 0, "defectos_detectados_total": 0}


def test_no_model_summary_has_none_values():
    out = dy.no_model_summary()
    assert set(out.keys()) == {"huecos_detectados", "puntoscorridos_detectados", "defectos_detectados_total"}
    assert all(v is None for v in out.values())
