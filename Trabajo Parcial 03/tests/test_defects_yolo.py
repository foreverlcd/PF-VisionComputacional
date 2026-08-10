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


def test_find_trained_weights_prefers_best_recall_config(tmp_path):
    modulo1 = tmp_path / "results" / "modulo1"
    for cfg, recall in [("A", "0.31"), ("B", "0.68")]:
        weights_dir = modulo1 / "entrenamientos" / f"config_{cfg}" / "weights"
        weights_dir.mkdir(parents=True)
        (weights_dir / "best.pt").write_bytes(f"fake weights {cfg}".encode())

    modulo1.mkdir(parents=True, exist_ok=True)
    (modulo1 / "comparacion_configuraciones.csv").write_text(
        "config,recall\nA,0.31\nB,0.68\n", encoding="utf-8"
    )

    found = dy.find_trained_weights(tmp_path)
    assert found == modulo1 / "entrenamientos" / "config_B" / "weights" / "best.pt"


def test_find_best_conf_threshold_returns_default_when_missing(tmp_path):
    assert dy.find_best_conf_threshold(tmp_path, default=0.25) == 0.25


def test_find_best_conf_threshold_picks_max_f1(tmp_path):
    modulo1 = tmp_path / "results" / "modulo1"
    modulo1.mkdir(parents=True)
    (modulo1 / "barrido_umbral_confianza.csv").write_text(
        "umbral_confianza,precision,recall,f1\n0.1,0.5,0.5,0.5\n0.2,0.6,0.6,0.6\n0.3,0.4,0.4,0.4\n",
        encoding="utf-8",
    )
    assert dy.find_best_conf_threshold(tmp_path) == 0.2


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
