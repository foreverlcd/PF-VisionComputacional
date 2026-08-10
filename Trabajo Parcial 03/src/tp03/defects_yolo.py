"""
Módulo 1 de TP03: helpers de detección de huecos/puntos corridos (YOLOv8).

El entrenamiento real corre localmente en GPU
(``notebooks/02b_modulo1_train_eval_gpu.ipynb`` -- este equipo sí tiene una
GPU NVIDIA con CUDA funcional). ``02c_modulo1_colab_train_eval_alternativa.ipynb``
queda documentado como alternativa por si alguien reproduce este trabajo sin
GPU local. Este módulo solo da la interfaz de **inferencia** que usa
``integration.py``: carga los pesos entrenados (si ya existen) y produce
detecciones en un formato estándar reusable por el pipeline. Si los pesos
todavía no están disponibles, se degrada de forma explícita en vez de
fallar o inventar resultados.
"""

from __future__ import annotations

import csv
from pathlib import Path

DEFAULT_WEIGHTS_CANDIDATES = [
    "results/modulo1/entrenamientos/config_A/weights/best.pt",
    "results/modulo1/entrenamientos/config_B/weights/best.pt",
]


def find_trained_weights(tp03_root: Path):
    """
    Devuelve los pesos entrenados a usar, o ``None`` si aún no se entrenó
    nada.

    Prioridad: si existe ``results/modulo1/comparacion_configuraciones.csv``
    (generado por ``02b_modulo1_train_eval_gpu.ipynb``), se usan los pesos de
    la configuración con **mayor Recall** -- la métrica prioritaria de este
    módulo según el PDF, no necesariamente la primera entrenada. Si no
    existe ese CSV pero sí hay pesos sueltos (p. ej. bajados de Colab), se
    usa el primero encontrado en ``DEFAULT_WEIGHTS_CANDIDATES`` como respaldo.
    """
    tp03_root = Path(tp03_root)
    comparison_csv = tp03_root / "results" / "modulo1" / "comparacion_configuraciones.csv"
    if comparison_csv.exists():
        with open(comparison_csv, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("recall")]
        if rows:
            best = max(rows, key=lambda r: float(r["recall"]))
            weights = (tp03_root / "results" / "modulo1" / "entrenamientos"
                       / f"config_{best['config']}" / "weights" / "best.pt")
            if weights.exists():
                return weights

    for rel in DEFAULT_WEIGHTS_CANDIDATES:
        p = tp03_root / rel
        if p.exists():
            return p
    return None


def find_best_conf_threshold(tp03_root: Path, default=0.25):
    """
    Umbral de confianza de mejor F1 (ver ``barrido_umbral_confianza.csv`` de
    ``02b_modulo1_train_eval_gpu.ipynb``, Sección 4). Si aún no existe ese
    barrido, se usa ``default``.
    """
    sweep_csv = Path(tp03_root) / "results" / "modulo1" / "barrido_umbral_confianza.csv"
    if not sweep_csv.exists():
        return default
    with open(sweep_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return default
    best = max(rows, key=lambda r: float(r["f1"]))
    return float(best["umbral_confianza"])


class DefectDetector:
    """Envoltorio delgado sobre ``ultralytics.YOLO`` para inferencia dentro del pipeline de integración."""

    def __init__(self, weights_path, conf_threshold=0.25, class_names=("huecos", "puntoscorridos")):
        from ultralytics import YOLO  # import perezoso: no es dependencia local, solo se usa si hay pesos

        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.class_names = list(class_names)
        self.model = YOLO(str(self.weights_path))

    def predict(self, img_bgr):
        """Devuelve lista de detecciones {clase, confianza, bbox_x1..y2} sobre una imagen BGR ya cargada."""
        result = self.model.predict(img_bgr, conf=self.conf_threshold, verbose=False)[0]
        detections = []
        if result.boxes is not None and len(result.boxes):
            for box, cls, conf in zip(
                result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()
            ):
                cls_id = int(cls)
                detections.append({
                    "clase": self.class_names[cls_id] if cls_id < len(self.class_names) else f"clase_{cls_id}",
                    "confianza": float(conf),
                    "bbox_x1": float(box[0]), "bbox_y1": float(box[1]),
                    "bbox_x2": float(box[2]), "bbox_y2": float(box[3]),
                })
        return detections


def summarize_detections(detections):
    """Resume una lista de detecciones a conteos por clase + total, para la salida estructurada del pipeline."""
    huecos = sum(1 for d in detections if d["clase"] == "huecos")
    puntoscorridos = sum(1 for d in detections if d["clase"] == "puntoscorridos")
    return {
        "huecos_detectados": huecos,
        "puntoscorridos_detectados": puntoscorridos,
        "defectos_detectados_total": len(detections),
    }


def no_model_summary():
    """Salida por defecto cuando aún no hay pesos entrenados (antes de correr 02b en Colab)."""
    return {
        "huecos_detectados": None,
        "puntoscorridos_detectados": None,
        "defectos_detectados_total": None,
    }
