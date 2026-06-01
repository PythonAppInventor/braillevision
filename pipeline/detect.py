"""
YOLOv8 Braille symbol detector.

Wraps the pre-trained DotNeuralNet YOLOv8 model
(https://github.com/snoop2head/DotNeuralNet, MIT licensed) so the rest of the
codebase doesn't need to know about Ultralytics internals.

The model emits one detection per Braille cell with a class name like '110100'
where each of the six characters is a bit indicating whether dots 1-6 are
raised. The Unicode mapping table (braille_map.json) is also from DotNeuralNet.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# Defer YOLO import until first call so the module is cheap to import.
_model = None
_model_path: Optional[Path] = None


@dataclass
class Detection:
    """One detected Braille cell."""
    x: float          # center-x in pixels
    y: float          # center-y in pixels
    w: float          # bbox width in pixels
    h: float          # bbox height in pixels
    confidence: float # 0..1
    pattern: str      # six-bit dot pattern, e.g. '100100'

    @property
    def left(self) -> float:
        return self.x - self.w / 2

    @property
    def top(self) -> float:
        return self.y - self.h / 2

    @property
    def right(self) -> float:
        return self.x + self.w / 2

    @property
    def bottom(self) -> float:
        return self.y + self.h / 2


def load_model(weights_path: str | Path) -> None:
    """Eagerly load the YOLO model. Call once at app startup."""
    global _model, _model_path
    from ultralytics import YOLO  # heavy import

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLO weights not found at {weights_path}. "
            "Run setup_mac.sh or copy yolov8_braille.pt from DotNeuralNet/weights/."
        )

    log.info("Loading YOLO model from %s", weights_path)
    _model = YOLO(str(weights_path))
    _model_path = weights_path
    # Warm up with a tiny dummy image so first real request isn't slow.
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _model.predict(dummy, conf=0.5, verbose=False)
    log.info("Model loaded. %d classes.", len(_model.names))


def is_loaded() -> bool:
    return _model is not None


def detect(
    image: Image.Image,
    conf_threshold: float = 0.15,
    augment: bool = False,
    imgsz: int | None = None,
) -> List[Detection]:
    """
    Run Braille symbol detection on a PIL image.

    Args:
        image: input image (any size; model resizes internally).
        conf_threshold: minimum confidence for detections. 0.15 is the
            DotNeuralNet default and works well for clean book scans; raise
            to 0.25-0.35 for noisy webcam input to reduce false positives.
        augment: enable test-time augmentation. Runs inference at multiple
            scales and flips, merges results. ~3-4x slower but consistently
            higher recall. Use for snapshot mode; leave off for live mode.
        imgsz: YOLO input resolution. Default 640 is fine for close-up
            photos where each Braille cell is 30+ pixels wide. For distant
            shots (e.g. a Braille book page held a foot from the camera)
            use 1280 or higher so individual dots have enough pixels to
            be detected. Higher = slower (roughly quadratic in pixel count).

    Returns:
        Flat list of Detection objects in arbitrary order
        (use pipeline.sort.into_reading_order to sort).
    """
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # When in "high accuracy" mode (TTA on), bump resolution too. Most
    # of the recall improvement from "high accuracy" actually comes from
    # the resolution increase, not the test-time augmentation itself,
    # because small distant Braille cells are the dominant failure mode.
    if imgsz is None:
        imgsz = 1280 if augment else 640

    results = _model.predict(
        image, conf=conf_threshold, augment=augment, imgsz=imgsz, verbose=False
    )
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return []

    xywh = boxes.xywh.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)

    detections: List[Detection] = []
    for (x, y, w, h), c, cid in zip(xywh, confs, cls_ids):
        detections.append(
            Detection(
                x=float(x), y=float(y), w=float(w), h=float(h),
                confidence=float(c),
                pattern=_model.names[int(cid)],
            )
        )
    return detections
