"""
Pre-detection image preprocessing.

Webcam frames look very different from the model's training data
(DotNeuralNet was trained on book scans with reasonable lighting). Cameras
introduce:
  - uneven lighting / vignetting
  - low contrast (especially indoors)
  - colour cast from white balance issues
  - motion blur

CLAHE (Contrast-Limited Adaptive Histogram Equalisation) addresses the
first three by normalising local contrast in tiles, which makes the
embossed-dot shadows much more uniform across the frame. This is the
standard preprocessing step for OCR on real-world photos.

We deliberately keep the image in 3-channel (RGB) so YOLO sees the format
it expects, but apply CLAHE on the L channel of LAB colour space - this
enhances perceptual contrast without distorting hues.
"""
from __future__ import annotations

from PIL import Image

_HAS_CV2 = True
try:
    import cv2
    import numpy as np
except ImportError:
    _HAS_CV2 = False


def enhance(image: Image.Image, strength: float = 2.0) -> Image.Image:
    """
    Apply CLAHE contrast enhancement to a PIL image.

    Args:
        image: source PIL image (RGB or grayscale)
        strength: CLAHE clip limit. 1.0 = subtle, 2.0 = default (good for
            webcam Braille), 4.0 = aggressive. Higher values can amplify
            noise.

    Returns:
        Enhanced RGB PIL image. If cv2 is unavailable, returns the input
        unchanged - the system still works, just without preprocessing.
    """
    if not _HAS_CV2:
        return image

    rgb = image.convert("RGB")
    arr = np.array(rgb)

    # Convert RGB -> LAB. L channel is perceptual lightness.
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # 8x8 tile grid: small enough to handle uneven lighting across the
    # frame, large enough to preserve dot structure within a tile.
    clahe = cv2.createCLAHE(clipLimit=float(strength), tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    merged = cv2.merge([l_eq, a, b])
    rgb_out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_out)


def available() -> bool:
    """True if cv2 is installed and preprocessing actually does something."""
    return _HAS_CV2
