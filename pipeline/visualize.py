"""
Draw detected Braille cells as colored bounding boxes on the source image.

This is the visual that judges and end-users see: it makes the detection
process legible. For an accessibility tool this matters - a sighted helper
can verify the system is reading the right cells.
"""
from __future__ import annotations

import io
import base64
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detect import Detection

# Color palette per line (rotates). Chosen for high contrast on both light
# and dark Braille paper backgrounds.
_LINE_COLORS = [
    (251, 191, 36),    # amber
    (96, 165, 250),    # blue
    (74, 222, 128),    # green
    (244, 114, 182),   # pink
    (248, 113, 113),   # red
    (167, 139, 250),   # violet
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Best-effort font loader. Tries common system fonts, falls back to
    PIL's default bitmap font."""
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",          # macOS
        "/System/Library/Fonts/SFNS.ttf",                # macOS modern
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",  # Linux
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "C:/Windows/Fonts/consola.ttf",                  # Windows
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def annotate(
    image: Image.Image,
    lines: List[List[Detection]],
    show_labels: bool = True,
) -> Image.Image:
    """
    Return a copy of `image` with bounding boxes drawn around each detection,
    color-coded by line.

    Args:
        image: source PIL image
        lines: detections grouped by line (output of sort.into_reading_order)
        show_labels: whether to draw the dot-pattern text next to each box
    """
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated, "RGBA")

    # Scale stroke width with image size so it's visible at any resolution
    stroke = max(2, min(annotated.width, annotated.height) // 400)
    font_size = max(10, min(annotated.width, annotated.height) // 80)
    font = _load_font(font_size)

    for line_idx, line in enumerate(lines):
        color = _LINE_COLORS[line_idx % len(_LINE_COLORS)]
        fill_color = color + (40,)  # translucent fill

        for det in line:
            box = (det.left, det.top, det.right, det.bottom)
            draw.rectangle(box, outline=color, width=stroke, fill=fill_color)

            if show_labels:
                # Show the dot-pattern label above each box, with a small
                # background pill so it's readable against any background.
                label = det.pattern
                bbox = draw.textbbox((0, 0), label, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                pad = 3
                lx = det.left
                ly = max(0, det.top - th - 2 * pad)
                draw.rectangle(
                    (lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad),
                    fill=color + (220,),
                )
                draw.text((lx + pad, ly + pad), label, fill=(10, 10, 10), font=font)

    return annotated


def image_to_base64_png(image: Image.Image, max_width: int = 1280) -> str:
    """Encode a PIL image as a base64 PNG data URL for embedding in JSON."""
    img = image
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
