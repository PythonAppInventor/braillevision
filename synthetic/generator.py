"""
Generate synthetic Braille images for testing and demo.

This isn't a perfect simulation of embossed paper - that would need shadow
modeling, paper texture, etc. But it produces images with the right cell
geometry that the YOLO model can actually detect, which is useful for:

  - Validating the end-to-end pipeline without physical Braille
  - Demo content when no real Braille is to hand
  - Submission asset showing we thought about test data
"""
from __future__ import annotations

import random
from typing import Sequence

from PIL import Image, ImageDraw, ImageFilter

# UEB Grade 1 letter -> 6-tuple of dots (1=raised, 0=flat), order is
# (dot1, dot2, dot3, dot4, dot5, dot6).
# Visual layout per cell:    1 4
#                            2 5
#                            3 6
_LETTER_DOTS: dict[str, tuple[int, ...]] = {
    "a": (1, 0, 0, 0, 0, 0),
    "b": (1, 1, 0, 0, 0, 0),
    "c": (1, 0, 0, 1, 0, 0),
    "d": (1, 0, 0, 1, 1, 0),
    "e": (1, 0, 0, 0, 1, 0),
    "f": (1, 1, 0, 1, 0, 0),
    "g": (1, 1, 0, 1, 1, 0),
    "h": (1, 1, 0, 0, 1, 0),
    "i": (0, 1, 0, 1, 0, 0),
    "j": (0, 1, 0, 1, 1, 0),
    "k": (1, 0, 1, 0, 0, 0),
    "l": (1, 1, 1, 0, 0, 0),
    "m": (1, 0, 1, 1, 0, 0),
    "n": (1, 0, 1, 1, 1, 0),
    "o": (1, 0, 1, 0, 1, 0),
    "p": (1, 1, 1, 1, 0, 0),
    "q": (1, 1, 1, 1, 1, 0),
    "r": (1, 1, 1, 0, 1, 0),
    "s": (0, 1, 1, 1, 0, 0),
    "t": (0, 1, 1, 1, 1, 0),
    "u": (1, 0, 1, 0, 0, 1),
    "v": (1, 1, 1, 0, 0, 1),
    "w": (0, 1, 0, 1, 1, 1),
    "x": (1, 0, 1, 1, 0, 1),
    "y": (1, 0, 1, 1, 1, 1),
    "z": (1, 0, 1, 0, 1, 1),
    " ": (0, 0, 0, 0, 0, 0),
}


def render(
    text: str,
    cell_width: int = 40,
    cell_height: int = 60,
    dot_radius: int = 6,
    margin: int = 60,
    paper_color: tuple[int, int, int] = (245, 240, 230),
    dot_color: tuple[int, int, int] = (90, 80, 70),
    noise: float = 0.0,
    rotation_deg: float = 0.0,
    blur: float = 0.0,
    seed: int | None = None,
) -> Image.Image:
    """
    Render a single line of text as Grade-1 Braille.

    Args:
        text: ASCII a-z and spaces. Anything else is skipped.
        cell_width: horizontal pitch of a Braille cell in pixels.
        cell_height: vertical pitch.
        dot_radius: dot radius in pixels.
        margin: white space around the text.
        paper_color: background RGB.
        dot_color: dot RGB. Darker than paper gives the model better contrast.
        noise: 0..1, amount of gaussian noise to add.
        rotation_deg: rotate the final image (simulates camera skew).
        blur: gaussian blur radius (simulates focus issues).
        seed: random seed for reproducibility.
    """
    if seed is not None:
        random.seed(seed)

    text = text.lower()

    # Dot grid within a cell: columns at 1/4 and 3/4 of cell width,
    # rows at 1/6, 1/2, 5/6 of cell height. Reasonable approximation of
    # real Braille proportions.
    col_x = (cell_width // 4, 3 * cell_width // 4)
    row_y = (cell_height // 6, cell_height // 2, 5 * cell_height // 6)
    # Dot positions in (col_x_index, row_y_index) for dots 1..6
    dot_layout = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    n_cells = len(text)
    img_w = margin * 2 + n_cells * cell_width
    img_h = margin * 2 + cell_height
    img = Image.new("RGB", (img_w, img_h), paper_color)
    draw = ImageDraw.Draw(img)

    for i, ch in enumerate(text):
        if ch not in _LETTER_DOTS:
            continue
        dots = _LETTER_DOTS[ch]
        cell_x0 = margin + i * cell_width
        cell_y0 = margin
        for dot_idx, raised in enumerate(dots):
            if not raised:
                continue
            cx_off, cy_off = dot_layout[dot_idx]
            cx = cell_x0 + col_x[cx_off]
            cy = cell_y0 + row_y[cy_off]
            jx = random.uniform(-0.5, 0.5)
            jy = random.uniform(-0.5, 0.5)
            draw.ellipse(
                (cx - dot_radius + jx, cy - dot_radius + jy,
                 cx + dot_radius + jx, cy + dot_radius + jy),
                fill=dot_color,
            )

    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))

    if noise > 0:
        import numpy as np
        arr = np.array(img).astype(np.int16)
        noise_arr = (np.random.randn(*arr.shape) * noise * 255).astype(np.int16)
        arr = np.clip(arr + noise_arr, 0, 255).astype("uint8")
        img = Image.fromarray(arr)

    if rotation_deg != 0:
        img = img.rotate(
            rotation_deg, resample=Image.BICUBIC,
            fillcolor=paper_color, expand=True,
        )

    return img


def render_paragraph(
    lines: Sequence[str],
    line_spacing: int = 25,
    **kwargs,
) -> Image.Image:
    """Render multiple lines stacked vertically."""
    rendered = [render(line, **kwargs) for line in lines]
    width = max(im.width for im in rendered)
    height = sum(im.height for im in rendered) + line_spacing * (len(rendered) - 1)
    paper = kwargs.get("paper_color", (245, 240, 230))
    out = Image.new("RGB", (width, height), paper)
    y = 0
    for im in rendered:
        out.paste(im, ((width - im.width) // 2, y))
        y += im.height + line_spacing
    return out
