"""
Direct Braille reading via GPT-4o-mini vision.

This is the "Deep Read" path. It bypasses the YOLO+liblouis pipeline
entirely and asks GPT-4o-mini's vision API to read the Braille image
directly. Used when:

  - The image is too distant for YOLO (Braille cells <20px wide)
  - The lighting is too uneven for the model's training distribution
  - YOLO produced very few detections relative to the visible cells
  - The user explicitly requests it for higher accuracy

GPT-4o-mini has been trained on enough mixed visual content that it can
recognise Braille and produce English transcription in one shot, at the
cost of ~$0.0005/call. With $4.40 remaining: ~8,800 calls.

This is NOT the primary pipeline. It exists as a fallback so the system
degrades gracefully on hard images instead of returning garbage.

Engineering note: we could ask the model to also return the Braille
Unicode glyphs, but in practice it makes more mistakes on those than on
the English transcription. The Braille panel in the UI will show the
YOLO-detected glyphs even in Deep Read mode, so the user sees both
views side-by-side.
"""
from __future__ import annotations

import base64
import io
import logging
import os
from dataclasses import dataclass
from typing import Optional

from PIL import Image

log = logging.getLogger(__name__)

_HAS_OPENAI = False
_CLIENT = None
try:
    from openai import OpenAI
    _HAS_OPENAI = True
except ImportError:
    pass


def _get_client():
    """Build the client on demand; cache it for the process lifetime."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    if not _HAS_OPENAI:
        return None
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        _CLIENT = OpenAI(api_key=api_key)
        return _CLIENT
    except Exception as e:
        log.warning("OpenAI client init failed: %s", e)
        return None


def available() -> bool:
    """True if vision mode can be used (package + key both present)."""
    return _HAS_OPENAI and bool(os.environ.get("OPENAI_API_KEY"))


@dataclass
class DeepReadResult:
    """Output of a vision-based Braille read."""
    text: str           # transcribed English
    confidence: float   # 0..1, model's self-reported confidence
    notes: str          # model's commentary on image quality / difficulties


_PROMPT = """You are reading Braille from a photograph. Transcribe what the \
Braille SAYS in English.

CRITICAL VISUAL INSTRUCTIONS - READ CAREFULLY:

1. Braille consists of small CIRCULAR DOTS arranged in cells. Each cell has \
6 possible positions arranged as 2 columns × 3 rows:
       •  •     ← positions 1, 4
       •  •     ← positions 2, 5
       •  •     ← positions 3, 6
   In any given cell, some positions are filled (dot present) and some are \
empty.

2. You MUST IGNORE any printed text, typed characters, ASCII labels, UI \
elements, screen captions, or computer-generated text visible in the image. \
Many photos contain printed "Braille ASCII" representations or labels — \
DO NOT read those. They are decoys. Read ONLY the dot patterns themselves.

3. The Braille may appear as:
   - Raised embossed dots on paper (most common; will have shadows)
   - Dots on a refreshable Braille display
   - Flat coloured dots rendered on a computer screen (no shadows)
   In all cases: read the DOT pattern, not any printed text around it.

4. Decode using UEB (Unified English Braille) Grade 2 conventions, which \
includes contractions: ⠮ = "the", ⠽ = "you", ⠯ = "and", ⠿ = "ation", etc.

5. If part of the image is too blurry/distant/dark to read confidently, \
return what you can and mention this in "notes".

6. NEVER invent words not suggested by the dots. If you're guessing, lower \
your confidence and say so in "notes".

OUTPUT ONLY this JSON, no markdown fences, no preamble:
{
  "text": "<the English transcription, with \\n between lines>",
  "confidence": <float 0.0-1.0>,
  "notes": "<brief note on image quality, or empty string>"
}"""


def _image_to_data_url(image: Image.Image, max_dim: int = 1600) -> str:
    """Encode a PIL image as a base64 data URL, downsizing if needed.

    OpenAI charges per image input token. Images get tokenised based on
    their dimensions; 1600px is a good balance of detail (enough for
    distant Braille) without overpaying. The API auto-resizes if larger.
    """
    img = image.convert("RGB")
    if max(img.width, img.height) > max_dim:
        ratio = max_dim / max(img.width, img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def deep_read(
    image: Image.Image,
    crop_box: tuple[float, float, float, float] | None = None,
    model: str = "gpt-4o-mini",
) -> Optional[DeepReadResult]:
    """
    Read Braille directly from an image using vision-capable LLM.

    Args:
        image: PIL image of Braille.
        crop_box: optional (left, top, right, bottom) in pixels. If provided,
                  we crop the image to this box (with a 10% margin) before
                  sending to the API. Use the bounding box of YOLO detections
                  to focus the LLM on just the Braille region and avoid
                  confusion from surrounding printed text / UI / clutter.
        model: OpenAI model. gpt-4o-mini handles this well at ~$0.0005/call.
               Use 'gpt-4o' for hard images (~$0.005/call, ~5x better on
               difficult lighting/perspective).

    Returns:
        DeepReadResult on success, None if API unavailable or call failed.
    """
    client = _get_client()
    if client is None:
        log.info("Deep read requested but OpenAI client unavailable.")
        return None

    import json

    # Crop to the Braille region if given a bounding box. This is the
    # single biggest accuracy improvement for Deep Read on cluttered
    # frames (phone screens with printed labels, book pages with binding
    # visible, etc.) - the LLM no longer sees decoy printed text.
    img_to_send = image
    if crop_box is not None:
        left, top, right, bottom = crop_box
        w = right - left
        h = bottom - top
        # 12% margin so we don't clip any dots at the edges
        margin_x = w * 0.12
        margin_y = h * 0.12
        crop_l = max(0, left - margin_x)
        crop_t = max(0, top - margin_y)
        crop_r = min(image.width, right + margin_x)
        crop_b = min(image.height, bottom + margin_y)
        # Only crop if it's a meaningful reduction (avoids cropping when
        # detections already span the whole image, which would do nothing)
        if (crop_r - crop_l) < image.width * 0.9 or (crop_b - crop_t) < image.height * 0.9:
            try:
                img_to_send = image.crop((int(crop_l), int(crop_t), int(crop_r), int(crop_b)))
                log.info("Deep Read crop: %dx%d -> %dx%d",
                         image.width, image.height, img_to_send.width, img_to_send.height)
            except Exception as e:
                log.warning("Crop failed (%s), using full image.", e)
                img_to_send = image

    try:
        data_url = _image_to_data_url(img_to_send)
    except Exception as e:
        log.warning("Image encoding for Deep Read failed: %s", e)
        return None

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                    ],
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=800,
            timeout=20,
        )
    except Exception as e:
        log.warning("Deep Read API call failed: %s", e)
        return None

    content = resp.choices[0].message.content
    if not content:
        log.warning("Deep Read returned empty content.")
        return None

    try:
        data = json.loads(content)
        return DeepReadResult(
            text=str(data.get("text", "")).strip(),
            confidence=float(data.get("confidence", 0.5)),
            notes=str(data.get("notes", ""))[:300],
        )
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        log.warning("Deep Read JSON parse failed: %s. Raw: %r", e, content[:200])
        return None
