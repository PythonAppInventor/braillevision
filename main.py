"""
BrailleVision - FastAPI backend.

Single endpoint design: POST a frame, get back text + annotated image.

Run with:    uvicorn main:app --host 0.0.0.0 --port 8000
Then open:   http://localhost:8000
"""
from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from pipeline import detect, llm_correct, llm_vision, preprocess, sort, spell, translate, visualize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("braillevision")

ROOT = Path(__file__).parent
WEIGHTS_PATH = ROOT / "weights" / "yolov8_braille.pt"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the YOLO model once at startup so first request is fast."""
    log.info("Starting up. Loading model...")
    detect.load_model(WEIGHTS_PATH)
    log.info("Ready. Translation backend: %s", translate.backend_name())
    if llm_correct.available():
        log.info("LLM correction enabled (OpenAI API key found).")
    yield
    log.info("Shutting down.")


app = FastAPI(
    title="BrailleVision",
    description="Camera-based physical Braille to English",
    version="1.0.0",
    lifespan=lifespan,
)

# Static assets (CSS, JS) served from /static
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


# ---- routes -------------------------------------------------------------

@app.get("/")
async def index():
    """Serve the single-page frontend."""
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
async def health():
    """Health/capabilities endpoint - frontend polls this to know what's available."""
    return {
        "status": "ok",
        "model_loaded": detect.is_loaded(),
        "grade2_available": translate.liblouis_available(),
        "translate_backend": translate.backend_name(),
        "preprocess_available": preprocess.available(),
        "llm_available": llm_correct.available(),
        "deep_read_available": llm_vision.available(),
        "weights": str(WEIGHTS_PATH.name),
    }


@app.post("/api/recognize")
async def recognize(
    image:       UploadFile = File(...),
    conf:        float      = Form(0.20),
    grade:       int        = Form(2),
    enhance:     bool       = Form(True),
    tta:         bool       = Form(True),
    spellcheck:  bool       = Form(True),
    llm_polish:  bool       = Form(True),
    deep_read:   bool       = Form(False),
):
    """
    Detect and translate Braille in an uploaded image.

    Pipeline stages (each optional):
      - enhance:    CLAHE preprocessing for webcam lighting
      - tta:        test-time augmentation + higher YOLO resolution
      - spellcheck: dictionary-based fix of single-cell OCR errors (offline)
      - llm_polish: OpenAI context-aware correction (needs OPENAI_API_KEY)
      - deep_read:  GPT-4o-mini vision direct Braille read (needs key).
                    When on, REPLACES the YOLO-derived text but still runs
                    YOLO for the detection overlay so the user sees both
                    views. Use this for difficult/distant images where
                    YOLO struggles.
    """
    """
    Detect and translate Braille in an uploaded image.

    Form fields:
        image:      image file (jpeg, png, webp)
        conf:       confidence threshold (0..1). Default 0.20.
                      Lower = more detections, more false positives.
        grade:      1 = uncontracted, 2 = Grade 2 contracted UEB.
        enhance:    CLAHE contrast preprocessing (helps webcam frames).
        tta:        test-time augmentation (3-4x slower, higher recall).
                      Recommended ON for snapshot, OFF for live mode.
        spellcheck: dictionary-based post-correction of misclassified cells.

    Response JSON:
        text:              spell-corrected English (the headline output)
        text_raw:          back-translation BEFORE spell correction
        corrections:       list of {original, corrected, position} edits made
        lines:             list of per-line objects with braille + english
        braille:           Braille Unicode for all lines, joined with newlines
        annotated_image:   base64 PNG data URL with detection overlay
        detection_count:   total cells detected
        elapsed_ms:        total processing time (broken down in `timings`)
        timings:           per-stage timing breakdown
        mode:              "grade2" or "grade1-fallback"
    """
    if not 0.05 <= conf <= 0.95:
        raise HTTPException(400, "conf must be between 0.05 and 0.95")
    if grade not in (1, 2):
        raise HTTPException(400, "grade must be 1 or 2")

    timings: dict[str, int] = {}
    t_total = time.perf_counter()

    # Decode image
    raw = await image.read()
    if not raw:
        raise HTTPException(400, "empty image")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:
        raise HTTPException(400, f"could not decode image: {e}")

    # Preprocess (CLAHE contrast enhancement for webcam frames)
    t = time.perf_counter()
    img_for_detect = preprocess.enhance(img) if enhance else img
    timings["preprocess_ms"] = int((time.perf_counter() - t) * 1000)

    # Detect
    t = time.perf_counter()
    detections = detect.detect(img_for_detect, conf_threshold=conf, augment=tta)
    timings["detect_ms"] = int((time.perf_counter() - t) * 1000)

    # Sort into lines + reading order
    t = time.perf_counter()
    lines = sort.into_reading_order(detections)
    timings["sort_ms"] = int((time.perf_counter() - t) * 1000)

    # Translate
    t = time.perf_counter()
    braille_lines: list[str] = []
    english_raw_lines: list[str] = []
    english_corrected_lines: list[str] = []
    line_objs: list[dict] = []
    all_corrections: list[dict] = []
    text_offset = 0

    for line in lines:
        breaks = set(sort.estimate_word_breaks(line))
        chars: list[str] = []
        for i, det in enumerate(line):
            if i in breaks:
                chars.append(" ")
            chars.append(translate.pattern_to_unicode(det.pattern))
        braille_line = "".join(chars)
        english_raw = translate.braille_to_english(braille_line, grade=grade)

        if spellcheck:
            english_corrected, edits = spell.correct(english_raw)
        else:
            english_corrected, edits = english_raw, []

        braille_lines.append(braille_line)
        english_raw_lines.append(english_raw)
        english_corrected_lines.append(english_corrected)
        line_objs.append({
            "braille": braille_line,
            "english": english_corrected,
            "english_raw": english_raw,
        })
        for e in edits:
            all_corrections.append({
                "original": e.original,
                "corrected": e.corrected,
                "position": e.position + text_offset,
                "source": "dict",
            })
        text_offset += len(english_corrected) + 1
    timings["translate_ms"] = int((time.perf_counter() - t) * 1000)

    # LLM correction: ONE call across the whole document (cheaper + sees
    # context like punctuation, multi-line references). Runs on top of
    # dictionary spell-check so the LLM has a head start on obvious typos.
    correction_mode = "spell-dict" if spellcheck else "raw"
    llm_confidence = None
    if llm_polish and llm_correct.available():
        t = time.perf_counter()
        full_braille = "\n".join(braille_lines)
        full_pre_llm = "\n".join(english_corrected_lines)
        llm_text, llm_edits, llm_confidence = llm_correct.correct(full_braille, full_pre_llm)
        timings["llm_ms"] = int((time.perf_counter() - t) * 1000)

        if llm_text and llm_text != full_pre_llm:
            # Replace the per-line array with the LLM-corrected version.
            english_corrected_lines = llm_text.split("\n")
            # Pad if LLM merged lines (which it shouldn't, but be safe)
            while len(english_corrected_lines) < len(braille_lines):
                english_corrected_lines.append("")
            # Re-sync line_objs
            for i, eng in enumerate(english_corrected_lines[:len(line_objs)]):
                line_objs[i]["english"] = eng
            for ed in llm_edits:
                all_corrections.append({
                    "original": ed.original,
                    "corrected": ed.corrected,
                    "position": -1,  # no character offset for LLM edits
                    "source": "llm",
                })
            correction_mode = "llm"
    elif llm_polish and not llm_correct.available():
        correction_mode = "spell-dict (LLM unavailable)"

    # Deep Read: vision-based direct transcription as alternative path.
    # Uses YOLO's detection bounding box (if any) to crop the image to
    # just the Braille region - this avoids the LLM being distracted by
    # printed text, ASCII labels, or other UI elements visible in the frame.
    deep_read_result = None
    deep_read_text: str | None = None
    if deep_read and llm_vision.available():
        crop_box = None
        if detections:
            xs = [d.left for d in detections] + [d.right for d in detections]
            ys = [d.top for d in detections] + [d.bottom for d in detections]
            crop_box = (min(xs), min(ys), max(xs), max(ys))
        t = time.perf_counter()
        deep_read_result = llm_vision.deep_read(img, crop_box=crop_box)
        timings["deep_read_ms"] = int((time.perf_counter() - t) * 1000)
        if deep_read_result is not None and deep_read_result.text:
            deep_read_text = deep_read_result.text
            correction_mode = f"deep-read (vision, {int(deep_read_result.confidence*100)}%)"

    # Draw overlay on the ORIGINAL image (judges should see what the
    # camera actually saw, not the preprocessed version)
    t = time.perf_counter()
    annotated = visualize.annotate(img, lines, show_labels=True)
    annotated_b64 = visualize.image_to_base64_png(annotated)
    timings["render_ms"] = int((time.perf_counter() - t) * 1000)

    elapsed_ms = int((time.perf_counter() - t_total) * 1000)

    # Headline text: Deep Read result if we got one, else corrected English
    headline_text = deep_read_text if deep_read_text is not None \
                    else "\n".join(english_corrected_lines).strip()

    return JSONResponse({
        "text": headline_text,
        "text_raw": "\n".join(english_raw_lines).strip(),
        "text_yolo": "\n".join(english_corrected_lines).strip(),  # YOLO path even when deep_read wins
        "corrections": all_corrections,
        "correction_mode": correction_mode,
        "llm_confidence": llm_confidence,
        "deep_read_used": deep_read_text is not None,
        "deep_read_confidence": deep_read_result.confidence if deep_read_result else None,
        "deep_read_notes": deep_read_result.notes if deep_read_result else None,
        "lines": line_objs,
        "braille": "\n".join(braille_lines),
        "annotated_image": annotated_b64,
        "detection_count": len(detections),
        "elapsed_ms": elapsed_ms,
        "timings": timings,
        "mode": "grade2" if (grade == 2 and translate.liblouis_available()) else "grade1-fallback",
        "translate_backend": translate.backend_name(),
    })


@app.exception_handler(Exception)
async def unhandled_exception(_: Request, exc: Exception):
    """Last-resort handler so the frontend always gets JSON, never a raw 500."""
    log.exception("Unhandled error during request")
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "type": exc.__class__.__name__},
    )
