"""
LLM-based post-OCR correction.

Replaces the dictionary spell-checker as the final cleanup stage when an
OpenAI API key is configured. The LLM understands context, so it can fix
errors the dictionary approach misses (e.g. 'rigth' -> 'right' rather than
the dictionary's nearest-neighbour 'with').

DESIGN PRINCIPLES:

  1. **Conservative.** The prompt explicitly tells the model to make
     MINIMAL edits and only fix clear OCR mistakes. We do NOT want it
     to "improve" or rewrite text - just fix OCR slips.

  2. **Cheap.** Uses gpt-4o-mini by default (~$0.0001/call). Even on a
     tight $4.41 budget you get ~30,000 calls.

  3. **Fast.** Single short prompt, ~500 tokens in, ~100 tokens out.
     Typical latency 500-1500ms on top of the existing pipeline.

  4. **Graceful degradation.** Missing API key, network error, rate
     limit, JSON parse error -> all caught and we fall back to the
     dictionary spell-checker. The system never breaks.

  5. **Transparent.** Returns the raw text alongside the corrected one,
     plus an edit list. The UI shows the diff so judges (and users)
     can see what the LLM changed.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Tuple

log = logging.getLogger(__name__)

# Load OpenAI client lazily so the import doesn't fail when the package
# isn't installed - users without an API key shouldn't need to pip-install it.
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
    """True if we have both the openai package AND an API key."""
    return _HAS_OPENAI and bool(os.environ.get("OPENAI_API_KEY"))


@dataclass
class LLMCorrection:
    """One word-level edit the LLM made."""
    original: str
    corrected: str


# The system prompt is the single most important part of this module.
# It must (a) explain the domain, (b) constrain edits, (c) force JSON
# output, (d) handle edge cases (empty/garbage input).
_SYSTEM_PROMPT = """You correct OCR output from a Braille recognition system.

Input format:
- "braille": Unicode Braille glyphs (⠁⠃⠉ etc.) detected by a YOLO model
- "english": liblouis Grade 2 UEB back-translation of those glyphs

Your job depends on input quality:

CLEAN INPUT (most words are real English):
- Make MINIMAL edits. Fix only clear OCR slips:
  - transpositions: "qiuck" → "quick"
  - missing letters: "wrld" → "world", "braile" → "braille"
  - substitutions: "rigth" → "right"
  - run-together words: "brownfox" → "brown fox"
- Leave correctly-spelled words alone.

HEAVILY CORRUPTED INPUT (mostly nonsense, few real words):
- The YOLO model misread many cells. The English is garbled.
- Attempt RECONSTRUCTION: look at the Braille glyphs directly and consider what
  the original Braille likely said. Use your knowledge of common English phrases,
  Braille Grade 2 patterns, and what fragments of real words appear.
- Don't pretend you can read every word - return "[unclear]" for portions you
  cannot reconstruct confidently. Lower the confidence value.
- Better to return less text with high confidence than fabricate sentences.

ALWAYS:
- Preserve line breaks (\\n) and punctuation when possible.
- Never invent specific facts, names, or numbers not suggested by the input.
- Lower confidence if you had to guess.

Output ONLY a JSON object, no markdown, no explanation:
{
  "corrected": "<the corrected English>",
  "edits": [{"original": "<bad word>", "corrected": "<good word>"}],
  "confidence": <float 0.0-1.0, calibrated honestly>
}"""


def correct(braille: str, english_raw: str, model: str = "gpt-4o-mini") -> Tuple[str, List[LLMCorrection], float]:
    """
    Smart correction of OCR'd English using context understanding.

    Args:
        braille:      the Unicode Braille (for the LLM's reference)
        english_raw:  back-translated English with possible OCR errors
        model:        OpenAI model. gpt-4o-mini is the right cost/quality
                      point for this task. Use 'gpt-4o' for better but
                      ~30x more expensive correction.

    Returns:
        (corrected_text, list_of_edits, confidence). On any failure -
        no API key, network error, parse error - returns the input
        unchanged with empty edits and 0.0 confidence. The caller is
        expected to detect this and fall back to dictionary spell-check.
    """
    if not english_raw or not english_raw.strip():
        return english_raw, [], 0.0

    client = _get_client()
    if client is None:
        return english_raw, [], 0.0

    user_msg = json.dumps({"braille": braille, "english": english_raw}, ensure_ascii=False)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,  # near-deterministic for OCR correction
            max_tokens=400,
            timeout=10,
        )
    except Exception as e:
        log.warning("OpenAI request failed: %s", e)
        return english_raw, [], 0.0

    content = resp.choices[0].message.content
    if not content:
        return english_raw, [], 0.0

    try:
        data = json.loads(content)
        corrected = data.get("corrected", english_raw)
        confidence = float(data.get("confidence", 0.5))
        edits_raw = data.get("edits", []) or []
        edits = [
            LLMCorrection(original=e.get("original", ""), corrected=e.get("corrected", ""))
            for e in edits_raw
            if isinstance(e, dict) and e.get("original") != e.get("corrected")
        ]
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
        log.warning("OpenAI response parse failed: %s. Raw: %r", e, content[:200])
        return english_raw, [], 0.0

    # Safety net: if the LLM ignored instructions and produced something
    # massively longer than the input, distrust it.
    if len(corrected) > len(english_raw) * 2.5 + 20:
        log.warning("LLM output suspiciously long; rejecting.")
        return english_raw, [], 0.0

    return corrected, edits, confidence
