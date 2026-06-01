"""
Translate detected dot patterns into Unicode Braille and English text.

Stage 1 (pattern_to_unicode):  '110100' -> '⠋'
    Pure lookup from the DotNeuralNet braille_map.json. Deterministic.

Stage 2 (braille_to_english):  '⠓⠑⠇⠇⠕' -> 'hello'
    THREE-TIER FALLBACK so this works on the widest range of installs:

      Tier 1 - Python `louis` binding (fastest, ~1ms/call).
               Only works if the binding was built against a matching
               liblouis C library. On macOS this is finicky because brew
               installs the C library but the Python binding has to be
               compiled from source. Often fails silently.

      Tier 2 - liblouis CLI subprocess via `lou_translate -b`. Slower
               (~30-50ms/call due to process spawn) but rock-solid
               whenever `brew install liblouis` succeeded. This is the
               critical fallback: ensures Grade 2 works on Mac even
               when the Python binding refused to build.

      Tier 3 - Hand-rolled Grade 1 lookup table. Letter-by-letter, no
               contractions. Used only if both above tiers fail.

Grade 2 vs Grade 1:
    Grade 1 = literal letter-by-letter. 'hello' is five cells.
    Grade 2 = contracted. 'the' is one cell (⠮), 'you' is one (⠽).
    Real-world Braille books almost always use Grade 2.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List

log = logging.getLogger(__name__)

# --- Stage 1: load Unicode map once at module import ---------------------

_BRAILLE_MAP_PATH = Path(__file__).parent / "braille_map.json"
with open(_BRAILLE_MAP_PATH, "r", encoding="utf-8") as f:
    _PATTERN_TO_UNICODE: dict[str, str] = json.load(f)


def pattern_to_unicode(pattern: str) -> str:
    """'110100' -> '⠋'. Returns '?' for unknown patterns."""
    return _PATTERN_TO_UNICODE.get(pattern, "?")


# --- Stage 2 tier probing ------------------------------------------------

_TIER: str = "grade1-fallback"
_LOU_BIN: str | None = None

# Tier 1: Python binding
try:
    import louis  # type: ignore
    louis.backTranslateString(["en-ueb-g2.ctb"], "⠓⠑⠇⠇⠕")
    _TIER = "python-binding"
    log.info("Grade 2 translation: using Python louis binding.")
except Exception as e:
    log.info("Python louis binding unavailable (%s). Trying CLI fallback.", e.__class__.__name__)

# Tier 2: CLI subprocess
if _TIER == "grade1-fallback":
    _LOU_BIN = shutil.which("lou_translate")
    if _LOU_BIN:
        try:
            result = subprocess.run(
                [_LOU_BIN, "-b", "en-ueb-g2.ctb"],
                input="⠓⠑⠇⠇⠕",
                capture_output=True, text=True, timeout=5, check=True,
            )
            if "hello" in result.stdout.strip().lower():
                _TIER = "cli"
                log.info("Grade 2 translation: using lou_translate CLI subprocess.")
            else:
                log.warning("lou_translate returned unexpected output: %r", result.stdout)
        except Exception as e:
            log.warning("lou_translate CLI test failed: %s", e)

if _TIER == "grade1-fallback":
    log.warning(
        "No liblouis backend available. Falling back to Grade 1 letter mapping. "
        "Real Grade 2 Braille text (with contractions) will NOT decode correctly."
    )


# --- Fallback Grade 1 mapping (Tier 3) -----------------------------------

_GRADE1_FALLBACK: dict[str, str] = {
    "⠁": "a", "⠃": "b", "⠉": "c", "⠙": "d", "⠑": "e",
    "⠋": "f", "⠛": "g", "⠓": "h", "⠊": "i", "⠚": "j",
    "⠅": "k", "⠇": "l", "⠍": "m", "⠝": "n", "⠕": "o",
    "⠏": "p", "⠟": "q", "⠗": "r", "⠎": "s", "⠞": "t",
    "⠥": "u", "⠧": "v", "⠺": "w", "⠭": "x", "⠽": "y", "⠵": "z",
    "⠼": "#", "⠠": "^", " ": " ",
}
_GRADE1_NUMBERS: dict[str, str] = {
    "⠁": "1", "⠃": "2", "⠉": "3", "⠙": "4", "⠑": "5",
    "⠋": "6", "⠛": "7", "⠓": "8", "⠊": "9", "⠚": "0",
}


def _fallback_translate(braille: str) -> str:
    """Tier 3: naive Grade 1 letter-by-letter mapping."""
    out: list[str] = []
    in_number_mode = False
    capitalize_next = False
    for ch in braille:
        if ch == "⠼":
            in_number_mode = True
            continue
        if ch == "⠠":
            capitalize_next = True
            continue
        if ch == " ":
            in_number_mode = False
            out.append(" ")
            continue
        if in_number_mode and ch in _GRADE1_NUMBERS:
            out.append(_GRADE1_NUMBERS[ch])
        else:
            letter = _GRADE1_FALLBACK.get(ch, ch)
            if capitalize_next:
                letter = letter.upper()
                capitalize_next = False
            out.append(letter)
    return "".join(out)


def _cli_translate(braille: str, grade: int) -> str:
    """Tier 2: spawn lou_translate subprocess."""
    table = "en-ueb-g2.ctb" if grade == 2 else "en-ueb-g1.ctb"
    try:
        result = subprocess.run(
            [_LOU_BIN, "-b", table],  # type: ignore[arg-type]
            input=braille,
            capture_output=True, text=True, timeout=5, check=True,
        )
        return result.stdout.rstrip("\n")
    except Exception as e:
        log.warning("lou_translate subprocess failed: %s. Using Grade 1.", e)
        return _fallback_translate(braille)


# --- Public API ---------------------------------------------------------

def braille_to_english(braille: str, grade: int = 2) -> str:
    """Translate Unicode Braille to English using the best available backend."""
    if not braille.strip():
        return ""

    if _TIER == "python-binding":
        table = "en-ueb-g2.ctb" if grade == 2 else "en-ueb-g1.ctb"
        try:
            return louis.backTranslateString([table], braille)
        except Exception as e:
            log.warning("Python louis call failed mid-flight (%s). Falling back.", e)

    if _TIER == "cli":
        return _cli_translate(braille, grade)

    return _fallback_translate(braille)


def liblouis_available() -> bool:
    """True if any real liblouis backend (Python or CLI) is loaded."""
    return _TIER in ("python-binding", "cli")


def backend_name() -> str:
    """Human-readable backend identifier for the health endpoint."""
    return _TIER


def lines_to_braille(lines: List[List[str]]) -> List[str]:
    """Convert per-line lists of dot patterns to Unicode Braille strings."""
    out: List[str] = []
    for line in lines:
        out.append("".join(pattern_to_unicode(p) if p != " " else " " for p in line))
    return out
