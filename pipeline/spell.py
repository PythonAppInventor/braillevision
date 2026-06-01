"""
Post-translation spell correction.

The model occasionally misclassifies a single Braille cell. Because of the
density of Braille (single-cell contractions like ⠮='the' or ⠹='this'),
one bad cell can mangle a whole word. Example: dot 4 reads as dot 1 and
'world' becomes 'wlrld'.

Strategy:
  1. Tokenize the back-translated English.
  2. For each token, if it's a real English word (in our wordlist) or a
     number/punctuation, keep it.
  3. Otherwise, find the closest dictionary word by edit distance and
     swap it in if the distance is small enough relative to word length.
  4. Track the diff so the frontend can show the user what was changed.

Dictionary: top ~5500 most-frequent English words from
first20hours/google-10000-english (USA, no profanity). Frequency-ranked
so common words are preferred when ties occur.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


_WORDS_PATH = Path(__file__).parent / "words.txt"

# Load wordlist once. The list is already in frequency order which biases
# difflib toward more common matches when ranking ties occur.
with open(_WORDS_PATH, "r", encoding="utf-8") as f:
    _WORDLIST: list[str] = [w.strip().lower() for w in f if w.strip()]
_WORDSET: set[str] = set(_WORDLIST)

# Common short words that are correct but missing from the curated list,
# or that need explicit anchoring (single-letter "a", "i", interjections)
_EXTRA_OK = {
    # Single-letter / interjections that the wordlist often omits
    "a", "i", "o", "oh", "ok", "ah", "eh", "uh", "um", "hi",
    # Braille-domain terms (the system reads Braille, so seeing these is expected)
    "braille", "louis", "embossed", "tactile", "embossing", "stylus",
    # Number words 13-99 (common in Braille text but missing from many lists)
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty",
    "sixty", "seventy", "eighty", "ninety",
    # Common verb inflections missing from the curated 10k
    "jumps", "jumped", "ran", "leaped", "deserves", "deserving",
    "hopped", "skipped", "tripped",
    # Common adjectives the 10k drops
    "lazy", "fierce", "swift", "agile",
}
_WORDSET.update(_EXTRA_OK)
# Also add to wordlist so they're candidates when finding closest match.
# Front-load them so they get a low rank (= treated as common).
for w in sorted(_EXTRA_OK):
    if w not in _WORDLIST:
        _WORDLIST.insert(50, w)  # near front but not first


@dataclass
class Correction:
    """One word-level edit made during correction."""
    original: str
    corrected: str
    position: int   # character offset in the original text


def _is_word(token: str) -> bool:
    """Token is a candidate for correction (vs number/punctuation/whitespace)."""
    return bool(token) and any(c.isalpha() for c in token)


def _looks_like_number(token: str) -> bool:
    """Skip numeric tokens; we don't try to spell-correct '2024'."""
    cleaned = token.replace(",", "").replace(".", "")
    return cleaned.isdigit()


def _best_match(word: str, max_distance: int) -> str | None:
    """
    Find the closest dictionary word within edit distance `max_distance`.
    Returns None if nothing qualifies.

    difflib.get_close_matches uses Ratcliff-Obershelp similarity, not raw
    Levenshtein. We post-filter on similarity ratio so we don't replace
    'cat' with 'cap' just because they're 67% similar.
    """
    if len(word) < 2:
        return None

    # Cutoff is the floor for difflib's prefilter; the real gate is the
    # edit-distance check below. Keep this loose so candidates aren't lost.
    cutoff = 0.6
    matches = difflib.get_close_matches(word, _WORDLIST, n=10, cutoff=cutoff)
    if not matches:
        return None

    # Among candidates, pick the one with minimal edit distance, breaking
    # ties by wordlist position (= frequency rank).
    def edit_distance(a: str, b: str) -> int:
        # Tiny DP for Levenshtein; words are short so this is cheap.
        if a == b: return 0
        m, n = len(a), len(b)
        if abs(m - n) > max_distance:
            return max_distance + 1
        prev = list(range(n + 1))
        for i, ca in enumerate(a, 1):
            curr = [i] + [0] * n
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                curr[j] = min(curr[j-1] + 1, prev[j] + 1, prev[j-1] + cost)
            prev = curr
        return prev[n]

    scored: list[tuple[int, int, str]] = []
    for m in matches:
        d = edit_distance(word, m)
        if d <= max_distance:
            try:
                rank = _WORDLIST.index(m)
            except ValueError:
                rank = len(_WORDLIST)
            scored.append((d, rank, m))

    if not scored:
        return None
    scored.sort()  # smallest distance, then smallest rank (= most common)
    return scored[0][2]


def correct(text: str) -> Tuple[str, List[Correction]]:
    """
    Spell-correct a back-translated English string.

    Returns (corrected_text, list_of_edits). If the input is empty, returns
    ('', []). If nothing changes, returns the original text and an empty
    edit list - lets callers cheaply check whether anything happened.
    """
    if not text or not text.strip():
        return text, []

    # Tokenise by capturing both word and non-word runs so we can reassemble
    # the original spacing/punctuation exactly.
    tokens = re.findall(r"[A-Za-z']+|[^A-Za-z']+", text)

    out_parts: list[str] = []
    edits: list[Correction] = []
    offset = 0

    for tok in tokens:
        if not _is_word(tok) or _looks_like_number(tok):
            out_parts.append(tok)
            offset += len(tok)
            continue

        # Try lowercase lookup; preserve original casing on success.
        lower = tok.lower()
        if lower in _WORDSET:
            out_parts.append(tok)
            offset += len(tok)
            continue

        # Calibrate max edit distance to word length.
        # 2-3 chars: distance 1 (strict, avoid false changes on tiny words)
        # 4+ chars: distance 2 (catches transpositions like 'tset' -> 'test'
        #                       and missing letters like 'braile' -> 'braille')
        max_d = 1 if len(lower) < 4 else 2

        match = _best_match(lower, max_d)
        if match is None:
            # Keep the original - we'd rather show 'wlrld' than guess wrong.
            out_parts.append(tok)
        else:
            # Reapply original capitalization pattern, best-effort.
            if tok.isupper():
                replaced = match.upper()
            elif tok[0].isupper():
                replaced = match.capitalize()
            else:
                replaced = match
            out_parts.append(replaced)
            edits.append(Correction(original=tok, corrected=replaced, position=offset))
        offset += len(tok)

    return "".join(out_parts), edits
