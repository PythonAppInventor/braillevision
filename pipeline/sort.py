"""
Sort raw YOLO detections into proper reading order.

Braille is read line-by-line, left-to-right. YOLO returns detections in
detection-confidence order, which is useless for reading. We need to:

  1. Group detections that share approximately the same vertical position
     into "lines"
  2. Order lines top-to-bottom
  3. Within each line, order detections left-to-right

The DotNeuralNet reference implementation uses a fixed threshold of
mean(height)/2 to break lines. That works for clean book scans where every
cell has the same size, but breaks on:

  - webcam input with perspective skew
  - mixed-size content (titles, body text)
  - sparse pages where two adjacent cells on different lines look close

This implementation uses median-based line height (more robust to outliers)
and an adaptive gap threshold.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .detect import Detection


def into_reading_order(detections: List[Detection]) -> List[List[Detection]]:
    """
    Group detections into lines and sort each line left-to-right.

    Returns a list of lines, each line being a list of Detections in
    reading order. Outer list is top-to-bottom.
    """
    if not detections:
        return []
    if len(detections) == 1:
        return [detections]

    # Sort by vertical center first
    sorted_by_y = sorted(detections, key=lambda d: d.y)

    # Use median cell height as the unit of measurement. Median is more
    # robust than mean against the occasional huge false positive.
    heights = np.array([d.h for d in sorted_by_y])
    median_h = float(np.median(heights))

    # A new line begins when the gap between consecutive Y centers exceeds
    # ~60% of a cell height. Tuned empirically against AngelinaDataset.
    # Lower = more aggressive line splitting; higher = merges close lines.
    line_break_threshold = median_h * 0.6

    lines: List[List[Detection]] = [[sorted_by_y[0]]]
    for prev, curr in zip(sorted_by_y, sorted_by_y[1:]):
        if curr.y - prev.y > line_break_threshold:
            lines.append([curr])
        else:
            lines[-1].append(curr)

    # Sort each line by horizontal center
    for line in lines:
        line.sort(key=lambda d: d.x)

    # Re-sort lines by their median Y so a tall outlier doesn't reorder them
    lines.sort(key=lambda line: float(np.median([d.y for d in line])))

    return lines


def estimate_word_breaks(
    line: List[Detection], cell_width: float | None = None
) -> List[int]:
    """
    Given a line of Detections, return indices where a word break (space)
    should be inserted, i.e. indices i where line[i-1] and line[i] are
    far enough apart to be different words.

    Returns indices into `line` (each index is the position of the FIRST
    detection of a new word).
    """
    if len(line) < 2:
        return []

    if cell_width is None:
        widths = np.array([d.w for d in line])
        cell_width = float(np.median(widths))

    # Word gap is typically ~1 cell-width wide. We use 1.4x as the threshold
    # to account for inconsistent spacing in handwritten Braille and
    # perspective distortion from non-perpendicular camera angles.
    word_gap_threshold = cell_width * 1.4

    breaks: List[int] = []
    for i in range(1, len(line)):
        gap = line[i].left - line[i - 1].right
        if gap > word_gap_threshold:
            breaks.append(i)
    return breaks
