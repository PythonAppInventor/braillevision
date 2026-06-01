"""
Run the full pipeline against a directory of test images and report metrics.

Usage:
    python validate.py path/to/images/         # quick: just timing + detection counts
    python validate.py --synthetic             # generate synthetic test cases and validate round-trip

This is NOT a full mAP benchmark - that's what DotNeuralNet's own training
logs cover. This script gives us a quick, repeatable sanity check we can
quote in the submission: "On N test images, average M cells detected per
image, average inference time T ms."

For the round-trip synthetic test, we generate Braille images from known
English text, run them through the pipeline, and measure round-trip
similarity. This is the strongest accuracy signal we can produce without
labeled ground truth.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from PIL import Image

from pipeline import detect, sort, translate
from synthetic import generator as synth


def run_pipeline(img: Image.Image, conf: float, grade: int) -> tuple[int, str, float]:
    """Return (detection_count, english_text, elapsed_seconds)."""
    t0 = time.perf_counter()
    dets = detect.detect(img, conf_threshold=conf)
    lines = sort.into_reading_order(dets)
    english_parts: list[str] = []
    for line in lines:
        breaks = set(sort.estimate_word_breaks(line))
        chars: list[str] = []
        for i, det in enumerate(line):
            if i in breaks:
                chars.append(" ")
            chars.append(translate.pattern_to_unicode(det.pattern))
        english_parts.append(translate.braille_to_english("".join(chars), grade=grade))
    elapsed = time.perf_counter() - t0
    return len(dets), "\n".join(english_parts), elapsed


def validate_directory(path: Path, conf: float, grade: int) -> None:
    images = sorted(
        p for p in path.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not images:
        print(f"No images found in {path}")
        return

    print(f"Found {len(images)} images in {path}")
    print(f"Config: conf={conf}, grade={grade}")
    print("-" * 78)
    print(f"{'image':<45} {'cells':>6} {'time(ms)':>10}  text")

    counts: list[int] = []
    timings: list[float] = []
    for p in images:
        try:
            img = Image.open(p)
            n, text, t = run_pipeline(img, conf, grade)
            counts.append(n)
            timings.append(t)
            preview = text.replace("\n", " | ")[:25]
            print(f"{p.name[:44]:<45} {n:>6} {int(t*1000):>10}  {preview!r}")
        except Exception as e:
            print(f"{p.name[:44]:<45}  FAILED  {e}")

    print("-" * 78)
    if counts:
        print(f"Avg cells/image:  {statistics.mean(counts):.1f}  (min={min(counts)}, max={max(counts)})")
        print(f"Median time:      {statistics.median(timings)*1000:.0f} ms")
        print(f"Total images:     {len(counts)}")


def validate_synthetic(conf: float, grade: int) -> None:
    """
    Round-trip smoke test: render synthetic Braille from English text,
    push it through the pipeline, compare.

    IMPORTANT: This is a pipeline smoke test, NOT a real accuracy benchmark.
    The YOLOv8 model was trained on photos of physical embossed Braille,
    not flat geometric renderings. Our synthetic generator is a useful tool
    for demo content and verifying the pipeline produces output end-to-end,
    but its similarity numbers undershoot real-world accuracy on actual
    Braille photos by a wide margin.

    For real accuracy numbers, run:
        python validate.py path/to/AngelinaDataset/test/
    """
    test_cases = [
        "hello world",
        "the quick brown fox",
        "ability not disability",
        "braille is beautiful",
        "louis braille was born in eighteen oh nine",
    ]

    print(f"Synthetic round-trip test ({len(test_cases)} cases)")
    print(f"Config: conf={conf}, grade={grade}")
    print("-" * 78)

    ratios: list[float] = []
    for original in test_cases:
        img = synth.render(original, cell_width=44, cell_height=66, dot_radius=7)
        n, recovered, t = run_pipeline(img, conf, grade)
        recovered_clean = recovered.strip().lower()
        ratio = SequenceMatcher(None, original, recovered_clean).ratio()
        ratios.append(ratio)
        print(f"  expected:  {original!r}")
        print(f"  got:       {recovered_clean!r}")
        print(f"  cells={n}  time={int(t*1000)}ms  similarity={ratio:.0%}")
        print()

    print("-" * 78)
    print(f"Average similarity: {statistics.mean(ratios):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description="BrailleVision validation harness")
    ap.add_argument("path", nargs="?", help="directory of test images")
    ap.add_argument("--synthetic", action="store_true",
                    help="run synthetic round-trip test instead")
    ap.add_argument("--weights", default="weights/yolov8_braille.pt")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--grade", type=int, default=2, choices=[1, 2])
    args = ap.parse_args()

    if not args.synthetic and not args.path:
        ap.print_help()
        sys.exit(1)

    detect.load_model(args.weights)

    if args.synthetic:
        validate_synthetic(args.conf, args.grade)
    else:
        validate_directory(Path(args.path), args.conf, args.grade)


if __name__ == "__main__":
    main()
