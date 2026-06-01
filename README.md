# BrailleVision

Real-time physical Braille → English using a phone camera. Submitted to BrailleVision Hackathon 2026.

## Run it

Mac only (or Linux with apt). Doesn't work on Windows because liblouis CLI isn't there.
```
bash setup_mac.sh
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000. For AI features, `export OPENAI_API_KEY='sk-...'` before running uvicorn. Everything works without a key, just no LLM polish. I'm not including my OpenAI key in the repo (it would get auto-revoked). Bring your own to enable AI features, or just run without, the local pipeline still works.


To use your phone as the camera, run with `--host 0.0.0.0`, then open `http://<your-mac-ip>:8000` on your phone over the same Wi-Fi.

## How it works

Camera frame → CLAHE preprocessing for uneven lighting → YOLOv8 detects each Braille cell (pre-trained DotNeuralNet weights, 64 classes, one per 6-dot pattern) → my reading-order sort groups cells into lines and words → liblouis back-translates Grade 2 UEB into English → dictionary spell-check fixes obvious OCR slips → optional GPT-4o-mini polish for context-aware cleanup → browser speaks the result with Web Speech API.

Backend is FastAPI. Frontend is plain HTML/CSS/JS, no framework.

## Accuracy

On the DotNeuralNet reference image, all 41 cells correct. On real webcam input from a phone, roughly 80-85% with the AI polish on, 65-75% without. The model itself reports ~95% mAP50 on AngelinaDataset.

About 1 second per frame on Apple Silicon CPU. ~$0.0001 per AI polish call.

## What I built vs reused

Reused: YOLOv8 weights from DotNeuralNet (MIT), liblouis tables, Atkinson Hyperlegible font, google-10000-english wordlist.

Built: the whole FastAPI app, frontend, CLAHE preprocessing wrapper, reading-order sort with median-height line clustering, three-tier liblouis fallback (Python binding → CLI subprocess → Grade 1), Levenshtein spell-check, GPT-4o-mini polish module with strict minimal-edits prompt, annotated detection overlay, synthetic Braille generator for testing.

## Accessibility

Atkinson Hyperlegible body font (designed by the Braille Institute for low vision). WCAG AAA contrast. ARIA live regions for screen readers. Full keyboard nav (Space to capture, S to speak, L for live). 52px tap targets. Reduced-motion support. TTS via the browser, no external service.

## What's next

GPU inference via MPS (~6× faster). Multi-language tables (liblouis ships 60+). Native iOS app via Core ML for offline use. Camera alignment guidance. Fine-tuning on screen-displayed Braille.

## Credits

YOLOv8 weights + braille_map.json: [DotNeuralNet](https://github.com/snoop2head/DotNeuralNet) (MIT).
liblouis: https://liblouis.io (LGPL).
Atkinson Hyperlegible, Fraunces, JetBrains Mono fonts: respective foundries (OFL).
google-10000-english wordlist (MIT).

MIT licensed.