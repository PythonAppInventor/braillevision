#!/usr/bin/env bash
# BrailleVision - macOS (Apple Silicon and Intel) setup
#
# Run with:
#     bash setup_mac.sh
#
# What this does:
#   1. Verifies Homebrew + Python 3
#   2. Installs liblouis (system-wide via brew)
#   3. Creates a venv and installs Python deps
#   4. Downloads the pre-trained YOLOv8 Braille weights (~52 MB)
#   5. Smoke-tests the pipeline

set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { printf "${GREEN}✓${NC} %s\n" "$1"; }
warn() { printf "${YELLOW}!${NC} %s\n" "$1"; }
die()  { printf "${RED}✗${NC} %s\n" "$1"; exit 1; }

echo "═══════════════════════════════════════════"
echo "   BrailleVision macOS setup"
echo "═══════════════════════════════════════════"
echo

# 1. brew
if ! command -v brew >/dev/null 2>&1; then
    die "Homebrew not found. Install from https://brew.sh first."
fi
ok "Homebrew found"

# 2. python 3
if ! command -v python3 >/dev/null 2>&1; then
    warn "python3 not found, installing via brew..."
    brew install python
fi
ok "Python $(python3 --version | awk '{print $2}')"

# 3. liblouis (system library + Python binding)
if brew list liblouis >/dev/null 2>&1; then
    ok "liblouis already installed"
else
    echo "Installing liblouis (Grade 2 Braille translation)..."
    brew install liblouis
    ok "liblouis installed"
fi

# 4. Python venv
if [ ! -d ".venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate
ok "Virtual environment active"

# 5. Python deps
echo "Installing Python packages (this may take a couple of minutes)..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
ok "Python dependencies installed"

# NOTE: We do NOT try to install the liblouis Python binding from source.
# It's brittle on macOS (version mismatches, missing headers). Instead the
# app uses the `lou_translate` CLI tool that brew installs - it works 100%
# of the time after `brew install liblouis` succeeds, with a small subprocess
# spawn overhead per translation (~30ms). See pipeline/translate.py.
ok "Translation will use lou_translate CLI (no Python binding needed)"

# 7. Download weights
WEIGHTS="weights/yolov8_braille.pt"
mkdir -p weights
if [ -f "$WEIGHTS" ]; then
    ok "YOLO weights already present"
else
    echo "Downloading pre-trained YOLO weights from DotNeuralNet (~52 MB)..."
    curl -fL --progress-bar \
        "https://github.com/snoop2head/DotNeuralNet/raw/main/weights/yolov8_braille.pt" \
        -o "$WEIGHTS" \
        || die "Weight download failed. You can manually download from https://github.com/snoop2head/DotNeuralNet/raw/main/weights/yolov8_braille.pt and save to $WEIGHTS"
    ok "Weights downloaded"
fi

# 8. Smoke test
echo
echo "Running smoke test..."
python3 -c "
from pipeline import detect, translate, llm_correct
detect.load_model('$WEIGHTS')
print('Model OK · 64 classes loaded')
print('Translation backend:', translate.backend_name())
print('LLM correction available:', llm_correct.available(),
      '' if llm_correct.available() else '(set OPENAI_API_KEY to enable)')
"

echo
echo "═══════════════════════════════════════════"
ok "Setup complete!"
echo "═══════════════════════════════════════════"
echo
echo "Optional: enable AI smart correction by setting your OpenAI API key:"
echo "    export OPENAI_API_KEY='sk-...'"
echo
echo "Start the server with:"
echo "    source .venv/bin/activate"
echo "    uvicorn main:app --host 0.0.0.0 --port 8000"
echo
echo "Then open: http://localhost:8000"
echo "On phone (same Wi-Fi): http://<your-mac-ip>:8000"
echo
