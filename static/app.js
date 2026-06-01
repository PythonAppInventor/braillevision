/**
 * BrailleVision frontend.
 *
 * Flow:
 *   1. Probe /api/health to confirm backend capabilities.
 *   2. User taps "Start camera" → getUserMedia → video element.
 *   3. User taps "Read Braille" (or hits Space) → grab a frame → POST
 *      to /api/recognize → render text + braille + annotated image.
 *   4. Optional: "Live mode" auto-captures every ~2s.
 *   5. Speech: browser SpeechSynthesis API, no extra dependency.
 */

const $ = (id) => document.getElementById(id);

const els = {
  video:        $('video'),
  canvas:       $('capture-canvas'),
  frame:        $('camera-frame'),
  start:        $('start-btn'),
  capture:      $('capture-btn'),
  deepRead:     $('deep-read-btn'),
  live:         $('live-btn'),
  status:       $('status'),
  statusDot:    $('status-dot'),
  statusText:   $('status-text'),
  text:         $('text-output'),
  braille:      $('braille-output'),
  image:        $('image-output'),
  meta:         $('meta'),
  speak:        $('speak-btn'),
  gradeSel:     $('grade-select'),
  confRange:    $('conf-range'),
  confOutput:   $('conf-output'),
  speakToggle:   $('speak-toggle'),
  enhanceToggle: $('enhance-toggle'),
  ttaToggle:     $('tta-toggle'),
  spellToggle:   $('spell-toggle'),
  llmToggle:     $('llm-toggle'),
  ariaLive:      $('aria-live'),
};

const state = {
  stream: null,
  capturing: false,
  liveMode: false,
  liveTimer: null,
  lastText: '',
  health: null,
};

const LIVE_INTERVAL_MS = 2000;

// ---------- status & announcements --------------------------------------

function setStatus(text, kind = '') {
  els.statusText.textContent = text;
  els.statusDot.className = 'status-dot' + (kind ? ' ' + kind : '');
}

function announce(text) {
  // Update ARIA live region so screen readers speak it
  els.ariaLive.textContent = '';
  setTimeout(() => { els.ariaLive.textContent = text; }, 30);
}

// ---------- health check ------------------------------------------------

async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    state.health = await res.json();
    if (state.health.model_loaded) {
      const grade = state.health.grade2_available
        ? `Grade 2 ready (${state.health.translate_backend})`
        : 'Grade 1 only (no liblouis)';
      setStatus(grade, 'ok');
      if (!state.health.grade2_available) {
        els.gradeSel.value = '1';
        Array.from(els.gradeSel.options).forEach(o => { if (o.value === '2') o.disabled = true; });
      }
      // Disable LLM toggle if backend has no API key
      if (!state.health.llm_available) {
        els.llmToggle.checked = false;
        els.llmToggle.disabled = true;
        const label = els.llmToggle.closest('label');
        if (label) {
          label.title = 'Set OPENAI_API_KEY env var and restart server to enable';
          label.style.opacity = '0.5';
        }
      }
    } else {
      setStatus('Model not loaded', 'err');
    }
  } catch (e) {
    setStatus('Backend unreachable', 'err');
  }
}

// ---------- camera ------------------------------------------------------

async function startCamera() {
  try {
    setStatus('Requesting camera…', 'working');
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' }, // rear camera on phones
        width:  { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    els.video.srcObject = state.stream;
    await els.video.play();
    els.frame.classList.add('active');
    els.capture.disabled = false;
    els.live.disabled = false;
    if (state.health && state.health.deep_read_available) {
      els.deepRead.disabled = false;
    }
    els.start.textContent = 'Stop camera';
    setStatus('Camera ready', 'ok');
    announce('Camera ready. Press the read braille button or hit space to capture.');
  } catch (e) {
    setStatus('Camera blocked: ' + (e.message || 'unknown'), 'err');
    announce('Camera access was denied.');
  }
}

function stopCamera() {
  if (state.liveMode) toggleLive();
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }
  els.video.srcObject = null;
  els.frame.classList.remove('active');
  els.capture.disabled = true;
  els.deepRead.disabled = true;
  els.live.disabled = true;
  els.start.textContent = 'Start camera';
  setStatus('Camera stopped', '');
}

// ---------- capture & recognize ----------------------------------------

function grabFrame() {
  const v = els.video;
  const c = els.canvas;
  c.width  = v.videoWidth;
  c.height = v.videoHeight;
  const ctx = c.getContext('2d');
  ctx.drawImage(v, 0, 0);
  return new Promise(resolve => c.toBlob(resolve, 'image/jpeg', 0.85));
}

async function recognize(useDeepRead = false) {
  if (state.capturing) return;
  if (!state.stream) return;

  state.capturing = true;
  els.capture.disabled = true;
  els.deepRead.disabled = true;
  setStatus(useDeepRead ? 'AI vision reading…' : 'Reading…', 'working');

  try {
    const blob = await grabFrame();
    if (!blob) throw new Error('frame capture failed');

    const fd = new FormData();
    fd.append('image', blob, 'frame.jpg');
    fd.append('conf', els.confRange.value);
    fd.append('grade', els.gradeSel.value);
    fd.append('enhance', els.enhanceToggle.checked);
    fd.append('tta', !state.liveMode && els.ttaToggle.checked);
    fd.append('spellcheck', els.spellToggle.checked);
    fd.append('llm_polish', els.llmToggle.checked);
    fd.append('deep_read', useDeepRead);

    const res = await fetch('/api/recognize', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({error: res.statusText}));
      throw new Error(err.error || res.statusText);
    }
    const data = await res.json();
    renderResult(data);
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
    announce('Recognition failed: ' + e.message);
  } finally {
    state.capturing = false;
    if (state.stream) {
      els.capture.disabled = false;
      if (state.health && state.health.deep_read_available) {
        els.deepRead.disabled = false;
      }
    }
  }
}

function renderResult(data) {
  // Text - show corrected version as headline, optionally show raw + diff
  if (data.text && data.text.trim()) {
    els.text.innerHTML = '';

    // Main corrected text
    const main = document.createElement('div');
    main.className = 'text-main';
    main.textContent = data.text;
    els.text.appendChild(main);

    // If corrections were made, show the diff as supplementary info.
    // When deep_read was used, those edits are irrelevant - show a
    // "vision read" indicator instead.
    if (data.deep_read_used) {
      const diff = document.createElement('div');
      diff.className = 'text-diff deep-read-diff';
      const label = document.createElement('span');
      label.className = 'diff-label';
      const conf = data.deep_read_confidence != null
        ? ` (${Math.round(data.deep_read_confidence * 100)}% confidence)`
        : '';
      label.textContent = `✨ Read by AI vision${conf}`;
      diff.appendChild(label);
      if (data.deep_read_notes) {
        const notes = document.createElement('div');
        notes.style.marginTop = '4px';
        notes.style.fontSize = '0.8rem';
        notes.style.color = 'var(--text-faint)';
        notes.textContent = data.deep_read_notes;
        diff.appendChild(notes);
      }
      // Show YOLO's attempt as comparison
      if (data.text_yolo && data.text_yolo !== data.text) {
        const yoloLine = document.createElement('div');
        yoloLine.style.marginTop = '8px';
        yoloLine.style.fontSize = '0.8rem';
        yoloLine.style.color = 'var(--text-faint)';
        yoloLine.innerHTML = `<strong style="color:var(--text-dim)">YOLO read:</strong> ${data.text_yolo.replace(/\n/g, ' / ')}`;
        diff.appendChild(yoloLine);
      }
      els.text.appendChild(diff);
    } else if (data.corrections && data.corrections.length > 0) {
      // Split into LLM-sourced vs dict-sourced
      const llmEdits = data.corrections.filter(c => c.source === 'llm');
      const dictEdits = data.corrections.filter(c => c.source !== 'llm');

      if (llmEdits.length > 0) {
        const diff = document.createElement('div');
        diff.className = 'text-diff llm-diff';
        const label = document.createElement('span');
        label.className = 'diff-label';
        const conf = data.llm_confidence != null
          ? ` (${Math.round(data.llm_confidence * 100)}% confidence)`
          : '';
        label.textContent = `✨ AI polish: ${llmEdits.length} fix${llmEdits.length === 1 ? '' : 'es'}${conf}: `;
        diff.appendChild(label);
        llmEdits.slice(0, 6).forEach((c, idx) => {
          if (idx > 0) diff.appendChild(document.createTextNode(', '));
          const span = document.createElement('span');
          span.className = 'diff-pair';
          span.innerHTML = `<s>${c.original}</s>&nbsp;→&nbsp;<strong>${c.corrected}</strong>`;
          diff.appendChild(span);
        });
        if (llmEdits.length > 6) {
          diff.appendChild(document.createTextNode(`, +${llmEdits.length - 6} more`));
        }
        els.text.appendChild(diff);
      }

      if (dictEdits.length > 0) {
        const diff = document.createElement('div');
        diff.className = 'text-diff';
        const label = document.createElement('span');
        label.className = 'diff-label';
        label.textContent = `${dictEdits.length} dictionary fix${dictEdits.length === 1 ? '' : 'es'}: `;
        diff.appendChild(label);
        dictEdits.slice(0, 6).forEach((c, idx) => {
          if (idx > 0) diff.appendChild(document.createTextNode(', '));
          const span = document.createElement('span');
          span.className = 'diff-pair';
          span.innerHTML = `<s>${c.original}</s>&nbsp;→&nbsp;<strong>${c.corrected}</strong>`;
          diff.appendChild(span);
        });
        if (dictEdits.length > 6) {
          diff.appendChild(document.createTextNode(`, +${dictEdits.length - 6} more`));
        }
        els.text.appendChild(diff);
      }
    }

    els.speak.disabled = false;
  } else {
    els.text.innerHTML = '<p class="hint">No Braille detected in this frame.</p>';
    els.speak.disabled = true;
  }

  // Braille
  if (data.braille && data.braille.trim()) {
    els.braille.textContent = data.braille;
  } else {
    els.braille.innerHTML = '<p class="hint">No cells found.</p>';
  }

  // Annotated image
  if (data.annotated_image) {
    els.image.innerHTML = '';
    const img = new Image();
    img.src = data.annotated_image;
    img.alt = `Detection overlay: ${data.detection_count} Braille cells`;
    els.image.appendChild(img);
  }

  // Metadata: include timing breakdown if available
  const t = data.timings || {};
  const breakdown = [];
  if (t.preprocess_ms != null) breakdown.push(`prep ${t.preprocess_ms}ms`);
  if (t.detect_ms     != null) breakdown.push(`detect ${t.detect_ms}ms`);
  if (t.translate_ms  != null) breakdown.push(`xlate ${t.translate_ms}ms`);
  if (t.llm_ms        != null) breakdown.push(`AI ${t.llm_ms}ms`);
  if (t.deep_read_ms  != null) breakdown.push(`vision ${t.deep_read_ms}ms`);
  els.meta.textContent =
    `${data.detection_count} cells · ${data.elapsed_ms}ms (${breakdown.join(' · ')}) · ${data.mode}`;

  setStatus(`Done · ${data.detection_count} cells`, 'ok');

  // TTS only on NEW text, only if user wants it
  if (data.text && data.text.trim() && data.text !== state.lastText) {
    state.lastText = data.text;
    if (els.speakToggle.checked) speak(data.text);
    announce(`Read: ${data.text}`);
  }
}

// ---------- live mode ---------------------------------------------------

function toggleLive() {
  state.liveMode = !state.liveMode;
  els.live.setAttribute('aria-pressed', String(state.liveMode));
  els.frame.classList.toggle('live-on', state.liveMode);

  if (state.liveMode) {
    els.live.textContent = 'Stop live';
    announce('Live mode on. Capturing every two seconds.');
    state.liveTimer = setInterval(recognize, LIVE_INTERVAL_MS);
    recognize();
  } else {
    els.live.textContent = 'Live mode';
    announce('Live mode off.');
    if (state.liveTimer) clearInterval(state.liveTimer);
    state.liveTimer = null;
  }
}

// ---------- text-to-speech ---------------------------------------------

function speak(text) {
  if (!('speechSynthesis' in window)) return;
  speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 1.0;
  utter.pitch = 1.0;
  utter.onstart = () => els.speak.classList.add('speaking');
  utter.onend   = () => els.speak.classList.remove('speaking');
  utter.onerror = () => els.speak.classList.remove('speaking');
  speechSynthesis.speak(utter);
}

// ---------- wire up events ---------------------------------------------

els.start.addEventListener('click', () => {
  if (state.stream) stopCamera();
  else startCamera();
});

els.capture.addEventListener('click', () => recognize(false));
els.deepRead.addEventListener('click', () => recognize(true));
els.live.addEventListener('click', toggleLive);
els.speak.addEventListener('click', () => state.lastText && speak(state.lastText));

els.confRange.addEventListener('input', () => {
  els.confOutput.textContent = parseFloat(els.confRange.value).toFixed(2);
});

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  if (e.code === 'Space' && !els.capture.disabled) {
    e.preventDefault();
    recognize(false);
  } else if ((e.key === 'd' || e.key === 'D') && !els.deepRead.disabled) {
    e.preventDefault();
    recognize(true);
  } else if (e.key === 's' || e.key === 'S') {
    if (state.lastText && !els.speak.disabled) {
      e.preventDefault();
      speak(state.lastText);
    }
  } else if (e.key === 'l' || e.key === 'L') {
    if (!els.live.disabled) {
      e.preventDefault();
      toggleLive();
    }
  }
});

// Boot
checkHealth();
