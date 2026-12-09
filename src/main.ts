import './style.css';
import { AsciiFrameRenderer } from './engine/asciiRenderer';
import { ExportProgress, LocalAsciiExporter, downloadCanvasPng } from './engine/exporter';
import { LocalMediaDeck, MediaItem, stemOfFilename } from './engine/mediaDeck';
import {
  ASCII_RAMP,
  CHAR_PRESETS,
  CharMode,
  ColorMode,
  OverlayAlign,
  OverlayColorSource,
  PALETTE_PRESETS,
  RenderParams,
  TextOverlay,
  createDefaultParams,
  normalizeHex,
} from './engine/presets';

const canvas = document.getElementById('ascii-canvas') as HTMLCanvasElement;

const deck = new LocalMediaDeck();
let params: RenderParams = createDefaultParams();
const initialMedia = deck.getActive();
const renderer = new AsciiFrameRenderer(initialMedia.width, initialMedia.height, params);
const exporter = new LocalAsciiExporter();

let isPlaying = true;
let loopEnabled = true;
let compareOriginal = false;
let audioUnmuted = false;
let playSpeed = 1.0;

let virtualTimeSec = 0;
let currentFrameIdx = 0;
let lastRafTimestamp = performance.now();
let seekInFlight = false;

let selectedOverlayIdx = -1;
let placeOnCanvas = false;
let isDraggingOverlay = false;

function syncSliderFill(slider: HTMLInputElement, ariaText?: string): void {
  const minVal = Number(slider.min || '0');
  const maxVal = Math.max(minVal + 0.0001, Number(slider.max || '100'));
  slider.style.setProperty('--attr-min', String(minVal));
  slider.style.setProperty('--attr-max', String(maxVal));
  slider.style.setProperty('--control-value', slider.value);
  if (ariaText) {
    slider.setAttribute('aria-valuetext', ariaText);
  }
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00.0';
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(1).padStart(4, '0');
  return `${String(mins).padStart(2, '0')}:${secs}`;
}

function showToast(msg: string): void {
  const el = document.getElementById('status-toast');
  if (el) el.textContent = msg;
}

function getTargetFps(): number {
  const fpsSelect = document.getElementById('export-fps') as HTMLSelectElement | null;
  const val = Number(fpsSelect?.value || deck.getActive().fps || 30);
  return Number.isFinite(val) && val > 0 ? val : 30;
}

function getTotalFrames(media: MediaItem): number {
  const fps = media.kind === 'video' ? getTargetFps() : media.fps;
  return Math.max(1, Math.round(media.durationSec * fps));
}

function getEffectiveFps(media: MediaItem): number {
  return media.kind === 'video' ? getTargetFps() : media.fps;
}

function updateCliPreview(): void {
  const active = deck.getActive();
  const outInput = document.getElementById('export-filename') as HTMLInputElement;
  const outName = outInput.value.trim() || `${stemOfFilename(active.name)}_ascii.mp4`;
  const inName = active.file ? active.file.name : 'input.mp4';

  const parts: string[] = [
    'python ascii_video.py',
    `--input "${inName}"`,
    `--output "${outName}"`,
    `--cols ${params.cols}`,
  ];

  if (params.color_mode === 'full') {
    parts.push('--full-color');
    if (Math.abs(params.saturation - 1.3) > 0.001) {
      parts.push(`--saturation ${params.saturation.toFixed(2)}`);
    }
  } else if (params.color_mode === 'hybrid') {
    parts.push('--color-mode hybrid');
    if (Math.abs(params.saturation - 1.3) > 0.001) {
      parts.push(`--saturation ${params.saturation.toFixed(2)}`);
    }
    parts.push(`--color-accent "${params.accent_hex}"`);
  } else if (
    PALETTE_PRESETS[params.palette_name] &&
    PALETTE_PRESETS[params.palette_name].shadow_hex === params.shadow_hex &&
    PALETTE_PRESETS[params.palette_name].primary_hex === params.primary_hex &&
    PALETTE_PRESETS[params.palette_name].accent_hex === params.accent_hex
  ) {
    parts.push(`--palette ${params.palette_name}`);
  } else {
    parts.push(`--color-shadow "${params.shadow_hex}"`);
    parts.push(`--color-primary "${params.primary_hex}"`);
    parts.push(`--color-accent "${params.accent_hex}"`);
  }

  if (params.char_mode === 'word') {
    parts.push(`--word "${params.custom_chars}"`);
  } else if (params.custom_chars && params.custom_chars !== ASCII_RAMP) {
    parts.push(`--chars "${params.custom_chars}"`);
  }

  const firstOv = params.overlays.find((o) => o.enabled && o.text);
  if (firstOv) {
    const escapedTxt = firstOv.text.replace(/\n/g, '\\n').replace(/"/g, '\\"');
    parts.push(`--overlay-text "${escapedTxt}"`);
    parts.push(`--overlay-pos ${firstOv.x_norm.toFixed(2)},${firstOv.y_norm.toFixed(2)}`);
    const colArg =
      firstOv.color_source === 'custom' ? `"${firstOv.custom_hex}"` : firstOv.color_source;
    parts.push(`--overlay-color ${colArg}`);
    if (firstOv.align !== 'center') parts.push(`--overlay-align ${firstOv.align}`);
    if (!firstOv.bg_box) parts.push('--no-overlay-box');
  }

  parts.push(
    `--thresholds ${params.black_threshold},${params.primary_threshold},${params.accent_threshold}`
  );
  parts.push(`--noise ${params.noise.toFixed(2)}`);
  parts.push(`--spark-rate ${params.spark_rate.toFixed(3)}`);
  if (Math.abs(params.contrast - 1.15) > 0.001) {
    parts.push(`--contrast ${params.contrast.toFixed(2)}`);
  }
  if (Math.abs(params.gamma - 0.95) > 0.001) {
    parts.push(`--gamma ${params.gamma.toFixed(2)}`);
  }
  if (Math.abs(params.edge_boost - 0.3) > 0.001) {
    parts.push(`--edge-boost ${params.edge_boost.toFixed(2)}`);
  }

  const cliEl = document.getElementById('cli-preview');
  if (cliEl) cliEl.textContent = parts.join(' ');
}

function setSlider(id: string, labelId: string, val: number, text: string): void {
  const el = document.getElementById(id) as HTMLInputElement | null;
  const lbl = document.getElementById(labelId);
  if (!el || !lbl) return;
  el.value = String(val);
  lbl.textContent = text;
  syncSliderFill(el, text);
}

function setColorInputs(role: 'shadow' | 'primary' | 'accent', hex: string): void {
  const pick = document.getElementById(`pick-${role}`) as HTMLInputElement | null;
  const box = document.getElementById(`hex-${role}`) as HTMLInputElement | null;
  if (pick) pick.value = hex.toLowerCase();
  if (box && document.activeElement !== box) box.value = hex.toUpperCase();
}

function updateSourceDropdown(): void {
  const sel = document.getElementById('video-select') as HTMLSelectElement;
  sel.innerHTML = '';
  for (const item of deck.items) {
    const opt = document.createElement('option');
    opt.value = item.id;
    const prefix =
      item.kind === 'video'
        ? '[Video] '
        : item.kind === 'image'
          ? '[Image] '
          : item.kind === 'webcam'
            ? '[Live] '
            : '';
    opt.textContent = `${prefix}${item.name}`;
    if (item.id === deck.activeId) opt.selected = true;
    sel.appendChild(opt);
  }
}

function updateMetadataBar(): void {
  const active = deck.getActive();
  const g = renderer.geometry;
  const fps = getEffectiveFps(active);
  const metaPill = document.getElementById('meta-pill');
  if (metaPill) {
    const kindBadge = active.kind === 'image' ? 'IMG' : `${fps}fps`;
    metaPill.textContent = `${active.width}x${active.height} (${kindBadge}) → ${g.cols}x${g.rows} (${g.canvas_w}x${g.canvas_h})`;
  }

  const totalFrames = getTotalFrames(active);
  const tl = document.getElementById('timeline-slider') as HTMLInputElement;
  tl.max = String(Math.max(1, totalFrames - 1));
  tl.disabled = active.kind === 'webcam';
  syncSliderFill(tl, `Frame ${currentFrameIdx}`);

  const timeTotal = document.getElementById('time-total');
  if (timeTotal) {
    timeTotal.textContent =
      active.kind === 'webcam' ? 'LIVE' : formatTime(active.durationSec);
  }

  const audioBtn = document.getElementById('btn-audio') as HTMLButtonElement;
  audioBtn.hidden = active.kind !== 'video';

  const webcamBtn = document.getElementById('btn-webcam') as HTMLButtonElement;
  webcamBtn.setAttribute('aria-pressed', active.kind === 'webcam' ? 'true' : 'false');
}

function renderOverlayControls(): void {
  const listEl = document.getElementById('overlay-list') as HTMLElement;
  const editorEl = document.getElementById('overlay-editor') as HTMLElement;
  listEl.innerHTML = '';

  params.overlays.forEach((ov, idx) => {
    const row = document.createElement('div');
    row.className = 'overlay-item' + (idx === selectedOverlayIdx ? ' selected' : '');

    const label = document.createElement('span');
    label.className = 'overlay-item-label';
    const previewTxt = (ov.text || '(empty)').replace(/\n/g, ' ↵ ');
    label.textContent = `${idx + 1}. ${previewTxt}`;
    row.appendChild(label);

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'mini-chip';
    delBtn.textContent = '×';
    delBtn.title = 'Remove text overlay';
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      params.overlays.splice(idx, 1);
      if (selectedOverlayIdx >= params.overlays.length) {
        selectedOverlayIdx = params.overlays.length - 1;
      }
      if (params.overlays.length === 0) setPlaceMode(false);
      renderOverlayControls();
      applyParamsAndRefresh();
    });
    row.appendChild(delBtn);

    row.addEventListener('click', () => {
      selectedOverlayIdx = idx;
      setPlaceMode(true);
      renderOverlayControls();
    });
    listEl.appendChild(row);
  });

  if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
    const cur = params.overlays[selectedOverlayIdx];
    editorEl.hidden = false;
    const ta = document.getElementById('ov-text') as HTMLTextAreaElement;
    if (document.activeElement !== ta) {
      ta.value = cur.text;
    }
    const posEl = document.getElementById('ov-pos-readout');
    if (posEl) {
      posEl.textContent = `${Math.round(cur.x_norm * 100)}%, ${Math.round(cur.y_norm * 100)}%`;
    }
    (document.getElementById('ov-color-source') as HTMLSelectElement).value = cur.color_source;
    const hexPick = document.getElementById('ov-custom-hex') as HTMLInputElement;
    hexPick.hidden = cur.color_source !== 'custom';
    hexPick.value = (cur.custom_hex || '#FFFFFF').toLowerCase();
    (document.getElementById('ov-align') as HTMLSelectElement).value = cur.align || 'center';
    (document.getElementById('ov-bg-box') as HTMLInputElement).checked = Boolean(cur.bg_box);
  } else {
    editorEl.hidden = true;
  }
}

function setPlaceMode(active: boolean): void {
  placeOnCanvas = active;
  const btn = document.getElementById('btn-place-canvas');
  btn?.setAttribute('aria-pressed', active ? 'true' : 'false');
  canvas.classList.toggle('placing', active);
}

function syncUIFromParams(): void {
  const mode = params.color_mode;
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.mode-btn')) {
    btn.setAttribute('aria-pressed', btn.dataset.mode === mode ? 'true' : 'false');
  }
  (document.getElementById('saturation-wrap') as HTMLElement).hidden = mode === 'palette';
  (document.getElementById('preset-grid') as HTMLElement).hidden = mode === 'full';
  (document.getElementById('row-shadow') as HTMLElement).hidden = mode !== 'palette';
  (document.getElementById('row-primary') as HTMLElement).hidden = mode !== 'palette';
  (document.getElementById('row-accent') as HTMLElement).hidden = mode === 'full';
  (document.getElementById('wrap-sl-primary') as HTMLElement).hidden = mode !== 'palette';
  (document.getElementById('wrap-sl-accent') as HTMLElement).hidden = mode === 'full';

  setSlider(
    'sl-saturation',
    'val-saturation',
    params.saturation,
    `${params.saturation.toFixed(2)}x`
  );

  // Palette preset buttons
  const grid = document.getElementById('preset-grid') as HTMLElement;
  grid.innerHTML = '';
  for (const [key, preset] of Object.entries(PALETTE_PRESETS)) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn';
    const isMatch =
      params.palette_name === key &&
      params.shadow_hex === preset.shadow_hex &&
      params.primary_hex === preset.primary_hex &&
      params.accent_hex === preset.accent_hex;
    btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    btn.innerHTML = `
      <span>${key}</span>
      <span class="swatches">
        <span class="swatch-dot" style="background:${preset.shadow_hex}"></span>
        <span class="swatch-dot" style="background:${preset.primary_hex}"></span>
        <span class="swatch-dot" style="background:${preset.accent_hex}"></span>
      </span>`;
    btn.addEventListener('click', () => {
      params.palette_name = key;
      params.shadow_hex = preset.shadow_hex;
      params.primary_hex = preset.primary_hex;
      params.accent_hex = preset.accent_hex;
      syncUIFromParams();
      applyParamsAndRefresh();
    });
    grid.appendChild(btn);
  }

  // Character mode & chips
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.char-mode-btn')) {
    btn.setAttribute('aria-pressed', btn.dataset.cmode === params.char_mode ? 'true' : 'false');
  }
  const charLabel = document.getElementById('char-input-label');
  if (charLabel) {
    charLabel.textContent =
      params.char_mode === 'word'
        ? 'Repeating Word / Phrase in Frame'
        : 'Characters (sparse → dense)';
  }
  const charInput = document.getElementById('char-set-input') as HTMLInputElement;
  if (document.activeElement !== charInput) {
    charInput.value = params.custom_chars;
  }

  const chipWrap = document.getElementById('char-preset-chips') as HTMLElement;
  chipWrap.innerHTML = '';
  for (const [pkey, pinfo] of Object.entries(CHAR_PRESETS)) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'mini-chip';
    const active = params.char_mode === pinfo.mode && params.custom_chars === pinfo.chars;
    chip.setAttribute('aria-pressed', active ? 'true' : 'false');
    chip.textContent = pkey;
    chip.addEventListener('click', () => {
      params.char_mode = pinfo.mode;
      params.custom_chars = pinfo.chars;
      charInput.value = pinfo.chars;
      syncUIFromParams();
      applyParamsAndRefresh();
    });
    chipWrap.appendChild(chip);
  }

  setColorInputs('shadow', params.shadow_hex);
  setColorInputs('primary', params.primary_hex);
  setColorInputs('accent', params.accent_hex);

  setSlider('sl-cols', 'val-cols', params.cols, `${params.cols} cols`);
  setSlider('sl-black', 'val-black', params.black_threshold, String(params.black_threshold));
  setSlider('sl-primary', 'val-primary', params.primary_threshold, String(params.primary_threshold));
  setSlider('sl-accent', 'val-accent', params.accent_threshold, String(params.accent_threshold));
  const jit = Math.round(params.noise * 16);
  setSlider('sl-noise', 'val-noise', params.noise, `${params.noise.toFixed(2)} (±${jit})`);
  setSlider('sl-spark', 'val-spark', params.spark_rate, `${(params.spark_rate * 100).toFixed(1)}%`);
  setSlider('sl-contrast', 'val-contrast', params.contrast, `${params.contrast.toFixed(2)}x`);
  setSlider('sl-gamma', 'val-gamma', params.gamma, params.gamma.toFixed(2));
  setSlider('sl-edge', 'val-edge', params.edge_boost, params.edge_boost.toFixed(2));

  document.documentElement.style.setProperty('--brand-dark', params.accent_hex);

  renderOverlayControls();
  updateMetadataBar();
  updateCliPreview();
}

function renderCurrentFrame(): void {
  if (exporter.isRunning) return;
  const active = deck.getActive();
  const fps = getEffectiveFps(active);
  const totalFrames = getTotalFrames(active);

  let source: CanvasImageSource;
  let timeSec = virtualTimeSec;

  if (active.kind === 'video' && active.videoEl) {
    source = active.videoEl;
    timeSec = active.videoEl.currentTime || 0;
  } else if (active.kind === 'webcam' && active.videoEl) {
    source = active.videoEl;
    timeSec = 0;
  } else if (active.kind === 'image' && active.imageEl) {
    source = active.imageEl;
    timeSec = virtualTimeSec;
  } else {
    source = deck.demo.renderAtTime(virtualTimeSec);
    timeSec = virtualTimeSec;
  }

  const ms = renderer.renderToCanvas(source, canvas, compareOriginal);

  currentFrameIdx = Math.min(totalFrames - 1, Math.max(0, Math.floor(timeSec * fps)));
  const tl = document.getElementById('timeline-slider') as HTMLInputElement;
  if (!tl.matches(':active')) {
    tl.value = String(currentFrameIdx);
    syncSliderFill(tl, `Frame ${currentFrameIdx}`);
  }

  const timeCur = document.getElementById('time-current');
  if (timeCur) {
    timeCur.textContent =
      active.kind === 'webcam'
        ? 'LIVE CAMERA'
        : `${formatTime(timeSec)} / #${currentFrameIdx}`;
  }

  const perfPill = document.getElementById('perf-pill');
  if (perfPill) {
    perfPill.textContent = `${ms.toFixed(1)} ms`;
  }
}

function applyParamsAndRefresh(): void {
  renderer.updateParams(params);
  updateMetadataBar();
  updateCliPreview();
  if (!isPlaying) {
    renderCurrentFrame();
  }
}

function setPlaying(nextPlay: boolean): void {
  isPlaying = nextPlay;
  const btn = document.getElementById('btn-play') as HTMLButtonElement;
  btn.innerHTML = isPlaying ? '&#10074;&#10074; Pause' : '&#9654; Play';

  const active = deck.getActive();
  if (active.kind === 'video' && active.videoEl) {
    active.videoEl.playbackRate = playSpeed;
    active.videoEl.loop = loopEnabled;
    active.videoEl.muted = !audioUnmuted;
    if (isPlaying) {
      if (active.videoEl.ended) {
        active.videoEl.currentTime = 0;
      }
      active.videoEl.play().catch(() => {
        // Fallback to muted playback if browser autoplay policy blocks unmuted start
        active.videoEl!.muted = true;
        audioUnmuted = false;
        syncAudioButton();
        active.videoEl!.play().catch(() => {});
      });
    } else {
      active.videoEl.pause();
    }
  }

  lastRafTimestamp = performance.now();
}

function syncAudioButton(): void {
  const btn = document.getElementById('btn-audio') as HTMLButtonElement;
  btn.setAttribute('aria-pressed', audioUnmuted ? 'true' : 'false');
  btn.textContent = audioUnmuted ? 'Audio: On' : 'Audio: Muted';
}

async function seekToFrame(targetFrame: number): Promise<void> {
  const active = deck.getActive();
  if (active.kind === 'webcam') return;

  const fps = getEffectiveFps(active);
  const totalFrames = getTotalFrames(active);
  const clampedFrame = Math.max(0, Math.min(totalFrames - 1, Math.round(targetFrame)));
  const targetTime = clampedFrame / fps;

  if (active.kind === 'video' && active.videoEl) {
    if (seekInFlight) return;
    seekInFlight = true;
    const v = active.videoEl;
    try {
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          v.removeEventListener('seeked', finish);
          resolve();
        };
        setTimeout(finish, 400);
        v.addEventListener('seeked', finish, { once: true });
        v.currentTime = Math.min(Math.max(0, active.durationSec - 0.001), targetTime);
      });
      renderCurrentFrame();
    } finally {
      seekInFlight = false;
    }
  } else {
    virtualTimeSec = targetTime;
    renderCurrentFrame();
  }
}

function activateMediaItem(item: MediaItem, autoPlay = true): void {
  deck.setActive(item.id);
  renderer.setSourceDimensions(item.width, item.height);
  virtualTimeSec = 0;
  currentFrameIdx = 0;

  const outInput = document.getElementById('export-filename') as HTMLInputElement;
  const stem = stemOfFilename(item.name)
    .replace(/[^a-zA-Z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase();
  outInput.value = `${stem || 'output'}_ascii.mp4`;

  if (item.kind === 'video' && item.videoEl) {
    item.videoEl.currentTime = 0;
    item.videoEl.loop = loopEnabled;
    item.videoEl.playbackRate = playSpeed;
    item.videoEl.muted = !audioUnmuted;
  }

  updateSourceDropdown();
  updateMetadataBar();
  updateCliPreview();
  setPlaying(autoPlay);
  renderCurrentFrame();
}

async function handleUploadedFiles(fileList: FileList | File[]): Promise<void> {
  const files = Array.from(fileList);
  if (files.length === 0) return;

  let lastAdded: MediaItem | null = null;
  const errors: string[] = [];

  for (const file of files) {
    try {
      const added = await deck.addFile(file, getTargetFps());
      lastAdded = added;
    } catch (err) {
      errors.push(err instanceof Error ? err.message : String(err));
    }
  }

  if (lastAdded) {
    activateMediaItem(lastAdded, true);
    showToast(`Loaded "${lastAdded.name}" locally (${lastAdded.width}x${lastAdded.height})`);
  } else if (errors.length > 0) {
    showToast(errors[0]);
  }
}

function animationTick(now: number): void {
  const dt = Math.min(0.1, Math.max(0, (now - lastRafTimestamp) / 1000));
  lastRafTimestamp = now;

  if (isPlaying && !exporter.isRunning) {
    const active = deck.getActive();
    if (active.kind === 'video' && active.videoEl) {
      if (active.videoEl.ended) {
        if (loopEnabled) {
          active.videoEl.currentTime = 0;
          active.videoEl.play().catch(() => {});
        } else {
          setPlaying(false);
        }
      }
      renderCurrentFrame();
    } else if (active.kind === 'webcam') {
      renderCurrentFrame();
    } else {
      virtualTimeSec += dt * playSpeed;
      if (virtualTimeSec >= active.durationSec) {
        if (loopEnabled) {
          virtualTimeSec = virtualTimeSec % active.durationSec;
        } else {
          virtualTimeSec = active.durationSec;
          setPlaying(false);
        }
      }
      renderCurrentFrame();
    }
  }

  requestAnimationFrame(animationTick);
}

function updateExportUI(st: ExportProgress): void {
  const box = document.getElementById('export-box') as HTMLElement;
  const btn = document.getElementById('btn-export') as HTMLButtonElement;
  const bar = document.getElementById('export-bar') as HTMLProgressElement;
  const msg = document.getElementById('export-msg') as HTMLElement;
  const det = document.getElementById('export-detail') as HTMLElement;
  const cancelBtn = document.getElementById('btn-cancel-export') as HTMLButtonElement;

  if (st.state === 'idle') {
    box.hidden = true;
    btn.disabled = false;
    return;
  }

  box.hidden = false;
  const pct = st.totalFrames > 0 ? Math.min(100, (st.framesDone / st.totalFrames) * 100) : 0;
  bar.value = pct;
  msg.textContent = st.message;
  det.textContent = `${st.framesDone} / ${st.totalFrames} frames (${pct.toFixed(1)}%) • ${st.fpsThroughput} fps • ${st.elapsedSec}s`;

  if (st.state === 'running') {
    btn.disabled = true;
    cancelBtn.hidden = false;
  } else {
    btn.disabled = false;
    cancelBtn.hidden = true;
    if (st.state === 'done') {
      showToast(st.message);
    } else if (st.state === 'error' || st.state === 'cancelled') {
      showToast(st.message);
    }
  }
}

function wireControls(): void {
  // File picker upload
  const fileInput = document.getElementById('media-file-input') as HTMLInputElement;
  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleUploadedFiles(fileInput.files);
      fileInput.value = '';
    }
  });

  // Global & stage drag-and-drop
  let dragDepth = 0;
  const dropOverlay = document.getElementById('drop-overlay') as HTMLElement;
  const sidebarDrop = document.getElementById('sidebar-dropzone') as HTMLElement;

  window.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    dragDepth++;
    dropOverlay.hidden = false;
    sidebarDrop.classList.add('drag-active');
  });

  window.addEventListener('dragover', (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });

  window.addEventListener('dragleave', (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      dropOverlay.hidden = true;
      sidebarDrop.classList.remove('drag-active');
    }
  });

  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.hidden = true;
    sidebarDrop.classList.remove('drag-active');
    if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
      handleUploadedFiles(e.dataTransfer.files);
    }
  });

  // Webcam toggle
  document.getElementById('btn-webcam')?.addEventListener('click', async () => {
    const active = deck.getActive();
    if (active.kind === 'webcam') {
      deck.stopWebcam();
      activateMediaItem(deck.getActive(), true);
      showToast('Stopped local webcam');
      return;
    }
    try {
      const cam = await deck.startWebcam();
      activateMediaItem(cam, true);
      showToast('Live webcam ASCII feed active (100% local)');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Could not open webcam');
    }
  });

  // Source selector
  document.getElementById('video-select')?.addEventListener('change', (e) => {
    const id = (e.target as HTMLSelectElement).value;
    const item = deck.setActive(id);
    activateMediaItem(item, isPlaying);
  });

  // Transport controls
  document.getElementById('btn-play')?.addEventListener('click', () => setPlaying(!isPlaying));
  document.getElementById('btn-prev')?.addEventListener('click', () => {
    setPlaying(false);
    seekToFrame(currentFrameIdx - 1);
  });
  document.getElementById('btn-next')?.addEventListener('click', () => {
    setPlaying(false);
    seekToFrame(currentFrameIdx + 1);
  });

  const timelineSlider = document.getElementById('timeline-slider') as HTMLInputElement;
  timelineSlider.addEventListener('input', () => {
    setPlaying(false);
    const frame = Number(timelineSlider.value);
    syncSliderFill(timelineSlider, `Frame ${frame}`);
    seekToFrame(frame);
  });

  document.getElementById('speed-select')?.addEventListener('change', (e) => {
    playSpeed = Number((e.target as HTMLSelectElement).value) || 1.0;
    const active = deck.getActive();
    if (active.kind === 'video' && active.videoEl) {
      active.videoEl.playbackRate = playSpeed;
    }
  });

  document.getElementById('btn-loop')?.addEventListener('click', (e) => {
    loopEnabled = !loopEnabled;
    const btn = e.currentTarget as HTMLButtonElement;
    btn.setAttribute('aria-pressed', loopEnabled ? 'true' : 'false');
    btn.textContent = loopEnabled ? 'Loop: On' : 'Loop: Off';
    const active = deck.getActive();
    if (active.kind === 'video' && active.videoEl) {
      active.videoEl.loop = loopEnabled;
    }
  });

  document.getElementById('btn-audio')?.addEventListener('click', () => {
    audioUnmuted = !audioUnmuted;
    syncAudioButton();
    const active = deck.getActive();
    if (active.kind === 'video' && active.videoEl) {
      active.videoEl.muted = !audioUnmuted;
    }
  });

  document.getElementById('btn-compare')?.addEventListener('click', (e) => {
    compareOriginal = !compareOriginal;
    const btn = e.currentTarget as HTMLButtonElement;
    btn.setAttribute('aria-pressed', compareOriginal ? 'true' : 'false');
    (document.getElementById('stage-badge') as HTMLElement).hidden = !compareOriginal;
    if (!isPlaying) renderCurrentFrame();
  });

  document.getElementById('btn-fullscreen')?.addEventListener('click', () => {
    const stage = document.getElementById('canvas-stage') as HTMLElement;
    if (!document.fullscreenElement) stage.requestFullscreen?.();
    else document.exitFullscreen?.();
  });

  const savePngHandler = async () => {
    const active = deck.getActive();
    const pngName = `${stemOfFilename(active.name)}_ascii.png`;
    try {
      await downloadCanvasPng(canvas, pngName);
      showToast(`Downloaded ${pngName}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to save PNG');
    }
  };
  document.getElementById('btn-snapshot')?.addEventListener('click', savePngHandler);
  document.getElementById('btn-export-png')?.addEventListener('click', savePngHandler);

  // Color Mode buttons
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.mode-btn')) {
    btn.addEventListener('click', () => {
      params.color_mode = (btn.dataset.mode as ColorMode) || 'palette';
      syncUIFromParams();
      applyParamsAndRefresh();
    });
  }

  // Character Fill Mode buttons & input
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.char-mode-btn')) {
    btn.addEventListener('click', () => {
      const nextMode = (btn.dataset.cmode as CharMode) || 'ramp';
      params.char_mode = nextMode;
      if (nextMode === 'word' && params.custom_chars === ASCII_RAMP) {
        params.custom_chars = 'PIXELGLYPH ';
      } else if (nextMode === 'ramp' && params.custom_chars === 'PIXELGLYPH ') {
        params.custom_chars = ASCII_RAMP;
      }
      syncUIFromParams();
      applyParamsAndRefresh();
    });
  }

  document.getElementById('char-set-input')?.addEventListener('input', (e) => {
    params.custom_chars = (e.target as HTMLInputElement).value;
    syncUIFromParams();
    applyParamsAndRefresh();
  });

  // Text Overlays & Canvas click/drag placement
  document.getElementById('btn-place-canvas')?.addEventListener('click', () => {
    setPlaceMode(!placeOnCanvas);
    if (placeOnCanvas && params.overlays.length === 0) {
      showToast('Click anywhere on the stage to place ASCII text');
    }
  });

  document.getElementById('btn-add-overlay')?.addEventListener('click', () => {
    const newOv: TextOverlay = {
      text: 'PIXELGLYPH',
      x_norm: 0.5,
      y_norm: 0.86,
      align: 'center',
      color_source: 'accent',
      custom_hex: '#FFFFFF',
      bg_box: true,
      enabled: true,
    };
    params.overlays.push(newOv);
    selectedOverlayIdx = params.overlays.length - 1;
    setPlaceMode(true);
    renderOverlayControls();
    applyParamsAndRefresh();
    const ta = document.getElementById('ov-text') as HTMLTextAreaElement;
    ta.focus();
    ta.select();
  });

  document.getElementById('ov-text')?.addEventListener('input', (e) => {
    if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
      const val = (e.target as HTMLTextAreaElement).value;
      params.overlays[selectedOverlayIdx].text = val;
      const labels = document.querySelectorAll('.overlay-item-label');
      if (labels[selectedOverlayIdx]) {
        labels[selectedOverlayIdx].textContent =
          `${selectedOverlayIdx + 1}. ${(val || '(empty)').replace(/\n/g, ' ↵ ')}`;
      }
      applyParamsAndRefresh();
    }
  });

  document.getElementById('ov-color-source')?.addEventListener('change', (e) => {
    if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
      const val = (e.target as HTMLSelectElement).value as OverlayColorSource;
      params.overlays[selectedOverlayIdx].color_source = val;
      (document.getElementById('ov-custom-hex') as HTMLInputElement).hidden = val !== 'custom';
      applyParamsAndRefresh();
    }
  });

  document.getElementById('ov-custom-hex')?.addEventListener('input', (e) => {
    if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
      params.overlays[selectedOverlayIdx].custom_hex = (
        e.target as HTMLInputElement
      ).value.toUpperCase();
      applyParamsAndRefresh();
    }
  });

  document.getElementById('ov-align')?.addEventListener('change', (e) => {
    if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
      params.overlays[selectedOverlayIdx].align = (
        e.target as HTMLSelectElement
      ).value as OverlayAlign;
      applyParamsAndRefresh();
    }
  });

  document.getElementById('ov-bg-box')?.addEventListener('change', (e) => {
    if (selectedOverlayIdx >= 0 && params.overlays[selectedOverlayIdx]) {
      params.overlays[selectedOverlayIdx].bg_box = (e.target as HTMLInputElement).checked;
      applyParamsAndRefresh();
    }
  });

  function moveOverlayFromPointer(e: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const xn = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const yn = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));

    if (params.overlays.length === 0) {
      params.overlays.push({
        text: 'TYPE HERE',
        x_norm: xn,
        y_norm: yn,
        align: 'center',
        color_source: 'accent',
        custom_hex: '#FFFFFF',
        bg_box: true,
        enabled: true,
      });
      selectedOverlayIdx = 0;
      renderOverlayControls();
      const ta = document.getElementById('ov-text') as HTMLTextAreaElement;
      ta.focus();
      ta.select();
    } else {
      if (selectedOverlayIdx < 0) selectedOverlayIdx = 0;
      params.overlays[selectedOverlayIdx].x_norm = xn;
      params.overlays[selectedOverlayIdx].y_norm = yn;
      const posEl = document.getElementById('ov-pos-readout');
      if (posEl) {
        posEl.textContent = `${Math.round(xn * 100)}%, ${Math.round(yn * 100)}%`;
      }
    }
    applyParamsAndRefresh();
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (!placeOnCanvas && params.overlays.length === 0) return;
    if (!placeOnCanvas && selectedOverlayIdx < 0) return;
    isDraggingOverlay = true;
    canvas.setPointerCapture?.(e.pointerId);
    moveOverlayFromPointer(e);
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!isDraggingOverlay) return;
    moveOverlayFromPointer(e);
  });

  canvas.addEventListener('pointerup', (e) => {
    if (isDraggingOverlay) {
      isDraggingOverlay = false;
      canvas.releasePointerCapture?.(e.pointerId);
    }
  });

  // Color pickers & hex inputs
  const roles: ('shadow' | 'primary' | 'accent')[] = ['shadow', 'primary', 'accent'];
  for (const role of roles) {
    const picker = document.getElementById(`pick-${role}`) as HTMLInputElement;
    const hexBox = document.getElementById(`hex-${role}`) as HTMLInputElement;

    picker.addEventListener('input', () => {
      const norm = normalizeHex(picker.value);
      hexBox.value = norm;
      hexBox.setCustomValidity('');
      if (role === 'shadow') params.shadow_hex = norm;
      else if (role === 'primary') params.primary_hex = norm;
      else params.accent_hex = norm;
      syncUIFromParams();
      applyParamsAndRefresh();
    });

    hexBox.addEventListener('input', () => {
      hexBox.setCustomValidity('');
      const cleaned = hexBox.value.trim();
      if (/^#?[0-9A-Fa-f]{6}$/.test(cleaned)) {
        const norm = normalizeHex(cleaned);
        picker.value = norm.toLowerCase();
        if (role === 'shadow') params.shadow_hex = norm;
        else if (role === 'primary') params.primary_hex = norm;
        else params.accent_hex = norm;
        syncUIFromParams();
        applyParamsAndRefresh();
      }
    });

    hexBox.addEventListener('blur', () => {
      const cleaned = hexBox.value.trim();
      if (!/^#?[0-9A-Fa-f]{6}$/.test(cleaned)) {
        hexBox.setCustomValidity('Enter a 6-digit hex color such as #39FF14.');
      } else {
        hexBox.setCustomValidity('');
        hexBox.value = normalizeHex(cleaned);
      }
    });
  }

  // Range sliders
  const bindSlider = (
    id: string,
    valId: string,
    fmt: (v: number) => string,
    applyVal: (v: number) => void
  ) => {
    const el = document.getElementById(id) as HTMLInputElement;
    el.addEventListener('input', () => {
      const num = Number(el.value);
      applyVal(num);

      // Keep thresholds strictly ordered: 0 <= black < primary < accent <= 255
      if (params.primary_threshold <= params.black_threshold) {
        params.primary_threshold = Math.min(253, params.black_threshold + 1);
        setSlider(
          'sl-primary',
          'val-primary',
          params.primary_threshold,
          String(params.primary_threshold)
        );
      }
      if (params.accent_threshold <= params.primary_threshold) {
        params.accent_threshold = Math.min(255, params.primary_threshold + 1);
        setSlider(
          'sl-accent',
          'val-accent',
          params.accent_threshold,
          String(params.accent_threshold)
        );
      }

      const txt = fmt(Number(el.value));
      const lbl = document.getElementById(valId);
      if (lbl) lbl.textContent = txt;
      syncSliderFill(el, txt);
      applyParamsAndRefresh();
    });
  };

  bindSlider('sl-cols', 'val-cols', (v) => `${v} cols`, (v) => (params.cols = v));
  bindSlider(
    'sl-saturation',
    'val-saturation',
    (v) => `${v.toFixed(2)}x`,
    (v) => (params.saturation = v)
  );
  bindSlider('sl-black', 'val-black', (v) => `${v}`, (v) => (params.black_threshold = v));
  bindSlider('sl-primary', 'val-primary', (v) => `${v}`, (v) => (params.primary_threshold = v));
  bindSlider('sl-accent', 'val-accent', (v) => `${v}`, (v) => (params.accent_threshold = v));
  bindSlider(
    'sl-noise',
    'val-noise',
    (v) => `${v.toFixed(2)} (±${Math.round(v * 16)})`,
    (v) => (params.noise = v)
  );
  bindSlider(
    'sl-spark',
    'val-spark',
    (v) => `${(v * 100).toFixed(1)}%`,
    (v) => (params.spark_rate = v)
  );
  bindSlider('sl-contrast', 'val-contrast', (v) => `${v.toFixed(2)}x`, (v) => (params.contrast = v));
  bindSlider('sl-gamma', 'val-gamma', (v) => `${v.toFixed(2)}`, (v) => (params.gamma = v));
  bindSlider('sl-edge', 'val-edge', (v) => `${v.toFixed(2)}`, (v) => (params.edge_boost = v));

  // Reset
  document.getElementById('btn-reset')?.addEventListener('click', () => {
    params = createDefaultParams();
    selectedOverlayIdx = -1;
    setPlaceMode(false);
    syncUIFromParams();
    applyParamsAndRefresh();
    showToast('Reset parameters to cyber-lime defaults');
  });

  // Export FPS & filename
  document.getElementById('export-filename')?.addEventListener('input', updateCliPreview);
  document.getElementById('export-fps')?.addEventListener('change', () => {
    updateMetadataBar();
    updateCliPreview();
  });

  document.getElementById('btn-copy-cli')?.addEventListener('click', async () => {
    const cmd = document.getElementById('cli-preview')?.textContent || '';
    await navigator.clipboard?.writeText(cmd);
    showToast('Copied Python CLI command to clipboard');
  });

  // Local MP4 Export
  document.getElementById('btn-export')?.addEventListener('click', async () => {
    if (exporter.isRunning) return;
    setPlaying(false);
    const outName =
      (document.getElementById('export-filename') as HTMLInputElement).value.trim() ||
      'output_ascii.mp4';
    const fps = getTargetFps();

    await exporter.exportVideo({
      media: deck.getActive(),
      renderer,
      demoSource: deck.demo,
      previewCanvas: canvas,
      filename: outName,
      fps,
      onProgress: (st) => updateExportUI(st),
    });
  });

  document.getElementById('btn-cancel-export')?.addEventListener('click', () => {
    exporter.cancel();
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    const activeEl = document.activeElement as HTMLElement | null;
    const tag = activeEl?.tagName;
    if (tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (tag === 'INPUT' && (activeEl as HTMLInputElement).type === 'text') return;

    if (e.code === 'Space' && tag !== 'BUTTON') {
      e.preventDefault();
      setPlaying(!isPlaying);
    } else if (e.code === 'ArrowRight' && (activeEl as HTMLInputElement)?.type !== 'range') {
      e.preventDefault();
      setPlaying(false);
      const step = e.shiftKey ? Math.round(getTargetFps() * 5) : 1;
      seekToFrame(currentFrameIdx + step);
    } else if (e.code === 'ArrowLeft' && (activeEl as HTMLInputElement)?.type !== 'range') {
      e.preventDefault();
      setPlaying(false);
      const step = e.shiftKey ? Math.round(getTargetFps() * 5) : 1;
      seekToFrame(currentFrameIdx - step);
    } else if (e.key === 'f' || e.key === 'F') {
      document.getElementById('btn-fullscreen')?.click();
    } else if (e.key === 'o' || e.key === 'O') {
      document.getElementById('btn-compare')?.click();
    }
  });
}

function init(): void {
  wireControls();
  updateSourceDropdown();
  syncUIFromParams();
  renderCurrentFrame();
  lastRafTimestamp = performance.now();
  requestAnimationFrame(animationTick);
}

init();
