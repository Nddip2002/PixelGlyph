# PixelGlyph — Local Browser Web App & Python ASCII Video Studio

Convert any video or image into stylized, 3-color or 24-bit **"noisy ASCII art"** rendered on a pure `#000000` canvas.

![PixelGlyph Preview — Blade Runner 2049 in Full-Color Binary ASCII](./preview.png)

Includes:
1. **Vercel-Ready Client-Side Web App (`index.html` + `src/`):** Runs **100% locally in the user's browser** using a pre-rasterized 32-bit glyph atlas and hardware-accelerated WebCodecs (`VideoEncoder` + `mp4-muxer`). Users upload or drag-and-drop their own videos/images and export H.264 `.mp4` (with original audio) or `.png` directly on their own computer — **zero media ever leaves their device**.
2. **Python CLI & Local Studio (`ascii_video.py` + `ascii_studio.py`):** High-performance NumPy + OpenCV + FFmpeg CLI batch encoder.

---

## Web App (Vercel / Local Browser)

```bash
npm install
npm run dev      # Start local Vite dev server
npm run build    # Build static bundle into dist/ for Vercel
```

Deploy directly to **Vercel** (auto-detected via `vercel.json` / Vite preset: Build Command `npm run build`, Output Directory `dist`).

---

## Features

- **3-Color Palette, Full Video Color & Hybrid Modes on `#000000`:**
  - **3-Color Palette (`--color-mode palette`):** Shadow (`#5A5A5A`), Primary Structure (`#EBEBEB`), and Accent Pop (`#39FF14` / `#FF3B5C` / `#00F0FF`) + ~1.5% mid-tone sparks.
  - **Full Video Colors (`--full-color` / `--color-mode full`):** True 24-bit RGB colors sampled directly from the source video with adjustable `--saturation`.
  - **Hybrid (`--color-mode hybrid`):** True 24-bit video colors with your chosen Accent Pop color on peak highlights and sparks.
- **Controlled Analog CRT Shimmer:** Per-frame `±12` brightness micro-jitter gives dark and mid-tone characters organic analog grain while locking deep blacks (`brightness < 12`) to pure `#000000`.
- **Fast Vectorized CPU Rendering:** Pre-rasterizes all `(color, character)` glyph bitmaps once into a compact NumPy atlas and composites frames via vectorized 5D block blitting (no per-character `ImageDraw.text()` bottleneck).
- **Lossless Audio & H.264 Export:** Streams raw frames directly into `ffmpeg` (`libx264`, `-crf 18`, `-pix_fmt yuv420p`) while copying the original audio stream if present, with automatic fallback to OpenCV `VideoWriter` when `ffmpeg` is not installed.

---

## Installation

Requires **Python 3.10+** (and `ffmpeg` on `PATH` recommended for H.264 + audio preservation).

```bash
pip install -r requirements.txt
```

---

## Quick Start Workflow

### Option A: Interactive Browser Studio (Live ASCII Player & Color Tuner)

Launch the local Browser Studio to **watch the full video play live in ASCII**, scrub through the timeline, pick any custom Shadow / Primary / Accent colors in real time, adjust density & shimmer sliders on the fly, and export the final `.mp4` with one click:

```bash
python ascii_studio.py
# (or: python ascii_video.py --studio)
```

This automatically loads `.mp4` videos in the folder and opens `http://127.0.0.1:8765` in your browser.
- **Shortcuts:** `Space` (Play/Pause), `←` / `→` (Frame step, `+Shift` = ±5s), `O` (Compare Original vs ASCII), `F` (Fullscreen ASCII player).

---

### Option B: CLI Batch Mode

#### 1. Tune Colors & Density First (`--preview`)

Render the middle frame of your video to `preview.png` in `<1 second` before encoding the full clip:

```bash
# Default 160-column grid with the 'cyber-lime' palette -> writes preview.png
python ascii_video.py --input input.mp4 --preview

# Try higher column density and another preset ('crimson-noir', 'ice-cyan', 'amber-crt', 'violet-pulse')
python ascii_video.py --input input.mp4 --cols 200 --palette crimson-noir --noise 0.75 --preview
```

### 2. Export the Full `.mp4` Video

Once `preview.png` looks dialed in, drop `--preview` and specify `--output`:

```bash
# Full 1080p H.264 MP4 export (matches source FPS and copies original audio)
python ascii_video.py --input input.mp4 --output output_ascii.mp4 --cols 200 --palette crimson-noir

# Full 24-bit original video colors in ASCII
python ascii_video.py --input input.mp4 --output full_color_ascii.mp4 --full-color --saturation 1.35 --cols 200

# Build the video image out of a repeating custom word/phrase + stamp text in the frame
python ascii_video.py --input input.mp4 --output word_ascii.mp4 --word "BLADE RUNNER " --overlay-text "CYBER 2049" --overlay-pos 0.5,0.88 --overlay-color accent

# Custom hex palette overrides + custom FPS and brightness cutoffs
python ascii_video.py \
  --input input.mp4 \
  --output custom_ascii.mp4 \
  --cols 160 \
  --fps 24 \
  --color-shadow "#5A5A5A" \
  --color-primary "#EBEBEB" \
  --color-accent "#39FF14" \
  --thresholds 12,88,212 \
  --spark-rate 0.015 \
  --noise 0.75
```

---

## CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | *(required)* | Input `.mp4` (or any OpenCV-supported) video file. |
| `-o`, `--output` | `<stem>_ascii.mp4` / `preview.png` | Output `.mp4` path (or image path when `--preview` is passed). |
| `--cols` | `160` | ASCII character columns (rows auto-scale using exact glyph aspect ratio ~`0.5`). |
| `--width` | *auto (`1920` / `1080`)* | Optional target output pixel width (padded to even pixels for `yuv420p`). |
| `--fps` | *match source* | Target output FPS (timeline-resampled so audio stays in sync). |
| `--color-mode` | `palette` | `palette` (3-color), `full` (24-bit video RGB), or `hybrid` (video RGB + accent pop). |
| `--full-color` | `False` | Shortcut for `--color-mode full`. |
| `--saturation` | `1.30` | Color saturation multiplier in `full` / `hybrid` modes (`0.0` = grayscale). |
| `--palette` | `cyber-lime` | Preset (`cyber-lime`, `crimson-noir`, `ice-cyan`, `amber-crt`, `violet-pulse`) or `#SHADOW,#PRIMARY,#ACCENT`. |
| `--color-shadow` | *preset* | Custom hex override for shadow / low-tone characters. |
| `--color-primary` | *preset* | Custom hex override for primary structure characters. |
| `--color-accent` | *preset* | Custom hex override for highlight & mid-tone spark characters. |
| `--noise` | `0.75` | Analog shimmer intensity `0.0–1.0` (`0.75` = `±12` brightness jitter; `0.0` = static). |
| `--thresholds` | `12,88,212` | Brightness cutoffs `BLACK,PRIMARY,ACCENT` (`0..255`). |
| `--accent-threshold` | `212` | Single-value shortcut to adjust the highlight cutoff. |
| `--spark-rate` | `0.015` | Mid-tone accent spark probability (`0.015` = 1.5%). |
| `--contrast` | `1.15` | Pre-quantization luminance contrast multiplier (`1.0` = neutral). |
| `--gamma` | `0.95` | Pre-quantization gamma adjustment (`1.0` = linear). |
| `--edge-boost` | `0.30` | Silhouette edge sharpening strength (`0.0` = disabled). |
| `--chars` | `" .:-=+*xX08#%@$"` | Custom sparse-to-dense ASCII character ramp (e.g. `" .01"` or `" ░▒▓█"`). |
| `--word` | `None` | Tile a repeating word/phrase across the grid to form the video image. |
| `--overlay-text` | `None` | Stamp custom ASCII text directly into the frame (`\n` for multi-line). |
| `--overlay-pos` | `0.50,0.88` | Normalized `X,Y` position (`0.0..1.0`) for `--overlay-text`. |
| `--overlay-color` | `accent` | `accent`, `primary`, `shadow`, `video`, or custom `#RRGGBB`. |
| `--no-overlay-box` | `False` | Disable the pure `#000000` backdrop box behind `--overlay-text`. |
| `--font` | *auto OS monospace* | Path to a custom `.ttf` / `.ttc` / `.otf` monospace font. |
| `--seed` | `None` | Optional RNG seed for deterministic shimmer and sparks. |
| `--preview` | `False` | Render a single middle frame to `preview.png` in `<1s` and exit. |
