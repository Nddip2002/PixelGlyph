#!/usr/bin/env python3
"""
ascii_video.py — High-performance 3-color "noisy ASCII art" MP4 video converter.

Renders any input video into a stylized monospace ASCII grid on a pure #000000
canvas using a 3-color palette (shadow, primary structure, accent pop + subtle
mid-tone sparks) and controlled CRT/analog brightness micro-jitter.

Performance architecture:
- Pre-rasterizes every (color, character) glyph tile once into a compact L1/L2-
  resident NumPy BGR atlas.
- Vectorizes luminance quantization, micro-jitter, spark sampling, and 5D block
  blitting per frame without per-character Python/Pillow draw loops.
- Streams raw BGR24 frames directly into FFmpeg over stdin (`libx264`, CRF 18,
  `yuv420p`) while losslessly copying the source audio track if present, with
  automatic fallback to OpenCV `VideoWriter` if `ffmpeg` is unavailable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


# ==============================================================================
# TOP-OF-FILE VISUAL & PALETTE CONFIGURATION
# ==============================================================================

BACKGROUND_HEX: str = "#000000"

# Sharp, weighted character density ramp from sparse (space) to dense ($).
ASCII_RAMP: str = " .:-=+*xX08#%@$"

# Default grid density & character aspect ratio fallback (width / height).
DEFAULT_COLS: int = 160
DEFAULT_CHAR_ASPECT: float = 0.50

# Target output widths when --width is not explicitly specified.
DEFAULT_TARGET_WIDTH_LANDSCAPE: int = 1920
DEFAULT_TARGET_WIDTH_PORTRAIT: int = 1080


@dataclass(frozen=True, slots=True)
class Palette:
    """Three-tier ASCII color palette on top of a pure #000000 canvas."""

    name: str
    shadow_hex: str    # Low-brightness details & subtle background texture
    primary_hex: str   # Mid-to-bright core subject shapes & edges
    accent_hex: str    # High-brightness highlights & randomized mid-tone sparks


PALETTE_PRESETS: dict[str, Palette] = {
    "cyber-lime": Palette(
        name="cyber-lime",
        shadow_hex="#5A5A5A",
        primary_hex="#EBEBEB",
        accent_hex="#39FF14",
    ),
    "crimson-noir": Palette(
        name="crimson-noir",
        shadow_hex="#5A5A5A",
        primary_hex="#EBEBEB",
        accent_hex="#FF3B5C",
    ),
    "ice-cyan": Palette(
        name="ice-cyan",
        shadow_hex="#4B5563",
        primary_hex="#F0F6FC",
        accent_hex="#00F0FF",
    ),
    "amber-crt": Palette(
        name="amber-crt",
        shadow_hex="#5C5346",
        primary_hex="#F2EAD3",
        accent_hex="#FFB000",
    ),
    "violet-pulse": Palette(
        name="violet-pulse",
        shadow_hex="#564D65",
        primary_hex="#EFEBF7",
        accent_hex="#C77DFF",
    ),
}

DEFAULT_PALETTE_NAME: str = "cyber-lime"

# Brightness thresholds (0-255):
#   [0 .. BLACK_THRESHOLD - 1]             -> Pure #000000 empty space (no jitter)
#   [BLACK_THRESHOLD .. PRIMARY_THRESHOLD) -> Shadow / Low-Tone color
#   [PRIMARY_THRESHOLD .. ACCENT_THRESHOLD)-> Primary Structure color (+ rare sparks)
#   [ACCENT_THRESHOLD .. 255]              -> Accent Pop color
DEFAULT_BLACK_THRESHOLD: int = 12
DEFAULT_PRIMARY_THRESHOLD: int = 88
DEFAULT_ACCENT_THRESHOLD: int = 212

# Controlled analog noise / shimmer settings:
# At DEFAULT_NOISE (0.75), micro-jitter is round(0.75 * 16) = ±12 brightness levels.
# Setting --noise 0.0 disables shimmer; --noise 1.0 yields ±16 levels.
DEFAULT_NOISE: float = 0.75
MAX_JITTER_LEVELS: int = 16
DEFAULT_SPARK_RATE: float = 0.015  # ~1.5% accent spark probability in mid-tones

# Pre-processing tone & silhouette defaults:
DEFAULT_CONTRAST: float = 1.15
DEFAULT_GAMMA: float = 0.95
DEFAULT_EDGE_BOOST: float = 0.30
RAMP_WEIGHT_EXPONENT: float = 0.92

# Color rendering modes:
#   "palette" -> 3-color stylized palette (Shadow / Primary / Accent + sparks)
#   "full"    -> True 24-bit RGB colors sampled directly from the source video
#   "hybrid"  -> Full source video colors + Accent Pop on highlights & sparks
COLOR_MODES: tuple[str, ...] = ("palette", "full", "hybrid")
DEFAULT_COLOR_MODE: str = "palette"
DEFAULT_SATURATION: float = 1.30

# Character grid fill modes & presets:
#   "ramp" -> Map pixel brightness across sparse-to-dense character string
#   "word" -> Tile a repeating custom word/phrase across the character grid
CHAR_MODES: tuple[str, ...] = ("ramp", "word")
DEFAULT_CHAR_MODE: str = "ramp"

CHAR_PRESETS: dict[str, tuple[str, str]] = {
    "sharp-default": ("ramp", ASCII_RAMP),
    "binary-01": ("ramp", " .01"),
    "blocks": ("ramp", " ░▒▓█"),
    "minimal-dots": ("ramp", " .:oO0@"),
    "slash-glitch": ("ramp", " ./|\\xX#"),
    "matrix-stream": ("word", "01101001 "),
}

# Cross-platform monospace font candidates in priority order.
MONOSPACE_FONT_CANDIDATES: tuple[str, ...] = (
    # Windows
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    # macOS
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/Library/Fonts/Courier New.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    # Fontconfig / Pillow lookup names
    "consola.ttf",
    "Consolas",
    "DejaVuSansMono.ttf",
    "Menlo.ttc",
    "LiberationMono-Regular.ttf",
    "Courier New.ttf",
)


# ==============================================================================
# DATA STRUCTURES & COLOR / FONT UTILITIES
# ==============================================================================

@dataclass(frozen=True, slots=True)
class TextOverlay:
    """Grid-aligned ASCII text / character stamp placed directly in the frame."""

    text: str
    x_norm: float = 0.50         # Horizontal anchor in [0.0, 1.0]
    y_norm: float = 0.88         # Vertical anchor in [0.0, 1.0]
    align: str = "center"        # "left" | "center" | "right"
    color_source: str = "accent" # "accent" | "primary" | "shadow" | "custom" | "video"
    custom_hex: str = "#FFFFFF"
    bg_box: bool = True          # Clear pure #000000 cell box behind text
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Validated runtime configuration for the ASCII rendering pipeline."""

    cols: int
    target_width: int | None
    palette: Palette
    black_threshold: int
    primary_threshold: int
    accent_threshold: int
    noise: float
    spark_rate: float
    contrast: float
    gamma: float
    edge_boost: float
    font_path: str | None
    seed: int | None
    color_mode: str = DEFAULT_COLOR_MODE
    saturation: float = DEFAULT_SATURATION
    char_mode: str = DEFAULT_CHAR_MODE
    custom_chars: str = ASCII_RAMP
    overlays: tuple[TextOverlay, ...] = ()


@dataclass(frozen=True, slots=True)
class GridGeometry:
    """Resolved character cell, grid, and output video canvas dimensions."""

    cols: int
    rows: int
    font_size: int
    font_label: str
    cell_w: int
    cell_h: int
    grid_w: int
    grid_h: int
    canvas_w: int
    canvas_h: int
    pad_x: int
    pad_y: int


def normalize_hex(hex_str: str) -> str:
    """Validate and normalize a `#RGB` or `#RRGGBB` string to uppercase `#RRGGBB`."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color '{hex_str}'. Expected #RRGGBB or #RGB.")
    try:
        int(cleaned, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex digits in color '{hex_str}'.") from exc
    return f"#{cleaned.upper()}"


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    """Convert a hex color string to an OpenCV/FFmpeg `(B, G, R)` uint8 tuple."""
    norm = normalize_hex(hex_str)
    r = int(norm[1:3], 16)
    g = int(norm[3:5], 16)
    b = int(norm[5:7], 16)
    return (b, g, r)


def even_ceil(value: int) -> int:
    """Pad an integer dimension up to the nearest even number (required by yuv420p)."""
    return value + (value & 1)


def resolve_palette(
    palette_arg: str,
    shadow_override: str | None,
    primary_override: str | None,
    accent_override: str | None,
) -> Palette:
    """Resolve preset name or comma-separated hex triplet plus individual CLI overrides."""
    key = palette_arg.strip().lower()
    if key in PALETTE_PRESETS:
        base = PALETTE_PRESETS[key]
        name = base.name
        shadow, primary, accent = base.shadow_hex, base.primary_hex, base.accent_hex
    elif "," in palette_arg:
        parts = [p.strip() for p in palette_arg.split(",")]
        if len(parts) != 3:
            raise ValueError(
                "--palette custom triplet must contain 3 comma-separated hex colors: "
                "'#SHADOW,#PRIMARY,#ACCENT'."
            )
        name = "custom"
        shadow, primary, accent = (normalize_hex(p) for p in parts)
    else:
        presets_str = ", ".join(PALETTE_PRESETS.keys())
        raise ValueError(
            f"Unknown palette '{palette_arg}'. Choose from [{presets_str}] "
            "or pass '#SHADOW,#PRIMARY,#ACCENT'."
        )

    overridden = False
    if shadow_override:
        shadow = normalize_hex(shadow_override)
        overridden = True
    if primary_override:
        primary = normalize_hex(primary_override)
        overridden = True
    if accent_override:
        accent = normalize_hex(accent_override)
        overridden = True
    if overridden and not name.endswith("+custom") and name != "custom":
        name = f"{name}+custom"

    return Palette(
        name=name,
        shadow_hex=normalize_hex(shadow),
        primary_hex=normalize_hex(primary),
        accent_hex=normalize_hex(accent),
    )


def parse_thresholds(
    thresholds_arg: str | None,
    accent_override: int | None,
) -> tuple[int, int, int]:
    """Parse and validate `(black, primary, accent)` brightness thresholds in `0..255`."""
    black_t = DEFAULT_BLACK_THRESHOLD
    primary_t = DEFAULT_PRIMARY_THRESHOLD
    accent_t = DEFAULT_ACCENT_THRESHOLD

    if thresholds_arg is not None:
        parts = [p.strip() for p in thresholds_arg.split(",")]
        if len(parts) != 3:
            raise ValueError(
                "--thresholds must be 3 comma-separated integers 'BLACK,PRIMARY,ACCENT' "
                "(e.g. '12,88,212')."
            )
        try:
            black_t, primary_t, accent_t = (int(p) for p in parts)
        except ValueError as exc:
            raise ValueError("--thresholds values must be integers in 0..255.") from exc

    if accent_override is not None:
        accent_t = accent_override

    if not (0 <= black_t < primary_t < accent_t <= 255):
        raise ValueError(
            f"Thresholds must satisfy 0 <= BLACK < PRIMARY < ACCENT <= 255 "
            f"(got {black_t}, {primary_t}, {accent_t})."
        )
    return black_t, primary_t, accent_t


def discover_font_source(custom_font_path: str | None) -> str | None:
    """Locate the first loadable monospace TrueType/OpenType font on the host OS."""
    if custom_font_path is not None:
        path = Path(custom_font_path)
        if not path.is_file():
            raise FileNotFoundError(f"Custom font file not found: {custom_font_path}")
        try:
            ImageFont.truetype(str(path), size=16)
        except OSError as exc:
            raise ValueError(f"Unable to load font '{custom_font_path}': {exc}") from exc
        return str(path)

    windir = os.environ.get("WINDIR")
    candidates: list[str] = []
    if windir:
        for fname in ("consola.ttf", "CascadiaMono.ttf", "lucon.ttf", "cour.ttf"):
            candidates.append(str(Path(windir) / "Fonts" / fname))
    candidates.extend(MONOSPACE_FONT_CANDIDATES)

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            ImageFont.truetype(candidate, size=16)
            return candidate
        except OSError:
            continue

    return None


def load_font_at_size(
    font_source: str | bytes | None,
    font_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the resolved monospace font at a specific pixel size."""
    if isinstance(font_source, bytes):
        return ImageFont.truetype(io.BytesIO(font_source), size=font_size)
    if isinstance(font_source, str):
        return ImageFont.truetype(font_source, size=font_size)
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def measure_cell_metrics(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ramp: str = ASCII_RAMP,
) -> tuple[int, int, int]:
    """
    Measure tight monospace cell `(cell_w, cell_h, y_offset)` for `font`.

    Uses a shared typographic baseline (`y_offset`) across all characters in the
    ramp so punctuation (`.`, `-`, `=`) and full-height blocks (`#`, `@`, `$`)
    maintain crisp vertical alignment without clipping or excess line leading.
    """
    if hasattr(font, "getlength"):
        adv = float(font.getlength("M"))
    else:
        bbox_m = font.getbbox("M")
        adv = float(bbox_m[2] - bbox_m[0])
    cell_w = max(1, int(round(adv)))

    min_top = 10_000
    max_bottom = -10_000
    for ch in ramp:
        if ch == " ":
            continue
        bbox = font.getbbox(ch)
        min_top = min(min_top, int(bbox[1]))
        max_bottom = max(max_bottom, int(bbox[3]))

    if min_top >= max_bottom:
        min_top, max_bottom = 0, max(2, int(round(cell_w / DEFAULT_CHAR_ASPECT)))

    ink_h = max_bottom - min_top
    # Tight line spacing: keep character aspect near ~0.52 while guaranteeing
    # at least 2px vertical clearance so dense rows stay crisp and unclipped.
    target_h = int(round(cell_w / 0.52))
    cell_h = max(ink_h + 2, target_h, 2)
    y_offset = (cell_h - ink_h) // 2 - min_top
    return cell_w, cell_h, y_offset


# ==============================================================================
# CORE PRE-RASTERIZED ASCII RENDERING ENGINE
# ==============================================================================

class AsciiFrameRenderer:
    """
    High-speed vectorized ASCII frame renderer backed by a pre-rasterized NumPy
    glyph atlas.
    """

    def __init__(
        self,
        src_width: int,
        src_height: int,
        config: RenderConfig,
    ) -> None:
        self.src_width = src_width
        self.src_height = src_height
        self.config = config
        self.ramp = ASCII_RAMP

        self.font_source = discover_font_source(config.font_path)
        self._font_data: str | bytes | None = (
            Path(self.font_source).read_bytes()
            if (self.font_source and Path(self.font_source).is_file())
            else self.font_source
        )
        self.geometry, self._font, self._y_offset = self._resolve_geometry()

        # Build active glyph vocabulary (ramp + word pattern + on-frame text overlays),
        # pre-rasterized color/alpha atlases, LUTs, and repeating word grid.
        self.vocab: list[str] = [" "]
        self.char_to_idx: dict[str, int] = {" ": 0}
        self.ramp_step_indices: list[int] = []
        self._custom_color_tier: dict[str, int] = {}
        self.num_chars: int = 1
        self._word_char_grid: np.ndarray | None = None

        self.tone_lut = self._build_tone_lut()
        self.flat_atlas, self.alpha_atlas_u8 = self.rebuild_character_resources()

        # Derived noise & spark parameters.
        self.jitter_amplitude = int(round(config.noise * MAX_JITTER_LEVELS))
        self.spark_rate = config.spark_rate
        self.midtone_spark_floor = max(
            config.black_threshold,
            (config.black_threshold + config.primary_threshold) // 2,
        )
        self.rng = np.random.default_rng(config.seed)

        # Pre-allocated reusable frame buffers to avoid per-frame heap allocations.
        g = self.geometry
        self._grid_buffer = np.zeros((g.grid_h, g.grid_w, 3), dtype=np.uint8)
        self._grid_view_5d = self._grid_buffer.reshape(
            g.rows, g.cell_h, g.cols, g.cell_w, 3
        ).transpose(0, 2, 1, 3, 4)
        self._mask_2d = np.zeros((g.grid_h, g.grid_w), dtype=np.uint8)
        self._mask_view_4d = self._mask_2d.reshape(
            g.rows, g.cell_h, g.cols, g.cell_w
        ).transpose(0, 2, 1, 3)
        self._mask_3c = np.empty((g.grid_h, g.grid_w, 3), dtype=np.uint8)
        self._color_2d = np.empty((g.grid_h, g.grid_w, 3), dtype=np.uint8)

        if g.canvas_w == g.grid_w and g.canvas_h == g.grid_h:
            self._canvas: np.ndarray | None = None
        else:
            # Pure #000000 background canvas (padded to even pixels / target width).
            bg_bgr = hex_to_bgr(BACKGROUND_HEX)
            self._canvas = np.empty((g.canvas_h, g.canvas_w, 3), dtype=np.uint8)
            self._canvas[:] = bg_bgr

    def _resolve_geometry(
        self,
    ) -> tuple[GridGeometry, ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
        """Auto-fit monospace font size and grid rows to preserve exact aspect ratio."""
        cols = self.config.cols
        explicit_width = self.config.target_width is not None
        if self.config.target_width is not None:
            desired_w = self.config.target_width
        elif self.src_width >= self.src_height:
            desired_w = DEFAULT_TARGET_WIDTH_LANDSCAPE
        else:
            desired_w = DEFAULT_TARGET_WIDTH_PORTRAIT

        best_size = 14
        best_score = float("inf")
        best_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
        best_metrics = (8, 16, 0)

        # Estimate target font size from a single probe at 20px so we only
        # inspect a narrow neighborhood in memory rather than scanning 6..160.
        probe_font = load_font_at_size(self._font_data, 20)
        probe_adv = (
            float(probe_font.getlength("M"))
            if hasattr(probe_font, "getlength")
            else float(probe_font.getbbox("M")[2] - probe_font.getbbox("M")[0])
        )
        desired_cell_w = desired_w / float(cols)
        est_size = max(6, min(160, int(round(20.0 * desired_cell_w / max(1.0, probe_adv)))))
        search_lo = max(6, est_size - 5)
        search_hi = min(160, est_size + 5)

        for size in range(search_lo, search_hi + 1):
            font = load_font_at_size(self._font_data, size)
            cell_w, cell_h, y_off = measure_cell_metrics(font, self.ramp)
            grid_w = cols * cell_w

            if explicit_width and grid_w > desired_w and size > search_lo:
                # When --width is explicitly requested, stay within desired_w if possible.
                break

            diff = abs(desired_w - grid_w)
            if diff < best_score:
                best_score = diff
                best_size = size
                best_font = font
                best_metrics = (cell_w, cell_h, y_off)

        assert best_font is not None
        cell_w, cell_h, y_offset = best_metrics

        # Use the exact measured (cell_w / cell_h) ratio (~0.5) so characters
        # never stretch vertically or horizontally relative to the source frame.
        char_aspect = cell_w / float(cell_h)
        video_aspect_inv = self.src_height / float(self.src_width)
        rows = max(1, int(round(cols * video_aspect_inv * char_aspect)))

        grid_w = cols * cell_w
        grid_h = rows * cell_h

        if explicit_width and desired_w >= grid_w:
            target_h = max(grid_h, int(round(desired_w * video_aspect_inv)))
            canvas_w = even_ceil(desired_w)
            canvas_h = even_ceil(target_h)
        else:
            canvas_w = even_ceil(grid_w)
            canvas_h = even_ceil(grid_h)

        pad_x = (canvas_w - grid_w) // 2
        pad_y = (canvas_h - grid_h) // 2
        font_label = Path(self.font_source).name if self.font_source else "Pillow-Default"

        geom = GridGeometry(
            cols=cols,
            rows=rows,
            font_size=best_size,
            font_label=font_label,
            cell_w=cell_w,
            cell_h=cell_h,
            grid_w=grid_w,
            grid_h=grid_h,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            pad_x=pad_x,
            pad_y=pad_y,
        )
        return geom, best_font, y_offset

    def rebuild_character_resources(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the deduplicated character vocabulary across `custom_chars` and
        all `overlays`, rasterize color + alpha glyph atlases, and update
        `char_lut` and `_word_char_grid`.
        """
        cfg = self.config
        vocab: list[str] = [" "]
        char_to_idx: dict[str, int] = {" ": 0}

        def register_char(ch: str) -> int:
            if ch in ("\r", "\n", "\t"):
                return 0
            idx = char_to_idx.get(ch)
            if idx is None:
                idx = len(vocab)
                vocab.append(ch)
                char_to_idx[ch] = idx
            return idx

        raw_chars = cfg.custom_chars.replace("\r", "").replace("\n", " ").replace("\t", " ")
        if cfg.char_mode == "word":
            pattern = raw_chars if len(raw_chars) > 0 and raw_chars.strip() else "ASCII "
            pattern_indices = [register_char(ch) for ch in pattern]
            g = self.geometry
            total_cells = g.rows * g.cols
            pat_arr = np.array(pattern_indices, dtype=np.int32)
            self._word_char_grid = pat_arr[np.arange(total_cells) % len(pat_arr)].reshape(
                g.rows, g.cols
            )
            # Keep a fallback ramp step list if needed
            self.ramp_step_indices = [idx for idx in pattern_indices if idx != 0] or [
                register_char("#")
            ]
        else:
            self._word_char_grid = None
            # Strip at most one leading space (index 0 already represents deep black ' ').
            body = raw_chars[1:] if raw_chars.startswith(" ") else raw_chars
            if not body or not body.strip():
                body = ASCII_RAMP[1:]
            self.ramp_step_indices = [register_char(ch) for ch in body]

        # Register all characters and custom hex colors used by on-frame overlays.
        custom_tier_map: dict[str, int] = {}
        extra_colors_bgr: list[tuple[int, int, int]] = []
        for ov in cfg.overlays:
            if not ov.enabled or not ov.text:
                continue
            for ch in ov.text:
                register_char(ch)
            if ov.color_source == "custom":
                norm_h = normalize_hex(ov.custom_hex)
                if norm_h not in custom_tier_map:
                    custom_tier_map[norm_h] = 4 + len(extra_colors_bgr)
                    extra_colors_bgr.append(hex_to_bgr(norm_h))

        self.vocab = vocab
        self.char_to_idx = char_to_idx
        self._custom_color_tier = custom_tier_map
        self.num_chars = len(vocab)

        g = self.geometry
        colors_bgr = [
            hex_to_bgr(BACKGROUND_HEX),
            hex_to_bgr(cfg.palette.shadow_hex),
            hex_to_bgr(cfg.palette.primary_hex),
            hex_to_bgr(cfg.palette.accent_hex),
            *extra_colors_bgr,
        ]
        num_tiers = len(colors_bgr)
        bg_vec = np.array(colors_bgr[0], dtype=np.float32)

        atlas = np.zeros((num_tiers, self.num_chars, g.cell_h, g.cell_w, 3), dtype=np.uint8)
        atlas[:, 0] = colors_bgr[0]
        alpha_u8 = np.zeros((self.num_chars, g.cell_h, g.cell_w), dtype=np.uint8)

        if hasattr(self._font, "getlength"):
            adv_m = float(self._font.getlength("M"))
        else:
            bbox_m = self._font.getbbox("M")
            adv_m = float(bbox_m[2] - bbox_m[0])
        x_offset = int(round((g.cell_w - adv_m) / 2.0))

        for char_idx, ch in enumerate(vocab):
            if char_idx == 0 or ch == " ":
                continue

            mask_img = Image.new("L", (g.cell_w, g.cell_h), color=0)
            draw = ImageDraw.Draw(mask_img)
            # Center wider/narrower custom Unicode glyphs cleanly inside cell_w.
            if hasattr(self._font, "getlength"):
                ch_adv = float(self._font.getlength(ch))
                ch_x = int(round((g.cell_w - ch_adv) / 2.0))
            else:
                ch_x = x_offset
            draw.text((ch_x, self._y_offset), ch, fill=255, font=self._font)
            mask_arr = np.asarray(mask_img, dtype=np.uint8)
            alpha_u8[char_idx] = mask_arr
            alpha = mask_arr.astype(np.float32)[:, :, np.newaxis] / 255.0

            for color_idx in range(1, num_tiers):
                fg_vec = np.array(colors_bgr[color_idx], dtype=np.float32)
                blended = bg_vec * (1.0 - alpha) + fg_vec * alpha
                atlas[color_idx, char_idx] = np.clip(np.round(blended), 0, 255).astype(
                    np.uint8
                )

        self.char_lut = self._build_char_lut()
        flat_bgr = np.ascontiguousarray(
            atlas.reshape(num_tiers * self.num_chars, g.cell_h, g.cell_w, 3)
        )
        self.flat_atlas = flat_bgr
        self.alpha_atlas_u8 = np.ascontiguousarray(alpha_u8)
        return self.flat_atlas, self.alpha_atlas_u8

    def _build_glyph_atlas(self) -> np.ndarray:
        """Rebuild character & color atlases and return the flat BGR atlas."""
        flat_bgr, _ = self.rebuild_character_resources()
        return flat_bgr

    def _build_tone_lut(self) -> np.ndarray:
        """Precompute 256-entry uint8 LUT applying gamma and S-centered contrast."""
        x = np.arange(256, dtype=np.float32) / 255.0
        gamma = max(0.1, self.config.gamma)
        contrast = max(0.1, self.config.contrast)

        if abs(gamma - 1.0) > 1e-4:
            x = np.power(x, gamma)
        if abs(contrast - 1.0) > 1e-4:
            x = (x - 0.5) * contrast + 0.5

        return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)

    def _build_char_lut(self) -> np.ndarray:
        """
        Precompute 256-entry character index LUT mapping brightness to `ramp_step_indices`.

        Brightness `< black_threshold` maps to `0` (`' '`). Values at or above
        `black_threshold` span `ramp_step_indices` using a weighted curve for
        crisp sparse-to-dense silhouette separation.
        """
        lut = np.zeros(256, dtype=np.int32)
        steps = self.ramp_step_indices
        if not steps:
            return lut
        black_t = self.config.black_threshold
        step_count = len(steps)
        span = max(1.0, float(255 - black_t))

        for b in range(black_t, 256):
            norm = (b - black_t) / span
            weighted = math.pow(norm, RAMP_WEIGHT_EXPONENT)
            step_pos = min(step_count - 1, int(weighted * step_count))
            lut[b] = steps[step_pos]
        return lut

    def _extract_grid_signals(
        self,
        frame_bgr: np.ndarray,
        need_color: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Downsample input BGR frame to `(rows, cols)` luminance (and optional
        per-cell BGR color grid) with silhouette edge sharpening and tone LUT.
        """
        g = self.geometry
        edge_boost = self.config.edge_boost

        if edge_boost > 1e-4:
            # Downsample via INTER_AREA to 2x grid size first: ~70x faster than
            # full-resolution Sobel while preserving sub-cell silhouette edges.
            up_w = min(self.src_width, g.cols * 2)
            up_h = min(self.src_height, g.rows * 2)
            small_bgr = cv2.resize(
                frame_bgr, (up_w, up_h), interpolation=cv2.INTER_AREA
            )
            gray_2x = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

            blurred = cv2.GaussianBlur(gray_2x, (0, 0), sigmaX=1.0)
            sharpened = cv2.addWeighted(
                gray_2x, 1.0 + 0.65 * edge_boost, blurred, -0.65 * edge_boost, 0
            )

            gx = cv2.Sobel(gray_2x, cv2.CV_16S, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_2x, cv2.CV_16S, 0, 1, ksize=3)
            grad = cv2.addWeighted(
                cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0
            )
            enhanced_2x = cv2.addWeighted(sharpened, 1.0, grad, 0.28 * edge_boost, 0)
            gray_grid = cv2.resize(
                enhanced_2x, (g.cols, g.rows), interpolation=cv2.INTER_AREA
            )
            cell_bgr = (
                cv2.resize(small_bgr, (g.cols, g.rows), interpolation=cv2.INTER_AREA)
                if need_color
                else None
            )
        else:
            small_bgr = cv2.resize(
                frame_bgr, (g.cols, g.rows), interpolation=cv2.INTER_AREA
            )
            gray_grid = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            cell_bgr = small_bgr if need_color else None

        return cv2.LUT(gray_grid, self.tone_lut), cell_bgr

    def _enhance_cell_colors(
        self,
        cell_bgr: np.ndarray,
        noisy_lum: np.ndarray,
        deep_black_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Tone-map and boost saturation/value on per-cell BGR video colors so thin
        ASCII glyph strokes stay vibrant and legible against pure `#000000`.
        """
        hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
        sat = self.config.saturation
        if abs(sat - 1.0) > 1e-3:
            hsv[:, :, 1] = np.clip(
                hsv[:, :, 1].astype(np.float32) * sat, 0, 255
            ).astype(np.uint8)

        # Apply contrast/gamma LUT and lift value slightly toward noisy_lum so
        # colored glyphs inherit analog CRT shimmer and crisp visibility on black.
        v_toned = cv2.LUT(hsv[:, :, 2], self.tone_lut)
        if self.config.char_mode == "word":
            # Uniform-density text characters shade primarily via brightness value.
            v_lifted = np.minimum(
                255, (noisy_lum.astype(np.uint16) * 290) >> 8
            ).astype(np.uint8)
        else:
            v_lifted = np.maximum(v_toned, noisy_lum)
        # Minimum legibility floor (~32/255) for non-black colored glyphs on #000000
        hsv[:, :, 2] = np.where(deep_black_mask, 0, np.maximum(v_lifted, 32)).astype(
            np.uint8
        )

        vivid_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        vivid_bgr[deep_black_mask] = 0
        return vivid_bgr

    def _stamp_overlays(
        self,
        char_idx: np.ndarray,
        color_idx: np.ndarray | None,
        fg_bgr: np.ndarray | None,
    ) -> None:
        """
        Stamp enabled grid-aligned `TextOverlay` items directly into `char_idx`
        and either `color_idx` (3-color mode) or `fg_bgr` (Full / Hybrid mode).
        """
        cfg = self.config
        if not cfg.overlays:
            return

        g = self.geometry
        rows, cols = g.rows, g.cols
        shadow_bgr = np.array(hex_to_bgr(cfg.palette.shadow_hex), dtype=np.uint8)
        primary_bgr = np.array(hex_to_bgr(cfg.palette.primary_hex), dtype=np.uint8)
        accent_bgr = np.array(hex_to_bgr(cfg.palette.accent_hex), dtype=np.uint8)
        black_bgr = np.zeros(3, dtype=np.uint8)

        for ov in cfg.overlays:
            if not ov.enabled or not ov.text:
                continue

            lines = ov.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            block_h = len(lines)
            if block_h == 0:
                continue

            anchor_r = int(round(ov.y_norm * (rows - 1) - (block_h - 1) / 2.0))
            if block_h <= rows:
                start_r = max(0, min(rows - block_h, anchor_r))
            else:
                start_r = anchor_r

            custom_tier = 3
            custom_bgr = accent_bgr
            if ov.color_source == "custom":
                norm_h = normalize_hex(ov.custom_hex)
                custom_tier = self._custom_color_tier.get(norm_h, 3)
                custom_bgr = np.array(hex_to_bgr(norm_h), dtype=np.uint8)

            for li, line in enumerate(lines):
                r = start_r + li
                if r < 0 or r >= rows or not line:
                    continue

                line_len = len(line)
                if ov.align == "left":
                    start_c = int(round(ov.x_norm * (cols - 1)))
                elif ov.align == "right":
                    start_c = int(round(ov.x_norm * (cols - 1) - (line_len - 1)))
                else:
                    start_c = int(round(ov.x_norm * (cols - 1) - (line_len - 1) / 2.0))

                if line_len <= cols:
                    start_c = max(0, min(cols - line_len, start_c))

                if ov.bg_box:
                    box_c0 = max(0, start_c - 1)
                    box_c1 = min(cols, start_c + line_len + 1)
                    if box_c0 < box_c1:
                        char_idx[r, box_c0:box_c1] = 0
                        if color_idx is not None:
                            color_idx[r, box_c0:box_c1] = 0
                        if fg_bgr is not None:
                            fg_bgr[r, box_c0:box_c1] = black_bgr

                for ci, ch in enumerate(line):
                    c = start_c + ci
                    if c < 0 or c >= cols:
                        continue
                    if ch == " ":
                        if ov.bg_box:
                            char_idx[r, c] = 0
                        continue

                    glyph_id = self.char_to_idx.get(ch, 0)
                    if glyph_id == 0:
                        continue
                    char_idx[r, c] = glyph_id

                    src = ov.color_source
                    if color_idx is not None:
                        if src == "accent":
                            color_idx[r, c] = 3
                        elif src == "primary":
                            color_idx[r, c] = 2
                        elif src == "shadow":
                            color_idx[r, c] = 1
                        elif src == "custom":
                            color_idx[r, c] = custom_tier
                        elif src == "video":
                            if color_idx[r, c] == 0:
                                color_idx[r, c] = 1
                    if fg_bgr is not None:
                        if src == "accent":
                            fg_bgr[r, c] = accent_bgr
                        elif src == "primary":
                            fg_bgr[r, c] = primary_bgr
                        elif src == "shadow":
                            fg_bgr[r, c] = shadow_bgr
                        elif src == "custom":
                            fg_bgr[r, c] = custom_bgr
                        elif src == "video":
                            if int(fg_bgr[r, c].max()) < 24:
                                fg_bgr[r, c] = shadow_bgr

    def render_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Convert a single BGR video frame into a rendered BGR ASCII frame.

        Supports `"palette"` (3-color stylized), `"full"` (24-bit source video
        colors), and `"hybrid"` (24-bit source video colors + Accent Pop highlights).
        """
        cfg = self.config
        use_video_color = cfg.color_mode in ("full", "hybrid")
        lum, cell_bgr = self._extract_grid_signals(frame_bgr, need_color=use_video_color)

        # Lock deep blacks (< black_threshold, default 12) BEFORE jitter so
        # pure #000000 regions never flicker with stray characters.
        deep_black_mask = lum < cfg.black_threshold

        if self.jitter_amplitude > 0:
            jitter = self.rng.integers(
                -self.jitter_amplitude,
                self.jitter_amplitude + 1,
                size=lum.shape,
                dtype=np.int16,
            )
            noisy_lum = np.clip(
                lum.astype(np.int16) + jitter,
                cfg.black_threshold,
                255,
            ).astype(np.uint8)
            noisy_lum[deep_black_mask] = 0
        else:
            noisy_lum = lum.copy()
            noisy_lum[deep_black_mask] = 0

        # Map brightness -> ASCII character index (either density ramp or word fill).
        if cfg.char_mode == "word" and self._word_char_grid is not None:
            char_idx = np.where(deep_black_mask, 0, self._word_char_grid)
        else:
            char_idx = self.char_lut[noisy_lum].copy()

        # Compute optional mid-tone spark mask (~1.5% chance).
        spark_mask: np.ndarray | None = None
        if self.spark_rate > 0.0:
            midtone_mask = (noisy_lum >= self.midtone_spark_floor) & (
                noisy_lum < cfg.accent_threshold
            )
            spark_rolls = self.rng.random(size=noisy_lum.shape, dtype=np.float32)
            candidate_sparks = midtone_mask & (spark_rolls < self.spark_rate)
            if np.any(candidate_sparks):
                spark_mask = candidate_sparks
                if cfg.char_mode != "word" and len(self.ramp_step_indices) >= 4:
                    min_spark_glyph = self.ramp_step_indices[
                        min(len(self.ramp_step_indices) - 1, 3)
                    ]
                    char_idx = np.where(
                        spark_mask & (char_idx < min_spark_glyph),
                        min_spark_glyph,
                        char_idx,
                    )

        if not use_video_color:
            # Fast 3-Color Palette path (0=black, 1=shadow, 2=primary, 3=accent).
            color_idx = np.zeros_like(char_idx)
            color_idx[noisy_lum >= cfg.black_threshold] = 1
            color_idx[noisy_lum >= cfg.primary_threshold] = 2
            color_idx[noisy_lum >= cfg.accent_threshold] = 3
            if spark_mask is not None:
                color_idx[spark_mask] = 3

            if cfg.overlays:
                self._stamp_overlays(char_idx, color_idx=color_idx, fg_bgr=None)

            tile_indices = color_idx * self.num_chars + char_idx
            self._grid_view_5d[:] = self.flat_atlas[tile_indices]
        else:
            # Fast 24-Bit Full Video Color (or Hybrid Video + Accent) integer blit.
            assert cell_bgr is not None
            fg_bgr = self._enhance_cell_colors(cell_bgr, noisy_lum, deep_black_mask)

            if cfg.color_mode == "hybrid":
                accent_bgr = np.array(
                    hex_to_bgr(cfg.palette.accent_hex), dtype=np.uint8
                )
                pop_mask = noisy_lum >= cfg.accent_threshold
                if spark_mask is not None:
                    pop_mask = pop_mask | spark_mask
                fg_bgr[pop_mask] = accent_bgr
            elif spark_mask is not None:
                # In pure full-color mode, sparks glint brightly in the cell's own hue.
                fg_bgr[spark_mask] = np.clip(
                    fg_bgr[spark_mask].astype(np.uint16) + 55, 0, 255
                ).astype(np.uint8)

            if cfg.overlays:
                self._stamp_overlays(char_idx, color_idx=None, fg_bgr=fg_bgr)

            # Blit 1-channel uint8 glyph masks + SIMD OpenCV nearest-neighbor color
            # upsample & AVX2 multiply (~8x faster than 5D NumPy broadcasting).
            g = self.geometry
            self._mask_view_4d[:] = self.alpha_atlas_u8[char_idx]
            cv2.cvtColor(self._mask_2d, cv2.COLOR_GRAY2BGR, dst=self._mask_3c)
            cv2.resize(
                fg_bgr,
                (g.grid_w, g.grid_h),
                dst=self._color_2d,
                interpolation=cv2.INTER_NEAREST,
            )
            cv2.multiply(
                self._color_2d,
                self._mask_3c,
                dst=self._grid_buffer,
                scale=1.0 / 255.0,
                dtype=cv2.CV_8U,
            )

        if self._canvas is None:
            return self._grid_buffer

        g = self.geometry
        self._canvas[
            g.pad_y : g.pad_y + g.grid_h,
            g.pad_x : g.pad_x + g.grid_w,
        ] = self._grid_buffer
        return self._canvas


# ==============================================================================
# VIDEO EXPORT SINKS (FFMPEG SUBPROCESS PIPE + OPENCV FALLBACK)
# ==============================================================================

class FFmpegPipeWriter:
    """
    Streams raw BGR24 frames directly into `ffmpeg` stdin, encoding H.264
    (`libx264`, `-crf 18`, `-pix_fmt yuv420p`) and copying source audio if present.
    """

    def __init__(
        self,
        ffmpeg_bin: str,
        input_video: Path,
        output_video: Path,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        self.output_video = output_video
        self._stderr_chunks: list[bytes] = []

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            # Input 0: raw rendered ASCII BGR24 video stream from stdin
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            # Input 1: original input video (for optional audio stream muxing)
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_video),
        ]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            daemon=True,
        )
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        while True:
            chunk = self._proc.stderr.read(4096)
            if not chunk:
                break
            self._stderr_chunks.append(chunk)

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("FFmpeg stdin pipe is closed.")
        try:
            self._proc.stdin.write(memoryview(frame_bgr))
        except BrokenPipeError as exc:
            stderr_msg = self._get_stderr_text()
            raise RuntimeError(
                f"FFmpeg terminated unexpectedly while encoding:\n{stderr_msg}"
            ) from exc

    def _get_stderr_text(self) -> str:
        self._stderr_thread.join(timeout=2.0)
        return b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()

    def close(self) -> None:
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.flush()
            except OSError:
                pass
            self._proc.stdin.close()

        return_code = self._proc.wait()
        stderr_msg = self._get_stderr_text()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg exited with code {return_code}:\n{stderr_msg}"
            )


class OpenCVFallbackWriter:
    """Fallback MP4 writer using OpenCV `VideoWriter` when `ffmpeg` is absent."""

    def __init__(
        self,
        output_video: Path,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        self._writer: cv2.VideoWriter | None = None
        for codec in ("mp4v", "avc1", "XVID"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(
                str(output_video), fourcc, fps, (width, height)
            )
            if candidate.isOpened():
                self._writer = candidate
                break
            candidate.release()

        if self._writer is None:
            raise RuntimeError(
                f"OpenCV VideoWriter failed to initialize output '{output_video}'."
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        assert self._writer is not None
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


# ==============================================================================
# PREVIEW & FULL VIDEO PIPELINE EXECUTION
# ==============================================================================

def open_input_video(input_path: Path) -> tuple[cv2.VideoCapture, int, int, float, int]:
    """Open input video and return `(cap, width, height, fps, total_frames)`."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) in {input_path}")

    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    return cap, width, height, fps, max(0, total_frames)


def resolve_preview_path(output_arg: str | None) -> Path:
    """Resolve output image path when `--preview` is enabled."""
    if output_arg:
        candidate = Path(output_arg)
        if candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            return candidate
    return Path("preview.png")


def run_preview(
    input_path: Path,
    preview_path: Path,
    config: RenderConfig,
) -> None:
    """Render a single middle frame as `preview.png` for rapid palette/density tuning."""
    t0 = time.perf_counter()
    cap, src_w, src_h, src_fps, total_frames = open_input_video(input_path)
    try:
        mid_frame_idx = total_frames // 2 if total_frames > 1 else 0
        if mid_frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_idx)

        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame_bgr = cap.read()
            mid_frame_idx = 0

        if not ok or frame_bgr is None:
            raise RuntimeError(f"Failed to decode a preview frame from '{input_path}'.")

        renderer = AsciiFrameRenderer(src_w, src_h, config)
        rendered = renderer.render_frame(frame_bgr)

        preview_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(preview_path), rendered):
            raise RuntimeError(f"Failed to write preview image to '{preview_path}'.")
    finally:
        cap.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    g = renderer.geometry
    print(
        f"[PREVIEW] Saved frame #{mid_frame_idx} ({src_fps:.2f} fps source) -> "
        f"{preview_path} ({g.canvas_w}x{g.canvas_h}, grid {g.cols}x{g.rows}, "
        f"font {g.font_label}@{g.font_size}px) in {elapsed_ms:.1f} ms."
    )
    if config.color_mode == "full":
        print(
            f"[COLORS] mode=full (24-bit video colors, saturation={config.saturation:.2f}x, "
            f"bg={BACKGROUND_HEX}, black<{config.black_threshold})"
        )
    elif config.color_mode == "hybrid":
        print(
            f"[COLORS] mode=hybrid (24-bit video colors, saturation={config.saturation:.2f}x + "
            f"accent={config.palette.accent_hex} >= {config.accent_threshold})"
        )
    else:
        print(
            f"[PALETTE] {config.palette.name}: "
            f"bg={BACKGROUND_HEX} | shadow={config.palette.shadow_hex} | "
            f"primary={config.palette.primary_hex} | accent={config.palette.accent_hex}"
        )


def run_video_conversion(
    input_path: Path,
    output_path: Path,
    target_fps: float | None,
    config: RenderConfig,
) -> None:
    """Convert the full input video into an H.264 ASCII MP4 video."""
    t0 = time.perf_counter()
    cap, src_w, src_h, src_fps, total_src_frames = open_input_video(input_path)

    out_fps = target_fps if (target_fps is not None and target_fps > 0.0) else src_fps
    renderer = AsciiFrameRenderer(src_w, src_h, config)
    g = renderer.geometry

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() == input_path.resolve():
        cap.release()
        raise ValueError("Output path must be different from the input video path.")

    ffmpeg_bin = shutil.which("ffmpeg")
    use_ffmpeg = ffmpeg_bin is not None
    writer: FFmpegPipeWriter | OpenCVFallbackWriter

    print(
        f"[ASCII] Input : {input_path} ({src_w}x{src_h} @ {src_fps:.2f} fps, "
        f"~{total_src_frames} frames)"
    )
    print(
        f"[ASCII] Grid  : {g.cols}x{g.rows} chars (cell {g.cell_w}x{g.cell_h}px, "
        f"font {g.font_label}@{g.font_size}px) -> {g.canvas_w}x{g.canvas_h} @ {out_fps:.2f} fps"
    )
    if config.color_mode == "full":
        print(
            f"[ASCII] Colors: mode=full (24-bit source RGB, saturation={config.saturation:.2f}x, "
            f"bg={BACKGROUND_HEX}, black<{config.black_threshold})"
        )
    elif config.color_mode == "hybrid":
        print(
            f"[ASCII] Colors: mode=hybrid (24-bit source RGB, saturation={config.saturation:.2f}x + "
            f"accent={config.palette.accent_hex} >= {config.accent_threshold})"
        )
    else:
        print(
            f"[ASCII] Colors: bg={BACKGROUND_HEX} | shadow={config.palette.shadow_hex} | "
            f"primary={config.palette.primary_hex} | accent={config.palette.accent_hex} "
            f"(cutoffs {config.black_threshold}/{config.primary_threshold}/{config.accent_threshold})"
        )
    print(
        f"[ASCII] Noise : intensity={config.noise:.2f} "
        f"(±{renderer.jitter_amplitude} brightness jitter, "
        f"{renderer.spark_rate * 100:.2f}% mid-tone sparks)"
    )

    if use_ffmpeg:
        assert ffmpeg_bin is not None
        print("[ENCODE] Using FFmpeg (libx264, CRF 18, yuv420p, audio stream copy).")
        writer = FFmpegPipeWriter(
            ffmpeg_bin=ffmpeg_bin,
            input_video=input_path,
            output_video=output_path,
            width=g.canvas_w,
            height=g.canvas_h,
            fps=out_fps,
        )
    else:
        print(
            "[WARN] 'ffmpeg' not found on PATH; falling back to OpenCV VideoWriter "
            "(original audio track will not be copied).",
            file=sys.stderr,
        )
        writer = OpenCVFallbackWriter(
            output_video=output_path,
            width=g.canvas_w,
            height=g.canvas_h,
            fps=out_fps,
        )

    frames_written = 0
    same_fps = abs(out_fps - src_fps) < 1e-3
    estimated_out_frames = (
        int(round(total_src_frames * (out_fps / src_fps)))
        if total_src_frames > 0
        else None
    )

    try:
        with tqdm(
            total=estimated_out_frames,
            unit="frame",
            desc="Rendering ASCII",
            dynamic_ncols=True,
        ) as pbar:
            if same_fps:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    ascii_bgr = renderer.render_frame(frame_bgr)
                    writer.write(ascii_bgr)
                    frames_written += 1
                    pbar.update(1)
            else:
                # Timeline-preserving frame resampling so custom --fps maintains
                # exact video duration and stays synchronized with copied audio.
                src_idx = -1
                current_src_frame: np.ndarray | None = None
                last_rendered: np.ndarray | None = None
                last_rendered_src_idx = -1
                out_idx = 0

                while True:
                    desired_src_idx = int(math.floor(out_idx * (src_fps / out_fps)))
                    while src_idx < desired_src_idx:
                        ok, next_frame = cap.read()
                        if not ok or next_frame is None:
                            current_src_frame = None
                            break
                        src_idx += 1
                        current_src_frame = next_frame

                    if current_src_frame is None:
                        break

                    # Re-render each output tick even on duplicated frames so
                    # analog shimmer continues smoothly at higher target FPS.
                    if (
                        last_rendered is not None
                        and last_rendered_src_idx == src_idx
                        and renderer.jitter_amplitude == 0
                        and renderer.spark_rate == 0.0
                    ):
                        ascii_bgr = last_rendered
                    else:
                        ascii_bgr = renderer.render_frame(current_src_frame)
                        last_rendered = ascii_bgr
                        last_rendered_src_idx = src_idx

                    writer.write(ascii_bgr)
                    frames_written += 1
                    out_idx += 1
                    pbar.update(1)
    finally:
        cap.release()
        writer.close()

    if frames_written == 0:
        raise RuntimeError(f"No frames could be decoded from '{input_path}'.")

    elapsed = max(1e-6, time.perf_counter() - t0)
    throughput = frames_written / elapsed
    size_mb = output_path.stat().st_size / (1024.0 * 1024.0) if output_path.exists() else 0.0
    print(
        f"[DONE] Exported {frames_written} frames -> {output_path} "
        f"({size_mb:.2f} MB) in {elapsed:.2f}s ({throughput:.1f} fps)."
    )


# ==============================================================================
# CLI INTERFACE (ARGPARSE)
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    preset_names = ", ".join(PALETTE_PRESETS.keys())
    parser = argparse.ArgumentParser(
        prog="ascii_video.py",
        description=(
            "Convert an input .mp4 video into a high-contrast, 3-color 'noisy ASCII art' "
            ".mp4 video on a pure #000000 canvas."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # 1) Fast <1s middle-frame preview to tune palette & column density:\n"
            "  python ascii_video.py --input input.mp4 --palette cyber-lime --cols 160 --preview\n\n"
            "  # 2) Full 1080p H.264 MP4 export with audio preserved:\n"
            "  python ascii_video.py --input input.mp4 --output output_ascii.mp4 --palette crimson-noir\n\n"
            "  # 3) Custom hex overrides and tuned shimmer/thresholds:\n"
            "  python ascii_video.py --input input.mp4 --output custom.mp4 "
            "--color-shadow '#4A4A52' --color-primary '#F2F2F2' --color-accent '#FF3B5C' "
            "--noise 0.8 --thresholds 12,85,210"
        ),
    )

    parser.add_argument(
        "-i",
        "--input",
        default=None,
        help="Path to the source .mp4 (or other OpenCV-readable) video file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Output path. Defaults to '<input_stem>_ascii.mp4' for video export, "
            "or 'preview.png' when --preview is set."
        ),
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=DEFAULT_COLS,
        help=f"ASCII character grid width in columns (default: {DEFAULT_COLS}).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help=(
            "Optional target output pixel width (default: auto ~1920px landscape / "
            "~1080px portrait, padded to even dimensions for yuv420p)."
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Output frame rate (default: match source video FPS).",
    )
    parser.add_argument(
        "--color-mode",
        choices=COLOR_MODES,
        default=DEFAULT_COLOR_MODE,
        help=(
            "Color rendering mode: 'palette' (3-color stylized), 'full' (true 24-bit "
            "source video colors), or 'hybrid' (full video colors + accent pop highlights). "
            f"Default: {DEFAULT_COLOR_MODE}."
        ),
    )
    parser.add_argument(
        "--full-color",
        action="store_true",
        help="Shortcut for '--color-mode full' (render using full original video colors).",
    )
    parser.add_argument(
        "--saturation",
        type=float,
        default=DEFAULT_SATURATION,
        help=(
            "Color saturation multiplier in 'full' / 'hybrid' modes "
            f"(1.0 = raw video saturation, 0.0 = grayscale; default: {DEFAULT_SATURATION})."
        ),
    )
    parser.add_argument(
        "--palette",
        default=DEFAULT_PALETTE_NAME,
        help=(
            f"Color palette preset ({preset_names}) or custom hex triplet "
            f"'#SHADOW,#PRIMARY,#ACCENT' (default: {DEFAULT_PALETTE_NAME})."
        ),
    )
    parser.add_argument(
        "--color-shadow",
        default=None,
        help="Hex override for low-brightness shadow details (e.g. '#5A5A5A').",
    )
    parser.add_argument(
        "--color-primary",
        default=None,
        help="Hex override for mid/bright primary structure shapes (e.g. '#EBEBEB').",
    )
    parser.add_argument(
        "--color-accent",
        default=None,
        help="Hex override for high-brightness highlights & sparks (e.g. '#39FF14').",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=DEFAULT_NOISE,
        help=(
            "Analog CRT shimmer/jitter intensity in [0.0, 1.0]. "
            f"Default {DEFAULT_NOISE} produces ±12 brightness jitter; 0.0 disables noise."
        ),
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help=(
            "Comma-separated brightness cutoffs 'BLACK,PRIMARY,ACCENT' in 0..255 "
            f"(default: '{DEFAULT_BLACK_THRESHOLD},{DEFAULT_PRIMARY_THRESHOLD},"
            f"{DEFAULT_ACCENT_THRESHOLD}')."
        ),
    )
    parser.add_argument(
        "--accent-threshold",
        type=int,
        default=None,
        help=f"Shortcut override for highlight accent cutoff (default: {DEFAULT_ACCENT_THRESHOLD}).",
    )
    parser.add_argument(
        "--spark-rate",
        type=float,
        default=None,
        help=(
            "Probability [0.0, 1.0] of accent spark characters in mid-tones "
            f"(default: {DEFAULT_SPARK_RATE} = 1.5%%, scaled by --noise unless set)."
        ),
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=DEFAULT_CONTRAST,
        help=f"Luminance contrast multiplier before quantization (default: {DEFAULT_CONTRAST}).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help=f"Luminance gamma curve (<1 lifts mid-tones, 1.0 linear; default: {DEFAULT_GAMMA}).",
    )
    parser.add_argument(
        "--edge-boost",
        type=float,
        default=DEFAULT_EDGE_BOOST,
        help=f"Subtle edge sharpening strength (0.0 disables; default: {DEFAULT_EDGE_BOOST}).",
    )
    escaped_ramp = ASCII_RAMP.replace("%", "%%")
    parser.add_argument(
        "--chars",
        default=None,
        help=(
            "Custom sparse-to-dense ASCII character ramp (e.g. ' .01' or ' ░▒▓█'). "
            f"Default: '{escaped_ramp}'."
        ),
    )
    parser.add_argument(
        "--word",
        default=None,
        help=(
            "Tile a repeating word or phrase across the frame to form the video image "
            "(e.g. --word 'BLADE RUNNER ')."
        ),
    )
    parser.add_argument(
        "--char-mode",
        choices=CHAR_MODES,
        default=DEFAULT_CHAR_MODE,
        help=f"Character grid mode: 'ramp' or 'word' (default: {DEFAULT_CHAR_MODE}).",
    )
    parser.add_argument(
        "--overlay-text",
        default=None,
        help="Stamp custom ASCII text directly into the frame (use '\\n' for multiple lines).",
    )
    parser.add_argument(
        "--overlay-pos",
        default="0.50,0.88",
        help="Normalized 'X,Y' position in 0.0..1.0 for --overlay-text (default: '0.50,0.88').",
    )
    parser.add_argument(
        "--overlay-color",
        default="accent",
        help=(
            "Color for --overlay-text: 'accent', 'primary', 'shadow', 'video', "
            "or a custom '#RRGGBB' hex color (default: 'accent')."
        ),
    )
    parser.add_argument(
        "--overlay-align",
        choices=("left", "center", "right"),
        default="center",
        help="Horizontal alignment for --overlay-text (default: 'center').",
    )
    parser.add_argument(
        "--no-overlay-box",
        action="store_true",
        help="Disable the pure #000000 backdrop box behind --overlay-text.",
    )
    parser.add_argument(
        "--font",
        default=None,
        help="Optional path to a custom monospace .ttf/.ttc/.otf font file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for deterministic analog shimmer & spark placement.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render a single middle frame as 'preview.png' in <1 second and exit.",
    )
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Launch the interactive Browser Studio for live ASCII video playback & color tuning.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local port for --studio mode (default: 8765).",
    )
    return parser


def validate_and_build_config(args: argparse.Namespace) -> RenderConfig:
    """Validate CLI arguments and construct an immutable `RenderConfig`."""
    if args.cols < 16 or args.cols > 1000:
        raise ValueError("--cols must be between 16 and 1000.")

    if args.width is not None and (args.width < 128 or args.width > 8192):
        raise ValueError("--width must be between 128 and 8192 pixels.")

    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0.0):
        raise ValueError("--fps must be a positive number.")

    if not (0.0 <= args.noise <= 1.0):
        raise ValueError("--noise must be between 0.0 and 1.0.")

    if args.spark_rate is not None:
        if not (0.0 <= args.spark_rate <= 1.0):
            raise ValueError("--spark-rate must be between 0.0 and 1.0.")
        effective_spark_rate = args.spark_rate
    else:
        scale = (args.noise / DEFAULT_NOISE) if DEFAULT_NOISE > 0 else 1.0
        effective_spark_rate = min(1.0, DEFAULT_SPARK_RATE * scale)

    if args.contrast <= 0.0:
        raise ValueError("--contrast must be > 0.0.")
    if args.gamma <= 0.0:
        raise ValueError("--gamma must be > 0.0.")
    if args.edge_boost < 0.0:
        raise ValueError("--edge-boost must be >= 0.0.")
    if args.saturation < 0.0 or args.saturation > 4.0:
        raise ValueError("--saturation must be between 0.0 and 4.0.")

    color_mode = "full" if args.full_color else args.color_mode

    if args.word is not None:
        char_mode = "word"
        custom_chars = args.word
    elif args.chars is not None:
        char_mode = args.char_mode
        custom_chars = args.chars
    else:
        char_mode = args.char_mode
        custom_chars = ASCII_RAMP

    overlays_list: list[TextOverlay] = []
    if args.overlay_text:
        pos_parts = [p.strip() for p in args.overlay_pos.split(",")]
        if len(pos_parts) != 2:
            raise ValueError("--overlay-pos must be 'X,Y' in 0.0..1.0 (e.g. '0.5,0.88').")
        ox = max(0.0, min(1.0, float(pos_parts[0])))
        oy = max(0.0, min(1.0, float(pos_parts[1])))
        ov_col = args.overlay_color.strip()
        if ov_col.lower() in {"accent", "primary", "shadow", "video"}:
            col_src = ov_col.lower()
            col_hex = "#FFFFFF"
        else:
            col_src = "custom"
            col_hex = normalize_hex(ov_col)
        overlays_list.append(
            TextOverlay(
                text=args.overlay_text.replace("\\n", "\n"),
                x_norm=ox,
                y_norm=oy,
                align=args.overlay_align,
                color_source=col_src,
                custom_hex=col_hex,
                bg_box=not args.no_overlay_box,
                enabled=True,
            )
        )

    palette = resolve_palette(
        palette_arg=args.palette,
        shadow_override=args.color_shadow,
        primary_override=args.color_primary,
        accent_override=args.color_accent,
    )
    black_t, primary_t, accent_t = parse_thresholds(
        thresholds_arg=args.thresholds,
        accent_override=args.accent_threshold,
    )

    return RenderConfig(
        cols=args.cols,
        target_width=args.width,
        palette=palette,
        black_threshold=black_t,
        primary_threshold=primary_t,
        accent_threshold=accent_t,
        noise=args.noise,
        spark_rate=effective_spark_rate,
        contrast=args.contrast,
        gamma=args.gamma,
        edge_boost=args.edge_boost,
        font_path=args.font,
        seed=args.seed,
        color_mode=color_mode,
        saturation=args.saturation,
        char_mode=char_mode,
        custom_chars=custom_chars,
        overlays=tuple(overlays_list),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.studio:
            from ascii_studio import launch_studio

            initial = Path(args.input) if args.input else None
            return launch_studio(input_video=initial, port=args.port)

        if not args.input:
            parser.error("the following arguments are required: -i/--input (or pass --studio)")

        config = validate_and_build_config(args)
        input_path = Path(args.input)

        if args.preview:
            preview_path = resolve_preview_path(args.output)
            run_preview(
                input_path=input_path,
                preview_path=preview_path,
                config=config,
            )
            return 0

        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.with_name(f"{input_path.stem}_ascii.mp4")

        run_video_conversion(
            input_path=input_path,
            output_path=output_path,
            target_fps=args.fps,
            config=config,
        )
        return 0
    except KeyboardInterrupt:
        print("\n[ABORTED] Interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
