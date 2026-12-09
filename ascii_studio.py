#!/usr/bin/env python3
"""
ascii_studio.py — Interactive Browser Studio for live ASCII video playback,
real-time 3-color palette & density tuning, and one-click H.264 MP4 export.

Usage:
    python ascii_studio.py
    python ascii_studio.py --input "my_video.mp4" --port 8765
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2
import numpy as np

from ascii_video import (
    ASCII_RAMP,
    BACKGROUND_HEX,
    CHAR_MODES,
    CHAR_PRESETS,
    COLOR_MODES,
    DEFAULT_ACCENT_THRESHOLD,
    DEFAULT_BLACK_THRESHOLD,
    DEFAULT_CHAR_MODE,
    DEFAULT_COLOR_MODE,
    DEFAULT_COLS,
    DEFAULT_CONTRAST,
    DEFAULT_EDGE_BOOST,
    DEFAULT_GAMMA,
    DEFAULT_NOISE,
    DEFAULT_PALETTE_NAME,
    DEFAULT_PRIMARY_THRESHOLD,
    DEFAULT_SATURATION,
    DEFAULT_SPARK_RATE,
    MAX_JITTER_LEVELS,
    PALETTE_PRESETS,
    AsciiFrameRenderer,
    FFmpegPipeWriter,
    OpenCVFallbackWriter,
    Palette,
    RenderConfig,
    TextOverlay,
    normalize_hex,
    open_input_video,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
)


def list_workspace_videos(directory: Path) -> list[str]:
    """List video files in `directory`, excluding generated `*_ascii.mp4` outputs first."""
    if not directory.is_dir():
        return []
    sources: list[str] = []
    ascii_exports: list[str] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS:
            if entry.stem.lower().endswith("_ascii"):
                ascii_exports.append(entry.name)
            else:
                sources.append(entry.name)
    return sources + ascii_exports


@dataclass(slots=True)
class ExportProgress:
    """Live state of a background full-video MP4 export task."""

    state: str = "idle"  # idle | running | done | cancelled | error
    frames_done: int = 0
    total_frames: int = 0
    fps_throughput: float = 0.0
    elapsed_sec: float = 0.0
    output_path: str = ""
    size_mb: float = 0.0
    using_ffmpeg: bool = True
    message: str = ""


class StudioEngine:
    """
    Thread-safe live video deck, incremental ASCII renderer, and MP4 export coordinator.
    """

    def __init__(self, workspace_dir: Path, initial_video: Path | None = None) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self._lock = threading.Lock()

        self.cap: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.src_width: int = 1920
        self.src_height: int = 1080
        self.src_fps: float = 24.0
        self.total_frames: int = 0
        self.current_frame_idx: int = 0
        self.cached_raw_bgr: np.ndarray | None = None
        self.cached_ascii_bgr: np.ndarray | None = None

        default_pal = PALETTE_PRESETS[DEFAULT_PALETTE_NAME]
        self.config = RenderConfig(
            cols=DEFAULT_COLS,
            target_width=None,
            palette=default_pal,
            black_threshold=DEFAULT_BLACK_THRESHOLD,
            primary_threshold=DEFAULT_PRIMARY_THRESHOLD,
            accent_threshold=DEFAULT_ACCENT_THRESHOLD,
            noise=DEFAULT_NOISE,
            spark_rate=DEFAULT_SPARK_RATE,
            contrast=DEFAULT_CONTRAST,
            gamma=DEFAULT_GAMMA,
            edge_boost=DEFAULT_EDGE_BOOST,
            font_path=None,
            seed=None,
        )
        self.renderer: AsciiFrameRenderer | None = None
        self.jpeg_quality: int = 86

        # Background export state
        self._export_lock = threading.Lock()
        self._export_cancel = threading.Event()
        self._export_thread: threading.Thread | None = None
        self.export_progress = ExportProgress()

        # Auto-load initial video or first discovered video in workspace
        target = initial_video
        if target is None:
            candidates = list_workspace_videos(self.workspace_dir)
            if candidates:
                target = self.workspace_dir / candidates[0]
        if target is not None and target.is_file():
            self.load_video(target)

    def close(self) -> None:
        self.cancel_export()
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def load_video(self, path_or_name: str | Path) -> dict[str, Any]:
        candidate = Path(path_or_name)
        if not candidate.is_absolute():
            candidate = (self.workspace_dir / candidate).resolve()
        cap, w, h, fps, total = open_input_video(candidate)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(f"Unable to decode initial frame from '{candidate.name}'.")

        with self._lock:
            if self.cap is not None:
                self.cap.release()
            self.cap = cap
            self.video_path = candidate
            self.src_width = w
            self.src_height = h
            self.src_fps = fps
            self.total_frames = max(1, total)
            self.current_frame_idx = 0
            self.cached_raw_bgr = first_frame
            self.renderer = AsciiFrameRenderer(w, h, self.config)
            self.cached_ascii_bgr = self.renderer.render_frame(first_frame).copy()

        return self.get_state_dict()

    def get_state_dict(self) -> dict[str, Any]:
        with self._lock:
            cfg = self.config
            geom = self.renderer.geometry if self.renderer is not None else None
            duration = (
                self.total_frames / self.src_fps
                if (self.src_fps > 0 and self.total_frames > 0)
                else 0.0
            )
            default_out = (
                f"{self.video_path.stem}_ascii.mp4"
                if self.video_path is not None
                else "output_ascii.mp4"
            )
            return {
                "has_video": self.video_path is not None,
                "video_name": self.video_path.name if self.video_path else "",
                "video_path": str(self.video_path) if self.video_path else "",
                "available_videos": list_workspace_videos(self.workspace_dir),
                "src_width": self.src_width,
                "src_height": self.src_height,
                "src_fps": round(self.src_fps, 4),
                "total_frames": self.total_frames,
                "duration_sec": round(duration, 3),
                "current_frame": self.current_frame_idx,
                "default_output": default_out,
                "grid": {
                    "cols": geom.cols if geom else cfg.cols,
                    "rows": geom.rows if geom else 0,
                    "canvas_w": geom.canvas_w if geom else 0,
                    "canvas_h": geom.canvas_h if geom else 0,
                    "font": f"{geom.font_label}@{geom.font_size}px" if geom else "",
                },
                "params": {
                    "cols": cfg.cols,
                    "color_mode": cfg.color_mode,
                    "saturation": cfg.saturation,
                    "palette_name": cfg.palette.name,
                    "shadow_hex": cfg.palette.shadow_hex,
                    "primary_hex": cfg.palette.primary_hex,
                    "accent_hex": cfg.palette.accent_hex,
                    "black_threshold": cfg.black_threshold,
                    "primary_threshold": cfg.primary_threshold,
                    "accent_threshold": cfg.accent_threshold,
                    "noise": cfg.noise,
                    "spark_rate": cfg.spark_rate,
                    "contrast": cfg.contrast,
                    "gamma": cfg.gamma,
                    "edge_boost": cfg.edge_boost,
                    "char_mode": cfg.char_mode,
                    "custom_chars": cfg.custom_chars,
                    "overlays": [asdict(ov) for ov in cfg.overlays],
                },
                "char_presets": {
                    k: {"mode": mode, "chars": chars}
                    for k, (mode, chars) in CHAR_PRESETS.items()
                },
                "presets": {
                    k: {
                        "name": v.name,
                        "shadow_hex": v.shadow_hex,
                        "primary_hex": v.primary_hex,
                        "accent_hex": v.accent_hex,
                    }
                    for k, v in PALETTE_PRESETS.items()
                },
                "ramp": ASCII_RAMP,
                "background_hex": BACKGROUND_HEX,
            }

    def update_params(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Apply live color / slider updates with minimal incremental rebuilds:
        - Threshold/noise/tone tweaks: rebuilds 256-entry LUTs only (<0.05 ms).
        - Color changes: rebuilds 60-tile L1 glyph atlas only (<0.5 ms).
        - Column density changes: rebuilds renderer geometry (~20 ms).
        """
        with self._lock:
            old = self.config

            cols = int(payload.get("cols", old.cols))
            cols = max(32, min(420, cols))

            color_mode = str(payload.get("color_mode", old.color_mode)).strip().lower()
            if color_mode not in COLOR_MODES:
                color_mode = DEFAULT_COLOR_MODE
            saturation = max(
                0.0, min(3.0, float(payload.get("saturation", old.saturation)))
            )

            preset_key = str(payload.get("preset", "")).strip().lower()
            if preset_key and preset_key in PALETTE_PRESETS:
                pal = PALETTE_PRESETS[preset_key]
            else:
                s_hex = normalize_hex(str(payload.get("shadow_hex", old.palette.shadow_hex)))
                p_hex = normalize_hex(str(payload.get("primary_hex", old.palette.primary_hex)))
                a_hex = normalize_hex(str(payload.get("accent_hex", old.palette.accent_hex)))
                matched_name = "custom"
                for k, preset in PALETTE_PRESETS.items():
                    if (
                        preset.shadow_hex == s_hex
                        and preset.primary_hex == p_hex
                        and preset.accent_hex == a_hex
                    ):
                        matched_name = k
                        break
                pal = Palette(
                    name=matched_name,
                    shadow_hex=s_hex,
                    primary_hex=p_hex,
                    accent_hex=a_hex,
                )

            # Gracefully enforce 0 <= black < primary < accent <= 255 so dragging
            # sliders past one another never errors out.
            black_t = max(0, min(252, int(payload.get("black_threshold", old.black_threshold))))
            primary_t = max(
                black_t + 1,
                min(253, int(payload.get("primary_threshold", old.primary_threshold))),
            )
            accent_t = max(
                primary_t + 1,
                min(255, int(payload.get("accent_threshold", old.accent_threshold))),
            )

            noise = max(0.0, min(1.0, float(payload.get("noise", old.noise))))
            spark_rate = max(
                0.0, min(0.25, float(payload.get("spark_rate", old.spark_rate)))
            )
            contrast = max(0.2, min(3.0, float(payload.get("contrast", old.contrast))))
            gamma = max(0.2, min(2.5, float(payload.get("gamma", old.gamma))))
            edge_boost = max(
                0.0, min(2.0, float(payload.get("edge_boost", old.edge_boost)))
            )

            char_mode = str(payload.get("char_mode", old.char_mode)).strip().lower()
            if char_mode not in CHAR_MODES:
                char_mode = DEFAULT_CHAR_MODE

            raw_custom_chars = payload.get("custom_chars", old.custom_chars)
            custom_chars = (
                str(raw_custom_chars)
                if raw_custom_chars is not None and str(raw_custom_chars) != ""
                else ASCII_RAMP
            )

            if "overlays" in payload and isinstance(payload["overlays"], list):
                parsed_overlays: list[TextOverlay] = []
                for item in payload["overlays"][:24]:
                    if not isinstance(item, dict):
                        continue
                    txt = str(item.get("text", ""))
                    ox = max(0.0, min(1.0, float(item.get("x_norm", 0.5))))
                    oy = max(0.0, min(1.0, float(item.get("y_norm", 0.88))))
                    align = str(item.get("align", "center")).lower()
                    if align not in ("left", "center", "right"):
                        align = "center"
                    csrc = str(item.get("color_source", "accent")).lower()
                    if csrc not in ("accent", "primary", "shadow", "custom", "video"):
                        csrc = "accent"
                    try:
                        chex = normalize_hex(str(item.get("custom_hex", "#FFFFFF")))
                    except ValueError:
                        chex = "#FFFFFF"
                    bg_box = bool(item.get("bg_box", True))
                    enabled = bool(item.get("enabled", True))
                    parsed_overlays.append(
                        TextOverlay(
                            text=txt,
                            x_norm=ox,
                            y_norm=oy,
                            align=align,
                            color_source=csrc,
                            custom_hex=chex,
                            bg_box=bg_box,
                            enabled=enabled,
                        )
                    )
                new_overlays = tuple(parsed_overlays)
            else:
                new_overlays = old.overlays

            new_cfg = RenderConfig(
                cols=cols,
                target_width=old.target_width,
                palette=pal,
                black_threshold=black_t,
                primary_threshold=primary_t,
                accent_threshold=accent_t,
                noise=noise,
                spark_rate=spark_rate,
                contrast=contrast,
                gamma=gamma,
                edge_boost=edge_boost,
                font_path=old.font_path,
                seed=old.seed,
                color_mode=color_mode,
                saturation=saturation,
                char_mode=char_mode,
                custom_chars=custom_chars,
                overlays=new_overlays,
            )
            self.config = new_cfg

            if self.renderer is not None:
                if cols != old.cols:
                    self.renderer = AsciiFrameRenderer(
                        self.src_width, self.src_height, new_cfg
                    )
                else:
                    r = self.renderer
                    r.config = new_cfg
                    old_ov_vocab = tuple(
                        (ov.text, ov.color_source, ov.custom_hex, ov.enabled)
                        for ov in old.overlays
                    )
                    new_ov_vocab = tuple(
                        (ov.text, ov.color_source, ov.custom_hex, ov.enabled)
                        for ov in new_overlays
                    )
                    if (
                        pal != old.palette
                        or char_mode != old.char_mode
                        or custom_chars != old.custom_chars
                        or new_ov_vocab != old_ov_vocab
                    ):
                        r.rebuild_character_resources()
                    elif black_t != old.black_threshold:
                        r.char_lut = r._build_char_lut()
                    if contrast != old.contrast or gamma != old.gamma:
                        r.tone_lut = r._build_tone_lut()
                    r.jitter_amplitude = int(round(noise * MAX_JITTER_LEVELS))
                    r.spark_rate = spark_rate
                    r.midtone_spark_floor = max(
                        black_t, (black_t + primary_t) // 2
                    )

        return self.get_state_dict()

    def render_frame_jpeg(
        self,
        advance: int = 0,
        seek_frame: int | None = None,
        show_original: bool = False,
        loop: bool = True,
    ) -> tuple[bytes, int, float, float, bool]:
        """
        Decode/seek/advance video frame, render ASCII art, and encode JPEG.

        Returns `(jpeg_bytes, frame_idx, timestamp_sec, render_ms, reached_end)`.
        """
        t0 = time.perf_counter()
        reached_end = False

        with self._lock:
            if self.cap is None or self.renderer is None:
                raise RuntimeError("No video loaded in Studio.")

            if seek_frame is not None:
                target = max(0, min(self.total_frames - 1, int(seek_frame)))
                if target != self.current_frame_idx or self.cached_raw_bgr is None:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ok, frame = self.cap.read()
                    if ok and frame is not None:
                        self.current_frame_idx = target
                        self.cached_raw_bgr = frame
            elif advance > 0:
                steps = max(1, min(12, advance))
                frame: np.ndarray | None = None
                for _ in range(steps):
                    ok, nxt = self.cap.read()
                    if not ok or nxt is None:
                        if loop:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok2, nxt2 = self.cap.read()
                            if ok2 and nxt2 is not None:
                                self.current_frame_idx = 0
                                frame = nxt2
                        else:
                            reached_end = True
                        break
                    self.current_frame_idx = min(
                        self.total_frames - 1, self.current_frame_idx + 1
                    )
                    frame = nxt
                if frame is not None:
                    self.cached_raw_bgr = frame

            if self.cached_raw_bgr is None:
                raise RuntimeError("No decoded video frame available.")

            if show_original:
                g = self.renderer.geometry
                out_bgr = cv2.resize(
                    self.cached_raw_bgr,
                    (g.canvas_w, g.canvas_h),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                out_bgr = self.renderer.render_frame(self.cached_raw_bgr)
                self.cached_ascii_bgr = out_bgr

            ok_jpg, buf = cv2.imencode(
                ".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
            )
            if not ok_jpg:
                raise RuntimeError("JPEG frame encoding failed.")

            frame_idx = self.current_frame_idx
            ts_sec = frame_idx / self.src_fps if self.src_fps > 0 else 0.0

        render_ms = (time.perf_counter() - t0) * 1000.0
        return buf.tobytes(), frame_idx, ts_sec, render_ms, reached_end

    def save_snapshot_png(self, filename: str = "preview.png") -> Path:
        """Render current frame cleanly to lossless PNG on disk."""
        with self._lock:
            if self.cached_raw_bgr is None or self.renderer is None:
                raise RuntimeError("No video frame loaded.")
            rendered = self.renderer.render_frame(self.cached_raw_bgr)
            safe_name = Path(filename).name
            if not safe_name.lower().endswith(".png"):
                safe_name = f"{safe_name}.png"
            out_path = self.workspace_dir / safe_name
            if not cv2.imwrite(str(out_path), rendered):
                raise RuntimeError(f"Failed to save PNG to '{out_path}'.")
            return out_path

    # --------------------------------------------------------------------------
    # Background Full-Video MP4 Export
    # --------------------------------------------------------------------------

    def get_export_status(self) -> dict[str, Any]:
        with self._export_lock:
            return asdict(self.export_progress)

    def cancel_export(self) -> None:
        self._export_cancel.set()
        t = self._export_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def start_export(self, output_name: str | None, target_fps: float | None) -> dict[str, Any]:
        with self._export_lock:
            if self.export_progress.state == "running":
                raise RuntimeError("An MP4 export is already in progress.")

        with self._lock:
            if self.video_path is None:
                raise RuntimeError("No input video loaded.")
            in_path = self.video_path
            cfg_snapshot = self.config
            src_fps = self.src_fps

        out_clean = (output_name or f"{in_path.stem}_ascii.mp4").strip()
        out_path = Path(out_clean)
        if not out_path.is_absolute():
            out_path = (self.workspace_dir / out_path).resolve()
        if out_path.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(".mp4")
        if out_path == in_path.resolve():
            out_path = in_path.with_name(f"{in_path.stem}_ascii.mp4")

        out_fps = target_fps if (target_fps is not None and target_fps > 0) else src_fps
        self._export_cancel.clear()

        with self._export_lock:
            self.export_progress = ExportProgress(
                state="running",
                frames_done=0,
                total_frames=self.total_frames,
                output_path=str(out_path),
                using_ffmpeg=shutil.which("ffmpeg") is not None,
                message="Initializing encoder...",
            )

        self._export_thread = threading.Thread(
            target=self._export_worker,
            args=(in_path, out_path, out_fps, cfg_snapshot),
            daemon=True,
        )
        self._export_thread.start()
        return self.get_export_status()

    def _export_worker(
        self,
        in_path: Path,
        out_path: Path,
        out_fps: float,
        cfg: RenderConfig,
    ) -> None:
        t0 = time.perf_counter()
        cap: cv2.VideoCapture | None = None
        writer: FFmpegPipeWriter | OpenCVFallbackWriter | None = None
        try:
            cap, src_w, src_h, src_fps, total_src = open_input_video(in_path)
            renderer = AsciiFrameRenderer(src_w, src_h, cfg)
            g = renderer.geometry
            out_path.parent.mkdir(parents=True, exist_ok=True)

            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is not None:
                writer = FFmpegPipeWriter(
                    ffmpeg_bin=ffmpeg_bin,
                    input_video=in_path,
                    output_video=out_path,
                    width=g.canvas_w,
                    height=g.canvas_h,
                    fps=out_fps,
                )
            else:
                writer = OpenCVFallbackWriter(
                    output_video=out_path,
                    width=g.canvas_w,
                    height=g.canvas_h,
                    fps=out_fps,
                )

            same_fps = abs(out_fps - src_fps) < 1e-3
            est_total = (
                max(1, int(round(total_src * (out_fps / src_fps))))
                if total_src > 0
                else 0
            )
            with self._export_lock:
                self.export_progress.total_frames = est_total
                self.export_progress.message = "Encoding H.264 ASCII video..."

            written = 0
            if same_fps:
                while not self._export_cancel.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    writer.write(renderer.render_frame(frame))
                    written += 1
                    if written % 5 == 0:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        with self._export_lock:
                            self.export_progress.frames_done = written
                            self.export_progress.elapsed_sec = round(elapsed, 1)
                            self.export_progress.fps_throughput = round(
                                written / elapsed, 1
                            )
            else:
                src_idx = -1
                cur_frame: np.ndarray | None = None
                out_idx = 0
                while not self._export_cancel.is_set():
                    desired = int(math.floor(out_idx * (src_fps / out_fps)))
                    while src_idx < desired:
                        ok, nxt = cap.read()
                        if not ok or nxt is None:
                            cur_frame = None
                            break
                        src_idx += 1
                        cur_frame = nxt
                    if cur_frame is None:
                        break
                    writer.write(renderer.render_frame(cur_frame))
                    written += 1
                    out_idx += 1
                    if written % 5 == 0:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        with self._export_lock:
                            self.export_progress.frames_done = written
                            self.export_progress.elapsed_sec = round(elapsed, 1)
                            self.export_progress.fps_throughput = round(
                                written / elapsed, 1
                            )

            writer.close()
            writer = None
            elapsed = max(1e-6, time.perf_counter() - t0)

            if self._export_cancel.is_set():
                try:
                    out_path.unlink(missing_ok=True)
                except OSError:
                    pass
                with self._export_lock:
                    self.export_progress.state = "cancelled"
                    self.export_progress.message = "Export cancelled."
                return

            size_mb = (
                out_path.stat().st_size / (1024.0 * 1024.0)
                if out_path.exists()
                else 0.0
            )
            with self._export_lock:
                self.export_progress.state = "done"
                self.export_progress.frames_done = written
                self.export_progress.total_frames = max(est_total, written)
                self.export_progress.elapsed_sec = round(elapsed, 2)
                self.export_progress.fps_throughput = round(written / elapsed, 1)
                self.export_progress.size_mb = round(size_mb, 2)
                self.export_progress.message = (
                    f"Saved {out_path.name} ({size_mb:.2f} MB)"
                )
        except Exception as exc:  # noqa: BLE001
            with self._export_lock:
                self.export_progress.state = "error"
                self.export_progress.message = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                try:
                    writer.close()
                except Exception:  # noqa: BLE001
                    pass


# ==============================================================================
# EMBEDDED MODERN WEB STUDIO FRONTEND
# ==============================================================================

STUDIO_HTML: str = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>ASCII Video Studio — Live Player &amp; 3-Color Tuner</title>
  <style>
    :root {
      color-scheme: light dark;

      --bg-app-light: #f3f4f6;
      --bg-app-dark: #090a0d;
      --bg-panel-light: #ffffff;
      --bg-panel-dark: #12141a;
      --bg-elev-light: #eef0f4;
      --bg-elev-dark: #1a1d26;
      --border-light: #d1d5db;
      --border-dark: #282d3b;
      --text-main-light: #111827;
      --text-main-dark: #f3f4f6;
      --text-muted-light: #4b5563;
      --text-muted-dark: #9ca3af;
      --brand-light: #059669;
      --brand-dark: #39ff14;
      --brand-fg-light: #ffffff;
      --brand-fg-dark: #051305;
      --track-light: #94a3b8;
      --track-dark: #3f475a;
      --scroll-track-light: #e5e7eb;
      --scroll-track-dark: #141720;
      --scroll-thumb-light: #6b7280;
      --scroll-thumb-dark: #6b7280;

      --bg-app: var(--bg-app-light);
      --bg-panel: var(--bg-panel-light);
      --bg-elev: var(--bg-elev-light);
      --border: var(--border-light);
      --text-main: var(--text-main-light);
      --text-muted: var(--text-muted-light);
      --brand: var(--brand-light);
      --brand-fg: var(--brand-fg-light);
      --slider-track-bg: var(--track-light);
      --scrollbar-track: var(--scroll-track-light);
      --scrollbar-thumb: var(--scroll-thumb-light);

      @media (prefers-color-scheme: dark) {
        --bg-app: var(--bg-app-dark);
        --bg-panel: var(--bg-panel-dark);
        --bg-elev: var(--bg-elev-dark);
        --border: var(--border-dark);
        --text-main: var(--text-main-dark);
        --text-muted: var(--text-muted-dark);
        --brand: var(--brand-dark);
        --brand-fg: var(--brand-fg-dark);
        --slider-track-bg: var(--track-dark);
        --scrollbar-track: var(--scroll-track-dark);
        --scrollbar-thumb: var(--scroll-thumb-dark);
      }

      @supports (color: light-dark(white, black)) {
        --bg-app: light-dark(var(--bg-app-light), var(--bg-app-dark));
        --bg-panel: light-dark(var(--bg-panel-light), var(--bg-panel-dark));
        --bg-elev: light-dark(var(--bg-elev-light), var(--bg-elev-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text-main: light-dark(var(--text-main-light), var(--text-main-dark));
        --text-muted: light-dark(var(--text-muted-light), var(--text-muted-dark));
        --brand: light-dark(var(--brand-light), var(--brand-dark));
        --brand-fg: light-dark(var(--brand-fg-light), var(--brand-fg-dark));
        --slider-track-bg: light-dark(var(--track-light), var(--track-dark));
        --scrollbar-track: light-dark(var(--scroll-track-light), var(--scroll-track-dark));
        --scrollbar-thumb: light-dark(var(--scroll-thumb-light), var(--scroll-thumb-dark));
      }

      accent-color: var(--brand);
      scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
      font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    @supports not (scrollbar-color: auto) {
      .sidebar::-webkit-scrollbar {
        width: 12px;
        height: 12px;
      }
      .sidebar::-webkit-scrollbar-thumb {
        background: var(--scrollbar-thumb);
      }
      .sidebar::-webkit-scrollbar-track {
        background: var(--scrollbar-track);
      }
    }

    *, *::before, *::after {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      background: var(--bg-app);
      color: var(--text-main);
      min-block-size: 100dvh;
      display: grid;
      grid-template-rows: auto 1fr;
    }

    /* Top Header */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem 1rem;
      padding: 0.65rem 1.1rem;
      background: var(--bg-panel);
      border-block-end: 1px solid var(--border);
    }

    .brand-group {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .brand-badge {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-weight: 700;
      font-size: 0.85rem;
      letter-spacing: 0.04em;
      padding: 0.28rem 0.55rem;
      border-radius: 6px;
      background: #000000;
      color: #39ff14;
      border: 1px solid #2b3340;
    }

    .brand-title {
      font-size: 0.98rem;
      font-weight: 650;
      margin: 0;
    }

    .video-picker-bar {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex-wrap: wrap;
    }

    .stats-pill {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--text-muted);
      background: var(--bg-elev);
      padding: 0.3rem 0.6rem;
      border-radius: 6px;
      border: 1px solid var(--border);
    }

    /* Main 2-column Studio Workspace */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 370px;
      min-block-size: 0;
      overflow: hidden;
    }

    @media (max-width: 980px) {
      .workspace {
        grid-template-columns: 1fr;
        overflow: visible;
      }
    }

    /* Left Video Stage (always pure #000000 cinema context) */
    .player-column {
      display: grid;
      grid-template-rows: 1fr auto;
      min-block-size: 0;
      background: #000000;
      color-scheme: dark;
      accent-color: var(--brand);
    }

    .canvas-stage {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #000000;
      min-block-size: 360px;
      overflow: hidden;
      padding: 0.5rem;
    }

    #ascii-canvas {
      max-inline-size: 100%;
      max-block-size: calc(100dvh - 148px);
      inline-size: auto;
      block-size: auto;
      display: block;
      background: #000000;
      box-shadow: 0 0 0 1px #1c2029;
    }

    .canvas-stage:fullscreen {
      padding: 0;
    }

    .canvas-stage:fullscreen #ascii-canvas {
      max-inline-size: 100vw;
      max-block-size: 100vh;
      box-shadow: none;
    }

    .stage-overlay-badge {
      position: absolute;
      inset-block-start: 0.85rem;
      inset-inline-start: 0.85rem;
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.76rem;
      padding: 0.25rem 0.55rem;
      border-radius: 5px;
      background: rgba(10, 12, 16, 0.82);
      color: #e5e7eb;
      border: 1px solid #2d3444;
      pointer-events: none;
    }

    /* Transport & Timeline Bar */
    .transport-bar {
      background: #0e1015;
      color: #f3f4f6;
      border-block-start: 1px solid #232836;
      padding: 0.65rem 1rem 0.8rem;
      display: grid;
      gap: 0.45rem;
    }

    .timeline-row {
      display: grid;
      grid-template-columns: auto 1fr auto;
      align-items: center;
      gap: 0.75rem;
    }

    .timecode {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.8rem;
      color: #cbd5e1;
      min-inline-size: 6.5rem;
    }

    .timecode.right {
      text-align: end;
    }

    .transport-controls {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .btn-row {
      display: flex;
      align-items: center;
      gap: 0.45rem;
      flex-wrap: wrap;
    }

    /* Right Tuning Sidebar */
    .sidebar {
      background: var(--bg-panel);
      border-inline-start: 1px solid var(--border);
      overflow-y: auto;
      max-block-size: calc(100dvh - 53px);
      padding: 0.9rem 1rem 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    @media (max-width: 980px) {
      .sidebar {
        max-block-size: none;
        border-inline-start: 0;
        border-block-start: 1px solid var(--border);
      }
    }

    .card {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.8rem 0.85rem;
      display: grid;
      gap: 0.65rem;
    }

    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .card-title {
      font-size: 0.82rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin: 0;
    }

    /* Preset Chips */
    .preset-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.45rem;
    }

    .preset-btn {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
      padding: 0.45rem 0.6rem;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--bg-panel);
      color: var(--text-main);
      font-size: 0.8rem;
      font-weight: 550;
      cursor: pointer;
      transition: border-color 0.15s ease, transform 0.1s ease;
    }

    .preset-btn:hover {
      border-color: var(--brand);
    }

    .preset-btn[aria-pressed="true"] {
      border-color: var(--brand);
      box-shadow: 0 0 0 1px var(--brand);
    }

    .swatches {
      display: inline-flex;
      gap: 3px;
    }

    .swatch-dot {
      inline-size: 11px;
      block-size: 11px;
      border-radius: 50%;
      border: 1px solid rgba(255, 255, 255, 0.22);
    }

    /* 3-Color Picker Rows */
    .color-row {
      display: grid;
      grid-template-columns: 1fr auto auto;
      align-items: center;
      gap: 0.5rem;
    }

    .color-label {
      font-size: 0.84rem;
      font-weight: 550;
    }

    .color-sub {
      display: block;
      font-size: 0.72rem;
      color: var(--text-muted);
      font-weight: 400;
    }

    input[type="color"] {
      inline-size: 2.3rem;
      block-size: 2rem;
      padding: 2px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg-panel);
      cursor: pointer;
    }

    .hex-input {
      inline-size: 5.6rem;
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.82rem;
      padding: 0.36rem 0.48rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg-panel);
      color: var(--text-main);
      text-transform: uppercase;
    }

    input:not(input[type="range"]):user-invalid {
      border-color: #ef4444;
    }

    select, .text-input, .mono-area {
      font-size: 0.84rem;
      padding: 0.4rem 0.55rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg-panel);
      color: var(--text-main);
    }

    .mono-input {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      letter-spacing: 0.04em;
    }

    textarea.mono-area {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      inline-size: 100%;
      resize: vertical;
      min-block-size: 3.1rem;
      line-height: 1.35;
    }

    #ascii-canvas.placing {
      cursor: crosshair;
    }

    .chip-wrap {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
    }

    .mini-chip {
      font-size: 0.75rem;
      padding: 0.26rem 0.52rem;
      border-radius: 6px;
    }

    .mini-chip[aria-pressed="true"] {
      border-color: var(--brand);
      box-shadow: 0 0 0 1px var(--brand);
    }

    .overlay-list {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }

    .overlay-item {
      display: grid;
      grid-template-columns: 1fr auto;
      align-items: center;
      gap: 0.35rem;
      padding: 0.3rem 0.45rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg-panel);
      font-size: 0.78rem;
      cursor: pointer;
    }

    .overlay-item.selected {
      border-color: var(--brand);
      box-shadow: 0 0 0 1px var(--brand);
    }

    .overlay-item-label {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    /* Buttons */
    button {
      font-family: inherit;
      font-size: 0.83rem;
      font-weight: 600;
      padding: 0.44rem 0.78rem;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--bg-elev);
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.35rem;
    }

    button:hover:not(:disabled) {
      border-color: var(--brand);
    }

    button:focus-visible, select:focus-visible, input:not([type="range"]):focus-visible {
      outline: 2px solid var(--brand);
      outline-offset: 2px;
    }

    button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .btn-primary {
      background: var(--brand);
      color: var(--brand-fg);
      border-color: transparent;
      font-weight: 700;
    }

    .btn-dark {
      background: #1a1e29;
      color: #f3f4f6;
      border-color: #2f3647;
    }

    .btn-dark[aria-pressed="true"] {
      border-color: #39ff14;
      color: #39ff14;
    }

    /* Accessible Brand-Consistent Native Range Sliders */
    .slider-field {
      display: grid;
      gap: 0.15rem;
    }

    .slider-label-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 0.81rem;
    }

    .slider-val {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--text-muted);
    }

    input[type="range"] {
      --slider-track-size: 0.42rem;
      --slider-thumb-size: 1.05rem;
      --slider-track-radius: 999px;
      --slider-thumb-radius: 50%;
      --slider-track-color: var(--slider-track-bg);
      --slider-fill-color: var(--brand);
      --slider-thumb-color: var(--slider-fill-color);
      --slider-direction: to right;

      --attr-min: attr(min type(<number>), 0);
      --attr-max: attr(max type(<number>), 100);
      --control-value: attr(value type(<number>), 50);
      --slider-progress: calc(
        progress(var(--control-value), var(--attr-min), var(--attr-max)) * 100%
      );

      appearance: none;
      inline-size: 100%;
      block-size: 1.85rem;
      margin: 0;
      padding: 0;
      border: 0;
      border-radius: 0;
      background: transparent;
      cursor: pointer;
    }

    input[type="range"]:dir(rtl) {
      --slider-direction: to left;
    }

    @supports not (opacity: progress(1, 0, 100)) {
      input[type="range"] {
        --slider-progress: calc(
          (var(--control-value) - var(--attr-min)) /
          (var(--attr-max) - var(--attr-min)) * 100%
        );
      }
    }

    input[type="range"]::-webkit-slider-runnable-track {
      block-size: var(--slider-track-size);
      border: 0;
      border-radius: var(--slider-track-radius);
      background: linear-gradient(
        var(--slider-direction),
        var(--slider-fill-color) var(--slider-progress),
        var(--slider-track-color) var(--slider-progress)
      );
    }

    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      inline-size: var(--slider-thumb-size);
      block-size: var(--slider-thumb-size);
      margin-block-start: calc(
        (var(--slider-track-size) - var(--slider-thumb-size)) / 2
      );
      border: 2px solid #0b0d12;
      border-radius: var(--slider-thumb-radius);
      background: var(--slider-thumb-color);
    }

    input[type="range"]::-moz-range-track {
      block-size: var(--slider-track-size);
      border: 0;
      border-radius: var(--slider-track-radius);
      background: var(--slider-track-color);
    }

    input[type="range"]::-moz-range-progress {
      block-size: var(--slider-track-size);
      border-radius: var(--slider-track-radius);
      background: var(--slider-fill-color);
    }

    input[type="range"]::-moz-range-thumb {
      inline-size: var(--slider-thumb-size);
      block-size: var(--slider-thumb-size);
      border: 2px solid #0b0d12;
      border-radius: var(--slider-thumb-radius);
      background: var(--slider-thumb-color);
    }

    input[type="range"]:focus-visible {
      outline: 2px solid var(--slider-fill-color);
      outline-offset: 4px;
    }

    .transport-bar input[type="range"] {
      --slider-track-color: #3a4256;
      --slider-fill-color: #39ff14;
    }

    /* Export Progress Box */
    .export-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 0.45rem;
    }

    .progress-wrap {
      display: none;
      gap: 0.35rem;
      font-size: 0.78rem;
    }

    .progress-wrap.active {
      display: grid;
    }

    progress {
      inline-size: 100%;
      block-size: 0.55rem;
      accent-color: var(--brand);
    }

    .cli-box {
      font-family: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
      font-size: 0.74rem;
      padding: 0.55rem;
      border-radius: 6px;
      background: #090b10;
      color: #d1d5db;
      border: 1px solid #252b38;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-all;
      margin: 0;
    }

    .toast {
      font-size: 0.78rem;
      color: var(--brand);
      min-block-size: 1.1rem;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand-group">
      <span class="brand-badge">.#%@$</span>
      <h1 class="brand-title">ASCII Video Studio</h1>
    </div>

    <div class="video-picker-bar">
      <label for="video-select" style="font-size:0.82rem;color:var(--text-muted);">Video:</label>
      <select id="video-select" aria-label="Select input video"></select>
      <span id="meta-pill" class="stats-pill">Loading...</span>
      <span id="perf-pill" class="stats-pill">-- ms</span>
    </div>
  </header>

  <main class="workspace">
    <!-- LEFT: Live Full-Video ASCII Cinema Stage -->
    <section class="player-column" aria-label="ASCII Video Player">
      <div class="canvas-stage" id="canvas-stage">
        <canvas id="ascii-canvas" width="1920" height="1080"></canvas>
        <div class="stage-overlay-badge" id="stage-badge" hidden>ORIGINAL SOURCE</div>
      </div>

      <div class="transport-bar">
        <div class="timeline-row">
          <span class="timecode" id="time-current">00:00.0 / #0</span>
          <input
            type="range"
            id="timeline-slider"
            min="0"
            max="100"
            step="1"
            value="0"
            aria-label="Video timeline frame scrubber"
          >
          <span class="timecode right" id="time-total">00:00.0</span>
        </div>

        <div class="transport-controls">
          <div class="btn-row">
            <button type="button" id="btn-play" class="btn-primary" style="min-inline-size:6.2rem;">
              &#9654; Play
            </button>
            <button type="button" id="btn-prev" class="btn-dark" title="Previous frame (Left Arrow)">
              &#9664;&#124;
            </button>
            <button type="button" id="btn-next" class="btn-dark" title="Next frame (Right Arrow)">
              &#124;&#9654;
            </button>
            <label for="speed-select" style="font-size:0.78rem;color:#9ca3af;margin-inline-start:0.35rem;">Speed</label>
            <select id="speed-select" class="btn-dark" style="padding:0.34rem 0.45rem;">
              <option value="0.5">0.5x</option>
              <option value="1" selected>1.0x</option>
              <option value="1.5">1.5x</option>
              <option value="2">2.0x</option>
            </select>
            <button type="button" id="btn-loop" class="btn-dark" aria-pressed="true" title="Loop playback">
              Loop: On
            </button>
          </div>

          <div class="btn-row">
            <button type="button" id="btn-compare" class="btn-dark" aria-pressed="false" title="Toggle original vs ASCII (O)">
              Compare Original
            </button>
            <button type="button" id="btn-snapshot" class="btn-dark" title="Save current frame to preview.png">
              Save PNG
            </button>
            <button type="button" id="btn-fullscreen" class="btn-dark" title="Fullscreen ASCII player (F)">
              Fullscreen
            </button>
          </div>
        </div>
      </div>
    </section>

    <!-- RIGHT: Real-Time 3-Color Palette, Density & Export Controls -->
    <aside class="sidebar" aria-label="Live Color and ASCII Tuning">
      <!-- 1. Color Mode, Palette Presets & 3-Color Pickers -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Color Mode (#000000 Canvas)</h2>
        </div>

        <div class="mode-tabs" role="group" aria-label="ASCII Color Mode" style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.35rem;">
          <button type="button" class="preset-btn mode-btn" data-mode="palette" aria-pressed="true" style="justify-content:center;padding:0.42rem 0.3rem;">
            3-Color
          </button>
          <button type="button" class="preset-btn mode-btn" data-mode="full" aria-pressed="false" style="justify-content:center;padding:0.42rem 0.3rem;">
            Full Video
          </button>
          <button type="button" class="preset-btn mode-btn" data-mode="hybrid" aria-pressed="false" style="justify-content:center;padding:0.42rem 0.3rem;" title="Full video RGB colors + Accent Pop on highlights & sparks">
            Hybrid
          </button>
        </div>

        <div class="slider-field" id="saturation-wrap" hidden>
          <div class="slider-label-row">
            <label for="sl-saturation">Video Color Saturation</label>
            <span class="slider-val" id="val-saturation">1.30x</span>
          </div>
          <input type="range" id="sl-saturation" min="0" max="2.5" step="0.05" value="1.30">
        </div>

        <div class="preset-grid" id="preset-grid"></div>

        <div class="color-row" id="row-shadow">
          <label class="color-label" for="pick-shadow">
            Shadow / Low-Tone
            <span class="color-sub">Dim texture &amp; dark detail</span>
          </label>
          <input type="color" id="pick-shadow" value="#5a5a5a">
          <input type="text" id="hex-shadow" class="hex-input" value="#5A5A5A" pattern="^#?[0-9A-Fa-f]{6}$" aria-label="Shadow hex color">
        </div>

        <div class="color-row" id="row-primary">
          <label class="color-label" for="pick-primary">
            Primary Structure
            <span class="color-sub">Core subject shapes &amp; edges</span>
          </label>
          <input type="color" id="pick-primary" value="#ebebeb">
          <input type="text" id="hex-primary" class="hex-input" value="#EBEBEB" pattern="^#?[0-9A-Fa-f]{6}$" aria-label="Primary hex color">
        </div>

        <div class="color-row" id="row-accent">
          <label class="color-label" for="pick-accent">
            Accent Pop
            <span class="color-sub">Highlights &amp; mid-tone sparks</span>
          </label>
          <input type="color" id="pick-accent" value="#39ff14">
          <input type="text" id="hex-accent" class="hex-input" value="#39FF14" pattern="^#?[0-9A-Fa-f]{6}$" aria-label="Accent hex color">
        </div>
      </section>

      <!-- 2. Custom Frame Characters & Click-on-Frame Text Overlays -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Frame Characters &amp; Text</h2>
        </div>

        <!-- A: Pixel Fill Characters (Density Ramp or Word Stream) -->
        <div role="group" aria-label="Character Fill Mode" style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem;">
          <button type="button" class="preset-btn char-mode-btn" data-cmode="ramp" aria-pressed="true" style="justify-content:center;padding:0.38rem 0.3rem;">
            Density Ramp
          </button>
          <button type="button" class="preset-btn char-mode-btn" data-cmode="word" aria-pressed="false" style="justify-content:center;padding:0.38rem 0.3rem;">
            Word / Phrase Fill
          </button>
        </div>

        <div class="chip-wrap" id="char-preset-chips"></div>

        <div style="display:grid;gap:0.25rem;">
          <label for="char-set-input" id="char-input-label" style="font-size:0.78rem;color:var(--text-muted);">
            Characters (sparse &rarr; dense)
          </label>
          <input
            type="text"
            id="char-set-input"
            class="text-input mono-input"
            value=" .:-=+*xX08#%@$"
            placeholder="e.g.  .:-=+*xX08#%@$ or 01"
          >
        </div>

        <hr style="border:0;border-block-start:1px solid var(--border);margin:0.15rem 0;">

        <!-- B: On-Frame Typed ASCII Text Overlays -->
        <div class="card-header">
          <span style="font-size:0.79rem;font-weight:650;">Type Text Inside Frame</span>
          <div style="display:flex;gap:0.35rem;">
            <button type="button" id="btn-place-canvas" class="mini-chip" aria-pressed="false" title="Click or drag anywhere on the video frame to place/move text">
              Click Frame
            </button>
            <button type="button" id="btn-add-overlay" class="mini-chip btn-primary">
              + Add Text
            </button>
          </div>
        </div>

        <div class="overlay-list" id="overlay-list"></div>

        <div id="overlay-editor" style="display:none;gap:0.5rem;">
          <label for="ov-text" style="font-size:0.76rem;color:var(--text-muted);display:flex;justify-content:space-between;">
            <span>Text / Multi-line ASCII</span>
            <span id="ov-pos-readout" style="font-family:ui-monospace,Consolas,monospace;">50%, 88%</span>
          </label>
          <textarea id="ov-text" class="mono-area" rows="2" placeholder="Type text to stamp in frame..."></textarea>

          <div style="display:grid;grid-template-columns:1fr auto auto;gap:0.4rem;align-items:center;">
            <select id="ov-color-source" aria-label="Overlay text color mode">
              <option value="accent">Accent Pop Color</option>
              <option value="primary">Primary Color</option>
              <option value="video">Live Video Color</option>
              <option value="custom">Custom Hex Color</option>
              <option value="shadow">Shadow Color</option>
            </select>
            <input type="color" id="ov-custom-hex" value="#ffffff" title="Custom overlay text color" hidden>
            <select id="ov-align" aria-label="Text alignment">
              <option value="center">Center</option>
              <option value="left">Left</option>
              <option value="right">Right</option>
            </select>
          </div>

          <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;">
            <label for="ov-bg-box" style="display:inline-flex;align-items:center;gap:0.4rem;cursor:pointer;">
              <input type="checkbox" id="ov-bg-box" checked>
              <span>Black #000000 backdrop</span>
            </label>
            <span style="font-size:0.72rem;color:var(--text-muted);">Drag on video to move</span>
          </div>
        </div>
      </section>

      <!-- 2. Grid Density & Brightness Cutoffs -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Density &amp; Color Thresholds</h2>
          <button type="button" id="btn-reset" style="padding:0.2rem 0.5rem;font-size:0.74rem;">Reset</button>
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-cols">ASCII Columns</label>
            <span class="slider-val" id="val-cols">160 cols</span>
          </div>
          <input type="range" id="sl-cols" min="60" max="320" step="4" value="160">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-black">Deep Black Cutoff (&lt; pure #000000)</label>
            <span class="slider-val" id="val-black">12</span>
          </div>
          <input type="range" id="sl-black" min="0" max="80" step="1" value="12">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-primary">Primary Structure Cutoff</label>
            <span class="slider-val" id="val-primary">88</span>
          </div>
          <input type="range" id="sl-primary" min="20" max="200" step="1" value="88">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-accent">Accent Highlight Cutoff</label>
            <span class="slider-val" id="val-accent">212</span>
          </div>
          <input type="range" id="sl-accent" min="100" max="254" step="1" value="212">
        </div>
      </section>

      <!-- 3. Analog CRT Shimmer & Tone -->
      <section class="card">
        <h2 class="card-title">Analog Noise &amp; Tone</h2>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-noise">CRT Shimmer / Micro-Jitter</label>
            <span class="slider-val" id="val-noise">0.75 (±12)</span>
          </div>
          <input type="range" id="sl-noise" min="0" max="1" step="0.05" value="0.75">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-spark">Mid-Tone Accent Spark Rate</label>
            <span class="slider-val" id="val-spark">1.5%</span>
          </div>
          <input type="range" id="sl-spark" min="0" max="0.08" step="0.002" value="0.015">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-contrast">Contrast</label>
            <span class="slider-val" id="val-contrast">1.15x</span>
          </div>
          <input type="range" id="sl-contrast" min="0.6" max="2.2" step="0.05" value="1.15">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-gamma">Gamma (&lt;1 lifts mid-tones)</label>
            <span class="slider-val" id="val-gamma">0.95</span>
          </div>
          <input type="range" id="sl-gamma" min="0.5" max="1.6" step="0.05" value="0.95">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="sl-edge">Edge Sharpening</label>
            <span class="slider-val" id="val-edge">0.30</span>
          </div>
          <input type="range" id="sl-edge" min="0" max="1.2" step="0.05" value="0.30">
        </div>
      </section>

      <!-- 4. Full MP4 Export + CLI Command -->
      <section class="card">
        <h2 class="card-title">Export Full H.264 MP4 (With Audio)</h2>

        <div class="export-row">
          <input type="text" id="export-filename" class="text-input" placeholder="output_ascii.mp4" aria-label="Output MP4 filename">
          <button type="button" id="btn-export" class="btn-primary">Export MP4</button>
        </div>

        <div class="progress-wrap" id="export-box">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span id="export-msg">Encoding...</span>
            <button type="button" id="btn-cancel-export" style="padding:0.18rem 0.5rem;font-size:0.74rem;">Cancel</button>
          </div>
          <progress id="export-bar" max="100" value="0"></progress>
          <span id="export-detail" style="color:var(--text-muted);font-family:ui-monospace,Consolas,monospace;"></span>
        </div>

        <div class="toast" id="status-toast" role="status" aria-live="polite"></div>

        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:0.75rem;color:var(--text-muted);">Equivalent CLI Command</span>
          <button type="button" id="btn-copy-cli" style="padding:0.18rem 0.5rem;font-size:0.74rem;">Copy</button>
        </div>
        <pre class="cli-box" id="cli-preview"></pre>
      </section>
    </aside>
  </main>

  <script>
    const canvas = document.getElementById('ascii-canvas');
    const ctx = canvas.getContext('2d', { alpha: false });

    let appState = null;
    let isPlaying = false;
    let loopEnabled = true;
    let compareOriginal = false;
    let playSpeed = 1.0;

    let overlaysState = [];
    let selectedOverlayIdx = -1;
    let placeOnCanvas = false;
    let isDraggingOverlay = false;

    let frameInFlight = false;
    let pendingRefresh = false;
    let pendingSeekFrame = null;
    let lastTickTime = 0;
    let frameAccumulator = 0;
    let paramDebounceTimer = null;
    let exportPollTimer = null;

    // Sync CSS custom properties for range slider track fill (with fallback for attr()/progress())
    function syncSliderFill(slider, ariaText) {
      slider.style.setProperty('--attr-min', slider.min || '0');
      slider.style.setProperty('--attr-max', slider.max || '100');
      slider.style.setProperty('--control-value', slider.value);
      if (ariaText) {
        slider.setAttribute('aria-valuetext', ariaText);
      }
    }

    function formatTime(seconds) {
      if (!Number.isFinite(seconds) || seconds < 0) return '00:00.0';
      const mins = Math.floor(seconds / 60);
      const secs = (seconds % 60).toFixed(1).padStart(4, '0');
      return `${String(mins).padStart(2, '0')}:${secs}`;
    }

    function showToast(msg) {
      const el = document.getElementById('status-toast');
      el.textContent = msg;
    }

    function updateCliPreview() {
      if (!appState) return;
      const p = appState.params;
      const outName = document.getElementById('export-filename').value.trim() || appState.default_output;
      const parts = [
        'python ascii_video.py',
        `--input "${appState.video_name}"`,
        `--output "${outName}"`,
        `--cols ${p.cols}`,
      ];
      if (p.color_mode === 'full') {
        parts.push('--full-color');
        if (Math.abs(p.saturation - 1.30) > 0.001) {
          parts.push(`--saturation ${Number(p.saturation).toFixed(2)}`);
        }
      } else if (p.color_mode === 'hybrid') {
        parts.push('--color-mode hybrid');
        if (Math.abs(p.saturation - 1.30) > 0.001) {
          parts.push(`--saturation ${Number(p.saturation).toFixed(2)}`);
        }
        parts.push(`--color-accent "${p.accent_hex}"`);
      } else if (appState.presets && appState.presets[p.palette_name]) {
        parts.push(`--palette ${p.palette_name}`);
      } else {
        parts.push(`--color-shadow "${p.shadow_hex}"`);
        parts.push(`--color-primary "${p.primary_hex}"`);
        parts.push(`--color-accent "${p.accent_hex}"`);
      }
      if (p.char_mode === 'word') {
        parts.push(`--word "${p.custom_chars}"`);
      } else if (p.custom_chars && p.custom_chars !== appState.ramp) {
        parts.push(`--chars "${p.custom_chars}"`);
      }
      const firstOv = (p.overlays || []).find((o) => o.enabled && o.text);
      if (firstOv) {
        const escapedTxt = firstOv.text.replace(/\n/g, '\\n').replace(/"/g, '\\"');
        parts.push(`--overlay-text "${escapedTxt}"`);
        parts.push(`--overlay-pos ${Number(firstOv.x_norm).toFixed(2)},${Number(firstOv.y_norm).toFixed(2)}`);
        const colArg = firstOv.color_source === 'custom' ? `"${firstOv.custom_hex}"` : firstOv.color_source;
        parts.push(`--overlay-color ${colArg}`);
        if (firstOv.align !== 'center') parts.push(`--overlay-align ${firstOv.align}`);
        if (!firstOv.bg_box) parts.push('--no-overlay-box');
      }
      parts.push(`--thresholds ${p.black_threshold},${p.primary_threshold},${p.accent_threshold}`);
      parts.push(`--noise ${Number(p.noise).toFixed(2)}`);
      parts.push(`--spark-rate ${Number(p.spark_rate).toFixed(3)}`);
      if (Math.abs(p.contrast - 1.15) > 0.001) parts.push(`--contrast ${Number(p.contrast).toFixed(2)}`);
      if (Math.abs(p.gamma - 0.95) > 0.001) parts.push(`--gamma ${Number(p.gamma).toFixed(2)}`);
      if (Math.abs(p.edge_boost - 0.30) > 0.001) parts.push(`--edge-boost ${Number(p.edge_boost).toFixed(2)}`);
      document.getElementById('cli-preview').textContent = parts.join(' ');
    }

    function populateControlsFromState(state) {
      appState = state;
      const p = state.params;

      // Video selector
      const sel = document.getElementById('video-select');
      sel.innerHTML = '';
      for (const name of state.available_videos) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = name;
        if (name === state.video_name) opt.selected = true;
        sel.appendChild(opt);
      }

      document.getElementById('meta-pill').textContent =
        `${state.src_width}x${state.src_height} @ ${Number(state.src_fps).toFixed(2)}fps → ${state.grid.cols}x${state.grid.rows} (${state.grid.canvas_w}x${state.grid.canvas_h})`;

      const tl = document.getElementById('timeline-slider');
      tl.max = String(Math.max(0, state.total_frames - 1));
      tl.value = String(state.current_frame);
      syncSliderFill(tl, `Frame ${state.current_frame}`);
      document.getElementById('time-total').textContent = formatTime(state.duration_sec);

      const outInput = document.getElementById('export-filename');
      if (!outInput.value || outInput.dataset.video !== state.video_name) {
        outInput.value = state.default_output;
        outInput.dataset.video = state.video_name;
      }

      // Color mode tabs & conditional visibility
      const mode = p.color_mode || 'palette';
      for (const btn of document.querySelectorAll('.mode-btn')) {
        btn.setAttribute('aria-pressed', btn.dataset.mode === mode ? 'true' : 'false');
      }
      document.getElementById('saturation-wrap').hidden = (mode === 'palette');
      document.getElementById('preset-grid').hidden = (mode === 'full');
      document.getElementById('row-shadow').hidden = (mode !== 'palette');
      document.getElementById('row-primary').hidden = (mode !== 'palette');
      document.getElementById('row-accent').hidden = (mode === 'full');
      document.getElementById('sl-primary').closest('.slider-field').hidden = (mode !== 'palette');
      document.getElementById('sl-accent').closest('.slider-field').hidden = (mode === 'full');
      setSlider('sl-saturation', 'val-saturation', p.saturation ?? 1.30, `${Number(p.saturation ?? 1.30).toFixed(2)}x`);

      // Preset buttons
      const grid = document.getElementById('preset-grid');
      grid.innerHTML = '';
      for (const [key, preset] of Object.entries(state.presets)) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'preset-btn';
        btn.setAttribute('aria-pressed', p.palette_name === key ? 'true' : 'false');
        btn.innerHTML = `
          <span>${key}</span>
          <span class="swatches">
            <span class="swatch-dot" style="background:${preset.shadow_hex}"></span>
            <span class="swatch-dot" style="background:${preset.primary_hex}"></span>
            <span class="swatch-dot" style="background:${preset.accent_hex}"></span>
          </span>`;
        btn.addEventListener('click', () => applyPreset(key));
        grid.appendChild(btn);
      }

      // Character Fill Mode & Custom Chars
      const cmode = p.char_mode || 'ramp';
      for (const btn of document.querySelectorAll('.char-mode-btn')) {
        btn.setAttribute('aria-pressed', btn.dataset.cmode === cmode ? 'true' : 'false');
      }
      document.getElementById('char-input-label').textContent =
        cmode === 'word' ? 'Repeating Word / Phrase in Frame' : 'Characters (sparse → dense)';
      const charInput = document.getElementById('char-set-input');
      if (document.activeElement !== charInput) {
        charInput.value = p.custom_chars ?? state.ramp;
      }

      const chipWrap = document.getElementById('char-preset-chips');
      chipWrap.innerHTML = '';
      for (const [pkey, pinfo] of Object.entries(state.char_presets || {})) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'mini-chip';
        const active = (p.char_mode === pinfo.mode && p.custom_chars === pinfo.chars);
        chip.setAttribute('aria-pressed', active ? 'true' : 'false');
        chip.textContent = pkey;
        chip.addEventListener('click', () => {
          charInput.value = pinfo.chars;
          for (const b of document.querySelectorAll('.char-mode-btn')) {
            b.setAttribute('aria-pressed', b.dataset.cmode === pinfo.mode ? 'true' : 'false');
          }
          scheduleParamPush();
        });
        chipWrap.appendChild(chip);
      }

      // Sync Overlays state & editor
      overlaysState = Array.isArray(p.overlays) ? p.overlays.map((o) => ({ ...o })) : [];
      if (selectedOverlayIdx >= overlaysState.length) {
        selectedOverlayIdx = overlaysState.length - 1;
      }
      if (selectedOverlayIdx < 0 && overlaysState.length > 0) {
        selectedOverlayIdx = 0;
      }
      renderOverlayControls();

      // Color pickers + hex inputs
      setColorInputs('shadow', p.shadow_hex);
      setColorInputs('primary', p.primary_hex);
      setColorInputs('accent', p.accent_hex);

      // Sliders
      setSlider('sl-cols', 'val-cols', p.cols, `${p.cols} cols`);
      setSlider('sl-black', 'val-black', p.black_threshold, String(p.black_threshold));
      setSlider('sl-primary', 'val-primary', p.primary_threshold, String(p.primary_threshold));
      setSlider('sl-accent', 'val-accent', p.accent_threshold, String(p.accent_threshold));
      const jit = Math.round(p.noise * 16);
      setSlider('sl-noise', 'val-noise', p.noise, `${Number(p.noise).toFixed(2)} (±${jit})`);
      setSlider('sl-spark', 'val-spark', p.spark_rate, `${(p.spark_rate * 100).toFixed(1)}%`);
      setSlider('sl-contrast', 'val-contrast', p.contrast, `${Number(p.contrast).toFixed(2)}x`);
      setSlider('sl-gamma', 'val-gamma', p.gamma, Number(p.gamma).toFixed(2));
      setSlider('sl-edge', 'val-edge', p.edge_boost, Number(p.edge_boost).toFixed(2));

      // Keep overall UI brand accent synced to user's chosen Accent Pop color if bright enough
      document.documentElement.style.setProperty('--brand-dark', p.accent_hex);

      updateCliPreview();
    }

    function renderOverlayControls() {
      const listEl = document.getElementById('overlay-list');
      const editorEl = document.getElementById('overlay-editor');
      listEl.innerHTML = '';

      overlaysState.forEach((ov, idx) => {
        const row = document.createElement('div');
        row.className = 'overlay-item' + (idx === selectedOverlayIdx ? ' selected' : '');
        const label = document.createElement('span');
        label.className = 'overlay-item-label';
        const previewTxt = (ov.text || '(empty)').replace(/\n/g, ' ↵ ');
        label.textContent = `${idx + 1}. ${previewTxt}`;
        row.appendChild(label);

        const actions = document.createElement('div');
        actions.style.display = 'flex';
        actions.style.gap = '0.25rem';

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.textContent = '×';
        delBtn.title = 'Remove text overlay';
        delBtn.style.padding = '0.1rem 0.42rem';
        delBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          overlaysState.splice(idx, 1);
          if (selectedOverlayIdx >= overlaysState.length) {
            selectedOverlayIdx = overlaysState.length - 1;
          }
          if (overlaysState.length === 0) setPlaceMode(false);
          renderOverlayControls();
          scheduleParamPush();
        });
        actions.appendChild(delBtn);
        row.appendChild(actions);

        row.addEventListener('click', () => {
          selectedOverlayIdx = idx;
          setPlaceMode(true);
          renderOverlayControls();
        });
        listEl.appendChild(row);
      });

      if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
        const cur = overlaysState[selectedOverlayIdx];
        editorEl.style.display = 'grid';
        const ta = document.getElementById('ov-text');
        if (document.activeElement !== ta) {
          ta.value = cur.text;
        }
        document.getElementById('ov-pos-readout').textContent =
          `${Math.round(cur.x_norm * 100)}%, ${Math.round(cur.y_norm * 100)}%`;
        document.getElementById('ov-color-source').value = cur.color_source;
        const hexPick = document.getElementById('ov-custom-hex');
        hexPick.hidden = cur.color_source !== 'custom';
        hexPick.value = (cur.custom_hex || '#FFFFFF').toLowerCase();
        document.getElementById('ov-align').value = cur.align || 'center';
        document.getElementById('ov-bg-box').checked = Boolean(cur.bg_box);
      } else {
        editorEl.style.display = 'none';
      }
    }

    function setPlaceMode(active) {
      placeOnCanvas = active;
      const btn = document.getElementById('btn-place-canvas');
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      canvas.classList.toggle('placing', active);
    }

    function setColorInputs(role, hex) {
      document.getElementById(`pick-${role}`).value = hex.toLowerCase();
      document.getElementById(`hex-${role}`).value = hex.toUpperCase();
    }

    function setSlider(id, labelId, val, text) {
      const el = document.getElementById(id);
      el.value = String(val);
      document.getElementById(labelId).textContent = text;
      syncSliderFill(el, text);
    }

    async function fetchAndPaintFrame({ advance = 0, seek = null } = {}) {
      if (!appState || !appState.has_video) return;
      if (frameInFlight) {
        if (seek !== null) pendingSeekFrame = seek;
        else pendingRefresh = true;
        return;
      }
      frameInFlight = true;
      try {
        const qs = new URLSearchParams();
        if (seek !== null) qs.set('seek', String(seek));
        else if (advance > 0) qs.set('advance', String(advance));
        if (compareOriginal) qs.set('orig', '1');
        if (!loopEnabled) qs.set('loop', '0');

        const res = await fetch(`/api/frame?${qs.toString()}`, { cache: 'no-store' });
        if (!res.ok) return;

        const frameIdx = Number(res.headers.get('X-Frame-Index') || '0');
        const tsSec = Number(res.headers.get('X-Timestamp-Sec') || '0');
        const renderMs = Number(res.headers.get('X-Render-Ms') || '0');
        const ended = res.headers.get('X-Reached-End') === '1';

        const blob = await res.blob();
        const bmp = await createImageBitmap(blob);
        if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
          canvas.width = bmp.width;
          canvas.height = bmp.height;
        }
        ctx.drawImage(bmp, 0, 0);
        bmp.close();

        appState.current_frame = frameIdx;
        const tl = document.getElementById('timeline-slider');
        tl.value = String(frameIdx);
        syncSliderFill(tl, `Frame ${frameIdx}`);
        document.getElementById('time-current').textContent = `${formatTime(tsSec)} / #${frameIdx}`;
        document.getElementById('perf-pill').textContent = `${renderMs.toFixed(1)} ms`;

        if (ended && isPlaying) {
          setPlaying(false);
        }
      } finally {
        frameInFlight = false;
        if (pendingSeekFrame !== null) {
          const nextSeek = pendingSeekFrame;
          pendingSeekFrame = null;
          pendingRefresh = false;
          fetchAndPaintFrame({ seek: nextSeek });
        } else if (pendingRefresh && !isPlaying) {
          pendingRefresh = false;
          fetchAndPaintFrame({ advance: 0 });
        }
      }
    }

    function playbackLoop(now) {
      if (!isPlaying) return;
      const dt = Math.min(0.25, Math.max(0, (now - lastTickTime) / 1000));
      lastTickTime = now;

      const fps = (appState && appState.src_fps > 0) ? appState.src_fps : 24;
      frameAccumulator += dt * fps * playSpeed;

      if (frameAccumulator >= 1.0 && !frameInFlight) {
        const steps = Math.min(6, Math.floor(frameAccumulator));
        frameAccumulator -= steps;
        fetchAndPaintFrame({ advance: steps });
      }
      requestAnimationFrame(playbackLoop);
    }

    function setPlaying(play) {
      isPlaying = play;
      const btn = document.getElementById('btn-play');
      btn.innerHTML = isPlaying ? '&#10074;&#10074; Pause' : '&#9654; Play';
      if (isPlaying) {
        lastTickTime = performance.now();
        frameAccumulator = 0;
        requestAnimationFrame(playbackLoop);
      }
    }

    function collectParamsFromUI() {
      let b = Number(document.getElementById('sl-black').value);
      let p = Number(document.getElementById('sl-primary').value);
      let a = Number(document.getElementById('sl-accent').value);
      if (p <= b) {
        p = Math.min(253, b + 1);
        document.getElementById('sl-primary').value = String(p);
      }
      if (a <= p) {
        a = Math.min(255, p + 1);
        document.getElementById('sl-accent').value = String(a);
      }

      const activeMode = document.querySelector('.mode-btn[aria-pressed="true"]')?.dataset.mode || 'palette';
      const activeCharMode = document.querySelector('.char-mode-btn[aria-pressed="true"]')?.dataset.cmode || 'ramp';
      return {
        cols: Number(document.getElementById('sl-cols').value),
        color_mode: activeMode,
        saturation: Number(document.getElementById('sl-saturation').value),
        char_mode: activeCharMode,
        custom_chars: document.getElementById('char-set-input').value,
        overlays: overlaysState,
        shadow_hex: document.getElementById('pick-shadow').value,
        primary_hex: document.getElementById('pick-primary').value,
        accent_hex: document.getElementById('pick-accent').value,
        black_threshold: b,
        primary_threshold: p,
        accent_threshold: a,
        noise: Number(document.getElementById('sl-noise').value),
        spark_rate: Number(document.getElementById('sl-spark').value),
        contrast: Number(document.getElementById('sl-contrast').value),
        gamma: Number(document.getElementById('sl-gamma').value),
        edge_boost: Number(document.getElementById('sl-edge').value),
      };
    }

    function scheduleParamPush(payloadOverride = null) {
      if (paramDebounceTimer) clearTimeout(paramDebounceTimer);
      paramDebounceTimer = setTimeout(async () => {
        const body = payloadOverride || collectParamsFromUI();
        const res = await fetch('/api/params', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (res.ok) {
          const newState = await res.json();
          populateControlsFromState(newState);
          if (!isPlaying) {
            fetchAndPaintFrame({ advance: 0 });
          }
        }
      }, 18);
    }

    function applyPreset(presetKey) {
      scheduleParamPush({ ...collectParamsFromUI(), preset: presetKey });
    }

    // Wire up UI Listeners
    function wireControls() {
      document.getElementById('btn-play').addEventListener('click', () => setPlaying(!isPlaying));
      document.getElementById('btn-prev').addEventListener('click', () => {
        setPlaying(false);
        const target = Math.max(0, (appState?.current_frame || 0) - 1);
        fetchAndPaintFrame({ seek: target });
      });
      document.getElementById('btn-next').addEventListener('click', () => {
        setPlaying(false);
        const target = Math.min((appState?.total_frames || 1) - 1, (appState?.current_frame || 0) + 1);
        fetchAndPaintFrame({ seek: target });
      });

      document.getElementById('timeline-slider').addEventListener('input', (e) => {
        const frame = Number(e.target.value);
        syncSliderFill(e.target, `Frame ${frame}`);
        fetchAndPaintFrame({ seek: frame });
      });

      document.getElementById('speed-select').addEventListener('change', (e) => {
        playSpeed = Number(e.target.value) || 1.0;
      });

      document.getElementById('btn-loop').addEventListener('click', (e) => {
        loopEnabled = !loopEnabled;
        e.currentTarget.setAttribute('aria-pressed', loopEnabled ? 'true' : 'false');
        e.currentTarget.textContent = loopEnabled ? 'Loop: On' : 'Loop: Off';
      });

      document.getElementById('btn-compare').addEventListener('click', (e) => {
        compareOriginal = !compareOriginal;
        e.currentTarget.setAttribute('aria-pressed', compareOriginal ? 'true' : 'false');
        document.getElementById('stage-badge').hidden = !compareOriginal;
        if (!isPlaying) fetchAndPaintFrame({ advance: 0 });
      });

      document.getElementById('btn-fullscreen').addEventListener('click', () => {
        const stage = document.getElementById('canvas-stage');
        if (!document.fullscreenElement) stage.requestFullscreen?.();
        else document.exitFullscreen?.();
      });

      document.getElementById('btn-snapshot').addEventListener('click', async () => {
        const res = await fetch('/api/snapshot', { method: 'POST' });
        const data = await res.json();
        if (res.ok) showToast(`Saved ${data.saved}`);
      });

      document.getElementById('video-select').addEventListener('change', async (e) => {
        const wasPlaying = isPlaying;
        setPlaying(false);
        const res = await fetch('/api/load_video', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video: e.target.value }),
        });
        if (res.ok) {
          populateControlsFromState(await res.json());
          await fetchAndPaintFrame({ seek: 0 });
          if (wasPlaying) setPlaying(true);
        }
      });

      for (const btn of document.querySelectorAll('.mode-btn')) {
        btn.addEventListener('click', () => {
          for (const b of document.querySelectorAll('.mode-btn')) {
            b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
          }
          scheduleParamPush();
        });
      }

      // Character fill mode & custom character string listeners
      for (const btn of document.querySelectorAll('.char-mode-btn')) {
        btn.addEventListener('click', () => {
          const newMode = btn.dataset.cmode;
          for (const b of document.querySelectorAll('.char-mode-btn')) {
            b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
          }
          const inp = document.getElementById('char-set-input');
          if (newMode === 'word' && inp.value === (appState?.ramp || ' .:-=+*xX08#%@$')) {
            inp.value = 'BLADE RUNNER 2049 ';
          } else if (newMode === 'ramp' && inp.value === 'BLADE RUNNER 2049 ') {
            inp.value = appState?.ramp || ' .:-=+*xX08#%@$';
          }
          scheduleParamPush();
        });
      }

      document.getElementById('char-set-input').addEventListener('input', () => {
        scheduleParamPush();
      });

      // On-Frame Text Overlay controls & Canvas click/drag positioning
      document.getElementById('btn-place-canvas').addEventListener('click', () => {
        setPlaceMode(!placeOnCanvas);
        if (placeOnCanvas && overlaysState.length === 0) {
          showToast('Click anywhere on the video frame to drop text');
        }
      });

      document.getElementById('btn-add-overlay').addEventListener('click', () => {
        overlaysState.push({
          text: 'ASCII 2049',
          x_norm: 0.50,
          y_norm: 0.86,
          align: 'center',
          color_source: 'accent',
          custom_hex: '#FFFFFF',
          bg_box: true,
          enabled: true,
        });
        selectedOverlayIdx = overlaysState.length - 1;
        setPlaceMode(true);
        renderOverlayControls();
        scheduleParamPush();
        const ta = document.getElementById('ov-text');
        ta.focus();
        ta.select();
      });

      document.getElementById('ov-text').addEventListener('input', (e) => {
        if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
          overlaysState[selectedOverlayIdx].text = e.target.value;
          const items = document.querySelectorAll('.overlay-item-label');
          if (items[selectedOverlayIdx]) {
            items[selectedOverlayIdx].textContent =
              `${selectedOverlayIdx + 1}. ${(e.target.value || '(empty)').replace(/\n/g, ' ↵ ')}`;
          }
          scheduleParamPush();
        }
      });

      document.getElementById('ov-color-source').addEventListener('change', (e) => {
        if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
          overlaysState[selectedOverlayIdx].color_source = e.target.value;
          document.getElementById('ov-custom-hex').hidden = e.target.value !== 'custom';
          scheduleParamPush();
        }
      });

      document.getElementById('ov-custom-hex').addEventListener('input', (e) => {
        if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
          overlaysState[selectedOverlayIdx].custom_hex = e.target.value.toUpperCase();
          scheduleParamPush();
        }
      });

      document.getElementById('ov-align').addEventListener('change', (e) => {
        if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
          overlaysState[selectedOverlayIdx].align = e.target.value;
          scheduleParamPush();
        }
      });

      document.getElementById('ov-bg-box').addEventListener('change', (e) => {
        if (selectedOverlayIdx >= 0 && overlaysState[selectedOverlayIdx]) {
          overlaysState[selectedOverlayIdx].bg_box = e.target.checked;
          scheduleParamPush();
        }
      });

      function moveOverlayFromPointer(e) {
        const rect = canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const xn = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const yn = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));

        if (overlaysState.length === 0) {
          overlaysState.push({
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
          const ta = document.getElementById('ov-text');
          ta.focus();
          ta.select();
        } else {
          if (selectedOverlayIdx < 0) selectedOverlayIdx = 0;
          overlaysState[selectedOverlayIdx].x_norm = xn;
          overlaysState[selectedOverlayIdx].y_norm = yn;
          document.getElementById('ov-pos-readout').textContent =
            `${Math.round(xn * 100)}%, ${Math.round(yn * 100)}%`;
        }
        scheduleParamPush();
      }

      canvas.addEventListener('pointerdown', (e) => {
        if (!placeOnCanvas && overlaysState.length === 0) return;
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

      // Color pickers & hex fields
      for (const role of ['shadow', 'primary', 'accent']) {
        const picker = document.getElementById(`pick-${role}`);
        const hexBox = document.getElementById(`hex-${role}`);

        picker.addEventListener('input', () => {
          hexBox.value = picker.value.toUpperCase();
          scheduleParamPush();
        });

        hexBox.addEventListener('input', () => {
          const cleaned = hexBox.value.trim();
          if (/^#?[0-9A-Fa-f]{6}$/.test(cleaned)) {
            const norm = cleaned.startsWith('#') ? cleaned : `#${cleaned}`;
            picker.value = norm.toLowerCase();
            scheduleParamPush();
          }
        });
      }

      // Live tuning sliders
      const sliderBindings = [
        ['sl-cols', 'val-cols', (v) => `${v} cols`],
        ['sl-saturation', 'val-saturation', (v) => `${Number(v).toFixed(2)}x`],
        ['sl-black', 'val-black', (v) => `${v}`],
        ['sl-primary', 'val-primary', (v) => `${v}`],
        ['sl-accent', 'val-accent', (v) => `${v}`],
        ['sl-noise', 'val-noise', (v) => `${Number(v).toFixed(2)} (±${Math.round(Number(v) * 16)})`],
        ['sl-spark', 'val-spark', (v) => `${(Number(v) * 100).toFixed(1)}%`],
        ['sl-contrast', 'val-contrast', (v) => `${Number(v).toFixed(2)}x`],
        ['sl-gamma', 'val-gamma', (v) => `${Number(v).toFixed(2)}`],
        ['sl-edge', 'val-edge', (v) => `${Number(v).toFixed(2)}`],
      ];

      for (const [id, valId, fmt] of sliderBindings) {
        const el = document.getElementById(id);
        el.addEventListener('input', () => {
          const txt = fmt(el.value);
          document.getElementById(valId).textContent = txt;
          syncSliderFill(el, txt);
          scheduleParamPush();
        });
      }

      document.getElementById('btn-reset').addEventListener('click', () => {
        overlaysState = [];
        selectedOverlayIdx = -1;
        setPlaceMode(false);
        document.getElementById('char-set-input').value = appState?.ramp || ' .:-=+*xX08#%@$';
        scheduleParamPush({
          cols: 160,
          color_mode: 'palette',
          saturation: 1.30,
          char_mode: 'ramp',
          custom_chars: appState?.ramp || ' .:-=+*xX08#%@$',
          overlays: [],
          preset: 'cyber-lime',
          black_threshold: 12,
          primary_threshold: 88,
          accent_threshold: 212,
          noise: 0.75,
          spark_rate: 0.015,
          contrast: 1.15,
          gamma: 0.95,
          edge_boost: 0.30,
        });
      });

      document.getElementById('export-filename').addEventListener('input', updateCliPreview);

      document.getElementById('btn-copy-cli').addEventListener('click', async () => {
        const cmd = document.getElementById('cli-preview').textContent;
        await navigator.clipboard?.writeText(cmd);
        showToast('Copied CLI command to clipboard');
      });

      // Full MP4 Export
      document.getElementById('btn-export').addEventListener('click', async () => {
        setPlaying(false); // Free 100% CPU for fast H.264 export
        const outName = document.getElementById('export-filename').value.trim();
        const res = await fetch('/api/export/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ output: outName }),
        });
        const status = await res.json();
        if (res.ok) {
          updateExportUI(status);
          startExportPolling();
        } else {
          showToast(status.error || 'Export failed to start');
        }
      });

      document.getElementById('btn-cancel-export').addEventListener('click', async () => {
        await fetch('/api/export/cancel', { method: 'POST' });
      });

      // Keyboard shortcuts (ignored when typing in inputs)
      window.addEventListener('keydown', (e) => {
        const tag = document.activeElement?.tagName;
        if (tag === 'TEXTAREA') return;
        if (tag === 'INPUT' && document.activeElement?.type === 'text') return;
        if (e.code === 'Space') {
          e.preventDefault();
          setPlaying(!isPlaying);
        } else if (e.code === 'ArrowRight' && document.activeElement?.type !== 'range') {
          e.preventDefault();
          setPlaying(false);
          const step = e.shiftKey ? Math.round(appState.src_fps * 5) : 1;
          fetchAndPaintFrame({ seek: Math.min(appState.total_frames - 1, appState.current_frame + step) });
        } else if (e.code === 'ArrowLeft' && document.activeElement?.type !== 'range') {
          e.preventDefault();
          setPlaying(false);
          const step = e.shiftKey ? Math.round(appState.src_fps * 5) : 1;
          fetchAndPaintFrame({ seek: Math.max(0, appState.current_frame - step) });
        } else if (e.key === 'f' || e.key === 'F') {
          document.getElementById('btn-fullscreen').click();
        } else if (e.key === 'o' || e.key === 'O') {
          document.getElementById('btn-compare').click();
        }
      });
    }

    function updateExportUI(st) {
      const box = document.getElementById('export-box');
      const btn = document.getElementById('btn-export');
      const bar = document.getElementById('export-bar');
      const msg = document.getElementById('export-msg');
      const det = document.getElementById('export-detail');
      const cancelBtn = document.getElementById('btn-cancel-export');

      if (st.state === 'idle') {
        box.classList.remove('active');
        btn.disabled = false;
        return;
      }

      box.classList.add('active');
      const pct = st.total_frames > 0 ? Math.min(100, (st.frames_done / st.total_frames) * 100) : 0;
      bar.value = pct;
      msg.textContent = st.message || st.state;
      det.textContent = `${st.frames_done} / ${st.total_frames} frames (${pct.toFixed(1)}%) • ${st.fps_throughput} fps • ${st.elapsed_sec}s`;

      if (st.state === 'running') {
        btn.disabled = true;
        cancelBtn.hidden = false;
      } else {
        btn.disabled = false;
        cancelBtn.hidden = true;
        if (st.state === 'done') {
          showToast(`Export complete: ${st.output_path}`);
        }
      }
    }

    function startExportPolling() {
      if (exportPollTimer) clearInterval(exportPollTimer);
      exportPollTimer = setInterval(async () => {
        const res = await fetch('/api/export/status', { cache: 'no-store' });
        if (!res.ok) return;
        const st = await res.json();
        updateExportUI(st);
        if (st.state !== 'running') {
          clearInterval(exportPollTimer);
          exportPollTimer = null;
        }
      }, 450);
    }

    async function init() {
      wireControls();
      const res = await fetch('/api/state', { cache: 'no-store' });
      const state = await res.json();
      populateControlsFromState(state);
      if (state.has_video) {
        await fetchAndPaintFrame({ seek: 0 });
      }
      const expRes = await fetch('/api/export/status', { cache: 'no-store' });
      const expSt = await expRes.json();
      if (expSt.state === 'running') {
        updateExportUI(expSt);
        startExportPolling();
      }
    }

    init();
  </script>
</body>
</html>
"""


# ==============================================================================
# HTTP REQUEST HANDLER & SERVER LAUNCHER
# ==============================================================================

class StudioRequestHandler(BaseHTTPRequestHandler):
    """Serves the single-page Browser Studio UI and low-latency binary JPEG frames."""

    engine: StudioEngine

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-frame GET logs during 24-60fps playback.
        return

    def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        try:
            if route == "/":
                html_bytes = STUDIO_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if route == "/api/state":
                self._send_json(self.engine.get_state_dict())
                return

            if route == "/api/export/status":
                self._send_json(self.engine.get_export_status())
                return

            if route == "/api/frame":
                qs = parse_qs(parsed.query)
                seek = int(qs["seek"][0]) if "seek" in qs else None
                advance = int(qs["advance"][0]) if "advance" in qs else 0
                orig = qs.get("orig", ["0"])[0] == "1"
                loop = qs.get("loop", ["1"])[0] != "0"

                jpg, frame_idx, ts_sec, render_ms, ended = self.engine.render_frame_jpeg(
                    advance=advance,
                    seek_frame=seek,
                    show_original=orig,
                    loop=loop,
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Index", str(frame_idx))
                self.send_header("X-Timestamp-Sec", f"{ts_sec:.4f}")
                self.send_header("X-Render-Ms", f"{render_ms:.2f}")
                self.send_header("X-Reached-End", "1" if ended else "0")
                self.end_headers()
                self.wfile.write(jpg)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        try:
            if route == "/api/params":
                payload = self._read_json_body()
                self._send_json(self.engine.update_params(payload))
                return

            if route == "/api/load_video":
                payload = self._read_json_body()
                video_name = str(payload.get("video", "")).strip()
                if not video_name:
                    raise ValueError("Missing 'video' filename.")
                self._send_json(self.engine.load_video(video_name))
                return

            if route == "/api/snapshot":
                saved = self.engine.save_snapshot_png("preview.png")
                self._send_json({"saved": saved.name, "path": str(saved)})
                return

            if route == "/api/export/start":
                payload = self._read_json_body()
                output_name = payload.get("output")
                fps_val = payload.get("fps")
                fps = float(fps_val) if fps_val is not None else None
                self._send_json(self.engine.start_export(output_name, fps))
                return

            if route == "/api/export/cancel":
                self.engine.cancel_export()
                self._send_json(self.engine.get_export_status())
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def launch_studio(
    input_video: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    """Start the local Browser Studio server and optionally open the default browser."""
    workspace = Path.cwd()
    if input_video is not None and input_video.is_file():
        workspace = input_video.resolve().parent

    engine = StudioEngine(workspace_dir=workspace, initial_video=input_video)

    class BoundHandler(StudioRequestHandler):
        pass

    BoundHandler.engine = engine

    server: ThreadingHTTPServer | None = None
    chosen_port = port
    for candidate_port in range(port, port + 15):
        try:
            server = ThreadingHTTPServer((host, candidate_port), BoundHandler)
            chosen_port = candidate_port
            break
        except OSError:
            continue

    if server is None:
        engine.close()
        raise RuntimeError(f"Could not bind local Studio server near port {port}.")

    url = f"http://{host}:{chosen_port}"
    print(f"[STUDIO] ASCII Video Studio running at: {url}", flush=True)
    if engine.video_path is not None:
        print(
            f"[STUDIO] Loaded video: {engine.video_path.name} "
            f"({engine.src_width}x{engine.src_height} @ {engine.src_fps:.2f} fps, "
            f"{engine.total_frames} frames)",
            flush=True,
        )
    print("[STUDIO] Press Ctrl+C in this terminal to stop the server.", flush=True)

    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STUDIO] Shutting down...")
    finally:
        server.server_close()
        engine.close()
    return 0


def build_studio_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ascii_studio.py",
        description="Launch the interactive Browser Studio for live ASCII video playback & color tuning.",
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        help="Optional video file to open initially (defaults to first video in folder).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local bind address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local HTTP port (default: 8765).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser tab on startup.",
    )
    return parser


def main() -> int:
    args = build_studio_arg_parser().parse_args()
    initial = Path(args.input) if args.input else None
    return launch_studio(
        input_video=initial,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    raise SystemExit(main())
