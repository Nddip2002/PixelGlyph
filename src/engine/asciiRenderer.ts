import {
  ASCII_RAMP,
  BLACK_U32,
  DEFAULT_CHAR_ASPECT,
  DEFAULT_TARGET_WIDTH_LANDSCAPE,
  DEFAULT_TARGET_WIDTH_PORTRAIT,
  GridGeometry,
  MAX_JITTER_LEVELS,
  RAMP_WEIGHT_EXPONENT,
  RenderParams,
  evenCeil,
  hexToRgb,
  normalizeHex,
  packRgba32,
} from './presets';

const MONO_FONT_STACK =
  'ui-monospace, "Cascadia Mono", Consolas, "SF Mono", Menlo, "DejaVu Sans Mono", "Liberation Mono", "Courier New", monospace';

interface CellMetrics {
  cellW: number;
  cellH: number;
  baselineY: number;
}

function measureFontCell(
  ctx: CanvasRenderingContext2D,
  fontSize: number,
  fontFamily: string,
  sampleChars: string
): CellMetrics {
  ctx.font = `${fontSize}px ${fontFamily}`;
  const mMetrics = ctx.measureText('M');
  const cellW = Math.max(2, Math.round(mMetrics.width));

  let maxAscent = 0;
  let maxDescent = 0;
  for (let i = 0; i < sampleChars.length; i++) {
    const ch = sampleChars[i];
    if (ch === ' ') continue;
    const tm = ctx.measureText(ch);
    if (tm.actualBoundingBoxAscent > 0 || tm.actualBoundingBoxDescent > 0) {
      if (tm.actualBoundingBoxAscent > maxAscent) maxAscent = tm.actualBoundingBoxAscent;
      if (tm.actualBoundingBoxDescent > maxDescent) maxDescent = tm.actualBoundingBoxDescent;
    }
  }

  if (maxAscent + maxDescent < 2) {
    maxAscent = Math.round(fontSize * 0.78);
    maxDescent = Math.round(fontSize * 0.22);
  }

  const inkH = Math.ceil(maxAscent + maxDescent);
  const targetH = Math.round(cellW / 0.52);
  const cellH = Math.max(inkH + 2, targetH, 4);
  const baselineY = Math.round((cellH - inkH) / 2 + maxAscent);

  return { cellW, cellH, baselineY };
}

/**
 * High-speed browser ASCII frame renderer backed by a pre-rasterized 32-bit
 * Uint32Array glyph atlas and fast typed-array Sobel/unsharp signal extraction.
 *
 * Runs 100% locally in the user's browser with zero server calls.
 */
export class AsciiFrameRenderer {
  public srcWidth: number;
  public srcHeight: number;
  public params: RenderParams;
  public fontFamily: string;
  public geometry!: GridGeometry;

  private measureCanvas: HTMLCanvasElement;
  private measureCtx: CanvasRenderingContext2D;

  private sampleCanvas: HTMLCanvasElement;
  private sampleCtx: CanvasRenderingContext2D;

  private charToIdx: Map<string, number> = new Map([[' ', 0]]);
  private rampStepIndices: number[] = [];
  private customColorTier: Map<string, number> = new Map();
  private numChars = 1;
  private wordCharGrid: Int32Array | null = null;

  private toneLut = new Uint8Array(256);
  private charLut = new Int32Array(256);

  private flatAtlas32 = new Uint32Array(0);
  private alphaAtlas = new Uint8Array(0);
  private baselineY = 12;

  // Reusable per-frame typed buffers to eliminate GC pauses during 60fps playback & MP4 encoding
  private frameImageData!: ImageData;
  private frameU32!: Uint32Array;

  private lumGrid!: Uint8Array;
  private noisyLumGrid!: Uint8Array;
  private cellRgbGrid!: Uint8Array;
  private fgRgbGrid!: Uint8Array;
  private charIdxGrid!: Int32Array;
  private colorIdxGrid!: Int32Array;
  private sparkMaskGrid!: Uint8Array;

  // Reusable 2x super-sampling buffers for edge sharpening
  private upGray = new Float32Array(0);
  private upTemp = new Float32Array(0);
  private upBlur = new Float32Array(0);
  private upEnhanced = new Float32Array(0);

  private rngState = 0x9e3779b9;

  constructor(
    srcWidth: number,
    srcHeight: number,
    params: RenderParams,
    customFontFamily?: string
  ) {
    this.srcWidth = Math.max(2, Math.round(srcWidth));
    this.srcHeight = Math.max(2, Math.round(srcHeight));
    this.params = structuredClone(params);
    this.fontFamily = customFontFamily ? `"${customFontFamily}", ${MONO_FONT_STACK}` : MONO_FONT_STACK;

    this.measureCanvas = document.createElement('canvas');
    this.measureCanvas.width = 128;
    this.measureCanvas.height = 128;
    const mCtx = this.measureCanvas.getContext('2d', { willReadFrequently: true });
    if (!mCtx) throw new Error('Unable to initialize 2D font rasterizer context.');
    this.measureCtx = mCtx;

    this.sampleCanvas = document.createElement('canvas');
    const sCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
    if (!sCtx) throw new Error('Unable to initialize 2D frame sampler context.');
    this.sampleCtx = sCtx;

    this.rebuildAll(this.srcWidth, this.srcHeight, this.params);
  }

  private nextRandU32(): number {
    let x = this.rngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x;
    return x >>> 0;
  }

  public setSourceDimensions(srcWidth: number, srcHeight: number): void {
    const w = Math.max(2, Math.round(srcWidth));
    const h = Math.max(2, Math.round(srcHeight));
    if (w === this.srcWidth && h === this.srcHeight) return;
    this.rebuildAll(w, h, this.params);
  }

  public updateParams(nextParams: RenderParams): void {
    const prev = this.params;
    const geomChanged =
      prev.cols !== nextParams.cols || prev.target_width !== nextParams.target_width;

    this.params = structuredClone(nextParams);

    if (geomChanged) {
      this.rebuildAll(this.srcWidth, this.srcHeight, this.params);
      return;
    }

    this.buildToneLut();
    this.rebuildCharacterResources();
  }

  private rebuildAll(srcWidth: number, srcHeight: number, params: RenderParams): void {
    this.srcWidth = srcWidth;
    this.srcHeight = srcHeight;
    this.params = structuredClone(params);

    this.resolveGeometry();
    this.allocateGridBuffers();
    this.buildToneLut();
    this.rebuildCharacterResources();
  }

  private resolveGeometry(): void {
    const cols = Math.max(20, Math.min(400, Math.round(this.params.cols)));
    const explicitWidth = this.params.target_width !== null;
    const desiredW =
      this.params.target_width !== null
        ? this.params.target_width
        : this.srcWidth >= this.srcHeight
          ? DEFAULT_TARGET_WIDTH_LANDSCAPE
          : DEFAULT_TARGET_WIDTH_PORTRAIT;

    const probe = measureFontCell(this.measureCtx, 20, this.fontFamily, ASCII_RAMP);
    const desiredCellW = desiredW / cols;
    const estSize = Math.max(6, Math.min(140, Math.round((20 * desiredCellW) / Math.max(1, probe.cellW))));
    const searchLo = Math.max(6, estSize - 5);
    const searchHi = Math.min(140, estSize + 5);

    let bestSize = estSize;
    let bestScore = Number.POSITIVE_INFINITY;
    let bestMetrics: CellMetrics = {
      cellW: 8,
      cellH: Math.round(8 / DEFAULT_CHAR_ASPECT),
      baselineY: 12,
    };

    for (let size = searchLo; size <= searchHi; size++) {
      const metrics = measureFontCell(this.measureCtx, size, this.fontFamily, ASCII_RAMP);
      const gridW = cols * metrics.cellW;
      if (explicitWidth && gridW > desiredW && size > searchLo) {
        break;
      }
      const diff = Math.abs(desiredW - gridW);
      if (diff < bestScore) {
        bestScore = diff;
        bestSize = size;
        bestMetrics = metrics;
      }
    }

    const { cellW, cellH, baselineY } = bestMetrics;
    this.baselineY = baselineY;

    const charAspect = cellW / cellH;
    const videoAspectInv = this.srcHeight / this.srcWidth;
    const rows = Math.max(1, Math.round(cols * videoAspectInv * charAspect));

    const gridW = cols * cellW;
    const gridH = rows * cellH;

    let canvasW: number;
    let canvasH: number;
    if (explicitWidth && desiredW >= gridW) {
      const targetH = Math.max(gridH, Math.round(desiredW * videoAspectInv));
      canvasW = evenCeil(desiredW);
      canvasH = evenCeil(targetH);
    } else {
      canvasW = evenCeil(gridW);
      canvasH = evenCeil(gridH);
    }

    const padX = Math.floor((canvasW - gridW) / 2);
    const padY = Math.floor((canvasH - gridH) / 2);

    this.geometry = {
      cols,
      rows,
      font_size: bestSize,
      cell_w: cellW,
      cell_h: cellH,
      grid_w: gridW,
      grid_h: gridH,
      canvas_w: canvasW,
      canvas_h: canvasH,
      pad_x: padX,
      pad_y: padY,
    };
  }

  private allocateGridBuffers(): void {
    const g = this.geometry;
    const totalCells = g.rows * g.cols;

    this.frameImageData = new ImageData(g.canvas_w, g.canvas_h);
    this.frameU32 = new Uint32Array(this.frameImageData.data.buffer);
    this.frameU32.fill(BLACK_U32);

    this.lumGrid = new Uint8Array(totalCells);
    this.noisyLumGrid = new Uint8Array(totalCells);
    this.cellRgbGrid = new Uint8Array(totalCells * 3);
    this.fgRgbGrid = new Uint8Array(totalCells * 3);
    this.charIdxGrid = new Int32Array(totalCells);
    this.colorIdxGrid = new Int32Array(totalCells);
    this.sparkMaskGrid = new Uint8Array(totalCells);
  }

  private buildToneLut(): void {
    const gamma = Math.max(0.1, this.params.gamma);
    const contrast = Math.max(0.1, this.params.contrast);
    const applyGamma = Math.abs(gamma - 1.0) > 1e-4;
    const applyContrast = Math.abs(contrast - 1.0) > 1e-4;

    for (let i = 0; i < 256; i++) {
      let x = i / 255.0;
      if (applyGamma) x = Math.pow(x, gamma);
      if (applyContrast) x = (x - 0.5) * contrast + 0.5;
      const clamped = Math.max(0, Math.min(255, Math.round(x * 255.0)));
      this.toneLut[i] = clamped;
    }
  }

  private buildCharLut(): void {
    this.charLut.fill(0);
    const steps = this.rampStepIndices;
    if (steps.length === 0) return;

    const blackT = Math.max(0, Math.min(254, this.params.black_threshold));
    const stepCount = steps.length;
    const span = Math.max(1.0, 255 - blackT);

    for (let b = blackT; b < 256; b++) {
      const norm = (b - blackT) / span;
      const weighted = Math.pow(norm, RAMP_WEIGHT_EXPONENT);
      const stepPos = Math.min(stepCount - 1, Math.floor(weighted * stepCount));
      this.charLut[b] = steps[stepPos];
    }
  }

  public rebuildCharacterResources(): void {
    const cfg = this.params;
    const g = this.geometry;

    const vocab: string[] = [' '];
    const charToIdx = new Map<string, number>([[' ', 0]]);

    const registerChar = (ch: string): number => {
      if (ch === '\r' || ch === '\n' || ch === '\t') return 0;
      const existing = charToIdx.get(ch);
      if (existing !== undefined) return existing;
      const idx = vocab.length;
      vocab.push(ch);
      charToIdx.set(ch, idx);
      return idx;
    };

    const rawChars = cfg.custom_chars.replace(/\r/g, '').replace(/[\n\t]/g, ' ');
    if (cfg.char_mode === 'word') {
      const pattern = rawChars.trim().length > 0 ? rawChars : 'ASCII ';
      const chars = Array.from(pattern);
      const patternIndices = chars.map((ch) => registerChar(ch));
      const totalCells = g.rows * g.cols;
      const wordGrid = new Int32Array(totalCells);
      for (let i = 0; i < totalCells; i++) {
        wordGrid[i] = patternIndices[i % patternIndices.length];
      }
      this.wordCharGrid = wordGrid;
      const nonSpace = patternIndices.filter((id) => id !== 0);
      this.rampStepIndices = nonSpace.length > 0 ? nonSpace : [registerChar('#')];
    } else {
      this.wordCharGrid = null;
      let body = rawChars.startsWith(' ') ? rawChars.slice(1) : rawChars;
      if (!body || !body.trim()) {
        body = ASCII_RAMP.slice(1);
      }
      this.rampStepIndices = Array.from(body).map((ch) => registerChar(ch));
    }

    const customTierMap = new Map<string, number>();
    const extraColorsRgb: [number, number, number][] = [];
    for (const ov of cfg.overlays) {
      if (!ov.enabled || !ov.text) continue;
      for (const ch of Array.from(ov.text)) {
        registerChar(ch);
      }
      if (ov.color_source === 'custom') {
        const normHex = normalizeHex(ov.custom_hex);
        if (!customTierMap.has(normHex)) {
          customTierMap.set(normHex, 4 + extraColorsRgb.length);
          extraColorsRgb.push(hexToRgb(normHex));
        }
      }
    }

    this.charToIdx = charToIdx;
    this.customColorTier = customTierMap;
    this.numChars = vocab.length;

    const colorsRgb: [number, number, number][] = [
      [0, 0, 0],
      hexToRgb(cfg.shadow_hex),
      hexToRgb(cfg.primary_hex),
      hexToRgb(cfg.accent_hex),
      ...extraColorsRgb,
    ];
    const numTiers = colorsRgb.length;
    const cellArea = g.cell_w * g.cell_h;

    const alphaAtlas = new Uint8Array(this.numChars * cellArea);
    const flatAtlas32 = new Uint32Array(numTiers * this.numChars * cellArea);
    flatAtlas32.fill(BLACK_U32);

    this.measureCanvas.width = Math.max(64, g.cell_w * 2);
    this.measureCanvas.height = Math.max(64, g.cell_h * 2);
    const ctx = this.measureCtx;
    ctx.font = `${g.font_size}px ${this.fontFamily}`;
    ctx.textBaseline = 'alphabetic';

    for (let charIdx = 1; charIdx < this.numChars; charIdx++) {
      const ch = vocab[charIdx];
      if (ch === ' ') continue;

      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, g.cell_w, g.cell_h);
      ctx.fillStyle = '#FFFFFF';

      const chAdv = ctx.measureText(ch).width;
      const chX = Math.round((g.cell_w - chAdv) / 2);
      ctx.fillText(ch, chX, this.baselineY);

      const img = ctx.getImageData(0, 0, g.cell_w, g.cell_h).data;
      const alphaBase = charIdx * cellArea;

      for (let p = 0; p < cellArea; p++) {
        // Green channel holds crisp anti-aliased grayscale glyph coverage
        const a = img[p * 4 + 1];
        alphaAtlas[alphaBase + p] = a;
        if (a === 0) continue;

        for (let tier = 1; tier < numTiers; tier++) {
          const [cr, cg, cb] = colorsRgb[tier];
          const r = Math.round((cr * a) / 255);
          const gr = Math.round((cg * a) / 255);
          const bl = Math.round((cb * a) / 255);
          const tileOffset = (tier * this.numChars + charIdx) * cellArea + p;
          flatAtlas32[tileOffset] = packRgba32(r, gr, bl);
        }
      }
    }

    this.alphaAtlas = alphaAtlas;
    this.flatAtlas32 = flatAtlas32;
    this.buildCharLut();
  }

  private extractGridSignals(source: CanvasImageSource, needColor: boolean): void {
    const g = this.geometry;
    const cols = g.cols;
    const rows = g.rows;
    const edgeBoost = this.params.edge_boost;

    if (edgeBoost > 1e-4) {
      const upW = cols * 2;
      const upH = rows * 2;
      if (this.sampleCanvas.width !== upW || this.sampleCanvas.height !== upH) {
        this.sampleCanvas.width = upW;
        this.sampleCanvas.height = upH;
      }

      this.sampleCtx.drawImage(source, 0, 0, upW, upH);
      const rgba = this.sampleCtx.getImageData(0, 0, upW, upH).data;
      const upArea = upW * upH;

      if (this.upGray.length !== upArea) {
        this.upGray = new Float32Array(upArea);
        this.upTemp = new Float32Array(upArea);
        this.upBlur = new Float32Array(upArea);
        this.upEnhanced = new Float32Array(upArea);
      }

      const gray = this.upGray;
      for (let i = 0, p = 0; i < upArea; i++, p += 4) {
        gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
      }

      // Separable [1, 2, 1] / 4 Gaussian blur approximation (~sigma 0.85)
      const temp = this.upTemp;
      const blur = this.upBlur;
      for (let y = 0; y < upH; y++) {
        const rowOff = y * upW;
        temp[rowOff] = (gray[rowOff] * 3 + gray[rowOff + 1]) * 0.25;
        for (let x = 1; x < upW - 1; x++) {
          temp[rowOff + x] =
            (gray[rowOff + x - 1] + gray[rowOff + x] * 2 + gray[rowOff + x + 1]) * 0.25;
        }
        temp[rowOff + upW - 1] =
          (gray[rowOff + upW - 2] + gray[rowOff + upW - 1] * 3) * 0.25;
      }
      for (let x = 0; x < upW; x++) {
        blur[x] = (temp[x] * 3 + temp[upW + x]) * 0.25;
        for (let y = 1; y < upH - 1; y++) {
          blur[y * upW + x] =
            (temp[(y - 1) * upW + x] + temp[y * upW + x] * 2 + temp[(y + 1) * upW + x]) * 0.25;
        }
        blur[(upH - 1) * upW + x] =
          (temp[(upH - 2) * upW + x] + temp[(upH - 1) * upW + x] * 3) * 0.25;
      }

      // Unsharp mask + 3x3 Sobel silhouette gradient boost
      const enhanced = this.upEnhanced;
      const sharpGain = 0.65 * edgeBoost;
      const gradGain = 0.28 * edgeBoost;

      for (let y = 0; y < upH; y++) {
        const ym = y > 0 ? y - 1 : 0;
        const yp = y < upH - 1 ? y + 1 : upH - 1;
        for (let x = 0; x < upW; x++) {
          const xm = x > 0 ? x - 1 : 0;
          const xp = x < upW - 1 ? x + 1 : upW - 1;
          const idx = y * upW + x;

          const p00 = gray[ym * upW + xm];
          const p01 = gray[ym * upW + x];
          const p02 = gray[ym * upW + xp];
          const p10 = gray[y * upW + xm];
          const p12 = gray[y * upW + xp];
          const p20 = gray[yp * upW + xm];
          const p21 = gray[yp * upW + x];
          const p22 = gray[yp * upW + xp];

          const gx = Math.abs(p02 + 2 * p12 + p22 - (p00 + 2 * p10 + p20));
          const gy = Math.abs(p20 + 2 * p21 + p22 - (p00 + 2 * p01 + p02));
          const grad = 0.5 * Math.min(255, gx) + 0.5 * Math.min(255, gy);

          const sharp = gray[idx] * (1.0 + sharpGain) - blur[idx] * sharpGain;
          const val = sharp + grad * gradGain;
          enhanced[idx] = val < 0 ? 0 : val > 255 ? 255 : val;
        }
      }

      // 2x2 INTER_AREA box downsample into (rows, cols)
      for (let r = 0; r < rows; r++) {
        const y0 = r * 2;
        const y1 = y0 + 1;
        for (let c = 0; c < cols; c++) {
          const x0 = c * 2;
          const x1 = x0 + 1;
          const cellIdx = r * cols + c;

          const avgLum = Math.round(
            (enhanced[y0 * upW + x0] +
              enhanced[y0 * upW + x1] +
              enhanced[y1 * upW + x0] +
              enhanced[y1 * upW + x1]) *
              0.25
          );
          this.lumGrid[cellIdx] = this.toneLut[avgLum];

          if (needColor) {
            const i00 = (y0 * upW + x0) * 4;
            const i01 = (y0 * upW + x1) * 4;
            const i10 = (y1 * upW + x0) * 4;
            const i11 = (y1 * upW + x1) * 4;
            const rgbOff = cellIdx * 3;
            this.cellRgbGrid[rgbOff] =
              (rgba[i00] + rgba[i01] + rgba[i10] + rgba[i11] + 2) >> 2;
            this.cellRgbGrid[rgbOff + 1] =
              (rgba[i00 + 1] + rgba[i01 + 1] + rgba[i10 + 1] + rgba[i11 + 1] + 2) >> 2;
            this.cellRgbGrid[rgbOff + 2] =
              (rgba[i00 + 2] + rgba[i01 + 2] + rgba[i10 + 2] + rgba[i11 + 2] + 2) >> 2;
          }
        }
      }
    } else {
      if (this.sampleCanvas.width !== cols || this.sampleCanvas.height !== rows) {
        this.sampleCanvas.width = cols;
        this.sampleCanvas.height = rows;
      }
      this.sampleCtx.drawImage(source, 0, 0, cols, rows);
      const rgba = this.sampleCtx.getImageData(0, 0, cols, rows).data;
      const totalCells = rows * cols;

      for (let i = 0, p = 0; i < totalCells; i++, p += 4) {
        const r = rgba[p];
        const gr = rgba[p + 1];
        const b = rgba[p + 2];
        const lum = (77 * r + 150 * gr + 29 * b) >> 8;
        this.lumGrid[i] = this.toneLut[lum];
        if (needColor) {
          const rgbOff = i * 3;
          this.cellRgbGrid[rgbOff] = r;
          this.cellRgbGrid[rgbOff + 1] = gr;
          this.cellRgbGrid[rgbOff + 2] = b;
        }
      }
    }
  }

  private enhanceCellColors(totalCells: number, blackThreshold: number): void {
    const sat = this.params.saturation;
    const isWordMode = this.params.char_mode === 'word';

    for (let i = 0; i < totalCells; i++) {
      const lum = this.lumGrid[i];
      const rgbOff = i * 3;
      if (lum < blackThreshold) {
        this.fgRgbGrid[rgbOff] = 0;
        this.fgRgbGrid[rgbOff + 1] = 0;
        this.fgRgbGrid[rgbOff + 2] = 0;
        continue;
      }

      const r = this.cellRgbGrid[rgbOff];
      const g = this.cellRgbGrid[rgbOff + 1];
      const b = this.cellRgbGrid[rgbOff + 2];

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const delta = maxC - minC;

      let h = 0;
      if (delta > 0) {
        if (maxC === r) {
          h = ((g - b) / delta) % 6;
          if (h < 0) h += 6;
        } else if (maxC === g) {
          h = (b - r) / delta + 2;
        } else {
          h = (r - g) / delta + 4;
        }
      }

      let s = maxC === 0 ? 0 : delta / maxC;
      s = Math.max(0, Math.min(1, s * sat));

      const vToned = this.toneLut[maxC];
      const noisy = this.noisyLumGrid[i];
      const vLifted = isWordMode
        ? Math.min(255, (noisy * 290) >> 8)
        : Math.max(vToned, noisy);
      const vFinal = Math.max(32, vLifted) / 255.0;

      const c = vFinal * s;
      const x = c * (1 - Math.abs((h % 2) - 1));
      const m = vFinal - c;

      let rf = 0;
      let gf = 0;
      let bf = 0;
      if (h < 1) {
        rf = c;
        gf = x;
      } else if (h < 2) {
        rf = x;
        gf = c;
      } else if (h < 3) {
        gf = c;
        bf = x;
      } else if (h < 4) {
        gf = x;
        bf = c;
      } else if (h < 5) {
        rf = x;
        bf = c;
      } else {
        rf = c;
        bf = x;
      }

      this.fgRgbGrid[rgbOff] = Math.round((rf + m) * 255);
      this.fgRgbGrid[rgbOff + 1] = Math.round((gf + m) * 255);
      this.fgRgbGrid[rgbOff + 2] = Math.round((bf + m) * 255);
    }
  }

  private stampOverlays(useVideoColor: boolean): void {
    const cfg = this.params;
    if (!cfg.overlays || cfg.overlays.length === 0) return;

    const g = this.geometry;
    const rows = g.rows;
    const cols = g.cols;
    const shadowRgb = hexToRgb(cfg.shadow_hex);
    const primaryRgb = hexToRgb(cfg.primary_hex);
    const accentRgb = hexToRgb(cfg.accent_hex);

    for (const ov of cfg.overlays) {
      if (!ov.enabled || !ov.text) continue;
      const lines = ov.text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
      const blockH = lines.length;
      if (blockH === 0) continue;

      const anchorR = Math.round(ov.y_norm * (rows - 1) - (blockH - 1) / 2.0);
      const startR = blockH <= rows ? Math.max(0, Math.min(rows - blockH, anchorR)) : anchorR;

      let customTier = 3;
      let customRgb = accentRgb;
      if (ov.color_source === 'custom') {
        const normH = normalizeHex(ov.custom_hex);
        customTier = this.customColorTier.get(normH) ?? 3;
        customRgb = hexToRgb(normH);
      }

      for (let li = 0; li < lines.length; li++) {
        const r = startR + li;
        const lineChars = Array.from(lines[li]);
        if (r < 0 || r >= rows || lineChars.length === 0) continue;

        const lineLen = lineChars.length;
        let startC: number;
        if (ov.align === 'left') {
          startC = Math.round(ov.x_norm * (cols - 1));
        } else if (ov.align === 'right') {
          startC = Math.round(ov.x_norm * (cols - 1) - (lineLen - 1));
        } else {
          startC = Math.round(ov.x_norm * (cols - 1) - (lineLen - 1) / 2.0);
        }

        if (lineLen <= cols) {
          startC = Math.max(0, Math.min(cols - lineLen, startC));
        }

        if (ov.bg_box) {
          const boxC0 = Math.max(0, startC - 1);
          const boxC1 = Math.min(cols, startC + lineLen + 1);
          for (let bc = boxC0; bc < boxC1; bc++) {
            const idx = r * cols + bc;
            this.charIdxGrid[idx] = 0;
            if (!useVideoColor) {
              this.colorIdxGrid[idx] = 0;
            } else {
              const off = idx * 3;
              this.fgRgbGrid[off] = 0;
              this.fgRgbGrid[off + 1] = 0;
              this.fgRgbGrid[off + 2] = 0;
            }
          }
        }

        for (let ci = 0; ci < lineLen; ci++) {
          const c = startC + ci;
          if (c < 0 || c >= cols) continue;
          const ch = lineChars[ci];
          const idx = r * cols + c;
          if (ch === ' ') {
            if (ov.bg_box) this.charIdxGrid[idx] = 0;
            continue;
          }

          const glyphId = this.charToIdx.get(ch) ?? 0;
          if (glyphId === 0) continue;
          this.charIdxGrid[idx] = glyphId;

          const src = ov.color_source;
          if (!useVideoColor) {
            if (src === 'accent') this.colorIdxGrid[idx] = 3;
            else if (src === 'primary') this.colorIdxGrid[idx] = 2;
            else if (src === 'shadow') this.colorIdxGrid[idx] = 1;
            else if (src === 'custom') this.colorIdxGrid[idx] = customTier;
            else if (src === 'video' && this.colorIdxGrid[idx] === 0) this.colorIdxGrid[idx] = 1;
          } else {
            const off = idx * 3;
            if (src === 'accent') {
              this.fgRgbGrid[off] = accentRgb[0];
              this.fgRgbGrid[off + 1] = accentRgb[1];
              this.fgRgbGrid[off + 2] = accentRgb[2];
            } else if (src === 'primary') {
              this.fgRgbGrid[off] = primaryRgb[0];
              this.fgRgbGrid[off + 1] = primaryRgb[1];
              this.fgRgbGrid[off + 2] = primaryRgb[2];
            } else if (src === 'shadow') {
              this.fgRgbGrid[off] = shadowRgb[0];
              this.fgRgbGrid[off + 1] = shadowRgb[1];
              this.fgRgbGrid[off + 2] = shadowRgb[2];
            } else if (src === 'custom') {
              this.fgRgbGrid[off] = customRgb[0];
              this.fgRgbGrid[off + 1] = customRgb[1];
              this.fgRgbGrid[off + 2] = customRgb[2];
            } else if (src === 'video') {
              const m = Math.max(
                this.fgRgbGrid[off],
                this.fgRgbGrid[off + 1],
                this.fgRgbGrid[off + 2]
              );
              if (m < 24) {
                this.fgRgbGrid[off] = shadowRgb[0];
                this.fgRgbGrid[off + 1] = shadowRgb[1];
                this.fgRgbGrid[off + 2] = shadowRgb[2];
              }
            }
          }
        }
      }
    }
  }

  public renderToCanvas(
    source: CanvasImageSource,
    targetCanvas: HTMLCanvasElement,
    compareOriginal = false
  ): number {
    const t0 = performance.now();
    const g = this.geometry;

    if (targetCanvas.width !== g.canvas_w || targetCanvas.height !== g.canvas_h) {
      targetCanvas.width = g.canvas_w;
      targetCanvas.height = g.canvas_h;
      targetCanvas.style.aspectRatio = `${g.canvas_w} / ${g.canvas_h}`;
    }
    const targetCtx = targetCanvas.getContext('2d', { alpha: false });
    if (!targetCtx) return 0;

    if (compareOriginal) {
      targetCtx.fillStyle = '#000000';
      targetCtx.fillRect(0, 0, g.canvas_w, g.canvas_h);
      const scale = Math.min(g.canvas_w / this.srcWidth, g.canvas_h / this.srcHeight);
      const dw = Math.round(this.srcWidth * scale);
      const dh = Math.round(this.srcHeight * scale);
      const dx = Math.floor((g.canvas_w - dw) / 2);
      const dy = Math.floor((g.canvas_h - dh) / 2);
      targetCtx.drawImage(source, dx, dy, dw, dh);
      return performance.now() - t0;
    }

    const cfg = this.params;
    const useVideoColor = cfg.color_mode === 'full' || cfg.color_mode === 'hybrid';
    this.extractGridSignals(source, useVideoColor);

    const rows = g.rows;
    const cols = g.cols;
    const totalCells = rows * cols;
    const blackT = cfg.black_threshold;
    const primaryT = cfg.primary_threshold;
    const accentT = cfg.accent_threshold;

    const jitterAmp = Math.round(cfg.noise * MAX_JITTER_LEVELS);
    const jitterSpan = jitterAmp * 2 + 1;
    const sparkRate = cfg.spark_rate;
    const sparkThreshU32 = sparkRate > 0 ? Math.floor(sparkRate * 0xffffffff) : 0;
    const midtoneSparkFloor = Math.max(blackT, (blackT + primaryT) >> 1);
    const isWordMode = cfg.char_mode === 'word' && this.wordCharGrid !== null;
    const minSparkGlyph =
      !isWordMode && this.rampStepIndices.length >= 4
        ? this.rampStepIndices[Math.min(this.rampStepIndices.length - 1, 3)]
        : 0;

    for (let i = 0; i < totalCells; i++) {
      const lum = this.lumGrid[i];
      if (lum < blackT) {
        this.noisyLumGrid[i] = 0;
        this.charIdxGrid[i] = 0;
        this.sparkMaskGrid[i] = 0;
        continue;
      }

      let noisy = lum;
      if (jitterAmp > 0) {
        const j = (this.nextRandU32() % jitterSpan) - jitterAmp;
        noisy = lum + j;
        if (noisy < blackT) noisy = blackT;
        else if (noisy > 255) noisy = 255;
      }
      this.noisyLumGrid[i] = noisy;

      let cIdx = isWordMode ? this.wordCharGrid![i] : this.charLut[noisy];
      let isSpark = 0;
      if (sparkThreshU32 > 0 && noisy >= midtoneSparkFloor && noisy < accentT) {
        if (this.nextRandU32() < sparkThreshU32) {
          isSpark = 1;
          if (minSparkGlyph > 0 && cIdx < minSparkGlyph) {
            cIdx = minSparkGlyph;
          }
        }
      }
      this.charIdxGrid[i] = cIdx;
      this.sparkMaskGrid[i] = isSpark;
    }

    const cellW = g.cell_w;
    const cellH = g.cell_h;
    const cellArea = cellW * cellH;
    const canvasW = g.canvas_w;
    const padX = g.pad_x;
    const padY = g.pad_y;
    const dst32 = this.frameU32;

    if (!useVideoColor) {
      for (let i = 0; i < totalCells; i++) {
        const noisy = this.noisyLumGrid[i];
        if (noisy < blackT) {
          this.colorIdxGrid[i] = 0;
        } else if (this.sparkMaskGrid[i] || noisy >= accentT) {
          this.colorIdxGrid[i] = 3;
        } else if (noisy >= primaryT) {
          this.colorIdxGrid[i] = 2;
        } else {
          this.colorIdxGrid[i] = 1;
        }
      }

      if (cfg.overlays.length > 0) {
        this.stampOverlays(false);
      }

      const atlas32 = this.flatAtlas32;
      const numChars = this.numChars;

      for (let r = 0; r < rows; r++) {
        const baseY = padY + r * cellH;
        const rowCellOff = r * cols;
        for (let c = 0; c < cols; c++) {
          const cellIdx = rowCellOff + c;
          const charId = this.charIdxGrid[cellIdx];
          const baseX = padX + c * cellW;

          if (charId === 0) {
            for (let py = 0; py < cellH; py++) {
              const dstRow = (baseY + py) * canvasW + baseX;
              for (let px = 0; px < cellW; px++) {
                dst32[dstRow + px] = BLACK_U32;
              }
            }
            continue;
          }

          const tier = this.colorIdxGrid[cellIdx];
          const tileBase = (tier * numChars + charId) * cellArea;
          for (let py = 0; py < cellH; py++) {
            const dstRow = (baseY + py) * canvasW + baseX;
            const srcRow = tileBase + py * cellW;
            for (let px = 0; px < cellW; px++) {
              dst32[dstRow + px] = atlas32[srcRow + px];
            }
          }
        }
      }
    } else {
      this.enhanceCellColors(totalCells, blackT);
      const [accR, accG, accB] = hexToRgb(cfg.accent_hex);
      const isHybrid = cfg.color_mode === 'hybrid';

      for (let i = 0; i < totalCells; i++) {
        const isSpark = this.sparkMaskGrid[i] === 1;
        const off = i * 3;
        if (isHybrid) {
          if (this.noisyLumGrid[i] >= accentT || isSpark) {
            this.fgRgbGrid[off] = accR;
            this.fgRgbGrid[off + 1] = accG;
            this.fgRgbGrid[off + 2] = accB;
          }
        } else if (isSpark) {
          this.fgRgbGrid[off] = Math.min(255, this.fgRgbGrid[off] + 55);
          this.fgRgbGrid[off + 1] = Math.min(255, this.fgRgbGrid[off + 1] + 55);
          this.fgRgbGrid[off + 2] = Math.min(255, this.fgRgbGrid[off + 2] + 55);
        }
      }

      if (cfg.overlays.length > 0) {
        this.stampOverlays(true);
      }

      const alphaAtlas = this.alphaAtlas;
      for (let r = 0; r < rows; r++) {
        const baseY = padY + r * cellH;
        const rowCellOff = r * cols;
        for (let c = 0; c < cols; c++) {
          const cellIdx = rowCellOff + c;
          const charId = this.charIdxGrid[cellIdx];
          const baseX = padX + c * cellW;

          if (charId === 0) {
            for (let py = 0; py < cellH; py++) {
              const dstRow = (baseY + py) * canvasW + baseX;
              for (let px = 0; px < cellW; px++) {
                dst32[dstRow + px] = BLACK_U32;
              }
            }
            continue;
          }

          const rgbOff = cellIdx * 3;
          const cr = this.fgRgbGrid[rgbOff];
          const cg = this.fgRgbGrid[rgbOff + 1];
          const cb = this.fgRgbGrid[rgbOff + 2];
          const fullColor32 = packRgba32(cr, cg, cb);
          const glyphBase = charId * cellArea;

          for (let py = 0; py < cellH; py++) {
            const dstRow = (baseY + py) * canvasW + baseX;
            const srcRow = glyphBase + py * cellW;
            for (let px = 0; px < cellW; px++) {
              const a = alphaAtlas[srcRow + px];
              if (a === 0) {
                dst32[dstRow + px] = BLACK_U32;
              } else if (a === 255) {
                dst32[dstRow + px] = fullColor32;
              } else {
                dst32[dstRow + px] = packRgba32(
                  (cr * a) >> 8,
                  (cg * a) >> 8,
                  (cb * a) >> 8
                );
              }
            }
          }
        }
      }
    }

    targetCtx.putImageData(this.frameImageData, 0, 0);
    return performance.now() - t0;
  }
}
