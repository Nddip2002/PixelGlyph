export const BACKGROUND_HEX = '#000000';
export const ASCII_RAMP = ' .:-=+*xX08#%@$';

export const DEFAULT_COLS = 160;
export const DEFAULT_CHAR_ASPECT = 0.5;
export const DEFAULT_TARGET_WIDTH_LANDSCAPE = 1920;
export const DEFAULT_TARGET_WIDTH_PORTRAIT = 1080;

export const DEFAULT_BLACK_THRESHOLD = 12;
export const DEFAULT_PRIMARY_THRESHOLD = 88;
export const DEFAULT_ACCENT_THRESHOLD = 212;

export const DEFAULT_NOISE = 0.75;
export const MAX_JITTER_LEVELS = 16;
export const DEFAULT_SPARK_RATE = 0.015;

export const DEFAULT_CONTRAST = 1.15;
export const DEFAULT_GAMMA = 0.95;
export const DEFAULT_EDGE_BOOST = 0.30;
export const RAMP_WEIGHT_EXPONENT = 0.92;

export const DEFAULT_SATURATION = 1.30;

export type ColorMode = 'palette' | 'full' | 'hybrid';
export type CharMode = 'ramp' | 'word';
export type OverlayAlign = 'left' | 'center' | 'right';
export type OverlayColorSource = 'accent' | 'primary' | 'shadow' | 'custom' | 'video';

export interface Palette {
  name: string;
  shadow_hex: string;
  primary_hex: string;
  accent_hex: string;
}

export const PALETTE_PRESETS: Record<string, Palette> = {
  'cyber-lime': {
    name: 'cyber-lime',
    shadow_hex: '#5A5A5A',
    primary_hex: '#EBEBEB',
    accent_hex: '#39FF14',
  },
  'crimson-noir': {
    name: 'crimson-noir',
    shadow_hex: '#5A5A5A',
    primary_hex: '#EBEBEB',
    accent_hex: '#FF3B5C',
  },
  'ice-cyan': {
    name: 'ice-cyan',
    shadow_hex: '#4B5563',
    primary_hex: '#F0F6FC',
    accent_hex: '#00F0FF',
  },
  'amber-crt': {
    name: 'amber-crt',
    shadow_hex: '#5C5346',
    primary_hex: '#F2EAD3',
    accent_hex: '#FFB000',
  },
  'violet-pulse': {
    name: 'violet-pulse',
    shadow_hex: '#564D65',
    primary_hex: '#EFEBF7',
    accent_hex: '#C77DFF',
  },
};

export const DEFAULT_PALETTE_NAME = 'cyber-lime';

export const CHAR_PRESETS: Record<string, { mode: CharMode; chars: string }> = {
  'sharp-default': { mode: 'ramp', chars: ASCII_RAMP },
  'binary-01': { mode: 'ramp', chars: ' .01' },
  'blocks': { mode: 'ramp', chars: ' ░▒▓█' },
  'minimal-dots': { mode: 'ramp', chars: ' .:oO0@' },
  'slash-glitch': { mode: 'ramp', chars: ' ./|\\xX#' },
  'matrix-stream': { mode: 'word', chars: '01101001 ' },
};

export interface TextOverlay {
  text: string;
  x_norm: number;
  y_norm: number;
  align: OverlayAlign;
  color_source: OverlayColorSource;
  custom_hex: string;
  bg_box: boolean;
  enabled: boolean;
}

export interface RenderParams {
  cols: number;
  target_width: number | null;
  palette_name: string;
  shadow_hex: string;
  primary_hex: string;
  accent_hex: string;
  black_threshold: number;
  primary_threshold: number;
  accent_threshold: number;
  noise: number;
  spark_rate: number;
  contrast: number;
  gamma: number;
  edge_boost: number;
  color_mode: ColorMode;
  saturation: number;
  char_mode: CharMode;
  custom_chars: string;
  overlays: TextOverlay[];
}

export interface GridGeometry {
  cols: number;
  rows: number;
  font_size: number;
  cell_w: number;
  cell_h: number;
  grid_w: number;
  grid_h: number;
  canvas_w: number;
  canvas_h: number;
  pad_x: number;
  pad_y: number;
}

export function createDefaultParams(): RenderParams {
  const pal = PALETTE_PRESETS[DEFAULT_PALETTE_NAME];
  return {
    cols: DEFAULT_COLS,
    target_width: null,
    palette_name: pal.name,
    shadow_hex: pal.shadow_hex,
    primary_hex: pal.primary_hex,
    accent_hex: pal.accent_hex,
    black_threshold: DEFAULT_BLACK_THRESHOLD,
    primary_threshold: DEFAULT_PRIMARY_THRESHOLD,
    accent_threshold: DEFAULT_ACCENT_THRESHOLD,
    noise: DEFAULT_NOISE,
    spark_rate: DEFAULT_SPARK_RATE,
    contrast: DEFAULT_CONTRAST,
    gamma: DEFAULT_GAMMA,
    edge_boost: DEFAULT_EDGE_BOOST,
    color_mode: 'palette',
    saturation: DEFAULT_SATURATION,
    char_mode: 'ramp',
    custom_chars: ASCII_RAMP,
    overlays: [],
  };
}

export function normalizeHex(hexStr: string, fallback = '#FFFFFF'): string {
  const cleaned = hexStr.trim().replace(/^#/, '');
  let expanded = cleaned;
  if (cleaned.length === 3) {
    expanded = cleaned
      .split('')
      .map((c) => c + c)
      .join('');
  }
  if (!/^[0-9A-Fa-f]{6}$/.test(expanded)) {
    return fallback;
  }
  return `#${expanded.toUpperCase()}`;
}

export function hexToRgb(hexStr: string): [number, number, number] {
  const norm = normalizeHex(hexStr);
  const r = parseInt(norm.slice(1, 3), 16);
  const g = parseInt(norm.slice(3, 5), 16);
  const b = parseInt(norm.slice(5, 7), 16);
  return [r, g, b];
}

export function evenCeil(value: number): number {
  const v = Math.max(2, Math.round(value));
  return v + (v & 1);
}

const IS_LITTLE_ENDIAN = (() => {
  const u32 = new Uint32Array([0x11223344]);
  const u8 = new Uint8Array(u32.buffer);
  return u8[0] === 0x44;
})();

export function packRgba32(r: number, g: number, b: number): number {
  if (IS_LITTLE_ENDIAN) {
    return ((255 << 24) | ((b & 0xff) << 16) | ((g & 0xff) << 8) | (r & 0xff)) >>> 0;
  }
  return (((r & 0xff) << 24) | ((g & 0xff) << 16) | ((b & 0xff) << 8) | 255) >>> 0;
}

export const BLACK_U32 = packRgba32(0, 0, 0);
