import { ProceduralDemoSource } from './demoSource';

export type MediaKind = 'demo' | 'video' | 'image' | 'webcam';

export interface MediaItem {
  id: string;
  name: string;
  kind: MediaKind;
  width: number;
  height: number;
  durationSec: number;
  fps: number;
  file?: File;
  objectUrl?: string;
  videoEl?: HTMLVideoElement;
  imageEl?: HTMLImageElement;
  stream?: MediaStream;
}

const IMAGE_MIME_PREFIX = 'image/';
const VIDEO_MIME_PREFIX = 'video/';
const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp|avif|svg)$/i;
const VIDEO_EXT_RE = /\.(mp4|webm|mov|m4v|ogv|mkv|avi)$/i;

export function classifyFileKind(file: File): 'video' | 'image' | null {
  if (file.type.startsWith(VIDEO_MIME_PREFIX) || VIDEO_EXT_RE.test(file.name)) {
    return 'video';
  }
  if (file.type.startsWith(IMAGE_MIME_PREFIX) || IMAGE_EXT_RE.test(file.name)) {
    return 'image';
  }
  return null;
}

export function stemOfFilename(filename: string): string {
  const lastDot = filename.lastIndexOf('.');
  return lastDot > 0 ? filename.slice(0, lastDot) : filename;
}

export class LocalMediaDeck {
  public readonly demo = new ProceduralDemoSource();
  public items: MediaItem[] = [];
  public activeId = 'builtin-demo';
  private nextId = 1;

  constructor() {
    this.items.push({
      id: 'builtin-demo',
      name: 'Cyber-Noir Demo (Built-in)',
      kind: 'demo',
      width: this.demo.width,
      height: this.demo.height,
      durationSec: this.demo.durationSec,
      fps: this.demo.fps,
    });
  }

  public getActive(): MediaItem {
    return this.items.find((it) => it.id === this.activeId) ?? this.items[0];
  }

  public setActive(id: string): MediaItem {
    const prev = this.getActive();
    if (prev.videoEl && prev.kind === 'video') {
      prev.videoEl.pause();
    }
    const found = this.items.find((it) => it.id === id);
    if (found) {
      this.activeId = found.id;
      return found;
    }
    return this.getActive();
  }

  public async addFile(file: File, defaultFps = 30): Promise<MediaItem> {
    const kind = classifyFileKind(file);
    if (!kind) {
      throw new Error(
        `Unsupported file "${file.name}". Drop an MP4/WebM/MOV video or PNG/JPG/WebP image.`
      );
    }

    const objectUrl = URL.createObjectURL(file);
    const id = `local-${this.nextId++}`;

    if (kind === 'image') {
      try {
        const img = await this.loadImageElement(objectUrl);
        const item: MediaItem = {
          id,
          name: file.name,
          kind: 'image',
          width: Math.max(2, img.naturalWidth || img.width || 1280),
          height: Math.max(2, img.naturalHeight || img.height || 720),
          // 5s virtual loop allows live CRT shimmer preview & animated MP4 export for photos!
          durationSec: 5.0,
          fps: 24,
          file,
          objectUrl,
          imageEl: img,
        };
        this.items.push(item);
        this.setActive(item.id);
        return item;
      } catch (err) {
        URL.revokeObjectURL(objectUrl);
        throw err;
      }
    }

    try {
      const video = await this.loadVideoElement(objectUrl);
      const dur =
        Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 5.0;
      const item: MediaItem = {
        id,
        name: file.name,
        kind: 'video',
        width: Math.max(2, video.videoWidth || 1280),
        height: Math.max(2, video.videoHeight || 720),
        durationSec: dur,
        fps: defaultFps,
        file,
        objectUrl,
        videoEl: video,
      };
      this.items.push(item);
      this.setActive(item.id);
      return item;
    } catch (err) {
      URL.revokeObjectURL(objectUrl);
      throw err;
    }
  }

  public async startWebcam(): Promise<MediaItem> {
    const existing = this.items.find((it) => it.kind === 'webcam');
    if (existing) {
      this.setActive(existing.id);
      return existing;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Webcam access is not available in this browser context.');
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });

    const video = document.createElement('video');
    video.playsInline = true;
    video.muted = true;
    video.autoplay = true;
    video.srcObject = stream;

    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        video.play().then(() => resolve()).catch(() => resolve());
      };
      const onErr = () => {
        cleanup();
        reject(new Error('Failed to start local webcam video stream.'));
      };
      const cleanup = () => {
        video.removeEventListener('loadedmetadata', onLoaded);
        video.removeEventListener('error', onErr);
      };
      video.addEventListener('loadedmetadata', onLoaded);
      video.addEventListener('error', onErr);
    });

    const item: MediaItem = {
      id: `webcam-${this.nextId++}`,
      name: 'Live Webcam (Local)',
      kind: 'webcam',
      width: Math.max(2, video.videoWidth || 1280),
      height: Math.max(2, video.videoHeight || 720),
      durationSec: 5.0,
      fps: 30,
      videoEl: video,
      stream,
    };
    this.items.push(item);
    this.setActive(item.id);
    return item;
  }

  public stopWebcam(): void {
    const idx = this.items.findIndex((it) => it.kind === 'webcam');
    if (idx === -1) return;
    const item = this.items[idx];
    item.stream?.getTracks().forEach((t) => t.stop());
    if (item.videoEl) {
      item.videoEl.pause();
      item.videoEl.srcObject = null;
    }
    this.items.splice(idx, 1);
    if (this.activeId === item.id) {
      this.activeId = this.items[0].id;
    }
  }

  private loadImageElement(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Browser could not decode this image file.'));
      img.src = url;
    });
  }

  private loadVideoElement(url: string): Promise<HTMLVideoElement> {
    return new Promise((resolve, reject) => {
      const video = document.createElement('video');
      video.preload = 'auto';
      video.playsInline = true;
      video.muted = true;
      video.crossOrigin = 'anonymous';

      const cleanup = () => {
        video.removeEventListener('loadeddata', onReady);
        video.removeEventListener('error', onError);
      };

      const onReady = () => {
        cleanup();
        resolve(video);
      };

      const onError = () => {
        cleanup();
        reject(
          new Error(
            'Browser could not decode this video codec. Try an H.264/VP9 MP4 or WebM file.'
          )
        );
      };

      video.addEventListener('loadeddata', onReady, { once: true });
      video.addEventListener('error', onError, { once: true });
      video.src = url;
      video.load();
    });
  }
}
