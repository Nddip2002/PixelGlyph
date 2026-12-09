import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import { AsciiFrameRenderer } from './asciiRenderer';
import { ProceduralDemoSource } from './demoSource';
import { MediaItem } from './mediaDeck';

export interface ExportProgress {
  state: 'idle' | 'running' | 'done' | 'cancelled' | 'error';
  framesDone: number;
  totalFrames: number;
  fpsThroughput: number;
  elapsedSec: number;
  outputFilename: string;
  sizeMb: number;
  message: string;
}

const AVC_CANDIDATES = [
  'avc1.640033', // High Profile Level 5.1 (up to 4K)
  'avc1.64002a', // High Profile Level 4.2 (1080p60 & portrait 1080x1920)
  'avc1.640028', // High Profile Level 4.0 (1080p30)
  'avc1.4d0033', // Main Profile Level 5.1
  'avc1.4d002a', // Main Profile Level 4.2
  'avc1.4d0028', // Main Profile Level 4.0
  'avc1.420033', // Baseline Level 5.1
  'avc1.42002a', // Baseline Level 4.2
  'avc1.420028', // Baseline Level 4.0
];

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15_000);
}

export async function downloadCanvasPng(
  canvas: HTMLCanvasElement,
  filename: string
): Promise<void> {
  const safeName = filename.toLowerCase().endsWith('.png')
    ? filename
    : `${filename.replace(/\.[^.]+$/, '')}.png`;

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error('Failed to encode PNG snapshot.'));
    }, 'image/png');
  });

  triggerBlobDownload(blob, safeName);
}

async function seekVideoToTime(video: HTMLVideoElement, timeSec: number): Promise<void> {
  const clamped = Math.max(
    0,
    Math.min(Number.isFinite(video.duration) ? Math.max(0, video.duration - 0.001) : timeSec, timeSec)
  );
  if (Math.abs(video.currentTime - clamped) < 0.0005 && video.readyState >= 2) {
    return;
  }
  await new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      video.removeEventListener('seeked', finish);
      resolve();
    };
    const timer = window.setTimeout(finish, 1200);
    video.addEventListener('seeked', finish, { once: true });
    video.currentTime = clamped;
  });
}

async function findSupportedVideoConfig(
  width: number,
  height: number,
  fps: number,
  bitrate: number
): Promise<VideoEncoderConfig | null> {
  if (typeof VideoEncoder === 'undefined') return null;

  const accelerations: HardwareAcceleration[] = ['prefer-hardware', 'no-preference', 'prefer-software'];
  for (const hw of accelerations) {
    for (const codec of AVC_CANDIDATES) {
      const candidate: VideoEncoderConfig = {
        codec,
        width,
        height,
        bitrate,
        framerate: fps,
        hardwareAcceleration: hw,
      };
      try {
        const res = await VideoEncoder.isConfigSupported(candidate);
        if (res.supported && res.config) {
          return res.config;
        }
      } catch {
        // Try next profile/level
      }
    }
  }
  return null;
}

interface DecodedAudioTrack {
  buffer: AudioBuffer;
  muxCodec: 'aac' | 'opus';
  encoderConfig: AudioEncoderConfig;
}

async function prepareAudioTrack(file: File | undefined): Promise<DecodedAudioTrack | null> {
  if (!file || typeof AudioEncoder === 'undefined') return null;
  // Avoid huge RAM spikes decoding >180MB raw container audio into uncompressed float32 PCM
  if (file.size > 180 * 1024 * 1024) return null;

  let audioCtx: AudioContext | null = null;
  try {
    const rawBuf = await file.arrayBuffer();
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) return null;

    audioCtx = new AudioCtxCtor();
    const decoded = await audioCtx.decodeAudioData(rawBuf);
    if (decoded.length === 0 || decoded.numberOfChannels === 0) {
      return null;
    }

    const channels = Math.min(2, decoded.numberOfChannels);
    const sampleRate = decoded.sampleRate;

    const candidates: { muxCodec: 'aac' | 'opus'; codec: string; bitrate: number }[] = [
      { muxCodec: 'aac', codec: 'mp4a.40.2', bitrate: 160_000 },
      { muxCodec: 'opus', codec: 'opus', bitrate: 128_000 },
    ];

    for (const cand of candidates) {
      const cfg: AudioEncoderConfig = {
        codec: cand.codec,
        numberOfChannels: channels,
        sampleRate,
        bitrate: cand.bitrate,
      };
      try {
        const sup = await AudioEncoder.isConfigSupported(cfg);
        if (sup.supported) {
          return {
            buffer: decoded,
            muxCodec: cand.muxCodec,
            encoderConfig: cfg,
          };
        }
      } catch {
        // Try fallback audio codec
      }
    }
    return null;
  } catch {
    // Video has no audio stream or unsupported audio codec; proceed cleanly with silent video
    return null;
  } finally {
    if (audioCtx) {
      audioCtx.close().catch(() => {});
    }
  }
}

async function encodeAudioBufferToMuxer(
  audioTrack: DecodedAudioTrack,
  muxer: Muxer<ArrayBufferTarget>,
  maxDurationSec: number
): Promise<void> {
  const { buffer, encoderConfig } = audioTrack;
  const numChannels = encoderConfig.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const maxFrames = Math.min(buffer.length, Math.ceil(maxDurationSec * sampleRate));

  let audioError: Error | null = null;
  const encoder = new AudioEncoder({
    output: (chunk, meta) => {
      muxer.addAudioChunk(chunk, meta);
    },
    error: (err) => {
      audioError = err instanceof Error ? err : new Error(String(err));
    },
  });

  encoder.configure(encoderConfig);

  const chunkFrames = 1024;
  const channelViews: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channelViews.push(buffer.getChannelData(ch));
  }

  for (let offset = 0; offset < maxFrames; offset += chunkFrames) {
    if (audioError) throw audioError;
    const count = Math.min(chunkFrames, maxFrames - offset);
    const planar = new Float32Array(count * numChannels);
    for (let ch = 0; ch < numChannels; ch++) {
      planar.set(channelViews[ch].subarray(offset, offset + count), ch * count);
    }

    const timestampUs = Math.round((offset / sampleRate) * 1_000_000);
    const audioData = new AudioData({
      format: 'f32-planar',
      sampleRate,
      numberOfFrames: count,
      numberOfChannels: numChannels,
      timestamp: timestampUs,
      data: planar,
    });
    encoder.encode(audioData);
    audioData.close();
  }

  await encoder.flush();
  encoder.close();
  if (audioError) throw audioError;
}

export class LocalAsciiExporter {
  private cancelRequested = false;
  private running = false;

  public get isRunning(): boolean {
    return this.running;
  }

  public cancel(): void {
    if (this.running) {
      this.cancelRequested = true;
    }
  }

  public async exportVideo(options: {
    media: MediaItem;
    renderer: AsciiFrameRenderer;
    demoSource: ProceduralDemoSource;
    previewCanvas: HTMLCanvasElement;
    filename: string;
    fps: number;
    onProgress: (progress: ExportProgress) => void;
  }): Promise<void> {
    if (this.running) {
      throw new Error('An export is already running.');
    }

    this.running = true;
    this.cancelRequested = false;

    const { media, renderer, demoSource, previewCanvas, fps, onProgress } = options;
    const exportFps = Math.max(12, Math.min(60, Math.round(fps || media.fps || 30)));
    const durationSec = Math.max(0.2, media.durationSec || 5.0);
    const totalFrames = Math.max(1, Math.round(durationSec * exportFps));

    const geom = renderer.geometry;
    const width = geom.canvas_w;
    const height = geom.canvas_h;
    // Generous bitrate for crisp sharp ASCII edges on pure #000000
    const pixelRate = width * height * exportFps;
    const targetBitrate = Math.max(4_000_000, Math.min(28_000_000, Math.round(pixelRate * 0.16)));

    let baseFilename = options.filename.trim() || 'output_ascii.mp4';
    if (!/\.(mp4|webm)$/i.test(baseFilename)) {
      baseFilename = `${baseFilename}.mp4`;
    }

    const startTime = performance.now();

    try {
      const videoConfig = await findSupportedVideoConfig(width, height, exportFps, targetBitrate);
      if (videoConfig) {
        const mp4Name = baseFilename.replace(/\.webm$/i, '.mp4');
        await this.exportWithWebCodecs({
          media,
          renderer,
          demoSource,
          previewCanvas,
          filename: mp4Name,
          exportFps,
          durationSec,
          totalFrames,
          videoConfig,
          startTime,
          onProgress,
        });
      } else {
        await this.exportWithMediaRecorderFallback({
          media,
          renderer,
          demoSource,
          previewCanvas,
          filename: baseFilename,
          exportFps,
          durationSec,
          totalFrames,
          targetBitrate,
          startTime,
          onProgress,
        });
      }
    } catch (err) {
      const elapsedSec = Number(((performance.now() - startTime) / 1000).toFixed(1));
      const msg = err instanceof Error ? err.message : String(err);
      onProgress({
        state: 'error',
        framesDone: 0,
        totalFrames,
        fpsThroughput: 0,
        elapsedSec,
        outputFilename: baseFilename,
        sizeMb: 0,
        message: `Export error: ${msg}`,
      });
    } finally {
      this.running = false;
    }
  }

  private async exportWithWebCodecs(args: {
    media: MediaItem;
    renderer: AsciiFrameRenderer;
    demoSource: ProceduralDemoSource;
    previewCanvas: HTMLCanvasElement;
    filename: string;
    exportFps: number;
    durationSec: number;
    totalFrames: number;
    videoConfig: VideoEncoderConfig;
    startTime: number;
    onProgress: (p: ExportProgress) => void;
  }): Promise<void> {
    const {
      media,
      renderer,
      demoSource,
      previewCanvas,
      filename,
      exportFps,
      durationSec,
      totalFrames,
      videoConfig,
      startTime,
      onProgress,
    } = args;

    onProgress({
      state: 'running',
      framesDone: 0,
      totalFrames,
      fpsThroughput: 0,
      elapsedSec: 0,
      outputFilename: filename,
      sizeMb: 0,
      message: 'Preparing local hardware H.264 encoder...',
    });

    const audioTrack = media.kind === 'video' ? await prepareAudioTrack(media.file) : null;

    // Dedicated hidden video decoder element for deterministic frame-accurate seeking
    let exportVideoEl: HTMLVideoElement | null = null;
    if (media.kind === 'video' && media.objectUrl) {
      exportVideoEl = document.createElement('video');
      exportVideoEl.preload = 'auto';
      exportVideoEl.muted = true;
      exportVideoEl.playsInline = true;
      exportVideoEl.src = media.objectUrl;
      await new Promise<void>((resolve, reject) => {
        exportVideoEl!.addEventListener('loadeddata', () => resolve(), { once: true });
        exportVideoEl!.addEventListener(
          'error',
          () => reject(new Error('Unable to open local video for frame export.')),
          { once: true }
        );
        exportVideoEl!.load();
      });
    }

    const target = new ArrayBufferTarget();
    const muxer = new Muxer({
      target,
      video: {
        codec: 'avc',
        width: videoConfig.width,
        height: videoConfig.height,
        frameRate: exportFps,
      },
      audio: audioTrack
        ? {
            codec: audioTrack.muxCodec,
            numberOfChannels: audioTrack.encoderConfig.numberOfChannels,
            sampleRate: audioTrack.buffer.sampleRate,
          }
        : undefined,
      fastStart: 'in-memory',
    });

    let encoderError: Error | null = null;
    const videoEncoder = new VideoEncoder({
      output: (chunk, meta) => {
        muxer.addVideoChunk(chunk, meta);
      },
      error: (err) => {
        encoderError = err instanceof Error ? err : new Error(String(err));
      },
    });
    videoEncoder.configure(videoConfig);

    const frameDurationUs = Math.round(1_000_000 / exportFps);
    const keyFrameInterval = Math.max(1, exportFps * 2);

    try {
      if (audioTrack && !this.cancelRequested) {
        onProgress({
          state: 'running',
          framesDone: 0,
          totalFrames,
          fpsThroughput: 0,
          elapsedSec: Number(((performance.now() - startTime) / 1000).toFixed(1)),
          outputFilename: filename,
          sizeMb: 0,
          message: 'Encoding original audio stream locally...',
        });
        await encodeAudioBufferToMuxer(audioTrack, muxer, durationSec);
      }

      for (let frameIdx = 0; frameIdx < totalFrames; frameIdx++) {
        if (this.cancelRequested) {
          videoEncoder.close();
          onProgress({
            state: 'cancelled',
            framesDone: frameIdx,
            totalFrames,
            fpsThroughput: 0,
            elapsedSec: Number(((performance.now() - startTime) / 1000).toFixed(1)),
            outputFilename: filename,
            sizeMb: 0,
            message: 'Export cancelled by user.',
          });
          return;
        }
        if (encoderError) throw encoderError;

        const timeSec = frameIdx / exportFps;
        let source: CanvasImageSource;
        if (exportVideoEl) {
          await seekVideoToTime(exportVideoEl, timeSec);
          source = exportVideoEl;
        } else if (media.kind === 'webcam' && media.videoEl) {
          source = media.videoEl;
        } else if (media.kind === 'image' && media.imageEl) {
          source = media.imageEl;
        } else {
          source = demoSource.renderAtTime(timeSec);
        }

        renderer.renderToCanvas(source, previewCanvas, false);

        const timestampUs = Math.round(timeSec * 1_000_000);
        const vf = new VideoFrame(previewCanvas, {
          timestamp: timestampUs,
          duration: frameDurationUs,
        });

        while (videoEncoder.encodeQueueSize > 8 && !this.cancelRequested && !encoderError) {
          await new Promise((r) => setTimeout(r, 4));
        }

        videoEncoder.encode(vf, { keyFrame: frameIdx % keyFrameInterval === 0 });
        vf.close();

        const done = frameIdx + 1;
        if (done === 1 || done % 3 === 0 || done === totalFrames) {
          const elapsed = Math.max(0.05, (performance.now() - startTime) / 1000);
          const throughput = Number((done / elapsed).toFixed(1));
          onProgress({
            state: 'running',
            framesDone: done,
            totalFrames,
            fpsThroughput: throughput,
            elapsedSec: Number(elapsed.toFixed(1)),
            outputFilename: filename,
            sizeMb: 0,
            message: audioTrack
              ? 'Encoding H.264 MP4 + audio on your device...'
              : 'Encoding H.264 MP4 on your device...',
          });
          // Yield to browser UI thread so progress & cancel stay responsive
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      await videoEncoder.flush();
      videoEncoder.close();
      if (encoderError) throw encoderError;

      muxer.finalize();
      const buffer = target.buffer;
      const sizeMb = Number((buffer.byteLength / (1024 * 1024)).toFixed(2));
      const blob = new Blob([buffer], { type: 'video/mp4' });
      triggerBlobDownload(blob, filename);

      const totalElapsed = Math.max(0.05, (performance.now() - startTime) / 1000);
      onProgress({
        state: 'done',
        framesDone: totalFrames,
        totalFrames,
        fpsThroughput: Number((totalFrames / totalElapsed).toFixed(1)),
        elapsedSec: Number(totalElapsed.toFixed(1)),
        outputFilename: filename,
        sizeMb,
        message: `Saved ${filename} (${sizeMb} MB)`,
      });
    } finally {
      if (exportVideoEl) {
        exportVideoEl.pause();
        exportVideoEl.removeAttribute('src');
        exportVideoEl.load();
      }
      if (videoEncoder.state !== 'closed') {
        try {
          videoEncoder.close();
        } catch {
          // ignore
        }
      }
    }
  }

  private async exportWithMediaRecorderFallback(args: {
    media: MediaItem;
    renderer: AsciiFrameRenderer;
    demoSource: ProceduralDemoSource;
    previewCanvas: HTMLCanvasElement;
    filename: string;
    exportFps: number;
    durationSec: number;
    totalFrames: number;
    targetBitrate: number;
    startTime: number;
    onProgress: (p: ExportProgress) => void;
  }): Promise<void> {
    const {
      media,
      renderer,
      demoSource,
      previewCanvas,
      exportFps,
      totalFrames,
      targetBitrate,
      startTime,
      onProgress,
    } = args;

    const mimeCandidates = [
      { mime: 'video/mp4;codecs=avc1', ext: '.mp4' },
      { mime: 'video/mp4', ext: '.mp4' },
      { mime: 'video/webm;codecs=vp9', ext: '.webm' },
      { mime: 'video/webm', ext: '.webm' },
    ];
    const picked =
      mimeCandidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) ?? {
        mime: '',
        ext: '.webm',
      };

    const outFilename = args.filename.replace(/\.(mp4|webm)$/i, '') + picked.ext;
    const stream = previewCanvas.captureStream(exportFps);
    const chunks: BlobPart[] = [];

    const recorder = new MediaRecorder(
      stream,
      picked.mime
        ? { mimeType: picked.mime, videoBitsPerSecond: targetBitrate }
        : { videoBitsPerSecond: targetBitrate }
    );
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunks.push(ev.data);
    };

    const stoppedPromise = new Promise<void>((resolve) => {
      recorder.onstop = () => resolve();
    });

    recorder.start(250);
    const frameIntervalMs = 1000 / exportFps;

    for (let frameIdx = 0; frameIdx < totalFrames; frameIdx++) {
      if (this.cancelRequested) {
        recorder.stop();
        await stoppedPromise;
        onProgress({
          state: 'cancelled',
          framesDone: frameIdx,
          totalFrames,
          fpsThroughput: 0,
          elapsedSec: Number(((performance.now() - startTime) / 1000).toFixed(1)),
          outputFilename: outFilename,
          sizeMb: 0,
          message: 'Export cancelled by user.',
        });
        return;
      }

      const tFrame0 = performance.now();
      const timeSec = frameIdx / exportFps;

      let source: CanvasImageSource;
      if (media.kind === 'video' && media.videoEl) {
        await seekVideoToTime(media.videoEl, timeSec);
        source = media.videoEl;
      } else if (media.kind === 'webcam' && media.videoEl) {
        source = media.videoEl;
      } else if (media.kind === 'image' && media.imageEl) {
        source = media.imageEl;
      } else {
        source = demoSource.renderAtTime(timeSec);
      }

      renderer.renderToCanvas(source, previewCanvas, false);

      const done = frameIdx + 1;
      const elapsed = Math.max(0.05, (performance.now() - startTime) / 1000);
      onProgress({
        state: 'running',
        framesDone: done,
        totalFrames,
        fpsThroughput: Number((done / elapsed).toFixed(1)),
        elapsedSec: Number(elapsed.toFixed(1)),
        outputFilename: outFilename,
        sizeMb: 0,
        message: `Recording ${outFilename} locally...`,
      });

      const spent = performance.now() - tFrame0;
      const waitMs = Math.max(0, frameIntervalMs - spent);
      await new Promise((r) => setTimeout(r, waitMs));
    }

    recorder.stop();
    await stoppedPromise;

    const blob = new Blob(chunks, { type: picked.mime || 'video/webm' });
    const sizeMb = Number((blob.size / (1024 * 1024)).toFixed(2));
    triggerBlobDownload(blob, outFilename);

    const totalElapsed = Math.max(0.05, (performance.now() - startTime) / 1000);
    onProgress({
      state: 'done',
      framesDone: totalFrames,
      totalFrames,
      fpsThroughput: Number((totalFrames / totalElapsed).toFixed(1)),
      elapsedSec: Number(totalElapsed.toFixed(1)),
      outputFilename: outFilename,
      sizeMb,
      message: `Saved ${outFilename} (${sizeMb} MB)`,
    });
  }
}
