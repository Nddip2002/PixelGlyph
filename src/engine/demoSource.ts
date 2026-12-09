/**
 * Zero-download procedural Cyber-Noir demo video generator.
 * Gives visitors an instant 60 FPS high-contrast scene (deep blacks, mid-tone
 * volumetric beams, and specular neon highlights) to tune before or alongside
 * uploading their own local videos and images.
 */
export class ProceduralDemoSource {
  public readonly width = 1280;
  public readonly height = 720;
  public readonly durationSec = 10.0;
  public readonly fps = 30;
  public readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const ctx = this.canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('Unable to create demo source canvas');
    this.ctx = ctx;
    this.renderAtTime(0);
  }

  public renderAtTime(timeSec: number): HTMLCanvasElement {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const t = ((timeSec % this.durationSec) + this.durationSec) % this.durationSec;
    const phase = (t / this.durationSec) * Math.PI * 2;

    // Deep noir void background (#000000 edges so black threshold locks cleanly)
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);

    // Subtle atmospheric horizon glow
    const skyGrad = ctx.createRadialGradient(
      w * (0.5 + 0.14 * Math.sin(phase)),
      h * 0.44,
      20,
      w * 0.5,
      h * 0.48,
      w * 0.52
    );
    skyGrad.addColorStop(0, '#5890c8');
    skyGrad.addColorStop(0.38, '#283655');
    skyGrad.addColorStop(0.75, '#0c101a');
    skyGrad.addColorStop(1, '#000000');
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, w, h);

    // Perspective cyber-grid floor
    const horizonY = h * 0.58;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, horizonY, w, h - horizonY);
    ctx.clip();

    ctx.strokeStyle = 'rgba(0, 230, 255, 0.42)';
    ctx.lineWidth = 2;
    const numVLines = 18;
    for (let i = -numVLines; i <= numVLines; i++) {
      const topX = w * 0.5 + i * 22;
      const botX = w * 0.5 + i * 135;
      ctx.beginPath();
      ctx.moveTo(topX, horizonY);
      ctx.lineTo(botX, h);
      ctx.stroke();
    }

    const scroll = (t * 1.8) % 1;
    for (let j = 0; j < 11; j++) {
      const p = (j + scroll) / 11;
      const y = horizonY + Math.pow(p, 2.2) * (h - horizonY);
      ctx.strokeStyle = `rgba(255, 70, 140, ${0.15 + p * 0.55})`;
      ctx.lineWidth = 1 + p * 2.4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();

    // City skyline silhouettes with glowing neon windows
    const towers = [
      { x: 0.08, tw: 0.08, th: 0.36, hue: '#ff3b5c' },
      { x: 0.18, tw: 0.07, th: 0.46, hue: '#00f0ff' },
      { x: 0.28, tw: 0.09, th: 0.30, hue: '#ffb000' },
      { x: 0.66, tw: 0.09, th: 0.42, hue: '#00f0ff' },
      { x: 0.78, tw: 0.08, th: 0.50, hue: '#ff3b5c' },
      { x: 0.88, tw: 0.07, th: 0.33, hue: '#39ff14' },
    ];
    for (let ti = 0; ti < towers.length; ti++) {
      const twr = towers[ti];
      const bx = twr.x * w;
      const bw = twr.tw * w;
      const bh = twr.th * h;
      const by = horizonY - bh;

      ctx.fillStyle = '#06080e';
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);

      // Specular window strips
      ctx.fillStyle = twr.hue;
      for (let wy = by + 16; wy < horizonY - 14; wy += 22) {
        const pulse = Math.sin(phase * 2 + wy * 0.1 + ti) > -0.15;
        if (pulse) {
          ctx.fillRect(bx + 12, wy, bw - 24, 5);
        }
      }
    }

    // Center rotating cyber-eye / monolith core with specular highlights (> 212)
    const cx = w * 0.5;
    const cy = h * 0.42 + Math.sin(phase * 2) * 14;
    const outerR = 128;

    // Outer halo ring
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(phase);
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 6;
    ctx.setLineDash([36, 18]);
    ctx.beginPath();
    ctx.arc(0, 0, outerR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Rotating diamond frame
    ctx.rotate(-phase * 1.5);
    ctx.strokeStyle = '#39ff14';
    ctx.lineWidth = 5;
    ctx.strokeRect(-86, -86, 172, 172);
    ctx.restore();

    // Glowing orb core (triggers shadow -> primary -> bright accent pop!)
    const orbGrad = ctx.createRadialGradient(
      cx - 24 * Math.cos(phase),
      cy - 20 * Math.sin(phase),
      8,
      cx,
      cy,
      82
    );
    orbGrad.addColorStop(0, '#ffffff');
    orbGrad.addColorStop(0.28, '#ff4d6d');
    orbGrad.addColorStop(0.68, '#7b2cbf');
    orbGrad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = orbGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, 82, 0, Math.PI * 2);
    ctx.fill();

    // Sweeping searchlight beam
    const beamX = w * (0.5 + 0.38 * Math.sin(phase));
    const beamGrad = ctx.createLinearGradient(cx, cy, beamX, h);
    beamGrad.addColorStop(0, 'rgba(255, 255, 255, 0.45)');
    beamGrad.addColorStop(0.5, 'rgba(0, 240, 255, 0.16)');
    beamGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = beamGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 10, cy);
    ctx.lineTo(cx + 10, cy);
    ctx.lineTo(beamX + 110, h);
    ctx.lineTo(beamX - 110, h);
    ctx.closePath();
    ctx.fill();

    return this.canvas;
  }
}
