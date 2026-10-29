/**
 * Clinical Audio Visualizer with Theme Adaptive Palette & Safe Lifecycle
 */
class ClinicalVisualizer {
  constructor(canvasElement) {
    this.canvas = canvasElement;
    this.ctx = canvasElement.getContext('2d');
    this.analyser = null;
    this.animationFrameId = null;
    this.isActive = false;
    this.initCanvasResolution();
    this.refresh();
  }

  initCanvasResolution() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    this.displayW = rect.width || 700;
    this.displayH = rect.height || 110;
    this.canvas.width = this.displayW * dpr;
    this.canvas.height = this.displayH * dpr;
    this.ctx.scale(dpr, dpr);
  }

  setAnalyser(analyserNode) {
    this.analyser = analyserNode;
  }

  refresh() {
    CanvasGrid.drawIdle(this.ctx, this.displayW, this.displayH);
  }

  start() {
    this.stop();
    if (!this.analyser) return;
    this.isActive = true;
    const data = new Uint8Array(this.analyser.frequencyBinCount);

    const render = () => {
      if (!this.isActive) return;
      this.animationFrameId = requestAnimationFrame(render);
      this.analyser.getByteTimeDomainData(data);

      CanvasGrid.drawGrid(this.ctx, this.displayW, this.displayH);
      const pal = CanvasGrid.getPalette();
      const ctx = this.ctx;
      const w = this.displayW;
      const h = this.displayH;
      const sliceWidth = w / data.length;

      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      let x = 0;
      for (let i = 0; i < data.length; i++) {
        const y = (data[i] / 128.0) * (h / 2);
        ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(w, h / 2);
      ctx.closePath();
      ctx.fillStyle = pal.activeFill;
      ctx.fill();

      ctx.lineWidth = 2.2;
      ctx.strokeStyle = pal.activeLine;
      ctx.beginPath();
      x = 0;
      for (let i = 0; i < data.length; i++) {
        const y = (data[i] / 128.0) * (h / 2);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.stroke();

      ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
      ctx.fillStyle = pal.activeLine;
      ctx.fillText('● ĐANG THU NHẬN TÍN HIỆU ÂM THANH TRỰC TIẾP (16.0 kHz)', 14, 22);
    };

    render();
  }

  stop() {
    this.isActive = false;
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
    this.refresh();
  }
}

window.ClinicalVisualizer = ClinicalVisualizer;
