/**
 * Canvas Oscilloscope Grid Renderer supporting Theme System
 */
class CanvasGrid {
  static getPalette() {
    const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
    return {
      bg: isDark ? '#0d1525' : '#f8fafc',
      grid: isDark ? 'rgba(255, 255, 255, 0.06)' : 'rgba(203, 213, 225, 0.65)',
      baseline: isDark ? 'rgba(56, 189, 248, 0.5)' : '#0284c7',
      text: isDark ? '#64748b' : '#64748b',
      activeLine: isDark ? '#38bdf8' : '#2563eb',
      activeFill: isDark ? 'rgba(56, 189, 248, 0.12)' : 'rgba(37, 99, 235, 0.10)'
    };
  }

  static drawGrid(ctx, w, h) {
    const pal = this.getPalette();
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    ctx.lineWidth = 1;
    ctx.strokeStyle = pal.grid;

    for (let i = 1; i < 4; i++) {
      const y = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    ctx.strokeStyle = pal.baseline;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    ctx.strokeStyle = pal.grid;
    for (let i = 1; i < 12; i++) {
      const x = (w / 12) * i;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  }

  static drawIdle(ctx, w, h) {
    this.drawGrid(ctx, w, h);
    const pal = this.getPalette();
    ctx.font = '500 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    ctx.fillStyle = pal.text;
    ctx.fillText('DAO ĐỘNG KÝ TÍN HIỆU ÂM HỌC | CHUẨN 16.0 kHz (CHỜ TÍN HIỆU)', 14, 22);
  }
}

window.CanvasGrid = CanvasGrid;
