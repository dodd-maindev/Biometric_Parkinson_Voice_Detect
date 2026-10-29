/**
 * Clinical Diagnostic Report Renderer
 */
class ClinicalReportRenderer {
  static render(data, container) {
    container.style.display = 'block';
    const prob = (data.probability || 0);
    const probPct = (prob * 100).toFixed(1);
    const isRisk = Boolean(data.is_parkinson && prob >= 0.70);
    const bio = data.biomarkers || {};

    const bannerClass = isRisk ? 'report-alert-danger' : 'report-alert-success';
    const statusText = isRisk ? 'NGUY CƠ CAO (DƯƠNG TÍNH)' : 'TRONG GIỚI HẠN BÌNH THƯỜNG';
    const recommendation = isRisk
      ? 'Chỉ số âm học bất thường. Đề xuất thăm khám chuyên khoa Thần kinh học.'
      : 'Không phát hiện dấu ấn âm học bất thường. Khuyến nghị theo dõi định kỳ.';

    container.innerHTML = `
      <div class="report-header ${bannerClass}">
        <div class="report-title-group">
          <div class="report-label">KẾT QUẢ ĐÁNH GIÁ LÂM SÀNG TỨC THỜI</div>
          <h2 class="report-heading">${statusText}</h2>
          <p class="report-sub">${recommendation}</p>
        </div>
        <div class="report-badge-score">
          <span class="score-number">${probPct}%</span>
          <span class="score-label">Xác suất rủi ro</span>
        </div>
      </div>
      <div class="threshold-meter-card">
        <div class="meter-info">
          <span>Ngưỡng phân loại lâm sàng (Decision Boundary)</span>
          <span>Ngưỡng cảnh báo: <strong>70.0%</strong></span>
        </div>
        <div class="meter-bar-container">
          <div class="meter-bar-fill ${isRisk ? 'fill-risk' : 'fill-normal'}" style="width: ${Math.min(100, Math.max(5, prob * 100))}%"></div>
          <div class="meter-threshold-line" style="left: 70%;"><span class="threshold-tag">70% Ngưỡng</span></div>
        </div>
      </div>
      <div class="biomarker-table-wrapper">
        <table class="biomarker-table">
          <thead>
            <tr><th>Dấu ấn sinh học</th><th>Giá trị đo</th><th>Tham chiếu chuẩn</th><th>Đánh giá</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Tần số cơ bản (F0 Pitch)</strong></td>
              <td>${bio.pitch_mean_hz ? bio.pitch_mean_hz.toFixed(1) + ' Hz' : '--'}</td>
              <td>85.0 – 255.0 Hz</td>
              <td><span class="eval-tag">${this.evalPitch(bio.pitch_mean_hz)}</span></td>
            </tr>
            <tr>
              <td><strong>Biến thiên chu kỳ (Jitter Local)</strong></td>
              <td>${bio.jitter_local ? (bio.jitter_local * 100).toFixed(3) + '%' : '--'}</td>
              <td>&lt; 1.040%</td>
              <td><span class="eval-tag ${bio.jitter_local > 0.0104 ? 'tag-warn' : 'tag-good'}">${bio.jitter_local > 0.0104 ? 'Bất thường' : 'Tốt'}</span></td>
            </tr>
            <tr>
              <td><strong>Biến thiên biên độ (Shimmer Local)</strong></td>
              <td>${bio.shimmer_local ? (bio.shimmer_local * 100).toFixed(3) + '%' : '--'}</td>
              <td>&lt; 3.810%</td>
              <td><span class="eval-tag ${bio.shimmer_local > 0.0381 ? 'tag-warn' : 'tag-good'}">${bio.shimmer_local > 0.0381 ? 'Bất thường' : 'Tốt'}</span></td>
            </tr>
            <tr>
              <td><strong>Tỷ số sóng hài / tạp âm (HNR)</strong></td>
              <td>${bio.hnr_mean_db ? bio.hnr_mean_db.toFixed(1) + ' dB' : '--'}</td>
              <td>&gt; 15.0 dB</td>
              <td><span class="eval-tag ${bio.hnr_mean_db < 15 ? 'tag-warn' : 'tag-good'}">${bio.hnr_mean_db >= 15 ? 'Chuẩn' : 'Nhiễu/Yếu'}</span></td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="report-footer-meta">
        <span>${data.total_latency_ms ? `⚡ Tổng độ trễ: <strong>${data.total_latency_ms} ms</strong> (PC DSP: ${data.pc_dsp_latency_ms}ms | Pi SVM: ${data.latency_ms}ms)` : `Độ trễ Pi 3: <strong>${data.latency_ms || 0} ms</strong>`}</span>
        <span>${data.vad && data.vad.is_speech_detected ? `🎙️ VAD: <strong>${data.vad.speech_duration_seconds}s</strong> (Cắt: ${data.vad.silence_trimmed_seconds}s lặng)` : `Mô hình: <strong>${data.model_used || 'SVM'}</strong>`}</span>
      </div>
    `;
    container.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  static evalPitch(hz) {
    if (!hz) return '--';
    return (hz >= 85 && hz <= 255) ? 'Bình thường' : (hz < 85 ? 'Thấp' : 'Cao');
  }
}
window.ClinicalReportRenderer = ClinicalReportRenderer;
