/**
 * Controller for Batch Patient Screening and Concurrency Stress Testing
 */
class BatchScreeningUiController {
  constructor(app) {
    this.app = app;
    this.uploadedFile = null;
    this.resultsCache = [];
    this.initUi();
  }

  initUi() {
    const tabContainer = document.querySelector('.mode-segmented-control');
    if (!tabContainer) return;
    const btn = document.createElement('button');
    btn.id = 'tabBatch';
    btn.className = 'mode-tab';
    btn.type = 'button';
    btn.innerHTML = '📊 Kiểm thử tải / Excel';
    btn.onclick = () => this.switchTab();
    tabContainer.appendChild(btn);

    const section = document.createElement('section');
    section.id = 'contentBatch';
    section.className = 'tab-pane';
    section.innerHTML = `<div class="batch-panel">
      <div class="batch-config-row">
        <button id="btnSelectExcel" class="batch-btn-secondary" type="button">📂 Chọn file Excel / CSV</button>
        <input type="file" id="batchFileInput" accept=".xlsx,.csv" style="display:none">
        <span id="batchFileLabel" class="batch-file-label">Tập mẫu Voice_Dataset (50 BN)</span>
        <div style="margin-left:auto; display:flex; align-items:center; gap:8px;">
          <span class="batch-label">Số luồng (Concurrency):</span>
          <select id="batchConcurrency" class="batch-select"><option value="1">1 luồng</option><option value="4">4 luồng</option><option value="8" selected>8 luồng</option><option value="16">16 luồng</option></select>
        </div>
      </div>
      <button id="btnRunBatch" class="btn-action-primary" type="button">⚡ Bắt đầu kiểm thử tải & Sàng lọc hàng loạt</button>
      <div id="batchMetrics" class="batch-metrics-grid" style="display:none;"></div>
      <div id="batchTableArea" class="batch-table-wrapper" style="display:none;"><table class="batch-table"><thead id="batchTableHead"></thead><tbody id="batchTableBody"></tbody></table></div>
    </div>`;
    document.querySelector('.card-main').insertBefore(section, document.querySelector('.card-footer-tip'));
    this.bindEvents();
  }

  getGw() { return (document.getElementById('serverUrl')?.value.match(/^https?:\/\/[^/]+/i) || ['http://localhost:8000'])[0]; }
  bindEvents() {
    document.getElementById('btnSelectExcel').onclick = () => document.getElementById('batchFileInput').click();
    document.getElementById('batchFileInput').onchange = (e) => {
      const f = e.target.files[0];
      if (f) { this.uploadedFile = f; document.getElementById('batchFileLabel').textContent = `📄 ${f.name}`; }
    };
    document.getElementById('btnRunBatch').onclick = () => this.executeBatch();
  }

  switchTab() {
    this.app.switchTab('tabBatch');
  }

  async executeBatch() {
    const btn = document.getElementById('btnRunBatch');
    const conc = document.getElementById('batchConcurrency').value;
    const piUrl = document.getElementById('serverUrl').value.trim() || 'http://localhost:8000/predict';
    btn.disabled = true; btn.textContent = '⏳ Đang xử lý song song DSP & Edge AI...';
    try {
      const form = new FormData();
      if (this.uploadedFile) form.append('file', this.uploadedFile);
      form.append('concurrency', conc);
      const gw = this.getGw();
      const res = await fetch(`${gw}/api/batch/execute?concurrency=${conc}&pi_url=${encodeURIComponent(piUrl)}`, { method: 'POST', body: form });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      this.renderResults(data);
    } catch (err) { alert('Lỗi kiểm thử tải: ' + err.message); }
    finally { btn.disabled = false; btn.textContent = '⚡ Bắt đầu kiểm thử tải & Sàng lọc hàng loạt'; }
  }
  renderResults(data) {
    const m = document.getElementById('batchMetrics');
    m.style.display = 'grid';
    m.innerHTML = `
      <div class="batch-kpi-card"><div class="kpi-value">${data.total_samples}</div><div class="kpi-label">Tổng số ca</div></div><div class="batch-kpi-card"><div class="kpi-value">${data.total_wall_time_seconds}s</div><div class="kpi-label">Thời gian tổng</div></div><div class="batch-kpi-card"><div class="kpi-value">${data.throughput_samples_per_second}</div><div class="kpi-label">Throughput (ca/s)</div></div><div class="batch-kpi-card"><div class="kpi-value">${data.average_latency_ms}ms</div><div class="kpi-label">Độ trễ trung bình</div></div><div class="batch-kpi-card"><div class="kpi-value" style="color:#ef4444;">${data.pd_detected_count} ca</div><div class="kpi-label">Phát hiện nguy cơ PD</div></div>`;
    const tArea = document.getElementById('batchTableArea');
    tArea.style.display = 'block';
    document.getElementById('batchTableHead').innerHTML = '<tr><th>Mã BN</th><th>Họ tên</th><th>Dự đoán lâm sàng</th><th>Xác suất rủi ro</th><th>DSP (PC)</th><th>Edge (Pi)</th><th>Tổng</th></tr>';
    document.getElementById('batchTableBody').innerHTML = data.results.map(r => `
      <tr>
        <td><strong>${r.patient_id}</strong></td><td>${r.full_name}</td>
        <td><span class="${r.is_parkinson ? 'badge-pd' : 'badge-hc'}">${r.diagnosis}</span></td>
        <td>${(r.probability * 100).toFixed(1)}%</td><td>${r.dsp_latency_ms}ms</td><td>${r.pi_latency_ms}ms</td><td>${r.total_latency_ms}ms</td>
      </tr>`).join('');
  }
}
window.addEventListener('DOMContentLoaded', () => { if (window.dashboardApp) window.batchUi = new BatchScreeningUiController(window.dashboardApp); });
