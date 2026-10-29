class ClinicalDashboardApp {
  constructor() {
    ['serverUrlInput', 'recordBtn', 'uploadBtn', 'fileInput', 'audioPreview', 'micAudio', 'vadBadge', 'resultContainer']
      .forEach((prop, i) => { this[prop] = document.getElementById(['serverUrl', 'recordBtn', 'uploadDiagnoseBtn', 'fileInput', 'audioPreview', 'micAudioPreview', 'micVadBadge', 'diagnosticReport'][i]); });
    this.visualizer = new ClinicalVisualizer(document.getElementById('waveCanvas'));
    this.themeManager = new ThemeManager(() => this.visualizer.refresh());
    this.micSession = new MicrophoneSession(this.visualizer, (b) => this.sendAudio(b, 'microphone_live'), () => {});
    this.selectedFileBlob = this.tempMicUrl = this.tempFileUrl = null;
    this.isRecording = this.isToggling = false;
    this.tabResults = { tabMic: null, tabFile: null };
    this.activeTab = 'tabMic';
    this.bindEvents();
    this.initEndpoint();
    ModalController.init();
  }
  initEndpoint() {
    this.serverUrlInput.value = 'http://localhost:8000/predict';
    localStorage.setItem('parkinson_pi_endpoint', 'http://localhost:8000/predict');
    ['input', 'change'].forEach(ev => this.serverUrlInput.addEventListener(ev, () => localStorage.setItem('parkinson_pi_endpoint', this.serverUrlInput.value.trim())));
  }
  bindEvents() {
    ['tabMic', 'tabFile'].forEach(id => document.getElementById(id).onclick = () => this.switchTab(id));
    this.recordBtn.onclick = () => this.toggleRecording();
    this.fileInput.onchange = (e) => this.handleFileSelect(e);
    this.uploadBtn.onclick = () => { if (this.selectedFileBlob) this.sendAudio(this.selectedFileBlob, 'file_upload'); };
  }
  switchTab(tabId) {
    this.activeTab = tabId;
    ['tabMic', 'tabFile', 'tabBatch'].forEach(id => document.getElementById(id)?.classList.toggle('active', id === tabId));
    ['contentMic', 'contentFile', 'contentBatch'].forEach(id => document.getElementById(id)?.classList.toggle('active', id === tabId.replace('tab', 'content')));
    if (tabId === 'tabBatch' || !this.tabResults[tabId]) {
      this.resultContainer.style.display = 'none';
      this.resultContainer.innerHTML = '';
    } else {
      ClinicalReportRenderer.render(this.tabResults[tabId], this.resultContainer);
    }
  }
  clearMicAudio() {
    if (this.tempMicUrl) { URL.revokeObjectURL(this.tempMicUrl); this.tempMicUrl = null; }
    if (this.micAudio) { this.micAudio.src = ''; this.micAudio.style.display = 'none'; }
    if (this.vadBadge) { this.vadBadge.style.display = 'none'; this.vadBadge.textContent = ''; }
  }
  handleFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;
    this.clearMicAudio();
    this.selectedFileBlob = file;
    document.getElementById('fileNameDisplay').textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    if (this.tempFileUrl) URL.revokeObjectURL(this.tempFileUrl);
    this.audioPreview.src = this.tempFileUrl = URL.createObjectURL(file);
    this.audioPreview.style.display = 'block';
    this.uploadBtn.disabled = false;
  }
  async toggleRecording() {
    if (this.isToggling) return;
    this.isToggling = true;
    try {
      this.isRecording = !this.isRecording;
      this.updateRecordUi(this.isRecording);
      if (this.isRecording) { this.clearMicAudio(); await this.micSession.start(); }
      else { this.micSession.stop(); }
    } catch (err) {
      this.isRecording = false; this.updateRecordUi(false); this.micSession.stop();
      alert('Lỗi Microphone: ' + err.message);
    } finally { this.isToggling = false; }
  }
  updateRecordUi(active) {
    this.recordBtn.classList.toggle('recording', active);
    document.getElementById('recordBtnText').textContent = active ? 'Dừng thu âm & Phân tích' : 'Bắt đầu thu âm nguyên âm [a]';
    document.getElementById('recordIndicator').style.display = active ? 'inline-block' : 'none';
  }
  async sendAudio(audioBlob, mode) {
    const url = this.serverUrlInput.value.trim() || 'http://localhost:8000/predict';
    this.recordBtn.disabled = this.uploadBtn.disabled = true;
    try {
      const data = await DiagnosticApiClient.predictAudio(url, audioBlob, mode);
      const tabId = mode === 'microphone_live' ? 'tabMic' : 'tabFile';
      this.tabResults[tabId] = data;
      if (mode === 'microphone_live') this.renderTrimmedAudio(data, audioBlob);
      HistoryManager.addEntry(data, mode);
      if (this.activeTab === tabId) {
        ClinicalReportRenderer.render(data, this.resultContainer);
        setTimeout(() => window.scrollTo({ top: this.resultContainer.offsetTop - 30, behavior: 'smooth' }), 50);
      }
    } catch (error) { alert(`Lỗi kết nối:\n${error.message}`); }
    finally { this.recordBtn.disabled = this.uploadBtn.disabled = false; }
  }
  renderTrimmedAudio(data, rawBlob) {
    this.clearMicAudio();
    this.micAudio.src = data.trimmed_audio_base64 ? `data:audio/wav;base64,${data.trimmed_audio_base64}` : (this.tempMicUrl = URL.createObjectURL(rawBlob));
    this.micAudio.style.display = 'block';
    if (this.vadBadge && data.vad && data.vad.is_speech_detected) {
      this.vadBadge.textContent = `🎙️ VAD đã cắt khoảng lặng: Giữ lại ${data.vad.speech_duration_seconds}s (loại bỏ ${data.vad.silence_trimmed_seconds}s)`;
      this.vadBadge.style.display = 'block';
    }
  }
}
window.addEventListener('DOMContentLoaded', () => { window.dashboardApp = new ClinicalDashboardApp(); });
