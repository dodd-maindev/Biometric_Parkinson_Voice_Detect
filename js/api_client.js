/**
 * Diagnostic Edge API Client with Auto-Fallback Resilience
 */
class DiagnosticApiClient {
  static getFallbackCandidates(currentUrl) {
    const candidates = [
      'http://10.32.40.148:5000/predict',
      'http://192.168.137.253:5000/predict',
      'http://raspberrypi.local:5000/predict',
      'http://localhost:8000/predict'
    ];
    return candidates.filter(u => u !== currentUrl);
  }

  static async sendRequest(targetUrl, formData) {
    const controller = new AbortController();
    const timeoutMsg = 'Quá thời gian phản hồi (Timeout 60s từ Raspberry Pi 3)';
    const timer = setTimeout(() => controller.abort(new Error(timeoutMsg)), 60000);
    try {
      const response = await fetch(targetUrl, {
        method: 'POST',
        body: formData,
        signal: controller.signal
      });
      clearTimeout(timer);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      return data;
    } catch (err) {
      clearTimeout(timer);
      throw err;
    }
  }

  static async predictAudio(url, audioBlob, mode) {
    const formData = new FormData();
    formData.append('audio', audioBlob, 'sample.wav');
    formData.append('mode', mode);

    try {
      return await this.sendRequest(url, formData);
    } catch (primaryError) {
      const fallbacks = this.getFallbackCandidates(url);
      for (const candidate of fallbacks) {
        try {
          const fallbackData = await this.sendRequest(candidate, formData);
          const inputEl = document.getElementById('serverUrl');
          if (inputEl) inputEl.value = candidate;
          localStorage.setItem('parkinson_pi_endpoint', candidate);
          return fallbackData;
        } catch {}
      }
      throw primaryError;
    }
  }
}

window.DiagnosticApiClient = DiagnosticApiClient;
