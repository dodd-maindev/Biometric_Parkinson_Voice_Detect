/**
 * Test History Manager using LocalStorage
 */
class HistoryManager {
  static KEY = 'parkinson_screening_history';

  static getHistory() {
    try {
      return JSON.parse(localStorage.getItem(this.KEY) || '[]');
    } catch {
      return [];
    }
  }

  static addEntry(data, mode) {
    const list = this.getHistory();
    const entry = {
      id: Date.now(),
      time: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', day: '2-digit', month: '2-digit' }),
      mode: mode === 'microphone_live' ? 'Micro trực tiếp' : 'Tệp .WAV',
      prob: (data.probability || 0) * 100,
      isRisk: Boolean(data.is_parkinson && data.probability >= 0.70),
      latency: data.latency_ms || 0
    };
    list.unshift(entry);
    localStorage.setItem(this.KEY, JSON.stringify(list.slice(0, 30)));
  }

  static render(container) {
    const list = this.getHistory();
    if (!list.length) {
      container.innerHTML = '<div class="history-empty">Chưa có lịch sử kiểm tra âm học nào.</div>';
      return;
    }

    container.innerHTML = list.map(item => `
      <div class="history-item">
        <div class="history-item-left">
          <span class="history-item-mode">${item.mode} (${item.latency} ms)</span>
          <span class="history-item-time">${item.time}</span>
        </div>
        <div>
          <span class="history-badge ${item.isRisk ? 'badge-risk' : 'badge-normal'}">
            ${item.isRisk ? 'Nguy cơ ' + item.prob.toFixed(1) + '%' : 'Bình thường ' + item.prob.toFixed(1) + '%'}
          </span>
        </div>
      </div>
    `).join('');
  }

  static clear() {
    localStorage.removeItem(this.KEY);
  }
}

window.HistoryManager = HistoryManager;
