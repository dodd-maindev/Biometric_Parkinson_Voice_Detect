/**
 * Modal Dialog Controller for History & Guide
 */
class ModalController {
  static init() {
    const toggle = (id, open) => document.getElementById(id).classList.toggle('open', open);
    document.getElementById('btnNavHistory').onclick = () => {
      HistoryManager.render(document.getElementById('historyListContainer'));
      toggle('modalHistory', true);
    };
    document.getElementById('btnNavGuide').onclick = () => toggle('modalGuide', true);
    document.getElementById('closeHistoryBtn').onclick = () => toggle('modalHistory', false);
    document.getElementById('closeGuideBtn').onclick = () => toggle('modalGuide', false);
    document.getElementById('btnClearHistory').onclick = () => {
      HistoryManager.clear();
      HistoryManager.render(document.getElementById('historyListContainer'));
    };
  }
}

window.ModalController = ModalController;
