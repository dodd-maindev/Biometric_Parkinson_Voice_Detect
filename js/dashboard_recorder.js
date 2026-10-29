/**
 * Microphone Recording Session Manager
 */
class MicrophoneSession {
  constructor(visualizer, onAudioReady, onStateChange) {
    this.visualizer = visualizer;
    this.onAudioReady = onAudioReady;
    this.onStateChange = onStateChange;
    this.mediaRecorder = null;
    this.activeStream = null;
    this.audioCtx = null;
    this.timerInterval = null;
    this.elapsedSeconds = 0;
  }

  async start() {
    this.stop();
    this.activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = this.audioCtx.createMediaStreamSource(this.activeStream);
    const analyser = this.audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);

    this.visualizer.setAnalyser(analyser);
    this.visualizer.start();

    const chunks = [];
    this.mediaRecorder = new MediaRecorder(this.activeStream);
    this.mediaRecorder.ondataavailable = (e) => chunks.push(e.data);
    this.mediaRecorder.onstop = async () => {
      this.cleanup();
      this.onStateChange('busy', 'Mã hóa WAV 16-bit PCM...');
      const wavBlob = await AudioProcessor.decodeBlobToWav(new Blob(chunks), 16000);
      this.onAudioReady(wavBlob);
    };

    this.mediaRecorder.start();
    this.elapsedSeconds = 0;
    this.onStateChange('recording', 'Phát âm kéo dài nguyên âm [a] đều giọng...');

    this.timerInterval = setInterval(() => {
      this.elapsedSeconds++;
      const m = String(Math.floor(this.elapsedSeconds / 60)).padStart(2, '0');
      const s = String(this.elapsedSeconds % 60).padStart(2, '0');
      const timerEl = document.getElementById('recordTimer');
      if (timerEl) timerEl.textContent = `(${m}:${s})`;
    }, 1000);
  }

  cleanup() {
    if (this.activeStream) {
      this.activeStream.getTracks().forEach((track) => track.stop());
      this.activeStream = null;
    }
    if (this.audioCtx && this.audioCtx.state !== 'closed') {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.visualizer.stop();
  }

  stop() {
    if (this.timerInterval) {
      clearInterval(this.timerInterval);
      this.timerInterval = null;
    }
    const timerEl = document.getElementById('recordTimer');
    if (timerEl) timerEl.textContent = '(00:00)';

    if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
      this.mediaRecorder.stop();
    } else {
      this.cleanup();
    }
  }
}

window.MicrophoneSession = MicrophoneSession;
