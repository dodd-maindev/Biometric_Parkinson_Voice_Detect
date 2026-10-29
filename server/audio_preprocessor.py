"""Audio preprocessor applying bandpass filtering, VAD, and normalization for PC mics."""

from pathlib import Path
from typing import Tuple
import numpy as np
import scipy.signal as signal
import soundfile as sf


class AudioPreprocessor:
    """Provides speech enhancement: bandpass filtering, normalization, and silence trimming."""

    def __init__(self, low_cutoff_hz: float = 65.0, high_cutoff_hz: float = 7500.0) -> None:
        """Initialize bandpass filter frequencies to preserve full vocal harmonics."""
        self._low_cutoff = low_cutoff_hz
        self._high_cutoff = high_cutoff_hz

    def apply_bandpass_filter(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply 4th-order Butterworth bandpass filter to eliminate fan noise and electrical hum."""
        nyquist = sample_rate * 0.5
        sos = signal.butter(
            4,
            [self._low_cutoff / nyquist, min(self._high_cutoff / nyquist, 0.99)],
            btype="bandpass",
            output="sos",
        )
        return signal.sosfilt(sos, waveform)

    def process(self, audio_path: Path) -> Tuple[np.ndarray, int]:
        """Load audio, filter PC microphone noise, normalize amplitude, and trim silence."""
        waveform, sample_rate = sf.read(str(audio_path))
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        waveform = waveform.astype(np.float64)

        # 1. Bandpass filter to remove laptop fan & AC hum
        filtered = self.apply_bandpass_filter(waveform, sample_rate)

        # 2. Peak Normalization to -1 dBFS (0.89) to eliminate gain mismatch
        peak = np.max(np.abs(filtered))
        normalized = (filtered / peak) * 0.89 if peak > 1e-6 else filtered

        # 3. Dynamic Voice Activity Detection (Short-Time Energy)
        frame_length = int(sample_rate * 0.025)
        energy = np.array([
            np.sum(normalized[i : i + frame_length] ** 2)
            for i in range(0, len(normalized) - frame_length, frame_length)
        ])
        threshold = np.max(energy) * 0.04
        active = np.where(energy > threshold)[0]

        if len(active) == 0:
            return normalized, sample_rate

        margin = int(sample_rate * 0.1)
        start = max(0, active[0] * frame_length - margin)
        end = min(len(normalized), (active[-1] + 1) * frame_length + margin)
        max_len = int(sample_rate * 3.5)
        if (end - start) > max_len:
            end = start + max_len
        return normalized[start:end], sample_rate

    def save_processed(self, audio_path: Path, output_path: Path) -> Path:
        """Process input file and export preprocessed audio to target WAV."""
        trimmed_waveform, sample_rate = self.process(audio_path)
        sf.write(str(output_path), trimmed_waveform, sample_rate)
        return output_path
