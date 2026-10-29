"""Short-Time Energy based Voice Activity Detector implementation."""

from typing import Tuple
import numpy as np
from VAD_service.voice_activity_detector_interface import IVoiceActivityDetector


class EnergyVoiceActivityDetector(IVoiceActivityDetector):
    """Detects active speech boundaries using Short-Time Energy and adaptive thresholding."""

    def __init__(
        self,
        frame_duration_seconds: float = 0.025,
        hop_duration_seconds: float = 0.010,
        energy_threshold_ratio: float = 0.06,
        padding_duration_seconds: float = 0.120,
    ) -> None:
        """Initialize parameters for frame-based energy computation."""
        self._frame_duration = frame_duration_seconds
        self._hop_duration = hop_duration_seconds
        self._threshold_ratio = energy_threshold_ratio
        self._padding_duration = padding_duration_seconds

    def _compute_frame_energies(
        self, waveform: np.ndarray, frame_length: int, hop_length: int
    ) -> np.ndarray:
        """Calculate Root Mean Square (RMS) energy for consecutive audio frames."""
        total_samples = len(waveform)
        if total_samples < frame_length:
            return np.array([float(np.sqrt(np.mean(waveform**2)))])

        num_frames = 1 + (total_samples - frame_length) // hop_length
        shape = (num_frames, frame_length)
        strides = (waveform.strides[0] * hop_length, waveform.strides[0])
        frames = np.lib.stride_tricks.as_strided(waveform, shape=shape, strides=strides)
        return np.sqrt(np.mean(frames**2, axis=1) + 1e-12)

    def detect_speech_boundaries(
        self, waveform: np.ndarray, sample_rate: int
    ) -> Tuple[int, int]:
        """Detect the sample start and end indices of active vocalization."""
        total_samples = len(waveform)
        if total_samples == 0:
            return 0, 0

        frame_length = max(1, int(sample_rate * self._frame_duration))
        hop_length = max(1, int(sample_rate * self._hop_duration))
        energies = self._compute_frame_energies(waveform, frame_length, hop_length)

        min_energy = float(np.percentile(energies, 10))
        max_energy = float(np.max(energies))
        dynamic_range = max_energy - min_energy

        if dynamic_range < 1e-4:
            return 0, total_samples

        threshold = min_energy + self._threshold_ratio * dynamic_range
        voiced_frames = np.where(energies >= threshold)[0]

        if len(voiced_frames) == 0:
            return 0, total_samples

        first_voiced_sample = voiced_frames[0] * hop_length
        last_voiced_sample = voiced_frames[-1] * hop_length + frame_length

        padding_samples = int(sample_rate * self._padding_duration)
        start_sample = max(0, first_voiced_sample - padding_samples)
        end_sample = min(total_samples, last_voiced_sample + padding_samples)

        return int(start_sample), int(end_sample)

    def trim_silence(
        self, waveform: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        """Trim leading and trailing silence while preserving continuous vowel sounds."""
        start_idx, end_idx = self.detect_speech_boundaries(waveform, sample_rate)
        if start_idx >= end_idx:
            return waveform
        return waveform[start_idx:end_idx]
