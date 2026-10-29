"""High-level audio processing service orchestrating voice activity detection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import soundfile as sf
from VAD_service.voice_activity_detector_interface import IVoiceActivityDetector
from VAD_service.energy_voice_activity_detector import EnergyVoiceActivityDetector


@dataclass
class VoiceActivityResult:
    """Encapsulates voice activity detection results and metadata."""

    processed_file_path: Path
    original_duration_seconds: float
    speech_duration_seconds: float
    silence_trimmed_seconds: float
    sample_rate: int
    is_speech_detected: bool


class VoiceActivityDetectorAudioProcessor:
    """Service responsible for loading, trimming silence, and saving audio."""

    def __init__(self, detector: Optional[IVoiceActivityDetector] = None) -> None:
        """Initialize with an IVoiceActivityDetector instance using dependency injection."""
        self._detector = detector or EnergyVoiceActivityDetector()

    def process_file(
        self, input_audio_path: Path, output_audio_path: Path
    ) -> VoiceActivityResult:
        """Trim leading and trailing silence from an audio file and save output."""
        waveform, sample_rate = sf.read(str(input_audio_path))
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        waveform = waveform.astype(np.float64)
        original_samples = len(waveform)
        original_duration = original_samples / sample_rate

        start_idx, end_idx = self._detector.detect_speech_boundaries(waveform, sample_rate)
        has_speech = (end_idx - start_idx) > int(sample_rate * 0.2)

        trimmed_waveform = waveform[start_idx:end_idx] if has_speech else waveform
        speech_duration = len(trimmed_waveform) / sample_rate
        trimmed_silence = max(0.0, original_duration - speech_duration)

        peak_val = np.max(np.abs(trimmed_waveform))
        normalized = (trimmed_waveform / peak_val) * 0.89 if peak_val > 1e-6 else trimmed_waveform

        sf.write(str(output_audio_path), normalized, sample_rate)

        return VoiceActivityResult(
            processed_file_path=output_audio_path,
            original_duration_seconds=round(original_duration, 3),
            speech_duration_seconds=round(speech_duration, 3),
            silence_trimmed_seconds=round(trimmed_silence, 3),
            sample_rate=sample_rate,
            is_speech_detected=has_speech,
        )
