"""Interface definition for voice activity detection algorithms."""

from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np


class IVoiceActivityDetector(ABC):
    """Abstract interface defining the contract for Voice Activity Detection."""

    @abstractmethod
    def detect_speech_boundaries(
        self, waveform: np.ndarray, sample_rate: int
    ) -> Tuple[int, int]:
        """Detect the sample start and end indices of active vocalization.

        Args:
            waveform: Single-channel audio amplitude array.
            sample_rate: Audio sampling frequency in Hertz.

        Returns:
            Tuple of (start_sample_index, end_sample_index).
        """
        pass

    @abstractmethod
    def trim_silence(
        self, waveform: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        """Trim leading and trailing silence from vocal recordings.

        Args:
            waveform: Single-channel audio amplitude array.
            sample_rate: Audio sampling frequency in Hertz.

        Returns:
            Trimmed audio waveform containing only voiced intervals.
        """
        pass
