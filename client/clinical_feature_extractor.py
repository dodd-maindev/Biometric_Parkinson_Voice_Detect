"""Clinical feature extractor computing 24 acoustic & GTCC features via Praat and Spafe."""

import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import soundfile as sf
from spafe.features.gfcc import gfcc

try:
    import parselmouth
    from parselmouth.praat import call
    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False


class ClinicalFeatureExtractor:
    """Extracts 11 Praat acoustic parameters and 13 Gammatone Cepstral Coefficients."""

    def __init__(self) -> None:
        """Initialize extractor and locate Praat script if needed."""
        self._script_path = Path(__file__).parent / "extract_acoustic.praat"

    def extract(self, audio_path: Path) -> Tuple[np.ndarray, Dict[str, float]]:
        """Extract exact 24-dimensional feature vector matching training distribution."""
        if HAS_PARSELMOUTH:
            acoustics = self._extract_parselmouth(audio_path)
        else:
            acoustics = self._extract_praat_cli(audio_path)

        waveform, sample_rate = sf.read(str(audio_path))
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        gtcc_matrix = gfcc(sig=waveform, fs=sample_rate, num_ceps=13, nfilts=26)
        gtcc_vector = list(np.mean(gtcc_matrix, axis=0).astype(float))

        features = np.nan_to_num(np.array(acoustics + gtcc_vector, dtype=np.float64))
        biomarkers = {
            "pitch_mean_hz": round(float(acoustics[0]), 1),
            "jitter_local": round(float(acoustics[4]), 5),
            "shimmer_local": round(float(acoustics[7]), 5),
            "hnr_mean_db": round(float(acoustics[10]), 1),
        }
        return features, biomarkers

    def _extract_parselmouth(self, audio_path: Path) -> List[float]:
        """Extract 11 acoustic parameters using parselmouth library."""
        sound = parselmouth.Sound(str(audio_path))
        pitch = call(sound, "To Pitch", 0.0, 75.0, 600.0)
        p_mean = float(call(pitch, "Get mean", 0.0, 0.0, "Hertz") or 0.0)
        p_std = float(call(pitch, "Get standard deviation", 0.0, 0.0, "Hertz") or 0.0)
        p_min = float(call(pitch, "Get minimum", 0.0, 0.0, "Hertz", "Parabolic") or 0.0)
        p_max = float(call(pitch, "Get maximum", 0.0, 0.0, "Hertz", "Parabolic") or 0.0)

        pp = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
        j_loc = float(call(pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3) or 0.0)
        j_rap = float(call(pp, "Get jitter (rap)", 0.0, 0.0, 0.0001, 0.02, 1.3) or 0.0)
        j_ppq = float(call(pp, "Get jitter (ppq5)", 0.0, 0.0, 0.0001, 0.02, 1.3) or 0.0)

        s_loc = float(call([sound, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6) or 0.0)
        s_apq3 = float(call([sound, pp], "Get shimmer (apq3)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6) or 0.0)
        s_apq5 = float(call([sound, pp], "Get shimmer (apq5)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6) or 0.0)

        harm = call(sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 4.5)
        hnr = float(call(harm, "Get mean", 0.0, 0.0) or 0.0)
        return [p_mean, p_std, p_min, p_max, j_loc, j_rap, j_ppq, s_loc, s_apq3, s_apq5, hnr]

    def _extract_praat_cli(self, audio_path: Path) -> List[float]:
        """Extract 11 acoustic parameters using installed Praat binary."""
        cmd = ["praat", "--run", str(self._script_path), str(audio_path)]
        output = subprocess.check_output(cmd, text=True).strip()
        parts = [p.strip() for p in output.split(",") if p.strip()]
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(0.0)
        while len(vals) < 11:
            vals.append(0.0)
        return vals[:11]
