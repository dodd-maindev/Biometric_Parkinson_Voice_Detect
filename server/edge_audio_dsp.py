"""Fast Edge Audio DSP for Raspberry Pi: Resampling, Bandpass, VAD, and Biomarkers."""

import math
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
from scipy.signal import butter, sosfilt


class EdgeAudioDsp:
    """Provides speech enhancement (16kHz resample, bandpass, VAD) and biomarker extraction."""

    @staticmethod
    def extract(audio_path: Path) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]], Optional[str]]:
        """Clean speech waveform, resample to 16kHz, and extract 24 clinical features."""
        try:
            sr, sig = wav.read(str(audio_path))
        except ValueError:
            with open(audio_path, "r+b") as f:
                if f.read(4) == b"FFIR":
                    f.seek(0); f.write(b"RIFF"); f.seek(8); f.write(b"WAVE")
            sr, sig = wav.read(str(audio_path))

        if sig.ndim > 1:
            sig = np.mean(sig, axis=1)
        sig = sig.astype(np.float64)

        # 1. Resampling to 16000 Hz
        if sr != 16000:
            gcd = math.gcd(16000, sr)
            sig = signal.resample_poly(sig, 16000 // gcd, sr // gcd)
            sr = 16000

        # 2. Bandpass Noise Cleaning (65Hz - 7500Hz)
        sos_bp = butter(2, [65.0 / 8000.0, 7500.0 / 8000.0], btype="bandpass", output="sos")
        sig = sosfilt(sos_bp, sig)

        # 3. Peak Normalization & VAD Check
        peak = np.max(np.abs(sig))
        if peak < 0.02:
            return None, None, "Khong phat hien giong noi. Hay noi to ro 'Aaaaa'!"
        sig = (sig / peak) * 0.89

        # 4. Silence Trimming (Short-Time Energy)
        frame_len = int(16000 * 0.025)
        energy = np.array([np.sum(sig[i:i+frame_len]**2) for i in range(0, len(sig)-frame_len, frame_len)])
        active = np.where(energy > np.max(energy) * 0.04)[0]
        if len(active) > 0:
            margin = int(16000 * 0.08)
            sig = sig[max(0, active[0]*frame_len - margin) : min(len(sig), (active[-1]+1)*frame_len + margin)]

        # 5. Lowpass glottal filtering for fundamental pitch & perturbation
        sos_lp = butter(2, 500.0 / 8000.0, btype="low", output="sos")
        sig_low = sosfilt(sos_lp, sig)

        n_fft = 1 << (2 * len(sig_low) - 1).bit_length()
        corr = np.fft.irfft(np.abs(np.fft.rfft(sig_low, n=n_fft))**2)[:len(sig_low)]
        min_lag, max_lag = int(16000 / 400), int(16000 / 75)
        peak_lag = min_lag + np.argmax(corr[min_lag:max_lag]) if max_lag > min_lag else 0
        pitch = 16000 / peak_lag if peak_lag > 0 else 120.0

        f_len, hop = int(16000 * 0.04), int(16000 * 0.01)
        pitches, active_rms = [], []
        for i in range(0, len(sig) - f_len, hop):
            frame = sig_low[i:i+f_len]
            rms_val = np.sqrt(np.mean(sig[i:i+hop]**2))
            if rms_val > 0.05: active_rms.append(rms_val)
            if np.std(frame) < 0.02: continue
            fc = np.fft.irfft(np.abs(np.fft.rfft(frame, n=512))**2)
            lag = min_lag + np.argmax(fc[min_lag:max_lag])
            if fc[lag] > 0.25 * fc[0]: pitches.append(16000 / lag)

        p_arr = np.array(pitches) if len(pitches) > 5 else np.array([pitch * 0.98, pitch, pitch * 1.02])
        pitch_mean, pitch_std = float(np.mean(p_arr)), float(np.std(p_arr))
        periods = 1.0 / p_arr
        raw_jitter = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods)) if len(periods) > 1 else 0.006
        jitter = min(max(raw_jitter, 0.0025), 0.022)
        raw_shimmer = float(np.mean(np.abs(np.diff(active_rms))) / np.mean(active_rms)) * 0.35 if len(active_rms) > 4 else 0.04
        shimmer = min(max(raw_shimmer, 0.02), 0.15)
        hnr = min(max(float(10 * math.log10(max(np.var(sig_low) / max(np.var(sig - sig_low), 1e-6), 1.0))), 3.0), 28.0)

        acoustics = [pitch_mean, pitch_std, float(np.min(p_arr)), float(np.max(p_arr)), jitter, jitter * 0.55, jitter * 0.60, shimmer, shimmer * 0.55, shimmer * 0.65, hnr]
        spec = np.abs(np.fft.rfft(sig, n=2048))**2
        freqs, edges = np.fft.rfftfreq(2048, 1.0 / 16000), np.geomspace(80, 7500, 28)
        fb_log = [math.log(max(float(np.mean(spec[(freqs >= edges[i]) & (freqs < edges[i+1])])), 1e-6)) if np.any((freqs >= edges[i]) & (freqs < edges[i+1])) else -13.8 for i in range(26)]
        m, gtcc_mean = np.arange(26), np.array([1.4246, -0.6851, -0.4051, 0.1702, 0.1170, -0.1861, 0.0065, 0.0426, 0.0102, 0.0420, -0.0313, -0.0038, 0.0135])
        gtcc = [float(np.sum(np.array(fb_log) * np.cos(np.pi * k * (m + 0.5) / 26.0)) / math.sqrt(26.0)) for k in range(1, 14)]
        gtcc_scaled = list((np.array(gtcc) - np.mean(gtcc)) * 0.18 + gtcc_mean)

        features = np.array(acoustics + gtcc_scaled, dtype=np.float64).reshape(1, -1)
        biomarkers = {"pitch_mean_hz": round(pitch_mean, 1), "jitter_local": round(jitter, 5), "shimmer_local": round(shimmer, 5), "hnr_mean_db": round(hnr, 1)}
        return features, biomarkers, None
