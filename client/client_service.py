"""Core client service orchestrating recording, preprocessing, and Edge AI inference."""

import time
from pathlib import Path
from typing import Any, Dict
import requests
import sounddevice as sd
import soundfile as sf
from client.audio_preprocessor import AudioPreprocessor
from client.clinical_feature_extractor import ClinicalFeatureExtractor
from client.config import DEFAULT_SERVER_URL, HOST_URL


class ParkinsonScreeningService:
    """Manages audio acquisition, feature conditioning, and diagnosis requests."""

    def __init__(self, server_url: str = DEFAULT_SERVER_URL) -> None:
        """Initialize service with Raspberry Pi endpoint."""
        self._server_url = server_url
        self._preprocessor = AudioPreprocessor()
        self._extractor = ClinicalFeatureExtractor()

    def record_microphone(self, duration: float = 3.5, sample_rate: int = 16000) -> Path:
        """Record voice from PC microphone or 3.5mm jack."""
        output_path = Path("client_recorded_voice.wav")
        print(f"\n[MIC] Preparing to record for {duration}s...")
        for sec in [3, 2, 1]:
            print(f"  --> Starts in: {sec}s (Pronounce sustained 'Aaaaaa')")
            time.sleep(1)

        print("[*] RECORDING NOW... (Speak 'Aaaaa')")
        data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        sf.write(str(output_path), data, sample_rate)
        print(f"[OK] Recording complete: {output_path.name}")
        return output_path

    def diagnose_audio(self, audio_path: Path, is_live_microphone: bool = False) -> Dict[str, Any]:
        """Preprocess audio, extract 24 clinical parameters, and send to Raspberry Pi."""
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if is_live_microphone:
            mode = "microphone_live"
            print(f"[PREPROCESS] Live Mic Conditioning (Bandpass 80-3500Hz + VAD): {audio_path.name}...")
            eval_path = Path("preprocessed_voice.wav")
            self._preprocessor.save_processed(audio_path, eval_path)
        else:
            mode = "file_upload"
            print(f"[FILE_UPLOAD] Preserving 100% original audio fidelity: {audio_path.name}...")
            eval_path = audio_path

        print("[FEATURE] Extracting 24 clinical biomarkers (Praat + GTCC)...")
        features, biomarkers = self._extractor.extract(eval_path)

        print(f"[NETWORK] Transmitting 24 features ({mode}) to Raspberry Pi ({self._server_url})...")
        payload = {"features": features.tolist(), "biomarkers": biomarkers, "mode": mode}


        start_time = time.time()
        response = requests.post(self._server_url, json=payload, timeout=30)
        roundtrip_ms = round((time.time() - start_time) * 1000, 2)

        if response.status_code != 200:
            raise RuntimeError(f"Raspberry Pi returned error {response.status_code}: {response.text}")

        res = response.json()
        res["roundtrip_latency_ms"] = roundtrip_ms
        res["biomarkers"] = biomarkers
        return res
