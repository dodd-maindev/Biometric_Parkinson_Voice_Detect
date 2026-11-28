"""Gateway service orchestrating audio preprocessing, VAD, feature extraction, and edge inference."""

import base64
from pathlib import Path
import time
from typing import Any, Dict, Tuple
import requests
from client.audio_preprocessor import AudioPreprocessor
from client.clinical_feature_extractor import ClinicalFeatureExtractor
from VAD_service import VoiceActivityDetectorAudioProcessor, VoiceActivityResult


class ScreeningGatewayService:
    """Coordinates PC audio preprocessing, VAD, and Raspberry Pi edge inference."""

    def __init__(self, default_pi_url: str) -> None:
        """Initialize pipeline components."""
        self._default_pi_url = default_pi_url
        self._vad_processor = VoiceActivityDetectorAudioProcessor()
        self._preprocessor = AudioPreprocessor()
        self._extractor = ClinicalFeatureExtractor()

    def process_and_infer(
        self,
        raw_audio_path: Path,
        cleaned_audio_path: Path,
        mode: str,
        target_pi_url: str,
    ) -> Tuple[Dict[str, Any], int]:
        """Execute the complete edge screening pipeline."""
        start_pipeline = time.time()
        eval_path = raw_audio_path
        vad_info: Dict[str, Any] = {}

        start_dsp = time.time()
        if mode == "microphone_live":
            vad_result: VoiceActivityResult = self._vad_processor.process_file(
                raw_audio_path, cleaned_audio_path
            )
            eval_path = cleaned_audio_path
            vad_info = {
                "speech_duration_seconds": vad_result.speech_duration_seconds,
                "original_duration_seconds": vad_result.original_duration_seconds,
                "silence_trimmed_seconds": vad_result.silence_trimmed_seconds,
                "is_speech_detected": vad_result.is_speech_detected,
            }

        features, biomarkers = self._extractor.extract(eval_path)
        pc_dsp_ms = round((time.time() - start_dsp) * 1000, 1)

        payload = {
            "features": features.tolist(),
            "biomarkers": biomarkers,
            "mode": mode,
        }

        endpoint_url = target_pi_url or self._default_pi_url
        start_edge = time.time()
        try:
            edge_response = self._send_to_edge(payload, endpoint_url)
            pi_roundtrip_ms = round((time.time() - start_edge) * 1000, 1)
            result_data = edge_response.json()
        except Exception as exc:
            return {"error": f"Cannot connect to Raspberry Pi: {str(exc)}"}, 502

        total_latency_ms = round((time.time() - start_pipeline) * 1000, 1)
        result_data["pc_dsp_latency_ms"] = pc_dsp_ms
        result_data["pi_roundtrip_ms"] = pi_roundtrip_ms
        result_data["total_latency_ms"] = total_latency_ms
        result_data["vad"] = vad_info
        if mode == "microphone_live" and cleaned_audio_path.exists():
            result_data["trimmed_audio_base64"] = base64.b64encode(
                cleaned_audio_path.read_bytes()
            ).decode("ascii")

        return result_data, 200

    def _send_to_edge(self, payload: Dict[str, Any], url: str) -> requests.Response:
        """Transmit features to edge Pi with automatic WiFi / LAN failover."""
        candidates = list(dict.fromkeys([
            url,
            "http://192.168.137.253:5000/predict",
            "http://10.32.40.148:5000/predict",
            "http://raspberrypi.local:5000/predict",
        ]))
        last_error = None
        for candidate in candidates:
            try:
                resp = requests.post(candidate, json=payload, timeout=(1.5, 10.0))
                if resp.status_code == 200:
                    return resp
            except Exception as exc:
                last_error = exc
        raise last_error or RuntimeError("Raspberry Pi unreachable on both LAN and WiFi")
