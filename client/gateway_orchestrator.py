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
            edge_response = requests.post(endpoint_url, json=payload, timeout=15)
            pi_roundtrip_ms = round((time.time() - start_edge) * 1000, 1)
            if edge_response.status_code != 200:
                return {"error": f"Raspberry Pi error: {edge_response.text}"}, edge_response.status_code
            result_data = edge_response.json()
        except requests.exceptions.RequestException as exc:
            return {
                "error": f"Cannot connect to Raspberry Pi at {endpoint_url}: {str(exc)}",
                "hint": "Ensure the Raspberry Pi is reachable.",
            }, 502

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
