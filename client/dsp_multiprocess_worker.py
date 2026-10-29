"""Worker module for multiprocessing acoustic digital signal processing."""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
from client.clinical_feature_extractor import ClinicalFeatureExtractor

_WORKER_EXTRACTOR: Optional[ClinicalFeatureExtractor] = None


def _get_worker_extractor() -> ClinicalFeatureExtractor:
    """Lazily initialize single ClinicalFeatureExtractor per worker process."""
    global _WORKER_EXTRACTOR
    if _WORKER_EXTRACTOR is None:
        _WORKER_EXTRACTOR = ClinicalFeatureExtractor()
    return _WORKER_EXTRACTOR


def warm_up_worker(_: int = 0) -> bool:
    """Pre-warm the worker process by loading sound and praat modules."""
    _get_worker_extractor()
    return True


def extract_patient_audio_task(
    record_payload: Tuple[str, str, str]
) -> Tuple[str, str, str, Optional[List[float]], Optional[Dict[str, float]], float, str]:
    """Extract exact 24D acoustic features in an isolated worker process.

    Args:
        record_payload: Tuple containing (patient_id, full_name, audio_path).

    Returns:
        Tuple of (patient_id, full_name, audio_path, feature_list, biomarkers, elapsed_ms, error).
    """
    patient_id, full_name, audio_path_str = record_payload
    path_obj = Path(audio_path_str)
    if not path_obj.exists():
        return patient_id, full_name, audio_path_str, None, None, 0.0, f"File not found: {audio_path_str}"
    try:
        t_start = time.time()
        extractor = _get_worker_extractor()
        features, biomarkers = extractor.extract(path_obj)
        elapsed_ms = round((time.time() - t_start) * 1000, 1)
        return patient_id, full_name, audio_path_str, features.tolist(), biomarkers, elapsed_ms, ""
    except Exception as exc:
        return patient_id, full_name, audio_path_str, None, None, 0.0, str(exc)
