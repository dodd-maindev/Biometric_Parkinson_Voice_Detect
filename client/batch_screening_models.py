"""Data transfer objects and entities for batch patient screening."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class PatientRecord:
    """Represents an input patient record to be screened."""

    patient_id: str
    full_name: str
    age: int
    gender: str
    audio_path: str


@dataclass
class ScreeningResultItem:
    """Represents individual patient screening outcome."""

    patient_id: str
    full_name: str
    audio_path: str
    diagnosis: str
    is_parkinson: bool
    probability: float
    confidence_percent: float
    dsp_latency_ms: float
    pi_latency_ms: float
    total_latency_ms: float
    status: str
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert item to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class BatchScreeningSummary:
    """Aggregated stress testing and batch screening performance metrics."""

    total_samples: int
    successful_samples: int
    failed_samples: int
    concurrency_workers: int
    total_wall_time_seconds: float
    throughput_samples_per_second: float
    average_latency_ms: float
    pd_detected_count: int
    results: List[ScreeningResultItem]

    def to_dict(self) -> Dict[str, Any]:
        """Convert summary and all child results to dictionary."""
        return {
            "total_samples": self.total_samples,
            "successful_samples": self.successful_samples,
            "failed_samples": self.failed_samples,
            "concurrency_workers": self.concurrency_workers,
            "total_wall_time_seconds": round(self.total_wall_time_seconds, 2),
            "throughput_samples_per_second": round(
                self.throughput_samples_per_second, 2
            ),
            "average_latency_ms": round(self.average_latency_ms, 1),
            "pd_detected_count": self.pd_detected_count,
            "results": [item.to_dict() for item in self.results],
        }
