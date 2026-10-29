"""High-performance multiprocess processor supporting vectorized batch edge inference."""

from concurrent.futures import ProcessPoolExecutor
import math
import os
import time
from typing import List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from client.batch_screening_models import BatchScreeningSummary, PatientRecord, ScreeningResultItem
from client.dsp_multiprocess_worker import extract_patient_audio_task, warm_up_worker

_OPTIMAL_CHUNKSIZE = 4


class BatchScreeningProcessor:
    """Executes true multi-core parallel DSP and vectorized edge inference."""

    def __init__(self, pi_predict_url: str, max_connections: int = 64) -> None:
        """Initialize pre-warmed worker process pool and HTTP session."""
        self._pi_url = pi_predict_url
        self._workers_count = min(os.cpu_count() or 8, 12)
        self._pool = ProcessPoolExecutor(max_workers=self._workers_count)
        self._warm_pool()
        self._session = self._build_session(max_connections)

    def _warm_pool(self) -> None:
        """Pre-load Praat and spafe modules into all worker processes."""
        try:
            list(self._pool.map(warm_up_worker, range(self._workers_count), timeout=10))
            print(f"Pre-warmed {self._workers_count} DSP worker processes.", flush=True)
        except Exception:
            pass

    @staticmethod
    def _build_session(max_connections: int) -> requests.Session:
        """Construct HTTP session with connection pooling and retry policy."""
        session = requests.Session()
        retry = Retry(total=2, backoff_factor=0.2, status_forcelist=[500, 503])
        adapter = HTTPAdapter(pool_connections=max_connections, pool_maxsize=max_connections, max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def close(self) -> None:
        """Shutdown worker process pool and HTTP connection session."""
        self._pool.shutdown(wait=False)
        self._session.close()

    def execute_batch(self, records: List[PatientRecord], concurrency: int = 8) -> BatchScreeningSummary:
        """Execute parallel multi-core DSP and single-roundtrip vectorized edge inference."""
        t_start = time.time()
        worker_args = [(r.patient_id, r.full_name, r.audio_path) for r in records]
        dsp_results = list(self._pool.map(
            extract_patient_audio_task, worker_args, chunksize=_OPTIMAL_CHUNKSIZE
        ))

        valid = [(p[0], p[1], p[2], p[3], p[5]) for p in dsp_results if p[3] is not None]
        errors = [(p[0], p[1], p[2], p[5], p[6]) for p in dsp_results if p[3] is None]

        results: List[ScreeningResultItem] = []
        for pid, name, path, dsp_ms, err in errors:
            results.append(ScreeningResultItem(pid, name, path, "DSP Error", False,
                                               0.0, 0.0, 0.0, 0.0, 0.0, "FAILED", err))
        if valid:
            results.extend(self._infer_on_edge(valid))

        wall_sec = max(time.time() - t_start, 0.001)
        succ = [r for r in results if r.status == "SUCCESS"]
        avg_lat = sum(r.total_latency_ms for r in succ) / len(succ) if succ else 0.0
        pd_count = sum(1 for r in succ if r.is_parkinson)
        results.sort(key=lambda x: x.patient_id)
        return BatchScreeningSummary(len(records), len(succ), len(records) - len(succ), concurrency,
                                     wall_sec, len(results) / wall_sec, avg_lat, pd_count, results)

    def _infer_on_edge(self, valid: list) -> List[ScreeningResultItem]:
        """Send vectorized features batch to Pi Edge and collect predictions."""
        results: List[ScreeningResultItem] = []
        t_pi = time.time()
        try:
            payload = {"features_batch": [f for _, _, _, f, _ in valid], "mode": "batch"}
            resp = self._session.post(self._pi_url, json=payload, timeout=(3.0, 15.0))
            pi_tot_ms = round((time.time() - t_pi) * 1000, 1)
            if resp.status_code == 200 and "results" in resp.json():
                preds = resp.json()["results"]
                pi_per = round(pi_tot_ms / len(valid), 1)
                for (pid, name, path, _, dsp_ms), pred in zip(valid, preds):
                    results.append(ScreeningResultItem(
                        pid, name, path, pred["diagnosis"], pred["is_parkinson"],
                        pred["probability"], pred["confidence_percent"], dsp_ms,
                        pi_per, round(dsp_ms + pi_per, 1), "SUCCESS"
                    ))
            else:
                raise RuntimeError(f"Edge status {resp.status_code}: {resp.text}")
        except Exception as exc:
            for pid, name, path, _, dsp_ms in valid:
                results.append(ScreeningResultItem(pid, name, path, "Inference Error", False,
                                                   0.0, 0.0, dsp_ms, 0.0, dsp_ms, "FAILED", str(exc)))
        return results
