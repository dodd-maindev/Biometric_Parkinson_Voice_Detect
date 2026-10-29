"""Flask blueprint handling batch patient screening and stress testing endpoints."""

import os
from pathlib import Path
import tempfile
from typing import Dict
from flask import Blueprint, jsonify, request, send_file
from client.batch_dataset_generator import BatchDatasetGenerator
from client.batch_excel_reader import BatchExcelReader
from client.batch_screening_processor import BatchScreeningProcessor
from client.config import DEFAULT_SERVER_URL as DEFAULT_PI

batch_bp = Blueprint("batch_screening", __name__)
WORKSPACE_ROOT = Path(__file__).parent.parent.resolve()
_PROCESSOR_CACHE: Dict[str, BatchScreeningProcessor] = {}


def _get_processor(pi_url: str) -> BatchScreeningProcessor:
    """Retrieve or instantiate a persistent worker pool processor."""
    if pi_url not in _PROCESSOR_CACHE:
        _PROCESSOR_CACHE[pi_url] = BatchScreeningProcessor(pi_url)
    return _PROCESSOR_CACHE[pi_url]


# Eager-load default processor so workers are pre-warmed at gateway startup.
_get_processor(DEFAULT_PI)


@batch_bp.route("/generate_sample", methods=["GET", "POST"])
def generate_sample_dataset():
    """Create sample patient Excel spreadsheet from Voice_Dataset."""
    count = int(request.args.get("count_per_class", 15))
    target_path = WORKSPACE_ROOT / "assets" / "sample_patients_cohort.xlsx"
    generator = BatchDatasetGenerator(WORKSPACE_ROOT / "Voice_Dataset")
    out_file = generator.generate_excel(target_path, count_per_class=count)
    return jsonify({
        "status": "success",
        "file_path": str(out_file),
        "total_patients": count * 2,
        "download_url": "/api/batch/download_sample",
    })


@batch_bp.route("/download_sample", methods=["GET"])
def download_sample_excel():
    """Download the generated sample patient screening Excel file."""
    path = WORKSPACE_ROOT / "assets" / "sample_patients_cohort.xlsx"
    if not path.exists():
        BatchDatasetGenerator(WORKSPACE_ROOT / "Voice_Dataset").generate_excel(path, 15)
    return send_file(str(path), as_attachment=True, download_name="sample_patients_cohort.xlsx")


@batch_bp.route("/execute", methods=["POST", "OPTIONS"])
def execute_batch_screening():
    """Process uploaded or default Excel cohort with multi-worker concurrency."""
    if request.method == "OPTIONS":
        return "", 200
    concurrency = int(request.args.get("concurrency", request.form.get("concurrency", 8)))
    raw_pi = request.args.get("pi_url") or request.headers.get("X-Pi-Url") or DEFAULT_PI
    pi_url = DEFAULT_PI if (":8000" in raw_pi or raw_pi.endswith(":8000/predict")) else raw_pi

    temp_path: Path | None = None
    try:
        if "file" in request.files and request.files["file"].filename:
            temp_path = Path(tempfile.gettempdir()) / f"uploaded_{request.files['file'].filename}"
            request.files["file"].save(str(temp_path))
            excel_path = temp_path
        else:
            excel_path = WORKSPACE_ROOT / "assets" / "sample_patients_cohort.xlsx"
            if not excel_path.exists():
                BatchDatasetGenerator(WORKSPACE_ROOT / "Voice_Dataset").generate_excel(excel_path, 15)

        records = BatchExcelReader.read_records(excel_path)
        if not records:
            return jsonify({"error": "No valid patient records found in file."}), 400

        processor = _get_processor(pi_url)
        summary = processor.execute_batch(records, concurrency=concurrency)
        return jsonify(summary.to_dict()), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
