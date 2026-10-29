"""Parser and validator for batch patient screening Excel/CSV files."""

from pathlib import Path
from typing import List
import openpyxl
from client.batch_screening_models import PatientRecord


class BatchExcelReader:
    """Reads and parses patient records from Excel spreadsheets."""

    EXPECTED_COLUMNS = ["patient_id", "full_name", "audio_file_path"]

    @classmethod
    def read_records(cls, file_path: Path) -> List[PatientRecord]:
        """Parse Excel file into structured PatientRecord instances."""
        if not file_path.exists():
            raise FileNotFoundError(f"Screening file not found: {file_path}")

        workbook = openpyxl.load_workbook(file_path, data_only=True)
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))

        if not rows:
            return []

        header = [str(col).strip().lower() if col else "" for col in rows[0]]
        col_map = {name: idx for idx, name in enumerate(header)}

        id_idx = col_map.get("patient_id", 0)
        name_idx = col_map.get("full_name", 1)
        age_idx = col_map.get("age", 2)
        gender_idx = col_map.get("gender", 3)
        path_idx = col_map.get("audio_file_path", col_map.get("url", 4))

        records: List[PatientRecord] = []
        for row in rows[1:]:
            if not row or all(v is None for v in row):
                continue
            pid = str(row[id_idx] or "").strip()
            name = str(row[name_idx] or "").strip()
            age_val = row[age_idx] if age_idx < len(row) else 60
            age = int(age_val) if isinstance(age_val, (int, float)) else 60
            gender = str(row[gender_idx] or "Unknown").strip() if gender_idx < len(row) else "Unknown"
            audio_p = str(row[path_idx] or "").strip() if path_idx < len(row) else ""

            if audio_p:
                records.append(PatientRecord(
                    patient_id=pid or f"BN-{len(records)+1:04d}",
                    full_name=name or f"Patient {len(records)+1}",
                    age=age,
                    gender=gender,
                    audio_path=audio_p,
                ))

        return records
