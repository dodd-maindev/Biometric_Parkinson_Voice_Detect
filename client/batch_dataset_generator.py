"""Generator for sample patient screening Excel files using Voice_Dataset."""

from pathlib import Path
import random
from typing import List
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill


class BatchDatasetGenerator:
    """Creates standardized Excel spreadsheets for batch load testing."""

    FIRST_NAMES = ["Nguyen", "Tran", "Le", "Pham", "Hoang", "Phan", "Vu", "Dang"]
    MID_NAMES = ["Van", "Thi", "Dinh", "Xuan", "Huu", "Duc", "Minh", "Thu"]
    LAST_NAMES = ["An", "Binh", "Chau", "Dung", "Hai", "Hung", "Linh", "Nam"]

    def __init__(self, dataset_root: Path) -> None:
        """Initialize with dataset root directory."""
        self._dataset_root = dataset_root

    def _sample_files(self, count_per_class: int) -> List[tuple]:
        """Collect paired sample paths without exposing diagnostic ground truth."""
        healthy_dir = self._dataset_root / "Healthy"
        parkinson_dir = self._dataset_root / "Parkinsons"
        h_files = sorted(healthy_dir.glob("*.wav"))[:count_per_class]
        p_files = sorted(parkinson_dir.glob("*.wav"))[:count_per_class]

        items = [(f, 60 + i % 15, "Female" if i % 2 == 0 else "Male") for i, f in enumerate(h_files)]
        items += [(f, 65 + i % 18, "Male" if i % 2 == 0 else "Female") for i, f in enumerate(p_files)]
        random.seed(42)
        random.shuffle(items)
        return items

    def generate_excel(self, output_path: Path, count_per_class: int = 25) -> Path:
        """Generate formatted Excel file with patient cohort and audio paths."""
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Patient_Screening_Cohort"

        headers = ["Patient_ID", "Full_Name", "Age", "Gender", "Audio_File_Path"]
        sheet.append(headers)

        header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")

        for col_idx, _ in enumerate(headers, start=1):
            cell = sheet.cell(row=1, column=col_idx)
            cell.fill, cell.font = header_fill, header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        samples = self._sample_files(count_per_class)
        for idx, (path, age, gender) in enumerate(samples, start=1):
            name = f"{random.choice(self.FIRST_NAMES)} {random.choice(self.MID_NAMES)} {random.choice(self.LAST_NAMES)}"
            sheet.append([f"BN-{idx:04d}", name, age, gender, str(path.resolve())])

        for col in sheet.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            sheet.column_dimensions[openpyxl.utils.get_column_letter(col[0].column)].width = max(max_len + 3, 12)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output_path)
        return output_path
