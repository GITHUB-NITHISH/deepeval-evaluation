from pathlib import Path
from deepeval.evaluate import DisplayConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports"


def get_report_config():

    # Automatically create reports directory
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return DisplayConfig(
        results_folder=str(REPORT_DIR),
        file_type="html",
        file_output_dir=str(REPORT_DIR),
        print_results=True,
        inspect_after_run=False
    )