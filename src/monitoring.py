
from pathlib import Path
import json
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = ROOT_DIR / "data" / "processed" / "train.csv"
CURRENT_PATH = ROOT_DIR / "data" / "processed" / "test.csv"

REPORT_DIR = ROOT_DIR / "reports" / "monitoring"

HTML_REPORT = REPORT_DIR / "data_drift_report.html"
JSON_REPORT = REPORT_DIR / "data_drift_report.json"


def main():

    print("\n" + "=" * 60)
    print("EVIDENTLY AI - DATA DRIFT MONITORING")
    print("=" * 60)

    # Create report directory
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Check datasets
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {REFERENCE_PATH}"
        )

    if not CURRENT_PATH.exists():
        raise FileNotFoundError(
            f"Testing data not found: {CURRENT_PATH}"
        )

    # Load datasets
    reference_data = pd.read_csv(REFERENCE_PATH)
    current_data = pd.read_csv(CURRENT_PATH)

    # Remove target: monitor input features only
    reference_data = reference_data.drop(
        columns=["Survived"], errors="ignore"
    )

    current_data = current_data.drop(
        columns=["Survived"], errors="ignore"
    )

    # Ensure identical feature columns and order
    current_data = current_data[reference_data.columns]

    print(f"\nReference dataset: {reference_data.shape}")
    print(f"Current dataset:   {current_data.shape}")

    # Build Evidently report
    report = Report([
        DataDriftPreset()
    ])

    # Run drift analysis
    snapshot = report.run(
        current_data=current_data,
        reference_data=reference_data
    )

    # Save HTML report
    snapshot.save_html(str(HTML_REPORT))

    # Save JSON report
    json_result = snapshot.json()

    with open(JSON_REPORT, "w", encoding="utf-8") as file:
        file.write(json_result)

    print("\nMonitoring completed successfully!")

    print(f"\nHTML report: {HTML_REPORT}")
    print(f"JSON report: {JSON_REPORT}")

    print("\nOpen the HTML report in your browser to inspect")
    print("feature-level drift and the overall drift results.")


if __name__ == "__main__":
    main()
