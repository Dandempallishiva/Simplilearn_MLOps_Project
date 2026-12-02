
"""
Automated Titanic MLOps Pipeline

Execution sequence:
1. Data preprocessing
2. Model training
3. Hyperparameter tuning
4. Model evaluation
5. Model artifact generation

Stops immediately if any stage fails.
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parent.parent

PYTHON = sys.executable


STAGES = [

    {
        "name": "DATA EXPLORATION",
        "command": [
            PYTHON,
            str(ROOT / "src" / "data_exploration.py")
        ]
    },

    {
        "name": "DATA PREPROCESSING",
        "command": [
            PYTHON,
            str(ROOT / "src" / "data_preprocessing.py")
        ]
    },

    {
        "name": "MODEL TRAINING AND HYPERPARAMETER TUNING",
        "command": [
            PYTHON,
            str(ROOT / "src" / "model_training.py")
        ]
    }

]



def run_stage(name, command):

    print("\n" + "=" * 70)
    print(f"STARTING: {name}")
    print("=" * 70)

    start_time = datetime.now()

    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False
    )

    end_time = datetime.now()

    duration = (end_time - start_time).total_seconds()

    if result.returncode != 0:

        print(f"\nFAILED: {name}")
        print("Exit code:", result.returncode)

        raise RuntimeError(
            f"Pipeline stopped because {name} failed."
        )

    print(f"\nCOMPLETED: {name}")
    print(f"Execution time: {duration:.2f} seconds")


def main():

    print("\n" + "#" * 70)
    print("AUTOMATED TITANIC MLOPS PIPELINE")
    print("#" * 70)

    print("Project directory:", ROOT)
    print("Python executable:", PYTHON)

    pipeline_start = datetime.now()

    for stage in STAGES:

        run_stage(
            stage["name"],
            stage["command"]
        )

    pipeline_end = datetime.now()

    total_duration = (
        pipeline_end - pipeline_start
    ).total_seconds()

    print("\n" + "#" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("#" * 70)

    print(
        f"Total execution time: {total_duration:.2f} seconds"
    )

    print("\nGenerated outputs:")
    print("- data/processed/train.csv")
    print("- data/processed/test.csv")
    print("- artifacts/best_model.joblib")
    print("- artifacts/model_metadata.json")
    print("- reports/model_comparison.csv")
    print("- MLflow experiment records")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:

        print("\nAUTOMATION PIPELINE FAILED")
        print("Reason:", error)

        sys.exit(1)
