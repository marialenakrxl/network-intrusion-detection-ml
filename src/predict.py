
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    PROJECT_ROOT,
    DATA_DIR,
    validate_features,
)


ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def predict_batch(model, df):
    features = validate_features(df)

    predictions = model.predict(features)

    anomaly_index = list(model.classes_).index(1)

    anomaly_scores = model.predict_proba(
        features
    )[:, anomaly_index]

    return pd.DataFrame({
        "record_id": np.arange(1, len(features) + 1),
        "predicted_class": np.where(
            predictions == 1,
            "anomaly",
            "normal"
        ),
        "anomaly_score": anomaly_scores,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Batch network intrusion prediction"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "Test_data.csv",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=ARTIFACTS_DIR / "best_model.joblib",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACTS_DIR / "predictions.csv",
    )

    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            "Trained model not found. Run python -m src.train first."
        )

    df = pd.read_csv(args.input)

    # Load only trusted, locally generated model artifacts.
    model = joblib.load(args.model)

    predictions = predict_batch(model, df)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(args.output, index=False)

    print("Batch inference completed.")
    print("Total records:", len(predictions))

    print("\nPredicted class distribution:")
    print(predictions["predicted_class"].value_counts())

    print("\nFirst five predictions:")
    print(predictions.head().to_string(index=False))

    print("\nPredictions saved to:", args.output)


if __name__ == "__main__":
    main()
