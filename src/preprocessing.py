
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

TARGET = "class"

LABEL_MAP = {
    "normal": 0,
    "anomaly": 1,
}

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag",
]

FEATURES = """
duration protocol_type service flag src_bytes dst_bytes land
wrong_fragment urgent hot num_failed_logins logged_in
num_compromised root_shell su_attempted num_root
num_file_creations num_shells num_access_files num_outbound_cmds
is_host_login is_guest_login count srv_count serror_rate
srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate
diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count
dst_host_same_srv_rate dst_host_diff_srv_rate
dst_host_same_src_port_rate dst_host_srv_diff_host_rate
dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate
dst_host_srv_rerror_rate
""".split()

NUMERICAL_FEATURES = [
    feature for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]


def validate_features(df):
    """Validate the feature schema and reject invalid values."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    missing = set(FEATURES) - set(df.columns)
    unexpected = set(df.columns) - set(FEATURES)

    if missing or unexpected:
        raise ValueError(
            f"Invalid feature schema. Missing: {sorted(missing)}, "
            f"unexpected: {sorted(unexpected)}"
        )

    df = df[FEATURES].copy()

    if df.isna().any().any():
        raise ValueError("Missing feature values detected.")

    for column in NUMERICAL_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Non-numeric feature: {column}")

    values = df[NUMERICAL_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite numerical values detected.")

    for column in CATEGORICAL_FEATURES:
        valid = df[column].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )

        if not valid.all():
            raise ValueError(f"Invalid categorical feature: {column}")

    return df


def prepare_labeled_data(df):
    """Validate labeled data and remove ambiguous records."""

    if TARGET not in df.columns:
        raise ValueError("Target column is missing.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    if not df[TARGET].isin(LABEL_MAP).all():
        raise ValueError("Invalid target labels detected.")

    features = validate_features(df.drop(columns=TARGET))

    clean_df = features.copy()
    clean_df[TARGET] = df[TARGET].to_numpy()

    original_rows = len(clean_df)

    # Remove identical records.
    clean_df = clean_df.drop_duplicates()
    exact_duplicates = original_rows - len(clean_df)

    # Remove records with identical features but conflicting labels.
    conflicts = clean_df.duplicated(
        subset=FEATURES,
        keep=False
    )

    conflicting_rows = int(conflicts.sum())

    clean_df = clean_df.loc[~conflicts].copy()

    if clean_df.empty:
        raise ValueError("No valid training records remain.")

    X = clean_df[FEATURES]
    y = clean_df[TARGET].map(LABEL_MAP).astype(int)

    if y.nunique() != 2:
        raise ValueError("Both target classes must be present.")

    report = {
        "original_rows": original_rows,
        "exact_duplicates_removed": exact_duplicates,
        "conflicting_rows_removed": conflicting_rows,
        "remaining_rows": len(clean_df),
    }

    return X, y, report


def build_preprocessor():
    """Create preprocessing fitted only on training data."""

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    train_df = pd.read_csv(DATA_DIR / "Train_data.csv")
    test_df = pd.read_csv(DATA_DIR / "Test_data.csv")

    X, y, report = prepare_labeled_data(train_df)
    X_unlabeled = validate_features(test_df)

    print("Data quality report")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nLabeled features:", X.shape)
    print("Unlabeled features:", X_unlabeled.shape)

    print("\nTarget distribution:")
    print(y.value_counts().rename(index={0: "normal", 1: "anomaly"}))

    print("\nUnseen categorical values in unlabeled data:")

    for column in CATEGORICAL_FEATURES:
        unseen = set(X_unlabeled[column]) - set(X[column])

        print(f"{column}: {sorted(unseen)}")
