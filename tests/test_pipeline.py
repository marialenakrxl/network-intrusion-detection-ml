
import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    FEATURES,
    validate_features,
    prepare_labeled_data,
    build_preprocessor,
)

from src.train import build_models, evaluate_model
from src.predict import predict_batch


@pytest.fixture
def sample_features():
    rows = []

    for i in range(6):
        row = dict.fromkeys(FEATURES, 0)

        row.update({
            "duration": i,
            "src_bytes": i * 100,
            "protocol_type": "tcp" if i < 3 else "udp",
            "service": "http",
            "flag": "SF",
        })

        rows.append(row)

    return pd.DataFrame(rows)


@pytest.fixture
def labeled_data(sample_features):
    df = sample_features.copy()

    df["class"] = [
        "normal",
        "normal",
        "normal",
        "anomaly",
        "anomaly",
        "anomaly",
    ]

    return df


@pytest.fixture
def trained_model(sample_features):
    X = sample_features
    y = pd.Series([0, 0, 0, 1, 1, 1])

    model = build_models()["Decision Tree"]
    model.fit(X, y)

    return model


# Feature validation

def test_valid_features(sample_features):
    result = validate_features(
        sample_features[FEATURES[::-1]]
    )

    assert result.shape == (6, 41)
    assert list(result.columns) == FEATURES


def test_empty_dataset(sample_features):
    with pytest.raises(ValueError, match="empty"):
        validate_features(sample_features.iloc[:0])


def test_missing_feature(sample_features):
    df = sample_features.drop(columns="duration")

    with pytest.raises(ValueError, match="schema"):
        validate_features(df)


def test_unexpected_feature(sample_features):
    df = sample_features.assign(unexpected=1)

    with pytest.raises(ValueError, match="schema"):
        validate_features(df)


def test_duplicate_column_names(sample_features):
    df = pd.concat(
        [sample_features, sample_features[["duration"]]],
        axis=1
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validate_features(df)


def test_missing_value(sample_features):
    sample_features["duration"] = (
        sample_features["duration"].astype(float)
    )

    sample_features.loc[0, "duration"] = np.nan

    with pytest.raises(ValueError, match="Missing"):
        validate_features(sample_features)


def test_non_numeric_feature(sample_features):
    sample_features["duration"] = (
        sample_features["duration"].astype(str)
    )

    with pytest.raises(ValueError, match="Non-numeric"):
        validate_features(sample_features)


def test_non_finite_feature(sample_features):
    sample_features["src_bytes"] = (
        sample_features["src_bytes"].astype(float)
    )

    sample_features.loc[0, "src_bytes"] = np.inf

    with pytest.raises(ValueError, match="Non-finite"):
        validate_features(sample_features)


def test_empty_categorical_feature(sample_features):
    sample_features.loc[0, "service"] = " "

    with pytest.raises(ValueError, match="categorical"):
        validate_features(sample_features)


# Labeled data preparation

def test_missing_target(sample_features):
    with pytest.raises(ValueError, match="Target"):
        prepare_labeled_data(sample_features)


def test_invalid_target(labeled_data):
    labeled_data.loc[0, "class"] = "unknown"

    with pytest.raises(ValueError, match="Invalid target"):
        prepare_labeled_data(labeled_data)


def test_single_target_class(labeled_data):
    labeled_data["class"] = "normal"

    with pytest.raises(ValueError, match="Both target"):
        prepare_labeled_data(labeled_data)


def test_duplicate_and_conflict_removal(labeled_data):
    duplicate = labeled_data.iloc[[0]].copy()

    conflict = labeled_data.iloc[[1]].copy()
    conflict["class"] = "anomaly"

    combined = pd.concat(
        [labeled_data, duplicate, conflict],
        ignore_index=True
    )

    X, y, report = prepare_labeled_data(combined)

    assert report["original_rows"] == 8
    assert report["exact_duplicates_removed"] == 1
    assert report["conflicting_rows_removed"] == 2
    assert report["remaining_rows"] == 5

    assert len(X) == len(y) == 5
    assert not X.duplicated().any()


def test_target_encoding(labeled_data):
    _, y, _ = prepare_labeled_data(labeled_data)

    assert y.tolist() == [0, 0, 0, 1, 1, 1]


# Model preprocessing

def test_unknown_category(sample_features):
    preprocessor = build_preprocessor()

    preprocessor.fit(sample_features)

    unseen = sample_features.copy()
    unseen.loc[0, "service"] = "new_service"

    encoded = preprocessor.transform(unseen)

    assert encoded.shape[0] == len(unseen)
    assert np.isfinite(encoded).all()

    encoder = preprocessor.named_transformers_["categorical"]

    service_categories = encoder.categories_[1]

    assert "new_service" not in service_categories


# Batch inference

def test_batch_predictions(trained_model, sample_features):
    df = sample_features.iloc[::-1].copy()

    predictions = predict_batch(trained_model, df)

    assert len(predictions) == len(df)

    assert predictions["record_id"].tolist() == [
        1, 2, 3, 4, 5, 6
    ]

    assert predictions["predicted_class"].tolist() == [
        "anomaly", "anomaly", "anomaly",
        "normal", "normal", "normal"
    ]

    assert predictions["anomaly_score"].between(0, 1).all()


def test_model_serialization(
    trained_model,
    sample_features,
    tmp_path
):
    model_path = tmp_path / "model.joblib"

    joblib.dump(trained_model, model_path)

    restored_model = joblib.load(model_path)

    original = predict_batch(
        trained_model,
        sample_features
    )

    restored = predict_batch(
        restored_model,
        sample_features
    )

    pd.testing.assert_frame_equal(original, restored)


def test_anomaly_evaluation_metrics():

    class MockClassifier:

        def predict(self, X):
            return np.array([0, 0, 1, 1, 0])

        def predict_proba(self, X):
            scores = np.array([0.1, 0.2, 0.7, 0.9, 0.3])

            return np.column_stack(
                (1 - scores, scores)
            )

    y = np.array([0, 0, 0, 1, 1])

    metrics, _, _ = evaluate_model(
        MockClassifier(),
        np.zeros((5, 1)),
        y
    )

    assert metrics["True Negatives"] == 2
    assert metrics["False Positives"] == 1
    assert metrics["False Negatives"] == 1
    assert metrics["True Positives"] == 1

    assert metrics["Precision"] == pytest.approx(0.5)
    assert metrics["Recall"] == pytest.approx(0.5)
    assert metrics["F1-score"] == pytest.approx(0.5)
