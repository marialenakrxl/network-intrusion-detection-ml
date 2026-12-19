
from pathlib import Path

import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from src.preprocessing import (
    PROJECT_ROOT,
    DATA_DIR,
    prepare_labeled_data,
    build_preprocessor,
)


RANDOM_STATE = 42
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def build_models():
    return {
        "Gaussian Naive Bayes": Pipeline([
            ("preprocessing", build_preprocessor()),
            ("scaling", StandardScaler()),
            ("classifier", GaussianNB()),
        ]),

        "Decision Tree": Pipeline([
            ("preprocessing", build_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                )
            ),
        ]),
    }


def evaluate_model(model, X_val, y_val):
    predictions = model.predict(X_val)
    scores = model.predict_proba(X_val)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1-score": f1_score(y_val, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_val, scores),
        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),
    }

    return metrics, predictions, scores


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "Train_data.csv")

    X, y, report = prepare_labeled_data(train_df)

    print("Data quality report:", report)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    models = build_models()
    results = []

    fig_cm, axes_cm = plt.subplots(
        1, len(models),
        figsize=(11, 5)
    )

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

    for (name, model), ax in zip(models.items(), axes_cm):

        model.fit(X_train, y_train)

        metrics, predictions, scores = evaluate_model(
            model,
            X_val,
            y_val
        )

        results.append({
            "Model": name,
            **metrics
        })

        ConfusionMatrixDisplay.from_predictions(
            y_val,
            predictions,
            labels=[0, 1],
            display_labels=["Normal", "Anomaly"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )

        ax.set_title(name)

        roc_display = RocCurveDisplay.from_predictions(
            y_val,
            scores,
            name=name,
            ax=ax_roc,
        )

        roc_display.line_.set_label(
            f"{name} (AUC = {metrics['ROC AUC']:.4f})"
        )

    results_df = pd.DataFrame(results)

    print("\nValidation results")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        ARTIFACTS_DIR / "metrics.csv",
        index=False
    )

    fig_cm.tight_layout()
    fig_cm.savefig(
        ARTIFACTS_DIR / "confusion_matrices.png",
        dpi=180,
        bbox_inches="tight"
    )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random classifier"
    )

    ax_roc.set_title("ROC Curve Comparison")
    ax_roc.legend()

    fig_roc.savefig(
        ARTIFACTS_DIR / "roc_curves.png",
        dpi=180,
        bbox_inches="tight"
    )

    metrics_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC AUC",
    ]

    ax_metrics = (
        results_df
        .set_index("Model")[metrics_columns]
        .T
        .plot(kind="bar", figsize=(10, 6), rot=0)
    )

    ax_metrics.set_title("Model Evaluation")
    ax_metrics.set_ylabel("Score")
    ax_metrics.set_ylim(0, 1.05)

    ax_metrics.figure.savefig(
        ARTIFACTS_DIR / "model_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    # Prioritize detection of anomalous connections.
    best_result = results_df.sort_values(
        ["Recall", "F1-score"],
        ascending=False
    ).iloc[0]

    best_name = best_result["Model"]

    joblib.dump(
        models[best_name],
        ARTIFACTS_DIR / "best_model.joblib"
    )

    print("\nSelected model:", best_name)
    print("Model saved successfully.")
    print("Reports saved in:", ARTIFACTS_DIR)

    plt.close("all")


if __name__ == "__main__":
    main()
