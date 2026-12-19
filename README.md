
# Network Intrusion Detection — Machine Learning & Big Data

![CI](https://github.com/marialenakrxl/network-intrusion-detection-ml/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning pipeline for binary network traffic classification, combining data quality validation, supervised learning, exploratory clustering, PySpark analytics, batch inference, and automated software testing.

## Key Results

- 99.76% Decision Tree validation accuracy
- 99.79% anomaly recall
- 99.74% F1-score
- 22,544 records processed through batch inference
- 18 automated tests passed locally

## Technologies

- Python 3.14
- Pandas and NumPy
- Scikit-learn
- PySpark
- Matplotlib and Seaborn
- Jupyter Notebook
- Joblib
- Pytest
- GitHub Actions

## Pipeline Architecture

```mermaid
flowchart TD
    A[Labeled network data] --> B[Schema and data quality validation]
    B --> C[Stratified train-validation split]
    C --> D[Training-only preprocessing]
    D --> E[Model training]
    E --> F[Model evaluation]
    F --> G[Model selection and persistence]
    H[Unlabeled network data] --> I[Batch inference]
    G --> I
    I --> J[Prediction CSV]
    A --> K[PySpark analytics]
```

## Dataset

The project uses the Network Intrusion Detection dataset from Kaggle.

| Dataset | Records | Features |
|---|---:|---:|
| Original labeled dataset | 25,192 | 41 |
| Cleaned labeled dataset | 25,190 | 41 |
| Unlabeled dataset | 22,544 | 41 |

See [dataset preparation instructions](data/README.md).

The raw CSV files are not included because redistribution permission has not been verified.

## Data Quality and Preprocessing

- Explicit feature schema validation
- Missing and non-finite value detection
- Invalid categorical value detection
- Duplicate record detection
- Removal of two conflicting labeled records
- Stratified 80/20 train-validation split
- One-hot encoding fitted exclusively on training data
- Handling of unseen categorical values during inference
- Reusable scikit-learn preprocessing and model pipelines

## Machine Learning Models

### Supervised Learning

- Gaussian Naive Bayes
- Decision Tree

### Exploratory Unsupervised Learning

- K-Means clustering
- PCA visualization

The clustering experiment is exploratory and does not treat cluster identifiers as ground-truth intrusion labels.

## Model Evaluation

The models were evaluated on an internal validation set of 5,038 records.

| Metric | Gaussian Naive Bayes | Decision Tree |
|---|---:|---:|
| Accuracy | 72.13% | **99.76%** |
| Precision | 99.17% | **99.70%** |
| Recall | 40.55% | **99.79%** |
| F1-score | 57.56% | **99.74%** |
| ROC AUC | 0.9815 | **0.9976** |
| False Negatives | 1,396 | **5** |
| False Positives | 8 | **7** |

Recall for the anomaly class was prioritized during model selection to reduce missed anomalous connections.

### Model Comparison

![Model comparison](docs/figures/model_comparison.png)

### Confusion Matrices

![Confusion matrices](docs/figures/confusion_matrices.png)

### ROC Curves

![ROC curves](docs/figures/roc_curves.png)

## Batch Inference

The selected Decision Tree pipeline was serialized with Joblib and applied to the unlabeled dataset.

| Predicted Class | Records |
|---|---:|
| Normal | 13,044 |
| Anomaly | 9,500 |
| Total | 22,544 |

The batch prediction script exports record identifiers, predicted classes, and anomaly scores to CSV.

These are model predictions, not independently verified intrusion events.

## PySpark Analytics

Apache Spark is used in local mode for:

- CSV ingestion and schema inspection
- Class distribution analysis
- Protocol-level aggregations
- Service-level aggregations
- Anomaly rate calculations
- Export of aggregate reports

The supervised models are trained with scikit-learn, not distributed Spark ML.

## Software Quality and Automated Testing

The project includes 18 automated tests covering:

- Feature schema validation
- Missing, invalid and non-finite values
- Duplicate and conflicting records
- Target encoding
- Unseen categorical values
- Batch prediction behavior
- Model serialization
- Classification metric correctness

GitHub Actions is configured to run the test suite automatically using synthetic test data.

## Installation

```bash
git clone https://github.com/marialenakrxl/network-intrusion-detection-ml.git
cd network-intrusion-detection-ml

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Download the datasets according to the instructions in `data/README.md`.

### Data Validation

```bash
python -m src.preprocessing
```

### Model Training and Evaluation

```bash
python -m src.train
```

### Batch Prediction

```bash
python -m src.predict
```

### PySpark Analytics

Java 17 or 21 is required.

```bash
python -m pip install -r requirements-spark.txt
python -m src.spark_analysis
```

For WSL, set `SPARK_LOCAL_IP=127.0.0.1` if necessary.

### Automated Tests

```bash
python -m pytest -v
```

## Repository Structure

```text
network-intrusion-detection-ml/
├── .github/workflows/ci.yml
├── data/
│   └── README.md
├── docs/figures/
├── notebooks/
│   └── network_intrusion_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── spark_analysis.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── requirements-spark.txt
└── README.md
```

## Limitations

The reported metrics describe an internal validation split of an experimental dataset. They do not establish generalization to independent datasets or production network traffic.

The unlabeled dataset cannot be used to calculate classification accuracy without ground-truth labels. Model probability calibration has not been evaluated.

## Academic Context

Originally developed as coursework for Large-Scale Data Management at the University of West Attica.

Subsequently extended through AI-assisted portfolio refinement, reusable ML pipelines, data quality improvements, batch inference, automated testing, and CI configuration.

**Author:** Maria-Eleni Karachaliou