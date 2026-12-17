"""Train and save the Random Forest machine-failure classifier."""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from common import (
    DATASET_PATH,
    FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET,
    canonicalize_columns,
    training_frame,
    validate_dataset,
)


AI4I_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)


def download_ai4i(destination: Path = DATASET_PATH) -> Path:
    """Download the official UCI archive and extract its CSV to destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        AI4I_ZIP_URL, headers={"User-Agent": "IndustrialFailurePrediction/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        matches = [
            item for item in archive.namelist()
            if Path(item).name.lower() == "ai4i2020.csv"
        ]
        if not matches:
            raise RuntimeError("The UCI archive did not contain ai4i2020.csv.")
        with archive.open(matches[0]) as source, destination.open("wb") as target:
            target.write(source.read())
    return destination


def train_and_save(
    data: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    n_estimators: int = 300,
    max_depth: int | None = None,
    test_size: float = 0.2,
) -> dict[str, Any]:
    canonical = canonicalize_columns(data)
    issues = validate_dataset(canonical)
    if issues:
        raise ValueError(" ".join(issues))

    x, y = training_frame(canonical)
    if len(x) < 10:
        raise ValueError(
            f"Only {len(x)} complete labeled rows are available; at least 10 are required."
        )
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError(
            "Training requires both normal and failure labels, with at least two "
            "complete examples of each."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["machine_type"]),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    classes = list(pipeline.named_steps["classifier"].classes_)
    pos_idx = classes.index(1)
    probabilities = pipeline.predict_proba(x_test)[:, pos_idx]
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, probabilities)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "test_records": int(len(y_test)),
        "train_records": int(len(y_train)),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": pr_prec.tolist(), "recall": pr_rec.tolist()},
        "test_labels": y_test.astype(int).tolist(),
        "test_probabilities": probabilities.tolist(),
    }
    bundle = {
        "pipeline": pipeline,
        "features": FEATURES,
        "target": TARGET,
        "metrics": metrics,
        "params": {
            "n_estimators": int(n_estimators),
            "max_depth": max_depth,
            "test_size": float(test_size),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_records": int(len(x)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help=f"CSV path (default: {DATASET_PATH})",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the official AI4I dataset if the selected CSV is missing.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Output model path (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        if not args.download:
            parser.error(
                f"Dataset not found: {args.dataset}. Add ai4i2020.csv or pass --download."
            )
        print(f"Downloading official AI4I dataset to {args.dataset} ...")
        download_ai4i(args.dataset)

    raw = pd.read_csv(args.dataset)
    bundle = train_and_save(raw, args.model)
    metrics = bundle["metrics"]
    print(f"Saved model: {args.model}")
    print(f"Training records: {bundle['training_records']:,}")
    print(f"Train/test rows: {metrics['train_records']:,}/{metrics['test_records']:,}")
    print(
        "Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | "
        "Recall: {recall:.4f} | F1: {f1:.4f}".format(**metrics)
    )
    print("Confusion matrix [actual rows 0,1; predicted columns 0,1]:")
    print(metrics["confusion_matrix"])
    print("Model features: " + ", ".join(FEATURES))
    print("Failure-type columns are excluded from model inputs.")


if __name__ == "__main__":
    main()
