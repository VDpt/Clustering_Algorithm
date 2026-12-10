"""Shared data loading, preprocessing, evaluation, and output utilities."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "students.csv"
RESULTS_DIR = ROOT / "results"

ID_COLUMN = "student_id"
FEATURES = [
    "attendance_rate",
    "assignment_submission_rate",
    "lms_sessions_per_week",
    "assessment_average",
]


def load_data():
    """Load the dataset and return the original frame and standardized features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Place students.csv in the data folder."
        )

    df = pd.read_csv(DATA_PATH)
    required = [ID_COLUMN, *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Required columns contain missing values. Clean the data first.")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("student_id values must be unique.")
    X = df[FEATURES].astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Feature columns must contain only finite numeric values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled


def evaluate_labels(X, labels):
    """Return cluster count, noise count, and a valid silhouette score if possible."""
    labels = np.asarray(labels)
    non_noise = labels != -1
    kept_labels = labels[non_noise]
    kept_X = np.asarray(X)[non_noise]
    unique_clusters = np.unique(kept_labels)

    score = np.nan
    if 2 <= len(unique_clusters) < len(kept_labels):
        score = float(silhouette_score(kept_X, kept_labels))

    return {
        "number_of_clusters": int(len(unique_clusters)),
        "noise_points": int(np.sum(labels == -1)),
        "silhouette_score": score,
    }


def save_labels(df, labels, algorithm_name, X=None):
    """Save row-level cluster assignments and return a compact evaluation record."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = df[[ID_COLUMN]].copy()
    result["cluster"] = np.asarray(labels, dtype=int)
    output = RESULTS_DIR / f"{algorithm_name}_assignments.csv"
    result.to_csv(output, index=False)

    counts = result["cluster"].value_counts().sort_index()
    print(f"\n{algorithm_name} cluster counts:")
    print(counts.to_string())
    print(f"Saved assignments to: {output}")

    metrics = evaluate_labels(X, labels) if X is not None else {}
    return {"algorithm": algorithm_name, **metrics}


def save_cluster_profiles(df, labels, algorithm_name):
    """Save original-scale feature averages for each cluster."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    work = df[FEATURES].copy()
    work["cluster"] = np.asarray(labels, dtype=int)
    profiles = work.groupby("cluster")[FEATURES].mean().round(2)
    output = RESULTS_DIR / f"{algorithm_name}_profiles.csv"
    profiles.to_csv(output)
    return profiles
