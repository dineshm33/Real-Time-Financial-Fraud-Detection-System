
from pathlib import Path
import json
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_recall_curve,
    f1_score
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "amount",
    "hour",
    "distance_from_home_km",
    "failed_attempts_24h",
    "merchant_risk",
    "is_international"
]


def make_dataset(n=20000, seed=42):
    rng = np.random.default_rng(seed)

    amount = np.clip(
        rng.lognormal(6.0, 1.1, n), 10, 200000
    )
    hour = rng.integers(0, 24, n)
    distance = np.clip(
        rng.exponential(35, n), 0, 1500
    )
    failed = np.clip(
        rng.poisson(0.25, n), 0, 8
    )
    merchant_risk = rng.beta(2, 8, n)
    international = rng.binomial(1, 0.08, n)

    raw = (
        (amount > 50000) * 1.1
        + (distance > 250) * 1.4
        + (failed >= 2) * 1.5
        + (merchant_risk > 0.65) * 1.2
        + international * 0.8
        + ((hour <= 4) | (hour >= 23)) * 0.35
    )

    probability = 1 / (1 + np.exp(-(raw - 2.8)))
    labels = rng.binomial(1, probability)

    X = np.column_stack([
        amount,
        hour,
        distance,
        failed,
        merchant_risk,
        international
    ])

    return X, labels


def main():
    X, y = make_dataset()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    best_model = None
    best_name = None
    best_score = -1

    for name, model in candidates.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_prob)

        print(f"{name} validation PR-AUC: {score:.4f}")

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    val_prob = best_model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, val_prob
    )

    if len(thresholds):
        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-12)
        )
        best_index = int(np.argmax(f1_values))
        threshold = float(thresholds[best_index])
    else:
        threshold = 0.5

    test_prob = best_model.predict_proba(X_test)[:, 1]
    predictions = (test_prob >= threshold).astype(int)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_test, predictions)

    metrics = {
        "dataset": "Synthetic demonstration data",
        "model": best_name,
        "threshold": threshold,
        "validation_pr_auc": float(best_score),
        "test_accuracy": float(np.mean(predictions == y_test)),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_pr_auc": float(
            average_precision_score(y_test, test_prob)
        ),
        "test_f1": float(f1_score(y_test, predictions)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    joblib.dump(
        {
            "model": best_model,
            "features": FEATURES,
            "threshold": threshold,
            "model_name": best_name
        },
        MODEL_DIR / "fraud_model.joblib"
    )

    with open(REPORT_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== FINAL TEST RESULTS ==========")
    print("Selected model:", best_name)
    print("Decision threshold:", round(threshold, 4))
    print(classification_report(
        y_test, predictions, zero_division=0
    ))
    print("Confusion matrix:")
    print(matrix)
    print("ROC-AUC:", round(metrics["test_roc_auc"], 4))
    print("PR-AUC:", round(metrics["test_pr_auc"], 4))
    print("F1-score:", round(metrics["test_f1"], 4))

    print("\nModel saved:", MODEL_DIR / "fraud_model.joblib")
    print("Metrics saved:", REPORT_DIR / "metrics.json")
    print("\nNOTE: This is a synthetic-data educational prototype.")


if __name__ == "__main__":
    main()
