import csv
import json
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files, no window
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "iris.csv"
MODEL_PATH = PROJECT_ROOT / "app" / "model.joblib"
META_PATH = PROJECT_ROOT / "app" / "model_meta.json"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

# MLflow saves sklearn models with skops, which refuses unknown internal classes.
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",                      # Random Forest trees
    "sklearn.calibration._CalibratedClassifier",    # SVM probability wrapper
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.neighbors._kd_tree.KDTree",            # KNN neighbour search
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
]

# Each model logs only its own meaningful parameters
MODEL_PARAMS = {
    "Random Forest": {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE},
    "Logistic Regression": {"C": 1.0, "max_iter": 200, "random_state": RANDOM_STATE},
    "SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "calibration": "sigmoid"},
    "KNN": {"n_neighbors": 5, "weights": "uniform"},
}


def load_local_iris():
    with DATA_PATH.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader)
        target_names = header[2:5]

        X, y = [], []
        for row in reader:
            if not row:
                continue
            X.append([float(value) for value in row[:4]])
            y.append(int(row[4]))

    return X, y, target_names


def load_data():
    if DATA_PATH.is_file():
        print("Dataset:", DATA_PATH)
        return load_local_iris()

    iris = load_iris()
    print("Dataset: scikit-learn built-in Iris dataset")
    return iris.data.tolist(), iris.target.tolist(), iris.target_names.tolist()


def split_data(X, y):
    # 60% train / 20% validation / 20% test, identical on every run
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_model(name, params):
    # Random Forest doesn't need scaling; the others get scaler + classifier in one Pipeline
    if name == "Random Forest":
        return RandomForestClassifier(**params)

    if name == "Logistic Regression":
        classifier = LogisticRegression(**params)
    elif name == "SVM":
        svc_params = {k: v for k, v in params.items() if k != "calibration"}
        classifier = CalibratedClassifierCV(
            SVC(**svc_params), method=params["calibration"], ensemble=False
        )
    elif name == "KNN":
        classifier = KNeighborsClassifier(**params)
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])


def evaluate(model, X_val, y_val):
    y_pred = model.predict(X_val)
    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "f1_macro": f1_score(y_val, y_pred, average="macro"),
        "precision_macro": precision_score(y_val, y_pred, average="macro"),
        "recall_macro": recall_score(y_val, y_pred, average="macro"),
    }
    # ROC-AUC needs class probabilities, not just labels
    if hasattr(model, "predict_proba"):
        metrics["roc_auc_ovr"] = roc_auc_score(
            y_val, model.predict_proba(X_val), multi_class="ovr", average="macro"
        )
    return metrics, y_pred

def log_artifacts(name, model, y_val, y_pred, target_names):
    # Fresh temp folder per run, so files from different models never overwrite each other
    file_stem = name.lower().replace(" ", "_")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_val, y_pred, display_labels=target_names, ax=ax, colorbar=False
        )
        ax.set_title(f"{name} - validation confusion matrix")
        fig.tight_layout()
        cm_path = tmp / f"confusion_matrix_{file_stem}.png"
        fig.savefig(cm_path)
        plt.close(fig)

        report_path = tmp / f"classification_report_{file_stem}.txt"
        report_path.write_text(
            classification_report(y_val, y_pred, target_names=target_names),
            encoding="utf-8",
        )

        joblib_path = tmp / f"{file_stem}.joblib"
        joblib.dump(model, joblib_path)

        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(str(joblib_path))


def train_and_log(name, params, X_train, X_val, y_train, y_val, target_names):
    with mlflow.start_run(run_name=name) as run:
        model = build_model(name, params)
        model.fit(X_train, y_train)  # validation data never goes into fit()
        metrics, y_pred = evaluate(model, X_val, y_val)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "model_name": name,
            "version": PROJECT_VERSION,
            "eval_split": "validation",
        })
        if "roc_auc_ovr" not in metrics:
            mlflow.set_tag("roc_auc_ovr", "not_calculated")

        log_artifacts(name, model, y_val, y_pred, target_names)
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=np.array(X_train[:2]),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        print(f"{name:<20} f1_macro={metrics['f1_macro']:.3f}  "
              f"roc_auc_ovr={metrics.get('roc_auc_ovr', float('nan')):.3f}")

        return {
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        }

def selection_key(result):
        # Highest F1-macro wins; ties broken by ROC-AUC (missing AUC counts as lowest)
        return (result["metrics"]["f1_macro"], result["metrics"].get("roc_auc_ovr", -1.0))

def save_winner(best, test_metrics):
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(best["model"], MODEL_PATH)

        meta = {
            "best_model": best["name"],
            "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
            "metrics_split": "validation",
            "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
            "selection_rule": "highest f1_macro, ties broken by roc_auc_ovr",
            "mlflow_run_id": best["run_id"],
            "version": PROJECT_VERSION,
        }
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

def main():
    X, y, target_names = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Train:", len(X_train), "| Validation:", len(X_val), "| Test:", len(X_test))

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = [
        train_and_log(name, params, X_train, X_val, y_train, y_val, target_names)
        for name, params in MODEL_PARAMS.items()
    ]
    best = max(results, key=selection_key)
    print(f"\nBest model: {best['name']} "
          f"(f1_macro={best['metrics']['f1_macro']:.3f}, "
          f"roc_auc_ovr={best['metrics'].get('roc_auc_ovr', float('nan')):.3f})")

    # Test set is used once, only for the already-chosen winner
    test_metrics, _ = evaluate(best["model"], X_test, y_test)
    print("Test metrics of the winner:",
          {k: round(v, 3) for k, v in test_metrics.items()})

    save_winner(best, test_metrics)

    # Sanity check: reload the saved file and predict one flower
    loaded = joblib.load(MODEL_PATH)
    print("Reloaded model predicts:", target_names[int(loaded.predict([X_test[0]])[0])])

    # Register only the winner, after all four runs are compared
    version = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)
    print(f"Registered {REGISTERED_MODEL_NAME} version {version.version}")


if __name__ == "__main__":
    main()