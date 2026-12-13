from pathlib import Path

import joblib


CLASS_NAMES = ("Setosa", "Versicolor", "Virginica")
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run python train_model.py from the project root first."
    )

model = joblib.load(MODEL_PATH)


def predict(features):
    features = list(features)
    if len(features) != 4:
        raise ValueError("Exactly four Iris measurements are required.")

    sample = [features]
    predicted_label = int(model.predict(sample)[0])
    return CLASS_NAMES[predicted_label]
