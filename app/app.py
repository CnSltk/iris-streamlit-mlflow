import json
from pathlib import Path

import streamlit as st

from predict import predict


META_PATH = Path(__file__).resolve().parent / "model_meta.json"
MLFLOW_UI_URL = "http://localhost:5000"


def load_meta():
    if not META_PATH.is_file():
        return None
    return json.loads(META_PATH.read_text(encoding="utf-8"))


st.title("Iris")
st.write(
    "Enter an iris flower's four measurements in centimeters, then click "
    "Predict to see its predicted species."
)

sepal_length = st.number_input(
    "Sepal length (cm)", min_value=0.0, value=5.1, step=0.1, format="%.1f"
)
sepal_width = st.number_input(
    "Sepal width (cm)", min_value=0.0, value=3.5, step=0.1, format="%.1f"
)
petal_length = st.number_input(
    "Petal length (cm)", min_value=0.0, value=1.4, step=0.1, format="%.1f"
)
petal_width = st.number_input(
    "Petal width (cm)", min_value=0.0, value=0.2, step=0.1, format="%.1f"
)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species}")

# Footer: which model is in use, read from the file train_model.py wrote
st.divider()
meta = load_meta()
if meta is None:
    st.caption("Model metadata not found. Run `python train_model.py` first.")
else:
    st.caption(f"**Version:** {meta['version']}")
    st.caption(f"**Best model:** {meta['best_model']}")
    st.caption(f"**MLflow run:** `{meta['mlflow_run_id']}`")
    st.caption(f"**Accuracy (validation):** {meta['metrics']['accuracy']:.3f}")
    st.markdown(f"[Open MLflow UI]({MLFLOW_UI_URL})")