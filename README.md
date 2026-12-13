# Iris Prediction App

A Streamlit app that predicts an iris flower's species from its four measurements.
The model is picked by `train_model.py`, which trains four classifiers, tracks them
in MLflow, and saves the best one to `app/model.joblib`. The app is packaged as a
Docker image, and GitHub Actions tests and publishes it on every push.

## Project layout

```
app/
  app.py            Streamlit interface
  predict.py        Loads app/model.joblib and makes a prediction
  model.joblib      Trained model used by the app (written by train_model.py)
  model_meta.json   Which model won, its metrics and MLflow run id
train_model.py      Trains, compares and saves the best model
tests/test_app.py   Prediction test (pytest)
requirements.txt        Packages for the app and tests
requirements-train.txt  Adds MLflow and matplotlib for training
Dockerfile
.github/workflows/ci.yml
```

## Run the app locally

Use a virtual environment in the project folder:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m streamlit run app/app.py
```

Open http://localhost:8501, enter the measurements (for example `5.1`, `3.5`,
`1.4`, `0.2`) and click **Predict**. The footer shows the model version, the
winning model, its MLflow run and its validation accuracy.

## Train a new model

Training needs the extra packages and a running MLflow server at
`http://127.0.0.1:5000`.

```powershell
python -m pip install -r requirements-train.txt
```

Start the MLflow server in its own terminal and leave it running:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1```

Then train:

```powershell
python train_model.py
```

The script:

1. Loads `data/iris.csv` if it exists, otherwise scikit-learn's built-in Iris data.
2. Splits it 60/20/20 into train, validation and test sets (fixed random seed).
3. Trains Random Forest, Logistic Regression, SVM and KNN, and logs each run's
   parameters, metrics, confusion matrix and classification report to the
   `iris-model-zoo` experiment.
4. Picks the model with the highest validation F1 (macro), with ROC-AUC as the
   tie-breaker, and scores only that model on the test set.
5. Saves it to `app/model.joblib` and `app/model_meta.json`, and registers it in
   MLflow as `IrisModel`.

Open http://localhost:5000 to compare the runs. Commit the new
`app/model.joblib` and `app/model_meta.json` so CI and the Docker image use them.

## Tests

```powershell
python -m pytest
```

## Docker

Build and run the image locally:

```powershell
docker build -t iris-streamlit-mlflow .
```

```powershell
docker run --rm -p 8501:8501 iris-streamlit-mlflow
```

Or run the published image:

```powershell
docker run --rm -p 8501:8501 ghcr.io/cnsltk/iris-streamlit-mlflow:latest
```

The image contains only the app and its trained model. It does not train or include
MLflow, so the footer's **Open MLflow UI** link works only if an MLflow server is
running on your machine.

## CI

`.github/workflows/ci.yml` runs on every push. It installs `requirements.txt`, runs
the tests, builds the Docker image and pushes it to
`ghcr.io/cnsltk/iris-streamlit-mlflow:latest`.
