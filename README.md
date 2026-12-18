# Wine quality prediction

Train a random forest on numeric CSV data and compare its predictions with held-out quality scores in MLflow.

## Local setup

Run from the repository root in a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The repository tracks the sample CSV through DVC. The checked-in `.dvc` pointer contains metadata only. If you have access to the dataset and a configured DVC remote, run `dvc pull data/wine_sample.csv.dvc` with DVC installed. Otherwise, supply your own CSV with numeric features and a numeric target.

## Run without a tracking server

Use a local SQLite database so the script does not need its default MLflow endpoint on port 7006. Replace the CSV path with your dataset.

```sh
export MLFLOW_TRACKING_URI="sqlite:///$PWD/wine-runs.db"
python train.py --csv /path/to/wine.csv --target quality --run baseline
python train.py --csv /path/to/wine.csv --target quality --run deeper --max-depth 10
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI" --host 127.0.0.1 --port 5000
```

Open [MLflow](http://127.0.0.1:5000) and select the **wine-prediction** experiment. Compare RMSE (lower is better) and R² (higher is better). Both runs use the same seed of 42 and reserve 20% of rows for testing. Use enough rows for at least two test observations so R² is defined.

The script logs training parameters, row counts and metrics. It does not save a trained model. Keep the local database and any private input data out of version control.
