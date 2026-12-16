# NYC Taxi · Trip duration in minutes

[Portfolio](https://github.com/diego-mercadoc) / ML systems · [Training flow](training%20pipeline/train.py) · [Challenger](training%20pipeline/train_challenger.py) · [Prediction API](app/model/main.py) · [Streamlit UI](app/UI/main.py)

A passenger enters a pickup zone, a drop-off zone and an estimated trip distance. The API combines the zone IDs into a route feature and returns an estimated duration in minutes.

```mermaid
flowchart LR
    A[Green taxi trips] --> B[Prefect training flow]
    B --> C[Hyperopt and XGBoost]
    C --> D[MLflow registry]
    D --> E[FastAPI]
    F[Streamlit] -->|Trip inputs| E
    E -->|Minutes| F
```

## What to inspect

1. **Define the target.** The training flow derives duration from pickup and drop-off timestamps, then retains trips from 1 to 60 minutes. Predictions outside that range deserve extra scrutiny.
2. **Compare models.** Training and validation use separate monthly files. Hyperopt searches XGBoost settings using RMSE. A second Prefect flow trains a challenger.
3. **Serve a prediction.** The API resolves the `champion` alias in MLflow. The UI posts the three values below to `/predict`.

```json
{"PULocationID": "74", "DOLocationID": "75", "trip_distance": 1.8}
```

## Reproducibility notes

The scripts expect local NYC green taxi Parquet files and access to a DagsHub MLflow registry. Review the tracking URI and artifact permissions before running. The training flow can update the champion alias, so use a registry you control.

The serving code looks up the preprocessor by experiment RMSE and the estimator by model alias. Those two lookups can drift after a promotion. A useful next test would load both artifacts from the same run and verify the feature order before serving traffic.
