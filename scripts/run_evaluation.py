
import argparse
from pathlib import Path

import mlflow
import pandas as pd

from src.forecasting.evaluation import rolling_origin_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Run seasonal-naive rolling-origin evaluation."
    )
    parser.add_argument(
        "--input",
        default="data/processed/hourly_features.parquet",
    )
    parser.add_argument(
        "--initial-train-hours",
        type=int,
        default=336,
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=168,
    )
    parser.add_argument(
        "--step",
        type=int,
        default=168,
    )
    args = parser.parse_args()

    input_path = PROJECT_ROOT / args.input

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = pd.read_parquet(input_path)

    required_columns = {"zone_id", "pickup_hour", "trip_count"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Use a local SQLite database for MLflow tracking.
    mlflow.set_tracking_uri(
        f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    )

    mlflow.set_experiment("harbourline-seasonal-naive")

    results = rolling_origin_evaluation(
        data,
        initial_train_hours=args.initial_train_hours,
        horizon=args.horizon,
        step=args.step,
    )

    if results.empty:
        raise ValueError("No evaluation folds were produced.")

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    report_path = reports_dir / "rolling_origin_metrics.csv"
    results.to_csv(report_path, index=False)

    with mlflow.start_run(
        run_name="seasonal-naive-rolling-origin"
    ):
        mlflow.log_params(
            {
                "model": "seasonal_naive",
                "seasonal_period_hours": 168,
                "initial_train_hours": args.initial_train_hours,
                "forecast_horizon_hours": args.horizon,
                "fold_step_hours": args.step,
                "zone_count": int(data["zone_id"].nunique()),
                "input_rows": len(data),
                "input_file": args.input,
            }
        )

        for _, row in results.iterrows():
            fold = int(row["fold"])

            metrics = {
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
                "rows_evaluated": int(row["rows_evaluated"]),
            }

            if pd.notna(row["wape"]):
                metrics["wape"] = float(row["wape"])

            mlflow.log_metrics(metrics, step=fold)

        overall_metrics = {
            f"mean_fold_{metric}": float(results[metric].mean())
            for metric in ("mae", "rmse", "wape")
            if results[metric].notna().any()
        }

        mlflow.log_metrics(overall_metrics)
        mlflow.log_artifact(str(report_path))

    print("\nRolling-origin evaluation completed.")
    print(results.to_string(index=False))
    print(f"\nResults saved to: {report_path}")
    print("MLflow tracking database: mlflow.db")
    print("MLflow experiment: harbourline-seasonal-naive")


if __name__ == "__main__":
    main()
