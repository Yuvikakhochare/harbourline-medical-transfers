
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.forecasting.evaluation import (
    calculate_metrics,
    seasonal_naive_forecast,
)
from src.forecasting.flight_arrivals import (
    build_flight_arrivals_for_forecast,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = PROJECT_ROOT / "data/processed/hourly_features.parquet"
FLIGHT_ARRIVALS_CSV = PROJECT_ROOT / "data/raw/flight_arrivals_synthetic.csv"

SEED = 42
INITIAL_TRAIN_HOURS = 245
HORIZON = 168
STEP = 168
SEASONAL_PERIOD = 168

EXPERIMENT_NAME = "harbourline-model-backtesting-origin-aware"
REPORTS_DIR = PROJECT_ROOT / "reports" / "model_backtesting_origin_aware"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "model_backtesting_origin_aware"

REQUIRED_COLUMNS = {
    "zone_id",
    "pickup_hour",
    "trip_count",
    "lag_168",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "is_public_holiday",
    "scheduled_arrivals",
    "has_scheduled_arrivals",
}

NUMERIC_FEATURES = [
    "lag_168",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "is_public_holiday",
    "scheduled_arrivals",
    "has_scheduled_arrivals",
]

FLIGHT_FEATURES = {
    "scheduled_arrivals",
    "has_scheduled_arrivals",
}


def file_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def add_test_lag168(
    test: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Build the test seasonal lag using observations before forecast origin."""
    result = test.copy()

    lookup = history.set_index(
        ["zone_id", "pickup_hour"]
    )["trip_count"]

    source_index = pd.MultiIndex.from_arrays(
        [
            result["zone_id"],
            result["pickup_hour"]
            - pd.Timedelta(hours=SEASONAL_PERIOD),
        ],
        names=["zone_id", "pickup_hour"],
    )

    result["lag_168"] = lookup.reindex(source_index).to_numpy()

    return result


def add_origin_aware_flight_features(
    test: pd.DataFrame,
    forecast_origin: pd.Timestamp,
) -> pd.DataFrame:
    """
    Add flight schedules that were available at this forecast origin.

    A schedule is eligible only if its availability timestamp is
    at or before the forecast origin.
    """
    if not FLIGHT_ARRIVALS_CSV.exists():
        raise FileNotFoundError(
            f"Flight-arrival CSV not found: {FLIGHT_ARRIVALS_CSV}"
        )

    arrivals = build_flight_arrivals_for_forecast(
        str(FLIGHT_ARRIVALS_CSV),
        forecast_origin=forecast_origin,
        horizon=HORIZON,
    )

    result = test.drop(
        columns=[
            "scheduled_arrivals",
            "has_scheduled_arrivals",
        ],
        errors="ignore",
    ).merge(
        arrivals,
        on=["zone_id", "pickup_hour"],
        how="left",
        validate="one_to_one",
    )

    if "scheduled_arrivals" not in result.columns:
        raise ValueError(
            "Flight-arrival function did not return "
            "'scheduled_arrivals'. Check flight_arrivals.py."
        )

    result["scheduled_arrivals"] = (
        result["scheduled_arrivals"]
        .fillna(0)
        .astype(int)
    )

    result["has_scheduled_arrivals"] = (
        result["scheduled_arrivals"] > 0
    ).astype(int)

    return result


def make_design_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    include_flight_features: bool = True,
):
    """Create aligned numeric and zone one-hot encoded matrices."""
    combined = pd.concat(
        [train, test],
        ignore_index=True,
    )

    zone_dummies = pd.get_dummies(
        combined["zone_id"].astype(str),
        prefix="zone",
        dtype=float,
    )

    numeric_features = NUMERIC_FEATURES.copy()

    if not include_flight_features:
        numeric_features = [
            column
            for column in numeric_features
            if column not in FLIGHT_FEATURES
        ]

    numeric = combined[numeric_features].astype(float)
    numeric = numeric.reset_index(drop=True)

    design = pd.concat(
        [numeric, zone_dummies],
        axis=1,
    )

    x_train = design.iloc[: len(train)].copy()
    x_test = design.iloc[len(train) :].copy()

    x_train = sm.add_constant(
        x_train,
        has_constant="add",
    )
    x_test = sm.add_constant(
        x_test,
        has_constant="add",
    )

    return x_train, x_test


def zone_groups(train: pd.DataFrame) -> dict[int, str]:
    """Create demand-volume groups using training data only."""
    means = train.groupby("zone_id")["trip_count"].mean()
    ranked = means.rank(method="first")

    groups = pd.qcut(
        ranked,
        q=3,
        labels=["low", "medium", "high"],
    )

    return groups.astype(str).to_dict()


def add_segments(
    frame: pd.DataFrame,
    groups: dict[int, str],
) -> pd.DataFrame:
    """Add zone-demand groups and hour bands."""
    result = frame.copy()

    result["zone_group"] = (
        result["zone_id"]
        .map(groups)
        .fillna("unknown")
    )

    result["hour_band"] = pd.cut(
        result["hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=[
            "overnight",
            "morning",
            "afternoon",
            "evening",
        ],
    ).astype(str)

    return result


def metric_row(
    frame: pd.DataFrame,
    model_name: str,
    fold: int,
    segment_type: str,
    segment: str,
):
    metrics = calculate_metrics(
        frame["actual"],
        frame["prediction"],
    )

    return {
        "model": model_name,
        "fold": fold,
        "segment_type": segment_type,
        "segment": segment,
        "rows": len(frame),
        **metrics,
    }


def evaluate_segments(
    predictions: pd.DataFrame,
    model_name: str,
    fold: int,
):
    """Calculate overall, zone-group and hour-band metrics."""
    rows = [
        metric_row(
            predictions,
            model_name,
            fold,
            "overall",
            "all",
        )
    ]

    for column, segment_type in [
        ("zone_group", "zone_group"),
        ("hour_band", "hour_band"),
    ]:
        for segment, group in predictions.groupby(
            column,
            observed=True,
        ):
            rows.append(
                metric_row(
                    group,
                    model_name,
                    fold,
                    segment_type,
                    str(segment),
                )
            )

    return rows


def fit_predict(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    include_flight_features: bool = True,
):
    """Train one model and generate forecasts."""
    train_model = train.dropna(
        subset=["lag_168"]
    ).copy()

    test_model = test.dropna(
        subset=["lag_168"]
    ).copy()

    if train_model.empty or test_model.empty:
        raise ValueError(
            "No rows remain after requiring a valid 168-hour lag."
        )

    x_train, x_test = make_design_matrices(
        train_model,
        test_model,
        include_flight_features=include_flight_features,
    )

    y_train = train_model["trip_count"].astype(float)

    if model_name == "lightgbm":
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(x_train, y_train)
        prediction = model.predict(x_test)

    elif model_name == "statsmodels_poisson_glm":
        y_train = y_train.reset_index(drop=True)
        x_train = x_train.reset_index(drop=True)
        x_test = x_test.reset_index(drop=True)

        model = sm.GLM(
            y_train,
            x_train,
            family=sm.families.Poisson(),
        ).fit(maxiter=100)

        prediction = model.predict(x_test)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    output = test_model[
        [
            "zone_id",
            "pickup_hour",
            "hour",
            "trip_count",
        ]
    ].copy()

    output = output.rename(
        columns={"trip_count": "actual"}
    )

    output["prediction"] = np.maximum(
        np.asarray(prediction, dtype=float),
        0.0,
    )

    return model, output


def log_model_artifact(
    model,
    model_name: str,
    artifact_dir: Path,
):
    """Save and log a trained model artifact."""
    artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if model_name == "lightgbm":
        path = artifact_dir / "lightgbm_model.joblib"
        joblib.dump(model, path)

    elif model_name == "statsmodels_poisson_glm":
        path = artifact_dir / "statsmodels_poisson_glm.pkl"

        with path.open("wb") as handle:
            pickle.dump(model, handle)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    mlflow.log_artifact(
        str(path),
        artifact_path="model",
    )

    return path


def log_metrics_to_mlflow(
    predictions: pd.DataFrame,
    model_name: str,
    fold_number: int,
):
    """Log overall and segmented metrics to the active MLflow run."""
    segment_rows = evaluate_segments(
        predictions,
        model_name,
        fold_number,
    )

    for row in segment_rows:
        if row["segment_type"] == "overall":
            prefix = "overall"
        else:
            prefix = (
                f"{row['segment_type']}_{row['segment']}"
            )

        mlflow.log_metrics(
            {
                f"{prefix}_{key}": float(value)
                for key, value in row.items()
                if key in {"mae", "rmse", "wape"}
                and np.isfinite(value)
            }
        )


def main():
    input_path = DEFAULT_INPUT

    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {input_path}"
        )

    if not FLIGHT_ARRIVALS_CSV.exists():
        raise FileNotFoundError(
            f"Flight-arrival CSV not found: {FLIGHT_ARRIVALS_CSV}"
        )

    data = pd.read_parquet(input_path)

    missing = REQUIRED_COLUMNS - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data["pickup_hour"] = pd.to_datetime(
        data["pickup_hour"]
    )

    data = data.sort_values(
        ["pickup_hour", "zone_id"]
    ).reset_index(drop=True)

    hours = pd.DatetimeIndex(
        sorted(data["pickup_hour"].unique())
    )

    if len(hours) > 1:
        differences = hours.to_series().diff().dropna()

        if not (
            differences == pd.Timedelta(hours=1)
        ).all():
            raise ValueError(
                "pickup_hour must contain consecutive "
                "hourly timestamps; gaps were found."
            )

    required_hours = (
        INITIAL_TRAIN_HOURS + 3 * HORIZON
    )

    if len(hours) < required_hours:
        raise ValueError(
            f"Need at least {required_hours} timestamps "
            f"for 3 folds; found {len(hours)}."
        )

    if len(hours) != required_hours:
        print(
            f"NOTE: using the first {required_hours} "
            f"of {len(hours)} timestamps for exactly "
            "three fixed 168-hour folds."
        )

    data_version = file_sha256(input_path)

    tracking_db = PROJECT_ROOT / "mlflow.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{tracking_db.as_posix()}"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    reports_dir = REPORTS_DIR
    artifacts_dir = ARTIFACTS_DIR

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_predictions = []
    all_metrics = []
    flight_impact_rows = []
    model_artifact_references = []

    model_names = [
        "lightgbm",
        "statsmodels_poisson_glm",
    ]

    for fold_number in range(1, 4):
        print(f"\nStarting fold {fold_number}...")

        start_index = (
            INITIAL_TRAIN_HOURS
            + (fold_number - 1) * STEP
        )

        forecast_hours = hours[
            start_index : start_index + HORIZON
        ]

        forecast_start = forecast_hours[0]

        history = data[
            data["pickup_hour"] < forecast_start
        ].copy()

        test = data[
            data["pickup_hour"].isin(forecast_hours)
        ].copy()

        test = add_test_lag168(
            test,
            history,
        )

        # Replace historical flight values in the test set
        # with schedules actually known at this fold's origin.
        test = add_origin_aware_flight_features(
            test,
            forecast_origin=forecast_start,
        )

        groups = zone_groups(history)

        # --------------------------------------------------
        # Seasonal-naive baseline
        # --------------------------------------------------

        baseline = seasonal_naive_forecast(
            history,
            forecast_start,
            horizon=HORIZON,
            seasonal_period=SEASONAL_PERIOD,
        )

        baseline = baseline.merge(
            test[
                [
                    "zone_id",
                    "pickup_hour",
                    "trip_count",
                    "hour",
                ]
            ],
            on=["zone_id", "pickup_hour"],
            how="inner",
            validate="one_to_one",
        )

        baseline = baseline.rename(
            columns={
                "trip_count": "actual",
                "y_pred": "prediction",
            }
        )

        baseline = baseline.dropna(
            subset=["actual", "prediction"]
        )

        baseline["prediction"] = (
            baseline["prediction"].clip(lower=0)
        )

        baseline = add_segments(
            baseline,
            groups,
        )

        fold_predictions = [
            ("seasonal_naive", baseline)
        ]

        # --------------------------------------------------
        # Train and evaluate the two model families
        # --------------------------------------------------

        for model_name in model_names:
            print(
                f"Fold {fold_number}: training {model_name}..."
            )

            model, predictions = fit_predict(
                model_name,
                history,
                test,
                include_flight_features=True,
            )

            predictions = add_segments(
                predictions,
                groups,
            )

            fold_predictions.append(
                (model_name, predictions)
            )

            # Main model MLflow run.
            run_name = (
                f"{model_name}-origin-aware-fold-{fold_number}"
            )

            with mlflow.start_run(
                run_name=run_name
            ):
                mlflow.log_params(
                    {
                        "model": model_name,
                        "fold": fold_number,
                        "seed": SEED,
                        "data_version_sha256": data_version,
                        "initial_train_hours": INITIAL_TRAIN_HOURS,
                        "training_hours_at_origin": int(
                            history["pickup_hour"].nunique()
                        ),
                        "forecast_horizon_hours": HORIZON,
                        "forecast_origin": str(forecast_start),
                        "zone_count": int(
                            history["zone_id"].nunique()
                        ),
                        "feature_set": ",".join(
                            NUMERIC_FEATURES + ["zone_id"]
                        ),
                        "flight_schedule_features_included": True,
                        "flight_schedule_availability_rule": (
                            "schedule_available_at <= forecast_origin"
                        ),
                    }
                )

                log_metrics_to_mlflow(
                    predictions,
                    model_name,
                    fold_number,
                )

                model_path = log_model_artifact(
                    model,
                    model_name,
                    artifacts_dir / f"fold_{fold_number}",
                )

                model_artifact_references.append(
                    {
                        "model": model_name,
                        "fold": fold_number,
                        "feature_set": "with_flight_features",
                        "artifact_path": str(
                            model_path.relative_to(PROJECT_ROOT)
                        ),
                    }
                )

                prediction_path = (
                    reports_dir
                    / f"{model_name}_fold_{fold_number}_predictions.csv"
                )

                predictions.to_csv(
                    prediction_path,
                    index=False,
                )

                mlflow.log_artifact(
                    str(prediction_path),
                    artifact_path="predictions",
                )

                mlflow.set_tag(
                    "data_version",
                    data_version,
                )

                mlflow.set_tag(
                    "model_artifact",
                    str(model_path.relative_to(PROJECT_ROOT)),
                )

            # --------------------------------------------------
            # CR-2 provisional flight-feature ablation
            # --------------------------------------------------

            print(
                f"Fold {fold_number}: running "
                f"{model_name} without flight features..."
            )

            no_flight_model, no_flight_predictions = fit_predict(
                model_name,
                history,
                test,
                include_flight_features=False,
            )

            with_flight_metrics = calculate_metrics(
                predictions["actual"],
                predictions["prediction"],
            )

            without_flight_metrics = calculate_metrics(
                no_flight_predictions["actual"],
                no_flight_predictions["prediction"],
            )

            impact_row = {
                "model": model_name,
                "fold": fold_number,
                "rows": len(predictions),
                "forecast_origin": str(forecast_start),
            }

            for metric in ["mae", "rmse", "wape"]:
                with_value = with_flight_metrics[metric]
                without_value = without_flight_metrics[metric]

                impact_row[
                    f"{metric}_with_flight_features"
                ] = with_value

                impact_row[
                    f"{metric}_without_flight_features"
                ] = without_value

                impact_row[
                    f"{metric}_change_pct"
                ] = (
                    (with_value - without_value)
                    / without_value
                    * 100
                    if without_value != 0
                    else np.nan
                )

            flight_impact_rows.append(
                impact_row
            )

            # Log the fitted model without flight features.
            with mlflow.start_run(
                run_name=(
                    f"{model_name}-without-flight-"
                    f"features-fold-{fold_number}"
                )
            ):
                mlflow.log_params(
                    {
                        "analysis": "flight_feature_ablation",
                        "model": model_name,
                        "fold": fold_number,
                        "seed": SEED,
                        "data_version_sha256": data_version,
                        "forecast_origin": str(forecast_start),
                        "forecast_horizon_hours": HORIZON,
                        "flight_schedule_features_included": False,
                        "feature_set": ",".join(
                            [
                                column
                                for column in NUMERIC_FEATURES
                                if column not in FLIGHT_FEATURES
                            ]
                            + ["zone_id"]
                        ),
                    }
                )

                ablation_model_dir = (
                    artifacts_dir
                    / f"fold_{fold_number}"
                    / f"{model_name}_without_flight_features"
                )

                ablation_model_path = log_model_artifact(
                    no_flight_model,
                    model_name,
                    ablation_model_dir,
                )

                model_artifact_references.append(
                    {
                        "model": model_name,
                        "fold": fold_number,
                        "feature_set": "without_flight_features",
                        "artifact_path": str(
                            ablation_model_path.relative_to(PROJECT_ROOT)
                        ),
                    }
                )

                mlflow.log_metrics(
                    {
                        f"without_flight_{key}": float(value)
                        for key, value in without_flight_metrics.items()
                        if np.isfinite(value)
                    }
                )

                ablation_path = (
                    reports_dir
                    / f"{model_name}_without_flight_fold_{fold_number}_predictions.csv"
                )

                no_flight_predictions.to_csv(
                    ablation_path,
                    index=False,
                )

                mlflow.log_artifact(
                    str(ablation_path),
                    artifact_path="predictions",
                )

                mlflow.set_tag(
                    "data_version",
                    data_version,
                )

                mlflow.set_tag(
                    "model_artifact",
                    str(
                        ablation_model_path.relative_to(PROJECT_ROOT)
                    ),
                )

        # --------------------------------------------------
        # Track the seasonal-naive baseline
        # --------------------------------------------------

        with mlflow.start_run(
            run_name=f"seasonal-naive-origin-aware-fold-{fold_number}"
        ):
            mlflow.log_params(
                {
                    "model": "seasonal_naive",
                    "fold": fold_number,
                    "seed": SEED,
                    "data_version_sha256": data_version,
                    "seasonal_period_hours": SEASONAL_PERIOD,
                    "forecast_horizon_hours": HORIZON,
                    "forecast_origin": str(forecast_start),
                }
            )

            log_metrics_to_mlflow(
                baseline,
                "seasonal_naive",
                fold_number,
            )

            baseline_artifact = (
                artifacts_dir
                / f"seasonal_naive_fold_{fold_number}.json"
            )

            baseline_artifact.write_text(
                json.dumps(
                    {
                        "model": "seasonal_naive",
                        "seasonal_period_hours": SEASONAL_PERIOD,
                        "forecast_horizon_hours": HORIZON,
                        "fold": fold_number,
                        "data_version_sha256": data_version,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            mlflow.log_artifact(
                str(baseline_artifact),
                artifact_path="model",
            )

            model_artifact_references.append(
                {
                    "model": "seasonal_naive",
                    "fold": fold_number,
                    "feature_set": "seasonal_lag_168",
                    "artifact_path": str(
                        baseline_artifact.relative_to(PROJECT_ROOT)
                    ),
                }
            )

            baseline_path = (
                reports_dir
                / f"seasonal_naive_fold_{fold_number}_predictions.csv"
            )

            baseline.to_csv(
                baseline_path,
                index=False,
            )

            mlflow.log_artifact(
                str(baseline_path),
                artifact_path="predictions",
            )

            mlflow.set_tag(
                "data_version",
                data_version,
            )

        # --------------------------------------------------
        # Collect fold results
        # --------------------------------------------------

        for model_name, predictions in fold_predictions:
            all_predictions.append(
                predictions.assign(
                    model=model_name,
                    fold=fold_number,
                )
            )

            all_metrics.extend(
                evaluate_segments(
                    predictions,
                    model_name,
                    fold_number,
                )
            )

        print(
            f"Fold {fold_number} completed: "
            f"train through {history['pickup_hour'].max()}, "
            f"test {forecast_hours[0]} to {forecast_hours[-1]}"
        )

    # ======================================================
    # Save combined backtesting results
    # ======================================================

    metrics_df = pd.DataFrame(all_metrics)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics_path = (
        reports_dir / "segmented_metrics.csv"
    )

    predictions_path = (
        reports_dir / "all_predictions.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # ======================================================
    # CR-2 flight-feature impact report
    # ======================================================

    flight_impact_df = pd.DataFrame(
        flight_impact_rows
    )

    impact_path = (
        reports_dir / "cr2_flight_feature_impact.csv"
    )

    flight_impact_df.to_csv(
        impact_path,
        index=False,
    )

    impact_summary = (
        flight_impact_df.groupby(
            "model",
            as_index=False,
        )
        .agg(
            mean_mae_with_flight=(
                "mae_with_flight_features",
                "mean",
            ),
            mean_mae_without_flight=(
                "mae_without_flight_features",
                "mean",
            ),
            mean_rmse_with_flight=(
                "rmse_with_flight_features",
                "mean",
            ),
            mean_rmse_without_flight=(
                "rmse_without_flight_features",
                "mean",
            ),
            mean_wape_with_flight=(
                "wape_with_flight_features",
                "mean",
            ),
            mean_wape_without_flight=(
                "wape_without_flight_features",
                "mean",
            ),
            mean_mae_change_pct=(
                "mae_change_pct",
                "mean",
            ),
            mean_rmse_change_pct=(
                "rmse_change_pct",
                "mean",
            ),
            mean_wape_change_pct=(
                "wape_change_pct",
                "mean",
            ),
        )
    )

    summary_path = (
        reports_dir
        / "cr2_flight_feature_impact_summary.csv"
    )

    impact_summary.to_csv(
        summary_path,
        index=False,
    )

    # Save model references for the CR-2 analysis.
    cr2_reference_path = (
        artifacts_dir / "cr2_model_artifact_references.json"
    )

    cr2_reference_path.write_text(
        json.dumps(
            {
                "analysis": "flight_feature_ablation",
                "data_version_sha256": data_version,
                "seed": SEED,
                "model_artifacts": model_artifact_references,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Log CR-2 summary.
    with mlflow.start_run(
        run_name="cr2-flight-feature-impact-summary"
    ):
        mlflow.log_params(
            {
                "analysis": "flight_feature_ablation",
                "fold_count": 3,
                "data_version_sha256": data_version,
                "forecast_horizon_hours": HORIZON,
                "seed": SEED,
            }
        )

        mlflow.log_artifact(
            str(impact_path)
        )

        mlflow.log_artifact(
            str(summary_path)
        )

        mlflow.log_artifact(
            str(cr2_reference_path),
            artifact_path="model_references",
        )

        cr2_metrics = {}

        for _, row in impact_summary.iterrows():
            model_key = str(row["model"]).replace("-", "_")

            metric_columns = [
                "mean_mae_with_flight",
                "mean_mae_without_flight",
                "mean_rmse_with_flight",
                "mean_rmse_without_flight",
                "mean_wape_with_flight",
                "mean_wape_without_flight",
                "mean_mae_change_pct",
                "mean_rmse_change_pct",
                "mean_wape_change_pct",
            ]

            for column in metric_columns:
                value = row[column]

                if pd.notna(value) and np.isfinite(value):
                    cr2_metrics[
                        f"{model_key}_{column}"
                    ] = float(value)

        if cr2_metrics:
            mlflow.log_metrics(cr2_metrics)

        mlflow.set_tag(
            "data_version",
            data_version,
        )

    # ======================================================
    # Model selection
    # ======================================================

    overall = metrics_df[
        metrics_df["segment_type"] == "overall"
    ]

    summary = (
        overall.groupby("model")["mae"]
        .mean()
        .sort_values()
    )

    best_model = str(summary.index[0])

    baseline_mae = float(
        summary.loc["seasonal_naive"]
    )

    best_mae = float(
        summary.loc[best_model]
    )

    # Identify segments where trained models lose
    # to the seasonal-naive baseline.
    segmented = metrics_df[
        metrics_df["segment_type"].isin(
            ["zone_group", "hour_band"]
        )
    ]

    segment_means = (
        segmented.groupby(
            ["model", "segment_type", "segment"]
        )["mae"]
        .mean()
        .reset_index()
    )

    baseline_segments = segment_means[
        segment_means["model"] == "seasonal_naive"
    ]

    losing_segments = []

    for _, row in segment_means[
        segment_means["model"] != "seasonal_naive"
    ].iterrows():

        match = baseline_segments[
            (
                baseline_segments["segment_type"]
                == row["segment_type"]
            )
            & (
                baseline_segments["segment"]
                == row["segment"]
            )
        ]

        if (
            not match.empty
            and row["mae"] > float(match.iloc[0]["mae"])
        ):
            losing_segments.append(
                f"{row['model']} loses on "
                f"{row['segment_type']}={row['segment']} "
                f"(MAE {row['mae']:.3f} vs baseline "
                f"{float(match.iloc[0]['mae']):.3f})"
            )

    # ======================================================
    # Write model-selection decision log
    # ======================================================

    decision_path = (
        PROJECT_ROOT / "docs" / "decisions.md"
    )

    decision_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    decision_text = [
        "# Model selection decision",
        "",
        "## Evaluation basis",
        f"- Dataset SHA-256: `{data_version}`",
        f"- Initial training window: {INITIAL_TRAIN_HOURS} hours",
        f"- Forecast horizon: {HORIZON} hours",
        "- Rolling-origin folds: 3",
        f"- Random seed: {SEED}",
        "- Selection metric: mean fold MAE (lower is better)",
        "- Forecast test flight schedules use only schedules "
        "available at each fold's forecast origin.",
        "- Zone groups: low/medium/high demand-volume terciles "
        "calculated from each fold's training data; these are "
        "analytical groups, not official geographic classifications.",
        "",
        "## Mean fold MAE",
    ]

    decision_text.extend(
        [
            f"- {name}: {value:.4f}"
            for name, value in summary.items()
        ]
    )

    decision_text.extend(
        [
            "",
            "## Selected model",
            f"- **{best_model}** (mean fold MAE: {best_mae:.4f})",
        ]
    )

    if (
        best_model == "seasonal_naive"
        or best_mae >= baseline_mae
    ):
        decision_text.append(
            "- No trained model beat the seasonal-naive baseline "
            "on mean fold MAE. Retain the baseline pending "
            "further feature/model work."
        )
    else:
        decision_text.append(
            "- Improvement over seasonal-naive mean fold MAE: "
            f"{(baseline_mae - best_mae) / baseline_mae * 100:.2f}%."
        )

    decision_text.extend(
        [
            "",
            "## Segments where a model loses to baseline",
        ]
    )

    decision_text.extend(
        [f"- {item}" for item in losing_segments]
        or [
            "- None identified on the reported segment MAE comparison."
        ]
    )

    decision_text.extend(
        [
            "",
            "## CR-2 provisional flight-feature ablation",
            "- This analysis compares model performance with and "
            "without scheduled-arrival features.",
            "- It is a feature-impact analysis, not a confirmed "
            "financial or operational savings estimate.",
            f"- Detailed results: `{impact_path.relative_to(PROJECT_ROOT)}`",
            f"- Summary results: `{summary_path.relative_to(PROJECT_ROOT)}`",
        ]
    )

    decision_path.write_text(
        "\n".join(decision_text) + "\n",
        encoding="utf-8",
    )

    # Save a reference document for the selected model.
    selection_reference_path = (
        artifacts_dir / "best_model_reference.json"
    )

    selection_reference_path.write_text(
        json.dumps(
            {
                "selected_model": best_model,
                "selection_metric": "mean_fold_mae",
                "mean_fold_mae": best_mae,
                "data_version_sha256": data_version,
                "seed": SEED,
                "model_artifacts": [
                    reference
                    for reference in model_artifact_references
                    if reference["model"] == best_model
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Log the selection decision.
    with mlflow.start_run(
        run_name="best-model-selection-decision"
    ):
        mlflow.log_params(
            {
                "selected_model": best_model,
                "selection_metric": "mean_fold_mae",
                "data_version_sha256": data_version,
                "fold_count": 3,
                "seed": SEED,
            }
        )

        mlflow.log_metrics(
            {
                f"mean_fold_mae_{name}": float(value)
                for name, value in summary.items()
            }
        )

        mlflow.log_artifact(
            str(selection_reference_path),
            artifact_path="model_references",
        )

        mlflow.log_artifact(
            str(decision_path)
        )

        mlflow.log_artifact(
            str(metrics_path)
        )

        mlflow.set_tag(
            "data_version",
            data_version,
        )

    # ======================================================
    # Final output
    # ======================================================

    print("\nMEAN FOLD MAE (lower is better)")
    print(summary.to_string())

    print(f"\nSelected model: {best_model}")
    print(f"Segmented metrics: {metrics_path}")
    print(f"All predictions: {predictions_path}")
    print(f"CR-2 impact report: {impact_path}")
    print(f"CR-2 summary: {summary_path}")
    print(f"Decision log: {decision_path}")
    print(f"MLflow experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
