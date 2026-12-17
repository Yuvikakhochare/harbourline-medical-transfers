
import numpy as np
import pandas as pd


def seasonal_naive_forecast(
    history: pd.DataFrame,
    forecast_start: pd.Timestamp,
    horizon: int = 168,
    seasonal_period: int = 168,
) -> pd.DataFrame:
    """Forecast each zone using demand from the same hour last week."""

    if horizon > seasonal_period:
        raise ValueError("Horizon cannot exceed seasonal period.")

    data = history.copy()
    data["pickup_hour"] = pd.to_datetime(data["pickup_hour"])
    forecast_start = pd.Timestamp(forecast_start)

    data = data.sort_values(["zone_id", "pickup_hour"])

    forecast_hours = pd.date_range(
        start=forecast_start,
        periods=horizon,
        freq="h",
    )

    zones = data["zone_id"].unique()

    forecast_index = pd.MultiIndex.from_product(
        [zones, forecast_hours],
        names=["zone_id", "pickup_hour"],
    )

    result = forecast_index.to_frame(index=False)
    result["source_hour"] = (
        result["pickup_hour"]
        - pd.Timedelta(hours=seasonal_period)
    )

    lookup = data[
        ["zone_id", "pickup_hour", "trip_count"]
    ].rename(
        columns={
            "pickup_hour": "source_hour",
            "trip_count": "y_pred",
        }
    )

    result = result.merge(
        lookup,
        on=["zone_id", "source_hour"],
        how="left",
        validate="many_to_one",
    )

    return result


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Calculate MAE, RMSE and WAPE."""

    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[valid]
    predicted_values = predicted_values[valid]

    if len(actual_values) == 0:
        raise ValueError("No valid actual/predicted pairs.")

    errors = actual_values - predicted_values

    denominator = np.abs(actual_values).sum()
    wape = (
        float(np.abs(errors).sum() / denominator)
        if denominator > 0
        else float("nan")
    )

    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "wape": wape,
    }


def rolling_origin_evaluation(
    frame: pd.DataFrame,
    initial_train_hours: int = 336,
    horizon: int = 168,
    step: int = 168,
) -> pd.DataFrame:
    """Evaluate seasonal-naive forecasts over chronological time folds."""

    data = frame.copy()
    data["pickup_hour"] = pd.to_datetime(data["pickup_hour"])
    data = data.sort_values(["pickup_hour", "zone_id"])

    hours = pd.DatetimeIndex(
        sorted(data["pickup_hour"].unique())
    )

    if len(hours) <= initial_train_hours:
        raise ValueError("Not enough hours for initial training and testing.")

    fold_results = []

    origin_index = initial_train_hours

    while origin_index + horizon <= len(hours):
        forecast_start = hours[origin_index]

        history = data[
            data["pickup_hour"] < forecast_start
        ]

        actual = data[
            data["pickup_hour"].isin(
                hours[origin_index:origin_index + horizon]
            )
        ][["zone_id", "pickup_hour", "trip_count"]].rename(
            columns={"trip_count": "actual"}
        )

        predictions = seasonal_naive_forecast(
            history,
            forecast_start,
            horizon,
        )

        evaluated = actual.merge(
            predictions,
            on=["zone_id", "pickup_hour"],
            how="inner",
            validate="one_to_one",
        )

        metrics = calculate_metrics(
            evaluated["actual"],
            evaluated["y_pred"],
        )

        fold_results.append(
            {
                "fold": len(fold_results) + 1,
                "train_end": forecast_start - pd.Timedelta(hours=1),
                "test_start": forecast_start,
                "test_end": hours[origin_index + horizon - 1],
                "rows_evaluated": len(evaluated),
                **metrics,
            }
        )

        origin_index += step

    return pd.DataFrame(fold_results)
