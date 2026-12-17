
import numpy as np
import pandas as pd

from src.forecasting.evaluation import (
    calculate_metrics,
    rolling_origin_evaluation,
    seasonal_naive_forecast,
)


def make_sample_data(hours=672):
    timestamps = pd.date_range(
        "2025-01-01",
        periods=hours,
        freq="h",
    )

    rows = []

    for zone_id, base in [(1, 10), (2, 100)]:
        for index, timestamp in enumerate(timestamps):
            rows.append(
                {
                    "zone_id": zone_id,
                    "pickup_hour": timestamp,
                    "trip_count": base + index,
                }
            )

    return pd.DataFrame(rows)


def test_seasonal_naive_uses_same_hour_previous_week():
    data = make_sample_data()

    forecast_start = pd.Timestamp("2025-01-15 00:00:00")

    history = data[
        data["pickup_hour"] < forecast_start
    ]

    result = seasonal_naive_forecast(
        history,
        forecast_start,
        horizon=24,
    )

    first_zone = result[result["zone_id"] == 1].iloc[0]
    second_zone = result[result["zone_id"] == 2].iloc[0]

    assert first_zone["y_pred"] == 10 + (336 - 168)
    assert second_zone["y_pred"] == 100 + (336 - 168)


def test_seasonal_naive_does_not_mix_zones():
    data = make_sample_data()

    result = seasonal_naive_forecast(
        data[data["pickup_hour"] < pd.Timestamp("2025-01-15")],
        pd.Timestamp("2025-01-15"),
        horizon=24,
    )

    assert result["zone_id"].nunique() == 2
    assert result.groupby("zone_id")["y_pred"].mean().loc[2] > (
        result.groupby("zone_id")["y_pred"].mean().loc[1]
    )


def test_calculate_metrics():
    result = calculate_metrics(
        pd.Series([10, 20, 30]),
        pd.Series([12, 18, 30]),
    )

    assert result["mae"] == 4 / 3
    assert np.isclose(result["rmse"], np.sqrt(8 / 3))
    assert np.isclose(result["wape"], 4 / 60)


def test_calculate_metrics_handles_zero_actual_total():
    result = calculate_metrics(
        pd.Series([0, 0]),
        pd.Series([1, 2]),
    )

    assert np.isnan(result["wape"])


def test_rolling_origin_evaluation_creates_chronological_folds():
    data = make_sample_data(hours=672)

    result = rolling_origin_evaluation(
        data,
        initial_train_hours=336,
        horizon=168,
        step=168,
    )

    assert len(result) == 2
    assert result.iloc[0]["test_start"] < result.iloc[1]["test_start"]
    assert result.iloc[0]["rows_evaluated"] == 336
    assert result.iloc[1]["rows_evaluated"] == 336
    assert result["mae"].notna().all()
