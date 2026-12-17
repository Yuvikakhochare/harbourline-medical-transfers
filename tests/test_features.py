
from datetime import date

import pandas as pd

from src.forecasting.features import (
    add_calendar_features,
    add_lag_features,
    add_public_holiday_features,
    add_rolling_features,
    build_features,
    build_hourly_demand,
)


def sample_data():
    timestamps = pd.date_range(
        "2025-01-01",
        periods=4,
        freq="h",
    )

    return pd.DataFrame(
        {
            "zone_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "pickup_hour": list(timestamps) * 2,
            "trip_count": [10, 20, 30, 40, 5, 10, 15, 20],
        }
    )


def test_lag_features_are_zone_specific():
    result = add_lag_features(sample_data(), lags=(1,))

    zone_one = result[result["zone_id"] == 1]

    assert pd.isna(zone_one.iloc[0]["lag_1"])
    assert zone_one.iloc[1]["lag_1"] == 10


def test_rolling_features_exclude_current_hour():
    result = add_rolling_features(
        sample_data(),
        windows=(2,),
    )

    zone_one = result[result["zone_id"] == 1]

    assert pd.isna(zone_one.iloc[0]["rolling_mean_2"])
    assert zone_one.iloc[1]["rolling_mean_2"] == 10
    assert zone_one.iloc[2]["rolling_mean_2"] == 15


def test_calendar_features():
    result = add_calendar_features(sample_data())

    assert result.iloc[0]["hour"] == 0
    assert result.iloc[0]["day_of_week"] == 2
    assert result.iloc[0]["is_weekend"] == 0
    assert result.iloc[0]["month"] == 1


def test_public_holiday_features():
    result = add_public_holiday_features(
        sample_data(),
        holidays={date(2025, 1, 1)},
    )

    assert result["is_public_holiday"].eq(1).all()


def test_build_features_creates_expected_columns():
    result = build_features(sample_data())

    expected_columns = {
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
        "rolling_mean_168",
        "hour",
        "day_of_week",
        "is_weekend",
        "month",
        "is_public_holiday",
    }

    assert expected_columns.issubset(result.columns)


def test_build_hourly_demand_fills_missing_zone_hours(tmp_path):
    source = pd.DataFrame(
        {
            "PULocationID": [1, 1, 2],
            "tpep_pickup_datetime": pd.to_datetime(
                [
                    "2025-01-01 00:15:00",
                    "2025-01-01 02:30:00",
                    "2025-01-01 01:10:00",
                ]
            ),
        }
    )

    parquet_path = tmp_path / "trips.parquet"
    source.to_parquet(parquet_path, index=False)

    result = build_hourly_demand(str(parquet_path))

    assert len(result) == 6
    assert result["zone_id"].nunique() == 2

    zone_one = result[result["zone_id"] == 1]
    assert zone_one["trip_count"].tolist() == [1, 0, 1]

    zone_two = result[result["zone_id"] == 2]
    assert zone_two["trip_count"].tolist() == [0, 1, 0]
