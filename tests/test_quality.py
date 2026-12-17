
import pandas as pd

from src.forecasting.quality import validate_trips


def test_invalid_duration_is_quarantined(tmp_path):
    data = pd.DataFrame(
        {
            "PULocationID": [1, 2, 3],
            "tpep_pickup_datetime": pd.to_datetime(
                [
                    "2025-01-01 10:00",
                    "2025-01-01 11:00",
                    "2025-01-01 12:00",
                ]
            ),
            "tpep_dropoff_datetime": pd.to_datetime(
                [
                    "2025-01-01 10:30",
                    "2025-01-01 10:50",
                    "2025-01-01 12:30",
                ]
            ),
            "trip_distance": [2.5, 3.0, 1.5],
            "passenger_count": [1, 2, 1],
        }
    )

    path = tmp_path / "trips.parquet"
    data.to_parquet(path, index=False)

    accepted, quarantined = validate_trips(str(path))

    assert len(accepted) == 2
    assert len(quarantined) == 1
    assert quarantined.iloc[0]["rejection_reason"] == (
        "invalid_trip_duration"
    )


def test_missing_passenger_count_is_not_rejected(tmp_path):
    data = pd.DataFrame(
        {
            "PULocationID": [1],
            "tpep_pickup_datetime": pd.to_datetime(
                ["2025-01-01 10:00"]
            ),
            "tpep_dropoff_datetime": pd.to_datetime(
                ["2025-01-01 10:30"]
            ),
            "trip_distance": [2.5],
            "passenger_count": [None],
        }
    )

    path = tmp_path / "trips.parquet"
    data.to_parquet(path, index=False)

    accepted, quarantined = validate_trips(str(path))

    assert len(accepted) == 1
    assert len(quarantined) == 0
