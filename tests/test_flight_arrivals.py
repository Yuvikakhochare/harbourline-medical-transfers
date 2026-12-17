import pandas as pd
import pytest

from src.forecasting.flight_arrivals import (
    build_flight_arrivals_for_forecast,
    build_hourly_flight_arrivals,
)


def test_only_schedules_available_168_hours_ahead_are_included(tmp_path):
    arrivals = pd.DataFrame(
        {
            "flight_id": ["FLIGHT-1", "FLIGHT-2"],
            "airport_code": ["JFK", "LGA"],
            "scheduled_arrival": [
                "2025-01-10 12:00:00",
                "2025-01-10 13:00:00",
            ],
            "schedule_available_at": [
                "2025-01-03 12:00:00",
                "2025-01-03 13:01:00",
            ],
            "service_zone_id": [132, 138],
            "airline_code": ["SYN1", "SYN2"],
            "is_synthetic": [True, True],
        }
    )

    csv_path = tmp_path / "flight_arrivals.csv"
    arrivals.to_csv(csv_path, index=False)

    result = build_hourly_flight_arrivals(
        str(csv_path),
        db_path=":memory:",
    )

    assert result["scheduled_arrivals"].sum() == 1
    assert result.iloc[0]["zone_id"] == 132
    assert result.iloc[0]["scheduled_arrivals"] == 1


def test_schedules_available_exactly_168_hours_before_are_included(
    tmp_path,
):
    arrivals = pd.DataFrame(
        {
            "flight_id": ["FLIGHT-1"],
            "airport_code": ["JFK"],
            "scheduled_arrival": ["2025-01-10 12:00:00"],
            "schedule_available_at": ["2025-01-03 12:00:00"],
            "service_zone_id": [132],
            "airline_code": ["SYN1"],
            "is_synthetic": [True],
        }
    )

    csv_path = tmp_path / "flight_arrivals.csv"
    arrivals.to_csv(csv_path, index=False)

    result = build_hourly_flight_arrivals(
        str(csv_path),
        db_path=":memory:",
    )

    assert result["scheduled_arrivals"].sum() == 1


def test_missing_flight_arrival_file_raises_error(tmp_path):
    missing_path = tmp_path / "missing.csv"

    try:
        build_hourly_flight_arrivals(
            str(missing_path),
            db_path=":memory:",
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")


def test_forecast_origin_excludes_schedules_published_after_origin(
    tmp_path,
):
    arrivals = pd.DataFrame(
        {
            "flight_id": ["FLIGHT-1", "FLIGHT-2", "FLIGHT-3"],
            "airport_code": ["JFK", "LGA", "JFK"],
            "scheduled_arrival": [
                "2025-01-05 10:00:00",
                "2025-01-05 11:00:00",
                "2025-01-12 10:00:00",
            ],
            "schedule_available_at": [
                "2025-01-01 09:00:00",
                "2025-01-01 11:00:00",
                "2025-01-01 08:00:00",
            ],
            "service_zone_id": [132, 138, 132],
            "airline_code": ["SYN1", "SYN2", "SYN1"],
            "is_synthetic": [True, True, True],
        }
    )

    csv_path = tmp_path / "flight_arrivals.csv"
    arrivals.to_csv(csv_path, index=False)

    result = build_flight_arrivals_for_forecast(
        str(csv_path),
        forecast_origin="2025-01-01 10:00:00",
        horizon=168,
    )

    assert result["scheduled_arrivals"].sum() == 1
    assert result.iloc[0]["zone_id"] == 132
    assert result.iloc[0]["pickup_hour"] == pd.Timestamp(
        "2025-01-05 10:00:00"
    )


def test_forecast_origin_includes_schedule_available_exactly_at_origin(
    tmp_path,
):
    arrivals = pd.DataFrame(
        {
            "flight_id": ["FLIGHT-1"],
            "airport_code": ["JFK"],
            "scheduled_arrival": ["2025-01-02 10:00:00"],
            "schedule_available_at": ["2025-01-01 10:00:00"],
            "service_zone_id": [132],
            "airline_code": ["SYN1"],
            "is_synthetic": [True],
        }
    )

    csv_path = tmp_path / "flight_arrivals.csv"
    arrivals.to_csv(csv_path, index=False)

    result = build_flight_arrivals_for_forecast(
        str(csv_path),
        forecast_origin="2025-01-01 10:00:00",
        horizon=168,
    )

    assert result["scheduled_arrivals"].sum() == 1


def test_forecast_origin_rejects_non_positive_horizon():

    with pytest.raises(ValueError, match="Forecast horizon"):
        build_flight_arrivals_for_forecast(
            "not_used.csv",
            forecast_origin="2025-01-01 10:00:00",
            horizon=0,
        )
