
from datetime import date

import duckdb
import pandas as pd


def build_hourly_demand(parquet_path: str) -> pd.DataFrame:
    """Build a complete hourly demand series for every observed pickup zone."""
    connection = duckdb.connect(":memory:")

    try:
        query = """
            WITH source AS (
                SELECT
                    PULocationID AS zone_id,
                    tpep_pickup_datetime AS pickup_datetime
                FROM read_parquet(?)
                WHERE PULocationID IS NOT NULL
                  AND tpep_pickup_datetime IS NOT NULL
            ),
            hourly_demand AS (
                SELECT
                    zone_id,
                    date_trunc('hour', pickup_datetime) AS pickup_hour,
                    COUNT(*) AS trip_count
                FROM source
                GROUP BY zone_id, pickup_hour
            ),
            zones AS (
                SELECT DISTINCT zone_id FROM source
            ),
            bounds AS (
                SELECT
                    date_trunc('hour', MIN(pickup_datetime)) AS first_hour,
                    date_trunc('hour', MAX(pickup_datetime)) AS last_hour
                FROM source
            ),
            hours AS (
                SELECT generate_series AS pickup_hour
                FROM bounds,
                generate_series(
                    first_hour,
                    last_hour,
                    INTERVAL '1 hour'
                )
            )
            SELECT
                zones.zone_id,
                hours.pickup_hour,
                COALESCE(hourly_demand.trip_count, 0) AS trip_count
            FROM zones
            CROSS JOIN hours
            LEFT JOIN hourly_demand
                ON hourly_demand.zone_id = zones.zone_id
               AND hourly_demand.pickup_hour = hours.pickup_hour
            ORDER BY hours.pickup_hour, zones.zone_id
        """

        return connection.execute(
            query, [parquet_path]
        ).fetchdf()
    finally:
        connection.close()


def add_lag_features(
    frame: pd.DataFrame,
    lags: tuple[int, ...] = (1, 24, 168),
) -> pd.DataFrame:
    """Add past-demand lag features separately for each zone."""
    result = frame.sort_values(
        ["zone_id", "pickup_hour"]
    ).copy()

    grouped = result.groupby("zone_id")["trip_count"]

    for lag in lags:
        result[f"lag_{lag}"] = grouped.shift(lag)

    return result


def add_rolling_features(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = (24, 168),
) -> pd.DataFrame:
    """Add rolling means using only observations before the current hour."""
    result = frame.sort_values(
        ["zone_id", "pickup_hour"]
    ).copy()

    for window in windows:
        result[f"rolling_mean_{window}"] = (
            result.groupby("zone_id")["trip_count"]
            .transform(
                lambda values, window=window: values.shift(1).rolling(
                    window=window,
                    min_periods=1,
                ).mean()
            )
        )

    return result


def add_calendar_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Add hour, weekday, weekend and month calendar features."""
    result = frame.copy()
    timestamps = pd.to_datetime(result["pickup_hour"])

    result["hour"] = timestamps.dt.hour
    result["day_of_week"] = timestamps.dt.day_of_week
    result["is_weekend"] = (
        timestamps.dt.day_of_week >= 5
    ).astype(int)
    result["month"] = timestamps.dt.month

    return result


def add_public_holiday_features(
    frame: pd.DataFrame,
    holidays: set[date] | None = None,
) -> pd.DataFrame:
    """Flag dates supplied as public holidays."""
    result = frame.copy()
    holiday_dates = holidays or set()
    dates = pd.to_datetime(result["pickup_hour"]).dt.date

    result["is_public_holiday"] = dates.isin(
        holiday_dates
    ).astype(int)

    return result


def add_flight_arrival_features(
    frame: pd.DataFrame,
    flight_arrivals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add scheduled flight-arrival counts and availability flags."""
    result = frame.copy()

    if flight_arrivals is None:
        result["scheduled_arrivals"] = 0
        result["has_scheduled_arrivals"] = 0
        return result

    required_columns = {
        "zone_id",
        "pickup_hour",
        "scheduled_arrivals",
    }

    missing = required_columns - set(flight_arrivals.columns)

    if missing:
        raise ValueError(
            f"Missing flight-arrival columns: {sorted(missing)}"
        )

    arrivals = flight_arrivals[
        ["zone_id", "pickup_hour", "scheduled_arrivals"]
    ].copy()

    arrivals["pickup_hour"] = pd.to_datetime(
        arrivals["pickup_hour"]
    )
    result["pickup_hour"] = pd.to_datetime(
        result["pickup_hour"]
    )

    result = result.merge(
        arrivals,
        on=["zone_id", "pickup_hour"],
        how="left",
        validate="one_to_one",
    )

    result["scheduled_arrivals"] = (
        result["scheduled_arrivals"].fillna(0).astype(int)
    )
    result["has_scheduled_arrivals"] = (
        result["scheduled_arrivals"] > 0
    ).astype(int)

    return result



def build_features(
    frame: pd.DataFrame,
    holidays: set[date] | None = None,
    flight_arrivals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build all demand and flight-arrival forecasting features."""
    result = add_lag_features(frame)
    result = add_rolling_features(result)
    result = add_calendar_features(result)
    result = add_public_holiday_features(result, holidays)
    result = add_flight_arrival_features(result, flight_arrivals)

    return result
