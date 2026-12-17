
from pathlib import Path

import duckdb
import pandas as pd

REQUIRED_COLUMNS = {
    "flight_id",
    "airport_code",
    "scheduled_arrival",
    "schedule_available_at",
    "service_zone_id",
    "airline_code",
    "is_synthetic",
}


def _load_flight_arrivals(
    connection: duckdb.DuckDBPyConnection,
    csv_file: Path,
) -> None:
    """Load the flight-arrival CSV into a DuckDB table."""
    connection.execute(
        """
        CREATE OR REPLACE TABLE flight_arrivals AS
        SELECT
            flight_id,
            airport_code,
            CAST(scheduled_arrival AS TIMESTAMP)
                AS scheduled_arrival,
            CAST(schedule_available_at AS TIMESTAMP)
                AS schedule_available_at,
            CAST(service_zone_id AS INTEGER)
                AS service_zone_id,
            airline_code,
            CAST(is_synthetic AS BOOLEAN)
                AS is_synthetic
        FROM read_csv_auto(?, header = true)
        """,
        [str(csv_file.resolve())],
    )

    columns = {
        row[0]
        for row in connection.execute(
            "DESCRIBE flight_arrivals"
        ).fetchall()
    }

    missing = REQUIRED_COLUMNS - columns

    if missing:
        raise ValueError(
            f"Missing flight-arrival columns: {sorted(missing)}"
        )


def _validate_csv(csv_path: str) -> Path:
    """Validate and return the flight-arrival CSV path."""
    csv_file = Path(csv_path)

    if not csv_file.exists():
        raise FileNotFoundError(
            f"Flight-arrival CSV not found: {csv_file}"
        )

    return csv_file


def build_hourly_flight_arrivals(
    csv_path: str,
    db_path: str = "data/processed/flight_arrivals.duckdb",
) -> pd.DataFrame:
    """Build historical arrival features using a fixed 168-hour lead time.

    This is a historical training approximation, not an actual
    forecast-origin availability check.
    """
    csv_file = _validate_csv(csv_path)

    if db_path != ":memory:":
        Path(db_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    connection = duckdb.connect(db_path)

    try:
        _load_flight_arrivals(connection, csv_file)

        return connection.execute(
            """
            SELECT
                service_zone_id AS zone_id,
                date_trunc(
                    'hour',
                    scheduled_arrival
                ) AS pickup_hour,
                COUNT(*) AS scheduled_arrivals
            FROM flight_arrivals
            WHERE schedule_available_at <= (
                scheduled_arrival - INTERVAL '168 hours'
            )
            GROUP BY zone_id, pickup_hour
            ORDER BY pickup_hour, zone_id
            """
        ).fetchdf()

    finally:
        connection.close()


def build_flight_arrivals_for_forecast(
    csv_path: str,
    forecast_origin: str | pd.Timestamp,
    horizon: int = 168,
    db_path: str = ":memory:",
) -> pd.DataFrame:
    """Return future arrivals known at the actual forecast issue time.

    Only schedules available at or before forecast_origin are included.
    The forecast horizon is measured in hours.
    """
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    origin = pd.Timestamp(forecast_origin)

    if origin.tz is not None:
        raise ValueError(
            "forecast_origin must be timezone-naive and use "
            "the same timezone as the schedule timestamps."
        )

    csv_file = _validate_csv(csv_path)

    if db_path != ":memory:":
        Path(db_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    connection = duckdb.connect(db_path)

    try:
        _load_flight_arrivals(connection, csv_file)

        result = connection.execute(
            """
            SELECT
                service_zone_id AS zone_id,
                date_trunc(
                    'hour',
                    scheduled_arrival
                ) AS pickup_hour,
                COUNT(*) AS scheduled_arrivals
            FROM flight_arrivals
            WHERE schedule_available_at <= ?
              AND scheduled_arrival >= ?
              AND scheduled_arrival < ?
            GROUP BY zone_id, pickup_hour
            ORDER BY pickup_hour, zone_id
            """,
            [
                origin.to_pydatetime(),
                origin.to_pydatetime(),
                (origin + pd.Timedelta(hours=horizon)).to_pydatetime(),
            ],
        ).fetchdf()

        return result

    finally:
        connection.close()
