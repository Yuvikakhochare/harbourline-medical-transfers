
import duckdb
import pandas as pd


def validate_trips(parquet_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate TLC trips and separate accepted and quarantined records."""

    connection = duckdb.connect(":memory:")

    try:
        query = """
            WITH source AS (
                SELECT *
                FROM read_parquet(?)
            ),
            checked AS (
                SELECT
                    *,
                    CASE
                        WHEN tpep_pickup_datetime IS NULL
                            THEN 'missing_pickup_timestamp'
                        WHEN PULocationID IS NULL
                            THEN 'missing_pickup_zone'
                        WHEN tpep_dropoff_datetime IS NULL
                            THEN 'missing_dropoff_timestamp'
                        WHEN tpep_dropoff_datetime
                            <= tpep_pickup_datetime
                            THEN 'invalid_trip_duration'
                        WHEN trip_distance < 0
                            THEN 'negative_trip_distance'
                        ELSE NULL
                    END AS rejection_reason
                FROM source
            )
            SELECT * FROM checked
        """

        result = connection.execute(
            query,
            [parquet_path],
        ).fetchdf()

    finally:
        connection.close()

    accepted = result[
        result["rejection_reason"].isna()
    ].drop(columns=["rejection_reason"]).copy()

    quarantined = result[
        result["rejection_reason"].notna()
    ].copy()

    return accepted, quarantined
