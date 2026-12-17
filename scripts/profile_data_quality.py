
from pathlib import Path

import duckdb


def main():
    input_path = Path("data/raw/yellow_tripdata_2025-01.parquet")

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    connection = duckdb.connect(":memory:")

    try:
        query = """
            SELECT
                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE tpep_pickup_datetime IS NULL
                ) AS missing_pickup_timestamp,

                COUNT(*) FILTER (
                    WHERE PULocationID IS NULL
                ) AS missing_pickup_zone,

                COUNT(*) FILTER (
                    WHERE tpep_dropoff_datetime IS NULL
                ) AS missing_dropoff_timestamp,

                COUNT(*) FILTER (
                    WHERE tpep_dropoff_datetime
                        <= tpep_pickup_datetime
                ) AS invalid_trip_duration,

                COUNT(*) FILTER (
                    WHERE trip_distance < 0
                ) AS negative_trip_distance,

                COUNT(*) FILTER (
                    WHERE passenger_count IS NULL
                ) AS missing_passenger_count

            FROM read_parquet(?)
        """

        result = connection.execute(
            query,
            [str(input_path)],
        ).fetchdf()

        print("\nDATA QUALITY PROFILE")
        print("=" * 45)
        print(result.to_string(index=False))

    finally:
        connection.close()


if __name__ == "__main__":
    main()
