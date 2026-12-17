from pathlib import Path

import duckdb

DATA_FILE = Path("data/raw/yellow_tripdata_2025-01.parquet")

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Parquet file not found: {DATA_FILE}")

    connection = duckdb.connect(":memory:")
    file_path = str(DATA_FILE.resolve()).replace("\\", "/")

    print("1. Checking Parquet columns:")
    print(connection.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{file_path}')"
    ).fetchdf().to_string(index=False))

    print("\n2. Checking total records:")
    print(connection.execute(
        f"SELECT COUNT(*) AS total_rows FROM read_parquet('{file_path}')"
    ).fetchdf().to_string(index=False))

    print("\n3. Counting trips by pickup zone and hour:")
    query = f"""
        SELECT
            PULocationID AS zone_id,
            date_trunc('hour', tpep_pickup_datetime) AS pickup_hour,
            COUNT(*) AS trip_count
        FROM read_parquet('{file_path}')
        WHERE PULocationID IS NOT NULL
          AND tpep_pickup_datetime IS NOT NULL
        GROUP BY zone_id, pickup_hour
        ORDER BY pickup_hour, zone_id
    """

    result = connection.execute(query).fetchdf()

    print(f"Grouped zone-hour records: {len(result)}")
    print("\nFirst 10 results:")
    print(result.head(10).to_string(index=False))

    connection.close()


if __name__ == "__main__":
    main()
